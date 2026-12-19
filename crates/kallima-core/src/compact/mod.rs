use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use ulid::Ulid;

use crate::cache::delta::DeltaOverlay;
use crate::cache::NamespaceCacheManager;
use crate::clock::Clock;
use crate::config::CompactionConfig;
use crate::error::{KallimaError, Result};
use crate::index::spi::{BuildBudget, EngineRegistry};
use crate::storage::kseg::{
    pack_kseg, read_docs_jsonl, unpack_kseg_atomic, SegmentMeta, KSEG_SCHEMA_VERSION,
};
use crate::storage::manifest::{
    commit_next_manifest, load_manifest_epoch, Manifest, PendingGcObject, SegmentRef,
};
use crate::storage::wal::{read_wal_batch, Setsum, WalOp};
use crate::storage::StorageClient;
use crate::types::{Document, VectorRecord};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactionReport {
    pub performed: bool,
    pub new_epoch: u64,
    pub compacted_wal_seq: u64,
    pub live_docs: usize,
    pub ttl_purged_docs: usize,
    pub gc_deleted_objects: usize,
    pub segment_size_bytes: u64,
}

/// Layer 4 Bounded Compactor:
/// - Strictly caps concurrent index builds via `Semaphore` (`concurrency = 1` on 2C2G)
/// - Merges canonical base `docs.jsonl` + incremental WALs (Last-Write-Wins + Delete tombstones)
/// - Physically purges TTL-expired documents (`expires_at_ms <= now_ms`)
/// - Commits numbered immutable Manifest (`epoch + 1`) via `PutMode::Create` CAS
/// - Tracks commutative `Setsum` and schedules superseded `.kseg`/`.wal`/Manifests for Grace-Period GC
pub struct Compactor {
    cfg: CompactionConfig,
    ft_engine_id: String,
    vec_engine_id: String,
    storage: Arc<StorageClient>,
    registry: Arc<EngineRegistry>,
    cache: Arc<NamespaceCacheManager>,
    clock: Arc<dyn Clock>,
    semaphore: Arc<Semaphore>,

    compactions_completed: AtomicU64,
    compaction_conflicts: AtomicU64,
    ttl_purged_total: AtomicU64,
}

impl Compactor {
    pub fn new(
        cfg: CompactionConfig,
        ft_engine_id: String,
        vec_engine_id: String,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        cache: Arc<NamespaceCacheManager>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let permits = cfg.concurrency.max(1);
        Self {
            cfg,
            ft_engine_id,
            vec_engine_id,
            storage,
            registry,
            cache,
            clock,
            semaphore: Arc::new(Semaphore::new(permits)),
            compactions_completed: AtomicU64::new(0),
            compaction_conflicts: AtomicU64::new(0),
            ttl_purged_total: AtomicU64::new(0),
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.compactions_completed.load(Ordering::Relaxed),
            self.compaction_conflicts.load(Ordering::Relaxed),
            self.ttl_purged_total.load(Ordering::Relaxed),
        )
    }

    /// Runs a single bounded compaction cycle for `ns`.
    pub async fn compact_namespace(&self, ns: &str) -> Result<CompactionReport> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| KallimaError::Storage("compactor semaphore closed".into()))?;

        let now_ms = self.clock.now_ms();
        let listing = self.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        if listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty() {
            return Ok(CompactionReport::default());
        }

        let base_manifest = match listing.latest_manifest_epoch {
            Some(ep) => load_manifest_epoch(&self.storage, ns, ep)
                .await?
                .unwrap_or_else(|| Manifest::new_empty(ns, now_ms)),
            None => Manifest::new_empty(ns, now_ms),
        };

        let uncompacted_seqs: Vec<u64> = listing
            .wal_seqs
            .iter()
            .copied()
            .filter(|&s| s > base_manifest.compacted_wal_seq)
            .collect();

        // Load base documents from existing active_segment (if any).
        let mut doc_map: BTreeMap<String, Document> = BTreeMap::new();
        if let Some(ref seg_ref) = base_manifest.active_segment {
            let seg_dir = self.cache.seg_cache_dir(ns, &seg_ref.seg_id);
            let base_docs = if seg_dir.exists() {
                read_docs_jsonl(&seg_dir)?
            } else {
                let key = self.storage.segment_key(ns, &seg_ref.seg_id);
                let bytes = self.storage.get_bytes(&key).await?.ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing base segment {} during compaction",
                        seg_ref.seg_id
                    ))
                })?;
                unpack_kseg_atomic(&bytes, &seg_dir)?;
                self.cache.record_disk_usage(ns);
                read_docs_jsonl(&seg_dir)?
            };
            for d in base_docs {
                doc_map.insert(d.id.clone(), d);
            }
        }

        let has_expired_in_base = doc_map.values().any(|d| !d.is_alive(now_ms));
        let has_due_gc = base_manifest
            .pending_gc
            .iter()
            .any(|g| g.delete_after_ms <= now_ms);
        let engine_changed = base_manifest.active_segment.as_ref().is_some_and(|s| {
            s.fulltext_engine != self.ft_engine_id || s.vector_engine != self.vec_engine_id
        });

        let needs_segment_rebuild =
            !uncompacted_seqs.is_empty() || has_expired_in_base || engine_changed;

        if !needs_segment_rebuild && !has_due_gc {
            return Ok(CompactionReport {
                performed: false,
                new_epoch: base_manifest.epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: doc_map.len(),
                ..CompactionReport::default()
            });
        }

        // Pure Grace-Period GC sweep fast path: zero `.kseg` rebuild or upload amplification!
        if !needs_segment_rebuild {
            let grace_ms = (self.cfg.gc_grace_period_secs as i64) * 1000;
            let delete_after_ms = now_ms + grace_ms;
            let mut due_gc_keys = Vec::new();
            let mut next_pending_gc = Vec::new();
            for item in &base_manifest.pending_gc {
                if item.delete_after_ms <= now_ms {
                    due_gc_keys.push(item.rel_key.clone());
                } else {
                    next_pending_gc.push(item.clone());
                }
            }
            if listing.latest_manifest_epoch.is_some() {
                let rel = StorageClient::manifest_epoch_rel_key(ns, base_manifest.epoch);
                if grace_ms == 0 {
                    due_gc_keys.push(rel);
                } else {
                    next_pending_gc.push(PendingGcObject {
                        rel_key: rel,
                        delete_after_ms,
                    });
                }
            }
            let new_epoch = base_manifest.epoch + 1;
            let seg_size = base_manifest
                .active_segment
                .as_ref()
                .map_or(0, |s| s.size_bytes);
            let next_manifest = Manifest {
                epoch: new_epoch,
                pending_gc: next_pending_gc,
                updated_at_ms: now_ms,
                ..base_manifest.clone()
            };
            if let Err(e) =
                commit_next_manifest(&self.storage, ns, &next_manifest, base_manifest.epoch).await
            {
                if matches!(e, KallimaError::PreconditionFailed(_)) {
                    self.compaction_conflicts.fetch_add(1, Ordering::Relaxed);
                }
                return Err(e);
            }
            let mut gc_deleted = 0usize;
            for rel_key in &due_gc_keys {
                let obj_path = self.storage.key(rel_key);
                if self.storage.delete_key(&obj_path).await.is_ok() {
                    gc_deleted += 1;
                }
            }
            if let Some((handle, _)) = self.cache.get_or_hydrate(ns, false).await? {
                let _wguard = handle.write_lock.lock().await;
                let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                if st.manifest.epoch < new_epoch {
                    st.manifest = next_manifest;
                    st.last_sync_ms = self.clock.now_ms();
                }
            }
            self.compactions_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(CompactionReport {
                performed: true,
                new_epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: doc_map.len(),
                ttl_purged_docs: 0,
                gc_deleted_objects: gc_deleted,
                segment_size_bytes: seg_size,
            });
        }

        // Replay incremental WALs in strict contiguous sequence order and verify commutative Setsum.
        let mut target_wal_seq = base_manifest.compacted_wal_seq;
        let mut delta_setsum = Setsum::default();
        let mut inferred_dim = base_manifest.vector_dim;

        for (idx, &seq) in uncompacted_seqs.iter().enumerate() {
            let expected_seq = base_manifest.compacted_wal_seq + (idx as u64) + 1;
            if seq != expected_seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "non-contiguous WAL sequence for namespace '{ns}': expected {expected_seq}, found {seq}"
                )));
            }
            let (batch, _, crc) = read_wal_batch(&self.storage, ns, seq).await?.ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing WAL object seq {seq} during compaction of namespace '{ns}'"
                ))
            })?;
            if batch.seq != seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "WAL header seq {} does not match key seq {seq} in '{ns}'",
                    batch.seq
                )));
            }
            delta_setsum.insert(Setsum::from_wal(batch.seq, batch.ops.len(), crc));
            for op in batch.ops {
                match op {
                    WalOp::Upsert { document } => {
                        if inferred_dim.is_none() {
                            if let Some(ref v) = document.vector {
                                inferred_dim = Some(v.len());
                            }
                        }
                        doc_map.insert(document.id.clone(), document);
                    }
                    WalOp::Patch { patch } => {
                        if let Some(doc) = doc_map.get_mut(&patch.id) {
                            if doc.is_alive(batch.written_at_ms) {
                                patch.apply_to(doc, batch.written_at_ms);
                            }
                        }
                    }
                    WalOp::Delete { id } => {
                        doc_map.remove(&id);
                    }
                }
            }
            target_wal_seq = seq;
        }

        // Cross-verify commutative Setsum against Hot DeltaOverlay (when at the exact same epoch & wal_seq)
        // so corrupted or mismatched WAL sets are caught BEFORE scheduling any WAL for GC!
        if let Some(hot_handle) = self.cache.peek_hot(ns) {
            let st = hot_handle.state.read().unwrap_or_else(|e| e.into_inner());
            if st.manifest.epoch == base_manifest.epoch
                && st.delta.latest_wal_seq == target_wal_seq
                && st.delta.uncompacted_setsum != delta_setsum
            {
                return Err(KallimaError::CorruptArtifact(format!(
                    "WAL Setsum mismatch for namespace '{ns}' at seq {target_wal_seq}: expected {:?}, got {:?}",
                    st.delta.uncompacted_setsum, delta_setsum
                )));
            }
        }

        // Physical TTL purge!
        let before_ttl = doc_map.len();
        let live_docs: Vec<Document> = doc_map
            .into_values()
            .filter(|d| d.is_alive(now_ms))
            .collect();
        let ttl_purged_docs = before_ttl.saturating_sub(live_docs.len());

        // Build new `.kseg` inside `spawn_blocking` so async runtime threads are never starved.
        let new_seg_id = Ulid::new().to_string();
        let ft_backend = self.registry.get_fulltext(&self.ft_engine_id)?;
        let vec_backend = self.registry.get_vector(&self.vec_engine_id)?;
        let metric = base_manifest.distance_metric;
        let budget = BuildBudget {
            writer_memory_bytes: self.cfg.writer_memory_bytes,
            num_threads: 1,
        };
        let ft_id = self.ft_engine_id.clone();
        let vec_id = self.vec_engine_id.clone();

        let build_result = if live_docs.is_empty() {
            None
        } else {
            let seg_id_clone = new_seg_id.clone();
            let scratch_path = self
                .cache
                .tmp_build_dir(&format!("compact_{}", new_seg_id));
            let built = tokio::task::spawn_blocking(move || -> Result<(Bytes, u64, usize)> {
                let tmp = ScopedBuildDir::create(scratch_path)?;
                let ft_out = tmp.path.join("ft_build.idx");
                let vec_out = tmp.path.join("vec_build.idx");
                let kseg_out = tmp.path.join("bundle.kseg");

                ft_backend.build(&live_docs, &ft_out, &budget)?;

                let vec_records: Vec<VectorRecord> = live_docs
                    .iter()
                    .filter_map(|d| {
                        d.vector.as_ref().map(|v| VectorRecord {
                            doc_id: d.id.clone(),
                            vector: v.clone(),
                        })
                    })
                    .collect();

                let vec_path_opt = if !vec_records.is_empty() {
                    let dim = inferred_dim.unwrap_or_else(|| vec_records[0].vector.len());
                    vec_backend.build(&vec_records, dim, metric, &vec_out, &budget)?;
                    Some(vec_out.as_path())
                } else {
                    None
                };

                let meta = SegmentMeta {
                    schema_version: KSEG_SCHEMA_VERSION,
                    seg_id: seg_id_clone,
                    fulltext_engine: ft_id,
                    vector_engine: vec_id,
                    doc_count: live_docs.len(),
                    vector_count: vec_records.len(),
                    vector_dim: inferred_dim,
                    distance_metric: metric,
                    wal_seq: target_wal_seq,
                    built_at_ms: now_ms,
                };

                let sz = pack_kseg(&meta, &live_docs, Some(&ft_out), vec_path_opt, &kseg_out)?;
                let raw = fs::read(&kseg_out)?;
                Ok((Bytes::from(raw), sz, live_docs.len()))
            })
            .await
            .map_err(|e| KallimaError::Storage(format!("compaction worker join error: {e}")))??;
            Some(built)
        };

        // Upload immutable `.kseg` BEFORE committing the new Manifest epoch (zero 404 window!).
        let (new_seg_ref, kseg_bytes_opt, live_count, seg_size) = match build_result {
            Some((kseg_bytes, sz, count)) => {
                let seg_key = self.storage.segment_key(ns, &new_seg_id);
                self.storage
                    .put_create(&seg_key, kseg_bytes.clone())
                    .await?;
                let sref = SegmentRef {
                    seg_id: new_seg_id.clone(),
                    fulltext_engine: self.ft_engine_id.clone(),
                    vector_engine: self.vec_engine_id.clone(),
                    size_bytes: sz,
                    doc_count: count,
                };
                (Some(sref), Some(kseg_bytes), count, sz)
            }
            None => (None, None, 0, 0),
        };

        // Partition existing pending_gc into due-now vs still-in-grace-period,
        // and schedule superseded objects (old .kseg, compacted WALs, old Manifests) for future GC.
        let grace_ms = (self.cfg.gc_grace_period_secs as i64) * 1000;
        let delete_after_ms = now_ms + grace_ms;
        let mut due_gc_keys: Vec<String> = Vec::new();
        let mut next_pending_gc: Vec<PendingGcObject> = Vec::new();

        for item in &base_manifest.pending_gc {
            if item.delete_after_ms <= now_ms {
                due_gc_keys.push(item.rel_key.clone());
            } else {
                next_pending_gc.push(item.clone());
            }
        }

        if let Some(ref old_seg) = base_manifest.active_segment {
            let rel = StorageClient::segment_rel_key(ns, &old_seg.seg_id);
            if grace_ms == 0 {
                due_gc_keys.push(rel);
            } else {
                next_pending_gc.push(PendingGcObject {
                    rel_key: rel,
                    delete_after_ms,
                });
            }
        }

        for &seq in &uncompacted_seqs {
            let rel = StorageClient::wal_rel_key(ns, seq);
            if grace_ms == 0 {
                due_gc_keys.push(rel);
            } else {
                next_pending_gc.push(PendingGcObject {
                    rel_key: rel,
                    delete_after_ms,
                });
            }
        }

        // Schedule superseded manifest epoch (if it actually existed on storage) for deferred GC.
        if listing.latest_manifest_epoch.is_some() {
            let rel = StorageClient::manifest_epoch_rel_key(ns, base_manifest.epoch);
            if grace_ms == 0 {
                due_gc_keys.push(rel);
            } else {
                next_pending_gc.push(PendingGcObject {
                    rel_key: rel,
                    delete_after_ms,
                });
            }
        }

        let mut next_setsum = base_manifest.compacted_setsum;
        next_setsum.insert(delta_setsum);

        let new_epoch = base_manifest.epoch + 1;
        let next_manifest = Manifest {
            schema_version: base_manifest.schema_version,
            namespace_id: ns.to_string(),
            epoch: new_epoch,
            compacted_wal_seq: target_wal_seq,
            active_segment: new_seg_ref.clone(),
            vector_dim: inferred_dim,
            distance_metric: metric,
            compacted_setsum: next_setsum,
            pending_gc: next_pending_gc,
            created_at_ms: base_manifest.created_at_ms,
            updated_at_ms: now_ms,
        };

        // Atomic CAS commit of `manifests/{new_epoch:012}.json`!
        match commit_next_manifest(&self.storage, ns, &next_manifest, base_manifest.epoch).await {
            Ok(_) => {}
            Err(KallimaError::PreconditionFailed(msg)) => {
                self.compaction_conflicts.fetch_add(1, Ordering::Relaxed);
                // Clean up our orphaned `.kseg` so failed CAS never leaks storage!
                if new_seg_ref.is_some() {
                    let orphan_key = self.storage.segment_key(ns, &new_seg_id);
                    let _ = self.storage.delete_key(&orphan_key).await;
                }
                return Err(KallimaError::PreconditionFailed(msg));
            }
            Err(e) => {
                if new_seg_ref.is_some() {
                    let orphan_key = self.storage.segment_key(ns, &new_seg_id);
                    let _ = self.storage.delete_key(&orphan_key).await;
                }
                return Err(e);
            }
        }

        // Execute due GC deletions ONLY after new Manifest epoch is durably committed!
        let mut gc_deleted = 0usize;
        for rel_key in &due_gc_keys {
            let obj_path = self.storage.key(rel_key);
            if self.storage.delete_key(&obj_path).await.is_ok() {
                gc_deleted += 1;
            }
        }

        // Materialize local segment cache directory and refresh Hot handle if open.
        let opened_base = match (&new_seg_ref, kseg_bytes_opt) {
            (Some(sref), Some(bytes)) => {
                let seg_dir = self.cache.seg_cache_dir(ns, &sref.seg_id);
                unpack_kseg_atomic(&bytes, &seg_dir)?;
                let opened = self
                    .cache
                    .open_local_segment_dir(&sref.seg_id, &seg_dir, sref)?;
                self.cache.prune_local_old_segments(ns, &sref.seg_id);
                Some(Arc::new(opened))
            }
            _ => {
                self.cache.prune_local_old_segments(ns, "__none__");
                None
            }
        };

        // If `ns` is currently Hot, swap in the new base segment while preserving any concurrent
        // WALs (`seq > target_wal_seq`) committed while compaction was running!
        if let Some((handle, _)) = self.cache.get_or_hydrate(ns, false).await? {
            let _wguard = handle.write_lock.lock().await;
            let latest_listing = self.storage.inspect_namespace(ns).await?;
            // Only swap if our epoch is still the latest (or catch up via refresh_if_needed).
            if latest_listing.latest_manifest_epoch == Some(new_epoch) {
                let mut post_delta = DeltaOverlay::new(target_wal_seq);
                let base_docs_ref = opened_base.as_ref().map(|b| &b.docs);
                for &seq in &latest_listing.wal_seqs {
                    if seq > target_wal_seq {
                        if let Some((b, len, crc)) = read_wal_batch(&self.storage, ns, seq).await?
                        {
                            post_delta.apply_wal_batch(&b, len, crc, base_docs_ref);
                        }
                    }
                }
                let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                st.manifest = next_manifest;
                st.base = opened_base;
                st.delta = post_delta;
                st.last_sync_ms = self.clock.now_ms();
            } else {
                drop(_wguard);
                self.cache.refresh_if_needed(&handle, true).await?;
            }
        }

        self.compactions_completed.fetch_add(1, Ordering::Relaxed);
        self.ttl_purged_total
            .fetch_add(ttl_purged_docs as u64, Ordering::Relaxed);

        Ok(CompactionReport {
            performed: true,
            new_epoch,
            compacted_wal_seq: target_wal_seq,
            live_docs: live_count,
            ttl_purged_docs,
            gc_deleted_objects: gc_deleted,
            segment_size_bytes: seg_size,
        })
    }
}

struct ScopedBuildDir {
    path: std::path::PathBuf,
}

impl ScopedBuildDir {
    fn create(path: std::path::PathBuf) -> Result<Self> {
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for ScopedBuildDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
