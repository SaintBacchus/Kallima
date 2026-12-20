use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use ulid::Ulid;

use crate::cache::doc_store::MmapDocStore;
use crate::cache::{NamespaceCacheManager, SegmentNeeds};
use crate::clock::{Clock, SystemClock};
use crate::config::{CompactionConfig, RuntimeConfig};
use crate::error::{KallimaError, Result};
use crate::index::spi::{BuildBudget, EngineRegistry};
use crate::runtime::{
    with_exec_context, ExecutionContext, MemoryManager, MemoryPoolKind, RuntimeExecutor,
};
use crate::storage::del_bitmap::DeletionBitmap;
use crate::storage::kseg::{
    pack_kseg_with_catalog, unpack_kseg_atomic, SegmentMeta, KSEG_SCHEMA_VERSION,
};
use crate::storage::manifest::{
    commit_next_manifest, load_manifest_epoch, Manifest, PendingGcObject, PinnedSnapshot,
    SegmentRef, MANIFEST_SCHEMA_VERSION,
};
use crate::storage::wal::{read_wal_batch, Setsum, WalOp};
pub mod scheduler;

use crate::storage::{with_io_priority, IoPriority, StorageClient};
use crate::types::{Document, VectorRecord};

pub use scheduler::{
    CompactionOutcome, DirtySnapshot, MaintenanceScheduler, SchedulerStats, TickReport,
    LIST_CALLS_PER_ORPHAN_SWEEP, MAX_TRACKED_DIRTY_NAMESPACES, MAX_TRACKED_TOUCHED_NAMESPACES,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactionReport {
    pub performed: bool,
    pub new_epoch: u64,
    pub compacted_wal_seq: u64,
    /// Total live documents across all active LSM segments after compaction.
    pub live_docs: usize,
    pub ttl_purged_docs: usize,
    pub gc_deleted_objects: usize,
    /// Total active `.kseg` size in bytes across all active segments after compaction.
    pub segment_size_bytes: u64,
    /// Exact artifact bytes (`.kseg` + `.del`) uploaded to object storage in this cycle.
    #[serde(default)]
    pub written_bytes: u64,
    #[serde(default)]
    pub segments_before: usize,
    #[serde(default)]
    pub segments_after: usize,
    #[serde(default)]
    pub merged_segments: usize,
    #[serde(default)]
    pub updated_del_bitmaps: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanSweepReport {
    pub namespaces_scanned: usize,
    pub orphan_objects_deleted: usize,
    pub orphan_bytes_reclaimed: u64,
}

struct WorkingSegment {
    seg_ref: SegmentRef,
    docs: MmapDocStore,
    orig_del: DeletionBitmap,
    working_del: DeletionBitmap,
}

/// Layer 4 Bounded Tiered-LSM Compactor & Crash-Orphan Sweeper:
/// - Strictly caps concurrent index builds via `Semaphore` (`concurrency = 1` on 2C2G)
/// - Runs all heavy CPU index/segment builds on the isolated `RuntimeExecutor` Background CPU Pool
/// - Sets `ExecutionContext::bypass_cache = true` so compaction reads never pollute hot caches
/// - Maintains an ordered multi-segment LSM stack (`Manifest.segments`, oldest -> newest)
///   with geometric suffix selection (`max_segments`, `tier_size_ratio`, `< 25%` tombstone threshold)
/// - Emits Roaring-style per-segment deletion bitmaps (`{seg_id}.{del_gen:06}.del`, `KDEL` + CRC32)
///   so small updates, patches, and deletes never rewrite large untouched base `.kseg` files
/// - Commits numbered immutable Manifest (`epoch + 1`) via `PutMode::Create` CAS + commutative `Setsum`
/// - Provides `sweep_namespace_orphans` to reclaim crash-orphaned `.kseg`/`.del` objects safely
pub struct Compactor {
    cfg: CompactionConfig,
    ft_engine_id: String,
    vec_engine_id: String,
    tokenizer_id: String,
    storage: Arc<StorageClient>,
    registry: Arc<EngineRegistry>,
    cache: Arc<NamespaceCacheManager>,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryManager>,
    executor: Arc<RuntimeExecutor>,
    semaphore: Arc<Semaphore>,

    compactions_completed: AtomicU64,
    compaction_conflicts: AtomicU64,
    ttl_purged_total: AtomicU64,
}

impl Compactor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: CompactionConfig,
        ft_engine_id: String,
        vec_engine_id: String,
        tokenizer_id: String,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        cache: Arc<NamespaceCacheManager>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let memory = MemoryManager::new(512 * 1024 * 1024);
        let rt_cfg = RuntimeConfig {
            query_cpu_threads: 1,
            bg_cpu_threads: cfg.concurrency.max(1),
            ..RuntimeConfig::default()
        };
        let executor = Arc::new(RuntimeExecutor::new(&rt_cfg, None).unwrap_or_else(|_| {
            RuntimeExecutor::new(
                &RuntimeConfig {
                    query_cpu_threads: 1,
                    bg_cpu_threads: 1,
                    ..RuntimeConfig::default()
                },
                None,
            )
            .ok()
            .unwrap_or_else(|| unreachable!("failed to create fallback executor"))
        }));
        Self::new_with_runtime(
            cfg,
            ft_engine_id,
            vec_engine_id,
            tokenizer_id,
            storage,
            registry,
            cache,
            clock,
            memory,
            executor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_runtime(
        cfg: CompactionConfig,
        ft_engine_id: String,
        vec_engine_id: String,
        tokenizer_id: String,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        cache: Arc<NamespaceCacheManager>,
        clock: Arc<dyn Clock>,
        memory: Arc<MemoryManager>,
        executor: Arc<RuntimeExecutor>,
    ) -> Self {
        let permits = cfg.concurrency.max(1);
        Self {
            cfg,
            ft_engine_id,
            vec_engine_id,
            tokenizer_id,
            storage,
            registry,
            cache,
            clock,
            memory,
            executor,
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

    /// Runs a single bounded tiered-LSM compaction cycle for `ns`.
    /// Every storage operation issued by the compactor (segment reads, `.kseg`/`.del` uploads,
    /// GC deletes) runs under `IoPriority::Background` and `bypass_cache = true`.
    pub async fn compact_namespace(&self, ns: &str) -> Result<CompactionReport> {
        use tracing::Instrument;
        let span = tracing::info_span!("kallima.compact", ns, force_full = false);
        let ctx = ExecutionContext::background(self.clock.clone());
        with_exec_context(
            ctx,
            with_io_priority(
                IoPriority::Background,
                Box::pin(self.compact_namespace_opts(ns, false)),
            ),
        )
        .instrument(span)
        .await
    }

    /// Forces a major compaction collapsing all LSM segments and deletion bitmaps into a single `.kseg`.
    pub async fn compact_namespace_full(&self, ns: &str) -> Result<CompactionReport> {
        use tracing::Instrument;
        let span = tracing::info_span!("kallima.compact", ns, force_full = true);
        let ctx = ExecutionContext::background(self.clock.clone());
        with_exec_context(
            ctx,
            with_io_priority(
                IoPriority::Background,
                Box::pin(self.compact_namespace_opts(ns, true)),
            ),
        )
        .instrument(span)
        .await
    }

    async fn compact_namespace_opts(&self, ns: &str, force_full: bool) -> Result<CompactionReport> {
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

        let segments_before = base_manifest.segments.len();
        let uncompacted_seqs: Vec<u64> = listing
            .wal_seqs
            .iter()
            .copied()
            .filter(|&s| s > base_manifest.compacted_wal_seq)
            .collect();

        // 1. Open lightweight MmapDocStore metadata (`docs.kcol` via partial Range fetch if cold) +
        //    current DeletionBitmap for each existing segment. Untouched base tiers never download `docs_vec.bin`!
        let mut working_segs = Vec::with_capacity(segments_before);
        for seg_ref in &base_manifest.segments {
            self.cache
                .materialize_segment_components(ns, seg_ref, SegmentNeeds::DOCS_ONLY)
                .await?;
            let seg_dir = self.cache.seg_cache_dir(ns, &seg_ref.seg_id);
            let docs = MmapDocStore::open(&seg_dir)?;
            let (orig_del, _) = self
                .cache
                .load_or_fetch_del_bitmap(ns, &seg_ref.seg_id, seg_ref.del_gen)
                .await?;
            let working_del = orig_del.clone();
            working_segs.push(WorkingSegment {
                seg_ref: seg_ref.clone(),
                docs,
                orig_del,
                working_del,
            });
        }

        // 2. Replay incremental WALs in strict contiguous sequence order and verify commutative Setsum.
        let mut target_wal_seq = base_manifest.compacted_wal_seq;
        let mut delta_setsum = Setsum::default();
        let mut inferred_dim = base_manifest.vector_dim;
        let mut wal_upserts: BTreeMap<String, Document> = BTreeMap::new();
        let mut wal_deletes: HashSet<String> = HashSet::new();

        for (idx, &seq) in uncompacted_seqs.iter().enumerate() {
            let expected_seq = base_manifest.compacted_wal_seq + (idx as u64) + 1;
            if seq != expected_seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "non-contiguous WAL sequence for namespace '{ns}': expected {expected_seq}, found {seq}"
                )));
            }
            let (batch, _, crc) =
                read_wal_batch(&self.storage, ns, seq)
                    .await?
                    .ok_or_else(|| {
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
                        wal_deletes.remove(&document.id);
                        wal_upserts.insert(document.id.clone(), document);
                    }
                    WalOp::Patch { patch } => {
                        if wal_deletes.contains(&patch.id) {
                            continue;
                        }
                        if let Some(doc) = wal_upserts.get_mut(&patch.id) {
                            if doc.is_alive(batch.written_at_ms) {
                                patch.apply_to(doc, batch.written_at_ms);
                            }
                        } else {
                            // Lookup newest unmasked version in existing segments using `orig_del`
                            // and lazily materialize `docs_vec.bin` if needed so patched docs preserve vectors!
                            for wseg in working_segs.iter_mut().rev() {
                                if let Some(meta) = wseg.docs.get_meta(&patch.id) {
                                    if wseg.orig_del.contains(meta.doc_idx) {
                                        continue;
                                    }
                                    if !wseg.docs.has_lossless_vectors() {
                                        self.cache
                                            .materialize_segment_components(
                                                ns,
                                                &wseg.seg_ref,
                                                SegmentNeeds::DOCS_AND_LOSSLESS_VEC,
                                            )
                                            .await?;
                                        let seg_dir =
                                            self.cache.seg_cache_dir(ns, &wseg.seg_ref.seg_id);
                                        wseg.docs = MmapDocStore::open(&seg_dir)?;
                                    }
                                    if let Some(mut doc) =
                                        wseg.docs.load_doc_with_vector_and_catalog(
                                            &patch.id,
                                            true,
                                            Some(&base_manifest.column_catalog),
                                        )?
                                    {
                                        if doc.is_alive(batch.written_at_ms) {
                                            patch.apply_to(&mut doc, batch.written_at_ms);
                                            wal_upserts.insert(doc.id.clone(), doc);
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    WalOp::Delete { id } => {
                        wal_upserts.remove(&id);
                        wal_deletes.insert(id);
                    }
                }
            }
            target_wal_seq = seq;
        }

        // Cross-verify commutative Setsum against Hot DeltaOverlay (when at the exact same epoch & wal_seq)
        // so corrupted or mismatched WAL sets are caught BEFORE scheduling any WAL for GC!
        if !uncompacted_seqs.is_empty() {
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
        }

        // 3. Apply TTL expiration at `now_ms` and propagate WAL shadowing + TTL masks into `working_del`!
        let mut ttl_purged_docs = 0usize;
        let mut wal_expired_ids: Vec<String> = Vec::new();
        wal_upserts.retain(|id, doc| {
            if doc.is_alive(now_ms) {
                true
            } else {
                ttl_purged_docs += 1;
                wal_expired_ids.push(id.clone());
                false
            }
        });

        for id in wal_upserts
            .keys()
            .chain(wal_deletes.iter())
            .chain(wal_expired_ids.iter())
        {
            for wseg in &mut working_segs {
                if let Some(meta) = wseg.docs.get_meta(id) {
                    wseg.working_del.insert(meta.doc_idx);
                }
            }
        }

        for wseg in &mut working_segs {
            let mut expired_indices = Vec::new();
            for (_id, meta) in wseg.docs.iter_meta() {
                if !wseg.working_del.contains(meta.doc_idx)
                    && meta.expires_at_ms.is_some_and(|exp| exp <= now_ms)
                {
                    expired_indices.push(meta.doc_idx);
                }
            }
            for doc_idx in expired_indices {
                if wseg.working_del.insert(doc_idx) {
                    ttl_purged_docs += 1;
                }
            }
        }

        // 4. Compute pinned-snapshot reachability union so no live pinned manifest, `.kseg`,
        //    or `.del` can ever be deleted by GC even when `gc_grace_period_secs == 0`.
        let (pinned_protected, active_pins) =
            collect_pinned_protected_keys(&self.storage, ns, &base_manifest, now_ms).await?;

        // Check No-Op vs Pure Grace-Period GC Fast Path.
        let any_del_changed = working_segs
            .iter()
            .any(|w| w.working_del.len() != w.orig_del.len());
        let engine_changed_any = working_segs.iter().any(|w| {
            w.seg_ref.fulltext_engine != self.ft_engine_id
                || w.seg_ref.vector_engine != self.vec_engine_id
                || w.seg_ref.tokenizer_id != self.tokenizer_id
        });
        let force_merge_needed = force_full
            && (working_segs.len() > 1 || working_segs.iter().any(|w| !w.working_del.is_empty()));
        let has_due_gc = base_manifest
            .pending_gc
            .iter()
            .any(|g| g.delete_after_ms <= now_ms && !pinned_protected.contains(&g.rel_key));

        let needs_data_work = !uncompacted_seqs.is_empty()
            || any_del_changed
            || engine_changed_any
            || force_merge_needed;

        if !needs_data_work && !has_due_gc {
            return Ok(CompactionReport {
                performed: false,
                new_epoch: base_manifest.epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: base_manifest.total_live_docs(),
                segment_size_bytes: base_manifest.total_segment_bytes(),
                segments_before,
                segments_after: segments_before,
                ..CompactionReport::default()
            });
        }

        let cfg_grace_ms = (self.cfg.gc_grace_period_secs as i64).saturating_mul(1000);
        let effective_grace_ms = cfg_grace_ms.max(base_manifest.retention_ms.unwrap_or(0).max(0));
        let delete_after_ms = now_ms.saturating_add(effective_grace_ms);
        let mut due_gc_keys: Vec<String> = Vec::new();
        let mut due_gc_seen: HashSet<String> = HashSet::new();
        let mut next_pending_gc: Vec<PendingGcObject> = Vec::new();
        let mut pending_seen: HashSet<String> = HashSet::new();

        for item in &base_manifest.pending_gc {
            if item.delete_after_ms <= now_ms && !pinned_protected.contains(&item.rel_key) {
                if due_gc_seen.insert(item.rel_key.clone()) {
                    due_gc_keys.push(item.rel_key.clone());
                }
            } else if pending_seen.insert(item.rel_key.clone()) {
                next_pending_gc.push(item.clone());
            }
        }

        let mut schedule_gc = |rel_key: String| {
            if effective_grace_ms == 0 && !pinned_protected.contains(&rel_key) {
                if due_gc_seen.insert(rel_key.clone()) {
                    due_gc_keys.push(rel_key);
                }
            } else if pending_seen.insert(rel_key.clone()) {
                next_pending_gc.push(PendingGcObject {
                    rel_key,
                    delete_after_ms,
                });
            }
        };

        // Pure Grace-Period GC sweep fast path: zero `.kseg` or `.del` build/upload!
        if !needs_data_work {
            if listing.latest_manifest_epoch.is_some() {
                schedule_gc(StorageClient::manifest_epoch_rel_key(
                    ns,
                    base_manifest.epoch,
                ));
            }
            let live_keys = manifest_segment_rel_keys(ns, &base_manifest.segments);
            next_pending_gc.retain(|g| !live_keys.contains(&g.rel_key));
            let new_epoch = base_manifest.epoch + 1;
            let next_manifest = Manifest {
                schema_version: MANIFEST_SCHEMA_VERSION,
                epoch: new_epoch,
                active_segment: None,
                pending_gc: next_pending_gc,
                pinned_snapshots: active_pins,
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
                if pinned_protected.contains(rel_key) || live_keys.contains(rel_key) {
                    continue;
                }
                let obj_path = self.storage.key(rel_key);
                if self.storage.delete_key(&obj_path).await.is_ok() {
                    gc_deleted += 1;
                }
            }
            if let Some(handle) = self.cache.peek_hot(ns) {
                let _wguard = handle.write_lock.lock().await;
                let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                if st.manifest.epoch < new_epoch {
                    st.manifest = next_manifest.clone();
                    st.last_sync_ms = self.clock.now_ms();
                }
            }
            self.compactions_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(CompactionReport {
                performed: true,
                new_epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: next_manifest.total_live_docs(),
                ttl_purged_docs: 0,
                gc_deleted_objects: gc_deleted,
                segment_size_bytes: next_manifest.total_segment_bytes(),
                written_bytes: 0,
                segments_before,
                segments_after: next_manifest.segments.len(),
                merged_segments: 0,
                updated_del_bitmaps: 0,
            });
        }

        // 5. Select Tiered-LSM Suffix Split (`split_idx` in `0..=k`).
        //    Prefix `0..split_idx` keeps its `.kseg` untouched (only receiving tiny `.del` updates if needed);
        //    Suffix `split_idx..k` + `wal_upserts` merges into at most 1 new `.kseg`.
        let k = working_segs.len();
        let rem_live: Vec<usize> = working_segs
            .iter()
            .map(|w| w.seg_ref.doc_count.saturating_sub(w.working_del.len()))
            .collect();
        let max_segs = self.cfg.max_segments.max(1);
        let size_ratio = self.cfg.tier_size_ratio.max(2);

        let split_idx = if force_full {
            0
        } else {
            let mut chosen = 0usize;
            for s in (0..=k).rev() {
                let prefix_valid = (0..s).all(|j| {
                    if rem_live[j] == 0 {
                        // Completely emptied segments will be dropped & scheduled for GC directly!
                        return true;
                    }
                    let w = &working_segs[j];
                    w.seg_ref.fulltext_engine == self.ft_engine_id
                        && w.seg_ref.vector_engine == self.vec_engine_id
                        && w.seg_ref.tokenizer_id == self.tokenizer_id
                        && w.working_del.len().saturating_mul(4) < w.seg_ref.doc_count
                });
                if !prefix_valid {
                    continue;
                }

                let kept_prefix: Vec<usize> = (0..s).filter(|&j| rem_live[j] > 0).collect();
                let merged_est = wal_upserts.len() + (s..k).map(|m| rem_live[m]).sum::<usize>();
                let after_count = kept_prefix.len() + usize::from(merged_est > 0);
                if after_count > max_segs {
                    continue;
                }

                if merged_est > 0 {
                    if let Some(&last_p) = kept_prefix.last() {
                        if rem_live[last_p] < size_ratio.saturating_mul(merged_est) {
                            continue;
                        }
                    }
                }

                chosen = s;
                break;
            }
            chosen
        };

        let merged_segments = k.saturating_sub(split_idx);

        // 6. Stream live unmasked documents ONLY from merged suffix `split_idx..k` + `wal_upserts`.
        //    Untouched prefix segments `0..split_idx` incur ZERO JSON/vector deserialization!
        let merged_est_cap = wal_upserts.len() + (split_idx..k).map(|m| rem_live[m]).sum::<usize>();
        let mut suffix_live_docs: Vec<Document> = Vec::with_capacity(merged_est_cap);
        if split_idx < k {
            let mut seen_suffix_ids: HashSet<String> =
                HashSet::with_capacity(merged_est_cap.saturating_sub(wal_upserts.len()));
            for m in (split_idx..k).rev() {
                if !working_segs[m].docs.has_lossless_vectors() {
                    self.cache
                        .materialize_segment_components(
                            ns,
                            &working_segs[m].seg_ref,
                            SegmentNeeds::DOCS_AND_LOSSLESS_VEC,
                        )
                        .await?;
                    let seg_dir = self
                        .cache
                        .seg_cache_dir(ns, &working_segs[m].seg_ref.seg_id);
                    working_segs[m].docs = MmapDocStore::open(&seg_dir)?;
                }
                let wseg = &working_segs[m];
                for (id, meta) in wseg.docs.iter_meta() {
                    if wseg.working_del.contains(meta.doc_idx) {
                        continue;
                    }
                    if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
                        continue;
                    }
                    if !seen_suffix_ids.insert(id.to_string()) {
                        continue;
                    }
                    if let Some(doc) = wseg.docs.load_doc_with_vector_and_catalog(
                        id,
                        true,
                        Some(&base_manifest.column_catalog),
                    )? {
                        if doc.is_alive(now_ms) {
                            if inferred_dim.is_none() {
                                if let Some(ref v) = doc.vector {
                                    inferred_dim = Some(v.len());
                                }
                            }
                            suffix_live_docs.push(doc);
                        }
                    }
                }
            }
        }
        suffix_live_docs.extend(wal_upserts.into_values());
        suffix_live_docs.sort_by(|a, b| a.id.cmp(&b.id));

        let new_epoch = base_manifest.epoch + 1;
        let mut next_catalog = base_manifest.column_catalog.clone();
        // Adopt any pre-Slice-15 untagged columns from untouched prefix segments before promoting
        // new suffix columns so legacy prefix segments remain bound across subsequent DDL.
        for w in &working_segs[0..split_idx] {
            if let Some(kcol) = w.docs.kcol() {
                for (col_name, col_dt) in kcol.untagged_columns() {
                    if !next_catalog.is_legacy_name_retired(&col_name)
                        && !next_catalog.columns.contains_key(&col_name)
                    {
                        next_catalog.adopt_legacy_column(&col_name, col_dt, new_epoch)?;
                    }
                }
            }
        }
        if let Some(ref schema) = base_manifest.schema {
            next_catalog.sync_schema(schema, new_epoch)?;
        }
        next_catalog.promote_from_docs(&suffix_live_docs, new_epoch)?;

        let new_seg_level: u8 = if split_idx == k {
            0
        } else {
            let max_merged_lvl = (split_idx..k)
                .map(|m| working_segs[m].seg_ref.level)
                .max()
                .unwrap_or(0);
            (max_merged_lvl + 1).min(3)
        };

        // 7. Build new suffix `.kseg` (skipped completely on pure-delete / pure-mask compactions!).
        let new_seg_id = Ulid::new().to_string();
        let metric = base_manifest.distance_metric;
        let build_result = if suffix_live_docs.is_empty() {
            None
        } else {
            let ft_backend = self.registry.get_fulltext(&self.ft_engine_id)?;
            let vec_backend = self.registry.get_vector(&self.vec_engine_id)?;
            let budget = BuildBudget {
                writer_memory_bytes: self.cfg.writer_memory_bytes,
                num_threads: 1,
            };
            let ft_id = self.ft_engine_id.clone();
            let vec_id = self.vec_engine_id.clone();
            let tok_id = self.tokenizer_id.clone();
            let seg_id_clone = new_seg_id.clone();
            let catalog_for_pack = next_catalog.clone();
            let scratch_path = self.cache.tmp_build_dir(&format!("compact_{}", new_seg_id));
            let spill_est = (self.cfg.writer_memory_bytes as u64)
                .min(self.memory.budget_bytes() / 2)
                .max(1024);
            let _spill_res = self
                .memory
                .try_reserve(MemoryPoolKind::CompactionSpill, spill_est)
                .ok();

            let built = self
                .executor
                .spawn_bg_cpu(move || -> Result<(Bytes, u64, usize)> {
                    let tmp = ScopedBuildDir::create(scratch_path)?;
                    let ft_out = tmp.path.join("ft_build.idx");
                    let vec_out = tmp.path.join("vec_build.idx");
                    let kseg_out = tmp.path.join("bundle.kseg");

                    ft_backend.build_with_tokenizer(
                        &suffix_live_docs,
                        &ft_out,
                        &budget,
                        &tok_id,
                    )?;

                    let vector_count = suffix_live_docs
                        .iter()
                        .filter(|d| d.vector.is_some())
                        .count();

                    let vec_path_opt = if vector_count > 0 {
                        let dim = inferred_dim.unwrap_or_else(|| {
                            suffix_live_docs
                                .iter()
                                .find_map(|d| d.vector.as_ref().map(Vec::len))
                                .unwrap_or(0)
                        });
                        let stream_factory =
                            || -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + '_>> {
                                Ok(Box::new(suffix_live_docs.iter().filter_map(|d| {
                                    d.vector.as_ref().map(|v| {
                                        Ok(VectorRecord {
                                            doc_id: d.id.clone(),
                                            vector: v.clone(),
                                        })
                                    })
                                })))
                            };
                        vec_backend.build_streaming(
                            vector_count,
                            dim,
                            metric,
                            &vec_out,
                            &budget,
                            &stream_factory,
                        )?;
                        Some(vec_out.as_path())
                    } else {
                        None
                    };

                    let meta = SegmentMeta {
                        schema_version: KSEG_SCHEMA_VERSION,
                        seg_id: seg_id_clone,
                        fulltext_engine: ft_id,
                        vector_engine: vec_id,
                        tokenizer_id: tok_id,
                        doc_count: suffix_live_docs.len(),
                        vector_count,
                        vector_dim: inferred_dim,
                        distance_metric: metric,
                        wal_seq: target_wal_seq,
                        built_at_ms: now_ms,
                    };

                    let sz = pack_kseg_with_catalog(
                        &meta,
                        &suffix_live_docs,
                        Some(&ft_out),
                        vec_path_opt,
                        &kseg_out,
                        Some(&catalog_for_pack),
                    )?;
                    let raw = fs::read(&kseg_out)?;
                    Ok((Bytes::from(raw), sz, suffix_live_docs.len()))
                })
                .await?;
            Some(built)
        };

        // 8. Upload updated prefix `.del` bitmaps and new suffix `.kseg` BEFORE Manifest CAS!
        //    Track every uploaded relative key so failed uploads or CAS conflicts clean up 100%.
        let mut uploaded_rel_keys: Vec<String> = Vec::new();
        let mut staged_del_caches: Vec<(String, u64, Bytes)> = Vec::new();
        let mut next_segments: Vec<SegmentRef> = Vec::with_capacity(split_idx + 1);
        let mut written_bytes: u64 = 0;
        let mut updated_del_bitmaps: usize = 0;

        let upload_res: Result<Option<(SegmentRef, Bytes)>> = async {
            for j in 0..split_idx {
                let w = &working_segs[j];
                if rem_live[j] == 0 {
                    // Entire prefix segment is now dead: drop it and schedule `.kseg` + old `.del` for GC!
                    schedule_gc(StorageClient::segment_rel_key(ns, &w.seg_ref.seg_id));
                    if w.seg_ref.del_gen > 0 {
                        schedule_gc(StorageClient::del_bitmap_rel_key(
                            ns,
                            &w.seg_ref.seg_id,
                            w.seg_ref.del_gen,
                        ));
                    }
                    continue;
                }

                if w.working_del.len() > w.orig_del.len() {
                    let new_del_gen = w.seg_ref.del_gen + 1;
                    let del_bytes = w.working_del.encode();
                    let rel = StorageClient::del_bitmap_rel_key(ns, &w.seg_ref.seg_id, new_del_gen);
                    let key = self.storage.key(&rel);
                    self.storage.put_create(&key, del_bytes.clone()).await?;
                    uploaded_rel_keys.push(rel);
                    written_bytes += del_bytes.len() as u64;
                    updated_del_bitmaps += 1;
                    staged_del_caches.push((w.seg_ref.seg_id.clone(), new_del_gen, del_bytes));

                    if w.seg_ref.del_gen > 0 {
                        schedule_gc(StorageClient::del_bitmap_rel_key(
                            ns,
                            &w.seg_ref.seg_id,
                            w.seg_ref.del_gen,
                        ));
                    }

                    let mut updated_ref = w.seg_ref.clone();
                    updated_ref.del_gen = new_del_gen;
                    updated_ref.deleted_count = w.working_del.len();
                    next_segments.push(updated_ref);
                } else {
                    next_segments.push(w.seg_ref.clone());
                }
            }

            // Schedule merged suffix segments (`split_idx..k`) and their old `.del` sidecars for GC.
            for seg in &working_segs[split_idx..k] {
                let old_seg = &seg.seg_ref;
                schedule_gc(StorageClient::segment_rel_key(ns, &old_seg.seg_id));
                if old_seg.del_gen > 0 {
                    schedule_gc(StorageClient::del_bitmap_rel_key(
                        ns,
                        &old_seg.seg_id,
                        old_seg.del_gen,
                    ));
                }
            }

            if let Some((kseg_bytes, sz, count)) = build_result {
                let rel = StorageClient::segment_rel_key(ns, &new_seg_id);
                let seg_key = self.storage.key(&rel);
                self.storage
                    .put_create(&seg_key, kseg_bytes.clone())
                    .await?;
                uploaded_rel_keys.push(rel);
                written_bytes += sz;

                let sref = SegmentRef {
                    seg_id: new_seg_id.clone(),
                    fulltext_engine: self.ft_engine_id.clone(),
                    vector_engine: self.vec_engine_id.clone(),
                    tokenizer_id: self.tokenizer_id.clone(),
                    size_bytes: sz,
                    doc_count: count,
                    level: new_seg_level,
                    del_gen: 0,
                    deleted_count: 0,
                };
                next_segments.push(sref.clone());
                Ok(Some((sref, kseg_bytes)))
            } else {
                Ok(None)
            }
        }
        .await;

        let new_kseg_pair = match upload_res {
            Ok(pair) => pair,
            Err(e) => {
                for rel in &uploaded_rel_keys {
                    let _ = self.storage.delete_key(&self.storage.key(rel)).await;
                }
                return Err(e);
            }
        };

        for &seq in &uncompacted_seqs {
            schedule_gc(StorageClient::wal_rel_key(ns, seq));
        }
        if listing.latest_manifest_epoch.is_some() {
            schedule_gc(StorageClient::manifest_epoch_rel_key(
                ns,
                base_manifest.epoch,
            ));
        }

        let mut next_setsum = base_manifest.compacted_setsum;
        next_setsum.insert(delta_setsum);

        let live_keys = manifest_segment_rel_keys(ns, &next_segments);
        next_pending_gc.retain(|g| !live_keys.contains(&g.rel_key));

        let next_manifest = Manifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            namespace_id: ns.to_string(),
            epoch: new_epoch,
            compacted_wal_seq: target_wal_seq,
            segments: next_segments,
            active_segment: None,
            vector_dim: inferred_dim,
            distance_metric: metric,
            compacted_setsum: next_setsum,
            pending_gc: next_pending_gc,
            quota: base_manifest.quota.clone(),
            retention_ms: base_manifest.retention_ms,
            pinned_snapshots: active_pins,
            schema: base_manifest.schema.clone(),
            column_catalog: next_catalog,
            created_at_ms: base_manifest.created_at_ms,
            updated_at_ms: now_ms,
        };

        // 9. Atomic CAS commit of `manifests/{new_epoch:012}.json`!
        match commit_next_manifest(&self.storage, ns, &next_manifest, base_manifest.epoch).await {
            Ok(_) => {}
            Err(KallimaError::PreconditionFailed(msg)) => {
                self.compaction_conflicts.fetch_add(1, Ordering::Relaxed);
                for rel in &uploaded_rel_keys {
                    let _ = self.storage.delete_key(&self.storage.key(rel)).await;
                }
                return Err(KallimaError::PreconditionFailed(msg));
            }
            Err(e) => {
                for rel in &uploaded_rel_keys {
                    let _ = self.storage.delete_key(&self.storage.key(rel)).await;
                }
                return Err(e);
            }
        }

        // Release working segment mmaps before pruning obsolete local segment directories.
        drop(working_segs);

        // 10. Execute due GC deletions ONLY after new Manifest epoch is durably committed,
        //     and NEVER delete anything reachable from active pinned snapshots or `next_manifest`!
        let mut gc_deleted = 0usize;
        for rel_key in &due_gc_keys {
            if pinned_protected.contains(rel_key) || live_keys.contains(rel_key) {
                continue;
            }
            let obj_path = self.storage.key(rel_key);
            if self.storage.delete_key(&obj_path).await.is_ok() {
                gc_deleted += 1;
            }
        }

        // 11. Warm-cache new `.del` bitmaps and unpacked `.kseg` locally, refresh Hot handle (reusing
        //     untouched prefix `Arc<OpenedSegment>` handles!), and prune obsolete local segment dirs.
        for (seg_id, del_gen, del_bytes) in &staged_del_caches {
            self.cache
                .cache_del_bitmap_bytes(ns, seg_id, *del_gen, del_bytes)?;
        }
        if let Some((ref sref, ref kseg_bytes)) = new_kseg_pair {
            let seg_dir = self.cache.seg_cache_dir(ns, &sref.seg_id);
            unpack_kseg_atomic(kseg_bytes, &seg_dir)?;
        }

        if let Some(handle) = self.cache.peek_hot(ns) {
            let _wguard = handle.write_lock.lock().await;
            self.cache.refresh_while_write_locked(&handle).await?;
        }
        self.cache
            .prune_local_old_segments(ns, &next_manifest.segments);

        self.compactions_completed.fetch_add(1, Ordering::Relaxed);
        self.ttl_purged_total
            .fetch_add(ttl_purged_docs as u64, Ordering::Relaxed);

        Ok(CompactionReport {
            performed: true,
            new_epoch,
            compacted_wal_seq: target_wal_seq,
            live_docs: next_manifest.total_live_docs(),
            ttl_purged_docs,
            gc_deleted_objects: gc_deleted,
            segment_size_bytes: next_manifest.total_segment_bytes(),
            written_bytes,
            segments_before,
            segments_after: next_manifest.segments.len(),
            merged_segments,
            updated_del_bitmaps,
        })
    }

    /// Reclaims unreachable crash-orphaned `.kseg` / `.del` / `.wal` / `.json` objects in `ns`
    /// older than `min_age_ms`.
    ///
    /// Ordering safety proof:
    /// 1. Acquires local Compactor semaphore so no local compaction is mid-upload.
    /// 2. Lists candidate objects (`objects`) at $T_1$, then inspects manifests (`listing`) at $T_2 \ge T_1$,
    ///    ensuring any manifest committed before or during the object listing protects all its artifacts.
    /// 3. Unions reachability across the latest Manifest, every grace-period Manifest referenced in
    ///    `latest_manifest.pending_gc`, all their `segments` (`.kseg` + `.del`), all their `pending_gc`
    ///    entries, and all WALs with `seq > min_compacted_wal_seq`.
    pub async fn sweep_namespace_orphans(
        &self,
        ns: &str,
        min_age_ms: i64,
    ) -> Result<OrphanSweepReport> {
        with_io_priority(
            IoPriority::Background,
            self.sweep_namespace_orphans_inner(ns, min_age_ms),
        )
        .await
    }

    async fn sweep_namespace_orphans_inner(
        &self,
        ns: &str,
        min_age_ms: i64,
    ) -> Result<OrphanSweepReport> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| KallimaError::Storage("compactor semaphore closed".into()))?;

        let objects = self.storage.list_ns_object_metas(ns).await?;
        if objects.is_empty() {
            return Ok(OrphanSweepReport {
                namespaces_scanned: 1,
                orphan_objects_deleted: 0,
                orphan_bytes_reclaimed: 0,
            });
        }

        let listing = self.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Ok(OrphanSweepReport {
                namespaces_scanned: 1,
                orphan_objects_deleted: 0,
                orphan_bytes_reclaimed: 0,
            });
        }

        let ref_now_ms = SystemClock.now_ms().max(self.clock.now_ms());
        let mut reachable: HashSet<String> = HashSet::new();
        reachable.insert(format!("ns/{ns}/tombstone.json"));

        let wal_prefix = format!("ns/{ns}/wal/");

        if let Some(latest_ep) = listing.latest_manifest_epoch {
            let Some(latest_m) = load_manifest_epoch(&self.storage, ns, latest_ep).await? else {
                // Concurrent modification removed latest_ep; skip safely without deleting anything.
                return Ok(OrphanSweepReport {
                    namespaces_scanned: 1,
                    orphan_objects_deleted: 0,
                    orphan_bytes_reclaimed: 0,
                });
            };

            let mut active_manifests = vec![latest_m];
            let manifest_prefix = format!("ns/{ns}/manifests/");
            let grace_epochs: Vec<u64> = active_manifests[0]
                .pending_gc
                .iter()
                .filter_map(|g| {
                    g.rel_key
                        .strip_prefix(&manifest_prefix)
                        .and_then(|s| s.strip_suffix(".json"))
                        .and_then(|stem| stem.parse::<u64>().ok())
                })
                .collect();

            for ep in grace_epochs {
                if let Some(m) = load_manifest_epoch(&self.storage, ns, ep).await? {
                    active_manifests.push(m);
                }
            }

            let min_compacted_wal = active_manifests
                .iter()
                .map(|m| m.compacted_wal_seq)
                .min()
                .unwrap_or(0);

            let (pinned_keys, _) = collect_pinned_protected_keys(
                &self.storage,
                ns,
                &active_manifests[0],
                self.clock.now_ms(),
            )
            .await?;
            reachable.extend(pinned_keys);

            for m in &active_manifests {
                reachable.insert(StorageClient::manifest_epoch_rel_key(ns, m.epoch));
                for s in &m.segments {
                    reachable.insert(StorageClient::segment_rel_key(ns, &s.seg_id));
                    if s.del_gen > 0 {
                        reachable
                            .insert(StorageClient::del_bitmap_rel_key(ns, &s.seg_id, s.del_gen));
                    }
                }
                for g in &m.pending_gc {
                    reachable.insert(g.rel_key.clone());
                }
            }

            for obj in &objects {
                if let Some(w_name) = obj.rel_key.strip_prefix(&wal_prefix) {
                    if let Some(stem) = w_name.strip_suffix(".wal") {
                        if let Ok(seq) = stem.parse::<u64>() {
                            if seq > min_compacted_wal {
                                reachable.insert(obj.rel_key.clone());
                            }
                        }
                    }
                }
            }
        } else {
            // No manifest committed yet: protect ALL WAL files; only unreferenced `segments/*` can be crash orphans.
            for obj in &objects {
                if obj.rel_key.starts_with(&wal_prefix) {
                    reachable.insert(obj.rel_key.clone());
                }
            }
        }

        let mut deleted = 0usize;
        let mut reclaimed = 0u64;

        for obj in &objects {
            if reachable.contains(&obj.rel_key) {
                continue;
            }
            let age_ok =
                min_age_ms <= 0 || ref_now_ms.saturating_sub(obj.last_modified_ms) >= min_age_ms;
            if !age_ok {
                continue;
            }
            self.storage.delete_key(&obj.location).await?;
            deleted += 1;
            reclaimed += obj.size_bytes;
        }

        Ok(OrphanSweepReport {
            namespaces_scanned: 1,
            orphan_objects_deleted: deleted,
            orphan_bytes_reclaimed: reclaimed,
        })
    }
}

/// Collects relative storage keys for every `.kseg` and active `.del` bitmap in `segments`.
pub(crate) fn manifest_segment_rel_keys(ns: &str, segments: &[SegmentRef]) -> HashSet<String> {
    let mut keys = HashSet::with_capacity(segments.len() * 2);
    for s in segments {
        keys.insert(StorageClient::segment_rel_key(ns, &s.seg_id));
        if s.del_gen > 0 {
            keys.insert(StorageClient::del_bitmap_rel_key(ns, &s.seg_id, s.del_gen));
        }
    }
    keys
}

/// Computes the exact reachability proof union across all unexpired `pinned_snapshots` in `manifest`,
/// returning `(protected_rel_keys, active_pinned_snapshots)`.
pub(crate) async fn collect_pinned_protected_keys(
    storage: &StorageClient,
    ns: &str,
    manifest: &Manifest,
    now_ms: i64,
) -> Result<(HashSet<String>, BTreeMap<String, PinnedSnapshot>)> {
    let mut protected = HashSet::new();
    let mut active_pins = BTreeMap::new();
    let mut visited_epochs = HashSet::new();

    for (name, snap) in &manifest.pinned_snapshots {
        if !snap.is_active(now_ms) {
            continue;
        }
        active_pins.insert(name.clone(), snap.clone());
        protected.insert(StorageClient::manifest_epoch_rel_key(ns, snap.epoch));
        if !visited_epochs.insert(snap.epoch) {
            continue;
        }
        if snap.epoch == manifest.epoch {
            protected.extend(manifest_segment_rel_keys(ns, &manifest.segments));
        } else if let Some(pinned_m) = load_manifest_epoch(storage, ns, snap.epoch).await? {
            protected.extend(manifest_segment_rel_keys(ns, &pinned_m.segments));
        }
    }
    Ok((protected, active_pins))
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
