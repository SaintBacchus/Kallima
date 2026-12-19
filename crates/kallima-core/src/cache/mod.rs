pub mod delta;
pub mod doc_store;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use serde::{Deserialize, Serialize};
use ulid::Ulid;

use crate::cache::delta::DeltaOverlay;
use crate::cache::doc_store::{DocMetaSlot, MmapDocStore};
use crate::clock::Clock;
use crate::config::CacheConfig;
use crate::error::{KallimaError, Result};
use crate::index::spi::{EngineRegistry, FullTextReader, VectorReader};
use crate::storage::del_bitmap::DeletionBitmap;
use crate::storage::kseg::{
    dir_size_bytes, ft_artifact_path, unpack_kseg_atomic, vec_artifact_path, SEG_META_FILE,
};
use crate::storage::manifest::{load_manifest_epoch, Manifest, SegmentRef};
use crate::storage::wal::read_wal_batch;
use crate::storage::StorageClient;
use crate::types::Document;

/// Cache tier hit classification returned with query responses and metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    /// Served directly from in-memory open readers.
    Hot,
    /// Readers reopened from local NVMe/disk cache without downloading `.kseg`.
    Warm,
    /// Hydrated from object storage (`manifest` + `.kseg` + WALs).
    Cold,
}

/// Read-only opened handles for an immutable `.kseg` unpacked on local disk.
pub struct OpenedSegment {
    pub seg_id: String,
    pub seg_dir: PathBuf,
    pub docs: MmapDocStore,
    pub ft_reader: Option<Box<dyn FullTextReader>>,
    pub vec_reader: Option<Box<dyn VectorReader>>,
}

/// Pairs an immutable `Arc<OpenedSegment>` with its active deletion-bitmap generation (`del_gen`).
/// When a compaction updates `.del` without rewriting `.kseg`, `reader` is reused in-place with zero mmap churn!
#[derive(Clone)]
pub struct ActiveSegment {
    pub reader: Arc<OpenedSegment>,
    pub del_gen: u64,
    pub del_bitmap: Arc<DeletionBitmap>,
}

impl ActiveSegment {
    #[inline]
    pub fn is_idx_deleted(&self, doc_idx: u32) -> bool {
        self.del_bitmap.contains(doc_idx)
    }

    #[inline]
    pub fn is_doc_deleted(&self, doc_id: &str) -> bool {
        self.reader
            .docs
            .get_meta(doc_id)
            .is_some_and(|m| self.del_bitmap.contains(m.doc_idx))
    }

    /// Returns true if `doc_id` exists in this segment and is not masked by `del_bitmap`.
    #[inline]
    pub fn has_live_id_unexpired_unchecked(&self, doc_id: &str) -> bool {
        self.reader
            .docs
            .get_meta(doc_id)
            .is_some_and(|m| !self.del_bitmap.contains(m.doc_idx))
    }

    /// Returns `DocMetaSlot` iff `doc_id` is in this segment, NOT masked by `del_bitmap`, and alive at `now_ms`.
    #[inline]
    pub fn get_live_meta(&self, doc_id: &str, now_ms: i64) -> Option<DocMetaSlot> {
        let meta = self.reader.docs.get_meta(doc_id)?;
        if self.del_bitmap.contains(meta.doc_idx) {
            return None;
        }
        if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
            return None;
        }
        Some(meta)
    }

    pub fn load_live_doc(
        &self,
        doc_id: &str,
        include_vector: bool,
        now_ms: i64,
    ) -> Result<Option<Document>> {
        if self.get_live_meta(doc_id, now_ms).is_none() {
            return Ok(None);
        }
        self.reader.docs.load_doc_with_vector(doc_id, include_vector)
    }
}

/// Mutable state inside a Hot Namespace protected by a fast `std::sync::RwLock`.
pub struct NamespaceState {
    pub manifest: Manifest,
    /// Ordered OLDEST -> NEWEST (`segments.iter().rev()` visits NEWEST -> OLDEST).
    pub segments: Vec<ActiveSegment>,
    pub delta: DeltaOverlay,
    pub last_sync_ms: i64,
}

/// Active Hot Namespace handle cached in RAM.
pub struct HotNamespace {
    pub namespace_id: String,
    /// Per-namespace async write/compaction mutex so local concurrent writers serialize cleanly.
    pub write_lock: tokio::sync::Mutex<()>,
    pub state: RwLock<NamespaceState>,
    pub last_access_ms: AtomicI64,
    /// Set once `delete_namespace` acquires `write_lock` so in-flight writers abort immediately.
    pub deleted: AtomicBool,
}

impl HotNamespace {
    pub fn touch(&self, now_ms: i64) {
        self.last_access_ms.store(now_ms, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
struct DiskCacheEntry {
    size_bytes: u64,
    last_access_ms: i64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CacheMetrics {
    pub hot_namespaces: usize,
    pub warm_namespaces: usize,
    pub disk_cache_bytes: u64,
    pub delta_heap_bytes: u64,
    pub hits_hot: u64,
    pub hits_warm: u64,
    pub hits_cold: u64,
    pub hot_evictions: u64,
    pub disk_evictions: u64,
}

/// Layer 3 Scale-to-Zero Cache & Namespace Lifecycle Manager:
/// - Dormant namespaces consume **0 bytes** in RAM and **0 bytes** on local disk
/// - Cancellation-safe Per-Namespace Single-Flight prevents cold-start stampedes
/// - Hot Handle LRU bounds open readers (`max_hot_namespaces`, default 64 on 2C2G)
/// - Local Disk LRU bounds unpacked segment directories (`max_disk_bytes`, default 2 GiB on 2C2G)
pub struct NamespaceCacheManager {
    cfg: CacheConfig,
    storage: Arc<StorageClient>,
    registry: Arc<EngineRegistry>,
    clock: Arc<dyn Clock>,

    hot: Mutex<HashMap<String, Arc<HotNamespace>>>,
    inflight: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
    disk_lru: Mutex<HashMap<String, DiskCacheEntry>>,

    hits_hot: AtomicU64,
    hits_warm: AtomicU64,
    hits_cold: AtomicU64,
    hot_evictions: AtomicU64,
    disk_evictions: AtomicU64,
}

impl NamespaceCacheManager {
    pub fn new(
        cfg: CacheConfig,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        fs::create_dir_all(&cfg.dir)?;
        let mgr = Self {
            cfg,
            storage,
            registry,
            clock,
            hot: Mutex::new(HashMap::new()),
            inflight: Mutex::new(HashMap::new()),
            disk_lru: Mutex::new(HashMap::new()),
            hits_hot: AtomicU64::new(0),
            hits_warm: AtomicU64::new(0),
            hits_cold: AtomicU64::new(0),
            hot_evictions: AtomicU64::new(0),
            disk_evictions: AtomicU64::new(0),
        };
        mgr.scan_existing_disk_cache();
        Ok(mgr)
    }

    /// Scans `{cache.dir}/ns/` on startup so pre-existing unpacked segments enter Warm Disk LRU.
    fn scan_existing_disk_cache(&self) {
        let ns_root = self.cfg.dir.join("ns");
        let Ok(entries) = fs::read_dir(&ns_root) else {
            return;
        };
        let now = self.clock.now_ms();
        let mut disk = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner());
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Some(ns) = path.file_name().and_then(|s| s.to_str()) {
                    let sz = dir_size_bytes(&path);
                    if sz > 0 {
                        disk.insert(
                            ns.to_string(),
                            DiskCacheEntry {
                                size_bytes: sz,
                                last_access_ms: now,
                            },
                        );
                    }
                }
            }
        }
    }

    pub fn ns_cache_dir(&self, ns: &str) -> PathBuf {
        self.cfg.dir.join("ns").join(ns)
    }

    pub fn seg_cache_dir(&self, ns: &str, seg_id: &str) -> PathBuf {
        self.ns_cache_dir(ns).join(format!("seg_{seg_id}"))
    }

    pub fn del_cache_path(&self, ns: &str, seg_id: &str, del_gen: u64) -> PathBuf {
        self.ns_cache_dir(ns)
            .join(format!("del_{seg_id}_{del_gen:06}.bin"))
    }

    pub fn tmp_build_dir(&self, tag: &str) -> PathBuf {
        self.cfg.dir.join(".tmp").join(tag)
    }

    /// Returns `(total_delta_heap_bytes, heaviest_uncompacted_ns)` across all currently Hot namespaces.
    pub fn delta_memory_snapshot(&self) -> (usize, Option<(String, usize)>) {
        let handles: Vec<(String, Arc<HotNamespace>)> = {
            let hot = self.hot.lock().unwrap_or_else(|e| e.into_inner());
            hot.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let mut total = 0usize;
        let mut heaviest: Option<(String, usize)> = None;
        for (ns, h) in handles {
            let st = h.state.read().unwrap_or_else(|e| e.into_inner());
            let bytes = st.delta.estimated_heap_bytes;
            total = total.saturating_add(bytes);
            if st.delta.uncompacted_wal_count > 0 && bytes > 0 {
                if heaviest.as_ref().is_none_or(|(_, best)| bytes > *best) {
                    heaviest = Some((ns, bytes));
                }
            }
        }
        (total, heaviest)
    }

    pub fn metrics(&self) -> CacheMetrics {
        let (delta_heap_bytes, _) = self.delta_memory_snapshot();
        let disk = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner());
        let total_disk: u64 = disk.values().map(|e| e.size_bytes).sum();
        let hot_guard = self.hot.lock().unwrap_or_else(|e| e.into_inner());
        let hot_len = hot_guard.len();
        let warm_count = disk
            .keys()
            .filter(|ns| !hot_guard.contains_key(*ns))
            .count();
        drop(hot_guard);

        CacheMetrics {
            hot_namespaces: hot_len,
            warm_namespaces: warm_count,
            disk_cache_bytes: total_disk,
            delta_heap_bytes: delta_heap_bytes as u64,
            hits_hot: self.hits_hot.load(Ordering::Relaxed),
            hits_warm: self.hits_warm.load(Ordering::Relaxed),
            hits_cold: self.hits_cold.load(Ordering::Relaxed),
            hot_evictions: self.hot_evictions.load(Ordering::Relaxed),
            disk_evictions: self.disk_evictions.load(Ordering::Relaxed),
        }
    }

    /// Looks up or hydrates a namespace using per-namespace Single-Flight locking.
    /// Returns `Ok(None)` if `create_if_missing == false` and the namespace does not exist.
    pub async fn get_or_hydrate(
        &self,
        ns: &str,
        create_if_missing: bool,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        let now = self.clock.now_ms();

        // 1. Fast in-memory Hot path (zero async lock contention).
        if let Some(handle) = self.hot.lock().unwrap_or_else(|e| e.into_inner()).get(ns).cloned() {
            handle.touch(now);
            self.touch_disk_lru(ns, now);
            self.hits_hot.fetch_add(1, Ordering::Relaxed);
            return Ok(Some((handle, CacheStatus::Hot)));
        }

        // 2. Acquire per-namespace Single-Flight hydration mutex.
        let flight_lock = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, w| w.strong_count() > 0);
            if let Some(existing) = map.get(ns).and_then(Weak::upgrade) {
                existing
            } else {
                let lock = Arc::new(tokio::sync::Mutex::new(()));
                map.insert(ns.to_string(), Arc::downgrade(&lock));
                lock
            }
        };

        let _guard = flight_lock.lock().await;

        // 3. Double-check `hot` map: if an earlier waiter in the same Single-Flight cohort
        //    already hydrated the namespace, share it with zero object-store traffic!
        let now = self.clock.now_ms();
        if let Some(handle) = self.hot.lock().unwrap_or_else(|e| e.into_inner()).get(ns).cloned() {
            handle.touch(now);
            self.touch_disk_lru(ns, now);
            self.hits_hot.fetch_add(1, Ordering::Relaxed);
            return Ok(Some((handle, CacheStatus::Hot)));
        }

        // 4. Inspect remote namespace state in a SINGLE `LIST` call.
        let listing = self.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }

        if listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty() {
            if !create_if_missing {
                return Ok(None);
            }
            let manifest = Manifest::new_empty(ns, now);
            let handle = Arc::new(HotNamespace {
                namespace_id: ns.to_string(),
                write_lock: tokio::sync::Mutex::new(()),
                state: RwLock::new(NamespaceState {
                    manifest,
                    segments: Vec::new(),
                    delta: DeltaOverlay::new(0),
                    last_sync_ms: now,
                }),
                last_access_ms: AtomicI64::new(now),
                deleted: AtomicBool::new(false),
            });
            self.insert_hot_with_lru(ns, handle.clone());
            self.hits_cold.fetch_add(1, Ordering::Relaxed);
            return Ok(Some((handle, CacheStatus::Cold)));
        }

        // 5. Load latest manifest (or synthesize epoch 0 if only WALs exist prior to manifest creation).
        let mut manifest = match listing.latest_manifest_epoch {
            Some(ep) => load_manifest_epoch(&self.storage, ns, ep)
                .await?
                .unwrap_or_else(|| Manifest::new_empty(ns, now)),
            None => Manifest::new_empty(ns, now),
        };

        // 6. Open all LSM segments in order (oldest -> newest).
        //    Tier is `Warm` iff there is at least 1 segment and ALL segments + `.del` bitmaps were cached locally.
        let (segments, all_warm) = self.open_manifest_segments(ns, &manifest.segments, &[]).await?;
        let tier = if !segments.is_empty() && all_warm {
            CacheStatus::Warm
        } else {
            CacheStatus::Cold
        };

        // 7. Replay uncompacted WALs (`seq > manifest.compacted_wal_seq`).
        let mut delta = DeltaOverlay::new(manifest.compacted_wal_seq);
        for &seq in &listing.wal_seqs {
            if seq > manifest.compacted_wal_seq {
                if let Some((batch, len, crc)) = read_wal_batch(&self.storage, ns, seq).await? {
                    delta.apply_wal_batch(&batch, len, crc, &segments);
                }
            }
        }
        if manifest.vector_dim.is_none() {
            manifest.vector_dim = delta
                .upserts
                .values()
                .find_map(|d| d.vector.as_ref().map(Vec::len));
        }

        match tier {
            CacheStatus::Warm => {
                self.hits_warm.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.hits_cold.fetch_add(1, Ordering::Relaxed);
            }
        }

        let handle = Arc::new(HotNamespace {
            namespace_id: ns.to_string(),
            write_lock: tokio::sync::Mutex::new(()),
            state: RwLock::new(NamespaceState {
                manifest,
                segments,
                delta,
                last_sync_ms: now,
            }),
            last_access_ms: AtomicI64::new(now),
            deleted: AtomicBool::new(false),
        });

        self.insert_hot_with_lru(ns, handle.clone());
        Ok(Some((handle, tier)))
    }

    /// Returns the currently Hot handle for `ns` without hydrating or altering LRU state.
    pub fn peek_hot(&self, ns: &str) -> Option<Arc<HotNamespace>> {
        self.hot.lock().unwrap_or_else(|e| e.into_inner()).get(ns).cloned()
    }

    /// Synchronizes an already-Hot namespace against remote object storage when Strong consistency
    /// is requested (or when the Eventual consistency window expires).
    pub async fn refresh_if_needed(&self, handle: &HotNamespace, strong: bool) -> Result<()> {
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(handle.namespace_id.clone()));
        }
        let now = self.clock.now_ms();
        if !strong {
            let last_sync = handle.state.read().unwrap_or_else(|e| e.into_inner()).last_sync_ms;
            if now - last_sync <= self.cfg.eventual_window_ms {
                return Ok(());
            }
        }

        let ns = &handle.namespace_id;
        let pre_listing = self.storage.inspect_namespace(ns).await?;
        if pre_listing.has_tombstone {
            self.purge_local(ns);
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }

        let (pre_epoch, pre_wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.manifest.epoch, st.delta.latest_wal_seq)
        };

        let remote_epoch = pre_listing.latest_manifest_epoch;
        let remote_max_wal = pre_listing.wal_seqs.last().copied().unwrap_or(0);

        if remote_epoch.unwrap_or(0) <= pre_epoch && remote_max_wal <= pre_wal_seq {
            handle.state.write().unwrap_or_else(|e| e.into_inner()).last_sync_ms = now;
            return Ok(());
        }

        let _wguard = handle.write_lock.lock().await;
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let (locked_epoch, locked_wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.manifest.epoch, st.delta.latest_wal_seq)
        };
        let listing = if locked_epoch != pre_epoch || locked_wal_seq != pre_wal_seq {
            self.storage.inspect_namespace(ns).await?
        } else {
            pre_listing
        };
        self.apply_remote_listing_locked(handle, listing).await
    }

    pub async fn refresh_while_write_locked(&self, handle: &HotNamespace) -> Result<()> {
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(handle.namespace_id.clone()));
        }
        let listing = self.storage.inspect_namespace(&handle.namespace_id).await?;
        self.apply_remote_listing_locked(handle, listing).await
    }

    async fn apply_remote_listing_locked(
        &self,
        handle: &HotNamespace,
        listing: crate::storage::NamespaceRemoteListing,
    ) -> Result<()> {
        let now = self.clock.now_ms();
        let ns = &handle.namespace_id;
        if listing.has_tombstone {
            handle.deleted.store(true, Ordering::Release);
            self.purge_local(ns);
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }

        let (cur_epoch, cur_wal_seq, prev_segments) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.manifest.epoch, st.delta.latest_wal_seq, st.segments.clone())
        };

        let remote_epoch = listing.latest_manifest_epoch;
        let remote_max_wal = listing.wal_seqs.last().copied().unwrap_or(0);

        if remote_epoch.unwrap_or(0) <= cur_epoch && remote_max_wal <= cur_wal_seq {
            handle.state.write().unwrap_or_else(|e| e.into_inner()).last_sync_ms = now;
            return Ok(());
        }

        if let Some(ep) = remote_epoch {
            if ep > cur_epoch {
                if let Some(new_manifest) = load_manifest_epoch(&self.storage, ns, ep).await? {
                    let (new_segments, _) = self
                        .open_manifest_segments(ns, &new_manifest.segments, &prev_segments)
                        .await?;
                    self.prune_local_old_segments(ns, &new_manifest.segments);

                    let mut new_delta = DeltaOverlay::new(new_manifest.compacted_wal_seq);
                    for &seq in &listing.wal_seqs {
                        if seq > new_manifest.compacted_wal_seq {
                            if let Some((batch, len, crc)) =
                                read_wal_batch(&self.storage, ns, seq).await?
                            {
                                new_delta.apply_wal_batch(&batch, len, crc, &new_segments);
                            }
                        }
                    }
                    let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                    st.manifest = new_manifest;
                    st.segments = new_segments;
                    st.delta = new_delta;
                    st.last_sync_ms = now;
                    return Ok(());
                }
            }
        }

        let mut new_batches = Vec::new();
        for &seq in &listing.wal_seqs {
            if seq > cur_wal_seq {
                if let Some(item) = read_wal_batch(&self.storage, ns, seq).await? {
                    new_batches.push(item);
                }
            }
        }
        {
            let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
            let segs_clone = st.segments.clone();
            for (batch, len, crc) in new_batches {
                st.delta.apply_wal_batch(&batch, len, crc, &segs_clone);
            }
            st.last_sync_ms = now;
        }
        Ok(())
    }

    /// Opens an ordered list of `SegmentRef`s, reusing any already-open `Arc<OpenedSegment>` from `reuse_pool`
    /// so untouched base tiers incur **zero reader reopen or mmap churn** across L0 flushes!
    pub async fn open_manifest_segments(
        &self,
        ns: &str,
        seg_refs: &[SegmentRef],
        reuse_pool: &[ActiveSegment],
    ) -> Result<(Vec<ActiveSegment>, bool)> {
        let mut out = Vec::with_capacity(seg_refs.len());
        let mut all_warm = true;

        for seg_ref in seg_refs {
            let (reader_arc, seg_warm) = if let Some(prev) = reuse_pool
                .iter()
                .find(|a| a.reader.seg_id == seg_ref.seg_id)
            {
                (prev.reader.clone(), true)
            } else {
                let (opened, w) = self.load_or_open_segment(ns, seg_ref).await?;
                (Arc::new(opened), w)
            };

            let (del_arc, del_warm) = if seg_ref.del_gen == 0 {
                (Arc::new(DeletionBitmap::new()), true)
            } else if let Some(prev) = reuse_pool
                .iter()
                .find(|a| a.reader.seg_id == seg_ref.seg_id && a.del_gen == seg_ref.del_gen)
            {
                (prev.del_bitmap.clone(), true)
            } else {
                let (bm, w) = self
                    .load_or_fetch_del_bitmap(ns, &seg_ref.seg_id, seg_ref.del_gen)
                    .await?;
                (Arc::new(bm), w)
            };

            if !seg_warm || !del_warm {
                all_warm = false;
            }
            out.push(ActiveSegment {
                reader: reader_arc,
                del_gen: seg_ref.del_gen,
                del_bitmap: del_arc,
            });
        }
        self.record_disk_usage(ns);
        Ok((out, all_warm))
    }

    /// Loads or downloads an immutable `.del` deletion bitmap (`{seg_id}.{del_gen:06}.del`).
    pub async fn load_or_fetch_del_bitmap(
        &self,
        ns: &str,
        seg_id: &str,
        del_gen: u64,
    ) -> Result<(DeletionBitmap, bool)> {
        if del_gen == 0 {
            return Ok((DeletionBitmap::new(), true));
        }
        let local_path = self.del_cache_path(ns, seg_id, del_gen);
        if local_path.exists() {
            let raw = fs::read(&local_path)?;
            let bm = DeletionBitmap::decode(&raw)?;
            return Ok((bm, true));
        }

        let key = self.storage.del_bitmap_key(ns, seg_id, del_gen);
        let bytes = self.storage.get_bytes(&key).await?.ok_or_else(|| {
            KallimaError::CorruptArtifact(format!(
                "missing deletion bitmap {} for namespace {ns}",
                key
            ))
        })?;
        let bm = DeletionBitmap::decode(&bytes)?;
        self.cache_del_bitmap_bytes(ns, seg_id, del_gen, &bytes)?;
        Ok((bm, false))
    }

    /// Atomically writes raw `.del` bytes into local NVMe cache.
    pub fn cache_del_bitmap_bytes(
        &self,
        ns: &str,
        seg_id: &str,
        del_gen: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let local_path = self.del_cache_path(ns, seg_id, del_gen);
        if let Some(parent) = local_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = local_path.with_file_name(format!(
            ".tmp_del_{seg_id}_{del_gen:06}_{}",
            Ulid::new()
        ));
        fs::write(&tmp, bytes)?;
        let _ = fs::rename(&tmp, &local_path);
        let _ = fs::remove_file(&tmp);
        Ok(())
    }

    /// Materializes and opens an immutable `.kseg` (from local disk if Warm, else downloads from object store).
    pub async fn load_or_open_segment(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
    ) -> Result<(OpenedSegment, bool)> {
        let seg_dir = self.seg_cache_dir(ns, &seg_ref.seg_id);
        let is_warm = seg_dir.join(SEG_META_FILE).exists();

        if !is_warm {
            let key = self.storage.segment_key(ns, &seg_ref.seg_id);
            let bytes = self.storage.get_bytes(&key).await?.ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing segment object {} for namespace {ns}",
                    key
                ))
            })?;
            unpack_kseg_atomic(&bytes, &seg_dir)?;
        }

        let opened = self.open_local_segment_dir(&seg_ref.seg_id, &seg_dir, seg_ref)?;
        self.record_disk_usage(ns);
        Ok((opened, is_warm))
    }

    pub fn open_local_segment_dir(
        &self,
        seg_id: &str,
        seg_dir: &Path,
        seg_ref: &SegmentRef,
    ) -> Result<OpenedSegment> {
        let docs = MmapDocStore::open(seg_dir)?;

        let ft_path = ft_artifact_path(seg_dir);
        let ft_reader = if ft_path.exists() {
            let backend = self.registry.get_fulltext(&seg_ref.fulltext_engine)?;
            Some(backend.open(&ft_path)?)
        } else {
            None
        };

        let vec_path = vec_artifact_path(seg_dir);
        let vec_reader = if vec_path.exists() {
            let backend = self.registry.get_vector(&seg_ref.vector_engine)?;
            Some(backend.open(&vec_path)?)
        } else {
            None
        };

        Ok(OpenedSegment {
            seg_id: seg_id.to_string(),
            seg_dir: seg_dir.to_path_buf(),
            docs,
            ft_reader,
            vec_reader,
        })
    }

    fn insert_hot_with_lru(&self, ns: &str, handle: Arc<HotNamespace>) {
        let mut hot = self.hot.lock().unwrap_or_else(|e| e.into_inner());
        hot.insert(ns.to_string(), handle);

        let cap = self.cfg.max_hot_namespaces.max(1);
        while hot.len() > cap {
            let victim = hot
                .iter()
                .filter(|(k, _)| k.as_str() != ns)
                .min_by_key(|(_, h)| h.last_access_ms.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            if let Some(v) = victim {
                hot.remove(&v);
                self.hot_evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }

    pub fn evict_idle_hot(&self) -> usize {
        let now = self.clock.now_ms();
        let idle_ms = (self.cfg.idle_unload_secs as i64) * 1000;
        let mut hot = self.hot.lock().unwrap_or_else(|e| e.into_inner());
        let victims: Vec<String> = hot
            .iter()
            .filter(|(_, h)| now - h.last_access_ms.load(Ordering::Relaxed) >= idle_ms)
            .map(|(k, _)| k.clone())
            .collect();
        let count = victims.len();
        for v in victims {
            hot.remove(&v);
            self.hot_evictions.fetch_add(1, Ordering::Relaxed);
        }
        count
    }

    pub fn unload_all_hot(&self) -> usize {
        let mut hot = self.hot.lock().unwrap_or_else(|e| e.into_inner());
        let count = hot.len();
        hot.clear();
        self.hot_evictions
            .fetch_add(count as u64, Ordering::Relaxed);
        count
    }

    fn touch_disk_lru(&self, ns: &str, now_ms: i64) {
        if let Some(entry) = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner()).get_mut(ns) {
            entry.last_access_ms = now_ms;
        }
    }

    pub fn record_disk_usage(&self, ns: &str) {
        let ns_dir = self.ns_cache_dir(ns);
        let sz = dir_size_bytes(&ns_dir);
        let now = self.clock.now_ms();
        {
            let mut disk = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner());
            if sz > 0 {
                disk.insert(
                    ns.to_string(),
                    DiskCacheEntry {
                        size_bytes: sz,
                        last_access_ms: now,
                    },
                );
            } else {
                disk.remove(ns);
            }
        }
        self.enforce_disk_budget(Some(ns));
    }

    /// Cleans up obsolete unpacked `seg_*` directories and old `del_*` bitmap files under `{cache.dir}/ns/{ns}/`.
    pub fn prune_local_old_segments(&self, ns: &str, keep_segs: &[SegmentRef]) {
        let ns_dir = self.ns_cache_dir(ns);
        let keep_dirs: HashSet<String> = keep_segs
            .iter()
            .map(|s| format!("seg_{}", s.seg_id))
            .collect();
        let keep_dels: HashSet<String> = keep_segs
            .iter()
            .filter(|s| s.del_gen > 0)
            .map(|s| format!("del_{}_{:06}.bin", s.seg_id, s.del_gen))
            .collect();

        if let Ok(entries) = fs::read_dir(&ns_dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.starts_with("seg_") && !keep_dirs.contains(name) {
                        let _ = fs::remove_dir_all(entry.path());
                    } else if name.starts_with("del_") && !keep_dels.contains(name) {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
        }
        self.record_disk_usage(ns);
    }

    pub fn enforce_disk_budget(&self, protected_ns: Option<&str>) {
        loop {
            let victim = {
                let hot = self.hot.lock().unwrap_or_else(|e| e.into_inner());
                let disk = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner());
                let total: u64 = disk.values().map(|e| e.size_bytes).sum();
                if total <= self.cfg.max_disk_bytes {
                    None
                } else {
                    disk.iter()
                        .filter(|(k, _)| {
                            !hot.contains_key(*k) && protected_ns != Some(k.as_str())
                        })
                        .min_by_key(|(_, e)| e.last_access_ms)
                        .map(|(k, _)| k.clone())
                }
            };

            let Some(v_ns) = victim else {
                break;
            };
            let _ = fs::remove_dir_all(self.ns_cache_dir(&v_ns));
            self.disk_lru.lock().unwrap_or_else(|e| e.into_inner()).remove(&v_ns);
            self.disk_evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn purge_local(&self, ns: &str) {
        self.hot.lock().unwrap_or_else(|e| e.into_inner()).remove(ns);
        self.disk_lru.lock().unwrap_or_else(|e| e.into_inner()).remove(ns);
        let _ = fs::remove_dir_all(self.ns_cache_dir(ns));
    }
}
