pub mod delta;
pub mod doc_store;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use serde::{Deserialize, Serialize};

use crate::cache::delta::DeltaOverlay;
use crate::cache::doc_store::MmapDocStore;
use crate::clock::Clock;
use crate::config::CacheConfig;
use crate::error::{KallimaError, Result};
use crate::index::spi::{EngineRegistry, FullTextReader, VectorReader};
use crate::storage::kseg::{
    dir_size_bytes, ft_artifact_path, unpack_kseg_atomic, vec_artifact_path, SEG_META_FILE,
};
use crate::storage::manifest::{load_manifest_epoch, Manifest, SegmentRef};
use crate::storage::wal::read_wal_batch;
use crate::storage::StorageClient;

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

/// Mutable state inside a Hot Namespace protected by a fast `std::sync::RwLock`.
pub struct NamespaceState {
    pub manifest: Manifest,
    pub base: Option<Arc<OpenedSegment>>,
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

    pub fn tmp_build_dir(&self, tag: &str) -> PathBuf {
        self.cfg.dir.join(".tmp").join(tag)
    }

    pub fn metrics(&self) -> CacheMetrics {
        let hot_len = self.hot.lock().unwrap_or_else(|e| e.into_inner()).len();
        let disk = self.disk_lru.lock().unwrap_or_else(|e| e.into_inner());
        let total_disk: u64 = disk.values().map(|e| e.size_bytes).sum();
        // Warm = present on disk cache but NOT currently open in hot_map.
        let hot_guard = self.hot.lock().unwrap_or_else(|e| e.into_inner());
        let warm_count = disk
            .keys()
            .filter(|ns| !hot_guard.contains_key(*ns))
            .count();
        drop(hot_guard);

        CacheMetrics {
            hot_namespaces: hot_len,
            warm_namespaces: warm_count,
            disk_cache_bytes: total_disk,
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
                    base: None,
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

        // 6. Open base segment (Warm from local NVMe if already unpacked, else Cold download `.kseg`).
        let (base_seg, mut tier) = match &manifest.active_segment {
            Some(seg_ref) => {
                let (opened, is_warm) = self.load_or_open_segment(ns, seg_ref).await?;
                (
                    Some(Arc::new(opened)),
                    if is_warm {
                        CacheStatus::Warm
                    } else {
                        CacheStatus::Cold
                    },
                )
            }
            None => (None, CacheStatus::Cold),
        };

        // 7. Replay uncompacted WALs (`seq > manifest.compacted_wal_seq`).
        let mut delta = DeltaOverlay::new(manifest.compacted_wal_seq);
        let base_docs_ref = base_seg.as_ref().map(|b| &b.docs);
        for &seq in &listing.wal_seqs {
            if seq > manifest.compacted_wal_seq {
                if let Some((batch, len, crc)) = read_wal_batch(&self.storage, ns, seq).await? {
                    delta.apply_wal_batch(&batch, len, crc, base_docs_ref);
                }
            }
        }
        if manifest.vector_dim.is_none() {
            manifest.vector_dim = delta
                .upserts
                .values()
                .find_map(|d| d.vector.as_ref().map(Vec::len));
        }

        // If there was no base segment, check whether we had warm state on disk.
        if base_seg.is_none() {
            tier = CacheStatus::Cold;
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
                base: base_seg,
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
    /// Fast path (no remote change) is lock-free; slow path serializes via `handle.write_lock`
    /// so concurrent local `upsert`/`delete` updates are never clobbered.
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

        // Lock-free fast path: remote has nothing newer than local state!
        if remote_epoch.unwrap_or(0) <= pre_epoch && remote_max_wal <= pre_wal_seq {
            handle.state.write().unwrap_or_else(|e| e.into_inner()).last_sync_ms = now;
            return Ok(());
        }

        // Slow path: acquire `write_lock` so we never overwrite a concurrent local writer's delta!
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

    /// Refreshes remote WALs / Manifest while the caller ALREADY holds `handle.write_lock`
    /// (used on OCC `AlreadyExists` retry inside `upsert`, `patch`, and `delete`).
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

        let (cur_epoch, cur_wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.manifest.epoch, st.delta.latest_wal_seq)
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
                    let new_base = match &new_manifest.active_segment {
                        Some(seg_ref) => {
                            let (opened, _) = self.load_or_open_segment(ns, seg_ref).await?;
                            Some(Arc::new(opened))
                        }
                        None => None,
                    };
                    let mut new_delta = DeltaOverlay::new(new_manifest.compacted_wal_seq);
                    let base_docs_ref = new_base.as_ref().map(|b| &b.docs);
                    for &seq in &listing.wal_seqs {
                        if seq > new_manifest.compacted_wal_seq {
                            if let Some((batch, len, crc)) =
                                read_wal_batch(&self.storage, ns, seq).await?
                            {
                                new_delta.apply_wal_batch(&batch, len, crc, base_docs_ref);
                            }
                        }
                    }
                    let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                    st.manifest = new_manifest;
                    st.base = new_base;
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
            let base_clone = st.base.clone();
            let base_docs_ref = base_clone.as_ref().map(|b| &b.docs);
            for (batch, len, crc) in new_batches {
                st.delta.apply_wal_batch(&batch, len, crc, base_docs_ref);
            }
            st.last_sync_ms = now;
        }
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

    /// Inserts into `hot` map and demotes the least-recently-accessed Hot handle to Warm
    /// if `max_hot_namespaces` is exceeded.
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

    /// Unloads Hot namespaces whose `now_ms - last_access_ms >= idle_unload_secs * 1000` back to Warm state.
    /// Returns the number of unloaded namespaces.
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

    /// Explicitly unloads all currently Hot handles back to Warm state (zero open index readers in RAM).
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

    /// Updates local disk byte accounting for `ns`, removes obsolete local `seg_*` directories,
    /// and enforces `max_disk_bytes` by evicting oldest Warm namespaces on disk.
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

    /// Cleans up old unpacked `seg_*` directories under `{cache.dir}/ns/{ns}/` other than `keep_seg_id`.
    pub fn prune_local_old_segments(&self, ns: &str, keep_seg_id: &str) {
        let ns_dir = self.ns_cache_dir(ns);
        let keep_name = format!("seg_{keep_seg_id}");
        if let Ok(entries) = fs::read_dir(&ns_dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.starts_with("seg_") && name != keep_name {
                        let _ = fs::remove_dir_all(entry.path());
                    }
                }
            }
        }
        self.record_disk_usage(ns);
    }

    /// Evicts oldest **Warm** (non-Hot) namespace directories until total disk usage <= `max_disk_bytes`.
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

    /// Purges both Hot RAM handle and Warm local disk cache directory for `ns`.
    pub fn purge_local(&self, ns: &str) {
        self.hot.lock().unwrap_or_else(|e| e.into_inner()).remove(ns);
        self.disk_lru.lock().unwrap_or_else(|e| e.into_inner()).remove(ns);
        let _ = fs::remove_dir_all(self.ns_cache_dir(ns));
    }
}
