//! Scan-Resistant Segmented Partition/Block Memory Cache (`SegmentedBlockCache`).
//!
//! Modeled after RocksDB's midpoint-insertion LRU and DuckDB's scan-resistant buffer pool:
//! - Reserves at least 25% for Probation. Protected may occupy up to 75%.
//! - Newly fetched cold blocks enter `Probation`. Only on a **second access** does a block
//!   promote to `Protected` (demoting `Protected`'s LRU tail back to `Probation`).
//! - Probation borrows unused protected space so a cold partition wave can
//!   survive until the next query. Insertion never displaces a protected block.
//! - Supports `bypass_cache = true` (set automatically on compaction, `fsck`, and full scans):
//!   hits are still served without promotion, and misses skip cache insertion completely.
//! - Backed by [`MemoryManager`] RAII [`MemoryReservation`] (`BlockAndPartitionCache` pool) and
//!   implements [`MemoryEvictor`] so global RAM pressure can cooperatively reclaim blocks.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::runtime::{MemoryEvictor, MemoryManager, MemoryPoolKind, MemoryReservation};

/// Cache key identifying a segment block or `KRBQ` partition blob.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockCacheKey {
    pub seg_key: String,
    pub block_id: String,
}

impl BlockCacheKey {
    pub fn new(seg_key: impl Into<String>, block_id: impl Into<String>) -> Self {
        Self {
            seg_key: seg_key.into(),
            block_id: block_id.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SegmentTier {
    Probation,
    Protected,
}

// A cache entry and all outstanding readers share one reservation. Even
// after removing the key, a Bytes clone or slice pins the original charge.
#[derive(Clone)]
struct ChargedBlock {
    data: Bytes,
    reservation: Arc<MemoryReservation>,
}

impl AsRef<[u8]> for ChargedBlock {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

struct CacheEntry {
    data: Bytes,
    tier: SegmentTier,
    last_seq: u64,
    reservation: Arc<MemoryReservation>,
}

#[derive(Default)]
struct CacheState {
    // Share key strings. Each resident block has exactly one LRU entry,
    // including blocks touched repeatedly or demoted to probation.
    entries: HashMap<Arc<BlockCacheKey>, CacheEntry>,
    order: BTreeMap<(SegmentTier, u64), Arc<BlockCacheKey>>,
    probation_bytes: u64,
    protected_bytes: u64,
    seq: u64,
}

impl CacheState {
    fn link(&mut self, key: Arc<BlockCacheKey>, entry: CacheEntry) {
        let len = entry.reservation.bytes();
        match entry.tier {
            SegmentTier::Probation => self.probation_bytes += len,
            SegmentTier::Protected => self.protected_bytes += len,
        }
        self.order.insert((entry.tier, entry.last_seq), key.clone());
        self.entries.insert(key, entry);
    }

    fn unlink(&mut self, key: &BlockCacheKey) -> Option<(Arc<BlockCacheKey>, CacheEntry)> {
        let (key, entry) = self.entries.remove_entry(key)?;
        self.order.remove(&(entry.tier, entry.last_seq));
        let len = entry.reservation.bytes();
        match entry.tier {
            SegmentTier::Probation => self.probation_bytes -= len,
            SegmentTier::Protected => self.protected_bytes -= len,
        }
        Some((key, entry))
    }

    fn pop_oldest(&mut self, tier: SegmentTier) -> Option<(Arc<BlockCacheKey>, CacheEntry)> {
        let (_, key) = self.order.range((tier, 0)..=(tier, u64::MAX)).next()?;
        let key = key.clone();
        self.unlink(&key)
    }
}

/// Telemetry snapshot for [`SegmentedBlockCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockCacheStats {
    pub entries: usize,
    pub probation_bytes: u64,
    pub protected_bytes: u64,
    pub capacity_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub bypassed_inserts: u64,
}

/// Scan-resistant Segmented LRU (25% Probation / 75% Protected) memory cache for index blocks.
pub struct SegmentedBlockCache {
    pub(super) row_policy: Option<super::lazy_rabitq::disk_rows::Policy>,
    capacity_bytes: u64,
    protected_cap: u64,
    memory: Arc<MemoryManager>,
    state: Mutex<CacheState>,
    hits: AtomicU64,
    misses: AtomicU64,
    promotions: AtomicU64,
    evictions: AtomicU64,
    bypassed_inserts: AtomicU64,
}

impl SegmentedBlockCache {
    pub fn new(capacity_bytes: u64, memory: Arc<MemoryManager>) -> Arc<Self> {
        Self::with_row_policy(capacity_bytes, memory, None)
    }

    pub(crate) fn with_row_policy(
        capacity_bytes: u64,
        memory: Arc<MemoryManager>,
        row_policy: Option<super::lazy_rabitq::disk_rows::Policy>,
    ) -> Arc<Self> {
        let protected_cap = capacity_bytes.saturating_sub((capacity_bytes / 4).max(1));
        Arc::new(Self {
            capacity_bytes,
            row_policy,
            protected_cap,
            memory,
            state: Mutex::new(CacheState::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bypassed_inserts: AtomicU64::new(0),
        })
    }

    pub(super) fn memory(&self) -> &Arc<MemoryManager> {
        &self.memory
    }

    #[cfg(feature = "ft-tantivy")]
    pub(super) fn memory_headroom(&self) -> u64 {
        self.memory.available_bytes()
    }

    /// Skip lookups (including key allocation) for blocks we could never admit.
    pub(super) fn can_hold(&self, bytes: u64) -> bool {
        bytes > 0 && bytes <= self.capacity_bytes
    }

    /// Looks up `key`. If `bypass_cache` is `false`, a hit in `Probation` promotes to `Protected`.
    pub fn get(&self, key: &BlockCacheKey, bypass_cache: bool) -> Option<Arc<[u8]>> {
        // Arc<[u8]> cannot carry a drop hook. Keep this API for external
        // callers and give them an independent, caller-owned buffer.
        self.get_leased(key, bypass_cache)
            .map(|data| Arc::from(data.as_ref()))
    }

    pub(super) fn get_leased(&self, key: &BlockCacheKey, bypass_cache: bool) -> Option<Bytes> {
        if self.capacity_bytes == 0 {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(data) = st.entries.get(key).map(|e| e.data.clone()) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.hits.fetch_add(1, Ordering::Relaxed);

        if bypass_cache {
            return Some(data);
        }

        let (key, mut entry) = st.unlink(key)?;
        st.seq += 1;
        entry.last_seq = st.seq;
        if entry.tier == SegmentTier::Probation && entry.reservation.bytes() <= self.protected_cap {
            entry.tier = SegmentTier::Protected;
            self.promotions.fetch_add(1, Ordering::Relaxed);
        }
        st.link(key, entry);

        // Preserve the original access sequence on demotion. The newly
        // promoted block is newest and fits protected on its own.
        while st.protected_bytes > self.protected_cap {
            let Some((key, mut entry)) = st.pop_oldest(SegmentTier::Protected) else {
                break;
            };
            entry.tier = SegmentTier::Probation;
            st.link(key, entry);
        }

        // Trim `Probation` if demotion pushed total usage above `capacity_bytes`.
        self.trim_probation_locked(&mut st, 0);
        Some(data)
    }

    /// Inserts `data` into the `Probation` segment unless `bypass_cache` is `true` or the block
    /// exceeds the probation/total budget. Never evicts `Protected` entries during normal insertion!
    pub fn insert(&self, key: BlockCacheKey, data: Arc<[u8]>, bypass_cache: bool) -> bool {
        self.insert_inner(key, data, bypass_cache, true)
    }

    /// Keep a concurrent fill of the same immutable range, including any promotion.
    /// Copy just the row, and only after the cache has reserved space for it.
    pub(super) fn insert_row(&self, key: BlockCacheKey, row: &[u8], bypass_cache: bool) -> bool {
        self.insert_inner(key, row, bypass_cache, false)
    }

    fn insert_inner(
        &self,
        key: BlockCacheKey,
        data: impl AsRef<[u8]> + Into<Arc<[u8]>>,
        bypass_cache: bool,
        replace: bool,
    ) -> bool {
        let mut len = data.as_ref().len() as u64;
        // Tiny point rows need the same key, Arc and LRU nodes as wide
        // rerank rows. Bound their count without padding the stored bytes.
        if !replace && len > 0 {
            len = len.max(256);
        }
        if bypass_cache || !self.can_hold(len) {
            if bypass_cache {
                self.bypassed_inserts.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }

        // First make room inside `Probation` locally (WITHOUT touching `Protected`!) before reserving global RAM.
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if replace {
                drop(st.unlink(&key));
            } else if st.entries.contains_key(&key) {
                return true;
            }
            self.trim_probation_locked(&mut st, len);
            // If `Protected` + `len` still exceeds total capacity (single huge block), skip admitting
            // rather than letting a cold one-shot block wipe out the hot `Protected` working set!
            if st
                .protected_bytes
                .saturating_add(st.probation_bytes)
                .saturating_add(len)
                > self.capacity_bytes
            {
                return false;
            }
        }

        // Reserve from unified `MemoryManager` outside the cache mutex to avoid lock inversion with evictors!
        let Ok(reservation) = self
            .memory
            .try_reserve(MemoryPoolKind::BlockAndPartitionCache, len)
        else {
            return false;
        };

        let data: Arc<[u8]> = data.into();
        self.publish(
            key,
            ChargedBlock {
                data: Bytes::from_owner(data),
                reservation: Arc::new(reservation),
            },
        )
    }

    fn publish(&self, key: BlockCacheKey, block: ChargedBlock) -> bool {
        let len = block.reservation.bytes();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // A concurrent fill may already have published this immutable
        // block and promoted it. Keep its tier and release our reservation.
        if st.entries.contains_key(&key) {
            return true;
        }
        self.trim_probation_locked(&mut st, len);
        if st
            .protected_bytes
            .saturating_add(st.probation_bytes)
            .saturating_add(len)
            > self.capacity_bytes
        {
            return false;
        }
        st.seq += 1;
        let seq = st.seq;
        st.link(
            Arc::new(key),
            CacheEntry {
                // Wrap once on admission. A hot hit only clones the Bytes.
                reservation: block.reservation.clone(),
                data: Bytes::from_owner(block),
                tier: SegmentTier::Probation,
                last_seq: seq,
            },
        );
        true
    }

    /// Construct the reader's copy outside the mutex, including when a
    /// disabled, full or bypassed cache cannot take a reference. Only
    /// standalone readers without a cache lack an engine budget.
    pub(super) fn read_block(
        cache: Option<&Self>,
        key: BlockCacheKey,
        bypass: bool,
        len: usize,
        read: impl FnOnce(&mut [u8]) -> bool,
    ) -> Result<Option<Bytes>> {
        let reservation = cache
            .map(|c| {
                c.memory
                    .try_reserve(MemoryPoolKind::BlockAndPartitionCache, len as u64)
            })
            .transpose()?;
        let mut data = vec![0; len];
        if !read(&mut data) {
            return Ok(None);
        }
        let data = Bytes::from(data);
        let (Some(cache), Some(reservation)) = (cache, reservation) else {
            return Ok(Some(data));
        };
        let block = ChargedBlock {
            data,
            reservation: Arc::new(reservation),
        };
        if bypass {
            cache.bypassed_inserts.fetch_add(1, Ordering::Relaxed);
        } else if cache.can_hold(len as u64) {
            // Losing an admission race still leaves this reader's own
            // allocation charged until its final consumer finishes.
            cache.publish(key, block.clone());
        }
        Ok(Some(Bytes::from_owner(block)))
    }

    /// Split a merged response into separately evictable, bounded blocks.
    pub(super) fn copy_block(
        cache: Option<&Self>,
        key: BlockCacheKey,
        bypass: bool,
        bytes: &[u8],
    ) -> Result<Bytes> {
        Self::read_block(cache, key, bypass, bytes.len(), |out| {
            out.copy_from_slice(bytes);
            true
        })?
        .ok_or_else(|| {
            crate::error::KallimaError::CorruptArtifact("incomplete cache block copy".into())
        })
    }

    /// Bound disk reads by the expected layout and charge before allocating.
    /// A missing or damaged file is a miss. Admission errors propagate.
    pub(super) fn read_file(
        cache: Option<&Self>,
        key: BlockCacheKey,
        bypass: bool,
        path: &std::path::Path,
        min: usize,
        max: usize,
    ) -> Result<Option<Bytes>> {
        use std::io::Read;
        let Ok(mut file) = std::fs::File::open(path) else {
            return Ok(None);
        };
        let Some(len) = file
            .metadata()
            .ok()
            .and_then(|m| usize::try_from(m.len()).ok())
        else {
            return Ok(None);
        };
        if !(min..=max).contains(&len) {
            return Ok(None);
        }
        Self::read_block(cache, key, bypass, len, |out| file.read_exact(out).is_ok())
    }

    /// Removes all cached blocks belonging to segments whose key starts with `seg_prefix`.
    pub fn invalidate_prefix(&self, seg_prefix: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<Arc<BlockCacheKey>> = st
            .entries
            .keys()
            .filter(|k| k.seg_key.starts_with(seg_prefix))
            .cloned()
            .collect();
        for k in keys {
            drop(st.unlink(&k));
        }
    }

    fn trim_probation_locked(&self, st: &mut CacheState, incoming_bytes: u64) {
        let max_probation = self.capacity_bytes.saturating_sub(st.protected_bytes);
        while st.probation_bytes.saturating_add(incoming_bytes) > max_probation {
            if st.pop_oldest(SegmentTier::Probation).is_none() {
                break;
            }
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn stats(&self) -> BlockCacheStats {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        BlockCacheStats {
            entries: st.entries.len(),
            probation_bytes: st.probation_bytes,
            protected_bytes: st.protected_bytes,
            capacity_bytes: self.capacity_bytes,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bypassed_inserts: self.bypassed_inserts.load(Ordering::Relaxed),
        }
    }
}

impl MemoryEvictor for SegmentedBlockCache {
    fn pool(&self) -> MemoryPoolKind {
        MemoryPoolKind::BlockAndPartitionCache
    }

    fn evict_bytes(&self, target_bytes: u64) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0u64;
        // Evict Probation tail first, then Protected tail only if global RAM pressure requires it.
        for tier in [SegmentTier::Probation, SegmentTier::Protected] {
            while freed < target_bytes {
                let Some((_, removed)) = st.pop_oldest(tier) else {
                    break;
                };
                // Report only charges released by this eviction, never a
                // pinned reader's bytes. Unlinking alone may reclaim zero.
                drop(removed.data);
                if let Ok(charge) = Arc::try_unwrap(removed.reservation) {
                    freed = freed.saturating_add(charge.bytes());
                }
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_blocks_outlive_invalidation_replacement_and_cache() {
        let memory = MemoryManager::new(1024);
        let cache = SegmentedBlockCache::new(1024, memory.clone());
        let key = BlockCacheKey::new("seg", "row");
        assert!(cache.insert_row(key.clone(), &[4; 8], false));
        let hit = cache.get_leased(&key, false).unwrap();
        let tail = hit.slice(4..);
        drop(hit);
        assert!(cache.insert(key.clone(), Arc::from([8; 64]), false));
        let replacement = cache.get_leased(&key, true).unwrap();
        assert_eq!(memory.used_bytes(), 256 + 64);
        cache.invalidate_prefix("seg");
        assert_eq!(cache.stats().entries, 0);
        drop(cache);
        assert_eq!(memory.used_bytes(), 256 + 64);
        assert_eq!(&replacement[..], &[8; 64]);
        drop(replacement);
        assert_eq!(memory.used_bytes(), 256);
        assert_eq!(&tail[..], &[4; 4]);
        drop(tail);
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn eviction_does_not_credit_pinned_bytes_or_admit_an_overcommit() {
        let memory = MemoryManager::new(1024);
        let cache = SegmentedBlockCache::new(1024, memory.clone());
        let evictor: Arc<dyn MemoryEvictor> = cache.clone();
        memory.register_evictor(Arc::downgrade(&evictor));
        let key = BlockCacheKey::new("seg", "block");
        let owner =
            SegmentedBlockCache::copy_block(Some(&cache), key.clone(), false, &[7; 800]).unwrap();
        let peer = cache.get_leased(&key, true).unwrap();
        assert_eq!(owner.as_ptr(), peer.as_ptr());
        drop(owner);
        assert_eq!(cache.evict_bytes(u64::MAX), 0);
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(memory.used_bytes(), 800);
        assert!(memory.try_reserve(MemoryPoolKind::InflightIo, 225).is_err());
        drop(peer);
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn bypass_denied_and_concurrent_fills_keep_their_private_charges() {
        let memory = MemoryManager::new(2048);
        let cache = SegmentedBlockCache::new(1024, memory.clone());
        let hot = BlockCacheKey::new("seg", "hot");
        let first =
            SegmentedBlockCache::copy_block(Some(&cache), hot.clone(), false, &[4; 600]).unwrap();
        let promoted = cache.get_leased(&hot, false).unwrap();
        let concurrent =
            SegmentedBlockCache::copy_block(Some(&cache), hot, false, &[4; 600]).unwrap();
        assert_eq!(memory.used_bytes(), 1200);
        drop(concurrent);
        let key = BlockCacheKey::new("seg", "other");
        let private =
            SegmentedBlockCache::copy_block(Some(&cache), key.clone(), false, &[1; 500]).unwrap();
        let bypass =
            SegmentedBlockCache::copy_block(Some(&cache), key.clone(), true, &[2; 100]).unwrap();
        assert_eq!(memory.used_bytes(), 1200);
        assert!(cache.get_leased(&key, false).is_none());
        assert_eq!(cache.stats().protected_bytes, 600);
        assert_eq!(cache.stats().bypassed_inserts, 1);
        drop((private, bypass, promoted, first));
        assert_eq!(cache.evict_bytes(1), 600);
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn disabled_cache_still_charges_reads_and_rejects_before_allocation() {
        let memory = MemoryManager::new(1024);
        let cache = SegmentedBlockCache::new(0, memory.clone());
        let key = BlockCacheKey::new("seg", "block");
        let block =
            SegmentedBlockCache::copy_block(Some(&cache), key.clone(), false, &[3; 1024]).unwrap();
        assert_eq!(memory.used_bytes(), 1024);
        assert!(
            SegmentedBlockCache::read_block(Some(&cache), key.clone(), false, 1, |_| panic!(
                "not admitted"
            ))
            .is_err()
        );
        drop(block);
        assert!(
            SegmentedBlockCache::read_block(Some(&cache), key, false, 1024, |_| false)
                .unwrap()
                .is_none()
        );
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn tiny_row_floor_follows_promotion_and_eviction() {
        let memory = MemoryManager::new(4096);
        let cache = SegmentedBlockCache::new(1024, memory.clone());
        let key = BlockCacheKey::new("seg", "rerank/0-4");
        assert!(cache.insert_row(key.clone(), &[1; 4], false));
        assert_eq!(cache.stats().probation_bytes, 256);
        assert_eq!(cache.get(&key, false).unwrap().len(), 4);
        assert_eq!(cache.stats().protected_bytes, 256);
        assert_eq!(memory.used_bytes(), 256);
        assert_eq!(cache.evict_bytes(1), 256);
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn cold_wave_borrows_idle_bytes_and_releases_them_on_promotion() {
        let mem = MemoryManager::new(4096);
        let cache = SegmentedBlockCache::new(1024, mem.clone());
        let key = |i: usize| BlockCacheKey::new("s", i.to_string());
        let block: Arc<[u8]> = Arc::from(vec![0; 256]);
        for i in 0..4 {
            assert!(cache.insert(key(i), block.clone(), false));
        }
        assert_eq!(cache.stats().probation_bytes, 1024);
        for i in 0..3 {
            assert!(cache.get(&key(i), false).is_some());
        }
        assert_eq!(cache.stats().protected_bytes, 768);
        assert!(!cache.insert(key(4), Arc::from(vec![0; 512]), false));
        assert!(cache.insert(key(5), block, false));
        assert_eq!(mem.used_bytes(), 1024);
        for i in 0..3 {
            assert!(cache.get(&key(i), true).is_some());
        }
        assert!(cache.get(&key(3), true).is_none());
    }

    #[test]
    fn small_rows_make_room_for_partitions_in_lru_order() {
        let mem = MemoryManager::new(8 << 20);
        // Leave exactly 2 MiB for cold rows after protecting the two hot blocks.
        let cache = SegmentedBlockCache::new((2 << 20) + 512, mem.clone());
        let row = |i: usize| BlockCacheKey::new("seg", format!("row/{i}"));
        let data: Arc<[u8]> = Arc::from(vec![0u8; 256]);
        let hot = BlockCacheKey::new("hot", "a");
        let warm = BlockCacheKey::new("hot", "b");
        for key in [&hot, &warm] {
            assert!(cache.insert(key.clone(), data.clone(), false));
            assert!(cache.get(key, false).is_some());
        }
        for i in 0..8192 {
            assert!(cache.insert(row(i), data.clone(), false));
        }
        // Bypass reads cannot protect the oldest row from the incoming partition.
        assert!(cache.get(&row(0), true).is_some());
        let part = BlockCacheKey::new("seg", "p_1");
        assert!(cache.insert(part, Arc::from(vec![1u8; 256 << 10]), false));
        assert_eq!(cache.stats().evictions, 1024);
        for i in 0..8192 {
            assert_eq!(cache.get(&row(i), true).is_some(), i >= 1024);
        }
        // Repeated accesses must not leave obsolete LRU records.
        for _ in 0..1024 {
            assert!(cache.get(&hot, false).is_some());
        }
        let st = cache.state.lock().unwrap();
        assert_eq!(st.order.len(), st.entries.len());
        drop(st);
        assert_eq!(cache.evict_bytes((2 << 20) + 1), (2 << 20) + 256);
        assert!(cache.get(&warm, true).is_none());
        assert!(cache.get(&hot, true).is_some());
        assert_eq!(mem.used_bytes(), 256);
        cache.invalidate_prefix("hot");
        assert!(cache.state.lock().unwrap().order.is_empty());
        assert_eq!(mem.used_bytes(), 0);
    }

    #[test]
    fn demotion_preserves_age_relative_to_probation() {
        let cache = SegmentedBlockCache::new(4096, MemoryManager::new(8192));
        let key = |i: usize| BlockCacheKey::new("s", i.to_string());
        let data: Arc<[u8]> = Arc::from(vec![0u8; 256]);
        for i in 0..16 {
            assert!(cache.insert(key(i), data.clone(), false));
            if i < 12 {
                assert!(cache.get(&key(i), false).is_some());
            }
        }
        assert!(cache.get(&key(0), false).is_some());
        assert!(cache.get(&key(1), true).is_some());
        assert!(cache.get(&key(12), false).is_some());
        assert_eq!(cache.stats().protected_bytes, 3072);
        assert!(cache.insert(key(16), data, false));
        for i in 0..17 {
            assert_eq!(cache.get(&key(i), true).is_some(), i != 1);
        }
    }

    #[test]
    fn concurrent_fill_during_reservation_keeps_one_charge_and_promotion() {
        // Force the first fill through cooperative eviction. A second fill
        // completes while the first has released the cache lock to reserve.
        struct Gate(std::sync::Barrier);
        impl MemoryEvictor for Gate {
            fn pool(&self) -> MemoryPoolKind {
                MemoryPoolKind::BlockAndPartitionCache
            }
            fn evict_bytes(&self, _: u64) -> u64 {
                self.0.wait();
                self.0.wait();
                0
            }
        }
        let mem = MemoryManager::new(1024);
        let cache = SegmentedBlockCache::new(1024, mem.clone());
        let held = mem
            .try_reserve(MemoryPoolKind::BlockAndPartitionCache, 1024)
            .unwrap();
        let gate = Arc::new(Gate(std::sync::Barrier::new(2)));
        let evictor: Arc<dyn MemoryEvictor> = gate.clone();
        mem.register_evictor(Arc::downgrade(&evictor));
        let key = BlockCacheKey::new("seg", "shared");
        let data: Arc<[u8]> = Arc::from(vec![0u8; 128]);
        std::thread::scope(|scope| {
            let first = scope.spawn(|| cache.insert(key.clone(), data.clone(), false));
            gate.0.wait();
            drop(held);
            let admitted = cache.insert(key.clone(), data.clone(), false);
            let hit = cache.get(&key, false);
            gate.0.wait();
            assert!(first.join().unwrap());
            assert!(admitted && hit.is_some());
        });
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.probation_bytes, stats.protected_bytes),
            (1, 0, 128)
        );
        assert_eq!(mem.used_bytes(), 128);
        // Explicit replacement with different bytes must also unlink the old tier.
        assert!(cache.insert(key, Arc::from(vec![1u8; 64]), false));
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.probation_bytes, stats.protected_bytes),
            (1, 64, 0)
        );
        assert_eq!(cache.evict_bytes(u64::MAX), 64);
        assert_eq!(mem.used_bytes(), 0);
    }

    #[test]
    fn test_segmented_block_cache_resists_sequential_scan_pollution() {
        let mem = MemoryManager::new(1024 * 1024);
        // 4000 B total -> 1000 B Probation (25%), 3000 B Protected (75%).
        let cache = SegmentedBlockCache::new(4000, mem.clone());

        // Admit 3 hot blocks (800 B each = 2400 B) and hit each twice -> promoted to Protected!
        for i in 0..3 {
            let k = BlockCacheKey::new("seg_hot", format!("p_{i}"));
            assert!(cache.insert(k.clone(), Arc::from(vec![i as u8; 800]), false));
            assert!(cache.get(&k, false).is_some());
        }
        assert_eq!(cache.stats().protected_bytes, 2400);

        // Now run a massive one-shot cold scan of 100 blocks (500 B each = 50 KiB >> 4 KiB cache!).
        for i in 0..100 {
            let k = BlockCacheKey::new("seg_cold", format!("scan_{i}"));
            let _ = cache.insert(k, Arc::from(vec![9u8; 500]), false);
        }

        // All 3 hot Protected blocks MUST survive 100% intact!
        for i in 0..3 {
            let k = BlockCacheKey::new("seg_hot", format!("p_{i}"));
            assert!(
                cache.get(&k, false).is_some(),
                "hot block p_{i} should not be evicted by cold sequential scan"
            );
        }

        // Bypass-cache inserts never enter cache at all.
        let bypass_key = BlockCacheKey::new("seg_compaction", "p_999");
        assert!(!cache.insert(bypass_key.clone(), Arc::from(vec![1u8; 400]), true));
        assert!(cache.get(&bypass_key, true).is_none());
        assert_eq!(cache.stats().bypassed_inserts, 1);
    }
}
