//! Scan-Resistant Segmented Partition/Block Memory Cache (`SegmentedBlockCache`).
//!
//! Modeled after RocksDB's midpoint-insertion LRU and DuckDB's scan-resistant buffer pool:
//! - Splits capacity into **Probation (25%)** and **Protected (75%)**.
//! - Newly fetched cold blocks enter `Probation`. Only on a **second access** does a block
//!   promote to `Protected` (demoting `Protected`'s LRU tail back to `Probation`).
//! - Result: a sequential cold scan reading 10,000 one-shot blocks churns strictly inside the
//!   25% `Probation` window and **never evicts** the 75% `Protected` hot working set!
//! - Supports `bypass_cache = true` (set automatically on compaction, `fsck`, and full scans):
//!   hits are still served without promotion, and misses skip cache insertion completely.
//! - Backed by [`MemoryManager`] RAII [`MemoryReservation`] (`BlockAndPartitionCache` pool) and
//!   implements [`MemoryEvictor`] so global RAM pressure can cooperatively reclaim blocks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentTier {
    Probation,
    Protected,
}

struct CacheEntry {
    data: Arc<[u8]>,
    tier: SegmentTier,
    last_seq: u64,
    _reservation: MemoryReservation,
}

struct CacheState {
    entries: HashMap<BlockCacheKey, CacheEntry>,
    probation_bytes: u64,
    protected_bytes: u64,
    seq: u64,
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
    capacity_bytes: u64,
    probation_cap: u64,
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
        let probation_cap = (capacity_bytes / 4).max(1);
        let protected_cap = capacity_bytes.saturating_sub(probation_cap);
        Arc::new(Self {
            capacity_bytes,
            probation_cap,
            protected_cap,
            memory,
            state: Mutex::new(CacheState {
                entries: HashMap::new(),
                probation_bytes: 0,
                protected_bytes: 0,
                seq: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bypassed_inserts: AtomicU64::new(0),
        })
    }

    #[cfg(feature = "ft-tantivy")]
    pub(super) fn memory_headroom(&self) -> u64 {
        self.memory.available_bytes()
    }

    /// Looks up `key`. If `bypass_cache` is `false`, a hit in `Probation` promotes to `Protected`.
    pub fn get(&self, key: &BlockCacheKey, bypass_cache: bool) -> Option<Arc<[u8]>> {
        if self.capacity_bytes == 0 {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(existing_tier) = st.entries.get(key).map(|e| e.tier) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.hits.fetch_add(1, Ordering::Relaxed);

        if bypass_cache {
            return st.entries.get(key).map(|e| e.data.clone());
        }

        st.seq = st.seq.saturating_add(1);
        let seq = st.seq;
        let data = {
            let entry = st.entries.get_mut(key)?;
            entry.last_seq = seq;
            let len = entry.data.len() as u64;
            let cloned = entry.data.clone();
            if existing_tier == SegmentTier::Probation && len <= self.protected_cap {
                entry.tier = SegmentTier::Protected;
                st.probation_bytes = st.probation_bytes.saturating_sub(len);
                st.protected_bytes = st.protected_bytes.saturating_add(len);
                self.promotions.fetch_add(1, Ordering::Relaxed);
            }
            cloned
        };

        // Demote oldest `Protected` entries into `Probation` if `Protected` exceeds 75% cap.
        while st.protected_bytes > self.protected_cap {
            let victim = st
                .entries
                .iter()
                .filter(|(k, e)| e.tier == SegmentTier::Protected && *k != key)
                .min_by_key(|(_, e)| e.last_seq)
                .map(|(k, _)| k.clone());
            let Some(vkey) = victim else {
                break;
            };
            if let Some(e) = st.entries.get_mut(&vkey) {
                let len = e.data.len() as u64;
                e.tier = SegmentTier::Probation;
                st.protected_bytes = st.protected_bytes.saturating_sub(len);
                st.probation_bytes = st.probation_bytes.saturating_add(len);
            }
        }

        // Trim `Probation` if demotion pushed total usage above `capacity_bytes`.
        self.trim_probation_locked(&mut st, 0);
        Some(data)
    }

    /// Inserts `data` into the `Probation` segment unless `bypass_cache` is `true` or the block
    /// exceeds the probation/total budget. Never evicts `Protected` entries during normal insertion!
    pub fn insert(&self, key: BlockCacheKey, data: Arc<[u8]>, bypass_cache: bool) -> bool {
        let len = data.len() as u64;
        if bypass_cache || len == 0 || self.capacity_bytes == 0 || len > self.capacity_bytes {
            if bypass_cache {
                self.bypassed_inserts.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }

        // First make room inside `Probation` locally (WITHOUT touching `Protected`!) before reserving global RAM.
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(old) = st.entries.remove(&key) {
                let old_len = old.data.len() as u64;
                match old.tier {
                    SegmentTier::Probation => {
                        st.probation_bytes = st.probation_bytes.saturating_sub(old_len);
                    }
                    SegmentTier::Protected => {
                        st.protected_bytes = st.protected_bytes.saturating_sub(old_len);
                    }
                }
                drop(old);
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

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.trim_probation_locked(&mut st, len);
        if st
            .protected_bytes
            .saturating_add(st.probation_bytes)
            .saturating_add(len)
            > self.capacity_bytes
        {
            drop(reservation);
            return false;
        }
        st.seq = st.seq.saturating_add(1);
        let seq = st.seq;
        st.probation_bytes = st.probation_bytes.saturating_add(len);
        st.entries.insert(
            key,
            CacheEntry {
                data,
                tier: SegmentTier::Probation,
                last_seq: seq,
                _reservation: reservation,
            },
        );
        true
    }

    /// Removes all cached blocks belonging to segments whose key starts with `seg_prefix`.
    pub fn invalidate_prefix(&self, seg_prefix: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<BlockCacheKey> = st
            .entries
            .keys()
            .filter(|k| k.seg_key.starts_with(seg_prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(old) = st.entries.remove(&k) {
                let len = old.data.len() as u64;
                match old.tier {
                    SegmentTier::Probation => {
                        st.probation_bytes = st.probation_bytes.saturating_sub(len);
                    }
                    SegmentTier::Protected => {
                        st.protected_bytes = st.protected_bytes.saturating_sub(len);
                    }
                }
            }
        }
    }

    fn trim_probation_locked(&self, st: &mut CacheState, incoming_bytes: u64) {
        // Probation stays within both `probation_cap` (25%) AND remaining headroom `capacity - protected`.
        let max_probation = self
            .probation_cap
            .min(self.capacity_bytes.saturating_sub(st.protected_bytes));
        while st.probation_bytes.saturating_add(incoming_bytes) > max_probation {
            let victim = st
                .entries
                .iter()
                .filter(|(_, e)| e.tier == SegmentTier::Probation)
                .min_by_key(|(_, e)| e.last_seq)
                .map(|(k, _)| k.clone());
            let Some(vkey) = victim else {
                break;
            };
            if let Some(removed) = st.entries.remove(&vkey) {
                let len = removed.data.len() as u64;
                st.probation_bytes = st.probation_bytes.saturating_sub(len);
                self.evictions.fetch_add(1, Ordering::Relaxed);
                drop(removed);
            }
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
                let victim = st
                    .entries
                    .iter()
                    .filter(|(_, e)| e.tier == tier)
                    .min_by_key(|(_, e)| e.last_seq)
                    .map(|(k, _)| k.clone());
                let Some(vkey) = victim else {
                    break;
                };
                if let Some(removed) = st.entries.remove(&vkey) {
                    let len = removed.data.len() as u64;
                    match removed.tier {
                        SegmentTier::Probation => {
                            st.probation_bytes = st.probation_bytes.saturating_sub(len);
                        }
                        SegmentTier::Protected => {
                            st.protected_bytes = st.protected_bytes.saturating_sub(len);
                        }
                    }
                    freed = freed.saturating_add(len);
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                    drop(removed);
                }
            }
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
