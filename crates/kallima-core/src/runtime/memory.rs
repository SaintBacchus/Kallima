//! Unified Memory Manager (`MemoryManager`) with 5 accounting pools, RAII reservations,
//! cooperative eviction ladder (`BlockAndPartitionCache -> HotReaders -> ResourceExhausted`),
//! and deterministic OOM fault-injection hooks.
//!
//! Modeled after DuckDB `BufferManager` & DataFusion `MemoryPool`: guarantees strict global
//! heap budgets on 2C2G hosts without any manual `release()` leaks on early return or panic.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use crate::error::{KallimaError, Result};

/// The 5 distinct memory pools governed by [`MemoryManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPoolKind {
    DeltaOverlay = 0,
    HotReaders = 1,
    BlockAndPartitionCache = 2,
    CompactionSpill = 3,
    InflightIo = 4,
}

impl MemoryPoolKind {
    pub const ALL: [MemoryPoolKind; 5] = [
        MemoryPoolKind::DeltaOverlay,
        MemoryPoolKind::HotReaders,
        MemoryPoolKind::BlockAndPartitionCache,
        MemoryPoolKind::CompactionSpill,
        MemoryPoolKind::InflightIo,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            MemoryPoolKind::DeltaOverlay => "delta_overlay",
            MemoryPoolKind::HotReaders => "hot_readers",
            MemoryPoolKind::BlockAndPartitionCache => "block_and_partition_cache",
            MemoryPoolKind::CompactionSpill => "compaction_spill",
            MemoryPoolKind::InflightIo => "inflight_io",
        }
    }

    /// Eviction ladder order: lower number is evicted first under global pressure.
    #[inline]
    pub const fn eviction_priority(self) -> u8 {
        match self {
            MemoryPoolKind::BlockAndPartitionCache => 0,
            MemoryPoolKind::HotReaders => 1,
            MemoryPoolKind::DeltaOverlay => 2,
            MemoryPoolKind::CompactionSpill => 3,
            MemoryPoolKind::InflightIo => 4,
        }
    }
}

/// Cooperative eviction callback registered by cache subsystems (`SegmentedBlockCache`, `HotReaders`).
pub trait MemoryEvictor: Send + Sync {
    fn pool(&self) -> MemoryPoolKind;
    /// Attempts to free at least `target_bytes`, returning the actual bytes released.
    fn evict_bytes(&self, target_bytes: u64) -> u64;
}

/// Per-pool memory accounting snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPoolStats {
    pub pool: String,
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub reservations: u64,
    pub evictions_triggered: u64,
    pub bytes_evicted: u64,
    pub rejections: u64,
}

/// Global memory accounting snapshot across all 5 pools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub peak_bytes: u64,
    pub total_evictions: u64,
    pub total_bytes_evicted: u64,
    pub total_rejections: u64,
    pub pools: Vec<MemoryPoolStats>,
}

struct PoolCounters {
    current: AtomicU64,
    peak: AtomicU64,
    reservations: AtomicU64,
    evictions_triggered: AtomicU64,
    bytes_evicted: AtomicU64,
    rejections: AtomicU64,
}

impl PoolCounters {
    const fn new() -> Self {
        Self {
            current: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            reservations: AtomicU64::new(0),
            evictions_triggered: AtomicU64::new(0),
            bytes_evicted: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
        }
    }
}

/// Global unified memory budget controller shared across Layers 1–4.
pub struct MemoryManager {
    budget_bytes: u64,
    total_used: AtomicU64,
    peak_used: AtomicU64,
    pools: [PoolCounters; 5],
    evictors: Mutex<Vec<Weak<dyn MemoryEvictor>>>,
    /// Deterministic OOM fault injection: `< 0` disabled; `== 0` fail next reserve; `> 0` decrement.
    oom_countdown: AtomicI64,
}

impl MemoryManager {
    pub fn new(budget_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            budget_bytes: budget_bytes.max(1024),
            total_used: AtomicU64::new(0),
            peak_used: AtomicU64::new(0),
            pools: [
                PoolCounters::new(),
                PoolCounters::new(),
                PoolCounters::new(),
                PoolCounters::new(),
                PoolCounters::new(),
            ],
            evictors: Mutex::new(Vec::new()),
            oom_countdown: AtomicI64::new(-1),
        })
    }

    #[inline]
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.total_used.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn available_bytes(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.used_bytes())
    }

    #[inline]
    pub fn pool_bytes(&self, pool: MemoryPoolKind) -> u64 {
        self.pools[pool.index()].current.load(Ordering::Relaxed)
    }

    /// Registers a cooperative evictor (`BlockAndPartitionCache` is automatically prioritized before `HotReaders`).
    pub fn register_evictor(&self, evictor: Weak<dyn MemoryEvictor>) {
        let mut guard = self.evictors.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(evictor);
        guard.sort_by_key(|w| {
            w.upgrade()
                .map_or(u8::MAX, |e| e.pool().eviction_priority())
        });
    }

    /// Deterministic fault injection: allows `successes_before_oom` reservations, then rejects
    /// the following reservation with `KallimaError::ResourceExhausted` (clears automatically after firing).
    pub fn inject_oom_after(&self, successes_before_oom: u64) {
        self.oom_countdown
            .store(successes_before_oom as i64, Ordering::SeqCst);
    }

    pub fn clear_oom_injection(&self) {
        self.oom_countdown.store(-1, Ordering::SeqCst);
    }

    fn check_oom_injection(&self) -> bool {
        let mut cur = self.oom_countdown.load(Ordering::SeqCst);
        loop {
            if cur < 0 {
                return false;
            }
            if cur == 0 {
                match self.oom_countdown.compare_exchange_weak(
                    0,
                    -1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => return true,
                    Err(next) => cur = next,
                }
            } else {
                match self.oom_countdown.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => return false,
                    Err(next) => cur = next,
                }
            }
        }
    }

    /// Attempts to reserve `bytes` in `pool`. On pressure, invokes cooperative evictors in ladder
    /// order (`BlockAndPartitionCache -> HotReaders`) before failing with `ResourceExhausted`.
    pub fn try_reserve(
        self: &Arc<Self>,
        pool: MemoryPoolKind,
        bytes: u64,
    ) -> Result<MemoryReservation> {
        if bytes == 0 {
            return Ok(MemoryReservation {
                mgr: self.clone(),
                pool,
                bytes: 0,
            });
        }
        if self.check_oom_injection() {
            self.pools[pool.index()]
                .rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(KallimaError::ResourceExhausted {
                pool: pool.as_str(),
                requested: bytes,
                available: self.available_bytes(),
            });
        }

        if self.try_add_atomic(pool, bytes) {
            return Ok(MemoryReservation {
                mgr: self.clone(),
                pool,
                bytes,
            });
        }

        // Cooperative eviction ladder (up to 2 passes to handle concurrent fills).
        for _ in 0..2 {
            let deficit = self
                .used_bytes()
                .saturating_add(bytes)
                .saturating_sub(self.budget_bytes);
            if deficit == 0 && self.try_add_atomic(pool, bytes) {
                return Ok(MemoryReservation {
                    mgr: self.clone(),
                    pool,
                    bytes,
                });
            }
            let freed = self.run_eviction_ladder(deficit.max(bytes));
            if self.try_add_atomic(pool, bytes) {
                return Ok(MemoryReservation {
                    mgr: self.clone(),
                    pool,
                    bytes,
                });
            }
            if freed == 0 {
                break;
            }
        }

        self.pools[pool.index()]
            .rejections
            .fetch_add(1, Ordering::Relaxed);
        Err(KallimaError::ResourceExhausted {
            pool: pool.as_str(),
            requested: bytes,
            available: self.available_bytes(),
        })
    }

    /// Updates an externally tracked pool's instantaneous byte footprint (e.g. `DeltaOverlay` heap
    /// estimate) so global `MemoryStats` accurately reflects it without failing writes mid-commit.
    pub fn set_external_pool_bytes(&self, pool: MemoryPoolKind, new_bytes: u64) {
        let p = &self.pools[pool.index()];
        let prev = p.current.swap(new_bytes, Ordering::AcqRel);
        if new_bytes > prev {
            let delta = new_bytes - prev;
            let total = self.total_used.fetch_add(delta, Ordering::AcqRel) + delta;
            self.peak_used.fetch_max(total, Ordering::Relaxed);
            p.peak.fetch_max(new_bytes, Ordering::Relaxed);
        } else if prev > new_bytes {
            let delta = prev - new_bytes;
            self.sub_total_saturating(delta);
        }
    }

    fn try_add_atomic(&self, pool: MemoryPoolKind, bytes: u64) -> bool {
        let mut cur = self.total_used.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > self.budget_bytes {
                return false;
            }
            match self.total_used.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_used.fetch_max(next, Ordering::Relaxed);
                    let p = &self.pools[pool.index()];
                    let p_next = p.current.fetch_add(bytes, Ordering::AcqRel) + bytes;
                    p.peak.fetch_max(p_next, Ordering::Relaxed);
                    p.reservations.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release_raw(&self, pool: MemoryPoolKind, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let p = &self.pools[pool.index()];
        let mut cur = p.current.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match p
                .current
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        self.sub_total_saturating(bytes);
    }

    fn sub_total_saturating(&self, delta: u64) {
        let mut cur = self.total_used.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(delta);
            match self.total_used.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    fn run_eviction_ladder(&self, target_bytes: u64) -> u64 {
        let live: Vec<Arc<dyn MemoryEvictor>> = {
            let mut guard = self.evictors.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::with_capacity(guard.len());
            guard.retain(|w| match w.upgrade() {
                Some(e) => {
                    out.push(e);
                    true
                }
                None => false,
            });
            out.sort_by_key(|e| e.pool().eviction_priority());
            out
        };

        let mut remaining = target_bytes;
        let mut total_freed = 0u64;
        for evictor in live {
            if remaining == 0 {
                break;
            }
            let freed = evictor.evict_bytes(remaining);
            if freed > 0 {
                let p = &self.pools[evictor.pool().index()];
                p.evictions_triggered.fetch_add(1, Ordering::Relaxed);
                p.bytes_evicted.fetch_add(freed, Ordering::Relaxed);
                total_freed = total_freed.saturating_add(freed);
                remaining = remaining.saturating_sub(freed);
            }
        }
        total_freed
    }

    pub fn stats(&self) -> MemoryStats {
        let mut pools = Vec::with_capacity(5);
        let mut total_evictions = 0u64;
        let mut total_bytes_evicted = 0u64;
        let mut total_rejections = 0u64;
        for kind in MemoryPoolKind::ALL {
            let p = &self.pools[kind.index()];
            let ev = p.evictions_triggered.load(Ordering::Relaxed);
            let bev = p.bytes_evicted.load(Ordering::Relaxed);
            let rej = p.rejections.load(Ordering::Relaxed);
            total_evictions = total_evictions.saturating_add(ev);
            total_bytes_evicted = total_bytes_evicted.saturating_add(bev);
            total_rejections = total_rejections.saturating_add(rej);
            pools.push(MemoryPoolStats {
                pool: kind.as_str().to_string(),
                current_bytes: p.current.load(Ordering::Relaxed),
                peak_bytes: p.peak.load(Ordering::Relaxed),
                reservations: p.reservations.load(Ordering::Relaxed),
                evictions_triggered: ev,
                bytes_evicted: bev,
                rejections: rej,
            });
        }
        MemoryStats {
            budget_bytes: self.budget_bytes,
            used_bytes: self.total_used.load(Ordering::Relaxed),
            peak_bytes: self.peak_used.load(Ordering::Relaxed),
            total_evictions,
            total_bytes_evicted,
            total_rejections,
            pools,
        }
    }
}

/// RAII memory reservation handle. Automatically releases reserved bytes back to [`MemoryManager`] on drop.
pub struct MemoryReservation {
    mgr: Arc<MemoryManager>,
    pool: MemoryPoolKind,
    bytes: u64,
}

impl MemoryReservation {
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[inline]
    pub fn pool(&self) -> MemoryPoolKind {
        self.pool
    }

    #[cfg(unix)]
    pub(crate) fn belongs_to(&self, manager: &Arc<MemoryManager>) -> bool {
        Arc::ptr_eq(&self.mgr, manager)
    }

    /// Atomically grows this reservation by `delta` bytes (running the eviction ladder if needed).
    pub fn grow(&mut self, delta: u64) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        let extra = self.mgr.try_reserve(self.pool, delta)?;
        self.absorb(extra);
        Ok(())
    }

    /// Transfer an already admitted reservation without releasing it between check and commit.
    pub(crate) fn absorb(&mut self, mut extra: Self) {
        debug_assert!(Arc::ptr_eq(&self.mgr, &extra.mgr) && self.pool == extra.pool);
        self.bytes += extra.bytes;
        extra.bytes = 0;
    }

    pub(crate) fn resize(&mut self, bytes: u64) -> Result<()> {
        self.grow(bytes.saturating_sub(self.bytes))?;
        self.shrink(self.bytes.saturating_sub(bytes));
        Ok(())
    }

    /// Shrinks this reservation by `delta` bytes, releasing them immediately back to the global pool.
    pub fn shrink(&mut self, delta: u64) {
        let actual = delta.min(self.bytes);
        if actual > 0 {
            self.bytes -= actual;
            self.mgr.release_raw(self.pool, actual);
        }
    }

    /// Explicitly releases all reserved bytes.
    pub fn release(mut self) {
        let b = self.bytes;
        self.bytes = 0;
        self.mgr.release_raw(self.pool, b);
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let b = self.bytes;
            self.bytes = 0;
            self.mgr.release_raw(self.pool, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCacheEvictor {
        pool: MemoryPoolKind,
        held: Mutex<Vec<MemoryReservation>>,
    }

    impl MemoryEvictor for TestCacheEvictor {
        fn pool(&self) -> MemoryPoolKind {
            self.pool
        }

        fn evict_bytes(&self, target_bytes: u64) -> u64 {
            let mut guard = self.held.lock().unwrap_or_else(|e| e.into_inner());
            let mut freed = 0u64;
            while freed < target_bytes {
                let Some(res) = guard.pop() else {
                    break;
                };
                freed += res.bytes();
                drop(res);
            }
            freed
        }
    }

    #[test]
    fn test_raii_zero_leak_and_eviction_ladder() {
        let mgr = MemoryManager::new(1024);
        let cache = Arc::new(TestCacheEvictor {
            pool: MemoryPoolKind::BlockAndPartitionCache,
            held: Mutex::new(Vec::new()),
        });
        mgr.register_evictor(Arc::downgrade(&cache) as Weak<dyn MemoryEvictor>);

        {
            let r1 = mgr
                .try_reserve(MemoryPoolKind::BlockAndPartitionCache, 600)
                .unwrap();
            cache.held.lock().unwrap().push(r1);
            assert_eq!(mgr.used_bytes(), 600);

            // Requesting 700 B exceeds 1024 B budget -> triggers cooperative eviction of the 600 B cache!
            let mut r2 = mgr
                .try_reserve(MemoryPoolKind::CompactionSpill, 700)
                .unwrap();
            assert_eq!(mgr.used_bytes(), 700);
            assert_eq!(mgr.stats().total_evictions, 1);

            r2.shrink(200);
            assert_eq!(mgr.used_bytes(), 500);
            r2.grow(300).unwrap();
            assert_eq!(mgr.used_bytes(), 800);

            // Exceeding remaining 224 B with no evictors left fails with ResourceExhausted.
            let err = mgr.try_reserve(MemoryPoolKind::InflightIo, 500);
            assert!(matches!(err, Err(KallimaError::ResourceExhausted { .. })));
        }

        // Everything dropped -> strictly 0 bytes leaked!
        assert_eq!(mgr.used_bytes(), 0);
        assert_eq!(mgr.pool_bytes(MemoryPoolKind::CompactionSpill), 0);
    }

    #[test]
    fn test_deterministic_oom_fault_injection() {
        let mgr = MemoryManager::new(10_000);
        mgr.inject_oom_after(1);
        let _ok = mgr.try_reserve(MemoryPoolKind::InflightIo, 100).unwrap();
        let oom = mgr.try_reserve(MemoryPoolKind::InflightIo, 100);
        assert!(matches!(
            oom,
            Err(KallimaError::ResourceExhausted {
                pool: "inflight_io",
                ..
            })
        ));
        // Auto-cleared after firing once.
        let _ok2 = mgr.try_reserve(MemoryPoolKind::InflightIo, 100).unwrap();
    }
}
