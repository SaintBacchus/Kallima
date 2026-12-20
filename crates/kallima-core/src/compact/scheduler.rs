//! Layer 4 autonomous maintenance scheduler (event-driven, zero dormant scanning).
//!
//! - **Bounded dirty set**: `Mutex<HashMap<String, DirtyNsState>>` hard-capped at
//!   [`MAX_TRACKED_DIRTY_NAMESPACES`]; entries are (re)written in O(1) on every successful WAL commit
//!   and hydrated read, and removed the moment a namespace is clean. Dormant namespaces never enter.
//! - **Urgency scoring**: `wals / T_wal + bytes / T_bytes + max(0, segs - T_max_seg + 1) + tomb / T_tomb`;
//!   the highest-urgency namespace with `urgency >= 1.0` and no active backoff is compacted under
//!   `IoPriority::Background` (at most one per tick, so foreground P99 is isolated).
//! - **Clean CAS surrender**: `PreconditionFailed` / `ConflictExhausted` means another process won the
//!   manifest CAS; the entry is dropped (zero wasted retries). Transient failures back off exponentially
//!   (`2^failures * tick`, capped at 60 s) using the injected `Clock`.
//! - **Budgeted orphan sweeper**: only locally touched namespaces (bounded ring) are swept, at most once
//!   per `orphan_sweep_interval_secs`, under a per-minute `LIST` token budget.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::cache::NamespaceCacheManager;
use crate::clock::Clock;
use crate::compact::Compactor;
use crate::config::{CompactionConfig, SchedulerConfig};
use crate::error::KallimaError;
use crate::storage::with_io_priority;
use crate::storage::IoPriority;

pub const MAX_TRACKED_DIRTY_NAMESPACES: usize = 4096;
pub const MAX_TRACKED_TOUCHED_NAMESPACES: usize = 4096;
const MAX_BACKOFF_MS: i64 = 60_000;
/// Floor on the age an object must reach before the autonomous sweeper may delete it.
const ORPHAN_SWEEP_MIN_AGE_MS_FLOOR: i64 = 60_000;
const LIST_BUDGET_WINDOW_MS: i64 = 60_000;
/// `Compactor::sweep_namespace_orphans` issues exactly two `LIST`s (object metas + namespace inspect).
pub const LIST_CALLS_PER_ORPHAN_SWEEP: u32 = 2;
const URGENCY_THRESHOLD: f64 = 1.0;

/// Compaction pressure of one namespace as seen by the write path or a Hot handle.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DirtySnapshot {
    pub uncompacted_wals: usize,
    pub uncompacted_bytes: usize,
    pub segment_count: usize,
    pub tombstone_ratio: f64,
}

impl DirtySnapshot {
    /// `compaction.concurrency`-independent snapshot of an open Hot namespace.
    pub fn from_hot_state(
        delta: &crate::cache::delta::DeltaOverlay,
        segments: &[crate::cache::ActiveSegment],
    ) -> Self {
        let mut doc_total = 0usize;
        let mut del_total = 0usize;
        for seg in segments {
            doc_total = doc_total.saturating_add(seg.reader.docs.len());
            del_total = del_total.saturating_add(seg.del_bitmap.len());
        }
        // Tombstones already recorded in `.del` bitmaps plus deletes still sitting in the
        // uncompacted delta (both are purged by the major compaction this ratio triggers).
        let del_total = del_total.saturating_add(delta.deleted_ids.len());
        let doc_total = doc_total.saturating_add(delta.upserts.len());
        let tombstone_ratio = if doc_total == 0 {
            0.0
        } else {
            del_total as f64 / doc_total as f64
        };
        Self {
            uncompacted_wals: delta.uncompacted_wal_count,
            uncompacted_bytes: delta.uncompacted_wal_bytes,
            segment_count: segments.len(),
            tombstone_ratio,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DirtyNsState {
    pub snapshot: DirtySnapshot,
    pub backoff_until_ms: i64,
    pub consecutive_failures: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub auto_compactions_triggered: u64,
    pub auto_compactions_completed: u64,
    pub auto_orphan_sweeps: u64,
    pub cas_surrenders: u64,
    pub transient_backoffs: u64,
    pub dirty_namespaces: usize,
    pub tracked_touched_namespaces: usize,
    pub orphan_list_calls_last_min: u32,
}

/// How the auto-compaction attempted by a tick ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionOutcome {
    Compacted,
    Surrendered,
    BackedOff,
    Evicted,
}

/// Result of one scheduler tick (observability for tests & metrics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TickReport {
    pub compaction: Option<CompactionOutcome>,
    pub compactions_completed: u64,
    pub cas_surrenders: u64,
    pub transient_backoffs: u64,
    pub orphan_sweeps: u64,
    pub orphan_objects_deleted: usize,
}

struct TouchEntry {
    last_sweep_ms: i64,
    touch_seq: u64,
}

struct Counters {
    auto_compactions_triggered: u64,
    auto_compactions_completed: u64,
    auto_orphan_sweeps: u64,
    cas_surrenders: u64,
    transient_backoffs: u64,
}

pub struct MaintenanceScheduler {
    cfg: SchedulerConfig,
    compaction: CompactionConfig,
    clock: Arc<dyn Clock>,
    dirty: Mutex<HashMap<String, DirtyNsState>>,
    touched: Mutex<HashMap<String, TouchEntry>>,
    touch_seq: AtomicU64,
    list_calls: Mutex<VecDeque<i64>>,
    counters: Mutex<Counters>,
    jitter_state: AtomicU64,
}

impl MaintenanceScheduler {
    pub fn new(cfg: SchedulerConfig, compaction: CompactionConfig, clock: Arc<dyn Clock>) -> Self {
        Self {
            cfg,
            compaction,
            clock,
            dirty: Mutex::new(HashMap::new()),
            touched: Mutex::new(HashMap::new()),
            touch_seq: AtomicU64::new(1),
            list_calls: Mutex::new(VecDeque::new()),
            counters: Mutex::new(Counters {
                auto_compactions_triggered: 0,
                auto_compactions_completed: 0,
                auto_orphan_sweeps: 0,
                cas_surrenders: 0,
                transient_backoffs: 0,
            }),
            jitter_state: AtomicU64::new(0xD1B5_4A32_D192_ED03),
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    /// Whether any background loop should run at all (idle engine = zero background tasks).
    pub fn enabled(&self) -> bool {
        self.cfg.auto_compact || self.cfg.auto_orphan_sweep
    }

    pub fn tick_interval_ms(&self) -> u64 {
        self.cfg.tick_interval_ms.max(1)
    }

    /// Returns `tick_interval_ms + [0, jitter_max_ms]` to desynchronize multi-namespace
    /// background compaction loops and prevent compaction storms.
    pub fn next_tick_sleep_ms(&self) -> u64 {
        let base = self.tick_interval_ms();
        let jmax = self.cfg.jitter_max_ms;
        if jmax == 0 {
            return base;
        }
        let s = self
            .jitter_state
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
        let mixed = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let jitter = (mixed >> 33) % (jmax + 1);
        base.saturating_add(jitter)
    }

    /// Urgency score of a snapshot; `>= 1.0` makes the namespace eligible for auto-compaction.
    /// Thresholds of `0` disable their term (matching the write-path trigger semantics).
    pub fn urgency(&self, snap: &DirtySnapshot) -> f64 {
        let t_wal = self.compaction.wal_count_threshold;
        let t_bytes = self.compaction.wal_bytes_threshold;
        let t_max_seg = self.compaction.max_segments.max(1);
        let t_tomb = self.cfg.tombstone_trigger_ratio.max(f64::EPSILON);
        let wal_term = if t_wal > 0 {
            snap.uncompacted_wals as f64 / t_wal as f64
        } else {
            0.0
        };
        let bytes_term = if t_bytes > 0 {
            snap.uncompacted_bytes as f64 / t_bytes as f64
        } else {
            0.0
        };
        let seg_term = if snap.segment_count >= t_max_seg {
            (snap.segment_count - t_max_seg + 1) as f64
        } else {
            0.0
        };
        let tomb_term = snap.tombstone_ratio / t_tomb;
        wal_term + bytes_term + seg_term + tomb_term
    }

    /// Whether a namespace carries no maintenance work at all: no uncompacted WALs under the
    /// enabled WAL thresholds and tombstones below the trigger. The segment-count term only raises
    /// the urgency of namespaces that are already dirty, so a stable namespace sitting at
    /// `max_segments` is never tracked (and never re-compacted in a loop). Thresholds of `0` opt
    /// out of the corresponding trigger, matching the write-path semantics.
    pub fn is_clean(&self, snap: &DirtySnapshot) -> bool {
        let wal_work = (self.compaction.wal_count_threshold > 0 && snap.uncompacted_wals > 0)
            || (self.compaction.wal_bytes_threshold > 0 && snap.uncompacted_bytes > 0);
        let tombstones_due =
            snap.tombstone_ratio >= self.cfg.tombstone_trigger_ratio.max(f64::EPSILON);
        !wal_work && !tombstones_due
    }

    /// O(1) write-path / hydration hook: records the latest pressure snapshot for `ns`, dropping
    /// the entry when clean. The map is hard-capped; when full, the lowest-urgency entry is evicted.
    pub fn observe(&self, ns: &str, snap: DirtySnapshot) {
        if self.is_clean(&snap) {
            self.dirty
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(ns);
            return;
        }
        let mut dirty = self.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.get_mut(ns) {
            Some(state) => state.snapshot = snap,
            None => {
                if dirty.len() >= MAX_TRACKED_DIRTY_NAMESPACES {
                    if let Some(victim) = dirty
                        .iter()
                        .filter(|(k, _)| k.as_str() != ns)
                        .min_by(|(_, a), (_, b)| {
                            self.urgency(&a.snapshot)
                                .total_cmp(&self.urgency(&b.snapshot))
                                .then_with(|| a.backoff_until_ms.cmp(&b.backoff_until_ms))
                        })
                        .map(|(k, _)| k.clone())
                    {
                        dirty.remove(&victim);
                    }
                }
                dirty.insert(
                    ns.to_string(),
                    DirtyNsState {
                        snapshot: snap,
                        ..Default::default()
                    },
                );
            }
        }
    }

    /// O(1) write-path hook: records the post-commit pressure snapshot and marks the namespace as
    /// locally touched, each only when its scheduler feature is enabled (zero cost otherwise).
    pub fn note_write(&self, ns: &str, snap: DirtySnapshot) {
        if self.cfg.auto_orphan_sweep {
            self.mark_touched(ns);
        }
        if self.cfg.auto_compact {
            self.observe(ns, snap);
        }
    }

    /// Drops `ns` entirely (namespace deleted or evicted from the dirty set).
    pub fn remove(&self, ns: &str) {
        self.dirty
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(ns);
    }

    /// Marks `ns` as locally touched so the budgeted orphan sweeper may visit it later.
    pub fn mark_touched(&self, ns: &str) {
        let now = self.clock.now_ms();
        let seq = self.touch_seq.fetch_add(1, Ordering::Relaxed);
        let mut touched = self.touched.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = touched.get_mut(ns) {
            entry.touch_seq = seq;
            return;
        }
        if touched.len() >= MAX_TRACKED_TOUCHED_NAMESPACES {
            if let Some(victim) = touched
                .iter()
                .min_by_key(|(_, e)| e.touch_seq)
                .map(|(k, _)| k.clone())
            {
                touched.remove(&victim);
            }
        }
        touched.insert(
            ns.to_string(),
            TouchEntry {
                last_sweep_ms: now.saturating_sub(self.sweep_interval_ms()),
                touch_seq: seq,
            },
        );
    }

    pub fn forget_touched(&self, ns: &str) {
        self.touched
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(ns);
    }

    fn sweep_interval_ms(&self) -> i64 {
        (self.cfg.orphan_sweep_interval_secs as i64).saturating_mul(1000)
    }

    fn sweep_min_age_ms(&self) -> i64 {
        ((self.compaction.gc_grace_period_secs as i64) * 1000).max(ORPHAN_SWEEP_MIN_AGE_MS_FLOOR)
    }

    /// Highest-urgency eligible tracked namespace (`urgency >= 1.0`, backoff expired) — a pure
    /// function of the dirty map and the clock, with no IO.
    pub fn most_urgent(&self, now_ms: i64) -> Option<(String, f64)> {
        let dirty = self.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty
            .iter()
            .filter(|(_, s)| s.backoff_until_ms <= now_ms)
            .map(|(ns, s)| (ns.clone(), self.urgency(&s.snapshot)))
            .filter(|(_, u)| *u >= URGENCY_THRESHOLD)
            .max_by(|(a_ns, a_u), (b_ns, b_u)| a_u.total_cmp(b_u).then_with(|| b_ns.cmp(a_ns)))
    }

    /// Refreshes tracked entries from the bounded Hot set (active namespaces only — never a
    /// bucket-wide or dormant scan) and returns the best compaction candidate.
    fn pick_compaction_candidate(&self, cache: &NamespaceCacheManager) -> Option<(String, f64)> {
        for (ns, handle) in cache.hot_handles() {
            if handle.deleted.load(Ordering::Acquire) {
                self.remove(ns.as_str());
                continue;
            }
            let snap = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                DirtySnapshot::from_hot_state(&st.delta, &st.segments)
            };
            self.observe(ns.as_str(), snap);
        }
        self.most_urgent(self.clock.now_ms())
    }

    fn pick_sweep_candidate(&self) -> Option<String> {
        let now = self.clock.now_ms();
        let interval = self.sweep_interval_ms();
        let touched = self.touched.lock().unwrap_or_else(|e| e.into_inner());
        touched
            .iter()
            .filter(|(_, e)| now.saturating_sub(e.last_sweep_ms) >= interval)
            .min_by_key(|(_, e)| (e.last_sweep_ms, e.touch_seq))
            .map(|(ns, _)| ns.clone())
    }

    fn list_budget_available(&self, now: i64) -> bool {
        let mut calls = self.list_calls.lock().unwrap_or_else(|e| e.into_inner());
        while calls
            .front()
            .is_some_and(|t| now.saturating_sub(*t) >= LIST_BUDGET_WINDOW_MS)
        {
            calls.pop_front();
        }
        (calls.len() as u32) + LIST_CALLS_PER_ORPHAN_SWEEP
            <= self.cfg.max_orphan_list_per_min.max(1)
    }

    fn record_list_calls(&self, now: i64, n: u32) {
        let mut calls = self.list_calls.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..n {
            calls.push_back(now);
        }
    }

    fn bump(counter: &mut u64) {
        *counter = counter.saturating_add(1);
    }

    fn note_outcome(
        &self,
        result: &Result<crate::compact::CompactionReport, KallimaError>,
        ns: &str,
        now: i64,
    ) -> CompactionOutcome {
        let mut counters = self.counters.lock().unwrap_or_else(|e| e.into_inner());
        match result {
            Ok(rep) => {
                Self::bump(&mut counters.auto_compactions_completed);
                if rep.performed {
                    self.remove(ns);
                } else {
                    // Nothing to do (another process already compacted): pause one tick so the
                    // refreshed Hot view is re-evaluated instead of re-listing every tick.
                    if let Some(state) = self
                        .dirty
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(ns)
                    {
                        state.backoff_until_ms = now + self.tick_interval_ms() as i64;
                    }
                }
                CompactionOutcome::Compacted
            }
            Err(KallimaError::PreconditionFailed(_)) | Err(KallimaError::ConflictExhausted(_)) => {
                Self::bump(&mut counters.cas_surrenders);
                self.remove(ns);
                CompactionOutcome::Surrendered
            }
            Err(KallimaError::NamespaceDeleted(_)) | Err(KallimaError::NamespaceNotFound(_)) => {
                self.remove(ns);
                self.forget_touched(ns);
                CompactionOutcome::Evicted
            }
            Err(_) => {
                Self::bump(&mut counters.transient_backoffs);
                let tick = self.tick_interval_ms() as i64;
                if let Some(state) = self
                    .dirty
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_mut(ns)
                {
                    state.consecutive_failures = state.consecutive_failures.saturating_add(1);
                    let exp = 1i64
                        .checked_shl(state.consecutive_failures.min(16))
                        .unwrap_or(i64::MAX);
                    let backoff = tick.saturating_mul(exp).min(MAX_BACKOFF_MS);
                    state.backoff_until_ms = now.saturating_add(backoff);
                }
                CompactionOutcome::BackedOff
            }
        }
    }

    /// Runs at most one auto-compaction and one budgeted orphan sweep. Returns the per-tick report.
    pub async fn run_tick(
        &self,
        compactor: &Compactor,
        cache: &NamespaceCacheManager,
    ) -> TickReport {
        let now = self.clock.now_ms();
        let mut report = TickReport::default();

        if self.cfg.auto_compact {
            let candidate = self.pick_compaction_candidate(cache);
            if let Some((ns, _urgency)) = candidate {
                Self::bump(
                    &mut self
                        .counters
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .auto_compactions_triggered,
                );
                // Tombstone pressure needs a major compaction: the tiered compactor leaves existing
                // `.del` bitmaps untouched unless forced, which would otherwise no-op every tick.
                let tombstones_due = self
                    .dirty
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&ns)
                    .is_some_and(|st| {
                        st.snapshot.tombstone_ratio
                            >= self.cfg.tombstone_trigger_ratio.max(f64::EPSILON)
                    });
                let result = with_io_priority(IoPriority::Background, async {
                    if tombstones_due {
                        compactor.compact_namespace_full(&ns).await
                    } else {
                        compactor.compact_namespace(&ns).await
                    }
                })
                .await;
                report.compaction = Some(self.note_outcome(&result, &ns, now));
                let stale_view = match &result {
                    Err(KallimaError::PreconditionFailed(_))
                    | Err(KallimaError::ConflictExhausted(_)) => {
                        // Another process compacted first: pull its newer manifest so local writes stay coherent.
                        true
                    }
                    Ok(rep) => !rep.performed,
                    Err(_) => false,
                };
                if stale_view {
                    if let Some(handle) = cache.peek_hot(&ns) {
                        let _ = cache.refresh_if_needed(&handle, true).await;
                    }
                }
                if let Some(handle) = cache.peek_hot(&ns) {
                    let snap = {
                        let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                        DirtySnapshot::from_hot_state(&st.delta, &st.segments)
                    };
                    self.observe(&ns, snap);
                }
            }
        }

        if self.cfg.auto_orphan_sweep && self.list_budget_available(now) {
            if let Some(ns) = self.pick_sweep_candidate() {
                // Charge the two LIST calls the sweeper will issue before running it.
                self.record_list_calls(now, LIST_CALLS_PER_ORPHAN_SWEEP);
                let min_age_ms = self.sweep_min_age_ms();
                let sweep = with_io_priority(
                    IoPriority::Background,
                    compactor.sweep_namespace_orphans(&ns, min_age_ms),
                )
                .await;
                if let Ok(rep) = &sweep {
                    report.orphan_objects_deleted += rep.orphan_objects_deleted;
                }
                if let Some(entry) = self
                    .touched
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_mut(&ns)
                {
                    entry.last_sweep_ms = now;
                }
                Self::bump(
                    &mut self
                        .counters
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .auto_orphan_sweeps,
                );
                report.orphan_sweeps += 1;
            }
        }

        let stats = self.stats();
        report.compactions_completed = stats.auto_compactions_completed;
        report.cas_surrenders = stats.cas_surrenders;
        report.transient_backoffs = stats.transient_backoffs;
        report
    }

    pub fn stats(&self) -> SchedulerStats {
        let counters = self.counters.lock().unwrap_or_else(|e| e.into_inner());
        let now = self.clock.now_ms();
        let list_calls = self.list_calls.lock().unwrap_or_else(|e| e.into_inner());
        let in_window = list_calls
            .iter()
            .filter(|t| now.saturating_sub(**t) < LIST_BUDGET_WINDOW_MS)
            .count() as u32;
        SchedulerStats {
            auto_compactions_triggered: counters.auto_compactions_triggered,
            auto_compactions_completed: counters.auto_compactions_completed,
            auto_orphan_sweeps: counters.auto_orphan_sweeps,
            cas_surrenders: counters.cas_surrenders,
            transient_backoffs: counters.transient_backoffs,
            dirty_namespaces: self.dirty.lock().unwrap_or_else(|e| e.into_inner()).len(),
            tracked_touched_namespaces: self
                .touched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            orphan_list_calls_last_min: in_window,
        }
    }

    pub fn dirty_namespaces(&self) -> Vec<String> {
        let dirty = self.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let mut ns: Vec<(String, f64)> = dirty
            .iter()
            .map(|(k, s)| (k.clone(), self.urgency(&s.snapshot)))
            .collect();
        ns.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ns.into_iter().map(|(k, _)| k).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sched(cfg: SchedulerConfig, comp: CompactionConfig) -> MaintenanceScheduler {
        MaintenanceScheduler::new(cfg, comp, Arc::new(crate::clock::ManualClock::new(1_000)))
    }

    #[test]
    fn test_urgency_thresholds_and_clean_detection() {
        let s = sched(SchedulerConfig::default(), CompactionConfig::default());
        let clean = DirtySnapshot::default();
        assert!(s.is_clean(&clean));

        // 16 WALs hits the count threshold exactly (urgency == 1.0 -> eligible).
        let wal_hit = DirtySnapshot {
            uncompacted_wals: 16,
            ..Default::default()
        };
        assert!((s.urgency(&wal_hit) - 1.0).abs() < 1e-9);
        let wal_below = DirtySnapshot {
            uncompacted_wals: 8,
            ..Default::default()
        };
        assert!(s.urgency(&wal_below) < 1.0);

        // Reaching max_segments = 4 adds exactly 1.0 (proactive widening); one more adds 2.0.
        let seg_hit = DirtySnapshot {
            segment_count: 4,
            ..Default::default()
        };
        assert!((s.urgency(&seg_hit) - 1.0).abs() < 1e-9);
        let seg_over = DirtySnapshot {
            segment_count: 5,
            ..Default::default()
        };
        assert!((s.urgency(&seg_over) - 2.0).abs() < 1e-9);
        // Segment count alone never marks a namespace dirty (it only prioritizes already-dirty ones).
        assert!(s.is_clean(&seg_over));
        let tomb_dirty = DirtySnapshot {
            tombstone_ratio: 0.25,
            ..Default::default()
        };
        assert!(!s.is_clean(&tomb_dirty));

        // Tombstones at the trigger ratio add exactly 1.0.
        let tomb_hit = DirtySnapshot {
            tombstone_ratio: 0.25,
            ..Default::default()
        };
        assert!((s.urgency(&tomb_hit) - 1.0).abs() < 1e-9);

        // Disabled thresholds contribute zero.
        let disabled = sched(
            SchedulerConfig::default(),
            CompactionConfig {
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                ..CompactionConfig::default()
            },
        );
        assert!(disabled.is_clean(&DirtySnapshot {
            uncompacted_wals: 7,
            uncompacted_bytes: 99_999,
            ..Default::default()
        }));
    }

    #[test]
    fn test_most_urgent_prefers_highest_score_and_skips_ineligible() {
        let s = sched(
            SchedulerConfig::default(),
            CompactionConfig {
                wal_count_threshold: 4,
                ..CompactionConfig::default()
            },
        );
        s.observe(
            "low",
            DirtySnapshot {
                uncompacted_wals: 4,
                ..Default::default()
            },
        );
        s.observe(
            "high",
            DirtySnapshot {
                uncompacted_wals: 8,
                ..Default::default()
            },
        );
        s.observe(
            "idle",
            DirtySnapshot {
                uncompacted_wals: 1,
                ..Default::default()
            },
        );
        s.observe("clean", DirtySnapshot::default());
        assert_eq!(
            s.most_urgent(1_000).map(|(ns, u)| (ns, (u * 100.0) as u64)),
            Some(("high".into(), 200))
        );
        s.remove("high");
        assert_eq!(s.most_urgent(1_000).map(|(ns, _)| ns), Some("low".into()));
        s.remove("low");
        assert!(s.most_urgent(1_000).is_none());
        assert_eq!(s.stats().dirty_namespaces, 1);
    }

    #[test]
    fn test_dirty_set_is_bounded_and_evicts_lowest_urgency() {
        let s = sched(SchedulerConfig::default(), CompactionConfig::default());
        for i in 0..(MAX_TRACKED_DIRTY_NAMESPACES + 3) {
            let snap = DirtySnapshot {
                uncompacted_wals: 20 + (i % 5),
                ..Default::default()
            };
            s.observe(&format!("ns_{i:05}"), snap);
        }
        assert_eq!(
            s.dirty.lock().unwrap_or_else(|e| e.into_inner()).len(),
            MAX_TRACKED_DIRTY_NAMESPACES
        );
        // Clean snapshot removes the entry.
        s.observe("ns_00000", DirtySnapshot::default());
        assert_eq!(
            s.dirty.lock().unwrap_or_else(|e| e.into_inner()).len(),
            MAX_TRACKED_DIRTY_NAMESPACES - 1
        );
        s.remove("ns_00001");
        assert!(!s
            .dirty
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key("ns_00001"));
    }

    #[test]
    fn test_orphan_list_budget_is_strict() {
        let s = sched(
            SchedulerConfig {
                auto_orphan_sweep: true,
                max_orphan_list_per_min: 4,
                ..Default::default()
            },
            CompactionConfig::default(),
        );
        // 4 allowed LIST calls -> 2 sweeps (2 LISTs each), third sweep blocked until the window slides.
        let now = 1_000;
        assert!(s.list_budget_available(now));
        s.record_list_calls(now, LIST_CALLS_PER_ORPHAN_SWEEP);
        assert!(s.list_budget_available(now));
        s.record_list_calls(now, LIST_CALLS_PER_ORPHAN_SWEEP);
        assert!(!s.list_budget_available(now));
        // One minute later the window has slid and budget returns.
        let later = now + LIST_BUDGET_WINDOW_MS + 1;
        assert!(s.list_budget_available(later));
        s.record_list_calls(now, 99);
        s.record_list_calls(later, 1);
        assert!(s.list_budget_available(later + 1));
    }

    #[test]
    fn test_touched_ring_is_bounded() {
        let s = sched(SchedulerConfig::default(), CompactionConfig::default());
        for i in 0..(MAX_TRACKED_TOUCHED_NAMESPACES + 5) {
            s.mark_touched(&format!("t_{i}"));
        }
        assert_eq!(
            s.touched.lock().unwrap_or_else(|e| e.into_inner()).len(),
            MAX_TRACKED_TOUCHED_NAMESPACES
        );
        assert!(s.pick_sweep_candidate().is_some());
    }
}
