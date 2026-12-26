//! Layer 1 async IO scheduler v2 (Slice 11):
//! - **4-Tier Priority Isolation**: `Critical` (P0: WAL/Manifest CAS) > `Foreground` (P1: queries,
//!   cold Range / hydration) > `Prewarm` (P2) > `Background` (P3: compaction, GC, orphan sweeps).
//! - **In-Flight Byte Budget + Background Token-Bucket Bandwidth Limiter**: bounds total in-flight
//!   payload memory (`io.max_inflight_bytes`) and smoothly throttles background transfer bandwidth
//!   (`io.max_bg_bytes_per_sec`) without ever impacting `Critical` or `Foreground` latency.
//! - **Range-Level Single-Flight Dedup**: collapses concurrent identical `(object_key, Range<u64>)`
//!   reads into 1 upstream object-store GET (cancellation-safe).
//! - **Optional Hedged Reads**: issues at most 1 hedged replica for small `< 256 KiB` `Foreground`
//!   Range GETs exceeding `io.hedged_read_delay_ms`, strictly capped at a `<= 5%` token budget.
//! - **Cooperative Cancellation & Observability**: honors [`ExecutionContext`] cancel/deadline
//!   and records `io_queue_wait_us` + per-priority latency histograms into [`ObservabilityHub`].

use std::collections::HashMap;
use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

use super::range_cost::{RangeChunk, RangeCost};
use crate::config::IoConfig;
use crate::error::{KallimaError, Result};
use crate::observability::ObservabilityHub;
use crate::runtime::context::RangeWindow;
use crate::runtime::context::{check_current_interrupt_now, current_exec_context, current_profile};
use crate::runtime::{
    ExecutionContext, MemoryManager, MemoryPoolKind, MemoryReservation, QueryMemoryGuard,
};

tokio::task_local! {
    static CURRENT_IO_PRIORITY: IoPriority;
}

/// 4-tier latency priority class of a storage operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoPriority {
    /// P0: WAL Conditional Put, Manifest CAS, Namespace Tombstones.
    Critical,
    /// P1: Online queries, cold Range reads, metadata hydration (default).
    #[default]
    Foreground,
    /// P2: Background cache prefetch / prewarming.
    Prewarm,
    /// P3: Compaction segment uploads, GC deletes, orphan sweeps.
    Background,
}

impl IoPriority {
    #[inline]
    pub fn is_background_class(self) -> bool {
        matches!(self, IoPriority::Prewarm | IoPriority::Background)
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            IoPriority::Critical => "critical",
            IoPriority::Foreground => "foreground",
            IoPriority::Prewarm => "prewarm",
            IoPriority::Background => "background",
        }
    }
}

/// Runs `fut` so that every storage operation awaited inside it uses `priority`.
pub async fn with_io_priority<F: Future>(priority: IoPriority, fut: F) -> F::Output {
    CURRENT_IO_PRIORITY.scope(priority, fut).await
}

/// Priority of the innermost enclosing [`with_io_priority`] scope (`Foreground` outside any scope).
pub fn current_io_priority() -> IoPriority {
    CURRENT_IO_PRIORITY
        .try_with(|p| *p)
        .unwrap_or(IoPriority::Foreground)
}

const TRANSIENT_STATUS_CODES: [&str; 5] = ["429", "500", "502", "503", "504"];
const PERMANENT_STATUS_CODES: [&str; 8] = ["400", "401", "403", "404", "409", "412", "416", "422"];
const PERMANENT_MARKERS: [&str; 10] = [
    "precondition",
    "already exists",
    "not found",
    "not modified",
    "unauthorized",
    "permission denied",
    "access denied",
    "invalid argument",
    "not supported",
    "signature does not match",
];
const TRANSIENT_PHRASES: [&str; 19] = [
    "timeout",
    "timed out",
    "connection reset",
    "broken pipe",
    "connection refused",
    "connection closed",
    "reset by peer",
    "unexpected eof",
    "error sending request",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "too many requests",
    "rate limit",
    "throttl",
    "slow down",
    "(temporary)",
    "temporarily",
];

/// Classifies a `KallimaError` as a transient storage failure worth retrying.
pub fn is_transient_storage_error(err: &KallimaError) -> bool {
    let KallimaError::Storage(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    if PERMANENT_MARKERS.iter().any(|m| lower.contains(m)) {
        return false;
    }
    let statuses: Vec<&str> = crate::error::http_status_tokens(&lower).collect();
    if statuses.iter().any(|t| PERMANENT_STATUS_CODES.contains(t)) {
        return false;
    }
    if statuses.iter().any(|t| TRANSIENT_STATUS_CODES.contains(t)) {
        return true;
    }
    TRANSIENT_PHRASES.iter().any(|p| lower.contains(p))
}

/// Merges `ranges` (sorted by start) whose gap is `<= max_gap` into minimal contiguous spans.
pub fn coalesce_ranges(ranges: &[Range<u64>], max_gap: u64) -> Vec<Range<u64>> {
    let mut sorted: Vec<Range<u64>> = ranges.iter().filter(|r| r.end > r.start).cloned().collect();
    sorted.sort_by_key(|r| r.start);
    let mut out: Vec<Range<u64>> = Vec::with_capacity(sorted.len());
    for r in sorted {
        match out.last_mut() {
            Some(last) if r.start <= last.end.saturating_add(max_gap) => {
                last.end = last.end.max(r.end);
            }
            _ => out.push(r),
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct RangeFetch {
    pub span: Range<u64>,
    pub data: Option<Bytes>,
}

/// RAII permit proving a storage op holds one slot of its priority pool.
pub struct IoPermit {
    _permit: OwnedSemaphorePermit,
    gauge: Arc<AtomicU64>,
}

impl Drop for IoPermit {
    fn drop(&mut self) {
        self.gauge.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Token-bucket bandwidth rate limiter for background/prewarm transfers.
struct TokenBucketLimiter {
    bytes_per_sec: u64,
    state: Mutex<(f64, Instant)>,
}

impl TokenBucketLimiter {
    fn new(bytes_per_sec: u64) -> Self {
        let cap = (bytes_per_sec as f64).max(1.0);
        Self {
            bytes_per_sec,
            state: Mutex::new((cap, Instant::now())),
        }
    }

    /// Computes wait duration to transfer `bytes` without mutating tokens across await points.
    fn reserve_wait(&self, bytes: u64) -> Duration {
        if self.bytes_per_sec == 0 || bytes == 0 {
            return Duration::ZERO;
        }
        let now = Instant::now();
        let rate = self.bytes_per_sec as f64;
        // Cap initial burst at 0.25s of bandwidth (at least 64 KiB) so rate limiting engages smoothly.
        let burst = (rate * 0.25).max(65_536.0);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed = now.saturating_duration_since(st.1).as_secs_f64();
        st.0 = (st.0 + elapsed * rate).min(burst);
        st.1 = now;
        let cost = bytes as f64;
        st.0 -= cost;
        if st.0 >= 0.0 {
            Duration::ZERO
        } else {
            let deficit = -st.0;
            Duration::from_secs_f64((deficit / rate).min(30.0))
        }
    }
}

// Raw scheduler callers return only bytes. Never let them lead a split
// storage read, which needs object metadata even for a full-sized chunk.
type RangeDedupKey = (String, Range<u64>, bool);
type SharedRangeResult = std::result::Result<Option<RangeChunk>, SharedRangeError>;

enum SharedRangeError {
    Storage(String),
    Exhausted(&'static str, u64, u64),
}

// The transfer semaphore limits active I/O only. The memory charge belongs to
// the backing allocation, including clones, single-flight waiters and slices.
struct RetainedBody {
    bytes: Bytes,
    _memory: Option<MemoryReservation>,
    _query: Option<Arc<QueryMemoryGuard>>,
}

impl AsRef<[u8]> for RetainedBody {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

pub(super) fn retain_body(
    bytes: Bytes,
    mut memory: Option<MemoryReservation>,
    query: Option<Arc<QueryMemoryGuard>>,
) -> Result<Bytes> {
    if bytes.is_empty() {
        return Ok(Bytes::new());
    }
    if let Some(held) = &mut memory {
        // A short final chunk releases the unused part of its estimate.
        let unused = held
            .bytes()
            .checked_sub(bytes.len() as u64)
            .ok_or_else(|| {
                KallimaError::CorruptArtifact("response exceeded its admitted length".into())
            })?;
        held.shrink(unused);
    } else if query.as_ref().is_none_or(|q| q.bytes() == 0) {
        return Ok(bytes);
    }
    Ok(Bytes::from_owner(RetainedBody {
        bytes,
        _memory: memory,
        _query: query,
    }))
}

// Keep transport permits separate from the backing allocation. A staged
// upload moves memory into the blocking reader, then the payload's owner.
// Normal PUTs keep their original admission through the retry loop.
pub(super) struct Transfer {
    _permit: IoPermit,
    _byte_permit: Option<OwnedSemaphorePermit>,
    pub(super) memory: Option<MemoryReservation>,
    priority: IoPriority,
    bytes: u64,
    started: Instant,
}

// Each physical attempt takes its own reservation, including local readers
// which may outlive the async request after cancellation or a losing hedge.
pub(super) type PendingRange = (RangeChunk, Option<MemoryReservation>);

struct InflightRangeEntry {
    tx: watch::Sender<Option<SharedRangeResult>>,
    rx: watch::Receiver<Option<SharedRangeResult>>,
}

struct RangeLeaderGuard<'a> {
    map: &'a Mutex<HashMap<RangeDedupKey, Arc<InflightRangeEntry>>>,
    key: RangeDedupKey,
    entry: Arc<InflightRangeEntry>,
    completed: bool,
}

impl Drop for RangeLeaderGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cur) = g.get(&self.key) {
            if Arc::ptr_eq(cur, &self.entry) {
                g.remove(&self.key);
            }
        }
        // If the leader was dropped/cancelled before completing, leave the watch value as `None`;
        // once `entry` drops, followers observe `changed() -> Err(RecvError)` and cleanly retry!
        let _ = self.completed;
    }
}

struct RuntimeHooks {
    memory: Arc<MemoryManager>,
    observability: Arc<ObservabilityHub>,
}

const MAX_BACKOFF_MS: u64 = 10_000;
const INFLIGHT_BYTE_UNIT: u64 = 4096;
const HEDGED_MAX_RANGE_BYTES: u64 = 256 * 1024;
const HEDGE_TOKEN_COST: i64 = 20; // <= 5% steady-state overhead
const HEDGE_TOKEN_MAX: i64 = 100;
// Low byte counts successful probes still needed (at most 32), high bits
// identify the throttle event. Old completions must not reopen the window.
const RECOVERY_MASK: u64 = 0xff;

/// Per-`StorageClient` scheduler v2.
pub struct IoScheduler {
    pub(super) shared: Arc<SharedIo>,
    range_dedup: Mutex<HashMap<RangeDedupKey, Arc<InflightRangeEntry>>>,
    runtime_hooks: RwLock<Option<RuntimeHooks>>,
}

/// Transport admission and statistics remain shared across engines.
/// In-flight response owners and their memory budgets never cross engines.
pub(super) struct SharedIo {
    cfg: IoConfig,
    crit: Arc<Semaphore>,
    fg: Arc<Semaphore>,
    prewarm: Arc<Semaphore>,
    bg: Arc<Semaphore>,
    crit_inflight: Arc<AtomicU64>,
    fg_inflight: Arc<AtomicU64>,
    prewarm_inflight: Arc<AtomicU64>,
    bg_inflight: Arc<AtomicU64>,
    inflight_byte_sem: Arc<Semaphore>,
    inflight_byte_max_permits: u32,
    byte_unit: u64,
    pub(super) range_cost: RangeCost,
    standalone_window: RangeWindow,
    recovery_state: AtomicU64,
    bg_limiter: TokenBucketLimiter,
    hedge_credits: AtomicI64,
    retries: AtomicU64,
    bg_io_ops: AtomicU64,
    range_dedup_hits: AtomicU64,
    hedged_reads: AtomicU64,
    bg_throttled_us: AtomicU64,
    injected_transient_failures: AtomicU64,
    jitter_state: AtomicU64,
}

impl std::fmt::Debug for IoScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IoScheduler")
            .field("cfg", &self.shared.cfg)
            .field("retries", &self.shared.retries.load(Ordering::Relaxed))
            .field("bg_io_ops", &self.shared.bg_io_ops.load(Ordering::Relaxed))
            .field(
                "range_dedup_hits",
                &self.shared.range_dedup_hits.load(Ordering::Relaxed),
            )
            .field(
                "hedged_reads",
                &self.shared.hedged_reads.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl IoScheduler {
    pub fn new(cfg: IoConfig) -> Self {
        let fg_conc = cfg.max_foreground_concurrency.max(1);
        let crit_conc = fg_conc.saturating_mul(2).max(32);
        let prewarm_conc = cfg.max_prewarm_concurrency.max(1);
        let bg_conc = cfg.max_background_concurrency.max(1);

        // Adaptive reads use byte precision for ordinary budgets. Round capacity
        // down and request size up when the semaphore needs coarser units.
        let max_units = (u32::MAX as u64 / 2).min(Semaphore::MAX_PERMITS as u64);
        let byte_unit = if cfg.adaptive_ranges {
            cfg.max_inflight_bytes.div_ceil(max_units).max(1)
        } else {
            INFLIGHT_BYTE_UNIT
        };
        let max_permits = if cfg.adaptive_ranges {
            cfg.max_inflight_bytes / byte_unit
        } else {
            cfg.max_inflight_bytes.div_ceil(byte_unit)
        }
        .clamp(1, max_units) as usize;

        Self {
            shared: Arc::new(SharedIo {
                crit: Arc::new(Semaphore::new(crit_conc)),
                fg: Arc::new(Semaphore::new(fg_conc)),
                prewarm: Arc::new(Semaphore::new(prewarm_conc)),
                bg: Arc::new(Semaphore::new(bg_conc)),
                crit_inflight: Arc::new(AtomicU64::new(0)),
                fg_inflight: Arc::new(AtomicU64::new(0)),
                prewarm_inflight: Arc::new(AtomicU64::new(0)),
                bg_inflight: Arc::new(AtomicU64::new(0)),
                inflight_byte_sem: Arc::new(Semaphore::new(max_permits)),
                inflight_byte_max_permits: max_permits as u32,
                byte_unit,
                range_cost: RangeCost::default(),
                standalone_window: RangeWindow::default(),
                recovery_state: AtomicU64::new(0),
                bg_limiter: TokenBucketLimiter::new(cfg.max_bg_bytes_per_sec),
                // Start with 1 hedge credit (= 20 units) so the first slow tail read can hedge while
                // enforcing <= 5% steady-state overhead thereafter (+1 per fg range, -20 per hedge).
                hedge_credits: AtomicI64::new(HEDGE_TOKEN_COST),
                cfg,
                retries: AtomicU64::new(0),
                bg_io_ops: AtomicU64::new(0),
                range_dedup_hits: AtomicU64::new(0),
                hedged_reads: AtomicU64::new(0),
                bg_throttled_us: AtomicU64::new(0),
                injected_transient_failures: AtomicU64::new(0),
                jitter_state: AtomicU64::new(0x9E37_79B9_7F4A_7C15),
            }),
            range_dedup: Mutex::new(HashMap::new()),
            runtime_hooks: RwLock::new(None),
        }
    }

    /// Attaches [`MemoryManager`] (`InflightIo` pool) and [`ObservabilityHub`] (storage & queue-wait histograms).
    pub(super) fn for_engine(
        &self,
        memory: Arc<MemoryManager>,
        observability: Arc<ObservabilityHub>,
    ) -> Self {
        Self {
            shared: self.shared.clone(),
            range_dedup: Mutex::new(HashMap::new()),
            runtime_hooks: RwLock::new(Some(RuntimeHooks {
                memory,
                observability,
            })),
        }
    }

    pub fn attach_runtime(&self, memory: Arc<MemoryManager>, observability: Arc<ObservabilityHub>) {
        let mut guard = self
            .runtime_hooks
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(RuntimeHooks {
            memory,
            observability,
        });
    }

    fn runtime_hooks(&self) -> Option<(Arc<MemoryManager>, Arc<ObservabilityHub>)> {
        let guard = self.runtime_hooks.read().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|h| (h.memory.clone(), h.observability.clone()))
    }

    pub fn config(&self) -> &IoConfig {
        &self.shared.cfg
    }

    pub fn retries(&self) -> u64 {
        self.shared.retries.load(Ordering::Relaxed)
    }

    pub fn bg_io_ops(&self) -> u64 {
        self.shared.bg_io_ops.load(Ordering::Relaxed)
    }

    pub fn range_dedup_hits(&self) -> u64 {
        self.shared.range_dedup_hits.load(Ordering::Relaxed)
    }

    pub fn hedged_reads(&self) -> u64 {
        self.shared.hedged_reads.load(Ordering::Relaxed)
    }

    pub fn bg_throttled_us(&self) -> u64 {
        self.shared.bg_throttled_us.load(Ordering::Relaxed)
    }

    /// Number of operations currently holding a permit in `priority`'s pool.
    pub fn inflight(&self, priority: IoPriority) -> u64 {
        match priority {
            IoPriority::Critical => self.shared.crit_inflight.load(Ordering::Relaxed),
            IoPriority::Foreground => self.shared.fg_inflight.load(Ordering::Relaxed),
            IoPriority::Prewarm => self.shared.prewarm_inflight.load(Ordering::Relaxed),
            IoPriority::Background => self.shared.bg_inflight.load(Ordering::Relaxed),
        }
    }

    /// Deterministic fault injection: the next `n` storage operations each fail once with a
    /// transient `503` before their real work runs.
    pub fn inject_transient_failures(&self, n: u64) {
        self.shared
            .injected_transient_failures
            .fetch_add(n, Ordering::Relaxed);
    }

    pub fn remaining_injected_failures(&self) -> u64 {
        self.shared
            .injected_transient_failures
            .load(Ordering::Relaxed)
    }

    fn take_injected_failure(&self) -> bool {
        let mut cur = self
            .shared
            .injected_transient_failures
            .load(Ordering::Relaxed);
        loop {
            if cur == 0 {
                return false;
            }
            match self
                .shared
                .injected_transient_failures
                .compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub async fn acquire(&self, priority: IoPriority) -> Result<IoPermit> {
        check_current_interrupt_now()?;
        let (sem, gauge) = match priority {
            IoPriority::Critical => (&self.shared.crit, &self.shared.crit_inflight),
            IoPriority::Foreground => (&self.shared.fg, &self.shared.fg_inflight),
            IoPriority::Prewarm => (&self.shared.prewarm, &self.shared.prewarm_inflight),
            IoPriority::Background => (&self.shared.bg, &self.shared.bg_inflight),
        };
        let t_wait = Instant::now();
        let permit = if let Some(ctx) = current_exec_context() {
            tokio::select! {
                res = sem.clone().acquire_owned() => {
                    res.map_err(|_| KallimaError::Storage("io scheduler semaphore closed".into()))?
                }
                _ = ctx.cancel_token.cancelled() => {
                    return Err(KallimaError::Cancelled(format!("io acquire cancelled (trace_id={})", ctx.trace_id)));
                }
            }
        } else {
            sem.clone()
                .acquire_owned()
                .await
                .map_err(|_| KallimaError::Storage("io scheduler semaphore closed".into()))?
        };
        let wait_us = t_wait.elapsed().as_micros() as u64;
        self.record_io_queue_wait(wait_us);
        gauge.fetch_add(1, Ordering::Relaxed);
        Ok(IoPermit {
            _permit: permit,
            gauge: gauge.clone(),
        })
    }

    pub(super) async fn acquire_inflight_bytes(
        &self,
        est_bytes: u64,
    ) -> Result<(Option<OwnedSemaphorePermit>, Option<MemoryReservation>)> {
        if est_bytes == 0 {
            return Ok((None, None));
        }
        let byte_permit = if self.shared.cfg.max_inflight_bytes > 0 {
            let units = est_bytes
                .div_ceil(self.shared.byte_unit)
                .clamp(1, self.shared.inflight_byte_max_permits as u64)
                as u32;
            let t_wait = Instant::now();
            let p = if let Some(ctx) = current_exec_context() {
                tokio::select! {
                    res = self.shared.inflight_byte_sem.clone().acquire_many_owned(units) => {
                        res.map_err(|_| KallimaError::Storage("inflight byte semaphore closed".into()))?
                    }
                    _ = ctx.cancel_token.cancelled() => {
                        return Err(KallimaError::Cancelled(format!("io byte budget wait cancelled (trace_id={})", ctx.trace_id)));
                    }
                }
            } else {
                self.shared
                    .inflight_byte_sem
                    .clone()
                    .acquire_many_owned(units)
                    .await
                    .map_err(|_| KallimaError::Storage("inflight byte semaphore closed".into()))?
            };
            self.record_io_queue_wait(t_wait.elapsed().as_micros() as u64);
            Some(p)
        } else {
            None
        };

        // A single transfer can exceed the I/O window. Always charge its full size.
        let mem_res = self.reserve_range_assembly(est_bytes)?;
        Ok((byte_permit, mem_res))
    }

    /// Smoothly paces background/prewarm transfer bandwidth according to `io.max_bg_bytes_per_sec`.
    pub async fn throttle_background_bytes(&self, priority: IoPriority, bytes: u64) -> Result<()> {
        if !priority.is_background_class()
            || self.shared.cfg.max_bg_bytes_per_sec == 0
            || bytes == 0
        {
            return Ok(());
        }
        let wait = self.shared.bg_limiter.reserve_wait(bytes);
        if !wait.is_zero() {
            let wait_us = wait.as_micros() as u64;
            self.shared
                .bg_throttled_us
                .fetch_add(wait_us, Ordering::Relaxed);
            self.record_io_queue_wait(wait_us);
            self.sleep_cancellable(wait).await?;
        }
        Ok(())
    }

    async fn sleep_cancellable(&self, dur: Duration) -> Result<()> {
        if let Some(ctx) = current_exec_context() {
            ctx.check_interrupt_now()?;
            tokio::select! {
                _ = tokio::time::sleep(dur) => ctx.check_interrupt_now(),
                _ = ctx.cancel_token.cancelled() => {
                    Err(KallimaError::Cancelled(format!("io sleep cancelled (trace_id={})", ctx.trace_id)))
                }
            }
        } else {
            tokio::time::sleep(dur).await;
            Ok(())
        }
    }

    async fn backoff(&self, attempt: usize) -> Result<()> {
        let exp = 1u64.checked_shl(attempt.min(16) as u32).unwrap_or(u64::MAX);
        let base = self
            .shared
            .cfg
            .retry_base_ms
            .saturating_mul(exp)
            .min(MAX_BACKOFF_MS);
        let state = self
            .shared
            .jitter_state
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
        let mixed = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let jitter = if base > 1 {
            (mixed >> 33) % (base / 2 + 1)
        } else {
            0
        };
        self.sleep_cancellable(Duration::from_millis(base.saturating_add(jitter)))
            .await
    }

    fn record_io_queue_wait(&self, wait_us: u64) {
        if let Some((_, obs)) = self.runtime_hooks() {
            obs.record_latency_us("io_queue_wait", wait_us);
        }
        if let Some(prof) = current_profile() {
            prof.add_io_queue_wait_us(wait_us);
        }
    }

    fn record_storage_latency(&self, priority: IoPriority, elapsed_us: u64) {
        if let Some((_, obs)) = self.runtime_hooks() {
            let metric = if priority.is_background_class() {
                "storage_bg"
            } else {
                "storage_fg"
            };
            obs.record_latency_us(metric, elapsed_us);
        }
    }

    /// Runs `op` under one permit of `priority`'s pool with transient-error retries and cancellation.
    pub async fn execute<T, F, Fut>(&self, priority: IoPriority, op: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        self.execute_with_bytes(priority, 0, op).await
    }

    /// Runs `op` with an estimated payload byte footprint (honoring `max_inflight_bytes` and
    /// `max_bg_bytes_per_sec` bandwidth pacing for background/prewarm traffic).
    pub async fn execute_with_bytes<T, F, Fut>(
        &self,
        priority: IoPriority,
        est_bytes: u64,
        op: F,
    ) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let transfer = self.admit_transfer(priority, est_bytes).await?;
        self.execute_admitted(transfer, op).await
    }

    pub(super) async fn admit_transfer(
        &self,
        priority: IoPriority,
        bytes: u64,
    ) -> Result<Transfer> {
        check_current_interrupt_now()?;
        let started = Instant::now();
        let permit = self.acquire(priority).await?;
        let (byte_permit, memory) = self.acquire_inflight_bytes(bytes).await?;
        Ok(Transfer {
            _permit: permit,
            _byte_permit: byte_permit,
            memory,
            priority,
            bytes,
            started,
        })
    }

    pub(super) async fn execute_admitted<T, F, Fut>(
        &self,
        transfer: Transfer,
        mut op: F,
    ) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let priority = transfer.priority;
        let t0 = transfer.started;
        self.throttle_background_bytes(priority, transfer.bytes)
            .await?;

        if priority == IoPriority::Background {
            self.shared.bg_io_ops.fetch_add(1, Ordering::Relaxed);
        }

        let max_retries = self.shared.cfg.max_retries;
        let mut attempt = 0usize;
        let result = loop {
            check_current_interrupt_now()?;
            if self.take_injected_failure() {
                if attempt >= max_retries {
                    break Err(injected_transient_error());
                }
                self.shared.retries.fetch_add(1, Ordering::Relaxed);
                self.backoff(attempt).await?;
                attempt += 1;
                continue;
            }
            match op().await {
                Ok(v) => break Ok(v),
                Err(e) if attempt < max_retries && is_transient_storage_error(&e) => {
                    self.shared.retries.fetch_add(1, Ordering::Relaxed);
                    self.backoff(attempt).await?;
                    attempt += 1;
                }
                Err(e) => break Err(e),
            }
        };

        self.record_storage_latency(priority, t0.elapsed().as_micros() as u64);
        result
    }

    fn try_consume_hedge_credit(&self) -> bool {
        let mut cur = self.shared.hedge_credits.load(Ordering::Acquire);
        loop {
            if cur < HEDGE_TOKEN_COST {
                return false;
            }
            match self.shared.hedge_credits.compare_exchange_weak(
                cur,
                cur - HEDGE_TOKEN_COST,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn earn_hedge_credit(&self) {
        let mut cur = self.shared.hedge_credits.load(Ordering::Relaxed);
        loop {
            if cur >= HEDGE_TOKEN_MAX {
                return;
            }
            match self.shared.hedge_credits.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Executes a Range GET with:
    /// 1. **Range-Level Single-Flight Dedup**: concurrent identical `(path, start, end)` callers
    ///    collapse into 1 upstream call (cancellation-safe).
    /// 2. **Optional Hedged Read**: small `< 256 KiB` `Foreground` reads exceeding
    ///    `hedged_read_delay_ms` race at most 1 replica under a strict `<= 5%` budget.
    pub async fn execute_range_dedup<F, Fut>(
        &self,
        path_key: String,
        range: Range<u64>,
        priority: IoPriority,
        op: F,
    ) -> Result<Option<Bytes>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Option<Bytes>>>,
    {
        self.execute_chunk_dedup(path_key, range, priority, false, |memory| {
            let read = op();
            async move {
                Ok(read.await?.map(|bytes| {
                    (
                        RangeChunk {
                            bytes,
                            object: None,
                        },
                        memory,
                    )
                }))
            }
        })
        .await
        .map(|out| out.map(|chunk| chunk.bytes))
    }

    pub(super) async fn execute_chunk_dedup<F, Fut>(
        &self,
        path_key: String,
        range: Range<u64>,
        priority: IoPriority,
        from_store: bool,
        op: F,
    ) -> Result<Option<RangeChunk>>
    where
        F: Fn(Option<MemoryReservation>) -> Fut,
        Fut: Future<Output = Result<Option<PendingRange>>>,
    {
        let requested = range.end.saturating_sub(range.start);
        let available = self.shared.cfg.max_inflight_bytes;
        if self.shared.cfg.adaptive_ranges && available != 0 && requested > available {
            // The StorageClient splits such reads before they enter single-flight.
            return Err(KallimaError::ResourceExhausted {
                pool: "inflight range",
                requested,
                available,
            });
        }
        // Keep the retry and hedge futures off the caller's stack. A routed
        // read can nest several Range futures under its own cancellation guards.
        let request = Box::pin(self.run_range_dedup((path_key, range, from_store), priority, op));
        // Dropping a cancelled leader lets unrelated followers retry.
        cancellable_read(request).await
    }

    async fn run_range_dedup<F, Fut>(
        &self,
        dedup_key: RangeDedupKey,
        priority: IoPriority,
        op: F,
    ) -> Result<Option<RangeChunk>>
    where
        F: Fn(Option<MemoryReservation>) -> Fut,
        Fut: Future<Output = Result<Option<PendingRange>>>,
    {
        let range = &dedup_key.1;
        loop {
            check_current_interrupt_now()?;
            enum Role {
                Leader(Arc<InflightRangeEntry>),
                Follower(watch::Receiver<Option<SharedRangeResult>>),
            }

            let role = {
                let mut map = self.range_dedup.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = map.get(&dedup_key) {
                    Role::Follower(existing.rx.clone())
                } else {
                    let (tx, rx) = watch::channel(None);
                    let entry = Arc::new(InflightRangeEntry { tx, rx });
                    map.insert(dedup_key.clone(), entry.clone());
                    Role::Leader(entry)
                }
            };

            match role {
                Role::Follower(mut rx) => {
                    match rx.wait_for(|v| v.is_some()).await {
                        Ok(guard) => {
                            self.shared.range_dedup_hits.fetch_add(1, Ordering::Relaxed);
                            if let Some(res) = guard.as_ref() {
                                return match res {
                                    Ok(b) => Ok(b.clone()),
                                    Err(SharedRangeError::Storage(msg)) => {
                                        Err(KallimaError::Storage(msg.clone()))
                                    }
                                    Err(SharedRangeError::Exhausted(
                                        pool,
                                        requested,
                                        available,
                                    )) => Err(KallimaError::ResourceExhausted {
                                        pool,
                                        requested: *requested,
                                        available: *available,
                                    }),
                                };
                            }
                        }
                        Err(_) => continue, // The leader was dropped before publishing.
                    };
                }
                Role::Leader(entry) => {
                    let mut guard = RangeLeaderGuard {
                        map: &self.range_dedup,
                        key: dedup_key.clone(),
                        entry: entry.clone(),
                        completed: false,
                    };
                    let est_bytes = range.end.saturating_sub(range.start);
                    let res = self
                        .execute_range_maybe_hedged(priority, est_bytes, &op)
                        .await;
                    let shared: SharedRangeResult = match &res {
                        Ok(b) => Ok(b.clone()),
                        // These failures belong to the leader's query. Close the
                        // channel without publishing so other callers can retry.
                        Err(
                            KallimaError::Cancelled(_)
                            | KallimaError::DeadlineExceeded { .. }
                            | KallimaError::CircuitBreakerTripped { .. },
                        ) => return res,
                        // Optional wider reads fall back on admission pressure.
                        // Followers must see the same typed failure as the leader.
                        Err(KallimaError::ResourceExhausted {
                            pool,
                            requested,
                            available,
                        }) => Err(SharedRangeError::Exhausted(pool, *requested, *available)),
                        Err(e) => Err(SharedRangeError::Storage(e.to_string())),
                    };
                    let _ = entry.tx.send(Some(shared));
                    guard.completed = true;
                    return res;
                }
            }
        }
    }

    /// A conservative preflight for optional overfetch. Admission still
    /// reserves each transfer separately under the shared scheduler.
    pub(crate) fn available_range_memory(&self) -> u64 {
        self.runtime_hooks()
            .map_or(u64::MAX, |(mem, _)| mem.available_bytes())
    }

    pub(crate) fn reserve_range_assembly(&self, bytes: u64) -> Result<Option<MemoryReservation>> {
        self.runtime_hooks()
            .map(|(mem, _)| mem.try_reserve(MemoryPoolKind::InflightIo, bytes))
            .transpose()
    }

    // A cold query starts with the historical four slots. Once native S3
    // header samples are available, spend more concurrency on startup-bound
    // reads. A throttled client admits a single new read per query until it
    // has seen enough successful attempts to drain the previous wave.
    fn range_width(&self, priority: IoPriority, bytes: u64) -> usize {
        let limit = self.shared.cfg.max_parallel_ranges.max(1);
        if !self.shared.cfg.adaptive_ranges {
            return limit;
        }
        if self.shared.recovery_state.load(Ordering::Relaxed) & RECOVERY_MASK != 0 {
            return 1;
        }
        if self.shared.cfg.max_inflight_bytes != 0 {
            let remaining =
                self.shared.inflight_byte_sem.available_permits() as u64 * self.shared.byte_unit;
            if remaining < bytes {
                return 1;
            }
        }
        if let Some((memory, _)) = self.runtime_hooks() {
            if memory.available_bytes() < bytes {
                return 1;
            }
        }
        // Do not fill the foreground FIFO with another wave of ranges
        // while reads and writes already occupy all slots. The last
        // leader always makes progress through the fair hard semaphore.
        if priority == IoPriority::Foreground && self.shared.fg.available_permits() == 0 {
            return 1;
        }
        self.shared.range_cost.window(limit)
    }

    async fn execute_range_maybe_hedged<F, Fut>(
        &self,
        priority: IoPriority,
        est_bytes: u64,
        op: &F,
    ) -> Result<Option<RangeChunk>>
    where
        F: Fn(Option<MemoryReservation>) -> Fut,
        Fut: Future<Output = Result<Option<PendingRange>>>,
    {
        // Acquire after single-flight election and before global IO permits.
        // Independent segment batches must share the query's fan-out budget.
        let ctx = current_exec_context();
        let slots = ctx
            .as_ref()
            .map(|c| c.range_slots(self.shared.cfg.max_parallel_ranges));
        // Standalone calls have no query semaphore. Share one client window
        // across batches and hedges, also when using a fixed fan-out.
        let window = match &ctx {
            Some(ctx) if self.shared.cfg.adaptive_ranges => Some(&ctx.range_window),
            Some(_) => None,
            None => Some(&self.shared.standalone_window),
        };
        let start = Instant::now();
        let _slot = match slots {
            Some(slots) => Some(
                slots
                    .acquire()
                    .await
                    .map_err(|_| KallimaError::Storage("query range semaphore closed".into()))?,
            ),
            None => None,
        };
        let window_permit = match window {
            Some(w) => Some(w.enter(|| self.range_width(priority, est_bytes)).await),
            None => None,
        };
        let profile = ctx.as_ref().and_then(|c| c.profile.as_deref());
        if let Some(prof) = profile {
            if window_permit
                .as_ref()
                .is_some_and(|p| p.1 < self.shared.cfg.max_parallel_ranges)
            {
                prof.record_narrow_window();
            }
        }
        if ctx.is_some() || window.is_some() {
            self.record_io_queue_wait(start.elapsed().as_micros() as u64);
        }
        check_current_interrupt_now()?;
        // Observe every physical attempt, including retries and hedges. Neither
        // a queue wait nor retry backoff contributes to the latency estimate.
        let attempt = |memory| async move {
            let generation = if self.shared.cfg.adaptive_ranges {
                self.shared.recovery_state.load(Ordering::Relaxed) & !RECOVERY_MASK
            } else {
                0
            };
            let _active = profile.map(|prof| prof.start_range(est_bytes));
            let result = op(memory).await;
            if self.shared.cfg.adaptive_ranges {
                match &result {
                    Err(e) if is_transient_storage_error(e) => {
                        let reads = self.shared.cfg.max_parallel_ranges.clamp(1, 16) as u64;
                        self.shared.recovery_state.update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |state| {
                                let next = (state & !RECOVERY_MASK).wrapping_add(RECOVERY_MASK + 1);
                                next | (2 * reads)
                            },
                        );
                    }
                    Ok(Some((chunk, _))) if chunk.bytes.len() as u64 == est_bytes => {
                        let _ = self.shared.recovery_state.try_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |state| {
                                (state & !RECOVERY_MASK == generation && state & RECOVERY_MASK != 0)
                                    .then(|| state - 1)
                            },
                        );
                    }
                    _ => {}
                }
            }
            result
        };
        let hedge_delay = self.shared.cfg.hedged_read_delay_ms;
        let can_hedge = hedge_delay > 0
            && self.shared.cfg.max_parallel_ranges > 1
            && priority == IoPriority::Foreground
            && est_bytes > 0
            && est_bytes < HEDGED_MAX_RANGE_BYTES;

        if can_hedge {
            self.earn_hedge_credit();
        }
        let t0 = Instant::now();
        let _permit = self.acquire(priority).await?;
        let (_byte_permit, memory) = self.acquire_inflight_bytes(est_bytes).await?;
        self.throttle_background_bytes(priority, est_bytes).await?;
        if priority == IoPriority::Background {
            self.shared.bg_io_ops.fetch_add(1, Ordering::Relaxed);
        }

        // Each replica owns its reservation. Only the winner transfers it
        // into the result, before the leader publishes to other queries.
        let fut1 = self.run_range_with_retries(&attempt, est_bytes, memory);
        if !can_hedge {
            let result = fut1.await;
            self.record_storage_latency(priority, t0.elapsed().as_micros() as u64);
            return result;
        }
        tokio::pin!(fut1);

        let res = tokio::select! {
            r1 = &mut fut1 => r1,
            _ = tokio::time::sleep(Duration::from_millis(hedge_delay)) => {
                // A hedge must never queue behind its own primary.
                use futures::FutureExt;
                let extra = (|| {
                    if self.shared.hedge_credits.load(Ordering::Relaxed) < HEDGE_TOKEN_COST
                        || self.available_range_memory() < est_bytes
                    {
                        return None;
                    }
                    let slot = slots.map(Semaphore::try_acquire).transpose().ok()?;
                    let adaptive = match window {
                        Some(w) => Some(w.try_enter(self.range_width(priority, est_bytes))?),
                        None => None,
                    };
                    let permit = self.acquire(priority).now_or_never()?.ok()?;
                    let bytes = self.acquire_inflight_bytes(est_bytes).now_or_never()?.ok()?;
                    self.try_consume_hedge_credit().then_some((slot, adaptive, permit, bytes))
                })();
                if let Some((_slot, _window, _permit, (_bytes, memory))) = extra {
                    self.shared.hedged_reads.fetch_add(1, Ordering::Relaxed);
                    let fut2 = self.run_range_with_retries(&attempt, est_bytes, memory);
                    tokio::pin!(fut2);
                    tokio::select! {
                        r1 = &mut fut1 => match r1 {
                            Err(KallimaError::ResourceExhausted { .. }) => fut2.await,
                            other => other,
                        },
                        r2 = &mut fut2 => match r2 {
                            Err(KallimaError::ResourceExhausted { .. }) => fut1.await,
                            other => other,
                        },
                    }
                } else {
                    fut1.await
                }
            }
        };

        self.record_storage_latency(priority, t0.elapsed().as_micros() as u64);
        res
    }

    async fn run_range_with_retries<F, Fut>(
        &self,
        op: &F,
        est_bytes: u64,
        mut memory: Option<MemoryReservation>,
    ) -> Result<Option<RangeChunk>>
    where
        F: Fn(Option<MemoryReservation>) -> Fut,
        Fut: Future<Output = Result<Option<PendingRange>>>,
    {
        let mut attempt = 0;
        loop {
            check_current_interrupt_now()?;
            let result = if self.take_injected_failure() {
                Err(injected_transient_error())
            } else {
                if attempt > 0 {
                    memory = self.reserve_range_assembly(est_bytes)?;
                }
                op(memory.take()).await
            };
            match result {
                Ok(Some((mut chunk, memory))) => {
                    chunk.bytes = retain_body(chunk.bytes, memory, None)?;
                    return Ok(Some(chunk));
                }
                Err(e)
                    if attempt < self.shared.cfg.max_retries && is_transient_storage_error(&e) =>
                {
                    // No response survives a failed attempt. Keep the transport
                    // slot, but release memory during backoff and readmit on retry.
                    drop(memory.take());
                    self.shared.retries.fetch_add(1, Ordering::Relaxed);
                    self.backoff(attempt).await?;
                    attempt += 1;
                }
                Ok(None) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    }
}

// Cover admission, body collection, retries and waiter cancellation. Never
// race conditional writes here: their remote commit outcome can be unknown.
pub(super) async fn cancellable_read<T>(request: impl Future<Output = Result<T>>) -> Result<T> {
    let Some(ctx) = current_exec_context() else {
        return request.await;
    };
    tokio::select! {
        biased;
        err = read_interrupt(&ctx) => Err(err),
        result = request => result,
    }
}

async fn read_interrupt(ctx: &ExecutionContext) -> KallimaError {
    while let Some(ms) = ctx.remaining_ms() {
        if let Err(err) = ctx.check_interrupt_now() {
            return err;
        }
        tokio::select! {
            _ = ctx.cancel_token.cancelled() => break,
            _ = tokio::time::sleep(Duration::from_millis(ms.min(10))) => {}
        }
    }
    ctx.cancel_token.cancelled().await;
    KallimaError::Cancelled("storage read cancelled".into())
}

pub fn injected_transient_error() -> KallimaError {
    KallimaError::Storage("injected transient 503 Service Unavailable (fault injection)".into())
}

#[cfg(test)]
mod adaptive_tests;

#[cfg(test)]
mod retained_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn separate_range_batches_share_slots_only_within_one_query() {
        use crate::runtime::{with_exec_context, ExecutionContext};
        let io = IoScheduler::new(IoConfig {
            max_parallel_ranges: 1,
            ..Default::default()
        });
        let ctx = ExecutionContext::default_system();
        let read = |path: &str| {
            io.execute_range_dedup(path.to_owned(), 0..1, IoPriority::Foreground, || async {
                Ok(None)
            })
        };
        let other = ExecutionContext::default_system();
        let blocked = with_exec_context(
            ctx.clone(),
            io.execute_range_dedup(
                "a".into(),
                0..1,
                IoPriority::Foreground,
                futures::future::pending,
            ),
        );
        let mut leader = Box::pin(blocked);
        assert!(futures::poll!(&mut leader).is_pending());
        let mut queued = Box::pin(with_exec_context(ctx.clone(), read("b")));
        assert!(futures::poll!(&mut queued).is_pending());
        assert!(futures::poll!(Box::pin(with_exec_context(other.clone(), read("c")))).is_ready());
        let mut follower = Box::pin(with_exec_context(other, read("b")));
        assert!(futures::poll!(&mut follower).is_pending());
        ctx.cancel_token.cancel();
        assert!(matches!(queued.await, Err(KallimaError::Cancelled(_))));
        // Another query following the cancelled leader may acquire the same range.
        follower.await.unwrap();
        drop(leader);
        assert_eq!(ctx.range_slots(1).available_permits(), 1);
    }

    #[test]
    fn object_names_neither_trigger_nor_mask_transport_retries() {
        for path in [
            "ns/a/runs/A503B.krun",
            "ns/429/runs/01K500XYZ.krun",
            "ns/a/runs/id-502-v1.krun",
        ] {
            let failure = KallimaError::Storage(format!(
                "injected failpoint run_put ({path}): partial upload"
            ));
            assert!(!is_transient_storage_error(&failure));
            assert!(!failure.is_retriable());
        }
        for status in ["HTTP503", "HTTP/1.1 503", "status_code: 503", "429."] {
            let err = KallimaError::Storage(format!("PUT ns/404/runs/X409Y.krun: {status}"));
            assert!(is_transient_storage_error(&err));
            assert!(err.is_retriable());
        }
    }

    #[test]
    fn test_transient_classification_preserves_occ_semantics() {
        assert!(is_transient_storage_error(&injected_transient_error()));
        assert!(is_transient_storage_error(&KallimaError::Storage(
            "Generic Unexpected error: Unexpected (temporary) at write, context: { status_code: 503 }".into()
        )));
        assert!(is_transient_storage_error(&KallimaError::Storage(
            "error sending request for url (https://example.com/x): operation timed out".into()
        )));
        assert!(is_transient_storage_error(&KallimaError::Storage(
            "Generic RateLimited error: HTTP 429 Too Many Requests".into()
        )));
        assert!(is_transient_storage_error(&KallimaError::Storage(
            "connection reset by peer".into()
        )));

        assert!(!is_transient_storage_error(&KallimaError::AlreadyExists(
            "ns/a/wal/000000000001.wal".into()
        )));
        assert!(!is_transient_storage_error(
            &KallimaError::PreconditionFailed("epoch".into())
        ));
        assert!(!is_transient_storage_error(&KallimaError::Storage(
            "Request precondition failure for path ns/a/manifests/000000000001.json: 409 Conflict"
                .into()
        )));
        assert!(!is_transient_storage_error(&KallimaError::Storage(
            "Object at location ns/ns500/segments/x.kseg already exists: 409".into()
        )));
        assert!(!is_transient_storage_error(&KallimaError::Storage(
            "Generic Unexpected error: permission denied at ns/ns503/segments/x.kseg".into()
        )));
        assert!(!is_transient_storage_error(&KallimaError::CorruptArtifact(
            "bad crc".into()
        )));
    }

    #[test]
    fn test_coalesce_ranges_merges_only_small_gaps() {
        let ranges = vec![100..200, 10..20, 500..520, 205..210, 9_000..9_050, 300..300];
        let out = coalesce_ranges(&ranges, 8);
        assert_eq!(out, vec![10..20, 100..210, 500..520, 9_000..9_050]);
        let wide = coalesce_ranges(&ranges, 1_000);
        assert_eq!(wide, vec![10..520, 9_000..9_050]);
        assert!(coalesce_ranges(&[], 8).is_empty());
    }
}
