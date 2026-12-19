//! Layer 1 async IO scheduler: priority isolation, transient-error retry, and Range coalescing.
//!
//! - `IoPriority::Foreground` (queries, WAL writes, cold hydration) and `IoPriority::Background`
//!   (compaction uploads, GC deletes, orphan listing) draw from **separate** `tokio::sync::Semaphore`
//!   pools, so heavy background `.kseg` uploads can never starve foreground query P99.
//! - The priority is carried by a task-local scope ([`with_io_priority`]); every `StorageClient`
//!   operation reads it, so no storage signature needs an explicit priority parameter.
//! - [`IoScheduler::execute`] retries ONLY transient storage failures (`429/500/502/503/504`,
//!   timeouts, connection resets, broken pipes) with exponential backoff + jitter. OCC outcomes
//!   (`AlreadyExists`, `PreconditionFailed`, `NotFound`) are classified as permanent and returned
//!   on the first attempt, preserving exact `PutMode::Create` semantics.

use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::config::IoConfig;
use crate::error::{KallimaError, Result};

tokio::task_local! {
    static CURRENT_IO_PRIORITY: IoPriority;
}

/// Latency class of a storage operation (see module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoPriority {
    #[default]
    Foreground,
    Background,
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
///
/// Every non-`Storage` variant (`AlreadyExists`, `PreconditionFailed`, `ConflictExhausted`,
/// `NamespaceNotFound`, `CorruptArtifact`, ...) is permanent by construction; `NotFound` on reads
/// is mapped to `Ok(None)` upstream and never reaches this point.
pub fn is_transient_storage_error(err: &KallimaError) -> bool {
    let KallimaError::Storage(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    if PERMANENT_MARKERS.iter().any(|m| lower.contains(m)) {
        return false;
    }
    // NOTE: collect first — `Iterator::any` consumes the iterator, so a second `any` over the same
    // iterator would silently see nothing and never detect transient status codes.
    let statuses: Vec<&str> = status_tokens(&lower).collect();
    if statuses.iter().any(|t| PERMANENT_STATUS_CODES.contains(t)) {
        return false;
    }
    if statuses.iter().any(|t| TRANSIENT_STATUS_CODES.contains(t)) {
        return true;
    }
    TRANSIENT_PHRASES.iter().any(|p| lower.contains(p))
}

/// Splits `msg` into maximal runs of ASCII digits so HTTP status codes are matched as whole tokens
/// (a namespace id like `ns500` never matches code `500` by accident).
fn status_tokens(msg: &str) -> impl Iterator<Item = &str> {
    msg.split(|c: char| !c.is_ascii_digit())
        .filter(|t| !t.is_empty())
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

/// Per-`StorageClient` scheduler state. Cloned handles are not needed: it lives inside the
/// `Arc<StorageClient>` shared by the engine.
pub struct IoScheduler {
    cfg: IoConfig,
    fg: Arc<Semaphore>,
    bg: Arc<Semaphore>,
    fg_inflight: Arc<AtomicU64>,
    bg_inflight: Arc<AtomicU64>,
    retries: AtomicU64,
    bg_io_ops: AtomicU64,
    injected_transient_failures: AtomicU64,
    jitter_state: AtomicU64,
}

impl std::fmt::Debug for IoScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IoScheduler")
            .field("cfg", &self.cfg)
            .field("retries", &self.retries.load(Ordering::Relaxed))
            .field("bg_io_ops", &self.bg_io_ops.load(Ordering::Relaxed))
            .finish()
    }
}

const MAX_BACKOFF_MS: u64 = 10_000;

impl IoScheduler {
    pub fn new(cfg: IoConfig) -> Self {
        let fg_inflight = Arc::new(AtomicU64::new(0));
        let bg_inflight = Arc::new(AtomicU64::new(0));
        Self {
            fg: Arc::new(Semaphore::new(cfg.max_foreground_concurrency.max(1))),
            bg: Arc::new(Semaphore::new(cfg.max_background_concurrency.max(1))),
            fg_inflight,
            bg_inflight,
            cfg,
            retries: AtomicU64::new(0),
            bg_io_ops: AtomicU64::new(0),
            injected_transient_failures: AtomicU64::new(0),
            jitter_state: AtomicU64::new(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn config(&self) -> &IoConfig {
        &self.cfg
    }

    pub fn retries(&self) -> u64 {
        self.retries.load(Ordering::Relaxed)
    }

    pub fn bg_io_ops(&self) -> u64 {
        self.bg_io_ops.load(Ordering::Relaxed)
    }

    /// Number of operations currently holding a permit in `priority`'s pool.
    pub fn inflight(&self, priority: IoPriority) -> u64 {
        match priority {
            IoPriority::Foreground => self.fg_inflight.load(Ordering::Relaxed),
            IoPriority::Background => self.bg_inflight.load(Ordering::Relaxed),
        }
    }

    /// Deterministic fault injection: the next `n` storage operations each fail once with a
    /// transient `503` before their real work runs (consumed by the retry loop, never by OCC paths).
    pub fn inject_transient_failures(&self, n: u64) {
        self.injected_transient_failures
            .fetch_add(n, Ordering::Relaxed);
    }

    pub fn remaining_injected_failures(&self) -> u64 {
        self.injected_transient_failures.load(Ordering::Relaxed)
    }

    fn take_injected_failure(&self) -> bool {
        let mut cur = self.injected_transient_failures.load(Ordering::Relaxed);
        loop {
            if cur == 0 {
                return false;
            }
            match self.injected_transient_failures.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub async fn acquire(&self, priority: IoPriority) -> Result<IoPermit> {
        let (sem, gauge) = match priority {
            IoPriority::Foreground => (&self.fg, &self.fg_inflight),
            IoPriority::Background => (&self.bg, &self.bg_inflight),
        };
        let permit = sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| KallimaError::Storage("io scheduler semaphore closed".into()))?;
        gauge.fetch_add(1, Ordering::Relaxed);
        Ok(IoPermit {
            _permit: permit,
            gauge: gauge.clone(),
        })
    }

    /// Sleeps `retry_base_ms * 2^attempt` (capped at 10 s) plus `[0, 50%]` decorrelating jitter.
    async fn backoff(&self, attempt: usize) {
        let exp = 1u64.checked_shl(attempt.min(16) as u32).unwrap_or(u64::MAX);
        let base = self
            .cfg
            .retry_base_ms
            .saturating_mul(exp)
            .min(MAX_BACKOFF_MS);
        let state = self
            .jitter_state
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
        let mixed = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let jitter = if base > 1 {
            (mixed >> 33) % (base / 2 + 1)
        } else {
            0
        };
        tokio::time::sleep(Duration::from_millis(base.saturating_add(jitter))).await;
    }

    /// Runs `op` under one permit of `priority`'s pool, retrying transient failures up to
    /// `max_retries` times. Permanent errors (and the final transient error) are returned verbatim.
    pub async fn execute<T, F, Fut>(&self, priority: IoPriority, mut op: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let _permit = self.acquire(priority).await?;
        if priority == IoPriority::Background {
            self.bg_io_ops.fetch_add(1, Ordering::Relaxed);
        }
        let max_retries = self.cfg.max_retries;
        let mut attempt = 0usize;
        loop {
            if self.take_injected_failure() {
                if attempt >= max_retries {
                    return Err(injected_transient_error());
                }
                self.retries.fetch_add(1, Ordering::Relaxed);
                self.backoff(attempt).await;
                attempt += 1;
                continue;
            }
            match op().await {
                Ok(v) => return Ok(v),
                Err(e) if attempt < max_retries && is_transient_storage_error(&e) => {
                    self.retries.fetch_add(1, Ordering::Relaxed);
                    self.backoff(attempt).await;
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

pub fn injected_transient_error() -> KallimaError {
    KallimaError::Storage("injected transient 503 Service Unavailable (fault injection)".into())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // Namespace ids containing digits must never be mistaken for HTTP status codes.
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
