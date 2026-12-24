//! Unified `ExecutionContext`, cooperative cancellation token, and per-2048-row interrupt checks.
//!
//! Modeled after DuckDB's `ClientContext::Interrupt()` and PostgreSQL's `CHECK_FOR_INTERRUPTS()`:
//! - Propagated automatically across async IO tasks via `tokio::task_local!` AND across synchronous
//!   CPU worker threads via `thread_local!` (installed by [`crate::runtime::RuntimeExecutor`]).
//! - Tight scan / scoring / compaction loops call [`check_current_interrupt`] on every iteration;
//!   the bitmask `(iter & 0x7FF) == 0` amortizes overhead to < 1 ns while guaranteeing < 1 ms abort.

mod ranges;
pub(crate) use ranges::RangeWindow;

use std::cell::RefCell;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use tokio::sync::{Notify, Semaphore};
use ulid::Ulid;

use crate::clock::{Clock, SystemClock};
use crate::error::{KallimaError, Result};
use crate::observability::QueryProfileCollector;
use crate::runtime::guardrails::{QueryGuardrailTracker, QueryMemoryGuard};

/// Polling stride mask for cooperative cancellation in tight loops (every 2,048 items).
pub const INTERRUPT_CHECK_MASK: usize = 2_048 - 1;

struct CancelState {
    cancelled: AtomicBool,
    notify: Notify,
}

/// Lightweight, cheaply cloneable cooperative cancellation token.
#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<CancelState>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelState {
                cancelled: AtomicBool::new(false),
                notify: Notify::new(),
            }),
        }
    }

    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::Release) {
            self.inner.notify.notify_waiters();
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    /// Completes immediately if already cancelled, otherwise awaits [`CancellationToken::cancel`].
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let fut = self.inner.notify.notified();
        if self.is_cancelled() {
            return;
        }
        fut.await;
    }
}

/// Per-request execution context carrying trace correlation, deadline, cancellation,
/// cache-admission bypass hint, optional stage-level [`QueryProfileCollector`],
/// and optional per-query [`QueryGuardrailTracker`].
pub struct ExecutionContext {
    pub trace_id: String,
    pub deadline_ms: Option<i64>,
    pub cancel_token: CancellationToken,
    /// When `true` (compaction, `fsck`, full sequential scan), blocks are NOT admitted to the
    /// in-memory `SegmentedBlockCache` so one-shot scans cannot pollute hot query partitions.
    pub bypass_cache: bool,
    pub profile: Option<Arc<QueryProfileCollector>>,
    pub guardrails: Option<Arc<QueryGuardrailTracker>>,
    clock: Arc<dyn Clock>,
    range_slots: OnceLock<Semaphore>,
    pub(crate) range_window: RangeWindow,
}

impl ExecutionContext {
    pub fn new(clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            trace_id: Ulid::new().to_string(),
            deadline_ms: None,
            cancel_token: CancellationToken::new(),
            bypass_cache: false,
            profile: None,
            guardrails: None,
            clock,
            range_slots: OnceLock::new(),
            range_window: RangeWindow::default(),
        })
    }

    pub fn background(clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            trace_id: Ulid::new().to_string(),
            deadline_ms: None,
            cancel_token: CancellationToken::new(),
            bypass_cache: true,
            profile: None,
            guardrails: None,
            clock,
            range_slots: OnceLock::new(),
            range_window: RangeWindow::default(),
        })
    }

    pub fn builder(clock: Arc<dyn Clock>) -> ExecutionContextBuilder {
        ExecutionContextBuilder {
            trace_id: None,
            deadline_ms: None,
            cancel_token: CancellationToken::new(),
            bypass_cache: false,
            profile: None,
            guardrails: None,
            clock,
        }
    }

    /// One fan-out limit shared by segment hydration and synchronous CPU workers.
    pub(crate) fn range_slots(&self, limit: usize) -> &Semaphore {
        self.range_slots
            .get_or_init(|| Semaphore::new(limit.clamp(1, Semaphore::MAX_PERMITS)))
    }

    pub fn default_system() -> Arc<Self> {
        Self::new(Arc::new(SystemClock))
    }

    /// Immediately checks cancellation token, deadline against the injected `Clock`,
    /// and any attached per-query resource guardrails.
    #[inline]
    pub fn check_interrupt_now(&self) -> Result<()> {
        if self.cancel_token.is_cancelled() {
            return Err(KallimaError::Cancelled(format!(
                "trace_id={} cancelled",
                self.trace_id
            )));
        }
        if let Some(dl) = self.deadline_ms {
            if self.clock.now_ms() >= dl {
                return Err(KallimaError::DeadlineExceeded { deadline_ms: dl });
            }
        }
        if let Some(ref g) = self.guardrails {
            g.check_limits_now()?;
        }
        Ok(())
    }

    /// Amortized cooperative interrupt check intended for tight loops (polls every 2,048 items).
    #[inline]
    pub fn check_interrupt_at(&self, iter: usize) -> Result<()> {
        if (iter & INTERRUPT_CHECK_MASK) == 0 {
            self.check_interrupt_now()
        } else {
            Ok(())
        }
    }

    /// Remaining duration until `deadline_ms` (`None` if no deadline set; `Some(0)` if expired).
    pub fn remaining_ms(&self) -> Option<u64> {
        let dl = self.deadline_ms?;
        let now = self.clock.now_ms();
        Some(dl.saturating_sub(now).max(0) as u64)
    }
}

pub struct ExecutionContextBuilder {
    trace_id: Option<String>,
    deadline_ms: Option<i64>,
    cancel_token: CancellationToken,
    bypass_cache: bool,
    profile: Option<Arc<QueryProfileCollector>>,
    guardrails: Option<Arc<QueryGuardrailTracker>>,
    clock: Arc<dyn Clock>,
}

impl ExecutionContextBuilder {
    pub fn trace_id(mut self, id: impl Into<String>) -> Self {
        self.trace_id = Some(id.into());
        self
    }

    pub fn deadline_ms(mut self, deadline_ms: Option<i64>) -> Self {
        self.deadline_ms = deadline_ms;
        self
    }

    pub fn timeout_ms(mut self, timeout_ms: Option<u64>) -> Self {
        self.deadline_ms = timeout_ms.map(|ms| self.clock.now_ms().saturating_add(ms as i64));
        self
    }

    pub fn cancel_token(mut self, token: CancellationToken) -> Self {
        self.cancel_token = token;
        self
    }

    pub fn bypass_cache(mut self, bypass: bool) -> Self {
        self.bypass_cache = bypass;
        self
    }

    pub fn profile(mut self, profile: Option<Arc<QueryProfileCollector>>) -> Self {
        self.profile = profile;
        self
    }

    pub fn guardrails(mut self, guardrails: Option<Arc<QueryGuardrailTracker>>) -> Self {
        self.guardrails = guardrails;
        self
    }

    pub fn build(self) -> Arc<ExecutionContext> {
        Arc::new(ExecutionContext {
            trace_id: self.trace_id.unwrap_or_else(|| Ulid::new().to_string()),
            deadline_ms: self.deadline_ms,
            cancel_token: self.cancel_token,
            bypass_cache: self.bypass_cache,
            profile: self.profile,
            guardrails: self.guardrails,
            clock: self.clock,
            range_slots: OnceLock::new(),
            range_window: RangeWindow::default(),
        })
    }
}

tokio::task_local! {
    static ASYNC_EXEC_CTX: Arc<ExecutionContext>;
}

thread_local! {
    static SYNC_EXEC_CTX: RefCell<Option<Arc<ExecutionContext>>> = const { RefCell::new(None) };
}

/// Runs an async future with `ctx` bound as the active [`ExecutionContext`].
pub async fn with_exec_context<F: Future>(ctx: Arc<ExecutionContext>, fut: F) -> F::Output {
    ASYNC_EXEC_CTX.scope(ctx, fut).await
}

/// RAII guard binding `ctx` on a synchronous CPU worker thread (restores previous context on drop).
pub struct SyncExecContextGuard {
    prev: Option<Arc<ExecutionContext>>,
}

impl SyncExecContextGuard {
    pub fn enter(ctx: Option<Arc<ExecutionContext>>) -> Self {
        let prev = SYNC_EXEC_CTX.with(|cell| cell.borrow_mut().replace_opt(ctx));
        Self { prev }
    }
}

trait ReplaceOpt<T> {
    fn replace_opt(&mut self, val: Option<T>) -> Option<T>;
}

impl<T> ReplaceOpt<T> for Option<T> {
    fn replace_opt(&mut self, val: Option<T>) -> Option<T> {
        std::mem::replace(self, val)
    }
}

impl Drop for SyncExecContextGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        let _ = SYNC_EXEC_CTX.try_with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Returns the active [`ExecutionContext`] from either Tokio task-local or sync worker thread-local.
#[inline]
pub fn current_exec_context() -> Option<Arc<ExecutionContext>> {
    if let Ok(ctx) = ASYNC_EXEC_CTX.try_with(Arc::clone) {
        return Some(ctx);
    }
    SYNC_EXEC_CTX
        .try_with(|cell| cell.borrow().clone())
        .ok()
        .flatten()
}

/// Returns whether the current execution context requests cache-admission bypass.
#[inline]
pub fn current_bypass_cache() -> bool {
    current_exec_context().is_some_and(|c| c.bypass_cache)
}

/// Returns the active [`QueryProfileCollector`], if profiling is attached to the current task/thread.
#[inline]
pub fn current_profile() -> Option<Arc<QueryProfileCollector>> {
    current_exec_context().and_then(|c| c.profile.clone())
}

/// Returns the active per-query [`QueryGuardrailTracker`], if attached to the current task/thread.
#[inline]
pub fn current_guardrails() -> Option<Arc<QueryGuardrailTracker>> {
    current_exec_context().and_then(|c| c.guardrails.clone())
}

/// Records `delta` rows scanned against the active query's `max_rows_to_read` guardrail.
#[inline]
pub fn record_current_rows_read(delta: u64) -> Result<()> {
    if let Some(g) = current_guardrails() {
        g.record_rows_read(delta)?;
    }
    Ok(())
}

/// Records `delta` storage/Range bytes downloaded against the active query's `max_bytes_to_read`.
#[inline]
pub fn record_current_bytes_read(delta: u64) -> Result<()> {
    if let Some(g) = current_guardrails() {
        g.record_bytes_read(delta)?;
    }
    Ok(())
}

/// Checks fuzzy/prefix term expansion count against the active query's `max_expanded_terms`.
#[inline]
pub fn check_current_expanded_terms(count: usize) -> Result<()> {
    if let Some(g) = current_guardrails() {
        g.check_expanded_terms(count)?;
    }
    Ok(())
}

/// Checks materialized output row count against the active query's `max_result_rows`.
#[inline]
pub fn check_current_result_rows(count: usize) -> Result<()> {
    if let Some(g) = current_guardrails() {
        g.check_result_rows(count)?;
    }
    Ok(())
}

/// Reserves `bytes` from the active query's `max_memory_per_query` budget with RAII auto-release.
#[inline]
pub fn reserve_current_query_memory(bytes: u64) -> Result<QueryMemoryGuard> {
    if let Some(g) = current_guardrails() {
        g.try_reserve_memory(bytes)
    } else {
        Ok(QueryMemoryGuard::empty())
    }
}

/// Cooperative interrupt poll for tight loops (checks every 2,048 items).
#[inline]
pub fn check_current_interrupt(iter: usize) -> Result<()> {
    if (iter & INTERRUPT_CHECK_MASK) != 0 {
        return Ok(());
    }
    check_current_interrupt_now()
}

/// Immediate cooperative interrupt check for async boundaries and loop entry points.
#[inline]
pub fn check_current_interrupt_now() -> Result<()> {
    if let Some(ctx) = current_exec_context() {
        ctx.check_interrupt_now()
    } else {
        Ok(())
    }
}
