//! Unified CPU/IO isolation executor (`RuntimeExecutor`).
//!
//! Strictly separates compute work into two physically isolated OS thread pools:
//! - **Query CPU Pool**: bounded thread count (`runtime.query_cpu_threads`) + bounded queue
//!   (`runtime.max_query_cpu_queue`) for FastScan SIMD, BM25, `kcol` filters, reranking, and RRF.
//! - **Background CPU Pool**: isolated low-priority worker threads (`runtime.bg_cpu_threads`) for
//!   K-Means++, index builds, zstd compression, and CRC32 — guaranteeing **zero queuing impact**
//!   on foreground Query CPU work even when compaction saturates 100% of background threads.
//!
//! Every task submitted carries the caller's [`ExecutionContext`] onto the worker thread, records
//! `cpu_queue_wait_us` into [`ObservabilityHub`] and `QueryProfileCollector`, and aborts immediately
//! if cancelled while waiting in the queue.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use tokio::sync::oneshot;

use crate::config::RuntimeConfig;
use crate::error::{KallimaError, Result};
use crate::observability::ObservabilityHub;
use crate::runtime::context::{current_exec_context, ExecutionContext, SyncExecContextGuard};

type BoxedJob = Box<dyn FnOnce() + Send + 'static>;

struct QueuedTask {
    submitted_at: Instant,
    ctx: Option<Arc<ExecutionContext>>,
    job: BoxedJob,
}

struct QueueState {
    items: VecDeque<QueuedTask>,
    closed: bool,
}

struct WorkerPool {
    name: &'static str,
    max_queue: usize,
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    inflight: Arc<AtomicUsize>,
    completed: Arc<AtomicU64>,
    rejected: AtomicU64,
    cancelled_in_queue: Arc<AtomicU64>,
    closed: AtomicBool,
}

impl WorkerPool {
    fn new(
        name: &'static str,
        num_threads: usize,
        max_queue: usize,
        observability: Option<Arc<ObservabilityHub>>,
    ) -> Result<Self> {
        let threads = num_threads.max(1);
        let queue = Arc::new((
            Mutex::new(QueueState {
                items: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let inflight = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let cancelled_in_queue = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(threads);

        for idx in 0..threads {
            let q = queue.clone();
            let canc = cancelled_in_queue.clone();
            let obs = observability.clone();
            let thread_name = format!("kallima-{name}-{idx}");
            let handle = std::thread::Builder::new()
                .name(thread_name)
                .spawn(move || loop {
                    let task = {
                        let (lock, cvar) = &*q;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while st.items.is_empty() && !st.closed {
                            st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if let Some(t) = st.items.pop_front() {
                            t
                        } else if st.closed {
                            break;
                        } else {
                            continue;
                        }
                    };

                    let wait_us = task.submitted_at.elapsed().as_micros() as u64;
                    if let Some(ref o) = obs {
                        o.record_latency_us("cpu_queue_wait", wait_us);
                    }
                    if let Some(ref ctx) = task.ctx {
                        if let Some(ref p) = ctx.profile {
                            p.add_cpu_queue_wait_us(wait_us);
                        }
                        if ctx.check_interrupt_now().is_err() {
                            canc.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    let _guard = SyncExecContextGuard::enter(task.ctx);
                    (task.job)();
                    drop(_guard);
                })
                .map_err(KallimaError::Io)?;
            handles.push(handle);
        }

        Ok(Self {
            name,
            max_queue,
            queue,
            workers: Mutex::new(handles),
            inflight,
            completed,
            rejected: AtomicU64::new(0),
            cancelled_in_queue,
            closed: AtomicBool::new(false),
        })
    }

    async fn spawn<T, F>(&self, ctx: Option<Arc<ExecutionContext>>, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        if self.closed.load(Ordering::Acquire) {
            return Err(KallimaError::EngineClosed);
        }
        if let Some(ref c) = ctx {
            c.check_interrupt_now()?;
        }

        struct JobCounterGuard {
            infl: Arc<AtomicUsize>,
            comp: Arc<AtomicU64>,
            done: bool,
        }
        impl JobCounterGuard {
            fn finish(mut self) {
                self.done = true;
                self.infl.fetch_sub(1, Ordering::AcqRel);
                self.comp.fetch_add(1, Ordering::Release);
            }
        }
        impl Drop for JobCounterGuard {
            fn drop(&mut self) {
                if !self.done {
                    self.infl.fetch_sub(1, Ordering::AcqRel);
                    self.comp.fetch_add(1, Ordering::Release);
                }
            }
        }

        let (tx, rx) = oneshot::channel::<Result<T>>();
        let ctx_for_job = ctx.clone();
        let infl = self.inflight.clone();
        let comp = self.completed.clone();
        let job: BoxedJob = Box::new(move || {
            infl.fetch_add(1, Ordering::AcqRel);
            let counter_guard = JobCounterGuard {
                infl,
                comp,
                done: false,
            };
            let res = if let Some(ref c) = ctx_for_job {
                match c.check_interrupt_now() {
                    Ok(()) => f(),
                    Err(e) => Err(e),
                }
            } else {
                f()
            };
            // Update counters strictly before waking `rx.await` so callers observe completion immediately.
            counter_guard.finish();
            let _ = tx.send(res);
        });

        {
            let (lock, cvar) = &*self.queue;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed {
                return Err(KallimaError::EngineClosed);
            }
            if self.max_queue > 0 && st.items.len() >= self.max_queue {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(KallimaError::ResourceExhausted {
                    pool: self.name,
                    requested: 1,
                    available: 0,
                });
            }
            st.items.push_back(QueuedTask {
                submitted_at: Instant::now(),
                ctx,
                job,
            });
            cvar.notify_one();
        }

        rx.await
            .unwrap_or_else(|_| Err(KallimaError::Cancelled("cpu worker channel dropped".into())))
    }

    fn queue_depth(&self) -> usize {
        self.queue
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .items
            .len()
    }

    fn shutdown(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let (lock, cvar) = &*self.queue;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            cvar.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut w = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *w)
        };
        for h in handles {
            let _ = h.join();
        }
    }
}

/// Snapshot of CPU executor pool telemetry.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct ExecutorStats {
    pub query_threads: usize,
    pub query_inflight: usize,
    pub query_queue_depth: usize,
    pub query_completed: u64,
    pub query_rejected: u64,
    pub query_cancelled_in_queue: u64,
    pub bg_threads: usize,
    pub bg_inflight: usize,
    pub bg_queue_depth: usize,
    pub bg_completed: u64,
}

/// Isolated Query CPU + Background CPU executor owned by `KallimaEngine`.
pub struct RuntimeExecutor {
    query_threads: usize,
    bg_threads: usize,
    query_pool: WorkerPool,
    bg_pool: WorkerPool,
}

impl RuntimeExecutor {
    pub fn new(cfg: &RuntimeConfig, observability: Option<Arc<ObservabilityHub>>) -> Result<Self> {
        let query_threads = cfg.query_cpu_threads.max(1);
        let bg_threads = cfg.bg_cpu_threads.max(1);
        let query_pool = WorkerPool::new(
            "query-cpu",
            query_threads,
            cfg.max_query_cpu_queue.max(1),
            observability.clone(),
        )?;
        // Background pool uses a generous bounded queue (4096) so compaction jobs never block foreground.
        let bg_pool = WorkerPool::new("bg-cpu", bg_threads, 4096, observability)?;
        Ok(Self {
            query_threads,
            bg_threads,
            query_pool,
            bg_pool,
        })
    }

    /// Executes a CPU-heavy foreground query closure on the isolated **Query CPU Pool**,
    /// automatically inheriting the current task's [`ExecutionContext`].
    pub async fn spawn_query_cpu<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.query_pool.spawn(current_exec_context(), f).await
    }

    /// Executes a CPU-heavy foreground query closure with an explicit [`ExecutionContext`].
    pub async fn spawn_query_cpu_with<T, F>(&self, ctx: Arc<ExecutionContext>, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.query_pool.spawn(Some(ctx), f).await
    }

    /// Executes a CPU-heavy background compaction/index-build closure on the isolated
    /// **Background CPU Pool** (zero queuing interference with foreground Query CPU Pool).
    pub async fn spawn_bg_cpu<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.bg_pool.spawn(current_exec_context(), f).await
    }

    pub fn stats(&self) -> ExecutorStats {
        ExecutorStats {
            query_threads: self.query_threads,
            query_inflight: self.query_pool.inflight.load(Ordering::Acquire),
            query_queue_depth: self.query_pool.queue_depth(),
            query_completed: self.query_pool.completed.load(Ordering::Acquire),
            query_rejected: self.query_pool.rejected.load(Ordering::Relaxed),
            query_cancelled_in_queue: self.query_pool.cancelled_in_queue.load(Ordering::Relaxed),
            bg_threads: self.bg_threads,
            bg_inflight: self.bg_pool.inflight.load(Ordering::Acquire),
            bg_queue_depth: self.bg_pool.queue_depth(),
            bg_completed: self.bg_pool.completed.load(Ordering::Acquire),
        }
    }

    /// Gracefully stops both worker pools after draining queued tasks.
    pub fn shutdown(&self) {
        self.query_pool.shutdown();
        self.bg_pool.shutdown();
    }
}

impl Drop for RuntimeExecutor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Deterministically processes `items` in contiguous chunks across up to `num_threads` scoped
/// worker threads and returns results in **exact input order** (zero non-determinism).
///
/// Centralized inside `runtime/executor.rs` so all thread creation respects `AGENTS.md` executor
/// discipline. Falls back to inline execution when `num_threads <= 1` or `items.len() < 32`.
pub fn parallel_map_chunks<T, R, F>(items: &[T], num_threads: usize, worker_fn: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&[T]) -> Result<Vec<R>> + Sync,
{
    map_with_helpers(items, num_threads, worker_fn, || {
        Some(std::thread::Builder::new())
    })
}

fn map_with_helpers<T, R, F>(
    items: &[T],
    num_threads: usize,
    worker_fn: F,
    mut helper: impl FnMut() -> Option<std::thread::Builder>,
) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&[T]) -> Result<Vec<R>> + Sync,
{
    crate::runtime::check_current_interrupt_now()?;
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let threads = num_threads.clamp(1, 32).min(n);
    if threads <= 1 || n < 32 {
        let output = worker_fn(items)?;
        crate::runtime::check_current_interrupt_now()?;
        return Ok(output);
    }

    let chunk_size = n.div_ceil(threads);
    let ctx = current_exec_context();
    let panic = |_| KallimaError::Cancelled("scoped background worker panicked".into());
    let inline = |chunk: &[T]| {
        crate::runtime::check_current_interrupt_now()?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker_fn(chunk)))
            .map_err(panic)?
    };
    let chunk_results: Vec<Result<Vec<R>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads - 1);
        // The caller owns chunk zero. Stop spawning at the first unavailable
        // helper, then process only the unassigned suffix on this thread.
        for chunk in items[chunk_size..].chunks(chunk_size) {
            let Some(builder) = helper() else { break };
            let f_ref = &worker_fn;
            let ctx = ctx.clone();
            let Ok(handle) = builder.spawn_scoped(s, move || {
                let _guard = SyncExecContextGuard::enter(ctx);
                crate::runtime::check_current_interrupt_now()?;
                f_ref(chunk)
            }) else {
                break;
            };
            handles.push(handle);
        }
        let mut out = Vec::with_capacity(handles.len() + 1);
        out.push(inline(&items[..chunk_size]));
        for handle in handles {
            out.push(handle.join().map_err(panic).and_then(|r| r));
        }
        out
    });
    let assigned = chunk_results.len();
    let mut merged = Vec::with_capacity(n);
    for res in chunk_results {
        merged.extend(res?);
    }
    for chunk in items.chunks(chunk_size).skip(assigned) {
        merged.extend(inline(chunk)?);
    }
    crate::runtime::check_current_interrupt_now()?;
    Ok(merged)
}

#[cfg(test)]
mod build_tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::runtime::{MemoryManager, MemoryPoolKind};

    #[test]
    fn unavailable_helpers_fall_back_without_replaying_chunks() -> Result<()> {
        let items: Vec<_> = (0..129).collect();
        for slots in 0..4 {
            let visits = AtomicUsize::new(0);
            let mut available = (0..slots).map(|_| std::thread::Builder::new());
            let out = map_with_helpers(
                &items,
                4,
                |chunk| {
                    visits.fetch_add(chunk.len(), Ordering::Relaxed);
                    Ok(chunk.to_vec())
                },
                || available.next(),
            )?;
            assert_eq!(out, items);
            assert_eq!(visits.load(Ordering::Relaxed), items.len());
        }
        Ok(())
    }

    #[test]
    fn ordered_chunks_join_and_release_on_failure_and_cancellation() -> Result<()> {
        let memory = MemoryManager::new(4096);
        let ctx = ExecutionContext::new(Arc::new(ManualClock::new(0)));
        let _guard = SyncExecContextGuard::enter(Some(ctx.clone()));
        let items: Vec<_> = (0..129).collect();
        let result = parallel_map_chunks(&items, 4, |chunk| {
            let _held = memory.try_reserve(MemoryPoolKind::CompactionSpill, 1024)?;
            assert!(current_exec_context().is_some_and(|c| Arc::ptr_eq(&c, &ctx)));
            if chunk[0] == 33 {
                return Err(KallimaError::Storage("injected worker error".into()));
            }
            Ok(chunk.to_vec())
        });
        assert!(matches!(result, Err(KallimaError::Storage(_))));
        assert_eq!(memory.used_bytes(), 0);
        assert_eq!(parallel_map_chunks(&items, 4, |c| Ok(c.to_vec()))?, items);
        let result = parallel_map_chunks(&items, 4, |chunk| {
            let _held = memory.try_reserve(MemoryPoolKind::CompactionSpill, 1024)?;
            if chunk[0] == 33 {
                ctx.cancel_token.cancel();
            }
            crate::runtime::check_current_interrupt_now()?;
            Ok(chunk.to_vec())
        });
        assert!(matches!(result, Err(KallimaError::Cancelled(_))));
        assert!(ctx.cancel_token.is_cancelled());
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }
}
