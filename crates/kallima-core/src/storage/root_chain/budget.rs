//! Event-driven, process-local background capacity. The host shares one
//! pool across active namespaces. No permanent directory or queue per tenant.
use super::*;
use crate::storage::{with_io_priority, IoPriority};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;
use tokio::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct MaintenanceBudget {
    pub jobs: usize,
    pub scratch_bytes: u64,
    pub read_bytes_per_sec: u64,
    pub write_bytes_per_sec: u64,
}

impl MaintenanceBudget {
    fn validate(&self) -> Result<()> {
        if self.read_bytes_per_sec == 0 || self.write_bytes_per_sec == 0 {
            return Err(KallimaError::InvalidArgument(
                "maintenance rates must be positive; set jobs to zero to pause".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MaintenanceOutcome {
    Idle,
    Backpressure,
    Conflict,
    Published,
}

/// Bytes count GET bodies and conditional PUT attempts by this job only.
/// LIST XML, transport headers and SDK-internal retries require wire traces.
#[derive(Debug, Serialize)]
pub struct MaintenanceReport {
    pub outcome: MaintenanceOutcome,
    pub pending_before: u64,
    pub pending_after: u64,
    pub scratch_peak_bytes: u64,
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub throttle_us: u64,
}

#[derive(Default)]
struct Pacer(Option<Instant>);

impl Pacer {
    fn reserve(&mut self, now: Instant, bytes: u64, rate: u64) -> Instant {
        let start = self.0.map_or(now, |t| t.max(now));
        let nanos = (u128::from(bytes) * 1_000_000_000).div_ceil(u128::from(rate));
        let deadline = start + Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64);
        self.0 = Some(deadline);
        deadline
    }
}

struct Capacity {
    limits: MaintenanceBudget,
    active: BTreeSet<String>,
    disk: u64,
    read: Pacer,
    write: Pacer,
}

#[derive(Clone)]
pub struct MaintenancePool(Arc<Mutex<Capacity>>);

impl MaintenancePool {
    pub fn new(limits: MaintenanceBudget) -> Result<Self> {
        limits.validate()?;
        Ok(Self(Arc::new(Mutex::new(Capacity {
            limits,
            active: BTreeSet::new(),
            disk: 0,
            read: Pacer::default(),
            write: Pacer::default(),
        }))))
    }

    fn lock(&self) -> MutexGuard<'_, Capacity> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// New reservations observe the new limits. Do not revoke occupied
    /// files or cancel a conditional create that might already have won.
    pub fn configure(&self, limits: MaintenanceBudget) -> Result<()> {
        limits.validate()?;
        self.lock().limits = limits;
        Ok(())
    }

    pub fn usage(&self) -> (usize, u64) {
        let cap = self.lock();
        (cap.active.len(), cap.disk)
    }

    pub(crate) async fn background<T>(
        &self,
        namespace: &str,
        operation: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        let job = self.admit(namespace)?;
        CURRENT
            .scope(job, with_io_priority(IoPriority::Background, operation))
            .await
    }

    fn admit(&self, namespace: &str) -> Result<Arc<Job>> {
        let mut cap = self.lock();
        if cap.active.len() >= cap.limits.jobs || !cap.active.insert(namespace.to_owned()) {
            return Err(KallimaError::ResourceExhausted {
                pool: "maintenance_jobs",
                requested: 1,
                available: 0,
            });
        }
        Ok(Arc::new(Job {
            pool: self.clone(),
            namespace: namespace.into(),
            read: 0.into(),
            write: 0.into(),
            throttle: 0.into(),
            disk: 0.into(),
            peak: 0.into(),
        }))
    }
}

struct Job {
    pool: MaintenancePool,
    namespace: String,
    read: AtomicU64,
    write: AtomicU64,
    throttle: AtomicU64,
    disk: AtomicU64,
    peak: AtomicU64,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.pool.lock().active.remove(&self.namespace);
    }
}

tokio::task_local! {static CURRENT:Arc<Job>;}

pub(in crate::storage) async fn transfer(bytes: u64, upload: bool) {
    let Ok(job) = CURRENT.try_with(Arc::clone) else {
        return;
    };
    if bytes == 0 {
        return;
    }
    let now = Instant::now();
    let deadline = {
        let mut cap = job.pool.lock();
        let limits = cap.limits;
        if upload {
            job.write.fetch_add(bytes, Relaxed);
            cap.write.reserve(now, bytes, limits.write_bytes_per_sec)
        } else {
            job.read.fetch_add(bytes, Relaxed);
            cap.read.reserve(now, bytes, limits.read_bytes_per_sec)
        }
    };
    // Account requested delays per operation. Parallel delays may overlap.
    job.throttle
        .fetch_add((deadline - now).as_micros() as u64, Relaxed);
    tokio::time::sleep_until(deadline).await;
}

// A bulk worker performs only local sorting and spilling here. Keep its
// admission and scratch reservations live even if the parent future is
// cancelled before the worker returns. Remote uploads stay on the parent.
pub(super) async fn blocking_range<T: Send + 'static>(
    executor: &crate::runtime::RuntimeExecutor,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let job = CURRENT
        .try_with(Arc::clone)
        .map_err(|_| corrupt("bulk range lacks maintenance admission"))?;
    executor
        .spawn_bg_cpu(move || CURRENT.sync_scope(job, work))
        .await
}

// Foreground scans have a separate disk cap. Preserve any enclosing
// maintenance admission and transfer pacing.
struct ScanLimit {
    limit: u64,
    used: AtomicU64,
}
tokio::task_local! {static SCAN: Arc<ScanLimit>;}

pub(crate) async fn with_scratch_limit<T>(
    bytes: u64,
    task: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    SCAN.scope(
        Arc::new(ScanLimit {
            limit: bytes,
            used: AtomicU64::new(0),
        }),
        task,
    )
    .await
}

pub(super) struct Scratch {
    scan: Option<Arc<ScanLimit>>,
    job: Option<Arc<Job>>,
    bytes: u64,
}
impl Default for Scratch {
    fn default() -> Self {
        Self {
            job: CURRENT.try_with(Arc::clone).ok(),
            scan: SCAN.try_with(Arc::clone).ok(),
            bytes: 0,
        }
    }
}
impl Scratch {
    pub(super) fn reserve(&mut self, bytes: u64) -> Result<()> {
        if let Some(scan) = &self.scan {
            scan.used
                .try_update(Relaxed, Relaxed, |used| {
                    used.checked_add(bytes).filter(|n| *n <= scan.limit)
                })
                .map_err(|used| KallimaError::ResourceExhausted {
                    pool: "scan_scratch",
                    requested: bytes,
                    available: scan.limit.saturating_sub(used),
                })?;
        }
        if let Some(job) = &self.job {
            let mut cap = job.pool.lock();
            let available = cap.limits.scratch_bytes.saturating_sub(cap.disk);
            if bytes > available {
                if let Some(scan) = &self.scan {
                    scan.used.fetch_sub(bytes, Relaxed);
                }
                return Err(KallimaError::ResourceExhausted {
                    pool: "maintenance_scratch",
                    requested: bytes,
                    available,
                });
            }
            cap.disk += bytes;
            job.peak
                .fetch_max(job.disk.fetch_add(bytes, Relaxed) + bytes, Relaxed);
        }
        self.bytes += bytes;
        Ok(())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if let Some(scan) = &self.scan {
            scan.used.fetch_sub(self.bytes, Relaxed);
        }
        if let Some(job) = &self.job {
            job.pool.lock().disk -= self.bytes;
            job.disk.fetch_sub(self.bytes, Relaxed);
        }
    }
}

impl Root {
    pub fn pending_batches(&self) -> u64 {
        self.wal_seq() - self.compacted_seq()
    }
}

impl RootLog {
    /// Process one dirty notification. Retry backpressure and conflicts on
    /// a later host event. Unknown commit outcomes always propagate.
    pub async fn maintain(
        &self,
        pool: &MaintenancePool,
        max_rows: usize,
        max_bytes: u64,
    ) -> Result<MaintenanceReport> {
        let job = pool.admit(&self.ns)?;
        let (outcome, pending_before, pending_after) = CURRENT
            .scope(
                job.clone(),
                with_io_priority(
                    IoPriority::Background,
                    self.maintain_once(max_rows, max_bytes),
                ),
            )
            .await?;
        Ok(MaintenanceReport {
            outcome,
            pending_before,
            pending_after,
            read_bytes: job.read.load(Relaxed),
            written_bytes: job.write.load(Relaxed),
            scratch_peak_bytes: job.peak.load(Relaxed),
            throttle_us: job.throttle.load(Relaxed),
        })
    }

    async fn maintain_once(
        &self,
        rows: usize,
        bytes: u64,
    ) -> Result<(MaintenanceOutcome, u64, u64)> {
        use MaintenanceOutcome::*;
        let base = self.select_read_root(None).await?;
        let before = base.pending_batches();
        if before == 0 {
            return Ok((Idle, 0, 0));
        }
        let outcome = match self.prepare_compaction_at(base, rows, bytes).await {
            Ok(proposal) => match self.commit(&proposal).await {
                Ok(_) => Published,
                Err(KallimaError::PreconditionFailed(_)) => Conflict,
                Err(e) => return Err(e),
            },
            Err(KallimaError::ResourceExhausted {
                pool: "maintenance_scratch",
                ..
            }) => Backpressure,
            Err(e) => return Err(e),
        };
        let after = self.select_read_root(None).await?.pending_batches();
        Ok((outcome, before, after))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> MaintenanceBudget {
        MaintenanceBudget {
            jobs: 2,
            scratch_bytes: 20,
            read_bytes_per_sec: 100,
            write_bytes_per_sec: 50,
        }
    }

    #[test]
    fn reservations_share_a_clock_and_do_not_accumulate_idle_credits() {
        let now = Instant::now();
        let mut pacer = Pacer::default();
        assert_eq!(
            pacer.reserve(now, 10, 100),
            now + Duration::from_millis(100)
        );
        assert_eq!(
            pacer.reserve(now, 20, 100),
            now + Duration::from_millis(300)
        );
        let later = now + Duration::from_secs(12);
        assert_eq!(
            pacer.reserve(later, 1, 3),
            later + Duration::from_nanos(333_333_334)
        );
    }

    #[tokio::test]
    async fn namespace_exclusion_and_disk_reservations_survive_reconfiguration() -> Result<()> {
        let pool = MaintenancePool::new(limits())?;
        let a = pool.admit("a")?;
        assert!(pool.admit("a").is_err());
        let b = pool.admit("b")?;
        assert!(pool.admit("c").is_err());
        let mut one = CURRENT.scope(a, async { Scratch::default() }).await;
        let mut two = CURRENT.scope(b, async { Scratch::default() }).await;
        one.reserve(13)?;
        two.reserve(7)?;
        assert!(one.reserve(1).is_err());
        pool.configure(MaintenanceBudget {
            scratch_bytes: 7,
            jobs: 0,
            ..limits()
        })?;
        assert_eq!(pool.usage(), (2, 20));
        drop(one);
        assert_eq!(pool.usage(), (1, 7));
        assert!(two.reserve(1).is_err());
        drop(two);
        assert_eq!(pool.usage(), (0, 0));
        assert!(pool.admit("c").is_err());
        pool.configure(limits())?;
        drop(pool.admit("c")?);
        assert!(MaintenancePool::new(MaintenanceBudget {
            read_bytes_per_sec: 0,
            ..limits()
        })
        .is_err());
        Ok(())
    }
}
