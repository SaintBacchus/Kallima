//! Attribute a lazy search's wall time once, even if several segments rerank concurrently.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::QueryProfileCollector;

/// The lifetime of this clock is one lazy stage, not that of the caller's execution context.
/// Use the union of all rerank intervals for Fetch. Query gets the remaining wall time.
/// The separate I/O and CPU counters retain *all* segment work, including overlap.
pub(crate) struct LazyQueryTimer {
    origin: Instant,
    pub(crate) profile: Option<Arc<QueryProfileCollector>>,
    activity: Mutex<Activity>,
    #[cfg(test)]
    manual: Option<crate::clock::ManualClock>,
}

#[derive(Default)]
struct Activity {
    active: usize,
    since_us: u64,
    wall_us: u64,
}

pub(crate) enum Rerank {
    Io,
    Cpu,
}

impl LazyQueryTimer {
    pub(crate) fn new(profile: Option<Arc<QueryProfileCollector>>) -> Self {
        Self {
            origin: Instant::now(),
            profile,
            activity: Mutex::default(),
            #[cfg(test)]
            manual: None,
        }
    }

    fn elapsed_us(&self) -> u64 {
        #[cfg(test)]
        if let Some(clock) = &self.manual {
            use crate::clock::Clock;
            return clock.now_ms() as u64 * 1000;
        }
        self.origin.elapsed().as_micros() as u64
    }

    /// Lock only for the transition. A cancelled future closes its interval on drop.
    pub(crate) fn start(&self, kind: Rerank) -> RerankGuard<'_> {
        let mut activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        let start_us = self.elapsed_us();
        if activity.active == 0 {
            activity.since_us = start_us;
        }
        activity.active += 1;
        RerankGuard {
            timer: self,
            start_us,
            kind,
        }
    }

    /// Consuming the clock ensures all guards have finished before the split.
    pub(crate) fn phases(self) -> (u64, u64) {
        let elapsed = self.elapsed_us();
        let activity = self
            .activity
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        debug_assert_eq!(activity.active, 0);
        (elapsed.saturating_sub(activity.wall_us), activity.wall_us)
    }
}

#[must_use]
pub(crate) struct RerankGuard<'a> {
    timer: &'a LazyQueryTimer,
    start_us: u64,
    kind: Rerank,
}

impl Drop for RerankGuard<'_> {
    fn drop(&mut self) {
        let mut activity = self
            .timer
            .activity
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let end = self.timer.elapsed_us();
        activity.active -= 1;
        if activity.active == 0 {
            activity.wall_us += end - activity.since_us;
        }
        drop(activity);
        if let Some(profile) = &self.timer.profile {
            match self.kind {
                Rerank::Io => profile.add_rerank_io_us(end - self.start_us),
                Rerank::Cpu => profile.add_rerank_cpu_us(end - self.start_us),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;
    use crate::cache::CacheStatus;
    use crate::clock::ManualClock;

    fn timer(profile: &Arc<QueryProfileCollector>) -> LazyQueryTimer {
        LazyQueryTimer {
            manual: Some(ManualClock::new(0)),
            ..LazyQueryTimer::new(Some(profile.clone()))
        }
    }

    #[test]
    fn serial_remote_and_local_rerank_are_fetch_only() {
        for io in [0, 190] {
            let profile = Arc::new(QueryProfileCollector::new(String::new(), String::new(), 0));
            let time = timer(&profile);
            let clock = time.manual.as_ref().unwrap();
            clock.advance_ms(19);
            if io != 0 {
                let _read = time.start(Rerank::Io);
                clock.advance_ms(io);
            }
            let cpu = time.start(Rerank::Cpu);
            clock.advance_ms(7);
            drop(cpu);
            clock.advance_ms(1);
            let (query, fetch) = time.phases();
            let p = profile.finalize(CacheStatus::Cold, query + fetch, 0, query, fetch);
            assert_eq!(p.query_phase_us, 20_000);
            assert_eq!(p.rerank_io_us, io as u64 * 1000);
            assert_eq!(p.rerank_cpu_us, 7_000);
            assert_eq!(p.fetch_phase_us, p.rerank_io_us + p.rerank_cpu_us);
        }
    }

    #[test]
    fn overlapping_segments_cancel_and_retry_close_only_their_own_intervals() {
        let profile = Arc::new(QueryProfileCollector::new(String::new(), String::new(), 0));
        let time = timer(&profile);
        let clock = time.manual.as_ref().unwrap();
        let mut cancelled = Box::pin(async {
            let _read = time.start(Rerank::Io);
            std::future::pending::<()>().await;
        });
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(cancelled.as_mut().poll(&mut cx).is_pending());
        clock.advance_ms(3);
        let other = time.start(Rerank::Io);
        clock.advance_ms(4);
        drop(cancelled);
        clock.advance_ms(2);
        let cpu = time.start(Rerank::Cpu);
        clock.advance_ms(1);
        drop(other);
        clock.advance_ms(3);
        drop(cpu);
        clock.advance_ms(5);
        let retry = time.start(Rerank::Io);
        clock.advance_ms(6);
        drop(retry);
        let (query, fetch) = time.phases();
        // The union is [0,13) + [18,24), work is 7 + 7 + 4 + 6.
        assert_eq!((query, fetch), (5_000, 19_000));
        let p = profile.finalize(CacheStatus::Cold, query + fetch, 0, query, fetch);
        assert_eq!((p.rerank_io_us, p.rerank_cpu_us), (20_000, 4_000));
        // An execution context can be reused. Previous work cannot move to the next stage.
        let next = timer(&profile);
        next.manual.as_ref().unwrap().advance_ms(9);
        assert_eq!(next.phases(), (9_000, 0));
    }
}
