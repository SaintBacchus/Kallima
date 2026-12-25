//! Optional soft limit inside the fixed query semaphore. No reservation
//! survives cancellation, and a smaller window never revokes active reads.
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::Notify;

#[derive(Default)]
pub(crate) struct RangeWindow {
    active: AtomicUsize,
    changed: Notify,
}

pub(crate) struct RangePermit<'a>(&'a RangeWindow, pub(crate) usize);

impl RangeWindow {
    pub(crate) fn try_enter(&self, width: usize) -> Option<RangePermit<'_>> {
        self.active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < width).then_some(n + 1)
            })
            .ok()
            .map(|_| RangePermit(self, width))
    }

    pub(crate) async fn enter(&self, width: impl Fn() -> usize) -> RangePermit<'_> {
        loop {
            // Register before checking the count so a concurrent release cannot be lost.
            let changed = self.changed.notified();
            if let Some(permit) = self.try_enter(width()) {
                return permit;
            }
            changed.await;
        }
    }
}

impl Drop for RangePermit<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::AcqRel);
        // Each waiter may have a different byte cost. Reconsider all queued
        // leaders after an RTT sample, an error or a cancellation.
        self.0.changed.notify_waiters();
    }
}
