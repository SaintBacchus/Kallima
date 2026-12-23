//! Passive estimates from completed native S3 Range requests.

use std::ops::Range;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use bytes::Bytes;
use object_store::GetOptions;

use super::{ObjPath, StorageClient};

const MIN_BODY_BYTES: usize = 32 * 1024;
const MAX_STARTUP_US: u64 = 500_000;
// The transport may already have buffered much of the body with the headers.
const MAX_BYTES_PER_SEC: u64 = 256 * 1024 * 1024;

#[derive(Default)]
pub(super) struct RangeCost(Mutex<(u64, u64)>);

impl RangeCost {
    fn record(&self, startup: Duration, body: Duration, bytes: usize) {
        // Zero means no sample. Give each subsequent measurement 1/4 weight.
        fn smooth(old: u64, sample: u64) -> u64 {
            if old == 0 {
                sample
            } else {
                (3 * old + sample + 2) / 4
            }
        }
        let mut estimate = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let startup_us = startup.as_micros().clamp(1, MAX_STARTUP_US as u128) as u64;
        estimate.0 = smooth(estimate.0, startup_us);
        if bytes >= MIN_BODY_BYTES {
            let rate = bytes as u128 * 1_000_000 / body.as_micros().max(1);
            estimate.1 = smooth(estimate.1, rate.clamp(1, MAX_BYTES_PER_SEC as u128) as u64);
        }
    }

    fn estimate(&self) -> Option<(u64, u64)> {
        let (us, rate) = *self.0.lock().unwrap_or_else(|e| e.into_inner());
        (us != 0 && rate != 0).then_some((us, rate))
    }
}

impl StorageClient {
    /// Smoothed request startup in microseconds and body throughput in bytes/second.
    pub(crate) fn range_cost(&self) -> Option<(u64, u64)> {
        self.range_cost.estimate()
    }

    /// Called per physical attempt, inside scheduler admission, dedup and retry.
    pub(super) async fn fetch_range_bytes(
        &self,
        path: &ObjPath,
        range: Range<u64>,
    ) -> object_store::Result<Bytes> {
        if self.s3_heads.is_none() {
            return self.store.get_range(path, range).await;
        }
        // Match ObjectStore::get_range, splitting the two awaits to time them.
        let expected = range.clone();
        let opts = GetOptions {
            range: Some(range.into()),
            ..Default::default()
        };
        let start = Instant::now();
        let response = self.store.get_opts(path, opts).await?;
        let headers = Instant::now();
        let complete = response.range == expected;
        let bytes = response.bytes().await?;
        if complete && !bytes.is_empty() && bytes.len() as u64 == expected.end - expected.start {
            self.range_cost.record(
                headers.duration_since(start),
                headers.elapsed(),
                bytes.len(),
            );
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_bodies_only_update_startup_and_larger_samples_are_smoothed() {
        let cost = RangeCost::default();
        assert_eq!(cost.estimate(), None);
        cost.record(Duration::from_millis(4), Duration::ZERO, MIN_BODY_BYTES - 1);
        assert_eq!(cost.estimate(), None);
        cost.record(
            Duration::from_millis(8),
            Duration::from_millis(125),
            MIN_BODY_BYTES,
        );
        assert_eq!(cost.estimate(), Some((5_000, 256 * 1024)));
        cost.record(
            Duration::from_millis(1),
            Duration::from_millis(125),
            2 * MIN_BODY_BYTES,
        );
        assert_eq!(cost.estimate(), Some((4_000, 320 * 1024)));
        cost.record(Duration::from_millis(8), Duration::ZERO, 256);
        assert_eq!(cost.estimate(), Some((5_000, 320 * 1024)));
    }

    #[test]
    fn buffered_responses_and_outliers_are_bounded_before_smoothing() {
        let cost = RangeCost::default();
        cost.record(Duration::MAX, Duration::ZERO, MIN_BODY_BYTES);
        assert_eq!(cost.estimate(), Some((MAX_STARTUP_US, MAX_BYTES_PER_SEC)));
        let fast = RangeCost::default();
        fast.record(Duration::ZERO, Duration::from_nanos(1), MIN_BODY_BYTES);
        assert_eq!(fast.estimate(), Some((1, MAX_BYTES_PER_SEC)));
    }
}
