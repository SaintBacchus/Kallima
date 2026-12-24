//! Passive startup estimates from completed Range requests. Only native S3 measures bandwidth.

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

// Keep the size and available validators with the body, including when
// single-flight elects another query as the leader for this exact chunk.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct RangeObject {
    pub size: u64,
    etag: Option<String>,
    version: Option<String>,
}

#[derive(Clone)]
pub(super) struct RangeChunk {
    pub bytes: Bytes,
    pub object: Option<RangeObject>,
}

/// Grow once to the reserved byte count, without geometric spare capacity.
pub(super) fn assembly_buffer(bytes: u64) -> crate::error::Result<Vec<u8>> {
    let exhausted = || crate::error::KallimaError::ResourceExhausted {
        pool: "range assembly",
        requested: bytes,
        available: 0,
    };
    let size = usize::try_from(bytes).map_err(|_| exhausted())?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(size).map_err(|_| exhausted())?;
    Ok(buffer)
}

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

    pub(super) fn startup_us(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).0
    }

    fn estimate(&self) -> Option<(u64, u64)> {
        let (us, rate) = *self.0.lock().unwrap_or_else(|e| e.into_inner());
        (us != 0 && rate != 0).then_some((us, rate))
    }
}

impl StorageClient {
    /// Smoothed request startup in microseconds and body throughput in bytes/second.
    pub(crate) fn range_cost(&self) -> Option<(u64, u64)> {
        self.io.range_cost.estimate()
    }

    /// Called per physical attempt, inside scheduler admission, dedup and retry.
    pub(super) async fn fetch_range_bytes(
        &self,
        path: &ObjPath,
        range: Range<u64>,
    ) -> object_store::Result<RangeChunk> {
        let start = Instant::now();
        if let Some(delay) = self.simulated_get_delay {
            tokio::time::sleep(delay).await;
        }
        let native = self.s3_heads.is_some();
        let adaptive = self.io_config().adaptive_ranges;
        if !native && !adaptive {
            return Ok(RangeChunk {
                bytes: self.store.get_range(path, range).await?,
                object: None,
            });
        }
        // A bounded GET supplies the full object size without a separate HEAD.
        let opts = GetOptions {
            range: Some(range.clone().into()),
            ..Default::default()
        };
        let store = self.s3_ranges.as_ref().unwrap_or(&self.store);
        let mut response = store.get_opts(path, opts).await?;
        let headers = Instant::now();
        let complete = response.range == range;
        let object = adaptive.then(|| RangeObject {
            size: response.meta.size,
            etag: response.meta.e_tag.take(),
            version: response.meta.version.take(),
        });
        let bytes = response.bytes().await?;
        if complete && !bytes.is_empty() && bytes.len() as u64 == range.end - range.start {
            if native {
                self.io.range_cost.record(
                    headers.duration_since(start),
                    headers.elapsed(),
                    bytes.len(),
                );
            } else if bytes.len() <= 512 * 1024 {
                // Only native S3 has a meaningful header timestamp.
                self.io
                    .range_cost
                    .record(start.elapsed(), Duration::ZERO, 0);
            }
        }
        Ok(RangeChunk { bytes, object })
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
