//! Passive startup estimates from completed Range requests. Only native S3 measures bandwidth.

use std::ops::Range;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::StreamExt;
use object_store::{GetOptions, GetResult, GetResultPayload};

use super::io_scheduler::PendingRange;
use super::{ObjPath, StorageClient};
use crate::runtime::MemoryReservation;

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

// GetResult::bytes uses the returned range as a capacity hint. Reject an
// oversized response before it can grow the admitted assembly buffer.
pub(super) async fn bounded_body(
    mut response: GetResult,
    limit: u64,
    memory: Option<MemoryReservation>,
) -> object_store::Result<(Bytes, Option<MemoryReservation>)> {
    let invalid = || object_store::Error::Generic {
        store: "kallima",
        source: "body exceeds declared response length".into(),
    };
    let mut left = response
        .range
        .end
        .checked_sub(response.range.start)
        .filter(|&n| n <= limit && n <= isize::MAX as u64)
        .ok_or_else(invalid)?;
    let expected = left;
    // GetResult::bytes() offloads File reads internally. Dropping its
    // future can detach that work, so move admission into our own worker.
    if let GetResultPayload::File(mut file, path) = response.payload {
        use std::io::{Read, Seek, SeekFrom};
        let offset = response.range.start;
        let read = move || {
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: format!("Error seeking file {}: {e}", path.display()).into(),
                })?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(expected as usize)
                .map_err(|e| object_store::Error::Generic {
                    store: "kallima",
                    source: Box::new(e),
                })?;
            buf.resize(expected as usize, 0);
            file.read_exact(&mut buf).map_err(|e| match e.kind() {
                std::io::ErrorKind::UnexpectedEof => object_store::Error::Generic {
                    store: "kallima",
                    source: "unexpected EOF while reading response body".into(),
                },
                _ => object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: format!("Unable to read data from file {}: {e}", path.display()).into(),
                },
            })?;
            Ok((Bytes::from(buf), memory))
        };
        return match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle
                    .spawn_blocking(read)
                    .await
                    .map_err(|err| object_store::Error::Generic {
                        store: "kallima",
                        source: Box::new(err),
                    })?
            }
            Err(_) => read(),
        };
    }
    if let GetResultPayload::Stream(stream) = response.payload {
        response.payload = GetResultPayload::Stream(
            stream
                .map(move |part| {
                    let part = part?;
                    left = left.checked_sub(part.len() as u64).ok_or_else(invalid)?;
                    Ok(part)
                })
                .boxed(),
        );
    }
    let body = response.bytes().await?;
    if body.len() as u64 != expected {
        return Err(object_store::Error::Generic {
            store: "kallima",
            source: "unexpected EOF while reading response body".into(),
        });
    }
    Ok((body, memory))
}

#[derive(Default)]
pub(super) struct RangeCost(Mutex<Samples>);

#[derive(Default)]
struct Samples {
    startup_us: u64,
    rate: u64,
    slow: bool,
    cooldown: u8,
}

impl RangeCost {
    pub(super) fn record(&self, startup: Duration, body: Duration, bytes: usize) {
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
        // A single slow response is common under jitter. Two consecutive
        // jumps above twice the *previous* EWMA indicate a possible queue,
        // not a reason to open more connections. Count down by completions
        // so a stable new path can ramp up again without a timer.
        let slow = estimate.startup_us != 0 && startup_us > (estimate.startup_us * 2).max(10_000);
        estimate.cooldown = if slow && estimate.slow {
            8
        } else {
            estimate.cooldown.saturating_sub(1)
        };
        estimate.slow = slow;
        estimate.startup_us = smooth(estimate.startup_us, startup_us);
        if bytes >= MIN_BODY_BYTES {
            let rate = bytes as u128 * 1_000_000 / body.as_micros().max(1);
            estimate.rate = smooth(
                estimate.rate,
                rate.clamp(1, MAX_BYTES_PER_SEC as u128) as u64,
            );
        }
    }

    pub(super) fn window(&self, limit: usize) -> usize {
        let samples = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let width = limit.min(match samples.startup_us {
            0..=1_999 => 4,
            2_000..=9_999 => 8,
            _ => 16,
        });
        if samples.cooldown != 0 {
            width.div_ceil(2)
        } else {
            width
        }
    }

    fn estimate(&self) -> Option<(u64, u64)> {
        let samples = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let (us, rate) = (samples.startup_us, samples.rate);
        (us != 0 && rate != 0).then_some((us, rate))
    }
}

impl StorageClient {
    /// Smoothed request startup in microseconds and body throughput in bytes/second.
    pub(crate) fn range_cost(&self) -> Option<(u64, u64)> {
        self.io.shared.range_cost.estimate()
    }

    /// Called per physical attempt, inside scheduler admission, dedup and retry.
    pub(super) async fn fetch_range_bytes(
        &self,
        path: &ObjPath,
        range: Range<u64>,
        memory: Option<MemoryReservation>,
    ) -> object_store::Result<PendingRange> {
        let start = Instant::now();
        if let Some(delay) = self.simulated_get_delay {
            tokio::time::sleep(delay).await;
        }
        let native = self.s3_heads.is_some();
        let adaptive = self.io_config().adaptive_ranges;
        // A tracked fixed-width local read must expose the File too.
        // ObjectStore::get_range can detach its own uncharged blocking work.
        if !native && !adaptive && memory.is_none() {
            return Ok((
                RangeChunk {
                    bytes: self.store.get_range(path, range).await?,
                    object: None,
                },
                memory,
            ));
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
        let (bytes, memory) =
            bounded_body(response, range.end.saturating_sub(range.start), memory).await?;
        if complete && !bytes.is_empty() && bytes.len() as u64 == range.end - range.start {
            if native {
                self.io.shared.range_cost.record(
                    headers.duration_since(start),
                    headers.elapsed(),
                    bytes.len(),
                );
            } else if adaptive && bytes.len() <= 512 * 1024 {
                // Only native S3 has a meaningful header timestamp.
                self.io
                    .shared
                    .range_cost
                    .record(start.elapsed(), Duration::ZERO, 0);
            }
        }
        Ok((RangeChunk { bytes, object }, memory))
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
