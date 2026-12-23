//! Overlap synchronous index reads without running Tantivy on an async worker.
//! Candidates belong to one immutable query view and are merged newest first.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use super::{segment_ft_filter_safe, ActiveSegment, ColumnCatalog, KallimaEngine, QueryRequest};
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_guardrails, estimate_query_working_set_bytes,
    reserve_current_query_memory, QueryMemoryGuard,
};
use crate::types::{TextHit, ValidityScope};

pub(super) fn can_push_down(
    seg: &ActiveSegment,
    req: &QueryRequest,
    catalog: &ColumnCatalog,
) -> bool {
    (req.validity == ValidityScope::All || !seg.reader.docs.has_bitemporal())
        && req
            .filter
            .as_ref()
            .is_none_or(|f| segment_ft_filter_safe(seg, f, catalog))
}

#[derive(Default)]
pub(super) struct SegmentHits {
    pub hits: BTreeMap<usize, Vec<TextHit>>,
    pub elapsed_us: u64,
    _memory: Option<Arc<QueryMemoryGuard>>,
}

impl KallimaEngine {
    /// Submit from the async coordinator, never from a worker waiting for a
    /// slot in its own pool. Each job inherits this query's execution context
    /// (range semaphore, cancellation, deadline, profile and guardrails).
    pub(super) async fn search_lazy_segments(
        &self,
        segments: &[ActiveSegment],
        req: &Arc<QueryRequest>,
        catalog: &ColumnCatalog,
        now_ms: i64,
        fetch_k: usize,
    ) -> Result<SegmentHits> {
        if req.text.is_none() || segments.len() < 2 {
            return Ok(SegmentHits::default());
        }
        let io = self.inner.storage.io_config();
        let cfg = &self.inner.cfg.runtime;
        let width = cfg
            .query_cpu_threads
            .min(cfg.max_query_cpu_queue)
            .min(io.max_parallel_ranges)
            .min(io.max_foreground_concurrency);
        if width < 2 {
            return Ok(SegmentHits::default());
        }
        // A post-filter can require every hit in a segment. Leave those
        // searches on the streaming serial path, as well as local readers.
        let mut jobs = Vec::new();
        let mut candidates = 0usize;
        for (idx, seg) in segments.iter().enumerate().rev() {
            check_current_interrupt_now()?;
            if seg.reader.ft_is_lazy && can_push_down(seg, req, catalog) {
                // TopDocs allocates for the requested limit even on a tiny
                // segment shadowed by a large delta.
                let k = fetch_k
                    .saturating_add(seg.del_bitmap.len())
                    .min(seg.reader.docs.len());
                candidates = candidates.saturating_add(k);
                jobs.push((idx, k));
            }
        }
        if jobs.len() < 2 {
            return Ok(SegmentHits::default());
        }

        // Use the existing per-hit estimate for retained candidates. Leave
        // at least half of the remaining budget for index reads and replay.
        let bytes = estimate_query_working_set_bytes(candidates, 0, false, false);
        let mut available = self.inner.memory.available_bytes();
        if let Some(tracker) = current_guardrails() {
            let max = tracker.limits().max_memory_per_query;
            if max > 0 {
                available = available.min(max.saturating_sub(tracker.usage().memory_bytes));
            }
        }
        if bytes > available / 2 {
            return Ok(SegmentHits::default());
        }
        let start = Instant::now();
        let reservation = Arc::new(reserve_current_query_memory(bytes)?);
        let mut prepared = SegmentHits {
            _memory: Some(reservation.clone()),
            ..SegmentHits::default()
        };
        for group in jobs.chunks(width) {
            check_current_interrupt_now()?;
            let tasks = group.iter().map(|&(idx, k)| {
                let reader = segments[idx].reader.clone();
                let req = req.clone();
                let hold = reservation.clone();
                self.inner.executor.spawn_query_cpu(move || {
                    // A dropped coordinator cannot release memory still in
                    // use by an already submitted worker.
                    let _hold = hold;
                    let (Some(ft), Some(text)) = (&reader.ft_reader, &req.text) else {
                        return Err(KallimaError::InvalidArgument(
                            "missing lazy full-text reader or query".into(),
                        ));
                    };
                    Ok(ft.search_bm25_with_options(
                        text,
                        &req.fulltext_options,
                        req.filter.as_ref(),
                        now_ms,
                        k,
                    ))
                })
            });
            // Dropping a CPU task's receiver does not stop its job. Drain
            // this whole group before returning an error or starting another.
            let results = futures::future::join_all(tasks).await;
            check_current_interrupt_now()?;
            let mut queue_full = false;
            for (&(idx, _), result) in group.iter().zip(results) {
                match result {
                    Ok(hits) => {
                        prepared.hits.insert(idx, hits?);
                    }
                    // The queue filled after planning. Unsubmitted work will
                    // run in the ordinary merge job, without retrying any GET.
                    Err(KallimaError::ResourceExhausted {
                        pool: "query-cpu", ..
                    }) => queue_full = true,
                    Err(err) => return Err(err),
                }
            }
            if queue_full {
                break;
            }
        }
        prepared.elapsed_us = start.elapsed().as_micros() as u64;
        Ok(prepared)
    }
}
