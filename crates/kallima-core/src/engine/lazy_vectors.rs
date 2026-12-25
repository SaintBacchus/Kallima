//! Overlap lazy segment reads on one query coordinator. None of these futures
//! are spawned, so they share the caller's range semaphore and cancellation
//! context, and at most one segment can do CPU work at a time.

use std::mem::size_of;
use std::time::Instant;

use futures::stream::{FuturesUnordered, StreamExt};

use super::{
    lazy_vector_predicate, ActiveSegment, ColumnCatalog, DeltaOverlay, DistanceMetric,
    KallimaEngine, NamespaceSchema, QueryRequest, VectorHit,
};
use crate::cache::lazy_rabitq::LazyRabitqHandle;
use crate::error::Result;
use crate::index::vector::ivf_rabitq::{RabitqCandidate, RankedLeafPartition};
use crate::observability::lazy::LazyQueryTimer;
use crate::runtime::{
    check_current_interrupt_now, current_guardrails, estimate_query_working_set_bytes,
    reserve_current_query_memory, MemoryPoolKind, MemoryReservation, QueryMemoryGuard,
};

/// Protect the ordinary per-segment search. Only the optional tail competes
/// for a query-wide budget, regardless of the number of concurrent readers.
pub(super) enum ProbePlan {
    Disabled,
    Single,
    Shared(Vec<(usize, f32)>),
}

impl ProbePlan {
    const EXTRA: usize = 24;

    pub(super) fn limit(&self, idx: usize) -> usize {
        match self {
            Self::Disabled => 0,
            Self::Single => usize::MAX,
            Self::Shared(best) => best.iter().filter(|(i, _)| *i == idx).count(),
        }
    }

    fn offer(best: &mut Vec<(usize, f32)>, idx: usize, scores: &[f32]) {
        // Each offer is a descending prefix. Equal scores retain newest-first
        // segment order and the reader's own partition tie break.
        for &score in scores {
            if !score.is_finite() {
                break;
            }
            let pos = best.partition_point(|&(_, other)| other.total_cmp(&score).is_ge());
            if pos == Self::EXTRA {
                break;
            }
            if best.len() == Self::EXTRA {
                best.pop();
            }
            best.insert(pos, (idx, score));
        }
    }
}

pub(super) struct LazyVectorQuery<'a> {
    pub engine: &'a KallimaEngine,
    pub ns: &'a str,
    pub segments: &'a [ActiveSegment],
    pub delta: &'a DeltaOverlay,
    pub req: &'a QueryRequest,
    pub schema: Option<&'a NamespaceSchema>,
    pub catalog: &'a ColumnCatalog,
    pub metric: DistanceMetric,
    pub now_ms: i64,
    pub candidate_k: usize,
    pub fusion: bool,
    pub timer: &'a LazyQueryTimer,
}

impl LazyVectorQuery<'_> {
    /// Select the same per-segment prefix whether a segment is warm (mmap)
    /// or read through Range. Do not fetch any new data during this pass.
    pub(super) fn primary_probes(&self) -> Result<ProbePlan> {
        let inner = &self.engine.inner;
        let Some(query) = self.req.vector.as_deref() else {
            return Ok(ProbePlan::Disabled);
        };
        if !inner.cfg.adaptive_ivf_probes
            || self.fusion
            || self.req.filter.is_some()
            || !self.delta.is_empty()
            || self.segments.is_empty()
            || self.segments.iter().any(|s| {
                !s.del_bitmap.is_empty() || !inner.cache.supports_adaptive_probes(&s.reader)
            })
        {
            return Ok(ProbePlan::Disabled);
        }
        if self.segments.len() == 1 {
            return Ok(ProbePlan::Single);
        }
        if self.metric != DistanceMetric::Cosine || query.len() < 1536 {
            return Ok(ProbePlan::Disabled);
        }
        let start = Instant::now();
        let mut best = Vec::with_capacity(ProbePlan::EXTRA);
        for (idx, seg) in self.segments.iter().enumerate().rev() {
            check_current_interrupt_now()?;
            let scores = if let Some(reader) = &seg.reader.vec_reader {
                reader.extra_probe_scores(query)?
            } else if let Some(reader) = &seg.reader.lazy_rabitq {
                reader.extra_probe_scores(query)?
            } else {
                continue;
            };
            ProbePlan::offer(&mut best, idx, &scores);
        }
        if let Some(profile) = &self.timer.profile {
            profile.add_vec_coarse_us(start.elapsed().as_micros() as u64);
        }
        Ok(ProbePlan::Shared(best))
    }

    pub(super) async fn search(
        &self,
        space: Option<&str>,
        q: &[f32],
        probes: &ProbePlan,
    ) -> Result<Vec<VectorHit>> {
        let mut jobs = self
            .segments
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(i, seg)| {
                let reader = &seg.reader;
                let handle = match space {
                    None if reader.vec_reader.is_none() => reader.lazy_rabitq.as_deref(),
                    Some(name) if !reader.named_vec_readers.contains_key(name) => {
                        reader.named_lazy_rabitq.get(name).map(|h| h.as_ref())
                    }
                    _ => None,
                };
                handle.map(|lazy| (i, lazy))
            });
        if jobs.clone().next().is_none() {
            return Ok(Vec::new());
        }
        let unit: Vec<f32>;
        let prepared = if self.metric == DistanceMetric::Cosine {
            let norm = crate::simd::norm_sq_f32(q).sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                unit = q.iter().map(|&x| x * inv).collect();
                &unit[..]
            } else {
                q
            }
        } else {
            q
        };
        let (width, _reserved) = self.plan(jobs.clone());
        let mut hits = Vec::new();
        if width == 1 {
            for (idx, lazy) in jobs {
                let (_, batch) = self
                    .segment(idx, lazy, q, prepared, probes.limit(idx))
                    .await?;
                hits.extend(batch);
            }
            return Ok(hits);
        }

        // A slow newest segment must not block a later error or leave slots
        // idle. Dropping this set on failure also drops all outstanding reads.
        let mut active = FuturesUnordered::new();
        let mut complete = Vec::new();
        loop {
            while active.len() < width {
                let Some((idx, lazy)) = jobs.next() else {
                    break;
                };
                active.push(self.segment(idx, lazy, q, prepared, probes.limit(idx)));
            }
            let Some(batch) = active.next().await else {
                break;
            };
            complete.push(batch?);
            check_current_interrupt_now()?;
        }
        // Keep serial newest-first order for first-wins merges and ties.
        complete.sort_unstable_by_key(|(idx, _)| std::cmp::Reverse(*idx));
        for (_, batch) in complete {
            hits.extend(batch);
        }
        Ok(hits)
    }

    /// The serial working set is charged by query_inner. Reserve headroom
    /// for extra active readers before they start. The IO scheduler charges
    /// transport buffers separately and already enforces the shared byte cap.
    fn plan<'a>(
        &self,
        jobs: impl Iterator<Item = (usize, &'a LazyRabitqHandle)>,
    ) -> (usize, Option<(MemoryReservation, QueryMemoryGuard)>) {
        let inner = &self.engine.inner;
        let io = inner.storage.io_config();
        let limit = inner
            .cfg
            .lazy_vector_concurrency
            .min(io.max_parallel_ranges)
            .min(io.max_foreground_concurrency);
        if limit < 2 || self.segments.len() < 2 {
            return (1, None);
        }
        let mut count = 0;
        let mut scratch = 0;
        for (idx, lazy) in jobs {
            count += 1;
            let h = &lazy.coarse().header;
            // Allow for candidate Vec growth, the visibility bitmap, coarse
            // ranking, rotated query and LUT, plus a window of exact rows.
            let bytes = h
                .num_vecs
                .saturating_mul(2 * size_of::<RabitqCandidate>())
                .saturating_add(self.segments[idx].reader.docs.len().div_ceil(8))
                .saturating_add(h.nlist.saturating_mul(size_of::<RankedLeafPartition>()))
                .saturating_add(h.padded_dim.saturating_mul(8));
            scratch = scratch.max(
                (bytes as u64).saturating_add(estimate_query_working_set_bytes(
                    self.candidate_k,
                    h.dim,
                    false,
                    self.req.rerank_exact,
                )),
            );
        }
        let mut available = inner.memory.available_bytes();
        if let Some(tracker) = current_guardrails() {
            let max = tracker.limits().max_memory_per_query;
            if max != 0 {
                available = available.min(max.saturating_sub(tracker.usage().memory_bytes));
            }
        }
        // Leave at least half the remaining budget for IO and cache fills.
        for width in (2..=limit.min(count)).rev() {
            let bytes = scratch.saturating_mul((width - 1) as u64);
            if bytes > available / 2 {
                continue;
            }
            if let Ok(memory) = inner.memory.try_reserve(MemoryPoolKind::HotReaders, bytes) {
                if let Ok(query) = reserve_current_query_memory(bytes) {
                    return (width, Some((memory, query)));
                }
            }
        }
        (1, None)
    }

    async fn segment(
        &self,
        idx: usize,
        lazy: &LazyRabitqHandle,
        q: &[f32],
        prepared: &[f32],
        max_extra: usize,
    ) -> Result<(usize, Vec<VectorHit>)> {
        check_current_interrupt_now()?;
        let seg = &self.segments[idx];
        let start = Instant::now();
        let pred = lazy_vector_predicate(
            seg,
            &self.segments[idx + 1..],
            self.delta,
            self.req.filter.as_ref(),
            self.now_ms,
            self.req.validity,
            Some(self.catalog),
        )?;
        if let Some(profile) = &self.timer.profile {
            profile.add_filter_us(start.elapsed().as_micros() as u64);
        }
        let (hits, wrote_cache) = lazy
            .search_impl(
                q,
                prepared,
                self.metric,
                self.candidate_k,
                self.req.top_k,
                self.req.rerank_exact,
                self.fusion
                    .then(|| self.engine.inner.cache.fusion_nprobe(lazy))
                    .transpose()?,
                max_extra,
                &seg.reader.docs,
                pred,
                self.req.filter.as_ref(),
                Some(self.catalog),
                self.schema,
                None,
                self.timer,
            )
            .await?;
        if wrote_cache {
            self.engine.inner.cache.record_disk_usage(self.ns);
        }
        Ok((idx, hits))
    }
}

#[cfg(test)]
mod tests {
    use super::ProbePlan;

    #[test]
    fn shared_probe_budget_selects_best_prefixes_across_segments() {
        let mut best = Vec::new();
        ProbePlan::offer(&mut best, 3, &[0.60; 18]);
        ProbePlan::offer(&mut best, 2, &[0.55; 18]);
        ProbePlan::offer(&mut best, 1, &[0.75; 12]);
        ProbePlan::offer(&mut best, 0, &[0.80, 0.70, 0.65, 0.60, 0.59]);
        // Older segments can displace a weaker score, but lose equal scores.
        let plan = ProbePlan::Shared(best);
        assert_eq!([3, 12, 0, 9], [0, 1, 2, 3].map(|i| plan.limit(i)));
        assert_eq!(plan.limit(8), 0);
        assert_eq!(ProbePlan::Disabled.limit(0), 0);
        assert_eq!(ProbePlan::Single.limit(0), usize::MAX);
    }

    #[test]
    fn shared_probe_budget_stays_bounded_and_never_skips_a_bad_score() {
        let mut best = Vec::with_capacity(ProbePlan::EXTRA);
        ProbePlan::offer(&mut best, 1000, &[0.9, f32::NAN, 0.8]);
        ProbePlan::offer(&mut best, 999, &[f32::INFINITY]);
        ProbePlan::offer(&mut best, 998, &[]);
        assert_eq!(best, vec![(1000, 0.9)]);
        for idx in (0..998).rev() {
            ProbePlan::offer(&mut best, idx, &[0.6, 0.5, 0.4]);
        }
        assert_eq!(best.len(), ProbePlan::EXTRA);
        assert_eq!(best.capacity(), ProbePlan::EXTRA);
        assert_eq!(best.last(), Some(&(975, 0.6)));
    }
}
