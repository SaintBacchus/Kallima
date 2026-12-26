//! Overlap lazy segment reads on one query coordinator. None of these futures
//! are spawned, so they share the caller's range semaphore and cancellation
//! context, and at most one segment can do CPU work at a time.

mod global;
mod reuse;
pub(super) use reuse::CachedWindow;

use std::mem::size_of;
use std::time::Instant;

use futures::stream::{FuturesUnordered, StreamExt};

use super::{
    lazy_vector_predicate, ActiveSegment, ColumnCatalog, DeltaOverlay, DistanceMetric,
    KallimaEngine, NamespaceSchema, QueryRequest, VectorHit,
};
use crate::cache::lazy_rabitq::{LazyRabitqHandle, RerankRow};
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
    LowDim {
        multiplier: usize,
        bytes: u64,
        caps: Vec<usize>,
    },
    Shared(Vec<(usize, f32)>),
}

impl ProbePlan {
    const EXTRA: usize = 24;

    pub(super) fn limit(&self, idx: usize) -> usize {
        match self {
            Self::Disabled | Self::LowDim { .. } => 0,
            Self::Single => usize::MAX,
            Self::Shared(best) => best.iter().filter(|(i, _)| *i == idx).count(),
        }
    }

    pub(super) fn multiplier(&self) -> usize {
        match self {
            Self::LowDim { multiplier, .. } => *multiplier,
            _ => 1,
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

/// Merge only the bounded local prefixes. Keeping the best M after each
/// segment is equivalent to a single global selection under this total
/// order, including when readers complete out of order.
struct RerankWindow {
    rows: Vec<(usize, RerankRow)>,
    top_k: usize,
    limit: usize,
    _memory: QueryMemoryGuard,
}

impl RerankWindow {
    fn new(top_k: usize) -> Result<Self> {
        let limit = top_k.saturating_mul(5).max(32);
        // The merge holds at most two windows, plus one compact prefix
        // returned by the reader. Do not preallocate from untrusted K.
        let bytes = limit.saturating_mul(3 * size_of::<(usize, RerankRow)>());
        Ok(Self {
            rows: Vec::new(),
            top_k,
            limit,
            _memory: reserve_current_query_memory(bytes as u64)?,
        })
    }

    fn offer(&mut self, idx: usize, batch: Vec<RerankRow>) {
        self.rows.reserve_exact(batch.len());
        self.rows.extend(batch.into_iter().map(|row| (idx, row)));
        if self.rows.len() > self.limit {
            self.rows.select_nth_unstable_by(self.limit, Self::compare);
            self.rows.truncate(self.limit);
        }
    }

    fn compare((ia, a): &(usize, RerankRow), (ib, b): &(usize, RerankRow)) -> std::cmp::Ordering {
        b.estimate
            .total_cmp(&a.estimate)
            .then_with(|| ib.cmp(ia))
            .then_with(|| a.slot.cmp(&b.slot))
    }

    /// Always keep the best 4K estimates (at least 32). In the next K
    /// positions also keep intervals overlapping the Kth highest lower
    /// endpoint. Bounds are statistical, not an exact recall guarantee.
    /// Only prune after the merge, so completion order cannot affect it.
    fn prune_tail(&mut self) {
        let floor = self.top_k.saturating_mul(4).max(32);
        if self.rows.len() <= floor {
            return;
        }
        let (_, (_, kth), _) = self
            .rows
            .select_nth_unstable_by(self.top_k.max(1) - 1, |(_, a), (_, b)| {
                b.lower.total_cmp(&a.lower)
            });
        let cutoff = kth.lower;
        self.rows.select_nth_unstable_by(floor, Self::compare);
        let mut pos = 0;
        self.rows.retain(|(_, row)| {
            let keep = pos < floor || row.upper >= cutoff;
            pos += 1;
            keep
        });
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
        // Limit amplification per query as well as per reader. Keep the
        // high-dimensional adaptive policy independent of this option.
        let low_dim = inner.cfg.low_dim_ivf_probe_multiplier > 1
            && self.metric == DistanceMetric::Cosine
            && query.len() <= 256
            && self.segments.len() <= 8
            && self.req.top_k <= 32
            && self.req.rerank_exact
            && self.req.time_decay.is_none();
        if !(inner.cfg.adaptive_ivf_probes || low_dim)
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
        if low_dim {
            let multiplier = inner.cfg.low_dim_ivf_probe_multiplier;
            let gap = inner.storage.io_config().range_coalesce_gap_bytes;
            // Bound every admitted segment up front. Neither cache hits nor
            // parallel scheduling may silently change the probe multiplier.
            let mut bytes = 0u64;
            for segment in self.segments {
                let reader = &segment.reader;
                let scratch = if let Some(local) = &reader.vec_reader {
                    local.probe_multiplier_memory(multiplier, self.candidate_k, gap)
                } else if let Some(remote) = &reader.lazy_rabitq {
                    remote.probe_multiplier_memory(multiplier, self.candidate_k, gap)
                } else {
                    0
                };
                bytes = bytes.saturating_add(scratch);
            }
            return Ok(if bytes == 0 {
                ProbePlan::Disabled
            } else {
                ProbePlan::LowDim {
                    multiplier,
                    bytes,
                    caps: Vec::new(),
                }
            });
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
        let share = self.can_share_rerank(space);
        let mut window = share
            .then(|| RerankWindow::new(self.req.top_k))
            .transpose()?;
        let mut hits = Vec::new();
        if width == 1 && !share {
            for (idx, lazy) in jobs {
                let (_, batch, _) = self.segment(idx, lazy, q, prepared, probes, None).await?;
                hits.extend(batch);
            }
            return Ok(hits);
        }

        // A slow newest segment must not block a later error or leave slots
        // idle. Dropping this set on failure also drops all outstanding reads.
        let mut active = FuturesUnordered::new();
        let mut complete = Vec::new();
        let mut reusable = share && self.may_reuse_window(q);
        let reused = match &mut window {
            Some(w) if reusable => self.restore_window(q, probes, w)?,
            _ => false,
        };
        if !reused {
            loop {
                while active.len() < width {
                    let Some((idx, lazy)) = jobs.next() else {
                        break;
                    };
                    active.push(async move {
                        let mut rows = Vec::new();
                        let batch = self
                            .segment(idx, lazy, q, prepared, probes, share.then_some(&mut rows))
                            .await?;
                        Ok::<_, crate::error::KallimaError>((batch, rows))
                    });
                }
                let Some(batch) = active.next().await else {
                    break;
                };
                let ((idx, batch, unrestricted), rows) = batch?;
                reusable &= unrestricted && batch.is_empty();
                check_current_interrupt_now()?;
                if !batch.is_empty() {
                    complete.push((idx, batch));
                }
                if let Some(w) = &mut window {
                    w.offer(idx, rows);
                }
            }
        }
        if let Some(mut window) = window {
            if !reused {
                window.prune_tail();
                window
                    .rows
                    .sort_unstable_by_key(|(idx, row)| (std::cmp::Reverse(*idx), row.slot));
            }
            self.finish_rerank(&window, prepared, width, &mut complete)
                .await?;
            if reusable && !reused {
                self.remember_window(q, probes, &window);
            }
        }
        // Keep serial newest-first order for first-wins merges and ties.
        complete.sort_unstable_by_key(|(idx, _)| std::cmp::Reverse(*idx));
        for (_, batch) in complete {
            hits.extend(batch);
        }
        Ok(hits)
    }

    /// All readers must be on the same remote primary path. Neither
    /// cache residency nor a different codec may silently change the
    /// budget of another branch in a mixed query.
    fn can_share_rerank(&self, space: Option<&str>) -> bool {
        self.engine.inner.cfg.shared_ivf_rerank
            && space.is_none()
            && !self.fusion
            && self.req.rerank_exact
            && self.req.filter.is_none()
            && self.req.time_decay.is_none()
            && self.delta.is_empty()
            && self.segments.len() > 1
            && self.segments.iter().all(|seg| {
                seg.del_bitmap.is_empty()
                    && seg.reader.vec_reader.is_none()
                    && !seg.reader.docs.has_lossless_vectors()
                    && seg
                        .reader
                        .lazy_rabitq
                        .as_ref()
                        .is_some_and(|lazy| lazy.bounded_rerank(self.metric))
            })
    }

    async fn finish_rerank(
        &self,
        window: &RerankWindow,
        prepared: &[f32],
        width: usize,
        complete: &mut Vec<(usize, Vec<VectorHit>)>,
    ) -> Result<()> {
        check_current_interrupt_now()?;
        let mut groups = window.rows.chunk_by(|a, b| a.0 == b.0);
        let mut active = FuturesUnordered::new();
        loop {
            while active.len() < width {
                let Some(group) = groups.next() else { break };
                let idx = group[0].0;
                let seg = &self.segments[idx].reader;
                let lazy = seg.lazy_rabitq.as_ref().ok_or_else(|| {
                    crate::error::KallimaError::CorruptArtifact(
                        "missing deferred IVF reader".into(),
                    )
                })?;
                active.push(async move {
                    let scored = lazy
                        .score_deferred(&seg.docs, group, prepared, self.timer)
                        .await;
                    (idx, scored)
                });
            }
            let Some((idx, scored)) = active.next().await else {
                break;
            };
            let (hits, dirty) = scored?;
            if dirty {
                self.engine.inner.cache.record_disk_usage(self.ns);
            }
            complete.push((idx, hits));
            check_current_interrupt_now()?;
        }
        Ok(())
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
        probes: &ProbePlan,
        deferred: Option<&mut Vec<RerankRow>>,
    ) -> Result<(usize, Vec<VectorHit>, bool)> {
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
        let unrestricted = reuse::unrestricted(&pred);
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
                probes.limit(idx),
                probes.multiplier(),
                probes.cap(idx),
                &seg.reader.docs,
                pred,
                self.req.filter.as_ref(),
                Some(self.catalog),
                self.schema,
                None,
                deferred,
                self.timer,
            )
            .await?;
        if wrote_cache {
            self.engine.inner.cache.record_disk_usage(self.ns);
        }
        Ok((idx, hits, unrestricted))
    }
}

#[cfg(test)]
mod tests {
    use super::{ProbePlan, RerankRow, RerankWindow};

    #[test]
    fn shared_rerank_ties_use_segment_age_then_slot_across_completion_orders() {
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let mut window = RerankWindow::new(1).unwrap();
            for idx in order {
                let prefix = (0..24)
                    .map(|slot| RerankRow {
                        // A better score beats recency, including on an older segment.
                        estimate: if idx == 0 && slot == 0 { 1.0 } else { 0.5 },
                        lower: 0.0,
                        upper: 1.0,
                        slot,
                        doc_idx: 99 - slot,
                    })
                    .collect();
                window.offer(idx, prefix);
                assert!(window.rows.len() <= 32);
            }
            let mut selected: Vec<_> = window.rows.iter().map(|(i, r)| (*i, r.slot)).collect();
            selected.sort_unstable();
            let expected: Vec<_> = std::iter::once((0, 0))
                .chain((0..7).map(|slot| (1, slot)))
                .chain((0..24).map(|slot| (2, slot)))
                .collect();
            assert_eq!(selected, expected);
        }
    }

    #[test]
    fn only_overlapping_tail_rows_inside_the_estimate_cap_survive() {
        let mut window = RerankWindow::new(10).unwrap();
        for i in [1, 0] {
            window.offer(
                i,
                (0..30)
                    .map(|slot| {
                        let rank = slot * 2 + i as u32;
                        let estimate = 100.0 - rank as f32;
                        RerankRow {
                            estimate,
                            lower: estimate - 1.0,
                            // Rank 43 touches the cutoff at 90. Rank 50 falls beyond
                            // the hard cap, even though its upper endpoint is higher.
                            upper: match rank {
                                43 => 90.0,
                                50 => 95.0,
                                _ => estimate + 1.0,
                            },
                            slot,
                            doc_idx: rank,
                        }
                    })
                    .collect(),
            );
        }
        assert_eq!(window.rows.len(), 50);
        window.prune_tail();
        let mut kept: Vec<_> = window.rows.iter().map(|(_, r)| r.doc_idx).collect();
        kept.sort_unstable();
        assert_eq!(kept, (0..40).chain([43]).collect::<Vec<_>>());
    }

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
