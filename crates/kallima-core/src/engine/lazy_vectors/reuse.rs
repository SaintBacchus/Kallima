//! A single shared rerank window, never a result cache. The caller already
//! refreshed the view and checked can_share_rerank (primary cosine, no filter,
//! delta, deletions or fusion). Exact scoring and hydration still run on hits.
use std::mem::{size_of, size_of_val};
use std::sync::{Arc, Weak};

use super::{
    LazyVectorQuery, MemoryPoolKind, MemoryReservation, ProbePlan, RerankRow, RerankWindow,
};
use crate::cache::{lazy_rabitq::LazyPredicate, OpenedSegment};
use crate::engine::kcol_filter_bits;
use crate::error::Result;
use crate::runtime::{check_current_interrupt_now, current_bypass_cache};

pub(super) fn unrestricted(predicate: &LazyPredicate<'_>) -> bool {
    matches!(
        predicate,
        LazyPredicate::All | LazyPredicate::Overlay { .. }
    )
}

struct SegmentStamp {
    reader: Weak<OpenedSegment>,
    del_gen: u64,
    extra: usize,
}

pub(in crate::engine) struct CachedWindow {
    query: Box<[f32]>,
    top_k: usize,
    candidate_k: usize,
    segments: Box<[SegmentStamp]>,
    rows: Box<[(usize, RerankRow)]>,
    _reservation: MemoryReservation,
}

impl LazyVectorQuery<'_> {
    pub(super) fn may_reuse_window(&self, q: &[f32]) -> bool {
        self.engine.inner.cfg.reuse_ivf_window
            && self.segments.len() <= 64
            && self.req.top_k <= 128
            && q.len() <= 4096
            && !current_bypass_cache()
    }

    pub(super) fn restore_window(
        &self,
        q: &[f32],
        probes: &ProbePlan,
        window: &mut RerankWindow,
    ) -> Result<bool> {
        {
            let Ok(slot) = self.engine.inner.ivf_window.try_lock() else {
                return Ok(false);
            };
            let Some(saved) = slot.as_ref() else {
                return Ok(false);
            };
            // Older segments mask IDs from every newer segment. Require
            // the entire ordered view. Weak pointers prevent address reuse
            // without keeping readers, mappings or file descriptors alive.
            if saved.top_k != self.req.top_k
                || saved.candidate_k != self.candidate_k
                || saved.segments.len() != self.segments.len()
                || !saved
                    .query
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(q.iter().map(|x| x.to_bits()))
                || saved
                    .segments
                    .iter()
                    .zip(self.segments)
                    .enumerate()
                    .any(|(i, (old, seg))| {
                        old.del_gen != seg.del_gen
                            || old.extra != probes.limit(i)
                            || old.reader.as_ptr() != Arc::as_ptr(&seg.reader)
                    })
            {
                return Ok(false);
            }
            window.rows.extend_from_slice(&saved.rows);
        }
        // Clocks and event-time scopes can change without a new reader.
        // Never reuse even an empty contribution from a restricted segment.
        // Check the same TTL/validity gate as lazy_vector_predicate before
        // masking older IDs. Only the normal fallback needs a masked bitmap.
        for seg in self.segments {
            check_current_interrupt_now()?;
            let Some(kcol) = seg.reader.docs.kcol() else {
                window.rows.clear();
                return Ok(false);
            };
            let start = std::time::Instant::now();
            let rows = kcol_filter_bits(
                kcol,
                None,
                self.now_ms,
                self.req.validity,
                Some(self.catalog),
            )?;
            if let Some(profile) = &self.timer.profile {
                profile.add_filter_us(start.elapsed().as_micros() as u64);
            }
            if rows.count_ones() != kcol.len() {
                window.rows.clear();
                return Ok(false);
            }
        }
        if let Some(profile) = &self.timer.profile {
            profile.record_ivf_window_hit();
        }
        Ok(true)
    }

    pub(super) fn remember_window(&self, q: &[f32], probes: &ProbePlan, window: &RerankWindow) {
        if window.rows.is_empty() {
            return;
        }
        let inner = &self.engine.inner;
        // A weak reference can keep the inline Arc allocation alive after
        // the last strong reference goes away. Charge that space as well.
        let stamp = size_of::<SegmentStamp>() + size_of::<OpenedSegment>() + 2 * size_of::<usize>();
        let bytes =
            size_of_val(q) + size_of_val(window.rows.as_slice()) + self.segments.len() * stamp;
        // Admission is optional. Leave room for foreground reservations and
        // never invoke the memory manager while holding the cache lock.
        if bytes as u64 > inner.memory.available_bytes() / 2 {
            return;
        }
        let Ok(reservation) = inner
            .memory
            .try_reserve(MemoryPoolKind::HotReaders, bytes as u64)
        else {
            return;
        };
        let entry = CachedWindow {
            query: q.into(),
            top_k: self.req.top_k,
            candidate_k: self.candidate_k,
            segments: self
                .segments
                .iter()
                .enumerate()
                .map(|(i, s)| SegmentStamp {
                    reader: Arc::downgrade(&s.reader),
                    del_gen: s.del_gen,
                    extra: probes.limit(i),
                })
                .collect(),
            rows: window.rows.as_slice().into(),
            _reservation: reservation,
        };
        if let Ok(mut slot) = inner.ivf_window.try_lock() {
            let previous = slot.replace(entry);
            drop(slot);
            drop(previous);
        }
    }
}
