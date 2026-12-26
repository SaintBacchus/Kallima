//! Opt-in global fourth-wave planning. The merge is exact for the chosen
//! centroid order. A centroid is not a bound on the best document in a leaf.

use super::{check_current_interrupt_now, Instant, LazyVectorQuery, ProbePlan, Result};
use crate::engine::kcol_filter_bits;

impl ProbePlan {
    pub(in crate::engine) fn cap(&self, idx: usize) -> Option<usize> {
        match self {
            Self::LowDim { caps, .. } => caps.get(idx).copied(),
            _ => None,
        }
    }
}

impl LazyVectorQuery<'_> {
    /// Run after admitting the complete 4x scratch budget, before any
    /// partition IO. Neither cache residency nor job completion order may
    /// affect which segment receives a probe.
    pub(in crate::engine) fn plan_global_probes(&self, plan: &mut ProbePlan) -> Result<()> {
        let ProbePlan::LowDim {
            multiplier: 4,
            caps,
            ..
        } = plan
        else {
            return Ok(());
        };
        if !self.engine.inner.cfg.global_ivf_probes || !(2..=8).contains(&self.segments.len()) {
            return Ok(());
        }
        let Some(query) = self.req.vector.as_deref() else {
            return Ok(());
        };
        if !query.iter().all(|v| v.is_finite()) || query.iter().all(|&v| v == 0.0) {
            return Ok(());
        }

        // LowDim excludes filters, delta, deletion bitmaps, time decay and
        // fusion. Also exclude hidden/expired rows, duplicate IDs and old
        // unordered segments. Never pool just a subset of this read view.
        let start = Instant::now();
        let mut intervals = Vec::with_capacity(self.segments.len());
        for segment in self.segments {
            check_current_interrupt_now()?;
            let Some(kcol) = segment.reader.docs.kcol() else {
                return Ok(());
            };
            let Some((first, last)) = kcol.ordered_id_bounds() else {
                return Ok(());
            };
            if intervals.iter().any(|&(lo, hi)| first <= hi && lo <= last) {
                return Ok(());
            }
            intervals.push((first, last));
            let bits = kcol_filter_bits(
                kcol,
                None,
                self.now_ms,
                self.req.validity,
                Some(self.catalog),
            )?;
            if bits.count_ones() != kcol.len() {
                return Ok(());
            }
        }
        if let Some(profile) = &self.timer.profile {
            profile.add_filter_us(start.elapsed().as_micros() as u64);
        }

        let start = Instant::now();
        let mut tails = Vec::with_capacity(self.segments.len());
        for segment in self.segments {
            check_current_interrupt_now()?;
            let reader = &segment.reader;
            let local = reader.docs.has_lossless_vectors();
            let tail = if let Some(index) = &reader.vec_reader {
                if !local {
                    return Ok(());
                }
                index.global_probe_tail(query, self.candidate_k)?
            } else if let Some(index) = &reader.lazy_rabitq {
                if !local && !index.can_range_rerank() {
                    return Ok(());
                }
                index.global_probe_tail(query, self.candidate_k)?
            } else {
                None
            };
            let Some(tail) = tail else {
                return Ok(());
            };
            tails.push(tail);
        }
        if let Some(limits) = merge(&tails) {
            *caps = limits;
        }
        if let Some(profile) = &self.timer.profile {
            profile.add_vec_coarse_us(start.elapsed().as_micros() as u64);
        }
        Ok(())
    }
}

/// Each head bounds the remainder of its segment in the centroid order.
/// Once half of the tail has been selected, no remaining head can beat
/// the last selected leaf. Stop before issuing any IO for the suffix.
/// Use the existing f32 scores directly, including signed zero. For equal
/// scores the newer segment wins, then the reader's ascending leaf ID.
fn merge(tails: &[(usize, Vec<f32>)]) -> Option<Vec<usize>> {
    if !(2..=8).contains(&tails.len()) {
        return None;
    }
    let mut total = 0;
    for (protected, scores) in tails {
        if !(3..=144).contains(protected)
            || protected % 3 != 0
            || scores.is_empty()
            || scores.len() > protected / 3
            || scores.iter().any(|x| !x.is_finite())
            || scores
                .windows(2)
                .any(|pair| pair[0].total_cmp(&pair[1]).is_lt())
        {
            return None;
        }
        total += scores.len();
    }
    let mut taken = [0; 8];
    for _ in 0..total.div_ceil(2) {
        let (best, _) = tails
            .iter()
            .enumerate()
            .filter_map(|(i, (_, scores))| Some((i, scores.get(taken[i])?)))
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| a.cmp(b)))?;
        taken[best] += 1;
    }
    Some(
        tails
            .iter()
            .zip(taken)
            .map(|((base, _), extra)| base + extra)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::merge;

    #[test]
    fn global_limits_equal_exhaustive_total_order_for_every_selected_leaf() {
        let a = 0.5_f32;
        let palette = [
            -1.0,
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::from_bits(a.to_bits() - 1),
            a,
            a,
            f32::from_bits(a.to_bits() + 1),
            1.0,
        ];
        for count in 2_usize..=8 {
            for seed in 0..64 {
                let mut tails = Vec::new();
                let mut exhaustive = Vec::new();
                for i in 0..count {
                    let base = 1 + (11 * i + seed) % 48;
                    let n = if seed % 2 == 0 {
                        base
                    } else {
                        base.div_ceil(2)
                    };
                    let mut scores = (0..n)
                        .map(|j| palette[(seed * j + i) % palette.len()])
                        .collect::<Vec<_>>();
                    scores.sort_by(|a, b| b.total_cmp(a));
                    exhaustive.extend(scores.iter().enumerate().map(|(j, &s)| (s, i, j)));
                    tails.push((3 * base, scores));
                }
                exhaustive
                    .sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
                let caps = merge(&tails).unwrap();
                for (pos, (_, i, j)) in exhaustive.iter().enumerate() {
                    assert_eq!(
                        tails[*i].0 + j < caps[*i],
                        pos < exhaustive.len().div_ceil(2)
                    );
                }
            }
        }
    }

    #[test]
    fn global_probes_break_ties_by_segment_age_and_reject_invalid_tails() {
        let valid = (6, vec![0.5, 0.5]);
        assert_eq!(merge(&[valid.clone(), valid.clone()]), Some(vec![6, 8]));
        assert_eq!(merge(&[valid.clone(), (3, vec![0.5])]), Some(vec![7, 4]));
        assert_eq!(merge(&[(3, vec![0.0]), (3, vec![-0.0])]), Some(vec![4, 3]));
        for bad in [
            vec![],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![-0.0, 0.0],
            vec![0.1, 0.2],
            vec![1.0; 3],
        ] {
            assert!(merge(&[valid.clone(), (6, bad)]).is_none());
        }
        assert!(merge(&[valid]).is_none());
    }
}
