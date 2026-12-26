//! Shared KRBQ probe windows for mmap and Range. A filtered ANN search can
//! extend its horizon, but the last batch must cover the same leaves on both
//! paths. A visibility mask alone does not opt in to adaptive probing.

use super::*;
use std::mem::size_of;
use std::ops::Range;

/// Exact scoring is bounded by Stage 1, including the direct-row shortcut.
/// Use the remote cutoff on both paths so residency never picks an algorithm.
pub(crate) fn direct_limit(header: &KrbqHeader, stage1_k: usize) -> usize {
    crate::types::cost_guided_direct_row_cutoff(header.num_vecs, header.dim, header.nlist, true)
        .min(stage1_k)
}

/// Decide leaf, L1 and exact-row limits together, before any L2 reads.
/// Both mmap and remote readers consume the same ranked prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeBudget {
    pub nprobe: usize,
    pub exact_rows: Option<usize>,
    group_multiplier: usize,
}

impl ProbeBudget {
    pub(crate) fn base(nprobe: usize) -> Self {
        Self {
            nprobe,
            exact_rows: None,
            group_multiplier: 1,
        }
    }

    /// The cap is only for the final wave. Never spend more than the
    /// original per-reader budget or take leaves out of the first three.
    pub(crate) fn cap_fourth_wave(mut self, base: usize, cap: Option<usize>) -> Self {
        if let Some(cap) = cap {
            if self.exact_rows.is_some() && self.group_multiplier == 4 {
                self.nprobe = self.nprobe.min(cap.max(base.saturating_mul(3)));
            }
        }
        self
    }

    pub(crate) fn low_dim(
        header: &KrbqHeader,
        nprobe: usize,
        multiplier: usize,
        candidate_k: usize,
    ) -> Self {
        if !(2..=8).contains(&multiplier)
            || !(1..=48).contains(&nprobe)
            || !(1..=128).contains(&candidate_k)
            || !matches!(header.version, KRBQ_VERSION | KRBQ_VERSION_2)
            || header.bits != RabitqBits::Bits2
            || header.metric != DistanceMetric::Cosine
            || !(1..=256).contains(&header.dim)
            || header.nlist <= 160
        {
            return Self::base(nprobe);
        }
        // Large hierarchical segments have a single local rerank window.
        // Keep flat readers at their ordinary remote cap to avoid scaling
        // random raw row reads by both segment count and probe multiplier.
        let group_multiplier = multiplier.min(4);
        let exact_rows = if header.is_hierarchical() {
            candidate_k.max(64 * group_multiplier)
        } else {
            candidate_k
        };
        Self {
            nprobe: (nprobe * multiplier).min(384).min(header.nlist / 2),
            exact_rows: Some(exact_rows),
            group_multiplier,
        }
    }
}

pub(crate) struct ProbeWaves {
    base: usize,
    total: usize,
    filtered_min: Option<usize>,
    target: usize,
    start: usize,
    width: usize,
}

impl ProbeWaves {
    pub(crate) fn new(nprobe: usize, total: usize, filtered_min: Option<usize>) -> Self {
        let base = nprobe.min(total);
        Self {
            base,
            total,
            filtered_min,
            target: base,
            start: 0,
            width: base,
        }
    }

    /// Read an expanded unfiltered prefix in batches no wider than one
    /// ordinary wave. No later shortfall may extend this fixed prefix.
    pub(crate) fn expanded(nprobe: usize, total: usize, width: usize) -> Self {
        let mut waves = Self::new(nprobe, total, None);
        waves.total = waves.base;
        waves.width = waves.width.min(width);
        waves
    }

    pub(crate) fn next(&mut self, matched: usize, scanned: usize) -> Option<Range<usize>> {
        if self.start >= self.total || self.width == 0 {
            return None;
        }
        if self.start >= self.base {
            let min = self.filtered_min?;
            if self.start == self.base {
                self.target =
                    adaptive_filtered_target_probes(self.base, self.total, matched, scanned);
            }
            if self.start < self.target {
                self.width = self.target - self.start;
            } else if matched >= min {
                return None;
            } else {
                self.width = self.width.saturating_mul(2);
            }
        }
        let start = self.start;
        self.start = start.saturating_add(self.width).min(self.total);
        Some(start..self.start)
    }
}

impl KrbqCoarseIndex {
    /// Planning and execution must rank the same nonempty leaves. Keep
    /// only fourth-wave scores between segments, never rotated queries.
    pub(crate) fn global_probe_tail(
        &self,
        query: &[f32],
        nprobe: usize,
        candidate_k: usize,
    ) -> Result<Option<(usize, Vec<f32>)>> {
        let budget = ProbeBudget::low_dim(&self.header, nprobe, 4, candidate_k);
        if self.header.version != KRBQ_VERSION
            || self.is_hierarchical()
            || budget.exact_rows.is_none()
        {
            return Ok(None);
        }
        let pq = self.prepare_query(query)?;
        let ranked = self.rank_partitions(&pq);
        let protected = 3 * nprobe;
        let end = budget.nprobe.min(ranked.len());
        if end <= protected || ranked.iter().any(|r| !r.1.is_finite()) {
            return Ok(None);
        }
        let scores = ranked[protected..end].iter().map(|r| r.1).collect();
        Ok(Some((protected, scores)))
    }

    /// Use the same cold upper estimates on both readers, before fetching
    /// any L2 group. IO scheduling separately charges ordinary leaf waves.
    pub(crate) fn probe_multiplier_memory(
        &self,
        nprobe: usize,
        multiplier: usize,
        candidate_k: usize,
        gap: u64,
    ) -> u64 {
        let h = &self.header;
        let Some(rows) = ProbeBudget::low_dim(h, nprobe, multiplier, candidate_k).exact_rows else {
            return 0;
        };
        // A v2 group's total bounds its largest leaf even when no L2 block
        // is resident. Allow the complete L2 region as raw and decoded bytes.
        let (largest, l2) = if h.is_hierarchical() {
            (
                self.l1_groups.iter().map(|g| g.total_vecs).max(),
                h.partitions_off.saturating_sub(h.dir_off).saturating_mul(2),
            )
        } else {
            (self.directory.iter().map(|d| d.count).max(), 0)
        };
        let rows = rows as u64;
        let ranked = (h.nlist as u64).saturating_mul(2 * size_of::<RankedLeafPartition>() as u64);
        let candidates = (largest.unwrap_or_default() as u64 + rows * 2)
            .saturating_mul(2 * size_of::<RabitqCandidate>() as u64);
        // Raw response and cached copy, 2 KiB for IDs and bookkeeping per
        // row, plus the worst permitted gap between adjacent raw ranges.
        let exact = rows * (8 * h.dim as u64 + 2048);
        l2.saturating_add(ranked)
            .saturating_add(candidates)
            .saturating_add(exact)
            .saturating_add((rows - 1).saturating_mul(gap))
            .saturating_add(64 << 10)
    }

    pub(crate) fn initial_groups(
        &self,
        filtered: bool,
        available: usize,
        budget: ProbeBudget,
    ) -> usize {
        let base = self.default_l1_probe();
        (if filtered {
            base.saturating_mul(2)
        } else {
            (base * budget.group_multiplier).min(64)
        })
        .min(available)
    }

    // The full mmap also contains all L2 centroids. Rank only the groups the
    // Range path would read, including its one expansion for selective filters.
    pub(super) fn rank_fusion_leaves(
        &self,
        pq: &RabitqPreparedQuery,
        filtered: bool,
        budget: ProbeBudget,
        summary: Option<&dyn Fn(&KrbqPartitionSummary) -> bool>,
    ) -> Vec<(usize, f32, f32)> {
        if !self.is_hierarchical() {
            return match summary {
                Some(pred) => self.rank_partitions_filtered(pq, pred).0,
                None => self.rank_partitions(pq),
            };
        }
        let (groups, _) = self.rank_l1_groups_filtered(pq, summary);
        let initial = self.initial_groups(filtered, groups.len(), budget);
        let mut ranked = Vec::new();
        let append = |groups: &[(usize, f32)], ranked: &mut Vec<_>| {
            for &(gid, _) in groups {
                let group = self.l1_groups[gid];
                let first = group.leaf_start as usize;
                for pid in first..first + group.leaf_count as usize {
                    if self.directory[pid].count == 0
                        || (self.has_filter_summaries()
                            && summary.is_some_and(|pred| !pred(&self.summaries[pid])))
                    {
                        continue;
                    }
                    let (base, norm) = self.partition_query_terms(pid, pq);
                    ranked.push((pid, base, norm));
                }
            }
        };
        append(&groups[..initial], &mut ranked);
        if filtered && ranked.len() < budget.nprobe {
            append(&groups[initial..], &mut ranked);
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expanded_prefix_never_exceeds_normal_wave_width_or_total_budget() {
        for (budget, available, width) in
            [(96, 140, 48), (384, 71, 48), (17, 0, 16), (250, 500, 36)]
        {
            let mut waves = ProbeWaves::expanded(budget, available, width);
            let mut read = 0;
            while let Some(batch) = waves.next(0, 0) {
                assert_eq!(batch.start, read);
                assert!(!batch.is_empty() && batch.len() <= width);
                read = batch.end;
            }
            assert_eq!(read, budget.min(available));
        }
    }

    #[test]
    fn probe_windows_respect_the_first_wave_and_selectivity() {
        let mut plain = ProbeWaves::new(13, 32, None);
        assert_eq!(plain.next(0, 0), Some(0..13));
        assert_eq!(plain.next(1, 455), None);

        let mut filtered = ProbeWaves::new(4, 48, Some(128));
        assert_eq!(filtered.next(0, 0), Some(0..4));
        assert_eq!(filtered.next(7, 100), Some(4..12));
        assert_eq!(filtered.next(127, 300), Some(12..28));
        assert_eq!(filtered.next(128, 700), None);
        assert_eq!(ProbeWaves::new(4, 0, Some(64)).next(0, 0), None);
    }
}
