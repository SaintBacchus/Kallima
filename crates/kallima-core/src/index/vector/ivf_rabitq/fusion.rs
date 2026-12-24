//! Shared KRBQ probe windows for mmap and Range. A filtered ANN search can
//! extend its horizon, but the last batch must cover the same leaves on both
//! paths. A visibility mask alone does not opt in to adaptive probing.

use super::*;
use std::ops::Range;

/// Exact scoring is bounded by Stage 1, including the direct-row shortcut.
/// Use the remote cutoff on both paths so residency never picks an algorithm.
pub(crate) fn direct_limit(header: &KrbqHeader, stage1_k: usize) -> usize {
    crate::types::cost_guided_direct_row_cutoff(header.num_vecs, header.dim, header.nlist, true)
        .min(stage1_k)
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

    pub(crate) fn next(&mut self, matched: usize, scanned: usize) -> Option<Range<usize>> {
        if self.start >= self.total || self.width == 0 {
            return None;
        }
        if self.start != 0 {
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
    pub(crate) fn initial_groups(&self, filtered: bool, available: usize) -> usize {
        let base = self.default_l1_probe();
        (if filtered {
            base.saturating_mul(2)
        } else {
            base
        })
        .min(available)
    }

    // The full mmap also contains all L2 centroids. Rank only the groups the
    // Range path would read, including its one expansion for selective filters.
    pub(super) fn rank_fusion_leaves(
        &self,
        pq: &RabitqPreparedQuery,
        filtered: bool,
        nprobe: usize,
        summary: Option<&dyn Fn(&KrbqPartitionSummary) -> bool>,
    ) -> Vec<(usize, f32, f32)> {
        if !self.is_hierarchical() {
            return match summary {
                Some(pred) => self.rank_partitions_filtered(pq, pred).0,
                None => self.rank_partitions(pq),
            };
        }
        let (groups, _) = self.rank_l1_groups_filtered(pq, summary);
        let initial = self.initial_groups(filtered, groups.len());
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
        if filtered && ranked.len() < nprobe {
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
