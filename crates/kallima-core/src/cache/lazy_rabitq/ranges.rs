//! Optional gap budget for one cold batch of full IVF leaves. Never wait
//! for another segment, wave, or query to make a larger batch.
use super::*;
use crate::runtime::{current_guardrails, reserve_current_query_memory, QueryMemoryGuard};
use crate::storage::coalesce_ranges;

/// Keep the logical prefix intact as a set and issue it in file order.
/// The scan retains the best M by (estimate, slot) after each truncation.
/// Removing a row already outranked by M rows cannot affect the final M,
/// so physical order is safe here even on equal estimates. Each leaf keeps
/// its own residual terms and slot IDs. The reranker still sees the same
/// ordered rows, and a sparse vector column still uses its original map.
pub(super) fn order_fixed_prefix(
    storage: &StorageClient,
    ranked: &mut [RankedLeafPartition],
    selected: usize,
    width: usize,
) {
    let cfg = storage.io_config();
    if width == 0
        || width > 48
        || selected <= width
        || selected > 4 * width
        || cfg.range_coalesce_gap_bytes
            != crate::config::IoConfig::default().range_coalesce_gap_bytes
    {
        return;
    }
    let Some(prefix) = ranked.get_mut(..selected) else {
        return;
    };
    // No extra wave is retained. Reordering may change the heaviest
    // batch, so keep the old grouping under tight read or memory caps.
    // Count even cached leaves, all ordinary gaps and the optional bridge
    // allowance of every wave. Per-request admission remains authoritative.
    let bound = prefix
        .iter()
        .map(|leaf| u64::from(leaf.dir.byte_len))
        .sum::<u64>()
        + (selected - 1) as u64 * cfg.range_coalesce_gap_bytes
        + selected.div_ceil(width) as u64 * (256 << 10);
    if storage.io_scheduler().available_range_memory() < bound {
        return;
    }
    if let Some(g) = current_guardrails() {
        let limits = g.limits();
        let usage = g.usage();
        if (limits.max_memory_per_query != 0
            && limits
                .max_memory_per_query
                .saturating_sub(usage.memory_bytes)
                < bound)
            || (limits.max_bytes_to_read != 0
                && limits.max_bytes_to_read.saturating_sub(usage.bytes_read) < bound * 2)
        {
            return;
        }
    }
    prefix.sort_unstable_by_key(|leaf| leaf.dir.offset);
}

pub(super) struct Plan {
    pub spans: Vec<Range<u64>>,
    pub extra: u64,
    _query: QueryMemoryGuard,
}

pub(super) fn plan(storage: &StorageClient, ranges: &[Range<u64>]) -> Option<Plan> {
    let cfg = storage.io_config();
    // Respect explicit nonstandard gap limits, including zero. Bound the
    // temporary planning arrays even for very large or adversarial waves.
    if !(2..=256).contains(&ranges.len())
        || cfg.range_coalesce_gap_bytes
            != crate::config::IoConfig::default().range_coalesce_gap_bytes
    {
        return None;
    }
    let mut spans = coalesce_ranges(ranges, cfg.range_coalesce_gap_bytes);
    let bytes: u64 = spans.iter().map(|r| r.end - r.start).sum();
    // A hard read cap can also have other segments competing for it. Leave
    // the ordinary schedule intact when less than two waves fit.
    if let Some(g) = current_guardrails() {
        let max = g.limits().max_bytes_to_read;
        if max != 0 && max.saturating_sub(g.usage().bytes_read) < bytes.saturating_mul(2) {
            return None;
        }
    }
    let limit = match cfg.max_inflight_bytes {
        0 => 1 << 20,
        n => n.min(1 << 20),
    };
    let extra = bridge(&mut spans, (bytes / 25).min(256 << 10), limit);
    // The returned Bytes retain the complete span, including gaps.
    // Under pressure skip the optional join before issuing the first GET.
    if extra == 0 || bytes.saturating_add(extra) > storage.io_scheduler().available_range_memory() {
        return None;
    }
    if let Some(g) = current_guardrails() {
        let max = g.limits().max_memory_per_query;
        if max != 0 && max.saturating_sub(g.usage().memory_bytes) < extra {
            return None;
        }
    }
    // Keep the separate per-query overfetch limit through cache admission.
    let query = reserve_current_query_memory(extra).ok()?;
    Some(Plan {
        spans,
        extra,
        _query: query,
    })
}

// Each gap saves exactly one request. Remove the cheapest eligible boundary
// first, checking the size of the whole joined span, including earlier joins.
fn bridge(spans: &mut Vec<Range<u64>>, budget: u64, limit: u64) -> u64 {
    let mut spent = 0;
    while spent < budget {
        let next = spans
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[1].end - pair[0].start <= limit)
            .map(|(i, pair)| (pair[1].start - pair[0].end, i))
            .min();
        let Some((gap, i)) = next.filter(|(gap, _)| *gap <= budget - spent) else {
            break;
        };
        let right = spans.remove(i + 1);
        spans[i].end = right.end;
        spent += gap;
    }
    spent
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SystemClock;
    use crate::config::{IoConfig, QueryGuardrailsConfig};
    use crate::runtime::{with_exec_context, ExecutionContext, QueryGuardrailTracker};

    #[test]
    fn cheapest_boundaries_obey_combined_size_and_byte_limits() {
        let mut spans = vec![0..20, 28..50, 56..100, 105..120, 126..160];
        assert_eq!(bridge(&mut spans, 20, 80), 13);
        assert_eq!(spans, [0..50, 56..120, 126..160]);
        let mut spans = vec![0..15, 20..30, 35..55];
        assert_eq!(bridge(&mut spans, 5, 100), 5);
        assert_eq!(spans, [0..30, 35..55]);
    }

    #[tokio::test]
    async fn additional_gaps_are_optional_and_reservations_follow_the_batch() -> Result<()> {
        let store = crate::StorageConfig::Memory;
        let ranges = [140_000..270_000, 0..130_000];
        let storage = StorageClient::from_config(&store)?;
        for (memory, bytes, joined) in [(9999, 0, false), (0, 260_000, false), (10000, 0, true)] {
            let tracker = QueryGuardrailTracker::new(
                QueryGuardrailsConfig {
                    max_bytes_to_read: bytes,
                    max_memory_per_query: memory,
                    ..Default::default()
                },
                None,
            );
            let ctx = ExecutionContext::builder(Arc::new(SystemClock))
                .guardrails(Some(tracker.clone()))
                .build();
            with_exec_context(ctx, async {
                let batch = plan(&storage, &ranges);
                assert_eq!(batch.is_some(), joined);
                if let Some(batch) = batch {
                    assert_eq!(batch.spans.len(), 1);
                    assert_eq!(batch.spans[0], 0..270_000);
                    assert_eq!(tracker.usage().memory_bytes, 10_000);
                }
                assert_eq!(tracker.usage().memory_bytes, 0);
            })
            .await;
        }
        for cfg in [
            IoConfig {
                max_inflight_bytes: 269_999,
                ..Default::default()
            },
            IoConfig {
                range_coalesce_gap_bytes: 0,
                ..Default::default()
            },
        ] {
            assert!(plan(&StorageClient::from_config_with_io(&store, cfg)?, &ranges).is_none());
        }
        assert!(plan(&storage, &[0..100_000, 110_000..210_000]).is_none());
        Ok(())
    }
}
