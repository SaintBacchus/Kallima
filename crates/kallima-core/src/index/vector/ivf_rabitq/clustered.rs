//! Optional physical clustering for flat 2-bit IVF. Preserve logical IDs
//! and their tie breaks. A query can then merge adjacent leaf Range reads
//! using the ordinary byte-gap policy.
use super::{dot_f32, DistanceMetric, RabitqBits, Result, KRBQ_VERSION};

const MAX_LEAVES: usize = 256;

pub(super) fn supported(
    version: u16,
    bits: RabitqBits,
    metric: DistanceMetric,
    nlist: usize,
    padded_dim: usize,
) -> bool {
    version == KRBQ_VERSION
        && bits == RabitqBits::Bits2
        && metric == DistanceMetric::Cosine
        && (2..=MAX_LEAVES).contains(&nlist)
        && padded_dim <= 4096
}

/// Walk the already dequantized rotated centroids, starting at logical ID
/// zero. Scan unvisited IDs in ascending order so exact ties favor the first.
/// At most 32,640 dot products, no distance matrix and no sample queries.
pub(super) fn order(centroids: &[f32], pad: usize, budget: usize) -> Result<Option<Vec<usize>>> {
    let n = centroids.len() / pad;
    let mut order = Vec::new();
    if !(2..=MAX_LEAVES).contains(&n)
        || n * size_of::<usize>() > budget
        || order.try_reserve_exact(n).is_err()
    {
        return Ok(None);
    }
    let mut visited = [false; MAX_LEAVES];
    let mut current = 0;
    loop {
        crate::runtime::check_current_interrupt_now()?;
        order.push(current);
        visited[current] = true;
        if order.len() == n {
            return Ok(Some(order));
        }
        let source = &centroids[current * pad..(current + 1) * pad];
        let mut best = f32::NEG_INFINITY;
        for (id, target) in centroids.chunks_exact(pad).enumerate() {
            if visited[id] {
                continue;
            }
            let score = dot_f32(source, target);
            if !score.is_finite() {
                return Ok(None);
            }
            if score > best {
                current = id;
                best = score;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    #[tokio::test]
    async fn bounded_walk_breaks_ties_by_logical_id_and_checks_cancellation() -> Result<()> {
        let centers = [1., 0., -1., 0., 0., 1., 0., -1.];
        let budget = 4 * size_of::<usize>();
        assert_eq!(
            clustered::order(&centers, 2, budget)?,
            Some(vec![0, 2, 1, 3])
        );
        assert!(clustered::order(&centers, 2, budget - 1)?.is_none());
        assert!(clustered::order(&[1., f32::NAN], 1, budget)?.is_none());
        let clock = std::sync::Arc::new(crate::clock::ManualClock::new(0));
        let ctx = crate::runtime::ExecutionContext::builder(clock).build();
        ctx.cancel_token.cancel();
        let cancelled =
            crate::runtime::with_exec_context(ctx, async { clustered::order(&centers, 2, budget) })
                .await;
        assert!(matches!(cancelled, Err(KallimaError::Cancelled(_))));
        Ok(())
    }

    #[test]
    fn physical_order_keeps_logical_leaves_summaries_and_rankings() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let records: Vec<_> = (0..257)
            .map(|i| VectorRecord {
                doc_id: format!("row-{i}"),
                vector: (0..17)
                    .map(|j| ((i * 19 + j * 7 + i * j) % 103) as f32 - 51.)
                    .collect(),
            })
            .collect();
        let build = |enabled: bool| -> Result<_> {
            let path = tmp.path().join(if enabled { "clustered" } else { "plain" });
            let summary = |slot: usize| VectorFilterSummaryRecord {
                created_at_ms: slot as i64,
                tokens: vec![("group".into(), format!("i:{}", slot % 7))],
            };
            IvfRabitqVectorBackend::new_2bit()
                .with_clustered_partitions(enabled)
                .build_streaming_with_summaries(
                    records.len(),
                    17,
                    DistanceMetric::Cosine,
                    &path,
                    &BuildBudget::default(),
                    &|| Ok(Box::new(records.iter().cloned().map(Ok))),
                    Some(&summary),
                )?;
            IvfRabitqVectorReader::open(&path, 0.25)
        };
        let plain = build(false)?;
        let sorted = build(true)?;
        let a = &plain.coarse;
        let b = &sorted.coarse;
        assert!(a.has_filter_summaries());
        assert_eq!(a.header.flags & KRBQ_FLAG_CLUSTERED_PARTITIONS, 0);
        assert_eq!(
            b.header.flags,
            a.header.flags | KRBQ_FLAG_CLUSTERED_PARTITIONS
        );
        assert!(b.directory.windows(2).any(|w| w[0].offset > w[1].offset));
        // Reconstruct the expected byte stream by changing only the flag,
        // directory offsets and physical positions of unmodified payloads.
        let mut expected = plain.mmap.to_vec();
        expected[72..76].copy_from_slice(&b.header.flags.to_le_bytes());
        for (i, (src, dst)) in a.directory.iter().zip(&b.directory).enumerate() {
            let pos = a.header.dir_off as usize + 16 * i;
            expected[pos..pos + 8].copy_from_slice(&dst.offset.to_le_bytes());
            let len = src.byte_len as usize;
            expected[dst.offset as usize..][..len]
                .copy_from_slice(&plain.mmap[src.offset as usize..][..len]);
        }
        assert!(expected == sorted.mmap[..]);
        // Unflagged layouts retain strict ascending offsets, and the reader
        // rejects any truncation before the final logical leaf is parsed.
        expected[72..76].copy_from_slice(&a.header.flags.to_le_bytes());
        assert!(KrbqCoarseIndex::from_prefix_bytes(&expected).is_err());
        let end = b.header.partitions_off as usize;
        assert!(KrbqCoarseIndex::from_prefix_bytes(&sorted.mmap[..end - 1]).is_err());
        let allow = std::collections::HashSet::from([records[53].doc_id.clone()]);
        for q in [&records[17].vector[..], &records[53].vector, &[0.; 17]] {
            for filter in [None, Some(&allow as &dyn DocIdPredicate)] {
                let signature = |reader: &IvfRabitqVectorReader| -> Result<Vec<_>> {
                    Ok(reader
                        .search(q, 10, filter)?
                        .into_iter()
                        .map(|hit| (hit.doc_id, hit.score.to_bits()))
                        .collect())
                };
                assert_eq!(signature(&plain)?, signature(&sorted)?);
            }
        }
        Ok(())
    }

    #[test]
    fn clustered_directories_require_a_complete_disjoint_tiling() -> Result<()> {
        let header = KrbqHeader {
            version: KRBQ_VERSION,
            bits: RabitqBits::Bits2,
            metric: DistanceMetric::Cosine,
            dim: 16,
            padded_dim: 16,
            num_vecs: 2,
            nlist: 3,
            seed_lo: 1,
            seed_hi: 2,
            centroids_off: 80,
            dir_off: 188,
            partitions_off: 236,
            doc_ids_off: 396,
            flags: KRBQ_FLAG_F16_CENTROIDS
                | KRBQ_FLAG_HAS_DOC_IDS
                | KRBQ_FLAG_HAS_SLOT_MAP
                | KRBQ_FLAG_CLUSTERED_PARTITIONS,
        };
        let parse = |h: KrbqHeader| {
            let mut bytes = Vec::new();
            write_krbq_header(&mut bytes, &h)?;
            KrbqHeader::parse(&bytes)
        };
        parse(header)?;
        for invalid in [
            KrbqHeader {
                version: KRBQ_VERSION_2,
                flags: header.flags | KRBQ_FLAG_HIERARCHICAL_L1,
                ..header
            },
            KrbqHeader {
                version: KRBQ_VERSION_3,
                ..header
            },
            KrbqHeader {
                bits: RabitqBits::Bits4,
                ..header
            },
            KrbqHeader {
                metric: DistanceMetric::Dot,
                ..header
            },
            KrbqHeader {
                flags: header.flags | (1 << 6),
                ..header
            },
            KrbqHeader {
                nlist: 257,
                ..header
            },
            KrbqHeader {
                padded_dim: 8192,
                ..header
            },
        ] {
            assert!(parse(invalid).is_err());
        }
        let row = |offset| KrbqPartitionDirEntry {
            offset,
            byte_len: 80,
            count: 1,
        };
        let empty = |offset| KrbqPartitionDirEntry {
            offset,
            byte_len: 0,
            count: 0,
        };
        for edge in [236, 316, 396] {
            header.validate_leaves(&[row(316), empty(edge), row(236)], 0, 2)?;
        }
        for bad in [
            [row(316), empty(315), row(236)],
            [row(315), empty(236), row(236)],
            [row(317), empty(236), row(236)],
            [row(236), empty(396), row(236)],
        ] {
            assert!(header.validate_leaves(&bad, 0, 2).is_err());
        }
        Ok(())
    }
}
