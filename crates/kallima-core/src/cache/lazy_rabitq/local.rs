//! A warmed KDVC does not require an mmap of vec.idx. Keep the ordinary
//! IvfRabitqVectorReader::search_partitions contract on the network path.
use super::*;

impl LazyRabitqHandle {
    pub(in crate::cache) fn local_budget(
        mut self,
        manager: &super::super::NamespaceCacheManager,
        ns: &str,
        docs: &MmapDocStore,
    ) -> Result<Self> {
        self.disk = Some(LazyDiskTracker::new(&manager.residency, ns));
        if let Some(bytes) = docs.mapped_slots(self.space.as_deref()) {
            // Dense writers normally use identity slots. Verify the local
            // table before eliding it, including for permuted legacy columns.
            let identity = self.is_dense_vectors()
                && bytes.len() == DOCS_VEC_HEADER_SIZE + self.doc_count * 4
                && bytes[4..8] == 1u32.to_le_bytes()
                && bytes[8..12] == (self.vector_dim as u32).to_le_bytes()
                && bytes[16..20] == (self.vector_count as u32).to_le_bytes()
                && bytes[DOCS_VEC_HEADER_SIZE..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                    .all(|(i, b)| i32::from_le_bytes(*b) == i as i32);
            if !identity {
                // The mapped source is already charged to the document reader.
                let retained = (self.doc_count as u64 + self.vector_count as u64) * 4;
                let reservation = manager
                    .memory
                    .try_reserve(MemoryPoolKind::HotReaders, retained)?;
                let map = parse_vec_slots_mapping(
                    bytes,
                    self.doc_count,
                    self.vector_count,
                    self.vector_dim,
                )?;
                self.slots_map = OnceCell::new_with(Some((map, Some(reservation))));
            }
            // Include a custom nprobe ratio in shared planning and admission.
            self.nprobe = manager.fusion_nprobe(&self)?;
        }
        Ok(self)
    }

    pub(super) fn local_lossless(&self, docs: &MmapDocStore) -> bool {
        match self.space.as_deref() {
            Some(space) => docs.has_named_lossless_vectors(space),
            None => docs.has_lossless_vectors(),
        }
    }

    /// mmap scores a small explicit allow-set via its slot map, even with
    /// reranking disabled. Fetch the same leaves using just its 8-byte entries.
    pub(super) async fn direct_leaves(&self, rows: &[(String, usize)]) -> Result<HashSet<usize>> {
        let base = self
            .vec_entry
            .end()
            .checked_sub(8 * self.vector_count as u64)
            .filter(|start| *start >= self.vec_entry.offset)
            .ok_or_else(|| {
                KallimaError::CorruptArtifact("invalid KRBQ slot table extent".into())
            })?;
        let spans = rows
            .iter()
            .map(|(_, slot)| {
                let start = base + 8 * *slot as u64;
                start..start + 8
            })
            .collect::<Vec<_>>();
        let parts = self
            .storage
            .get_ranges_exact(&self.seg_key, &spans, current_io_priority())
            .await?;
        let mut ids = HashSet::new();
        for part in parts {
            let data = part
                .data
                .filter(|b| b.len() as u64 == part.span.end - part.span.start)
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact("missing KRBQ slot locations".into())
                })?;
            for &item in data.as_chunks::<8>().0 {
                let leaf = u32::from_le_bytes([item[0], item[1], item[2], item[3]]) as usize;
                if leaf >= self.nlist() {
                    return Err(KallimaError::CorruptArtifact(
                        "invalid KRBQ slot location".into(),
                    ));
                }
                ids.insert(leaf);
            }
        }
        Ok(ids)
    }
}

/// The mmap reader always receives a predicate, even for an unrestricted
/// overlay. Compute selectivity after the base prefix, preserve adaptive
/// expansion as a floor, then stop at the first leaf meeting the minimum.
pub(super) struct LocalWaves {
    pub base: usize,
    pub target: usize,
    pub total: usize,
    pub minimum: usize,
}

impl LocalWaves {
    pub fn next(&mut self, start: usize, matched: usize, scanned: usize) -> Option<Range<usize>> {
        if start >= self.total {
            return None;
        }
        if start == 0 {
            return Some(0..self.base.min(self.total));
        }
        if start == self.base {
            self.target = self.target.max(adaptive_filtered_target_probes(
                self.base, self.total, matched, scanned,
            ));
        }
        if start >= self.target && matched >= self.minimum {
            return None;
        }
        Some(start..self.target.max(start + 1).min(self.total))
    }
}
