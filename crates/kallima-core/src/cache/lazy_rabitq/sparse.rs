//! A dense slot map predicts the last visible 16-row code block per leaf.
//! The prediction controls I/O only. Leaf slots and the live predicate still
//! decide which rows to score and when to stop probing.
use super::*;
use crate::index::vector::ivf_rabitq::{KRBQ_FLAG_HAS_SLOT_MAP, KRBQ_VERSION};
use crate::runtime::{reserve_current_query_memory, QueryMemoryGuard};
use std::io::Read;

pub(super) struct Batch {
    pub(super) blocks: Vec<Arc<[u8]>>,
    _extra: QueryMemoryGuard,
}

// Cached hints can disappear under the disk LRU. Open once and bound any read
// by the known layout, including when another writer replaces a file.
pub(super) fn cached_prefix(path: &Path, min: usize, max: usize) -> Option<Arc<[u8]>> {
    let file = fs::File::open(path).ok()?;
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if !(min..=max).contains(&len) {
        return None;
    }
    let mut bytes = vec![0; len];
    (&file).read_exact(&mut bytes).ok()?;
    Some(Arc::from(bytes))
}

const MAX_MAP: usize = 2 << 20;
const MAX_BATCH: u64 = 80 << 20;

impl LazyRabitqHandle {
    pub(super) async fn sparse_batch(
        &self,
        ranked: &[RankedLeafPartition],
        rows: &RowBitset,
        min_hits: usize,
        wrote_cache: &mut bool,
    ) -> Result<Option<Batch>> {
        let h = &self.coarse.header;
        let Some(block) = h.bits.block_bytes(h.padded_dim) else {
            return Ok(None);
        };
        if current_bypass_cache()
            || self.space.is_some()
            || h.version != KRBQ_VERSION
            || h.flags & KRBQ_FLAG_HAS_SLOT_MAP == 0
            || h.num_vecs != rows.len()
            || h.num_vecs > MAX_MAP / 8
            || h.nlist > 4096
            || h.dim < 768
            || rows.count_ones() > rows.len() / 64
        {
            return Ok(None);
        }
        let map_bytes = h.num_vecs * 8;
        let first = ranked.len().min(self.nprobe);
        let possible = &ranked[..ranked.len().min(first * 5)];
        let total: u64 = possible.iter().map(|p| u64::from(p.dir.byte_len)).sum();
        if total < map_bytes as u64 * 16 || total > MAX_BATCH {
            return Ok(None);
        }

        // The original query already pays for one wave. Reserve the extra
        // first wave (including its transport copy), map and possible gaps.
        let gap = self.storage.io_config().range_coalesce_gap_bytes;
        let first_bytes: u64 = possible[..first]
            .iter()
            .map(|p| u64::from(p.dir.byte_len))
            .sum();
        let overhead = gap.saturating_mul(possible.len() as u64);
        if overhead > MAX_BATCH - total {
            return Ok(None);
        }
        let Ok(extra) = reserve_current_query_memory(
            2 * (first_bytes + map_bytes as u64) + overhead + (h.nlist as u64 * 32),
        ) else {
            return Ok(None);
        };
        check_current_interrupt_now()?;
        // A warm full first wave needs no additional metadata request.
        let dir = self.seg_dir.join(PARTITIONS_CACHE_DIR);
        let path = dir.join("slot_locations.bin");
        let key = BlockCacheKey::new(self.seg_key.as_ref(), "slot_locations");
        let cached = self
            .block_cache
            .as_ref()
            .and_then(|bc| bc.get(&key, false))
            .filter(|b| b.len() == map_bytes);
        let map = if let Some(bytes) = cached {
            bytes
        } else if let Some(bytes) = cached_prefix(&path, map_bytes, map_bytes) {
            if let Some(bc) = &self.block_cache {
                bc.insert(key, bytes.clone(), false);
            }
            bytes
        } else {
            if possible[..first]
                .iter()
                .all(|p| partition_cache_path(&dir, p.leaf_id).exists())
            {
                return Ok(None);
            }
            let end = self.vec_entry.offset + self.vec_entry.raw_len;
            let bytes = self
                .storage
                .get_range(&self.seg_key, end - map_bytes as u64..end)
                .await?
                .ok_or_else(|| KallimaError::CorruptArtifact("missing KRBQ slot map".into()))?;
            if bytes.len() != map_bytes {
                return Err(KallimaError::CorruptArtifact(
                    "truncated KRBQ slot map".into(),
                ));
            }
            write_atomic_file(&self.storage, &path, &bytes)?;
            *wrote_cache = true;
            let shared: Arc<[u8]> = Arc::from(bytes.as_ref());
            if let Some(bc) = &self.block_cache {
                bc.insert(key, shared.clone(), false);
            }
            shared
        };
        let Some(lengths) = plan(h, possible, rows, &map, first, min_hits, gap) else {
            return Ok(None);
        };
        check_current_interrupt_now()?;
        let batch = &possible[..lengths.len()];
        let blocks = self
            .fetch_partition_prefixes(batch, Some(&lengths), wrote_cache)
            .await?;
        // A damaged or stale reverse map must never hide a live slot. Abort
        // speculation and replay ordinary full reads if a prefix is too short.
        for (leaf, bytes) in batch.iter().zip(&blocks) {
            if bytes.len() < leaf.dir.byte_len as usize
                && !covers_visible(bytes, leaf.dir.count as usize, block, rows)
            {
                return Ok(None);
            }
        }
        Ok(Some(Batch {
            blocks,
            _extra: extra,
        }))
    }
}

fn covers_visible(bytes: &[u8], count: usize, block: usize, rows: &RowBitset) -> bool {
    let Some(codes) = bytes.len().checked_sub(count * 16) else {
        return false;
    };
    let covered = codes / block * 16;
    bytes[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .skip(covered)
        .all(|&slot| !rows.contains(u32::from_le_bytes(slot) as usize))
}

fn plan(
    h: &KrbqHeader,
    possible: &[RankedLeafPartition],
    rows: &RowBitset,
    map: &[u8],
    first: usize,
    min_hits: usize,
    gap: u64,
) -> Option<Vec<usize>> {
    if map.len() != h.num_vecs * 8 {
        return None;
    }
    let mut counts = vec![(0usize, 0usize); h.nlist];
    for slot in rows.iter_ones() {
        let at = slot as usize * 8;
        let pid = u32::from_le_bytes(map[at..at + 4].try_into().ok()?) as usize;
        let pos = u32::from_le_bytes(map[at + 4..at + 8].try_into().ok()?) as usize;
        let (hits, end) = counts.get_mut(pid)?;
        *hits += 1;
        *end = (*end).max(pos.checked_add(1)?);
    }

    // Predict only the initial and selectivity-adjusted waves. Further
    // supplementation is left to the normal loop using actual match counts.
    let mut waves = ProbeWaves::new(first, possible.len(), Some(min_hits));
    let initial = waves.next(0, 0)?;
    let (mut hits, mut scanned) = (0, 0);
    for p in &possible[initial] {
        hits += counts[p.leaf_id].0;
        scanned += p.dir.count as usize;
    }
    let end = waves.next(hits, scanned).map_or(first, |w| w.end);
    let mut order: Vec<_> = (0..end).collect();
    order.sort_unstable_by_key(|&i| possible[i].dir.offset);
    let mut lengths = vec![0; end];
    let mut next_start = None;
    for i in order.into_iter().rev() {
        let p = &possible[i];
        let count = p.dir.count as usize;
        let live = counts[p.leaf_id].1;
        if live > count {
            return None;
        }
        let full = p.dir.byte_len as usize;
        // Never break a previously coalescible span to trim its interior.
        lengths[i] = if next_start
            .is_some_and(|start| start <= (p.dir.offset + full as u64).saturating_add(gap))
        {
            full
        } else {
            count * 16 + live.div_ceil(16) * h.bits.block_bytes(h.padded_dim)?
        };
        next_start = Some(p.dir.offset);
    }
    Some(lengths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::vector::ivf_rabitq::KrbqPartitionDirEntry;

    #[test]
    fn trim_only_the_last_leaf_in_physical_order_across_waves() {
        check_trim(RabitqBits::Bits4, 8192);
        check_trim(RabitqBits::Bits2, 4096);
    }

    fn check_trim(bits: RabitqBits, block: usize) {
        let h = KrbqHeader {
            version: 1,
            bits,
            metric: DistanceMetric::Cosine,
            dim: 1024,
            padded_dim: 1024,
            num_vecs: 500,
            nlist: 5,
            seed_lo: 0,
            seed_hi: 0,
            centroids_off: 0,
            dir_off: 0,
            partitions_off: 0,
            doc_ids_off: 0,
            flags: KRBQ_FLAG_HAS_SLOT_MAP,
        };
        let metadata = 100 * 16;
        let mut bytes = vec![0; metadata + 2 * block];
        let mut rows = RowBitset::empty(500);
        rows.set(7);
        bytes[16 * 4..17 * 4].copy_from_slice(&7u32.to_le_bytes());
        assert!(covers_visible(&bytes, 100, block, &rows));
        assert!(!covers_visible(
            &bytes[..metadata + block],
            100,
            block,
            &rows
        ));
        let full = metadata + 7 * block;
        let leaf = |leaf_id, offset| RankedLeafPartition {
            leaf_id,
            dir: KrbqPartitionDirEntry {
                offset,
                byte_len: full as u32,
                count: 100,
            },
            c_base: 0.,
            q_res_norm: 1.,
        };
        // The first ranked partition is adjacent to the last ranked one.
        let stride = full as u64;
        let wave = [
            leaf(2, stride * 2),
            leaf(4, stride * 4 + 20),
            leaf(0, 0),
            leaf(1, stride),
            leaf(3, stride * 3),
        ];
        let mut visible = RowBitset::empty(500);
        visible.set(0);
        let mut map = vec![0; 500 * 8];
        map[..4].copy_from_slice(&3u32.to_le_bytes());
        map[4..8].copy_from_slice(&16u32.to_le_bytes());
        let expected = [full, metadata, full, full, metadata + 2 * block];
        assert_eq!(
            plan(&h, &wave, &visible, &map, 1, 48, 19).unwrap(),
            expected
        );
        assert_eq!(
            plan(&h, &wave, &visible, &map, 1, 48, 20).unwrap(),
            [full, metadata, full, full, full]
        );
        map[..4].copy_from_slice(&9u32.to_le_bytes());
        assert!(plan(&h, &wave, &visible, &map, 1, 48, 19).is_none());
        assert!(plan(&h, &wave, &visible, &map[..8], 1, 48, 19).is_none());
    }
}
