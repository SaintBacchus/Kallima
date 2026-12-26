//! Layer 3 Partition-Level HTTP `Range` Cold Vector Query & Random-Row `docs_vec.bin` Rerank.
//!
//! For large `.kseg v2` segments built with `ivf-rabitq-*` (where `vec.idx`
//! and `docs_vec.bin` are stored `EntryEncoding::Raw`), this module avoids downloading the full
//! `vec.idx` or multi-GiB `docs_vec.bin` on cold vector wakeup:
//! 1. Fetches ONLY `KRBQ` `[Header + f16 Centroids + Partition Directory]` -> cached in `vec_header.bin`
//! 2. Selects top `nprobe` partitions (or fast-paths ultra-selective `<= 256` filters directly to
//!    `docs_vec.bin` row Range GETs!)
//! 3. Checks scan-resistant in-memory [`SegmentedBlockCache`], then local `partitions/p_{id:05}.bin`,
//!    and fetches ONLY missing partitions via `StorageClient::get_ranges_coalesced`
//! 4. Scores candidates with AVX2/NEON FastScan + RaBitQ error-bound pruning (with cooperative
//!    per-2048-row cancellation checks)
//! 5. Reuses cached exact `f32` rows and fetches missing survivors from `docs_vec.bin`
//!    via coalesced bounded HTTP `Range` GETs. Scores are always query-specific.

pub(crate) mod disk_rows;
mod local;
mod ranges;
mod sparse;

use std::collections::{BinaryHeap, HashSet};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use object_store::path::Path as ObjPath;
use tokio::sync::OnceCell;
use ulid::Ulid;

use crate::cache::block_cache::{BlockCacheKey, SegmentedBlockCache};
use crate::cache::delta::DeltaOverlay;
use crate::cache::doc_store::MmapDocStore;
use crate::cache::{disk_budget::BlockWrite, ActiveSegment, LazyDiskTracker};
use crate::error::{KallimaError, Result};
use crate::index::spi::{vector_stage1_k, DocIdPredicate};
use crate::index::vector::flat::{finalize_heap, push_top_k, HeapItem};
use crate::index::vector::ivf_rabitq::fusion::{direct_limit, ProbeBudget, ProbeWaves};
use crate::index::vector::ivf_rabitq::{
    adaptive_filtered_target_probes, KrbqCoarseIndex, KrbqHeader, KrbqL2Block,
    KrbqPartitionSummary, RabitqBits, RabitqCandidate, RabitqPreparedQuery, RankedLeafPartition,
    KRBQ_VERSION,
};
use crate::observability::lazy::{LazyQueryTimer, Rerank};
use crate::runtime::context::{
    check_current_interrupt, check_current_interrupt_now, current_bypass_cache, current_profile,
};
use crate::runtime::{MemoryPoolKind, MemoryReservation};
use crate::schema::{ColumnCatalog, NamespaceSchema};
use crate::storage::kcol::{KcolReader, RowBitset};
use crate::storage::kseg::{
    docs_vec_row_byte_range, EntryEncoding, KsegEntrySpec, DOCS_VEC_HEADER_SIZE, DOCS_VEC_MAGIC,
};
use crate::storage::{current_io_priority, StorageClient};
use crate::types::{DistanceMetric, Filter, VectorHit};

/// Only a scalar/TTL/validity restriction (or an existing exact ID set) changes
/// the probe and direct-read budgets. A deletion or WAL overlay alone does not.
pub(crate) enum LazyPredicate<'a> {
    Ids(&'a dyn DocIdPredicate),
    Visible(RowBitset),
    All,
    Overlay {
        seg: &'a ActiveSegment,
        newer: &'a [ActiveSegment],
        delta: &'a DeltaOverlay,
    },
}

impl LazyPredicate<'_> {
    fn filtered(&self) -> bool {
        match self {
            Self::Ids(pred) => pred.exact_allow_set().is_some(),
            Self::Visible(_) => true,
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn allows(&self, kcol: &KcolReader, row: u32) -> bool {
        match self {
            Self::All => true,
            Self::Visible(rows) => rows.contains(row as usize),
            Self::Ids(pred) => pred.allows(kcol.doc_id(row)),
            Self::Overlay { seg, newer, delta } => {
                if seg.is_idx_deleted(row) {
                    return false;
                }
                if newer.is_empty() && delta.is_empty() {
                    return true;
                }
                let id = kcol.doc_id(row);
                !delta.is_shadowed(id)
                    && !newer.iter().any(|s| s.has_live_id_unexpired_unchecked(id))
            }
        }
    }

    fn direct_indices(&self, kcol: &KcolReader, cutoff: usize) -> Option<Vec<u32>> {
        match self {
            Self::Visible(rows) if rows.count_ones() <= cutoff => Some(rows.iter_ones().collect()),
            Self::Ids(pred) => pred
                .exact_allow_set()
                .filter(|set| set.len() <= cutoff)
                .map(|set| {
                    set.iter()
                        .filter(|id| pred.allows(id))
                        .filter_map(|id| kcol.get_idx(id))
                        .collect()
                }),
            _ => None,
        }
    }
}

fn compare_candidates(a: &RabitqCandidate, b: &RabitqCandidate) -> std::cmp::Ordering {
    b.est_score
        .total_cmp(&a.est_score)
        .then_with(|| a.vec_slot.cmp(&b.vec_slot))
}

/// Full adaptive reranking must retain candidates outside the approximate
/// budget: their upper bounds can still qualify them for exact scoring.
fn order_candidates(rows: &mut Vec<RabitqCandidate>, limit: Option<usize>) {
    if let Some(k) = limit.filter(|&k| k < rows.len()) {
        rows.select_nth_unstable_by(k, compare_candidates);
        rows.truncate(k);
    }
    rows.sort_by(compare_candidates);
}

fn kth_lower_bound(rows: &[RabitqCandidate], top_k: usize) -> f32 {
    let idx = top_k.max(1).min(rows.len()) - 1;
    let mut bounds: Vec<_> = rows.iter().map(|c| c.lower_bound).collect();
    *bounds.select_nth_unstable_by(idx, |a, b| b.total_cmp(a)).1
}

/// Keep the guaranteed prefix and every other row whose upper bound can
/// reach the cutoff computed on the whole scan. The budget applies *after*
/// this union: even a low estimated score can have a qualifying upper bound.
fn select_remote_rerank(rows: &mut Vec<RabitqCandidate>, floor: usize, limit: usize, cutoff: f32) {
    if floor < limit && floor < rows.len() {
        // The left side contains exactly the first `floor` rows under the
        // same score/slot ordering as a full sort. Its order is immaterial.
        rows.select_nth_unstable_by(floor, compare_candidates);
        let mut index = 0;
        rows.retain(|row| {
            let keep = index < floor || row.upper_bound >= cutoff;
            index += 1;
            keep
        });
    }
    order_candidates(rows, Some(limit));
}

pub const VEC_HEADER_CACHE_FILE: &str = "vec_header.bin";
pub const DOCS_VEC_SLOTS_CACHE_FILE: &str = "docs_vec_slots.bin";
pub const PARTITIONS_CACHE_DIR: &str = "partitions";

#[inline]
pub fn vec_header_cache_file_for(space: Option<&str>) -> String {
    match space {
        None => VEC_HEADER_CACHE_FILE.to_string(),
        Some(s) => format!("vec_header.{s}.bin"),
    }
}

#[inline]
pub fn docs_vec_slots_cache_file_for(space: Option<&str>) -> String {
    match space {
        None => DOCS_VEC_SLOTS_CACHE_FILE.to_string(),
        Some(s) => format!("docs_vec_slots.{s}.bin"),
    }
}

#[inline]
pub fn partitions_cache_dir_for(space: Option<&str>) -> String {
    match space {
        None => PARTITIONS_CACHE_DIR.to_string(),
        Some(s) => format!("{PARTITIONS_CACHE_DIR}_{s}"),
    }
}

/// Initial speculative Range read for `KRBQ` coarse prefix (covers Header + Centroids + Dir +
/// `80B`/partition summaries in 1 RTT for typical segments up to `nlist <= 250, dim = 768`).
const INITIAL_HEADER_PROBE_BYTES: u64 = 512 * 1024;

#[derive(Debug, Clone)]
struct VecSlotsMapping {
    slot_to_doc_idx: Vec<u32>,
    doc_idx_to_slot: Vec<i32>,
}

fn check_vec_entry(entry: &KsegEntrySpec) -> Result<()> {
    if entry.encoding != EntryEncoding::Raw
        || entry.compressed_len != entry.raw_len
        || entry.offset.checked_add(entry.raw_len).is_none()
    {
        return Err(KallimaError::CorruptArtifact(
            "invalid Raw KRBQ entry extent".into(),
        ));
    }
    Ok(())
}

/// Only recent primary segments have a trained leaf count. Cross-check it
/// with the independently decoded footer before sizing a cold probe.
pub(super) fn primary_probe(
    segment: &crate::storage::manifest::SegmentRef,
    meta: &crate::storage::kseg::SegmentMeta,
    entry: &KsegEntrySpec,
) -> Option<u64> {
    if (segment.vector_engine != RabitqBits::Bits4.engine_id()
        && segment.vector_engine != RabitqBits::Bits2.engine_id())
        || meta.vector_engine != segment.vector_engine
        || meta.seg_id != segment.seg_id
        || meta.doc_count != segment.doc_count
        || meta.vector_count > meta.doc_count
        || entry.name != crate::storage::kseg::VEC_ARTIFACT_FILE
    {
        return None;
    }
    let n =
        KrbqHeader::flat_prefix_hint(meta.vector_count, meta.vector_dim?, segment.vector_nlist?)?;
    // A smaller validated prefix avoids pulling partition bytes just to
    // discard them. A padded historical directory still gets a second read.
    ((32 << 10)..=entry.raw_len / 16).contains(&n).then_some(n)
}

/// Ensures `seg_dir/vec_header.bin` exists locally (fetching ONLY `[0..partitions_off]` of `vec.idx`
/// via bounded HTTP `Range` if cold) and parses [`KrbqCoarseIndex`].
/// Returns `(coarse, was_warm)`.
pub async fn ensure_krbq_coarse_header(
    storage: &StorageClient,
    seg_key: &ObjPath,
    vec_entry: &KsegEntrySpec,
    seg_dir: &Path,
) -> Result<(KrbqCoarseIndex, bool)> {
    ensure_krbq_coarse_header_for(storage, seg_key, vec_entry, seg_dir, None).await
}

/// Space-aware variant of [`ensure_krbq_coarse_header`] for both primary (`space = None`) and
/// named multi-vector spaces (`space = Some("title")`).
pub async fn ensure_krbq_coarse_header_for(
    storage: &StorageClient,
    seg_key: &ObjPath,
    vec_entry: &KsegEntrySpec,
    seg_dir: &Path,
    space: Option<&str>,
) -> Result<(KrbqCoarseIndex, bool)> {
    ensure_header_with_probe(storage, seg_key, vec_entry, seg_dir, space, None, None).await
}

pub(super) async fn ensure_header_with_probe(
    storage: &StorageClient,
    seg_key: &ObjPath,
    vec_entry: &KsegEntrySpec,
    seg_dir: &Path,
    space: Option<&str>,
    probe_hint: Option<u64>,
    manager: Option<&super::NamespaceCacheManager>,
) -> Result<(KrbqCoarseIndex, bool)> {
    check_vec_entry(vec_entry)?;
    let header_path = seg_dir.join(vec_header_cache_file_for(space));
    if header_path.exists() {
        let bytes = fs::read(&header_path)?;
        let checked = KrbqCoarseIndex::from_prefix_bytes(&bytes).and_then(|coarse| {
            coarse.header.id_bytes_len(vec_entry.raw_len)?;
            Ok(coarse)
        });
        match (checked, manager) {
            (Ok(coarse), _) => return Ok((coarse, true)),
            (Err(KallimaError::CorruptArtifact(_)), Some(cache)) => {
                cache.invalidate_disk(&header_path)?
            }
            (Err(err), _) => return Err(err),
        }
    }

    // A fixed 512 KiB probe can transfer every partition of a small
    // index and discard them before the first wave. Preserve the 1/16
    // ceiling and 32 KiB floor even with a reserved prefix estimate.
    let ceiling = probe_hint
        .unwrap_or(INITIAL_HEADER_PROBE_BYTES)
        .max(32 << 10);
    let probe_len = if vec_entry.raw_len <= 32 << 10 {
        // The ordinary minimum would download this entire index.
        vec_entry
            .raw_len
            .min(crate::index::vector::ivf_rabitq::KRBQ_HEADER_SIZE as u64)
    } else {
        (vec_entry.raw_len / 16).clamp(32 << 10, ceiling)
    };
    // The speculative probe can be much longer than the actual header.
    // Reserve the fixed prefix first, then the checked directory extent.
    let mut disk = manager
        .map(|m| {
            m.reserve_disk(
                &header_path,
                crate::index::vector::ivf_rabitq::KRBQ_HEADER_SIZE as u64,
            )
        })
        .transpose()?;
    let probe = storage
        .get_range(seg_key, vec_entry.offset..vec_entry.offset + probe_len)
        .await?
        .ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("missing segment {seg_key} for KRBQ header"))
        })?;
    let hdr = KrbqHeader::parse(&probe)?;
    // Validate the layout against the footer before issuing more ranges.
    hdr.validate_offsets(&probe, vec_entry.raw_len)?;
    if let Some(permit) = &mut disk {
        permit.grow_to(hdr.coarse_prefix_bytes() as u64)?;
    }
    if vec_entry.raw_len <= 32 << 10 {
        // The legacy probe verified every ID offset on these tiny artifacts.
        // Retain that check without fetching unrelated partitions or ID strings.
        let start = vec_entry.offset + hdr.doc_ids_off;
        let len = hdr.offset_table_len();
        let offsets = storage
            .get_range(seg_key, start..start + len)
            .await?
            .filter(|bytes| bytes.len() as u64 == len)
            .ok_or_else(|| KallimaError::CorruptArtifact("short KRBQ offset table".into()))?;
        hdr.validate_offset_table(&offsets, vec_entry.raw_len)?;
    }
    let need = hdr.coarse_prefix_bytes();

    let full_prefix = if probe.len() >= need {
        probe.slice(..need)
    } else {
        let rem_start = vec_entry.offset + probe.len() as u64;
        let rem_end = vec_entry.offset + need as u64;
        let rem = storage
            .get_range(seg_key, rem_start..rem_end)
            .await?
            .ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing KRBQ coarse prefix remainder in {seg_key}"
                ))
            })?;
        let mut combined = Vec::with_capacity(need);
        combined.extend_from_slice(&probe);
        combined.extend_from_slice(&rem);
        combined.into()
    };

    let coarse = KrbqCoarseIndex::from_prefix_bytes(&full_prefix)?;
    match disk {
        Some(permit) => permit.write_atomic(storage, &full_prefix)?,
        None => write_atomic_file(storage, &header_path, &full_prefix)?,
    }
    Ok((coarse, false))
}

/// Per-query telemetry returned by [`LazyRabitqHandle::search_dense_slots_async`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LazyRabitqQueryStats {
    pub partitions_probed: usize,
    pub partitions_pruned_bloom: usize,
    pub stage1_candidates: usize,
    pub exact_reranked: usize,
}

/// Compact reference into the immutable segment. Resolve IDs only after the
/// coordinator has selected the rows that need their original vectors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RerankRow {
    pub estimate: f32,
    pub lower: f32,
    pub upper: f32,
    pub slot: u32,
    pub doc_idx: u32,
}

/// Partition-addressable lazy reader for a large `ivf-rabitq-*` `.kseg v2` segment
/// (primary vector space or an independent named multi-vector space).
pub struct LazyRabitqHandle {
    seg_dir: PathBuf,
    seg_key: ObjPath,
    space: Option<String>,
    storage: Arc<StorageClient>,
    block_cache: Option<Arc<SegmentedBlockCache>>,
    coarse: KrbqCoarseIndex,
    vec_entry: KsegEntrySpec,
    docs_vec_entry: Option<KsegEntrySpec>,
    doc_count: usize,
    vector_count: usize,
    vector_dim: usize,
    nprobe: usize,
    slots_map: OnceCell<(VecSlotsMapping, Option<MemoryReservation>)>,
    coarse_reservation: Option<MemoryReservation>,
    disk: Option<LazyDiskTracker>,
}

impl super::NamespaceCacheManager {
    pub(crate) fn supports_adaptive_probes(&self, seg: &super::OpenedSegment) -> bool {
        let id = seg
            .vec_reader
            .as_ref()
            .map(|r| r.engine_id())
            .or_else(|| seg.lazy_rabitq.as_ref().map(|r| r.engine_id()));
        id.and_then(|name| self.registry.get_vector(name).ok())
            .is_some_and(|backend| backend.supports_adaptive_probes())
    }

    // Use the same registered backend settings as the mmap reader. The
    // ordinary single-branch Range path keeps its existing default budget.
    pub(crate) fn fusion_nprobe(&self, handle: &LazyRabitqHandle) -> Result<usize> {
        let backend = self.registry.get_vector(handle.engine_id())?;
        Ok(backend
            .fusion_nprobe(handle.nlist())
            .unwrap_or(handle.nprobe)
            .clamp(1, handle.nlist().max(1)))
    }
}

impl LazyRabitqHandle {
    fn disk_block(
        &self,
        key: BlockCacheKey,
        bypass: bool,
        path: &Path,
        min: usize,
        max: usize,
    ) -> Result<Option<Bytes>> {
        let lease = self.disk.as_ref().map(|d| d.lease_disk(path));
        let bytes = SegmentedBlockCache::read_file(
            self.block_cache.as_deref(),
            key,
            bypass,
            path,
            min,
            max,
        )?;
        if bytes.is_some() && !bypass {
            if let Some(disk) = &self.disk {
                disk.touch(path);
            }
        } else if bytes.is_none() {
            if let Some(lease) = lease.filter(|_| {
                fs::metadata(path).is_ok_and(|m| !(min as u64..=max as u64).contains(&m.len()))
            }) {
                lease.discard(path);
            }
        }
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_from_cached_header(
        seg_dir: PathBuf,
        seg_key: ObjPath,
        storage: Arc<StorageClient>,
        vec_entry: KsegEntrySpec,
        docs_vec_entry: Option<KsegEntrySpec>,
        doc_count: usize,
        vector_count: usize,
        vector_dim: usize,
    ) -> Result<Self> {
        Self::open_from_cached_header_with_cache(
            seg_dir,
            seg_key,
            storage,
            None,
            vec_entry,
            docs_vec_entry,
            doc_count,
            vector_count,
            vector_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_from_cached_header_with_cache(
        seg_dir: PathBuf,
        seg_key: ObjPath,
        storage: Arc<StorageClient>,
        block_cache: Option<Arc<SegmentedBlockCache>>,
        vec_entry: KsegEntrySpec,
        docs_vec_entry: Option<KsegEntrySpec>,
        doc_count: usize,
        vector_count: usize,
        vector_dim: usize,
    ) -> Result<Self> {
        Self::open_from_cached_header_with_cache_for_space(
            seg_dir,
            seg_key,
            None,
            storage,
            block_cache,
            vec_entry,
            docs_vec_entry,
            doc_count,
            vector_count,
            vector_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_from_cached_header_with_cache_for_space(
        seg_dir: PathBuf,
        seg_key: ObjPath,
        space: Option<String>,
        storage: Arc<StorageClient>,
        block_cache: Option<Arc<SegmentedBlockCache>>,
        vec_entry: KsegEntrySpec,
        docs_vec_entry: Option<KsegEntrySpec>,
        doc_count: usize,
        vector_count: usize,
        vector_dim: usize,
    ) -> Result<Self> {
        check_vec_entry(&vec_entry)?;
        let header_path = seg_dir.join(vec_header_cache_file_for(space.as_deref()));
        // The input and decoded centroid/directory arrays coexist while opening.
        let mut coarse_reservation = block_cache
            .as_ref()
            .map(|cache| {
                cache.memory().try_reserve(
                    MemoryPoolKind::HotReaders,
                    fs::metadata(&header_path)?.len().saturating_mul(3),
                )
            })
            .transpose()?;
        let bytes = fs::read(&header_path)?;
        let coarse = KrbqCoarseIndex::from_prefix_bytes(&bytes)?;
        drop(bytes);
        if let Some(guard) = &mut coarse_reservation {
            fn bytes<T>(v: &Vec<T>) -> u64 {
                (v.capacity() * std::mem::size_of::<T>()) as u64
            }
            guard.resize(
                bytes(&coarse.rot_centroids_f16)
                    + bytes(&coarse.centroid_norm_sq)
                    + bytes(&coarse.directory)
                    + bytes(&coarse.summaries)
                    + bytes(&coarse.l1_rot_centroids_f16)
                    + bytes(&coarse.l1_centroid_norm_sq)
                    + bytes(&coarse.l1_groups)
                    + bytes(&coarse.l1_summaries)
                    + std::mem::size_of::<Self>() as u64,
            )?;
        }
        coarse.header.id_bytes_len(vec_entry.raw_len)?;
        if coarse.header.num_vecs != vector_count || coarse.header.dim != vector_dim {
            return Err(KallimaError::CorruptArtifact(
                "KRBQ vector metadata mismatch".into(),
            ));
        }
        let ratio = match coarse.header.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => 0.16,
            RabitqBits::Bits1 => 0.18,
        };
        let nprobe = coarse.default_nprobe(ratio);
        let raw_docs_vec = docs_vec_entry.filter(|e| e.encoding == EntryEncoding::Raw);
        // Validate the whole Raw extent once, before deriving any absolute row keys.
        if let Some(entry) = &raw_docs_vec {
            let expected = vector_count
                .checked_mul(vector_dim)
                .and_then(|n| n.checked_add(doc_count))
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(DOCS_VEC_HEADER_SIZE));
            if vector_count > doc_count
                || expected.map(|n| n as u64) != Some(entry.raw_len)
                || entry.raw_len != entry.compressed_len
                || entry.offset.checked_add(entry.raw_len).is_none()
            {
                return Err(KallimaError::CorruptArtifact(
                    "inconsistent KRBQ rerank sidecar".into(),
                ));
            }
        }
        Ok(Self {
            seg_dir,
            seg_key,
            space,
            storage,
            block_cache,
            coarse,
            vec_entry,
            docs_vec_entry: raw_docs_vec,
            doc_count,
            vector_count,
            vector_dim,
            nprobe,
            slots_map: OnceCell::new(),
            coarse_reservation,
            disk: None,
        })
    }

    pub(super) fn reserved_bytes(&self) -> u64 {
        self.coarse_reservation
            .as_ref()
            .map_or(0, MemoryReservation::bytes)
            + self
                .slots_map
                .get()
                .and_then(|(_, reservation)| reservation.as_ref())
                .map_or(0, MemoryReservation::bytes)
    }

    #[inline]
    pub fn engine_id(&self) -> &'static str {
        self.coarse.header.bits.engine_id()
    }

    #[inline]
    pub fn can_range_rerank(&self) -> bool {
        self.docs_vec_entry.is_some()
    }

    #[inline]
    pub fn nlist(&self) -> usize {
        self.coarse.header.nlist
    }

    #[inline]
    pub fn coarse(&self) -> &KrbqCoarseIndex {
        &self.coarse
    }

    #[inline]
    fn is_dense_vectors(&self) -> bool {
        self.vector_count == self.doc_count
    }

    /// Loads (or lazily fetches via 1 Range GET) `docs_vec.bin` header+slot table ONLY when
    /// `vector_count < doc_count` (sparse vectors). When every doc has a vector, `vec_slot == doc_idx`
    /// with ZERO extra bytes fetched!
    async fn ensure_slots_map(
        &self,
        wrote_cache: &mut bool,
        verify_dense: bool,
    ) -> Result<Option<&VecSlotsMapping>> {
        if let Some((map, _)) = self.slots_map.get() {
            return Ok(Some(map));
        }
        if self.is_dense_vectors() && !verify_dense {
            return Ok(None);
        }
        let Some(ref dv_entry) = self.docs_vec_entry else {
            return Err(KallimaError::CorruptArtifact(
                "sparse vector segment requires Raw docs_vec.bin for lazy partition query".into(),
            ));
        };
        let map = self
            .slots_map
            .get_or_try_init(|| async {
                let cache_path = self
                    .seg_dir
                    .join(docs_vec_slots_cache_file_for(self.space.as_deref()));
                let raw_len = (DOCS_VEC_HEADER_SIZE + self.doc_count * 4) as u64;
                let retained = (self.doc_count as u64 + self.vector_count as u64) * 4;
                let mut reservation = self
                    .block_cache
                    .as_ref()
                    .map(|cache| {
                        cache
                            .memory()
                            .try_reserve(MemoryPoolKind::HotReaders, retained + raw_len)
                    })
                    .transpose()?;
                let parse = |raw: &[u8]| {
                    parse_vec_slots_mapping(raw, self.doc_count, self.vector_count, self.vector_dim)
                };
                let cached = {
                    let lease = self.disk.as_ref().map(|d| d.lease_disk(&cache_path));
                    let map = fs::metadata(&cache_path)
                        .ok()
                        .filter(|m| m.len() == raw_len)
                        .and_then(|_| fs::read(&cache_path).ok())
                        .and_then(|raw| parse(&raw).ok());
                    if map.is_none() && cache_path.exists() {
                        if let Some(lease) = lease {
                            lease.discard(&cache_path);
                        }
                    }
                    map
                };
                let map = if let Some(map) = cached {
                    map
                } else {
                    let write = BlockWrite::prepare(
                        self.disk.as_ref(),
                        cache_path,
                        raw_len,
                        current_bypass_cache(),
                    );
                    let bytes = self
                        .storage
                        .get_range(&self.seg_key, dv_entry.offset..dv_entry.offset + raw_len)
                        .await?
                        .filter(|b| b.len() as u64 == raw_len)
                        .ok_or_else(|| {
                            KallimaError::CorruptArtifact(format!(
                                "missing docs_vec.bin slots header in {}",
                                self.seg_key
                            ))
                        })?;
                    let map = parse(&bytes)?;
                    *wrote_cache |= write.is_some_and(|w| w.save(&self.storage, &bytes));
                    map
                };
                if let Some(guard) = &mut reservation {
                    guard.shrink(raw_len);
                }
                Ok::<_, KallimaError>((map, reservation))
            })
            .await?;
        Ok(Some(&map.0))
    }

    /// Resolves ranked leaf partitions for either flat `KRBQ v1` or 2-level hierarchical `KRBQ v2`:
    /// - `KRBQ v1`: ranks in-memory centroids + optional Bloom summary pruning (`0` extra RTTs).
    /// - `KRBQ v2`: ranks L1 super-centroids (`< 512 KiB` header) with L1 Bloom pruning ->
    ///   fetches missing L2 sub-centroid blocks in 1 coalesced Range GET (cached in
    ///   `SegmentedBlockCache` + `partitions/l2_g_{g:04}.bin`) -> ranks L2 leaves with leaf Bloom pruning!
    async fn resolve_ranked_leaves_async(
        &self,
        pq: &RabitqPreparedQuery,
        is_filtered: bool,
        summary_pred: Option<&(dyn Fn(&KrbqPartitionSummary) -> bool + Sync)>,
        complete_directory: bool,
        budget: ProbeBudget,
        wrote_cache: &mut bool,
    ) -> Result<(Vec<RankedLeafPartition>, usize)> {
        if !self.coarse.is_hierarchical() {
            let (ranked, pruned) = if let Some(pred) = summary_pred {
                self.coarse.rank_partitions_filtered(pq, pred)
            } else {
                (self.coarse.rank_partitions(pq), 0)
            };
            let leaves = ranked
                .into_iter()
                .map(|(pid, c_base, q_res_norm)| RankedLeafPartition {
                    leaf_id: pid,
                    dir: self.coarse.directory[pid],
                    c_base,
                    q_res_norm,
                })
                .collect();
            return Ok((leaves, pruned));
        }

        // 2-Level Hierarchical `KRBQ v2` path:
        // Level 1: Rank L1 super-centroids + apply zero-FN L1 Bloom pruning.
        let (l1_ranked, l1_pruned) = self.coarse.rank_l1_groups_filtered(
            pq,
            summary_pred.map(|f| f as &dyn Fn(&KrbqPartitionSummary) -> bool),
        );
        if l1_ranked.is_empty() {
            return Ok((Vec::new(), l1_pruned));
        }

        // A routed mask may exclude every row in the first groups even
        // when they contain many leaves. Rank the whole coarse directory
        // so filtered waves can keep probing until the budget is met.
        let initial_l1 = if complete_directory {
            l1_ranked.len()
        } else {
            self.coarse
                .initial_groups(is_filtered, l1_ranked.len(), budget)
        };
        let mut l2_blocks = self
            .fetch_l2_blocks_batch(&l1_ranked[..initial_l1], wrote_cache)
            .await?;
        let (mut leaves, mut l2_pruned) = self.coarse.rank_l2_leaves_filtered(
            pq,
            &l2_blocks,
            summary_pred.map(|f| f as &dyn Fn(&KrbqPartitionSummary) -> bool),
        );

        // If filtered query pruned most leaves in initial L1 wave and more surviving L1 groups
        // exist, expand once so low-selectivity filtered queries keep >= 0.96 recall.
        if is_filtered && leaves.len() < budget.nprobe && initial_l1 < l1_ranked.len() {
            let extra_blocks = self
                .fetch_l2_blocks_batch(&l1_ranked[initial_l1..], wrote_cache)
                .await?;
            l2_blocks.extend(extra_blocks);
            let (all_leaves, all_l2_pruned) = self.coarse.rank_l2_leaves_filtered(
                pq,
                &l2_blocks,
                summary_pred.map(|f| f as &dyn Fn(&KrbqPartitionSummary) -> bool),
            );
            leaves = all_leaves;
            l2_pruned = all_l2_pruned;
        }

        Ok((leaves, l1_pruned.saturating_add(l2_pruned)))
    }

    /// Loads `KRBQ v2` L2 sub-centroid blocks from `SegmentedBlockCache`, local disk
    /// `partitions/l2_g_{g:04}.bin`, or 1 coalesced HTTP `Range` GET.
    async fn fetch_l2_blocks_batch(
        &self,
        groups: &[(usize, f32)],
        wrote_cache: &mut bool,
    ) -> Result<Vec<KrbqL2Block>> {
        let parts_dir = self
            .seg_dir
            .join(partitions_cache_dir_for(self.space.as_deref()));
        let seg_key_str = self.seg_key.as_ref();
        let make_block_key = |gid: usize| match self.space.as_deref() {
            None => BlockCacheKey::new(seg_key_str, format!("l2_g_{gid:04}")),
            Some(s) => BlockCacheKey::new(seg_key_str, format!("{s}/l2_g_{gid:04}")),
        };
        let bypass = current_bypass_cache();
        let mut raw_blocks: Vec<Option<Bytes>> = vec![None; groups.len()];
        let mut missing: Vec<(usize, usize, Range<u64>)> = Vec::new();

        for (i, &(gid, _)) in groups.iter().enumerate() {
            let ge = self.coarse.l1_groups[gid];
            let block_key = make_block_key(gid);
            if let Some(ref bc) = self.block_cache {
                if let Some(bytes) = bc.get_leased(&block_key, bypass) {
                    if bytes.len() == ge.l2_block_len as usize {
                        raw_blocks[i] = Some(bytes);
                        continue;
                    }
                }
            }
            let l2_path = parts_dir.join(format!("l2_g_{gid:04}.bin"));
            let len = ge.l2_block_len as usize;
            if let Some(bytes) = self.disk_block(block_key, bypass, &l2_path, len, len)? {
                raw_blocks[i] = Some(bytes);
                continue;
            }
            let start = self.vec_entry.offset.saturating_add(ge.l2_block_off);
            let end = start.saturating_add(ge.l2_block_len as u64);
            missing.push((i, gid, start..end));
        }

        if !missing.is_empty() {
            let ranges: Vec<Range<u64>> = missing.iter().map(|(_, _, r)| r.clone()).collect();
            let writes = missing
                .iter()
                .map(|(_, gid, range)| {
                    let path = parts_dir.join(format!("l2_g_{gid:04}.bin"));
                    BlockWrite::prepare(self.disk.as_ref(), path, range.end - range.start, bypass)
                })
                .collect::<Vec<_>>();
            let spans = self
                .storage
                .get_ranges_coalesced(&self.seg_key, &ranges, current_io_priority())
                .await?;
            check_current_interrupt_now()?;
            for ((slot_i, gid, range), write) in missing.into_iter().zip(writes) {
                let span = spans
                    .iter()
                    .find(|f| range.start >= f.span.start && range.end <= f.span.end)
                    .ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing coalesced range for KRBQ v2 L2 block {gid} in {}",
                            self.seg_key
                        ))
                    })?;
                let buf = span.data.as_ref().ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing KRBQ v2 L2 block {gid} bytes in {}",
                        self.seg_key
                    ))
                })?;
                let s = (range.start - span.span.start) as usize;
                let e = (range.end - span.span.start) as usize;
                if e > buf.len() {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "truncated range response for KRBQ v2 L2 block {gid}"
                    )));
                }
                let slice = &buf[s..e];
                *wrote_cache |= write.is_some_and(|w| w.save(&self.storage, slice));
                let shared = SegmentedBlockCache::copy_block(
                    self.block_cache.as_deref(),
                    make_block_key(gid),
                    bypass,
                    slice,
                )?;
                raw_blocks[slot_i] = Some(shared);
            }
        }

        let mut parsed = Vec::with_capacity(groups.len());
        for (opt, &(gid, _)) in raw_blocks.into_iter().zip(groups.iter()) {
            let bytes = opt.ok_or_else(|| {
                KallimaError::CorruptArtifact(format!("missing L2 block bytes for group {gid}"))
            })?;
            parsed.push(self.coarse.parse_l2_block(gid, &bytes)?);
        }
        Ok(parsed)
    }

    pub(crate) fn probe_multiplier_memory(
        &self,
        multiplier: usize,
        candidate_k: usize,
        gap: u64,
    ) -> u64 {
        self.coarse
            .probe_multiplier_memory(self.nprobe, multiplier, candidate_k, gap)
    }

    pub(crate) fn global_probe_tail(
        &self,
        query: &[f32],
        candidate_k: usize,
    ) -> Result<Option<(usize, Vec<f32>)>> {
        self.coarse
            .global_probe_tail(query, self.nprobe, candidate_k)
    }

    pub(crate) fn extra_probe_scores(&self, query: &[f32]) -> Result<Vec<f32>> {
        self.coarse.extra_probe_scores(query, self.nprobe)
    }

    /// Executes partition-level HTTP `Range` vector search (1-level `KRBQ v1` or 2-level
    /// hierarchical `KRBQ v2`) + optional `KRBQ` Flag `1 << 3` zero-false-negative Bloom pruning
    /// + selectivity-aware filtered wave probing + error-bound-pruned exact `f32` rerank.
    ///
    /// Returns `(hits, wrote_local_cache)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_async(
        &self,
        q_vec: &[f32],
        q_prepared: &[f32],
        metric: DistanceMetric,
        candidate_k: usize,
        top_k: usize,
        rerank_exact: bool,
        docs: &MmapDocStore,
        pred: &dyn DocIdPredicate,
        filter: Option<&Filter>,
        catalog: Option<&ColumnCatalog>,
        schema: Option<&NamespaceSchema>,
    ) -> Result<(Vec<VectorHit>, bool)> {
        self.search_impl(
            q_vec,
            q_prepared,
            metric,
            candidate_k,
            top_k,
            rerank_exact,
            None,
            0,
            1,
            None,
            docs,
            LazyPredicate::Ids(pred),
            filter,
            catalog,
            schema,
            None,
            None,
            &LazyQueryTimer::new(current_profile()),
        )
        .await
    }

    /// RoutedPlan's budget cuts the approximate list *before* reading
    /// raw rows. Keep that contract distinct from the engine's adaptive
    /// reranker, which may score more rows to refine its candidate list.
    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) async fn search_routed(
        &self,
        unit: &[f32],
        k: usize,
        docs: &MmapDocStore,
        pred: &dyn DocIdPredicate,
    ) -> Result<(Vec<VectorHit>, usize)> {
        if docs.len() != self.doc_count
            || self.coarse.header.metric != DistanceMetric::Cosine
            || self.vector_dim != unit.len()
            || self.docs_vec_entry.is_none()
        {
            return Err(KallimaError::CorruptArtifact(
                "inconsistent KRBQ rerank sidecar".into(),
            ));
        }
        let limit = k.min(self.vector_count);
        let mut direct = 0;
        let (hits, _) = self
            .search_impl(
                unit,
                unit,
                DistanceMetric::Cosine,
                limit,
                limit,
                true,
                None,
                0,
                1,
                None,
                docs,
                LazyPredicate::Ids(pred),
                // The exact bitmap already includes the filter and read
                // defaults. Bloom tags cannot preserve e.g. epsilon-based
                // numeric equality across types. Do not prune a second time.
                None,
                None,
                None,
                Some(&mut direct),
                None,
                &LazyQueryTimer::new(current_profile()),
            )
            .await?;
        Ok((hits, direct))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn search_impl(
        &self,
        q_vec: &[f32],
        q_prepared: &[f32],
        metric: DistanceMetric,
        candidate_k: usize,
        top_k: usize,
        rerank_exact: bool,
        fusion_nprobe: Option<usize>,
        max_extra: usize,
        multiplier: usize,
        probe_cap: Option<usize>,
        docs: &MmapDocStore,
        pred: LazyPredicate<'_>,
        filter: Option<&Filter>,
        catalog: Option<&ColumnCatalog>,
        schema: Option<&NamespaceSchema>,
        mut direct_rows: Option<&mut usize>,
        deferred: Option<&mut Vec<RerankRow>>,
        timer: &LazyQueryTimer,
    ) -> Result<(Vec<VectorHit>, bool)> {
        check_current_interrupt_now()?;
        if q_vec.len() != self.coarse.header.dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.coarse.header.dim,
                actual: q_vec.len(),
            });
        }
        if candidate_k == 0 || self.coarse.header.num_vecs == 0 {
            return Ok((Vec::new(), false));
        }

        let Some(kcol) = docs.kcol() else {
            return Err(KallimaError::CorruptArtifact(
                "lazy partition range requires docs.kcol".into(),
            ));
        };

        let profile = &timer.profile;
        let mut wrote_cache = false;
        let routed = direct_rows.is_some();
        let fusion = fusion_nprobe.is_some();
        let nprobe = fusion_nprobe.unwrap_or(self.nprobe);
        let slots_map = self.ensure_slots_map(&mut wrote_cache, routed).await?;
        // A warmed primary sidecar says nothing about availability or scores in another space.
        let local_lossless = self.local_lossless(docs);
        let local_window =
            (local_lossless && !fusion && !routed && !matches!(pred, LazyPredicate::Ids(_)))
                .then(|| vector_stage1_k(candidate_k, rerank_exact));
        let score_local = |id: &str| match self.space.as_deref() {
            Some(space) => docs.score_doc_exact_named(space, id, q_prepared, metric),
            None => docs.score_doc_exact(id, q_prepared, metric),
        };

        // RRF needs the complete vector branch, including ranks below the
        // requested final K. Match mmap's approximate window before raw I/O.
        let fusion_limit = fusion.then(|| {
            vector_stage1_k(
                candidate_k,
                rerank_exact && (local_lossless || self.docs_vec_entry.is_some()),
            )
            .min(self.vector_count)
        });
        let exact_rows =
            async |rows: Vec<(String, usize)>, dirty: &mut bool| -> Result<Vec<VectorHit>> {
                let mut scored = if local_lossless {
                    let cpu = timer.start(Rerank::Cpu);
                    let mut out = Vec::with_capacity(rows.len());
                    for (i, (id, _)) in rows.into_iter().enumerate() {
                        check_current_interrupt(i)?;
                        if let Some(s) = score_local(&id) {
                            out.push(VectorHit {
                                doc_id: id,
                                score: s,
                            });
                        }
                    }
                    drop(cpu);
                    if let Some(ref p) = profile {
                        p.add_reranked_exact(out.len() as u64);
                    }
                    out
                } else {
                    self.score_rows_timed(&rows, q_prepared, metric, routed, timer, Some(dirty))
                        .await?
                };
                scored.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| a.doc_id.cmp(&b.doc_id))
                });
                Ok(scored)
            };

        // =====================================================================
        // Step 1: Cost-guided ultra-selective filter fast-path -> skip ALL partitions,
        //         fetch ONLY the allowed rows directly from `docs_vec.bin` via Range!
        // =====================================================================
        let filtered = pred.filtered();
        let mut direct = None;
        if filtered
            && (!fusion || rerank_exact)
            && (local_lossless || self.docs_vec_entry.is_some())
        {
            let cutoff = if let Some(limit) = fusion_limit {
                direct_limit(&self.coarse.header, limit)
            } else {
                let direct_cutoff = crate::types::cost_guided_direct_row_cutoff(
                    self.coarse.header.num_vecs,
                    self.coarse.header.dim,
                    self.coarse.header.nlist,
                    !local_lossless,
                );
                if routed {
                    direct_cutoff.min(candidate_k)
                } else {
                    direct_cutoff
                }
            };
            if let Some(indices) = pred.direct_indices(kcol, cutoff) {
                let mut rows: Vec<(String, usize)> = Vec::with_capacity(indices.len());
                for (i, doc_idx) in indices.into_iter().enumerate() {
                    check_current_interrupt(i)?;
                    let vec_slot_opt = match slots_map {
                        None => Some(doc_idx as usize),
                        Some(m) => {
                            let s = m.doc_idx_to_slot[doc_idx as usize];
                            if s >= 0 {
                                Some(s as usize)
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(slot) = vec_slot_opt {
                        rows.push((kcol.doc_id(doc_idx).to_owned(), slot));
                    }
                }
                if rows.is_empty() {
                    if let Some(ref p) = profile {
                        p.add_partitions_pruned(self.coarse.header.nlist as u64);
                    }
                    return Ok((Vec::new(), wrote_cache));
                }

                if local_window.is_some_and(|limit| !rerank_exact || rows.len() > limit) {
                    let start = Instant::now();
                    direct = Some((self.direct_leaves(&rows).await?, rows.len()));
                    if let Some(ref p) = profile {
                        p.add_vec_part_io_us(start.elapsed().as_micros() as u64);
                    }
                } else {
                    if let Some(ref p) = profile {
                        p.add_partitions_pruned(self.coarse.header.nlist as u64);
                        if fusion || local_window.is_some() {
                            p.add_candidates_stage1(rows.len() as u64);
                        }
                    }
                    let mut scored = exact_rows(rows, &mut wrote_cache).await?;
                    if let Some(count) = direct_rows.take() {
                        *count = scored.len();
                    }
                    scored.truncate(candidate_k);
                    return Ok((scored, wrote_cache));
                }
            }
        }

        // =====================================================================
        // Step 2: Rank coarse centroids (1-level v1 or 2-level v2 L1->L2 Range),
        //         apply zero-FN Bloom pruning BEFORE Wave 1, and fetch ONLY missing leaves!
        // =====================================================================
        let t_coarse = Instant::now();
        let pq = self.coarse.prepare_query(q_vec)?;
        // A routed search always has a visibility predicate, just like
        // the materialized plan's mask, even without a user filter.
        let is_filtered = routed || filter.is_some() || filtered;
        let budget = if multiplier > 1
            && !is_filtered
            && !fusion
            && self.space.is_none()
            && rerank_exact
            && (local_lossless || self.docs_vec_entry.is_some())
            && matches!(pred, LazyPredicate::All | LazyPredicate::Overlay { .. })
        {
            ProbeBudget::low_dim(&self.coarse.header, nprobe, multiplier, candidate_k)
                .cap_fourth_wave(nprobe, probe_cap)
        } else {
            ProbeBudget::base(nprobe)
        };
        let nprobe = budget.nprobe;
        let local_scan = local_window.is_some() && budget.exact_rows.is_none();
        let stage1_limit = fusion_limit.or(budget.exact_rows).or(local_window);
        // The ordinary mmap path ranks all leaves without summary pruning.
        let filter_fn = filter
            .filter(|_| !local_scan)
            .map(|f| move |sum: &KrbqPartitionSummary| sum.may_match_filter(f, catalog, schema));
        let pred_ref: Option<&(dyn Fn(&KrbqPartitionSummary) -> bool + Sync)> = filter_fn
            .as_ref()
            .map(|f| f as &(dyn Fn(&KrbqPartitionSummary) -> bool + Sync));
        let (mut ranked, bloom_pruned) = self
            .resolve_ranked_leaves_async(
                &pq,
                is_filtered,
                pred_ref,
                routed || local_scan,
                budget,
                &mut wrote_cache,
            )
            .await?;
        if let Some((leaves, _)) = &direct {
            ranked.retain(|p| leaves.contains(&p.leaf_id));
            if ranked.len() != leaves.len() {
                return Err(KallimaError::CorruptArtifact(
                    "missing KRBQ direct leaves".into(),
                ));
            }
        }
        if let Some(ref p) = profile {
            p.add_vec_coarse_us(t_coarse.elapsed().as_micros() as u64);
        }
        if ranked.is_empty() {
            if let Some(ref p) = profile {
                p.add_partitions_pruned(bloom_pruned as u64);
            }
            return Ok((Vec::new(), wrote_cache));
        }

        let min_filtered_hits = if routed {
            top_k.saturating_mul(8).max(64)
        } else {
            fusion_limit.unwrap_or_else(|| top_k.saturating_mul(6).max(48))
        };
        // An older segment always checks newer IDs, even on an otherwise
        // unfiltered view. Never discard its Overlay when widening the prefix.
        let nprobe = if max_extra != 0
            && !is_filtered
            && !fusion
            && matches!(pred, LazyPredicate::All | LazyPredicate::Overlay { .. })
        {
            self.coarse
                .header
                .adaptive_nprobe(nprobe, ranked.len(), |i| ranked[i].c_base)
                .min(nprobe.saturating_add(max_extra))
        } else {
            nprobe
        };
        // Only the opt-in fourth-wave plan fixes the entire prefix across
        // the view in advance. Adaptive, filtered and direct probes still
        // need the original ranking at every wave boundary.
        let physical_order = self.storage.coalesce_s3_ranges();
        if physical_order
            && probe_cap == Some(nprobe)
            && multiplier == 4
            && budget.exact_rows.is_some()
            && !is_filtered
            && direct.is_none()
            && !self.coarse.is_hierarchical()
        {
            ranges::order_fixed_prefix(&self.storage, &mut ranked, nprobe, self.nprobe);
        }
        let mut ordinary = local_window
            .filter(|_| local_scan && direct.is_none())
            .map(|limit| local::LocalWaves {
                base: self.nprobe,
                target: nprobe,
                total: ranked.len(),
                minimum: limit.saturating_mul(8).max(64),
            });
        let mut waves = if direct.is_some() {
            ProbeWaves::expanded(ranked.len(), ranked.len(), self.nprobe)
        } else if budget.exact_rows.is_some() {
            ProbeWaves::expanded(nprobe, ranked.len(), self.nprobe)
        } else {
            ProbeWaves::new(
                nprobe,
                ranked.len(),
                is_filtered.then_some(min_filtered_hits),
            )
        };
        let mut candidates: Vec<RabitqCandidate> =
            Vec::with_capacity(top_k.saturating_mul(8).clamp(128, 8192));
        let mut probed = 0usize;
        let mut matched = 0usize;
        let mut scanned_docs = 0usize;

        let prefetched = match &pred {
            LazyPredicate::Visible(rows)
                if !fusion && !routed && !local_scan && slots_map.is_none() =>
            {
                let start = Instant::now();
                let batches = self
                    .sparse_batch(&ranked, rows, min_filtered_hits, &mut wrote_cache)
                    .await?;
                if let Some(ref p) = profile {
                    p.add_vec_part_io_us(start.elapsed().as_micros() as u64);
                }
                batches
            }
            _ => None,
        };
        while let Some(window) = match &mut ordinary {
            Some(local) => local.next(probed, matched, scanned_docs),
            None => waves.next(matched, scanned_docs),
        } {
            check_current_interrupt_now()?;
            probed = window.end;
            let wave = &ranked[window.clone()];
            let t_io = Instant::now();
            let fetched;
            let part_blobs =
                if let Some(blobs) = prefetched.as_ref().and_then(|v| v.blocks.get(window)) {
                    blobs
                } else {
                    fetched = self.fetch_partitions_batch(wave, &mut wrote_cache).await?;
                    &fetched
                };
            if let Some(ref p) = profile {
                p.add_vec_part_io_us(t_io.elapsed().as_micros() as u64);
            }

            let t_fs = Instant::now();
            for (item, bytes) in wave.iter().zip(part_blobs.iter()) {
                check_current_interrupt_now()?;
                let count = item.dir.count as usize;
                scanned_docs = scanned_docs.saturating_add(count);
                let prior = candidates.len();
                self.coarse.score_partition_prefix(
                    bytes,
                    count,
                    &pq,
                    item.c_base,
                    item.q_res_norm,
                    |vec_slot| {
                        let doc_idx = match slots_map {
                            None => vec_slot,
                            Some(m) => m.slot_to_doc_idx[vec_slot as usize],
                        };
                        pred.allows(kcol, doc_idx)
                    },
                    &mut candidates,
                )?;
                matched += candidates.len() - prior;
                // Bound retained candidates by the Stage 1 window plus one
                // partition. Probe expansion still sees all eligible rows.
                if let Some(limit) = stage1_limit {
                    if candidates.len() >= limit.saturating_mul(2) {
                        candidates.select_nth_unstable_by(limit, compare_candidates);
                        candidates.truncate(limit);
                    }
                }
            }
            if let Some(ref p) = profile {
                p.add_vec_fastscan_us(t_fs.elapsed().as_micros() as u64);
            }
        }

        drop(prefetched);
        if direct.is_some_and(|(_, count)| count != matched) {
            return Err(KallimaError::CorruptArtifact(
                "inconsistent KRBQ direct rows".into(),
            ));
        }
        if let Some(ref p) = profile {
            p.add_partitions_probed(probed as u64);
            p.add_partitions_pruned((bloom_pruned + ranked.len().saturating_sub(probed)) as u64);
            // As on mmap, report retained candidates for bounded windows.
            p.add_candidates_stage1(stage1_limit.map_or(matched, |k| k.min(matched)) as u64);
        }

        if candidates.is_empty() {
            return Ok((Vec::new(), wrote_cache));
        }

        // Only the ordinary primary remote reranker can defer sorting until
        // the cutoff is known. Keep all other branch budgets and orders.
        let partial_rerank = rerank_exact
            && !local_lossless
            && self.docs_vec_entry.is_some()
            && self.space.is_none()
            && stage1_limit.is_none()
            && !routed
            && !matches!(pred, LazyPredicate::Ids(_));
        if !partial_rerank {
            order_candidates(
                &mut candidates,
                stage1_limit.or_else(|| (routed || !rerank_exact).then_some(candidate_k)),
            );
        }
        let doc_idx = |slot: u32| match slots_map {
            None => slot,
            Some(m) => m.slot_to_doc_idx[slot as usize],
        };
        let slot_to_doc_id = |slot| kcol.doc_id(doc_idx(slot));

        // =====================================================================
        // Step 3: Optional Exact `f32` Rerank with RaBitQ Error-Bound Pruning
        // =====================================================================
        if !rerank_exact {
            let hits = candidates
                .into_iter()
                .take(candidate_k)
                .map(|c| VectorHit {
                    doc_id: slot_to_doc_id(c.vec_slot).to_owned(),
                    score: c.est_score,
                })
                .collect();
            return Ok((hits, wrote_cache));
        }

        if stage1_limit.is_some() && (local_lossless || self.docs_vec_entry.is_some()) {
            // Keep the complete bounded Stage 1 prefix for both RRF and
            // wider low-dimensional searches before exact scoring.
            let rows = candidates
                .into_iter()
                .map(|c| (slot_to_doc_id(c.vec_slot).to_owned(), c.vec_slot as usize))
                .collect();
            let mut scored = exact_rows(rows, &mut wrote_cache).await?;
            scored.truncate(candidate_k);
            return Ok((scored, wrote_cache));
        }

        // Subcase 3a: Local `docs_vec.bin` already mmap'd -> online error-bound pruning!
        if local_lossless {
            let cpu = timer.start(Rerank::Cpu);
            let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(candidate_k + 1);
            let mut reranked = 0u64;
            for (idx, cand) in candidates.iter().enumerate() {
                check_current_interrupt(idx)?;
                if heap.len() >= candidate_k {
                    if let Some(min_top) = heap.peek() {
                        if cand.upper_bound < min_top.score {
                            continue;
                        }
                    }
                }
                reranked += 1;
                let doc_id = slot_to_doc_id(cand.vec_slot);
                let exact = score_local(doc_id).unwrap_or(cand.est_score);
                push_top_k(&mut heap, candidate_k, exact, idx);
            }
            drop(cpu);
            if let Some(ref p) = profile {
                p.add_reranked_exact(reranked);
            }
            let hits = finalize_heap(heap, |idx| {
                slot_to_doc_id(candidates[idx].vec_slot).to_owned()
            });
            return Ok((hits, wrote_cache));
        }

        // Subcase 3b: Remote `Raw` `docs_vec.bin` -> error-bound prune + ONE coalesced row-Range batch!
        if self.docs_vec_entry.is_some() {
            let min_rerank = (top_k.saturating_mul(3)).max(24).min(candidates.len());
            // A 2-bit residual has a wider error interval. Extending the
            // ordinary prefix up to the error cutoff can double isolated
            // row GETs. On this opt-in codec, budget just that prefix for
            // the high-dimensional primary cosine path. Fusion, routed
            // reads and named spaces retain their own candidate windows.
            let bounded = partial_rerank && self.bounded_rerank(metric);
            let rerank_cap = if bounded {
                min_rerank
            } else if is_filtered {
                96.max(top_k.saturating_mul(6))
            } else {
                64.max(top_k.saturating_mul(4))
            };
            let max_rerank = (candidate_k.max(top_k.saturating_mul(6)))
                .min(rerank_cap)
                .min(candidates.len());
            let kth_lower = if bounded {
                // Every retained estimate will be rescored from f32.
                f32::NEG_INFINITY
            } else {
                kth_lower_bound(&candidates, top_k)
            };
            if partial_rerank {
                select_remote_rerank(&mut candidates, min_rerank, max_rerank, kth_lower);
            }
            // Keep the exact same local prefix, after applying visibility.
            // A TTL/validity restriction still uses the per-segment path.
            if let Some(out) = deferred.filter(|_| bounded && !filtered) {
                out.extend(candidates.iter().map(|c| RerankRow {
                    estimate: c.est_score,
                    lower: c.lower_bound,
                    upper: c.upper_bound,
                    slot: c.vec_slot,
                    doc_idx: doc_idx(c.vec_slot),
                }));
                return Ok((Vec::new(), wrote_cache));
            }
            let mut survivors: Vec<(String, usize)> =
                Vec::with_capacity(max_rerank.min(candidates.len()));
            for (idx, cand) in candidates.iter().enumerate() {
                if survivors.len() >= max_rerank {
                    break;
                }
                if partial_rerank || idx < min_rerank || cand.upper_bound >= kth_lower {
                    survivors.push((
                        slot_to_doc_id(cand.vec_slot).to_owned(),
                        cand.vec_slot as usize,
                    ));
                }
            }

            let mut exact_hits = self
                .score_rows_timed(
                    &survivors,
                    q_prepared,
                    metric,
                    routed,
                    timer,
                    Some(&mut wrote_cache),
                )
                .await?;
            exact_hits.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            exact_hits.truncate(candidate_k);
            return Ok((exact_hits, wrote_cache));
        }

        // Fallback if `docs_vec.bin` is missing/non-Raw: return Stage-1 RaBitQ scores.
        let hits = candidates
            .into_iter()
            .take(candidate_k)
            .map(|c| VectorHit {
                doc_id: slot_to_doc_id(c.vec_slot).to_owned(),
                score: c.est_score,
            })
            .collect();
        Ok((hits, wrote_cache))
    }

    /// Executes partition-level HTTP `Range` search + RaBitQ error-bound exact `f32` random-row
    /// reranking directly on dense vector slots (`doc_idx == vec_slot`), returning `(vec_slot, score)`
    /// pairs and per-query pruning telemetry without requiring a `docs.kcol` table.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_dense_slots_async(
        &self,
        q_vec: &[f32],
        q_prepared: &[f32],
        metric: DistanceMetric,
        top_k: usize,
        rerank_exact: bool,
        is_filtered: bool,
        slot_filter: impl Fn(u32) -> bool,
    ) -> Result<(Vec<(u32, f32)>, LazyRabitqQueryStats)> {
        self.search_dense_slots_with_summary_async(
            q_vec,
            q_prepared,
            metric,
            top_k,
            rerank_exact,
            is_filtered,
            None,
            slot_filter,
        )
        .await
    }

    /// Variant of [`LazyRabitqHandle::search_dense_slots_async`] supporting optional `KRBQ` Flag
    /// `1 << 3` partition summary pruning (both L1 and L2 for `KRBQ v2`) before Wave 1 fetches.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_dense_slots_with_summary_async(
        &self,
        q_vec: &[f32],
        q_prepared: &[f32],
        metric: DistanceMetric,
        top_k: usize,
        rerank_exact: bool,
        is_filtered: bool,
        summary_pred: Option<&(dyn Fn(&KrbqPartitionSummary) -> bool + Sync)>,
        slot_filter: impl Fn(u32) -> bool,
    ) -> Result<(Vec<(u32, f32)>, LazyRabitqQueryStats)> {
        check_current_interrupt_now()?;
        if q_vec.len() != self.coarse.header.dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.coarse.header.dim,
                actual: q_vec.len(),
            });
        }
        if top_k == 0 || self.coarse.header.num_vecs == 0 {
            return Ok((Vec::new(), LazyRabitqQueryStats::default()));
        }

        let pq = self.coarse.prepare_query(q_vec)?;
        let mut wrote_cache = false;
        let (ranked, bloom_pruned) = self
            .resolve_ranked_leaves_async(
                &pq,
                is_filtered,
                summary_pred,
                false,
                ProbeBudget::base(self.nprobe),
                &mut wrote_cache,
            )
            .await?;
        if ranked.is_empty() {
            return Ok((
                Vec::new(),
                LazyRabitqQueryStats {
                    partitions_probed: 0,
                    partitions_pruned_bloom: bloom_pruned,
                    stage1_candidates: 0,
                    exact_reranked: 0,
                },
            ));
        }

        let min_filtered_hits = if is_filtered {
            (top_k.saturating_mul(6)).max(48)
        } else {
            0
        };
        let mut candidates: Vec<RabitqCandidate> = Vec::with_capacity((top_k * 8).max(128));
        let mut probed = 0usize;
        let first_wave = self.nprobe.min(ranked.len());
        let mut target_probes = first_wave;
        let mut wave_size = first_wave;
        let mut scanned_docs = 0usize;

        while probed < ranked.len() {
            check_current_interrupt_now()?;
            let end = (probed + wave_size).min(ranked.len());
            let wave = &ranked[probed..end];
            let part_blobs = self.fetch_partitions_batch(wave, &mut wrote_cache).await?;
            for (item, bytes) in wave.iter().zip(part_blobs.iter()) {
                let count = item.dir.count as usize;
                scanned_docs = scanned_docs.saturating_add(count);
                self.coarse.score_partition_bytes(
                    bytes,
                    count,
                    &pq,
                    item.c_base,
                    item.q_res_norm,
                    &slot_filter,
                    &mut candidates,
                )?;
            }
            probed = end;
            if !is_filtered {
                break;
            }
            if probed == first_wave {
                target_probes = adaptive_filtered_target_probes(
                    self.nprobe,
                    ranked.len(),
                    candidates.len(),
                    scanned_docs,
                );
            }
            if probed >= target_probes && candidates.len() >= min_filtered_hits {
                break;
            }
            let remaining = ranked.len().saturating_sub(probed);
            if remaining == 0 {
                break;
            }
            wave_size = if probed < target_probes {
                (target_probes - probed).min(remaining)
            } else {
                (wave_size * 2).min(remaining)
            };
        }

        let stage1_candidates = candidates.len();
        if candidates.is_empty() {
            return Ok((
                Vec::new(),
                LazyRabitqQueryStats {
                    partitions_probed: probed,
                    partitions_pruned_bloom: bloom_pruned,
                    stage1_candidates: 0,
                    exact_reranked: 0,
                },
            ));
        }

        let approx_only = !rerank_exact || self.docs_vec_entry.is_none();
        order_candidates(&mut candidates, approx_only.then_some(top_k));

        if approx_only {
            let out = candidates
                .into_iter()
                .take(top_k)
                .map(|c| (c.vec_slot, c.est_score))
                .collect();
            return Ok((
                out,
                LazyRabitqQueryStats {
                    partitions_probed: probed,
                    partitions_pruned_bloom: bloom_pruned,
                    stage1_candidates,
                    exact_reranked: 0,
                },
            ));
        }

        let kth_lower = kth_lower_bound(&candidates, top_k);

        let min_rerank = (top_k.saturating_mul(3)).max(24).min(candidates.len());
        let rerank_cap = if is_filtered {
            96.max(top_k.saturating_mul(6))
        } else {
            64.max(top_k.saturating_mul(4))
        };
        let max_rerank = (top_k.saturating_mul(if is_filtered { 8 } else { 6 }))
            .min(rerank_cap)
            .min(candidates.len());

        let mut survivors: Vec<(String, usize)> = Vec::with_capacity(max_rerank);
        for (idx, cand) in candidates.iter().enumerate() {
            if survivors.len() >= max_rerank {
                break;
            }
            if idx < min_rerank || cand.upper_bound >= kth_lower {
                survivors.push((cand.vec_slot.to_string(), cand.vec_slot as usize));
            }
        }
        let exact_reranked = survivors.len();

        let exact_hits = self
            .score_rows_via_range(&survivors, q_prepared, metric, false)
            .await?;
        let mut out: Vec<(u32, f32)> = Vec::with_capacity(exact_hits.len());
        for hit in exact_hits {
            if let Ok(slot) = hit.doc_id.parse::<u32>() {
                out.push((slot, hit.score));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(top_k);
        Ok((
            out,
            LazyRabitqQueryStats {
                partitions_probed: probed,
                partitions_pruned_bloom: bloom_pruned,
                stage1_candidates,
                exact_reranked,
            },
        ))
    }

    /// Loads leaf partitions from (1) scan-resistant RAM [`SegmentedBlockCache`], (2) local NVMe
    /// disk `partitions/p_{id:05}.bin`, and (3) fetches ONLY missing partitions via
    /// `StorageClient::get_ranges_coalesced`. Works seamlessly for both `KRBQ v1` and `KRBQ v2`.
    async fn fetch_partitions_batch(
        &self,
        wave: &[RankedLeafPartition],
        wrote_cache: &mut bool,
    ) -> Result<Vec<Bytes>> {
        self.fetch_partition_prefixes(wave, None, wrote_cache).await
    }

    async fn fetch_partition_prefixes(
        &self,
        wave: &[RankedLeafPartition],
        lengths: Option<&[usize]>,
        wrote_cache: &mut bool,
    ) -> Result<Vec<Bytes>> {
        let parts_dir = self
            .seg_dir
            .join(partitions_cache_dir_for(self.space.as_deref()));
        let seg_key_str = self.seg_key.as_ref();
        let make_block_key = |pid: usize| match self.space.as_deref() {
            None => BlockCacheKey::new(seg_key_str, format!("p_{pid:05}")),
            Some(s) => BlockCacheKey::new(seg_key_str, format!("{s}/p_{pid:05}")),
        };
        let make_prefix_key = |pid| {
            let mut key = make_block_key(pid);
            key.block_id.push_str(".prefix");
            key
        };
        let bypass = current_bypass_cache();
        let profile = current_profile();
        let mut results: Vec<Option<Bytes>> = vec![None; wave.len()];
        let mut missing: Vec<(usize, usize, Range<u64>)> = Vec::new();
        let mut cache_hits = 0u64;

        for (i, item) in wave.iter().enumerate() {
            let pid = item.leaf_id;
            let dir = item.dir;
            let block_key = make_block_key(pid);
            if let Some(ref bc) = self.block_cache {
                if let Some(bytes) = bc.get_leased(&block_key, bypass) {
                    if bytes.len() == dir.byte_len as usize {
                        results[i] = Some(bytes);
                        cache_hits += 1;
                        continue;
                    }
                }
            }
            // Check both memory tiers before touching the filesystem.
            // Full partitions take precedence within each tier. A wider
            // query replaces a short hit with a full read, never a second
            // filter-specific prefix.
            let full = dir.byte_len as usize;
            let mut need = lengths.map_or(full, |v| v[i]);
            let mut disk_prefix = None;
            if need < full {
                let key = make_prefix_key(pid);
                if let Some(bytes) = self
                    .block_cache
                    .as_ref()
                    .and_then(|bc| bc.get_leased(&key, bypass))
                {
                    if (need..full).contains(&bytes.len()) {
                        results[i] = Some(bytes);
                        cache_hits += 1;
                        continue;
                    }
                    need = full;
                } else {
                    disk_prefix = Some(key);
                }
            }
            let p_path = partition_cache_path(&parts_dir, pid);
            if let Some(bytes) = self.disk_block(block_key, bypass, &p_path, full, full)? {
                results[i] = Some(bytes);
                cache_hits += 1;
                continue;
            }
            if let Some(key) = disk_prefix {
                let disk = p_path.with_extension("prefix");
                if let Some(bytes) = self.disk_block(key, bypass, &disk, 1, full - 1)? {
                    if bytes.len() >= need {
                        results[i] = Some(bytes);
                        cache_hits += 1;
                        continue;
                    }
                    need = full;
                }
            }
            let start = self.vec_entry.offset.saturating_add(dir.offset);
            let end = start.saturating_add(need as u64);
            missing.push((i, pid, start..end));
        }

        if let Some(ref p) = profile {
            p.add_partitions_cache_hit(cache_hits);
            p.add_partitions_fetched(missing.len() as u64);
        }

        if !missing.is_empty() {
            let ranges: Vec<Range<u64>> = missing.iter().map(|(_, _, r)| r.clone()).collect();
            let plan = if lengths.is_none() && self.storage.coalesce_s3_ranges() {
                ranges::plan(&self.storage, &ranges)
            } else {
                None
            };
            check_current_interrupt_now()?;
            missing.sort_unstable_by_key(|(_, _, r)| r.start);
            let writes = missing
                .iter()
                .map(|(slot, pid, range)| {
                    let mut path = partition_cache_path(&parts_dir, *pid);
                    let len = range.end - range.start;
                    if len != u64::from(wave[*slot].dir.byte_len) {
                        path.set_extension("prefix");
                    }
                    BlockWrite::prepare(self.disk.as_ref(), path, len, bypass)
                })
                .collect::<Vec<_>>();
            let spans = if let Some(ref plan) = plan {
                self.storage
                    .get_ranges_exact(&self.seg_key, &plan.spans, current_io_priority())
                    .await?
            } else {
                self.storage
                    .get_ranges_coalesced(&self.seg_key, &ranges, current_io_priority())
                    .await?
            };
            check_current_interrupt_now()?;
            // Reject a short batch before publishing any partial cache entry.
            if spans.iter().any(|s| {
                s.data
                    .as_ref()
                    .is_none_or(|b| b.len() as u64 != s.span.end - s.span.start)
            }) {
                return Err(KallimaError::CorruptArtifact(
                    "missing or truncated KRBQ partition range".into(),
                ));
            }
            if let Some(p) = &profile {
                // Validated directory entries are disjoint even when the
                // logical order no longer follows physical offsets.
                let requested: u64 = ranges.iter().map(|r| r.end - r.start).sum();
                let received: u64 = spans.iter().map(|s| s.span.end - s.span.start).sum();
                let extra = plan.as_ref().map_or(0, |plan| plan.extra);
                p.record_ivf_gaps(
                    received.saturating_sub(requested).saturating_sub(extra),
                    extra,
                );
            }
            // Consume sorted spans once. Release each transport buffer as
            // soon as all of its leaves are installed instead of retaining
            // a second copy of the whole wave until the end of the batch.
            let mut spans = spans.into_iter().peekable();
            for ((slot_i, pid, range), write) in missing.into_iter().zip(writes) {
                while spans.peek().is_some_and(|f| f.span.end <= range.start) {
                    spans.next();
                }
                let span = spans
                    .peek()
                    .filter(|f| range.start >= f.span.start && range.end <= f.span.end)
                    .ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing coalesced range for KRBQ partition {pid} in {}",
                            self.seg_key
                        ))
                    })?;
                let buf = span.data.as_ref().ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing KRBQ partition {pid} bytes in {}",
                        self.seg_key
                    ))
                })?;
                let s = (range.start - span.span.start) as usize;
                let e = (range.end - span.span.start) as usize;
                if e > buf.len() {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "truncated range response for KRBQ partition {pid}"
                    )));
                }
                let slice = &buf[s..e];
                let key = if slice.len() == wave[slot_i].dir.byte_len as usize {
                    make_block_key(pid)
                } else {
                    make_prefix_key(pid)
                };
                let shared = SegmentedBlockCache::copy_block(
                    self.block_cache.as_deref(),
                    key,
                    bypass,
                    slice,
                )?;
                *wrote_cache |= write.is_some_and(|w| w.save(&self.storage, slice));
                results[slot_i] = Some(shared);
            }
        }

        let mut out = Vec::with_capacity(wave.len());
        for opt in results {
            out.push(opt.unwrap_or_default());
        }
        Ok(out)
    }

    /// Fetches exact `f32` vector rows for `rows: &[(doc_id, vec_slot)]` from `Raw` `docs_vec.bin`
    /// via a single coalesced parallel HTTP `Range` call and scores them via SIMD.
    async fn score_rows_via_range(
        &self,
        rows: &[(String, usize)],
        q_prepared: &[f32],
        metric: DistanceMetric,
        routed: bool,
    ) -> Result<Vec<VectorHit>> {
        self.score_rows_timed(
            rows,
            q_prepared,
            metric,
            routed,
            &LazyQueryTimer::new(current_profile()),
            None,
        )
        .await
    }

    pub(crate) fn bounded_rerank(&self, metric: DistanceMetric) -> bool {
        self.space.is_none()
            && self.docs_vec_entry.is_some()
            && self.coarse.header.bits == RabitqBits::Bits2
            && self.coarse.header.version == KRBQ_VERSION
            && self.vector_dim >= 1024
            && metric == DistanceMetric::Cosine
    }

    /// Resume the ordinary row cache, coalescing and exact scoring path.
    pub(crate) async fn score_deferred(
        &self,
        docs: &MmapDocStore,
        rows: &[(usize, RerankRow)],
        prepared: &[f32],
        timer: &LazyQueryTimer,
    ) -> Result<(Vec<VectorHit>, bool)> {
        let kcol = docs.kcol().ok_or_else(|| {
            KallimaError::CorruptArtifact("missing docs.kcol for IVF rerank".into())
        })?;
        let mut ids = Vec::with_capacity(rows.len());
        for (i, (_, row)) in rows.iter().enumerate() {
            check_current_interrupt(i)?;
            ids.push((kcol.doc_id(row.doc_idx).to_owned(), row.slot as usize));
        }
        let mut dirty = false;
        let hits = self
            .score_rows_timed(
                &ids,
                prepared,
                DistanceMetric::Cosine,
                false,
                timer,
                Some(&mut dirty),
            )
            .await?;
        Ok((hits, dirty))
    }

    async fn score_rows_timed(
        &self,
        rows: &[(String, usize)],
        q_prepared: &[f32],
        metric: DistanceMetric,
        routed: bool,
        timer: &LazyQueryTimer,
        mut dirty: Option<&mut bool>,
    ) -> Result<Vec<VectorHit>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ref dv_entry) = self.docs_vec_entry else {
            return Err(KallimaError::CorruptArtifact(
                "missing Raw docs_vec.bin entry for row-range rerank".into(),
            ));
        };

        if q_prepared.len() != self.vector_dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.vector_dim,
                actual: q_prepared.len(),
            });
        }

        enum Row {
            Hit(Bytes),
            Miss(Range<u64>, Option<BlockCacheKey>),
        }

        // The physical object and absolute range identify the same bytes across
        // query paths, but separate generations and named vector columns.
        let row_bytes = self.vector_dim * 4;
        let cache = self
            .block_cache
            .as_deref()
            .filter(|bc| self.vector_dim >= 64 && bc.can_hold(row_bytes as u64));
        let bypass = current_bypass_cache();
        // Never create a directory full of one-use files for broad exact scans.
        let disk = cache.and_then(|bc| bc.row_policy.as_ref()).filter(|_| {
            !bypass
                && !routed
                && dirty.is_some()
                && rows.len() <= 256
                && self.storage.key_provider().is_none()
        });
        let mut promote = Vec::new();
        let mut plan = Vec::with_capacity(rows.len());
        let mut missing = Vec::new();
        let mut seen = HashSet::with_capacity(rows.len());
        for (i, (doc_id, slot)) in rows.iter().enumerate() {
            check_current_interrupt(i)?;
            if *slot >= self.vector_count || !seen.insert(doc_id.as_str()) {
                return Err(KallimaError::CorruptArtifact(
                    "out-of-bounds or duplicate vector row in rerank".into(),
                ));
            }
            let range =
                docs_vec_row_byte_range(dv_entry.offset, self.doc_count, self.vector_dim, *slot);
            let key = if let Some(bc) = cache {
                let key = BlockCacheKey::new(
                    self.seg_key.as_ref(),
                    format!("rerank/{}-{}", range.start, range.end),
                );
                if let Some(bytes) = bc.get_leased(&key, bypass) {
                    if bytes.len() != row_bytes {
                        return Err(KallimaError::CorruptArtifact(
                            "invalid cached vector row length".into(),
                        ));
                    }
                    if disk.is_some_and(|d| d.repeated) {
                        promote.push((key, bytes.clone()));
                    }
                    plan.push(Row::Hit(bytes));
                    continue;
                }
                if let Some(disk) = disk {
                    let _io = timer.start(Rerank::Io);
                    if let Some(raw) = disk.load(self, bc, &key, row_bytes)? {
                        plan.push(Row::Hit(raw));
                        continue;
                    }
                }
                Some(key)
            } else {
                None
            };
            missing.push(range.clone());
            plan.push(Row::Miss(range, key));
        }
        drop(seen);

        // Preserve the tiny Row plan on broad scans. At most 256 optional
        // exact rows hold permits, in the same order as validated fills.
        let writes = disk.filter(|d| !d.repeated).map(|d| {
            plan.iter()
                .filter_map(|row| match row {
                    Row::Miss(_, Some(key)) => Some(d.prepare(self, key, row_bytes)),
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        let spans = if missing.is_empty() {
            Vec::new()
        } else {
            let _io = timer.start(Rerank::Io);
            self.storage
                .get_ranges_coalesced(&self.seg_key, &missing, current_io_priority())
                .await?
        };

        let cpu = timer.start(Rerank::Cpu);
        let mut hits = Vec::with_capacity(rows.len());
        let mut scratch = Vec::new();
        let mut fills = Vec::new();
        for (i, ((doc_id, _), row)) in rows.iter().zip(plan).enumerate() {
            check_current_interrupt(i)?;
            let raw_bytes = match row {
                Row::Hit(ref bytes) => bytes.as_ref(),
                Row::Miss(range, key) => {
                    let idx = spans.partition_point(|span| span.span.end <= range.start);
                    let span = spans
                        .get(idx)
                        .filter(|s| s.span.start <= range.start && s.span.end >= range.end)
                        .ok_or_else(|| {
                            KallimaError::CorruptArtifact("missing vector row range".into())
                        })?;
                    let start = (range.start - span.span.start) as usize;
                    let end = (range.end - span.span.start) as usize;
                    let raw = span
                        .data
                        .as_ref()
                        .filter(|b| b.len() as u64 == span.span.end - span.span.start)
                        .and_then(|b| b.get(start..end))
                        .ok_or_else(|| {
                            KallimaError::CorruptArtifact("missing or truncated vector row".into())
                        })?;
                    // The routed scorer already checks finiteness during decoding.
                    if !routed
                        && raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .any(|b| !f32::from_le_bytes(*b).is_finite())
                    {
                        return Err(KallimaError::CorruptArtifact(
                            "non-finite vector row in rerank".into(),
                        ));
                    }
                    if let Some(key) = key {
                        fills.push((key, raw));
                    }
                    raw
                }
            };
            let score = match metric {
                DistanceMetric::Cosine if routed => {
                    crate::cache::delta::score_routed_row(q_prepared, raw_bytes, &mut scratch)?
                }
                DistanceMetric::Cosine => {
                    crate::simd::cosine_unit_q_f32_bytes(q_prepared, raw_bytes)
                }
                DistanceMetric::Dot => crate::simd::dot_f32_bytes(q_prepared, raw_bytes),
                DistanceMetric::L2 => -crate::simd::l2_sq_f32_bytes(q_prepared, raw_bytes),
            };
            hits.push(VectorHit {
                doc_id: doc_id.clone(),
                score,
            });
        }
        // Do not publish a partial fill if another row in the response was corrupt.
        drop(cpu);
        if let (Some(disk), Some(wrote)) = (disk, dirty.take()) {
            let _io = timer.start(Rerank::Io);
            if disk.repeated {
                for (key, row) in promote {
                    if let Some(write) = disk.prepare(self, &key, row.len()) {
                        *wrote |= write.save(self, &row);
                    }
                }
            } else if let Some(writes) = writes {
                for ((_, row), write) in fills.iter().zip(writes) {
                    *wrote |= write.is_some_and(|w| w.save(self, row));
                }
            }
        }
        if let Some(bc) = cache {
            for (key, raw) in fills {
                bc.insert_row(key, raw, bypass);
            }
        }
        if let Some(ref p) = timer.profile {
            p.add_reranked_exact(hits.len() as u64);
        }
        Ok(hits)
    }
}

#[inline]
fn partition_cache_path(parts_dir: &Path, pid: usize) -> PathBuf {
    parts_dir.join(format!("p_{pid:05}.bin"))
}

fn write_atomic_file(storage: &StorageClient, target: &Path, bytes: &[u8]) -> Result<()> {
    if target.exists() {
        return Ok(());
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("part");
    let tmp = target.with_file_name(format!(".tmp_{name}_{}", Ulid::new()));
    fs::write(&tmp, bytes)?;
    if let Err(e) = storage.check_cache_rename(target) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    match fs::rename(&tmp, target) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            if target.exists() {
                Ok(())
            } else {
                Err(KallimaError::Io(e))
            }
        }
    }
}

fn parse_vec_slots_mapping(
    raw: &[u8],
    expected_docs: usize,
    expected_vecs: usize,
    expected_dim: usize,
) -> Result<VecSlotsMapping> {
    if raw.len() < DOCS_VEC_HEADER_SIZE || &raw[0..4] != DOCS_VEC_MAGIC {
        return Err(KallimaError::CorruptArtifact(
            "invalid docs_vec.bin magic in slots header".into(),
        ));
    }
    let num_docs = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let num_vecs = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    if raw[4..8] != 1u32.to_le_bytes()
        || raw[8..12] != (expected_dim as u32).to_le_bytes()
        || num_vecs > num_docs
    {
        return Err(KallimaError::CorruptArtifact(
            "invalid vector sidecar version, dimension or count".into(),
        ));
    }
    if num_docs != expected_docs || num_vecs != expected_vecs {
        return Err(KallimaError::CorruptArtifact(format!(
            "docs_vec.bin header counts mismatch: got ({num_docs}, {num_vecs}), expected ({expected_docs}, {expected_vecs})"
        )));
    }
    let slots_end = DOCS_VEC_HEADER_SIZE + num_docs * 4;
    if raw.len() < slots_end {
        return Err(KallimaError::CorruptArtifact(
            "truncated docs_vec.bin slots array".into(),
        ));
    }
    let mut doc_idx_to_slot = Vec::with_capacity(num_docs);
    let mut slot_to_doc_idx = vec![u32::MAX; num_vecs];
    for doc_idx in 0..num_docs {
        let off = DOCS_VEC_HEADER_SIZE + doc_idx * 4;
        let slot = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        if slot < -1 {
            return Err(KallimaError::CorruptArtifact(
                "invalid absent vector slot".into(),
            ));
        }
        doc_idx_to_slot.push(slot);
        if slot >= 0 {
            let s = slot as usize;
            if s >= num_vecs || slot_to_doc_idx[s] != u32::MAX {
                return Err(KallimaError::CorruptArtifact(
                    "duplicate or out-of-bounds docs_vec.bin slot".into(),
                ));
            }
            slot_to_doc_idx[s] = doc_idx as u32;
        }
    }
    if slot_to_doc_idx.contains(&u32::MAX) {
        return Err(KallimaError::CorruptArtifact("missing vector slot".into()));
    }
    Ok(VecSlotsMapping {
        slot_to_doc_idx,
        doc_idx_to_slot,
    })
}

#[cfg(test)]
mod row_tests;

#[cfg(test)]
#[tokio::test]
async fn slots_reject_and_retry_then_stay_charged_once_until_final_drop() -> Result<()> {
    let mut fixture = row_tests::Fixture::new(16)?;
    let handle = fixture.add_space(None, 1.)?;
    fixture.put(&handle.seg_key, &fixture.bytes).await?;
    let memory = handle.block_cache.as_ref().unwrap().memory().clone();
    let coarse = memory.used_bytes();
    assert!(coarse > 0);
    memory.inject_oom_after(0);
    let mut wrote = false;
    assert!(matches!(
        handle.ensure_slots_map(&mut wrote, true).await,
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert!(handle.slots_map.get().is_none());
    assert_eq!(memory.used_bytes(), coarse);
    let retained = (handle.doc_count + handle.vector_count) as u64 * 4;
    let mut other_wrote = false;
    let (a, b) = tokio::join!(
        handle.ensure_slots_map(&mut wrote, true),
        handle.ensure_slots_map(&mut other_wrote, true),
    );
    assert!(std::ptr::eq(a?.unwrap(), b?.unwrap()));
    assert_eq!(memory.used_bytes(), coarse + retained);
    drop(handle);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[cfg(test)]
mod krbq_ids {
    use super::*;
    use crate::index::vector::ivf_rabitq::IvfRabitqVectorReader;
    use crate::storage::kseg::{
        extract_kseg_v2_entry_atomic, parse_kseg_v2_footer, parse_kseg_v2_trailer,
        VEC_ARTIFACT_FILE,
    };

    #[test]
    fn partial_candidate_selection_matches_full_sort_and_preserves_rerank_bounds() {
        let scores = [0.5, -0.0, 0.0, -0.25, 0.5];
        let input: Vec<_> = (0..513)
            .rev()
            .map(|i| {
                let est = scores[i % scores.len()];
                RabitqCandidate {
                    vec_slot: i as u32,
                    est_score: est,
                    lower_bound: est - (i % 7) as f32 / 16.0,
                    upper_bound: if i == 3 { 1.0 } else { est + 0.25 },
                }
            })
            .collect();
        let mut expected = input.clone();
        expected.sort_by(|a, b| {
            b.est_score
                .total_cmp(&a.est_score)
                .then(a.vec_slot.cmp(&b.vec_slot))
        });
        let mut bounds: Vec<_> = input.iter().map(|c| c.lower_bound).collect();
        bounds.sort_by(|a, b| b.total_cmp(a));
        for k in [0, 1, 10, 64, 300, 512, 513, 1024] {
            let mut actual = input.clone();
            order_candidates(&mut actual, Some(k));
            let key = |c: &RabitqCandidate| (c.vec_slot, c.est_score.to_bits());
            assert!(actual.iter().map(key).eq(expected.iter().take(k).map(key)));
            assert_eq!(
                kth_lower_bound(&input, k).to_bits(),
                bounds[k.clamp(1, bounds.len()) - 1].to_bits()
            );
        }
        let mut adaptive = input;
        order_candidates(&mut adaptive, None);
        let cutoff = kth_lower_bound(&adaptive, 10);
        assert_eq!(adaptive.len(), expected.len());
        assert!(adaptive
            .iter()
            .skip(64)
            .any(|c| c.vec_slot == 3 && c.upper_bound >= cutoff));
    }

    #[test]
    fn remote_rerank_matches_sorted_scan_before_applying_the_cap() {
        // Ties cross both the floor and the cap. At K=10 the two lowest
        // estimates qualify by equality and by strict inequality respectively.
        let samples: Vec<_> = (0..513u32)
            .rev()
            .map(|slot| {
                let est = match slot {
                    0..=9 => 2.0,
                    10..=159 => 1.0,
                    511.. => -1.0,
                    v if v.is_multiple_of(2) => 0.0,
                    _ => -0.0,
                };
                RabitqCandidate {
                    vec_slot: slot,
                    est_score: est,
                    lower_bound: match slot {
                        511 => -4.0,
                        512 => -5.0,
                        10..=159 => est - (slot % 7) as f32 / 8.0,
                        _ => est,
                    },
                    upper_bound: match slot {
                        511 => 2.0,
                        512 => 3.0,
                        10..=159 => est + (slot % 7) as f32 / 8.0,
                        _ => est,
                    },
                }
            })
            .collect();
        for len in [1usize, 23, 24, 30, 31, 63, 64, 65, 513] {
            let input = &samples[samples.len() - len..];
            let mut sorted = input.to_vec();
            sorted.sort_by(|a, b| {
                b.est_score
                    .total_cmp(&a.est_score)
                    .then_with(|| a.vec_slot.cmp(&b.vec_slot))
            });
            let mut lower: Vec<_> = input.iter().map(|row| row.lower_bound).collect();
            lower.sort_by(|a, b| b.total_cmp(a));
            for k in [1usize, 10, 11, 64, 200, 1024] {
                let kth = lower[k.min(len) - 1];
                for (floor, cap) in [
                    (30usize, 64usize),
                    (24, 12),
                    (24, 24),
                    (24, 96),
                    (0, 200),
                    (72, 512),
                ] {
                    // Reference: scan in full order until enough rows survive.
                    let mut want = Vec::new();
                    for (index, row) in sorted.iter().enumerate() {
                        if want.len() == cap {
                            break;
                        }
                        if index < floor || row.upper_bound >= kth {
                            want.push(row.vec_slot);
                        }
                    }
                    let mut got = input.to_vec();
                    let cutoff = kth_lower_bound(&got, k);
                    assert_eq!(cutoff.to_bits(), kth.to_bits());
                    select_remote_rerank(&mut got, floor.min(len), cap.min(len), cutoff);
                    let slots: Vec<_> = got.iter().map(|row| row.vec_slot).collect();
                    assert_eq!(slots, want, "n={len}, k={k}, floor={floor}, cap={cap}");
                    if len == 513 && k == 10 && floor == 30 {
                        assert_eq!(slots[30..], [511, 512]);
                    }
                }
            }
        }
    }

    #[test]
    fn row_map_rejects_inconsistent_vector_sidecars() {
        let mut raw = DOCS_VEC_MAGIC.to_vec();
        for n in [1i32, 128, 3, 2, 0, -1, 1] {
            raw.extend_from_slice(&n.to_le_bytes());
        }
        let parse = |data: &[u8]| parse_vec_slots_mapping(data, 3, 2, 128);
        assert_eq!(parse(&raw).unwrap().slot_to_doc_idx, [0, 2]);
        for (offset, val) in [
            (4, 2i32),
            (8, 64),
            (12, 2),
            (16, 1),
            (20, -1),
            (24, -2),
            (28, 0),
            (28, 2),
        ] {
            let mut bad = raw.clone();
            bad[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
            assert!(parse(&bad).is_err());
        }
        assert!(parse(&raw[..raw.len() - 1]).is_err());
    }

    #[tokio::test]
    async fn krbq_frozen_legacy_and_wide_remote_ranges() {
        for version in [1, 2] {
            let name = format!("krbq_v{version}");
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/golden")
                .join(&name)
                .join("ns")
                .join(format!("golden_{name}"))
                .join("segments");
            let segment = fs::read_dir(root)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .find(|p| p.extension().is_some_and(|ext| ext == "kseg"))
                .unwrap();
            let raw = fs::read(segment).unwrap();
            let (off, len, crc) = parse_kseg_v2_trailer(&raw).unwrap();
            let footer =
                parse_kseg_v2_footer(&raw[off as usize..off as usize + len as usize], crc).unwrap();
            let entry = footer.entry(VEC_ARTIFACT_FILE).unwrap();
            let temp = tempfile::tempdir().unwrap();
            extract_kseg_v2_entry_atomic(
                entry,
                &raw[entry.offset as usize..entry.end() as usize],
                temp.path(),
            )
            .unwrap();
            let path = temp.path().join(VEC_ARTIFACT_FILE);
            let old = IvfRabitqVectorReader::open(&path, 0.16).unwrap();
            let h = old.coarse().header;
            assert_eq!(h.version, version);
            let data = fs::read(path).unwrap();
            let table = h.doc_ids_off as usize;
            let end = table + (h.num_vecs + 1) * 4;
            let mut wide = data[..table].to_vec();
            wide[4..6].copy_from_slice(&3u16.to_le_bytes());
            for item in data[table..end].as_chunks::<4>().0 {
                wide.extend_from_slice(item);
                wide.extend_from_slice(&[0; 4]);
            }
            wide.extend_from_slice(&data[end..]);

            let store =
                Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory).unwrap());
            let key = ObjPath::from("ns/check/segments/index.kseg");
            let mut spec = entry.clone();
            spec.raw_len = wide.len() as u64;
            spec.compressed_len = spec.raw_len;
            spec.encoding = EntryEncoding::Raw;
            spec.offset = 0;
            let mut corrupt = wide.clone();
            corrupt[table + 8..table + 16].fill(255);
            store.put_overwrite(&key, corrupt.into()).await.unwrap();
            let cache = temp.path().join("cache");
            assert!(ensure_krbq_coarse_header(&store, &key, &spec, &cache)
                .await
                .is_err());
            store.put_overwrite(&key, wide.into()).await.unwrap();
            for warm in [false, true] {
                let (coarse, cached) = ensure_krbq_coarse_header(&store, &key, &spec, &cache)
                    .await
                    .unwrap();
                assert_eq!(cached, warm);
                assert_eq!(coarse.header.version, 3);
                assert_eq!(coarse.is_hierarchical(), version == 2);
                assert_eq!(
                    fs::metadata(cache.join(VEC_HEADER_CACHE_FILE))
                        .unwrap()
                        .len(),
                    h.coarse_prefix_bytes() as u64
                );
            }
            let lazy = LazyRabitqHandle::open_from_cached_header(
                cache.clone(),
                key.clone(),
                store.clone(),
                spec.clone(),
                None,
                h.num_vecs,
                h.num_vecs,
                h.dim,
            )
            .unwrap();
            let q = vec![1.; h.dim];
            let (hits, _) = lazy
                .search_dense_slots_async(&q, &q, h.metric, 3, false, false, |_| true)
                .await
                .unwrap();
            assert_eq!(hits.len(), 3);
            spec.offset = u64::MAX;
            assert!(ensure_krbq_coarse_header(&store, &key, &spec, &cache)
                .await
                .is_err());
            spec.offset = 0;
            spec.raw_len = h.doc_ids_off;
            spec.compressed_len = spec.raw_len;
            assert!(ensure_krbq_coarse_header(&store, &key, &spec, &cache)
                .await
                .is_err());
        }
    }
}
