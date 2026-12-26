//! Layer 2 Pure-Rust `ivf-rabitq-v1` Vector Backend:
//! - Deterministic 2-round FWHT orthogonal rotation (`0` bytes of rotation matrix)
//! - Extended 4-bit and 2-bit RaBitQ FastScan (`AVX2 _mm256_shuffle_epi8` / `NEON vqtbl1q_u8` / scalar parity)
//!   with optional 1-bit `u64` POPCNT 32x ultra-compact mode (`ivf-rabitq-1bit-v1`)
//! - Self-describing partition-addressable `KRBQ` v1/v2/v3 binary layout so Layer 3 can fetch ONLY
//!   `[Header + f16 Centroids + Partition Directory]` + `nprobe` hit partitions via HTTP `Range`
//! - 3-pass 2C2G out-of-core streaming builder (`VectorBackend::build_streaming`) with bounded
//!   per-partition disk spill buffers.

mod clustered;
pub(crate) mod fusion;

use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use half::f16;
use memmap2::Mmap;
use ulid::Ulid;

use super::build_disk;
use crate::error::{KallimaError, Result};
use crate::index::build_disk::DiskMeter;
use crate::index::spi::{
    canonical_attr_value_tags, BuildBudget, BuildDiskBudget, DocIdPredicate, IndexArtifact,
    VectorBackend, VectorFilterSummaryRecord, VectorReader,
};
use crate::index::vector::flat::{
    finalize_heap, le_f32, le_u32, le_u64, prepare_vec, push_top_k, HeapItem,
};
use crate::schema::{ColumnCatalog, NamespaceSchema};
use crate::simd::{
    dot_f16_bytes, dot_f32, fwht_padded_dim, fwht_rotate_f32, l2_sq_f32, norm_sq_f32,
    rabitq1_dot_u64, rabitq4_lut_scan_block16, rabitq_build_lut4,
};
use crate::types::{AttrValue, DistanceMetric, Filter, VectorHit, VectorRecord};

pub const KRBQ_MAGIC: &[u8; 4] = b"KRBQ";
pub const KRBQ_VERSION: u16 = 1;
pub const KRBQ_VERSION_2: u16 = 2;
/// v3 widens only the standalone tail's ID offsets. The L1 flag selects flat vs. hierarchical.
/// A distinct version (not an optional flag) makes older readers fail closed.
pub const KRBQ_VERSION_3: u16 = 3;
pub const KRBQ_HEADER_SIZE: usize = 80;

pub const KRBQ_FLAG_F16_CENTROIDS: u32 = 1 << 0;
pub const KRBQ_FLAG_HAS_DOC_IDS: u32 = 1 << 1;
pub const KRBQ_FLAG_HAS_SLOT_MAP: u32 = 1 << 2;
/// Indicates `nlist` fixed 80-byte [`KrbqPartitionSummary`] records follow `directory` before `partitions_off`
/// (and in `KRBQ v2`, `n_l1` aggregated L1 summaries follow `l1_groups` plus per-leaf summaries inside L2 blocks).
pub const KRBQ_FLAG_HAS_FILTER_SUMMARIES: u32 = 1 << 3;
/// Indicates 2-level hierarchical `KRBQ v2` (`L1 super-centroids <= 128 -> L2 sub-centroid blocks -> leaves`).
pub const KRBQ_FLAG_HIERARCHICAL_L1: u32 = 1 << 4;
/// Flat 2-bit cosine leaves can be stored in centroid-neighbor order.
/// Directory indices, centroid IDs, filter summaries and slot maps stay logical.
pub const KRBQ_FLAG_CLUSTERED_PARTITIONS: u32 = 1 << 5;
/// Exact on-disk byte size of one [`KrbqPartitionSummary`] (`64B` Bloom + `8B` min_ts + `8B` max_ts).
pub const KRBQ_SUMMARY_BYTES: usize = 80;
/// Exact on-disk byte size of one [`L1GroupEntry`] inside a `KRBQ v2` L1 coarse prefix.
pub const KRBQ_L1_GROUP_ENTRY_BYTES: usize = 28;
/// Auto-activation threshold for 2-level hierarchical `KRBQ v2` (`num_vecs > 500_000`).
pub const DEFAULT_HIERARCHICAL_THRESHOLD: usize = 500_000;
/// Upper bound on total leaf partitions in 2-level `KRBQ v2` (`10M`-scale cold search).
pub const MAX_HIERARCHICAL_NLIST: usize = 16_384;
/// Upper bound on L1 super-centroids so the `KRBQ v2` cold header stays `< 512 KiB` even at `10M x 768d`.
pub const MAX_L1_SUPER_CENTROIDS: usize = 128;

/// High-confidence RaBitQ concentration multiplier (~99.86% two-sided Gaussian bound).
const RABITQ_ERROR_T_CONF: f32 = 3.2;

/// Quantization bit-width for `IvfRabitqVectorBackend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RabitqBits {
    /// 4-bit Extended RaBitQ with AVX2/NEON FastScan LUT (`8x` compression).
    Bits4,
    /// 2-bit FastScan with two bit planes and the same rotation as Bits4.
    Bits2,
    /// 1-bit Classic RaBitQ with `u64` POPCNT (`32x` ultra-compact compression).
    Bits1,
}

impl RabitqBits {
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            RabitqBits::Bits4 => 4,
            RabitqBits::Bits2 => 2,
            RabitqBits::Bits1 => 1,
        }
    }

    /// On-disk size of a 16-row FastScan block, including a short final block.
    pub(crate) fn block_bytes(self, padded_dim: usize) -> Option<usize> {
        match self {
            Self::Bits1 => None,
            Self::Bits2 | Self::Bits4 => padded_dim.checked_mul(2 * self.as_u8() as usize),
        }
    }

    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            4 => Ok(RabitqBits::Bits4),
            2 => Ok(RabitqBits::Bits2),
            1 => Ok(RabitqBits::Bits1),
            _ => Err(KallimaError::CorruptArtifact(format!(
                "unsupported KRBQ bit width: {v}"
            ))),
        }
    }

    #[inline]
    pub fn engine_id(self) -> &'static str {
        match self {
            RabitqBits::Bits4 => "ivf-rabitq-v1",
            RabitqBits::Bits2 => "ivf-rabitq-2bit-v1",
            RabitqBits::Bits1 => "ivf-rabitq-1bit-v1",
        }
    }
}

/// Pure-Rust IVF-RaBitQ vector backend supporting 4-bit (default) and 2-bit FastScan SIMD, 1-bit POPCNT
/// (with AVX-512 VPOPCNTDQ), multi-thread Pass 2, and automatic 2-level hierarchical `KRBQ v2`.
pub struct IvfRabitqVectorBackend {
    bits: RabitqBits,
    nprobe_ratio: f32,
    default_probes: bool,
    hierarchical_threshold: usize,
    clustered_partitions: bool,
    #[cfg(test)]
    force_wide_ids: bool,
}

impl Default for IvfRabitqVectorBackend {
    fn default() -> Self {
        Self {
            default_probes: true,
            ..Self::new(RabitqBits::Bits4, 0.16)
        }
    }
}

impl IvfRabitqVectorBackend {
    pub fn new(bits: RabitqBits, nprobe_ratio: f32) -> Self {
        Self {
            bits,
            nprobe_ratio: nprobe_ratio.clamp(0.02, 1.0),
            default_probes: false,
            hierarchical_threshold: DEFAULT_HIERARCHICAL_THRESHOLD,
            clustered_partitions: false,
            #[cfg(test)]
            force_wide_ids: false,
        }
    }

    pub fn new_4bit() -> Self {
        Self::default()
    }

    /// Optional lower-bandwidth index. Use the same probe policy as 4-bit.
    pub fn new_2bit() -> Self {
        Self {
            bits: RabitqBits::Bits2,
            ..Self::default()
        }
    }

    pub fn new_1bit() -> Self {
        Self::new(RabitqBits::Bits1, 0.18)
    }

    /// Group nearby centroids' payloads during eligible flat 2-bit builds.
    /// Upgrade readers before enabling this optional on-disk flag.
    pub fn with_clustered_partitions(mut self, enabled: bool) -> Self {
        self.clustered_partitions = enabled;
        self
    }

    /// Overrides the vector count threshold above which 2-level hierarchical `KRBQ v2` activates
    /// (default `500_000`; useful for deterministic integration tests & benchmarks at small `N`).
    pub fn with_hierarchical_threshold(mut self, threshold: usize) -> Self {
        self.hierarchical_threshold = threshold;
        self
    }

    fn use_hierarchical(&self, rows: usize) -> bool {
        rows >= 64 && rows > self.hierarchical_threshold
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdWidth {
    Narrow,
    Wide,
}

impl IdWidth {
    fn for_bytes(total: u64) -> Self {
        if total > u64::from(u32::MAX) {
            Self::Wide
        } else {
            Self::Narrow
        }
    }

    fn version(self, hierarchical: bool) -> u16 {
        match (self, hierarchical) {
            (Self::Wide, _) => KRBQ_VERSION_3,
            (Self::Narrow, true) => KRBQ_VERSION_2,
            (Self::Narrow, false) => KRBQ_VERSION,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Narrow => 4,
            Self::Wide => 8,
        }
    }

    fn write(self, out: &mut impl Write, offset: u64) -> Result<()> {
        match self {
            Self::Narrow => {
                let offset = u32::try_from(offset).map_err(|_| {
                    KallimaError::InvalidArgument("KRBQ ID offset exceeds narrow layout".into())
                })?;
                out.write_all(&offset.to_le_bytes())?;
            }
            Self::Wide => out.write_all(&offset.to_le_bytes())?,
        }
        Ok(())
    }

    #[inline]
    fn read(self, table: &[u8], i: usize) -> u64 {
        match self {
            Self::Narrow => u64::from(le_u32(table, i * 4)),
            Self::Wide => le_u64(table, i * 8),
        }
    }
}

fn next_id_offset(offset: u64, len: usize) -> Result<u64> {
    offset
        .checked_add(len as u64)
        .ok_or_else(|| KallimaError::InvalidArgument("KRBQ ID byte count overflow".into()))
}

/// Parsed 80-byte `KRBQ` v1/v2/v3 file header.
#[derive(Debug, Clone, Copy)]
pub struct KrbqHeader {
    pub version: u16,
    pub bits: RabitqBits,
    pub metric: DistanceMetric,
    pub dim: usize,
    pub padded_dim: usize,
    pub num_vecs: usize,
    pub nlist: usize,
    pub seed_lo: u64,
    pub seed_hi: u64,
    pub centroids_off: u64,
    pub dir_off: u64,
    pub partitions_off: u64,
    pub doc_ids_off: u64,
    pub flags: u32,
}

impl KrbqHeader {
    fn can_expand(&self, base: usize) -> bool {
        self.version == KRBQ_VERSION
            && matches!(self.bits, RabitqBits::Bits4 | RabitqBits::Bits2)
            && self.metric == DistanceMetric::Cosine
            && self.dim >= 1536
            && self.nlist > 160
            && (2..52).contains(&base)
    }

    /// Choose a prefix of already ranked non-empty leaves, before any leaf
    /// reads. For cosine, the ranking score is the query/centroid dot product.
    /// Use the runner-up so a single exceptional centroid cannot hide a
    /// dense group of near ties. The gap of 0.20 was calibrated on 1536d
    /// data (Slice-63B). Limit expansion to 1.8x
    /// (rounded) and 52 leaves, without ever shrinking the original budget.
    pub fn adaptive_nprobe(
        &self,
        base: usize,
        available: usize,
        score: impl Fn(usize) -> f32,
    ) -> usize {
        let base = base.min(available);
        if !self.can_expand(base) || base == available {
            return base;
        }
        let reference = score(1);
        if !reference.is_finite() || reference <= 0.0 {
            return base;
        }
        let ceiling = ((base * 9 + 2) / 5).min(52).min(available);
        for count in base..ceiling {
            let gap = reference - score(count - 1);
            if !gap.is_finite() || gap < 0.0 {
                return base;
            }
            if gap >= 0.20 {
                return count;
            }
        }
        ceiling
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < KRBQ_HEADER_SIZE || &bytes[0..4] != KRBQ_MAGIC {
            return Err(KallimaError::CorruptArtifact("invalid KRBQ header".into()));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if !matches!(version, KRBQ_VERSION | KRBQ_VERSION_2 | KRBQ_VERSION_3) {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported KRBQ version: {version}"
            )));
        }
        let bits = RabitqBits::from_u8(bytes[6])?;
        let metric = metric_from_tag(bytes[7])?;
        let dim = le_u32(bytes, 8) as usize;
        let padded_dim = le_u32(bytes, 12) as usize;
        let num_vecs = le_u32(bytes, 16) as usize;
        let nlist = le_u32(bytes, 20) as usize;
        let seed_lo = le_u64(bytes, 24);
        let seed_hi = le_u64(bytes, 32);
        let centroids_off = le_u64(bytes, 40);
        let dir_off = le_u64(bytes, 48);
        let partitions_off = le_u64(bytes, 56);
        let doc_ids_off = le_u64(bytes, 64);
        let flags = le_u32(bytes, 72);

        let required = KRBQ_FLAG_F16_CENTROIDS | KRBQ_FLAG_HAS_DOC_IDS | KRBQ_FLAG_HAS_SLOT_MAP;
        let known = required
            | KRBQ_FLAG_HAS_FILTER_SUMMARIES
            | KRBQ_FLAG_HIERARCHICAL_L1
            | KRBQ_FLAG_CLUSTERED_PARTITIONS;
        let hierarchical = flags & KRBQ_FLAG_HIERARCHICAL_L1 != 0;
        if flags & required != required
            || flags & !known != 0
            || (version == KRBQ_VERSION && hierarchical)
            || (version == KRBQ_VERSION_2 && !hierarchical)
            || (flags & KRBQ_FLAG_CLUSTERED_PARTITIONS != 0
                && !clustered::supported(version, bits, metric, nlist, padded_dim))
            || (nlist == 0) != (num_vecs == 0)
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ flags or partition count".into(),
            ));
        }
        if dim == 0 || !padded_dim.is_power_of_two() || padded_dim < dim || padded_dim < 16 {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ dim or padded_dim".into(),
            ));
        }
        if centroids_off < KRBQ_HEADER_SIZE as u64
            || dir_off < centroids_off
            || partitions_off < dir_off
            || doc_ids_off < partitions_off
            || usize::try_from(partitions_off).is_err()
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ section offsets".into(),
            ));
        }

        let header = Self {
            version,
            bits,
            metric,
            dim,
            padded_dim,
            num_vecs,
            nlist,
            seed_lo,
            seed_hi,
            centroids_off,
            dir_off,
            partitions_off,
            doc_ids_off,
            flags,
        };
        header.fixed_bytes()?;
        Ok(header)
    }

    fn id_width(&self) -> IdWidth {
        if self.version == KRBQ_VERSION_3 {
            IdWidth::Wide
        } else {
            IdWidth::Narrow
        }
    }

    /// Everything except the ID strings: prefix, partitions, offsets and slot map.
    fn fixed_bytes(&self) -> Result<u64> {
        let count = self.num_vecs as u64; // u32 on disk
        self.doc_ids_off
            .checked_add((count + 1) * self.id_width().bytes() as u64)
            .and_then(|n| n.checked_add(count * 8))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ tail size overflow".into()))
    }

    /// Also usable for a remote Raw vec.idx without fetching the standalone tail.
    pub(crate) fn id_bytes_len(&self, file_len: u64) -> Result<u64> {
        let len = file_len.checked_sub(self.fixed_bytes()?).ok_or_else(|| {
            KallimaError::CorruptArtifact("truncated KRBQ ID table or slot map".into())
        })?;
        if (self.id_width() == IdWidth::Narrow && len > u64::from(u32::MAX))
            || (self.num_vecs == 0 && len != 0)
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ ID byte length".into(),
            ));
        }
        Ok(len)
    }

    /// The remote prefix may stop anywhere before or within the offset table.
    /// For a full artifact the final entry must agree exactly with its actual length.
    pub(crate) fn validate_offsets(&self, bytes: &[u8], file_len: u64) -> Result<u64> {
        let table = if self.doc_ids_off < bytes.len() as u64 {
            &bytes[self.doc_ids_off as usize..]
        } else {
            &[]
        };
        self.validate_offset_table(table, file_len)
    }

    pub(crate) fn offset_table_len(&self) -> u64 {
        (self.num_vecs as u64 + 1) * self.id_width().bytes() as u64
    }

    /// Validate complete entries in a prefix of the table. Callers
    /// performing a dedicated table read also check its exact length.
    pub(crate) fn validate_offset_table(&self, table: &[u8], file_len: u64) -> Result<u64> {
        let total = self.id_bytes_len(file_len)?;
        let width = self.id_width();
        let mut prev = 0;
        for i in 0..(table.len() / width.bytes()).min(self.num_vecs.saturating_add(1)) {
            let end = width.read(table, i);
            if end < prev
                || end > total
                || (i == 0 && end != 0)
                || (i == self.num_vecs && end != total)
            {
                return Err(KallimaError::CorruptArtifact(format!(
                    "invalid KRBQ ID offset {i}"
                )));
            }
            prev = end;
        }
        Ok(total)
    }

    #[inline]
    pub fn is_hierarchical(&self) -> bool {
        (self.flags & KRBQ_FLAG_HIERARCHICAL_L1) != 0
    }

    /// Validate before scheduling any partition Range GET, including lazily hydrated L2 groups.
    fn validate_leaves(
        &self,
        entries: &[KrbqPartitionDirEntry],
        first: usize,
        count: usize,
    ) -> Result<()> {
        // Only the explicitly flagged flat layout allows out-of-order offsets.
        // Check the complete physical tiling, including empty leaves at a
        // boundary, without changing logical probe order in the reader.
        let mut physical;
        let entries = if self.flags & KRBQ_FLAG_CLUSTERED_PARTITIONS != 0 {
            physical = entries.to_vec();
            physical.sort_unstable_by_key(|d| (d.offset, d.byte_len));
            &physical[..]
        } else {
            entries
        };
        let mut cursor = entries.first().map_or(self.partitions_off, |d| d.offset);
        let mut rows = 0u64;
        if cursor < self.partitions_off || (first == 0 && cursor != self.partitions_off) {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ partition start".into(),
            ));
        }
        for entry in entries {
            if entry.offset != cursor {
                return Err(KallimaError::CorruptArtifact(
                    "noncontiguous KRBQ partitions".into(),
                ));
            }
            cursor = cursor
                .checked_add(u64::from(entry.byte_len))
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact("KRBQ partition end overflow".into())
                })?;
            rows += u64::from(entry.count);
        }
        if rows != count as u64
            || cursor > self.doc_ids_off
            || (first + entries.len() == self.nlist && cursor != self.doc_ids_off)
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ partition extent".into(),
            ));
        }
        Ok(())
    }

    /// Estimate the flat writer's prefix with per-leaf summaries. This is
    /// only an I/O hint: old, custom or rebalanced layouts can differ. The
    /// parsed header and directory still determine the actual layout.
    pub(crate) fn flat_prefix_hint(count: usize, dim: usize, nlist: usize) -> Option<u64> {
        if count == 0
            || count > DEFAULT_HIERARCHICAL_THRESHOLD
            || nlist != choose_nlist(count)
            || dim == 0
        {
            return None;
        }
        // The dimension comes from the footer. Avoid unchecked padding
        // or multiplication until the real KRBQ header has been parsed.
        let pad = dim.max(16).checked_next_power_of_two()?;
        let per_leaf = pad
            .checked_mul(2)?
            .checked_add(4 + 16 + KRBQ_SUMMARY_BYTES)?;
        Some(KRBQ_HEADER_SIZE.checked_add(nlist.checked_mul(per_leaf)?)? as u64)
    }

    /// Number of leading bytes of `vec.idx` required for Layer 3 cold `vec_header.bin`:
    /// - `KRBQ v1` (flat): `[0 .. partitions_off]`
    /// - `KRBQ v2` (hierarchical): `[0 .. dir_off]` (L1 super-centroids only, ALWAYS `< 512 KiB`!).
    #[inline]
    pub fn coarse_prefix_bytes(&self) -> usize {
        if self.is_hierarchical() {
            self.dir_off as usize
        } else {
            self.partitions_off as usize
        }
    }
}

/// Partition directory entry describing a contiguous byte-addressable leaf partition inside `KRBQ`.
#[derive(Debug, Clone, Copy)]
pub struct KrbqPartitionDirEntry {
    /// Byte offset from the start of the `KRBQ` file.
    pub offset: u64,
    /// Exact byte length of this partition payload.
    pub byte_len: u32,
    /// Number of vectors stored inside this partition.
    pub count: u32,
}

/// L1 super-centroid group descriptor stored in the `KRBQ v2` `< 512 KiB` coarse prefix (`28B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1GroupEntry {
    /// First global leaf partition index owned by this L1 group.
    pub leaf_start: u32,
    /// Number of contiguous leaf partitions owned by this L1 group.
    pub leaf_count: u32,
    /// Byte offset of this group's L2 sub-centroid block from the start of `vec.idx`.
    pub l2_block_off: u64,
    /// Byte length of this group's L2 sub-centroid block.
    pub l2_block_len: u32,
    /// Total vectors across all leaves in this L1 group.
    pub total_vecs: u32,
}

/// Decoded L2 sub-centroid block for a single L1 super-centroid group in `KRBQ v2`.
#[derive(Debug, Clone)]
pub struct KrbqL2Block {
    pub group_idx: usize,
    pub leaf_start: usize,
    pub leaf_count: usize,
    pub rot_centroids_f16: Vec<u8>,
    pub centroid_norm_sq: Vec<f32>,
    pub directory: Vec<KrbqPartitionDirEntry>,
    pub summaries: Vec<KrbqPartitionSummary>,
}

/// Unified ranked leaf partition entry produced by both flat `KRBQ v1` and 2-level `KRBQ v2`.
#[derive(Debug, Clone, Copy)]
pub struct RankedLeafPartition {
    pub leaf_id: usize,
    pub dir: KrbqPartitionDirEntry,
    pub c_base: f32,
    pub q_res_norm: f32,
}

/// Candidate produced by Stage-1 RaBitQ scan with theoretical upper/lower error bounds.
#[derive(Debug, Clone, Copy)]
pub struct RabitqCandidate {
    /// Vector ordinal (`0..num_vecs`, identical to `doc_idx` when every doc in the segment has a vector).
    pub vec_slot: u32,
    /// Unbiased RaBitQ estimated score (higher = better across Cosine/Dot/L2).
    pub est_score: f32,
    /// High-confidence upper bound on exact `f32` score (used for error-bound rerank pruning).
    pub upper_bound: f32,
    /// High-confidence lower bound on exact `f32` score.
    pub lower_bound: f32,
}

/// Prepared rotated query + FastScan LUT (4-bit) or 4-bit query bit-planes (1-bit).
pub struct RabitqPreparedQuery {
    pub q_rot: Vec<f32>,
    pub q_sum: f32,
    pub q_norm_sq: f32,
    /// FastScan `u8` LUT (`(padded_dim / 4) * 16` bytes); empty in 1-bit mode.
    pub lut4: Vec<u8>,
    pub lut_delta: f32,
    pub q_const_bias: f32,
    /// 1-bit mode 4-plane quantized query (`4 * words` `u64`s) + affine scale.
    pub q1_planes: [Vec<u64>; 4],
    pub q1_min: f32,
    pub q1_delta: f32,
}

/// Fixed 80-byte per-partition filter & time-range summary embedded inside `KRBQ` coarse prefix
/// (`vec_header.bin`) when [`KRBQ_FLAG_HAS_FILTER_SUMMARIES`] (`1 << 3`) is set.
///
/// Enables zero-RTT, zero-false-negative partition pruning before issuing HTTP `Range` GETs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KrbqPartitionSummary {
    /// 512-bit 2-hash Split-Block Bloom filter (`8 x 64-bit` blocks) over canonical `(field_key, value_tag)` tokens.
    pub bloom_words: [u64; 8],
    /// Minimum `created_at_ms` across vectors assigned to this partition (`i64::MAX` when empty).
    pub min_created_at_ms: i64,
    /// Maximum `created_at_ms` across vectors assigned to this partition (`i64::MIN` when empty).
    pub max_created_at_ms: i64,
}

impl Default for KrbqPartitionSummary {
    fn default() -> Self {
        Self::empty()
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn bloom_block_and_mask(field_key: &str, value_tag: &str) -> (usize, u64) {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in field_key.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    for &b in value_tag.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let h1 = splitmix64(h);
    let h2 = splitmix64(h ^ 0x9E37_79B9_7F4A_7C15);
    let block = (h1 as usize) & 7;
    let b1 = ((h1 >> 3) as u32) & 63;
    let raw_b2 = (h2 as u32) & 63;
    let b2 = if raw_b2 == b1 {
        (raw_b2 + 1) & 63
    } else {
        raw_b2
    };
    let mask = (1u64 << b1) | (1u64 << b2);
    (block, mask)
}

#[inline]
fn field_has_default_value(
    field: &str,
    catalog: Option<&ColumnCatalog>,
    schema: Option<&NamespaceSchema>,
) -> bool {
    if schema
        .and_then(|s| s.fields.get(field))
        .and_then(|f| f.default_value.as_ref())
        .is_some()
    {
        return true;
    }
    catalog
        .and_then(|c| c.active_entry(field))
        .and_then(|e| e.default_value.as_ref())
        .is_some()
}

impl KrbqPartitionSummary {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            bloom_words: [0u64; 8],
            min_created_at_ms: i64::MAX,
            max_created_at_ms: i64::MIN,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min_created_at_ms > self.max_created_at_ms
    }

    #[inline]
    pub fn observe_created_at(&mut self, ts_ms: i64) {
        if ts_ms < self.min_created_at_ms {
            self.min_created_at_ms = ts_ms;
        }
        if ts_ms > self.max_created_at_ms {
            self.max_created_at_ms = ts_ms;
        }
    }

    #[inline]
    pub fn insert_token(&mut self, field_key: &str, value_tag: &str) {
        let (block, mask) = bloom_block_and_mask(field_key, value_tag);
        self.bloom_words[block] |= mask;
    }

    pub fn observe_record(&mut self, rec: &VectorFilterSummaryRecord) {
        self.observe_created_at(rec.created_at_ms);
        for (field_key, value_tag) in &rec.tokens {
            self.insert_token(field_key, value_tag);
        }
    }

    /// Merges another partition summary into `self` (bitwise-OR Bloom filter + min/max timestamps),
    /// preserving the zero-false-negative invariant for L1 super-centroid rollups in `KRBQ v2`.
    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        for i in 0..8 {
            self.bloom_words[i] |= other.bloom_words[i];
        }
        self.observe_created_at(other.min_created_at_ms);
        self.observe_created_at(other.max_created_at_ms);
    }

    #[inline]
    pub fn may_contain_token(&self, field_key: &str, value_tag: &str) -> bool {
        let (block, mask) = bloom_block_and_mask(field_key, value_tag);
        (self.bloom_words[block] & mask) == mask
    }

    #[inline]
    fn may_contain_field_tag(
        &self,
        field: &str,
        value_tag: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> bool {
        if let Some(cid) = catalog.and_then(|c| c.active_id_for_name(field)) {
            let phys = format!("#{cid}");
            self.may_contain_token(&phys, value_tag) || self.may_contain_token(field, value_tag)
        } else {
            self.may_contain_token(field, value_tag)
        }
    }

    /// Zero-false-negative check against `[min_created_at_ms, max_created_at_ms]`.
    #[inline]
    pub fn may_match_created_at(&self, min_ms: Option<i64>, max_ms: Option<i64>) -> bool {
        if self.is_empty() {
            return false;
        }
        if let Some(lo) = min_ms {
            if self.max_created_at_ms < lo {
                return false;
            }
        }
        if let Some(hi) = max_ms {
            if self.min_created_at_ms > hi {
                return false;
            }
        }
        true
    }

    /// Zero-false-negative check of whether any document in this partition could match `filter`.
    /// Returns `false` ONLY when it is mathematically impossible for any vector in this partition
    /// to satisfy `filter` (honoring `ColumnId` renames, `_overflow`, `I64<->F64` widening,
    /// `f64::EPSILON` non-integral equality, and schema `default_value` projection).
    pub fn may_match_filter(
        &self,
        filter: &Filter,
        catalog: Option<&ColumnCatalog>,
        schema: Option<&NamespaceSchema>,
    ) -> bool {
        if self.is_empty() {
            return false;
        }
        match filter {
            Filter::Eq { field, value } => {
                if field_has_default_value(field, catalog, schema) {
                    return true;
                }
                self.may_match_discrete_attr(field, value, catalog)
            }
            Filter::In { field, values } => {
                if values.is_empty() {
                    return false;
                }
                if field_has_default_value(field, catalog, schema) {
                    return true;
                }
                values
                    .iter()
                    .any(|v| self.may_match_discrete_attr(field, v, catalog))
            }
            Filter::Contains { field, value } => {
                if field_has_default_value(field, catalog, schema) {
                    return true;
                }
                let tag = format!("s:{value}");
                self.may_contain_field_tag(field, &tag, catalog)
            }
            Filter::ContainsAny { field, values } => {
                if values.is_empty() {
                    return false;
                }
                if field_has_default_value(field, catalog, schema) {
                    return true;
                }
                values.iter().any(|v| {
                    let tag = format!("s:{v}");
                    self.may_contain_field_tag(field, &tag, catalog)
                })
            }
            Filter::ContainsAll { field, values } => {
                if values.is_empty() {
                    return false;
                }
                if field_has_default_value(field, catalog, schema) {
                    return true;
                }
                values.iter().all(|v| {
                    let tag = format!("s:{v}");
                    self.may_contain_field_tag(field, &tag, catalog)
                })
            }
            Filter::And(clauses) => clauses
                .iter()
                .all(|c| self.may_match_filter(c, catalog, schema)),
            Filter::Or(clauses) => {
                if clauses.is_empty() {
                    return false;
                }
                clauses
                    .iter()
                    .any(|c| self.may_match_filter(c, catalog, schema))
            }
            // Conservatively cannot prune inequalities, negation, null/exists, prefix, or regex.
            Filter::Ne { .. }
            | Filter::Gt { .. }
            | Filter::Gte { .. }
            | Filter::Lt { .. }
            | Filter::Lte { .. }
            | Filter::Exists { .. }
            | Filter::IsNull { .. }
            | Filter::Prefix { .. }
            | Filter::Regex { .. }
            | Filter::Not(_) => true,
        }
    }

    fn may_match_discrete_attr(
        &self,
        field: &str,
        value: &AttrValue,
        catalog: Option<&ColumnCatalog>,
    ) -> bool {
        match value {
            // Non-integral f64 uses epsilon equality in `Filter::matches_attrs`, so never prune.
            AttrValue::F64(f)
                if !f.is_finite()
                    || f.fract() != 0.0
                    || *f < (i64::MIN as f64)
                    || *f > (i64::MAX as f64) =>
            {
                true
            }
            AttrValue::StringList(items) => {
                if items.is_empty() {
                    return true;
                }
                items.iter().all(|item| {
                    let tag = format!("s:{item}");
                    self.may_contain_field_tag(field, &tag, catalog)
                })
            }
            _ => {
                let mut tags = Vec::with_capacity(1);
                canonical_attr_value_tags(value, &mut tags);
                if tags.is_empty() {
                    return true;
                }
                tags.iter()
                    .all(|tag| self.may_contain_field_tag(field, tag, catalog))
            }
        }
    }

    /// Zero-false-negative pruning for Slice 12 logical [`crate::types::expr::Expr`] predicates
    /// (supports `created_at_ms` range bounds + discrete attribute equalities + `AND`/`OR`).
    pub fn may_match_expr(
        &self,
        expr: &crate::types::expr::Expr,
        catalog: Option<&ColumnCatalog>,
        schema: Option<&NamespaceSchema>,
    ) -> bool {
        use crate::dtype::ScalarValue;
        use crate::types::expr::{BinaryOp, Expr};
        if self.is_empty() {
            return false;
        }
        match expr {
            Expr::Binary { left, op, right } => match op {
                BinaryOp::And => {
                    self.may_match_expr(left, catalog, schema)
                        && self.may_match_expr(right, catalog, schema)
                }
                BinaryOp::Or => {
                    self.may_match_expr(left, catalog, schema)
                        || self.may_match_expr(right, catalog, schema)
                }
                BinaryOp::Eq | BinaryOp::Gt | BinaryOp::Gte | BinaryOp::Lt | BinaryOp::Lte => {
                    let (col, eff_op, lit) = match (left.as_ref(), right.as_ref()) {
                        (Expr::Column { name }, Expr::Literal { value }) => {
                            (name.as_str(), *op, value)
                        }
                        (Expr::Literal { value }, Expr::Column { name }) => {
                            let flipped = match op {
                                BinaryOp::Gt => BinaryOp::Lt,
                                BinaryOp::Gte => BinaryOp::Lte,
                                BinaryOp::Lt => BinaryOp::Gt,
                                BinaryOp::Lte => BinaryOp::Gte,
                                other => *other,
                            };
                            (name.as_str(), flipped, value)
                        }
                        _ => return true,
                    };
                    if col == "created_at_ms" {
                        let ts = match lit {
                            ScalarValue::I64(v) => Some(*v),
                            ScalarValue::I32(v) => Some(i64::from(*v)),
                            ScalarValue::U64(v) => i64::try_from(*v).ok(),
                            ScalarValue::F64(f)
                                if f.is_finite()
                                    && f.fract() == 0.0
                                    && *f >= (i64::MIN as f64)
                                    && *f <= (i64::MAX as f64) =>
                            {
                                Some(*f as i64)
                            }
                            _ => None,
                        };
                        let Some(ts) = ts else { return true };
                        return match eff_op {
                            BinaryOp::Eq => self.may_match_created_at(Some(ts), Some(ts)),
                            BinaryOp::Gte => self.may_match_created_at(Some(ts), None),
                            BinaryOp::Gt => self.may_match_created_at(ts.checked_add(1), None),
                            BinaryOp::Lte => self.may_match_created_at(None, Some(ts)),
                            BinaryOp::Lt => self.may_match_created_at(None, ts.checked_sub(1)),
                            _ => true,
                        };
                    }
                    if eff_op == BinaryOp::Eq && !field_has_default_value(col, catalog, schema) {
                        let attr = match lit {
                            ScalarValue::Bool(b) => Some(AttrValue::Bool(*b)),
                            ScalarValue::I64(i) => Some(AttrValue::I64(*i)),
                            ScalarValue::I32(i) => Some(AttrValue::I64(i64::from(*i))),
                            ScalarValue::F64(f) => Some(AttrValue::F64(*f)),
                            ScalarValue::Utf8(s) => Some(AttrValue::String(s.clone())),
                            _ => None,
                        };
                        if let Some(av) = attr {
                            return self.may_match_discrete_attr(col, &av, catalog);
                        }
                    }
                    true
                }
                _ => true,
            },
            _ => true,
        }
    }

    pub fn encode_into(&self, out: &mut [u8]) {
        for (i, &w) in self.bloom_words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out[64..72].copy_from_slice(&self.min_created_at_ms.to_le_bytes());
        out[72..80].copy_from_slice(&self.max_created_at_ms.to_le_bytes());
    }

    pub fn decode_from(bytes: &[u8]) -> Self {
        let mut bloom_words = [0u64; 8];
        for (i, w) in bloom_words.iter_mut().enumerate() {
            *w = le_u64(bytes, i * 8);
        }
        let min_created_at_ms = le_u64(bytes, 64) as i64;
        let max_created_at_ms = le_u64(bytes, 72) as i64;
        Self {
            bloom_words,
            min_created_at_ms,
            max_created_at_ms,
        }
    }
}

/// Self-contained coarse index shared by BOTH local `mmap` [`IvfRabitqVectorReader`] AND
/// Layer 3 lazy partition-level HTTP `Range` cold vector queries!
///
/// - For `KRBQ v1` (flat): holds all `nlist` centroids, directory entries, and optional summaries.
/// - For `KRBQ v2` (hierarchical): always holds the `< 512 KiB` L1 super-centroids (`<= 128`),
///   `l1_groups`, and optional `l1_summaries`; when parsed from a full local `mmap`, also
///   hydrates all L2 blocks into `rot_centroids_f16` / `directory` / `summaries` automatically.
#[derive(Debug, Clone)]
pub struct KrbqCoarseIndex {
    pub header: KrbqHeader,
    /// Raw little-endian `f16` rotated leaf centroids (`nlist * padded_dim * 2` bytes; empty in lazy `KRBQ v2`).
    pub rot_centroids_f16: Vec<u8>,
    /// Squared L2 norm of each rotated leaf centroid (`nlist` `f32`s; empty in lazy `KRBQ v2`).
    pub centroid_norm_sq: Vec<f32>,
    /// Leaf partition directory (`nlist` entries; empty in lazy `KRBQ v2`).
    pub directory: Vec<KrbqPartitionDirEntry>,
    /// Optional per-leaf 80-byte filter & time-range summaries (`nlist` entries when present).
    pub summaries: Vec<KrbqPartitionSummary>,
    /// `KRBQ v2` L1 super-centroid rotated `f16` vectors (`n_l1 * padded_dim * 2` bytes; empty in v1).
    pub l1_rot_centroids_f16: Vec<u8>,
    /// `KRBQ v2` L1 super-centroid squared norms (`n_l1` `f32`s; empty in v1).
    pub l1_centroid_norm_sq: Vec<f32>,
    /// `KRBQ v2` L1 group descriptors (`n_l1` entries; empty in v1).
    pub l1_groups: Vec<L1GroupEntry>,
    /// `KRBQ v2` optional rolled-up L1 filter summaries (`n_l1` entries when present; empty in v1).
    pub l1_summaries: Vec<KrbqPartitionSummary>,
}

impl KrbqCoarseIndex {
    /// Parses `[0 .. header.coarse_prefix_bytes()]` (from a cached `vec_header.bin` or full `mmap`).
    pub fn from_prefix_bytes(bytes: &[u8]) -> Result<Self> {
        let header = KrbqHeader::parse(bytes)?;
        if header.is_hierarchical() {
            return Self::from_hierarchical_bytes(header, bytes);
        }
        let c_off = header.centroids_off as usize;
        let d_off = header.dir_off as usize;
        let p_off = header.partitions_off as usize;
        if bytes.len() < p_off {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KRBQ coarse prefix: need {p_off}, got {}",
                bytes.len()
            )));
        }

        let cent_f16_bytes = header
            .nlist
            .checked_mul(header.padded_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ centroids size overflow".into()))?;
        let norms_bytes = header
            .nlist
            .checked_mul(4)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ norms size overflow".into()))?;
        let cent_end = c_off
            .checked_add(cent_f16_bytes)
            .and_then(|v| v.checked_add(norms_bytes))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ centroids end overflow".into()))?;
        let dir_bytes = header
            .nlist
            .checked_mul(16)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ dir size overflow".into()))?;
        let dir_end = d_off
            .checked_add(dir_bytes)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ dir end overflow".into()))?;

        if cent_end > d_off || dir_end > p_off {
            return Err(KallimaError::CorruptArtifact(
                "KRBQ centroids or directory exceed partitions_off".into(),
            ));
        }

        let rot_centroids_f16 = bytes[c_off..c_off + cent_f16_bytes].to_vec();
        let norms_start = c_off + cent_f16_bytes;
        let mut centroid_norm_sq = Vec::with_capacity(header.nlist);
        for i in 0..header.nlist {
            centroid_norm_sq.push(le_f32(bytes, norms_start + i * 4));
        }

        let mut directory = Vec::with_capacity(header.nlist);
        for i in 0..header.nlist {
            let base = d_off + i * 16;
            let offset = le_u64(bytes, base);
            let byte_len = le_u32(bytes, base + 8);
            let count = le_u32(bytes, base + 12);
            let expected_len = partition_byte_len(header.bits, header.padded_dim, count as usize)?;
            if byte_len as usize != expected_len {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ partition {i} byte_len mismatch: header={byte_len}, expected={expected_len}"
                )));
            }
            directory.push(KrbqPartitionDirEntry {
                offset,
                byte_len,
                count,
            });
        }

        header.validate_leaves(&directory, 0, header.num_vecs)?;
        let summaries = if (header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES) != 0 {
            let sum_bytes = header
                .nlist
                .checked_mul(KRBQ_SUMMARY_BYTES)
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact("KRBQ filter summaries size overflow".into())
                })?;
            let sum_end = dir_end.checked_add(sum_bytes).ok_or_else(|| {
                KallimaError::CorruptArtifact("KRBQ filter summaries end overflow".into())
            })?;
            if sum_end > p_off {
                return Err(KallimaError::CorruptArtifact(
                    "KRBQ filter summaries exceed partitions_off".into(),
                ));
            }
            let mut out = Vec::with_capacity(header.nlist);
            for i in 0..header.nlist {
                let s = dir_end + i * KRBQ_SUMMARY_BYTES;
                out.push(KrbqPartitionSummary::decode_from(
                    &bytes[s..s + KRBQ_SUMMARY_BYTES],
                ));
            }
            out
        } else {
            Vec::new()
        };

        Ok(Self {
            header,
            rot_centroids_f16,
            centroid_norm_sq,
            directory,
            summaries,
            l1_rot_centroids_f16: Vec::new(),
            l1_centroid_norm_sq: Vec::new(),
            l1_groups: Vec::new(),
            l1_summaries: Vec::new(),
        })
    }

    fn from_hierarchical_bytes(header: KrbqHeader, bytes: &[u8]) -> Result<Self> {
        let c_off = header.centroids_off as usize;
        let d_off = header.dir_off as usize;
        let p_off = header.partitions_off as usize;
        if bytes.len() < d_off || d_off - c_off < 8 {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KRBQ v2 L1 coarse prefix: need {d_off}, got {}",
                bytes.len()
            )));
        }

        let n_l1 = le_u32(bytes, c_off) as usize;
        if n_l1 == 0 || n_l1 > MAX_L1_SUPER_CENTROIDS {
            return Err(KallimaError::CorruptArtifact(format!(
                "invalid KRBQ v2 n_l1={n_l1}"
            )));
        }
        let l1_cent_start = c_off + 8;
        let l1_cent_bytes = n_l1
            .checked_mul(header.padded_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L1 centroids overflow".into()))?;
        let l1_norms_start = l1_cent_start
            .checked_add(l1_cent_bytes)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L1 norms overflow".into()))?;
        let l1_groups_start = l1_norms_start
            .checked_add(n_l1 * 4)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L1 groups overflow".into()))?;
        let l1_groups_end = l1_groups_start
            .checked_add(n_l1 * KRBQ_L1_GROUP_ENTRY_BYTES)
            .ok_or_else(|| {
                KallimaError::CorruptArtifact("KRBQ v2 L1 groups end overflow".into())
            })?;
        if l1_groups_end > d_off {
            return Err(KallimaError::CorruptArtifact(
                "KRBQ v2 L1 prefix exceeds dir_off".into(),
            ));
        }

        let l1_rot_centroids_f16 = bytes[l1_cent_start..l1_cent_start + l1_cent_bytes].to_vec();
        let mut l1_centroid_norm_sq = Vec::with_capacity(n_l1);
        for g in 0..n_l1 {
            l1_centroid_norm_sq.push(le_f32(bytes, l1_norms_start + g * 4));
        }

        let mut l1_groups = Vec::with_capacity(n_l1);
        let mut next_leaf = 0;
        let mut next_block = header.dir_off;
        let mut rows = 0u64;
        for g in 0..n_l1 {
            let base = l1_groups_start + g * KRBQ_L1_GROUP_ENTRY_BYTES;
            let leaf_start = le_u32(bytes, base);
            let leaf_count = le_u32(bytes, base + 4);
            let l2_block_off = le_u64(bytes, base + 8);
            let l2_block_len = le_u32(bytes, base + 16);
            let total_vecs = le_u32(bytes, base + 20);
            if leaf_count == 0
                || leaf_start as usize != next_leaf
                || (leaf_start as usize)
                    .checked_add(leaf_count as usize)
                    .is_none_or(|end| end > header.nlist)
            {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ v2 L1 group {g} leaf range {leaf_start}+{leaf_count} > nlist {}",
                    header.nlist
                )));
            }
            let expected_l2_len = l2_block_byte_len(
                leaf_count as usize,
                header.padded_dim,
                (header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES) != 0,
            )?;
            if l2_block_len as usize != expected_l2_len {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ v2 L1 group {g} l2_block_len mismatch: header={l2_block_len}, expected={expected_l2_len}"
                )));
            }
            if l2_block_off != next_block
                || l2_block_off
                    .checked_add(l2_block_len as u64)
                    .is_none_or(|end| end > header.partitions_off)
            {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ v2 L1 group {g} l2_block out of bounds"
                )));
            }
            rows += u64::from(total_vecs);
            next_leaf += leaf_count as usize;
            next_block += u64::from(l2_block_len);
            l1_groups.push(L1GroupEntry {
                leaf_start,
                leaf_count,
                l2_block_off,
                l2_block_len,
                total_vecs,
            });
        }

        if next_leaf != header.nlist
            || next_block != header.partitions_off
            || rows != header.num_vecs as u64
        {
            return Err(KallimaError::CorruptArtifact(
                "incomplete KRBQ L1 coverage".into(),
            ));
        }
        let has_summaries = (header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES) != 0;
        let l1_summaries = if has_summaries {
            let sum_end = l1_groups_end
                .checked_add(n_l1 * KRBQ_SUMMARY_BYTES)
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact("KRBQ v2 L1 summaries overflow".into())
                })?;
            if sum_end > d_off {
                return Err(KallimaError::CorruptArtifact(
                    "KRBQ v2 L1 summaries exceed dir_off".into(),
                ));
            }
            let mut out = Vec::with_capacity(n_l1);
            for g in 0..n_l1 {
                let s = l1_groups_end + g * KRBQ_SUMMARY_BYTES;
                out.push(KrbqPartitionSummary::decode_from(
                    &bytes[s..s + KRBQ_SUMMARY_BYTES],
                ));
            }
            out
        } else {
            Vec::new()
        };

        let mut coarse = Self {
            header,
            rot_centroids_f16: Vec::new(),
            centroid_norm_sq: Vec::new(),
            directory: Vec::new(),
            summaries: Vec::new(),
            l1_rot_centroids_f16,
            l1_centroid_norm_sq,
            l1_groups,
            l1_summaries,
        };

        // If full L2 blocks are present in `bytes` (e.g., local mmap `IvfRabitqVectorReader::open`),
        // hydrate the flat leaf arrays so local search works transparently on KRBQ v2 files too!
        if bytes.len() >= p_off {
            let stride = header.padded_dim * 2;
            let mut rot_centroids_f16 = vec![0u8; header.nlist * stride];
            let mut centroid_norm_sq = vec![0.0f32; header.nlist];
            let mut directory = vec![
                KrbqPartitionDirEntry {
                    offset: 0,
                    byte_len: 0,
                    count: 0,
                };
                header.nlist
            ];
            let mut summaries = if has_summaries {
                vec![KrbqPartitionSummary::empty(); header.nlist]
            } else {
                Vec::new()
            };

            for g in 0..n_l1 {
                let ge = coarse.l1_groups[g];
                let bs = ge.l2_block_off as usize;
                let be = bs + ge.l2_block_len as usize;
                let blk = coarse.parse_l2_block(g, &bytes[bs..be])?;
                let ls = blk.leaf_start;
                let lc = blk.leaf_count;
                rot_centroids_f16[ls * stride..(ls + lc) * stride]
                    .copy_from_slice(&blk.rot_centroids_f16);
                centroid_norm_sq[ls..ls + lc].copy_from_slice(&blk.centroid_norm_sq);
                directory[ls..ls + lc].copy_from_slice(&blk.directory);
                if has_summaries {
                    summaries[ls..ls + lc].copy_from_slice(&blk.summaries);
                }
            }
            coarse.rot_centroids_f16 = rot_centroids_f16;
            coarse.centroid_norm_sq = centroid_norm_sq;
            header.validate_leaves(&directory, 0, header.num_vecs)?;
            coarse.directory = directory;
            coarse.summaries = summaries;
        }

        Ok(coarse)
    }

    #[inline]
    pub fn is_hierarchical(&self) -> bool {
        self.header.is_hierarchical()
    }

    #[inline]
    pub fn has_filter_summaries(&self) -> bool {
        !self.summaries.is_empty() && self.summaries.len() == self.directory.len()
    }

    #[inline]
    pub fn has_l1_summaries(&self) -> bool {
        !self.l1_summaries.is_empty() && self.l1_summaries.len() == self.l1_groups.len()
    }

    /// Recommended number of L1 super-centroid groups to fetch in Wave 1 of 2-level `KRBQ v2`.
    #[inline]
    pub fn default_l1_probe(&self) -> usize {
        let n_l1 = self.l1_groups.len();
        if n_l1 <= 4 {
            return n_l1;
        }
        (((n_l1 as f64).sqrt() * 2.0).ceil() as usize)
            .clamp(4, 16)
            .min(n_l1)
    }

    /// Prepares a query vector (optional Cosine L2-normalization, FWHT rotation, FastScan LUT).
    pub fn prepare_query(&self, query: &[f32]) -> Result<RabitqPreparedQuery> {
        let dim = self.header.dim;
        if query.len() != dim {
            return Err(KallimaError::DimensionMismatch {
                expected: dim,
                actual: query.len(),
            });
        }
        let mut q_norm_buf = Vec::new();
        let q_pre: &[f32] = if self.header.metric == DistanceMetric::Cosine {
            q_norm_buf.resize(dim, 0.0);
            prepare_vec(query, DistanceMetric::Cosine, &mut q_norm_buf)
        } else {
            query
        };

        let pad = self.header.padded_dim;
        let mut q_rot = vec![0.0f32; pad];
        fwht_rotate_f32(q_pre, &mut q_rot, self.header.seed_lo, self.header.seed_hi);
        let q_sum: f32 = q_rot.iter().copied().sum();
        let q_norm_sq = norm_sq_f32(&q_rot);

        match self.header.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => {
                let num_groups = pad / 4;
                let mut lut4 = vec![0u8; num_groups * 16];
                let (sum_min, lut_delta) = rabitq_build_lut4(&q_rot, &mut lut4);
                let max_code = ((1u32 << self.header.bits.as_u8()) - 1) as f32;
                let q_const_bias = max_code * sum_min - (max_code * 0.5) * q_sum;
                Ok(RabitqPreparedQuery {
                    q_rot,
                    q_sum,
                    q_norm_sq,
                    lut4,
                    lut_delta,
                    q_const_bias,
                    q1_planes: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                    q1_min: 0.0,
                    q1_delta: 0.0,
                })
            }
            RabitqBits::Bits1 => {
                let words = pad.div_ceil(64);
                let mut q_min = f32::INFINITY;
                let mut q_max = f32::NEG_INFINITY;
                for &x in &q_rot {
                    if x < q_min {
                        q_min = x;
                    }
                    if x > q_max {
                        q_max = x;
                    }
                }
                let span = q_max - q_min;
                let q1_delta = if span > 1e-12 { span / 15.0 } else { 0.0 };
                let inv_delta = if span > 1e-12 { 15.0 / span } else { 0.0 };
                let mut q1_planes = [
                    vec![0u64; words],
                    vec![0u64; words],
                    vec![0u64; words],
                    vec![0u64; words],
                ];
                for (d, &x) in q_rot.iter().enumerate() {
                    let qv = ((x - q_min) * inv_delta).round().clamp(0.0, 15.0) as u8;
                    let w = d / 64;
                    let bit = 1u64 << (d % 64);
                    if (qv & 1) != 0 {
                        q1_planes[0][w] |= bit;
                    }
                    if (qv & 2) != 0 {
                        q1_planes[1][w] |= bit;
                    }
                    if (qv & 4) != 0 {
                        q1_planes[2][w] |= bit;
                    }
                    if (qv & 8) != 0 {
                        q1_planes[3][w] |= bit;
                    }
                }
                Ok(RabitqPreparedQuery {
                    q_rot,
                    q_sum,
                    q_norm_sq,
                    lut4: Vec::new(),
                    lut_delta: 0.0,
                    q_const_bias: -0.5 * q_sum,
                    q1_planes,
                    q1_min: q_min,
                    q1_delta,
                })
            }
        }
    }

    #[inline]
    fn centroid_query_terms_raw(
        &self,
        c_bytes: &[u8],
        c_norm_sq: f32,
        pq: &RabitqPreparedQuery,
    ) -> (f32, f32) {
        let dot_qc = dot_f16_bytes(&pq.q_rot, c_bytes);
        let l2_sq = (pq.q_norm_sq + c_norm_sq - 2.0 * dot_qc).max(0.0);
        let c_base = match self.header.metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => dot_qc,
            DistanceMetric::L2 => -l2_sq,
        };
        (c_base, l2_sq.sqrt())
    }

    /// Computes `(c_base, q_res_norm)` for partition `part_id` using hardware F16C/scalar SIMD.
    #[inline]
    pub fn partition_query_terms(&self, part_id: usize, pq: &RabitqPreparedQuery) -> (f32, f32) {
        let stride = self.header.padded_dim * 2;
        let base = part_id * stride;
        let c_bytes = &self.rot_centroids_f16[base..base + stride];
        self.centroid_query_terms_raw(c_bytes, self.centroid_norm_sq[part_id], pq)
    }

    /// Ranks all `nlist` partitions by query-to-centroid proximity (descending) using SIMD `dot_f16_bytes`.
    /// Returns `(part_id, c_base, q_res_norm)` for every non-empty partition.
    pub fn rank_partitions(&self, pq: &RabitqPreparedQuery) -> Vec<(usize, f32, f32)> {
        let mut out = Vec::with_capacity(self.directory.len());
        for c in 0..self.directory.len() {
            if self.directory[c].count == 0 {
                continue;
            }
            let (c_base, q_res_norm) = self.partition_query_terms(c, pq);
            out.push((c, c_base, q_res_norm));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Plan one segment at a time. Only the additional scores survive this
    /// pass so planning never pins a rotated query or a directory per segment.
    pub(crate) fn extra_probe_scores(&self, query: &[f32], base: usize) -> Result<Vec<f32>> {
        if !self.header.can_expand(base) {
            return Ok(Vec::new());
        }
        let pq = self.prepare_query(query)?;
        let ranked = self.rank_partitions(&pq);
        let end = self
            .header
            .adaptive_nprobe(base, ranked.len(), |i| ranked[i].1);
        Ok(ranked[base.min(end)..end].iter().map(|r| r.1).collect())
    }

    /// Ranks all non-empty partitions while pruning partitions whose [`KrbqPartitionSummary`]
    /// mathematically cannot satisfy `pred`. Returns `(surviving_ranked, pruned_count)`.
    pub fn rank_partitions_filtered(
        &self,
        pq: &RabitqPreparedQuery,
        mut pred: impl FnMut(&KrbqPartitionSummary) -> bool,
    ) -> (Vec<(usize, f32, f32)>, usize) {
        let has_summaries = self.has_filter_summaries();
        let mut out = Vec::with_capacity(self.directory.len());
        let mut pruned = 0usize;
        for c in 0..self.directory.len() {
            if self.directory[c].count == 0 {
                continue;
            }
            if has_summaries && !pred(&self.summaries[c]) {
                pruned += 1;
                continue;
            }
            let (c_base, q_res_norm) = self.partition_query_terms(c, pq);
            out.push((c, c_base, q_res_norm));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        (out, pruned)
    }

    /// Ranks all non-empty `KRBQ v2` L1 super-centroid groups by proximity (descending),
    /// applying zero-false-negative L1 Bloom pruning when `pred` is supplied.
    /// Returns `(surviving_groups: Vec<(group_idx, l1_score)>, pruned_leaf_count)`.
    pub fn rank_l1_groups_filtered(
        &self,
        pq: &RabitqPreparedQuery,
        pred: Option<&dyn Fn(&KrbqPartitionSummary) -> bool>,
    ) -> (Vec<(usize, f32)>, usize) {
        let stride = self.header.padded_dim * 2;
        let has_l1_sum = self.has_l1_summaries();
        let mut out = Vec::with_capacity(self.l1_groups.len());
        let mut pruned_leaves = 0usize;
        for (g, ge) in self.l1_groups.iter().enumerate() {
            if ge.total_vecs == 0 || ge.leaf_count == 0 {
                continue;
            }
            if has_l1_sum {
                if let Some(p) = pred {
                    if !p(&self.l1_summaries[g]) {
                        pruned_leaves = pruned_leaves.saturating_add(ge.leaf_count as usize);
                        continue;
                    }
                }
            }
            let c_bytes = &self.l1_rot_centroids_f16[g * stride..(g + 1) * stride];
            let (c_base, _) =
                self.centroid_query_terms_raw(c_bytes, self.l1_centroid_norm_sq[g], pq);
            out.push((g, c_base));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        (out, pruned_leaves)
    }

    /// Parses one fetched L2 sub-centroid block (`[l2_centroids_f16 | l2_norms | l2_dir | optional l2_summaries]`).
    pub fn parse_l2_block(&self, group_idx: usize, block_bytes: &[u8]) -> Result<KrbqL2Block> {
        let ge = *self.l1_groups.get(group_idx).ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("KRBQ v2 L1 group {group_idx} out of bounds"))
        })?;
        let lc = ge.leaf_count as usize;
        let has_summaries = (self.header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES) != 0;
        let expected_len = l2_block_byte_len(lc, self.header.padded_dim, has_summaries)?;
        if block_bytes.len() != expected_len {
            return Err(KallimaError::CorruptArtifact(format!(
                "KRBQ v2 L2 block {group_idx} len mismatch: got {}, expected {expected_len}",
                block_bytes.len()
            )));
        }

        let cent_bytes = lc * self.header.padded_dim * 2;
        let norms_start = cent_bytes;
        let dir_start = norms_start + lc * 4;
        let sum_start = dir_start + lc * 16;

        let rot_centroids_f16 = block_bytes[..cent_bytes].to_vec();
        let mut centroid_norm_sq = Vec::with_capacity(lc);
        for i in 0..lc {
            centroid_norm_sq.push(le_f32(block_bytes, norms_start + i * 4));
        }
        let mut directory = Vec::with_capacity(lc);
        for i in 0..lc {
            let base = dir_start + i * 16;
            let offset = le_u64(block_bytes, base);
            let byte_len = le_u32(block_bytes, base + 8);
            let count = le_u32(block_bytes, base + 12);
            let exp_part =
                partition_byte_len(self.header.bits, self.header.padded_dim, count as usize)?;
            if byte_len as usize != exp_part {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ v2 leaf {} byte_len mismatch: header={byte_len}, expected={exp_part}",
                    ge.leaf_start as usize + i
                )));
            }
            directory.push(KrbqPartitionDirEntry {
                offset,
                byte_len,
                count,
            });
        }
        self.header
            .validate_leaves(&directory, ge.leaf_start as usize, ge.total_vecs as usize)?;
        let summaries = if has_summaries {
            let mut out = Vec::with_capacity(lc);
            for i in 0..lc {
                let s = sum_start + i * KRBQ_SUMMARY_BYTES;
                out.push(KrbqPartitionSummary::decode_from(
                    &block_bytes[s..s + KRBQ_SUMMARY_BYTES],
                ));
            }
            out
        } else {
            Vec::new()
        };

        Ok(KrbqL2Block {
            group_idx,
            leaf_start: ge.leaf_start as usize,
            leaf_count: lc,
            rot_centroids_f16,
            centroid_norm_sq,
            directory,
            summaries,
        })
    }

    /// Ranks all non-empty leaves across one or more fetched [`KrbqL2Block`]s, applying optional
    /// leaf-level zero-FN Bloom pruning. Returns `(ranked_leaves, leaf_bloom_pruned)`.
    pub fn rank_l2_leaves_filtered(
        &self,
        pq: &RabitqPreparedQuery,
        blocks: &[KrbqL2Block],
        pred: Option<&dyn Fn(&KrbqPartitionSummary) -> bool>,
    ) -> (Vec<RankedLeafPartition>, usize) {
        let stride = self.header.padded_dim * 2;
        let total_leaves: usize = blocks.iter().map(|b| b.leaf_count).sum();
        let mut out = Vec::with_capacity(total_leaves);
        let mut pruned = 0usize;

        for blk in blocks {
            let has_sum = blk.summaries.len() == blk.leaf_count;
            for local_i in 0..blk.leaf_count {
                let dir = blk.directory[local_i];
                if dir.count == 0 {
                    continue;
                }
                if has_sum {
                    if let Some(p) = pred {
                        if !p(&blk.summaries[local_i]) {
                            pruned += 1;
                            continue;
                        }
                    }
                }
                let c_bytes = &blk.rot_centroids_f16[local_i * stride..(local_i + 1) * stride];
                let (c_base, q_res_norm) =
                    self.centroid_query_terms_raw(c_bytes, blk.centroid_norm_sq[local_i], pq);
                out.push(RankedLeafPartition {
                    leaf_id: blk.leaf_start + local_i,
                    dir,
                    c_base,
                    q_res_norm,
                });
            }
        }
        out.sort_by(|a, b| {
            b.c_base
                .total_cmp(&a.c_base)
                .then_with(|| a.leaf_id.cmp(&b.leaf_id))
        });
        (out, pruned)
    }

    /// Computes recommended default `nprobe` given `nlist` and `nprobe_ratio`.
    #[inline]
    pub fn default_nprobe(&self, nprobe_ratio: f32) -> usize {
        compute_nprobe(self.header.nlist, nprobe_ratio)
    }

    /// Scores all allowed vectors in a single contiguous partition byte slice using AVX2/NEON
    /// FastScan (`Bits4` or `Bits2`) or `u64` POPCNT (`Bits1`), appending candidates with theoretical error bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn score_partition_bytes(
        &self,
        part_bytes: &[u8],
        count: usize,
        pq: &RabitqPreparedQuery,
        c_base: f32,
        q_res_norm: f32,
        allow_fn: impl Fn(u32) -> bool,
        out: &mut Vec<RabitqCandidate>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let expected = partition_byte_len(self.header.bits, self.header.padded_dim, count)?;
        if part_bytes.len() < expected {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KRBQ partition bytes: expected {expected}, got {}",
                part_bytes.len()
            )));
        }

        self.score_partition_prefix(part_bytes, count, pq, c_base, q_res_norm, allow_fn, out)
    }

    /// A Range reader can omit trailing FastScan blocks only if no
    /// authoritative slot in those blocks passes the predicate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_partition_prefix(
        &self,
        part_bytes: &[u8],
        count: usize,
        pq: &RabitqPreparedQuery,
        c_base: f32,
        q_res_norm: f32,
        allow_fn: impl Fn(u32) -> bool,
        out: &mut Vec<RabitqCandidate>,
    ) -> Result<()> {
        let minimum = match self.header.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => count
                .checked_mul(16)
                .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ prefix overflow".into()))?,
            RabitqBits::Bits1 => {
                partition_byte_len(self.header.bits, self.header.padded_dim, count)?
            }
        };
        if part_bytes.len() < minimum {
            return Err(KallimaError::CorruptArtifact(
                "truncated KRBQ prefix".into(),
            ));
        }
        let factors_off = count * 4;
        let codes_off = factors_off + count * 12;

        match self.header.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => {
                let pad = self.header.padded_dim;
                let num_groups = pad / 4;
                let plane_bytes = (num_groups / 2) * 16;
                let planes = self.header.bits.as_u8() as usize;
                let block_bytes = planes * plane_bytes;
                let num_blocks = count.div_ceil(16);

                let mut s0 = [0u32; 16];
                let mut s1 = [0u32; 16];
                let mut s2 = [0u32; 16];
                let mut s3 = [0u32; 16];

                for b in 0..num_blocks {
                    let start = b * 16;
                    let valid = (count - start).min(16);
                    // Quick pre-check: if NO vector in this 16-vector block passes `allow_fn`, skip FastScan!
                    let mut mask = 0u16;
                    for j in 0..valid {
                        let vec_slot = le_u32(part_bytes, (start + j) * 4);
                        if vec_slot as usize >= self.header.num_vecs {
                            return Err(KallimaError::CorruptArtifact(
                                "KRBQ slot out of bounds".into(),
                            ));
                        }
                        if allow_fn(vec_slot) {
                            mask |= 1u16 << j;
                        }
                    }
                    if mask == 0 {
                        continue;
                    }

                    let b_base = codes_off + b * block_bytes;
                    if b_base + block_bytes > part_bytes.len() {
                        return Err(KallimaError::CorruptArtifact(
                            "missing visible KRBQ block".into(),
                        ));
                    }
                    rabitq4_lut_scan_block16(
                        &part_bytes[b_base..b_base + plane_bytes],
                        &pq.lut4,
                        num_groups,
                        &mut s0,
                    );
                    rabitq4_lut_scan_block16(
                        &part_bytes[b_base + plane_bytes..b_base + 2 * plane_bytes],
                        &pq.lut4,
                        num_groups,
                        &mut s1,
                    );
                    if planes == 4 {
                        rabitq4_lut_scan_block16(
                            &part_bytes[b_base + 2 * plane_bytes..b_base + 3 * plane_bytes],
                            &pq.lut4,
                            num_groups,
                            &mut s2,
                        );
                        rabitq4_lut_scan_block16(
                            &part_bytes[b_base + 3 * plane_bytes..b_base + 4 * plane_bytes],
                            &pq.lut4,
                            num_groups,
                            &mut s3,
                        );
                    }

                    for j in 0..valid {
                        if ((mask >> j) & 1) == 0 {
                            continue;
                        }
                        let idx = start + j;
                        let vec_slot = le_u32(part_bytes, idx * 4);
                        let f_off = factors_off + idx * 12;
                        let f_add = le_f32(part_bytes, f_off);
                        let f_rescale = le_f32(part_bytes, f_off + 4);
                        let f_error = le_f32(part_bytes, f_off + 8);

                        let total = s0[j] + (s1[j] << 1) + (s2[j] << 2) + (s3[j] << 3);
                        let q_dot_bar = pq.q_const_bias + pq.lut_delta * (total as f32);
                        let est = c_base + f_add + f_rescale * q_dot_bar;
                        let err = f_error * q_res_norm;
                        out.push(RabitqCandidate {
                            vec_slot,
                            est_score: est,
                            upper_bound: est + err,
                            lower_bound: est - err,
                        });
                    }
                }
            }
            RabitqBits::Bits1 => {
                let words = self.header.padded_dim.div_ceil(64);
                let vec_bytes = words * 8;
                let mut v_bits = vec![0u64; words];

                for idx in 0..count {
                    let vec_slot = le_u32(part_bytes, idx * 4);
                    if vec_slot as usize >= self.header.num_vecs {
                        return Err(KallimaError::CorruptArtifact(
                            "KRBQ slot out of bounds".into(),
                        ));
                    }
                    if !allow_fn(vec_slot) {
                        continue;
                    }
                    let c_base_off = codes_off + idx * vec_bytes;
                    let mut pop_v = 0u32;
                    for (w, slot) in v_bits.iter_mut().enumerate() {
                        let val = le_u64(part_bytes, c_base_off + w * 8);
                        *slot = val;
                        pop_v += val.count_ones();
                    }
                    let q_dot_int = rabitq1_dot_u64(&pq.q1_planes[0], &v_bits)
                        + (rabitq1_dot_u64(&pq.q1_planes[1], &v_bits) << 1)
                        + (rabitq1_dot_u64(&pq.q1_planes[2], &v_bits) << 2)
                        + (rabitq1_dot_u64(&pq.q1_planes[3], &v_bits) << 3);
                    let q_dot_b = pq.q1_min * (pop_v as f32) + pq.q1_delta * (q_dot_int as f32);
                    let q_dot_bar = q_dot_b + pq.q_const_bias;

                    let f_off = factors_off + idx * 12;
                    let f_add = le_f32(part_bytes, f_off);
                    let f_rescale = le_f32(part_bytes, f_off + 4);
                    let f_error = le_f32(part_bytes, f_off + 8);
                    let est = c_base + f_add + f_rescale * q_dot_bar;
                    let err = f_error * q_res_norm;
                    out.push(RabitqCandidate {
                        vec_slot,
                        est_score: est,
                        upper_bound: est + err,
                        lower_bound: est - err,
                    });
                }
            }
        }
        Ok(())
    }

    /// Scores ONE specific vector (`in_part_idx`) inside a partition slice without scanning
    /// the rest of its 16-vector block (used for ultra-selective local pre-filter fast-path).
    pub fn score_single_in_partition(
        &self,
        part_bytes: &[u8],
        count: usize,
        in_part_idx: usize,
        pq: &RabitqPreparedQuery,
        c_base: f32,
        q_res_norm: f32,
    ) -> RabitqCandidate {
        let vec_slot = le_u32(part_bytes, in_part_idx * 4);
        let factors_off = count * 4;
        let codes_off = factors_off + count * 12;
        let f_off = factors_off + in_part_idx * 12;
        let f_add = le_f32(part_bytes, f_off);
        let f_rescale = le_f32(part_bytes, f_off + 4);
        let f_error = le_f32(part_bytes, f_off + 8);

        let q_dot_bar = match self.header.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => {
                let pad = self.header.padded_dim;
                let num_groups = pad / 4;
                let pairs = num_groups / 2;
                let plane_bytes = pairs * 16;
                let planes = self.header.bits.as_u8() as usize;
                let block_bytes = planes * plane_bytes;
                let block = in_part_idx / 16;
                let lane = in_part_idx % 16;
                let b_base = codes_off + block * block_bytes;

                let mut total = 0u32;
                for p in 0..planes {
                    let p_off = b_base + p * plane_bytes;
                    let mut acc = 0u32;
                    for k in 0..pairs {
                        let byte = part_bytes[p_off + k * 16 + lane];
                        let lo = (byte & 0x0F) as usize;
                        let hi = (byte >> 4) as usize;
                        acc += pq.lut4[(2 * k) * 16 + lo] as u32
                            + pq.lut4[(2 * k + 1) * 16 + hi] as u32;
                    }
                    total += acc << p;
                }
                pq.q_const_bias + pq.lut_delta * (total as f32)
            }
            RabitqBits::Bits1 => {
                let words = self.header.padded_dim.div_ceil(64);
                let c_base_off = codes_off + in_part_idx * words * 8;
                let mut v_bits = vec![0u64; words];
                let mut pop_v = 0u32;
                for (w, slot) in v_bits.iter_mut().enumerate() {
                    let val = le_u64(part_bytes, c_base_off + w * 8);
                    *slot = val;
                    pop_v += val.count_ones();
                }
                let q_dot_int = rabitq1_dot_u64(&pq.q1_planes[0], &v_bits)
                    + (rabitq1_dot_u64(&pq.q1_planes[1], &v_bits) << 1)
                    + (rabitq1_dot_u64(&pq.q1_planes[2], &v_bits) << 2)
                    + (rabitq1_dot_u64(&pq.q1_planes[3], &v_bits) << 3);
                pq.q1_min * (pop_v as f32) + pq.q1_delta * (q_dot_int as f32) + pq.q_const_bias
            }
        };

        let est = c_base + f_add + f_rescale * q_dot_bar;
        let err = f_error * q_res_norm;
        RabitqCandidate {
            vec_slot,
            est_score: est,
            upper_bound: est + err,
            lower_bound: est - err,
        }
    }
}

/// Computes exact byte length of one `KRBQ` partition payload.
pub fn partition_byte_len(bits: RabitqBits, padded_dim: usize, count: usize) -> Result<usize> {
    let ids_bytes = count
        .checked_mul(4)
        .ok_or_else(|| KallimaError::CorruptArtifact("partition ids overflow".into()))?;
    let factors_bytes = count
        .checked_mul(12)
        .ok_or_else(|| KallimaError::CorruptArtifact("partition factors overflow".into()))?;
    let code_bytes = match bits {
        RabitqBits::Bits4 | RabitqBits::Bits2 => {
            let num_blocks = count.div_ceil(16);
            let block_bytes = bits
                .block_bytes(padded_dim)
                .ok_or_else(|| KallimaError::CorruptArtifact("block_bytes overflow".into()))?;
            num_blocks
                .checked_mul(block_bytes)
                .ok_or_else(|| KallimaError::CorruptArtifact("partition codes overflow".into()))?
        }
        RabitqBits::Bits1 => {
            let words = padded_dim.div_ceil(64);
            count
                .checked_mul(words)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| KallimaError::CorruptArtifact("partition codes overflow".into()))?
        }
    };
    ids_bytes
        .checked_add(factors_bytes)
        .and_then(|v| v.checked_add(code_bytes))
        .ok_or_else(|| KallimaError::CorruptArtifact("partition byte_len overflow".into()))
}

#[inline]
pub fn compute_nprobe(nlist: usize, nprobe_ratio: f32) -> usize {
    if nlist <= 1 {
        return nlist;
    }
    let by_sqrt = if nlist <= 64 {
        ((nlist as f64).sqrt() * 2.2).ceil() as usize
    } else {
        ((nlist as f64).sqrt() * 1.6).ceil() as usize
    };
    let by_ratio = ((nlist as f32) * nprobe_ratio).ceil() as usize;
    // Small-to-medium nlist (e.g. 32..100) uses sqrt scaling for >= 0.99 recall;
    // large nlist (e.g. 1000) keeps probe count bounded for minimal HTTP Range egress!
    if nlist <= 160 {
        by_sqrt.max(by_ratio).clamp(1, nlist)
    } else {
        by_sqrt.min(by_ratio.max(24)).clamp(1, 48.min(nlist))
    }
}

/// Computes selectivity-aware adaptive partition probe target for filtered vector queries.
/// Under low selectivity (`< 2%`, `< 8%`, `< 25%`), true filtered Top-K neighbors lie further out
/// in Voronoi centroid rank than unfiltered Top-K; scaling the probe horizon empirically after
/// Wave 1 lifts 1% filtered Recall@10 from ~0.83 to >= 0.96-0.99 while leaving unfiltered queries
/// (and Bloom-pruned queries with small `total_ranked`) completely untouched.
#[inline]
pub fn adaptive_filtered_target_probes(
    base_nprobe: usize,
    total_ranked: usize,
    matched_so_far: usize,
    scanned_so_far: usize,
) -> usize {
    if total_ranked <= base_nprobe {
        return total_ranked;
    }
    let sel = (matched_so_far as f64) / (scanned_so_far.max(1) as f64);
    let mult = if sel < 0.02 {
        5
    } else if sel < 0.08 {
        3
    } else if sel < 0.25 {
        2
    } else {
        1
    };
    base_nprobe.saturating_mul(mult).min(total_ranked)
}

/// RAII temporary spill directory guard so failed/canceled builds never leak disk files.
struct SpillDirGuard(PathBuf);

impl Drop for SpillDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl VectorBackend for IvfRabitqVectorBackend {
    fn engine_id(&self) -> &'static str {
        self.bits.engine_id()
    }

    fn supports_adaptive_probes(&self) -> bool {
        self.default_probes
    }

    fn fusion_nprobe(&self, partitions: usize) -> Option<usize> {
        Some(compute_nprobe(partitions, self.nprobe_ratio))
    }

    fn build(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact> {
        let factory = || -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + '_>> {
            Ok(Box::new(records.iter().cloned().map(Ok)))
        };
        self.build_streaming(records.len(), dim, metric, output_path, budget, &factory)
    }

    /// 3-pass 2C2G out-of-core streaming builder (without Flag `1 << 3` filter summaries).
    fn build_streaming<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
    ) -> Result<IndexArtifact> {
        self.build_streaming_with_summaries(
            total_hint,
            dim,
            metric,
            output_path,
            budget,
            stream_factory,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_streaming_with_summaries<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
    ) -> Result<IndexArtifact> {
        self.build_metered(
            total_hint,
            dim,
            metric,
            output_path,
            budget,
            stream_factory,
            summary_for_slot,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_streaming_with_disk_budget<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        build_disk::run(disk, |meter| {
            self.build_metered(
                total_hint,
                dim,
                metric,
                output_path,
                budget,
                stream_factory,
                summary_for_slot,
                Some(meter),
            )
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>> {
        let reader = IvfRabitqVectorReader::open(artifact_path, self.nprobe_ratio)?;
        Ok(Box::new(reader))
    }
}

impl IvfRabitqVectorBackend {
    /// 3-pass 2C2G out-of-core streaming builder with optional `KRBQ` Flag `1 << 3` per-partition
    /// 80-byte filter & time-range summaries:
    /// - Pass 1: deterministic Algorithm R reservoir sampling -> SIMD K-Means++ centroids
    /// - Pass 2: stream vectors -> nearest centroid -> FWHT residual -> RaBitQ quantize ->
    ///   optional per-partition Bloom/time summary -> memory-bounded spill buffers
    /// - Pass 3: pack `KRBQ` header + f16 centroids + directory + optional summaries +
    ///   FastScan-transposed partitions + standalone tail doc_id/slot map.
    #[allow(clippy::too_many_arguments)]
    fn build_metered<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
        meter: Option<&DiskMeter>,
    ) -> Result<IndexArtifact> {
        if dim == 0 || dim > (1 << 31) {
            return Err(KallimaError::InvalidArgument(
                "KRBQ dimension or padded dimension out of u32 range".into(),
            ));
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let padded_dim = fwht_padded_dim(dim);
        // Keep trained partitions and coarse scores identical across FastScan widths.
        // The legacy sign-only codec has a different on-disk rotation seed.
        let rotation_tag = match self.bits {
            RabitqBits::Bits4 | RabitqBits::Bits2 => 4u64,
            RabitqBits::Bits1 => 1u64,
        };
        let seed_lo = 0x517C_C1B7_2722_0A95u64
            ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (rotation_tag << 48);
        let seed_hi = 0x9E37_79B9_7F4A_7C15u64
            ^ (padded_dim as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ ((metric_tag(metric) as u64) << 40);

        // =====================================================================
        // Pass 1: Count exact `n` + deterministic reservoir sampling (<= 15 MiB, budget-invariant
        //         so tight out-of-core builds remain bit-identical to large-memory builds)
        // =====================================================================
        crate::runtime::check_current_interrupt_now()?;
        let budget = budget.per_build(1);
        let est_nlist = choose_nlist(total_hint.max(1));
        let cap_15mib = (15 * 1024 * 1024) / (dim.saturating_mul(4)).max(1);
        let sample_cap = (est_nlist * 40).min(cap_15mib).clamp(2048, 8192);
        let mut reservoir: Vec<f32> = Vec::with_capacity(sample_cap.min(total_hint.max(64)) * dim);
        let mut reservoir_len = 0usize;
        let mut rng = DetRng::new(0x4B52_4251_534D_504Cu64 ^ (dim as u64));
        let mut scratch = vec![0.0f32; dim];
        let mut n = 0usize;
        let mut total_id_bytes = 0u64;

        for item in stream_factory()? {
            crate::runtime::check_current_interrupt(n)?;
            let rec = item?;
            if n == u32::MAX as usize {
                return Err(KallimaError::InvalidArgument(
                    "KRBQ vector count exceeds u32".into(),
                ));
            }
            total_id_bytes = next_id_offset(total_id_bytes, rec.doc_id.len())?;
            if rec.vector.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }
            let v = prepare_vec(&rec.vector, metric, &mut scratch);
            if reservoir_len < sample_cap {
                reservoir.extend_from_slice(v);
                reservoir_len += 1;
            } else {
                let pick = (rng.next_u64() as usize) % (n + 1);
                if pick < sample_cap {
                    reservoir[pick * dim..(pick + 1) * dim].copy_from_slice(v);
                }
            }
            n += 1;
        }

        // Empty dataset fast path
        if n == 0 {
            let mut w = build_disk::writer(output_path, 64 * 1024, meter)?;
            write_krbq_header(
                &mut w,
                &KrbqHeader {
                    version: KRBQ_VERSION,
                    bits: self.bits,
                    metric,
                    dim,
                    padded_dim,
                    num_vecs: 0,
                    nlist: 0,
                    seed_lo,
                    seed_hi,
                    centroids_off: KRBQ_HEADER_SIZE as u64,
                    dir_off: KRBQ_HEADER_SIZE as u64,
                    partitions_off: KRBQ_HEADER_SIZE as u64,
                    doc_ids_off: KRBQ_HEADER_SIZE as u64,
                    flags: KRBQ_FLAG_F16_CENTROIDS | KRBQ_FLAG_HAS_DOC_IDS | KRBQ_FLAG_HAS_SLOT_MAP,
                },
            )?;
            // Empty id_offsets (1 entry = 0)
            w.write_all(&0u32.to_le_bytes())?;
            w.flush()?;
            drop(w);
            let size_bytes = fs::metadata(output_path)?.len();
            return Ok(IndexArtifact {
                engine_id: self.engine_id().to_string(),
                path: output_path.to_path_buf(),
                size_bytes,
                doc_count: 0,
            });
        }

        // The parallel assignment uses borrowed row slices and per-row
        // winners (including the ordered merge buffer), never per-worker
        // copies of the sample matrix or centroid accumulators.
        let training_threads = if reservoir_len * 48 <= budget.writer_memory_bytes / 2 {
            budget.num_threads
        } else {
            1
        };
        let use_hierarchical = self.use_hierarchical(n);
        let (nlist, centroids, hier_plan): (usize, Vec<f32>, Option<HierarchicalPlan>) =
            if use_hierarchical {
                let target_nlist = choose_hierarchical_nlist(n);
                let (l1_cents, l2_cents, groups) = train_hierarchical_centroids(
                    &reservoir,
                    reservoir_len,
                    dim,
                    metric,
                    target_nlist,
                    training_threads,
                )?;
                let actual_nlist: usize = groups.iter().map(|g| g.leaf_count).sum();
                (
                    actual_nlist,
                    l2_cents,
                    Some(HierarchicalPlan {
                        l1_centroids: l1_cents,
                        groups,
                    }),
                )
            } else {
                let nl = choose_nlist(n);
                let c = train_kmeans_pp_samples(
                    &reservoir,
                    reservoir_len,
                    dim,
                    metric,
                    nl,
                    10,
                    training_threads,
                )?;
                (nl, c, None)
            };
        drop(reservoir);

        // Rotate all leaf centroids into FWHT domain, quantize to f16, and keep exact f16-dequantized
        // `rot_centroids_dequant` so residual quantization absorbs any f16 centroid rounding error!
        let mut rot_centroids_f16 = Vec::with_capacity(nlist * padded_dim * 2);
        let mut rot_centroids_dequant = vec![0.0f32; nlist * padded_dim];
        let mut centroid_norm_sq = Vec::with_capacity(nlist);
        let mut tmp_rot = vec![0.0f32; padded_dim];

        for c in 0..nlist {
            let src_c = &centroids[c * dim..(c + 1) * dim];
            fwht_rotate_f32(src_c, &mut tmp_rot, seed_lo, seed_hi);
            let dst_deq = &mut rot_centroids_dequant[c * padded_dim..(c + 1) * padded_dim];
            for d in 0..padded_dim {
                let h = f16::from_f32(tmp_rot[d]);
                rot_centroids_f16.extend_from_slice(&h.to_le_bytes());
                dst_deq[d] = h.to_f32();
            }
            centroid_norm_sq.push(norm_sq_f32(dst_deq));
        }

        // Rotate L1 super-centroids (when hierarchical KRBQ v2 is active).
        let (l1_rot_centroids_f16, l1_centroid_norm_sq) = if let Some(ref plan) = hier_plan {
            let n_l1 = plan.groups.len();
            let mut l1_f16 = Vec::with_capacity(n_l1 * padded_dim * 2);
            let mut l1_norms = Vec::with_capacity(n_l1);
            let mut l1_deq = vec![0.0f32; padded_dim];
            for g in 0..n_l1 {
                let src = &plan.l1_centroids[g * dim..(g + 1) * dim];
                fwht_rotate_f32(src, &mut tmp_rot, seed_lo, seed_hi);
                for d in 0..padded_dim {
                    let h = f16::from_f32(tmp_rot[d]);
                    l1_f16.extend_from_slice(&h.to_le_bytes());
                    l1_deq[d] = h.to_f32();
                }
                l1_norms.push(norm_sq_f32(&l1_deq));
            }
            (l1_f16, l1_norms)
        } else {
            (Vec::new(), Vec::new())
        };

        // =====================================================================
        // Pass 2: Stream vectors -> quantize RaBitQ (multi-thread when `budget.num_threads > 1`,
        //         100% byte-identical to single-thread!) -> memory-bounded partition spills
        // =====================================================================
        let spill_dir = output_path.with_extension(format!("krbq_spill_{}", Ulid::new()));
        fs::create_dir_all(&spill_dir)?;
        let _spill_guard = SpillDirGuard(spill_dir.clone());

        let spill_code_bytes = match self.bits {
            // Both FastScan builders stage nibbles. Only the selected planes
            // are transposed and persisted during the final streaming pass.
            RabitqBits::Bits4 | RabitqBits::Bits2 => padded_dim / 2,
            RabitqBits::Bits1 => padded_dim.div_ceil(64) * 8,
        };
        let spill_rec_bytes = 16 + spill_code_bytes;
        let (pass2_threads, batch_cap, spill_mem_budget) =
            encoding_layout(budget, dim, padded_dim, spill_code_bytes);

        let mut spill_bufs: Vec<Vec<u8>> = (0..nlist).map(|_| Vec::new()).collect();
        let mut part_counts: Vec<u32> = vec![0u32; nlist];
        let mut part_spilled: Vec<bool> = vec![false; nlist];
        let mut part_summaries: Option<Vec<KrbqPartitionSummary>> = summary_for_slot
            .is_some()
            .then(|| vec![KrbqPartitionSummary::empty(); nlist]);
        let mut total_buffered_bytes = 0usize;

        let id_offsets_path = spill_dir.join("id_offsets.bin");
        let id_bytes_path = spill_dir.join("id_bytes.bin");
        let mut id_off_writer = build_disk::writer(&id_offsets_path, 64 * 1024, meter)?;
        let mut id_bytes_writer = build_disk::writer(&id_bytes_path, 64 * 1024, meter)?;
        // Counting bytes in Pass 1 keeps the spill and final artifact byte-identical for small IDs.
        let width = IdWidth::for_bytes(total_id_bytes);
        #[cfg(test)]
        let width = if self.force_wide_ids {
            IdWidth::Wide
        } else {
            width
        };
        let mut id_bytes_cursor = 0u64;
        width.write(&mut id_off_writer, 0)?;
        let mut append_id = |slot: usize, id: &str| -> Result<()> {
            id_bytes_cursor = next_id_offset(id_bytes_cursor, id.len())?;
            if slot >= n || id_bytes_cursor > total_id_bytes {
                return Err(KallimaError::CorruptArtifact(
                    "KRBQ stream grew between passes".into(),
                ));
            }
            width.write(&mut id_off_writer, id_bytes_cursor)?;
            id_bytes_writer.write_all(id.as_bytes())?;
            Ok(())
        };

        let bits = self.bits;
        let hier_ref = hier_plan.as_ref();
        let centroids_ref = &centroids;
        let rot_deq_ref = &rot_centroids_dequant;

        let flush_spill_if_needed = |spill_bufs: &mut [Vec<u8>],
                                     part_spilled: &mut [bool],
                                     total_buffered_bytes: &mut usize|
         -> Result<()> {
            if *total_buffered_bytes >= spill_mem_budget {
                for p in 0..nlist {
                    if spill_bufs[p].len() >= 4096 {
                        append_spill_file(&spill_dir, p, &spill_bufs[p], meter)?;
                        *total_buffered_bytes -= spill_bufs[p].len();
                        spill_bufs[p].clear();
                        spill_bufs[p].shrink_to_fit();
                        part_spilled[p] = true;
                    }
                }
                if *total_buffered_bytes >= spill_mem_budget {
                    for p in 0..nlist {
                        if !spill_bufs[p].is_empty() {
                            append_spill_file(&spill_dir, p, &spill_bufs[p], meter)?;
                            *total_buffered_bytes -= spill_bufs[p].len();
                            spill_bufs[p].clear();
                            spill_bufs[p].shrink_to_fit();
                            part_spilled[p] = true;
                        }
                    }
                }
            }
            Ok(())
        };

        let mut slot_idx = 0usize;
        if pass2_threads <= 1 {
            let mut v_rot = vec![0.0f32; padded_dim];
            let mut residual = vec![0.0f32; padded_dim];
            let mut raw_code_buf = vec![0u8; spill_code_bytes];

            for item in stream_factory()? {
                crate::runtime::check_current_interrupt(slot_idx)?;
                let rec = item?;
                if rec.vector.len() != dim {
                    return Err(KallimaError::DimensionMismatch {
                        expected: dim,
                        actual: rec.vector.len(),
                    });
                }
                append_id(slot_idx, &rec.doc_id)?;

                let (best_c, f_add, f_rescale, f_error) = quantize_single_vector_into(
                    &rec.vector,
                    dim,
                    padded_dim,
                    metric,
                    bits,
                    seed_lo,
                    seed_hi,
                    centroids_ref,
                    rot_deq_ref,
                    hier_ref,
                    &mut scratch,
                    &mut v_rot,
                    &mut residual,
                    &mut raw_code_buf,
                );
                if let (Some(summary_fn), Some(ref mut sums)) =
                    (summary_for_slot, part_summaries.as_mut())
                {
                    let summary_rec = summary_fn(slot_idx);
                    sums[best_c].observe_record(&summary_rec);
                }
                let buf = &mut spill_bufs[best_c];
                buf.extend_from_slice(&(slot_idx as u32).to_le_bytes());
                buf.extend_from_slice(&f_add.to_le_bytes());
                buf.extend_from_slice(&f_rescale.to_le_bytes());
                buf.extend_from_slice(&f_error.to_le_bytes());
                buf.extend_from_slice(&raw_code_buf);
                part_counts[best_c] += 1;
                total_buffered_bytes += spill_rec_bytes;

                flush_spill_if_needed(
                    &mut spill_bufs,
                    &mut part_spilled,
                    &mut total_buffered_bytes,
                )?;
                slot_idx += 1;
            }
        } else {
            let mut batch: Vec<(usize, Vec<f32>)> = Vec::with_capacity(batch_cap);

            let commit_batch = |batch: &mut Vec<(usize, Vec<f32>)>,
                                spill_bufs: &mut [Vec<u8>],
                                part_counts: &mut [u32],
                                part_spilled: &mut [bool],
                                part_summaries: &mut Option<Vec<KrbqPartitionSummary>>,
                                total_buffered_bytes: &mut usize|
             -> Result<()> {
                if batch.is_empty() {
                    return Ok(());
                }
                type EncodedSpillRow = (usize, usize, f32, f32, f32, Vec<u8>);
                let encoded = crate::runtime::parallel_map_chunks(
                    batch,
                    pass2_threads,
                    |chunk| -> Result<Vec<EncodedSpillRow>> {
                        let mut l_scratch = vec![0.0f32; dim];
                        let mut l_v_rot = vec![0.0f32; padded_dim];
                        let mut l_residual = vec![0.0f32; padded_dim];
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(s_idx, ref vec_data) in chunk {
                            if s_idx.is_multiple_of(64) {
                                crate::runtime::check_current_interrupt_now()?;
                            }
                            let mut code = vec![0u8; spill_code_bytes];
                            let (best_c, f_add, f_rescale, f_error) = quantize_single_vector_into(
                                vec_data,
                                dim,
                                padded_dim,
                                metric,
                                bits,
                                seed_lo,
                                seed_hi,
                                centroids_ref,
                                rot_deq_ref,
                                hier_ref,
                                &mut l_scratch,
                                &mut l_v_rot,
                                &mut l_residual,
                                &mut code,
                            );
                            out.push((s_idx, best_c, f_add, f_rescale, f_error, code));
                        }
                        Ok(out)
                    },
                )?;
                for (s_idx, best_c, f_add, f_rescale, f_error, code) in encoded {
                    if let (Some(summary_fn), Some(ref mut sums)) =
                        (summary_for_slot, part_summaries.as_mut())
                    {
                        let summary_rec = summary_fn(s_idx);
                        sums[best_c].observe_record(&summary_rec);
                    }
                    let buf = &mut spill_bufs[best_c];
                    buf.extend_from_slice(&(s_idx as u32).to_le_bytes());
                    buf.extend_from_slice(&f_add.to_le_bytes());
                    buf.extend_from_slice(&f_rescale.to_le_bytes());
                    buf.extend_from_slice(&f_error.to_le_bytes());
                    buf.extend_from_slice(&code);
                    part_counts[best_c] += 1;
                    *total_buffered_bytes += spill_rec_bytes;
                    flush_spill_if_needed(spill_bufs, part_spilled, total_buffered_bytes)?;
                }
                batch.clear();
                Ok(())
            };

            for item in stream_factory()? {
                crate::runtime::check_current_interrupt(slot_idx)?;
                let rec = item?;
                if rec.vector.len() != dim {
                    return Err(KallimaError::DimensionMismatch {
                        expected: dim,
                        actual: rec.vector.len(),
                    });
                }
                append_id(slot_idx, &rec.doc_id)?;

                batch.push((slot_idx, rec.vector));
                slot_idx += 1;
                if batch.len() >= batch_cap {
                    commit_batch(
                        &mut batch,
                        &mut spill_bufs,
                        &mut part_counts,
                        &mut part_spilled,
                        &mut part_summaries,
                        &mut total_buffered_bytes,
                    )?;
                }
            }
            commit_batch(
                &mut batch,
                &mut spill_bufs,
                &mut part_counts,
                &mut part_spilled,
                &mut part_summaries,
                &mut total_buffered_bytes,
            )?;
        }

        id_off_writer.flush()?;
        id_bytes_writer.flush()?;
        drop(id_off_writer);
        drop(id_bytes_writer);
        drop(centroids);

        if slot_idx != n || id_bytes_cursor != total_id_bytes {
            return Err(KallimaError::CorruptArtifact(format!(
                "KRBQ stream changed between passes: vectors {n}/{slot_idx}, ID bytes {total_id_bytes}/{id_bytes_cursor}"
            )));
        }

        // =====================================================================
        // Pass 3: Assemble flat or 2-level hierarchical KRBQ with the selected ID offset width.
        // =====================================================================
        let centroids_off = KRBQ_HEADER_SIZE as u64;
        let has_summaries = part_summaries.is_some();
        let mut flags = KRBQ_FLAG_F16_CENTROIDS | KRBQ_FLAG_HAS_DOC_IDS | KRBQ_FLAG_HAS_SLOT_MAP;
        if has_summaries {
            flags |= KRBQ_FLAG_HAS_FILTER_SUMMARIES;
        }
        let physical_order = if self.clustered_partitions
            && clustered::supported(
                width.version(use_hierarchical),
                self.bits,
                metric,
                nlist,
                padded_dim,
            ) {
            clustered::order(
                &rot_centroids_dequant,
                padded_dim,
                budget.writer_memory_bytes,
            )?
        } else {
            None
        };
        drop(rot_centroids_dequant);

        let mut w = build_disk::writer(output_path, 128 * 1024, meter)?;

        let expected_size;
        if let Some(ref plan) = hier_plan {
            flags |= KRBQ_FLAG_HIERARCHICAL_L1;
            let n_l1 = plan.groups.len();
            let l1_sum_bytes = if has_summaries {
                (n_l1 as u64).saturating_mul(KRBQ_SUMMARY_BYTES as u64)
            } else {
                0
            };
            let dir_off = centroids_off
                + 8
                + (l1_rot_centroids_f16.len() as u64)
                + (n_l1 as u64) * 4
                + (n_l1 as u64) * (KRBQ_L1_GROUP_ENTRY_BYTES as u64)
                + l1_sum_bytes;

            // Compute L2 block layout (`[dir_off .. partitions_off]`) and rolled-up L1 summaries.
            let mut l1_entries = Vec::with_capacity(n_l1);
            let mut l1_summaries_out = if has_summaries {
                Vec::with_capacity(n_l1)
            } else {
                Vec::new()
            };
            let mut l2_cursor = dir_off;
            for gplan in &plan.groups {
                let l2_len = l2_block_byte_len(gplan.leaf_count, padded_dim, has_summaries)?;
                let l2_len_u32 = u32::try_from(l2_len).map_err(|_| {
                    KallimaError::InvalidArgument("single KRBQ v2 L2 block exceeds 4 GiB".into())
                })?;
                let mut total_vecs = 0u32;
                let mut l1_sum = KrbqPartitionSummary::empty();
                for leaf in gplan.leaf_start..gplan.leaf_start + gplan.leaf_count {
                    total_vecs = total_vecs.saturating_add(part_counts[leaf]);
                    if let Some(ref sums) = part_summaries {
                        l1_sum.merge_from(&sums[leaf]);
                    }
                }
                if has_summaries {
                    l1_summaries_out.push(l1_sum);
                }
                l1_entries.push(L1GroupEntry {
                    leaf_start: gplan.leaf_start as u32,
                    leaf_count: gplan.leaf_count as u32,
                    l2_block_off: l2_cursor,
                    l2_block_len: l2_len_u32,
                    total_vecs,
                });
                l2_cursor = l2_cursor.saturating_add(l2_len as u64);
            }
            let partitions_off = l2_cursor;

            let mut dir_entries = Vec::with_capacity(nlist);
            let mut cursor = partitions_off;
            for &cnt in &part_counts {
                let blen = partition_byte_len(self.bits, padded_dim, cnt as usize)?;
                let blen_u32 = u32::try_from(blen).map_err(|_| {
                    KallimaError::InvalidArgument("single KRBQ partition exceeds 4 GiB".into())
                })?;
                dir_entries.push(KrbqPartitionDirEntry {
                    offset: cursor,
                    byte_len: blen_u32,
                    count: cnt,
                });
                cursor = cursor.saturating_add(blen as u64);
            }
            let doc_ids_off = cursor;

            let header = KrbqHeader {
                version: width.version(true),
                bits: self.bits,
                metric,
                dim,
                padded_dim,
                num_vecs: n,
                nlist,
                seed_lo,
                seed_hi,
                centroids_off,
                dir_off,
                partitions_off,
                doc_ids_off,
                flags,
            };

            // 1. Write 80B Header + L1 Coarse Prefix (`< 512 KiB` even at 10M x 768d!)
            expected_size = header
                .fixed_bytes()?
                .checked_add(total_id_bytes)
                .ok_or_else(|| KallimaError::InvalidArgument("KRBQ file size overflow".into()))?;
            write_krbq_header(&mut w, &header)?;
            w.write_all(&(n_l1 as u32).to_le_bytes())?;
            w.write_all(&0u32.to_le_bytes())?;
            w.write_all(&l1_rot_centroids_f16)?;
            for &nsq in &l1_centroid_norm_sq {
                w.write_all(&nsq.to_le_bytes())?;
            }
            for ge in &l1_entries {
                w.write_all(&ge.leaf_start.to_le_bytes())?;
                w.write_all(&ge.leaf_count.to_le_bytes())?;
                w.write_all(&ge.l2_block_off.to_le_bytes())?;
                w.write_all(&ge.l2_block_len.to_le_bytes())?;
                w.write_all(&ge.total_vecs.to_le_bytes())?;
                w.write_all(&0u32.to_le_bytes())?;
            }
            if has_summaries {
                let mut sum_buf = [0u8; KRBQ_SUMMARY_BYTES];
                for s in &l1_summaries_out {
                    s.encode_into(&mut sum_buf);
                    w.write_all(&sum_buf)?;
                }
            }

            // 2. Write contiguous L2 Sub-Centroid Blocks (`[dir_off .. partitions_off]`)
            let stride = padded_dim * 2;
            for ge in &l1_entries {
                let ls = ge.leaf_start as usize;
                let lc = ge.leaf_count as usize;
                w.write_all(&rot_centroids_f16[ls * stride..(ls + lc) * stride])?;
                for &nsq in &centroid_norm_sq[ls..ls + lc] {
                    w.write_all(&nsq.to_le_bytes())?;
                }
                for entry in &dir_entries[ls..ls + lc] {
                    w.write_all(&entry.offset.to_le_bytes())?;
                    w.write_all(&entry.byte_len.to_le_bytes())?;
                    w.write_all(&entry.count.to_le_bytes())?;
                }
                if let Some(ref sums) = part_summaries {
                    let mut sum_buf = [0u8; KRBQ_SUMMARY_BYTES];
                    for s in &sums[ls..ls + lc] {
                        s.encode_into(&mut sum_buf);
                        w.write_all(&sum_buf)?;
                    }
                }
            }
        } else {
            let centroids_bytes = (rot_centroids_f16.len() + centroid_norm_sq.len() * 4) as u64;
            let dir_off = centroids_off + centroids_bytes;
            let summaries_bytes = if has_summaries {
                (nlist as u64).saturating_mul(KRBQ_SUMMARY_BYTES as u64)
            } else {
                0
            };
            let partitions_off = dir_off + (nlist as u64) * 16 + summaries_bytes;

            let mut dir_entries = Vec::with_capacity(nlist);
            let mut cursor = partitions_off;
            for &cnt in &part_counts {
                let blen = partition_byte_len(self.bits, padded_dim, cnt as usize)?;
                let blen_u32 = u32::try_from(blen).map_err(|_| {
                    KallimaError::InvalidArgument("single KRBQ partition exceeds 4 GiB".into())
                })?;
                dir_entries.push(KrbqPartitionDirEntry {
                    offset: cursor,
                    byte_len: blen_u32,
                    count: cnt,
                });
                cursor = cursor.saturating_add(blen as u64);
            }
            let doc_ids_off = cursor;
            if let Some(order) = &physical_order {
                flags |= KRBQ_FLAG_CLUSTERED_PARTITIONS;
                let mut offset = partitions_off;
                for &pid in order {
                    dir_entries[pid].offset = offset;
                    offset += u64::from(dir_entries[pid].byte_len);
                }
                debug_assert_eq!(offset, doc_ids_off);
            }

            let header = KrbqHeader {
                version: width.version(false),
                bits: self.bits,
                metric,
                dim,
                padded_dim,
                num_vecs: n,
                nlist,
                seed_lo,
                seed_hi,
                centroids_off,
                dir_off,
                partitions_off,
                doc_ids_off,
                flags,
            };

            expected_size = header
                .fixed_bytes()?
                .checked_add(total_id_bytes)
                .ok_or_else(|| KallimaError::InvalidArgument("KRBQ file size overflow".into()))?;
            write_krbq_header(&mut w, &header)?;
            w.write_all(&rot_centroids_f16)?;
            for &nsq in &centroid_norm_sq {
                w.write_all(&nsq.to_le_bytes())?;
            }
            for entry in &dir_entries {
                w.write_all(&entry.offset.to_le_bytes())?;
                w.write_all(&entry.byte_len.to_le_bytes())?;
                w.write_all(&entry.count.to_le_bytes())?;
            }
            if let Some(ref sums) = part_summaries {
                let mut sum_buf = [0u8; KRBQ_SUMMARY_BYTES];
                for s in sums {
                    s.encode_into(&mut sum_buf);
                    w.write_all(&sum_buf)?;
                }
            }
        }

        let mut slot_to_part: Vec<(u32, u32)> = vec![(0u32, 0u32); n];
        let mut part_records_buf: Vec<u8> = Vec::new();
        let mut block_scratch = vec![0u8; self.bits.block_bytes(padded_dim).unwrap_or(0)];

        for position in 0..nlist {
            let p = physical_order
                .as_ref()
                .map_or(position, |ids| ids[position]);
            crate::runtime::check_current_interrupt_now()?;
            let cnt = part_counts[p] as usize;
            if cnt == 0 {
                continue;
            }
            part_records_buf.clear();
            if part_spilled[p] {
                let sp_path = spill_file_path(&spill_dir, p);
                let mut f = File::open(&sp_path)?;
                f.read_to_end(&mut part_records_buf)?;
                drop(f);
                let _ = fs::remove_file(&sp_path);
            }
            if !spill_bufs[p].is_empty() {
                part_records_buf.extend_from_slice(&spill_bufs[p]);
                spill_bufs[p].clear();
                spill_bufs[p].shrink_to_fit();
            }

            if part_records_buf.len() != cnt * spill_rec_bytes {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ spill partition {p} size mismatch: expected {}, got {}",
                    cnt * spill_rec_bytes,
                    part_records_buf.len()
                )));
            }

            // 1. Write `doc_indices: [u32; cnt]` and record `slot_to_part`
            for idx in 0..cnt {
                let rec_off = idx * spill_rec_bytes;
                let vec_slot = le_u32(&part_records_buf, rec_off);
                w.write_all(&vec_slot.to_le_bytes())?;
                let location = slot_to_part.get_mut(vec_slot as usize).ok_or_else(|| {
                    KallimaError::CorruptArtifact("invalid KRBQ spill slot".into())
                })?;
                *location = (p as u32, idx as u32);
            }

            // 2. Write `factors: [(f_add, f_rescale, f_error); cnt]`
            for idx in 0..cnt {
                let rec_off = idx * spill_rec_bytes;
                w.write_all(&part_records_buf[rec_off + 4..rec_off + 16])?;
            }

            // 3. Write quantized codes
            match self.bits {
                RabitqBits::Bits4 | RabitqBits::Bits2 => {
                    let num_groups = padded_dim / 4;
                    let pairs = num_groups / 2;
                    let plane_bytes = pairs * 16;
                    let num_blocks = cnt.div_ceil(16);

                    for b in 0..num_blocks {
                        let start = b * 16;
                        let valid = (cnt - start).min(16);
                        block_scratch.fill(0);

                        for j in 0..valid {
                            let code_off = (start + j) * spill_rec_bytes + 16;
                            let packed_vec =
                                &part_records_buf[code_off..code_off + spill_code_bytes];
                            // Unpack each nibble and transpose into the selected bit planes
                            // of 4-dim nibbles paired `(2k, 2k+1)` per 16-vector block.
                            for k in 0..pairs {
                                let d_base = k * 8;
                                // 8 dims = 4 packed bytes (`packed_vec[d_base/2 .. +4]`)
                                let b0 = packed_vec[d_base / 2];
                                let b1 = packed_vec[d_base / 2 + 1];
                                let b2 = packed_vec[d_base / 2 + 2];
                                let b3 = packed_vec[d_base / 2 + 3];
                                let c: [u8; 8] = [
                                    b0 & 0x0F,
                                    b0 >> 4,
                                    b1 & 0x0F,
                                    b1 >> 4,
                                    b2 & 0x0F,
                                    b2 >> 4,
                                    b3 & 0x0F,
                                    b3 >> 4,
                                ];

                                for plane in 0..self.bits.as_u8() as usize {
                                    let lo_nib = ((c[0] >> plane) & 1)
                                        | (((c[1] >> plane) & 1) << 1)
                                        | (((c[2] >> plane) & 1) << 2)
                                        | (((c[3] >> plane) & 1) << 3);
                                    let hi_nib = ((c[4] >> plane) & 1)
                                        | (((c[5] >> plane) & 1) << 1)
                                        | (((c[6] >> plane) & 1) << 2)
                                        | (((c[7] >> plane) & 1) << 3);
                                    block_scratch[plane * plane_bytes + k * 16 + j] =
                                        lo_nib | (hi_nib << 4);
                                }
                            }
                        }
                        w.write_all(&block_scratch)?;
                    }
                }
                RabitqBits::Bits1 => {
                    for idx in 0..cnt {
                        let code_off = idx * spill_rec_bytes + 16;
                        w.write_all(&part_records_buf[code_off..code_off + spill_code_bytes])?;
                    }
                }
            }
        }

        // 4. Append the standalone ID table and trailing slot_to_part. Selective
        //    Range queries can address the latter without reading any IDs.
        {
            let mut r_off = BufReader::with_capacity(64 * 1024, File::open(&id_offsets_path)?);
            std::io::copy(&mut r_off, &mut w)?;
        }
        {
            let mut r_bytes = BufReader::with_capacity(64 * 1024, File::open(&id_bytes_path)?);
            std::io::copy(&mut r_bytes, &mut w)?;
        }
        for &(pid, in_part) in &slot_to_part {
            w.write_all(&pid.to_le_bytes())?;
            w.write_all(&in_part.to_le_bytes())?;
        }

        w.flush()?;
        drop(w);
        let size_bytes = fs::metadata(output_path)?.len();
        if size_bytes != expected_size {
            return Err(KallimaError::CorruptArtifact(
                "KRBQ spill size mismatch".into(),
            ));
        }

        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: n,
        })
    }
}

/// Narrow artifacts retain their existing hash lookup. Wide artifacts keep only slot numbers
/// on the heap, avoiding a second copy of potentially more than 4 GiB of ID strings.
enum IdLookup {
    Narrow(HashMap<String, usize>),
    Wide(Vec<u32>),
}

/// Zero-copy `mmap`-backed local reader for `KRBQ` v1/v2/v3 files.
pub struct IvfRabitqVectorReader {
    mmap: Mmap,
    coarse: KrbqCoarseIndex,
    nprobe: usize,
    id_offsets_start: usize,
    id_bytes_start: usize,
    slot_map_start: usize,
    id_to_slot: IdLookup,
}

impl IvfRabitqVectorReader {
    pub fn open(path: &Path, nprobe_ratio: f32) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Segment artifacts are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        let coarse = KrbqCoarseIndex::from_prefix_bytes(&mmap)?;
        let h = coarse.header;

        // The immutable artifact's length independently fixes the terminal offset.
        // Validate as u64 before narrowing any offset for indexing into this mapping.
        let total = h.validate_offsets(&mmap, mmap.len() as u64)?;
        let width = h.id_width();
        let id_offsets_start = h.doc_ids_off as usize;
        let slot_map_start = mmap.len() - h.num_vecs * 8;
        let id_bytes_start = slot_map_start - total as usize;
        let table = &mmap[id_offsets_start..id_bytes_start];
        let mut lookup = match width {
            IdWidth::Narrow => IdLookup::Narrow(HashMap::with_capacity(h.num_vecs)),
            IdWidth::Wide => IdLookup::Wide(Vec::with_capacity(h.num_vecs)),
        };
        let mut start = 0;
        for i in 0..h.num_vecs {
            let end = width.read(table, i + 1);
            let id = std::str::from_utf8(
                &mmap[id_bytes_start + start as usize..id_bytes_start + end as usize],
            )
            .map_err(|err| {
                KallimaError::CorruptArtifact(format!("invalid KRBQ UTF-8 doc_id: {err}"))
            })?;
            match &mut lookup {
                IdLookup::Narrow(map) => {
                    map.insert(id.to_owned(), i);
                }
                IdLookup::Wide(slots) => slots.push(i as u32),
            }
            start = end;
        }
        if let IdLookup::Wide(slots) = &mut lookup {
            // Secondary sort by slot preserves the old last-write-wins lookup for duplicate IDs.
            slots.sort_unstable_by_key(|&i| {
                let a = width.read(table, i as usize) as usize;
                let b = width.read(table, i as usize + 1) as usize;
                (&mmap[id_bytes_start + a..id_bytes_start + b], i)
            });
        }

        // Validate slot_to_part entries so query hot paths never panic on corrupt indices.
        for i in 0..h.num_vecs {
            let base = slot_map_start + i * 8;
            let pid = le_u32(&mmap, base) as usize;
            let in_part = le_u32(&mmap, base + 4) as usize;
            if pid >= h.nlist
                || in_part >= coarse.directory[pid].count as usize
                || le_u32(&mmap, coarse.directory[pid].offset as usize + in_part * 4) as usize != i
            {
                return Err(KallimaError::CorruptArtifact(format!(
                    "corrupt KRBQ slot_to_part entry at slot {i}"
                )));
            }
        }

        let nprobe = coarse.default_nprobe(nprobe_ratio);
        Ok(Self {
            mmap,
            coarse,
            nprobe,
            id_offsets_start,
            id_bytes_start,
            slot_map_start,
            id_to_slot: lookup,
        })
    }

    #[inline]
    pub fn coarse(&self) -> &KrbqCoarseIndex {
        &self.coarse
    }

    #[inline]
    fn doc_id(&self, slot: usize) -> &str {
        let width = self.coarse.header.id_width();
        let table = &self.mmap[self.id_offsets_start..self.id_bytes_start];
        let s = width.read(table, slot) as usize;
        let e = width.read(table, slot + 1) as usize;
        std::str::from_utf8(&self.mmap[self.id_bytes_start + s..self.id_bytes_start + e])
            .unwrap_or("")
    }

    fn lookup(&self, id: &str) -> Option<usize> {
        match &self.id_to_slot {
            IdLookup::Narrow(map) => map.get(id).copied(),
            IdLookup::Wide(slots) => {
                let end = slots.partition_point(|&i| self.doc_id(i as usize) <= id);
                let slot = slots[end.checked_sub(1)?] as usize;
                (self.doc_id(slot) == id).then_some(slot)
            }
        }
    }

    /// Searches and returns raw [`RabitqCandidate`]s with error bounds (for online exact rerank pruning).
    pub fn search_with_bounds(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<(String, RabitqCandidate)>> {
        if top_k == 0 || self.coarse.header.num_vecs == 0 {
            return Ok(Vec::new());
        }
        let pq = self.coarse.prepare_query(query)?;

        // Cost-guided pre-filter fast-path: for ultra-selective allow-sets below the
        // analytical break-even cutoff, sort by `(pid, in_part_idx)` for cache locality
        // and score directly with zero IVF misses; broader filters use AVX2/NEON FastScan.
        if let Some(allow_set) = filter.and_then(|f| f.exact_allow_set()) {
            let direct_cutoff = crate::types::cost_guided_direct_row_cutoff(
                self.coarse.header.num_vecs,
                self.coarse.header.dim,
                self.coarse.directory.len(),
                false,
            );
            if allow_set.len() <= direct_cutoff {
                let mut targets: Vec<(usize, usize, usize)> = Vec::with_capacity(allow_set.len());
                for id in allow_set {
                    if let Some(slot) = self.lookup(id) {
                        let base = self.slot_map_start + slot * 8;
                        let pid = le_u32(&self.mmap, base) as usize;
                        let in_part = le_u32(&self.mmap, base + 4) as usize;
                        targets.push((pid, in_part, slot));
                    }
                }
                targets.sort_unstable_by_key(|&(pid, in_part, _)| (pid, in_part));
                let mut cur_pid = usize::MAX;
                let mut cur_terms = (0.0f32, 0.0f32);
                let mut cands = Vec::with_capacity(targets.len());
                for (pid, in_part, slot) in targets {
                    if pid != cur_pid {
                        cur_pid = pid;
                        cur_terms = self.coarse.partition_query_terms(pid, &pq);
                    }
                    let dir = self.coarse.directory[pid];
                    let ps = dir.offset as usize;
                    let pe = ps + dir.byte_len as usize;
                    let cand = self.coarse.score_single_in_partition(
                        &self.mmap[ps..pe],
                        dir.count as usize,
                        in_part,
                        &pq,
                        cur_terms.0,
                        cur_terms.1,
                    );
                    cands.push((self.doc_id(slot).to_string(), cand));
                }
                cands.sort_by(|a, b| {
                    b.1.est_score
                        .total_cmp(&a.1.est_score)
                        .then_with(|| a.0.cmp(&b.0))
                });
                return Ok(cands);
            }
        }

        let ranked = self.coarse.rank_partitions(&pq);
        let is_filtered = filter.is_some();
        let min_filtered_hits = if is_filtered {
            (top_k.saturating_mul(8)).max(64)
        } else {
            0
        };
        let mut target_probes = self.nprobe.min(ranked.len());
        let mut scanned_docs = 0usize;

        let mut cands = Vec::with_capacity((top_k * 8).max(128));
        for (probe_idx, &(pid, c_base, q_res_norm)) in ranked.iter().enumerate() {
            let dir = self.coarse.directory[pid];
            let ps = dir.offset as usize;
            let pe = ps + dir.byte_len as usize;
            self.coarse.score_partition_bytes(
                &self.mmap[ps..pe],
                dir.count as usize,
                &pq,
                c_base,
                q_res_norm,
                |slot| match filter {
                    Some(pred) => pred.allows(self.doc_id(slot as usize)),
                    None => true,
                },
                &mut cands,
            )?;
            scanned_docs = scanned_docs.saturating_add(dir.count as usize);
            let probed = probe_idx + 1;
            if !is_filtered {
                if probed >= target_probes {
                    break;
                }
            } else {
                if probed == self.nprobe.min(ranked.len()) {
                    target_probes = adaptive_filtered_target_probes(
                        self.nprobe,
                        ranked.len(),
                        cands.len(),
                        scanned_docs,
                    );
                }
                if probed >= target_probes && cands.len() >= min_filtered_hits {
                    break;
                }
            }
        }

        cands.sort_by(|a, b| {
            b.est_score
                .total_cmp(&a.est_score)
                .then_with(|| a.vec_slot.cmp(&b.vec_slot))
        });

        Ok(cands
            .into_iter()
            .map(|c| (self.doc_id(c.vec_slot as usize).to_string(), c))
            .collect())
    }
}

impl VectorReader for IvfRabitqVectorReader {
    fn partition_count(&self) -> Option<usize> {
        Some(self.coarse.header.nlist)
    }

    fn engine_id(&self) -> &'static str {
        self.coarse.header.bits.engine_id()
    }

    fn dim(&self) -> usize {
        self.coarse.header.dim
    }

    fn metric(&self) -> DistanceMetric {
        self.coarse.header.metric
    }

    fn len(&self) -> usize {
        self.coarse.header.num_vecs
    }

    fn search_for_fusion(
        &self,
        query: &[f32],
        stage1_k: usize,
        rerank_exact: bool,
        predicate: &dyn DocIdPredicate,
        filter: Option<(&Filter, &ColumnCatalog, Option<&NamespaceSchema>)>,
    ) -> Result<Vec<VectorHit>> {
        let limit = stage1_k.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let allow = predicate.exact_allow_set();
        if rerank_exact
            && allow
                .is_some_and(|ids| ids.len() <= fusion::direct_limit(&self.coarse.header, limit))
        {
            // The local cutoff is at least the remote cutoff, and all allowed
            // rows fit in Stage 1. The engine will rescore every one of them.
            return self.search(query, limit, Some(predicate));
        }
        let pq = self.coarse.prepare_query(query)?;
        let filtered = allow.is_some() || filter.is_some();
        let summary = filter.map(|(f, catalog, schema)| {
            move |s: &KrbqPartitionSummary| s.may_match_filter(f, Some(catalog), schema)
        });
        let ranked = self.coarse.rank_fusion_leaves(
            &pq,
            filtered,
            fusion::ProbeBudget::base(self.nprobe),
            summary
                .as_ref()
                .map(|f| f as &dyn Fn(&KrbqPartitionSummary) -> bool),
        );
        let mut waves =
            fusion::ProbeWaves::new(self.nprobe, ranked.len(), filtered.then_some(limit));
        let mut heap = BinaryHeap::with_capacity(limit);
        let mut part = Vec::new();
        let (mut matched, mut scanned) = (0, 0);
        while let Some(wave) = waves.next(matched, scanned) {
            for &(pid, base, norm) in &ranked[wave] {
                crate::runtime::context::check_current_interrupt_now()?;
                let dir = self.coarse.directory[pid];
                let start = dir.offset as usize;
                let count = dir.count as usize;
                part.clear();
                self.coarse.score_partition_bytes(
                    &self.mmap[start..start + dir.byte_len as usize],
                    count,
                    &pq,
                    base,
                    norm,
                    |slot| predicate.allows(self.doc_id(slot as usize)),
                    &mut part,
                )?;
                scanned += count;
                matched += part.len();
                for row in &part {
                    push_top_k(&mut heap, limit, row.est_score, row.vec_slot as usize);
                }
            }
        }
        Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_owned()))
    }

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<VectorHit>> {
        self.search_partitions(query, top_k, filter, 0, None)
    }

    fn search_adaptive(
        &self,
        query: &[f32],
        top_k: usize,
        predicate: &dyn DocIdPredicate,
    ) -> Result<Vec<VectorHit>> {
        self.search_partitions(query, top_k, Some(predicate), usize::MAX, None)
    }

    fn extra_probe_scores(&self, query: &[f32]) -> Result<Vec<f32>> {
        self.coarse.extra_probe_scores(query, self.nprobe)
    }

    fn search_with_extra_probes(
        &self,
        query: &[f32],
        top_k: usize,
        predicate: &dyn DocIdPredicate,
        max_extra: usize,
    ) -> Result<Vec<VectorHit>> {
        self.search_partitions(query, top_k, Some(predicate), max_extra, None)
    }

    fn probe_multiplier_memory(&self, multiplier: usize, candidate_k: usize, gap: u64) -> u64 {
        self.coarse
            .probe_multiplier_memory(self.nprobe, multiplier, candidate_k, gap)
    }

    fn global_probe_tail(
        &self,
        query: &[f32],
        candidate_k: usize,
    ) -> Result<Option<(usize, Vec<f32>)>> {
        self.coarse
            .global_probe_tail(query, self.nprobe, candidate_k)
    }

    fn search_with_probe_cap(
        &self,
        query: &[f32],
        candidate_k: usize,
        predicate: &dyn DocIdPredicate,
        cap: usize,
    ) -> Result<Vec<VectorHit>> {
        let budget = fusion::ProbeBudget::low_dim(&self.coarse.header, self.nprobe, 4, candidate_k)
            .cap_fourth_wave(self.nprobe, Some(cap));
        self.search_expanded(query, candidate_k, predicate, budget)
    }

    fn search_with_probe_multiplier(
        &self,
        query: &[f32],
        candidate_k: usize,
        predicate: &dyn DocIdPredicate,
        multiplier: usize,
    ) -> Result<Vec<VectorHit>> {
        let budget =
            fusion::ProbeBudget::low_dim(&self.coarse.header, self.nprobe, multiplier, candidate_k);
        self.search_expanded(query, candidate_k, predicate, budget)
    }
}

impl IvfRabitqVectorReader {
    fn search_expanded(
        &self,
        query: &[f32],
        candidate_k: usize,
        predicate: &dyn DocIdPredicate,
        budget: fusion::ProbeBudget,
    ) -> Result<Vec<VectorHit>> {
        let Some(limit) = budget.exact_rows else {
            return self.search(
                query,
                crate::index::spi::vector_stage1_k(candidate_k, true),
                Some(predicate),
            );
        };
        self.search_partitions(query, limit, Some(predicate), 0, Some(budget))
    }

    fn search_partitions(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
        max_extra: usize,
        expanded: Option<fusion::ProbeBudget>,
    ) -> Result<Vec<VectorHit>> {
        if query.len() != self.coarse.header.dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.coarse.header.dim,
                actual: query.len(),
            });
        }
        if top_k == 0 || self.coarse.header.num_vecs == 0 {
            return Ok(Vec::new());
        }

        let pq = self.coarse.prepare_query(query)?;
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);

        // Cost-guided pre-filter fast-path: ultra-selective allow-sets below the analytical
        // break-even cutoff jump directly in sorted `(pid, in_part_idx)` order; broader filters
        // use AVX2/NEON FastScan probing.
        if let Some(allow_set) = filter.and_then(|f| f.exact_allow_set()) {
            let direct_cutoff = crate::types::cost_guided_direct_row_cutoff(
                self.coarse.header.num_vecs,
                self.coarse.header.dim,
                self.coarse.directory.len(),
                false,
            );
            if allow_set.len() <= direct_cutoff {
                let mut targets: Vec<(usize, usize, usize)> = Vec::with_capacity(allow_set.len());
                for id in allow_set {
                    if let Some(slot) = self.lookup(id) {
                        let base = self.slot_map_start + slot * 8;
                        let pid = le_u32(&self.mmap, base) as usize;
                        let in_part = le_u32(&self.mmap, base + 4) as usize;
                        targets.push((pid, in_part, slot));
                    }
                }
                targets.sort_unstable_by_key(|&(pid, in_part, _)| (pid, in_part));
                let mut cur_pid = usize::MAX;
                let mut cur_terms = (0.0f32, 0.0f32);
                for (pid, in_part, slot) in targets {
                    if pid != cur_pid {
                        cur_pid = pid;
                        cur_terms = self.coarse.partition_query_terms(pid, &pq);
                    }
                    let dir = self.coarse.directory[pid];
                    let ps = dir.offset as usize;
                    let pe = ps + dir.byte_len as usize;
                    let cand = self.coarse.score_single_in_partition(
                        &self.mmap[ps..pe],
                        dir.count as usize,
                        in_part,
                        &pq,
                        cur_terms.0,
                        cur_terms.1,
                    );
                    push_top_k(&mut heap, top_k, cand.est_score, slot);
                }
                return Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()));
            }
        }

        // A newer-segment overlay still masks rows, but must not trigger
        // an unbounded filtered fallback beyond the requested probe cap.
        let ranked = match expanded {
            Some(budget) => self.coarse.rank_fusion_leaves(&pq, false, budget, None),
            None => self.coarse.rank_partitions(&pq),
        };
        let is_filtered = filter.is_some() && expanded.is_none();
        let min_filtered_hits = if is_filtered {
            (top_k.saturating_mul(8)).max(64)
        } else {
            0
        };
        let mut target_probes = if let Some(budget) = expanded {
            budget.nprobe.min(ranked.len())
        } else if max_extra != 0 {
            self.coarse
                .header
                .adaptive_nprobe(self.nprobe, ranked.len(), |i| ranked[i].1)
                .min(self.nprobe.saturating_add(max_extra))
        } else {
            self.nprobe.min(ranked.len())
        };
        let mut scanned_docs = 0usize;
        let mut allowed_evaluated = 0usize;
        let mut part_cands: Vec<RabitqCandidate> = Vec::with_capacity(256);

        for (probe_idx, &(pid, c_base, q_res_norm)) in ranked.iter().enumerate() {
            if expanded.is_some() {
                crate::runtime::check_current_interrupt_now()?;
            }
            let dir = self.coarse.directory[pid];
            let ps = dir.offset as usize;
            let pe = ps + dir.byte_len as usize;
            part_cands.clear();
            self.coarse.score_partition_bytes(
                &self.mmap[ps..pe],
                dir.count as usize,
                &pq,
                c_base,
                q_res_norm,
                |slot| match filter {
                    Some(pred) => pred.allows(self.doc_id(slot as usize)),
                    None => true,
                },
                &mut part_cands,
            )?;
            allowed_evaluated += part_cands.len();
            scanned_docs = scanned_docs.saturating_add(dir.count as usize);
            for cand in &part_cands {
                push_top_k(&mut heap, top_k, cand.est_score, cand.vec_slot as usize);
            }
            let probed = probe_idx + 1;
            if !is_filtered {
                if probed >= target_probes {
                    break;
                }
            } else {
                if probed == self.nprobe.min(ranked.len()) {
                    // An expanded prefix is a floor. Keep the predicate path’s
                    // existing fallback if too few eligible candidates survive.
                    target_probes = target_probes.max(adaptive_filtered_target_probes(
                        self.nprobe,
                        ranked.len(),
                        allowed_evaluated,
                        scanned_docs,
                    ));
                }
                if probed >= target_probes && allowed_evaluated >= min_filtered_hits {
                    break;
                }
            }
        }

        Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()))
    }
}

/// Uniform extended RaBitQ quantization of rotated residual `o` against rotated centroid `c_rot`.
/// Writes packed two codes per byte (`out_packed.len() == o.len() / 2`) and returns
/// `(f_add, f_rescale, f_error)`.
fn quantize_fastscan<const MAX_CODE: u8>(
    o: &[f32],
    c_rot: &[f32],
    metric: DistanceMetric,
    out_packed: &mut [u8],
) -> (f32, f32, f32) {
    let pad = o.len();
    let r_sq = norm_sq_f32(o);
    if r_sq <= 1e-18 {
        out_packed.fill(0);
        return (0.0, 0.0, 0.0);
    }

    let r = r_sq.sqrt();
    let inv_r = 1.0 / r;
    let sqrt_pad = (pad as f32).sqrt();

    let limit = MAX_CODE as f32;
    let center = 0.5 * limit;
    // Rotated residuals are approximately Gaussian. Use a one-sigma
    // decision boundary between inner and outer levels for two bits.
    // Preserve the original 4-bit clipping and small-dimension search.
    let clip = if MAX_CODE == 3 { 1.5 } else { 2.80 };
    let best_t = if pad >= 64 {
        (center * sqrt_pad / clip) * inv_r
    } else {
        let mut max_abs = 0.0f32;
        for &x in o {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let max_unit = (max_abs * inv_r).max(1e-12);
        let small_clip = if MAX_CODE == 3 { 1.5 } else { 2.75 };
        let candidate_ts = [
            (center * sqrt_pad / small_clip) * inv_r,
            (center / max_unit) * inv_r,
        ];
        let mut chosen = candidate_ts[1];
        let mut best_cos = -1.0f32;
        for &t in &candidate_ts {
            let mut dot_ou = 0.0f32;
            let mut norm_u_sq = 0.0f32;
            for &x in o {
                let code = (x * t + center).round().clamp(0.0, limit);
                let bar = code - center;
                dot_ou += x * bar;
                norm_u_sq += bar * bar;
            }
            if norm_u_sq > 0.0 {
                let cos = (dot_ou * inv_r) / norm_u_sq.sqrt();
                if cos > best_cos {
                    best_cos = cos;
                    chosen = t;
                }
            }
        }
        chosen
    };

    let mut dot_ou = 0.0f32;
    let mut norm_u_sq = 0.0f32;
    let mut dot_cu = 0.0f32;
    for (i, out_b) in out_packed.iter_mut().enumerate().take(pad / 2) {
        let d0 = i * 2;
        let d1 = d0 + 1;
        let c0 = (o[d0] * best_t + center).round().clamp(0.0, limit) as u8;
        let c1 = (o[d1] * best_t + center).round().clamp(0.0, limit) as u8;
        *out_b = c0 | (c1 << 4);

        let b0 = (c0 as f32) - center;
        let b1 = (c1 as f32) - center;
        dot_ou += o[d0] * b0 + o[d1] * b1;
        norm_u_sq += b0 * b0 + b1 * b1;
        dot_cu += c_rot[d0] * b0 + c_rot[d1] * b1;
    }

    let norm_u = norm_u_sq.sqrt().max(1e-12);
    let alpha = ((dot_ou * inv_r) / norm_u).clamp(1e-4, 1.0);
    let scale = r / (alpha * norm_u);
    let dot_co = dot_f32(c_rot, o);
    let err_ratio = (1.0 - alpha * alpha).max(0.0).sqrt() / alpha;
    let base_err = RABITQ_ERROR_T_CONF * r * err_ratio / sqrt_pad;

    match metric {
        DistanceMetric::Cosine | DistanceMetric::Dot => (dot_co - scale * dot_cu, scale, base_err),
        DistanceMetric::L2 => (-r_sq - 2.0 * scale * dot_cu, 2.0 * scale, 2.0 * base_err),
    }
}

/// 1-bit Classic RaBitQ quantization of rotated residual `o` into packed little-endian `u64` words.
fn quantize_rabitq1(
    o: &[f32],
    c_rot: &[f32],
    metric: DistanceMetric,
    out_packed: &mut [u8],
) -> (f32, f32, f32) {
    let pad = o.len();
    let r_sq = norm_sq_f32(o);
    if r_sq <= 1e-18 {
        out_packed.fill(0);
        return (0.0, 0.0, 0.0);
    }

    let r = r_sq.sqrt();
    let inv_r = 1.0 / r;
    let words = pad.div_ceil(64);
    let mut dot_ou = 0.0f32;
    let mut dot_cu = 0.0f32;

    for w in 0..words {
        let mut bits = 0u64;
        let d_start = w * 64;
        let d_end = (d_start + 64).min(pad);
        for d in d_start..d_end {
            let x = o[d];
            if x >= 0.0 {
                bits |= 1u64 << (d - d_start);
                dot_ou += x * 0.5;
                dot_cu += c_rot[d] * 0.5;
            } else {
                dot_ou -= x * 0.5;
                dot_cu -= c_rot[d] * 0.5;
            }
        }
        out_packed[w * 8..(w + 1) * 8].copy_from_slice(&bits.to_le_bytes());
    }

    let norm_u = 0.5 * (pad as f32).sqrt();
    let alpha = ((dot_ou * inv_r) / norm_u).clamp(1e-4, 1.0);
    let scale = r / (alpha * norm_u);
    let dot_co = dot_f32(c_rot, o);
    let err_ratio = (1.0 - alpha * alpha).max(0.0).sqrt() / alpha;
    let base_err = RABITQ_ERROR_T_CONF * r * err_ratio / (pad as f32).sqrt();

    match metric {
        DistanceMetric::Cosine | DistanceMetric::Dot => (dot_co - scale * dot_cu, scale, base_err),
        DistanceMetric::L2 => (-r_sq - 2.0 * scale * dot_cu, 2.0 * scale, 2.0 * base_err),
    }
}

fn write_krbq_header<W: Write>(w: &mut W, h: &KrbqHeader) -> Result<()> {
    w.write_all(KRBQ_MAGIC)?;
    w.write_all(&h.version.to_le_bytes())?;
    w.write_all(&[h.bits.as_u8(), metric_tag(h.metric)])?;
    w.write_all(&(h.dim as u32).to_le_bytes())?;
    w.write_all(&(h.padded_dim as u32).to_le_bytes())?;
    w.write_all(&(h.num_vecs as u32).to_le_bytes())?;
    w.write_all(&(h.nlist as u32).to_le_bytes())?;
    w.write_all(&h.seed_lo.to_le_bytes())?;
    w.write_all(&h.seed_hi.to_le_bytes())?;
    w.write_all(&h.centroids_off.to_le_bytes())?;
    w.write_all(&h.dir_off.to_le_bytes())?;
    w.write_all(&h.partitions_off.to_le_bytes())?;
    w.write_all(&h.doc_ids_off.to_le_bytes())?;
    w.write_all(&h.flags.to_le_bytes())?;
    w.write_all(&0u32.to_le_bytes())?; // reserved
    Ok(())
}

#[inline]
fn spill_file_path(dir: &Path, part_id: usize) -> PathBuf {
    dir.join(format!("part_{part_id:05}.spill"))
}

fn append_spill_file(
    dir: &Path,
    part_id: usize,
    data: &[u8],
    meter: Option<&DiskMeter>,
) -> Result<()> {
    if let Some(meter) = meter {
        meter.charge(data.len())?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(spill_file_path(dir, part_id))?;
    f.write_all(data)?;
    Ok(())
}

#[inline]
fn choose_nlist(n: usize) -> usize {
    if n == 0 {
        0
    } else if n < 128 {
        1
    } else {
        ((n as f64).sqrt().round() as usize).clamp(8, 1024)
    }
}

fn metric_tag(m: DistanceMetric) -> u8 {
    match m {
        DistanceMetric::Cosine => 1,
        DistanceMetric::Dot => 2,
        DistanceMetric::L2 => 3,
    }
}

fn metric_from_tag(tag: u8) -> Result<DistanceMetric> {
    match tag {
        1 => Ok(DistanceMetric::Cosine),
        2 => Ok(DistanceMetric::Dot),
        3 => Ok(DistanceMetric::L2),
        _ => Err(KallimaError::CorruptArtifact(format!(
            "unknown KRBQ metric tag: {tag}"
        ))),
    }
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline]
fn distance_for_seeding(a: &[f32], b: &[f32], metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::Cosine => (1.0 - dot_f32(a, b)).max(0.0),
        DistanceMetric::Dot | DistanceMetric::L2 => l2_sq_f32(a, b).max(0.0),
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], dim: usize, metric: DistanceMetric) -> usize {
    let k = centroids.len() / dim;
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for c in 0..k {
        let cent = &centroids[c * dim..(c + 1) * dim];
        let score = match metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => dot_f32(v, cent),
            DistanceMetric::L2 => -l2_sq_f32(v, cent),
        };
        if score > best_score {
            best_score = score;
            best_idx = c;
        }
    }
    best_idx
}

// Pass 2 reuses the writer allowance for input vectors, scratch, encoded
// rows and spill buffers. No lane starts unless it can process a useful
// chunk. Keep the original spill floor for tiny out-of-core budgets.
fn encoding_layout(
    budget: BuildBudget,
    dim: usize,
    padded: usize,
    code: usize,
) -> (usize, usize, usize) {
    const SPILL_MIN: usize = 512 << 10;
    let total = budget.writer_memory_bytes.max(SPILL_MIN);
    let staging = (total - SPILL_MIN).min(total / 2);
    // Includes input tuple and two copies of encoded row headers while
    // merging ordered chunks. Vector data and codes are moved, never cloned.
    let row = dim * 4 + code + 192;
    let scratch = (dim + 2 * padded) * 4;
    let lanes = budget.num_threads.min(staging / (scratch + 32 * row));
    if lanes < 2 {
        return (1, 0, total);
    }
    let batch = ((staging - lanes * scratch) / row)
        .min(512 * lanes)
        .min(4096);
    (lanes, batch, total - (lanes * scratch + batch * row))
}

/// Deterministic SIMD K-Means++ over pre-prepared reservoir samples (`m * dim`).
fn train_kmeans_pp_samples(
    samples: &[f32],
    m: usize,
    dim: usize,
    metric: DistanceMetric,
    k: usize,
    iters: usize,
    threads: usize,
) -> Result<Vec<f32>> {
    if m == 0 || k == 0 {
        return Ok(vec![0.0; k * dim]);
    }

    let mut centroids = vec![0.0f32; k * dim];
    if k == 1 {
        let inv = 1.0 / (m as f32);
        for si in 0..m {
            let v = &samples[si * dim..(si + 1) * dim];
            for d in 0..dim {
                centroids[d] += v[d] * inv;
            }
        }
        if metric == DistanceMetric::Cosine {
            let norm = norm_sq_f32(&centroids).sqrt();
            if norm > 0.0 {
                for x in &mut centroids {
                    *x /= norm;
                }
            }
        }
        return Ok(centroids);
    }

    let mut rng = DetRng::new(0x4B52_4251_4B4D_0001u64 ^ (m as u64) ^ ((dim as u64) << 16));
    let first = (rng.next_u64() as usize) % m;
    centroids[0..dim].copy_from_slice(&samples[first * dim..(first + 1) * dim]);

    let mut min_dist_sq = vec![f32::INFINITY; m];
    for c in 1..k {
        crate::runtime::check_current_interrupt_now()?;
        let prev_cent = &centroids[(c - 1) * dim..c * dim];
        let mut total_weight = 0.0f64;
        for si in 0..m {
            let v = &samples[si * dim..(si + 1) * dim];
            let d = distance_for_seeding(v, prev_cent, metric);
            if d < min_dist_sq[si] {
                min_dist_sq[si] = d;
            }
            total_weight += min_dist_sq[si] as f64;
        }

        let chosen = if total_weight > 1e-12 {
            let target = rng.next_f64() * total_weight;
            let mut acc = 0.0f64;
            let mut pick = m - 1;
            for (si, &w) in min_dist_sq.iter().enumerate() {
                acc += w as f64;
                if acc >= target {
                    pick = si;
                    break;
                }
            }
            pick
        } else {
            (c * m) / k
        };
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&samples[chosen * dim..(chosen + 1) * dim]);
    }

    let mut sums = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];
    let mut assignments = vec![usize::MAX; m];

    // Only the independent nearest-neighbour decisions run in parallel.
    // Preserve the serial sample, seed, reduction and empty-cluster order.
    let rows = (threads > 1 && m >= 64 && m.saturating_mul(k).saturating_mul(dim) >= 1 << 20)
        .then(|| samples.chunks_exact(dim).collect::<Vec<_>>());
    for _ in 0..iters {
        crate::runtime::check_current_interrupt_now()?;
        let winners = rows
            .as_ref()
            .map(|rows| {
                crate::runtime::parallel_map_chunks(rows, threads, |chunk| {
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            if i.is_multiple_of(64) {
                                crate::runtime::check_current_interrupt_now()?;
                            }
                            Ok(nearest_centroid(v, &centroids, dim, metric))
                        })
                        .collect()
                })
            })
            .transpose()?;
        sums.fill(0.0);
        counts.fill(0);
        let mut changed = 0usize;

        for si in 0..m {
            let v = &samples[si * dim..(si + 1) * dim];
            let best = match &winners {
                Some(ids) => ids[si],
                None => nearest_centroid(v, &centroids, dim, metric),
            };
            if assignments[si] != best {
                assignments[si] = best;
                changed += 1;
            }
            counts[best] += 1;
            let dst = &mut sums[best * dim..(best + 1) * dim];
            for d in 0..dim {
                dst[d] += v[d];
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                let src = &sums[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    dst[d] = src[d] * inv;
                }
                if metric == DistanceMetric::Cosine {
                    let norm = norm_sq_f32(dst).sqrt();
                    if norm > 0.0 {
                        for x in dst.iter_mut() {
                            *x /= norm;
                        }
                    }
                }
            } else if let Some((largest_c, &largest_cnt)) =
                counts.iter().enumerate().max_by_key(|(_, &cnt)| cnt)
            {
                if largest_cnt >= 2 {
                    let lcent = centroids[largest_c * dim..(largest_c + 1) * dim].to_vec();
                    let mut farthest_si = None;
                    let mut farthest_d = -1.0f32;
                    for (si, &a) in assignments.iter().enumerate() {
                        if a == largest_c {
                            let v = &samples[si * dim..(si + 1) * dim];
                            let d = distance_for_seeding(v, &lcent, metric);
                            if d > farthest_d {
                                farthest_d = d;
                                farthest_si = Some(si);
                            }
                        }
                    }
                    if let Some(si) = farthest_si {
                        centroids[c * dim..(c + 1) * dim]
                            .copy_from_slice(&samples[si * dim..(si + 1) * dim]);
                    }
                }
            }
        }

        if changed * 200 <= m {
            break;
        }
    }

    Ok(centroids)
}

// ============================================================================
// KRBQ v2 2-Level Hierarchical Helpers & Local Partition Split/Merge
// ============================================================================

struct HierarchicalGroupPlan {
    leaf_start: usize,
    leaf_count: usize,
}

struct HierarchicalPlan {
    l1_centroids: Vec<f32>,
    groups: Vec<HierarchicalGroupPlan>,
}

/// Exact byte length of one `KRBQ v2` L2 sub-centroid block (`leaf_count` contiguous leaves).
pub fn l2_block_byte_len(
    leaf_count: usize,
    padded_dim: usize,
    has_summaries: bool,
) -> Result<usize> {
    let cent_bytes = leaf_count
        .checked_mul(padded_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L2 centroids overflow".into()))?;
    let norms_bytes = leaf_count
        .checked_mul(4)
        .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L2 norms overflow".into()))?;
    let dir_bytes = leaf_count
        .checked_mul(16)
        .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L2 dir overflow".into()))?;
    let sum_bytes = if has_summaries {
        leaf_count
            .checked_mul(KRBQ_SUMMARY_BYTES)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L2 summaries overflow".into()))?
    } else {
        0
    };
    cent_bytes
        .checked_add(norms_bytes)
        .and_then(|v| v.checked_add(dir_bytes))
        .and_then(|v| v.checked_add(sum_bytes))
        .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ v2 L2 block size overflow".into()))
}

#[inline]
fn choose_hierarchical_nlist(n: usize) -> usize {
    let scaled = ((n as f64).sqrt() * 2.0).round() as usize;
    let upper = (n / 8).clamp(16, MAX_HIERARCHICAL_NLIST);
    scaled.clamp(16, upper)
}

/// Deterministic 2-level hierarchical K-Means++ training:
/// 1. Trains `n_l1 <= 128` L1 super-centroids (`< 512 KiB` cold header even at `10M x 768d`).
/// 2. Partitions reservoir samples to nearest L1 super-centroid and allocates `leaf_count[g] >= 1`
///    proportionally across groups summing up to `target_nlist`.
/// 3. Trains `leaf_count[g]` L2 leaf centroids per L1 group in contiguous `[leaf_start..+leaf_count)` order.
fn train_hierarchical_centroids(
    samples: &[f32],
    m: usize,
    dim: usize,
    metric: DistanceMetric,
    target_nlist: usize,
    threads: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<HierarchicalGroupPlan>)> {
    let eff_target = target_nlist.min(m.max(1)).clamp(4, MAX_HIERARCHICAL_NLIST);
    let n_l1 = ((eff_target as f64).sqrt().round() as usize)
        .clamp(4, MAX_L1_SUPER_CENTROIDS)
        .min(eff_target);

    let l1_centroids = train_kmeans_pp_samples(samples, m, dim, metric, n_l1, 8, threads)?;

    let mut group_samples: Vec<Vec<f32>> = (0..n_l1).map(|_| Vec::new()).collect();
    let mut group_counts: Vec<usize> = vec![0usize; n_l1];
    for si in 0..m {
        let v = &samples[si * dim..(si + 1) * dim];
        let g = nearest_centroid(v, &l1_centroids, dim, metric);
        group_samples[g].extend_from_slice(v);
        group_counts[g] += 1;
    }

    // Proportional leaf allocation with >= 1 leaf per L1 group and <= group sample count (when > 0).
    let mut leaf_counts = vec![1usize; n_l1];
    let mut assigned = n_l1;
    if eff_target > n_l1 && m > 0 {
        let remaining = eff_target - n_l1;
        for g in 0..n_l1 {
            if group_counts[g] > 1 {
                let extra = ((group_counts[g] as u64 * remaining as u64) / (m as u64)) as usize;
                let max_extra = group_counts[g] - 1;
                let take = extra.min(max_extra);
                leaf_counts[g] += take;
                assigned += take;
            }
        }
        // Distribute any rounding leftovers deterministically to the largest eligible groups.
        while assigned < eff_target {
            let mut best_g = None;
            let mut best_slack = 0usize;
            for g in 0..n_l1 {
                let slack = group_counts[g].saturating_sub(leaf_counts[g]);
                if slack > best_slack {
                    best_slack = slack;
                    best_g = Some(g);
                }
            }
            match best_g {
                Some(g) => {
                    leaf_counts[g] += 1;
                    assigned += 1;
                }
                None => break,
            }
        }
    }

    let mut l2_centroids = Vec::with_capacity(assigned * dim);
    let mut groups = Vec::with_capacity(n_l1);
    let mut leaf_cursor = 0usize;
    for g in 0..n_l1 {
        let lc = leaf_counts[g].max(1);
        let gs = &group_samples[g];
        let gm = group_counts[g];
        if gm == 0 {
            l2_centroids.extend_from_slice(&l1_centroids[g * dim..(g + 1) * dim]);
            groups.push(HierarchicalGroupPlan {
                leaf_start: leaf_cursor,
                leaf_count: 1,
            });
            leaf_cursor += 1;
        } else {
            let sub_cents = train_kmeans_pp_samples(gs, gm, dim, metric, lc, 8, threads)?;
            l2_centroids.extend_from_slice(&sub_cents);
            groups.push(HierarchicalGroupPlan {
                leaf_start: leaf_cursor,
                leaf_count: lc,
            });
            leaf_cursor += lc;
        }
    }

    Ok((l1_centroids, l2_centroids, groups))
}

/// Fast 2-level centroid assignment for Pass 2 when `KRBQ v2` is active:
/// picks the top-2 nearest L1 super-centroids and scans ONLY their child L2 leaves.
#[inline]
fn nearest_centroid_hierarchical(
    v: &[f32],
    plan: &HierarchicalPlan,
    l2_centroids: &[f32],
    dim: usize,
    metric: DistanceMetric,
) -> usize {
    let n_l1 = plan.groups.len();
    let mut top1_g = 0usize;
    let mut top1_s = f32::NEG_INFINITY;
    let mut top2_g = usize::MAX;
    let mut top2_s = f32::NEG_INFINITY;

    for g in 0..n_l1 {
        let cent = &plan.l1_centroids[g * dim..(g + 1) * dim];
        let s = match metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => dot_f32(v, cent),
            DistanceMetric::L2 => -l2_sq_f32(v, cent),
        };
        if s > top1_s {
            top2_s = top1_s;
            top2_g = top1_g;
            top1_s = s;
            top1_g = g;
        } else if s > top2_s {
            top2_s = s;
            top2_g = g;
        }
    }

    let mut best_leaf = plan.groups[top1_g].leaf_start;
    let mut best_score = f32::NEG_INFINITY;
    let probe_groups = if top2_g != usize::MAX && top2_g != top1_g {
        [Some(top1_g), Some(top2_g)]
    } else {
        [Some(top1_g), None]
    };
    for g in probe_groups.into_iter().flatten() {
        let gp = &plan.groups[g];
        for leaf in gp.leaf_start..gp.leaf_start + gp.leaf_count {
            let cent = &l2_centroids[leaf * dim..(leaf + 1) * dim];
            let s = match metric {
                DistanceMetric::Cosine | DistanceMetric::Dot => dot_f32(v, cent),
                DistanceMetric::L2 => -l2_sq_f32(v, cent),
            };
            if s > best_score {
                best_score = s;
                best_leaf = leaf;
            }
        }
    }
    best_leaf
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn quantize_single_vector_into(
    raw_vec: &[f32],
    dim: usize,
    padded_dim: usize,
    metric: DistanceMetric,
    bits: RabitqBits,
    seed_lo: u64,
    seed_hi: u64,
    centroids: &[f32],
    rot_centroids_dequant: &[f32],
    hier_plan: Option<&HierarchicalPlan>,
    scratch: &mut [f32],
    v_rot: &mut [f32],
    residual: &mut [f32],
    raw_code_buf: &mut [u8],
) -> (usize, f32, f32, f32) {
    let v = prepare_vec(raw_vec, metric, scratch);
    let best_c = match hier_plan {
        Some(plan) => nearest_centroid_hierarchical(v, plan, centroids, dim, metric),
        None => nearest_centroid(v, centroids, dim, metric),
    };
    fwht_rotate_f32(v, v_rot, seed_lo, seed_hi);
    let c_rot = &rot_centroids_dequant[best_c * padded_dim..(best_c + 1) * padded_dim];
    for d in 0..padded_dim {
        residual[d] = v_rot[d] - c_rot[d];
    }
    let (f_add, f_rescale, f_error) = match bits {
        RabitqBits::Bits4 => quantize_fastscan::<15>(residual, c_rot, metric, raw_code_buf),
        RabitqBits::Bits2 => quantize_fastscan::<3>(residual, c_rot, metric, raw_code_buf),
        RabitqBits::Bits1 => quantize_rabitq1(residual, c_rot, metric, raw_code_buf),
    };
    (best_c, f_add, f_rescale, f_error)
}

/// Telemetry returned by [`rebalance_krbq_partitions`] after local split/merge rebalancing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartitionRebalanceStats {
    pub initial_partitions: usize,
    pub final_partitions: usize,
    pub splits_performed: usize,
    pub merges_performed: usize,
    pub vectors_reassigned: usize,
}

/// Deterministic local IVF partition split/merge rebalancing helper (zero global re-training!):
/// - Splits any skewed partition with `count > max_part_size` (and `count >= 2`) via local 2-means++.
/// - Merges any tiny partition with `count < min_part_size` into its nearest neighbor centroid and
///   updates the target centroid to the exact weighted mean (L2-normalized for `Cosine`).
/// - Compacts surviving partitions into dense `0..final_partitions` indices.
pub fn rebalance_krbq_partitions(
    vectors: &[f32],
    dim: usize,
    metric: DistanceMetric,
    centroids: &[f32],
    assignments: &[usize],
    min_part_size: usize,
    max_part_size: usize,
) -> Result<(Vec<f32>, Vec<usize>, PartitionRebalanceStats)> {
    if dim == 0 || !vectors.len().is_multiple_of(dim) || !centroids.len().is_multiple_of(dim) {
        return Err(KallimaError::InvalidArgument(
            "rebalance_krbq_partitions: vectors/centroids length must be a multiple of dim > 0"
                .into(),
        ));
    }
    let n = vectors.len() / dim;
    let initial_k = centroids.len() / dim;
    if assignments.len() != n {
        return Err(KallimaError::InvalidArgument(format!(
            "rebalance_krbq_partitions: assignments len {} != num_vecs {n}",
            assignments.len()
        )));
    }
    if initial_k == 0 || n == 0 {
        return Ok((
            centroids.to_vec(),
            assignments.to_vec(),
            PartitionRebalanceStats {
                initial_partitions: initial_k,
                final_partitions: initial_k,
                ..PartitionRebalanceStats::default()
            },
        ));
    }
    if assignments.iter().any(|&a| a >= initial_k) {
        return Err(KallimaError::InvalidArgument(
            "rebalance_krbq_partitions: assignment index out of bounds".into(),
        ));
    }

    let mut cur_centroids = centroids.to_vec();
    let mut cur_assign = assignments.to_vec();
    let mut members: Vec<Vec<usize>> = (0..initial_k).map(|_| Vec::new()).collect();
    for (vi, &p) in cur_assign.iter().enumerate() {
        members[p].push(vi);
    }

    let mut splits_performed = 0usize;
    let mut merges_performed = 0usize;
    let mut vectors_reassigned = 0usize;

    // 1. Local split pass: split oversized partitions (> max_part_size) using local 2-means++.
    if max_part_size >= 2 {
        let mut p = 0usize;
        let max_iters = initial_k.saturating_mul(8).max(32);
        let mut guard = 0usize;
        while p < members.len() && guard < max_iters {
            if members[p].len() > max_part_size && members[p].len() >= 2 {
                guard += 1;
                let m = members[p].len();
                let mut sub_vecs = Vec::with_capacity(m * dim);
                for &vi in &members[p] {
                    sub_vecs.extend_from_slice(&vectors[vi * dim..(vi + 1) * dim]);
                }
                let two = train_kmeans_pp_samples(&sub_vecs, m, dim, metric, 2, 6, 1)?;
                let mut left_m = Vec::with_capacity(m / 2 + 1);
                let mut right_m = Vec::with_capacity(m / 2 + 1);
                for &vi in &members[p] {
                    let v = &vectors[vi * dim..(vi + 1) * dim];
                    let side = nearest_centroid(v, &two, dim, metric);
                    if side == 0 {
                        left_m.push(vi);
                    } else {
                        right_m.push(vi);
                    }
                }
                // Guard against degenerate duplicate vectors collapsing into 1 side.
                if left_m.is_empty() || right_m.is_empty() {
                    let mid = m / 2;
                    left_m = members[p][..mid].to_vec();
                    right_m = members[p][mid..].to_vec();
                }
                let new_p = members.len();
                cur_centroids[p * dim..(p + 1) * dim].copy_from_slice(&two[0..dim]);
                cur_centroids.extend_from_slice(&two[dim..2 * dim]);
                for &vi in &right_m {
                    cur_assign[vi] = new_p;
                }
                vectors_reassigned = vectors_reassigned.saturating_add(right_m.len());
                members[p] = left_m;
                members.push(right_m);
                splits_performed += 1;
                // Re-check `p` in case it is STILL > max_part_size.
                continue;
            }
            p += 1;
        }
    }

    // 2. Local merge pass: merge underfilled partitions (< min_part_size) into nearest neighbor.
    if min_part_size > 0 {
        let mut active_count = members.iter().filter(|m| !m.is_empty()).count();
        for p in 0..members.len() {
            if active_count <= 1 {
                break;
            }
            if members[p].is_empty() || members[p].len() >= min_part_size {
                continue;
            }
            let p_cent = &cur_centroids[p * dim..(p + 1) * dim];
            let mut best_nb = None;
            let mut best_dist = f32::INFINITY;
            for (q, qm) in members.iter().enumerate() {
                if q == p || qm.is_empty() {
                    continue;
                }
                let q_cent = &cur_centroids[q * dim..(q + 1) * dim];
                let d = distance_for_seeding(p_cent, q_cent, metric);
                if d < best_dist {
                    best_dist = d;
                    best_nb = Some(q);
                }
            }
            if let Some(q) = best_nb {
                let moved = std::mem::take(&mut members[p]);
                let moved_len = moved.len();
                for vi in moved {
                    cur_assign[vi] = q;
                    members[q].push(vi);
                }
                vectors_reassigned = vectors_reassigned.saturating_add(moved_len);
                // Recompute exact mean centroid for merged partition `q`.
                let q_len = members[q].len() as f32;
                let dst = &mut cur_centroids[q * dim..(q + 1) * dim];
                dst.fill(0.0);
                for &vi in &members[q] {
                    let v = &vectors[vi * dim..(vi + 1) * dim];
                    for d in 0..dim {
                        dst[d] += v[d];
                    }
                }
                for x in dst.iter_mut() {
                    *x /= q_len;
                }
                if metric == DistanceMetric::Cosine {
                    let norm = norm_sq_f32(dst).sqrt();
                    if norm > 0.0 {
                        for x in dst.iter_mut() {
                            *x /= norm;
                        }
                    }
                }
                merges_performed += 1;
                active_count -= 1;
            }
        }
    }

    // 3. Compact non-empty partitions into dense `0..final_partitions` IDs.
    let mut remap: Vec<usize> = vec![usize::MAX; members.len()];
    let mut final_centroids = Vec::new();
    let mut next_id = 0usize;
    for (p, pm) in members.iter().enumerate() {
        if !pm.is_empty() {
            remap[p] = next_id;
            final_centroids.extend_from_slice(&cur_centroids[p * dim..(p + 1) * dim]);
            next_id += 1;
        }
    }
    for a in &mut cur_assign {
        *a = remap[*a];
    }

    Ok((
        final_centroids,
        cur_assign,
        PartitionRebalanceStats {
            initial_partitions: initial_k,
            final_partitions: next_id,
            splits_performed,
            merges_performed,
            vectors_reassigned,
        },
    ))
}

#[cfg(test)]
mod krbq_ids {
    use super::*;

    #[test]
    fn spill_denial_preserves_the_previously_admitted_prefix() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let disk = BuildDiskBudget {
            fallback_bytes: 0,
            reserve: std::sync::Arc::new(|n| {
                if n == 4 {
                    Ok(())
                } else {
                    Err(KallimaError::ResourceExhausted {
                        pool: "vector_disk",
                        requested: n,
                        available: 0,
                    })
                }
            }),
        };
        let result = build_disk::run(disk, |meter| {
            append_spill_file(dir.path(), 2, b"part", Some(meter))?;
            append_spill_file(dir.path(), 2, b"extra", Some(meter))
        });
        assert!(matches!(
            result,
            Err(KallimaError::ResourceExhausted { requested: 5, .. })
        ));
        assert_eq!(fs::read(spill_file_path(dir.path(), 2))?, b"part");
        Ok(())
    }

    #[test]
    fn two_bit_codes_use_four_levels_and_half_the_block_bytes() -> Result<()> {
        let bits = RabitqBits::Bits2;
        assert_eq!(bits.engine_id(), "ivf-rabitq-2bit-v1");
        assert_eq!(RabitqBits::from_u8(2)?, bits);
        assert!(RabitqBits::from_u8(3).is_err());
        assert!(partition_byte_len(bits, usize::MAX, 17).is_err());
        for count in [0usize, 1, 15, 16, 17, 32, 33] {
            assert_eq!(
                partition_byte_len(bits, 2048, count)?,
                count * 16 + count.div_ceil(16) * 8192
            );
        }
        let mut packed = [0xffu8; 32];
        let metric = DistanceMetric::Cosine;
        let residual = [-1.5f32, -0.5, 0.5, 1.5].repeat(16);
        let (bias, scale, err) = quantize_fastscan::<3>(&residual, &[0.; 64], metric, &mut packed);
        assert_eq!(packed, [0x10, 0x32].repeat(16).as_slice());
        assert_eq!(bias, 0.);
        assert!((scale - 1.).abs() < 1e-5 && err < 0.01);
        let factors = quantize_fastscan::<3>(&[0.; 64], &[0.; 64], metric, &mut packed);
        assert_eq!(factors, (0., 0., 0.));
        assert_eq!(packed, [0; 32]);
        Ok(())
    }

    #[test]
    fn two_bit_fastscan_matches_single_slots_and_preserves_ivf_layout() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let records: Vec<_> = (0..513)
            .map(|i| VectorRecord {
                doc_id: format!("r{i}"),
                vector: (0..67)
                    .map(|j| ((i * 19 + j * 7 + i * j) % 103) as f32 - 51.)
                    .collect(),
            })
            .collect();
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::Dot,
            DistanceMetric::L2,
        ] {
            let open = |backend: IvfRabitqVectorBackend| -> Result<_> {
                let path = tmp.path().join(backend.engine_id());
                backend.build(&records, 67, metric, &path, &BuildBudget::default())?;
                IvfRabitqVectorReader::open(&path, 1.0)
            };
            let before = open(IvfRabitqVectorBackend::new_4bit())?;
            let after = open(IvfRabitqVectorBackend::new_2bit())?;
            assert_eq!(after.mmap[6], 2);
            assert!(after.mmap.len() < before.mmap.len());
            assert_eq!(
                before.coarse.rot_centroids_f16,
                after.coarse.rot_centroids_f16
            );
            assert_eq!(
                &before.mmap[before.slot_map_start..],
                &after.mmap[after.slot_map_start..]
            );
            let c = &after.coarse;
            let pq = c.prepare_query(&records[17].vector)?;
            let mut seen = 0;
            for (p, base, norm) in c.rank_partitions(&pq) {
                let d = c.directory[p];
                let count = d.count as usize;
                let part = &after.mmap[d.offset as usize..][..d.byte_len as usize];
                let mut hits = Vec::new();
                c.score_partition_bytes(part, count, &pq, base, norm, |_| true, &mut hits)?;
                assert_eq!(hits.len(), count);
                seen += count;
                for (i, hit) in hits.iter().enumerate() {
                    let row = c.score_single_in_partition(part, count, i, &pq, base, norm);
                    assert_eq!(hit.vec_slot, row.vec_slot);
                    assert_eq!(hit.est_score, row.est_score);
                    assert_eq!(hit.upper_bound, row.upper_bound);
                    assert_eq!(hit.lower_bound, row.lower_bound);
                }
                let short = &part[..part.len() - 1];
                let mut out = Vec::new();
                assert!(c
                    .score_partition_prefix(short, count, &pq, base, norm, |_| true, &mut out)
                    .is_err());
                out.clear();
                c.score_partition_prefix(
                    &part[..count * 16],
                    count,
                    &pq,
                    base,
                    norm,
                    |_| false,
                    &mut out,
                )?;
                assert!(out.is_empty());
            }
            assert_eq!(seen, records.len());
        }
        Ok(())
    }

    #[test]
    fn hierarchical_switch_counts_rows_per_physical_segment() {
        for backend in [
            IvfRabitqVectorBackend::new_4bit(),
            IvfRabitqVectorBackend::new_2bit(),
            IvfRabitqVectorBackend::new_1bit(),
        ] {
            assert!(!backend.use_hierarchical(500_000));
            assert!(backend.use_hierarchical(500_001));
            let forced = backend.with_hierarchical_threshold(0);
            assert!(!forced.use_hierarchical(63));
            assert!(forced.use_hierarchical(64));
            assert!(!forced
                .with_hierarchical_threshold(usize::MAX)
                .use_hierarchical(1_000_000));
        }
    }

    #[test]
    fn bounded_assignments_match_sequential_reduction_bit_for_bit() -> Result<()> {
        let mut budget = BuildBudget {
            num_threads: 4,
            writer_memory_bytes: 512 << 10,
        };
        assert_eq!(encoding_layout(budget, 1536, 2048, 1024), (1, 0, 512 << 10));
        budget.writer_memory_bytes = 2 << 20;
        let (lanes, batch, spill) = encoding_layout(budget, 1536, 2048, 1024);
        assert!((2..=4).contains(&lanes));
        assert!(batch >= 32 * lanes && spill >= 512 << 10);
        assert!(
            spill + lanes * (1536 + 2 * 2048) * 4 + batch * (1536 * 4 + 1024 + 192)
                <= budget.writer_memory_bytes
        );
        let (m, dim) = (256, 256);
        let samples: Vec<_> = (0..m * dim)
            .map(|i| ((i * 97 + i / dim) % 257) as f32 / 256.0)
            .collect();
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::Dot,
            DistanceMetric::L2,
        ] {
            let one = train_kmeans_pp_samples(&samples, m, dim, metric, 16, 3, 1)?;
            let many = train_kmeans_pp_samples(&samples, m, dim, metric, 16, 3, 4)?;
            assert!(one
                .into_iter()
                .map(f32::to_bits)
                .eq(many.into_iter().map(f32::to_bits)));
        }
        Ok(())
    }

    fn build(path: &Path, hierarchical: bool, wide: bool) -> Vec<VectorRecord> {
        let mut backend = IvfRabitqVectorBackend::new(
            if hierarchical {
                RabitqBits::Bits1
            } else {
                RabitqBits::Bits4
            },
            1.0,
        )
        .with_hierarchical_threshold(if hierarchical { 0 } else { usize::MAX });
        backend.force_wide_ids = wide;
        let records: Vec<_> = (0..72)
            .map(|i| VectorRecord {
                doc_id: if i == 1 || i == 69 {
                    "雪🦋".into()
                } else {
                    format!("id-{}", 72 - i)
                },
                vector: vec![1., (i % 9) as f32, (i / 9) as f32],
            })
            .collect();
        let budget = BuildBudget {
            num_threads: if hierarchical { 2 } else { 1 },
            ..BuildBudget::default()
        };
        backend
            .build(&records, 3, DistanceMetric::Dot, path, &budget)
            .unwrap();
        records
    }

    #[test]
    fn shared_probe_proposals_stop_at_the_last_nonempty_leaf() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("vec");
        build(&path, false, false);
        let mut coarse = KrbqCoarseIndex::from_prefix_bytes(&fs::read(path)?)?;
        // Construct only a coarse directory. No data partition is needed
        // to decide whether extra probes are worthwhile.
        let dim = 1536;
        let nlist = 200;
        coarse.header.dim = dim;
        coarse.header.metric = DistanceMetric::Cosine;
        coarse.header.padded_dim = fwht_padded_dim(dim);
        coarse.header.nlist = nlist;
        let mut query = vec![0.0; dim];
        query[0] = 1.0;
        let pq = coarse.prepare_query(&query)?;
        let centroid: Vec<_> = pq
            .q_rot
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        coarse.rot_centroids_f16 = centroid.repeat(nlist);
        coarse.centroid_norm_sq = vec![1.0; nlist];
        coarse.directory = vec![
            KrbqPartitionDirEntry {
                offset: 0,
                byte_len: 0,
                count: 1
            };
            nlist
        ];
        let base = coarse.default_nprobe(0.16);
        let scores = coarse.extra_probe_scores(&query, base)?;
        assert_eq!((base, scores.len()), (23, 18));
        assert!(scores.iter().all(|s| s.is_finite() && *s > 0.0));
        for entry in &mut coarse.directory[base + 2..] {
            entry.count = 0;
        }
        assert_eq!(coarse.extra_probe_scores(&query, base)?, scores[..2]);
        coarse.directory[base - 1..].fill(KrbqPartitionDirEntry {
            offset: 0,
            byte_len: 0,
            count: 0,
        });
        assert!(coarse.extra_probe_scores(&query, base)?.is_empty());
        assert!(coarse.extra_probe_scores(&query[1..], base).is_err());
        Ok(())
    }

    #[test]
    fn adaptive_probes_preserve_explicit_backend_ratios() {
        assert!(IvfRabitqVectorBackend::new_4bit().supports_adaptive_probes());
        assert!(IvfRabitqVectorBackend::new_2bit().supports_adaptive_probes());
        assert!(!IvfRabitqVectorBackend::new_1bit().supports_adaptive_probes());
        for ratio in [0.02, 0.16, 1.0] {
            let backend = IvfRabitqVectorBackend::new(RabitqBits::Bits4, ratio);
            assert!(!backend.supports_adaptive_probes());
        }
    }

    #[test]
    fn low_dim_probes_bound_flat_and_hierarchical_queries() -> Result<()> {
        use fusion::ProbeBudget;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("vec");
        build(&path, true, false);
        let mut coarse = KrbqCoarseIndex::from_prefix_bytes(&fs::read(path)?)?;
        let group = coarse.l1_groups[0];
        coarse.l1_groups.resize(47, group);
        let h = KrbqHeader {
            bits: RabitqBits::Bits2,
            metric: DistanceMetric::Cosine,
            dim: 100,
            nlist: 2176,
            ..coarse.header
        };
        for (multiplier, leaves, groups, rows) in [
            (1, 48, 14, None),
            (2, 96, 28, Some(128)),
            (3, 144, 42, Some(192)),
            (4, 192, 47, Some(256)),
            (8, 384, 47, Some(256)),
        ] {
            let budget = ProbeBudget::low_dim(&h, 48, multiplier, 64);
            assert_eq!(budget.nprobe, leaves);
            assert_eq!(budget.exact_rows, rows);
            assert_eq!(coarse.initial_groups(false, 47, budget), groups);
            assert_eq!(coarse.initial_groups(true, 47, budget), 28);
        }
        coarse.header = h;
        assert_eq!(coarse.probe_multiplier_memory(48, 1, 64, 8192), 0);
        let bytes = coarse.probe_multiplier_memory(48, 2, 64, 0);
        assert!(bytes > 2 * (h.partitions_off - h.dir_off));
        assert_eq!(
            coarse.probe_multiplier_memory(48, 2, 64, 8192),
            bytes + 127 * 8192
        );
        assert_eq!(
            coarse.probe_multiplier_memory(48, 2, 64, u64::MAX),
            u64::MAX
        );
        coarse.l1_groups.resize(128, group);
        let max = ProbeBudget::low_dim(&h, 48, 8, 64);
        assert_eq!(coarse.initial_groups(false, 128, max), 64);
        let flat = KrbqHeader {
            version: KRBQ_VERSION,
            nlist: 500,
            flags: h.flags & !KRBQ_FLAG_HIERARCHICAL_L1,
            ..h
        };
        let base = compute_nprobe(500, 0.16);
        assert_eq!(base, 36);
        for (m, leaves) in [(2, 72), (4, 144), (8, 250)] {
            let budget = ProbeBudget::low_dim(&flat, base, m, 64);
            assert_eq!(budget.nprobe, leaves);
            assert_eq!(budget.exact_rows, Some(64));
        }
        for other in [
            KrbqHeader { dim: 1024, ..h },
            KrbqHeader { dim: 1536, ..h },
            KrbqHeader {
                version: KRBQ_VERSION_3,
                ..h
            },
            KrbqHeader {
                metric: DistanceMetric::Dot,
                ..h
            },
            KrbqHeader {
                bits: RabitqBits::Bits4,
                ..h
            },
            KrbqHeader { nlist: 160, ..h },
        ] {
            assert_eq!(
                ProbeBudget::low_dim(&other, 48, 4, 64),
                ProbeBudget::base(48)
            );
        }
        for (nprobe, multiplier, k) in
            [(48, 9, 64), (48, usize::MAX, 64), (49, 2, 64), (48, 2, 129)]
        {
            assert_eq!(
                ProbeBudget::low_dim(&h, nprobe, multiplier, k),
                ProbeBudget::base(nprobe)
            );
        }
        Ok(())
    }

    #[test]
    fn adaptive_probes_expansion_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vec");
        build(&path, false, false);
        let header = KrbqHeader::parse(&fs::read(path).unwrap()).unwrap();
        let h = KrbqHeader {
            dim: 1536,
            nlist: 315,
            metric: DistanceMetric::Cosine,
            ..header
        };
        // The runner-up, not the best score, is the reference. Closing
        // the gap exactly at the threshold terminates the prefix.
        let gap_at = |k| {
            h.adaptive_nprobe(29, 315, |i| match i {
                1 => 0.20,
                i if i >= 28 => {
                    if i + 1 >= k {
                        0.0
                    } else {
                        0.05
                    }
                }
                _ => panic!("unexpected rank"),
            })
        };
        assert_eq!(gap_at(29), 29);
        assert_eq!(gap_at(41), 41);
        let two = KrbqHeader {
            bits: RabitqBits::Bits2,
            ..h
        };
        assert_eq!(two.adaptive_nprobe(23, 315, |_| 0.5), 41);
        assert_eq!(gap_at(90), 52);
        assert_eq!(h.adaptive_nprobe(29, 35, |_| 0.5), 35);
        assert_eq!(h.adaptive_nprobe(24, 315, |_| 0.5), 43);
        for score in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(h.adaptive_nprobe(29, 315, |_| score), 29);
        }
        assert_eq!(
            h.adaptive_nprobe(29, 315, |i| if i == 1 { 0.5 } else { f32::NAN }),
            29
        );
        for other in [
            KrbqHeader { dim: 1024, ..h },
            KrbqHeader { nlist: 160, ..h },
            KrbqHeader {
                bits: RabitqBits::Bits1,
                ..h
            },
            KrbqHeader {
                metric: DistanceMetric::Dot,
                ..h
            },
            KrbqHeader {
                metric: DistanceMetric::L2,
                ..h
            },
            KrbqHeader { version: 2, ..h },
            KrbqHeader { version: 3, ..h },
        ] {
            assert_eq!(other.adaptive_nprobe(29, 315, |_| panic!("read score")), 29);
        }
        for (base, available) in [(29, 0), (0, 315), (29, 17), (29, 29), (64, 315)] {
            assert_eq!(
                h.adaptive_nprobe(base, available, |_| panic!("read score")),
                base.min(available)
            );
        }
    }

    #[test]
    fn krbq_wide_offsets_preserve_both_layouts_and_duplicate_lookup() {
        let dir = tempfile::tempdir().unwrap();
        for hierarchical in [false, true] {
            let legacy = dir.path().join("old");
            let wide = dir.path().join("wide");
            let rows = build(&legacy, hierarchical, false);
            build(&wide, hierarchical, true);
            let old = IvfRabitqVectorReader::open(&legacy, 1.0).unwrap();
            let new = IvfRabitqVectorReader::open(&wide, 1.0).unwrap();
            let h = old.coarse().header;
            assert_eq!(h.version, if hierarchical { 2 } else { 1 });
            assert_eq!(new.coarse().header.version, 3);
            assert_eq!(new.coarse().is_hierarchical(), hierarchical);
            // Reconstruct the exact expected new file independently of the offset codec.
            let mut expected = old.mmap[..h.doc_ids_off as usize].to_vec();
            expected[4..6].copy_from_slice(&3u16.to_le_bytes());
            let mut pos = 0u64;
            expected.extend_from_slice(&pos.to_le_bytes());
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(old.doc_id(i), row.doc_id);
                assert_eq!(new.doc_id(i), row.doc_id);
                pos += row.doc_id.len() as u64;
                expected.extend_from_slice(&pos.to_le_bytes());
            }
            expected.extend_from_slice(&old.mmap[old.id_bytes_start..]);
            assert_eq!(expected, &new.mmap[..]);
            for reader in [&old, &new] {
                assert_eq!(reader.lookup("雪🦋"), Some(69));
                assert_eq!(reader.lookup(""), None);
                assert_eq!(reader.lookup("id-0"), None);
                assert_eq!(reader.lookup("id-72"), Some(0));
            }
            let query = &rows[7].vector;
            assert_eq!(
                old.search(query, 10, None).unwrap(),
                new.search(query, 10, None).unwrap()
            );
        }
    }

    #[test]
    fn krbq_id_width_at_u32_boundary_without_large_allocation() {
        let limit = u64::from(u32::MAX);
        let beyond = next_id_offset(limit, 1).unwrap();
        let narrow = IdWidth::for_bytes(limit);
        let wide = IdWidth::for_bytes(beyond);
        assert_eq!((narrow.version(false), narrow.version(true)), (1, 2));
        assert_eq!((wide.version(false), wide.version(true)), (3, 3));
        let mut buf = vec![];
        narrow.write(&mut buf, limit).unwrap();
        assert_eq!(narrow.read(&buf, 0), limit);
        assert!(narrow.write(&mut buf, beyond).is_err());
        assert!(next_id_offset(u64::MAX, 1).is_err());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index");
        build(&path, false, true);
        let mut bytes = fs::read(path).unwrap();
        let h = KrbqHeader::parse(&bytes).unwrap();
        bytes.truncate(h.doc_ids_off as usize);
        for i in 0..=h.num_vecs {
            let offset = match i {
                0 => 0,
                1 => limit,
                _ => beyond,
            };
            wide.write(&mut bytes, offset).unwrap();
            assert_eq!(wide.read(&bytes[h.doc_ids_off as usize..], i), offset);
        }
        let logical_len = h.fixed_bytes().unwrap() + beyond;
        assert_eq!(h.validate_offsets(&bytes, logical_len).unwrap(), beyond);
        assert!(h.validate_offsets(&bytes, logical_len - 1).is_err());
        assert!(h.validate_offsets(&bytes, logical_len + 1).is_err());
    }

    #[test]
    fn krbq_rejects_corrupt_offsets_slots_and_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index");
        for wide in [false, true] {
            build(&path, false, wide);
            let valid = fs::read(&path).unwrap();
            let h = KrbqHeader::parse(&valid).unwrap();
            let start = h.doc_ids_off as usize;
            let width = h.id_width().bytes();
            let reject = |bytes: &[u8]| {
                fs::write(&path, bytes).unwrap();
                assert!(matches!(
                    IvfRabitqVectorReader::open(&path, 1.0),
                    Err(KallimaError::CorruptArtifact(_))
                ));
            };
            for (offset, bytes) in [
                (4, 99u16.to_le_bytes().to_vec()),
                (64, u64::MAX.to_le_bytes().to_vec()),
                (h.dir_off as usize, u64::MAX.to_le_bytes().to_vec()),
                (h.partitions_off as usize, u32::MAX.to_le_bytes().to_vec()),
                (start, vec![1]),
                (start + 2 * width, vec![1]),
                (start + width, vec![255; width]),
                (start + h.num_vecs * width, vec![0; width]),
                (start + (h.num_vecs + 1) * width, vec![255]),
            ] {
                let mut bad = valid.clone();
                bad[offset..offset + bytes.len()].copy_from_slice(&bytes);
                reject(&bad);
            }
            reject(&valid[..start + width - 1]);
            reject(&valid[..valid.len() - 1]);
            let mut trailing = valid.clone();
            trailing.push(0);
            reject(&trailing);
        }
    }
}
