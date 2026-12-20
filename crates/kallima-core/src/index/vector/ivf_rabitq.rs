//! Layer 2 Pure-Rust `ivf-rabitq-v1` Vector Backend:
//! - Deterministic 2-round FWHT orthogonal rotation (`0` bytes of rotation matrix)
//! - Extended 4-bit RaBitQ FastScan (`AVX2 _mm256_shuffle_epi8` / `NEON vqtbl1q_u8` / scalar parity)
//!   with optional 1-bit `u64` POPCNT 32x ultra-compact mode (`ivf-rabitq-1bit-v1`)
//! - Self-describing partition-addressable `KRBQ` v1 binary layout so Layer 3 can fetch ONLY
//!   `[Header + f16 Centroids + Partition Directory]` + `nprobe` hit partitions via HTTP `Range`
//! - 3-pass 2C2G out-of-core streaming builder (`VectorBackend::build_streaming`) with bounded
//!   per-partition disk spill buffers.

use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use half::f16;
use memmap2::Mmap;
use ulid::Ulid;

use crate::error::{KallimaError, Result};
use crate::index::spi::{
    canonical_attr_value_tags, BuildBudget, DocIdPredicate, IndexArtifact, VectorBackend,
    VectorFilterSummaryRecord, VectorReader,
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
pub const KRBQ_HEADER_SIZE: usize = 80;

pub const KRBQ_FLAG_F16_CENTROIDS: u32 = 1 << 0;
pub const KRBQ_FLAG_HAS_DOC_IDS: u32 = 1 << 1;
pub const KRBQ_FLAG_HAS_SLOT_MAP: u32 = 1 << 2;
/// Indicates `nlist` fixed 80-byte [`KrbqPartitionSummary`] records follow `directory` before `partitions_off`.
pub const KRBQ_FLAG_HAS_FILTER_SUMMARIES: u32 = 1 << 3;
/// Exact on-disk byte size of one [`KrbqPartitionSummary`] (`64B` Bloom + `8B` min_ts + `8B` max_ts).
pub const KRBQ_SUMMARY_BYTES: usize = 80;

/// High-confidence RaBitQ concentration multiplier (~99.86% two-sided Gaussian bound).
const RABITQ_ERROR_T_CONF: f32 = 3.2;

/// Quantization bit-width for `IvfRabitqVectorBackend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RabitqBits {
    /// 4-bit Extended RaBitQ with AVX2/NEON FastScan LUT (`8x` compression).
    Bits4,
    /// 1-bit Classic RaBitQ with `u64` POPCNT (`32x` ultra-compact compression).
    Bits1,
}

impl RabitqBits {
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            RabitqBits::Bits4 => 4,
            RabitqBits::Bits1 => 1,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            4 => Ok(RabitqBits::Bits4),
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
            RabitqBits::Bits1 => "ivf-rabitq-1bit-v1",
        }
    }
}

/// Pure-Rust IVF-RaBitQ vector backend supporting 4-bit FastScan SIMD (default) and 1-bit POPCNT.
pub struct IvfRabitqVectorBackend {
    bits: RabitqBits,
    nprobe_ratio: f32,
}

impl Default for IvfRabitqVectorBackend {
    fn default() -> Self {
        Self::new(RabitqBits::Bits4, 0.16)
    }
}

impl IvfRabitqVectorBackend {
    pub fn new(bits: RabitqBits, nprobe_ratio: f32) -> Self {
        Self {
            bits,
            nprobe_ratio: nprobe_ratio.clamp(0.02, 1.0),
        }
    }

    pub fn new_4bit() -> Self {
        Self::default()
    }

    pub fn new_1bit() -> Self {
        Self::new(RabitqBits::Bits1, 0.18)
    }
}

/// Parsed 80-byte `KRBQ` v1 file header.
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
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < KRBQ_HEADER_SIZE || &bytes[0..4] != KRBQ_MAGIC {
            return Err(KallimaError::CorruptArtifact("invalid KRBQ header".into()));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != KRBQ_VERSION {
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

        if dim == 0 || !padded_dim.is_power_of_two() || padded_dim < dim || padded_dim < 16 {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ dim or padded_dim".into(),
            ));
        }
        if centroids_off < KRBQ_HEADER_SIZE as u64
            || dir_off < centroids_off
            || partitions_off < dir_off
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KRBQ section offsets".into(),
            ));
        }

        Ok(Self {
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
        })
    }

    #[inline]
    pub fn coarse_prefix_bytes(&self) -> usize {
        self.partitions_off as usize
    }
}

/// Partition directory entry describing a contiguous byte-addressable partition inside `KRBQ`.
#[derive(Debug, Clone, Copy)]
pub struct KrbqPartitionDirEntry {
    /// Byte offset from the start of the `KRBQ` file.
    pub offset: u64,
    /// Exact byte length of this partition payload.
    pub byte_len: u32,
    /// Number of vectors stored inside this partition.
    pub count: u32,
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
    /// 4-bit FastScan `u8` LUT (`(padded_dim / 4) * 16` bytes); empty in 1-bit mode.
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

    /// Zero-false-negative pruning for Slice 12 logical [`crate::plan::expr::Expr`] predicates
    /// (supports `created_at_ms` range bounds + discrete attribute equalities + `AND`/`OR`).
    pub fn may_match_expr(
        &self,
        expr: &crate::plan::expr::Expr,
        catalog: Option<&ColumnCatalog>,
        schema: Option<&NamespaceSchema>,
    ) -> bool {
        use crate::dtype::ScalarValue;
        use crate::plan::expr::{BinaryOp, Expr};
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

/// Self-contained coarse index (`[Header + f16 Rotated Centroids + Partition Directory + Optional Summaries]`),
/// shared by BOTH local `mmap` [`IvfRabitqVectorReader`] AND Layer 3 lazy partition-level
/// HTTP `Range` cold vector queries!
#[derive(Debug, Clone)]
pub struct KrbqCoarseIndex {
    pub header: KrbqHeader,
    /// Raw little-endian `f16` rotated centroids (`nlist * padded_dim * 2` bytes).
    pub rot_centroids_f16: Vec<u8>,
    /// Squared L2 norm of each rotated centroid (`nlist` `f32`s).
    pub centroid_norm_sq: Vec<f32>,
    /// Partition directory (`nlist` entries).
    pub directory: Vec<KrbqPartitionDirEntry>,
    /// Optional per-partition 80-byte filter & time-range summaries (`nlist` entries when
    /// `KRBQ_FLAG_HAS_FILTER_SUMMARIES` is set; empty for legacy pre-Slice-16 `KRBQ` files).
    pub summaries: Vec<KrbqPartitionSummary>,
}

impl KrbqCoarseIndex {
    /// Parses `[0 .. header.partitions_off]` (from a cached `vec_header.bin` or full `mmap`).
    pub fn from_prefix_bytes(bytes: &[u8]) -> Result<Self> {
        let header = KrbqHeader::parse(bytes)?;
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
        })
    }

    #[inline]
    pub fn has_filter_summaries(&self) -> bool {
        !self.summaries.is_empty() && self.summaries.len() == self.directory.len()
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
            RabitqBits::Bits4 => {
                let num_groups = pad / 4;
                let mut lut4 = vec![0u8; num_groups * 16];
                let (sum_min, lut_delta) = rabitq_build_lut4(&q_rot, &mut lut4);
                let q_const_bias = 15.0 * sum_min - 7.5 * q_sum;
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

    /// Computes `(c_base, q_res_norm)` for partition `part_id` using hardware F16C/scalar SIMD.
    #[inline]
    pub fn partition_query_terms(&self, part_id: usize, pq: &RabitqPreparedQuery) -> (f32, f32) {
        let stride = self.header.padded_dim * 2;
        let base = part_id * stride;
        let c_bytes = &self.rot_centroids_f16[base..base + stride];
        let dot_qc = dot_f16_bytes(&pq.q_rot, c_bytes);
        let c_norm_sq = self.centroid_norm_sq[part_id];
        let l2_sq = (pq.q_norm_sq + c_norm_sq - 2.0 * dot_qc).max(0.0);
        let c_base = match self.header.metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => dot_qc,
            DistanceMetric::L2 => -l2_sq,
        };
        (c_base, l2_sq.sqrt())
    }

    /// Ranks all `nlist` partitions by query-to-centroid proximity (descending) using SIMD `dot_f16_bytes`.
    /// Returns `(part_id, c_base, q_res_norm)` for every non-empty partition.
    pub fn rank_partitions(&self, pq: &RabitqPreparedQuery) -> Vec<(usize, f32, f32)> {
        let mut out = Vec::with_capacity(self.header.nlist);
        for c in 0..self.header.nlist {
            if self.directory[c].count == 0 {
                continue;
            }
            let (c_base, q_res_norm) = self.partition_query_terms(c, pq);
            out.push((c, c_base, q_res_norm));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Ranks all non-empty partitions while pruning partitions whose [`KrbqPartitionSummary`]
    /// mathematically cannot satisfy `pred`. Returns `(surviving_ranked, pruned_count)`.
    /// When `KRBQ_FLAG_HAS_FILTER_SUMMARIES` is absent (pre-Slice-16 indexes), returns all
    /// non-empty partitions with `pruned_count == 0`.
    pub fn rank_partitions_filtered(
        &self,
        pq: &RabitqPreparedQuery,
        mut pred: impl FnMut(&KrbqPartitionSummary) -> bool,
    ) -> (Vec<(usize, f32, f32)>, usize) {
        let has_summaries = self.has_filter_summaries();
        let mut out = Vec::with_capacity(self.header.nlist);
        let mut pruned = 0usize;
        for c in 0..self.header.nlist {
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

    /// Computes recommended default `nprobe` given `nlist` and `nprobe_ratio`.
    #[inline]
    pub fn default_nprobe(&self, nprobe_ratio: f32) -> usize {
        compute_nprobe(self.header.nlist, nprobe_ratio)
    }

    /// Scores all allowed vectors in a single contiguous partition byte slice using AVX2/NEON
    /// FastScan (`Bits4`) or `u64` POPCNT (`Bits1`), appending candidates with theoretical error bounds.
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

        let factors_off = count * 4;
        let codes_off = factors_off + count * 12;

        match self.header.bits {
            RabitqBits::Bits4 => {
                let pad = self.header.padded_dim;
                let num_groups = pad / 4;
                let plane_bytes = (num_groups / 2) * 16;
                let block_bytes = 4 * plane_bytes;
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
                        if allow_fn(vec_slot) {
                            mask |= 1u16 << j;
                        }
                    }
                    if mask == 0 {
                        continue;
                    }

                    let b_base = codes_off + b * block_bytes;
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
            RabitqBits::Bits4 => {
                let pad = self.header.padded_dim;
                let num_groups = pad / 4;
                let pairs = num_groups / 2;
                let plane_bytes = pairs * 16;
                let block_bytes = 4 * plane_bytes;
                let block = in_part_idx / 16;
                let lane = in_part_idx % 16;
                let b_base = codes_off + block * block_bytes;

                let mut total = 0u32;
                for p in 0..4usize {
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
        RabitqBits::Bits4 => {
            let num_blocks = count.div_ceil(16);
            let block_bytes = 8usize
                .checked_mul(padded_dim)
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

    /// 3-pass 2C2G out-of-core streaming builder with optional `KRBQ` Flag `1 << 3` per-partition
    /// 80-byte filter & time-range summaries:
    /// - Pass 1: deterministic Algorithm R reservoir sampling -> SIMD K-Means++ centroids
    /// - Pass 2: stream vectors -> nearest centroid -> FWHT residual -> RaBitQ quantize ->
    ///   optional per-partition Bloom/time summary -> memory-bounded spill buffers
    /// - Pass 3: pack `KRBQ` header + f16 centroids + directory + optional summaries +
    ///   FastScan-transposed partitions + standalone tail doc_id/slot map.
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
        if dim == 0 {
            return Err(KallimaError::InvalidArgument(
                "vector dim must be > 0".into(),
            ));
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let padded_dim = fwht_padded_dim(dim);
        let seed_lo = 0x517C_C1B7_2722_0A95u64
            ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((self.bits.as_u8() as u64) << 48);
        let seed_hi = 0x9E37_79B9_7F4A_7C15u64
            ^ (padded_dim as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ ((metric_tag(metric) as u64) << 40);

        // =====================================================================
        // Pass 1: Count exact `n` + deterministic reservoir sampling (<= 15 MiB, budget-invariant
        //         so tight out-of-core builds remain bit-identical to large-memory builds)
        // =====================================================================
        let est_nlist = choose_nlist(total_hint.max(1));
        let cap_15mib = (15 * 1024 * 1024) / (dim.saturating_mul(4)).max(1);
        let sample_cap = (est_nlist * 40).min(cap_15mib).clamp(2048, 8192);
        let mut reservoir: Vec<f32> = Vec::with_capacity(sample_cap.min(total_hint.max(64)) * dim);
        let mut reservoir_len = 0usize;
        let mut rng = DetRng::new(0x4B52_4251_534D_504Cu64 ^ (dim as u64));
        let mut scratch = vec![0.0f32; dim];
        let mut n = 0usize;

        for item in stream_factory()? {
            let rec = item?;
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
            let file = File::create(output_path)?;
            let mut w = BufWriter::with_capacity(64 * 1024, file);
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

        let nlist = choose_nlist(n);
        let centroids = train_kmeans_pp_samples(&reservoir, reservoir_len, dim, metric, nlist, 10);
        drop(reservoir);

        // Rotate all centroids into FWHT domain, quantize to f16, and keep exact f16-dequantized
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

        // =====================================================================
        // Pass 2: Stream vectors -> quantize RaBitQ -> memory-bounded partition spills
        // =====================================================================
        let spill_dir = output_path.with_extension(format!("krbq_spill_{}", Ulid::new()));
        fs::create_dir_all(&spill_dir)?;
        let _spill_guard = SpillDirGuard(spill_dir.clone());

        let spill_code_bytes = match self.bits {
            RabitqBits::Bits4 => padded_dim / 2,
            RabitqBits::Bits1 => padded_dim.div_ceil(64) * 8,
        };
        let spill_rec_bytes = 16 + spill_code_bytes;
        let spill_mem_budget = budget.writer_memory_bytes.max(512 * 1024);

        let mut spill_bufs: Vec<Vec<u8>> = (0..nlist).map(|_| Vec::new()).collect();
        let mut part_counts: Vec<u32> = vec![0u32; nlist];
        let mut part_spilled: Vec<bool> = vec![false; nlist];
        let mut part_summaries: Option<Vec<KrbqPartitionSummary>> = summary_for_slot
            .is_some()
            .then(|| vec![KrbqPartitionSummary::empty(); nlist]);
        let mut total_buffered_bytes = 0usize;

        let id_offsets_path = spill_dir.join("id_offsets.bin");
        let id_bytes_path = spill_dir.join("id_bytes.bin");
        let mut id_off_writer =
            BufWriter::with_capacity(64 * 1024, File::create(&id_offsets_path)?);
        let mut id_bytes_writer =
            BufWriter::with_capacity(64 * 1024, File::create(&id_bytes_path)?);
        id_off_writer.write_all(&0u32.to_le_bytes())?;
        let mut id_bytes_cursor: u32 = 0;

        let mut v_rot = vec![0.0f32; padded_dim];
        let mut residual = vec![0.0f32; padded_dim];
        let mut raw_code_buf = vec![0u8; spill_code_bytes];
        let mut slot_idx = 0usize;

        for item in stream_factory()? {
            let rec = item?;
            if rec.vector.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }

            // Stream doc_id metadata directly to spill files (zero RAM growth for 1M IDs).
            let id_b = rec.doc_id.as_bytes();
            id_bytes_writer.write_all(id_b)?;
            id_bytes_cursor = id_bytes_cursor
                .checked_add(id_b.len() as u32)
                .ok_or_else(|| {
                    KallimaError::InvalidArgument("total doc_id bytes exceed u32::MAX".into())
                })?;
            id_off_writer.write_all(&id_bytes_cursor.to_le_bytes())?;

            let v = prepare_vec(&rec.vector, metric, &mut scratch);
            let best_c = nearest_centroid(v, &centroids, dim, metric);
            if let (Some(summary_fn), Some(ref mut sums)) =
                (summary_for_slot, part_summaries.as_mut())
            {
                let summary_rec = summary_fn(slot_idx);
                sums[best_c].observe_record(&summary_rec);
            }

            fwht_rotate_f32(v, &mut v_rot, seed_lo, seed_hi);
            let c_rot = &rot_centroids_dequant[best_c * padded_dim..(best_c + 1) * padded_dim];
            for d in 0..padded_dim {
                residual[d] = v_rot[d] - c_rot[d];
            }

            let (f_add, f_rescale, f_error) = match self.bits {
                RabitqBits::Bits4 => quantize_rabitq4(&residual, c_rot, metric, &mut raw_code_buf),
                RabitqBits::Bits1 => quantize_rabitq1(&residual, c_rot, metric, &mut raw_code_buf),
            };

            let buf = &mut spill_bufs[best_c];
            buf.extend_from_slice(&(slot_idx as u32).to_le_bytes());
            buf.extend_from_slice(&f_add.to_le_bytes());
            buf.extend_from_slice(&f_rescale.to_le_bytes());
            buf.extend_from_slice(&f_error.to_le_bytes());
            buf.extend_from_slice(&raw_code_buf);
            part_counts[best_c] += 1;
            total_buffered_bytes += spill_rec_bytes;

            // Spill buffered partitions to disk whenever memory hits `budget.writer_memory_bytes`!
            if total_buffered_bytes >= spill_mem_budget {
                for p in 0..nlist {
                    if spill_bufs[p].len() >= 4096 {
                        append_spill_file(&spill_dir, p, &spill_bufs[p])?;
                        total_buffered_bytes -= spill_bufs[p].len();
                        spill_bufs[p].clear();
                        spill_bufs[p].shrink_to_fit();
                        part_spilled[p] = true;
                    }
                }
                // If still above budget (e.g., many tiny partitions), flush ALL non-empty buffers.
                if total_buffered_bytes >= spill_mem_budget {
                    for p in 0..nlist {
                        if !spill_bufs[p].is_empty() {
                            append_spill_file(&spill_dir, p, &spill_bufs[p])?;
                            total_buffered_bytes -= spill_bufs[p].len();
                            spill_bufs[p].clear();
                            spill_bufs[p].shrink_to_fit();
                            part_spilled[p] = true;
                        }
                    }
                }
            }

            slot_idx += 1;
        }
        id_off_writer.flush()?;
        id_bytes_writer.flush()?;
        drop(id_off_writer);
        drop(id_bytes_writer);
        drop(centroids);
        drop(rot_centroids_dequant);

        if slot_idx != n {
            return Err(KallimaError::CorruptArtifact(format!(
                "streaming vector count changed between passes: pass1={n}, pass2={slot_idx}"
            )));
        }

        // =====================================================================
        // Pass 3: Assemble final self-describing `KRBQ` v1 file
        // =====================================================================
        let centroids_off = KRBQ_HEADER_SIZE as u64;
        let centroids_bytes = (rot_centroids_f16.len() + centroid_norm_sq.len() * 4) as u64;
        let dir_off = centroids_off + centroids_bytes;
        let summaries_bytes = if part_summaries.is_some() {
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

        let mut flags = KRBQ_FLAG_F16_CENTROIDS | KRBQ_FLAG_HAS_DOC_IDS | KRBQ_FLAG_HAS_SLOT_MAP;
        if part_summaries.is_some() {
            flags |= KRBQ_FLAG_HAS_FILTER_SUMMARIES;
        }

        let header = KrbqHeader {
            version: KRBQ_VERSION,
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

        let out_file = File::create(output_path)?;
        let mut w = BufWriter::with_capacity(128 * 1024, out_file);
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

        let mut slot_to_part: Vec<(u32, u32)> = vec![(0u32, 0u32); n];
        let mut part_records_buf: Vec<u8> = Vec::new();
        let mut block_scratch: Vec<u8> = if self.bits == RabitqBits::Bits4 {
            vec![0u8; 8 * padded_dim]
        } else {
            Vec::new()
        };

        for p in 0..nlist {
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
                slot_to_part[vec_slot as usize] = (p as u32, idx as u32);
            }

            // 2. Write `factors: [(f_add, f_rescale, f_error); cnt]`
            for idx in 0..cnt {
                let rec_off = idx * spill_rec_bytes;
                w.write_all(&part_records_buf[rec_off + 4..rec_off + 16])?;
            }

            // 3. Write quantized codes
            match self.bits {
                RabitqBits::Bits4 => {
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
                            // Unpack 4-bit code for each dim `d` and transpose into 4 bit-planes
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

                                for plane in 0..4usize {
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

        // 4. Append standalone tail (`id_offsets`, `id_bytes`, `slot_to_part`) — NEVER downloaded
        //    on Layer 3 partition-level HTTP Range cold queries!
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

        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: n,
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>> {
        let reader = IvfRabitqVectorReader::open(artifact_path, self.nprobe_ratio)?;
        Ok(Box::new(reader))
    }
}

/// Zero-copy `mmap`-backed local reader for `KRBQ` v1 files.
pub struct IvfRabitqVectorReader {
    mmap: Mmap,
    coarse: KrbqCoarseIndex,
    nprobe: usize,
    id_offsets_start: usize,
    id_bytes_start: usize,
    slot_map_start: usize,
    id_to_slot: HashMap<String, usize>,
}

impl IvfRabitqVectorReader {
    pub fn open(path: &Path, nprobe_ratio: f32) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Segment artifacts are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        let coarse = KrbqCoarseIndex::from_prefix_bytes(&mmap)?;
        let h = coarse.header;

        // Validate partition byte ranges against mmap length.
        for (i, entry) in coarse.directory.iter().enumerate() {
            let start = entry.offset as usize;
            let end = start.checked_add(entry.byte_len as usize).ok_or_else(|| {
                KallimaError::CorruptArtifact("KRBQ partition end overflow".into())
            })?;
            if end > mmap.len() {
                return Err(KallimaError::CorruptArtifact(format!(
                    "KRBQ partition {i} out of bounds: {end} > {}",
                    mmap.len()
                )));
            }
        }

        let id_offsets_start = h.doc_ids_off as usize;
        let id_offsets_len = h
            .num_vecs
            .checked_add(1)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ id_offsets overflow".into()))?;
        let id_bytes_start = id_offsets_start
            .checked_add(id_offsets_len)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ id_bytes_start overflow".into()))?;
        if id_bytes_start > mmap.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated KRBQ id_offsets table".into(),
            ));
        }

        let total_id_bytes = le_u32(&mmap, id_offsets_start + h.num_vecs * 4) as usize;
        let slot_map_start = id_bytes_start
            .checked_add(total_id_bytes)
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ slot_map_start overflow".into()))?;
        let slot_map_end = h
            .num_vecs
            .checked_mul(8)
            .and_then(|v| slot_map_start.checked_add(v))
            .ok_or_else(|| KallimaError::CorruptArtifact("KRBQ slot_map overflow".into()))?;
        if slot_map_end > mmap.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated KRBQ doc_id or slot_map tail".into(),
            ));
        }

        let mut id_to_slot = HashMap::with_capacity(h.num_vecs);
        for i in 0..h.num_vecs {
            let o0 = id_offsets_start + i * 4;
            let s = le_u32(&mmap, o0) as usize;
            let e = le_u32(&mmap, o0 + 4) as usize;
            if s > e || e > total_id_bytes {
                return Err(KallimaError::CorruptArtifact(format!(
                    "corrupt KRBQ id_offsets at slot {i}"
                )));
            }
            let id_str = std::str::from_utf8(&mmap[id_bytes_start + s..id_bytes_start + e])
                .map_err(|err| {
                    KallimaError::CorruptArtifact(format!("invalid KRBQ UTF-8 doc_id: {err}"))
                })?;
            id_to_slot.insert(id_str.to_string(), i);
        }

        // Validate slot_to_part entries so query hot paths never panic on corrupt indices.
        for i in 0..h.num_vecs {
            let base = slot_map_start + i * 8;
            let pid = le_u32(&mmap, base) as usize;
            let in_part = le_u32(&mmap, base + 4) as usize;
            if pid >= h.nlist || in_part >= coarse.directory[pid].count as usize {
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
            id_to_slot,
        })
    }

    #[inline]
    pub fn coarse(&self) -> &KrbqCoarseIndex {
        &self.coarse
    }

    #[inline]
    fn doc_id(&self, slot: usize) -> &str {
        let o0 = self.id_offsets_start + slot * 4;
        let s = le_u32(&self.mmap, o0) as usize;
        let e = le_u32(&self.mmap, o0 + 4) as usize;
        std::str::from_utf8(&self.mmap[self.id_bytes_start + s..self.id_bytes_start + e])
            .unwrap_or("")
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
                    if let Some(&slot) = self.id_to_slot.get(id) {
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

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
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
                    if let Some(&slot) = self.id_to_slot.get(id) {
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

        let ranked = self.coarse.rank_partitions(&pq);
        let is_filtered = filter.is_some();
        let min_filtered_hits = if is_filtered {
            (top_k.saturating_mul(8)).max(64)
        } else {
            0
        };
        let mut target_probes = self.nprobe.min(ranked.len());
        let mut scanned_docs = 0usize;
        let mut allowed_evaluated = 0usize;
        let mut part_cands: Vec<RabitqCandidate> = Vec::with_capacity(256);

        for (probe_idx, &(pid, c_base, q_res_norm)) in ranked.iter().enumerate() {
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
                    target_probes = adaptive_filtered_target_probes(
                        self.nprobe,
                        ranked.len(),
                        allowed_evaluated,
                        scanned_docs,
                    );
                }
                if probed >= target_probes && allowed_evaluated >= min_filtered_hits {
                    break;
                }
            }
        }

        Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()))
    }
}

/// 4-bit Extended RaBitQ quantization of rotated residual `o` against rotated centroid `c_rot`.
/// Writes packed 2-dims-per-byte 4-bit codes (`out_packed.len() == o.len() / 2`) and returns
/// `(f_add, f_rescale, f_error)`.
fn quantize_rabitq4(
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

    // After 2-round randomized FWHT, coordinates of `o / r` follow N(0, 1/pad) tightly for
    // `pad >= 64`. The analytically optimal 4-bit clipped uniform threshold is `2.80 * sigma`,
    // eliminating the multi-pass grid search (~3.5x faster build at identical ~0.9952 SQNR!).
    let best_t = if pad >= 64 {
        (7.5 * sqrt_pad / 2.80) * inv_r
    } else {
        let mut max_abs = 0.0f32;
        for &x in o {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let max_unit = (max_abs * inv_r).max(1e-12);
        let candidate_ts = [(7.5 * sqrt_pad / 2.75) * inv_r, (7.5 / max_unit) * inv_r];
        let mut chosen = candidate_ts[1];
        let mut best_cos = -1.0f32;
        for &t in &candidate_ts {
            let mut dot_ou = 0.0f32;
            let mut norm_u_sq = 0.0f32;
            for &x in o {
                let code = (x * t + 7.5).round().clamp(0.0, 15.0);
                let bar = code - 7.5;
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
        let c0 = (o[d0] * best_t + 7.5).round().clamp(0.0, 15.0) as u8;
        let c1 = (o[d1] * best_t + 7.5).round().clamp(0.0, 15.0) as u8;
        *out_b = c0 | (c1 << 4);

        let b0 = (c0 as f32) - 7.5;
        let b1 = (c1 as f32) - 7.5;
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

fn append_spill_file(dir: &Path, part_id: usize, data: &[u8]) -> Result<()> {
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

/// Deterministic SIMD K-Means++ over pre-prepared reservoir samples (`m * dim`).
fn train_kmeans_pp_samples(
    samples: &[f32],
    m: usize,
    dim: usize,
    metric: DistanceMetric,
    k: usize,
    iters: usize,
) -> Vec<f32> {
    if m == 0 || k == 0 {
        return vec![0.0; k * dim];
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
        return centroids;
    }

    let mut rng = DetRng::new(0x4B52_4251_4B4D_0001u64 ^ (m as u64) ^ ((dim as u64) << 16));
    let first = (rng.next_u64() as usize) % m;
    centroids[0..dim].copy_from_slice(&samples[first * dim..(first + 1) * dim]);

    let mut min_dist_sq = vec![f32::INFINITY; m];
    for c in 1..k {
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

    for _ in 0..iters {
        sums.fill(0.0);
        counts.fill(0);
        let mut changed = 0usize;

        for si in 0..m {
            let v = &samples[si * dim..(si + 1) * dim];
            let best = nearest_centroid(v, &centroids, dim, metric);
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

    centroids
}
