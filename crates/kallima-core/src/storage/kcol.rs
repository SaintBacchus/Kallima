mod decoded;
mod summary;
mod text_stream;
pub(crate) use decoded::DecodedChunk;
pub use summary::ScalarSummary;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Seek, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::dtype::{DType, ScalarValue};
use crate::error::{KallimaError, Result};
use crate::runtime::{MemoryManager, MemoryPoolKind, MemoryReservation};
use crate::schema::{ColumnCatalog, OVERFLOW_COLUMN_ID, OVERFLOW_COLUMN_NAME};
use crate::storage::layout::stats::{
    build_column_stats_from_docs, ColumnStats, ColumnStatsBuilder,
};
use crate::types::{is_valid_at, AttrValue, Document, Filter, ValidityScope};

pub const KCOL_MAGIC: &[u8; 4] = b"KCOL";
pub const KCOL_VERSION: u32 = 1;
pub const KCOL_BLOCK_SIZE: usize = 256;
pub const KCOL_HEADER_LEN: usize = 32;
pub const KCOL_BITMAP_MAX_CARDINALITY: usize = 4096;

/// Dense 1-bit-per-row bitset used for zero-allocation columnar filter evaluation,
/// TTL gating, deletion masking, and Bitmap/ZoneMap index operations.
#[derive(Debug, Clone)]
pub struct RowBitset {
    bits: Vec<u64>,
    len: usize,
}

impl RowBitset {
    pub fn empty(len: usize) -> Self {
        Self {
            bits: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    pub fn all(len: usize) -> Self {
        let mut bits = vec![u64::MAX; len.div_ceil(64)];
        Self::mask_tail(&mut bits, len);
        Self { bits, len }
    }

    #[inline]
    fn mask_tail(bits: &mut [u64], len: usize) {
        let rem = len % 64;
        if rem != 0 {
            if let Some(last) = bits.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < self.len {
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        if idx < self.len {
            self.bits[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn count_ones(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bits.iter().all(|&w| w == 0)
    }

    pub fn and_with(&mut self, other: &RowBitset) {
        for (a, &b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a &= b;
        }
    }

    pub fn and_not_with(&mut self, other: &RowBitset) {
        for (a, &b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a &= !b;
        }
    }

    pub fn or_with(&mut self, other: &RowBitset) {
        for (a, &b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a |= b;
        }
    }

    pub fn invert(&mut self) {
        for w in &mut self.bits {
            *w = !*w;
        }
        Self::mask_tail(&mut self.bits, self.len);
    }

    /// Loads packed little-endian raw bit bytes (`(len + 7) / 8` bytes) into a `RowBitset`.
    pub fn from_raw_bytes(raw: &[u8], len: usize) -> Self {
        let mut out = Self::empty(len);
        let full_words = raw.len() / 8;
        for w in 0..full_words.min(out.bits.len()) {
            let o = w * 8;
            out.bits[w] = u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ]);
        }
        let rem_start = full_words * 8;
        if full_words < out.bits.len() && rem_start < raw.len() {
            let mut buf = [0u8; 8];
            let rem = (raw.len() - rem_start).min(8);
            buf[..rem].copy_from_slice(&raw[rem_start..rem_start + rem]);
            out.bits[full_words] = u64::from_le_bytes(buf);
        }
        Self::mask_tail(&mut out.bits, len);
        out
    }

    pub fn iter_ones(&self) -> RowBitsetIter<'_> {
        RowBitsetIter {
            bits: &self.bits,
            word_idx: 0,
            cur_word: self.bits.first().copied().unwrap_or(0),
        }
    }
}

pub struct RowBitsetIter<'a> {
    bits: &'a [u64],
    word_idx: usize,
    cur_word: u64,
}

impl<'a> Iterator for RowBitsetIter<'a> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cur_word == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.bits.len() {
                return None;
            }
            self.cur_word = self.bits[self.word_idx];
        }
        let tz = self.cur_word.trailing_zeros();
        self.cur_word &= self.cur_word - 1;
        Some((self.word_idx as u32) * 64 + tz)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColKind {
    Bool,
    I64,
    F64,
    String,
    StringList,
    Mixed,
    /// Dynamic key-value map column (`ColumnId = 0`, `_overflow`) packing long-tail schemaless keys.
    Overflow,
}

/// Resolution result for a logical column name against a `docs.kcol` segment and [`ColumnCatalog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedPhysicalCol {
    /// Dedicated typed/indexed physical column at index `usize` inside `footer.columns`.
    Dedicated(usize),
    /// Dynamic long-tail attribute packed inside `_overflow` (`ColumnId = 0`) at index `usize`.
    Overflow(usize),
    /// Column is absent in this segment (never written, or its old `ColumnId` was dropped/replaced).
    Absent,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct ByteSpan {
    offset: u64,
    len: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct ChunkSpan {
    offset: u64,
    len: u32,
    compressed: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct I64Zone {
    min: i64,
    max: i64,
    has_any: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct F64Zone {
    min: f64,
    max: f64,
    has_any: bool,
    has_nan: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AttrColumnMeta {
    name: String,
    /// Immutable physical `ColumnId` (`>= 1` for promoted/declared columns, `0` for `_overflow`,
    /// `None` for pre-Slice-15 legacy segments that resolve by name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    column_id: Option<u32>,
    kind: ColKind,
    span: ByteSpan,
    #[serde(default)]
    dict_cardinality: u32,
    #[serde(default)]
    code_width: u8,
    #[serde(default)]
    has_bitmap_index: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    zone_i64: Vec<I64Zone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    zone_f64: Vec<F64Zone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mixed_chunks: Vec<ChunkSpan>,
    /// Compact HLL NDV + Top-16 MCV + min/max statistics embedded in footer (Slice 14, 0 extra RTT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stats: Option<ColumnStats>,
}

/// Per-256-row bi-temporal validity ZoneMap enabling zero-FN block pruning for `ValidityScope`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct BitemporalZone {
    min_from: i64,
    max_from: i64,
    any_unbounded_from: bool,
    min_until: i64,
    max_until: i64,
    any_unbounded_until: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BitemporalMeta {
    span: ByteSpan,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    zones: Vec<BitemporalZone>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActrMeta {
    span: ByteSpan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KcolFooter {
    num_docs: u32,
    block_size: u32,
    ids: ByteSpan,
    timestamps: ByteSpan,
    any_expires: bool,
    min_expires_at_ms: i64,
    max_expires_at_ms: i64,
    text_chunks: Vec<ChunkSpan>,
    columns: Vec<AttrColumnMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    created_at_stats: Option<Box<ColumnStats>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    updated_at_stats: Option<Box<ColumnStats>>,
    /// Optional bi-temporal validity + supersession section (0 bytes when unused).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bitemporal: Option<BitemporalMeta>,
    /// Optional ACT-R access reinforcement + importance section (0 bytes when unused).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    actr: Option<ActrMeta>,
}

#[inline]
fn bit_bytes(n: usize) -> usize {
    n.div_ceil(8)
}

#[inline]
fn set_bit(buf: &mut [u8], idx: usize) {
    buf[idx >> 3] |= 1u8 << (idx & 7);
}

#[inline]
fn get_bit(buf: &[u8], idx: usize) -> bool {
    let b = idx >> 3;
    b < buf.len() && (buf[b] & (1u8 << (idx & 7))) != 0
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Writes `docs` into a self-contained retrieval-native mini-columnar `docs.kcol` file
/// with dictionary-encoded strings/tags, inverted Bitmap indexes, and per-256-row ZoneMaps.
pub fn write_kcol(docs: &[Document], path: &Path) -> Result<u64> {
    write_kcol_with_catalog(docs, path, None)
}

/// Writes `docs` into `docs.kcol`, tagging promoted/schema columns with immutable `ColumnId >= 1`
/// from `catalog` and packing any long-tail unpromoted dynamic keys into `_overflow` (`id = 0`).
pub fn write_kcol_with_catalog(
    docs: &[Document],
    path: &Path,
    catalog: Option<&ColumnCatalog>,
) -> Result<u64> {
    write_kcol_metered(docs, path, catalog, |_| Ok(()))
}

pub(crate) fn write_kcol_metered(
    docs: &[Document],
    path: &Path,
    catalog: Option<&ColumnCatalog>,
    extend: impl Fn(u64) -> Result<()>,
) -> Result<u64> {
    super::staged::write_file(path, KCOL_HEADER_LEN as u64, extend, |out| {
        encode_kcol(docs, catalog, out)
    })
}

fn encode_kcol(
    docs: &[Document],
    catalog: Option<&ColumnCatalog>,
    file: &mut (impl Write + Seek),
) -> Result<u64> {
    let n = docs.len();
    let mut cursor: u64 = KCOL_HEADER_LEN as u64;

    // 1. `ids` section: u32 offsets[N + 1] + packed UTF-8 bytes
    let ids_offset = cursor;
    {
        let mut cur_off = 0u32;
        file.write_all(&cur_off.to_le_bytes())?;
        for d in docs {
            cur_off = cur_off.checked_add(d.id.len() as u32).ok_or_else(|| {
                KallimaError::Serialization("docs.kcol ids section exceeded u32 limit".into())
            })?;
            file.write_all(&cur_off.to_le_bytes())?;
        }
        for d in docs {
            file.write_all(d.id.as_bytes())?;
        }
        cursor += ((n + 1) * 4 + cur_off as usize) as u64;
    }
    let ids_span = ByteSpan {
        offset: ids_offset,
        len: cursor - ids_offset,
    };

    // 2. `timestamps` section: created[N] + updated[N] + has_expires_bits + expires[N]
    let ts_offset = cursor;
    let mut any_expires = false;
    let mut min_expires_at_ms = i64::MAX;
    let mut max_expires_at_ms = i64::MIN;
    {
        let mut has_exp = vec![0u8; bit_bytes(n)];
        for d in docs {
            file.write_all(&d.created_at_ms.to_le_bytes())?;
        }
        for d in docs {
            file.write_all(&d.updated_at_ms.to_le_bytes())?;
        }
        for (i, d) in docs.iter().enumerate() {
            if let Some(exp) = d.expires_at_ms {
                set_bit(&mut has_exp, i);
                any_expires = true;
                min_expires_at_ms = min_expires_at_ms.min(exp);
                max_expires_at_ms = max_expires_at_ms.max(exp);
            }
        }
        file.write_all(&has_exp)?;
        for d in docs {
            file.write_all(&d.expires_at_ms.unwrap_or(0).to_le_bytes())?;
        }
        cursor += (n * 8 * 3 + has_exp.len()) as u64;
    }
    if !any_expires {
        min_expires_at_ms = 0;
        max_expires_at_ms = 0;
    }
    let timestamps_span = ByteSpan {
        offset: ts_offset,
        len: cursor - ts_offset,
    };

    // 3. `text` section: independent 256-row zstd-compressed chunks for O(1) Top-K hydration
    let mut text_chunks = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
    for chunk in docs.chunks(KCOL_BLOCK_SIZE) {
        let cn = chunk.len();
        let mut raw = Vec::new();
        let mut present = vec![0u8; bit_bytes(cn)];
        let mut offsets: Vec<u32> = Vec::with_capacity(cn + 1);
        let mut off = 0u32;
        offsets.push(0);
        for (i, d) in chunk.iter().enumerate() {
            if let Some(ref t) = d.text {
                set_bit(&mut present, i);
                off = off.checked_add(t.len() as u32).ok_or_else(|| {
                    KallimaError::Serialization("text chunk exceeded u32 limit".into())
                })?;
            }
            offsets.push(off);
        }
        raw.extend_from_slice(&present);
        for o in &offsets {
            raw.extend_from_slice(&o.to_le_bytes());
        }
        for d in chunk {
            if let Some(ref t) = d.text {
                raw.extend_from_slice(t.as_bytes());
            }
        }

        let (payload, compressed) = maybe_compress_chunk(&raw)?;
        let span = ChunkSpan {
            offset: cursor,
            len: payload.len() as u32,
            compressed,
        };
        file.write_all(&payload)?;
        cursor += payload.len() as u64;
        text_chunks.push(span);
    }

    // 4. Discover all attribute columns, partitioning promoted (`ColumnId >= 1`) vs `_overflow` (`id = 0`)
    let active_cat = catalog.filter(|c| !c.is_empty());
    let mut col_kinds: BTreeMap<String, (ColKind, Option<u32>)> = BTreeMap::new();
    let mut has_overflow = false;
    for d in docs {
        for (k, v) in &d.attributes {
            if let Some(cat) = active_cat {
                if let Some(cid) = cat.active_id_for_name(k) {
                    let vk = attr_kind(v);
                    col_kinds
                        .entry(k.clone())
                        .and_modify(|(existing, _)| {
                            if *existing != vk {
                                *existing = ColKind::Mixed;
                            }
                        })
                        .or_insert((vk, Some(cid)));
                } else {
                    has_overflow = true;
                }
            } else {
                let vk = attr_kind(v);
                col_kinds
                    .entry(k.clone())
                    .and_modify(|(existing, _)| {
                        if *existing != vk {
                            *existing = ColKind::Mixed;
                        }
                    })
                    .or_insert((vk, None));
            }
        }
    }

    let mut columns_meta = Vec::with_capacity(col_kinds.len() + usize::from(has_overflow));
    for (col_name, (kind, column_id)) in col_kinds {
        let col_offset = cursor;
        match kind {
            ColKind::Bool => {
                let mut present = vec![0u8; bit_bytes(n)];
                let mut values = vec![0u8; bit_bytes(n)];
                for (i, d) in docs.iter().enumerate() {
                    if let Some(AttrValue::Bool(v)) = d.attributes.get(&col_name) {
                        set_bit(&mut present, i);
                        if *v {
                            set_bit(&mut values, i);
                        }
                    }
                }
                file.write_all(&present)?;
                file.write_all(&values)?;
                cursor += (present.len() + values.len()) as u64;
                let col_stats = build_column_stats_from_docs(docs, &col_name, false, false);
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: 0,
                    code_width: 0,
                    has_bitmap_index: false,
                    zone_i64: Vec::new(),
                    zone_f64: Vec::new(),
                    mixed_chunks: Vec::new(),
                    stats: Some(col_stats),
                });
            }
            ColKind::I64 => {
                let mut present = vec![0u8; bit_bytes(n)];
                let mut vals = vec![0i64; n];
                let mut zones = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
                for (b, chunk) in docs.chunks(KCOL_BLOCK_SIZE).enumerate() {
                    let mut zmin = i64::MAX;
                    let mut zmax = i64::MIN;
                    let mut any = false;
                    let base = b * KCOL_BLOCK_SIZE;
                    for (j, d) in chunk.iter().enumerate() {
                        if let Some(AttrValue::I64(v)) = d.attributes.get(&col_name) {
                            set_bit(&mut present, base + j);
                            vals[base + j] = *v;
                            zmin = zmin.min(*v);
                            zmax = zmax.max(*v);
                            any = true;
                        }
                    }
                    zones.push(I64Zone {
                        min: if any { zmin } else { 0 },
                        max: if any { zmax } else { 0 },
                        has_any: any,
                    });
                }
                file.write_all(&present)?;
                for v in &vals {
                    file.write_all(&v.to_le_bytes())?;
                }
                cursor += (present.len() + n * 8) as u64;
                let col_stats =
                    build_column_stats_from_docs(docs, &col_name, false, !zones.is_empty());
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: 0,
                    code_width: 0,
                    has_bitmap_index: false,
                    zone_i64: zones,
                    zone_f64: Vec::new(),
                    mixed_chunks: Vec::new(),
                    stats: Some(col_stats),
                });
            }
            ColKind::F64 => {
                let mut present = vec![0u8; bit_bytes(n)];
                let mut vals = vec![0.0f64; n];
                let mut zones = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
                for (b, chunk) in docs.chunks(KCOL_BLOCK_SIZE).enumerate() {
                    let mut zmin = f64::INFINITY;
                    let mut zmax = f64::NEG_INFINITY;
                    let mut any = false;
                    let mut has_nan = false;
                    let base = b * KCOL_BLOCK_SIZE;
                    for (j, d) in chunk.iter().enumerate() {
                        if let Some(AttrValue::F64(v)) = d.attributes.get(&col_name) {
                            set_bit(&mut present, base + j);
                            vals[base + j] = *v;
                            any = true;
                            if v.is_nan() {
                                has_nan = true;
                            } else {
                                if *v < zmin {
                                    zmin = *v;
                                }
                                if *v > zmax {
                                    zmax = *v;
                                }
                            }
                        }
                    }
                    zones.push(F64Zone {
                        min: if any && !zmin.is_infinite() {
                            zmin
                        } else {
                            0.0
                        },
                        max: if any && !zmax.is_infinite() {
                            zmax
                        } else {
                            0.0
                        },
                        has_any: any,
                        has_nan,
                    });
                }
                file.write_all(&present)?;
                for v in &vals {
                    file.write_all(&v.to_le_bytes())?;
                }
                cursor += (present.len() + n * 8) as u64;
                let col_stats =
                    build_column_stats_from_docs(docs, &col_name, false, !zones.is_empty());
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: 0,
                    code_width: 0,
                    has_bitmap_index: false,
                    zone_i64: Vec::new(),
                    zone_f64: zones,
                    mixed_chunks: Vec::new(),
                    stats: Some(col_stats),
                });
            }
            ColKind::String => {
                // Collect sorted unique dictionary
                let mut uniq: Vec<&str> = Vec::new();
                for d in docs {
                    if let Some(AttrValue::String(s)) = d.attributes.get(&col_name) {
                        uniq.push(s.as_str());
                    }
                }
                uniq.sort_unstable();
                uniq.dedup();
                let dict_count = uniq.len();
                let dict_map: HashMap<&str, u32> = uniq
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, i as u32))
                    .collect();

                let mut present = vec![0u8; bit_bytes(n)];
                let code_width: u8 = if dict_count <= u16::MAX as usize {
                    2
                } else {
                    4
                };
                let has_bitmap_index = dict_count > 0 && dict_count <= KCOL_BITMAP_MAX_CARDINALITY;
                let mut codes: Vec<u32> = vec![0u32; n];
                let mut postings: Vec<Vec<u32>> = if has_bitmap_index {
                    vec![Vec::new(); dict_count]
                } else {
                    Vec::new()
                };

                for (i, d) in docs.iter().enumerate() {
                    if let Some(AttrValue::String(s)) = d.attributes.get(&col_name) {
                        if let Some(&cid) = dict_map.get(s.as_str()) {
                            set_bit(&mut present, i);
                            codes[i] = cid;
                            if has_bitmap_index {
                                postings[cid as usize].push(i as u32);
                            }
                        }
                    }
                }

                let mut col_buf = Vec::new();
                col_buf.extend_from_slice(&present);
                write_dict(&mut col_buf, &uniq)?;
                col_buf.push(code_width);
                if code_width == 2 {
                    for &c in &codes {
                        col_buf.extend_from_slice(&(c as u16).to_le_bytes());
                    }
                } else {
                    for &c in &codes {
                        col_buf.extend_from_slice(&c.to_le_bytes());
                    }
                }
                if has_bitmap_index {
                    write_postings(&mut col_buf, &postings, n);
                }

                file.write_all(&col_buf)?;
                cursor += col_buf.len() as u64;
                let col_stats =
                    build_column_stats_from_docs(docs, &col_name, has_bitmap_index, false);
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: dict_count as u32,
                    code_width,
                    has_bitmap_index,
                    zone_i64: Vec::new(),
                    zone_f64: Vec::new(),
                    mixed_chunks: Vec::new(),
                    stats: Some(col_stats),
                });
            }
            ColKind::StringList => {
                let mut uniq: Vec<&str> = Vec::new();
                for d in docs {
                    if let Some(AttrValue::StringList(items)) = d.attributes.get(&col_name) {
                        for s in items {
                            uniq.push(s.as_str());
                        }
                    }
                }
                uniq.sort_unstable();
                uniq.dedup();
                let dict_count = uniq.len();
                let dict_map: HashMap<&str, u32> = uniq
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, i as u32))
                    .collect();

                let mut present = vec![0u8; bit_bytes(n)];
                let has_bitmap_index = dict_count > 0 && dict_count <= KCOL_BITMAP_MAX_CARDINALITY;
                let mut row_offsets: Vec<u32> = Vec::with_capacity(n + 1);
                let mut tag_codes: Vec<u32> = Vec::new();
                let mut postings: Vec<Vec<u32>> = if has_bitmap_index {
                    vec![Vec::new(); dict_count]
                } else {
                    Vec::new()
                };
                row_offsets.push(0);

                for (i, d) in docs.iter().enumerate() {
                    if let Some(AttrValue::StringList(items)) = d.attributes.get(&col_name) {
                        set_bit(&mut present, i);
                        for s in items {
                            if let Some(&cid) = dict_map.get(s.as_str()) {
                                tag_codes.push(cid);
                                if has_bitmap_index {
                                    let p = &mut postings[cid as usize];
                                    if p.last().copied() != Some(i as u32) {
                                        p.push(i as u32);
                                    }
                                }
                            }
                        }
                    }
                    row_offsets.push(tag_codes.len() as u32);
                }

                let mut col_buf = Vec::new();
                col_buf.extend_from_slice(&present);
                write_dict(&mut col_buf, &uniq)?;
                for &ro in &row_offsets {
                    col_buf.extend_from_slice(&ro.to_le_bytes());
                }
                for &tc in &tag_codes {
                    col_buf.extend_from_slice(&tc.to_le_bytes());
                }
                if has_bitmap_index {
                    write_postings(&mut col_buf, &postings, n);
                }

                file.write_all(&col_buf)?;
                cursor += col_buf.len() as u64;
                let col_stats =
                    build_column_stats_from_docs(docs, &col_name, has_bitmap_index, false);
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: dict_count as u32,
                    code_width: 4,
                    has_bitmap_index,
                    zone_i64: Vec::new(),
                    zone_f64: Vec::new(),
                    mixed_chunks: Vec::new(),
                    stats: Some(col_stats),
                });
            }
            ColKind::Mixed => {
                let mut mixed_chunks = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
                for chunk in docs.chunks(KCOL_BLOCK_SIZE) {
                    let vals: Vec<Option<&AttrValue>> =
                        chunk.iter().map(|d| d.attributes.get(&col_name)).collect();
                    let raw = serde_json::to_vec(&vals)
                        .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                    let (payload, compressed) = maybe_compress_chunk(&raw)?;
                    mixed_chunks.push(ChunkSpan {
                        offset: cursor,
                        len: payload.len() as u32,
                        compressed,
                    });
                    file.write_all(&payload)?;
                    cursor += payload.len() as u64;
                }
                let col_stats = build_column_stats_from_docs(docs, &col_name, false, false);
                columns_meta.push(AttrColumnMeta {
                    name: col_name,
                    column_id,
                    kind,
                    span: ByteSpan {
                        offset: col_offset,
                        len: cursor - col_offset,
                    },
                    dict_cardinality: 0,
                    code_width: 0,
                    has_bitmap_index: false,
                    zone_i64: Vec::new(),
                    zone_f64: Vec::new(),
                    mixed_chunks,
                    stats: Some(col_stats),
                });
            }
            ColKind::Overflow => {}
        }
    }

    // 4b. Pack all long-tail unpromoted schemaless keys into a single reserved `_overflow` column (`ColumnId = 0`).
    if has_overflow {
        if let Some(cat) = active_cat {
            let col_offset = cursor;
            let mut overflow_chunks = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
            for chunk in docs.chunks(KCOL_BLOCK_SIZE) {
                let rows: Vec<Option<BTreeMap<&str, &AttrValue>>> = chunk
                    .iter()
                    .map(|d| {
                        let mut ov = BTreeMap::new();
                        for (k, v) in &d.attributes {
                            if cat.active_id_for_name(k).is_none() {
                                ov.insert(k.as_str(), v);
                            }
                        }
                        if ov.is_empty() {
                            None
                        } else {
                            Some(ov)
                        }
                    })
                    .collect();
                let raw = serde_json::to_vec(&rows)
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                let (payload, compressed) = maybe_compress_chunk(&raw)?;
                overflow_chunks.push(ChunkSpan {
                    offset: cursor,
                    len: payload.len() as u32,
                    compressed,
                });
                file.write_all(&payload)?;
                cursor += payload.len() as u64;
            }
            columns_meta.push(AttrColumnMeta {
                name: OVERFLOW_COLUMN_NAME.to_string(),
                column_id: Some(OVERFLOW_COLUMN_ID),
                kind: ColKind::Overflow,
                span: ByteSpan {
                    offset: col_offset,
                    len: cursor - col_offset,
                },
                dict_cardinality: 0,
                code_width: 0,
                has_bitmap_index: false,
                zone_i64: Vec::new(),
                zone_f64: Vec::new(),
                mixed_chunks: overflow_chunks,
                stats: None,
            });
        }
    }

    // 4b. Optional Bi-Temporal validity + supersession section (0 bytes written when unused!)
    let bitemporal_meta = if docs.iter().any(Document::has_bitemporal_fields) {
        let bt_offset = cursor;
        let b_len = bit_bytes(n);
        let mut has_from = vec![0u8; b_len];
        let mut has_until = vec![0u8; b_len];
        for (i, d) in docs.iter().enumerate() {
            if d.valid_from_ms.is_some() {
                set_bit(&mut has_from, i);
            }
            if d.valid_until_ms.is_some() {
                set_bit(&mut has_until, i);
            }
        }
        file.write_all(&has_from)?;
        for d in docs {
            file.write_all(&d.valid_from_ms.unwrap_or(0).to_le_bytes())?;
        }
        file.write_all(&has_until)?;
        for d in docs {
            file.write_all(&d.valid_until_ms.unwrap_or(0).to_le_bytes())?;
        }
        let mut sup_off = 0u32;
        file.write_all(&sup_off.to_le_bytes())?;
        for d in docs {
            if let Some(ref s) = d.superseded_by {
                sup_off = sup_off.checked_add(s.len() as u32).ok_or_else(|| {
                    KallimaError::Serialization("docs.kcol superseded_by exceeded u32 limit".into())
                })?;
            }
            file.write_all(&sup_off.to_le_bytes())?;
        }
        for d in docs {
            if let Some(ref s) = d.superseded_by {
                file.write_all(s.as_bytes())?;
            }
        }
        let bt_bytes = (b_len * 2 + n * 16 + (n + 1) * 4 + sup_off as usize) as u64;
        cursor += bt_bytes;

        let mut zones = Vec::with_capacity(n.div_ceil(KCOL_BLOCK_SIZE));
        for chunk in docs.chunks(KCOL_BLOCK_SIZE) {
            let mut min_from = i64::MAX;
            let mut max_from = i64::MIN;
            let mut any_unbounded_from = false;
            let mut min_until = i64::MAX;
            let mut max_until = i64::MIN;
            let mut any_unbounded_until = false;
            for d in chunk {
                match d.valid_from_ms {
                    Some(vf) => {
                        min_from = min_from.min(vf);
                        max_from = max_from.max(vf);
                    }
                    None => any_unbounded_from = true,
                }
                match d.valid_until_ms {
                    Some(vu) => {
                        min_until = min_until.min(vu);
                        max_until = max_until.max(vu);
                    }
                    None => any_unbounded_until = true,
                }
            }
            if min_from == i64::MAX {
                min_from = 0;
                max_from = 0;
            }
            if min_until == i64::MAX {
                min_until = 0;
                max_until = 0;
            }
            zones.push(BitemporalZone {
                min_from,
                max_from,
                any_unbounded_from,
                min_until,
                max_until,
                any_unbounded_until,
            });
        }
        Some(BitemporalMeta {
            span: ByteSpan {
                offset: bt_offset,
                len: bt_bytes,
            },
            zones,
        })
    } else {
        None
    };

    // 4c. Optional ACT-R access reinforcement + importance section (0 bytes written when unused!)
    let actr_meta = if docs.iter().any(Document::has_actr_fields) {
        let actr_offset = cursor;
        let b_len = bit_bytes(n);
        let mut has_last_acc = vec![0u8; b_len];
        let mut has_imp = vec![0u8; b_len];
        for (i, d) in docs.iter().enumerate() {
            if d.last_accessed_at_ms.is_some() {
                set_bit(&mut has_last_acc, i);
            }
            if d.importance.is_some() {
                set_bit(&mut has_imp, i);
            }
        }
        for d in docs {
            file.write_all(&d.access_count.to_le_bytes())?;
        }
        file.write_all(&has_last_acc)?;
        for d in docs {
            file.write_all(&d.last_accessed_at_ms.unwrap_or(0).to_le_bytes())?;
        }
        file.write_all(&has_imp)?;
        for d in docs {
            file.write_all(&d.importance.unwrap_or(0.0).to_le_bytes())?;
        }
        let actr_bytes = (n * 8 + b_len + n * 8 + b_len + n * 4) as u64;
        cursor += actr_bytes;
        Some(ActrMeta {
            span: ByteSpan {
                offset: actr_offset,
                len: actr_bytes,
            },
        })
    } else {
        None
    };

    // 5. Write checksummed JSON footer (including built-in timestamp ColumnStats)
    let mut b_created = ColumnStatsBuilder::new();
    let mut b_updated = ColumnStatsBuilder::new();
    for d in docs {
        b_created.push_scalar(&ScalarValue::I64(d.created_at_ms));
        b_updated.push_scalar(&ScalarValue::I64(d.updated_at_ms));
    }
    let footer = KcolFooter {
        num_docs: n as u32,
        block_size: KCOL_BLOCK_SIZE as u32,
        ids: ids_span,
        timestamps: timestamps_span,
        any_expires,
        min_expires_at_ms,
        max_expires_at_ms,
        text_chunks,
        columns: columns_meta,
        created_at_stats: Some(Box::new(b_created.finish())),
        updated_at_stats: Some(Box::new(b_updated.finish())),
        bitemporal: bitemporal_meta,
        actr: actr_meta,
    };
    let footer_bytes =
        serde_json::to_vec(&footer).map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let footer_offset = cursor;
    let footer_len = footer_bytes.len() as u32;
    let footer_crc32 = crc32fast::hash(&footer_bytes);
    file.write_all(&footer_bytes)?;
    cursor += footer_bytes.len() as u64;

    // 6. Seeking flushes the body. Rewriting the preallocated header is free.
    file.rewind()?;
    let mut hdr = [0u8; KCOL_HEADER_LEN];
    hdr[0..4].copy_from_slice(KCOL_MAGIC);
    hdr[4..8].copy_from_slice(&KCOL_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&(n as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(KCOL_BLOCK_SIZE as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&footer_offset.to_le_bytes());
    hdr[24..28].copy_from_slice(&footer_len.to_le_bytes());
    hdr[28..32].copy_from_slice(&footer_crc32.to_le_bytes());
    file.write_all(&hdr)?;

    Ok(cursor)
}

fn attr_kind(v: &AttrValue) -> ColKind {
    match v {
        AttrValue::Bool(_) => ColKind::Bool,
        AttrValue::I64(_) => ColKind::I64,
        AttrValue::F64(_) => ColKind::F64,
        AttrValue::String(_) => ColKind::String,
        AttrValue::StringList(_) => ColKind::StringList,
    }
}

fn maybe_compress_chunk(raw: &[u8]) -> Result<(Vec<u8>, bool)> {
    if raw.len() >= 128 {
        let comp = zstd::bulk::compress(raw, 3)?;
        if comp.len() + 16 < raw.len() {
            return Ok((comp, true));
        }
    }
    Ok((raw.to_vec(), false))
}

fn write_dict(out: &mut Vec<u8>, uniq: &[&str]) -> Result<()> {
    out.extend_from_slice(&(uniq.len() as u32).to_le_bytes());
    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for &s in uniq {
        off = off.checked_add(s.len() as u32).ok_or_else(|| {
            KallimaError::Serialization("docs.kcol dictionary exceeded u32 limit".into())
        })?;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &s in uniq {
        out.extend_from_slice(s.as_bytes());
    }
    Ok(())
}

fn write_postings(out: &mut Vec<u8>, postings: &[Vec<u32>], num_docs: usize) {
    let dense_len = bit_bytes(num_docs);
    let mut encoded_entries: Vec<Vec<u8>> = Vec::with_capacity(postings.len());
    let mut offsets: Vec<u32> = Vec::with_capacity(postings.len() + 1);
    let mut cur = 0u32;
    offsets.push(0);

    for list in postings {
        let mut entry = Vec::new();
        if list.len() * 4 + 4 <= dense_len {
            // Tag 0: sparse sorted u32 array
            entry.push(0u8);
            entry.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for &idx in list {
                entry.extend_from_slice(&idx.to_le_bytes());
            }
        } else {
            // Tag 1: dense bitset
            entry.push(1u8);
            let mut bits = vec![0u8; dense_len];
            for &idx in list {
                set_bit(&mut bits, idx as usize);
            }
            entry.extend_from_slice(&bits);
        }
        cur = cur.saturating_add(entry.len() as u32);
        offsets.push(cur);
        encoded_entries.push(entry);
    }

    for &o in &offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for e in encoded_entries {
        out.extend_from_slice(&e);
    }
}

/// Locate the independently encoded text chunks in a staged KCOL v1 file.
/// Older or different layouts remain eligible for ordinary whole-entry packing.
pub(crate) fn text_ranges(path: &Path) -> Result<Vec<std::ops::Range<u64>>> {
    use std::io::Read;
    let mut magic = [0; 8];
    File::open(path)?.read_exact(&mut magic)?;
    if &magic[..4] != KCOL_MAGIC || read_u32_le(&magic, 4) != KCOL_VERSION {
        return Ok(Vec::new());
    }
    let reader = KcolReader::open_sequential(path)?;
    let footer = &reader.footer;
    if footer.block_size as usize != KCOL_BLOCK_SIZE
        || footer.text_chunks.len() != reader.len().div_ceil(KCOL_BLOCK_SIZE)
    {
        return Ok(Vec::new());
    }
    let mut end = footer.timestamps.offset + footer.timestamps.len;
    let mut ranges = Vec::with_capacity(footer.text_chunks.len());
    for chunk in &footer.text_chunks {
        if end != chunk.offset || chunk.len == 0 {
            return Ok(Vec::new());
        }
        end = chunk
            .offset
            .checked_add(u64::from(chunk.len))
            .filter(|&end| end <= reader.mmap.len() as u64)
            .ok_or_else(|| KallimaError::CorruptArtifact("KCOL text span out of bounds".into()))?;
        ranges.push(chunk.offset..end);
    }
    Ok(ranges)
}

impl KcolFooter {
    // The metadata cache contains the original prefix and suffix back to back.
    // Only offsets in this private reader change. Never patch a shared mmap.
    fn omit_text(&mut self, frame_lengths: &[u64], footer_start: u64) -> Result<()> {
        let invalid = || {
            KallimaError::CorruptArtifact(
                "KCOL frame directory disagrees with column layout".into(),
            )
        };
        let prefix = frame_lengths[0];
        if self.block_size as usize != KCOL_BLOCK_SIZE
            || self.text_chunks.len() != (self.num_docs as usize).div_ceil(KCOL_BLOCK_SIZE)
            || self.text_chunks.len() + 2 != frame_lengths.len()
            || self.ids.offset != KCOL_HEADER_LEN as u64
            || self.ids.offset.checked_add(self.ids.len) != Some(self.timestamps.offset)
            || self.timestamps.offset.checked_add(self.timestamps.len) != Some(prefix)
        {
            return Err(invalid());
        }
        let mut end = prefix;
        for (chunk, len) in self.text_chunks.iter().zip(&frame_lengths[1..]) {
            if chunk.offset != end || u64::from(chunk.len) != *len {
                return Err(invalid());
            }
            end = end.checked_add(*len).ok_or_else(invalid)?;
        }
        let shift = |off: &mut u64, len: u64| -> Result<()> {
            if *off < end || off.checked_add(len).is_none_or(|v| v > footer_start) {
                return Err(invalid());
            }
            *off -= end - prefix;
            Ok(())
        };
        for col in &mut self.columns {
            shift(&mut col.span.offset, col.span.len)?;
            for chunk in &mut col.mixed_chunks {
                shift(&mut chunk.offset, chunk.len.into())?;
            }
        }
        if let Some(meta) = &mut self.bitemporal {
            shift(&mut meta.span.offset, meta.span.len)?;
        }
        if let Some(meta) = &mut self.actr {
            shift(&mut meta.span.offset, meta.span.len)?;
        }
        Ok(())
    }
}

/// Conservative committed charge for a mapping, including its last partial page.
/// This is an admission bound, not a measurement of resident or shared pages.
pub(crate) fn mapped_bytes(len: u64) -> u64 {
    len.div_ceil(4096).saturating_mul(4096)
}

/// HashMap's 7/8 load factor, power-of-two table, one control byte per bucket,
/// and individually allocated string keys (including an allocator allowance).
pub(crate) fn id_index_bytes<V>(rows: usize, key_bytes: u64) -> u64 {
    if rows == 0 {
        return 0;
    }
    let buckets = (rows as u64)
        .saturating_mul(8)
        .div_ceil(7)
        .max(4)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX);
    buckets
        .saturating_mul(std::mem::size_of::<(String, V)>() as u64 + 1)
        .saturating_add(16)
        .saturating_add((rows as u64).saturating_mul(16))
        .saturating_add(key_bytes)
}

/// Zero-copy `mmap`-backed reader over `docs.kcol` with built-in Bitmap & ZoneMap
/// scalar filtering, column-pruned row hydration, and dictionary-accelerated aggregations.
pub struct KcolReader {
    mmap: Mmap,
    metadata_only: bool,
    footer: Box<KcolFooter>,
    num_docs: usize,
    col_by_name: HashMap<String, usize>,
    col_by_id: HashMap<u32, usize>,
    overflow_col_idx: Option<usize>,
    id_to_idx: HashMap<String, u32>,
    sorted_ids: bool,
    id_filter: Vec<u64>,
    // Keep the charge until after the mapping and all heap indices have dropped.
    accounting: Option<(Arc<MemoryManager>, MemoryReservation)>,
}

/// A blocked Bloom filter for missing IDs in newer segments. One word per
/// four IDs, four bits per lookup. A positive still requires an exact match.
#[inline]
fn id_probe(id: &str, words: usize) -> (usize, u64) {
    use std::hash::{DefaultHasher, Hasher};
    let mut hasher = DefaultHasher::new();
    hasher.write(id.as_bytes());
    let h = hasher.finish();
    let bit = |shift: u32| 1u64 << ((h >> shift) & 63);
    (
        ((h >> 32) as usize) % words,
        bit(0) | bit(6) | bit(12) | bit(18),
    )
}

/// Owned by one compaction pass, never by the shared reader. A sorted merge
/// can interleave readers, or revisit earlier physical rows in an older file.
pub(crate) struct DocumentCursor<'a> {
    reader: &'a KcolReader,
    page: Option<usize>,
    chunk: DecodedChunk,
    #[cfg(test)]
    loads: usize,
}

impl DocumentCursor<'_> {
    pub(crate) fn belongs_to(&self, reader: &KcolReader) -> bool {
        std::ptr::eq(self.reader, reader)
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.chunk.bytes.capacity()
    }

    pub(crate) fn release_page(&mut self) {
        self.page = None;
        self.chunk = DecodedChunk::default();
    }

    pub(crate) fn load(&mut self, idx: u32, catalog: &ColumnCatalog) -> Result<Document> {
        self.load_from(idx, catalog, |_| {
            Err(KallimaError::CorruptArtifact(
                "missing remote KCOL page loader".into(),
            ))
        })
    }

    /// Load a physical row from a complete file or from its verified KSG2
    /// frame. Only a metadata mapping can invoke the remote loader. In
    /// particular, corruption of a local page must remain observable.
    pub(crate) fn load_from(
        &mut self,
        idx: u32,
        catalog: &ColumnCatalog,
        fetch: impl FnOnce(usize) -> Result<DecodedChunk>,
    ) -> Result<Document> {
        let mut doc = self
            .reader
            .load_doc_projected_with_catalog(idx, false, true, None, Some(catalog))?
            .ok_or_else(|| KallimaError::CorruptArtifact(format!("missing KCOL row {idx}")))?;
        let page = idx as usize / KCOL_BLOCK_SIZE;
        if self.page != Some(page) {
            // Release a potentially large page before inflating its successor.
            // An error must not leave the cursor pointing at stale bytes.
            self.release_page();
            let span = self.reader.footer.text_chunks[page];
            self.chunk = if self.reader.metadata_only {
                let raw = fetch(page)?;
                if raw.len() != span.len as usize {
                    return Err(KallimaError::CorruptArtifact(
                        "unexpected KCOL merge page length".into(),
                    ));
                }
                if span.compressed {
                    DecodedChunk::decode(&raw, true, self.reader.memory())?
                } else {
                    raw
                }
            } else {
                self.reader.decode_chunk_bytes(span)?
            };
            self.page = Some(page);
            #[cfg(test)]
            {
                self.loads += 1;
            }
        }
        let count = (self.reader.len() - page * KCOL_BLOCK_SIZE).min(KCOL_BLOCK_SIZE);
        doc.text = KcolReader::text_at(&self.chunk, count, idx as usize % KCOL_BLOCK_SIZE)?;
        Ok(doc)
    }
}

impl KcolReader {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_internal(path, true, None, None)
    }

    /// Opens `docs.kcol` without building the in-memory `id_to_idx: HashMap<String, u32>` lookup table.
    /// Ideal for streaming compaction passes that access rows strictly by `doc_idx` with ~0 heap overhead.
    pub fn open_sequential(path: &Path) -> Result<Self> {
        Self::open_internal(path, false, None, None)
    }

    #[cfg(test)]
    pub(crate) fn open_metadata(path: &Path, frame_lengths: &[u64]) -> Result<Self> {
        Self::open_internal(path, true, Some(frame_lengths), None)
    }

    pub(crate) fn open_accounted(
        path: &Path,
        build_id_index: bool,
        frames: Option<&[u64]>,
        memory: &Arc<MemoryManager>,
        pool: MemoryPoolKind,
    ) -> Result<Self> {
        Self::open_internal(path, build_id_index, frames, Some((memory, pool)))
    }

    pub(crate) fn memory(&self) -> Option<&Arc<MemoryManager>> {
        self.accounting.as_ref().map(|(memory, _)| memory)
    }

    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.accounting
            .as_ref()
            .map_or(0, |(_, guard)| guard.bytes())
    }

    pub(crate) fn id_bytes(&self) -> u64 {
        self.footer.ids.len - (self.num_docs as u64 + 1) * 4
    }

    fn open_internal(
        path: &Path,
        build_id_index: bool,
        frames: Option<&[u64]>,
        budget: Option<(&Arc<MemoryManager>, MemoryPoolKind)>,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < KCOL_HEADER_LEN {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs.kcol header".into(),
            ));
        }
        let mut accounting = if let Some((memory, pool)) = budget {
            Some((
                memory.clone(),
                memory.try_reserve(pool, mapped_bytes(len as u64))?,
            ))
        } else {
            None
        };
        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        if &mmap[0..4] != KCOL_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs.kcol magic".into(),
            ));
        }
        let version = read_u32_le(&mmap, 4);
        if version != KCOL_VERSION {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported docs.kcol version {version}"
            )));
        }
        let raw_footer_offset = read_u64_le(&mmap, 16);
        let footer_len = read_u32_le(&mmap, 24) as usize;
        let footer_crc = read_u32_le(&mmap, 28);
        let footer_offset = if let Some(lengths) = frames {
            let invalid = || KallimaError::CorruptArtifact("invalid KCOL metadata cache".into());
            // The local trailing CRC also covers IDs, validity and attribute bytes.
            let data_len = len - 4;
            if lengths.len() < 3
                || lengths[0].checked_add(lengths[lengths.len() - 1]) != Some(data_len as u64)
                || raw_footer_offset.checked_add(footer_len as u64)
                    != Some(
                        lengths
                            .iter()
                            .try_fold(0u64, |sum, n| sum.checked_add(*n))
                            .ok_or_else(invalid)?,
                    )
                || crc32fast::hash(&mmap[..data_len]) != read_u32_le(&mmap, data_len)
            {
                return Err(invalid());
            }
            data_len.checked_sub(footer_len).ok_or_else(invalid)?
        } else {
            usize::try_from(raw_footer_offset)
                .map_err(|_| KallimaError::CorruptArtifact("KCOL offset overflow".into()))?
        };
        let footer_end = footer_offset.saturating_add(footer_len);
        if footer_end > mmap.len() {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol footer out of bounds".into(),
            ));
        }
        let footer_slice = &mmap[footer_offset..footer_end];
        if crc32fast::hash(footer_slice) != footer_crc {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol footer CRC32 mismatch".into(),
            ));
        }
        if let Some((_, guard)) = &mut accounting {
            // Decoded chunks, column statistics, names and lookup tables are heap
            // allocations in addition to the original mapped footer.
            guard.grow((footer_len as u64).saturating_mul(3))?;
        }
        let mut footer: KcolFooter = serde_json::from_slice(footer_slice).map_err(|e| {
            KallimaError::CorruptArtifact(format!("corrupt docs.kcol footer JSON: {e}"))
        })?;
        if let Some(lengths) = frames {
            footer.omit_text(lengths, raw_footer_offset)?;
            if read_u32_le(&mmap, 8) != footer.num_docs
                || read_u32_le(&mmap, 12) != footer.block_size
            {
                return Err(KallimaError::CorruptArtifact(
                    "inconsistent KCOL row or block count".into(),
                ));
            }
        }
        let num_docs = footer.num_docs as usize;

        // Validate ids & timestamps spans eagerly so hot reads never panic on bounds.
        let ids_end = (footer.ids.offset + footer.ids.len) as usize;
        let ts_end = (footer.timestamps.offset + footer.timestamps.len) as usize;
        if ids_end > mmap.len() || ts_end > mmap.len() {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol system columns out of bounds".into(),
            ));
        }
        let expected_ts_len = num_docs * 24 + bit_bytes(num_docs);
        if (footer.timestamps.len as usize) < expected_ts_len {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol timestamps section truncated".into(),
            ));
        }
        if (footer.ids.len as usize) < (num_docs + 1) * 4 {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol ids offsets truncated".into(),
            ));
        }
        for col in &footer.columns {
            let ce = (col.span.offset + col.span.len) as usize;
            if ce > mmap.len() {
                return Err(KallimaError::CorruptArtifact(format!(
                    "docs.kcol column '{}' out of bounds",
                    col.name
                )));
            }
        }
        if let Some(ref bt) = footer.bitemporal {
            let b_len = bit_bytes(num_docs);
            let min_len = b_len * 2 + num_docs * 16 + (num_docs + 1) * 4;
            let bt_end = (bt.span.offset + bt.span.len) as usize;
            if bt_end > mmap.len() || (bt.span.len as usize) < min_len {
                return Err(KallimaError::CorruptArtifact(
                    "docs.kcol bitemporal section out of bounds or truncated".into(),
                ));
            }
        }
        if let Some(ref ac) = footer.actr {
            let b_len = bit_bytes(num_docs);
            let min_len = num_docs * 8 + b_len + num_docs * 8 + b_len + num_docs * 4;
            let ac_end = (ac.span.offset + ac.span.len) as usize;
            if ac_end > mmap.len() || (ac.span.len as usize) < min_len {
                return Err(KallimaError::CorruptArtifact(
                    "docs.kcol actr section out of bounds or truncated".into(),
                ));
            }
        }

        let mut col_by_name = HashMap::with_capacity(footer.columns.len());
        let mut col_by_id = HashMap::with_capacity(footer.columns.len());
        let mut overflow_col_idx = None;
        for (i, c) in footer.columns.iter().enumerate() {
            if c.kind == ColKind::Overflow || c.column_id == Some(OVERFLOW_COLUMN_ID) {
                overflow_col_idx = Some(i);
                continue;
            }
            col_by_name.insert(c.name.clone(), i);
            if let Some(cid) = c.column_id {
                if cid != OVERFLOW_COLUMN_ID {
                    col_by_id.insert(cid, i);
                }
            }
        }

        // Full and partial readers already map the entire ID column. Validate its
        // order during the UTF-8 pass and use it directly when strictly sorted.
        // Unsorted files and duplicates retain the original last-row-wins map.
        let mut sorted_ids = build_id_index;
        let mut id_to_idx = HashMap::new();
        if build_id_index {
            let ids_slice = &mmap[footer.ids.offset as usize..ids_end];
            let str_base = (num_docs + 1) * 4;
            let checked_id = |i: usize| -> Result<&str> {
                let s = read_u32_le(ids_slice, i * 4) as usize;
                let e = read_u32_le(ids_slice, (i + 1) * 4) as usize;
                let id = ids_slice[str_base..].get(s..e).ok_or_else(|| {
                    KallimaError::CorruptArtifact("docs.kcol id slice out of bounds".into())
                })?;
                std::str::from_utf8(id)
                    .map_err(|err| KallimaError::CorruptArtifact(format!("invalid id utf8: {err}")))
            };
            let mut previous = None;
            for i in 0..num_docs {
                let id = checked_id(i)?;
                if previous.is_some_and(|prev| prev >= id) {
                    sorted_ids = false;
                    break;
                }
                previous = Some(id);
            }
            if !sorted_ids {
                if let Some((_, guard)) = &mut accounting {
                    guard.grow(id_index_bytes::<u32>(
                        num_docs,
                        (ids_slice.len() - str_base) as u64,
                    ))?;
                }
                id_to_idx.reserve(num_docs);
                for i in 0..num_docs {
                    id_to_idx.insert(checked_id(i)?.to_owned(), i as u32);
                }
            }
        }

        Ok(Self {
            mmap,
            metadata_only: frames.is_some(),
            footer: Box::new(footer),
            num_docs,
            col_by_name,
            col_by_id,
            overflow_col_idx,
            id_to_idx,
            sorted_ids,
            id_filter: Vec::new(),
            accounting,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.num_docs
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_docs == 0
    }

    /// Only expose an ID interval when open verified strict ordering.
    pub(crate) fn ordered_id_bounds(&self) -> Option<(&str, &str)> {
        (self.sorted_ids && !self.is_empty())
            .then(|| (self.doc_id(0), self.doc_id(self.footer.num_docs - 1)))
    }

    /// Point lookups need no filter construction on cold open or restart.
    /// A search reader checks many missing IDs against every newer segment.
    pub(crate) fn prepare_id_filter(&mut self) -> Result<()> {
        if !self.sorted_ids || !self.id_filter.is_empty() {
            return Ok(());
        }
        let words = self.num_docs.div_ceil(4);
        if let Some((_, guard)) = &mut self.accounting {
            guard.grow(words as u64 * 8)?;
        }
        let mut filter = vec![0; words];
        for (id, _) in self.iter_ids() {
            let (word, mask) = id_probe(id, words);
            filter[word] |= mask;
        }
        self.id_filter = filter;
        Ok(())
    }

    #[inline]
    pub fn get_idx(&self, doc_id: &str) -> Option<u32> {
        if !self.sorted_ids {
            return self.id_to_idx.get(doc_id).copied();
        }
        if !self.id_filter.is_empty() {
            let (word, mask) = id_probe(doc_id, self.id_filter.len());
            if self.id_filter[word] & mask != mask {
                return None;
            }
        }
        let (mut lo, mut hi) = (0, self.footer.num_docs);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.doc_id(mid).cmp(doc_id) {
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    #[inline]
    pub fn has_overflow_column(&self) -> bool {
        self.overflow_col_idx.is_some()
    }

    #[inline]
    pub fn physical_col_name(&self, col_idx: usize) -> Option<&str> {
        self.footer.columns.get(col_idx).map(|c| c.name.as_str())
    }

    #[inline]
    pub fn has_physical_col_named(&self, name: &str) -> bool {
        self.col_by_name.contains_key(name)
    }

    /// Returns physical column names mapped to their stored `Option<u32>` `ColumnId` (`Some(0)` = `_overflow`).
    pub fn column_ids(&self) -> BTreeMap<String, Option<u32>> {
        self.footer
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.column_id))
            .collect()
    }

    /// Returns pre-Slice-15 untagged dedicated columns (`column_id == None`) with their inferred [`DType`].
    pub fn untagged_columns(&self) -> Vec<(String, DType)> {
        self.footer
            .columns
            .iter()
            .filter(|c| c.kind != ColKind::Overflow && c.column_id.is_none())
            .map(|c| {
                let dt = match c.kind {
                    ColKind::Bool => DType::Bool,
                    ColKind::I64 => DType::I64,
                    ColKind::F64 => DType::F64,
                    ColKind::String | ColKind::Mixed | ColKind::Overflow => DType::Utf8,
                    ColKind::StringList => DType::List {
                        elem: Box::new(DType::Utf8),
                    },
                };
                (c.name.clone(), dt)
            })
            .collect()
    }

    /// Resolves a logical column name against this segment's physical columns and optional [`ColumnCatalog`]:
    /// - Active catalog entries bind strictly by immutable `ColumnId` (`>= 1`), with legacy untagged
    ///   (`column_id == None`) fallback ONLY when explicitly adopted via `legacy_name`.
    /// - Retired / dropped `ColumnId`s are completely masked (`ResolvedPhysicalCol::Absent`).
    /// - Unpromoted dynamic keys resolve to `_overflow` (`ColumnId = 0`) if present and not dropped.
    pub fn resolve_physical_col(
        &self,
        logical_name: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> ResolvedPhysicalCol {
        let Some(cat) = catalog.filter(|c| !c.is_empty()) else {
            if let Some(&idx) = self.col_by_name.get(logical_name) {
                return ResolvedPhysicalCol::Dedicated(idx);
            }
            if let Some(ov) = self.overflow_col_idx {
                return ResolvedPhysicalCol::Overflow(ov);
            }
            return ResolvedPhysicalCol::Absent;
        };

        if let Some(entry) = cat.active_entry(logical_name) {
            if let Some(&idx) = self.col_by_id.get(&entry.id) {
                return ResolvedPhysicalCol::Dedicated(idx);
            }
            if let Some(ref legacy) = entry.legacy_name {
                if let Some(&idx) = self.col_by_name.get(legacy.as_str()) {
                    if self.footer.columns[idx].column_id.is_none() {
                        return ResolvedPhysicalCol::Dedicated(idx);
                    }
                }
            }
            return ResolvedPhysicalCol::Absent;
        }

        // Not an active promoted column:
        // 1. Check pre-Slice-15 untagged column ONLY if name was never retired/dropped/replaced.
        if !cat.is_legacy_name_retired(logical_name) {
            if let Some(&idx) = self.col_by_name.get(logical_name) {
                if self.footer.columns[idx].column_id.is_none() {
                    return ResolvedPhysicalCol::Dedicated(idx);
                }
            }
        }
        // 2. Check dynamic `_overflow` (`ColumnId = 0`) unless explicitly dropped.
        if !cat.is_overflow_name_dropped(logical_name) {
            if let Some(ov) = self.overflow_col_idx {
                return ResolvedPhysicalCol::Overflow(ov);
            }
        }
        ResolvedPhysicalCol::Absent
    }

    /// Resolves a physical dedicated column back to its active logical name under `catalog`,
    /// returning `None` if its `ColumnId` was dropped/retired in `catalog`.
    fn logical_name_for_col<'a>(
        &'a self,
        meta: &'a AttrColumnMeta,
        catalog: Option<&'a ColumnCatalog>,
    ) -> Option<&'a str> {
        if meta.kind == ColKind::Overflow || meta.column_id == Some(OVERFLOW_COLUMN_ID) {
            return None;
        }
        let Some(cat) = catalog.filter(|c| !c.is_empty()) else {
            return Some(meta.name.as_str());
        };
        if let Some(cid) = meta.column_id {
            return cat.active_name_for_id(cid);
        }
        if let Some(active) = cat.active_name_for_legacy(&meta.name) {
            return Some(active);
        }
        if cat.is_legacy_name_retired(&meta.name) {
            return None;
        }
        Some(meta.name.as_str())
    }

    #[inline]
    pub fn doc_id(&self, doc_idx: u32) -> &str {
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return "";
        }
        let base = self.footer.ids.offset as usize;
        let ids_slice = &self.mmap[base..base + self.footer.ids.len as usize];
        let str_base = (self.num_docs + 1) * 4;
        let s = read_u32_le(ids_slice, i * 4) as usize;
        let e = read_u32_le(ids_slice, (i + 1) * 4) as usize;
        std::str::from_utf8(&ids_slice[str_base + s..str_base + e]).unwrap_or("")
    }

    #[inline]
    pub fn timestamps(&self, doc_idx: u32) -> (i64, i64, Option<i64>) {
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return (0, 0, None);
        }
        let n = self.num_docs;
        let base = self.footer.timestamps.offset as usize;
        let ts = &self.mmap[base..base + self.footer.timestamps.len as usize];
        let created = read_i64_le(ts, i * 8);
        let updated = read_i64_le(ts, n * 8 + i * 8);
        let has_exp_off = n * 16;
        let has_exp_len = bit_bytes(n);
        let exp = if get_bit(&ts[has_exp_off..has_exp_off + has_exp_len], i) {
            Some(read_i64_le(ts, has_exp_off + has_exp_len + i * 8))
        } else {
            None
        };
        (created, updated, exp)
    }

    #[inline]
    pub fn has_bitemporal(&self) -> bool {
        self.footer.bitemporal.is_some()
    }

    #[inline]
    pub fn has_actr(&self) -> bool {
        self.footer.actr.is_some()
    }

    /// Zero-copy O(1) lookup of `(valid_from_ms, valid_until_ms, superseded_by)` for `doc_idx`.
    /// Returns `(None, None, None)` in O(1) when the segment has no bi-temporal columns.
    #[inline]
    pub fn bitemporal(&self, doc_idx: u32) -> (Option<i64>, Option<i64>, Option<&str>) {
        let Some(ref bt) = self.footer.bitemporal else {
            return (None, None, None);
        };
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return (None, None, None);
        }
        let n = self.num_docs;
        let b_len = bit_bytes(n);
        let base = bt.span.offset as usize;
        let buf = &self.mmap[base..base + bt.span.len as usize];
        let has_from = &buf[0..b_len];
        let from_off = b_len;
        let has_until_off = from_off + n * 8;
        let has_until = &buf[has_until_off..has_until_off + b_len];
        let until_off = has_until_off + b_len;
        let sup_off_base = until_off + n * 8;
        let sup_str_base = sup_off_base + (n + 1) * 4;

        let vf = if get_bit(has_from, i) {
            Some(read_i64_le(buf, from_off + i * 8))
        } else {
            None
        };
        let vu = if get_bit(has_until, i) {
            Some(read_i64_le(buf, until_off + i * 8))
        } else {
            None
        };
        let s = read_u32_le(buf, sup_off_base + i * 4) as usize;
        let e = read_u32_le(buf, sup_off_base + (i + 1) * 4) as usize;
        let sup = if e > s && sup_str_base + e <= buf.len() {
            std::str::from_utf8(&buf[sup_str_base + s..sup_str_base + e]).ok()
        } else {
            None
        };
        (vf, vu, sup)
    }

    /// Zero-copy O(1) lookup of `(access_count, last_accessed_at_ms, importance)` for `doc_idx`.
    /// Returns `(0, None, None)` in O(1) when the segment has no ACT-R columns.
    #[inline]
    pub fn actr(&self, doc_idx: u32) -> (u64, Option<i64>, Option<f32>) {
        let Some(ref ac) = self.footer.actr else {
            return (0, None, None);
        };
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return (0, None, None);
        }
        let n = self.num_docs;
        let b_len = bit_bytes(n);
        let base = ac.span.offset as usize;
        let buf = &self.mmap[base..base + ac.span.len as usize];
        let access_count = read_u64_le(buf, i * 8);
        let has_last_off = n * 8;
        let last_off = has_last_off + b_len;
        let has_imp_off = last_off + n * 8;
        let imp_off = has_imp_off + b_len;
        let last_acc = if get_bit(&buf[has_last_off..has_last_off + b_len], i) {
            Some(read_i64_le(buf, last_off + i * 8))
        } else {
            None
        };
        let imp = if get_bit(&buf[has_imp_off..has_imp_off + b_len], i) {
            Some(read_f32_le(buf, imp_off + i * 4))
        } else {
            None
        };
        (access_count, last_acc, imp)
    }

    /// Evaluates event-time validity for `doc_idx` under `scope` at `now_ms`.
    #[inline]
    pub fn is_valid_at(&self, doc_idx: u32, scope: ValidityScope, now_ms: i64) -> bool {
        let Some(at_ms) = scope.eval_at_ms(now_ms) else {
            return true;
        };
        if self.footer.bitemporal.is_none() {
            return true;
        }
        let (vf, vu, _) = self.bitemporal(doc_idx);
        is_valid_at(vf, vu, at_ms)
    }

    /// Evaluates bi-temporal validity across all rows using 256-row ZoneMap block pruning.
    /// Returns `None` (all rows valid) in O(1) when `scope == All` or the segment has no bi-temporal columns.
    pub fn eval_validity_bitset(&self, scope: ValidityScope, now_ms: i64) -> Option<RowBitset> {
        let at_ms = scope.eval_at_ms(now_ms)?;
        let bt = self.footer.bitemporal.as_ref()?;
        let n = self.num_docs;
        let mut out = RowBitset::empty(n);
        let block_size = (self.footer.block_size as usize).max(1);
        for (blk_idx, zone) in bt.zones.iter().enumerate() {
            let start = blk_idx * block_size;
            let end = (start + block_size).min(n);
            if start >= end {
                break;
            }
            // Fast skip: entire block starts strictly after `at_ms` or ended at/before `at_ms`.
            if !zone.any_unbounded_from && zone.min_from > at_ms {
                continue;
            }
            if !zone.any_unbounded_until && zone.max_until <= at_ms {
                continue;
            }
            // Fast accept: every row in the block is guaranteed valid at `at_ms`.
            if !zone.any_unbounded_from
                && !zone.any_unbounded_until
                && zone.max_from <= at_ms
                && zone.min_until > at_ms
            {
                for row in start..end {
                    out.set(row);
                }
                continue;
            }
            for row in start..end {
                if self.is_valid_at(row as u32, scope, now_ms) {
                    out.set(row);
                }
            }
        }
        // Handle any trailing rows if zones was empty (defensive)
        if bt.zones.is_empty() {
            for row in 0..n {
                if self.is_valid_at(row as u32, scope, now_ms) {
                    out.set(row);
                }
            }
        }
        Some(out)
    }

    /// Collects all `(doc_id, superseded_by)` pairs in this segment (O(1) empty when non-bitemporal).
    pub fn collect_superseded_links(&self) -> Vec<(String, String)> {
        if self.footer.bitemporal.is_none() {
            return Vec::new();
        }
        let mut links = Vec::new();
        for i in 0..self.num_docs {
            let (_, _, sup) = self.bitemporal(i as u32);
            if let Some(next_id) = sup {
                links.push((self.doc_id(i as u32).to_string(), next_id.to_string()));
            }
        }
        links
    }

    pub fn iter_ids(&self) -> impl Iterator<Item = (&str, u32)> {
        let end = if self.sorted_ids {
            self.footer.num_docs
        } else {
            0
        };
        (0..end)
            .map(|i| (self.doc_id(i), i))
            .chain(self.id_to_idx.iter().map(|(k, &v)| (k.as_str(), v)))
    }

    /// Returns all per-column [`ColumnStats`] embedded in the `docs.kcol` footer (0 data IO!).
    pub fn column_stats(&self) -> BTreeMap<String, ColumnStats> {
        self.column_stats_with_catalog(None)
    }

    /// Returns per-column [`ColumnStats`] remapped through `catalog` (active renamed names,
    /// omitting dropped `ColumnId`s; 0 data IO!).
    pub fn column_stats_with_catalog(
        &self,
        catalog: Option<&ColumnCatalog>,
    ) -> BTreeMap<String, ColumnStats> {
        let mut out = BTreeMap::new();
        for col in &self.footer.columns {
            let Some(ref st) = col.stats else {
                continue;
            };
            if let Some(logical) = self.logical_name_for_col(col, catalog) {
                out.insert(logical.to_string(), st.clone());
            }
        }
        if let Some(ref st) = self.footer.created_at_stats {
            out.insert("created_at_ms".into(), st.as_ref().clone());
        }
        if let Some(ref st) = self.footer.updated_at_stats {
            out.insert("updated_at_ms".into(), st.as_ref().clone());
        }
        out
    }

    /// Returns the attribute column names and physical kinds present in this `docs.kcol`.
    pub fn column_kinds(&self) -> BTreeMap<String, ColKind> {
        self.footer
            .columns
            .iter()
            .filter(|c| c.kind != ColKind::Overflow)
            .map(|c| (c.name.clone(), c.kind))
            .collect()
    }

    /// O(1) exact posting-bitmap cardinality lookup for indexed `String` equality (`col = target`).
    pub fn exact_bitmap_eq_count(&self, field: &str, target: &str) -> Option<u64> {
        self.exact_bitmap_eq_count_with_catalog(field, target, None)
    }

    /// Catalog-aware O(1) exact posting-bitmap cardinality lookup (`col = target`).
    pub fn exact_bitmap_eq_count_with_catalog(
        &self,
        field: &str,
        target: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> Option<u64> {
        let ResolvedPhysicalCol::Dedicated(col_idx) = self.resolve_physical_col(field, catalog)
        else {
            return None;
        };
        let meta = &self.footer.columns[col_idx];
        if meta.kind != ColKind::String || !meta.has_bitmap_index {
            return None;
        }
        let col = self.col_slice(meta);
        let view = StringColView::parse(col, self.num_docs, true).ok()?;
        let mut bits = RowBitset::empty(self.num_docs);
        if let Some(cid) = view.find_dict_id(target) {
            view.or_posting_into(cid, &mut bits);
        }
        Some(bits.count_ones() as u64)
    }

    /// O(1) exact posting-bitmap cardinality lookup for indexed `StringList` membership (`col CONTAINS tag`).
    pub fn exact_bitmap_contains_count(&self, field: &str, tag: &str) -> Option<u64> {
        self.exact_bitmap_contains_count_with_catalog(field, tag, None)
    }

    /// Catalog-aware O(1) exact posting-bitmap cardinality lookup (`col CONTAINS tag`).
    pub fn exact_bitmap_contains_count_with_catalog(
        &self,
        field: &str,
        tag: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> Option<u64> {
        let ResolvedPhysicalCol::Dedicated(col_idx) = self.resolve_physical_col(field, catalog)
        else {
            return None;
        };
        let meta = &self.footer.columns[col_idx];
        if meta.kind != ColKind::StringList || !meta.has_bitmap_index {
            return None;
        }
        let col = self.col_slice(meta);
        let view = StringListColView::parse(col, self.num_docs, true).ok()?;
        let mut bits = RowBitset::empty(self.num_docs);
        if let Some(cid) = view.find_dict_id(tag) {
            view.or_posting_into(cid, &mut bits);
        }
        Some(bits.count_ones() as u64)
    }

    /// Zero-data-IO upper bound on rows inside `256`-row numeric ZoneMap blocks overlapping `[lo, hi]`.
    pub fn zonemap_surviving_rows(
        &self,
        field: &str,
        lo: Option<(f64, bool)>,
        hi: Option<(f64, bool)>,
    ) -> Option<u64> {
        self.zonemap_surviving_rows_with_catalog(field, lo, hi, None)
    }

    /// Catalog-aware zero-data-IO upper bound on rows inside numeric ZoneMap blocks overlapping `[lo, hi]`.
    pub fn zonemap_surviving_rows_with_catalog(
        &self,
        field: &str,
        lo: Option<(f64, bool)>,
        hi: Option<(f64, bool)>,
        catalog: Option<&ColumnCatalog>,
    ) -> Option<u64> {
        let ResolvedPhysicalCol::Dedicated(col_idx) = self.resolve_physical_col(field, catalog)
        else {
            return None;
        };
        let meta = &self.footer.columns[col_idx];
        let block_sz = (self.footer.block_size as usize).max(1);
        let n = self.num_docs;
        match meta.kind {
            ColKind::I64 if !meta.zone_i64.is_empty() => {
                let mut rows = 0u64;
                for (b, z) in meta.zone_i64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    let zmin = z.min as f64;
                    let zmax = z.max as f64;
                    let ok_lo = match lo {
                        Some((v, true)) => zmax >= v,
                        Some((v, false)) => zmax > v,
                        None => true,
                    };
                    let ok_hi = match hi {
                        Some((v, true)) => zmin <= v,
                        Some((v, false)) => zmin < v,
                        None => true,
                    };
                    if ok_lo && ok_hi {
                        let start = b * block_sz;
                        let end = (start + block_sz).min(n);
                        rows += (end.saturating_sub(start)) as u64;
                    }
                }
                Some(rows)
            }
            ColKind::F64 if !meta.zone_f64.is_empty() => {
                let mut rows = 0u64;
                for (b, z) in meta.zone_f64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    let ok_lo = match lo {
                        Some((v, true)) => z.max >= v,
                        Some((v, false)) => z.max > v,
                        None => true,
                    };
                    let ok_hi = match hi {
                        Some((v, true)) => z.min <= v,
                        Some((v, false)) => z.min < v,
                        None => true,
                    };
                    if ok_lo && ok_hi {
                        let start = b * block_sz;
                        let end = (start + block_sz).min(n);
                        rows += (end.saturating_sub(start)) as u64;
                    }
                }
                Some(rows)
            }
            _ => None,
        }
    }

    /// Evaluates TTL liveness (`expires_at_ms.is_none() || expires_at_ms > now_ms`) into a `RowBitset`.
    /// O(1) fast-path when no docs have TTL or `now_ms < min_expires_at_ms`!
    pub fn alive_bitset(&self, now_ms: i64) -> RowBitset {
        let n = self.num_docs;
        if !self.footer.any_expires || now_ms < self.footer.min_expires_at_ms {
            return RowBitset::all(n);
        }
        let base = self.footer.timestamps.offset as usize;
        let ts = &self.mmap[base..base + self.footer.timestamps.len as usize];
        let has_exp_off = n * 16;
        let has_exp_len = bit_bytes(n);
        let has_exp = &ts[has_exp_off..has_exp_off + has_exp_len];
        let exp_vals_off = has_exp_off + has_exp_len;

        let mut out = RowBitset::all(n);
        for i in 0..n {
            if get_bit(has_exp, i) {
                let exp = read_i64_le(ts, exp_vals_off + i * 8);
                if exp <= now_ms {
                    out.clear(i);
                }
            }
        }
        out
    }

    /// Evaluates any `Filter` + mandatory TTL gate using built-in inverted Bitmaps,
    /// per-256-row numeric ZoneMaps, and dense column slices (zero JSON parsing on typed columns!).
    pub fn evaluate_filter_bitset(
        &self,
        filter: Option<&Filter>,
        now_ms: i64,
    ) -> Result<RowBitset> {
        self.evaluate_filter_bitset_with_catalog(filter, now_ms, None)
    }

    /// Evaluates any `Filter` + mandatory TTL gate resolving physical `ColumnId`s and `_overflow`
    /// (`ColumnId = 0`) through `catalog`.
    pub fn evaluate_filter_bitset_with_catalog(
        &self,
        filter: Option<&Filter>,
        now_ms: i64,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        if let Some(f) = filter {
            f.validate()?;
        }
        let mut alive = self.alive_bitset(now_ms);
        if let Some(f) = filter {
            let matched = self.eval_filter_raw(f, catalog)?;
            alive.and_with(&matched);
        }
        Ok(alive)
    }

    fn eval_filter_raw(
        &self,
        filter: &Filter,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        match filter {
            Filter::And(clauses) => {
                let mut acc = RowBitset::all(n);
                for c in clauses {
                    let sub = self.eval_filter_raw(c, catalog)?;
                    acc.and_with(&sub);
                    if acc.is_empty() {
                        break;
                    }
                }
                Ok(acc)
            }
            Filter::Or(clauses) => {
                let mut acc = RowBitset::empty(n);
                for c in clauses {
                    let sub = self.eval_filter_raw(c, catalog)?;
                    acc.or_with(&sub);
                }
                Ok(acc)
            }
            Filter::Not(inner) => {
                let mut sub = self.eval_filter_raw(inner, catalog)?;
                sub.invert();
                Ok(sub)
            }
            Filter::Eq { field, value } => self.eval_eq(field, value, false, catalog),
            Filter::Ne { field, value } => self.eval_eq(field, value, true, catalog),
            Filter::Gt { field, value } => self.eval_cmp(field, value, CmpOp::Gt, catalog),
            Filter::Gte { field, value } => self.eval_cmp(field, value, CmpOp::Gte, catalog),
            Filter::Lt { field, value } => self.eval_cmp(field, value, CmpOp::Lt, catalog),
            Filter::Lte { field, value } => self.eval_cmp(field, value, CmpOp::Lte, catalog),
            Filter::In { field, values } => self.eval_in(field, values, catalog),
            Filter::Exists { field } => self.eval_exists(field, catalog),
            Filter::IsNull { field } => {
                let mut present = self.eval_exists(field, catalog)?;
                present.invert();
                Ok(present)
            }
            Filter::Prefix { field, prefix } => self.eval_prefix(field, prefix, catalog),
            Filter::Regex { field, pattern } => self.eval_regex(field, pattern, catalog),
            Filter::Contains { field, value } => {
                self.eval_contains_any(field, std::slice::from_ref(value), catalog)
            }
            Filter::ContainsAny { field, values } => self.eval_contains_any(field, values, catalog),
            Filter::ContainsAll { field, values } => self.eval_contains_all(field, values, catalog),
        }
    }

    fn eval_eq(
        &self,
        field: &str,
        value: &AttrValue,
        negate: bool,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = if negate {
                    Filter::Ne {
                        field: field.to_string(),
                        value: value.clone(),
                    }
                } else {
                    Filter::Eq {
                        field: field.to_string(),
                        value: value.clone(),
                    }
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);

        match meta.kind {
            ColKind::Bool => {
                let present = RowBitset::from_raw_bytes(&col[..p_len], n);
                let AttrValue::Bool(target) = value else {
                    return Ok(if negate { present } else { RowBitset::empty(n) });
                };
                let mut vals = RowBitset::from_raw_bytes(&col[p_len..p_len * 2], n);
                if !*target {
                    vals.invert();
                }
                if negate {
                    vals.invert();
                }
                vals.and_with(&present);
                Ok(vals)
            }
            ColKind::I64 => {
                let Some(target_f) = value.as_f64() else {
                    return Ok(if negate {
                        RowBitset::from_raw_bytes(&col[..p_len], n)
                    } else {
                        RowBitset::empty(n)
                    });
                };
                let exact_i64 = match value {
                    AttrValue::I64(v) => Some(*v),
                    AttrValue::F64(f) => {
                        if f.fract() == 0.0 && *f >= (i64::MIN as f64) && *f <= (i64::MAX as f64) {
                            Some(*f as i64)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let mut eq_bits = RowBitset::empty(n);
                let present_bytes = &col[..p_len];
                let block_sz = self.footer.block_size as usize;
                for (b, z) in meta.zone_i64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    if let Some(ti) = exact_i64 {
                        if ti < z.min || ti > z.max {
                            continue;
                        }
                    } else if target_f < (z.min as f64) - 1.0 || target_f > (z.max as f64) + 1.0 {
                        continue;
                    }
                    let start = b * block_sz;
                    let end = (start + block_sz).min(n);
                    for i in start..end {
                        if get_bit(present_bytes, i) {
                            let v = read_i64_le(col, p_len + i * 8);
                            let matched = match value {
                                AttrValue::I64(ti) => v == *ti,
                                _ => ((v as f64) - target_f).abs() <= f64::EPSILON,
                            };
                            if matched {
                                eq_bits.set(i);
                            }
                        }
                    }
                }
                if negate {
                    let mut present = RowBitset::from_raw_bytes(present_bytes, n);
                    present.and_not_with(&eq_bits);
                    Ok(present)
                } else {
                    Ok(eq_bits)
                }
            }
            ColKind::F64 => {
                let Some(target) = value.as_f64() else {
                    return Ok(if negate {
                        RowBitset::from_raw_bytes(&col[..p_len], n)
                    } else {
                        RowBitset::empty(n)
                    });
                };
                let mut eq_bits = RowBitset::empty(n);
                let present_bytes = &col[..p_len];
                let block_sz = self.footer.block_size as usize;
                for (b, z) in meta.zone_f64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    if !z.has_nan
                        && (target < z.min - f64::EPSILON || target > z.max + f64::EPSILON)
                    {
                        continue;
                    }
                    let start = b * block_sz;
                    let end = (start + block_sz).min(n);
                    for i in start..end {
                        if get_bit(present_bytes, i) {
                            let v = read_f64_le(col, p_len + i * 8);
                            if (v - target).abs() <= f64::EPSILON {
                                eq_bits.set(i);
                            }
                        }
                    }
                }
                if negate {
                    let mut present = RowBitset::from_raw_bytes(present_bytes, n);
                    present.and_not_with(&eq_bits);
                    Ok(present)
                } else {
                    Ok(eq_bits)
                }
            }
            ColKind::String => {
                let present_bytes = &col[..p_len];
                let AttrValue::String(target) = value else {
                    return Ok(if negate {
                        RowBitset::from_raw_bytes(present_bytes, n)
                    } else {
                        RowBitset::empty(n)
                    });
                };
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let mut eq_bits = RowBitset::empty(n);
                if let Some(cid) = view.find_dict_id(target.as_str()) {
                    view.or_posting_into(cid, &mut eq_bits);
                }
                if negate {
                    let mut present = RowBitset::from_raw_bytes(present_bytes, n);
                    present.and_not_with(&eq_bits);
                    Ok(present)
                } else {
                    Ok(eq_bits)
                }
            }
            ColKind::StringList => {
                let present_bytes = &col[..p_len];
                let AttrValue::StringList(target_list) = value else {
                    return Ok(if negate {
                        RowBitset::from_raw_bytes(present_bytes, n)
                    } else {
                        RowBitset::empty(n)
                    });
                };
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut target_codes = Vec::with_capacity(target_list.len());
                let mut all_in_dict = true;
                for s in target_list {
                    if let Some(cid) = view.find_dict_id(s.as_str()) {
                        target_codes.push(cid);
                    } else {
                        all_in_dict = false;
                        break;
                    }
                }
                let mut eq_bits = RowBitset::empty(n);
                if all_in_dict {
                    for i in 0..n {
                        if get_bit(present_bytes, i) && view.row_equals_codes(i, &target_codes) {
                            eq_bits.set(i);
                        }
                    }
                }
                if negate {
                    let mut present = RowBitset::from_raw_bytes(present_bytes, n);
                    present.and_not_with(&eq_bits);
                    Ok(present)
                } else {
                    Ok(eq_bits)
                }
            }
            ColKind::Mixed => {
                let f = if negate {
                    Filter::Ne {
                        field: field.to_string(),
                        value: value.clone(),
                    }
                } else {
                    Filter::Eq {
                        field: field.to_string(),
                        value: value.clone(),
                    }
                };
                self.eval_mixed_column(meta, field, &f)
            }
            ColKind::Overflow => Ok(RowBitset::empty(n)),
        }
    }

    fn eval_in(
        &self,
        field: &str,
        values: &[AttrValue],
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        if values.is_empty() {
            return Ok(RowBitset::empty(n));
        }
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::In {
                    field: field.to_string(),
                    values: values.to_vec(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        // Fast path for dictionary-encoded String column using inverted bitmaps!
        if meta.kind == ColKind::String {
            let col = self.col_slice(meta);
            let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
            let mut out = RowBitset::empty(n);
            for v in values {
                if let AttrValue::String(s) = v {
                    if let Some(cid) = view.find_dict_id(s.as_str()) {
                        view.or_posting_into(cid, &mut out);
                    }
                }
            }
            return Ok(out);
        }
        let mut out = RowBitset::empty(n);
        for v in values {
            let sub = self.eval_eq(field, v, false, catalog)?;
            out.or_with(&sub);
        }
        Ok(out)
    }

    fn eval_cmp(
        &self,
        field: &str,
        value: &AttrValue,
        op: CmpOp,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = match op {
                    CmpOp::Gt => Filter::Gt {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Gte => Filter::Gte {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Lt => Filter::Lt {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Lte => Filter::Lte {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);
        let block_sz = self.footer.block_size as usize;

        match meta.kind {
            ColKind::I64 => {
                let Some(target_f) = value.as_f64() else {
                    return Ok(RowBitset::empty(n));
                };
                let target_i64 = match value {
                    AttrValue::I64(v) => Some(*v),
                    _ => None,
                };
                let present_bytes = &col[..p_len];
                let mut out = RowBitset::empty(n);
                for (b, z) in meta.zone_i64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    let (can_match, all_match) = match target_i64 {
                        Some(ti) => zone_cmp_i64(z.min, z.max, ti, op),
                        None => zone_cmp_f64(z.min as f64, z.max as f64, target_f, op),
                    };
                    if !can_match {
                        continue;
                    }
                    let start = b * block_sz;
                    let end = (start + block_sz).min(n);
                    if all_match {
                        for i in start..end {
                            if get_bit(present_bytes, i) {
                                out.set(i);
                            }
                        }
                    } else {
                        for i in start..end {
                            if get_bit(present_bytes, i) {
                                let v = read_i64_le(col, p_len + i * 8);
                                let ok = match target_i64 {
                                    Some(ti) => op.eval_ord(v.cmp(&ti)),
                                    None => (v as f64)
                                        .partial_cmp(&target_f)
                                        .is_some_and(|o| op.eval_ord(o)),
                                };
                                if ok {
                                    out.set(i);
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }
            ColKind::F64 => {
                let Some(target) = value.as_f64() else {
                    return Ok(RowBitset::empty(n));
                };
                if target.is_nan() {
                    return Ok(RowBitset::empty(n));
                }
                let present_bytes = &col[..p_len];
                let mut out = RowBitset::empty(n);
                for (b, z) in meta.zone_f64.iter().enumerate() {
                    if !z.has_any {
                        continue;
                    }
                    let (can_match, all_match) = if z.has_nan {
                        (true, false)
                    } else {
                        zone_cmp_f64(z.min, z.max, target, op)
                    };
                    if !can_match {
                        continue;
                    }
                    let start = b * block_sz;
                    let end = (start + block_sz).min(n);
                    if all_match {
                        for i in start..end {
                            if get_bit(present_bytes, i) {
                                out.set(i);
                            }
                        }
                    } else {
                        for i in start..end {
                            if get_bit(present_bytes, i) {
                                let v = read_f64_le(col, p_len + i * 8);
                                if v.partial_cmp(&target).is_some_and(|o| op.eval_ord(o)) {
                                    out.set(i);
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }
            ColKind::String => {
                let AttrValue::String(target) = value else {
                    return Ok(RowBitset::empty(n));
                };
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let (lo, hi) = view.dict_range_for_cmp(target.as_str(), op);
                let mut out = RowBitset::empty(n);
                if lo >= hi {
                    return Ok(out);
                }
                if view.has_bitmap_index && (hi - lo) <= 64 {
                    for cid in lo..hi {
                        view.or_posting_into(cid as u32, &mut out);
                    }
                } else {
                    let present_bytes = &col[..p_len];
                    for i in 0..n {
                        if get_bit(present_bytes, i) {
                            let c = view.code_at(i) as usize;
                            if c >= lo && c < hi {
                                out.set(i);
                            }
                        }
                    }
                }
                Ok(out)
            }
            ColKind::Mixed => {
                let f = match op {
                    CmpOp::Gt => Filter::Gt {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Gte => Filter::Gte {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Lt => Filter::Lt {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                    CmpOp::Lte => Filter::Lte {
                        field: field.to_string(),
                        value: value.clone(),
                    },
                };
                self.eval_mixed_column(meta, field, &f)
            }
            ColKind::Bool | ColKind::StringList | ColKind::Overflow => Ok(RowBitset::empty(n)),
        }
    }

    fn eval_contains_any(
        &self,
        field: &str,
        values: &[String],
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        if values.is_empty() {
            return Ok(RowBitset::empty(n));
        }
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::ContainsAny {
                    field: field.to_string(),
                    values: values.to_vec(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        match meta.kind {
            ColKind::StringList => {
                let col = self.col_slice(meta);
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut out = RowBitset::empty(n);
                for target in values {
                    if let Some(cid) = view.find_dict_id(target.as_str()) {
                        view.or_posting_into(cid, &mut out);
                    }
                }
                Ok(out)
            }
            ColKind::Mixed => self.eval_mixed_column(
                meta,
                field,
                &Filter::ContainsAny {
                    field: field.to_string(),
                    values: values.to_vec(),
                },
            ),
            _ => Ok(RowBitset::empty(n)),
        }
    }

    fn eval_contains_all(
        &self,
        field: &str,
        values: &[String],
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        if values.is_empty() {
            return Ok(RowBitset::empty(n));
        }
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::ContainsAll {
                    field: field.to_string(),
                    values: values.to_vec(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        match meta.kind {
            ColKind::StringList => {
                let col = self.col_slice(meta);
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut acc = RowBitset::all(n);
                for target in values {
                    let Some(cid) = view.find_dict_id(target.as_str()) else {
                        return Ok(RowBitset::empty(n));
                    };
                    let mut one = RowBitset::empty(n);
                    view.or_posting_into(cid, &mut one);
                    acc.and_with(&one);
                    if acc.is_empty() {
                        break;
                    }
                }
                Ok(acc)
            }
            ColKind::Mixed => self.eval_mixed_column(
                meta,
                field,
                &Filter::ContainsAll {
                    field: field.to_string(),
                    values: values.to_vec(),
                },
            ),
            _ => Ok(RowBitset::empty(n)),
        }
    }

    fn eval_exists(&self, field: &str, catalog: Option<&ColumnCatalog>) -> Result<RowBitset> {
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::Exists {
                    field: field.to_string(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        if meta.kind == ColKind::Mixed {
            return self.eval_mixed_column(
                meta,
                field,
                &Filter::Exists {
                    field: field.to_string(),
                },
            );
        }
        if meta.kind == ColKind::Overflow {
            return Ok(RowBitset::empty(n));
        }
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);
        if p_len > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated column presence bitset".into(),
            ));
        }
        Ok(RowBitset::from_raw_bytes(&col[..p_len], n))
    }

    fn eval_prefix(
        &self,
        field: &str,
        prefix: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::Prefix {
                    field: field.to_string(),
                    prefix: prefix.to_string(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);

        match meta.kind {
            ColKind::String => {
                if prefix.is_empty() {
                    return Ok(RowBitset::from_raw_bytes(&col[..p_len], n));
                }
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let (lo, hi) = view.dict_prefix_range(prefix);
                let mut out = RowBitset::empty(n);
                if lo >= hi {
                    return Ok(out);
                }
                if view.has_bitmap_index && (hi - lo) <= 64 {
                    for cid in lo..hi {
                        view.or_posting_into(cid as u32, &mut out);
                    }
                } else {
                    let present = &col[..p_len];
                    for i in 0..n {
                        if get_bit(present, i) {
                            let c = view.code_at(i) as usize;
                            if c >= lo && c < hi {
                                out.set(i);
                            }
                        }
                    }
                }
                Ok(out)
            }
            ColKind::StringList => {
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let (lo, hi) = view.dict_prefix_range(prefix);
                let mut out = RowBitset::empty(n);
                if lo >= hi {
                    return Ok(out);
                }
                if view.has_bitmap_index && (hi - lo) <= 64 {
                    for cid in lo..hi {
                        view.or_posting_into(cid as u32, &mut out);
                    }
                } else {
                    let present = &col[..p_len];
                    for i in 0..n {
                        if get_bit(present, i)
                            && view.row_has_code_in_range(i, lo as u32, hi as u32)
                        {
                            out.set(i);
                        }
                    }
                }
                Ok(out)
            }
            ColKind::Mixed => self.eval_mixed_column(
                meta,
                field,
                &Filter::Prefix {
                    field: field.to_string(),
                    prefix: prefix.to_string(),
                },
            ),
            ColKind::Bool | ColKind::I64 | ColKind::F64 | ColKind::Overflow => {
                Ok(RowBitset::empty(n))
            }
        }
    }

    fn eval_regex(
        &self,
        field: &str,
        pattern: &str,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<RowBitset> {
        let re = crate::types::compile_cached_regex(pattern)?;
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let leaf = Filter::Regex {
                    field: field.to_string(),
                    pattern: pattern.to_string(),
                };
                return self.eval_overflow_leaf(ov_idx, &leaf);
            }
            ResolvedPhysicalCol::Absent => return Ok(RowBitset::empty(n)),
        };
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);

        match meta.kind {
            ColKind::String => {
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let mut matched_cids = Vec::new();
                for cid in 0..view.dict_count {
                    if re.is_match(view.dict_str(cid as u32)) {
                        matched_cids.push(cid as u32);
                    }
                }
                let mut out = RowBitset::empty(n);
                if matched_cids.is_empty() {
                    return Ok(out);
                }
                if view.has_bitmap_index && matched_cids.len() <= 64 {
                    for cid in matched_cids {
                        view.or_posting_into(cid, &mut out);
                    }
                } else {
                    let mut dict_hit = vec![false; view.dict_count];
                    for cid in matched_cids {
                        dict_hit[cid as usize] = true;
                    }
                    let present = &col[..p_len];
                    for i in 0..n {
                        if get_bit(present, i) && dict_hit[view.code_at(i) as usize] {
                            out.set(i);
                        }
                    }
                }
                Ok(out)
            }
            ColKind::StringList => {
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut matched_cids = Vec::new();
                for cid in 0..view.dict_count {
                    if re.is_match(view.dict_str(cid as u32)) {
                        matched_cids.push(cid as u32);
                    }
                }
                let mut out = RowBitset::empty(n);
                if matched_cids.is_empty() {
                    return Ok(out);
                }
                if view.has_bitmap_index && matched_cids.len() <= 64 {
                    for cid in matched_cids {
                        view.or_posting_into(cid, &mut out);
                    }
                } else {
                    let mut dict_hit = vec![false; view.dict_count];
                    for cid in matched_cids {
                        dict_hit[cid as usize] = true;
                    }
                    let present = &col[..p_len];
                    for i in 0..n {
                        if get_bit(present, i) && view.row_matches_dict_mask(i, &dict_hit) {
                            out.set(i);
                        }
                    }
                }
                Ok(out)
            }
            ColKind::Mixed => self.eval_mixed_column(
                meta,
                field,
                &Filter::Regex {
                    field: field.to_string(),
                    pattern: pattern.to_string(),
                },
            ),
            ColKind::Bool | ColKind::I64 | ColKind::F64 | ColKind::Overflow => {
                Ok(RowBitset::empty(n))
            }
        }
    }

    fn eval_mixed_column(
        &self,
        meta: &AttrColumnMeta,
        logical_field: &str,
        filter: &Filter,
    ) -> Result<RowBitset> {
        let n = self.num_docs;
        let block_sz = self.footer.block_size as usize;
        let mut out = RowBitset::empty(n);
        let mut tmp_map = BTreeMap::new();
        for (b, span) in meta.mixed_chunks.iter().enumerate() {
            let vals: Vec<Option<AttrValue>> = self.decode_mixed_chunk(*span)?;
            let base = b * block_sz;
            for (j, opt_v) in vals.into_iter().enumerate() {
                tmp_map.clear();
                if let Some(v) = opt_v {
                    tmp_map.insert(logical_field.to_string(), v);
                }
                if filter.matches_attrs(&tmp_map) {
                    out.set(base + j);
                }
            }
        }
        Ok(out)
    }

    fn eval_overflow_leaf(&self, ov_idx: usize, leaf_filter: &Filter) -> Result<RowBitset> {
        let n = self.num_docs;
        let meta = &self.footer.columns[ov_idx];
        let block_sz = (self.footer.block_size as usize).max(1);
        let mut out = RowBitset::empty(n);
        let empty = BTreeMap::new();
        for (b, span) in meta.mixed_chunks.iter().enumerate() {
            let rows = self.decode_overflow_chunk(*span)?;
            let base = b * block_sz;
            for (j, map_opt) in rows.iter().enumerate() {
                let row_i = base + j;
                if row_i >= n {
                    break;
                }
                let attrs = map_opt.as_ref().unwrap_or(&empty);
                if leaf_filter.matches_attrs(attrs) {
                    out.set(row_i);
                }
            }
        }
        Ok(out)
    }

    fn decode_overflow_chunk(
        &self,
        span: ChunkSpan,
    ) -> Result<Vec<Option<BTreeMap<String, AttrValue>>>> {
        let bytes = self.decode_chunk_bytes(span)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt overflow chunk json: {e}")))
    }

    fn load_overflow_row(
        &self,
        ov_idx: usize,
        doc_idx: u32,
    ) -> Result<Option<BTreeMap<String, AttrValue>>> {
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return Ok(None);
        }
        let meta = &self.footer.columns[ov_idx];
        let block_sz = (self.footer.block_size as usize).max(1);
        let b = i / block_sz;
        let local = i % block_sz;
        let Some(&span) = meta.mixed_chunks.get(b) else {
            return Ok(None);
        };
        let mut rows = self.decode_overflow_chunk(span)?;
        if local < rows.len() {
            Ok(rows.swap_remove(local))
        } else {
            Ok(None)
        }
    }

    fn col_slice(&self, meta: &AttrColumnMeta) -> &[u8] {
        let s = meta.span.offset as usize;
        let e = s + meta.span.len as usize;
        &self.mmap[s..e]
    }

    fn decode_chunk_bytes(&self, span: ChunkSpan) -> Result<DecodedChunk> {
        let bounds = || KallimaError::CorruptArtifact("docs.kcol chunk out of bounds".into());
        let start = usize::try_from(span.offset).map_err(|_| bounds())?;
        let end = start.checked_add(span.len as usize).ok_or_else(bounds)?;
        let bytes = self.mmap.get(start..end).ok_or_else(bounds)?;
        DecodedChunk::decode(bytes, span.compressed, self.memory())
    }

    fn decode_mixed_chunk(&self, span: ChunkSpan) -> Result<Vec<Option<AttrValue>>> {
        let bytes = self.decode_chunk_bytes(span)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt mixed chunk json: {e}")))
    }

    pub fn load_text(&self, doc_idx: u32) -> Result<Option<String>> {
        let i = doc_idx as usize;
        if i >= self.num_docs {
            return Ok(None);
        }
        let block_sz = self.footer.block_size as usize;
        let b = i / block_sz;
        let local = i % block_sz;
        let Some(&span) = self.footer.text_chunks.get(b) else {
            return Ok(None);
        };
        let rows_in_chunk = (self.num_docs - b * block_sz).min(block_sz);
        self.require_text()?;
        let buf = self.decode_chunk_bytes(span)?;
        Self::text_at(&buf, rows_in_chunk, local)
    }

    pub(crate) fn document_cursor(&self) -> Result<DocumentCursor<'_>> {
        self.require_text()?;
        self.merge_cursor()
    }

    /// A merge supplies lazy text pages at the physical winning row. Keep
    /// the ordinary local cursor strict for staged input and full replay.
    pub(crate) fn merge_cursor(&self) -> Result<DocumentCursor<'_>> {
        self.check_page_layout()?;
        Ok(DocumentCursor {
            reader: self,
            page: None,
            chunk: DecodedChunk::default(),
            #[cfg(test)]
            loads: 0,
        })
    }

    /// The staged reader has no ID hash table. Validate the physical layout
    /// independently of the extra identity checks required for full replay.
    pub(crate) fn index_documents<'a>(
        &'a self,
        expected: usize,
        catalog: &'a ColumnCatalog,
    ) -> Result<impl Iterator<Item = Result<Document>> + 'a> {
        if self.len() != expected {
            return Err(KallimaError::CorruptArtifact(
                "staged KCOL row count mismatch".into(),
            ));
        }
        let mut cursor = self.document_cursor()?;
        Ok((0..self.footer.num_docs).map(move |idx| cursor.load(idx, catalog)))
    }

    pub(crate) fn check_page_layout(&self) -> Result<()> {
        if self.footer.block_size as usize != KCOL_BLOCK_SIZE
            || self.footer.text_chunks.len() != self.num_docs.div_ceil(KCOL_BLOCK_SIZE)
        {
            return Err(KallimaError::CorruptArtifact(
                "invalid KCOL page layout".into(),
            ));
        }
        Ok(())
    }

    /// Point reads and full replay must agree on the row identity and page
    /// layout, including when this reader holds only KCOL metadata.
    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) fn check_replay_layout(&self) -> Result<()> {
        self.check_page_layout()?;
        if !self.sorted_ids && self.id_to_idx.len() != self.num_docs {
            return Err(KallimaError::CorruptArtifact(
                "invalid KCOL replay layout".into(),
            ));
        }
        Ok(())
    }

    /// Physical-order legacy replay. Keep only one decompressed text block
    /// live, using the same checked row decoder as point and Range reads.
    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) fn scan_text(
        &self,
        mut visit: impl FnMut(u32, &str, Option<String>) -> Result<()>,
    ) -> Result<()> {
        self.require_text()?;
        self.check_replay_layout()?;
        let block = self.footer.block_size as usize;
        for (page, &span) in self.footer.text_chunks.iter().enumerate() {
            let start = page * block;
            let count = (self.num_docs - start).min(block);
            let buf = self.decode_chunk_bytes(span)?;
            for local in 0..count {
                let idx = (start + local) as u32;
                visit(idx, self.doc_id(idx), Self::text_at(&buf, count, local)?)?;
            }
        }
        Ok(())
    }

    fn require_text(&self) -> Result<()> {
        if self.metadata_only {
            return Err(KallimaError::CorruptArtifact(
                "remote KCOL text requires batch hydration".into(),
            ));
        }
        Ok(())
    }

    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) fn text_compression(&self, page: usize) -> Option<bool> {
        (self.footer.block_size as usize == KCOL_BLOCK_SIZE)
            .then(|| self.footer.text_chunks.get(page).map(|s| s.compressed))
            .flatten()
    }

    /// Decode one fetched page once, even when several winners share it.
    pub(crate) fn text_rows(
        &self,
        page: usize,
        raw: &[u8],
        rows: &[(usize, u32)],
        out: &mut [Option<String>],
    ) -> Result<()> {
        let span = self
            .footer
            .text_chunks
            .get(page)
            .filter(|s| s.len as usize == raw.len())
            .ok_or_else(|| KallimaError::CorruptArtifact("unexpected KCOL text frame".into()))?;
        let count = (self.num_docs - page * KCOL_BLOCK_SIZE).min(KCOL_BLOCK_SIZE);
        if !span.compressed {
            return Self::copy_text_rows(raw, count, rows, out);
        }
        if Self::needs_stream(
            zstd::zstd_safe::get_frame_content_size(raw)
                .ok()
                .flatten()
                .unwrap_or(u64::MAX),
        ) {
            return self.stream_text_rows(page, raw.len() as u64, raw, rows, out);
        }
        let buf = DecodedChunk::decode(raw, true, self.memory())?;
        Self::copy_text_rows(&buf, count, rows, out)
    }

    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) fn decode_text_rows(
        raw: &[u8],
        compressed: bool,
        count: usize,
        rows: &[(usize, u32)],
        out: &mut [Option<String>],
    ) -> Result<()> {
        let buf = DecodedChunk::decode(raw, compressed, None)?;
        Self::copy_text_rows(&buf, count, rows, out)
    }

    fn copy_text_rows(
        buf: &[u8],
        count: usize,
        rows: &[(usize, u32)],
        out: &mut [Option<String>],
    ) -> Result<()> {
        for &(slot, idx) in rows {
            out[slot] = Self::text_at(buf, count, idx as usize % KCOL_BLOCK_SIZE)?;
        }
        Ok(())
    }

    fn text_at(buf: &[u8], rows_in_chunk: usize, local: usize) -> Result<Option<String>> {
        let p_len = bit_bytes(rows_in_chunk);
        if buf.len() < p_len + (rows_in_chunk + 1) * 4 {
            return Err(KallimaError::CorruptArtifact(
                "truncated text chunk header".into(),
            ));
        }
        if !get_bit(&buf[..p_len], local) {
            return Ok(None);
        }
        let off_base = p_len;
        let str_base = p_len + (rows_in_chunk + 1) * 4;
        let s = read_u32_le(buf, off_base + local * 4) as usize;
        let e = read_u32_le(buf, off_base + (local + 1) * 4) as usize;
        if str_base + e > buf.len() || s > e {
            return Err(KallimaError::CorruptArtifact(
                "corrupt text chunk offsets".into(),
            ));
        }
        let txt = std::str::from_utf8(&buf[str_base + s..str_base + e])
            .map_err(|err| KallimaError::CorruptArtifact(format!("invalid text utf8: {err}")))?;
        Ok(Some(txt.to_string()))
    }

    pub fn load_attr_by_idx(&self, col_idx: usize, doc_idx: u32) -> Result<Option<AttrValue>> {
        let i = doc_idx as usize;
        let n = self.num_docs;
        if i >= n {
            return Ok(None);
        }
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);

        match meta.kind {
            ColKind::Bool => {
                if !get_bit(&col[..p_len], i) {
                    return Ok(None);
                }
                Ok(Some(AttrValue::Bool(get_bit(&col[p_len..p_len * 2], i))))
            }
            ColKind::I64 => {
                if !get_bit(&col[..p_len], i) {
                    return Ok(None);
                }
                Ok(Some(AttrValue::I64(read_i64_le(col, p_len + i * 8))))
            }
            ColKind::F64 => {
                if !get_bit(&col[..p_len], i) {
                    return Ok(None);
                }
                Ok(Some(AttrValue::F64(read_f64_le(col, p_len + i * 8))))
            }
            ColKind::String => {
                if !get_bit(&col[..p_len], i) {
                    return Ok(None);
                }
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let cid = view.code_at(i);
                Ok(Some(AttrValue::String(view.dict_str(cid).to_string())))
            }
            ColKind::StringList => {
                if !get_bit(&col[..p_len], i) {
                    return Ok(None);
                }
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut items = Vec::new();
                for cid in view.row_codes(i) {
                    items.push(view.dict_str(cid).to_string());
                }
                Ok(Some(AttrValue::StringList(items)))
            }
            ColKind::Mixed => {
                let block_sz = self.footer.block_size as usize;
                let b = i / block_sz;
                let local = i % block_sz;
                let Some(&span) = meta.mixed_chunks.get(b) else {
                    return Ok(None);
                };
                let mut vals = self.decode_mixed_chunk(span)?;
                if local < vals.len() {
                    Ok(vals.swap_remove(local))
                } else {
                    Ok(None)
                }
            }
            ColKind::Overflow => Ok(None),
        }
    }

    pub fn load_attr(&self, field: &str, doc_idx: u32) -> Result<Option<AttrValue>> {
        self.load_attr_with_catalog(field, doc_idx, None)
    }

    /// Loads one logical attribute value at `doc_idx` resolving physical `ColumnId` / `_overflow` via `catalog`.
    pub fn load_attr_with_catalog(
        &self,
        field: &str,
        doc_idx: u32,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<Option<AttrValue>> {
        match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(col_idx) => self.load_attr_by_idx(col_idx, doc_idx),
            ResolvedPhysicalCol::Overflow(ov_idx) => Ok(self
                .load_overflow_row(ov_idx, doc_idx)?
                .and_then(|mut map| map.remove(field))),
            ResolvedPhysicalCol::Absent => Ok(None),
        }
    }

    /// Column-pruned single-document hydration (never decompresses `text` or unprojected columns!).
    pub fn load_doc_projected(
        &self,
        doc_idx: u32,
        include_text: bool,
        include_attributes: bool,
        attr_projection: Option<&HashSet<&str>>,
    ) -> Result<Option<Document>> {
        self.load_doc_projected_with_catalog(
            doc_idx,
            include_text,
            include_attributes,
            attr_projection,
            None,
        )
    }

    /// Column-pruned single-document hydration resolving physical `ColumnId`s (handling `RENAME`,
    /// masking retired/dropped `ColumnId`s) and `_overflow` (`ColumnId = 0`) through `catalog`.
    pub fn load_doc_projected_with_catalog(
        &self,
        doc_idx: u32,
        include_text: bool,
        include_attributes: bool,
        attr_projection: Option<&HashSet<&str>>,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<Option<Document>> {
        if (doc_idx as usize) >= self.num_docs {
            return Ok(None);
        }
        let id = self.doc_id(doc_idx).to_string();
        let (created_at_ms, updated_at_ms, expires_at_ms) = self.timestamps(doc_idx);
        let text = if include_text {
            self.load_text(doc_idx)?
        } else {
            None
        };
        let mut attributes = BTreeMap::new();
        let cat_opt = catalog.filter(|c| !c.is_empty());
        if include_attributes {
            match attr_projection {
                Some(proj) => {
                    let mut overflow_needed: Vec<&str> = Vec::new();
                    let mut ov_col_idx: Option<usize> = None;
                    for &col_name in proj {
                        match self.resolve_physical_col(col_name, catalog) {
                            ResolvedPhysicalCol::Dedicated(col_idx) => {
                                if let Some(val) = self.load_attr_by_idx(col_idx, doc_idx)? {
                                    attributes.insert(col_name.to_string(), val);
                                }
                            }
                            ResolvedPhysicalCol::Overflow(ov_idx) => {
                                ov_col_idx = Some(ov_idx);
                                overflow_needed.push(col_name);
                            }
                            ResolvedPhysicalCol::Absent => {}
                        }
                    }
                    if !overflow_needed.is_empty() {
                        if let Some(ov_idx) = ov_col_idx {
                            if let Some(mut ov_map) = self.load_overflow_row(ov_idx, doc_idx)? {
                                for col_name in overflow_needed {
                                    if let Some(val) = ov_map.remove(col_name) {
                                        attributes.insert(col_name.to_string(), val);
                                    }
                                }
                            }
                        }
                    }
                }
                None => {
                    for (col_idx, meta) in self.footer.columns.iter().enumerate() {
                        if meta.kind == ColKind::Overflow
                            || meta.column_id == Some(OVERFLOW_COLUMN_ID)
                        {
                            if let Some(ov_map) = self.load_overflow_row(col_idx, doc_idx)? {
                                for (k, v) in ov_map {
                                    let masked = cat_opt.is_some_and(|cat| {
                                        cat.is_overflow_name_dropped(&k)
                                            || cat.active_entry(&k).is_some()
                                    });
                                    if !masked {
                                        attributes.entry(k).or_insert(v);
                                    }
                                }
                            }
                            continue;
                        }
                        if let Some(logical_name) = self.logical_name_for_col(meta, catalog) {
                            if let Some(val) = self.load_attr_by_idx(col_idx, doc_idx)? {
                                attributes.insert(logical_name.to_string(), val);
                            }
                        }
                    }
                }
            }
        }
        let (valid_from_ms, valid_until_ms, superseded_by) = self.bitemporal(doc_idx);
        let (access_count, last_accessed_at_ms, importance) = self.actr(doc_idx);
        Ok(Some(Document {
            id,
            text,
            vector: None,
            named_vectors: BTreeMap::new(),
            attributes,
            created_at_ms,
            updated_at_ms,
            expires_at_ms,
            valid_from_ms,
            valid_until_ms,
            superseded_by: superseded_by.map(str::to_string),
            access_count,
            last_accessed_at_ms,
            importance,
        }))
    }

    /// Fast dictionary-accelerated single-column grouped count over `visible_bits`
    /// (zero JSON parsing, zero per-row string allocation!).
    pub fn aggregate_single_column(
        &self,
        field: &str,
        visible_bits: &RowBitset,
        unwind_list: bool,
    ) -> Result<Vec<(Option<AttrValue>, usize)>> {
        self.aggregate_single_column_with_catalog(field, visible_bits, unwind_list, None)
    }

    /// Catalog-aware single-column grouped count resolving immutable `ColumnId`s and `_overflow`.
    pub fn aggregate_single_column_with_catalog(
        &self,
        field: &str,
        visible_bits: &RowBitset,
        unwind_list: bool,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<Vec<(Option<AttrValue>, usize)>> {
        let n = self.num_docs;
        let col_idx = match self.resolve_physical_col(field, catalog) {
            ResolvedPhysicalCol::Dedicated(idx) => idx,
            ResolvedPhysicalCol::Overflow(ov_idx) => {
                let mut map: HashMap<String, (Option<AttrValue>, usize)> = HashMap::new();
                for idx in visible_bits.iter_ones() {
                    let v = self
                        .load_overflow_row(ov_idx, idx)?
                        .and_then(|mut m| m.remove(field));
                    if unwind_list {
                        if let Some(AttrValue::StringList(items)) = v {
                            if items.is_empty() {
                                let k = serde_json::to_string(&Option::<AttrValue>::None)
                                    .unwrap_or_default();
                                map.entry(k).or_insert((None, 0)).1 += 1;
                            } else {
                                for item in items {
                                    let sv = Some(AttrValue::String(item));
                                    let k = serde_json::to_string(&sv).unwrap_or_default();
                                    map.entry(k).or_insert((sv, 0)).1 += 1;
                                }
                            }
                            continue;
                        }
                    }
                    let k = serde_json::to_string(&v).unwrap_or_default();
                    map.entry(k).or_insert((v, 0)).1 += 1;
                }
                return Ok(map.into_values().collect());
            }
            ResolvedPhysicalCol::Absent => {
                let total = visible_bits.count_ones();
                return Ok(if total > 0 {
                    vec![(None, total)]
                } else {
                    Vec::new()
                });
            }
        };
        let meta = &self.footer.columns[col_idx];
        let col = self.col_slice(meta);
        let p_len = bit_bytes(n);
        let present_bytes = &col[..p_len];

        match meta.kind {
            ColKind::String => {
                let view = StringColView::parse(col, n, meta.has_bitmap_index)?;
                let mut counts = vec![0usize; view.dict_count];
                let mut missing = 0usize;
                for idx in visible_bits.iter_ones() {
                    let i = idx as usize;
                    if get_bit(present_bytes, i) {
                        let cid = view.code_at(i) as usize;
                        if cid < counts.len() {
                            counts[cid] += 1;
                        }
                    } else {
                        missing += 1;
                    }
                }
                let mut out = Vec::new();
                if missing > 0 {
                    out.push((None, missing));
                }
                for (cid, cnt) in counts.into_iter().enumerate() {
                    if cnt > 0 {
                        out.push((
                            Some(AttrValue::String(view.dict_str(cid as u32).to_string())),
                            cnt,
                        ));
                    }
                }
                Ok(out)
            }
            ColKind::StringList if unwind_list => {
                let view = StringListColView::parse(col, n, meta.has_bitmap_index)?;
                let mut counts = vec![0usize; view.dict_count];
                let mut missing_or_empty = 0usize;
                for idx in visible_bits.iter_ones() {
                    let i = idx as usize;
                    if get_bit(present_bytes, i) {
                        let codes = view.row_codes(i);
                        if codes.is_empty() {
                            missing_or_empty += 1;
                        } else {
                            for cid in codes {
                                if (cid as usize) < counts.len() {
                                    counts[cid as usize] += 1;
                                }
                            }
                        }
                    } else {
                        missing_or_empty += 1;
                    }
                }
                let mut out = Vec::new();
                if missing_or_empty > 0 {
                    out.push((None, missing_or_empty));
                }
                for (cid, cnt) in counts.into_iter().enumerate() {
                    if cnt > 0 {
                        out.push((
                            Some(AttrValue::String(view.dict_str(cid as u32).to_string())),
                            cnt,
                        ));
                    }
                }
                Ok(out)
            }
            ColKind::Bool => {
                let mut c_true = 0usize;
                let mut c_false = 0usize;
                let mut c_none = 0usize;
                let val_bytes = &col[p_len..p_len * 2];
                for idx in visible_bits.iter_ones() {
                    let i = idx as usize;
                    if get_bit(present_bytes, i) {
                        if get_bit(val_bytes, i) {
                            c_true += 1;
                        } else {
                            c_false += 1;
                        }
                    } else {
                        c_none += 1;
                    }
                }
                let mut out = Vec::new();
                if c_true > 0 {
                    out.push((Some(AttrValue::Bool(true)), c_true));
                }
                if c_false > 0 {
                    out.push((Some(AttrValue::Bool(false)), c_false));
                }
                if c_none > 0 {
                    out.push((None, c_none));
                }
                Ok(out)
            }
            ColKind::I64 => {
                let mut map: HashMap<Option<i64>, usize> = HashMap::new();
                for idx in visible_bits.iter_ones() {
                    let i = idx as usize;
                    let key = if get_bit(present_bytes, i) {
                        Some(read_i64_le(col, p_len + i * 8))
                    } else {
                        None
                    };
                    *map.entry(key).or_insert(0) += 1;
                }
                Ok(map
                    .into_iter()
                    .map(|(k, cnt)| (k.map(AttrValue::I64), cnt))
                    .collect())
            }
            ColKind::F64 | ColKind::StringList | ColKind::Mixed | ColKind::Overflow => {
                // Generic single-column fallback still avoids touching `text` or any other column!
                let mut map: HashMap<String, (Option<AttrValue>, usize)> = HashMap::new();
                for idx in visible_bits.iter_ones() {
                    let v = self.load_attr_by_idx(col_idx, idx)?;
                    let k = serde_json::to_string(&v).unwrap_or_default();
                    map.entry(k).or_insert((v, 0)).1 += 1;
                }
                Ok(map.into_values().collect())
            }
        }
    }

    /// Reconstructs all canonical `Document`s efficiently (decompresses each text/mixed chunk once).
    pub fn read_all_docs(&self) -> Result<Vec<Document>> {
        self.require_text()?;
        let n = self.num_docs;
        let block_sz = self.footer.block_size as usize;
        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            let (created_at_ms, updated_at_ms, expires_at_ms) = self.timestamps(i as u32);
            let (valid_from_ms, valid_until_ms, superseded_by) = self.bitemporal(i as u32);
            let (access_count, last_accessed_at_ms, importance) = self.actr(i as u32);
            docs.push(Document {
                id: self.doc_id(i as u32).to_string(),
                text: None,
                vector: None,
                named_vectors: BTreeMap::new(),
                attributes: BTreeMap::new(),
                created_at_ms,
                updated_at_ms,
                expires_at_ms,
                valid_from_ms,
                valid_until_ms,
                superseded_by: superseded_by.map(str::to_string),
                access_count,
                last_accessed_at_ms,
                importance,
            });
        }

        // Batch-decode text chunks once each
        for (b, &span) in self.footer.text_chunks.iter().enumerate() {
            let base = b * block_sz;
            let rows_in_chunk = (n - base).min(block_sz);
            let buf = self.decode_chunk_bytes(span)?;
            let p_len = bit_bytes(rows_in_chunk);
            let str_base = p_len + (rows_in_chunk + 1) * 4;
            for local in 0..rows_in_chunk {
                if get_bit(&buf[..p_len], local) {
                    let s = read_u32_le(&buf, p_len + local * 4) as usize;
                    let e = read_u32_le(&buf, p_len + (local + 1) * 4) as usize;
                    let txt =
                        std::str::from_utf8(&buf[str_base + s..str_base + e]).map_err(|err| {
                            KallimaError::CorruptArtifact(format!("invalid text utf8: {err}"))
                        })?;
                    docs[base + local].text = Some(txt.to_string());
                }
            }
        }

        // Batch-decode each attribute column
        for (col_idx, meta) in self.footer.columns.iter().enumerate() {
            if meta.kind == ColKind::Overflow {
                for (b, &span) in meta.mixed_chunks.iter().enumerate() {
                    let base = b * block_sz;
                    let rows = self.decode_overflow_chunk(span)?;
                    for (local, map_opt) in rows.into_iter().enumerate() {
                        if let Some(ov_map) = map_opt {
                            if base + local < n {
                                for (k, v) in ov_map {
                                    docs[base + local].attributes.entry(k).or_insert(v);
                                }
                            }
                        }
                    }
                }
            } else if meta.kind == ColKind::Mixed {
                for (b, &span) in meta.mixed_chunks.iter().enumerate() {
                    let base = b * block_sz;
                    let vals = self.decode_mixed_chunk(span)?;
                    for (local, opt_v) in vals.into_iter().enumerate() {
                        if let Some(v) = opt_v {
                            if base + local < n {
                                docs[base + local].attributes.insert(meta.name.clone(), v);
                            }
                        }
                    }
                }
            } else {
                for (i, doc) in docs.iter_mut().enumerate().take(n) {
                    if let Some(val) = self.load_attr_by_idx(col_idx, i as u32)? {
                        doc.attributes.insert(meta.name.clone(), val);
                    }
                }
            }
        }

        Ok(docs)
    }
}

#[derive(Debug, Clone, Copy)]
enum CmpOp {
    Gt,
    Gte,
    Lt,
    Lte,
}

impl CmpOp {
    #[inline]
    fn eval_ord(self, ord: std::cmp::Ordering) -> bool {
        match self {
            CmpOp::Gt => ord.is_gt(),
            CmpOp::Gte => ord.is_ge(),
            CmpOp::Lt => ord.is_lt(),
            CmpOp::Lte => ord.is_le(),
        }
    }
}

#[inline]
fn zone_cmp_i64(zmin: i64, zmax: i64, target: i64, op: CmpOp) -> (bool, bool) {
    match op {
        CmpOp::Gt => (zmax > target, zmin > target),
        CmpOp::Gte => (zmax >= target, zmin >= target),
        CmpOp::Lt => (zmin < target, zmax < target),
        CmpOp::Lte => (zmin <= target, zmax <= target),
    }
}

#[inline]
fn zone_cmp_f64(zmin: f64, zmax: f64, target: f64, op: CmpOp) -> (bool, bool) {
    match op {
        CmpOp::Gt => (zmax > target, zmin > target),
        CmpOp::Gte => (zmax >= target, zmin >= target),
        CmpOp::Lt => (zmin < target, zmax < target),
        CmpOp::Lte => (zmin <= target, zmax <= target),
    }
}

struct StringColView<'a> {
    col: &'a [u8],
    num_docs: usize,
    dict_count: usize,
    dict_offsets_pos: usize,
    dict_bytes_pos: usize,
    code_width: u8,
    codes_pos: usize,
    has_bitmap_index: bool,
    posting_offsets_pos: usize,
    postings_base: usize,
}

impl<'a> StringColView<'a> {
    fn parse(col: &'a [u8], num_docs: usize, has_bitmap_index: bool) -> Result<Self> {
        let p_len = bit_bytes(num_docs);
        if col.len() < p_len + 8 {
            return Err(KallimaError::CorruptArtifact(
                "truncated String column header".into(),
            ));
        }
        let dict_count = read_u32_le(col, p_len) as usize;
        let dict_offsets_pos = p_len + 4;
        let dict_bytes_pos = dict_offsets_pos + (dict_count + 1) * 4;
        if dict_bytes_pos > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated String dictionary offsets".into(),
            ));
        }
        let dict_total_bytes = read_u32_le(col, dict_offsets_pos + dict_count * 4) as usize;
        let code_width_pos = dict_bytes_pos + dict_total_bytes;
        if code_width_pos >= col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated String dictionary bytes".into(),
            ));
        }
        let code_width = col[code_width_pos];
        let codes_pos = code_width_pos + 1;
        let codes_len = num_docs * (code_width as usize);
        let posting_offsets_pos = codes_pos + codes_len;
        let postings_base = if has_bitmap_index {
            posting_offsets_pos + (dict_count + 1) * 4
        } else {
            posting_offsets_pos
        };
        if postings_base > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated String column payload".into(),
            ));
        }
        Ok(Self {
            col,
            num_docs,
            dict_count,
            dict_offsets_pos,
            dict_bytes_pos,
            code_width,
            codes_pos,
            has_bitmap_index,
            posting_offsets_pos,
            postings_base,
        })
    }

    #[inline]
    fn dict_str(&self, cid: u32) -> &'a str {
        let i = cid as usize;
        let s = read_u32_le(self.col, self.dict_offsets_pos + i * 4) as usize;
        let e = read_u32_le(self.col, self.dict_offsets_pos + (i + 1) * 4) as usize;
        std::str::from_utf8(&self.col[self.dict_bytes_pos + s..self.dict_bytes_pos + e])
            .unwrap_or("")
    }

    fn find_dict_id(&self, target: &str) -> Option<u32> {
        let mut lo = 0usize;
        let mut hi = self.dict_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.dict_str(mid as u32).cmp(target) {
                std::cmp::Ordering::Equal => return Some(mid as u32),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn dict_range_for_cmp(&self, target: &str, op: CmpOp) -> (usize, usize) {
        let lower_bound = |strict: bool| -> usize {
            let mut lo = 0usize;
            let mut hi = self.dict_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = self.dict_str(mid as u32);
                let move_right = if strict { s <= target } else { s < target };
                if move_right {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        match op {
            CmpOp::Gt => (lower_bound(true), self.dict_count),
            CmpOp::Gte => (lower_bound(false), self.dict_count),
            CmpOp::Lt => (0, lower_bound(false)),
            CmpOp::Lte => (0, lower_bound(true)),
        }
    }

    fn dict_prefix_range(&self, prefix: &str) -> (usize, usize) {
        if prefix.is_empty() {
            return (0, self.dict_count);
        }
        // Lower bound: first index where dict_str(i) >= prefix
        let mut lo = 0usize;
        let mut hi = self.dict_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.dict_str(mid as u32) < prefix {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = lo;
        // Upper bound: first index >= start where !dict_str(i).starts_with(prefix)
        let mut u_lo = start;
        let mut u_hi = self.dict_count;
        while u_lo < u_hi {
            let mid = u_lo + (u_hi - u_lo) / 2;
            if self.dict_str(mid as u32).starts_with(prefix) {
                u_lo = mid + 1;
            } else {
                u_hi = mid;
            }
        }
        (start, u_lo)
    }

    #[inline]
    fn code_at(&self, row: usize) -> u32 {
        if self.code_width == 2 {
            read_u16_le(self.col, self.codes_pos + row * 2) as u32
        } else {
            read_u32_le(self.col, self.codes_pos + row * 4)
        }
    }

    fn or_posting_into(&self, cid: u32, out: &mut RowBitset) {
        if self.has_bitmap_index {
            let s = read_u32_le(self.col, self.posting_offsets_pos + (cid as usize) * 4) as usize;
            let e =
                read_u32_le(self.col, self.posting_offsets_pos + (cid as usize + 1) * 4) as usize;
            or_encoded_posting(
                &self.col[self.postings_base + s..self.postings_base + e],
                out,
            );
        } else {
            let p_len = bit_bytes(self.num_docs);
            let present = &self.col[..p_len];
            for i in 0..self.num_docs {
                if get_bit(present, i) && self.code_at(i) == cid {
                    out.set(i);
                }
            }
        }
    }
}

struct StringListColView<'a> {
    col: &'a [u8],
    num_docs: usize,
    dict_count: usize,
    dict_offsets_pos: usize,
    dict_bytes_pos: usize,
    row_offsets_pos: usize,
    tag_codes_pos: usize,
    has_bitmap_index: bool,
    posting_offsets_pos: usize,
    postings_base: usize,
}

impl<'a> StringListColView<'a> {
    fn parse(col: &'a [u8], num_docs: usize, has_bitmap_index: bool) -> Result<Self> {
        let p_len = bit_bytes(num_docs);
        if col.len() < p_len + 8 {
            return Err(KallimaError::CorruptArtifact(
                "truncated StringList column header".into(),
            ));
        }
        let dict_count = read_u32_le(col, p_len) as usize;
        let dict_offsets_pos = p_len + 4;
        let dict_bytes_pos = dict_offsets_pos + (dict_count + 1) * 4;
        if dict_bytes_pos > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated StringList dictionary offsets".into(),
            ));
        }
        let dict_total_bytes = read_u32_le(col, dict_offsets_pos + dict_count * 4) as usize;
        let row_offsets_pos = dict_bytes_pos + dict_total_bytes;
        let tag_codes_pos = row_offsets_pos + (num_docs + 1) * 4;
        if tag_codes_pos > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated StringList row offsets".into(),
            ));
        }
        let total_tags = read_u32_le(col, row_offsets_pos + num_docs * 4) as usize;
        let posting_offsets_pos = tag_codes_pos + total_tags * 4;
        let postings_base = if has_bitmap_index {
            posting_offsets_pos + (dict_count + 1) * 4
        } else {
            posting_offsets_pos
        };
        if postings_base > col.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated StringList payload".into(),
            ));
        }
        Ok(Self {
            col,
            num_docs,
            dict_count,
            dict_offsets_pos,
            dict_bytes_pos,
            row_offsets_pos,
            tag_codes_pos,
            has_bitmap_index,
            posting_offsets_pos,
            postings_base,
        })
    }

    #[inline]
    fn dict_str(&self, cid: u32) -> &'a str {
        let i = cid as usize;
        let s = read_u32_le(self.col, self.dict_offsets_pos + i * 4) as usize;
        let e = read_u32_le(self.col, self.dict_offsets_pos + (i + 1) * 4) as usize;
        std::str::from_utf8(&self.col[self.dict_bytes_pos + s..self.dict_bytes_pos + e])
            .unwrap_or("")
    }

    fn find_dict_id(&self, target: &str) -> Option<u32> {
        let mut lo = 0usize;
        let mut hi = self.dict_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.dict_str(mid as u32).cmp(target) {
                std::cmp::Ordering::Equal => return Some(mid as u32),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn dict_prefix_range(&self, prefix: &str) -> (usize, usize) {
        if prefix.is_empty() {
            return (0, self.dict_count);
        }
        let mut lo = 0usize;
        let mut hi = self.dict_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.dict_str(mid as u32) < prefix {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = lo;
        let mut u_lo = start;
        let mut u_hi = self.dict_count;
        while u_lo < u_hi {
            let mid = u_lo + (u_hi - u_lo) / 2;
            if self.dict_str(mid as u32).starts_with(prefix) {
                u_lo = mid + 1;
            } else {
                u_hi = mid;
            }
        }
        (start, u_lo)
    }

    fn row_has_code_in_range(&self, row: usize, lo: u32, hi: u32) -> bool {
        let s = read_u32_le(self.col, self.row_offsets_pos + row * 4) as usize;
        let e = read_u32_le(self.col, self.row_offsets_pos + (row + 1) * 4) as usize;
        for k in s..e {
            let c = read_u32_le(self.col, self.tag_codes_pos + k * 4);
            if c >= lo && c < hi {
                return true;
            }
        }
        false
    }

    fn row_matches_dict_mask(&self, row: usize, mask: &[bool]) -> bool {
        let s = read_u32_le(self.col, self.row_offsets_pos + row * 4) as usize;
        let e = read_u32_le(self.col, self.row_offsets_pos + (row + 1) * 4) as usize;
        for k in s..e {
            let c = read_u32_le(self.col, self.tag_codes_pos + k * 4) as usize;
            if mask.get(c).copied().unwrap_or(false) {
                return true;
            }
        }
        false
    }

    fn row_codes(&self, row: usize) -> Vec<u32> {
        let s = read_u32_le(self.col, self.row_offsets_pos + row * 4) as usize;
        let e = read_u32_le(self.col, self.row_offsets_pos + (row + 1) * 4) as usize;
        let mut out = Vec::with_capacity(e.saturating_sub(s));
        for k in s..e {
            out.push(read_u32_le(self.col, self.tag_codes_pos + k * 4));
        }
        out
    }

    fn row_equals_codes(&self, row: usize, target: &[u32]) -> bool {
        let s = read_u32_le(self.col, self.row_offsets_pos + row * 4) as usize;
        let e = read_u32_le(self.col, self.row_offsets_pos + (row + 1) * 4) as usize;
        if e.saturating_sub(s) != target.len() {
            return false;
        }
        for (offset, &want) in target.iter().enumerate() {
            if read_u32_le(self.col, self.tag_codes_pos + (s + offset) * 4) != want {
                return false;
            }
        }
        true
    }

    fn or_posting_into(&self, cid: u32, out: &mut RowBitset) {
        if self.has_bitmap_index {
            let s = read_u32_le(self.col, self.posting_offsets_pos + (cid as usize) * 4) as usize;
            let e =
                read_u32_le(self.col, self.posting_offsets_pos + (cid as usize + 1) * 4) as usize;
            or_encoded_posting(
                &self.col[self.postings_base + s..self.postings_base + e],
                out,
            );
        } else {
            let p_len = bit_bytes(self.num_docs);
            let present = &self.col[..p_len];
            for i in 0..self.num_docs {
                if get_bit(present, i) {
                    let s = read_u32_le(self.col, self.row_offsets_pos + i * 4) as usize;
                    let e = read_u32_le(self.col, self.row_offsets_pos + (i + 1) * 4) as usize;
                    for k in s..e {
                        if read_u32_le(self.col, self.tag_codes_pos + k * 4) == cid {
                            out.set(i);
                            break;
                        }
                    }
                }
            }
        }
    }
}

fn or_encoded_posting(entry: &[u8], out: &mut RowBitset) {
    if entry.is_empty() {
        return;
    }
    match entry[0] {
        0 => {
            if entry.len() < 5 {
                return;
            }
            let count = read_u32_le(entry, 1) as usize;
            for k in 0..count {
                let off = 5 + k * 4;
                if off + 4 <= entry.len() {
                    out.set(read_u32_le(entry, off) as usize);
                }
            }
        }
        1 => {
            let bs = RowBitset::from_raw_bytes(&entry[1..], out.len());
            out.or_with(&bs);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn sample_docs(n: usize) -> Vec<Document> {
        let cats = ["alpha", "beta", "gamma", "delta", "omega"];
        let tags = ["rust", "s3", "oss", "memory", "vip", "agent"];
        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            let mut attrs = BTreeMap::new();
            if i % 7 != 0 {
                attrs.insert(
                    "category".into(),
                    AttrValue::String(cats[i % cats.len()].into()),
                );
            }
            if i % 5 != 0 {
                attrs.insert("priority".into(), AttrValue::I64((i % 100) as i64 - 20));
            }
            if i % 6 != 0 {
                attrs.insert("score".into(), AttrValue::F64((i % 50) as f64 * 0.25));
            }
            if i % 4 != 0 {
                attrs.insert("verified".into(), AttrValue::Bool(i % 2 == 0));
            }
            if i % 3 != 0 {
                let t = vec![
                    tags[i % tags.len()].to_string(),
                    tags[(i * 7 + 1) % tags.len()].to_string(),
                ];
                attrs.insert("tags".into(), AttrValue::StringList(t));
            }
            // Mixed heterogeneous column to verify schemaless fallback parity!
            if i % 11 == 0 {
                attrs.insert("mixed".into(), AttrValue::I64(i as i64));
            } else if i % 11 == 1 {
                attrs.insert("mixed".into(), AttrValue::String(format!("m_{i}")));
            }

            docs.push(Document {
                id: format!("doc_{i:04}"),
                text: if i % 9 == 0 {
                    None
                } else {
                    Some(format!("Agent memory #{i} 中英双语列式存储验证 payload"))
                },
                vector: None,
                attributes: attrs,
                created_at_ms: 1_700_000_000_000 + (i as i64) * 100,
                updated_at_ms: 1_700_000_000_500 + (i as i64) * 100,
                expires_at_ms: if i % 10 == 0 {
                    Some(1_700_000_050_000)
                } else if i % 10 == 1 {
                    Some(1_700_000_200_000)
                } else {
                    None
                },
                ..Document::default()
            });
        }
        docs
    }

    #[test]
    fn compaction_cursor_decodes_each_page_once_and_can_seek_backwards() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("docs.kcol");
        let mut docs = sample_docs(KCOL_BLOCK_SIZE * 2 + 1);
        docs[255].text = Some(String::new());
        docs[256].text = Some("第一页之后 · αβ".into());
        docs[511].text = None;
        docs[512].text = Some("短尾".into());
        docs[512].access_count = 12;
        docs[512].importance = Some(0.75);
        docs[512].last_accessed_at_ms = Some(99);
        docs[512].valid_from_ms = Some(3);
        docs[512].valid_until_ms = Some(9);
        docs[512].superseded_by = Some("replacement".into());
        let mut catalog = ColumnCatalog::default();
        catalog.adopt_legacy_column("category", DType::Utf8, 1)?;
        catalog.adopt_legacy_column("mixed", DType::Utf8, 1)?;
        write_kcol_with_catalog(&docs, &path, Some(&catalog))?;
        let reader = KcolReader::open_sequential(&path)?;
        assert!(reader.id_to_idx.is_empty() && reader.has_overflow_column());
        assert!(reader.footer.text_chunks[0].compressed);
        assert!(reader.index_documents(docs.len() + 1, &catalog).is_err());
        let actual = reader
            .index_documents(docs.len(), &catalog)?
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(actual, docs);
        let mut cursor = reader.document_cursor()?;
        for (idx, doc) in docs.iter().enumerate() {
            assert_eq!(&cursor.load(idx as u32, &catalog)?, doc);
            assert_eq!(cursor.loads, 1 + idx / KCOL_BLOCK_SIZE);
        }
        for idx in [256, 511, 255, 1, 0, 512] {
            assert_eq!(cursor.load(idx as u32, &catalog)?, docs[idx]);
        }
        assert_eq!(cursor.loads, 6);
        assert!(cursor.load(docs.len() as u32, &catalog).is_err());
        Ok(())
    }

    #[test]
    fn compaction_cursor_fails_closed_on_invalid_page_or_layout() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("docs.kcol");
        let docs = sample_docs(257);
        write_kcol(&docs, &path)?;
        let mut reader = KcolReader::open_sequential(&path)?;
        let catalog = ColumnCatalog::default();
        reader.footer.text_chunks[1].offset = u64::MAX;
        {
            let mut cursor = reader.document_cursor()?;
            assert_eq!(cursor.load(1, &catalog)?, docs[1]);
            assert!(matches!(
                cursor.load(256, &catalog),
                Err(KallimaError::CorruptArtifact(_))
            ));
            assert_eq!(cursor.load(2, &catalog)?, docs[2]);
            assert_eq!(cursor.loads, 2);
        }
        assert!(reader
            .index_documents(257, &catalog)?
            .nth(256)
            .unwrap()
            .is_err());
        reader.footer.block_size = 0;
        assert!(reader.document_cursor().is_err());
        reader.footer.block_size = KCOL_BLOCK_SIZE as u32;
        reader.footer.text_chunks.pop();
        assert!(reader.document_cursor().is_err());
        Ok(())
    }

    #[test]
    fn metadata_reader_preserves_columns_and_short_final_page() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("docs.kcol");
        let meta = dir.path().join("docs.kcol.meta");
        let mut docs = sample_docs(700);
        docs[699].access_count = 12;
        docs[699].importance = Some(0.75);
        docs[699].last_accessed_at_ms = Some(99);
        docs[699].valid_from_ms = Some(1);
        docs[699].valid_until_ms = Some(9);
        docs[699].superseded_by = Some("replacement".into());
        let mut catalog = ColumnCatalog::default();
        catalog.adopt_legacy_column("mixed", DType::Utf8, 1)?;
        catalog.adopt_legacy_column("category", DType::Utf8, 1)?;
        write_kcol_with_catalog(&docs, &path, Some(&catalog))?;
        let raw = fs::read(&path)?;
        let chunks = text_ranges(&path)?;
        let last = &chunks[2];
        let mut lengths = vec![chunks[0].start];
        lengths.extend(chunks.iter().map(|r| r.end - r.start));
        lengths.push(raw.len() as u64 - last.end);
        let mut compact = raw[..chunks[0].start as usize].to_vec();
        compact.extend_from_slice(&raw[last.end as usize..]);
        compact.extend_from_slice(&crc32fast::hash(&compact).to_le_bytes());
        fs::write(&meta, &compact)?;
        let memory = MemoryManager::new(4 << 20);
        let mut reader = KcolReader::open_accounted(
            &meta,
            true,
            Some(&lengths),
            &memory,
            MemoryPoolKind::HotReaders,
        )?;
        assert!(reader.sorted_ids && reader.id_to_idx.is_empty());
        assert!(reader.id_filter.is_empty());
        assert_eq!(reader.get_idx("doc_0699"), Some(699));
        assert_eq!(reader.get_idx("doc_0001a"), None);
        assert!(reader.id_filter.is_empty());
        let before = memory.used_bytes();
        reader.prepare_id_filter()?;
        reader.prepare_id_filter()?;
        assert_eq!(reader.id_filter.len(), docs.len().div_ceil(4));
        assert_eq!(
            memory.used_bytes(),
            before + reader.id_filter.len() as u64 * 8
        );
        assert_eq!(reader.reserved_bytes(), memory.used_bytes());
        assert_eq!(
            reader.reserved_bytes(),
            mapped_bytes(compact.len() as u64)
                + u64::from(read_u32_le(&compact, 24)) * 3
                + reader.id_filter.len() as u64 * 8
        );
        reader.check_replay_layout()?;
        assert_eq!(reader.iter_ids().count(), docs.len());
        for (id, idx) in reader.iter_ids() {
            assert_eq!(id, docs[idx as usize].id);
            assert_eq!(reader.get_idx(id), Some(idx));
        }
        for missing in ["", "doc_0001a", "doc_0700"] {
            assert_eq!(reader.get_idx(missing), None);
        }
        reader.id_filter.fill(u64::MAX); // force false positives
        assert_eq!(reader.get_idx("doc_0001a"), None);
        assert_eq!(reader.get_idx("doc_0699"), Some(699));
        assert!(reader.has_overflow_column() && reader.has_bitemporal() && reader.has_actr());
        for row in [0, 1, 255, 256, 512, 699] {
            let actual =
                reader.load_doc_projected_with_catalog(row, false, true, None, Some(&catalog))?;
            let mut expected = docs[row as usize].clone();
            expected.text = None;
            assert_eq!(actual, Some(expected));
        }
        assert!(reader.load_text(699).is_err());
        assert!(reader.document_cursor().is_err());
        assert!(reader.read_all_docs().is_err());
        let mut texts = vec![None; 3];
        reader.text_rows(
            2,
            &raw[last.start as usize..last.end as usize],
            &[(2, 699), (0, 512), (1, 513)],
            &mut texts,
        )?;
        assert_eq!(
            texts,
            [docs[512].text.clone(), None, docs[699].text.clone()]
        );
        drop(reader);
        assert_eq!(memory.used_bytes(), 0);
        lengths[1] += 1;
        lengths[2] -= 1;
        assert!(KcolReader::open_metadata(&meta, &lengths).is_err());
        lengths[1] -= 1;
        lengths[2] += 1;
        compact[KCOL_HEADER_LEN] ^= 1;
        fs::write(&meta, compact)?;
        assert!(KcolReader::open_metadata(&meta, &lengths).is_err());
        Ok(())
    }

    #[test]
    fn metadata_index_preserves_unsorted_and_duplicate_id_semantics() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("docs.kcol");
        let meta = dir.path().join("docs.kcol.meta");
        for duplicate in [false, true] {
            let mut docs = sample_docs(4);
            docs.swap(1, 2);
            if duplicate {
                docs[3].id = docs[0].id.clone();
            }
            write_kcol(&docs, &path)?;
            let raw = fs::read(&path)?;
            let chunk = text_ranges(&path)?[0].clone();
            let mut data = raw[..chunk.start as usize].to_vec();
            data.extend_from_slice(&raw[chunk.end as usize..]);
            data.extend_from_slice(&crc32fast::hash(&data).to_le_bytes());
            fs::write(&meta, data)?;
            let lengths = [
                chunk.start,
                chunk.end - chunk.start,
                raw.len() as u64 - chunk.end,
            ];
            let reader = KcolReader::open_metadata(&meta, &lengths)?;
            assert!(!reader.sorted_ids);
            assert!(reader.id_filter.is_empty());
            assert_eq!(reader.get_idx("doc_0001"), Some(2));
            assert_eq!(
                reader.get_idx("doc_0000"),
                Some(if duplicate { 3 } else { 0 })
            );
            assert_eq!(reader.iter_ids().count(), 4 - usize::from(duplicate));
            assert_eq!(reader.check_replay_layout().is_err(), duplicate);
        }
        Ok(())
    }

    #[test]
    fn replay_rejects_overflowing_or_missing_text_pages() -> Result<()> {
        let dir = tempdir().unwrap();
        let path = dir.path().join("docs.kcol");
        write_kcol(&sample_docs(2), &path)?;
        let mut reader = KcolReader::open(&path)?;
        let block = reader.footer.block_size;
        reader.footer.block_size = 0;
        assert!(reader.check_replay_layout().is_err());
        reader.footer.block_size = block;
        reader.footer.text_chunks[0].offset = u64::MAX;
        assert!(matches!(
            reader.scan_text(|_, _, _| Ok(())),
            Err(KallimaError::CorruptArtifact(_))
        ));
        reader.footer.text_chunks.clear();
        assert!(matches!(
            reader.scan_text(|_, _, _| Ok(())),
            Err(KallimaError::CorruptArtifact(_))
        ));
        Ok(())
    }

    #[test]
    fn test_kcol_roundtrip_projection_aggregate_and_full_filter_parity() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("docs.kcol");
        let docs = sample_docs(700);
        write_kcol(&docs, &path).unwrap();

        let reader = KcolReader::open(&path).unwrap();
        assert_eq!(reader.len(), docs.len());

        // 1. Exact lossless round-trip of all documents
        let restored = reader.read_all_docs().unwrap();
        assert_eq!(restored, docs);

        // 2. Column-pruned projection check
        let proj: HashSet<&str> = ["category", "priority"].into_iter().collect();
        let p_doc = reader
            .load_doc_projected(15, false, true, Some(&proj))
            .unwrap()
            .unwrap();
        assert_eq!(p_doc.id, docs[15].id);
        assert!(p_doc.text.is_none());
        assert_eq!(
            p_doc.attributes.get("category"),
            docs[15].attributes.get("category")
        );
        assert_eq!(
            p_doc.attributes.get("priority"),
            docs[15].attributes.get("priority")
        );
        assert!(!p_doc.attributes.contains_key("verified"));
        assert!(!p_doc.attributes.contains_key("tags"));

        // 3. Exhaustive differential parity across every Filter operator + TTL + Missing fields + Mixed col
        let now_ms = 1_700_000_100_000;
        let filters = vec![
            Filter::Eq {
                field: "category".into(),
                value: AttrValue::String("beta".into()),
            },
            Filter::Ne {
                field: "category".into(),
                value: AttrValue::String("beta".into()),
            },
            Filter::Gt {
                field: "category".into(),
                value: AttrValue::String("beta".into()),
            },
            Filter::Lte {
                field: "category".into(),
                value: AttrValue::String("gamma".into()),
            },
            Filter::In {
                field: "category".into(),
                values: vec![
                    AttrValue::String("alpha".into()),
                    AttrValue::String("omega".into()),
                ],
            },
            Filter::Eq {
                field: "priority".into(),
                value: AttrValue::I64(10),
            },
            Filter::Eq {
                field: "priority".into(),
                value: AttrValue::F64(10.0),
            },
            Filter::Ne {
                field: "priority".into(),
                value: AttrValue::I64(10),
            },
            Filter::Gt {
                field: "priority".into(),
                value: AttrValue::I64(50),
            },
            Filter::Gte {
                field: "priority".into(),
                value: AttrValue::F64(50.5),
            },
            Filter::Lt {
                field: "priority".into(),
                value: AttrValue::I64(0),
            },
            Filter::Lte {
                field: "priority".into(),
                value: AttrValue::I64(-15),
            },
            Filter::Gt {
                field: "score".into(),
                value: AttrValue::F64(7.5),
            },
            Filter::Lte {
                field: "score".into(),
                value: AttrValue::I64(2),
            },
            Filter::Eq {
                field: "verified".into(),
                value: AttrValue::Bool(true),
            },
            Filter::Ne {
                field: "verified".into(),
                value: AttrValue::Bool(true),
            },
            Filter::Contains {
                field: "tags".into(),
                value: "vip".into(),
            },
            Filter::ContainsAny {
                field: "tags".into(),
                values: vec!["oss".into(), "rust".into()],
            },
            Filter::ContainsAll {
                field: "tags".into(),
                values: vec!["rust".into(), "s3".into()],
            },
            Filter::Eq {
                field: "missing_col".into(),
                value: AttrValue::I64(1),
            },
            Filter::Ne {
                field: "missing_col".into(),
                value: AttrValue::I64(1),
            },
            Filter::Not(Box::new(Filter::Eq {
                field: "missing_col".into(),
                value: AttrValue::I64(1),
            })),
            Filter::Eq {
                field: "mixed".into(),
                value: AttrValue::I64(22),
            },
            Filter::Gt {
                field: "mixed".into(),
                value: AttrValue::I64(100),
            },
            Filter::And(vec![
                Filter::Contains {
                    field: "tags".into(),
                    value: "memory".into(),
                },
                Filter::Gte {
                    field: "priority".into(),
                    value: AttrValue::I64(10),
                },
                Filter::Not(Box::new(Filter::Eq {
                    field: "verified".into(),
                    value: AttrValue::Bool(false),
                })),
            ]),
            Filter::Or(vec![
                Filter::Eq {
                    field: "category".into(),
                    value: AttrValue::String("alpha".into()),
                },
                Filter::Lt {
                    field: "score".into(),
                    value: AttrValue::F64(1.0),
                },
            ]),
        ];

        for f in &filters {
            let bs = reader.evaluate_filter_bitset(Some(f), now_ms).unwrap();
            let got: Vec<u32> = bs.iter_ones().collect();
            let expected: Vec<u32> = docs
                .iter()
                .enumerate()
                .filter(|(_, d)| f.matches_doc(d, now_ms))
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got, expected, "Filter parity mismatch for {f:?}");
        }

        // 4. Dictionary-accelerated single-column aggregate parity (String + StringList unwind)
        let alive = reader.alive_bitset(now_ms);
        let cat_agg = reader
            .aggregate_single_column("category", &alive, false)
            .unwrap();
        let mut expected_cat: HashMap<Option<String>, usize> = HashMap::new();
        for d in docs.iter().filter(|d| d.is_alive(now_ms)) {
            let k = match d.attributes.get("category") {
                Some(AttrValue::String(s)) => Some(s.clone()),
                _ => None,
            };
            *expected_cat.entry(k).or_insert(0) += 1;
        }
        let got_cat: HashMap<Option<String>, usize> = cat_agg
            .into_iter()
            .map(|(k, v)| {
                (
                    k.and_then(|av| match av {
                        AttrValue::String(s) => Some(s),
                        _ => None,
                    }),
                    v,
                )
            })
            .collect();
        assert_eq!(got_cat, expected_cat);

        let tag_agg = reader
            .aggregate_single_column("tags", &alive, true)
            .unwrap();
        let mut expected_tags: HashMap<Option<String>, usize> = HashMap::new();
        for d in docs.iter().filter(|d| d.is_alive(now_ms)) {
            match d.attributes.get("tags") {
                Some(AttrValue::StringList(items)) if !items.is_empty() => {
                    for it in items {
                        *expected_tags.entry(Some(it.clone())).or_insert(0) += 1;
                    }
                }
                _ => *expected_tags.entry(None).or_insert(0) += 1,
            }
        }
        let got_tags: HashMap<Option<String>, usize> = tag_agg
            .into_iter()
            .map(|(k, v)| {
                (
                    k.and_then(|av| match av {
                        AttrValue::String(s) => Some(s),
                        _ => None,
                    }),
                    v,
                )
            })
            .collect();
        assert_eq!(got_tags, expected_tags);
    }
}
