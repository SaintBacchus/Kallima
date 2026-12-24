use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use ulid::Ulid;

use crate::error::{KallimaError, Result};
use crate::storage::kcol::KcolReader;
use crate::types::{DistanceMetric, Document, NamedVectorSpaceMeta};

mod doc_ranges;
pub use doc_ranges::{DocsFrame, DocsRanges};

pub const KSEG_SCHEMA_VERSION: u32 = 2;
pub const KSEG_V2_MAGIC: &[u8; 4] = b"KSG2";
pub const KSEG_V2_TRAILER_LEN: usize = 24;
/// Cap speculative metadata reads even when a manifest comes from another writer.
pub(crate) const MAX_METADATA_PROBE_BYTES: u64 = 1024 * 1024;

/// A stale manifest hint should never turn a small segment probe into an
/// almost full download. Both writers and readers apply the same limit.
pub(crate) fn docs_tail_limit(segment_size: u64) -> u64 {
    MAX_METADATA_PROBE_BYTES.min(segment_size / 4)
}
pub const KSEG_V2_FOOTER_CACHE_FILE: &str = "kseg_v2_footer.json";
pub const SEG_META_FILE: &str = "seg_meta.json";
pub const DOCS_KCOL_FILE: &str = "docs.kcol";
pub const DOCS_JSONL_FILE: &str = "docs.jsonl";
pub const DOCS_VEC_FILE: &str = "docs_vec.bin";
pub const DOCS_VEC_MAGIC: &[u8; 4] = b"KDVC";
pub const FT_ARTIFACT_FILE: &str = "ft.idx";
pub const VEC_ARTIFACT_FILE: &str = "vec.idx";
pub const EDGES_KCOL_FILE: &str = "edges.kcol";

#[inline]
pub fn named_vec_artifact_file(space: &str) -> String {
    format!("vec.{space}.idx")
}

#[inline]
pub fn named_docs_vec_file(space: &str) -> String {
    format!("docs_vec.{space}.bin")
}

#[inline]
pub fn named_vec_artifact_path(seg_dir: &Path, space: &str) -> PathBuf {
    seg_dir.join(named_vec_artifact_file(space))
}

#[inline]
pub fn named_docs_vec_path(seg_dir: &Path, space: &str) -> PathBuf {
    seg_dir.join(named_docs_vec_file(space))
}

#[inline]
pub fn edges_kcol_path(seg_dir: &Path) -> PathBuf {
    seg_dir.join(EDGES_KCOL_FILE)
}

#[inline]
fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Self-describing metadata stored inside every `.kseg` bundle (inspired by Vortex).
/// Records exact `fulltext_engine` and `vector_engine` IDs so `EngineRegistry` can open
/// historical segments seamlessly even after switching or hand-rolling default engines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentMeta {
    pub schema_version: u32,
    pub seg_id: String,
    pub fulltext_engine: String,
    pub vector_engine: String,
    /// Tokenizer ID used when building `ft.idx` (recorded for zero-downtime migration via Compaction).
    #[serde(default = "crate::types::default_tokenizer_id")]
    pub tokenizer_id: String,
    pub doc_count: usize,
    pub vector_count: usize,
    pub vector_dim: Option<usize>,
    /// Per-space metadata for optional heterogeneous named vector spaces (`0 B` when unused).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_vector_spaces: BTreeMap<String, NamedVectorSpaceMeta>,
    /// Number of live graph edges stored in optional `edges.kcol` (`0` when absent).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub edge_count: usize,
    pub distance_metric: DistanceMetric,
    pub wal_seq: u64,
    pub built_at_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryEncoding {
    Raw,
    Zstd,
    TarZstd,
}

/// Byte-addressable entry inside a `.kseg v2` (`KSG2`) indexed container,
/// enabling coalesced HTTP `Range` partial cold queries straight against S3 / OSS / R2 / LocalFS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KsegEntrySpec {
    pub name: String,
    pub offset: u64,
    pub compressed_len: u64,
    pub raw_len: u64,
    pub encoding: EntryEncoding,
    pub crc32: u32,
}

impl KsegEntrySpec {
    #[inline]
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.compressed_len)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KsegV2Footer {
    pub schema_version: u32,
    pub meta: SegmentMeta,
    pub entries: Vec<KsegEntrySpec>,
    /// Independent Zstd frames within `docs.kcol`. Absent on legacy and small segments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docs_ranges: Option<DocsRanges>,
}

impl KsegV2Footer {
    pub fn entry(&self, name: &str) -> Option<&KsegEntrySpec> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn has_entry(&self, name: &str) -> bool {
        self.entry(name).is_some()
    }
}

/// Canonical JSONL projection used only for legacy `.kseg v1` backward-compatibility tests.
#[derive(Serialize)]
struct DocJsonlRecord<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    attributes: &'a std::collections::BTreeMap<String, crate::types::AttrValue>,
    created_at_ms: i64,
    updated_at_ms: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at_ms: Option<i64>,
}

/// Streams lossless `docs_vec.bin` (`KDVC`) to `path` using a bounded `256 KiB` write buffer
/// without holding all `f32` vectors in heap RAM.
///
/// `vec_slots` has length `num_docs`, storing `vec_slot >= 0` for docs with a vector and `-1` otherwise.
/// `stream_vec_bytes` yields raw little-endian `f32` bytes (`dim * 4` bytes) for each doc with a vector
/// in ascending `doc_idx` order (`0..num_vecs`).
pub fn write_docs_vec_bin_streaming<'a, I>(
    num_docs: usize,
    dim: usize,
    vec_slots: &[i32],
    stream_vec_bytes: I,
    path: &Path,
) -> Result<bool>
where
    I: IntoIterator<Item = Result<Cow<'a, [u8]>>>,
{
    if vec_slots.len() != num_docs {
        return Err(KallimaError::InvalidArgument(format!(
            "vec_slots length {} != num_docs {}",
            vec_slots.len(),
            num_docs
        )));
    }
    let vec_count = vec_slots.iter().filter(|&&s| s >= 0).count();
    if vec_count == 0 || dim == 0 {
        return Ok(false);
    }

    let expected_row_bytes = dim
        .checked_mul(4)
        .ok_or_else(|| KallimaError::InvalidArgument("vector row byte size overflow".into()))?;

    let mut vw = BufWriter::with_capacity(256 * 1024, File::create(path)?);
    vw.write_all(DOCS_VEC_MAGIC)?;
    vw.write_all(&1u32.to_le_bytes())?;
    vw.write_all(&(dim as u32).to_le_bytes())?;
    vw.write_all(&(num_docs as u32).to_le_bytes())?;
    vw.write_all(&(vec_count as u32).to_le_bytes())?;
    for &slot in vec_slots {
        vw.write_all(&slot.to_le_bytes())?;
    }

    let mut written_vecs = 0usize;
    for item in stream_vec_bytes {
        let raw = item?;
        if raw.len() != expected_row_bytes {
            return Err(KallimaError::DimensionMismatch {
                expected: dim,
                actual: raw.len() / 4,
            });
        }
        vw.write_all(&raw)?;
        written_vecs += 1;
    }
    if written_vecs != vec_count {
        return Err(KallimaError::CorruptArtifact(format!(
            "streaming docs_vec.bin vector count mismatch: expected {vec_count}, wrote {written_vecs}"
        )));
    }
    vw.flush()?;
    Ok(true)
}

enum DocIdLookup<'a> {
    Slice(&'a [String]),
    Fn(&'a (dyn Fn(usize) -> &'a str + 'a)),
}

/// Sequential zero-heap-matrix iterator reading staged `docs_vec.bin` (`KDVC`) rows with a
/// bounded `256 KiB` `BufReader` buffer for `VectorBackend::build_streaming`.
pub struct StreamingDocsVecReader<'a> {
    reader: BufReader<File>,
    dim: usize,
    total_vecs: usize,
    next_slot: usize,
    raw_buf: Vec<u8>,
    doc_ids: DocIdLookup<'a>,
}

impl<'a> StreamingDocsVecReader<'a> {
    /// Opens a staged `docs_vec.bin` positioned right at vector slot `0`.
    /// `doc_ids` must have length `num_vecs`, mapping `vec_slot -> doc_id`.
    pub fn open(path: &Path, doc_ids: &'a [String]) -> Result<Self> {
        Self::open_inner(path, doc_ids.len(), DocIdLookup::Slice(doc_ids))
    }

    /// Opens a staged `docs_vec.bin` using a zero-allocation `slot -> &str` lookup (such as
    /// `KcolReader::doc_id`) so large compactions avoid holding a `Vec<String>` of all IDs in RAM.
    pub fn open_with_id_lookup(
        path: &Path,
        expected_vecs: usize,
        id_fn: &'a (dyn Fn(usize) -> &'a str + 'a),
    ) -> Result<Self> {
        Self::open_inner(path, expected_vecs, DocIdLookup::Fn(id_fn))
    }

    fn open_inner(path: &Path, expected_vecs: usize, doc_ids: DocIdLookup<'a>) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut hdr = [0u8; DOCS_VEC_HEADER_SIZE];
        file.read_exact(&mut hdr)?;
        if &hdr[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid staged docs_vec.bin magic".into(),
            ));
        }
        let dim = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let num_docs = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        let num_vecs = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        if expected_vecs != num_vecs {
            return Err(KallimaError::CorruptArtifact(format!(
                "staged docs_vec.bin slot doc_ids mismatch: expected {num_vecs}, got {expected_vecs}"
            )));
        }
        let data_offset = (DOCS_VEC_HEADER_SIZE as u64).saturating_add((num_docs as u64) * 4);
        file.seek(SeekFrom::Start(data_offset))?;
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, file),
            dim,
            total_vecs: num_vecs,
            next_slot: 0,
            raw_buf: vec![0u8; dim * 4],
            doc_ids,
        })
    }
}

impl Iterator for StreamingDocsVecReader<'_> {
    type Item = Result<crate::types::VectorRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_slot >= self.total_vecs {
            return None;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        if let Err(e) = self.reader.read_exact(&mut self.raw_buf) {
            return Some(Err(e.into()));
        }
        let mut vector = Vec::with_capacity(self.dim);
        for chunk in self.raw_buf.as_chunks::<4>().0 {
            vector.push(f32::from_le_bytes(*chunk));
        }
        let doc_id = match self.doc_ids {
            DocIdLookup::Slice(s) => s[slot].clone(),
            DocIdLookup::Fn(f) => f(slot).to_string(),
        };
        Some(Ok(crate::types::VectorRecord { doc_id, vector }))
    }
}

fn write_docs_vec_bin(docs: &[Document], meta_dim: Option<usize>, path: &Path) -> Result<bool> {
    let mut vec_slots: Vec<i32> = Vec::with_capacity(docs.len());
    let mut vec_dim: Option<usize> = meta_dim;
    let mut vec_count: u32 = 0;

    for doc in docs {
        if let Some(ref v) = doc.vector {
            if vec_dim.is_none() {
                vec_dim = Some(v.len());
            }
            vec_slots.push(vec_count as i32);
            vec_count += 1;
        } else {
            vec_slots.push(-1);
        }
    }

    let dim = vec_dim.unwrap_or(0);
    if vec_count == 0 || dim == 0 {
        return Ok(false);
    }

    let stream = docs.iter().filter_map(|doc| {
        doc.vector.as_ref().map(|v| {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            Ok(Cow::Owned(bytes))
        })
    });
    write_docs_vec_bin_streaming(docs.len(), dim, &vec_slots, stream, path)
}

/// Thin pass-through `Write` adapter computing CRC32 and exact byte count on the fly so
/// zstd and tar.zstd streams pack directly into `.kseg v2` with constant 64 KiB memory.
struct CrcCountingWriter<W> {
    inner: W,
    hasher: crc32fast::Hasher,
    written: u64,
}

impl<W: Write> CrcCountingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: crc32fast::Hasher::new(),
            written: 0,
        }
    }

    fn finish(self) -> (W, u64, u32) {
        (self.inner, self.written, self.hasher.finalize())
    }
}

impl<W: Write> Write for CrcCountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn append_v2_entry_bytes(
    out: &mut BufWriter<File>,
    cursor: &mut u64,
    name: &str,
    raw_len: u64,
    encoding: EntryEncoding,
    payload: &[u8],
    entries: &mut Vec<KsegEntrySpec>,
) -> Result<()> {
    let offset = *cursor;
    let crc32 = crc32fast::hash(payload);
    out.write_all(payload)?;
    let compressed_len = payload.len() as u64;
    *cursor = cursor.saturating_add(compressed_len);
    entries.push(KsegEntrySpec {
        name: name.to_string(),
        offset,
        compressed_len,
        raw_len,
        encoding,
        crc32,
    });
    Ok(())
}

/// Size in bytes of the fixed `KDVC` (`docs_vec.bin`) file header before `vec_slots: [i32; num_docs]`.
pub const DOCS_VEC_HEADER_SIZE: usize = 20;

/// Threshold above which `docs_vec.bin` is stored `EntryEncoding::Raw` inside `.kseg v2`
/// so individual `f32` vector rows are directly byte-addressable via HTTP `Range` GETs.
pub const DOCS_VEC_RAW_RANGE_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024;

/// Computes the byte range inside a `.kseg v2` object for exact `f32` row `vec_slot`
/// inside a `Raw`-encoded `docs_vec.bin` entry.
#[inline]
pub fn docs_vec_row_byte_range(
    docs_vec_entry_offset: u64,
    num_docs: usize,
    dim: usize,
    vec_slot: usize,
) -> std::ops::Range<u64> {
    let slots_end = (DOCS_VEC_HEADER_SIZE as u64).saturating_add((num_docs as u64) * 4);
    let row_bytes = (dim as u64).saturating_mul(4);
    let start = docs_vec_entry_offset
        .saturating_add(slots_end)
        .saturating_add((vec_slot as u64).saturating_mul(row_bytes));
    start..start.saturating_add(row_bytes)
}

fn append_v2_raw_file_streaming(
    out: &mut BufWriter<File>,
    cursor: &mut u64,
    name: &str,
    path: &Path,
    entries: &mut Vec<KsegEntrySpec>,
) -> Result<()> {
    let offset = *cursor;
    let mut reader = File::open(path)?;
    let mut hasher = crc32fast::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        total = total.saturating_add(n as u64);
    }
    *cursor = cursor.saturating_add(total);
    entries.push(KsegEntrySpec {
        name: name.to_string(),
        offset,
        compressed_len: total,
        raw_len: total,
        encoding: EntryEncoding::Raw,
        crc32: hasher.finalize(),
    });
    Ok(())
}

/// Streams a single file or directory into `.kseg v2` using constant 64 KiB buffers
/// (never reading large files or compressed tar archives fully into heap RAM).
fn append_v2_path(
    out: &mut BufWriter<File>,
    cursor: &mut u64,
    name: &str,
    path: &Path,
    zstd_level: i32,
    entries: &mut Vec<KsegEntrySpec>,
) -> Result<()> {
    if path.is_file() {
        let raw_len = fs::metadata(path)?.len();
        if zstd_level <= 0 || raw_len < 128 {
            return append_v2_raw_file_streaming(out, cursor, name, path, entries);
        }
        // For tiny files (<= 256 KiB), check whether zstd actually saves space before writing.
        if raw_len <= 256 * 1024 {
            let raw = fs::read(path)?;
            let comp = zstd::bulk::compress(&raw, zstd_level)?;
            if comp.len() + 16 < raw.len() {
                return append_v2_entry_bytes(
                    out,
                    cursor,
                    name,
                    raw_len,
                    EntryEncoding::Zstd,
                    &comp,
                    entries,
                );
            }
            return append_v2_entry_bytes(
                out,
                cursor,
                name,
                raw_len,
                EntryEncoding::Raw,
                &raw,
                entries,
            );
        }
        // Large files (> 256 KiB): stream straight through `zstd::Encoder` + `CrcCountingWriter` (64 KiB buf).
        let offset = *cursor;
        let mut reader = BufReader::with_capacity(64 * 1024, File::open(path)?);
        let mut enc = zstd::Encoder::new(CrcCountingWriter::new(out), zstd_level)?;
        std::io::copy(&mut reader, &mut enc)?;
        let crc_w = enc.finish()?;
        let (_, compressed_len, crc32) = crc_w.finish();
        *cursor = cursor.saturating_add(compressed_len);
        entries.push(KsegEntrySpec {
            name: name.to_string(),
            offset,
            compressed_len,
            raw_len,
            encoding: EntryEncoding::Zstd,
            crc32,
        });
        Ok(())
    } else if path.is_dir() {
        // Stream `tar | zstd` straight into `out` via `CrcCountingWriter` (zero full-archive Vec in RAM!).
        let offset = *cursor;
        let raw_len = dir_size_bytes(path);
        let enc = zstd::Encoder::new(CrcCountingWriter::new(out), zstd_level.max(1))?;
        let mut tar_builder = tar::Builder::new(enc);
        tar_builder.append_dir_all(".", path)?;
        let enc = tar_builder.into_inner()?;
        let crc_w = enc.finish()?;
        let (_, compressed_len, crc32) = crc_w.finish();
        *cursor = cursor.saturating_add(compressed_len);
        entries.push(KsegEntrySpec {
            name: name.to_string(),
            offset,
            compressed_len,
            raw_len,
            encoding: EntryEncoding::TarZstd,
            crc32,
        });
        Ok(())
    } else {
        Ok(())
    }
}

/// Streams pre-staged artifact files (`docs.kcol`, `ft.idx`, `vec.idx`, `docs_vec.bin`) into a
/// `.kseg v2` (`KSG2`) container using constant `64 KiB` buffers (zero full-segment RAM load).
pub fn pack_kseg_from_staged_files(
    meta: &SegmentMeta,
    kcol_path: &Path,
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    docs_vec_path: Option<&Path>,
    output_kseg: &Path,
) -> Result<u64> {
    let empty_spaces: BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)> = BTreeMap::new();
    pack_kseg_from_staged_files_extended(
        meta,
        kcol_path,
        None,
        ft_artifact,
        vec_artifact,
        docs_vec_path,
        &empty_spaces,
        output_kseg,
    )
}

/// Extended streaming `.kseg v2` (`KSG2`) packer supporting optional `edges.kcol` (`KEDG v1`) and
/// up to `8` independently HTTP-Range-addressable heterogeneous named vector spaces
/// (`vec.{space}.idx` + `docs_vec.{space}.bin`).
#[allow(clippy::too_many_arguments)]
pub fn pack_kseg_from_staged_files_extended(
    meta: &SegmentMeta,
    kcol_path: &Path,
    edges_kcol: Option<&Path>,
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    docs_vec_path: Option<&Path>,
    named_vec_artifacts: &BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)>,
    output_kseg: &Path,
) -> Result<u64> {
    Ok(pack_staged_segment(
        meta,
        kcol_path,
        edges_kcol,
        ft_artifact,
        vec_artifact,
        docs_vec_path,
        named_vec_artifacts,
        output_kseg,
    )?
    .size_bytes)
}

pub(crate) struct PackedSegment {
    pub size_bytes: u64,
    pub docs_tail_bytes: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_staged_segment(
    meta: &SegmentMeta,
    kcol_path: &Path,
    edges_kcol: Option<&Path>,
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    docs_vec_path: Option<&Path>,
    named_vec_artifacts: &BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)>,
    output_kseg: &Path,
) -> Result<PackedSegment> {
    if let Some(parent) = output_kseg.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut v2_meta = meta.clone();
    v2_meta.schema_version = KSEG_SCHEMA_VERSION;
    let meta_bytes = serde_json::to_vec_pretty(&v2_meta)
        .map_err(|e| KallimaError::Serialization(e.to_string()))?;

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(output_kseg)?);
    let mut cursor = 0u64;
    let mut entries = Vec::with_capacity(6 + named_vec_artifacts.len() * 2);
    let is_rabitq = v2_meta.vector_engine.starts_with("ivf-rabitq");

    append_v2_entry_bytes(
        &mut out,
        &mut cursor,
        SEG_META_FILE,
        meta_bytes.len() as u64,
        EntryEncoding::Raw,
        &meta_bytes,
        &mut entries,
    )?;
    // Only move seekable, text-only segments. This makes both metadata frames
    // adjacent to required probes without changing KCOL or vector placement.
    let mut plan = doc_ranges::plan(kcol_path)?;
    let docs_last = plan.is_some()
        && ft_artifact.is_some()
        && edges_kcol.is_none()
        && vec_artifact.is_none()
        && docs_vec_path.is_none()
        && named_vec_artifacts.is_empty();
    let mut docs_ranges = None;
    if !docs_last {
        docs_ranges =
            doc_ranges::append_docs(&mut out, &mut cursor, kcol_path, &mut entries, plan.take())?;
    }
    if let Some(edges_path) = edges_kcol {
        if edges_path.exists() {
            append_v2_path(
                &mut out,
                &mut cursor,
                EDGES_KCOL_FILE,
                edges_path,
                3,
                &mut entries,
            )?;
        }
    }
    if let Some(ft_path) = ft_artifact {
        let ft_zstd = if v2_meta.fulltext_engine == "tantivy-split-v2" {
            0
        } else {
            3
        };
        append_v2_path(
            &mut out,
            &mut cursor,
            FT_ARTIFACT_FILE,
            ft_path,
            ft_zstd,
            &mut entries,
        )?;
    }
    if let Some(vec_path) = vec_artifact {
        let vec_zstd = if is_rabitq { 0 } else { 3 };
        append_v2_path(
            &mut out,
            &mut cursor,
            VEC_ARTIFACT_FILE,
            vec_path,
            vec_zstd,
            &mut entries,
        )?;
    }
    if let Some(vec_bin_path) = docs_vec_path {
        if vec_bin_path.exists() {
            let vec_bin_len = fs::metadata(vec_bin_path)?.len();
            let docs_vec_zstd = if is_rabitq || vec_bin_len > DOCS_VEC_RAW_RANGE_THRESHOLD_BYTES {
                0
            } else {
                1
            };
            append_v2_path(
                &mut out,
                &mut cursor,
                DOCS_VEC_FILE,
                vec_bin_path,
                docs_vec_zstd,
                &mut entries,
            )?;
        }
    }

    // Pack each named vector space's `(vec.{space}.idx, docs_vec.{space}.bin)` pair contiguously
    // so querying space A coalesces A's index + lossless sidecar while downloading 0 bytes of space B!
    for (space, (idx_opt, bin_opt)) in named_vec_artifacts {
        if let Some(idx_path) = idx_opt {
            if idx_path.exists() {
                let vec_zstd = if is_rabitq { 0 } else { 3 };
                let entry_name = named_vec_artifact_file(space);
                append_v2_path(
                    &mut out,
                    &mut cursor,
                    &entry_name,
                    idx_path,
                    vec_zstd,
                    &mut entries,
                )?;
            }
        }
        if let Some(bin_path) = bin_opt {
            if bin_path.exists() {
                let bin_len = fs::metadata(bin_path)?.len();
                let docs_vec_zstd = if is_rabitq || bin_len > DOCS_VEC_RAW_RANGE_THRESHOLD_BYTES {
                    0
                } else {
                    1
                };
                let entry_name = named_docs_vec_file(space);
                append_v2_path(
                    &mut out,
                    &mut cursor,
                    &entry_name,
                    bin_path,
                    docs_vec_zstd,
                    &mut entries,
                )?;
            }
        }
    }

    if docs_last {
        docs_ranges =
            doc_ranges::append_docs(&mut out, &mut cursor, kcol_path, &mut entries, plan)?;
    }
    let footer = KsegV2Footer {
        schema_version: KSEG_SCHEMA_VERSION,
        meta: v2_meta,
        entries,
        docs_ranges,
    };
    let footer_bytes =
        serde_json::to_vec(&footer).map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let footer_offset = cursor;
    let footer_len = u32::try_from(footer_bytes.len())
        .map_err(|_| KallimaError::Serialization("kseg v2 footer length exceeds u32".into()))?;
    let footer_crc32 = crc32fast::hash(&footer_bytes);

    out.write_all(&footer_bytes)?;
    cursor = cursor.saturating_add(footer_bytes.len() as u64);

    let mut trailer = [0u8; KSEG_V2_TRAILER_LEN];
    trailer[0..4].copy_from_slice(KSEG_V2_MAGIC);
    trailer[4..8].copy_from_slice(&KSEG_SCHEMA_VERSION.to_le_bytes());
    trailer[8..16].copy_from_slice(&footer_offset.to_le_bytes());
    trailer[16..20].copy_from_slice(&footer_len.to_le_bytes());
    trailer[20..24].copy_from_slice(&footer_crc32.to_le_bytes());
    out.write_all(&trailer)?;
    cursor = cursor.saturating_add(KSEG_V2_TRAILER_LEN as u64);

    out.flush()?;
    let docs_tail_bytes = footer
        .docs_ranges
        .as_ref()
        .filter(|_| docs_last)
        .and_then(DocsRanges::suffix_len)
        .and_then(|len| len.checked_add(cursor - footer_offset))
        .filter(|&len| len <= docs_tail_limit(cursor));
    Ok(PackedSegment {
        size_bytes: cursor,
        docs_tail_bytes,
    })
}

/// Packs independently HTTP-Range-addressable KSG2 components. Seekable text-only
/// segments put `ft.idx` before `docs.kcol`. Other segments keep docs first.
pub fn pack_kseg(
    meta: &SegmentMeta,
    docs: &[Document],
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    output_kseg: &Path,
) -> Result<u64> {
    pack_kseg_with_catalog(meta, docs, ft_artifact, vec_artifact, output_kseg, None)
}

/// Packs a `.kseg v2` (`KSG2`) indexed container with physical `ColumnId` binding & `_overflow`
/// (`id = 0`) dynamic key packing driven by `catalog`.
pub fn pack_kseg_with_catalog(
    meta: &SegmentMeta,
    docs: &[Document],
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    output_kseg: &Path,
    catalog: Option<&crate::schema::ColumnCatalog>,
) -> Result<u64> {
    if let Some(parent) = output_kseg.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_dir = output_kseg.with_extension(format!("pack_{}", Ulid::new()));
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<u64> {
        // 1. Build `docs.kcol` (retrieval-native mini-columnar store + Bitmap/ZoneMap + ColumnId/_overflow)
        let kcol_path = tmp_dir.join(DOCS_KCOL_FILE);
        crate::storage::kcol::write_kcol_with_catalog(docs, &kcol_path, catalog)?;

        // 2. Build lossless binary `docs_vec.bin` (KDVC)
        let vec_bin_path = tmp_dir.join(DOCS_VEC_FILE);
        let has_vec_bin = write_docs_vec_bin(docs, meta.vector_dim, &vec_bin_path)?;

        // 3. Stream all staged artifacts into `.kseg v2` (`KSG2`) with constant 64 KiB buffers
        pack_kseg_from_staged_files(
            meta,
            &kcol_path,
            ft_artifact,
            vec_artifact,
            has_vec_bin.then_some(vec_bin_path.as_path()),
            output_kseg,
        )
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

/// Legacy `.kseg v1` monolithic `tar.zst` packer (`docs.jsonl` + `docs_vec.bin`),
/// retained for backward-compatibility tests and migration validation.
pub fn pack_kseg_v1_legacy(
    meta: &SegmentMeta,
    docs: &[Document],
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    output_kseg: &Path,
) -> Result<u64> {
    if let Some(parent) = output_kseg.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_dir = output_kseg.with_extension(format!("pack_v1_{}", Ulid::new()));
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<u64> {
        let mut v1_meta = meta.clone();
        v1_meta.schema_version = 1;
        let meta_path = tmp_dir.join(SEG_META_FILE);
        let meta_bytes = serde_json::to_vec_pretty(&v1_meta)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?;
        fs::write(&meta_path, meta_bytes)?;

        let docs_path = tmp_dir.join(DOCS_JSONL_FILE);
        {
            let mut w = BufWriter::with_capacity(64 * 1024, File::create(&docs_path)?);
            for doc in docs {
                let rec = DocJsonlRecord {
                    id: &doc.id,
                    text: doc.text.as_deref(),
                    attributes: &doc.attributes,
                    created_at_ms: doc.created_at_ms,
                    updated_at_ms: doc.updated_at_ms,
                    expires_at_ms: doc.expires_at_ms,
                };
                serde_json::to_writer(&mut w, &rec)
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                w.write_all(b"\n")?;
            }
            w.flush()?;
        }

        let vec_bin_path = tmp_dir.join(DOCS_VEC_FILE);
        let has_vec_bin = write_docs_vec_bin(docs, v1_meta.vector_dim, &vec_bin_path)?;

        let out_file = File::create(output_kseg)?;
        let enc = zstd::Encoder::new(BufWriter::with_capacity(64 * 1024, out_file), 3)?;
        let mut tar_builder = tar::Builder::new(enc);

        tar_builder.append_path_with_name(&meta_path, SEG_META_FILE)?;
        tar_builder.append_path_with_name(&docs_path, DOCS_JSONL_FILE)?;
        if has_vec_bin {
            tar_builder.append_path_with_name(&vec_bin_path, DOCS_VEC_FILE)?;
        }
        if let Some(ft_path) = ft_artifact {
            if ft_path.is_file() {
                tar_builder.append_path_with_name(ft_path, FT_ARTIFACT_FILE)?;
            } else if ft_path.is_dir() {
                tar_builder.append_dir_all(FT_ARTIFACT_FILE, ft_path)?;
            }
        }
        if let Some(vec_path) = vec_artifact {
            if vec_path.is_file() {
                tar_builder.append_path_with_name(vec_path, VEC_ARTIFACT_FILE)?;
            } else if vec_path.is_dir() {
                tar_builder.append_dir_all(VEC_ARTIFACT_FILE, vec_path)?;
            }
        }

        let enc = tar_builder.into_inner()?;
        let mut inner = enc.finish()?;
        inner.flush()?;
        drop(inner);

        Ok(fs::metadata(output_kseg)?.len())
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

/// Parses the fixed 24-byte `.kseg v2` (`KSG2`) trailer from the end of `tail`.
/// Returns `Some((footer_offset, footer_len, footer_crc32))` if `tail` ends with a valid v2 trailer.
pub fn parse_kseg_v2_trailer(tail: &[u8]) -> Option<(u64, u32, u32)> {
    if tail.len() < KSEG_V2_TRAILER_LEN {
        return None;
    }
    let tr = &tail[tail.len() - KSEG_V2_TRAILER_LEN..];
    if &tr[0..4] != KSEG_V2_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([tr[4], tr[5], tr[6], tr[7]]);
    if version != KSEG_SCHEMA_VERSION {
        return None;
    }
    let footer_offset =
        u64::from_le_bytes([tr[8], tr[9], tr[10], tr[11], tr[12], tr[13], tr[14], tr[15]]);
    let footer_len = u32::from_le_bytes([tr[16], tr[17], tr[18], tr[19]]);
    let footer_crc32 = u32::from_le_bytes([tr[20], tr[21], tr[22], tr[23]]);
    Some((footer_offset, footer_len, footer_crc32))
}

/// Verifies CRC32 and deserializes a `.kseg v2` footer JSON payload.
pub fn parse_kseg_v2_footer(footer_bytes: &[u8], expected_crc32: u32) -> Result<KsegV2Footer> {
    parse_kseg_v2_footer_parts(footer_bytes, &[], expected_crc32)
}

/// Read a footer split across a supplementary Range and the initial tail.
/// Check the original byte sequence, including whitespace, before parsing.
/// Chaining slices avoids another allocation proportional to the footer length.
pub(crate) fn parse_kseg_v2_footer_parts(
    prefix: &[u8],
    suffix: &[u8],
    expected_crc32: u32,
) -> Result<KsegV2Footer> {
    let mut crc = crc32fast::Hasher::new();
    crc.update(prefix);
    crc.update(suffix);
    let actual_crc = crc.finalize();
    if actual_crc != expected_crc32 {
        return Err(KallimaError::CorruptArtifact(format!(
            "kseg v2 footer CRC32 mismatch: expected {expected_crc32:#x}, got {actual_crc:#x}"
        )));
    }
    if suffix.is_empty() {
        serde_json::from_slice(prefix)
    } else {
        serde_json::from_reader(prefix.chain(suffix))
    }
    .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt kseg v2 footer JSON: {e}")))
}

pub fn read_cached_kseg_v2_footer(seg_dir: &Path) -> Result<Option<KsegV2Footer>> {
    let path = seg_dir.join(KSEG_V2_FOOTER_CACHE_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&path)?;
    let footer: KsegV2Footer = serde_json::from_slice(&bytes)
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt cached v2 footer: {e}")))?;
    Ok(Some(footer))
}

pub fn write_cached_kseg_v2_footer_atomic(seg_dir: &Path, footer: &KsegV2Footer) -> Result<()> {
    fs::create_dir_all(seg_dir)?;
    let bytes =
        serde_json::to_vec(footer).map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let target = seg_dir.join(KSEG_V2_FOOTER_CACHE_FILE);
    if target.exists() {
        return Ok(());
    }
    let tmp = seg_dir.join(format!(".tmp_footer_{}", Ulid::new()));
    fs::write(&tmp, &bytes)?;
    if let Err(err) = fs::rename(&tmp, &target) {
        let _ = fs::remove_file(&tmp);
        if !target.is_file() {
            return Err(err.into());
        }
    }

    // Also persist `seg_meta.json` atomically so Warm cache checks & tools see standard metadata.
    let meta_target = seg_dir.join(SEG_META_FILE);
    if !meta_target.exists() {
        let meta_bytes = serde_json::to_vec_pretty(&footer.meta)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?;
        let tmp_m = seg_dir.join(format!(".tmp_meta_{}", Ulid::new()));
        fs::write(&tmp_m, &meta_bytes)?;
        let _ = fs::rename(&tmp_m, &meta_target);
        let _ = fs::remove_file(&tmp_m);
    }
    Ok(())
}

/// Validates CRC32 and atomically extracts a single `.kseg v2` entry into `target_dir/{entry.name}`.
pub fn extract_kseg_v2_entry_atomic(
    entry: &KsegEntrySpec,
    compressed_bytes: &[u8],
    target_dir: &Path,
) -> Result<()> {
    if compressed_bytes.len() as u64 != entry.compressed_len {
        return Err(KallimaError::CorruptArtifact(format!(
            "kseg v2 entry '{}' length mismatch: expected {}, got {}",
            entry.name,
            entry.compressed_len,
            compressed_bytes.len()
        )));
    }
    let actual_crc = crc32fast::hash(compressed_bytes);
    if actual_crc != entry.crc32 {
        return Err(KallimaError::CorruptArtifact(format!(
            "kseg v2 entry '{}' CRC32 mismatch: expected {:#x}, got {actual_crc:#x}",
            entry.name, entry.crc32
        )));
    }
    fs::create_dir_all(target_dir)?;
    let final_path = target_dir.join(&entry.name);
    if final_path.exists() {
        return Ok(());
    }

    let tmp_path = target_dir.join(format!(".tmp_{}_{}", entry.name, Ulid::new()));
    let res = (|| -> Result<()> {
        match entry.encoding {
            EntryEncoding::Raw => {
                fs::write(&tmp_path, compressed_bytes)?;
            }
            EntryEncoding::Zstd => {
                let mut dec = zstd::Decoder::new(Cursor::new(compressed_bytes))?;
                let mut out = BufWriter::with_capacity(64 * 1024, File::create(&tmp_path)?);
                std::io::copy(&mut dec, &mut out)?;
                out.flush()?;
            }
            EntryEncoding::TarZstd => {
                fs::create_dir_all(&tmp_path)?;
                let dec = zstd::Decoder::new(Cursor::new(compressed_bytes))?;
                let mut archive = tar::Archive::new(dec);
                archive.unpack(&tmp_path)?;
            }
        }
        match fs::rename(&tmp_path, &final_path) {
            Ok(()) => Ok(()),
            Err(e) => {
                if final_path.exists() {
                    Ok(())
                } else {
                    Err(KallimaError::Io(e))
                }
            }
        }
    })();

    if res.is_err() || tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_dir_all(&tmp_path);
    }
    res
}

/// Unpacks a full `.kseg` (auto-detecting `.kseg v2` `KSG2` vs legacy `.kseg v1` `tar.zst`)
/// atomically into `target_dir`.
pub fn unpack_kseg_atomic(kseg_bytes: &[u8], target_dir: &Path) -> Result<SegmentMeta> {
    if let Some(parent) = target_dir.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_name = format!(
        ".tmp_{}_{}",
        target_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("seg"),
        Ulid::new()
    );
    let tmp_dir = target_dir.with_file_name(tmp_name);
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<SegmentMeta> {
        let meta = if let Some((footer_offset, footer_len, footer_crc)) =
            parse_kseg_v2_trailer(kseg_bytes)
        {
            let f_start = footer_offset as usize;
            let f_end = f_start.saturating_add(footer_len as usize);
            if f_end + KSEG_V2_TRAILER_LEN > kseg_bytes.len() {
                return Err(KallimaError::CorruptArtifact(
                    "kseg v2 footer out of bounds".into(),
                ));
            }
            let footer = parse_kseg_v2_footer(&kseg_bytes[f_start..f_end], footer_crc)?;
            for entry in &footer.entries {
                let s = entry.offset as usize;
                let e = entry.end() as usize;
                if e > f_start {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "kseg v2 entry '{}' out of bounds",
                        entry.name
                    )));
                }
                extract_kseg_v2_entry_atomic(entry, &kseg_bytes[s..e], &tmp_dir)?;
            }
            write_cached_kseg_v2_footer_atomic(&tmp_dir, &footer)?;
            footer.meta
        } else {
            // Legacy `.kseg v1` (`tar.zst`) unpack path
            let dec = zstd::Decoder::new(Cursor::new(kseg_bytes))?;
            let mut archive = tar::Archive::new(dec);
            archive.unpack(&tmp_dir)?;

            let meta_path = tmp_dir.join(SEG_META_FILE);
            let meta_bytes = fs::read(&meta_path).map_err(|e| {
                KallimaError::CorruptArtifact(format!("missing {SEG_META_FILE} in .kseg: {e}"))
            })?;
            serde_json::from_slice(&meta_bytes).map_err(|e| {
                KallimaError::CorruptArtifact(format!("corrupt {SEG_META_FILE} in .kseg: {e}"))
            })?
        };

        if target_dir.exists() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Ok(meta);
        }

        match fs::rename(&tmp_dir, target_dir) {
            Ok(()) => Ok(meta),
            Err(e) => {
                if target_dir.join(SEG_META_FILE).exists() {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    Ok(meta)
                } else {
                    Err(KallimaError::Io(e))
                }
            }
        }
    })();

    if res.is_err() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    res
}

struct CrcCountingReader<R> {
    inner: R,
    hasher: crc32fast::Hasher,
    read_bytes: u64,
}

impl<R: Read> CrcCountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: crc32fast::Hasher::new(),
            read_bytes: 0,
        }
    }

    fn drain_remaining(&mut self) -> std::io::Result<()> {
        let mut sink = [0u8; 8192];
        loop {
            let n = self.read(&mut sink)?;
            if n == 0 {
                break;
            }
        }
        Ok(())
    }

    fn finish(self) -> (u64, u32) {
        (self.read_bytes, self.hasher.finalize())
    }
}

impl<R: Read> Read for CrcCountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.read_bytes = self.read_bytes.saturating_add(n as u64);
        }
        Ok(n)
    }
}

fn extract_kseg_v2_entry_from_file_atomic(
    file: &mut File,
    entry: &KsegEntrySpec,
    target_dir: &Path,
) -> Result<()> {
    fs::create_dir_all(target_dir)?;
    let final_path = target_dir.join(&entry.name);
    if final_path.exists() {
        return Ok(());
    }

    file.seek(SeekFrom::Start(entry.offset))?;
    let tmp_path = target_dir.join(format!(".tmp_{}_{}", entry.name, Ulid::new()));
    let res = (|| -> Result<()> {
        let mut crc_reader = CrcCountingReader::new(file.take(entry.compressed_len));
        match entry.encoding {
            EntryEncoding::Raw => {
                let mut out = BufWriter::with_capacity(64 * 1024, File::create(&tmp_path)?);
                let mut buf = [0u8; 64 * 1024];
                loop {
                    let n = crc_reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])?;
                }
                out.flush()?;
            }
            EntryEncoding::Zstd => {
                {
                    let mut dec = zstd::Decoder::new(&mut crc_reader)?;
                    let mut out = BufWriter::with_capacity(64 * 1024, File::create(&tmp_path)?);
                    std::io::copy(&mut dec, &mut out)?;
                    out.flush()?;
                }
                crc_reader.drain_remaining()?;
            }
            EntryEncoding::TarZstd => {
                fs::create_dir_all(&tmp_path)?;
                {
                    let dec = zstd::Decoder::new(&mut crc_reader)?;
                    let mut archive = tar::Archive::new(dec);
                    archive.unpack(&tmp_path)?;
                }
                crc_reader.drain_remaining()?;
            }
        }
        let (bytes_read, actual_crc) = crc_reader.finish();
        if bytes_read != entry.compressed_len {
            return Err(KallimaError::CorruptArtifact(format!(
                "kseg v2 entry '{}' length mismatch: expected {}, got {bytes_read}",
                entry.name, entry.compressed_len
            )));
        }
        if actual_crc != entry.crc32 {
            return Err(KallimaError::CorruptArtifact(format!(
                "kseg v2 entry '{}' CRC32 mismatch: expected {:#x}, got {actual_crc:#x}",
                entry.name, entry.crc32
            )));
        }
        match fs::rename(&tmp_path, &final_path) {
            Ok(()) => Ok(()),
            Err(e) => {
                if final_path.exists() {
                    Ok(())
                } else {
                    Err(KallimaError::Io(e))
                }
            }
        }
    })();

    if res.is_err() || tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_dir_all(&tmp_path);
    }
    res
}

/// Streams a staged `.kseg` file directly from disk into `target_dir` using constant `64 KiB`
/// buffers + CRC32 verification (zero full-`.kseg` RAM allocation).
pub fn unpack_kseg_file_atomic(kseg_path: &Path, target_dir: &Path) -> Result<SegmentMeta> {
    if let Some(parent) = target_dir.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_name = format!(
        ".tmp_{}_{}",
        target_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("seg"),
        Ulid::new()
    );
    let tmp_dir = target_dir.with_file_name(tmp_name);
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<SegmentMeta> {
        let mut file = File::open(kseg_path)?;
        let file_len = file.metadata()?.len();

        let v2_trailer = if file_len >= KSEG_V2_TRAILER_LEN as u64 {
            file.seek(SeekFrom::End(-(KSEG_V2_TRAILER_LEN as i64)))?;
            let mut tail = [0u8; KSEG_V2_TRAILER_LEN];
            file.read_exact(&mut tail)?;
            parse_kseg_v2_trailer(&tail)
        } else {
            None
        };

        let meta = if let Some((footer_offset, footer_len, footer_crc)) = v2_trailer {
            let f_end = footer_offset.saturating_add(footer_len as u64);
            if f_end.saturating_add(KSEG_V2_TRAILER_LEN as u64) > file_len {
                return Err(KallimaError::CorruptArtifact(
                    "kseg v2 footer out of bounds".into(),
                ));
            }
            file.seek(SeekFrom::Start(footer_offset))?;
            let mut footer_bytes = vec![0u8; footer_len as usize];
            file.read_exact(&mut footer_bytes)?;
            let footer = parse_kseg_v2_footer(&footer_bytes, footer_crc)?;
            for entry in &footer.entries {
                if entry.end() > footer_offset {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "kseg v2 entry '{}' out of bounds",
                        entry.name
                    )));
                }
                extract_kseg_v2_entry_from_file_atomic(&mut file, entry, &tmp_dir)?;
            }
            write_cached_kseg_v2_footer_atomic(&tmp_dir, &footer)?;
            footer.meta
        } else {
            file.seek(SeekFrom::Start(0))?;
            let dec = zstd::Decoder::new(BufReader::with_capacity(64 * 1024, file))?;
            let mut archive = tar::Archive::new(dec);
            archive.unpack(&tmp_dir)?;

            let meta_path = tmp_dir.join(SEG_META_FILE);
            let meta_bytes = fs::read(&meta_path).map_err(|e| {
                KallimaError::CorruptArtifact(format!("missing {SEG_META_FILE} in .kseg: {e}"))
            })?;
            serde_json::from_slice(&meta_bytes).map_err(|e| {
                KallimaError::CorruptArtifact(format!("corrupt {SEG_META_FILE} in .kseg: {e}"))
            })?
        };

        if target_dir.exists() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Ok(meta);
        }

        match fs::rename(&tmp_dir, target_dir) {
            Ok(()) => Ok(meta),
            Err(e) => {
                if target_dir.join(SEG_META_FILE).exists() {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    Ok(meta)
                } else {
                    Err(KallimaError::Io(e))
                }
            }
        }
    })();

    if res.is_err() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    res
}

pub fn read_segment_meta(seg_dir: &Path) -> Result<SegmentMeta> {
    let bytes = fs::read(seg_dir.join(SEG_META_FILE))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt seg_meta.json: {e}")))
}

/// Reads all canonical `Document` records from `seg_dir`, preferring `.kseg v2` `docs.kcol`
/// and transparently falling back to legacy `.kseg v1` `docs.jsonl`, then re-attaching lossless
/// `f32` vectors from `docs_vec.bin`.
pub fn read_docs_jsonl(seg_dir: &Path) -> Result<Vec<Document>> {
    let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
    let mut docs = if kcol_path.exists() {
        let reader = KcolReader::open(&kcol_path)?;
        reader.read_all_docs()?
    } else {
        let path = seg_dir.join(DOCS_JSONL_FILE);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let reader = BufReader::new(File::open(path)?);
        let mut docs = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let doc: Document = serde_json::from_str(&line).map_err(|e| {
                KallimaError::CorruptArtifact(format!("corrupt docs.jsonl line: {e}"))
            })?;
            docs.push(doc);
        }
        docs
    };

    let vec_path = seg_dir.join(DOCS_VEC_FILE);
    if vec_path.exists() {
        let raw = fs::read(&vec_path)?;
        if raw.len() < 20 || &raw[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs_vec.bin header".into(),
            ));
        }
        let dim = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let num_docs = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let num_vecs = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let slots_end = 20 + num_docs * 4;
        let expected_len = slots_end + num_vecs * dim * 4;
        if raw.len() < expected_len {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin payload".into(),
            ));
        }
        for (doc_idx, doc) in docs.iter_mut().enumerate().take(num_docs) {
            if doc.vector.is_some() {
                continue;
            }
            let so = 20 + doc_idx * 4;
            let slot = i32::from_le_bytes([raw[so], raw[so + 1], raw[so + 2], raw[so + 3]]);
            if slot >= 0 {
                let s = slot as usize;
                let base = slots_end + s * dim * 4;
                let mut v = Vec::with_capacity(dim);
                for d in 0..dim {
                    let fo = base + d * 4;
                    v.push(f32::from_le_bytes([
                        raw[fo],
                        raw[fo + 1],
                        raw[fo + 2],
                        raw[fo + 3],
                    ]));
                }
                doc.vector = Some(v);
            }
        }
    }

    Ok(docs)
}

pub fn ft_artifact_path(seg_dir: &Path) -> PathBuf {
    seg_dir.join(FT_ARTIFACT_FILE)
}

pub fn vec_artifact_path(seg_dir: &Path) -> PathBuf {
    seg_dir.join(VEC_ARTIFACT_FILE)
}

pub fn dir_size_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}
