//! Vortex-Inspired Extensible Columnar Storage (`KCOL v2`) with Composable `Layout Tree`,
//! Adaptive Sampling Encodings, `min_reader_edition`, Block Verify-on-Read CRC32, and
//! Remote HTTP `Range` Late Materialization via `IoScheduler v2`.

pub mod codec;
pub mod encodings;
pub mod stats;
pub mod tree;

pub use stats::{
    build_column_stats_from_docs, build_column_stats_from_scalars, ColumnStats, ColumnStatsBuilder,
    HyperLogLog10, McvEntry, TableStats, HLL_PRECISION, HLL_REGISTERS, MCV_MAX_ENTRIES,
};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;
use object_store::path::Path as ObjPath;

use crate::dtype::{DType, ScalarValue};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::storage::kcol::{KcolReader, KCOL_BITMAP_MAX_CARDINALITY};
use crate::storage::layout::codec::{
    compute_zone_summary, decode_dict_codes_chunk, decode_string_dict, decode_typed_chunk,
    encode_dict_codes_chunk, encode_inverted_bitmap, encode_string_dict, encode_typed_chunk,
    lookup_inverted_bitmap, try_build_string_dict, verify_chunk_crc,
};
use crate::storage::layout::encodings::{EncodingRegistry, ENCODING_BITPACKED_V1};
use crate::storage::layout::tree::{
    ChunkMeta, ChunkSpanV2, KcolV2Footer, LayoutNode, LayoutRegistry, StructFieldLayout, ZoneCmpOp,
    KCOL2_CURRENT_READER_EDITION, KCOL2_DEFAULT_CHUNK_SIZE, KCOL2_MAGIC, KCOL2_TRAILER_LEN,
};
use crate::storage::{current_io_priority, StorageClient};
use crate::types::{AttrValue, Document};

/// One typed column supplied to [`KcolV2Writer`].
#[derive(Debug, Clone)]
pub struct KcolV2Column {
    pub name: String,
    pub dtype: DType,
    pub column_id: u32,
    pub values: Vec<ScalarValue>,
}

impl KcolV2Column {
    pub fn new(name: impl Into<String>, dtype: DType, values: Vec<ScalarValue>) -> Self {
        Self {
            name: name.into(),
            dtype,
            column_id: 0,
            values,
        }
    }

    /// Tags this column with its immutable `ColumnId` from [`crate::schema::ColumnCatalog`].
    pub fn with_column_id(mut self, column_id: u32) -> Self {
        self.column_id = column_id;
        self
    }
}

/// Options governing `KCOL v2` segment writing.
#[derive(Debug, Clone)]
pub struct KcolV2WriteOptions {
    pub chunk_size: usize,
    pub bitmap_max_cardinality: usize,
}

impl Default for KcolV2WriteOptions {
    fn default() -> Self {
        Self {
            chunk_size: KCOL2_DEFAULT_CHUNK_SIZE,
            bitmap_max_cardinality: KCOL_BITMAP_MAX_CARDINALITY,
        }
    }
}

/// Writes typed columnar data into a self-describing `KCOL v2` file.
pub struct KcolV2Writer {
    options: KcolV2WriteOptions,
    encodings: EncodingRegistry,
}

impl Default for KcolV2Writer {
    fn default() -> Self {
        Self::new(KcolV2WriteOptions::default())
    }
}

impl KcolV2Writer {
    pub fn new(options: KcolV2WriteOptions) -> Self {
        Self {
            options,
            encodings: EncodingRegistry::with_defaults(),
        }
    }

    /// Writes `columns` (all having identical length `num_rows`) atomically to `path`,
    /// returning the emitted [`KcolV2Footer`].
    pub fn write_columns(&self, path: &Path, columns: &[KcolV2Column]) -> Result<KcolV2Footer> {
        let num_rows = columns.first().map_or(0, |c| c.values.len());
        for col in columns {
            col.dtype.validate()?;
            if col.values.len() != num_rows {
                return Err(KallimaError::InvalidArgument(format!(
                    "kcol v2 column '{}' length {} != expected {}",
                    col.name,
                    col.values.len(),
                    num_rows
                )));
            }
        }

        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let chunk_size = self.options.chunk_size.max(1);
        let tmp_name = format!(
            ".{}.tmp.{}.{}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("kcol2"),
            std::process::id(),
            TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let tmp_path = path.with_file_name(tmp_name);
        let write_res: Result<KcolV2Footer> = (|| {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(64 * 1024, file);
            let mut cursor = 0u64;

            // 8-byte file header: magic + edition
            w.write_all(KCOL2_MAGIC)?;
            w.write_all(&KCOL2_CURRENT_READER_EDITION.to_le_bytes())?;
            cursor += 8;

            let mut struct_fields = Vec::with_capacity(columns.len());
            for col in columns {
                let layout = self.write_column(&mut w, &mut cursor, col, num_rows, chunk_size)?;
                let has_bitmap = layout.has_inverted_bitmap();
                let has_zonemap = layout.zones().is_some();
                let stats = build_column_stats_from_scalars(&col.values, has_bitmap, has_zonemap);
                struct_fields.push(StructFieldLayout {
                    name: col.name.clone(),
                    dtype: col.dtype.clone(),
                    column_id: col.column_id,
                    layout,
                    stats: Some(stats),
                });
            }

            let root = LayoutNode::Struct {
                fields: struct_fields,
            };
            let mut req_layouts = BTreeSet::new();
            let mut req_encodings = BTreeSet::new();
            root.collect_requirements(&mut req_layouts, &mut req_encodings);

            let footer = KcolV2Footer {
                edition: KCOL2_CURRENT_READER_EDITION,
                min_reader_edition: KCOL2_CURRENT_READER_EDITION,
                required_layouts: req_layouts.into_iter().collect(),
                required_encodings: req_encodings.into_iter().collect(),
                num_rows: num_rows as u32,
                chunk_size: chunk_size as u32,
                root,
            };

            let footer_json = serde_json::to_vec(&footer).map_err(|e| {
                KallimaError::Serialization(format!("kcol v2 footer serialize: {e}"))
            })?;
            let footer_offset = cursor;
            let footer_len = footer_json.len() as u32;
            let footer_crc = crc32fast::hash(&footer_json);
            w.write_all(&footer_json)?;
            w.write_all(&footer_offset.to_le_bytes())?;
            w.write_all(&footer_len.to_le_bytes())?;
            w.write_all(&footer_crc.to_le_bytes())?;
            w.write_all(KCOL2_MAGIC)?;
            w.flush()?;
            Ok(footer)
        })();

        match write_res {
            Ok(footer) => {
                std::fs::rename(&tmp_path, path)?;
                Ok(footer)
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    fn write_column(
        &self,
        w: &mut BufWriter<File>,
        cursor: &mut u64,
        col: &KcolV2Column,
        num_rows: usize,
        chunk_size: usize,
    ) -> Result<LayoutNode> {
        // Low-cardinality Utf8 columns automatically gain DictLayout + InvertedBitmapLayout + ZoneMap!
        if matches!(col.dtype, DType::Utf8) && num_rows > 0 {
            if let Some((dict, codes, postings)) =
                try_build_string_dict(&col.values, self.options.bitmap_max_cardinality)
            {
                let dict_bytes = encode_string_dict(&dict);
                let dict_span = write_block(w, cursor, &dict_bytes, dict_bytes.len() as u32)?;

                let posting_bytes = encode_inverted_bitmap(num_rows, &postings);
                let posting_span =
                    write_block(w, cursor, &posting_bytes, posting_bytes.len() as u32)?;

                let mut chunks = Vec::new();
                let mut zones = Vec::new();
                let mut start = 0usize;
                while start < num_rows {
                    let end = (start + chunk_size).min(num_rows);
                    let slice = &col.values[start..end];
                    zones.push(compute_zone_summary(start as u32, slice));
                    let code_bytes = encode_dict_codes_chunk(&codes[start..end]);
                    let span = write_block(w, cursor, &code_bytes, code_bytes.len() as u32)?;
                    chunks.push(ChunkMeta {
                        row_start: start as u32,
                        row_count: (end - start) as u32,
                        layout: LayoutNode::Flat {
                            encoding: ENCODING_BITPACKED_V1.to_string(),
                            span,
                        },
                    });
                    start = end;
                }

                let dict_node = LayoutNode::Dict {
                    dict_span,
                    cardinality: dict.len() as u32,
                    codes: Box::new(LayoutNode::Chunked {
                        chunk_size: chunk_size as u32,
                        total_rows: num_rows as u32,
                        chunks,
                    }),
                };
                let zoned = LayoutNode::ZoneMap {
                    dtype: col.dtype.clone(),
                    zones,
                    child: Box::new(dict_node),
                };
                return Ok(LayoutNode::InvertedBitmap {
                    posting_span,
                    cardinality: dict.len() as u32,
                    child: Box::new(zoned),
                });
            }
        }

        // Standard chunked column with adaptive per-chunk encoding + ZoneMapLayout.
        let mut chunks = Vec::new();
        let mut zones = Vec::new();
        let mut start = 0usize;
        while start < num_rows {
            let end = (start + chunk_size).min(num_rows);
            let slice = &col.values[start..end];
            zones.push(compute_zone_summary(start as u32, slice));
            let (enc_id, encoded, raw_len) =
                encode_typed_chunk(&col.dtype, slice, &self.encodings)?;
            let span = write_block(w, cursor, &encoded, raw_len)?;
            chunks.push(ChunkMeta {
                row_start: start as u32,
                row_count: (end - start) as u32,
                layout: LayoutNode::Flat {
                    encoding: enc_id,
                    span,
                },
            });
            start = end;
        }

        let chunked = LayoutNode::Chunked {
            chunk_size: chunk_size as u32,
            total_rows: num_rows as u32,
            chunks,
        };
        Ok(LayoutNode::ZoneMap {
            dtype: col.dtype.clone(),
            zones,
            child: Box::new(chunked),
        })
    }

    /// Convenience converter writing a `Document` slice (system columns + typed attribute columns)
    /// into a `KCOL v2` file for seamless `KCOL v1 -> v2` migration & parity verification.
    pub fn write_documents(&self, path: &Path, docs: &[Document]) -> Result<KcolV2Footer> {
        let mut cols = vec![
            KcolV2Column::new(
                "_id",
                DType::Utf8,
                docs.iter()
                    .map(|d| ScalarValue::Utf8(d.id.clone()))
                    .collect(),
            ),
            KcolV2Column::new(
                "_text",
                DType::Utf8,
                docs.iter()
                    .map(|d| match &d.text {
                        Some(t) => ScalarValue::Utf8(t.clone()),
                        None => ScalarValue::Null,
                    })
                    .collect(),
            ),
            KcolV2Column::new(
                "_created_at_ms",
                DType::timestamp_ms_utc(),
                docs.iter()
                    .map(|d| ScalarValue::Timestamp {
                        value: d.created_at_ms,
                        unit: crate::dtype::TimeUnit::Millisecond,
                        tz: Some("UTC".to_string()),
                    })
                    .collect(),
            ),
            KcolV2Column::new(
                "_updated_at_ms",
                DType::timestamp_ms_utc(),
                docs.iter()
                    .map(|d| ScalarValue::Timestamp {
                        value: d.updated_at_ms,
                        unit: crate::dtype::TimeUnit::Millisecond,
                        tz: Some("UTC".to_string()),
                    })
                    .collect(),
            ),
            KcolV2Column::new(
                "_expires_at_ms",
                DType::I64,
                docs.iter()
                    .map(|d| match d.expires_at_ms {
                        Some(e) => ScalarValue::I64(e),
                        None => ScalarValue::Null,
                    })
                    .collect(),
            ),
        ];

        // Discover attribute columns and infer unified DType per column.
        let mut attr_keys: BTreeSet<String> = BTreeSet::new();
        for d in docs {
            for k in d.attributes.keys() {
                attr_keys.insert(k.clone());
            }
        }
        for key in attr_keys {
            let mut inferred: Option<DType> = None;
            let mut mixed = false;
            for d in docs {
                if let Some(av) = d.attributes.get(&key) {
                    let dt = ScalarValue::from_attr(av).dtype();
                    match &inferred {
                        None => inferred = Some(dt),
                        Some(cur) if cur == &dt => {}
                        Some(cur) => {
                            if let Some(sup) = crate::dtype::common_supertype(cur, &dt) {
                                inferred = Some(sup);
                            } else {
                                mixed = true;
                                break;
                            }
                        }
                    }
                }
            }
            let dtype = if mixed {
                DType::Extension {
                    id: "kallima.mixed_attr".into(),
                    storage: Box::new(DType::Utf8),
                    metadata: None,
                }
            } else {
                inferred.unwrap_or(DType::Null)
            };
            let values: Vec<ScalarValue> = docs
                .iter()
                .map(|d| match d.attributes.get(&key) {
                    Some(av) => ScalarValue::from_attr(av),
                    None => ScalarValue::Null,
                })
                .collect();
            cols.push(KcolV2Column::new(key, dtype, values));
        }

        self.write_columns(path, &cols)
    }
}

fn write_block(
    w: &mut BufWriter<File>,
    cursor: &mut u64,
    bytes: &[u8],
    raw_len: u32,
) -> Result<ChunkSpanV2> {
    let offset = *cursor;
    let crc32 = crc32fast::hash(bytes);
    w.write_all(bytes)?;
    *cursor = cursor.saturating_add(bytes.len() as u64);
    Ok(ChunkSpanV2 {
        offset,
        len: bytes.len() as u32,
        raw_len,
        crc32,
    })
}

/// Parses the 20-byte tail trailer of a `KCOL v2` file -> `(footer_offset, footer_len, footer_crc)`.
pub fn parse_kcol_v2_trailer(trailer: &[u8]) -> Result<(u64, u32, u32)> {
    if trailer.len() != KCOL2_TRAILER_LEN {
        return Err(KallimaError::CorruptArtifact(
            "invalid kcol v2 trailer length".into(),
        ));
    }
    if &trailer[16..20] != KCOL2_MAGIC {
        return Err(KallimaError::CorruptArtifact(
            "invalid kcol v2 trailer magic".into(),
        ));
    }
    let off = u64::from_le_bytes([
        trailer[0], trailer[1], trailer[2], trailer[3], trailer[4], trailer[5], trailer[6],
        trailer[7],
    ]);
    let len = u32::from_le_bytes([trailer[8], trailer[9], trailer[10], trailer[11]]);
    let crc = u32::from_le_bytes([trailer[12], trailer[13], trailer[14], trailer[15]]);
    Ok((off, len, crc))
}

/// Parses & validates a `KCOL v2` footer buffer against `LayoutRegistry` and `EncodingRegistry`.
pub fn parse_and_validate_kcol_v2_footer(
    footer_bytes: &[u8],
    expected_crc: u32,
    layouts: &LayoutRegistry,
    encodings: &EncodingRegistry,
) -> Result<KcolV2Footer> {
    let actual_crc = crc32fast::hash(footer_bytes);
    if actual_crc != expected_crc {
        return Err(KallimaError::CorruptArtifact(format!(
            "kcol v2 footer CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )));
    }
    let footer: KcolV2Footer = serde_json::from_slice(footer_bytes)
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt kcol v2 footer JSON: {e}")))?;
    footer.validate_compatibility(layouts, encodings)?;
    Ok(footer)
}

/// Zero-copy `mmap`-backed local reader over a `KCOL v2` file with Block Verify-on-Read CRC32,
/// `ZoneMapLayout` chunk pruning, and Late Materialization row selection.
pub struct KcolV2Reader {
    mmap: Mmap,
    footer: KcolV2Footer,
    encodings: EncodingRegistry,
}

impl KcolV2Reader {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_registries(
            path,
            &LayoutRegistry::with_defaults(),
            &EncodingRegistry::with_defaults(),
        )
    }

    pub fn open_with_registries(
        path: &Path,
        layouts: &LayoutRegistry,
        encodings: &EncodingRegistry,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 8 + KCOL2_TRAILER_LEN {
            return Err(KallimaError::CorruptArtifact(
                "truncated kcol v2 file".into(),
            ));
        }
        // SAFETY: Written KCOL v2 files are immutable once flushed/renamed.
        let mmap = unsafe { Mmap::map(&file)? };
        if &mmap[0..4] != KCOL2_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid kcol v2 header magic".into(),
            ));
        }
        let trailer = &mmap[len - KCOL2_TRAILER_LEN..len];
        let (footer_off, footer_len, footer_crc) = parse_kcol_v2_trailer(trailer)?;
        let f_start = footer_off as usize;
        let f_end = f_start.saturating_add(footer_len as usize);
        if f_end > len - KCOL2_TRAILER_LEN {
            return Err(KallimaError::CorruptArtifact(
                "kcol v2 footer out of bounds".into(),
            ));
        }
        let footer = parse_and_validate_kcol_v2_footer(
            &mmap[f_start..f_end],
            footer_crc,
            layouts,
            encodings,
        )?;
        Ok(Self {
            mmap,
            footer,
            encodings: encodings.clone(),
        })
    }

    #[inline]
    pub fn footer(&self) -> &KcolV2Footer {
        &self.footer
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.footer.num_rows as usize
    }

    fn slice_span(&self, span: &ChunkSpanV2) -> Result<&[u8]> {
        let s = span.offset as usize;
        let e = s.saturating_add(span.len as usize);
        if e > self.mmap.len() {
            return Err(KallimaError::CorruptArtifact(
                "kcol v2 block span out of bounds".into(),
            ));
        }
        Ok(&self.mmap[s..e])
    }

    fn field_or_err(&self, name: &str) -> Result<&StructFieldLayout> {
        self.footer.field(name).ok_or_else(|| {
            let hint = format_did_you_mean(name, self.footer.field_names());
            KallimaError::InvalidArgument(format!("unknown column '{name}' in kcol v2{hint}"))
        })
    }

    /// Reads an entire column, verifying every chunk's CRC32.
    pub fn read_column(&self, name: &str) -> Result<Vec<ScalarValue>> {
        let field = self.field_or_err(name)?;
        let n = self.num_rows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(n);
        let chunks = field.layout.chunks().ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("column '{name}' missing chunked layout"))
        })?;
        let dict = self.maybe_load_dict(&field.layout)?;
        for c in chunks {
            let vals = self.decode_chunk(&field.dtype, c, dict.as_deref())?;
            out.extend(vals);
        }
        Ok(out)
    }

    /// Reads a logical column by resolving its immutable `ColumnId` through `catalog`
    /// (with pre-Slice-15 legacy name fallback when `column_id == 0`).
    /// Returns `Ok(None)` when the column does not exist or its previous `ColumnId` was dropped/replaced.
    pub fn read_column_with_catalog(
        &self,
        logical_name: &str,
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) -> Result<Option<Vec<ScalarValue>>> {
        let Some(field) = self.footer.resolve_field(logical_name, catalog) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(self.num_rows());
        let chunks = field.layout.chunks().ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("column '{}' missing chunked layout", field.name))
        })?;
        let dict = self.maybe_load_dict(&field.layout)?;
        for c in chunks {
            let vals = self.decode_chunk(&field.dtype, c, dict.as_deref())?;
            out.extend(vals);
        }
        Ok(Some(out))
    }

    /// Late Materialization: decodes ONLY the chunks intersecting `row_ids` (each chunk verified via CRC32).
    pub fn read_column_rows(&self, name: &str, row_ids: &[u32]) -> Result<Vec<ScalarValue>> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let field = self.field_or_err(name)?;
        let chunks = field.layout.chunks().ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("column '{name}' missing chunked layout"))
        })?;
        let chunk_size = self.footer.chunk_size.max(1) as usize;
        let dict = self.maybe_load_dict(&field.layout)?;
        let mut decoded_cache: HashMap<usize, Vec<ScalarValue>> = HashMap::new();
        let mut out = Vec::with_capacity(row_ids.len());
        for &r in row_ids {
            let ci = (r as usize) / chunk_size;
            let local = (r as usize) % chunk_size;
            if let std::collections::hash_map::Entry::Vacant(e) = decoded_cache.entry(ci) {
                let cm = chunks.get(ci).ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "row {r} out of range in column '{name}'"
                    ))
                })?;
                let vals = self.decode_chunk(&field.dtype, cm, dict.as_deref())?;
                e.insert(vals);
            }
            let val = decoded_cache
                .get(&ci)
                .and_then(|v| v.get(local))
                .cloned()
                .unwrap_or(ScalarValue::Null);
            out.push(val);
        }
        Ok(out)
    }

    /// Evaluates a single-column comparison predicate using `InvertedBitmapLayout` (O(1) equality)
    /// or `ZoneMapLayout` chunk pruning, returning `(matching_row_ids, chunks_pruned)`.
    pub fn filter_column(
        &self,
        name: &str,
        op: ZoneCmpOp,
        target: &ScalarValue,
    ) -> Result<(Vec<u32>, usize)> {
        let field = self.field_or_err(name)?;
        let total_rows = self.num_rows();
        if total_rows == 0 || target.is_null() {
            return Ok((Vec::new(), 0));
        }

        // Fast-path: InvertedBitmapLayout for exact UTF-8 equality!
        if op == ZoneCmpOp::Eq {
            if let ScalarValue::Utf8(ref needle) = target {
                if let LayoutNode::InvertedBitmap {
                    posting_span,
                    child,
                    ..
                } = &field.layout
                {
                    if let Some(dict) = self.maybe_load_dict(child)? {
                        let total_chunks = field.layout.chunks().map_or(0, <[ChunkMeta]>::len);
                        if let Some(code) = dict.iter().position(|s| s == needle) {
                            let bytes = self.slice_span(posting_span)?;
                            let bs = lookup_inverted_bitmap(posting_span, bytes, code, total_rows)?;
                            return Ok((bs.iter_ones().collect(), total_chunks));
                        }
                        return Ok((Vec::new(), total_chunks));
                    }
                }
            }
        }

        let chunks = field.layout.chunks().ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("column '{name}' missing chunked layout"))
        })?;
        let zones = field.layout.zones();
        let dict = self.maybe_load_dict(&field.layout)?;
        let mut matched = Vec::new();
        let mut pruned = 0usize;

        for (ci, cm) in chunks.iter().enumerate() {
            if let Some(zs) = zones {
                if let Some(z) = zs.get(ci) {
                    if !z.may_match(op, target) {
                        pruned += 1;
                        continue;
                    }
                }
            }
            let vals = self.decode_chunk(&field.dtype, cm, dict.as_deref())?;
            for (local_i, v) in vals.iter().enumerate() {
                if eval_zone_cmp(v, op, target) {
                    matched.push(cm.row_start + local_i as u32);
                }
            }
        }
        Ok((matched, pruned))
    }

    fn maybe_load_dict(&self, node: &LayoutNode) -> Result<Option<Vec<String>>> {
        match node {
            LayoutNode::Dict { dict_span, .. } => {
                let bytes = self.slice_span(dict_span)?;
                Ok(Some(decode_string_dict(dict_span, bytes)?))
            }
            LayoutNode::ZoneMap { child, .. } | LayoutNode::InvertedBitmap { child, .. } => {
                self.maybe_load_dict(child)
            }
            _ => Ok(None),
        }
    }

    fn decode_chunk(
        &self,
        dtype: &DType,
        cm: &ChunkMeta,
        dict: Option<&[String]>,
    ) -> Result<Vec<ScalarValue>> {
        let LayoutNode::Flat { encoding, span } = &cm.layout else {
            return Err(KallimaError::CorruptArtifact(
                "expected Flat chunk leaf inside Chunked layout".into(),
            ));
        };
        let bytes = self.slice_span(span)?;
        if let Some(d) = dict {
            decode_dict_codes_chunk(span, bytes, cm.row_count as usize, d)
        } else {
            decode_typed_chunk(
                dtype,
                encoding,
                span,
                bytes,
                cm.row_count as usize,
                &self.encodings,
            )
        }
    }

    /// Reconstructs `Document` records from a `KCOL v2` file produced by [`KcolV2Writer::write_documents`].
    pub fn read_documents(&self) -> Result<Vec<Document>> {
        let n = self.num_rows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let ids = self.read_column("_id")?;
        let texts = self.read_column("_text")?;
        let created = self.read_column("_created_at_ms")?;
        let updated = self.read_column("_updated_at_ms")?;
        let expires = self.read_column("_expires_at_ms")?;

        let mut attr_cols: Vec<(String, Vec<ScalarValue>)> = Vec::new();
        for name in self.footer.field_names() {
            if name.starts_with('_') {
                continue;
            }
            attr_cols.push((name.to_string(), self.read_column(name)?));
        }

        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            let id = match &ids[i] {
                ScalarValue::Utf8(s) => s.clone(),
                _ => String::new(),
            };
            let text = match &texts[i] {
                ScalarValue::Utf8(s) => Some(s.clone()),
                _ => None,
            };
            let created_at_ms = created[i].as_i64().unwrap_or(0);
            let updated_at_ms = updated[i].as_i64().unwrap_or(0);
            let expires_at_ms = expires[i].as_i64();
            let mut attributes: BTreeMap<String, AttrValue> = BTreeMap::new();
            for (k, col) in &attr_cols {
                if let Some(av) = col[i].to_attr() {
                    attributes.insert(k.clone(), av);
                }
            }
            docs.push(Document {
                id,
                text,
                vector: None,
                attributes,
                created_at_ms,
                updated_at_ms,
                expires_at_ms,
                ..Document::default()
            });
        }
        Ok(docs)
    }
}

/// Unified version-dispatching reader providing 100% seamless backward compatibility
/// between legacy `KCOL v1` (`b"KCOL"`) and extensible `KCOL v2` (`b"KCL2"`).
pub enum KcolVersionedReader {
    V1(KcolReader),
    V2(KcolV2Reader),
}

impl KcolVersionedReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut header = [0u8; 4];
        {
            use std::io::Read;
            let mut f = File::open(path)?;
            f.read_exact(&mut header)?;
        }
        if &header == KCOL2_MAGIC {
            Ok(Self::V2(KcolV2Reader::open(path)?))
        } else {
            Ok(Self::V1(KcolReader::open(path)?))
        }
    }

    pub fn format_version(&self) -> u32 {
        match self {
            Self::V1(_) => 1,
            Self::V2(_) => 2,
        }
    }

    pub fn num_rows(&self) -> usize {
        match self {
            Self::V1(r) => r.len(),
            Self::V2(r) => r.num_rows(),
        }
    }

    pub fn read_all_documents(&self) -> Result<Vec<Document>> {
        match self {
            Self::V1(r) => {
                let mut out = Vec::with_capacity(r.len());
                for i in 0..r.len() {
                    if let Some(doc) = r.load_doc_projected(i as u32, true, true, None)? {
                        out.push(doc);
                    }
                }
                Ok(out)
            }
            Self::V2(r) => r.read_documents(),
        }
    }
}

/// Filter predicate specification for async remote Late Materialization via [`KcolV2RangeReader`].
#[derive(Debug, Clone)]
pub struct RangeFilterSpec {
    pub column: String,
    pub op: ZoneCmpOp,
    pub target: ScalarValue,
}

/// Result and IO telemetry returned by [`KcolV2RangeReader::query_late_materialized`].
#[derive(Debug, Clone)]
pub struct LateMaterializedResult {
    pub row_ids: Vec<u32>,
    pub columns: BTreeMap<String, Vec<ScalarValue>>,
    pub total_chunks: usize,
    pub chunks_pruned: usize,
    pub filter_chunks_fetched: usize,
    pub payload_chunks_fetched: usize,
    pub bytes_downloaded: u64,
}

/// Async remote HTTP `Range` reader over a `KCOL v2` object stored in `StorageClient`.
///
/// Implements true **Late Materialization** via `IoScheduler v2`:
/// 1. Reads only the footer via 1 tail Range GET.
/// 2. Prunes chunks via `ZoneMapLayout` (0 extra IO).
/// 3. Fetches ONLY surviving filter chunks -> builds `SelectionVector` (`Vec<u32>`).
/// 4. Fetches ONLY the payload chunks intersecting the surviving rows, verifying every chunk's CRC32!
pub struct KcolV2RangeReader<'a> {
    storage: &'a StorageClient,
    path: ObjPath,
    footer: KcolV2Footer,
    encodings: EncodingRegistry,
}

impl<'a> KcolV2RangeReader<'a> {
    /// Opens a remote `KCOL v2` object by fetching ONLY its trailer + footer via bounded HTTP Range.
    pub async fn open(storage: &'a StorageClient, path: ObjPath, file_size: u64) -> Result<Self> {
        if file_size < (8 + KCOL2_TRAILER_LEN) as u64 {
            return Err(KallimaError::CorruptArtifact(
                "remote kcol v2 file too small".into(),
            ));
        }
        // Speculatively fetch last 64 KiB (covers trailer + footer in 1 RTT for typical files).
        let probe_len = file_size.min(64 * 1024);
        let probe_start = file_size - probe_len;
        let probe = storage
            .get_range_with_priority(&path, probe_start..file_size, current_io_priority())
            .await?
            .ok_or_else(|| KallimaError::CorruptArtifact(format!("missing kcol v2 {path}")))?;
        let trailer = &probe[probe.len() - KCOL2_TRAILER_LEN..];
        let (footer_off, footer_len, footer_crc) = parse_kcol_v2_trailer(trailer)?;
        let footer_end = footer_off.saturating_add(u64::from(footer_len));
        if footer_end > file_size - KCOL2_TRAILER_LEN as u64 {
            return Err(KallimaError::CorruptArtifact(
                "remote kcol v2 footer out of bounds".into(),
            ));
        }

        let footer_bytes = if footer_off >= probe_start {
            let rel_s = (footer_off - probe_start) as usize;
            let rel_e = (footer_end - probe_start) as usize;
            probe[rel_s..rel_e].to_vec()
        } else {
            storage
                .get_range_with_priority(&path, footer_off..footer_end, current_io_priority())
                .await?
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!("missing kcol v2 footer in {path}"))
                })?
                .to_vec()
        };

        let layouts = LayoutRegistry::with_defaults();
        let encodings = EncodingRegistry::with_defaults();
        let footer =
            parse_and_validate_kcol_v2_footer(&footer_bytes, footer_crc, &layouts, &encodings)?;
        Ok(Self {
            storage,
            path,
            footer,
            encodings,
        })
    }

    #[inline]
    pub fn footer(&self) -> &KcolV2Footer {
        &self.footer
    }

    /// Executes a ZoneMap-pruned, Late-Materialized remote columnar query via `IoScheduler v2`.
    pub async fn query_late_materialized(
        &self,
        filter: Option<&RangeFilterSpec>,
        projected_cols: &[&str],
        limit: Option<usize>,
    ) -> Result<LateMaterializedResult> {
        let dl_before = self.storage.metrics().bytes_downloaded;
        let num_rows = self.footer.num_rows as usize;
        let chunk_size = self.footer.chunk_size.max(1) as usize;

        for &col in projected_cols {
            if self.footer.field(col).is_none() {
                let hint = format_did_you_mean(col, self.footer.field_names());
                return Err(KallimaError::InvalidArgument(format!(
                    "unknown projected column '{col}' in kcol v2{hint}"
                )));
            }
        }

        let mut total_chunks = 0usize;
        let mut chunks_pruned = 0usize;
        let mut filter_chunks_fetched = 0usize;

        // Stage 1: Evaluate filter via ZoneMap pruning + minimal Range fetches -> SelectionVector.
        let mut row_ids: Vec<u32> = if let Some(f) = filter {
            let field = self.footer.field(&f.column).ok_or_else(|| {
                let hint = format_did_you_mean(&f.column, self.footer.field_names());
                KallimaError::InvalidArgument(format!(
                    "unknown filter column '{}' in kcol v2{hint}",
                    f.column
                ))
            })?;
            let chunks = field.layout.chunks().ok_or_else(|| {
                KallimaError::CorruptArtifact("filter column missing chunked layout".into())
            })?;
            total_chunks = chunks.len();
            let zones = field.layout.zones();
            let mut surviving_ci = Vec::new();
            for ci in 0..chunks.len() {
                if let Some(zs) = zones {
                    if let Some(z) = zs.get(ci) {
                        if !z.may_match(f.op, &f.target) {
                            chunks_pruned += 1;
                            continue;
                        }
                    }
                }
                surviving_ci.push(ci);
            }
            if surviving_ci.is_empty() {
                Vec::new()
            } else {
                let dict = self.fetch_dict_if_any(&field.layout).await?;
                let fetched = self.fetch_chunks(chunks, &surviving_ci).await?;
                filter_chunks_fetched = surviving_ci.len();
                let mut matched = Vec::new();
                for (ci, raw_bytes) in surviving_ci.iter().zip(fetched.iter()) {
                    let cm = &chunks[*ci];
                    let vals =
                        self.decode_chunk_bytes(&field.dtype, cm, raw_bytes, dict.as_deref())?;
                    for (local_i, v) in vals.iter().enumerate() {
                        if eval_zone_cmp(v, f.op, &f.target) {
                            matched.push(cm.row_start + local_i as u32);
                            if let Some(lim) = limit {
                                if matched.len() >= lim {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(lim) = limit {
                        if matched.len() >= lim {
                            break;
                        }
                    }
                }
                matched
            }
        } else {
            let cap = limit.unwrap_or(num_rows).min(num_rows);
            (0..cap as u32).collect()
        };

        if let Some(lim) = limit {
            row_ids.truncate(lim);
        }

        // Stage 2: Materialize ONLY the chunks intersecting surviving `row_ids` for `projected_cols`!
        let needed_chunk_indices: Vec<usize> = {
            let mut set = BTreeSet::new();
            for &r in &row_ids {
                set.insert((r as usize) / chunk_size);
            }
            set.into_iter().collect()
        };

        let mut payload_chunks_fetched = 0usize;
        let mut columns_out: BTreeMap<String, Vec<ScalarValue>> = BTreeMap::new();
        for &col_name in projected_cols {
            if row_ids.is_empty() {
                columns_out.insert(col_name.to_string(), Vec::new());
                continue;
            }
            let field = self.footer.field(col_name).ok_or_else(|| {
                KallimaError::InvalidArgument(format!("unknown column '{col_name}'"))
            })?;
            let chunks = field.layout.chunks().ok_or_else(|| {
                KallimaError::CorruptArtifact("projected column missing chunked layout".into())
            })?;
            let dict = self.fetch_dict_if_any(&field.layout).await?;
            let fetched = self.fetch_chunks(chunks, &needed_chunk_indices).await?;
            payload_chunks_fetched += needed_chunk_indices.len();

            let mut decoded: HashMap<usize, Vec<ScalarValue>> = HashMap::new();
            for (&ci, bytes) in needed_chunk_indices.iter().zip(fetched.iter()) {
                let cm = &chunks[ci];
                let vals = self.decode_chunk_bytes(&field.dtype, cm, bytes, dict.as_deref())?;
                decoded.insert(ci, vals);
            }
            let mut col_vals = Vec::with_capacity(row_ids.len());
            for &r in &row_ids {
                let ci = (r as usize) / chunk_size;
                let local = (r as usize) % chunk_size;
                let v = decoded
                    .get(&ci)
                    .and_then(|vals| vals.get(local))
                    .cloned()
                    .unwrap_or(ScalarValue::Null);
                col_vals.push(v);
            }
            columns_out.insert(col_name.to_string(), col_vals);
        }

        let dl_after = self.storage.metrics().bytes_downloaded;
        Ok(LateMaterializedResult {
            row_ids,
            columns: columns_out,
            total_chunks,
            chunks_pruned,
            filter_chunks_fetched,
            payload_chunks_fetched,
            bytes_downloaded: dl_after.saturating_sub(dl_before),
        })
    }

    async fn fetch_dict_if_any(&self, node: &LayoutNode) -> Result<Option<Vec<String>>> {
        let mut cur = node;
        loop {
            match cur {
                LayoutNode::Dict { dict_span, .. } => {
                    let bytes = self
                        .storage
                        .get_range_with_priority(
                            &self.path,
                            dict_span.byte_range(),
                            current_io_priority(),
                        )
                        .await?
                        .ok_or_else(|| {
                            KallimaError::CorruptArtifact("missing remote dict block".into())
                        })?;
                    return Ok(Some(decode_string_dict(dict_span, &bytes)?));
                }
                LayoutNode::ZoneMap { child, .. } | LayoutNode::InvertedBitmap { child, .. } => {
                    cur = child;
                }
                _ => return Ok(None),
            }
        }
    }

    async fn fetch_chunks(&self, chunks: &[ChunkMeta], indices: &[usize]) -> Result<Vec<Vec<u8>>> {
        let mut ranges: Vec<Range<u64>> = Vec::with_capacity(indices.len());
        for &ci in indices {
            let cm = chunks.get(ci).ok_or_else(|| {
                KallimaError::CorruptArtifact(format!("chunk index {ci} out of bounds"))
            })?;
            let LayoutNode::Flat { span, .. } = &cm.layout else {
                return Err(KallimaError::CorruptArtifact(
                    "expected Flat chunk leaf".into(),
                ));
            };
            ranges.push(span.byte_range());
        }
        let spans = self
            .storage
            .get_ranges_coalesced(&self.path, &ranges, current_io_priority())
            .await?;

        let mut out = Vec::with_capacity(ranges.len());
        for r in &ranges {
            let mut found: Option<Vec<u8>> = None;
            for sp in &spans {
                if r.start >= sp.span.start && r.end <= sp.span.end {
                    if let Some(ref data) = sp.data {
                        let s = (r.start - sp.span.start) as usize;
                        let e = (r.end - sp.span.start) as usize;
                        found = Some(data[s..e].to_vec());
                        break;
                    }
                }
            }
            let bytes = found.ok_or_else(|| {
                KallimaError::CorruptArtifact("missing coalesced chunk slice".into())
            })?;
            out.push(bytes);
        }
        Ok(out)
    }

    fn decode_chunk_bytes(
        &self,
        dtype: &DType,
        cm: &ChunkMeta,
        bytes: &[u8],
        dict: Option<&[String]>,
    ) -> Result<Vec<ScalarValue>> {
        let LayoutNode::Flat { encoding, span } = &cm.layout else {
            return Err(KallimaError::CorruptArtifact(
                "expected Flat chunk leaf".into(),
            ));
        };
        if let Some(d) = dict {
            decode_dict_codes_chunk(span, bytes, cm.row_count as usize, d)
        } else {
            verify_chunk_crc(span, bytes, encoding)?;
            decode_typed_chunk(
                dtype,
                encoding,
                span,
                bytes,
                cm.row_count as usize,
                &self.encodings,
            )
        }
    }
}

fn eval_zone_cmp(val: &ScalarValue, op: ZoneCmpOp, target: &ScalarValue) -> bool {
    match op {
        ZoneCmpOp::Eq => val.kleene_eq(target).is_true(),
        ZoneCmpOp::Gt => val.partial_cmp_sql(target).is_some_and(|o| o.is_gt()),
        ZoneCmpOp::Gte => val.partial_cmp_sql(target).is_some_and(|o| o.is_ge()),
        ZoneCmpOp::Lt => val.partial_cmp_sql(target).is_some_and(|o| o.is_lt()),
        ZoneCmpOp::Lte => val.partial_cmp_sql(target).is_some_and(|o| o.is_le()),
    }
}
