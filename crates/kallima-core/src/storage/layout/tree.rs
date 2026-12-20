//! Composable Vortex-style `LayoutNode` tree, `LayoutRegistry`, `ZoneSummary` chunk pruning,
//! and self-describing `KcolV2Footer` with `min_reader_edition` compatibility checks.

use std::collections::{BTreeSet, HashSet};

use serde::{Deserialize, Serialize};

use crate::dtype::{DType, ScalarValue};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::storage::layout::encodings::EncodingRegistry;

pub const KCOL2_MAGIC: &[u8; 4] = b"KCL2";
pub const KCOL2_TRAILER_LEN: usize = 20; // [footer_offset: u64][footer_len: u32][footer_crc: u32][magic: 4]
pub const KCOL2_CURRENT_READER_EDITION: u32 = 1;
pub const KCOL2_DEFAULT_CHUNK_SIZE: usize = 4096;

pub const LAYOUT_STRUCT_V1: &str = "struct-v1";
pub const LAYOUT_CHUNKED_V1: &str = "chunked-v1";
pub const LAYOUT_ZONEMAP_V1: &str = "zonemap-v1";
pub const LAYOUT_DICT_V1: &str = "dict-v1";
pub const LAYOUT_INVERTED_BITMAP_V1: &str = "inverted-bitmap-v1";
pub const LAYOUT_FLAT_V1: &str = "flat-v1";

/// Extensible runtime registry of supported `KCOL v2` layout node kinds.
#[derive(Debug, Clone)]
pub struct LayoutRegistry {
    layouts: HashSet<String>,
}

impl Default for LayoutRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl LayoutRegistry {
    pub fn new() -> Self {
        Self {
            layouts: HashSet::new(),
        }
    }

    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        for id in [
            LAYOUT_STRUCT_V1,
            LAYOUT_CHUNKED_V1,
            LAYOUT_ZONEMAP_V1,
            LAYOUT_DICT_V1,
            LAYOUT_INVERTED_BITMAP_V1,
            LAYOUT_FLAT_V1,
        ] {
            reg.register(id);
        }
        reg
    }

    pub fn register(&mut self, layout_id: impl Into<String>) {
        self.layouts.insert(layout_id.into());
    }

    pub fn contains(&self, layout_id: &str) -> bool {
        self.layouts.contains(layout_id)
    }

    pub fn validate(&self, layout_id: &str) -> Result<()> {
        if self.contains(layout_id) {
            return Ok(());
        }
        let hint = format_did_you_mean(layout_id, self.layouts.iter().map(String::as_str));
        Err(KallimaError::UnsupportedEngine(format!(
            "kcol v2 layout '{layout_id}'{hint}"
        )))
    }
}

/// Byte span of a single self-contained chunk or auxiliary block with mandatory per-block CRC32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSpanV2 {
    pub offset: u64,
    pub len: u32,
    pub raw_len: u32,
    pub crc32: u32,
}

impl ChunkSpanV2 {
    #[inline]
    pub fn byte_range(&self) -> std::ops::Range<u64> {
        self.offset..self.offset.saturating_add(u64::from(self.len))
    }
}

/// Per-chunk min/max/null zone summary embedded inside [`LayoutNode::ZoneMap`] in the footer
/// so remote queries prune irrelevant chunks with ZERO extra Range RTTs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneSummary {
    pub row_start: u32,
    pub row_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<ScalarValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<ScalarValue>,
    pub null_count: u32,
    pub non_null_count: u32,
    #[serde(default)]
    pub has_nan: bool,
}

/// Range comparison operators evaluated against [`ZoneSummary`] for zero-IO chunk pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneCmpOp {
    Eq,
    Gt,
    Gte,
    Lt,
    Lte,
}

impl ZoneSummary {
    /// Returns `false` when it is mathematically impossible for any row in this chunk
    /// to satisfy `col <op> target`. Conservative (`true`) on unsupported/NaN cases so
    /// pruning NEVER causes false negatives.
    pub fn may_match(&self, op: ZoneCmpOp, target: &ScalarValue) -> bool {
        if target.is_null() {
            return false;
        }
        if self.non_null_count == 0 {
            return false;
        }
        if self.has_nan {
            return true;
        }
        let (Some(ref min_v), Some(ref max_v)) = (&self.min, &self.max) else {
            return true;
        };
        let Some(min_cmp) = min_v.partial_cmp_sql(target) else {
            return true;
        };
        let Some(max_cmp) = max_v.partial_cmp_sql(target) else {
            return true;
        };
        match op {
            // min <= target <= max
            ZoneCmpOp::Eq => !min_cmp.is_gt() && !max_cmp.is_lt(),
            // max > target
            ZoneCmpOp::Gt => max_cmp.is_gt(),
            // max >= target
            ZoneCmpOp::Gte => !max_cmp.is_lt(),
            // min < target
            ZoneCmpOp::Lt => min_cmp.is_lt(),
            // min <= target
            ZoneCmpOp::Lte => !min_cmp.is_gt(),
        }
    }

    #[inline]
    pub fn may_have_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline]
    pub fn may_have_non_nulls(&self) -> bool {
        self.non_null_count > 0
    }
}

/// Named field node inside [`LayoutNode::Struct`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructFieldLayout {
    pub name: String,
    pub dtype: DType,
    /// Optional immutable `ColumnId` placeholder (populated in Slice 15; defaults to 0).
    #[serde(default)]
    pub column_id: u32,
    pub layout: LayoutNode,
    /// Compact per-column HLL NDV + Top-16 MCV + min/max statistics (Slice 14, zero extra RTT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<crate::storage::layout::stats::ColumnStats>,
}

/// Metadata for one row chunk inside [`LayoutNode::Chunked`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkMeta {
    pub row_start: u32,
    pub row_count: u32,
    pub layout: LayoutNode,
}

/// Composable Vortex-style self-describing layout tree stored in [`KcolV2Footer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "layout", rename_all = "snake_case")]
pub enum LayoutNode {
    Struct {
        fields: Vec<StructFieldLayout>,
    },
    Chunked {
        chunk_size: u32,
        total_rows: u32,
        chunks: Vec<ChunkMeta>,
    },
    ZoneMap {
        dtype: DType,
        zones: Vec<ZoneSummary>,
        child: Box<LayoutNode>,
    },
    Dict {
        dict_span: ChunkSpanV2,
        cardinality: u32,
        codes: Box<LayoutNode>,
    },
    InvertedBitmap {
        posting_span: ChunkSpanV2,
        cardinality: u32,
        child: Box<LayoutNode>,
    },
    Flat {
        encoding: String,
        span: ChunkSpanV2,
    },
}

impl LayoutNode {
    /// Collects the exact set of layout & encoding IDs present anywhere in this subtree
    /// so [`KcolV2Footer`] records minimal exact `required_layouts` / `required_encodings`.
    pub fn collect_requirements(
        &self,
        layouts: &mut BTreeSet<String>,
        encodings: &mut BTreeSet<String>,
    ) {
        match self {
            LayoutNode::Struct { fields } => {
                layouts.insert(LAYOUT_STRUCT_V1.to_string());
                for f in fields {
                    f.layout.collect_requirements(layouts, encodings);
                }
            }
            LayoutNode::Chunked { chunks, .. } => {
                layouts.insert(LAYOUT_CHUNKED_V1.to_string());
                for c in chunks {
                    c.layout.collect_requirements(layouts, encodings);
                }
            }
            LayoutNode::ZoneMap { child, .. } => {
                layouts.insert(LAYOUT_ZONEMAP_V1.to_string());
                child.collect_requirements(layouts, encodings);
            }
            LayoutNode::Dict { codes, .. } => {
                layouts.insert(LAYOUT_DICT_V1.to_string());
                codes.collect_requirements(layouts, encodings);
            }
            LayoutNode::InvertedBitmap { child, .. } => {
                layouts.insert(LAYOUT_INVERTED_BITMAP_V1.to_string());
                child.collect_requirements(layouts, encodings);
            }
            LayoutNode::Flat { encoding, .. } => {
                layouts.insert(LAYOUT_FLAT_V1.to_string());
                encodings.insert(encoding.clone());
            }
        }
    }

    /// Finds the [`ZoneSummary`] slice if this column layout has a `ZoneMap` wrapper.
    pub fn zones(&self) -> Option<&[ZoneSummary]> {
        match self {
            LayoutNode::ZoneMap { zones, .. } => Some(zones),
            LayoutNode::InvertedBitmap { child, .. } => child.zones(),
            _ => None,
        }
    }

    /// Returns `true` if this subtree contains an `InvertedBitmap` index node.
    pub fn has_inverted_bitmap(&self) -> bool {
        match self {
            LayoutNode::InvertedBitmap { .. } => true,
            LayoutNode::ZoneMap { child, .. } => child.has_inverted_bitmap(),
            LayoutNode::Dict { codes, .. } => codes.has_inverted_bitmap(),
            _ => false,
        }
    }

    /// Finds the underlying [`LayoutNode::Chunked`] chunk list if present.
    pub fn chunks(&self) -> Option<&[ChunkMeta]> {
        match self {
            LayoutNode::Chunked { chunks, .. } => Some(chunks),
            LayoutNode::ZoneMap { child, .. } | LayoutNode::InvertedBitmap { child, .. } => {
                child.chunks()
            }
            LayoutNode::Dict { codes, .. } => codes.chunks(),
            _ => None,
        }
    }
}

/// Self-describing `KCOL v2` file footer with Vortex-style `min_reader_edition`
/// and exact required layout/encoding inventory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KcolV2Footer {
    pub edition: u32,
    pub min_reader_edition: u32,
    #[serde(default)]
    pub required_layouts: Vec<String>,
    #[serde(default)]
    pub required_encodings: Vec<String>,
    pub num_rows: u32,
    pub chunk_size: u32,
    pub root: LayoutNode,
}

impl KcolV2Footer {
    /// Fails fast if this file requires a newer reader edition or unknown layout/encoding plugin.
    pub fn validate_compatibility(
        &self,
        layouts: &LayoutRegistry,
        encodings: &EncodingRegistry,
    ) -> Result<()> {
        if self.min_reader_edition > KCOL2_CURRENT_READER_EDITION {
            return Err(KallimaError::UnsupportedEngine(format!(
                "kcol v2 file requires reader edition {}, but this binary supports up to edition {}",
                self.min_reader_edition, KCOL2_CURRENT_READER_EDITION
            )));
        }
        for l in &self.required_layouts {
            layouts.validate(l)?;
        }
        for e in &self.required_encodings {
            let _ = encodings.get(e)?;
        }
        Ok(())
    }

    pub fn field(&self, name: &str) -> Option<&StructFieldLayout> {
        match &self.root {
            LayoutNode::Struct { fields } => fields.iter().find(|f| f.name == name),
            _ => None,
        }
    }

    /// Looks up a physical field strictly by its immutable `column_id` (`>= 1`).
    pub fn field_by_id(&self, column_id: u32) -> Option<&StructFieldLayout> {
        if column_id == 0 {
            return None;
        }
        match &self.root {
            LayoutNode::Struct { fields } => fields.iter().find(|f| f.column_id == column_id),
            _ => None,
        }
    }

    /// Resolves a logical column name against an optional [`crate::schema::ColumnCatalog`]:
    /// - When `catalog` is non-empty and maps `logical_name` to an active `ColumnId >= 1`:
    ///   binds strictly by `column_id` (falling back to untagged `column_id == 0` legacy name ONLY
    ///   when explicitly adopted via `legacy_name`), preventing dropped/replaced columns from bleeding through!
    /// - When `catalog` is empty/`None`: resolves directly by field name (pre-Slice-15 compatibility).
    pub fn resolve_field(
        &self,
        logical_name: &str,
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) -> Option<&StructFieldLayout> {
        let Some(cat) = catalog.filter(|c| !c.is_empty()) else {
            return self.field(logical_name);
        };
        if let Some(entry) = cat.active_entry(logical_name) {
            if let Some(f) = self.field_by_id(entry.id) {
                return Some(f);
            }
            if let Some(ref legacy) = entry.legacy_name {
                if let Some(f) = self.field(legacy) {
                    if f.column_id == 0 && f.name != crate::schema::OVERFLOW_COLUMN_NAME {
                        return Some(f);
                    }
                }
            }
            return None;
        }
        // Not an active promoted column: only match pre-Slice-15 untagged (`column_id == 0`) fields
        // whose name was NOT retired/dropped/renamed away.
        if !cat.is_legacy_name_retired(logical_name) {
            if let Some(f) = self.field(logical_name) {
                if f.column_id == 0 && f.name != crate::schema::OVERFLOW_COLUMN_NAME {
                    return Some(f);
                }
            }
        }
        None
    }

    pub fn field_names(&self) -> Vec<&str> {
        match &self.root {
            LayoutNode::Struct { fields } => fields.iter().map(|f| f.name.as_str()).collect(),
            _ => Vec::new(),
        }
    }

    /// Returns all per-column [`crate::storage::layout::stats::ColumnStats`] embedded in this footer.
    pub fn column_stats(
        &self,
    ) -> std::collections::BTreeMap<String, crate::storage::layout::stats::ColumnStats> {
        self.column_stats_with_catalog(None)
    }

    /// Returns per-column [`crate::storage::layout::stats::ColumnStats`] remapped through `catalog`
    /// (renaming `ColumnId`s to their active logical names and omitting dropped `ColumnId`s).
    pub fn column_stats_with_catalog(
        &self,
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) -> std::collections::BTreeMap<String, crate::storage::layout::stats::ColumnStats> {
        let mut out = std::collections::BTreeMap::new();
        let cat_opt = catalog.filter(|c| !c.is_empty());
        if let LayoutNode::Struct { fields } = &self.root {
            for f in fields {
                let Some(ref st) = f.stats else {
                    continue;
                };
                if f.name == crate::schema::OVERFLOW_COLUMN_NAME {
                    continue;
                }
                let logical_name = match cat_opt {
                    None => Some(f.name.as_str()),
                    Some(cat) if f.column_id > 0 => cat.active_name_for_id(f.column_id),
                    Some(cat) => cat.active_name_for_legacy(&f.name).or_else(|| {
                        if cat.is_legacy_name_retired(&f.name) {
                            None
                        } else {
                            Some(f.name.as_str())
                        }
                    }),
                };
                if let Some(name) = logical_name {
                    out.insert(name.to_string(), st.clone());
                }
            }
        }
        out
    }
}
