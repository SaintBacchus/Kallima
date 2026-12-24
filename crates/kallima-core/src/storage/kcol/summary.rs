//! Negative proofs for filtered reads, derived from the freshly written KCOL
//! footer. These are optional and never substitute for filtering candidate rows.

use super::{AttrColumnMeta, AttrValue, ColKind, DType, Filter, KcolReader, ScalarValue};
use crate::storage::manifest::{Manifest, SegmentRef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_SUMMARY_BYTES: usize = 2048;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
enum Values {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    Utf8(Vec<String>),
}

impl Values {
    fn complete(col: &AttrColumnMeta, rows: usize) -> Option<Self> {
        let stats = col.stats.as_ref()?;
        // Only physical scalar columns contribute at most one entry per row.
        // KCOL's bounded MCV drops mass on truncation, oversized strings and
        // on transition to Space-Saving. A partial set is never a proof.
        let covered = stats
            .mcv
            .iter()
            .try_fold(stats.null_count, |n, entry| n.checked_add(entry.frequency))?;
        if stats.total_rows != rows as u64 || covered != stats.total_rows || stats.mcv.is_empty() {
            return None;
        }
        let items = stats.mcv.iter().map(|entry| &entry.value);
        match col.kind {
            ColKind::Bool => items
                .map(|v| match v {
                    ScalarValue::Bool(x) => Some(*x),
                    _ => None,
                })
                .collect::<Option<_>>()
                .map(Self::Bool),
            ColKind::I64 => items
                .map(|v| match v {
                    ScalarValue::I64(x) => Some(*x),
                    _ => None,
                })
                .collect::<Option<_>>()
                .map(Self::I64),
            ColKind::String if col.dict_cardinality as usize == items.len() => items
                .map(|v| match v {
                    ScalarValue::Utf8(x) => Some(x.clone()),
                    _ => None,
                })
                .collect::<Option<_>>()
                .map(Self::Utf8),
            _ => None,
        }
    }

    fn excludes(&self, dtype: &DType, target: &AttrValue) -> bool {
        match (self, dtype, target) {
            (Self::Bool(v), DType::Bool, AttrValue::Bool(x)) => !v.contains(x),
            (Self::I64(v), &DType::I64, AttrValue::I64(x)) => !v.contains(x),
            (Self::Utf8(v), DType::Utf8, AttrValue::String(x)) => !v.contains(x),
            _ => false,
        }
    }
}

/// Physical ColumnId -> exact non-null values, bound to the immutable segment.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScalarSummary {
    fields: BTreeMap<u32, Values>,
    checksum: u32,
}

impl KcolReader {
    pub(crate) fn scalar_summary(&self, id: &str) -> Option<ScalarSummary> {
        let mut fields = BTreeMap::new();
        // Reserve space for the JSON wrapper, field names and checksum.
        let mut remaining = MAX_SUMMARY_BYTES - 64;
        for col in &self.footer.columns {
            let Some(key) = col.column_id.filter(|k| *k != 0) else {
                continue;
            };
            let Some(values) = Values::complete(col, self.len()) else {
                continue;
            };
            let cost = serde_json::to_vec(&values).ok()?.len() + 14;
            if cost <= remaining {
                remaining -= cost;
                fields.insert(key, values);
            }
        }
        if fields.is_empty() {
            return None;
        }
        let mut summary = ScalarSummary {
            fields,
            checksum: 0,
        };
        summary.checksum = summary.checksum(id, self.len())?;
        Some(summary)
    }
}

impl ScalarSummary {
    fn checksum(&self, id: &str, rows: usize) -> Option<u32> {
        serde_json::to_vec(&(id, rows, &self.fields))
            .ok()
            .map(|bytes| crc32fast::hash(&bytes))
    }

    // An unknown or malformed optional summary behaves like an old segment.
    pub(crate) fn decode<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Self>, D::Error> {
        Ok(serde_json::from_value(serde_json::Value::deserialize(d)?).ok())
    }

    fn excludes(&self, manifest: &Manifest, filter: &Filter) -> bool {
        let absent = |field: &str, value: &AttrValue| {
            let Some(column) = manifest.column_catalog.active_entry(field) else {
                return false;
            };
            if column.default_value.is_some()
                || manifest
                    .schema
                    .as_ref()
                    .and_then(|s| s.fields.get(field))
                    .is_some_and(|spec| spec.default_value.is_some())
            {
                return false;
            }
            self.fields
                .get(&column.id)
                .is_some_and(|v| v.excludes(&column.dtype, value))
        };
        match filter {
            Filter::Eq { field, value } => absent(field, value),
            Filter::In { field, values } => {
                !values.is_empty() && values.iter().all(|v| absent(field, v))
            }
            Filter::And(children) => children.iter().any(|f| self.excludes(manifest, f)),
            Filter::Or(children) => {
                !children.is_empty() && children.iter().all(|f| self.excludes(manifest, f))
            }
            _ => false,
        }
    }
}

impl Manifest {
    /// Return a private subset only if at least one segment can be skipped.
    /// Every summarized segment was emitted after compaction propagated all
    /// WAL shadows to older segments' independent deletion bitmaps. A newer
    /// nonmatching row cannot resurrect the previous version when skipped.
    pub(crate) fn pruned_segments(&self, filter: &Filter) -> Option<Vec<SegmentRef>> {
        let mut kept = None;
        for (idx, seg) in self.segments.iter().enumerate() {
            if seg.scalar_summary.as_ref().is_some_and(|summary| {
                summary.excludes(self, filter)
                    && summary.checksum(&seg.seg_id, seg.doc_count) == Some(summary.checksum)
            }) {
                kept.get_or_insert_with(|| self.segments[..idx].to_vec());
            } else if let Some(kept) = &mut kept {
                kept.push(seg.clone());
            }
        }
        kept
    }
}
