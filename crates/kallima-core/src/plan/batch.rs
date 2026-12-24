//! Cache-friendly `2,048`-row vectorized [`ColumnBatch`] with [`SelectionVector`] and
//! DuckDB/Umbra-style **16-byte inline short strings** ([`InlineStringView`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::dtype::{DType, ScalarValue};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::plan::expr::{eval_predicate_kleene, lookup_doc_field, Expr};
use crate::plan::logical::SortKey;
use crate::runtime::context::check_current_interrupt;
use crate::types::Document;

/// Default vectorized execution batch size matching L1/L2 cache capacity and cooperative interrupt stride.
pub const DEFAULT_BATCH_SIZE: usize = 2048;

/// Maximum string byte length stored completely inline inside [`InlineStringView`] (zero heap chasing!).
pub const INLINE_STRING_MAX_LEN: usize = 12;

/// DuckDB / Umbra-style **16-byte string view**:
/// - Strings `<= 12` bytes live completely inline inside the 16-byte struct (0 separate heap allocs!).
/// - Strings `> 12` bytes store their 4-byte prefix inline (for fast rejection on equality/ordering)
///   plus an 8-byte `(offset: u64)` into the owning [`InlineStringVec`]'s contiguous byte arena.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct InlineStringView {
    len: u32,
    payload: [u8; 12],
}

impl std::fmt::Debug for InlineStringView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InlineStringView")
            .field("len", &self.len)
            .field("inline", &(self.len as usize <= INLINE_STRING_MAX_LEN))
            .finish()
    }
}

impl InlineStringView {
    #[inline]
    pub fn is_inline(&self) -> bool {
        (self.len as usize) <= INLINE_STRING_MAX_LEN
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn prefix4(&self) -> [u8; 4] {
        [
            self.payload[0],
            self.payload[1],
            self.payload[2],
            self.payload[3],
        ]
    }
}

/// Arena-backed column of UTF-8 strings using 16-byte [`InlineStringView`] descriptors.
#[derive(Debug, Clone, Default)]
pub struct InlineStringVec {
    views: Vec<InlineStringView>,
    arena: Vec<u8>,
}

impl InlineStringVec {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            views: Vec::with_capacity(cap),
            arena: Vec::new(),
        }
    }

    pub fn push(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len();
        let mut payload = [0u8; 12];
        if len <= INLINE_STRING_MAX_LEN {
            payload[..len].copy_from_slice(bytes);
        } else {
            payload[0..4].copy_from_slice(&bytes[0..4]);
            let off = self.arena.len() as u64;
            payload[4..12].copy_from_slice(&off.to_le_bytes());
            self.arena.extend_from_slice(bytes);
        }
        self.views.push(InlineStringView {
            len: len as u32,
            payload,
        });
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.views.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    #[inline]
    pub fn view(&self, idx: usize) -> Option<&InlineStringView> {
        self.views.get(idx)
    }

    #[inline]
    pub fn get_str(&self, idx: usize) -> Option<&str> {
        let v = self.views.get(idx)?;
        let len = v.len as usize;
        if len <= INLINE_STRING_MAX_LEN {
            std::str::from_utf8(&v.payload[..len]).ok()
        } else {
            let off = u64::from_le_bytes([
                v.payload[4],
                v.payload[5],
                v.payload[6],
                v.payload[7],
                v.payload[8],
                v.payload[9],
                v.payload[10],
                v.payload[11],
            ]) as usize;
            let end = off.saturating_add(len);
            if end <= self.arena.len() {
                std::str::from_utf8(&self.arena[off..end]).ok()
            } else {
                None
            }
        }
    }
}

/// Zero-copy row selection mask over a [`ColumnBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionVector {
    All(usize),
    Indices(Vec<u32>),
}

impl SelectionVector {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            SelectionVector::All(n) => *n,
            SelectionVector::Indices(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn row_at(&self, pos: usize) -> Option<u32> {
        match self {
            SelectionVector::All(n) => (pos < *n).then_some(pos as u32),
            SelectionVector::Indices(v) => v.get(pos).copied(),
        }
    }

    pub fn iter_rows(&self) -> Vec<u32> {
        match self {
            SelectionVector::All(n) => (0..*n as u32).collect(),
            SelectionVector::Indices(v) => v.clone(),
        }
    }
}

/// Typed columnar array inside a [`ColumnBatch`].
#[derive(Debug, Clone)]
pub enum ColumnVector {
    Bool {
        values: Vec<bool>,
        valid: Vec<bool>,
    },
    I64 {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
    F64 {
        values: Vec<f64>,
        valid: Vec<bool>,
    },
    Utf8 {
        values: InlineStringVec,
        valid: Vec<bool>,
    },
    Dynamic {
        values: Vec<ScalarValue>,
    },
}

impl ColumnVector {
    pub fn from_scalars(dtype: &DType, scalars: &[ScalarValue]) -> Self {
        let n = scalars.len();
        match dtype {
            DType::Bool => {
                let mut values = Vec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                for s in scalars {
                    if let ScalarValue::Bool(b) = s {
                        values.push(*b);
                        valid.push(true);
                    } else {
                        values.push(false);
                        valid.push(false);
                    }
                }
                ColumnVector::Bool { values, valid }
            }
            DType::Int {
                width: crate::dtype::IntWidth::I64,
            } => {
                let mut values = Vec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                for s in scalars {
                    if let Some(i) = s.as_i64() {
                        values.push(i);
                        valid.push(true);
                    } else {
                        values.push(0);
                        valid.push(false);
                    }
                }
                ColumnVector::I64 { values, valid }
            }
            DType::Float {
                width: crate::dtype::FloatWidth::F64,
            } => {
                let mut values = Vec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                for s in scalars {
                    if let Some(f) = s.as_f64() {
                        values.push(f);
                        valid.push(true);
                    } else {
                        values.push(0.0);
                        valid.push(false);
                    }
                }
                ColumnVector::F64 { values, valid }
            }
            DType::Utf8 => {
                let mut values = InlineStringVec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                for s in scalars {
                    if let ScalarValue::Utf8(text) = s {
                        values.push(text);
                        valid.push(true);
                    } else {
                        values.push("");
                        valid.push(false);
                    }
                }
                ColumnVector::Utf8 { values, valid }
            }
            _ => ColumnVector::Dynamic {
                values: scalars.to_vec(),
            },
        }
    }

    pub fn get_scalar(&self, row: usize) -> ScalarValue {
        match self {
            ColumnVector::Bool { values, valid } => {
                if valid.get(row).copied().unwrap_or(false) {
                    ScalarValue::Bool(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            ColumnVector::I64 { values, valid } => {
                if valid.get(row).copied().unwrap_or(false) {
                    ScalarValue::I64(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            ColumnVector::F64 { values, valid } => {
                if valid.get(row).copied().unwrap_or(false) {
                    ScalarValue::F64(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            ColumnVector::Utf8 { values, valid } => {
                if valid.get(row).copied().unwrap_or(false) {
                    values
                        .get_str(row)
                        .map(|s| ScalarValue::Utf8(s.to_string()))
                        .unwrap_or(ScalarValue::Null)
                } else {
                    ScalarValue::Null
                }
            }
            ColumnVector::Dynamic { values } => {
                values.get(row).cloned().unwrap_or(ScalarValue::Null)
            }
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ColumnVector::Bool { values, .. } => values.len(),
            ColumnVector::I64 { values, .. } => values.len(),
            ColumnVector::F64 { values, .. } => values.len(),
            ColumnVector::Utf8 { values, .. } => values.len(),
            ColumnVector::Dynamic { values } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Vectorized columnar batch (`2,048` rows by default) flowing through [`crate::plan::LogicalPlan`].
#[derive(Debug, Clone)]
pub struct ColumnBatch {
    pub schema: Vec<(String, DType)>,
    pub columns: Vec<ColumnVector>,
    pub physical_rows: usize,
    pub selection: SelectionVector,
}

impl ColumnBatch {
    pub fn empty() -> Self {
        Self {
            schema: Vec::new(),
            columns: Vec::new(),
            physical_rows: 0,
            selection: SelectionVector::All(0),
        }
    }

    pub fn new(schema: Vec<(String, DType)>, columns: Vec<ColumnVector>) -> Result<Self> {
        if schema.len() != columns.len() {
            return Err(KallimaError::InvalidArgument(format!(
                "column batch schema len {} != column vector len {}",
                schema.len(),
                columns.len()
            )));
        }
        let physical_rows = columns.first().map_or(0, ColumnVector::len);
        for ((name, _), col) in schema.iter().zip(columns.iter()) {
            if col.len() != physical_rows {
                return Err(KallimaError::InvalidArgument(format!(
                    "column '{name}' length {} != batch rows {physical_rows}",
                    col.len()
                )));
            }
        }
        Ok(Self {
            schema,
            columns,
            physical_rows,
            selection: SelectionVector::All(physical_rows),
        })
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.selection.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_rows() == 0
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.schema.iter().position(|(n, _)| n == name)
    }

    pub fn column_names(&self) -> Vec<&str> {
        self.schema.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Reads the value at logical row `logical_row` (honoring [`SelectionVector`]) for column `name`.
    pub fn value_at(&self, logical_row: usize, col_name: &str) -> ScalarValue {
        let Some(phys) = self.selection.row_at(logical_row) else {
            return ScalarValue::Null;
        };
        let Some(ci) = self.column_index(col_name) else {
            return ScalarValue::Null;
        };
        self.columns[ci].get_scalar(phys as usize)
    }

    /// Materializes a slice of [`Document`]s into a [`ColumnBatch`].
    pub fn from_documents(docs: &[Document], projection: Option<&[String]>) -> Result<Self> {
        Self::from_rows(docs, projection)
    }

    // The routed reader has a selection of borrowed rows. Avoid cloning all
    // vectors and text merely to aggregate a few projected attributes.
    pub(crate) fn from_rows<D: std::borrow::Borrow<Document>>(
        docs: &[D],
        projection: Option<&[String]>,
    ) -> Result<Self> {
        let mut col_names: Vec<String> = Vec::new();
        if let Some(proj) = projection {
            for c in proj {
                if !col_names.contains(c) {
                    col_names.push(c.clone());
                }
            }
        } else {
            col_names.push("_id".into());
            col_names.push("_text".into());
            col_names.push("_created_at_ms".into());
            col_names.push("_updated_at_ms".into());
            let mut attr_keys = BTreeSet::new();
            for d in docs {
                for k in d.borrow().attributes.keys() {
                    attr_keys.insert(k.clone());
                }
            }
            col_names.extend(attr_keys);
        }

        let mut schema = Vec::with_capacity(col_names.len());
        let mut columns = Vec::with_capacity(col_names.len());
        for name in col_names {
            let scalars: Vec<ScalarValue> = docs
                .iter()
                .map(|d| lookup_doc_field(d.borrow(), &name))
                .collect();
            let dtype = infer_column_dtype(&name, &scalars);
            let vec = ColumnVector::from_scalars(&dtype, &scalars);
            schema.push((name, dtype));
            columns.push(vec);
        }
        Self::new(schema, columns)
    }

    /// Applies a Kleene Three-Valued [`Expr`] filter by narrowing `selection` (zero column copy!).
    pub fn filter_expr(&self, predicate: &Expr) -> Result<Self> {
        predicate.validate()?;
        let mut kept = Vec::new();
        let n = self.num_rows();
        for pos in 0..n {
            check_current_interrupt(pos)?;
            let Some(phys) = self.selection.row_at(pos) else {
                continue;
            };
            let matched = eval_predicate_kleene(predicate, &|col| {
                self.column_index(col)
                    .map(|ci| self.columns[ci].get_scalar(phys as usize))
                    .unwrap_or(ScalarValue::Null)
            })?;
            if matched.is_true() {
                kept.push(phys);
            }
        }
        Ok(Self {
            schema: self.schema.clone(),
            columns: self.columns.clone(),
            physical_rows: self.physical_rows,
            selection: SelectionVector::Indices(kept),
        })
    }

    /// Projects a subset of columns (emitting DuckDB-style `"Did you mean?"` on typo!).
    pub fn project(&self, cols: &[String]) -> Result<Self> {
        let mut new_schema = Vec::with_capacity(cols.len());
        let mut new_cols = Vec::with_capacity(cols.len());
        for c in cols {
            let ci = self.column_index(c).ok_or_else(|| {
                let hint = format_did_you_mean(c, self.column_names());
                KallimaError::InvalidArgument(format!("unknown column '{c}' in projection{hint}"))
            })?;
            new_schema.push(self.schema[ci].clone());
            new_cols.push(self.columns[ci].clone());
        }
        Ok(Self {
            schema: new_schema,
            columns: new_cols,
            physical_rows: self.physical_rows,
            selection: self.selection.clone(),
        })
    }

    /// Sorts the batch via its [`SelectionVector`] using canonical NaN / `NULLS LAST` ordering
    /// with deterministic `_id` tie-breaking.
    pub fn sort_by(&self, keys: &[SortKey]) -> Result<Self> {
        if keys.is_empty() || self.num_rows() <= 1 {
            return Ok(self.clone());
        }
        let mut key_cols: Vec<(usize, bool, bool)> = Vec::with_capacity(keys.len());
        for k in keys {
            let ci = self.column_index(&k.field).ok_or_else(|| {
                let hint = format_did_you_mean(&k.field, self.column_names());
                KallimaError::InvalidArgument(format!(
                    "unknown sort column '{}' in ORDER BY{hint}",
                    k.field
                ))
            })?;
            key_cols.push((ci, k.descending, k.nulls_first));
        }
        let id_col = self.column_index("_id").or_else(|| self.column_index("id"));

        let mut rows = self.selection.iter_rows();
        rows.sort_by(|&a, &b| {
            for &(ci, desc, nulls_first) in &key_cols {
                let va = self.columns[ci].get_scalar(a as usize);
                let vb = self.columns[ci].get_scalar(b as usize);
                let ord = va.cmp_canonical(&vb, desc, nulls_first);
                if !ord.is_eq() {
                    return ord;
                }
            }
            if let Some(id_ci) = id_col {
                let ia = self.columns[id_ci].get_scalar(a as usize);
                let ib = self.columns[id_ci].get_scalar(b as usize);
                let ord = ia.cmp_canonical(&ib, false, false);
                if !ord.is_eq() {
                    return ord;
                }
            }
            a.cmp(&b)
        });

        Ok(Self {
            schema: self.schema.clone(),
            columns: self.columns.clone(),
            physical_rows: self.physical_rows,
            selection: SelectionVector::Indices(rows),
        })
    }

    /// Applies `offset` + `limit` by slicing the [`SelectionVector`] (zero column copy!).
    pub fn slice(&self, offset: usize, limit: usize) -> Self {
        let rows = self.selection.iter_rows();
        let sliced: Vec<u32> = rows.into_iter().skip(offset).take(limit).collect();
        Self {
            schema: self.schema.clone(),
            columns: self.columns.clone(),
            physical_rows: self.physical_rows,
            selection: SelectionVector::Indices(sliced),
        }
    }

    /// Exports visible rows as a `Vec<BTreeMap<String, ScalarValue>>` for inspection or serialization.
    pub fn to_rows(&self) -> Vec<BTreeMap<String, ScalarValue>> {
        let mut out = Vec::with_capacity(self.num_rows());
        for pos in 0..self.num_rows() {
            let Some(phys) = self.selection.row_at(pos) else {
                continue;
            };
            let mut row = BTreeMap::new();
            for ((name, _), col) in self.schema.iter().zip(self.columns.iter()) {
                row.insert(name.clone(), col.get_scalar(phys as usize));
            }
            out.push(row);
        }
        out
    }

    /// Vectorized `GROUP BY` + SQL `COUNT`/`SUM`/`AVG`/`MIN`/`MAX` directly over any [`ColumnBatch`],
    /// enabling full analytical aggregation over `__sys_*` virtual tables and arbitrary subplans!
    pub fn aggregate(
        &self,
        group_by: &[String],
        metrics: &[crate::plan::logical::AggMetric],
    ) -> Result<Self> {
        self.aggregate_with_unwind(group_by, metrics, false)
    }

    pub(crate) fn aggregate_with_unwind(
        &self,
        group_by: &[String],
        metrics: &[crate::plan::logical::AggMetric],
        unwind_list: bool,
    ) -> Result<Self> {
        use std::collections::HashMap;

        let effective_metrics = if metrics.is_empty() {
            vec![crate::plan::logical::AggMetric::count()]
        } else {
            for m in metrics {
                m.validate()?;
            }
            metrics.to_vec()
        };

        let mut group_col_indices = Vec::with_capacity(group_by.len());
        for g in group_by {
            let ci = self.column_index(g).ok_or_else(|| {
                let hint = format_did_you_mean(g, self.column_names());
                KallimaError::InvalidArgument(format!(
                    "unknown group_by column '{g}' in batch aggregate{hint}"
                ))
            })?;
            group_col_indices.push(ci);
        }

        let mut metric_col_indices: Vec<Option<usize>> =
            Vec::with_capacity(effective_metrics.len());
        for m in &effective_metrics {
            if let Some(ref field) = m.field {
                let ci = self.column_index(field).ok_or_else(|| {
                    let hint = format_did_you_mean(field, self.column_names());
                    KallimaError::InvalidArgument(format!(
                        "unknown aggregate metric column '{field}'{hint}"
                    ))
                })?;
                metric_col_indices.push(Some(ci));
            } else {
                metric_col_indices.push(None);
            }
        }

        let mut buckets: HashMap<
            String,
            (
                Vec<ScalarValue>,
                usize,
                Vec<crate::plan::logical::AggAccumulator>,
            ),
        > = HashMap::new();

        for pos in 0..self.num_rows() {
            check_current_interrupt(pos)?;
            let Some(phys) = self.selection.row_at(pos) else {
                continue;
            };
            let phys = phys as usize;
            let key_vals: Vec<ScalarValue> = group_col_indices
                .iter()
                .map(|&ci| self.columns[ci].get_scalar(phys))
                .collect();
            let mut observe_group = |key_vals: Vec<ScalarValue>| {
                let kstr = serde_json::to_string(&key_vals).unwrap_or_default();
                let entry = buckets.entry(kstr).or_insert_with(|| {
                    let accs = effective_metrics
                        .iter()
                        .map(|m| crate::plan::logical::AggAccumulator::new(m.op))
                        .collect();
                    (key_vals, 0, accs)
                });
                entry.1 += 1;
                for ((m, ci_opt), acc) in effective_metrics
                    .iter()
                    .zip(metric_col_indices.iter())
                    .zip(entry.2.iter_mut())
                {
                    match (m.op, ci_opt) {
                        (crate::plan::logical::AggOp::Count, None) => acc.observe_row_count(),
                        (_, Some(ci)) => {
                            let val = self.columns[*ci].get_scalar(phys);
                            acc.observe(&val);
                        }
                        _ => {}
                    }
                }
            };
            if unwind_list && key_vals.len() == 1 {
                if let [ScalarValue::List(items)] = key_vals.as_slice() {
                    if items.is_empty() {
                        observe_group(vec![ScalarValue::Null]);
                    }
                    for item in items {
                        observe_group(vec![item.clone()]);
                    }
                    continue;
                }
            }
            observe_group(key_vals);
        }

        if group_by.is_empty() && buckets.is_empty() {
            let accs = effective_metrics
                .iter()
                .map(|m| crate::plan::logical::AggAccumulator::new(m.op))
                .collect();
            buckets.insert(String::new(), (Vec::new(), 0, accs));
        }

        let mut ranked: Vec<(
            String,
            Vec<ScalarValue>,
            usize,
            Vec<crate::plan::logical::AggAccumulator>,
        )> = buckets
            .into_iter()
            .map(|(k, (kv, cnt, accs))| (k, kv, cnt, accs))
            .collect();
        ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let out_rows = ranked.len();
        let metric_names: Vec<String> = effective_metrics
            .iter()
            .map(crate::plan::logical::AggMetric::output_name)
            .collect();
        let total_cols = group_by.len() + effective_metrics.len();
        let mut col_vals: Vec<Vec<ScalarValue>> = (0..total_cols)
            .map(|_| Vec::with_capacity(out_rows))
            .collect();
        for (_, kv, _, accs) in ranked {
            for (i, v) in kv.into_iter().enumerate() {
                col_vals[i].push(v);
            }
            for (j, acc) in accs.iter().enumerate() {
                col_vals[group_by.len() + j].push(acc.finalize());
            }
        }

        let mut out_schema = Vec::with_capacity(total_cols);
        let mut out_cols = Vec::with_capacity(total_cols);
        for (i, vals) in col_vals.into_iter().enumerate() {
            let (name, fallback_dt) = if i < group_by.len() {
                (
                    group_by[i].clone(),
                    self.schema[group_col_indices[i]].1.clone(),
                )
            } else {
                let mn = metric_names[i - group_by.len()].clone();
                let dt = match effective_metrics[i - group_by.len()].op {
                    crate::plan::logical::AggOp::Count => DType::I64,
                    crate::plan::logical::AggOp::Avg => DType::F64,
                    _ => DType::Null,
                };
                (mn, dt)
            };
            // Individual groups can overflow into F64 or produce different
            // scalar types. Preserve every value, including exact I64 sums.
            let mut types = vals.iter().filter(|v| !v.is_null()).map(ScalarValue::dtype);
            let mut dt = types.next().unwrap_or(fallback_dt);
            if types.any(|next| next != dt) {
                dt = DType::Null; // Dynamic column
            }
            out_cols.push(ColumnVector::from_scalars(&dt, &vals));
            out_schema.push((name, dt));
        }

        ColumnBatch::new(out_schema, out_cols)
    }

    /// Converts visible rows of a virtual/tabular [`ColumnBatch`] into [`Document`]s so callers can
    /// also inspect `__sys_*` tables through `engine.scan("__sys_...", req)`.
    pub fn to_documents(&self, id_prefix: &str) -> Vec<Document> {
        let mut out = Vec::with_capacity(self.num_rows());
        for pos in 0..self.num_rows() {
            let Some(phys) = self.selection.row_at(pos) else {
                continue;
            };
            let mut attributes = BTreeMap::new();
            for ((name, _), col) in self.schema.iter().zip(self.columns.iter()) {
                let sv = col.get_scalar(phys as usize);
                if let Some(av) = sv.to_attr() {
                    attributes.insert(name.clone(), av);
                }
            }
            out.push(Document {
                id: format!("{id_prefix}:{pos:06}"),
                text: None,
                vector: None,
                attributes,
                created_at_ms: 0,
                updated_at_ms: 0,
                expires_at_ms: None,
                ..Document::default()
            });
        }
        out
    }
}

fn infer_column_dtype(name: &str, scalars: &[ScalarValue]) -> DType {
    match name {
        "_id" | "id" | "_text" | "text" | "_superseded_by" | "superseded_by" => {
            return DType::Utf8;
        }
        "_created_at_ms"
        | "created_at_ms"
        | "_updated_at_ms"
        | "updated_at_ms"
        | "_expires_at_ms"
        | "expires_at_ms"
        | "_valid_from_ms"
        | "valid_from_ms"
        | "_valid_until_ms"
        | "valid_until_ms"
        | "_access_count"
        | "access_count"
        | "_last_accessed_at_ms"
        | "last_accessed_at_ms" => return DType::I64,
        "_importance" | "importance" => return DType::F64,
        _ => {}
    }
    let mut cur: Option<DType> = None;
    for s in scalars {
        if s.is_null() {
            continue;
        }
        let dt = s.dtype();
        cur = match cur {
            None => Some(dt),
            Some(ref prev) if prev == &dt => Some(dt),
            Some(ref prev) => match crate::dtype::common_supertype(prev, &dt) {
                Some(wider) => Some(wider),
                // Dynamic is final. A later row must not narrow an already
                // heterogeneous column and silently turn old values into NULL.
                None => return DType::Null,
            },
        };
    }
    cur.unwrap_or(DType::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inline_string_view_is_exact_16_bytes_and_roundtrips() {
        assert_eq!(std::mem::size_of::<InlineStringView>(), 16);
        let mut vec = InlineStringVec::with_capacity(4);
        vec.push("short");
        vec.push("exactly12chr");
        vec.push("this_string_is_longer_than_twelve_bytes");
        vec.push("中文测试短字符串");

        assert!(vec.view(0).unwrap().is_inline());
        assert!(vec.view(1).unwrap().is_inline());
        assert!(!vec.view(2).unwrap().is_inline());
        assert_eq!(vec.get_str(0), Some("short"));
        assert_eq!(vec.get_str(1), Some("exactly12chr"));
        assert_eq!(
            vec.get_str(2),
            Some("this_string_is_longer_than_twelve_bytes")
        );
        assert_eq!(vec.get_str(3), Some("中文测试短字符串"));
    }
}
