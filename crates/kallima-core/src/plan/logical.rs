//! Thin Frontend-Agnostic Query IR (`LogicalPlan`, `ReadSnapshot`, `SortKey`, `AggMetric`).
//!
//! Existing `QueryRequest`, `ScanRequest`, and `AggregateRequest` compile directly into
//! [`LogicalPlan`]. Future SQL parsers, custom search DSLs, or DataFusion `TableProvider`s
//! emit the exact same IR with zero Layer 1–3 refactoring.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::dtype::{ScalarValue, TableId};
use crate::engine::{AggregateRequest, QueryRequest, ScanRequest};
use crate::error::{KallimaError, Result};
use crate::plan::expr::{lookup_doc_field, Expr};
use crate::query::{RrfConfig, TimeDecayConfig};
use crate::types::{DistanceMetric, Document, FullTextOptions};

/// First-class immutable read snapshot binding multi-branch hybrid queries and multi-page
/// cursor scans to a single consistent `(generation, epoch, wal_seq, eval_ts_ms)` view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    pub namespace: String,
    pub epoch: u64,
    pub wal_seq: u64,
    pub eval_ts_ms: i64,
}

/// Sort specification with explicit direction and `NULL` placement (defaults to `ASC NULLS LAST`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SortKey {
    pub field: String,
    #[serde(default)]
    pub descending: bool,
    #[serde(default)]
    pub nulls_first: bool,
}

impl SortKey {
    pub fn asc(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            descending: false,
            nulls_first: false,
        }
    }

    pub fn desc(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            descending: true,
            nulls_first: false,
        }
    }

    pub fn with_nulls_first(mut self, nulls_first: bool) -> Self {
        self.nulls_first = nulls_first;
        self
    }
}

/// Supported analytical aggregation operators (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AggOp {
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

/// One metric specification inside [`AggregateRequest`] or [`LogicalPlan::Aggregate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AggMetric {
    pub op: AggOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
}

impl AggMetric {
    pub fn count() -> Self {
        Self {
            op: AggOp::Count,
            field: None,
            alias: None,
        }
    }

    pub fn count_field(field: impl Into<String>) -> Self {
        Self {
            op: AggOp::Count,
            field: Some(field.into()),
            alias: None,
        }
    }

    pub fn sum(field: impl Into<String>) -> Self {
        Self {
            op: AggOp::Sum,
            field: Some(field.into()),
            alias: None,
        }
    }

    pub fn avg(field: impl Into<String>) -> Self {
        Self {
            op: AggOp::Avg,
            field: Some(field.into()),
            alias: None,
        }
    }

    pub fn min(field: impl Into<String>) -> Self {
        Self {
            op: AggOp::Min,
            field: Some(field.into()),
            alias: None,
        }
    }

    pub fn max(field: impl Into<String>) -> Self {
        Self {
            op: AggOp::Max,
            field: Some(field.into()),
            alias: None,
        }
    }

    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.alias = Some(alias.into());
        self
    }

    /// Deterministic output column key (`alias`, or `<op>_<field>`, or `"count"`).
    pub fn output_name(&self) -> String {
        if let Some(ref a) = self.alias {
            return a.clone();
        }
        let op_str = match self.op {
            AggOp::Count => "count",
            AggOp::Sum => "sum",
            AggOp::Avg => "avg",
            AggOp::Min => "min",
            AggOp::Max => "max",
        };
        match &self.field {
            Some(f) => format!("{op_str}_{f}"),
            None => op_str.to_string(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.op != AggOp::Count && self.field.as_deref().is_none_or(|f| f.trim().is_empty()) {
            return Err(KallimaError::InvalidArgument(format!(
                "aggregate metric {:?} requires a non-empty 'field'",
                self.op
            )));
        }
        Ok(())
    }
}

/// Running SQL-grade accumulator for `Count`, `Sum`, `Avg`, `Min`, `Max` ignoring `NULL`s.
#[derive(Debug, Clone)]
pub struct AggAccumulator {
    op: AggOp,
    count: u64,
    sum_i64: Option<i64>,
    sum_f64: f64,
    use_f64: bool,
    best: Option<ScalarValue>,
}

impl AggAccumulator {
    pub fn new(op: AggOp) -> Self {
        Self {
            op,
            count: 0,
            sum_i64: Some(0),
            sum_f64: 0.0,
            use_f64: false,
            best: None,
        }
    }

    pub fn observe(&mut self, value: &ScalarValue) {
        match self.op {
            AggOp::Count => {
                if !value.is_null() {
                    self.count = self.count.saturating_add(1);
                }
            }
            AggOp::Sum | AggOp::Avg => {
                if value.is_null() {
                    return;
                }
                if !self.use_f64 {
                    if let (Some(acc), Some(v)) = (self.sum_i64, value.as_i64()) {
                        if !matches!(value, ScalarValue::F32(_) | ScalarValue::F64(_)) {
                            if let Some(next) = acc.checked_add(v) {
                                self.sum_i64 = Some(next);
                                self.count = self.count.saturating_add(1);
                                return;
                            }
                        }
                    }
                    // Promote cleanly to f64 for floats or >i64::MAX running sum.
                    self.sum_f64 = self.sum_i64.unwrap_or(0) as f64;
                    self.sum_i64 = None;
                    self.use_f64 = true;
                }
                if let Some(f) = value.as_f64() {
                    if !f.is_nan() {
                        self.sum_f64 += f;
                        self.count = self.count.saturating_add(1);
                    }
                }
            }
            AggOp::Min => {
                if value.is_null() {
                    return;
                }
                if matches!(value, ScalarValue::F32(f) if f.is_nan())
                    || matches!(value, ScalarValue::F64(f) if f.is_nan())
                {
                    return;
                }
                match &self.best {
                    None => self.best = Some(value.clone()),
                    Some(cur) => {
                        if value.cmp_canonical(cur, false, false).is_lt() {
                            self.best = Some(value.clone());
                        }
                    }
                }
            }
            AggOp::Max => {
                if value.is_null() {
                    return;
                }
                if matches!(value, ScalarValue::F32(f) if f.is_nan())
                    || matches!(value, ScalarValue::F64(f) if f.is_nan())
                {
                    return;
                }
                match &self.best {
                    None => self.best = Some(value.clone()),
                    Some(cur) => {
                        if value.cmp_canonical(cur, false, false).is_gt() {
                            self.best = Some(value.clone());
                        }
                    }
                }
            }
        }
    }

    pub fn observe_row_count(&mut self) {
        if self.op == AggOp::Count {
            self.count = self.count.saturating_add(1);
        }
    }

    pub fn finalize(&self) -> ScalarValue {
        match self.op {
            AggOp::Count => ScalarValue::I64(self.count as i64),
            AggOp::Sum => {
                if self.count == 0 {
                    ScalarValue::Null
                } else if !self.use_f64 {
                    ScalarValue::I64(self.sum_i64.unwrap_or(0))
                } else {
                    ScalarValue::F64(self.sum_f64)
                }
            }
            AggOp::Avg => {
                if self.count == 0 {
                    ScalarValue::Null
                } else {
                    let sum = if !self.use_f64 {
                        self.sum_i64.unwrap_or(0) as f64
                    } else {
                        self.sum_f64
                    };
                    ScalarValue::F64(sum / (self.count as f64))
                }
            }
            AggOp::Min | AggOp::Max => self.best.clone().unwrap_or(ScalarValue::Null),
        }
    }
}

/// Thin frontend-agnostic relational + hybrid-retrieval logical plan tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LogicalPlan {
    Scan {
        table: TableId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot: Option<ReadSnapshot>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        projection: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter: Option<Expr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<usize>,
    },
    /// Selects an independent named vector index and its contribution to rank fusion.
    VectorSpace {
        name: String,
        weight: f32,
        input: Box<LogicalPlan>,
    },
    VectorSearch {
        table: TableId,
        query_vector: Vec<f32>,
        top_k: usize,
        metric: DistanceMetric,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter: Option<Expr>,
        rerank_exact: bool,
    },
    FullTextSearch {
        table: TableId,
        query_text: String,
        top_k: usize,
        options: FullTextOptions,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter: Option<Expr>,
    },
    GraphExpand {
        input: Box<LogicalPlan>,
        max_hops: u8,
        max_expanded_docs: usize,
    },
    HybridFuse {
        branches: Vec<LogicalPlan>,
        rrf: RrfConfig,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        time_decay: Option<TimeDecayConfig>,
        top_k: usize,
    },
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expr,
    },
    Sort {
        input: Box<LogicalPlan>,
        keys: Vec<SortKey>,
    },
    Aggregate {
        input: Box<LogicalPlan>,
        group_by: Vec<String>,
        metrics: Vec<AggMetric>,
        #[serde(default)]
        unwind_list: bool,
    },
    Project {
        input: Box<LogicalPlan>,
        columns: Vec<String>,
    },
    Limit {
        input: Box<LogicalPlan>,
        offset: usize,
        limit: usize,
    },
    /// Zero-row short-circuit produced by dead-branch elimination (`WHERE false` / empty `IN`).
    Empty { reason: String },
}

impl LogicalPlan {
    /// Compiles a hybrid [`QueryRequest`] directly into a frontend-agnostic [`LogicalPlan`].
    pub fn from_query_request(table: TableId, req: &QueryRequest) -> Self {
        let pred = req.filter.as_ref().map(Expr::from_filter);
        let mut branches = Vec::new();
        if let Some(ref text) = req.text {
            if !text.trim().is_empty() {
                branches.push(LogicalPlan::FullTextSearch {
                    table: table.clone(),
                    query_text: text.clone(),
                    top_k: req.top_k,
                    options: req.fulltext_options.clone(),
                    filter: pred.clone(),
                });
            }
        }
        let vector_search = |query_vector| LogicalPlan::VectorSearch {
            table: table.clone(),
            query_vector,
            top_k: req.top_k,
            metric: DistanceMetric::Cosine,
            filter: pred.clone(),
            rerank_exact: req.rerank_exact,
        };
        if let Some(ref vec) = req.vector {
            branches.push(vector_search(vec.clone()));
        }
        for named in &req.multi_vectors {
            branches.push(LogicalPlan::VectorSpace {
                name: named.name.clone(),
                weight: named.weight,
                input: Box::new(vector_search(named.vector.clone())),
            });
        }
        if let Some(graph) = &req.graph {
            branches.push(LogicalPlan::GraphExpand {
                input: Box::new(LogicalPlan::Scan {
                    table: table.clone(),
                    snapshot: None,
                    projection: Some(vec!["_id".to_string()]),
                    filter: pred.clone(),
                    limit: None,
                }),
                max_hops: graph.clamped_hops(),
                max_expanded_docs: graph.clamped_max_expanded_docs(),
            });
        }
        if branches.is_empty() {
            LogicalPlan::Scan {
                table,
                snapshot: None,
                projection: None,
                filter: pred,
                limit: Some(req.top_k),
            }
        } else {
            LogicalPlan::HybridFuse {
                branches,
                rrf: req.rrf,
                time_decay: req.time_decay,
                top_k: req.top_k,
            }
        }
    }

    /// Compiles a [`ScanRequest`] (including `expr`, `order_by`, `projection`, `snapshot`) into a [`LogicalPlan`].
    pub fn from_scan_request(table: TableId, req: &ScanRequest) -> Self {
        let pred = match (&req.filter, &req.expr) {
            (Some(f), Some(e)) => Some(Expr::and(Expr::from_filter(f), e.clone())),
            (Some(f), None) => Some(Expr::from_filter(f)),
            (None, Some(e)) => Some(e.clone()),
            (None, None) => None,
        };
        let mut plan = LogicalPlan::Scan {
            table,
            snapshot: req.snapshot.clone(),
            projection: req.attribute_projection.clone(),
            filter: pred,
            limit: if req.order_by.is_empty() {
                Some(req.limit)
            } else {
                None
            },
        };
        if !req.order_by.is_empty() {
            plan = LogicalPlan::Sort {
                input: Box::new(plan),
                keys: req.order_by.clone(),
            };
            plan = LogicalPlan::Limit {
                input: Box::new(plan),
                offset: 0,
                limit: req.limit,
            };
        }
        plan
    }

    /// Compiles an [`AggregateRequest`] (including `SUM`/`AVG`/`MIN`/`MAX`) into a [`LogicalPlan`].
    pub fn from_aggregate_request(table: TableId, req: &AggregateRequest) -> Self {
        let pred = match (&req.filter, &req.expr) {
            (Some(f), Some(e)) => Some(Expr::and(Expr::from_filter(f), e.clone())),
            (Some(f), None) => Some(Expr::from_filter(f)),
            (None, Some(e)) => Some(e.clone()),
            (None, None) => None,
        };
        let scan = LogicalPlan::Scan {
            table,
            snapshot: None,
            projection: None,
            filter: pred,
            limit: None,
        };
        let metrics = if req.metrics.is_empty() {
            vec![AggMetric::count()]
        } else {
            req.metrics.clone()
        };
        let agg = LogicalPlan::Aggregate {
            input: Box::new(scan),
            group_by: req.group_by.clone(),
            metrics,
            unwind_list: req.unwind_list,
        };
        LogicalPlan::Limit {
            input: Box::new(agg),
            offset: 0,
            limit: req.limit,
        }
    }

    /// Renders a deterministic indented plan tree (directly usable by Slice 14 `EXPLAIN`).
    pub fn format_tree(&self) -> String {
        let mut out = String::new();
        self.write_tree(&mut out, 0);
        out
    }

    fn write_tree(&self, out: &mut String, depth: usize) {
        let pad = "  ".repeat(depth);
        match self {
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
                filter,
                limit,
            } => {
                out.push_str(&format!("{pad}Scan(table={table}"));
                if let Some(s) = snapshot {
                    out.push_str(&format!(", snap=e{}:w{}", s.epoch, s.wal_seq));
                }
                if let Some(p) = projection {
                    out.push_str(&format!(", proj=[{}]", p.join(", ")));
                }
                if let Some(f) = filter {
                    out.push_str(&format!(", filter={}", f.format_compact()));
                }
                if let Some(l) = limit {
                    out.push_str(&format!(", limit={l}"));
                }
                out.push_str(")\n");
            }
            LogicalPlan::VectorSpace {
                name,
                weight,
                input,
            } => {
                out.push_str(&format!("{pad}VectorSpace(name={name}, weight={weight})\n"));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::VectorSearch {
                table,
                query_vector,
                top_k,
                metric,
                filter,
                rerank_exact,
            } => {
                out.push_str(&format!(
                    "{pad}VectorSearch(table={table}, dim={}, top_k={top_k}, metric={metric:?}, rerank={rerank_exact}",
                    query_vector.len()
                ));
                if let Some(f) = filter {
                    out.push_str(&format!(", filter={}", f.format_compact()));
                }
                out.push_str(")\n");
            }
            LogicalPlan::FullTextSearch {
                table,
                query_text,
                top_k,
                filter,
                ..
            } => {
                out.push_str(&format!(
                    "{pad}FullTextSearch(table={table}, query={query_text:?}, top_k={top_k}"
                ));
                if let Some(f) = filter {
                    out.push_str(&format!(", filter={}", f.format_compact()));
                }
                out.push_str(")\n");
            }
            LogicalPlan::GraphExpand {
                input,
                max_hops,
                max_expanded_docs,
            } => {
                out.push_str(&format!(
                    "{pad}GraphExpand(hops={max_hops}, max_docs={max_expanded_docs})\n"
                ));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::HybridFuse {
                branches, top_k, ..
            } => {
                out.push_str(&format!(
                    "{pad}HybridFuse(branches={}, top_k={top_k})\n",
                    branches.len()
                ));
                for b in branches {
                    b.write_tree(out, depth + 1);
                }
            }
            LogicalPlan::Filter { input, predicate } => {
                out.push_str(&format!("{pad}Filter({})\n", predicate.format_compact()));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::Sort { input, keys } => {
                let ks: Vec<String> = keys
                    .iter()
                    .map(|k| {
                        format!(
                            "{} {} {}",
                            k.field,
                            if k.descending { "DESC" } else { "ASC" },
                            if k.nulls_first {
                                "NULLS FIRST"
                            } else {
                                "NULLS LAST"
                            }
                        )
                    })
                    .collect();
                out.push_str(&format!("{pad}Sort([{}])\n", ks.join(", ")));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::Aggregate {
                input,
                group_by,
                metrics,
                unwind_list,
            } => {
                let ms: Vec<String> = metrics.iter().map(AggMetric::output_name).collect();
                out.push_str(&format!(
                    "{pad}Aggregate(group_by=[{}], metrics=[{}], unwind={unwind_list})\n",
                    group_by.join(", "),
                    ms.join(", ")
                ));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::Project { input, columns } => {
                out.push_str(&format!("{pad}Project([{}])\n", columns.join(", ")));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::Limit {
                input,
                offset,
                limit,
            } => {
                out.push_str(&format!("{pad}Limit(offset={offset}, limit={limit})\n"));
                input.write_tree(out, depth + 1);
            }
            LogicalPlan::Empty { reason } => {
                out.push_str(&format!("{pad}Empty(reason={reason:?})\n"));
            }
        }
    }
}

/// Deterministically sorts [`Document`]s according to `keys` with canonical NaN / `NULLS LAST`
/// ordering and mandatory `doc.id` tie-breaking.
pub fn sort_documents(docs: &mut [Document], keys: &[SortKey]) {
    if keys.is_empty() || docs.len() <= 1 {
        return;
    }
    docs.sort_by(|a, b| compare_docs_by_keys(a, b, keys));
}

/// Total deterministic comparator over two [`Document`]s using [`SortKey`]s + `doc.id` tie-breaker.
pub fn compare_docs_by_keys(a: &Document, b: &Document, keys: &[SortKey]) -> Ordering {
    for k in keys {
        let va = lookup_doc_field(a, &k.field);
        let vb = lookup_doc_field(b, &k.field);
        let ord = va.cmp_canonical(&vb, k.descending, k.nulls_first);
        if !ord.is_eq() {
            return ord;
        }
    }
    a.id.cmp(&b.id)
}

/// Helper computing finalized metric values for a map of running [`AggAccumulator`]s.
pub fn finalize_metric_accs(
    metrics: &[AggMetric],
    accs: &[AggAccumulator],
) -> BTreeMap<String, ScalarValue> {
    let mut out = BTreeMap::new();
    for (m, acc) in metrics.iter().zip(accs.iter()) {
        out.insert(m.output_name(), acc.finalize());
    }
    out
}
