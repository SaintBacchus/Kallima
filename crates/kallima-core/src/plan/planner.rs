//! Stage 3 of the Slice 14 3-Stage Query Pipeline: **Cost-Guided Physical Planner** & `EXPLAIN [ANALYZE]`.
//!
//! Replaces hardcoded magic thresholds (`<= 256`, `<= 512`) with cardinality/selectivity estimation
//! combining `ZoneMap` survival + exact `Bitmap` counts + 10-bit `HLL NDV` + `Top-16 MCV`:
//! - **Ultra-low selectivity** -> [`VectorAccessStrategy::ScalarIndexDirectRowRange`] (skips ALL vector partitions)
//! - **Medium selectivity** -> [`VectorAccessStrategy::PartitionBloomPrunedVectorScan`] (partition-pruned IVF/RaBitQ)
//! - **High selectivity / unfiltered** -> [`VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter`]
//! - **Multi-predicate `AND` ordering**: sorts conjuncts by lowest selectivity & cheapest evaluation cost first.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::dtype::ScalarValue;
use crate::observability::QueryProfile;
use crate::plan::expr::{BinaryOp, Expr, ListOpKind, StringOpKind, UnaryOp};
use crate::plan::logical::LogicalPlan;
use crate::storage::layout::stats::{ColumnStats, TableStats};

/// Optional exact index oracle supplied by locally loaded segments (`KcolReader` Bitmaps & ZoneMaps)
/// so the Cost-Guided Planner combines exact index counts with HLL/MCV footer statistics.
pub trait ExactStatsOracle {
    fn exact_eq_count(&self, field: &str, value: &ScalarValue) -> Option<u64>;
    fn exact_contains_count(&self, field: &str, value: &str) -> Option<u64>;
    fn zonemap_range_rows(
        &self,
        field: &str,
        lo: Option<(f64, bool)>,
        hi: Option<(f64, bool)>,
    ) -> Option<u64>;
}

/// No-op oracle used when planning from footer HLL/MCV statistics alone (0 data IO).
pub struct NoopStatsOracle;

impl ExactStatsOracle for NoopStatsOracle {
    fn exact_eq_count(&self, _field: &str, _value: &ScalarValue) -> Option<u64> {
        None
    }
    fn exact_contains_count(&self, _field: &str, _value: &str) -> Option<u64> {
        None
    }
    fn zonemap_range_rows(
        &self,
        _field: &str,
        _lo: Option<(f64, bool)>,
        _hi: Option<(f64, bool)>,
    ) -> Option<u64> {
        None
    }
}

/// Cost-guided physical access strategy for filtered or unfiltered vector search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorAccessStrategy {
    /// Ultra-low selectivity: skip ALL vector partitions and directly score matching rows via `docs_vec.bin` / exact slots.
    ScalarIndexDirectRowRange,
    /// Medium selectivity: probe IVF/RaBitQ partitions with pre-filter allow-set / partition pruning.
    PartitionBloomPrunedVectorScan,
    /// High selectivity or unfiltered: run full-speed SIMD FastScan first, then late-materialize post-filter attributes.
    VectorFastScanLateMaterializedPostFilter,
}

impl VectorAccessStrategy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarIndexDirectRowRange => "ScalarIndexDirectRowRange",
            Self::PartitionBloomPrunedVectorScan => "PartitionBloomPrunedVectorScan",
            Self::VectorFastScanLateMaterializedPostFilter => {
                "VectorFastScanLateMaterializedPostFilter"
            }
        }
    }
}

/// Cost breakdown comparing the 3 candidate vector physical operators.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VectorStrategyDecision {
    pub strategy: VectorAccessStrategy,
    pub est_matching_rows: u64,
    pub est_selectivity: f64,
    pub direct_row_cutoff: usize,
    pub direct_cost: f64,
    pub pruned_scan_cost: f64,
    pub post_filter_cost: f64,
}

pub use crate::types::cost_guided_direct_row_cutoff;

/// Selects the lowest-cost [`VectorAccessStrategy`] using cardinality & selectivity estimates.
pub fn choose_vector_strategy(
    stats: &TableStats,
    has_filter: bool,
    est_selectivity: f64,
    top_k: usize,
) -> VectorStrategyDecision {
    let total = stats.total_rows.max(1);
    let sel = est_selectivity.clamp(0.0, 1.0);
    let est_rows = if has_filter {
        ((total as f64) * sel).round() as u64
    } else {
        total
    };

    let dim = stats.vector_dim.max(128);
    let nlist = if stats.vector_nlist > 0 {
        stats.vector_nlist
    } else if !stats.vector_nlist_known && stats.vector_engine.starts_with("ivf-") {
        ((total as f64).sqrt().round() as usize).clamp(8, 1024)
    } else {
        1
    };
    let cutoff = cost_guided_direct_row_cutoff(total as usize, dim, nlist, stats.is_cold);
    let dim_factor = (dim as f64) / 768.0;

    // 1. Direct row scan cost (ScalarIndex -> DirectRowRange)
    let row_unit = if stats.is_cold {
        0.65 + 0.25 * dim_factor
    } else {
        0.45 + 0.18 * dim_factor
    };
    let scalar_index_cost = if has_filter { 4.0 } else { 0.0 };
    let direct_cost = scalar_index_cost + (est_rows as f64) * row_unit;

    // 2. Partition-pruned vector scan cost (PartitionBloomPrunedVectorScan)
    let base_nprobe = ((nlist as f64 / 12.0).round() as usize).clamp(4, 16) as f64;
    let avg_part_rows = (total as f64) / (nlist.max(1) as f64);
    let part_io = if stats.is_cold { 16.0 } else { 3.0 };
    // Lower selectivity needs slightly wider wave probing; partition summaries prune empty partitions.
    let wave_mult = if sel < 0.02 {
        1.8
    } else if sel < 0.15 {
        1.25
    } else {
        1.0
    };
    let pruned_scan_cost = scalar_index_cost
        + (base_nprobe * wave_mult) * (part_io + avg_part_rows * 0.045 * dim_factor)
        + (top_k.max(1) as f64) * 0.8;

    // 3. VectorFastScan -> LateMaterializedPostFilter cost
    // Cheap when selectivity is high (minimal oversampling needed), expensive when selectivity is tiny!
    let oversample = if has_filter {
        (1.0 / sel.max(0.002)).min(64.0)
    } else {
        1.0
    };
    let post_eval_rows = (top_k.max(1) as f64) * oversample * 2.0;
    let post_filter_cost = base_nprobe * (part_io + avg_part_rows * 0.035 * dim_factor)
        + post_eval_rows * (if stats.is_cold { 1.4 } else { 0.35 });

    let strategy = if !has_filter {
        VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter
    } else if est_rows <= cutoff as u64 && direct_cost <= pruned_scan_cost * 1.15 {
        VectorAccessStrategy::ScalarIndexDirectRowRange
    } else if (sel >= 0.35 && post_filter_cost <= pruned_scan_cost)
        || (post_filter_cost < pruned_scan_cost && sel >= 0.25)
    {
        VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter
    } else {
        VectorAccessStrategy::PartitionBloomPrunedVectorScan
    };

    VectorStrategyDecision {
        strategy,
        est_matching_rows: est_rows,
        est_selectivity: sel,
        direct_row_cutoff: cutoff,
        direct_cost: round2(direct_cost),
        pruned_scan_cost: round2(pruned_scan_cost),
        post_filter_cost: round2(post_filter_cost),
    }
}

/// Estimates predicate selectivity in `[0.0, 1.0]` combining exact Bitmap/ZoneMap oracle + HLL NDV + Top-16 MCV.
pub fn estimate_expr_selectivity(
    expr: &Expr,
    stats: &TableStats,
    oracle: &dyn ExactStatsOracle,
) -> f64 {
    let total = stats.total_rows.max(1) as f64;
    match expr {
        Expr::Literal {
            value: ScalarValue::Bool(true),
        } => 1.0,
        Expr::Literal {
            value: ScalarValue::Bool(false) | ScalarValue::Null,
        } => 0.0,
        Expr::Unary {
            op: UnaryOp::Not,
            expr: inner,
        } => (1.0 - estimate_expr_selectivity(inner, stats, oracle)).clamp(0.0, 1.0),
        Expr::Unary {
            op: UnaryOp::IsNull,
            expr: inner,
        } => {
            if let Some(col) = extract_column_name(inner) {
                stats
                    .columns
                    .get(col)
                    .map_or(0.05, ColumnStats::null_fraction)
            } else {
                0.05
            }
        }
        Expr::Unary {
            op: UnaryOp::IsNotNull,
            expr: inner,
        } => {
            if let Some(col) = extract_column_name(inner) {
                stats
                    .columns
                    .get(col)
                    .map_or(0.95, |cs| 1.0 - cs.null_fraction())
            } else {
                0.95
            }
        }
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            // Collect conjuncts and merge paired range bounds on the same column (e.g. score >= 10 AND score <= 20)!
            let mut conjuncts = Vec::new();
            flatten_and(left, &mut conjuncts);
            flatten_and(right, &mut conjuncts);
            estimate_and_conjuncts_selectivity(&conjuncts, stats, oracle)
        }
        Expr::Binary {
            left,
            op: BinaryOp::Or,
            right,
        } => {
            let s1 = estimate_expr_selectivity(left, stats, oracle);
            let s2 = estimate_expr_selectivity(right, stats, oracle);
            (1.0 - (1.0 - s1) * (1.0 - s2)).clamp(0.0, 1.0)
        }
        Expr::Binary { left, op, right } => {
            if let Some((col, norm_op, val)) = extract_col_op_lit(left, *op, right) {
                match norm_op {
                    BinaryOp::Eq => {
                        if let Some(exact) = oracle.exact_eq_count(col, val) {
                            return (exact as f64 / total).clamp(0.0, 1.0);
                        }
                        stats
                            .columns
                            .get(col)
                            .map_or(0.10, |cs| cs.estimate_eq(val))
                    }
                    BinaryOp::Ne => {
                        let eq_sel = if let Some(exact) = oracle.exact_eq_count(col, val) {
                            (exact as f64 / total).clamp(0.0, 1.0)
                        } else {
                            stats
                                .columns
                                .get(col)
                                .map_or(0.10, |cs| cs.estimate_eq(val))
                        };
                        let non_null = stats
                            .columns
                            .get(col)
                            .map_or(1.0, |cs| 1.0 - cs.null_fraction());
                        (non_null - eq_sel).clamp(0.0, non_null)
                    }
                    BinaryOp::Gt | BinaryOp::Gte | BinaryOp::Lt | BinaryOp::Lte => {
                        let (lo_s, hi_s, lo_f, hi_f) = match norm_op {
                            BinaryOp::Gt => (
                                Some((val, false)),
                                None,
                                val.as_f64().map(|v| (v, false)),
                                None,
                            ),
                            BinaryOp::Gte => (
                                Some((val, true)),
                                None,
                                val.as_f64().map(|v| (v, true)),
                                None,
                            ),
                            BinaryOp::Lt => (
                                None,
                                Some((val, false)),
                                None,
                                val.as_f64().map(|v| (v, false)),
                            ),
                            BinaryOp::Lte => (
                                None,
                                Some((val, true)),
                                None,
                                val.as_f64().map(|v| (v, true)),
                            ),
                            _ => (None, None, None, None),
                        };
                        let stats_sel = stats
                            .columns
                            .get(col)
                            .map_or(0.33, |cs| cs.estimate_range(lo_s, hi_s));
                        if let Some(zm_rows) = oracle.zonemap_range_rows(col, lo_f, hi_f) {
                            let zm_upper = (zm_rows as f64 / total).clamp(0.0, 1.0);
                            return stats_sel.min(zm_upper);
                        }
                        stats_sel
                    }
                    _ => 0.25,
                }
            } else {
                0.25
            }
        }
        Expr::InList {
            expr: inner,
            list,
            negated,
        } => {
            if list.is_empty() {
                return if *negated { 1.0 } else { 0.0 };
            }
            let pos_sel = if let Some(col) = extract_column_name(inner) {
                let mut exact_sum = 0u64;
                let mut all_exact = true;
                for v in list {
                    if let Some(cnt) = oracle.exact_eq_count(col, v) {
                        exact_sum = exact_sum.saturating_add(cnt);
                    } else {
                        all_exact = false;
                        break;
                    }
                }
                if all_exact {
                    (exact_sum as f64 / total).clamp(0.0, 1.0)
                } else {
                    stats
                        .columns
                        .get(col)
                        .map_or((list.len() as f64 * 0.05).min(0.8), |cs| {
                            cs.estimate_in(list)
                        })
                }
            } else {
                (list.len() as f64 * 0.05).min(0.8)
            };
            if *negated {
                (1.0 - pos_sel).clamp(0.0, 1.0)
            } else {
                pos_sel
            }
        }
        Expr::StringOp {
            expr: inner,
            op,
            pattern,
        } => {
            if let Some(col) = extract_column_name(inner) {
                if let Some(cs) = stats.columns.get(col) {
                    return match op {
                        StringOpKind::StartsWith => cs.estimate_prefix(pattern),
                        StringOpKind::Contains => cs.estimate_prefix(pattern),
                        StringOpKind::Regex => cs.estimate_regex(),
                    };
                }
            }
            match op {
                StringOpKind::StartsWith => 0.10,
                StringOpKind::Contains => 0.15,
                StringOpKind::Regex => 0.05,
            }
        }
        Expr::ListOp {
            expr: inner,
            op,
            values,
        } => {
            if values.is_empty() {
                return 0.0;
            }
            if let Some(col) = extract_column_name(inner) {
                let single_sel = |tag: &str| -> f64 {
                    if let Some(cnt) = oracle.exact_contains_count(col, tag) {
                        return (cnt as f64 / total).clamp(0.0, 1.0);
                    }
                    stats
                        .columns
                        .get(col)
                        .map_or(0.10, |cs| cs.estimate_eq(&ScalarValue::Utf8(tag.into())))
                };
                return match op {
                    ListOpKind::Contains => single_sel(&values[0]),
                    ListOpKind::ContainsAny => {
                        let mut miss = 1.0;
                        for v in values {
                            miss *= 1.0 - single_sel(v);
                        }
                        (1.0 - miss).clamp(0.0, 1.0)
                    }
                    ListOpKind::ContainsAll => {
                        let mut acc = 1.0;
                        for v in values {
                            acc *= single_sel(v);
                        }
                        acc.clamp(0.0, 1.0)
                    }
                };
            }
            0.10
        }
        _ => 0.5,
    }
}

/// Estimates combined selectivity of `AND` conjuncts, folding paired lower+upper numeric bounds on the
/// same column (`x >= lo AND x <= hi`) into a single bounded range estimate (avoiding over-estimation!).
fn estimate_and_conjuncts_selectivity(
    conjuncts: &[&Expr],
    stats: &TableStats,
    oracle: &dyn ExactStatsOracle,
) -> f64 {
    use std::collections::BTreeMap;
    type RangeBoundPair<'a> = (
        Option<(&'a ScalarValue, bool)>,
        Option<(&'a ScalarValue, bool)>,
    );
    let total = stats.total_rows.max(1) as f64;
    let mut range_bounds: BTreeMap<&str, RangeBoundPair<'_>> = BTreeMap::new();
    let mut other_exprs: Vec<&Expr> = Vec::new();

    for &c in conjuncts {
        if let Expr::Binary { left, op, right } = c {
            if let Some((col, norm_op, val)) = extract_col_op_lit(left, *op, right) {
                match norm_op {
                    BinaryOp::Gt | BinaryOp::Gte => {
                        let inc = norm_op == BinaryOp::Gte;
                        let entry = range_bounds.entry(col).or_insert((None, None));
                        entry.0 = Some((val, inc));
                        continue;
                    }
                    BinaryOp::Lt | BinaryOp::Lte => {
                        let inc = norm_op == BinaryOp::Lte;
                        let entry = range_bounds.entry(col).or_insert((None, None));
                        entry.1 = Some((val, inc));
                        continue;
                    }
                    _ => {}
                }
            }
        }
        other_exprs.push(c);
    }

    let mut sel = 1.0f64;
    for (col, (lo, hi)) in range_bounds {
        let stats_sel = stats
            .columns
            .get(col)
            .map_or(0.25, |cs| cs.estimate_range(lo, hi));
        let lo_f = lo.and_then(|(v, inc)| v.as_f64().map(|f| (f, inc)));
        let hi_f = hi.and_then(|(v, inc)| v.as_f64().map(|f| (f, inc)));
        let eff = if let Some(zm_rows) = oracle.zonemap_range_rows(col, lo_f, hi_f) {
            stats_sel.min((zm_rows as f64 / total).clamp(0.0, 1.0))
        } else {
            stats_sel
        };
        sel *= eff;
    }
    for c in other_exprs {
        sel *= estimate_expr_selectivity(c, stats, oracle);
    }
    sel.clamp(0.0, 1.0)
}

/// Evaluates the relative CPU/IO evaluation cost weight of a single predicate conjunct.
fn predicate_eval_cost(expr: &Expr, stats: &TableStats) -> f64 {
    match expr {
        Expr::Unary {
            op: UnaryOp::IsNull | UnaryOp::IsNotNull,
            ..
        } => 0.8,
        Expr::Binary { left, op, right } => {
            if let Some((col, norm_op, _)) = extract_col_op_lit(left, *op, right) {
                let has_bmp = stats.columns.get(col).is_some_and(|c| c.has_bitmap_index);
                let has_zm = stats.columns.get(col).is_some_and(|c| c.has_zonemap);
                match norm_op {
                    BinaryOp::Eq | BinaryOp::Ne => {
                        if has_bmp {
                            0.7
                        } else {
                            1.2
                        }
                    }
                    BinaryOp::Gt | BinaryOp::Gte | BinaryOp::Lt | BinaryOp::Lte => {
                        if has_zm {
                            1.1
                        } else {
                            1.6
                        }
                    }
                    _ => 2.0,
                }
            } else {
                2.5
            }
        }
        Expr::InList {
            expr: inner, list, ..
        } => {
            let has_bmp = extract_column_name(inner)
                .and_then(|c| stats.columns.get(c))
                .is_some_and(|s| s.has_bitmap_index);
            if has_bmp {
                1.0 + (list.len() as f64) * 0.05
            } else {
                1.8 + (list.len() as f64) * 0.1
            }
        }
        Expr::ListOp { expr: inner, .. } => {
            let has_bmp = extract_column_name(inner)
                .and_then(|c| stats.columns.get(c))
                .is_some_and(|s| s.has_bitmap_index);
            if has_bmp {
                1.2
            } else {
                4.5
            }
        }
        Expr::StringOp { op, .. } => match op {
            StringOpKind::StartsWith => 3.5,
            StringOpKind::Contains => 5.0,
            StringOpKind::Regex => 12.0,
        },
        _ => 3.0,
    }
}

/// Reorders multi-predicate `AND` conjuncts by System-R / DuckDB rank:
/// lowest `eval_cost / (1.0 - selectivity)` runs FIRST (cheapest & most selective first!).
pub fn reorder_and_conjuncts(
    expr: &Expr,
    stats: &TableStats,
    oracle: &dyn ExactStatsOracle,
) -> (Expr, bool) {
    let mut flat = Vec::new();
    flatten_and(expr, &mut flat);
    if flat.len() <= 1 {
        return (expr.clone(), false);
    }

    let mut scored: Vec<(usize, f64, f64, Expr)> = flat
        .into_iter()
        .enumerate()
        .map(|(orig_idx, e)| {
            let sel = estimate_expr_selectivity(e, stats, oracle);
            let cost = predicate_eval_cost(e, stats);
            // Rank score: lower is better (small cost + high filtering power = small rank).
            let rank = cost / (1.0 - sel).max(0.01);
            (orig_idx, rank, sel, e.clone())
        })
        .collect();

    scored.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let reordered = scored
        .iter()
        .enumerate()
        .any(|(i, (orig, _, _, _))| i != *orig);
    let mut iter = scored.into_iter().map(|(_, _, _, e)| e);
    let first = iter
        .next()
        .unwrap_or_else(|| Expr::lit(ScalarValue::Bool(true)));
    let combined = iter.fold(first, Expr::and);
    (combined, reordered)
}

/// One operator node inside a Cost-Guided Physical Plan tree (serializable for JSON & ASCII `EXPLAIN`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalPlanNode {
    pub operator: String,
    pub detail: String,
    pub est_rows: u64,
    pub est_selectivity: f64,
    pub est_cost: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_time_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<PhysicalPlanNode>,
}

impl PhysicalPlanNode {
    /// Renders a deterministic, human-readable ASCII plan tree (supporting both `EXPLAIN` and `EXPLAIN ANALYZE`).
    pub fn render_tree(&self, analyze: bool) -> String {
        let mut out = String::new();
        self.write_tree(&mut out, 0, analyze);
        out
    }

    fn write_tree(&self, out: &mut String, depth: usize, analyze: bool) {
        let indent = "  ".repeat(depth);
        let prefix = if depth == 0 { "" } else { "-> " };
        let _ = write!(
            out,
            "{indent}{prefix}{} ({}) [est_rows={}, sel={:.2}%, cost={:.2}",
            self.operator,
            self.detail,
            self.est_rows,
            self.est_selectivity * 100.0,
            self.est_cost
        );
        if analyze {
            if let Some(act) = self.actual_rows {
                let _ = write!(out, ", act_rows={act}");
            } else {
                out.push_str(", act_rows=?");
            }
            if let Some(us) = self.actual_time_us {
                let _ = write!(out, ", time_us={us}");
            }
        }
        out.push_str("]\n");
        for child in &self.children {
            child.write_tree(out, depth + 1, analyze);
        }
    }

    /// Annotates operator nodes with observed runtime metrics from an executed [`QueryProfile`].
    pub fn annotate_from_profile(&mut self, profile: &QueryProfile, actual_result_rows: u64) {
        // QueryProfile records the final result count, not individual branch cardinalities.
        // Stage timings are aggregated across vector spaces and belong in the execution summary.
        self.actual_rows = Some(actual_result_rows);
        self.actual_time_us = Some(profile.total_us);
    }
}

/// Complete structured output returned by `KallimaEngine::explain(...)` & `db.explain(...)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplainReport {
    pub namespace: String,
    pub analyze: bool,
    pub table_rows: u64,
    pub segment_count: usize,
    pub stats_source: String,
    pub estimated_rows: u64,
    pub estimated_selectivity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_vector_strategy: Option<VectorAccessStrategy>,
    #[serde(default)]
    pub optimizer_rules_applied: Vec<String>,
    pub logical_plan: String,
    pub physical_plan: PhysicalPlanNode,
    pub physical_plan_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<QueryProfile>,
}

/// Stage 3 Cost-Guided Physical Planner.
pub struct PhysicalPlanner;

impl PhysicalPlanner {
    /// Plans an optimized [`LogicalPlan`] against [`TableStats`] and optional [`ExactStatsOracle`].
    pub fn plan(
        logical: &LogicalPlan,
        stats: &TableStats,
        oracle: &dyn ExactStatsOracle,
    ) -> (PhysicalPlanNode, Option<VectorAccessStrategy>, Vec<String>) {
        let mut extra_rules = Vec::new();
        let mut chosen_vec_strategy = None;
        let node = build_physical_node(
            logical,
            stats,
            oracle,
            &mut chosen_vec_strategy,
            &mut extra_rules,
        );
        (node, chosen_vec_strategy, extra_rules)
    }
}

fn build_physical_node(
    logical: &LogicalPlan,
    stats: &TableStats,
    oracle: &dyn ExactStatsOracle,
    chosen_vec_strategy: &mut Option<VectorAccessStrategy>,
    extra_rules: &mut Vec<String>,
) -> PhysicalPlanNode {
    let total_rows = stats.total_rows;
    match logical {
        LogicalPlan::Empty { reason } => PhysicalPlanNode {
            operator: "EmptyResult".into(),
            detail: format!("reason={reason}"),
            est_rows: 0,
            est_selectivity: 0.0,
            est_cost: 0.0,
            actual_rows: None,
            actual_time_us: None,
            children: Vec::new(),
        },
        LogicalPlan::Scan {
            table,
            projection,
            filter,
            limit,
            ..
        } => {
            let (sel, filter_detail, reordered) = match filter {
                Some(pred) => {
                    let (ord_pred, changed) = reorder_and_conjuncts(pred, stats, oracle);
                    let s = estimate_expr_selectivity(&ord_pred, stats, oracle);
                    (s, Some(ord_pred.format_compact()), changed)
                }
                None => (1.0, None, false),
            };
            if reordered {
                extra_rules.push("cost_based_predicate_reorder".into());
            }
            let est_unbounded = ((total_rows as f64) * sel).round() as u64;
            let est_rows = limit.map_or(est_unbounded, |l| est_unbounded.min(l as u64));
            let mut parts = vec![format!("table={table}")];
            if let Some(ref p) = projection {
                parts.push(format!("proj=[{}]", p.join(",")));
            }
            if let Some(fd) = filter_detail {
                parts.push(format!("filter={fd}"));
            }
            if let Some(l) = limit {
                parts.push(format!("limit={l}"));
            }
            let cost = (total_rows as f64) * 0.02 + (est_rows as f64) * 0.15;
            PhysicalPlanNode {
                operator: "ColumnarScan".into(),
                detail: parts.join(", "),
                est_rows,
                est_selectivity: sel,
                est_cost: round2(cost),
                actual_rows: None,
                actual_time_us: None,
                children: Vec::new(),
            }
        }
        LogicalPlan::VectorSpace {
            name,
            weight,
            input,
        } => {
            let mut space_stats = stats.clone();
            if let LogicalPlan::VectorSearch { query_vector, .. } = input.as_ref() {
                space_stats.vector_dim = query_vector.len();
            }
            let mut node = build_physical_node(
                input,
                &space_stats,
                oracle,
                chosen_vec_strategy,
                extra_rules,
            );
            node.detail = format!("space={name}, weight={weight}, {}", node.detail);
            node
        }
        LogicalPlan::VectorSearch {
            table,
            query_vector,
            top_k,
            filter,
            rerank_exact,
            ..
        } => {
            let (sel, filter_detail, reordered) = match filter {
                Some(pred) => {
                    let (ord_pred, changed) = reorder_and_conjuncts(pred, stats, oracle);
                    let s = estimate_expr_selectivity(&ord_pred, stats, oracle);
                    (s, Some(ord_pred.format_compact()), changed)
                }
                None => (1.0, None, false),
            };
            if reordered {
                extra_rules.push("cost_based_predicate_reorder".into());
            }
            let dec = choose_vector_strategy(stats, filter.is_some(), sel, *top_k);
            *chosen_vec_strategy = Some(dec.strategy);

            let engine = if stats.vector_engine.is_empty() {
                "flat-sq8-v1"
            } else {
                stats.vector_engine.as_str()
            };
            let chosen_cost = match dec.strategy {
                VectorAccessStrategy::ScalarIndexDirectRowRange => dec.direct_cost,
                VectorAccessStrategy::PartitionBloomPrunedVectorScan => dec.pruned_scan_cost,
                VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter => {
                    dec.post_filter_cost
                }
            };
            let mut detail = format!(
                "table={table}, engine={engine}, dim={}, top_k={top_k}, rerank={rerank_exact}, cutoff={}, costs(direct={:.1}, pruned={:.1}, post={:.1})",
                query_vector.len(),
                dec.direct_row_cutoff,
                dec.direct_cost,
                dec.pruned_scan_cost,
                dec.post_filter_cost
            );
            let mut children = Vec::new();
            if let Some(fd) = filter_detail {
                detail.push_str(&format!(", filter={fd}"));
                children.push(PhysicalPlanNode {
                    operator: "ScalarFilterEval".into(),
                    detail: format!("predicate={fd}, source={}", stats.stats_source),
                    est_rows: dec.est_matching_rows,
                    est_selectivity: dec.est_selectivity,
                    est_cost: round2(4.0 + (dec.est_matching_rows as f64) * 0.01),
                    actual_rows: None,
                    actual_time_us: None,
                    children: Vec::new(),
                });
            }
            PhysicalPlanNode {
                operator: dec.strategy.as_str().into(),
                detail,
                est_rows: (*top_k as u64).min(dec.est_matching_rows),
                est_selectivity: dec.est_selectivity,
                est_cost: chosen_cost,
                actual_rows: None,
                actual_time_us: None,
                children,
            }
        }
        LogicalPlan::FullTextSearch {
            table,
            query_text,
            top_k,
            options,
            filter,
        } => {
            let (sel, filter_detail, reordered) = match filter {
                Some(pred) => {
                    let (ord_pred, changed) = reorder_and_conjuncts(pred, stats, oracle);
                    let s = estimate_expr_selectivity(&ord_pred, stats, oracle);
                    (s, Some(ord_pred.format_compact()), changed)
                }
                None => (1.0, None, false),
            };
            if reordered {
                extra_rules.push("cost_based_predicate_reorder".into());
            }
            let engine = if stats.fulltext_engine.is_empty() {
                "tantivy-split-v1"
            } else {
                stats.fulltext_engine.as_str()
            };
            let est_filtered = ((total_rows as f64) * sel).round() as u64;
            let est_rows = (*top_k as u64).min(est_filtered);
            let mut detail = format!(
                "table={table}, engine={engine}, q={query_text:?}, mode={:?}, top_k={top_k}",
                options.mode
            );
            if let Some(fd) = filter_detail {
                detail.push_str(&format!(", filter={fd}"));
            }
            let cost = 5.0 + (est_filtered as f64).ln_1p() * 2.5;
            PhysicalPlanNode {
                operator: "Bm25FullTextScan".into(),
                detail,
                est_rows,
                est_selectivity: sel,
                est_cost: round2(cost),
                actual_rows: None,
                actual_time_us: None,
                children: Vec::new(),
            }
        }
        LogicalPlan::HybridFuse {
            branches,
            rrf,
            time_decay,
            top_k,
        } => {
            let children: Vec<PhysicalPlanNode> = branches
                .iter()
                .map(|b| build_physical_node(b, stats, oracle, chosen_vec_strategy, extra_rules))
                .collect();
            let est_sel = children
                .iter()
                .map(|c| c.est_selectivity)
                .fold(1.0f64, f64::min);
            let max_child_rows = children.iter().map(|c| c.est_rows).max().unwrap_or(0);
            let est_rows = (*top_k as u64).min(max_child_rows);
            let child_cost: f64 = children.iter().map(|c| c.est_cost).sum();
            PhysicalPlanNode {
                operator: "HybridRrfFuse".into(),
                detail: format!(
                    "branches={}, top_k={top_k}, rrf_k={}, time_decay={}",
                    children.len(),
                    rrf.k,
                    time_decay.is_some()
                ),
                est_rows,
                est_selectivity: est_sel,
                est_cost: round2(child_cost + (*top_k as f64) * 0.25),
                actual_rows: None,
                actual_time_us: None,
                children,
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            let (ord_pred, reordered) = reorder_and_conjuncts(predicate, stats, oracle);
            if reordered {
                extra_rules.push("cost_based_predicate_reorder".into());
            }
            let sel = estimate_expr_selectivity(&ord_pred, stats, oracle);
            let est_rows = ((child.est_rows as f64) * sel).round() as u64;
            PhysicalPlanNode {
                operator: "ScalarFilterEval".into(),
                detail: format!("predicate={}", ord_pred.format_compact()),
                est_rows,
                est_selectivity: (child.est_selectivity * sel).clamp(0.0, 1.0),
                est_cost: round2(child.est_cost + (child.est_rows as f64) * 0.05),
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
        LogicalPlan::Sort { input, keys } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            let ks: Vec<String> = keys
                .iter()
                .map(|k| format!("{} {}", k.field, if k.descending { "DESC" } else { "ASC" }))
                .collect();
            let n = child.est_rows.max(1) as f64;
            let sort_cost = n * n.ln_1p() * 0.02;
            PhysicalPlanNode {
                operator: "TopNSort".into(),
                detail: format!("keys=[{}]", ks.join(", ")),
                est_rows: child.est_rows,
                est_selectivity: child.est_selectivity,
                est_cost: round2(child.est_cost + sort_cost),
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            metrics,
            unwind_list,
        } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            let est_groups = if group_by.is_empty() {
                1u64
            } else {
                let mut prod = 1.0f64;
                for g in group_by {
                    let ndv = stats.columns.get(g).map_or(16.0, ColumnStats::ndv).max(1.0);
                    prod *= ndv;
                }
                (prod.round() as u64).min(child.est_rows.max(1))
            };
            let ms: Vec<String> = metrics.iter().map(|m| m.output_name()).collect();
            PhysicalPlanNode {
                operator: "HashAggregate".into(),
                detail: format!(
                    "group_by=[{}], metrics=[{}], unwind={unwind_list}",
                    group_by.join(", "),
                    ms.join(", ")
                ),
                est_rows: est_groups,
                est_selectivity: child.est_selectivity,
                est_cost: round2(child.est_cost + (child.est_rows as f64) * 0.08),
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
        LogicalPlan::Project { input, columns } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            PhysicalPlanNode {
                operator: "Project".into(),
                detail: format!("columns=[{}]", columns.join(", ")),
                est_rows: child.est_rows,
                est_selectivity: child.est_selectivity,
                est_cost: round2(child.est_cost + (child.est_rows as f64) * 0.01),
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
        LogicalPlan::Limit {
            input,
            offset,
            limit,
        } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            let est_rows = child
                .est_rows
                .saturating_sub(*offset as u64)
                .min(*limit as u64);
            PhysicalPlanNode {
                operator: "Limit".into(),
                detail: format!("offset={offset}, limit={limit}"),
                est_rows,
                est_selectivity: child.est_selectivity,
                est_cost: child.est_cost,
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
        LogicalPlan::GraphExpand {
            input,
            max_hops,
            max_expanded_docs,
        } => {
            let child = build_physical_node(input, stats, oracle, chosen_vec_strategy, extra_rules);
            PhysicalPlanNode {
                operator: "GraphExpand".into(),
                detail: format!("hops={max_hops}, max_docs={max_expanded_docs}"),
                est_rows: child.est_rows.min(*max_expanded_docs as u64),
                est_selectivity: child.est_selectivity,
                est_cost: round2(child.est_cost + (*max_expanded_docs as f64) * 0.2),
                actual_rows: None,
                actual_time_us: None,
                children: vec![child],
            }
        }
    }
}

/// Appends an `Execution Summary` footer to `EXPLAIN ANALYZE` text output with Query/Fetch timings,
/// partition pruning, exact rerank counts, and Range IO bill.
pub fn format_explain_analyze_summary(profile: &QueryProfile) -> String {
    format!(
        "Execution Summary: total_us={}, prepare_phase_us={} (manifest={}, wal={}), query_phase_us={} (filter={}, bm25={}, vec_coarse={}, vec_part_io={}, vec_fastscan={}, rrf={}), fetch_phase_us={} (rerank_io={}, rerank_cpu={}, hydrate={}, snippet={}), partitions_probed={}, partitions_pruned={}, reranked_exact={}, range_gets={}, bytes_downloaded={}, cache_status={:?}\n",
        profile.total_us,
        profile.prepare_phase_us,
        profile.manifest_us,
        profile.wal_replay_us,
        profile.query_phase_us,
        profile.filter_us,
        profile.bm25_us,
        profile.vec_coarse_us,
        profile.vec_part_io_us,
        profile.vec_fastscan_us,
        profile.rrf_decay_us,
        profile.fetch_phase_us,
        profile.rerank_io_us,
        profile.rerank_cpu_us,
        profile.doc_hydrate_us,
        profile.snippet_us,
        profile.partitions_probed,
        profile.partitions_pruned,
        profile.reranked_exact,
        profile.range_gets,
        profile.bytes_downloaded,
        profile.cache_status,
    )
}

fn flatten_and<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            flatten_and(left, out);
            flatten_and(right, out);
        }
        other => out.push(other),
    }
}

fn extract_column_name(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Column { name } => Some(name.as_str()),
        Expr::Cast { expr: inner, .. } => extract_column_name(inner),
        _ => None,
    }
}

fn flip_cmp(op: BinaryOp) -> Option<BinaryOp> {
    match op {
        BinaryOp::Eq => Some(BinaryOp::Eq),
        BinaryOp::Ne => Some(BinaryOp::Ne),
        BinaryOp::Lt => Some(BinaryOp::Gt),
        BinaryOp::Lte => Some(BinaryOp::Gte),
        BinaryOp::Gt => Some(BinaryOp::Lt),
        BinaryOp::Gte => Some(BinaryOp::Lte),
        _ => None,
    }
}

fn extract_col_op_lit<'a>(
    left: &'a Expr,
    op: BinaryOp,
    right: &'a Expr,
) -> Option<(&'a str, BinaryOp, &'a ScalarValue)> {
    if let (Some(col), Expr::Literal { value }) = (extract_column_name(left), right) {
        return Some((col, op, value));
    }
    if let (Expr::Literal { value }, Some(col)) = (left, extract_column_name(right)) {
        if let Some(flipped) = flip_cmp(op) {
            return Some((col, flipped, value));
        }
    }
    None
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::layout::stats::ColumnStatsBuilder;

    #[test]
    fn known_unpartitioned_stats_do_not_estimate_an_ivf_leaf_count() {
        let mut stats = TableStats {
            total_rows: 99_000,
            vector_dim: 128,
            vector_engine: "ivf-rabitq-v1".into(),
            vector_nlist_known: true,
            ..Default::default()
        };
        let known = choose_vector_strategy(&stats, true, 0.2, 10);
        stats.vector_nlist_known = false;
        let missing = choose_vector_strategy(&stats, true, 0.2, 10);
        stats.vector_engine = "flat-sq8-v1".into();
        let flat = choose_vector_strategy(&stats, true, 0.2, 10);
        assert_eq!(known.pruned_scan_cost, flat.pruned_scan_cost);
        assert_ne!(known.pruned_scan_cost, missing.pruned_scan_cost);
    }

    #[test]
    fn test_cost_guided_strategy_across_low_medium_high_selectivity_and_and_reorder() {
        let mut cat_b = ColumnStatsBuilder::new().with_index_flags(true, false);
        let mut score_b = ColumnStatsBuilder::new().with_index_flags(false, true);
        let mut note_b = ColumnStatsBuilder::new().with_index_flags(false, false);

        for i in 0..50_000i64 {
            let cat = if i < 50 {
                "ultra_rare" // 0.1%
            } else if i < 2_550 {
                "medium_tier" // 5.0%
            } else if i < 42_550 {
                "common_tier" // 80.0%
            } else {
                "other"
            };
            cat_b.push_scalar(&ScalarValue::Utf8(cat.into()));
            score_b.push_scalar(&ScalarValue::I64(i % 1000));
            note_b.push_scalar(&ScalarValue::Utf8(format!("note_{}", i % 500)));
        }

        let mut stats = TableStats {
            namespace: "bench_50k".into(),
            total_rows: 50_000,
            segment_count: 1,
            vector_dim: 768,
            vector_engine: "ivf-rabitq-v1".into(),
            fulltext_engine: "tantivy-split-v1".into(),
            vector_nlist: 256,
            vector_nlist_known: true,
            has_lossless_vectors: true,
            is_cold: true,
            stats_source: "kcol_footer_hll_mcv".into(),
            columns: Default::default(),
        };
        stats.columns.insert("category".into(), cat_b.finish());
        stats.columns.insert("score".into(), score_b.finish());
        stats.columns.insert("note".into(), note_b.finish());

        // 0.1% -> ScalarIndexDirectRowRange
        let sel_low = estimate_expr_selectivity(
            &Expr::eq(
                Expr::col("category"),
                Expr::lit(ScalarValue::Utf8("ultra_rare".into())),
            ),
            &stats,
            &NoopStatsOracle,
        );
        assert!((sel_low - 0.001).abs() < 1e-4, "sel_low={sel_low}");
        let d_low = choose_vector_strategy(&stats, true, sel_low, 10);
        assert_eq!(
            d_low.strategy,
            VectorAccessStrategy::ScalarIndexDirectRowRange
        );

        // 5% -> PartitionBloomPrunedVectorScan
        let sel_med = estimate_expr_selectivity(
            &Expr::eq(
                Expr::col("category"),
                Expr::lit(ScalarValue::Utf8("medium_tier".into())),
            ),
            &stats,
            &NoopStatsOracle,
        );
        assert!((sel_med - 0.05).abs() < 1e-3, "sel_med={sel_med}");
        let d_med = choose_vector_strategy(&stats, true, sel_med, 10);
        assert_eq!(
            d_med.strategy,
            VectorAccessStrategy::PartitionBloomPrunedVectorScan
        );

        // 80% -> VectorFastScanLateMaterializedPostFilter
        let sel_high = estimate_expr_selectivity(
            &Expr::eq(
                Expr::col("category"),
                Expr::lit(ScalarValue::Utf8("common_tier".into())),
            ),
            &stats,
            &NoopStatsOracle,
        );
        assert!((sel_high - 0.80).abs() < 1e-3, "sel_high={sel_high}");
        let d_high = choose_vector_strategy(&stats, true, sel_high, 10);
        assert_eq!(
            d_high.strategy,
            VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter
        );

        // Multi-predicate AND reordering puts cheap selective Bitmap eq BEFORE expensive Regex!
        let bad_order = Expr::and(
            Expr::StringOp {
                expr: Box::new(Expr::col("note")),
                op: StringOpKind::Regex,
                pattern: "^note_1.*$".into(),
            },
            Expr::eq(
                Expr::col("category"),
                Expr::lit(ScalarValue::Utf8("ultra_rare".into())),
            ),
        );
        let (reordered_expr, changed) = reorder_and_conjuncts(&bad_order, &stats, &NoopStatsOracle);
        assert!(changed);
        assert!(
            reordered_expr.format_compact().starts_with("((category ="),
            "expected cheap selective category eq first, got {}",
            reordered_expr.format_compact()
        );
    }
}
