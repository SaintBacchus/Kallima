//! Stage 2 of the Slice 14 3-Stage Query Pipeline: **Logical Optimizer**.
//!
//! Pure AST-to-AST rewrite passes preserving strict SQL Kleene Three-Valued Logic (`NULL` safety):
//! 1. **Constant Folding** (arithmetic, comparisons, Kleene `AND`/`OR`/`NOT`, `IS [NOT] NULL`)
//! 2. **`IN`-List Normalization** (canonical sort + dedup, empty -> `false`/`true`, singleton -> `Eq`/`Ne`)
//! 3. **Dead-Branch Elimination** (`WHERE false` / `WHERE NULL` -> `LogicalPlan::Empty`, `WHERE true` stripped)
//! 4. **Predicate Pushdown** (merge stacked `Filter`, push down into `Scan`/`VectorSearch`/`FullTextSearch`)
//! 5. **Projection Pruning** (compute exact minimal column set and push down into `Scan.projection`)

use std::collections::BTreeSet;

use crate::dtype::ScalarValue;
use crate::plan::expr::{eval_expr_scalar, BinaryOp, Expr, UnaryOp};
use crate::plan::logical::LogicalPlan;

/// Output of Stage 2 [`LogicalOptimizer`].
#[derive(Debug, Clone)]
pub struct OptimizedPlan {
    pub plan: LogicalPlan,
    pub applied_rules: Vec<String>,
}

/// Pure-Rust rule-based logical optimizer.
pub struct LogicalOptimizer;

impl LogicalOptimizer {
    pub fn optimize(plan: LogicalPlan) -> OptimizedPlan {
        let mut rules: BTreeSet<&'static str> = BTreeSet::new();

        // Pass 1: expression simplification (constant folding + IN-list normalization)
        let p1 = rewrite_plan_exprs(plan, &mut rules);
        // Pass 2: predicate pushdown & stacked filter merge
        let p2 = pushdown_predicates(p1, &mut rules);
        // Pass 3: dead-branch elimination (AND false / WHERE false / WHERE NULL -> Empty)
        let p3 = eliminate_dead_branches(p2, &mut rules);
        // Pass 4: projection pruning down into Scan
        let p4 = prune_projections(p3, None, &mut rules);

        OptimizedPlan {
            plan: p4,
            applied_rules: rules.into_iter().map(str::to_string).collect(),
        }
    }

    /// Simplifies a standalone [`Expr`] using constant folding and `IN`-list normalization.
    pub fn simplify_expr(expr: Expr) -> (Expr, Vec<String>) {
        let mut rules: BTreeSet<&'static str> = BTreeSet::new();
        let out = simplify_expr_inner(expr, &mut rules);
        (out, rules.into_iter().map(str::to_string).collect())
    }
}

fn rewrite_plan_exprs(plan: LogicalPlan, rules: &mut BTreeSet<&'static str>) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan {
            table,
            snapshot,
            projection,
            filter,
            limit,
        } => LogicalPlan::Scan {
            table,
            snapshot,
            projection,
            filter: filter.map(|f| simplify_expr_inner(f, rules)),
            limit,
        },
        LogicalPlan::VectorSpace {
            name,
            weight,
            input,
        } => LogicalPlan::VectorSpace {
            name,
            weight,
            input: Box::new(rewrite_plan_exprs(*input, rules)),
        },
        LogicalPlan::VectorSearch {
            table,
            query_vector,
            top_k,
            metric,
            filter,
            rerank_exact,
        } => LogicalPlan::VectorSearch {
            table,
            query_vector,
            top_k,
            metric,
            filter: filter.map(|f| simplify_expr_inner(f, rules)),
            rerank_exact,
        },
        LogicalPlan::FullTextSearch {
            table,
            query_text,
            top_k,
            options,
            filter,
        } => LogicalPlan::FullTextSearch {
            table,
            query_text,
            top_k,
            options,
            filter: filter.map(|f| simplify_expr_inner(f, rules)),
        },
        LogicalPlan::GraphExpand {
            input,
            max_hops,
            max_expanded_docs,
        } => LogicalPlan::GraphExpand {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            max_hops,
            max_expanded_docs,
        },
        LogicalPlan::HybridFuse {
            branches,
            rrf,
            time_decay,
            top_k,
        } => LogicalPlan::HybridFuse {
            branches: branches
                .into_iter()
                .map(|b| rewrite_plan_exprs(b, rules))
                .collect(),
            rrf,
            time_decay,
            top_k,
        },
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            predicate: simplify_expr_inner(predicate, rules),
        },
        LogicalPlan::Sort { input, keys } => LogicalPlan::Sort {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            keys,
        },
        LogicalPlan::Aggregate {
            input,
            group_by,
            metrics,
            unwind_list,
        } => LogicalPlan::Aggregate {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            group_by,
            metrics,
            unwind_list,
        },
        LogicalPlan::Project { input, columns } => LogicalPlan::Project {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            columns,
        },
        LogicalPlan::Limit {
            input,
            offset,
            limit,
        } => LogicalPlan::Limit {
            input: Box::new(rewrite_plan_exprs(*input, rules)),
            offset,
            limit,
        },
        LogicalPlan::Empty { reason } => LogicalPlan::Empty { reason },
    }
}

fn simplify_expr_inner(expr: Expr, rules: &mut BTreeSet<&'static str>) -> Expr {
    match expr {
        Expr::Column { .. } | Expr::Literal { .. } => expr,
        Expr::Unary { op, expr } => {
            let inner = simplify_expr_inner(*expr, rules);
            if let Expr::Literal { value } = &inner {
                if let Ok(folded) = eval_expr_scalar(
                    &Expr::Unary {
                        op,
                        expr: Box::new(Expr::lit(value.clone())),
                    },
                    &|_| ScalarValue::Null,
                ) {
                    rules.insert("constant_folding");
                    return Expr::lit(folded);
                }
            }
            // Double negation `NOT (NOT x)` when x is boolean-valued stays safe under Kleene:
            // NOT(NOT(True))=True, NOT(NOT(False))=False, NOT(NOT(Null))=Null!
            if op == UnaryOp::Not {
                if let Expr::Unary {
                    op: UnaryOp::Not,
                    expr: inner2,
                } = inner
                {
                    rules.insert("constant_folding");
                    return *inner2;
                }
            }
            Expr::Unary {
                op,
                expr: Box::new(inner),
            }
        }
        Expr::Binary { left, op, right } => {
            let l = simplify_expr_inner(*left, rules);
            let r = simplify_expr_inner(*right, rules);

            // Both literals -> evaluate directly via Kleene-safe scalar evaluator.
            if matches!((&l, &r), (Expr::Literal { .. }, Expr::Literal { .. })) {
                let candidate = Expr::Binary {
                    left: Box::new(l.clone()),
                    op,
                    right: Box::new(r.clone()),
                };
                if let Ok(folded) = eval_expr_scalar(&candidate, &|_| ScalarValue::Null) {
                    rules.insert("constant_folding");
                    return Expr::lit(folded);
                }
            }

            // Kleene three-valued short-circuit simplifications for AND / OR.
            match op {
                BinaryOp::And => {
                    if matches!(
                        &l,
                        Expr::Literal {
                            value: ScalarValue::Bool(false)
                        }
                    ) || matches!(
                        &r,
                        Expr::Literal {
                            value: ScalarValue::Bool(false)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return Expr::lit(ScalarValue::Bool(false));
                    }
                    if matches!(
                        &l,
                        Expr::Literal {
                            value: ScalarValue::Bool(true)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return r;
                    }
                    if matches!(
                        &r,
                        Expr::Literal {
                            value: ScalarValue::Bool(true)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return l;
                    }
                }
                BinaryOp::Or => {
                    if matches!(
                        &l,
                        Expr::Literal {
                            value: ScalarValue::Bool(true)
                        }
                    ) || matches!(
                        &r,
                        Expr::Literal {
                            value: ScalarValue::Bool(true)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return Expr::lit(ScalarValue::Bool(true));
                    }
                    if matches!(
                        &l,
                        Expr::Literal {
                            value: ScalarValue::Bool(false)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return r;
                    }
                    if matches!(
                        &r,
                        Expr::Literal {
                            value: ScalarValue::Bool(false)
                        }
                    ) {
                        rules.insert("constant_folding");
                        return l;
                    }
                }
                _ => {}
            }

            Expr::Binary {
                left: Box::new(l),
                op,
                right: Box::new(r),
            }
        }
        Expr::InList {
            expr,
            mut list,
            negated,
        } => {
            let inner = simplify_expr_inner(*expr, rules);
            let orig_len = list.len();
            // Sort canonically and deduplicate.
            list.sort_by(|a, b| a.cmp_canonical(b, false, false));
            list.dedup_by(|a, b| a.cmp_canonical(b, false, false) == std::cmp::Ordering::Equal);
            if list.len() != orig_len {
                rules.insert("in_list_normalization");
            }
            if list.is_empty() {
                rules.insert("in_list_normalization");
                return Expr::lit(ScalarValue::Bool(negated));
            }
            if list.len() == 1 && !list[0].is_null() {
                rules.insert("in_list_normalization");
                let single = list.remove(0);
                return if negated {
                    Expr::ne(inner, Expr::lit(single))
                } else {
                    Expr::eq(inner, Expr::lit(single))
                };
            }
            if matches!(&inner, Expr::Literal { .. }) {
                let candidate = Expr::InList {
                    expr: Box::new(inner.clone()),
                    list: list.clone(),
                    negated,
                };
                if let Ok(folded) = eval_expr_scalar(&candidate, &|_| ScalarValue::Null) {
                    rules.insert("constant_folding");
                    return Expr::lit(folded);
                }
            }
            Expr::InList {
                expr: Box::new(inner),
                list,
                negated,
            }
        }
        Expr::StringOp { expr, op, pattern } => {
            let inner = simplify_expr_inner(*expr, rules);
            if matches!(&inner, Expr::Literal { .. }) {
                let candidate = Expr::StringOp {
                    expr: Box::new(inner.clone()),
                    op,
                    pattern: pattern.clone(),
                };
                if let Ok(folded) = eval_expr_scalar(&candidate, &|_| ScalarValue::Null) {
                    rules.insert("constant_folding");
                    return Expr::lit(folded);
                }
            }
            Expr::StringOp {
                expr: Box::new(inner),
                op,
                pattern,
            }
        }
        Expr::ListOp { expr, op, values } => {
            let inner = simplify_expr_inner(*expr, rules);
            Expr::ListOp {
                expr: Box::new(inner),
                op,
                values,
            }
        }
        Expr::Cast { expr, target } => {
            let inner = simplify_expr_inner(*expr, rules);
            if let Expr::Literal { value } = &inner {
                if let Ok(casted) = value.cast_to(&target) {
                    rules.insert("constant_folding");
                    return Expr::lit(casted);
                }
            }
            Expr::Cast {
                expr: Box::new(inner),
                target,
            }
        }
    }
}

fn combine_opt_filters(
    existing: Option<Expr>,
    extra: Expr,
    rules: &mut BTreeSet<&'static str>,
) -> Expr {
    match existing {
        Some(prev) => simplify_expr_inner(Expr::and(prev, extra), rules),
        None => simplify_expr_inner(extra, rules),
    }
}

fn pushdown_predicates(plan: LogicalPlan, rules: &mut BTreeSet<&'static str>) -> LogicalPlan {
    match plan {
        LogicalPlan::Filter { input, predicate } => {
            let child = pushdown_predicates(*input, rules);
            match child {
                LogicalPlan::Filter {
                    input: inner,
                    predicate: inner_pred,
                } => {
                    rules.insert("predicate_pushdown");
                    let merged = simplify_expr_inner(Expr::and(inner_pred, predicate), rules);
                    pushdown_predicates(
                        LogicalPlan::Filter {
                            input: inner,
                            predicate: merged,
                        },
                        rules,
                    )
                }
                LogicalPlan::Scan {
                    table,
                    snapshot,
                    projection,
                    filter,
                    limit,
                } => {
                    // Only push below Scan if Scan does not already apply a Limit that would change semantics!
                    if limit.is_none() {
                        rules.insert("predicate_pushdown");
                        let combined = combine_opt_filters(filter, predicate, rules);
                        LogicalPlan::Scan {
                            table,
                            snapshot,
                            projection,
                            filter: Some(combined),
                            limit: None,
                        }
                    } else {
                        LogicalPlan::Filter {
                            input: Box::new(LogicalPlan::Scan {
                                table,
                                snapshot,
                                projection,
                                filter,
                                limit,
                            }),
                            predicate,
                        }
                    }
                }
                LogicalPlan::Sort {
                    input: sort_in,
                    keys,
                } => {
                    // Filter commutes cleanly below Sort (reduces rows to sort!).
                    rules.insert("predicate_pushdown");
                    let pushed = pushdown_predicates(
                        LogicalPlan::Filter {
                            input: sort_in,
                            predicate,
                        },
                        rules,
                    );
                    LogicalPlan::Sort {
                        input: Box::new(pushed),
                        keys,
                    }
                }
                other => LogicalPlan::Filter {
                    input: Box::new(other),
                    predicate,
                },
            }
        }
        LogicalPlan::Sort { input, keys } => LogicalPlan::Sort {
            input: Box::new(pushdown_predicates(*input, rules)),
            keys,
        },
        LogicalPlan::Aggregate {
            input,
            group_by,
            metrics,
            unwind_list,
        } => LogicalPlan::Aggregate {
            input: Box::new(pushdown_predicates(*input, rules)),
            group_by,
            metrics,
            unwind_list,
        },
        LogicalPlan::Project { input, columns } => LogicalPlan::Project {
            input: Box::new(pushdown_predicates(*input, rules)),
            columns,
        },
        LogicalPlan::Limit {
            input,
            offset,
            limit,
        } => LogicalPlan::Limit {
            input: Box::new(pushdown_predicates(*input, rules)),
            offset,
            limit,
        },
        LogicalPlan::GraphExpand {
            input,
            max_hops,
            max_expanded_docs,
        } => LogicalPlan::GraphExpand {
            input: Box::new(pushdown_predicates(*input, rules)),
            max_hops,
            max_expanded_docs,
        },
        LogicalPlan::HybridFuse {
            branches,
            rrf,
            time_decay,
            top_k,
        } => LogicalPlan::HybridFuse {
            branches: branches
                .into_iter()
                .map(|b| pushdown_predicates(b, rules))
                .collect(),
            rrf,
            time_decay,
            top_k,
        },
        other => other,
    }
}

#[inline]
fn is_always_false_predicate(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Literal {
            value: ScalarValue::Bool(false) | ScalarValue::Null
        }
    )
}

#[inline]
fn is_always_true_predicate(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Literal {
            value: ScalarValue::Bool(true)
        }
    )
}

fn eliminate_dead_branches(plan: LogicalPlan, rules: &mut BTreeSet<&'static str>) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan {
            table,
            snapshot,
            projection,
            filter,
            limit,
        } => {
            if limit == Some(0) {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "limit=0".into(),
                };
            }
            let cleaned_filter = match filter {
                Some(ref f) if is_always_false_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    return LogicalPlan::Empty {
                        reason: "predicate folded to false/null".into(),
                    };
                }
                Some(ref f) if is_always_true_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    None
                }
                other => other,
            };
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
                filter: cleaned_filter,
                limit,
            }
        }
        LogicalPlan::VectorSpace {
            name,
            weight,
            input,
        } => {
            let child = eliminate_dead_branches(*input, rules);
            if matches!(child, LogicalPlan::Empty { .. }) {
                return child;
            }
            LogicalPlan::VectorSpace {
                name,
                weight,
                input: Box::new(child),
            }
        }
        LogicalPlan::VectorSearch {
            table,
            query_vector,
            top_k,
            metric,
            filter,
            rerank_exact,
        } => {
            if top_k == 0 {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "top_k=0".into(),
                };
            }
            let cleaned_filter = match filter {
                Some(ref f) if is_always_false_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    return LogicalPlan::Empty {
                        reason: "vector filter folded to false/null".into(),
                    };
                }
                Some(ref f) if is_always_true_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    None
                }
                other => other,
            };
            LogicalPlan::VectorSearch {
                table,
                query_vector,
                top_k,
                metric,
                filter: cleaned_filter,
                rerank_exact,
            }
        }
        LogicalPlan::FullTextSearch {
            table,
            query_text,
            top_k,
            options,
            filter,
        } => {
            if top_k == 0 {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "top_k=0".into(),
                };
            }
            let cleaned_filter = match filter {
                Some(ref f) if is_always_false_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    return LogicalPlan::Empty {
                        reason: "fulltext filter folded to false/null".into(),
                    };
                }
                Some(ref f) if is_always_true_predicate(f) => {
                    rules.insert("dead_branch_elimination");
                    None
                }
                other => other,
            };
            LogicalPlan::FullTextSearch {
                table,
                query_text,
                top_k,
                options,
                filter: cleaned_filter,
            }
        }
        LogicalPlan::HybridFuse {
            branches,
            rrf,
            time_decay,
            top_k,
        } => {
            if top_k == 0 {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "hybrid top_k=0".into(),
                };
            }
            let mut live_branches = Vec::with_capacity(branches.len());
            for b in branches {
                let opt = eliminate_dead_branches(b, rules);
                if !matches!(opt, LogicalPlan::Empty { .. }) {
                    live_branches.push(opt);
                }
            }
            if live_branches.is_empty() {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "all hybrid branches eliminated".into(),
                };
            }
            LogicalPlan::HybridFuse {
                branches: live_branches,
                rrf,
                time_decay,
                top_k,
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            if is_always_false_predicate(&predicate) {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "filter folded to false/null".into(),
                };
            }
            let opt_in = eliminate_dead_branches(*input, rules);
            if matches!(opt_in, LogicalPlan::Empty { .. }) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            if is_always_true_predicate(&predicate) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::Filter {
                input: Box::new(opt_in),
                predicate,
            }
        }
        LogicalPlan::Sort { input, keys } => {
            let opt_in = eliminate_dead_branches(*input, rules);
            if matches!(opt_in, LogicalPlan::Empty { .. }) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::Sort {
                input: Box::new(opt_in),
                keys,
            }
        }
        LogicalPlan::Project { input, columns } => {
            let opt_in = eliminate_dead_branches(*input, rules);
            if matches!(opt_in, LogicalPlan::Empty { .. }) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::Project {
                input: Box::new(opt_in),
                columns,
            }
        }
        LogicalPlan::Limit {
            input,
            offset,
            limit,
        } => {
            if limit == 0 {
                rules.insert("dead_branch_elimination");
                return LogicalPlan::Empty {
                    reason: "limit=0".into(),
                };
            }
            let opt_in = eliminate_dead_branches(*input, rules);
            if matches!(opt_in, LogicalPlan::Empty { .. }) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::Limit {
                input: Box::new(opt_in),
                offset,
                limit,
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            metrics,
            unwind_list,
        } => {
            let opt_in = eliminate_dead_branches(*input, rules);
            // Note: grouped Aggregate on Empty produces 0 rows; ungrouped COUNT(*) produces 1 row (0),
            // so only short-circuit grouped aggregates on Empty.
            if matches!(opt_in, LogicalPlan::Empty { .. }) && !group_by.is_empty() {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::Aggregate {
                input: Box::new(opt_in),
                group_by,
                metrics,
                unwind_list,
            }
        }
        LogicalPlan::GraphExpand {
            input,
            max_hops,
            max_expanded_docs,
        } => {
            let opt_in = eliminate_dead_branches(*input, rules);
            if matches!(opt_in, LogicalPlan::Empty { .. }) {
                rules.insert("dead_branch_elimination");
                return opt_in;
            }
            LogicalPlan::GraphExpand {
                input: Box::new(opt_in),
                max_hops,
                max_expanded_docs,
            }
        }
        LogicalPlan::Empty { reason } => LogicalPlan::Empty { reason },
    }
}

fn prune_projections(
    plan: LogicalPlan,
    required: Option<BTreeSet<String>>,
    rules: &mut BTreeSet<&'static str>,
) -> LogicalPlan {
    match plan {
        LogicalPlan::Project { input, columns } => {
            let mut req: BTreeSet<String> = columns.iter().cloned().collect();
            if let Some(outer) = required {
                req.retain(|c| outer.contains(c));
            }
            let child = prune_projections(*input, Some(req), rules);
            LogicalPlan::Project {
                input: Box::new(child),
                columns,
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            let next_req = required.map(|mut req| {
                predicate.referenced_columns(&mut req);
                req
            });
            LogicalPlan::Filter {
                input: Box::new(prune_projections(*input, next_req, rules)),
                predicate,
            }
        }
        LogicalPlan::Sort { input, keys } => {
            let next_req = required.map(|mut req| {
                for k in &keys {
                    req.insert(k.field.clone());
                }
                req
            });
            LogicalPlan::Sort {
                input: Box::new(prune_projections(*input, next_req, rules)),
                keys,
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            metrics,
            unwind_list,
        } => {
            let mut req = BTreeSet::new();
            for g in &group_by {
                req.insert(g.clone());
            }
            for m in &metrics {
                if let Some(ref f) = m.field {
                    req.insert(f.clone());
                }
            }
            LogicalPlan::Aggregate {
                input: Box::new(prune_projections(*input, Some(req), rules)),
                group_by,
                metrics,
                unwind_list,
            }
        }
        LogicalPlan::Limit {
            input,
            offset,
            limit,
        } => LogicalPlan::Limit {
            input: Box::new(prune_projections(*input, required, rules)),
            offset,
            limit,
        },
        LogicalPlan::Scan {
            table,
            snapshot,
            projection,
            filter,
            limit,
        } => {
            let new_proj = match (projection, required) {
                (None, Some(mut req)) => {
                    if let Some(ref f) = filter {
                        f.referenced_columns(&mut req);
                    }
                    if !req.is_empty() {
                        rules.insert("projection_pruning");
                        Some(req.into_iter().collect())
                    } else {
                        None
                    }
                }
                (Some(existing), Some(mut req)) => {
                    if let Some(ref f) = filter {
                        f.referenced_columns(&mut req);
                    }
                    let pruned: Vec<String> = existing
                        .iter()
                        .filter(|c| req.contains(*c))
                        .cloned()
                        .collect();
                    if pruned.len() < existing.len() && !pruned.is_empty() {
                        rules.insert("projection_pruning");
                        Some(pruned)
                    } else {
                        Some(existing)
                    }
                }
                (existing, None) => existing,
            };
            LogicalPlan::Scan {
                table,
                snapshot,
                projection: new_proj,
                filter,
                limit,
            }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::TableId;

    #[test]
    fn test_optimizer_folds_constants_dedups_in_list_pushes_predicates_and_eliminates_dead() {
        // 1. Constant folding + dead branch elimination: (1 + 2 > 10) AND category = 'a' -> Empty!
        let dead = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Scan {
                table: TableId::from_namespace("docs"),
                snapshot: None,
                projection: None,
                filter: None,
                limit: None,
            }),
            predicate: Expr::and(
                Expr::gt(
                    Expr::binary(
                        Expr::lit(ScalarValue::I64(1)),
                        BinaryOp::Add,
                        Expr::lit(ScalarValue::I64(2)),
                    ),
                    Expr::lit(ScalarValue::I64(10)),
                ),
                Expr::eq(
                    Expr::col("category"),
                    Expr::lit(ScalarValue::Utf8("a".into())),
                ),
            ),
        };
        let opt_dead = LogicalOptimizer::optimize(dead);
        assert!(matches!(opt_dead.plan, LogicalPlan::Empty { .. }));
        assert!(opt_dead
            .applied_rules
            .iter()
            .any(|r| r == "constant_folding"));
        assert!(opt_dead
            .applied_rules
            .iter()
            .any(|r| r == "dead_branch_elimination"));

        // 2. IN-list dedup + singleton collapse + predicate pushdown + projection pruning!
        let plan = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(LogicalPlan::Scan {
                    table: TableId::from_namespace("docs"),
                    snapshot: None,
                    projection: None,
                    filter: None,
                    limit: None,
                }),
                predicate: Expr::InList {
                    expr: Box::new(Expr::col("tier")),
                    list: vec![
                        ScalarValue::Utf8("vip".into()),
                        ScalarValue::Utf8("vip".into()),
                    ],
                    negated: false,
                },
            }),
            columns: vec!["title".into()],
        };
        let opt = LogicalOptimizer::optimize(plan);
        assert!(opt
            .applied_rules
            .iter()
            .any(|r| r == "in_list_normalization"));
        assert!(opt.applied_rules.iter().any(|r| r == "predicate_pushdown"));
        assert!(opt.applied_rules.iter().any(|r| r == "projection_pruning"));
        match opt.plan {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::Scan {
                    projection, filter, ..
                } => {
                    assert_eq!(
                        projection,
                        Some(vec!["tier".to_string(), "title".to_string()])
                    );
                    assert!(matches!(
                        filter,
                        Some(Expr::Binary {
                            op: BinaryOp::Eq,
                            ..
                        })
                    ));
                }
                other => panic!("expected pushed Scan, got {other:?}"),
            },
            other => panic!("expected Project, got {other:?}"),
        }
    }
}
