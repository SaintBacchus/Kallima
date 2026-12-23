//! Stage 1 of the Slice 14 3-Stage Query Pipeline: **Binder**.
//!
//! Resolves column names (emitting DuckDB-style `"Did you mean '...'?"` on typo in strict mode or
//! on fixed-schema `__sys_*` virtual tables), validates types against optional [`NamespaceSchema`],
//! inserts explicit [`Expr::Cast`] nodes via [`DType::common_supertype`], and records read-time
//! schema default projections.

use std::collections::BTreeMap;

use crate::dtype::{common_supertype, DType, ScalarValue};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::plan::expr::{BinaryOp, Expr, StringOpKind, UnaryOp};
use crate::plan::logical::{AggMetric, LogicalPlan, SortKey};
use crate::schema::{FieldType, NamespaceSchema, SchemaMode};
use crate::storage::layout::stats::TableStats;

/// Built-in document columns present on every Kallima namespace.
const BUILTIN_COLUMNS: [(&str, DType); 19] = [
    ("id", DType::Utf8),
    ("_id", DType::Utf8),
    ("text", DType::Utf8),
    ("_text", DType::Utf8),
    ("created_at_ms", DType::I64),
    ("_created_at_ms", DType::I64),
    ("updated_at_ms", DType::I64),
    ("_updated_at_ms", DType::I64),
    ("expires_at_ms", DType::I64),
    ("_expires_at_ms", DType::I64),
    ("valid_from_ms", DType::I64),
    ("_valid_from_ms", DType::I64),
    ("valid_until_ms", DType::I64),
    ("_valid_until_ms", DType::I64),
    ("superseded_by", DType::Utf8),
    ("_superseded_by", DType::Utf8),
    ("access_count", DType::I64),
    ("last_accessed_at_ms", DType::I64),
    ("importance", DType::F64),
];

/// Catalog & schema metadata supplied to Stage 1 [`Binder`].
#[derive(Debug, Clone, Default)]
pub struct CatalogContext {
    pub namespace: String,
    pub schema: Option<NamespaceSchema>,
    pub column_types: BTreeMap<String, DType>,
    /// When `true` (`SchemaMode::Strict` or `__sys_*` virtual tables), unknown column references
    /// fail fast with `KLM-1001` + `"Did you mean '...'?"`.
    pub strict_columns: bool,
}

impl CatalogContext {
    /// Builds a [`CatalogContext`] for a regular namespace from optional [`NamespaceSchema`] and [`TableStats`].
    pub fn from_namespace(
        namespace: impl Into<String>,
        schema: Option<NamespaceSchema>,
        stats: Option<&TableStats>,
    ) -> Self {
        let mut column_types = BTreeMap::new();
        for (name, dt) in BUILTIN_COLUMNS {
            column_types.insert(name.to_string(), dt);
        }
        if let Some(st) = stats {
            for (col, cs) in &st.columns {
                let inferred = cs
                    .mcv
                    .first()
                    .map(|e| e.value.dtype())
                    .or_else(|| cs.min_value.as_ref().map(ScalarValue::dtype))
                    .unwrap_or(DType::Utf8);
                column_types.entry(col.clone()).or_insert(inferred);
            }
        }
        let mut strict_columns = false;
        if let Some(ref ns_schema) = schema {
            strict_columns = ns_schema.mode == SchemaMode::Strict;
            for (name, spec) in &ns_schema.fields {
                column_types.insert(name.clone(), field_type_to_dtype(spec.field_type));
            }
        }
        Self {
            namespace: namespace.into(),
            schema,
            column_types,
            strict_columns,
        }
    }

    /// Builds a strict [`CatalogContext`] for a fixed-schema `__sys_*` virtual table.
    pub fn from_fixed_schema(namespace: impl Into<String>, columns: &[(String, DType)]) -> Self {
        let mut column_types = BTreeMap::new();
        for (name, dt) in columns {
            column_types.insert(name.clone(), dt.clone());
        }
        Self {
            namespace: namespace.into(),
            schema: None,
            column_types,
            strict_columns: true,
        }
    }

    /// Enables strict unknown-column rejection with `"Did you mean '...'?"` hints.
    pub fn with_strict_columns(mut self, strict: bool) -> Self {
        self.strict_columns = strict;
        self
    }

    fn known_column_names(&self) -> Vec<&str> {
        self.column_types.keys().map(String::as_str).collect()
    }
}

/// Output of Stage 1 [`Binder`].
#[derive(Debug, Clone)]
pub struct BoundPlan {
    pub plan: LogicalPlan,
    pub inserted_casts: usize,
    pub default_projections: BTreeMap<String, ScalarValue>,
    pub resolved_columns: BTreeMap<String, DType>,
}

/// Stage 1 Binder: resolves column names, validates types, inserts safe widening casts, and
/// surfaces schema default-value projections.
pub struct Binder;

impl Binder {
    pub fn bind(plan: LogicalPlan, ctx: &CatalogContext) -> Result<BoundPlan> {
        let mut state = BindState {
            ctx,
            inserted_casts: 0,
            resolved_columns: BTreeMap::new(),
        };
        let bound = state.bind_plan(plan)?;

        let mut default_projections = BTreeMap::new();
        if let Some(ref schema) = ctx.schema {
            for (name, spec) in &schema.fields {
                if let Some(ref def) = spec.default_value {
                    default_projections.insert(name.clone(), ScalarValue::from_attr(def));
                }
            }
        }

        Ok(BoundPlan {
            plan: bound,
            inserted_casts: state.inserted_casts,
            default_projections,
            resolved_columns: state.resolved_columns,
        })
    }
}

struct BindState<'a> {
    ctx: &'a CatalogContext,
    inserted_casts: usize,
    resolved_columns: BTreeMap<String, DType>,
}

impl<'a> BindState<'a> {
    fn resolve_column(&mut self, name: &str) -> Result<Option<DType>> {
        if name.trim().is_empty() {
            return Err(KallimaError::InvalidArgument(
                "column name cannot be empty".into(),
            ));
        }
        if let Some(dt) = self.ctx.column_types.get(name) {
            self.resolved_columns.insert(name.to_string(), dt.clone());
            return Ok(Some(dt.clone()));
        }
        if self.ctx.strict_columns {
            let hint = format_did_you_mean(name, self.ctx.known_column_names());
            return Err(KallimaError::InvalidArgument(format!(
                "unknown column '{name}' in '{}'{}",
                self.ctx.namespace, hint
            )));
        }
        Ok(None)
    }

    fn bind_plan(&mut self, plan: LogicalPlan) -> Result<LogicalPlan> {
        match plan {
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
                filter,
                limit,
            } => {
                if let Some(ref cols) = projection {
                    for c in cols {
                        let _ = self.resolve_column(c)?;
                    }
                }
                let bound_filter = match filter {
                    Some(f) => Some(self.bind_expr(f)?.0),
                    None => None,
                };
                Ok(LogicalPlan::Scan {
                    table,
                    snapshot,
                    projection,
                    filter: bound_filter,
                    limit,
                })
            }
            LogicalPlan::VectorSpace {
                name,
                weight,
                input,
            } => Ok(LogicalPlan::VectorSpace {
                name,
                weight,
                input: Box::new(self.bind_plan(*input)?),
            }),
            LogicalPlan::VectorSearch {
                table,
                query_vector,
                top_k,
                metric,
                filter,
                rerank_exact,
            } => {
                let bound_filter = match filter {
                    Some(f) => Some(self.bind_expr(f)?.0),
                    None => None,
                };
                Ok(LogicalPlan::VectorSearch {
                    table,
                    query_vector,
                    top_k,
                    metric,
                    filter: bound_filter,
                    rerank_exact,
                })
            }
            LogicalPlan::FullTextSearch {
                table,
                query_text,
                top_k,
                options,
                filter,
            } => {
                let bound_filter = match filter {
                    Some(f) => Some(self.bind_expr(f)?.0),
                    None => None,
                };
                Ok(LogicalPlan::FullTextSearch {
                    table,
                    query_text,
                    top_k,
                    options,
                    filter: bound_filter,
                })
            }
            LogicalPlan::GraphExpand {
                input,
                max_hops,
                max_expanded_docs,
            } => Ok(LogicalPlan::GraphExpand {
                input: Box::new(self.bind_plan(*input)?),
                max_hops,
                max_expanded_docs,
            }),
            LogicalPlan::HybridFuse {
                branches,
                rrf,
                time_decay,
                top_k,
            } => {
                let mut bound_branches = Vec::with_capacity(branches.len());
                for b in branches {
                    bound_branches.push(self.bind_plan(b)?);
                }
                Ok(LogicalPlan::HybridFuse {
                    branches: bound_branches,
                    rrf,
                    time_decay,
                    top_k,
                })
            }
            LogicalPlan::Filter { input, predicate } => {
                let bound_in = self.bind_plan(*input)?;
                let (bound_pred, _) = self.bind_expr(predicate)?;
                Ok(LogicalPlan::Filter {
                    input: Box::new(bound_in),
                    predicate: bound_pred,
                })
            }
            LogicalPlan::Sort { input, keys } => {
                let bound_in = self.bind_plan(*input)?;
                for k in &keys {
                    let _ = self.resolve_sort_key(k)?;
                }
                Ok(LogicalPlan::Sort {
                    input: Box::new(bound_in),
                    keys,
                })
            }
            LogicalPlan::Aggregate {
                input,
                group_by,
                metrics,
                unwind_list,
            } => {
                let bound_in = self.bind_plan(*input)?;
                for g in &group_by {
                    let _ = self.resolve_column(g)?;
                }
                for m in &metrics {
                    self.validate_metric(m)?;
                }
                Ok(LogicalPlan::Aggregate {
                    input: Box::new(bound_in),
                    group_by,
                    metrics,
                    unwind_list,
                })
            }
            LogicalPlan::Project { input, columns } => {
                let bound_in = self.bind_plan(*input)?;
                for c in &columns {
                    let _ = self.resolve_column(c)?;
                }
                Ok(LogicalPlan::Project {
                    input: Box::new(bound_in),
                    columns,
                })
            }
            LogicalPlan::Limit {
                input,
                offset,
                limit,
            } => Ok(LogicalPlan::Limit {
                input: Box::new(self.bind_plan(*input)?),
                offset,
                limit,
            }),
            LogicalPlan::Empty { reason } => Ok(LogicalPlan::Empty { reason }),
        }
    }

    fn resolve_sort_key(&mut self, key: &SortKey) -> Result<Option<DType>> {
        self.resolve_column(&key.field)
    }

    fn validate_metric(&mut self, metric: &AggMetric) -> Result<()> {
        if let Some(ref field) = metric.field {
            let _ = self.resolve_column(field)?;
        }
        Ok(())
    }

    fn bind_expr(&mut self, expr: Expr) -> Result<(Expr, Option<DType>)> {
        match expr {
            Expr::Column { name } => {
                let dt = self.resolve_column(&name)?;
                Ok((Expr::Column { name }, dt))
            }
            Expr::Literal { value } => {
                let dt = value.dtype();
                Ok((Expr::Literal { value }, Some(dt)))
            }
            Expr::Unary { op, expr } => {
                let (inner, inner_dt) = self.bind_expr(*expr)?;
                let out_dt = match op {
                    UnaryOp::Not | UnaryOp::IsNull | UnaryOp::IsNotNull => Some(DType::Bool),
                    UnaryOp::Neg => inner_dt,
                };
                Ok((
                    Expr::Unary {
                        op,
                        expr: Box::new(inner),
                    },
                    out_dt,
                ))
            }
            Expr::Binary { left, op, right } => {
                let (mut l, l_dt) = self.bind_expr(*left)?;
                let (mut r, r_dt) = self.bind_expr(*right)?;

                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Lte
                        | BinaryOp::Gt
                        | BinaryOp::Gte
                        | BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Div
                ) {
                    if let (Some(ld), Some(rd)) = (&l_dt, &r_dt) {
                        if ld != rd && *ld != DType::Null && *rd != DType::Null {
                            if let Some(super_ty) = common_supertype(ld, rd) {
                                if *ld != super_ty {
                                    l = Expr::cast(l, super_ty.clone());
                                    self.inserted_casts += 1;
                                }
                                if *rd != super_ty {
                                    r = Expr::cast(r, super_ty.clone());
                                    self.inserted_casts += 1;
                                }
                            } else if self.ctx.strict_columns {
                                return Err(KallimaError::InvalidArgument(format!(
                                    "incompatible types in {:?}: left {:?} vs right {:?}",
                                    op, ld, rd
                                )));
                            }
                        }
                    }
                }

                let out_dt = match op {
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Lte
                    | BinaryOp::Gt
                    | BinaryOp::Gte
                    | BinaryOp::And
                    | BinaryOp::Or => Some(DType::Bool),
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                        match (l_dt, r_dt) {
                            (Some(a), Some(b)) => common_supertype(&a, &b).or(Some(DType::F64)),
                            (Some(a), None) | (None, Some(a)) => Some(a),
                            (None, None) => None,
                        }
                    }
                };
                Ok((
                    Expr::Binary {
                        left: Box::new(l),
                        op,
                        right: Box::new(r),
                    },
                    out_dt,
                ))
            }
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let (inner, inner_dt) = self.bind_expr(*expr)?;
                if let Some(ref col_dt) = inner_dt {
                    if self.ctx.strict_columns {
                        for item in &list {
                            let item_dt = item.dtype();
                            if item_dt != DType::Null
                                && *col_dt != item_dt
                                && common_supertype(col_dt, &item_dt).is_none()
                            {
                                return Err(KallimaError::InvalidArgument(format!(
                                    "incompatible IN-list element type {:?} for column type {:?}",
                                    item_dt, col_dt
                                )));
                            }
                        }
                    }
                }
                Ok((
                    Expr::InList {
                        expr: Box::new(inner),
                        list,
                        negated,
                    },
                    Some(DType::Bool),
                ))
            }
            Expr::StringOp { expr, op, pattern } => {
                let (inner, inner_dt) = self.bind_expr(*expr)?;
                if let Some(ref dt) = inner_dt {
                    if self.ctx.strict_columns && !matches!(dt, DType::Utf8 | DType::List { .. }) {
                        return Err(KallimaError::InvalidArgument(format!(
                            "string operator {:?} requires Utf8 or StringList column, got {:?}",
                            op, dt
                        )));
                    }
                }
                // Validate regex syntax eagerly during binding.
                if op == StringOpKind::Regex {
                    let _ = crate::types::compile_cached_regex(&pattern)?;
                }
                Ok((
                    Expr::StringOp {
                        expr: Box::new(inner),
                        op,
                        pattern,
                    },
                    Some(DType::Bool),
                ))
            }
            Expr::ListOp { expr, op, values } => {
                let (inner, inner_dt) = self.bind_expr(*expr)?;
                if let Some(ref dt) = inner_dt {
                    if self.ctx.strict_columns && !matches!(dt, DType::List { .. } | DType::Utf8) {
                        return Err(KallimaError::InvalidArgument(format!(
                            "list operator {:?} requires List column, got {:?}",
                            op, dt
                        )));
                    }
                }
                Ok((
                    Expr::ListOp {
                        expr: Box::new(inner),
                        op,
                        values,
                    },
                    Some(DType::Bool),
                ))
            }
            Expr::Cast { expr, target } => {
                target.validate()?;
                let (inner, _) = self.bind_expr(*expr)?;
                Ok((
                    Expr::Cast {
                        expr: Box::new(inner),
                        target: target.clone(),
                    },
                    Some(target),
                ))
            }
        }
    }
}

pub fn field_type_to_dtype(ft: FieldType) -> DType {
    match ft {
        FieldType::Bool => DType::Bool,
        FieldType::I64 => DType::I64,
        FieldType::F64 => DType::F64,
        FieldType::String => DType::Utf8,
        FieldType::StringList => DType::List {
            elem: Box::new(DType::Utf8),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::TableId;
    use crate::schema::FieldSpec;
    use crate::types::AttrValue;

    #[test]
    fn test_binder_resolves_typos_inserts_widening_cast_and_tracks_defaults() {
        let mut fields = BTreeMap::new();
        fields.insert(
            "priority".into(),
            FieldSpec {
                field_type: FieldType::I64,
                nullable: true,
                default_value: Some(AttrValue::I64(1)),
            },
        );
        fields.insert(
            "category".into(),
            FieldSpec {
                field_type: FieldType::String,
                nullable: false,
                default_value: None,
            },
        );
        let schema = NamespaceSchema {
            mode: SchemaMode::Strict,
            fields,
        };
        let ctx = CatalogContext::from_namespace("orders", Some(schema), None);

        // Typo triggers "Did you mean?"
        let bad = LogicalPlan::Scan {
            table: TableId::from_namespace("orders"),
            snapshot: None,
            projection: None,
            filter: Some(Expr::eq(
                Expr::col("priorty"),
                Expr::lit(ScalarValue::I64(5)),
            )),
            limit: None,
        };
        let err = Binder::bind(bad, &ctx).unwrap_err();
        assert_eq!(err.code(), "KLM-1001");
        assert!(
            err.to_string().contains("Did you mean 'priority'?"),
            "got: {err}"
        );

        // I64 column vs F64 literal inserts explicit Cast to F64 + records default_projections!
        let widening = LogicalPlan::Scan {
            table: TableId::from_namespace("orders"),
            snapshot: None,
            projection: None,
            filter: Some(Expr::gt(
                Expr::col("priority"),
                Expr::lit(ScalarValue::F64(2.5)),
            )),
            limit: None,
        };
        let bound = Binder::bind(widening, &ctx).unwrap();
        assert_eq!(bound.inserted_casts, 1);
        assert_eq!(
            bound.default_projections.get("priority"),
            Some(&ScalarValue::I64(1))
        );

        // Strict incompatible comparison fails fast
        let mismatch = LogicalPlan::Scan {
            table: TableId::from_namespace("orders"),
            snapshot: None,
            projection: None,
            filter: Some(Expr::eq(
                Expr::col("priority"),
                Expr::lit(ScalarValue::Utf8("high".into())),
            )),
            limit: None,
        };
        assert_eq!(Binder::bind(mismatch, &ctx).unwrap_err().code(), "KLM-1001");
    }
}
