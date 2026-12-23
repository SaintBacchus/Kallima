//! Frontend-agnostic pure-Rust `Expr` AST with strict SQL Kleene Three-Valued Logic (`NULL` safe)
//! and checked arithmetic.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::dtype::{DType, KleeneBool, ScalarValue};
use crate::error::{KallimaError, Result};
use crate::types::{compile_cached_regex, Document, Filter};

/// Binary operators supported by [`Expr::Binary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
    Add,
    Sub,
    Mul,
    Div,
}

/// Unary operators supported by [`Expr::Unary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Not,
    IsNull,
    IsNotNull,
    Neg,
}

/// String matching operations supported by [`Expr::StringOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringOpKind {
    StartsWith,
    Contains,
    Regex,
}

/// List membership operations supported by [`Expr::ListOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListOpKind {
    Contains,
    ContainsAny,
    ContainsAll,
}

/// Frontend-agnostic expression AST compiled from [`Filter`] or any future SQL/DSL frontend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Expr {
    Column {
        name: String,
    },
    Literal {
        value: ScalarValue,
    },
    Binary {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    InList {
        expr: Box<Expr>,
        list: Vec<ScalarValue>,
        #[serde(default)]
        negated: bool,
    },
    StringOp {
        expr: Box<Expr>,
        op: StringOpKind,
        pattern: String,
    },
    ListOp {
        expr: Box<Expr>,
        op: ListOpKind,
        values: Vec<String>,
    },
    Cast {
        expr: Box<Expr>,
        target: DType,
    },
}

impl Expr {
    pub fn col(name: impl Into<String>) -> Self {
        Expr::Column { name: name.into() }
    }

    pub fn lit(value: ScalarValue) -> Self {
        Expr::Literal { value }
    }

    pub fn binary(left: Expr, op: BinaryOp, right: Expr) -> Self {
        Expr::Binary {
            left: Box::new(left),
            op,
            right: Box::new(right),
        }
    }

    pub fn eq(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Eq, right)
    }

    pub fn ne(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Ne, right)
    }

    pub fn lt(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Lt, right)
    }

    pub fn lte(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Lte, right)
    }

    pub fn gt(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Gt, right)
    }

    pub fn gte(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Gte, right)
    }

    pub fn and(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::And, right)
    }

    pub fn or(left: Expr, right: Expr) -> Self {
        Self::binary(left, BinaryOp::Or, right)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(expr: Expr) -> Self {
        Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(expr),
        }
    }

    pub fn is_null(expr: Expr) -> Self {
        Expr::Unary {
            op: UnaryOp::IsNull,
            expr: Box::new(expr),
        }
    }

    pub fn is_not_null(expr: Expr) -> Self {
        Expr::Unary {
            op: UnaryOp::IsNotNull,
            expr: Box::new(expr),
        }
    }

    pub fn cast(expr: Expr, target: DType) -> Self {
        Expr::Cast {
            expr: Box::new(expr),
            target,
        }
    }

    /// Compiles an existing [`Filter`] into the unified frontend-agnostic [`Expr`] AST.
    pub fn from_filter(filter: &Filter) -> Self {
        match filter {
            Filter::Eq { field, value } => Self::eq(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::Ne { field, value } => Self::ne(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::Gt { field, value } => Self::gt(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::Gte { field, value } => Self::gte(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::Lt { field, value } => Self::lt(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::Lte { field, value } => Self::lte(
                Self::col(field.clone()),
                Self::lit(ScalarValue::from_attr(value)),
            ),
            Filter::In { field, values } => Expr::InList {
                expr: Box::new(Self::col(field.clone())),
                list: values.iter().map(ScalarValue::from_attr).collect(),
                negated: false,
            },
            Filter::Exists { field } => Self::is_not_null(Self::col(field.clone())),
            Filter::IsNull { field } => Self::is_null(Self::col(field.clone())),
            Filter::Prefix { field, prefix } => Expr::StringOp {
                expr: Box::new(Self::col(field.clone())),
                op: StringOpKind::StartsWith,
                pattern: prefix.clone(),
            },
            Filter::Regex { field, pattern } => Expr::StringOp {
                expr: Box::new(Self::col(field.clone())),
                op: StringOpKind::Regex,
                pattern: pattern.clone(),
            },
            Filter::Contains { field, value } => Expr::ListOp {
                expr: Box::new(Self::col(field.clone())),
                op: ListOpKind::Contains,
                values: vec![value.clone()],
            },
            Filter::ContainsAny { field, values } => Expr::ListOp {
                expr: Box::new(Self::col(field.clone())),
                op: ListOpKind::ContainsAny,
                values: values.clone(),
            },
            Filter::ContainsAll { field, values } => Expr::ListOp {
                expr: Box::new(Self::col(field.clone())),
                op: ListOpKind::ContainsAll,
                values: values.clone(),
            },
            Filter::And(clauses) => {
                let mut iter = clauses.iter().map(Self::from_filter);
                match iter.next() {
                    None => Self::lit(ScalarValue::Bool(true)),
                    Some(first) => iter.fold(first, Self::and),
                }
            }
            Filter::Or(clauses) => {
                let mut iter = clauses.iter().map(Self::from_filter);
                match iter.next() {
                    None => Self::lit(ScalarValue::Bool(false)),
                    Some(first) => iter.fold(first, Self::or),
                }
            }
            Filter::Not(inner) => Self::not(Self::from_filter(inner)),
        }
    }

    /// Validates regex patterns and cast target types before execution.
    pub fn validate(&self) -> Result<()> {
        match self {
            Expr::Column { name } => {
                if name.trim().is_empty() {
                    return Err(KallimaError::InvalidArgument(
                        "expression column name cannot be empty".into(),
                    ));
                }
                Ok(())
            }
            Expr::Literal { .. } => Ok(()),
            Expr::Binary { left, right, .. } => {
                left.validate()?;
                right.validate()
            }
            Expr::Unary { expr, .. } => expr.validate(),
            Expr::InList { expr, .. } => expr.validate(),
            Expr::StringOp { expr, op, pattern } => {
                expr.validate()?;
                if *op == StringOpKind::Regex {
                    let _ = compile_cached_regex(pattern)?;
                }
                Ok(())
            }
            Expr::ListOp { expr, .. } => expr.validate(),
            Expr::Cast { expr, target } => {
                expr.validate()?;
                target.validate()
            }
        }
    }

    /// Collects all column names referenced anywhere in this expression tree.
    pub fn referenced_columns(&self, out: &mut BTreeSet<String>) {
        match self {
            Expr::Column { name } => {
                out.insert(name.clone());
            }
            Expr::Literal { .. } => {}
            Expr::Binary { left, right, .. } => {
                left.referenced_columns(out);
                right.referenced_columns(out);
            }
            Expr::Unary { expr, .. }
            | Expr::InList { expr, .. }
            | Expr::StringOp { expr, .. }
            | Expr::ListOp { expr, .. }
            | Expr::Cast { expr, .. } => expr.referenced_columns(out),
        }
    }

    /// Human-readable single-line formatting used by `LogicalPlan::format_tree` / `EXPLAIN`.
    pub fn format_compact(&self) -> String {
        match self {
            Expr::Column { name } => name.clone(),
            Expr::Literal { value } => value.display_string(),
            Expr::Binary { left, op, right } => {
                let sym = match op {
                    BinaryOp::Eq => "=",
                    BinaryOp::Ne => "!=",
                    BinaryOp::Lt => "<",
                    BinaryOp::Lte => "<=",
                    BinaryOp::Gt => ">",
                    BinaryOp::Gte => ">=",
                    BinaryOp::And => "AND",
                    BinaryOp::Or => "OR",
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    BinaryOp::Div => "/",
                };
                format!(
                    "({} {sym} {})",
                    left.format_compact(),
                    right.format_compact()
                )
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Not => format!("NOT ({})", expr.format_compact()),
                UnaryOp::IsNull => format!("({} IS NULL)", expr.format_compact()),
                UnaryOp::IsNotNull => format!("({} IS NOT NULL)", expr.format_compact()),
                UnaryOp::Neg => format!("-({})", expr.format_compact()),
            },
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let items: Vec<String> = list.iter().map(ScalarValue::display_string).collect();
                let kw = if *negated { "NOT IN" } else { "IN" };
                format!("({} {kw} [{}])", expr.format_compact(), items.join(", "))
            }
            Expr::StringOp { expr, op, pattern } => {
                format!("{op:?}({}, {:?})", expr.format_compact(), pattern)
            }
            Expr::ListOp { expr, op, values } => {
                format!("{op:?}({}, {:?})", expr.format_compact(), values)
            }
            Expr::Cast { expr, target } => {
                format!("CAST({} AS {:?})", expr.format_compact(), target)
            }
        }
    }
}

/// Evaluates an [`Expr`] to a [`ScalarValue`] using strict Kleene Three-Valued Logic (`NULL`
/// maps to `ScalarValue::Null` for `Unknown` boolean outcomes) and checked arithmetic.
pub fn eval_expr_scalar(expr: &Expr, lookup: &dyn Fn(&str) -> ScalarValue) -> Result<ScalarValue> {
    match expr {
        Expr::Column { name } => Ok(lookup(name)),
        Expr::Literal { value } => Ok(value.clone()),
        Expr::Unary { op, expr } => {
            let v = eval_expr_scalar(expr, lookup)?;
            match op {
                UnaryOp::IsNull => Ok(ScalarValue::Bool(v.is_null())),
                UnaryOp::IsNotNull => Ok(ScalarValue::Bool(!v.is_null())),
                UnaryOp::Not => Ok(kleene_to_scalar(scalar_to_kleene(&v)?.not())),
                UnaryOp::Neg => v.checked_neg(),
            }
        }
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => {
                let l = scalar_to_kleene(&eval_expr_scalar(left, lookup)?)?;
                if l == KleeneBool::False {
                    return Ok(ScalarValue::Bool(false));
                }
                let r = scalar_to_kleene(&eval_expr_scalar(right, lookup)?)?;
                Ok(kleene_to_scalar(l.and(r)))
            }
            BinaryOp::Or => {
                let l = scalar_to_kleene(&eval_expr_scalar(left, lookup)?)?;
                if l == KleeneBool::True {
                    return Ok(ScalarValue::Bool(true));
                }
                let r = scalar_to_kleene(&eval_expr_scalar(right, lookup)?)?;
                Ok(kleene_to_scalar(l.or(r)))
            }
            BinaryOp::Eq => {
                let l = eval_expr_scalar(left, lookup)?;
                let r = eval_expr_scalar(right, lookup)?;
                Ok(kleene_to_scalar(l.kleene_eq(&r)))
            }
            BinaryOp::Ne => {
                let l = eval_expr_scalar(left, lookup)?;
                let r = eval_expr_scalar(right, lookup)?;
                Ok(kleene_to_scalar(l.kleene_eq(&r).not()))
            }
            BinaryOp::Lt | BinaryOp::Lte | BinaryOp::Gt | BinaryOp::Gte => {
                let l = eval_expr_scalar(left, lookup)?;
                let r = eval_expr_scalar(right, lookup)?;
                if l.is_null() || r.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let kb = match l.partial_cmp_sql(&r) {
                    None => KleeneBool::Unknown,
                    Some(ord) => KleeneBool::from_bool(match op {
                        BinaryOp::Lt => ord.is_lt(),
                        BinaryOp::Lte => ord.is_le(),
                        BinaryOp::Gt => ord.is_gt(),
                        BinaryOp::Gte => ord.is_ge(),
                        _ => false,
                    }),
                };
                Ok(kleene_to_scalar(kb))
            }
            BinaryOp::Add => {
                eval_expr_scalar(left, lookup)?.checked_add(&eval_expr_scalar(right, lookup)?)
            }
            BinaryOp::Sub => {
                eval_expr_scalar(left, lookup)?.checked_sub(&eval_expr_scalar(right, lookup)?)
            }
            BinaryOp::Mul => {
                eval_expr_scalar(left, lookup)?.checked_mul(&eval_expr_scalar(right, lookup)?)
            }
            BinaryOp::Div => {
                eval_expr_scalar(left, lookup)?.checked_div(&eval_expr_scalar(right, lookup)?)
            }
        },
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let v = eval_expr_scalar(expr, lookup)?;
            if list.is_empty() {
                return Ok(ScalarValue::Bool(*negated));
            }
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            // SQL IN semantics: `x IN (1, NULL)` -> True if matched, else Unknown if NULL present!
            let mut acc = KleeneBool::False;
            for item in list {
                acc = acc.or(v.kleene_eq(item));
                if acc == KleeneBool::True {
                    break;
                }
            }
            let out = if *negated { acc.not() } else { acc };
            Ok(kleene_to_scalar(out))
        }
        Expr::StringOp { expr, op, pattern } => {
            let v = eval_expr_scalar(expr, lookup)?;
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let matched = match op {
                StringOpKind::StartsWith => match &v {
                    ScalarValue::Utf8(s) => s.starts_with(pattern),
                    ScalarValue::List(items) => items
                        .iter()
                        .any(|x| matches!(x, ScalarValue::Utf8(s) if s.starts_with(pattern))),
                    _ => false,
                },
                StringOpKind::Contains => match &v {
                    ScalarValue::Utf8(s) => s.contains(pattern),
                    ScalarValue::List(items) => items
                        .iter()
                        .any(|x| matches!(x, ScalarValue::Utf8(s) if s.contains(pattern))),
                    _ => false,
                },
                StringOpKind::Regex => {
                    let re = compile_cached_regex(pattern)?;
                    match &v {
                        ScalarValue::Utf8(s) => re.is_match(s),
                        ScalarValue::List(items) => items
                            .iter()
                            .any(|x| matches!(x, ScalarValue::Utf8(s) if re.is_match(s))),
                        _ => false,
                    }
                }
            };
            Ok(ScalarValue::Bool(matched))
        }
        Expr::ListOp { expr, op, values } => {
            let v = eval_expr_scalar(expr, lookup)?;
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let ScalarValue::List(items) = &v else {
                return Ok(ScalarValue::Bool(false));
            };
            let has_str = |target: &str| {
                items
                    .iter()
                    .any(|it| matches!(it, ScalarValue::Utf8(s) if s == target))
            };
            let matched = match op {
                ListOpKind::Contains => values.first().is_some_and(|t| has_str(t)),
                ListOpKind::ContainsAny => !values.is_empty() && values.iter().any(|t| has_str(t)),
                ListOpKind::ContainsAll => !values.is_empty() && values.iter().all(|t| has_str(t)),
            };
            Ok(ScalarValue::Bool(matched))
        }
        Expr::Cast { expr, target } => {
            let v = eval_expr_scalar(expr, lookup)?;
            v.cast_to(target)
        }
    }
}

/// Evaluates a predicate [`Expr`] to a SQL [`KleeneBool`].
pub fn eval_predicate_kleene(
    expr: &Expr,
    lookup: &dyn Fn(&str) -> ScalarValue,
) -> Result<KleeneBool> {
    let val = eval_expr_scalar(expr, lookup)?;
    scalar_to_kleene(&val)
}

/// Evaluates a predicate [`Expr`] against a [`Document`] (supporting system fields & attributes).
/// For `WHERE` filtering, ONLY `KleeneBool::True` passes (`False` and `Unknown` are filtered out).
pub fn eval_doc_predicate_kleene(expr: &Expr, doc: &Document) -> Result<KleeneBool> {
    eval_predicate_kleene(expr, &|col| lookup_doc_field(doc, col))
}

/// Resolves a logical column name against a [`Document`]:
/// supports system fields (`_id`/`id`, `_text`/`text`, `_created_at_ms`/`created_at_ms`,
/// `_updated_at_ms`/`updated_at_ms`, `_expires_at_ms`/`expires_at_ms`,
/// `_valid_from_ms`/`valid_from_ms`, `_valid_until_ms`/`valid_until_ms`,
/// `_superseded_by`/`superseded_by`, `_access_count`/`access_count`,
/// `_last_accessed_at_ms`/`last_accessed_at_ms`, `_importance`/`importance`) and dynamic `attributes`.
pub fn lookup_doc_field(doc: &Document, field: &str) -> ScalarValue {
    if let Some(av) = doc.attributes.get(field) {
        return ScalarValue::from_attr(av);
    }
    match field {
        "_id" | "id" => ScalarValue::Utf8(doc.id.clone()),
        "_text" | "text" => match &doc.text {
            Some(t) => ScalarValue::Utf8(t.clone()),
            None => ScalarValue::Null,
        },
        "_created_at_ms" | "created_at_ms" => ScalarValue::I64(doc.created_at_ms),
        "_updated_at_ms" | "updated_at_ms" => ScalarValue::I64(doc.updated_at_ms),
        "_expires_at_ms" | "expires_at_ms" => match doc.expires_at_ms {
            Some(ts) => ScalarValue::I64(ts),
            None => ScalarValue::Null,
        },
        "_valid_from_ms" | "valid_from_ms" => match doc.valid_from_ms {
            Some(ts) => ScalarValue::I64(ts),
            None => ScalarValue::Null,
        },
        "_valid_until_ms" | "valid_until_ms" => match doc.valid_until_ms {
            Some(ts) => ScalarValue::I64(ts),
            None => ScalarValue::Null,
        },
        "_superseded_by" | "superseded_by" => match &doc.superseded_by {
            Some(s) => ScalarValue::Utf8(s.clone()),
            None => ScalarValue::Null,
        },
        "_access_count" | "access_count" => ScalarValue::I64(doc.access_count as i64),
        "_last_accessed_at_ms" | "last_accessed_at_ms" => match doc.last_accessed_at_ms {
            Some(ts) => ScalarValue::I64(ts),
            None => ScalarValue::Null,
        },
        "_importance" | "importance" => match doc.importance {
            Some(imp) => ScalarValue::F64(imp as f64),
            None => ScalarValue::Null,
        },
        _ => ScalarValue::Null,
    }
}

#[inline]
fn scalar_to_kleene(v: &ScalarValue) -> Result<KleeneBool> {
    match v {
        ScalarValue::Null => Ok(KleeneBool::Unknown),
        ScalarValue::Bool(b) => Ok(KleeneBool::from_bool(*b)),
        other => Err(KallimaError::InvalidArgument(format!(
            "predicate expected boolean or null, got {:?}",
            other.dtype()
        ))),
    }
}

#[inline]
fn kleene_to_scalar(k: KleeneBool) -> ScalarValue {
    match k {
        KleeneBool::True => ScalarValue::Bool(true),
        KleeneBool::False => ScalarValue::Bool(false),
        KleeneBool::Unknown => ScalarValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kleene_expr_truth_table_and_not_null_safety() {
        let lookup = |col: &str| match col {
            "a" => ScalarValue::Null,
            "b" => ScalarValue::I64(1),
            "c" => ScalarValue::I64(5),
            _ => ScalarValue::Null,
        };

        // NOT (NULL == 1) MUST be Unknown (never True!)
        let e1 = Expr::not(Expr::eq(Expr::col("a"), Expr::lit(ScalarValue::I64(1))));
        assert_eq!(
            eval_predicate_kleene(&e1, &lookup).unwrap(),
            KleeneBool::Unknown
        );
        assert!(!eval_predicate_kleene(&e1, &lookup).unwrap().is_true());

        // (NULL == 1) AND (b == 99) -> Unknown AND False -> False
        let e2 = Expr::and(
            Expr::eq(Expr::col("a"), Expr::lit(ScalarValue::I64(1))),
            Expr::eq(Expr::col("b"), Expr::lit(ScalarValue::I64(99))),
        );
        assert_eq!(
            eval_predicate_kleene(&e2, &lookup).unwrap(),
            KleeneBool::False
        );

        // (NULL == 1) OR (b == 1) -> Unknown OR True -> True
        let e3 = Expr::or(
            Expr::eq(Expr::col("a"), Expr::lit(ScalarValue::I64(1))),
            Expr::eq(Expr::col("b"), Expr::lit(ScalarValue::I64(1))),
        );
        assert_eq!(
            eval_predicate_kleene(&e3, &lookup).unwrap(),
            KleeneBool::True
        );

        // `b NOT IN (2, NULL)` -> Unknown (SQL standard!)
        let e4 = Expr::InList {
            expr: Box::new(Expr::col("b")),
            list: vec![ScalarValue::I64(2), ScalarValue::Null],
            negated: true,
        };
        assert_eq!(
            eval_predicate_kleene(&e4, &lookup).unwrap(),
            KleeneBool::Unknown
        );

        // IS NULL / IS NOT NULL always evaluate to definite True/False
        assert_eq!(
            eval_predicate_kleene(&Expr::is_null(Expr::col("a")), &lookup).unwrap(),
            KleeneBool::True
        );
        assert_eq!(
            eval_predicate_kleene(&Expr::is_not_null(Expr::col("c")), &lookup).unwrap(),
            KleeneBool::True
        );
    }
}
