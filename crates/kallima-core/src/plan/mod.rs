//! Layer 4 Thin Frontend-Agnostic Query IR (`Expr`, `LogicalPlan`, `ColumnBatch`).

pub mod batch;
pub mod expr;
pub mod logical;

pub use batch::{
    ColumnBatch, ColumnVector, InlineStringVec, InlineStringView, SelectionVector,
    DEFAULT_BATCH_SIZE, INLINE_STRING_MAX_LEN,
};
pub use expr::{
    eval_doc_predicate_kleene, eval_expr_scalar, eval_predicate_kleene, lookup_doc_field, BinaryOp,
    Expr, ListOpKind, StringOpKind, UnaryOp,
};
pub use logical::{
    compare_docs_by_keys, finalize_metric_accs, sort_documents, AggAccumulator, AggMetric, AggOp,
    LogicalPlan, ReadSnapshot, SortKey,
};
