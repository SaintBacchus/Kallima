//! Layer 4 Thin Frontend-Agnostic Query IR (`Expr`, `LogicalPlan`, `ColumnBatch`, `__sys_*`)
//! and 3-Stage Query Pipeline (`Binder` -> `LogicalOptimizer` -> `PhysicalPlanner` / `EXPLAIN`).

pub mod batch;
pub mod binder;
pub use crate::types::expr;
pub mod logical;
pub mod optimizer;
pub mod planner;
pub mod sys_tables;

pub use batch::{
    ColumnBatch, ColumnVector, InlineStringVec, InlineStringView, SelectionVector,
    DEFAULT_BATCH_SIZE, INLINE_STRING_MAX_LEN,
};
pub use binder::{field_type_to_dtype, Binder, BoundPlan, CatalogContext};
pub use expr::{
    eval_doc_predicate_kleene, eval_expr_scalar, eval_predicate_kleene, lookup_doc_field, BinaryOp,
    Expr, ListOpKind, StringOpKind, UnaryOp,
};
pub use logical::{
    compare_docs_by_keys, finalize_metric_accs, sort_documents, AggAccumulator, AggMetric, AggOp,
    LogicalPlan, ReadSnapshot, SortKey,
};
pub use optimizer::{LogicalOptimizer, OptimizedPlan};
pub use planner::{
    choose_vector_strategy, cost_guided_direct_row_cutoff, estimate_expr_selectivity,
    format_explain_analyze_summary, reorder_and_conjuncts, ExactStatsOracle, ExplainReport,
    NoopStatsOracle, PhysicalPlanNode, PhysicalPlanner, VectorAccessStrategy,
    VectorStrategyDecision,
};
pub use sys_tables::{
    build_sys_heatmap_batch, build_sys_memory_pools_batch, build_sys_namespaces_batch,
    build_sys_segments_batch, build_sys_slow_queries_batch, build_sys_usage_batch,
    is_sys_table_name, reject_sys_table_mutation, SysTableKind, SYS_TABLE_NAMES,
};
