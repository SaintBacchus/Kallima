//! Kallima Core — Embedded, Object-Storage-Native Hybrid Search & Agent Memory Engine.
//!
//! Strict 5-layer embedded architecture (modeled after SlateDB / LanceDB Embedded / Vortex / Chroma `wal3`):
//! - Layer 0 (`clock`, `config`, `dtype`, `error`, `types`, `simd`): Pure domain contracts & deterministic clock.
//! - Layer 1 (`storage`): `object_store` abstraction, numbered immutable Manifest CAS, Conditional Put WAL, `.kseg`, `KCOL v2`.
//! - Layer 2 (`index`): Pluggable `FullTextBackend` / `VectorBackend` SPI & `EngineRegistry`.
//! - Layer 3 (`cache`): Single-Flight, Hot Handle LRU, Segmented Block Cache, Block-Level Disk LRU & `DeltaOverlay`.
//! - Layer 4 (`plan`, `query`, `compact`, `engine`): Frontend-agnostic Query IR, RRF + Time-Decay + TTL, `Compactor`, and `KallimaEngine`.

// Test the published quickstart verbatim without duplicating the README in the API docs.
#![cfg_attr(doctest, doc = include_str!("../../../README.md"))]

pub mod cache;
pub mod clock;
pub mod compact;
pub mod config;
pub mod dtype;
pub mod engine;
pub mod error;
pub mod governance;
pub mod index;
pub mod observability;
pub mod plan;
pub mod query;
#[cfg(any(test, feature = "experimental-routing"))]
pub mod routed;
pub mod runtime;
pub mod schema;
pub mod simd;
pub mod storage;
pub mod types;

pub use compact::{
    CompactionReport, MaintenanceScheduler, OrphanCandidate, OrphanSweepPlan, OrphanSweepReport,
    SchedulerStats,
};
pub use config::{
    CacheConfig, CompactionConfig, EncryptionConfig, EngineConfig, IoConfig, ObservabilityConfig,
    QueryGuardrailsConfig, QueryGuardrailsOverride, RuntimeConfig, SchedulerConfig, StorageConfig,
    StorageUriOptions, WriteConfig,
};
pub use dtype::{
    DType, FloatWidth, IntWidth, KleeneBool, ScalarValue, StructField, TableId, TimeUnit, UIntWidth,
};
pub use engine::{
    AggregateGroup, AggregateRequest, AggregateResponse, BranchReport, BulkDmlReport,
    CompactionPlan, ConsistencyLevel, DeleteWhereRequest, EngineMetrics, ExpandedEntity,
    GraphExpandRequest, GraphExpandResponse, KallimaEngine, LineageChain, LineageEntry,
    MultiQueryHit, MultiQueryNamespaceTelemetry, MultiQueryRequest, MultiQueryResponse,
    MultiQueryTarget, NamespaceInspection, PatchWhereRequest, QueryRequest, QueryResponse,
    RestorePlan, ScanRequest, ScanResponse, ScoredDoc, SupersedeRequest, SupersedeResult,
    UpsertDoc, UpsertEdge, WarmMode, WarmReport, WriteResult, BULK_DML_WAL_CHUNK_SIZE,
    MAX_BULK_DML_LIMIT, MAX_MULTI_QUERY_CONCURRENCY,
};
pub use error::{
    format_did_you_mean, suggest_did_you_mean, ErrorCode, ErrorEnvelope, KallimaError, Result,
};
pub use governance::{
    NamespaceQuota, NamespaceUsageSnapshot, UsageIntrospectionRow, UsageSink, VerifyIssue,
    VerifyOptions, VerifyReport,
};
pub use observability::{HeatmapSnapshot, LogHistogram, QueryProfile, RollingHeatmap};
pub use plan::{
    choose_vector_strategy, cost_guided_direct_row_cutoff, estimate_expr_selectivity,
    is_sys_table_name, reject_sys_table_mutation, reorder_and_conjuncts, AggMetric, AggOp,
    BinaryOp, Binder, BoundPlan, CatalogContext, ColumnBatch, ColumnVector, ExactStatsOracle,
    ExplainReport, Expr, InlineStringVec, InlineStringView, ListOpKind, LogicalOptimizer,
    LogicalPlan, NoopStatsOracle, OptimizedPlan, PhysicalPlanNode, PhysicalPlanner, ReadSnapshot,
    SelectionVector, SortKey, StringOpKind, SysTableKind, UnaryOp, VectorAccessStrategy,
    VectorStrategyDecision, SYS_TABLE_NAMES,
};
pub use runtime::{
    CancellationToken, CircuitBreakerRegistry, CircuitBreakerStats, ContainerLimits,
    ExecutionContext, ExecutorStats, MemoryManager, MemoryPoolKind, MemoryPoolStats,
    MemoryReservation, MemoryStats, QueryGuardrailTracker, QueryGuardrailUsage, QueryMemoryGuard,
    RuntimeExecutor,
};
pub use schema::{
    ColumnCatalog, ColumnEntry, DroppedColumnInfo, FieldSpec, FieldType, NamespaceSchema,
    PinnedSnapshot, SchemaMode, SnapshotInfo, SnapshotRef, WriteCondition,
    DEFAULT_MAX_PROMOTED_COLUMNS, OVERFLOW_COLUMN_ID, OVERFLOW_COLUMN_NAME,
};
pub use storage::layout::{ColumnStats, ColumnStatsBuilder, HyperLogLog10, McvEntry, TableStats};
pub use storage::{
    parse_hex_key_32, InMemoryKeyProvider, KencHeader, KeyProvider, WrappedDek, KENC_BLOCK_SIZE,
};
pub use types::{
    validate_vector_space_name, AttrValue, DistanceMetric, Document, EdgeRecord, Filter,
    FullTextOptions, GraphDirection, GraphHit, GraphQueryOptions, NamedVectorQuery,
    NamedVectorSpaceMeta, PatchDoc, PatchTtl, TextMatchMode, ValidityScope, DEFAULT_TOKENIZER_ID,
    MAX_GRAPH_EXPANDED_DOCS, MAX_NAMED_VECTOR_SPACES, TOKENIZER_BILINGUAL_BIGRAM,
    TOKENIZER_BILINGUAL_BIGRAM_V2, TOKENIZER_EN_STEM, TOKENIZER_EN_STEM_V2, TOKENIZER_JIEBA,
};
