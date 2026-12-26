mod bm25;
mod lazy_vectors;
mod vector_stats;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{oneshot, watch, Notify};

use crate::cache::delta::{
    estimate_attr_heap_bytes, estimate_edge_heap_bytes, DeltaOverlay, SegmentPlusDeltaPredicate,
};
use crate::cache::doc_store::MmapDocStore;
use crate::cache::lazy_rabitq::LazyPredicate;
use crate::cache::{
    ActiveSegment, BlockCacheStats, CacheMetrics, CacheStatus, HotNamespace, NamespaceCacheManager,
    NamespaceCacheSnapshot, OpenedSegment, SegmentNeeds, SegmentedBlockCache,
};
use crate::clock::{Clock, SystemClock};
use crate::compact::{
    ensure_restore_reachable, manifest_segment_rel_keys, CompactionReport, Compactor,
    DirtySnapshot, MaintenanceScheduler, OrphanSweepPlan, OrphanSweepReport, SchedulerStats,
};
use crate::config::{EngineConfig, QueryGuardrailsConfig, QueryGuardrailsOverride};
use crate::dtype::{ScalarValue, TableId};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::governance::{
    render_prometheus_text_full, verify_namespace_storage_at, NamespaceQuota,
    NamespaceUsageSnapshot, UsageLedger, UsageSink, VerifyOptions, VerifyReport,
};
use crate::index::default_registry;
use crate::index::spi::{
    vector_stage1_k, DocFilterSet, DocIdPredicate, EngineRegistry, VectorReader,
};
use crate::observability::{
    HeatmapSnapshot, ObservabilityHub, QueryProfile, QueryProfileCollector,
};
use crate::plan::{
    build_sys_heatmap_batch, build_sys_memory_pools_batch, build_sys_namespaces_batch,
    build_sys_segments_batch, build_sys_slow_queries_batch, build_sys_usage_batch,
    eval_doc_predicate_kleene, finalize_metric_accs, format_explain_analyze_summary,
    is_sys_table_name, lookup_doc_field, reject_sys_table_mutation, sort_documents, AggAccumulator,
    AggMetric, AggOp, Binder, CatalogContext, ColumnBatch, ExactStatsOracle, ExplainReport, Expr,
    LogicalOptimizer, LogicalPlan, NoopStatsOracle, PhysicalPlanner, ReadSnapshot, SortKey,
    SysTableKind, SYS_TABLE_NAMES,
};
use crate::query::snippet::generate_snippet;
use crate::query::{
    apply_actr_time_decay, apply_time_decay, rrf_fuse_multi, FusedHit, RrfConfig, TimeDecayConfig,
};
use crate::runtime::{
    check_current_interrupt, check_current_interrupt_now, check_current_result_rows,
    estimate_query_working_set_bytes, record_current_rows_read, reserve_current_query_memory,
    with_exec_context, CircuitBreakerRegistry, CircuitBreakerStats, ExecutionContext,
    ExecutorStats, MemoryEvictor, MemoryManager, MemoryPoolKind, MemoryReservation, MemoryStats,
    QueryGuardrailTracker, RuntimeExecutor,
};
use crate::schema::{
    validate_column_name, validate_snapshot_name, ColumnCatalog, FieldSpec, NamespaceSchema,
    PinnedSnapshot, SchemaMode, SnapshotInfo, SnapshotRef, WriteCondition,
};
use crate::storage::kcol::{KcolReader, RowBitset};
use crate::storage::kseg::{DOCS_KCOL_FILE, DOCS_VEC_FILE};
use crate::storage::layout::stats::TableStats;
use crate::storage::manifest::{
    commit_from_validated_base, has_tombstone, load_latest_manifest, load_listed_manifest,
    load_manifest_epoch_in, publish_first_metadata, Manifest, PendingGcObject, SegmentRef,
    MANIFEST_SCHEMA_VERSION,
};
use crate::storage::wal::{append_for_generation, read_for_generation, WalBatch, WalOp};
use crate::storage::{
    generation_ns, validate_namespace_id, with_io_priority, IoPriority, StorageClient,
    StorageMetrics,
};
use crate::types::{
    is_valid_at, validate_tokenizer_id, validate_validity_window, validate_vector_space_name,
    AttrValue, DistanceMetric, Document, EdgeRecord, Filter, FullTextOptions, GraphDirection,
    GraphHit, GraphQueryOptions, NamedVectorQuery, PatchDoc, PatchTtl, TextHit, ValidityScope,
    VectorHit, MAX_GRAPH_EXPANDED_DOCS, MAX_NAMED_VECTOR_SPACES,
};

const MAX_OCC_RETRIES: usize = 32;

async fn occ_conflict_backoff(attempt: usize, instance_salt: usize) {
    // Decorrelated micro-jitter (1..=11 ms) breaks lockstep collisions across processes or instances.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mix = (instance_salt as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos)
        .wrapping_add((attempt as u64) * 31);
    let jitter_ms = (mix % 11) + 1;
    tokio::time::sleep(std::time::Duration::from_millis(jitter_ms)).await;
}

/// Input document payload for `KallimaEngine::upsert`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpsertDoc {
    pub id: String,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    /// Optional named multi-vector spaces (`space_name -> f32 vector`, up to `MAX_NAMED_VECTOR_SPACES = 8`).
    /// Each space enforces its own fixed dimension independently of the primary `vector` and is
    /// stored as an independently HTTP-Range-addressable `.kseg v2` entry (`vec.{name}.idx` + `docs_vec.{name}.bin`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_vectors: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    pub attributes: BTreeMap<String, AttrValue>,
    /// Optional relative TTL in seconds from current clock timestamp.
    pub ttl_secs: Option<u64>,
    /// Optional explicit creation timestamp in milliseconds (allows backdating historical memories).
    pub created_at_ms: Option<i64>,
    /// Optional inclusive valid-time start in milliseconds (`None` = `-inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    /// Optional exclusive valid-time end in milliseconds (`None` = `+inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    /// Optional ACT-R intrinsic importance score boosting effective decay half-life.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
}

fn default_edge_weight() -> f32 {
    1.0
}

/// Input edge payload for `KallimaEngine::upsert_edges`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertEdge {
    pub id: String,
    pub src: String,
    pub rel: String,
    pub dst: String,
    /// Optional backing evidence document ID in this namespace.
    /// If `None`, graph traversal credits reached neighbors directly when they match a live document ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_id: Option<String>,
    /// Positive edge weight (`default = 1.0`).
    #[serde(default = "default_edge_weight")]
    pub weight: f32,
    /// Optional inclusive valid-time start in milliseconds (`None` = `-inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    /// Optional exclusive valid-time end in milliseconds (`None` = `+inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
}

impl Default for UpsertEdge {
    fn default() -> Self {
        Self {
            id: String::new(),
            src: String::new(),
            rel: String::new(),
            dst: String::new(),
            doc_id: None,
            weight: 1.0,
            valid_from_ms: None,
            valid_until_ms: None,
        }
    }
}

/// Standalone 1–2 hop bi-temporal graph expansion request for `KallimaEngine::expand_graph`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphExpandRequest {
    pub options: GraphQueryOptions,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_of: Option<SnapshotRef>,
    #[serde(default)]
    pub validity: ValidityScope,
}

/// Entity node reached during graph expansion along with its best hop depth and score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpandedEntity {
    pub entity: String,
    pub score: f32,
    pub hops: u8,
}

/// Response returned by `KallimaEngine::expand_graph`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphExpandResponse {
    pub namespace: String,
    pub took_ms: f64,
    pub cache_status: CacheStatus,
    pub entities: Vec<ExpandedEntity>,
    pub doc_hits: Vec<GraphHit>,
    pub edges: Vec<EdgeRecord>,
}

/// Read consistency mode for read/query/scan/aggregate operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsistencyLevel {
    /// Checks object storage for newer WALs / Manifest epochs to guarantee strict Read-After-Write.
    #[default]
    Strong,
    /// Trusts local Hot state within `cache.eventual_window_ms` (zero object-store RTTs).
    Eventual,
}

/// Hybrid search & memory recall request for `KallimaEngine::query`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    /// Optional additional named multi-vector space queries fused into weighted RRF.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub multi_vectors: Vec<NamedVectorQuery>,
    /// Optional embedded CSR graph (`edges.kcol`) 1–2 hop expansion fused into Tri-Branch RRF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<GraphQueryOptions>,
    pub top_k: usize,
    pub filter: Option<Filter>,
    #[serde(default)]
    pub rrf: RrfConfig,
    pub time_decay: Option<TimeDecayConfig>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    #[serde(default = "default_true")]
    pub include_attributes: bool,
    #[serde(default)]
    pub include_vectors: bool,
    /// When `true` (default), quantized vector indices (`flat-sq8-v1`, `flat-f16-v1`, `ivf-sq8-v1`)
    /// oversample Stage-1 candidates and rescore them losslessly against the `mmap`-ed IEEE-754 `f32`
    /// `docs_vec.bin` sidecar via hardware SIMD, pushing Recall@10 to 0.98-1.00.
    #[serde(default = "default_true")]
    pub rerank_exact: bool,
    /// Advanced full-text options (Phrase/Prefix/Fuzzy mode, multi-field boosts, snippets).
    #[serde(default)]
    pub fulltext_options: FullTextOptions,
    /// Optional point-in-time snapshot target for read-only time-travel queries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_of: Option<SnapshotRef>,
    /// Bi-temporal valid-time visibility window (`Current` by default; composes with `as_of`).
    #[serde(default)]
    pub validity: ValidityScope,
    /// When `true`, increments ACT-R `access_count` & `last_accessed_at_ms` for returned Top-K hits
    /// in the bounded in-memory `AccessBuffer` (**0 OSS PUTs** on the read hot path!).
    #[serde(default)]
    pub record_access: bool,
    /// When `true`, attaches ES-style Query Phase vs Fetch Phase [`QueryProfile`] to [`QueryResponse`].
    #[serde(default)]
    pub profile: bool,
    /// Optional cooperative execution deadline in milliseconds (aborts with `DeadlineExceeded`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// Optional per-request overrides for ES-style circuit breakers and resource guardrails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrails: Option<QueryGuardrailsOverride>,
}

fn default_true() -> bool {
    true
}

fn default_scan_limit() -> usize {
    1024
}

fn default_agg_limit() -> usize {
    100
}

fn default_bulk_dml_limit() -> usize {
    10_000
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            text: None,
            vector: None,
            multi_vectors: Vec::new(),
            graph: None,
            top_k: 10,
            filter: None,
            rrf: RrfConfig::default(),
            time_decay: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
            rerank_exact: true,
            fulltext_options: FullTextOptions::default(),
            as_of: None,
            validity: ValidityScope::Current,
            record_access: false,
            profile: false,
            timeout_ms: None,
            guardrails: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredDoc {
    pub id: String,
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub vector_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_score: Option<f32>,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_vectors: BTreeMap<String, Vec<f32>>,
    pub attributes: BTreeMap<String, AttrValue>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default)]
    pub access_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_accessed_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub namespace: String,
    pub took_ms: f64,
    pub cache_status: CacheStatus,
    pub results: Vec<ScoredDoc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<QueryProfile>,
}

/// Prewarming hydration depth for [`KallimaEngine::warm_namespace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarmMode {
    /// Loads Manifest, WAL `DeltaOverlay`, deletion bitmaps, and `docs.kcol` metadata only.
    MetadataOnly,
    /// Loads metadata + `KRBQ` coarse centroids/directory/summaries (`vec_header.bin`) without
    /// downloading full `vec.idx` or `docs_vec.bin` (ideal for 1M+ cold vector namespaces).
    #[default]
    VectorCoarse,
    /// Full hydration: metadata + `ft.idx` + full `vec.idx` + lossless `docs_vec.bin`.
    Full,
}

/// Telemetry returned by [`KallimaEngine::warm_namespace`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarmReport {
    pub namespace: String,
    pub mode: WarmMode,
    pub cache_status: CacheStatus,
    pub epoch: u64,
    pub segment_count: usize,
    pub live_docs: usize,
    pub bytes_downloaded: u64,
    pub took_ms: f64,
}

/// Hard upper bound on concurrent per-namespace tasks spawned by [`KallimaEngine::multi_query`].
pub const MAX_MULTI_QUERY_CONCURRENCY: usize = 16;

/// Hard upper bound on documents mutated by a single [`KallimaEngine::delete_where`] or
/// [`KallimaEngine::patch_where`] call (protects 2C2G hosts from unbounded DML explosions).
pub const MAX_BULK_DML_LIMIT: usize = 50_000;

/// Maximum mutations committed per Conditional Put WAL batch during conditioned bulk DML.
pub const BULK_DML_WAL_CHUNK_SIZE: usize = 1_000;

fn default_multi_query_weight() -> f32 {
    1.0
}

fn default_multi_query_top_k() -> usize {
    10
}

fn default_multi_query_rrf_k() -> f32 {
    60.0
}

fn default_multi_query_concurrency() -> usize {
    8
}

/// One target namespace in a [`MultiQueryRequest`] with optional relative fusion weight and
/// optional per-namespace filter override.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiQueryTarget {
    pub namespace: String,
    /// Relative fusion weight applied to this namespace's ranked hits (`default = 1.0`, must be `> 0.0`).
    #[serde(default = "default_multi_query_weight")]
    pub weight: f32,
    /// Optional per-namespace filter overriding [`MultiQueryRequest::filter`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<Filter>,
}

impl MultiQueryTarget {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            weight: 1.0,
            filter: None,
        }
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }
}

/// Bounded parallel fan-out search across multiple namespaces with weighted cross-namespace RRF fusion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiQueryRequest {
    pub targets: Vec<MultiQueryTarget>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub multi_vectors: Vec<NamedVectorQuery>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<GraphQueryOptions>,
    #[serde(default)]
    pub filter: Option<Filter>,
    #[serde(default = "default_multi_query_top_k")]
    pub top_k: usize,
    /// Per-namespace `top_k` retrieved before cross-namespace RRF fusion (`default = (top_k * 2).max(20)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_namespace_top_k: Option<usize>,
    /// RRF constant `k` for cross-namespace weighted fusion (`default = 60.0`).
    #[serde(default = "default_multi_query_rrf_k")]
    pub rrf_k: f32,
    /// Maximum concurrent namespace queries (`clamped to 1..=MAX_MULTI_QUERY_CONCURRENCY`, default `8`).
    #[serde(default = "default_multi_query_concurrency")]
    pub max_concurrency: usize,
    #[serde(default)]
    pub rrf: RrfConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_decay: Option<TimeDecayConfig>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    #[serde(default = "default_true")]
    pub include_attributes: bool,
    #[serde(default)]
    pub include_vectors: bool,
    #[serde(default = "default_true")]
    pub rerank_exact: bool,
    #[serde(default)]
    pub fulltext_options: FullTextOptions,
    #[serde(default)]
    pub validity: ValidityScope,
    #[serde(default)]
    pub record_access: bool,
    /// When `true`, missing or deleted namespaces are marked `skipped = true` in telemetry instead of failing.
    #[serde(default)]
    pub skip_missing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrails: Option<QueryGuardrailsOverride>,
}

impl Default for MultiQueryRequest {
    fn default() -> Self {
        Self {
            targets: Vec::new(),
            text: None,
            vector: None,
            multi_vectors: Vec::new(),
            graph: None,
            filter: None,
            top_k: default_multi_query_top_k(),
            per_namespace_top_k: None,
            rrf_k: default_multi_query_rrf_k(),
            max_concurrency: default_multi_query_concurrency(),
            rrf: RrfConfig::default(),
            time_decay: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
            rerank_exact: true,
            fulltext_options: FullTextOptions::default(),
            validity: ValidityScope::Current,
            record_access: false,
            skip_missing: false,
            timeout_ms: None,
            guardrails: None,
        }
    }
}

/// Single fused document hit returned by [`KallimaEngine::multi_query`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiQueryHit {
    pub namespace: String,
    /// Cross-namespace weighted RRF score (`weight / (rrf_k + rank)`).
    pub fused_score: f32,
    /// Original within-namespace score from [`KallimaEngine::query`].
    pub namespace_score: f32,
    pub doc: ScoredDoc,
}

/// Per-namespace execution & cache-tier telemetry returned with [`MultiQueryResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiQueryNamespaceTelemetry {
    pub namespace: String,
    pub weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_status: Option<CacheStatus>,
    pub hits_returned: usize,
    pub took_ms: f64,
    pub skipped: bool,
}

/// Response returned by [`KallimaEngine::multi_query`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiQueryResponse {
    pub took_ms: f64,
    pub results: Vec<MultiQueryHit>,
    pub per_namespace: Vec<MultiQueryNamespaceTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteResult {
    pub namespace: String,
    pub wal_seq: u64,
    pub affected_count: usize,
}

/// Atomic bi-temporal fact revision request for [`KallimaEngine::supersede`] / `supersede_if`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupersedeRequest {
    pub old_id: String,
    pub new_doc: UpsertDoc,
    /// Optional explicit valid-time cutover in milliseconds (defaults to current engine clock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_at_ms: Option<i64>,
    /// Optional durable idempotency key preventing duplicate revisions on agent retries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

/// Outcome returned by [`KallimaEngine::supersede`] / `supersede_if`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupersedeResult {
    pub namespace: String,
    pub wal_seq: u64,
    pub old_id: String,
    pub new_id: String,
    pub effective_at_ms: i64,
    /// `true` when `idempotency_key` matched a previously committed supersede (0 WAL writes).
    pub deduplicated: bool,
}

/// Single version in an ordered memory lineage chain returned by [`KallimaEngine::lineage`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageEntry {
    pub doc: Document,
    pub is_head: bool,
    pub depth_from_root: usize,
}

/// Ordered revision chain from root ancestor (`depth_from_root = 0`) to latest head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageChain {
    pub namespace: String,
    pub requested_id: String,
    pub entries: Vec<LineageEntry>,
}

/// Conditioned snapshot-consistent bulk delete request for [`KallimaEngine::delete_where`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteWhereRequest {
    pub predicate: Expr,
    #[serde(default)]
    pub validity: ValidityScope,
    #[serde(default = "default_bulk_dml_limit")]
    pub limit: usize,
    #[serde(default)]
    pub condition: WriteCondition,
    #[serde(default)]
    pub dry_run: bool,
}

impl DeleteWhereRequest {
    pub fn new(predicate: Expr) -> Self {
        Self {
            predicate,
            validity: ValidityScope::Current,
            limit: default_bulk_dml_limit(),
            condition: WriteCondition::None,
            dry_run: false,
        }
    }
}

/// Conditioned snapshot-consistent bulk patch request for [`KallimaEngine::patch_where`].
/// Preserves every patched document's existing lossless vector without re-sending embeddings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchWhereRequest {
    pub predicate: Expr,
    #[serde(default)]
    pub validity: ValidityScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default)]
    pub set_attributes: BTreeMap<String, AttrValue>,
    #[serde(default)]
    pub unset_attributes: Vec<String>,
    #[serde(default)]
    pub ttl: PatchTtl,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
    #[serde(default = "default_bulk_dml_limit")]
    pub limit: usize,
    #[serde(default)]
    pub condition: WriteCondition,
    #[serde(default)]
    pub dry_run: bool,
}

impl PatchWhereRequest {
    pub fn new(predicate: Expr) -> Self {
        Self {
            predicate,
            validity: ValidityScope::Current,
            text: None,
            set_attributes: BTreeMap::new(),
            unset_attributes: Vec::new(),
            ttl: PatchTtl::Keep,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
            limit: default_bulk_dml_limit(),
            condition: WriteCondition::None,
            dry_run: false,
        }
    }
}

/// Telemetry & audit report returned by [`KallimaEngine::delete_where`] and [`KallimaEngine::patch_where`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkDmlReport {
    pub namespace: String,
    pub matched: usize,
    pub mutated: usize,
    pub truncated: bool,
    pub wal_batches: usize,
    pub last_wal_seq: Option<u64>,
    pub snapshot_epoch: u64,
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dry_run_ids: Vec<String>,
}

/// Turbopuffer-style grouped `Count` + SQL `SUM/AVG/MIN/MAX` aggregation request (`KallimaEngine::aggregate`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateRequest {
    pub filter: Option<Filter>,
    /// Optional frontend-agnostic Kleene 3-valued [`Expr`] predicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<Expr>,
    #[serde(default)]
    pub group_by: Vec<String>,
    /// Optional SQL-grade analytical metrics (`Count`, `Sum`, `Avg`, `Min`, `Max`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<AggMetric>,
    /// When true and grouping by a `StringList` tag field, counts each tag element separately.
    #[serde(default)]
    pub unwind_list: bool,
    #[serde(default = "default_agg_limit")]
    pub limit: usize,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    /// Optional point-in-time snapshot target for read-only time-travel aggregation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_of: Option<SnapshotRef>,
    /// Bi-temporal valid-time visibility window (`Current` by default).
    #[serde(default)]
    pub validity: ValidityScope,
    /// Optional per-request overrides for ES-style circuit breakers and resource guardrails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrails: Option<QueryGuardrailsOverride>,
}

impl Default for AggregateRequest {
    fn default() -> Self {
        Self {
            filter: None,
            expr: None,
            group_by: Vec::new(),
            metrics: Vec::new(),
            unwind_list: false,
            limit: 100,
            consistency: ConsistencyLevel::Strong,
            as_of: None,
            validity: ValidityScope::Current,
            guardrails: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateGroup {
    pub key: BTreeMap<String, Option<AttrValue>>,
    pub count: usize,
    /// Computed values for any requested `AggregateRequest::metrics` (`SUM/AVG/MIN/MAX/COUNT`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, ScalarValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateResponse {
    pub namespace: String,
    pub total_matched: usize,
    pub groups: Vec<AggregateGroup>,
    pub cache_status: CacheStatus,
    pub took_ms: f64,
}

/// Stateless keyset-paginated, sortable (`order_by`), snapshot-consistent (`ReadSnapshot`),
/// and column-pruned scan request (`KallimaEngine::scan`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanRequest {
    pub filter: Option<Filter>,
    /// Optional frontend-agnostic Kleene 3-valued [`Expr`] predicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<Expr>,
    /// Keyset cursor (`doc.id > after_id` in ascending lexicographical order, or last seen ID when sorted).
    pub after_id: Option<String>,
    #[serde(default = "default_scan_limit")]
    pub limit: usize,
    #[serde(default = "default_true")]
    pub include_text: bool,
    #[serde(default)]
    pub include_vectors: bool,
    #[serde(default = "default_true")]
    pub include_attributes: bool,
    /// Optional attribute column whitelist (when set, keeps only matching keys in `doc.attributes`).
    pub attribute_projection: Option<Vec<String>>,
    /// Optional multi-key sort specification (`ORDER BY`, canonical NaN / `NULLS LAST`, `doc_id` tie-break).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order_by: Vec<SortKey>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    /// Optional point-in-time snapshot target for read-only time-travel scans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_of: Option<SnapshotRef>,
    /// Bi-temporal valid-time visibility window (`Current` by default).
    #[serde(default)]
    pub validity: ValidityScope,
    /// Optional first-class immutable [`ReadSnapshot`] for consistent multi-page pagination under concurrent writes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<ReadSnapshot>,
    /// Optional per-request overrides for ES-style circuit breakers and resource guardrails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrails: Option<QueryGuardrailsOverride>,
}

impl Default for ScanRequest {
    fn default() -> Self {
        Self {
            filter: None,
            expr: None,
            after_id: None,
            limit: 1024,
            include_text: true,
            include_vectors: false,
            include_attributes: true,
            attribute_projection: None,
            order_by: Vec::new(),
            consistency: ConsistencyLevel::Strong,
            as_of: None,
            validity: ValidityScope::Current,
            snapshot: None,
            guardrails: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResponse {
    pub namespace: String,
    pub documents: Vec<Document>,
    pub next_cursor: Option<String>,
    /// Bound immutable [`ReadSnapshot`] returned for consistent subsequent cursor pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<ReadSnapshot>,
    pub cache_status: CacheStatus,
    pub took_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchReport {
    pub source_namespace: String,
    pub target_namespace: String,
    pub copied_segment_id: Option<String>,
    #[serde(default)]
    pub copied_segment_count: usize,
    pub copied_wal_count: usize,
    pub copied_bytes: u64,
}

/// Read-only object-storage & metadata X-Ray snapshot of a namespace returned by
/// [`KallimaEngine::inspect_namespace`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamespaceInspection {
    pub namespace: String,
    pub has_tombstone: bool,
    pub manifest_epoch_count: usize,
    pub oldest_manifest_epoch: Option<u64>,
    pub latest_manifest_epoch: Option<u64>,
    pub schema_version: Option<u32>,
    pub updated_at_ms: Option<i64>,
    pub compacted_wal_seq: u64,
    pub uncompacted_wal_count: usize,
    pub uncompacted_wal_seqs: Vec<u64>,
    pub uncompacted_wal_bytes: u64,
    pub vector_dim: Option<usize>,
    pub named_vector_dims: BTreeMap<String, usize>,
    pub distance_metric: Option<DistanceMetric>,
    pub total_live_docs: usize,
    pub total_segment_bytes: u64,
    pub segments: Vec<SegmentRef>,
    pub pending_gc_count: usize,
    pub pending_gc_eligible_count: usize,
    pub pinned_snapshots: Vec<PinnedSnapshot>,
    pub quota: Option<NamespaceQuota>,
    pub retention_ms: Option<i64>,
    pub schema: Option<NamespaceSchema>,
    pub column_catalog: ColumnCatalog,
    pub total_remote_objects: usize,
    pub total_remote_bytes: u64,
}

/// Read-only `--dry-run` compaction execution plan returned by [`KallimaEngine::plan_compaction`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionPlan {
    pub namespace: String,
    pub dry_run: bool,
    pub force_full: bool,
    pub would_perform: bool,
    pub reason: String,
    pub current_epoch: u64,
    pub uncompacted_wal_count: usize,
    pub uncompacted_wal_bytes: u64,
    pub segments_before: usize,
    pub total_segment_bytes: u64,
    pub del_bitmaps_active: usize,
    pub pending_gc_eligible: usize,
    pub pinned_snapshots_protected: usize,
}

/// Read-only `--dry-run` restore verification plan returned by [`KallimaEngine::plan_restore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestorePlan {
    pub namespace: String,
    pub dry_run: bool,
    pub current_epoch: u64,
    pub target_epoch: u64,
    pub next_epoch: u64,
    pub current_live_docs: usize,
    pub target_live_docs: usize,
    pub target_segment_count: usize,
    pub target_segment_bytes: u64,
    pub new_compacted_wal_seq: u64,
    pub skipped_wal_seqs: Vec<u64>,
    pub all_target_artifacts_present: bool,
    pub missing_artifacts: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EngineMetrics {
    pub cache: CacheMetrics,
    pub storage: StorageMetrics,
    pub compactions_completed: u64,
    pub compaction_conflicts: u64,
    pub ttl_purged_docs: u64,
    pub group_commit_batches: u64,
    pub group_commit_coalesced_requests: u64,
    pub backpressure_stalls: u64,
    /// Background compactions launched by the autonomous maintenance scheduler.
    pub auto_compactions_triggered: u64,
    /// Budgeted background orphan sweeps launched by the autonomous maintenance scheduler.
    pub auto_orphan_sweeps: u64,
    /// Transient-failure retries performed by the Layer 1 IO scheduler.
    pub io_retries: u64,
    /// Write requests currently waiting in ephemeral group-commit queues.
    pub pending_group_commit_writes: usize,
    /// Total read/write requests rejected due to per-namespace or default quota limits.
    pub quota_rejections: u64,
    /// Number of namespaces currently tracked in the bounded UsageLedger LRU.
    pub usage_tracked_namespaces: usize,
    /// Concurrent identical Range GETs collapsed via Range-level Single-Flight dedup.
    pub io_range_dedup_hits: u64,
    /// Hedged replica Range GETs issued to cut tail latency.
    pub io_hedged_reads: u64,
    /// Current reserved bytes across all unified MemoryManager pools.
    pub memory_used_bytes: u64,
    /// Global MemoryManager budget in bytes.
    pub memory_budget_bytes: u64,
    /// Cooperative memory eviction passes triggered.
    pub memory_evictions: u64,
    /// In-memory SegmentedBlockCache hits.
    pub block_cache_hits: u64,
    /// In-memory SegmentedBlockCache misses.
    pub block_cache_misses: u64,
    /// Individual local disk block evictions.
    pub disk_block_evictions: u64,
}

enum WriteReqKind {
    Upsert(Vec<UpsertDoc>, Vec<Option<i64>>),
    Patch(Vec<PatchDoc>),
    Delete(Vec<String>),
    Supersede(Box<SupersedeRequest>),
    UpsertEdges(Vec<UpsertEdge>),
    DeleteEdges(Vec<String>),
}

impl WriteReqKind {
    fn op_count(&self) -> usize {
        match self {
            WriteReqKind::Upsert(v, _) => v.len(),
            WriteReqKind::Patch(v) => v.len(),
            WriteReqKind::Delete(v) => v.len(),
            WriteReqKind::Supersede(_) => 2,
            WriteReqKind::UpsertEdges(v) => v.len(),
            WriteReqKind::DeleteEdges(v) => v.len(),
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            WriteReqKind::Upsert(docs, _) => docs
                .iter()
                .map(|d| {
                    let mut b = std::mem::size_of::<Document>() + 64 + d.id.len();
                    if let Some(ref t) = d.text {
                        b += t.len();
                    }
                    if let Some(ref v) = d.vector {
                        b += v.len() * std::mem::size_of::<f32>();
                    }
                    for (sp, v) in &d.named_vectors {
                        b += sp.len() + 48 + v.len() * std::mem::size_of::<f32>();
                    }
                    for (k, v) in &d.attributes {
                        b += k.len() + 48 + estimate_attr_heap_bytes(v);
                    }
                    b
                })
                .sum(),
            WriteReqKind::Patch(patches) => patches
                .iter()
                .map(|p| {
                    let mut b = 512 + p.id.len();
                    if let Some(ref t) = p.text {
                        b += t.len();
                    }
                    for (k, v) in &p.set_attributes {
                        b += k.len() + 48 + estimate_attr_heap_bytes(v);
                    }
                    b
                })
                .sum(),
            WriteReqKind::Delete(ids) => ids
                .iter()
                .map(|id| std::mem::size_of::<String>() + 32 + id.len())
                .sum(),
            WriteReqKind::Supersede(req) => {
                let d = &req.new_doc;
                let mut b =
                    std::mem::size_of::<Document>() * 2 + 128 + req.old_id.len() + d.id.len();
                if let Some(ref t) = d.text {
                    b += t.len();
                }
                if let Some(ref v) = d.vector {
                    b += v.len() * std::mem::size_of::<f32>();
                }
                for (sp, v) in &d.named_vectors {
                    b += sp.len() + 48 + v.len() * std::mem::size_of::<f32>();
                }
                for (k, v) in &d.attributes {
                    b += k.len() + 48 + estimate_attr_heap_bytes(v);
                }
                b
            }
            WriteReqKind::UpsertEdges(edges) => edges
                .iter()
                .map(|e| {
                    estimate_edge_heap_bytes(&EdgeRecord {
                        id: e.id.clone(),
                        src: e.src.clone(),
                        rel: e.rel.clone(),
                        dst: e.dst.clone(),
                        doc_id: e.doc_id.clone(),
                        weight: e.weight,
                        valid_from_ms: e.valid_from_ms,
                        valid_until_ms: e.valid_until_ms,
                        created_at_ms: 0,
                        updated_at_ms: 0,
                    })
                })
                .sum(),
            WriteReqKind::DeleteEdges(ids) => ids
                .iter()
                .map(|id| std::mem::size_of::<String>() + 32 + id.len())
                .sum(),
        }
    }
}

struct WriteCommitOutcome {
    wal_seq: u64,
    affected_count: usize,
    effective_at_ms: i64,
    deduplicated: bool,
    new_id: Option<String>,
}

struct QueuedWrite {
    req: WriteReqKind,
    condition: WriteCondition,
    op_count: usize,
    est_bytes: usize,
    handle: Arc<HotNamespace>,
    resp_tx: oneshot::Sender<Result<WriteCommitOutcome>>,
}

struct WriteQueueState {
    pending: VecDeque<QueuedWrite>,
    queued_ops: usize,
    queued_bytes: usize,
    flusher_active: bool,
}

struct NamespaceWriteQueue {
    inner: Mutex<WriteQueueState>,
    notify: Notify,
}

impl NamespaceWriteQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(WriteQueueState {
                pending: VecDeque::new(),
                queued_ops: 0,
                queued_bytes: 0,
                flusher_active: false,
            }),
            notify: Notify::new(),
        }
    }
}

/// Decrements the active group-commit flusher count on drop so `shutdown()` can observe drain.
struct FlusherGuard {
    inner: Arc<EngineInner>,
}

impl Drop for FlusherGuard {
    fn drop(&mut self) {
        self.inner.active_flushers.fetch_sub(1, Ordering::AcqRel);
        self.inner.flushers_idle.notify_waiters();
    }
}

#[derive(Clone)]
enum BatchDocState {
    Alive {
        created_at_ms: i64,
        updated_at_ms: i64,
        expires_at_ms: Option<i64>,
        valid_from_ms: Option<i64>,
        valid_until_ms: Option<i64>,
        superseded_by: Option<String>,
    },
    Dead,
}

struct EngineInner {
    cfg: EngineConfig,
    storage: Arc<StorageClient>,
    cache: Arc<NamespaceCacheManager>,
    compactor: Arc<Compactor>,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryManager>,
    block_cache: Arc<SegmentedBlockCache>,
    executor: Arc<RuntimeExecutor>,
    observability: Arc<ObservabilityHub>,
    ivf_window: Mutex<Option<lazy_vectors::CachedWindow>>,
    bg_compacting: Mutex<HashSet<String>>,
    write_queues: Mutex<HashMap<String, Arc<NamespaceWriteQueue>>>,
    group_commit_batches: AtomicU64,
    group_commit_coalesced_requests: AtomicU64,
    backpressure_stalls: AtomicU64,
    scheduler: Arc<MaintenanceScheduler>,
    shutdown_tx: watch::Sender<bool>,
    shutdown_rx: watch::Receiver<bool>,
    /// Join handles of the idle reaper and maintenance loops (taken by the first `shutdown()`).
    bg_tasks: Mutex<Option<BackgroundTasks>>,
    active_flushers: AtomicUsize,
    flushers_idle: Notify,
    queued_writes: AtomicUsize,
    usage: Arc<UsageLedger>,
    circuit_breakers: Arc<CircuitBreakerRegistry>,
    _egress_observer: Arc<crate::storage::EgressObserver>,
    ephemeral_cache_dir: Option<PathBuf>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        if let Some(ref dir) = self.ephemeral_cache_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

struct BackgroundTasks {
    reaper: Option<tokio::task::JoinHandle<()>>,
    maintenance: Option<tokio::task::JoinHandle<()>>,
}

/// Primary embedded facade for Kallima (`Layer 4`).
/// Cheaply cloneable (`Arc`-backed), thread-safe, and completely free of HTTP/daemon dependencies.
#[derive(Clone)]
pub struct KallimaEngine {
    inner: Arc<EngineInner>,
}

impl KallimaEngine {
    /// Opens a zero-config ephemeral in-memory `KallimaEngine` (3-second onboarding / tests).
    /// Automatically cleans up its temporary cache directory when dropped.
    pub fn open_in_memory() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("kallima_inmem_{}", ulid::Ulid::new()));
        let cfg = EngineConfig {
            storage: crate::config::StorageConfig::Memory,
            cache: crate::config::CacheConfig {
                dir: dir.clone(),
                idle_unload_secs: 0,
                ..crate::config::CacheConfig::default()
            },
            ..EngineConfig::default()
        };
        Self::open_internal(
            cfg,
            default_registry(),
            Arc::new(SystemClock),
            Arc::new(StorageClient::from_config_with_io(
                &crate::config::StorageConfig::Memory,
                crate::config::IoConfig::default(),
            )?),
            Some(dir),
            false,
        )
    }

    /// Opens an embedded `KallimaEngine` with default compiled-in backends and `SystemClock`.
    pub fn open(cfg: EngineConfig) -> Result<Self> {
        let mut storage = StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone())?;
        if let Some(ref master_hex) = cfg.encryption.master_key_hex {
            let key = crate::storage::parse_hex_key_32(master_hex)?;
            let key_id = cfg
                .encryption
                .key_id
                .clone()
                .unwrap_or_else(|| "default-kek".to_string());
            let kp = crate::storage::InMemoryKeyProvider::from_master_key(key_id, key);
            storage = storage.with_key_provider(Arc::new(kp));
        }
        let storage = Arc::new(storage);
        let registry = crate::index::registry_for_build(cfg.cluster_ivf_partitions);
        let clock = Arc::new(SystemClock);
        Self::open_internal(cfg, registry, clock, storage, None, true)
    }

    /// Opens an embedded `KallimaEngine` with custom `EngineRegistry`, `Clock`, and `StorageClient`
    /// (enables zero-friction custom backend drop-ins and deterministic clock/fault-injection testing).
    pub fn open_with(
        cfg: EngineConfig,
        registry: EngineRegistry,
        clock: Arc<dyn Clock>,
        storage: Arc<StorageClient>,
    ) -> Result<Self> {
        Self::open_internal(cfg, registry, clock, storage, None, false)
    }

    fn open_internal(
        cfg: EngineConfig,
        registry: EngineRegistry,
        clock: Arc<dyn Clock>,
        storage: Arc<StorageClient>,
        ephemeral_cache_dir: Option<PathBuf>,
        configured_store: bool,
    ) -> Result<Self> {
        // Fail fast if configured default engine IDs or tokenizer are not registered.
        let _ = registry.get_fulltext(&cfg.default_fulltext_engine)?;
        let _ = registry.get_vector(&cfg.default_vector_engine)?;
        validate_tokenizer_id(&cfg.default_tokenizer)?;
        if !(1..=8).contains(&cfg.low_dim_ivf_probe_multiplier) {
            return Err(KallimaError::InvalidArgument(
                "low_dim_ivf_probe_multiplier must be between 1 and 8".into(),
            ));
        }
        if !matches!(cfg.lazy_vector_concurrency, 1 | 2 | 4) {
            return Err(KallimaError::InvalidArgument(
                "lazy_vector_concurrency must be 1, 2 or 4".into(),
            ));
        }

        let memory = MemoryManager::new(cfg.runtime.memory_budget_bytes);
        let observability = ObservabilityHub::new(&cfg.observability, clock.clone());
        let block_cache = SegmentedBlockCache::with_row_policy(
            cfg.runtime.block_cache_bytes,
            memory.clone(),
            configured_store
                .then(|| crate::cache::lazy_rabitq::disk_rows::Policy::for_store(&cfg))
                .flatten(),
        );
        let executor = Arc::new(RuntimeExecutor::new(
            &cfg.runtime,
            Some(observability.clone()),
        )?);

        let storage = storage.for_engine(memory.clone(), observability.clone());

        let registry = Arc::new(registry);
        let cache = Arc::new(NamespaceCacheManager::new_with_runtime(
            cfg.cache.clone(),
            storage.clone(),
            registry.clone(),
            clock.clone(),
            memory.clone(),
            block_cache.clone(),
            cfg.runtime.metadata_disk_reserve_ratio,
        )?);
        // Register cooperative eviction ladder: BlockAndPartitionCache (0) -> HotReaders (1).
        memory.register_evictor(Arc::downgrade(&block_cache) as Weak<dyn MemoryEvictor>);
        memory.register_evictor(Arc::downgrade(&cache) as Weak<dyn MemoryEvictor>);

        let compactor = Arc::new(
            Compactor::new_with_runtime(
                cfg.compaction.clone(),
                cfg.default_fulltext_engine.clone(),
                cfg.default_vector_engine.clone(),
                cfg.default_tokenizer.clone(),
                storage.clone(),
                registry,
                cache.clone(),
                clock.clone(),
                memory.clone(),
                executor.clone(),
            )
            .with_scalar_segment_pruning(cfg.scalar_segment_pruning),
        );

        let idle_unload_secs = cfg.cache.idle_unload_secs;
        let scheduler = Arc::new(MaintenanceScheduler::new(
            cfg.scheduler.clone(),
            cfg.compaction.clone(),
            clock.clone(),
        ));
        let usage = Arc::new(UsageLedger::new(cfg.usage_max_tracked_namespaces));
        let circuit_breakers = CircuitBreakerRegistry::new();
        let egress_observer: Arc<crate::storage::EgressObserver> = {
            let usage_weak = Arc::downgrade(&usage);
            let clock_clone = clock.clone();
            Arc::new(move |ns: &str, bytes: u64| {
                if let Some(u) = usage_weak.upgrade() {
                    u.record_egress(ns, bytes, clock_clone.now_ms());
                }
            })
        };
        storage.add_egress_observer(Arc::downgrade(&egress_observer));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let inner = Arc::new(EngineInner {
            cfg,
            storage,
            cache,
            compactor,
            clock,
            memory,
            block_cache,
            executor,
            observability,
            ivf_window: Mutex::new(None),
            bg_compacting: Mutex::new(HashSet::new()),
            write_queues: Mutex::new(HashMap::new()),
            group_commit_batches: AtomicU64::new(0),
            group_commit_coalesced_requests: AtomicU64::new(0),
            backpressure_stalls: AtomicU64::new(0),
            scheduler,
            shutdown_tx,
            shutdown_rx,
            bg_tasks: Mutex::new(None),
            active_flushers: AtomicUsize::new(0),
            flushers_idle: Notify::new(),
            queued_writes: AtomicUsize::new(0),
            usage,
            circuit_breakers,
            _egress_observer: egress_observer,
            ephemeral_cache_dir,
        });

        // Background loops exist only while running inside a Tokio runtime (zero threads for
        // sync/FFI callers). Both exit on `shutdown()`; the reaper also exits when the engine is dropped.
        let mut tasks = BackgroundTasks {
            reaper: None,
            maintenance: None,
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            if idle_unload_secs > 0 {
                let weak = Arc::downgrade(&inner);
                let mut shutdown = inner.shutdown_rx.clone();
                let tick_secs = (idle_unload_secs / 2).clamp(1, 15);
                tasks.reaper = Some(tokio::spawn(async move {
                    let interval = Duration::from_secs(tick_secs);
                    loop {
                        tokio::select! {
                            _ = tokio::time::sleep(interval) => {}
                            _ = shutdown.changed() => break,
                        }
                        let Some(strong) = weak.upgrade() else {
                            break;
                        };
                        let _ = strong.cache.evict_idle_hot();
                    }
                }));
            }
            if inner.scheduler.enabled() {
                let weak = Arc::downgrade(&inner);
                let mut shutdown = inner.shutdown_rx.clone();
                tasks.maintenance = Some(tokio::spawn(async move {
                    loop {
                        let sleep_ms = weak
                            .upgrade()
                            .map_or(500, |s| s.scheduler.next_tick_sleep_ms());
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => {}
                            _ = shutdown.changed() => break,
                        }
                        let Some(strong) = weak.upgrade() else {
                            break;
                        };
                        let _ = strong
                            .scheduler
                            .run_tick(&strong.compactor, &strong.cache)
                            .await;
                    }
                }));
            }
        }
        if tasks.reaper.is_some() || tasks.maintenance.is_some() {
            *inner.bg_tasks.lock().unwrap_or_else(|e| e.into_inner()) = Some(tasks);
        }

        Ok(Self { inner })
    }

    /// Whether [`KallimaEngine::shutdown`] has been called (writes are rejected afterwards).
    pub fn is_shutdown(&self) -> bool {
        *self.inner.shutdown_rx.borrow()
    }

    /// Scheduler counters (dirty set size, triggers, surrenders, sweeps, LIST budget usage).
    pub fn scheduler_stats(&self) -> SchedulerStats {
        self.inner.scheduler.stats()
    }

    /// Cooperatively stops every background loop (idle reaper, maintenance scheduler) and lets
    /// in-flight compactions and ephemeral group-commit flushers finish draining before returning.
    /// Idempotent: additional calls return immediately. Reads stay valid; writes fail with
    /// `KallimaError::EngineClosed`.
    pub async fn shutdown(&self) {
        {
            let queues = self
                .inner
                .write_queues
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Flag first (under the queue lock) so no new flusher can be spawned past this point,
            // then wake sleeping flushers so they skip their coalescing window and drain.
            self.inner.shutdown_tx.send_replace(true);
            for q in queues.values() {
                q.notify.notify_one();
            }
        }
        let tasks = self
            .inner
            .bg_tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(tasks) = tasks {
            if let Some(h) = tasks.reaper {
                let _ = h.await;
            }
            if let Some(h) = tasks.maintenance {
                let _ = h.await;
            }
        }
        self.await_flushers_idle().await;
    }

    async fn await_flushers_idle(&self) {
        loop {
            if self.inner.active_flushers.load(Ordering::Acquire) == 0 {
                return;
            }
            let notified = self.inner.flushers_idle.notified();
            if self.inner.active_flushers.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }

    pub fn metrics(&self) -> EngineMetrics {
        let (compactions_completed, compaction_conflicts, ttl_purged_docs) =
            self.inner.compactor.stats();
        let stats = self.inner.scheduler.stats();
        let storage = self.inner.storage.metrics();
        let cache = self.inner.cache.metrics();
        let mem = self.inner.memory.stats();
        let bc = self.inner.block_cache.stats();
        let io_retries = storage.retries;
        let io_range_dedup_hits = storage.range_dedup_hits;
        let io_hedged_reads = storage.hedged_reads;
        let disk_block_evictions = cache.disk_block_evictions;
        EngineMetrics {
            cache,
            storage,
            compactions_completed,
            compaction_conflicts,
            ttl_purged_docs,
            group_commit_batches: self.inner.group_commit_batches.load(Ordering::Relaxed),
            group_commit_coalesced_requests: self
                .inner
                .group_commit_coalesced_requests
                .load(Ordering::Relaxed),
            backpressure_stalls: self.inner.backpressure_stalls.load(Ordering::Relaxed),
            auto_compactions_triggered: stats.auto_compactions_triggered,
            auto_orphan_sweeps: stats.auto_orphan_sweeps,
            io_retries,
            pending_group_commit_writes: self.inner.queued_writes.load(Ordering::Relaxed),
            quota_rejections: self.inner.usage.quota_rejections(),
            usage_tracked_namespaces: self.inner.usage.tracked_len(),
            io_range_dedup_hits,
            io_hedged_reads,
            memory_used_bytes: mem.used_bytes,
            memory_budget_bytes: mem.budget_bytes,
            memory_evictions: mem.total_evictions,
            block_cache_hits: bc.hits,
            block_cache_misses: bc.misses,
            disk_block_evictions,
        }
    }

    /// Renders live engine metrics, memory pools, and Prometheus Histograms (`_bucket`/`_sum`/`_count`)
    /// in standard Prometheus text exposition format (0.0.4). Zero HTTP daemon required.
    pub fn render_prometheus_text(&self) -> String {
        render_prometheus_text_full(
            &self.metrics(),
            &self.memory_stats(),
            &self.inner.observability,
        )
    }

    /// Direct reference to the unified [`MemoryManager`] (for inspection or deterministic OOM fault testing).
    pub fn memory_manager(&self) -> &Arc<MemoryManager> {
        &self.inner.memory
    }

    /// Direct reference to the per-store deterministic [`crate::storage::fault_inject::FaultInjector`]
    /// (compiled out with zero overhead in release builds without `--features failpoints`).
    #[cfg(any(test, feature = "failpoints"))]
    pub fn fault_injector(&self) -> &Arc<crate::storage::fault_inject::FaultInjector> {
        self.inner.storage.fault_injector()
    }

    /// Per-pool and global unified memory accounting snapshot.
    pub fn memory_stats(&self) -> MemoryStats {
        self.inner.memory.stats()
    }

    /// Direct reference to the isolated Query/Background [`RuntimeExecutor`].
    pub fn executor(&self) -> &Arc<RuntimeExecutor> {
        &self.inner.executor
    }

    /// Snapshot of Query CPU and Background CPU thread-pool telemetry.
    pub fn executor_stats(&self) -> ExecutorStats {
        self.inner.executor.stats()
    }

    /// Snapshot of the scan-resistant [`SegmentedBlockCache`] (Probation / Protected LRU).
    pub fn block_cache_stats(&self) -> BlockCacheStats {
        self.inner.block_cache.stats()
    }

    /// Snapshot of engine-wide ES-style pre-allocation circuit breaker & guardrail trips.
    pub fn circuit_breaker_stats(&self) -> CircuitBreakerStats {
        self.inner.circuit_breakers.stats()
    }

    /// Returns the engine's configured default [`QueryGuardrailsConfig`].
    pub fn guardrails_config(&self) -> &QueryGuardrailsConfig {
        &self.inner.cfg.guardrails
    }

    /// Pre-allocation circuit breaker validating multi-namespace query fan-out before spawning tasks.
    pub fn check_multi_query_fanout(
        &self,
        fanout: usize,
        override_cfg: Option<&QueryGuardrailsOverride>,
    ) -> Result<()> {
        let limits = self.inner.cfg.guardrails.apply_override(override_cfg);
        self.inner.circuit_breakers.check_fanout(&limits, fanout)
    }

    /// Prewarms `ns` into the Hot/Warm cache tiers using `IoPriority::Prewarm` (P2) and
    /// per-namespace Single-Flight deduplication so concurrent warmers never stampede storage.
    pub async fn warm_namespace(&self, ns: &str, mode: WarmMode) -> Result<WarmReport> {
        use tracing::Instrument;
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        let needs = match mode {
            WarmMode::MetadataOnly => SegmentNeeds::DOCS_ONLY,
            WarmMode::VectorCoarse => SegmentNeeds {
                fulltext: false,
                vector: true,
                lossless_vec: true,
                lazy_docs_ok: false,
                lazy_ft_ok: false,
                lazy_vec_ok: true,
                named_vectors: BTreeSet::new(),
                all_named_lossless: false,
                graph: false,
            },
            WarmMode::Full => SegmentNeeds::ALL,
        };
        let span = tracing::info_span!("kallima.warm_namespace", ns, ?mode);
        let t0 = Instant::now();
        let before_bytes = self.inner.storage.metrics().bytes_downloaded;
        let hydrated = crate::storage::with_io_priority(
            crate::storage::IoPriority::Prewarm,
            self.inner.cache.get_or_hydrate_with(ns, false, needs),
        )
        .instrument(span)
        .await?;

        let Some((handle, cache_status)) = hydrated else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };
        let after_bytes = self.inner.storage.metrics().bytes_downloaded;
        let (epoch, segment_count, live_docs) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            let seg_live: usize = st.manifest.segments.iter().map(|s| s.live_docs()).sum();
            let live = seg_live
                .saturating_add(st.delta.upserts.len())
                .saturating_sub(st.delta.deleted_ids.len());
            (st.manifest.epoch, st.manifest.segments.len(), live)
        };
        Ok(WarmReport {
            namespace: ns.to_string(),
            mode,
            cache_status,
            epoch,
            segment_count,
            live_docs,
            bytes_downloaded: after_bytes.saturating_sub(before_bytes),
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Pins `ns` in Hot RAM (hydrating via [`WarmMode::VectorCoarse`] if currently Cold/Warm),
    /// exempting it from Hot LRU, idle unload, memory-pressure eviction, and Disk LRU.
    /// Enforces `CacheConfig::max_pinned_namespaces` (`default = 8`). Returns `Ok(true)` if
    /// newly pinned or `Ok(false)` if already pinned.
    pub async fn pin_namespace(&self, ns: &str) -> Result<bool> {
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        if self.inner.cache.is_pinned(ns) {
            if self.inner.cache.peek_hot(ns).is_none() {
                let _ = self.warm_namespace(ns, WarmMode::VectorCoarse).await?;
            }
            return Ok(false);
        }
        let cap = self.inner.cache.max_pinned_namespaces();
        let current_pinned = self.inner.cache.pinned_namespaces().len();
        if cap == 0 || current_pinned >= cap {
            return Err(KallimaError::QuotaExceeded {
                namespace: ns.to_string(),
                resource: "pinned_namespaces",
                current: current_pinned as u64,
                limit: cap as u64,
            });
        }
        if self.inner.cache.peek_hot(ns).is_none() {
            let _ = self.warm_namespace(ns, WarmMode::VectorCoarse).await?;
        }
        self.inner.cache.pin_namespace(ns)
    }

    /// Unpins `ns`, making it eligible again for normal Hot LRU, idle unload, and Disk LRU eviction.
    /// Returns `Ok(true)` if `ns` was previously pinned.
    pub fn unpin_namespace(&self, ns: &str) -> Result<bool> {
        validate_namespace_id(ns)?;
        Ok(self.inner.cache.unpin_namespace(ns))
    }

    /// Returns the sorted list of currently pinned namespace IDs.
    pub fn pinned_namespaces(&self) -> Vec<String> {
        self.inner.cache.pinned_namespaces()
    }

    /// Executes a bounded parallel multi-namespace search fan-out (`max_concurrency` clamped to
    /// `1..=MAX_MULTI_QUERY_CONCURRENCY`) with deterministic weighted cross-namespace RRF fusion
    /// and per-namespace cache-tier telemetry.
    pub async fn multi_query(&self, req: MultiQueryRequest) -> Result<MultiQueryResponse> {
        use futures::stream::{self, StreamExt, TryStreamExt};
        use tracing::Instrument;

        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        let t0 = Instant::now();
        if req.targets.is_empty() {
            return Ok(MultiQueryResponse {
                took_ms: 0.0,
                results: Vec::new(),
                per_namespace: Vec::new(),
            });
        }

        // Enforce Slice 13 pre-allocation fan-out & top_k circuit breakers BEFORE spawning tasks!
        let limits = self
            .inner
            .cfg
            .guardrails
            .apply_override(req.guardrails.as_ref());
        self.inner
            .circuit_breakers
            .check_fanout(&limits, req.targets.len())?;
        self.inner
            .circuit_breakers
            .check_top_k(&limits, req.top_k)?;

        validate_query_scores(
            req.vector.as_deref(),
            &req.multi_vectors,
            req.graph.as_ref(),
            req.rrf,
        )?;
        if !req.rrf_k.is_finite() || req.rrf_k <= 0.0 {
            return Err(KallimaError::InvalidArgument(format!(
                "multi_query rrf_k must be finite and > 0, got {}",
                req.rrf_k
            )));
        }

        let mut seen_ns = HashSet::with_capacity(req.targets.len());
        for target in &req.targets {
            validate_namespace_id(&target.namespace)?;
            if !target.weight.is_finite() || target.weight <= 0.0 {
                return Err(KallimaError::InvalidArgument(format!(
                    "multi_query weight for '{}' must be finite and > 0, got {}",
                    target.namespace, target.weight
                )));
            }
            if !seen_ns.insert(target.namespace.as_str()) {
                return Err(KallimaError::InvalidArgument(format!(
                    "duplicate target namespace '{}' in multi_query",
                    target.namespace
                )));
            }
        }

        let conc = req
            .max_concurrency
            .clamp(1, MAX_MULTI_QUERY_CONCURRENCY)
            .min(req.targets.len());
        let mut per_ns_k = req
            .per_namespace_top_k
            .unwrap_or_else(|| req.top_k.saturating_mul(2).max(20))
            .max(req.top_k);
        if limits.max_top_k > 0 {
            per_ns_k = per_ns_k.min(limits.max_top_k.max(req.top_k));
        }

        let span = tracing::info_span!(
            "kallima.multi_query",
            targets = req.targets.len(),
            concurrency = conc,
            top_k = req.top_k
        );

        let shared_req = Arc::new(req);
        let engine = self.clone();

        let mut gathered: Vec<(usize, MultiQueryTarget, Option<QueryResponse>)> =
            stream::iter(
                shared_req
                    .targets
                    .iter()
                    .cloned()
                    .enumerate()
                    .collect::<Vec<_>>(),
            )
            .map(|(idx, target)| {
                let engine = engine.clone();
                let shared = shared_req.clone();
                async move {
                    let q_req = QueryRequest {
                        text: shared.text.clone(),
                        vector: shared.vector.clone(),
                        multi_vectors: shared.multi_vectors.clone(),
                        graph: shared.graph.clone(),
                        top_k: per_ns_k,
                        filter: target.filter.clone().or_else(|| shared.filter.clone()),
                        rrf: shared.rrf,
                        time_decay: shared.time_decay,
                        consistency: shared.consistency,
                        include_attributes: shared.include_attributes,
                        include_vectors: shared.include_vectors,
                        rerank_exact: shared.rerank_exact,
                        fulltext_options: shared.fulltext_options.clone(),
                        as_of: None,
                        validity: shared.validity,
                        record_access: shared.record_access,
                        profile: false,
                        timeout_ms: shared.timeout_ms,
                        guardrails: shared.guardrails.clone(),
                    };
                    match engine
                        .query_with_existence(&target.namespace, q_req, true)
                        .await
                    {
                        Ok(resp) => Ok((idx, target, Some(resp))),
                        Err(
                            KallimaError::NamespaceNotFound(_) | KallimaError::NamespaceDeleted(_),
                        ) if shared.skip_missing => Ok((idx, target, None)),
                        Err(e) => Err(e),
                    }
                }
            })
            .buffer_unordered(conc)
            .try_collect()
            .instrument(span)
            .await?;

        gathered.sort_by_key(|(idx, _, _)| *idx);

        let rrf_k = shared_req.rrf_k;
        let top_k = shared_req.top_k;
        let mut per_namespace = Vec::with_capacity(gathered.len());
        let mut all_hits: Vec<MultiQueryHit> = Vec::new();

        for (_idx, target, resp_opt) in gathered {
            match resp_opt {
                Some(resp) => {
                    let hits_returned = resp.results.len();
                    per_namespace.push(MultiQueryNamespaceTelemetry {
                        namespace: target.namespace.clone(),
                        weight: target.weight,
                        cache_status: Some(resp.cache_status),
                        hits_returned,
                        took_ms: resp.took_ms,
                        skipped: false,
                    });
                    for (rank_0, doc) in resp.results.into_iter().enumerate() {
                        let rank = (rank_0 + 1) as f32;
                        let fused_score = target.weight / (rrf_k + rank);
                        let namespace_score = doc.score;
                        all_hits.push(MultiQueryHit {
                            namespace: target.namespace.clone(),
                            fused_score,
                            namespace_score,
                            doc,
                        });
                    }
                }
                None => {
                    per_namespace.push(MultiQueryNamespaceTelemetry {
                        namespace: target.namespace,
                        weight: target.weight,
                        cache_status: None,
                        hits_returned: 0,
                        took_ms: 0.0,
                        skipped: true,
                    });
                }
            }
        }

        all_hits.sort_by(|a, b| {
            b.fused_score
                .total_cmp(&a.fused_score)
                .then_with(|| b.namespace_score.total_cmp(&a.namespace_score))
                .then_with(|| a.namespace.cmp(&b.namespace))
                .then_with(|| a.doc.id.cmp(&b.doc.id))
        });
        all_hits.truncate(top_k);

        Ok(MultiQueryResponse {
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            results: all_hits,
            per_namespace,
        })
    }

    /// Direct reference to the engine's [`CircuitBreakerRegistry`].
    pub fn circuit_breaker_registry(&self) -> &Arc<CircuitBreakerRegistry> {
        &self.inner.circuit_breakers
    }

    /// Returns recent slow queries exceeding `observability.slow_query_threshold_ms`.
    pub fn slow_queries(&self) -> Vec<QueryProfile> {
        self.inner.observability.slow_queries()
    }

    /// Lists all rolling latency heatmap metric names tracked by the engine.
    pub fn heatmap_metrics(&self) -> Vec<&'static str> {
        self.inner.observability.available_metrics()
    }

    /// Exports a structured JSON-serializable rolling latency heatmap snapshot for `metric`.
    pub fn latency_heatmap(&self, metric: &str) -> Option<HeatmapSnapshot> {
        self.inner.observability.heatmap(metric)
    }

    /// Renders a compact ANSI/ASCII terminal latency heatmap for `metric`.
    pub fn latency_heatmap_ascii(&self, metric: &str) -> Option<String> {
        self.inner.observability.heatmap_ascii(metric)
    }

    /// Renders a self-contained dark-mode interactive HTML latency heatmap for `metric`.
    pub fn latency_heatmap_html(&self, metric: &str) -> Option<String> {
        self.inner.observability.heatmap_html(metric)
    }

    /// Registers an optional sink invoked whenever a namespace usage entry is evicted or drained.
    pub fn set_usage_sink(&self, sink: Option<Arc<dyn UsageSink>>) {
        self.inner.usage.set_sink(sink);
    }

    /// Returns the live metering snapshot for `ns` if tracked in the bounded `UsageLedger`.
    pub fn namespace_usage(&self, ns: &str) -> Option<NamespaceUsageSnapshot> {
        self.inner.usage.snapshot(ns)
    }

    /// Returns snapshots for all namespaces currently tracked in the bounded `UsageLedger`.
    pub fn all_active_usage(&self) -> Vec<NamespaceUsageSnapshot> {
        self.inner.usage.all_active()
    }

    /// Drains all evicted usage snapshots plus current active snapshots (also notifying any `UsageSink`).
    pub fn drain_usage_events(&self) -> Vec<NamespaceUsageSnapshot> {
        self.inner.usage.drain_usage_events()
    }

    /// Bind an entire metadata operation, including all optimistic retries,
    /// to its first observed lifetime. A conflicting CAS must never rebase the
    /// caller's quota, DDL, pin or restore onto a replacement namespace.
    async fn mutation_listing(
        &self,
        ns: &str,
        expected: &mut Option<Option<String>>,
    ) -> Result<crate::storage::NamespaceRemoteListing> {
        let listing = self.inner.storage.inspect_namespace(ns).await?;
        let first = expected.get_or_insert_with(|| listing.generation.clone());
        if listing.has_tombstone || *first != listing.generation {
            return Err(KallimaError::NamespaceDeleted(ns.to_owned()));
        }
        Ok(listing)
    }

    // A metadata publication must not move the local cursor in the middle
    // of a refresh or a post-append position check.
    async fn install_hot_metadata(&self, ns: &str, committed: &Manifest) {
        if let Some(handle) = self
            .inner
            .cache
            .peek_hot(ns)
            .filter(|h| h.generation == committed.generation)
        {
            let _guard = handle.write_lock.lock().await;
            handle
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .install_metadata(committed);
        }
    }

    /// Persists (or clears when `None`) a per-namespace quota inside `Manifest` via atomic CAS.
    /// Creates epoch 0 for an empty namespace and competes for epoch 1 with the first WAL compaction; consumes 0 B RAM when dormant.
    pub async fn set_namespace_quota(
        &self,
        ns: &str,
        quota: Option<NamespaceQuota>,
    ) -> Result<u64> {
        reject_sys_table_mutation(ns, "set_namespace_quota")?;
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        let normalized_quota = quota.filter(|q| !q.is_empty());

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let committed = match load_listed_manifest(&self.inner.storage, ns, &listing).await? {
                None => {
                    let mut m = Manifest::new_empty(ns, now_ms);
                    m.quota = normalized_quota.clone();
                    match publish_first_metadata(&self.inner.storage, ns, m, &listing).await {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Some(base) => {
                    let mut next = base.clone();
                    next.schema_version = MANIFEST_SCHEMA_VERSION;
                    next.epoch = base.epoch.saturating_add(1);
                    next.navigation.clear();
                    next.quota = normalized_quota.clone();
                    next.updated_at_ms = now_ms;
                    let del_after =
                        now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
                    push_pending_gc_dedup(
                        &mut next.pending_gc,
                        StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                        del_after,
                    );
                    match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch)
                        .await
                    {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
            };

            self.install_hot_metadata(ns, &committed).await;
            // Only update the cached quota if `ns` is already tracked in UsageLedger (0 RAM for dormant!).
            if self.inner.usage.snapshot(ns).is_some() {
                self.inner.usage.cache_quota(ns, committed.quota.clone());
            }
            return Ok(committed.epoch);
        }

        Err(KallimaError::ConflictExhausted(format!(
            "set_namespace_quota({ns}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Reads the durable per-namespace quota from the latest remote Manifest (0 segment hydration).
    pub async fn get_namespace_quota(&self, ns: &str) -> Result<Option<NamespaceQuota>> {
        validate_namespace_id(ns)?;
        Ok(load_latest_manifest(&self.inner.storage, ns)
            .await?
            .and_then(|m| m.quota))
    }

    /// Configures (or clears when `None`) the per-namespace time-travel retention window in ms.
    /// Superseded manifests and segments are retained for at least
    /// `max(compaction.gc_grace_period_secs * 1000, retention_ms)` before GC deletes them.
    pub async fn set_namespace_retention(
        &self,
        ns: &str,
        retention_ms: Option<i64>,
    ) -> Result<u64> {
        reject_sys_table_mutation(ns, "set_namespace_retention")?;
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        if retention_ms.is_some_and(|r| r < 0) {
            return Err(KallimaError::InvalidArgument(
                "retention_ms must be non-negative".into(),
            ));
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let committed = match load_listed_manifest(&self.inner.storage, ns, &listing).await? {
                None => {
                    let mut m = Manifest::new_empty(ns, now_ms);
                    m.retention_ms = retention_ms;
                    match publish_first_metadata(&self.inner.storage, ns, m, &listing).await {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Some(base) => {
                    let mut next = base.clone();
                    next.schema_version = MANIFEST_SCHEMA_VERSION;
                    next.epoch = base.epoch.saturating_add(1);
                    next.navigation.clear();
                    next.retention_ms = retention_ms;
                    next.updated_at_ms = now_ms;
                    let del_after =
                        now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
                    push_pending_gc_dedup(
                        &mut next.pending_gc,
                        StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                        del_after,
                    );
                    match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch)
                        .await
                    {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
            };

            self.install_hot_metadata(ns, &committed).await;
            return Ok(committed.epoch);
        }

        Err(KallimaError::ConflictExhausted(format!(
            "set_namespace_retention({ns}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Reads the durable per-namespace time-travel retention window in ms.
    pub async fn get_namespace_retention(&self, ns: &str) -> Result<Option<i64>> {
        validate_namespace_id(ns)?;
        Ok(load_latest_manifest(&self.inner.storage, ns)
            .await?
            .and_then(|m| m.retention_ms))
    }

    /// Sets (or clears when `None`) the per-namespace attribute schema via atomic Manifest CAS.
    /// Disallows destructive type narrowing when evolving in `SchemaMode::Strict`.
    /// Existing segments are NOT rewritten; read-time defaults apply transparently over older segments.
    pub async fn set_namespace_schema(
        &self,
        ns: &str,
        schema: Option<NamespaceSchema>,
    ) -> Result<u64> {
        reject_sys_table_mutation(ns, "set_namespace_schema")?;
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        let mut normalized = schema;
        if let Some(ref mut s) = normalized {
            s.validate_and_normalize()?;
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let base_opt = load_listed_manifest(&self.inner.storage, ns, &listing).await?;

            let committed = match base_opt {
                None => {
                    let has_existing_docs = !listing.wal_seqs.is_empty();
                    if let Some(ref s) = normalized {
                        s.validate_evolution_from(None, has_existing_docs)?;
                    }
                    let mut m = Manifest::new_empty(ns, now_ms);
                    m.schema = normalized.clone();
                    if let Some(ref s) = normalized {
                        m.column_catalog.sync_schema(s, m.epoch)?;
                    }
                    match publish_first_metadata(&self.inner.storage, ns, m, &listing).await {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Some(base) => {
                    let has_existing_docs = base.total_live_docs() > 0
                        || listing
                            .wal_seqs
                            .iter()
                            .any(|&seq| seq > base.compacted_wal_seq);
                    if let Some(ref s) = normalized {
                        s.validate_evolution_from(base.schema.as_ref(), has_existing_docs)?;
                    }
                    let mut next = base.clone();
                    next.schema_version = MANIFEST_SCHEMA_VERSION;
                    next.epoch = base.epoch.saturating_add(1);
                    next.navigation.clear();
                    if next.column_catalog.is_empty() && !base.segments.is_empty() {
                        self.adopt_legacy_segment_columns(
                            ns,
                            &base,
                            &mut next.column_catalog,
                            next.epoch,
                        )
                        .await?;
                    }
                    if let Some(ref s) = normalized {
                        next.column_catalog.sync_schema(s, next.epoch)?;
                    }
                    next.schema = normalized.clone();
                    next.updated_at_ms = now_ms;
                    let del_after =
                        now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
                    push_pending_gc_dedup(
                        &mut next.pending_gc,
                        StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                        del_after,
                    );
                    match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch)
                        .await
                    {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
            };

            self.install_hot_metadata(ns, &committed).await;
            return Ok(committed.epoch);
        }

        Err(KallimaError::ConflictExhausted(format!(
            "set_namespace_schema({ns}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Reads the durable per-namespace attribute schema from the latest remote Manifest.
    pub async fn get_namespace_schema(&self, ns: &str) -> Result<Option<NamespaceSchema>> {
        validate_namespace_id(ns)?;
        Ok(load_latest_manifest(&self.inner.storage, ns)
            .await?
            .and_then(|m| m.schema))
    }

    /// Reads the durable per-namespace immutable `ColumnId` catalog from the latest remote Manifest.
    pub async fn get_column_catalog(&self, ns: &str) -> Result<ColumnCatalog> {
        validate_namespace_id(ns)?;
        Ok(load_latest_manifest(&self.inner.storage, ns)
            .await?
            .map(|m| m.column_catalog)
            .unwrap_or_default())
    }

    /// Online DDL: adds a brand-new typed column with a freshly allocated immutable `ColumnId >= 1`
    /// via Manifest CAS (zero segment rewrites; never reuses any previously retired `ColumnId`).
    pub async fn add_column(&self, ns: &str, name: &str, spec: FieldSpec) -> Result<u64> {
        reject_sys_table_mutation(ns, "add_column")?;
        validate_namespace_id(ns)?;
        validate_column_name(name)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        // Validate & normalize `spec` (including coercing `default_value`) before touching storage.
        let mut probe_schema = NamespaceSchema::new(SchemaMode::Flexible).with_field(name, spec);
        probe_schema.validate_and_normalize()?;
        let normalized_spec = probe_schema
            .fields
            .remove(name)
            .ok_or_else(|| KallimaError::InvalidArgument("normalized FieldSpec vanished".into()))?;

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let base_opt = load_listed_manifest(&self.inner.storage, ns, &listing).await?;

            let committed = match base_opt {
                None => {
                    let has_existing_docs = !listing.wal_seqs.is_empty();
                    let next_schema = NamespaceSchema::new(SchemaMode::Flexible)
                        .with_field(name, normalized_spec.clone());
                    next_schema.validate_evolution_from(None, has_existing_docs)?;
                    let mut m = Manifest::new_empty(ns, now_ms);
                    m.column_catalog.add_column(
                        name,
                        normalized_spec.field_type.to_dtype(),
                        normalized_spec.default_value.clone(),
                        m.epoch,
                    )?;
                    m.schema = Some(next_schema);
                    match publish_first_metadata(&self.inner.storage, ns, m, &listing).await {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Some(base) => {
                    let has_existing_docs = base.total_live_docs() > 0
                        || listing
                            .wal_seqs
                            .iter()
                            .any(|&seq| seq > base.compacted_wal_seq);
                    let mut next = base.clone();
                    next.schema_version = MANIFEST_SCHEMA_VERSION;
                    next.epoch = base.epoch.saturating_add(1);
                    next.navigation.clear();
                    if next.column_catalog.is_empty() && !base.segments.is_empty() {
                        self.adopt_legacy_segment_columns(
                            ns,
                            &base,
                            &mut next.column_catalog,
                            next.epoch,
                        )
                        .await?;
                    }
                    if let Some(ref existing_schema) = base.schema {
                        if existing_schema.fields.contains_key(name) {
                            return Err(KallimaError::AlreadyExists(format!(
                                "column '{name}' already exists in schema of namespace '{ns}'"
                            )));
                        }
                    }
                    let mut next_schema = base
                        .schema
                        .clone()
                        .unwrap_or_else(|| NamespaceSchema::new(SchemaMode::Flexible));
                    next_schema
                        .fields
                        .insert(name.to_string(), normalized_spec.clone());
                    next_schema.validate_evolution_from(base.schema.as_ref(), has_existing_docs)?;

                    next.column_catalog.add_column(
                        name,
                        normalized_spec.field_type.to_dtype(),
                        normalized_spec.default_value.clone(),
                        next.epoch,
                    )?;
                    next.schema = Some(next_schema);
                    next.updated_at_ms = now_ms;
                    let del_after =
                        now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
                    push_pending_gc_dedup(
                        &mut next.pending_gc,
                        StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                        del_after,
                    );
                    match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch)
                        .await
                    {
                        Ok(saved) => saved,
                        Err(
                            KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_),
                        ) => {
                            occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
            };

            self.install_hot_metadata(ns, &committed).await;
            return Ok(committed.epoch);
        }

        Err(KallimaError::ConflictExhausted(format!(
            "add_column({ns}, {name}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Online DDL: renames an active column `old_name -> new_name` preserving its immutable `ColumnId`
    /// with **zero segment rewrites**. Automatically seals any pending WALs first so pre-rename docs
    /// are frozen with immutable `ColumnId`s while post-rename WAL writes use `new_name`.
    pub async fn rename_column(&self, ns: &str, old_name: &str, new_name: &str) -> Result<u64> {
        reject_sys_table_mutation(ns, "rename_column")?;
        validate_namespace_id(ns)?;
        validate_column_name(old_name)?;
        validate_column_name(new_name)?;
        if old_name == new_name {
            return Err(KallimaError::InvalidArgument(format!(
                "rename_column source and target are identical ('{old_name}')"
            )));
        }
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let base_opt = load_listed_manifest(&self.inner.storage, ns, &listing).await?;
            let has_uncompacted_wals = match &base_opt {
                None => !listing.wal_seqs.is_empty(),
                Some(b) => listing.wal_seqs.iter().any(|&s| s > b.compacted_wal_seq),
            };
            if has_uncompacted_wals {
                let _ = self.compact(ns).await?;
                continue;
            }

            let hot_handle = self
                .inner
                .cache
                .peek_hot(ns)
                .filter(|h| h.generation == listing.generation);
            let _wguard = match &hot_handle {
                Some(h) => Some(h.write_lock.lock().await),
                None => None,
            };

            // Re-verify under local write lock that no new WAL landed after sealing.
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let Some(base) = load_listed_manifest(&self.inner.storage, ns, &listing).await? else {
                return Err(KallimaError::InvalidArgument(format!(
                    "cannot rename unknown column '{old_name}' in empty namespace '{ns}'"
                )));
            };
            if listing.wal_seqs.iter().any(|&s| s > base.compacted_wal_seq) {
                drop(_wguard);
                let _ = self.compact(ns).await?;
                continue;
            }

            let now_ms = self.inner.clock.now_ms();
            let mut next = base.clone();
            next.schema_version = MANIFEST_SCHEMA_VERSION;
            next.epoch = base.epoch.saturating_add(1);
            next.navigation.clear();
            if next.column_catalog.active_entry(old_name).is_none() {
                if !base.segments.is_empty() {
                    self.adopt_legacy_segment_columns(
                        ns,
                        &base,
                        &mut next.column_catalog,
                        next.epoch,
                    )
                    .await?;
                }
                if let Some(ref s) = base.schema {
                    next.column_catalog.sync_schema(s, next.epoch)?;
                }
            }

            next.column_catalog.rename_column(old_name, new_name)?;
            if let Some(ref mut schema) = next.schema {
                if let Some(spec) = schema.fields.remove(old_name) {
                    schema.fields.insert(new_name.to_string(), spec);
                }
            }
            next.updated_at_ms = now_ms;
            let del_after = now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
            push_pending_gc_dedup(
                &mut next.pending_gc,
                StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                del_after,
            );

            match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch).await {
                Ok(committed) => {
                    if let Some(ref handle) = hot_handle {
                        let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                        st.install_metadata(&committed);
                    }
                    return Ok(committed.epoch);
                }
                Err(KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_)) => {
                    drop(_wguard);
                    occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "rename_column({ns}, {old_name} -> {new_name}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Online DDL: drops an active column (permanently retiring its `ColumnId` into
    /// `dropped_columns`) or masks an unpromoted `_overflow` key with **zero segment rewrites**.
    /// Automatically seals any pending WALs first so pre-drop data is cleanly isolated by `ColumnId`.
    pub async fn drop_column(&self, ns: &str, name: &str) -> Result<u64> {
        reject_sys_table_mutation(ns, "drop_column")?;
        validate_namespace_id(ns)?;
        validate_column_name(name)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let base_opt = load_listed_manifest(&self.inner.storage, ns, &listing).await?;
            let has_uncompacted_wals = match &base_opt {
                None => !listing.wal_seqs.is_empty(),
                Some(b) => listing.wal_seqs.iter().any(|&s| s > b.compacted_wal_seq),
            };
            if has_uncompacted_wals {
                let _ = self.compact(ns).await?;
                continue;
            }

            let hot_handle = self
                .inner
                .cache
                .peek_hot(ns)
                .filter(|h| h.generation == listing.generation);
            let _wguard = match &hot_handle {
                Some(h) => Some(h.write_lock.lock().await),
                None => None,
            };

            let listing = self.mutation_listing(ns, &mut generation).await?;
            let Some(base) = load_listed_manifest(&self.inner.storage, ns, &listing).await? else {
                return Err(KallimaError::InvalidArgument(format!(
                    "cannot drop unknown column '{name}' in empty namespace '{ns}'"
                )));
            };
            if listing.wal_seqs.iter().any(|&s| s > base.compacted_wal_seq) {
                drop(_wguard);
                let _ = self.compact(ns).await?;
                continue;
            }

            let now_ms = self.inner.clock.now_ms();
            let mut next = base.clone();
            next.schema_version = MANIFEST_SCHEMA_VERSION;
            next.epoch = base.epoch.saturating_add(1);
            next.navigation.clear();
            if next.column_catalog.active_entry(name).is_none() {
                if !base.segments.is_empty() {
                    self.adopt_legacy_segment_columns(
                        ns,
                        &base,
                        &mut next.column_catalog,
                        next.epoch,
                    )
                    .await?;
                }
                if let Some(ref s) = base.schema {
                    next.column_catalog.sync_schema(s, next.epoch)?;
                }
            }

            if next.column_catalog.active_entry(name).is_some() {
                let _ = next.column_catalog.drop_column(name, next.epoch)?;
            } else if self.segments_contain_overflow_key(ns, &base, name).await? {
                next.column_catalog.drop_overflow_key(name)?;
            } else {
                // Emits crisp DuckDB-style `"Did you mean '...'?"` diagnostic.
                let _ = next.column_catalog.drop_column(name, next.epoch)?;
            }

            if let Some(ref mut schema) = next.schema {
                schema.fields.remove(name);
            }
            next.updated_at_ms = now_ms;
            let del_after = now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
            push_pending_gc_dedup(
                &mut next.pending_gc,
                StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                del_after,
            );

            match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch).await {
                Ok(committed) => {
                    if let Some(ref handle) = hot_handle {
                        let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                        st.install_metadata(&committed);
                    }
                    return Ok(committed.epoch);
                }
                Err(KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_)) => {
                    drop(_wguard);
                    occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "drop_column({ns}, {name}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Adopts any pre-Slice-15 untagged (`column_id == None`) physical columns from `base.segments`
    /// into `catalog` so subsequent online DDL binds/masks legacy segments cleanly.
    async fn adopt_legacy_segment_columns(
        &self,
        ns: &str,
        base: &Manifest,
        catalog: &mut ColumnCatalog,
        epoch: u64,
    ) -> Result<()> {
        let physical = generation_ns(ns, base.generation.as_deref());
        for seg_ref in &base.segments {
            let seg_dir = self.inner.cache.seg_cache_dir(&physical, &seg_ref.seg_id);
            let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
            if !kcol_path.exists() {
                self.inner
                    .cache
                    .materialize_segment_components(&physical, seg_ref, SegmentNeeds::DOCS_ONLY)
                    .await?;
            }
            if kcol_path.exists() {
                let kcol = KcolReader::open(&kcol_path)?;
                for (col_name, col_dt) in kcol.untagged_columns() {
                    if !catalog.is_legacy_name_retired(&col_name)
                        && !catalog.columns.contains_key(&col_name)
                    {
                        catalog.adopt_legacy_column(&col_name, col_dt, epoch)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if any segment in `base.segments` contains an active `_overflow` key named `name`.
    async fn segments_contain_overflow_key(
        &self,
        ns: &str,
        base: &Manifest,
        name: &str,
    ) -> Result<bool> {
        if base.column_catalog.is_overflow_name_dropped(name) {
            return Ok(false);
        }
        let exists_filter = Filter::Exists {
            field: name.to_string(),
        };
        let physical = generation_ns(ns, base.generation.as_deref());
        for seg_ref in &base.segments {
            let seg_dir = self.inner.cache.seg_cache_dir(&physical, &seg_ref.seg_id);
            let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
            if !kcol_path.exists() {
                self.inner
                    .cache
                    .materialize_segment_components(&physical, seg_ref, SegmentNeeds::DOCS_ONLY)
                    .await?;
            }
            if kcol_path.exists() {
                let kcol = KcolReader::open(&kcol_path)?;
                if kcol.has_overflow_column() {
                    let bs = kcol.evaluate_filter_bitset_with_catalog(
                        Some(&exists_filter),
                        i64::MIN,
                        Some(&base.column_catalog),
                    )?;
                    if !bs.is_empty() {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Creates or updates a named immutable snapshot tag pointing to `ns`'s current state.
    /// Automatically compacts any pending uncompacted WALs first so the pinned epoch captures
    /// every committed write durably and protects its manifest, `.kseg`, and `.del` objects from GC.
    pub async fn pin_snapshot(
        &self,
        ns: &str,
        name: &str,
        ttl_secs: Option<u64>,
    ) -> Result<PinnedSnapshot> {
        reject_sys_table_mutation(ns, "pin_snapshot")?;
        validate_namespace_id(ns)?;
        validate_snapshot_name(name)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let listing = self.mutation_listing(ns, &mut generation).await?;
            if listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty() {
                return Err(KallimaError::NamespaceNotFound(ns.to_string()));
            }

            let base_opt = load_listed_manifest(&self.inner.storage, ns, &listing).await?;
            let max_wal = listing.wal_seqs.last().copied().unwrap_or(0);
            let needs_flush = match base_opt {
                None => true,
                Some(ref m) => max_wal > m.compacted_wal_seq,
            };
            if needs_flush {
                match self.inner.compactor.compact_namespace(ns).await {
                    Ok(_) => continue,
                    Err(KallimaError::PreconditionFailed(_)) => {
                        occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }

            let Some(base) = base_opt else {
                continue;
            };

            let now_ms = self.inner.clock.now_ms();
            let expires_at_ms =
                ttl_secs.map(|s| now_ms.saturating_add((s as i64).saturating_mul(1000)));
            let pin = PinnedSnapshot {
                name: name.to_string(),
                epoch: base.epoch,
                created_at_ms: now_ms,
                expires_at_ms,
            };

            let mut next = base.clone();
            next.schema_version = MANIFEST_SCHEMA_VERSION;
            next.epoch = base.epoch.saturating_add(1);
            next.navigation.clear();
            next.updated_at_ms = now_ms;
            next.pinned_snapshots.retain(|_, p| p.is_active(now_ms));
            next.pinned_snapshots.insert(name.to_string(), pin.clone());
            // Record `base.epoch` in `pending_gc` so once `"name"` is unpinned or expires,
            // Compactor GC reclaims the old manifest cleanly. While active, `collect_pinned_protected_keys`
            // strictly prevents deletion of `base.epoch` and all its segments!
            let del_after = now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
            push_pending_gc_dedup(
                &mut next.pending_gc,
                StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                del_after,
            );

            match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch).await {
                Ok(committed) => {
                    self.install_hot_metadata(ns, &committed).await;
                    return Ok(pin);
                }
                Err(KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_)) => {
                    occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "pin_snapshot({ns}, {name}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Removes a named snapshot pin, allowing Compactor GC to reclaim any objects exclusively
    /// retained by that snapshot on subsequent compaction cycles.
    pub async fn unpin_snapshot(&self, ns: &str, name: &str) -> Result<bool> {
        reject_sys_table_mutation(ns, "unpin_snapshot")?;
        validate_namespace_id(ns)?;
        validate_snapshot_name(name)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let listing = self.mutation_listing(ns, &mut generation).await?;
            let Some(base) = load_listed_manifest(&self.inner.storage, ns, &listing).await? else {
                return Ok(false);
            };
            if !base.pinned_snapshots.contains_key(name) {
                return Ok(false);
            }
            let now_ms = self.inner.clock.now_ms();
            let mut next = base.clone();
            next.schema_version = MANIFEST_SCHEMA_VERSION;
            next.epoch = base.epoch.saturating_add(1);
            next.navigation.clear();
            next.updated_at_ms = now_ms;
            next.pinned_snapshots.remove(name);
            let del_after = now_ms.saturating_add(self.effective_grace_ms(next.retention_ms));
            push_pending_gc_dedup(
                &mut next.pending_gc,
                StorageClient::manifest_epoch_rel_key(ns, base.epoch),
                del_after,
            );

            match commit_from_validated_base(&self.inner.storage, ns, &next, base.epoch).await {
                Ok(committed) => {
                    self.install_hot_metadata(ns, &committed).await;
                    return Ok(true);
                }
                Err(KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_)) => {
                    occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "unpin_snapshot({ns}, {name}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Lists all retained historical manifest epochs for `ns` (ascending by epoch),
    /// annotated with any active named snapshot tags pointing to each epoch.
    pub async fn list_snapshots(&self, ns: &str) -> Result<Vec<SnapshotInfo>> {
        validate_namespace_id(ns)?;
        let listing = self.inner.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let epochs = &listing.manifest_epochs;
        if epochs.is_empty() {
            return Ok(Vec::new());
        }

        let now_ms = self.inner.clock.now_ms();
        let mut epoch_tags: HashMap<u64, Vec<String>> = HashMap::new();
        if let Some(latest) = load_listed_manifest(&self.inner.storage, ns, &listing).await? {
            for (tag, snap) in &latest.pinned_snapshots {
                if snap.is_active(now_ms) {
                    epoch_tags.entry(snap.epoch).or_default().push(tag.clone());
                }
            }
        }
        for tags in epoch_tags.values_mut() {
            tags.sort();
        }

        let mut out = Vec::with_capacity(epochs.len());
        for &ep in epochs {
            if let Some(m) =
                load_manifest_epoch_in(&self.inner.storage, ns, ep, listing.generation.as_deref())
                    .await?
            {
                out.push(SnapshotInfo {
                    epoch: m.epoch,
                    updated_at_ms: m.updated_at_ms,
                    live_docs: m.total_live_docs(),
                    segment_count: m.segments.len(),
                    total_segment_bytes: m.total_segment_bytes(),
                    pinned_names: epoch_tags.remove(&m.epoch).unwrap_or_default(),
                });
            }
        }
        Ok(out)
    }

    /// O(1) zero-rebuild Git-revert restore to `target`:
    /// commits a NEW `epoch + 1` Manifest copying `target`'s `segments`, `vector_dim`, `distance_metric`,
    /// and `schema`, and advancing `compacted_wal_seq` past all existing WALs so stale post-target
    /// WALs are cleanly ignored while prior history and pinned snapshots remain intact.
    pub async fn restore_namespace(&self, ns: &str, target: SnapshotRef) -> Result<Manifest> {
        reject_sys_table_mutation(ns, "restore_namespace")?;
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let hot_handle = self.inner.cache.peek_hot(ns);
        let _wguard = match hot_handle.as_ref() {
            Some(h) => Some(h.write_lock.lock().await),
            None => None,
        };

        let mut generation = None;
        for attempt in 0..MAX_OCC_RETRIES {
            let listing = self.mutation_listing(ns, &mut generation).await?;
            if let Some(handle) = &hot_handle {
                self.inner.cache.check_generation(handle, &listing)?;
            }
            let Some(latest_ep) = listing.latest_manifest_epoch else {
                return Err(KallimaError::NamespaceNotFound(ns.to_string()));
            };
            let Some(latest) = load_manifest_epoch_in(
                &self.inner.storage,
                ns,
                latest_ep,
                listing.generation.as_deref(),
            )
            .await?
            else {
                occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                continue;
            };

            let (target_manifest, _) = self.resolve_snapshot_manifest(ns, &target).await?;
            ensure_restore_reachable(
                &self.inner.storage,
                ns,
                &latest,
                &target_manifest,
                self.inner.clock.now_ms(),
            )
            .await?;
            let physical = generation_ns(ns, latest.generation.as_deref());

            // Verify every artifact referenced by `target_manifest` still exists before committing!
            for seg in &target_manifest.segments {
                let seg_key = self.inner.storage.segment_key(&physical, &seg.seg_id);
                if !self.inner.storage.exists(&seg_key).await? {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "cannot restore namespace '{ns}' to epoch {}: segment '{}' has been garbage-collected",
                        target_manifest.epoch, seg.seg_id
                    )));
                }
                if seg.del_gen > 0 {
                    let del_key =
                        self.inner
                            .storage
                            .del_bitmap_key(&physical, &seg.seg_id, seg.del_gen);
                    if !self.inner.storage.exists(&del_key).await? {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "cannot restore namespace '{ns}' to epoch {}: del bitmap '{}.{:06}.del' is missing",
                            target_manifest.epoch, seg.seg_id, seg.del_gen
                        )));
                    }
                }
            }

            let now_ms = self.inner.clock.now_ms();
            let max_wal_seq = listing
                .wal_seqs
                .last()
                .copied()
                .unwrap_or(0)
                .max(latest.compacted_wal_seq);
            let del_after = now_ms.saturating_add(self.effective_grace_ms(latest.retention_ms));

            let restored_live_keys = manifest_segment_rel_keys(ns, &target_manifest.segments);
            let mut next_pending_gc: Vec<PendingGcObject> = latest
                .pending_gc
                .iter()
                .filter(|g| !restored_live_keys.contains(&g.rel_key))
                .cloned()
                .collect();

            // Schedule superseded segments, dels, manifest, and discarded post-restore WALs for deferred GC.
            for seg in &latest.segments {
                let seg_rel = StorageClient::segment_rel_key(ns, &seg.seg_id);
                if !restored_live_keys.contains(&seg_rel) {
                    push_pending_gc_dedup(&mut next_pending_gc, seg_rel, del_after);
                }
                if seg.del_gen > 0 {
                    let del_rel = StorageClient::del_bitmap_rel_key(ns, &seg.seg_id, seg.del_gen);
                    if !restored_live_keys.contains(&del_rel) {
                        push_pending_gc_dedup(&mut next_pending_gc, del_rel, del_after);
                    }
                }
            }
            for &seq in &listing.wal_seqs {
                if seq > latest.compacted_wal_seq && seq <= max_wal_seq {
                    push_pending_gc_dedup(
                        &mut next_pending_gc,
                        StorageClient::wal_rel_key(ns, seq),
                        del_after,
                    );
                }
            }
            push_pending_gc_dedup(
                &mut next_pending_gc,
                StorageClient::manifest_epoch_rel_key(ns, latest.epoch),
                del_after,
            );

            let new_epoch = latest.epoch.saturating_add(1);
            let next_manifest = Manifest {
                generation: listing.generation.clone(),
                schema_version: MANIFEST_SCHEMA_VERSION,
                namespace_id: ns.to_string(),
                epoch: new_epoch,
                compacted_wal_seq: max_wal_seq,
                segments: target_manifest.segments.clone(),
                navigation: Vec::new(),
                active_segment: None,
                vector_dim: target_manifest.vector_dim,
                named_vector_dims: target_manifest.named_vector_dims.clone(),
                distance_metric: target_manifest.distance_metric,
                compacted_setsum: target_manifest.compacted_setsum,
                pending_gc: next_pending_gc,
                quota: latest.quota.clone(),
                retention_ms: latest.retention_ms,
                pinned_snapshots: latest.pinned_snapshots.clone(),
                schema: target_manifest.schema.clone(),
                column_catalog: target_manifest.column_catalog.clone(),
                recent_idempotency_keys: target_manifest.recent_idempotency_keys.clone(),
                created_at_ms: latest.created_at_ms,
                updated_at_ms: now_ms,
            };

            match commit_from_validated_base(&self.inner.storage, ns, &next_manifest, latest.epoch)
                .await
            {
                Ok(committed) => {
                    if let Some(ref handle) = hot_handle {
                        self.inner.cache.refresh_while_write_locked(handle).await?;
                    }
                    return Ok(committed);
                }
                Err(KallimaError::AlreadyExists(_) | KallimaError::PreconditionFailed(_)) => {
                    occ_conflict_backoff(attempt, Arc::as_ptr(&self.inner) as usize).await;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "restore_namespace({ns}) exceeded {MAX_OCC_RETRIES} manifest CAS retries"
        )))
    }

    /// Resolves `target` to `(historical_manifest, effective_eval_now_ms)` for read-only `as_of`
    /// queries and `restore_namespace`.
    async fn resolve_snapshot_manifest(
        &self,
        ns: &str,
        target: &SnapshotRef,
    ) -> Result<(Manifest, i64)> {
        let listing = self.inner.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        match target {
            SnapshotRef::Epoch(ep) => {
                let m = load_manifest_epoch_in(
                    &self.inner.storage,
                    ns,
                    *ep,
                    listing.generation.as_deref(),
                )
                .await?
                .ok_or_else(|| {
                    KallimaError::InvalidArgument(format!(
                        "snapshot epoch {ep} not found for namespace '{ns}'"
                    ))
                })?;
                let eval_ts = m.updated_at_ms;
                Ok((m, eval_ts))
            }
            SnapshotRef::Tag(name) => {
                let latest = load_listed_manifest(&self.inner.storage, ns, &listing)
                    .await?
                    .ok_or_else(|| KallimaError::NamespaceNotFound(ns.to_string()))?;
                let now_ms = self.inner.clock.now_ms();
                let pin = latest.pinned_snapshots.get(name).ok_or_else(|| {
                    let hint = format_did_you_mean(
                        name,
                        latest.pinned_snapshots.keys().map(String::as_str),
                    );
                    KallimaError::InvalidArgument(format!(
                        "pinned snapshot '{name}' not found for namespace '{ns}'{hint}"
                    ))
                })?;
                if !pin.is_active(now_ms) {
                    return Err(KallimaError::InvalidArgument(format!(
                        "pinned snapshot '{name}' has expired for namespace '{ns}'"
                    )));
                }
                let m = if pin.epoch == latest.epoch {
                    latest
                } else {
                    load_manifest_epoch_in(
                        &self.inner.storage,
                        ns,
                        pin.epoch,
                        listing.generation.as_deref(),
                    )
                    .await?
                    .ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "pinned snapshot '{name}' references missing manifest epoch {}",
                            pin.epoch
                        ))
                    })?
                };
                let eval_ts = m.updated_at_ms;
                Ok((m, eval_ts))
            }
            SnapshotRef::TimestampMs(ts) => {
                let epochs = &listing.manifest_epochs;
                if epochs.is_empty() {
                    return Err(KallimaError::NamespaceNotFound(ns.to_string()));
                }
                for &ep in epochs.iter().rev() {
                    if let Some(m) = load_manifest_epoch_in(
                        &self.inner.storage,
                        ns,
                        ep,
                        listing.generation.as_deref(),
                    )
                    .await?
                    {
                        if m.updated_at_ms <= *ts {
                            return Ok((m, *ts));
                        }
                    }
                }
                Err(KallimaError::InvalidArgument(format!(
                    "no retained snapshot at or before timestamp {ts} for namespace '{ns}'"
                )))
            }
        }
    }

    fn effective_grace_ms(&self, retention_ms: Option<i64>) -> i64 {
        let cfg_grace =
            (self.inner.cfg.compaction.gc_grace_period_secs as i64).saturating_mul(1000);
        cfg_grace.max(retention_ms.unwrap_or(0).max(0))
    }

    /// Runs an integrity check (`fsck`) over `ns` in object storage under Background IO priority.
    /// Read-only: never modifies or deletes any object.
    pub async fn verify_namespace(&self, ns: &str, opts: VerifyOptions) -> Result<VerifyReport> {
        use tracing::Instrument;
        validate_namespace_id(ns)?;
        let span = tracing::info_span!("kallima.verify", ns);
        let now_ms = self.inner.clock.now_ms();
        let ctx = ExecutionContext::background(self.inner.clock.clone());
        with_exec_context(
            ctx,
            with_io_priority(
                IoPriority::Background,
                verify_namespace_storage_at(&self.inner.storage, ns, opts, now_ms),
            ),
        )
        .instrument(span)
        .await
    }

    fn enforce_pre_hydrate_read_quota(&self, ns: &str) -> Result<()> {
        let now_ms = self.inner.clock.now_ms();
        let hot_quota = self.inner.cache.peek_hot(ns).and_then(|h| {
            h.state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .manifest
                .quota
                .clone()
        });
        self.inner.usage.check_egress_quota(
            ns,
            hot_quota.as_ref(),
            self.inner.cfg.default_quota.as_ref(),
            now_ms,
        )
    }

    fn enforce_post_hydrate_read_quota(
        &self,
        ns: &str,
        handle: &HotNamespace,
        now_ms: i64,
    ) -> Result<u64> {
        let (manifest_quota, storage_bytes) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest.quota.clone(),
                st.manifest
                    .total_segment_bytes()
                    .saturating_add(st.delta.uncompacted_wal_bytes as u64),
            )
        };
        self.inner.usage.cache_quota(ns, manifest_quota.clone());
        let effective = manifest_quota
            .as_ref()
            .or(self.inner.cfg.default_quota.as_ref());
        self.inner.usage.check_egress_quota(
            ns,
            manifest_quota.as_ref(),
            self.inner.cfg.default_quota.as_ref(),
            now_ms,
        )?;
        self.inner
            .usage
            .check_and_record_qps(ns, effective, now_ms)?;
        Ok(storage_bytes)
    }

    async fn enforce_snapshot_read_quota(
        &self,
        ns: &str,
        manifest: &Manifest,
        now_ms: i64,
    ) -> Result<u64> {
        // Data travels through time. Rate limits always apply to the current tenant.
        let manifest_quota = self.get_namespace_quota(ns).await?;
        self.inner.usage.cache_quota(ns, manifest_quota.clone());
        let storage_bytes = manifest.total_segment_bytes();
        let effective = manifest_quota
            .as_ref()
            .or(self.inner.cfg.default_quota.as_ref());
        self.inner.usage.check_egress_quota(
            ns,
            manifest_quota.as_ref(),
            self.inner.cfg.default_quota.as_ref(),
            now_ms,
        )?;
        self.inner
            .usage
            .check_and_record_qps(ns, effective, now_ms)?;
        Ok(storage_bytes)
    }

    /// Lists active namespaces (optionally filtered by prefix).
    pub async fn list_namespaces(&self, prefix: Option<&str>) -> Result<Vec<String>> {
        self.inner.storage.list_namespaces(prefix).await
    }

    /// Hydrates `ns` through Layer 3 and feeds the autonomous maintenance scheduler with the
    /// resulting pressure snapshot (WALs replayed during hydration are dirty work even without a
    /// local write). No-ops when both scheduler features are disabled.
    async fn hydrate(
        &self,
        ns: &str,
        create_if_missing: bool,
        needs: SegmentNeeds,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        let res = self
            .inner
            .cache
            .get_or_hydrate_with(ns, create_if_missing, needs)
            .await?;
        if let Some((handle, status)) = &res {
            self.note_ns_activity(ns, handle, *status != CacheStatus::Hot);
        }
        Ok(res)
    }

    async fn hydrate_read(
        &self,
        ns: &str,
        needs: SegmentNeeds,
        consistency: ConsistencyLevel,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        self.hydrate_filtered_read(ns, needs, consistency, None)
            .await
    }

    async fn hydrate_filtered_read(
        &self,
        ns: &str,
        needs: SegmentNeeds,
        consistency: ConsistencyLevel,
        filter: Option<&Filter>,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        for _ in 0..2 {
            let (handle, status) = match self
                .inner
                .cache
                .hydrate_filtered(ns, false, needs.clone(), filter)
                .await
            {
                Err(KallimaError::NamespaceDeleted(_)) => continue,
                Ok(Some(pair)) => pair,
                Ok(None) => return Ok(None),
                Err(err) => return Err(err),
            };
            let observe = status != CacheStatus::Hot
                && filter.is_none_or(|_| {
                    let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                    st.segments.len() == st.manifest.segments.len()
                });
            self.note_ns_activity(ns, &handle, observe);
            if status == CacheStatus::Hot {
                let t = Instant::now();
                let sync = self
                    .inner
                    .cache
                    .refresh_if_needed_with(
                        &handle,
                        consistency == ConsistencyLevel::Strong,
                        needs.clone(),
                    )
                    .await;
                if let Some(prof) = crate::runtime::context::current_profile() {
                    prof.add_manifest_us(t.elapsed().as_micros() as u64);
                }
                if matches!(sync, Err(KallimaError::NamespaceDeleted(_))) {
                    continue;
                }
                sync?;
            }
            return Ok(Some((handle, status)));
        }
        Err(KallimaError::NamespaceDeleted(ns.to_string()))
    }

    fn note_ns_activity(&self, ns: &str, handle: &Arc<HotNamespace>, observe: bool) {
        if handle.deleted.load(Ordering::Acquire) {
            return;
        }
        let scheduler = &self.inner.scheduler;
        if scheduler.config().auto_orphan_sweep {
            scheduler.mark_touched(ns);
        }
        if observe && scheduler.config().auto_compact {
            let snapshot = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                DirtySnapshot::from_hot_state(&st.delta, &st.segments)
            };
            scheduler.observe(ns, snapshot);
        }
    }

    /// Upserts a batch of documents into `ns` via lock-free Conditional Put WAL (`If-None-Match: *`).
    /// Implicitly creates the namespace on first write.
    pub async fn upsert(&self, ns: &str, docs: Vec<UpsertDoc>) -> Result<WriteResult> {
        self.upsert_if(ns, docs, WriteCondition::None).await
    }

    /// Upserts a batch of documents guarded by an atomic [`WriteCondition`] evaluated inside
    /// the serialized namespace write critical section after syncing latest remote state.
    pub async fn upsert_if(
        &self,
        ns: &str,
        docs: Vec<UpsertDoc>,
        condition: WriteCondition,
    ) -> Result<WriteResult> {
        self.upsert_inner(ns, docs, condition, Vec::new()).await
    }

    /// Arrow round-trips absolute deadlines without restarting TTLs at import time.
    pub async fn upsert_with_expirations(
        &self,
        ns: &str,
        docs: Vec<UpsertDoc>,
        expirations: Vec<Option<i64>>,
    ) -> Result<WriteResult> {
        if expirations.len() != docs.len() {
            return Err(KallimaError::InvalidArgument(
                "one expiration per document required".into(),
            ));
        }
        self.upsert_inner(ns, docs, WriteCondition::None, expirations)
            .await
    }

    async fn upsert_inner(
        &self,
        ns: &str,
        docs: Vec<UpsertDoc>,
        condition: WriteCondition,
        expirations: Vec<Option<i64>>,
    ) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "upsert")?;
        if docs.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "upsert documents batch cannot be empty".into(),
            ));
        }
        for d in &docs {
            if d.id.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "document id cannot be empty".into(),
                ));
            }
            if let Some(ref v) = d.vector {
                if v.is_empty() {
                    return Err(KallimaError::InvalidArgument(
                        "document vector cannot be empty".into(),
                    ));
                }
            }
            validate_named_vectors_input(&d.id, &d.named_vectors)?;
            validate_validity_window(d.valid_from_ms, d.valid_until_ms)?;
            if let Some(imp) = d.importance {
                if !imp.is_finite() {
                    return Err(KallimaError::InvalidArgument(format!(
                        "document '{}' importance must be finite, got {imp}",
                        d.id
                    )));
                }
            }
        }

        let (handle, _) = self
            .hydrate(ns, true, SegmentNeeds::DOCS_ONLY)
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(ns.to_string()))?;

        let out = self
            .submit_write(
                ns,
                handle,
                WriteReqKind::Upsert(docs, expirations),
                condition,
            )
            .await?;
        Ok(WriteResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            affected_count: out.affected_count,
        })
    }

    /// Upserts graph edges (`src --[rel]--> dst`, optional `doc_id` evidence & bi-temporal validity)
    /// into the namespace's WAL (`DeltaOverlay`) and compacts them into optional `edges.kcol` (`KEDG v1`).
    pub async fn upsert_edges(&self, ns: &str, edges: Vec<UpsertEdge>) -> Result<WriteResult> {
        self.upsert_edges_if(ns, edges, WriteCondition::None).await
    }

    /// Upserts graph edges guarded by an atomic [`WriteCondition`].
    pub async fn upsert_edges_if(
        &self,
        ns: &str,
        edges: Vec<UpsertEdge>,
        condition: WriteCondition,
    ) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "upsert_edges")?;
        if edges.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "upsert_edges batch cannot be empty".into(),
            ));
        }
        for e in &edges {
            if e.id.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "edge id cannot be empty".into(),
                ));
            }
            if e.src.is_empty() {
                return Err(KallimaError::InvalidArgument(format!(
                    "edge '{}' src cannot be empty",
                    e.id
                )));
            }
            if e.rel.is_empty() {
                return Err(KallimaError::InvalidArgument(format!(
                    "edge '{}' rel cannot be empty",
                    e.id
                )));
            }
            if e.dst.is_empty() {
                return Err(KallimaError::InvalidArgument(format!(
                    "edge '{}' dst cannot be empty",
                    e.id
                )));
            }
            if !e.weight.is_finite() || e.weight <= 0.0 {
                return Err(KallimaError::InvalidArgument(format!(
                    "edge '{}' weight must be finite and > 0, got {}",
                    e.id, e.weight
                )));
            }
            if let Some(ref did) = e.doc_id {
                if did.is_empty() {
                    return Err(KallimaError::InvalidArgument(format!(
                        "edge '{}' doc_id cannot be empty when specified",
                        e.id
                    )));
                }
            }
            validate_validity_window(e.valid_from_ms, e.valid_until_ms)?;
        }

        let (handle, _) = self
            .hydrate(ns, true, SegmentNeeds::DOCS_ONLY)
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(ns.to_string()))?;

        let out = self
            .submit_write(ns, handle, WriteReqKind::UpsertEdges(edges), condition)
            .await?;
        Ok(WriteResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            affected_count: out.affected_count,
        })
    }

    /// Deletes graph edges by `edge_id` via Conditional Put WAL tombstones.
    pub async fn delete_edges(&self, ns: &str, edge_ids: Vec<String>) -> Result<WriteResult> {
        self.delete_edges_if(ns, edge_ids, WriteCondition::None)
            .await
    }

    /// Deletes graph edges by `edge_id` guarded by an atomic [`WriteCondition`].
    pub async fn delete_edges_if(
        &self,
        ns: &str,
        edge_ids: Vec<String>,
        condition: WriteCondition,
    ) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "delete_edges")?;
        if edge_ids.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "delete_edges batch cannot be empty".into(),
            ));
        }
        for eid in &edge_ids {
            if eid.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "edge id cannot be empty".into(),
                ));
            }
        }

        let Some((handle, _)) = self.hydrate(ns, false, SegmentNeeds::DOCS_ONLY).await? else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let out = self
            .submit_write(ns, handle, WriteReqKind::DeleteEdges(edge_ids), condition)
            .await?;
        Ok(WriteResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            affected_count: out.affected_count,
        })
    }

    /// Performs standalone 1–2 hop bi-temporal CSR graph expansion over `edges.kcol` + `DeltaOverlay`,
    /// downloading ONLY `docs.kcol` + `edges.kcol` (0 bytes of `ft.idx` / `vec*.idx` / `docs_vec*.bin`).
    pub async fn expand_graph(
        &self,
        ns: &str,
        req: GraphExpandRequest,
    ) -> Result<GraphExpandResponse> {
        validate_namespace_id(ns)?;
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }
        validate_graph_query_options(&req.options)?;
        self.enforce_pre_hydrate_read_quota(ns)?;
        let t0 = Instant::now();

        let (cache_status, segments, delta, eval_now_ms) = if let Some(ref as_of) = req.as_of {
            let (snap_manifest, eval_ts) = self.resolve_snapshot_manifest(ns, as_of).await?;
            let (snap_handle, cs) = self
                .inner
                .cache
                .get_or_open_snapshot(ns, snap_manifest, SegmentNeeds::DOCS_AND_GRAPH)
                .await?;
            let quota_now_ms = self.inner.clock.now_ms();
            let _ = self
                .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                .await?;
            let segs = snap_handle
                .segments
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
            (cs, segs, empty_delta, eval_ts)
        } else {
            let Some((handle, cs)) = self
                .hydrate_read(ns, SegmentNeeds::DOCS_AND_GRAPH, req.consistency)
                .await?
            else {
                return Err(KallimaError::NamespaceNotFound(ns.to_string()));
            };

            let now_ms = self.inner.clock.now_ms();
            let _ = self.enforce_post_hydrate_read_quota(ns, &handle, now_ms)?;
            let (segs, delta) = {
                let st = self
                    .inner
                    .cache
                    .read_state_with_needs(&handle, &SegmentNeeds::DOCS_AND_GRAPH)
                    .await?;
                (st.segments.clone(), st.delta.clone())
            };
            (cs, segs, delta, now_ms)
        };

        let opts = req.options;
        let validity = req.validity;
        let (entities, doc_hits, edges) = self
            .inner
            .executor
            .spawn_query_cpu(move || {
                Ok(expand_graph_over_state(
                    &segments,
                    &delta,
                    &opts,
                    &[],
                    validity,
                    eval_now_ms,
                    |id| is_candidate_alive_and_valid(id, &segments, &delta, eval_now_ms, validity),
                ))
            })
            .await?;

        Ok(GraphExpandResponse {
            namespace: ns.to_string(),
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cache_status,
            entities,
            doc_hits,
            edges,
        })
    }

    /// Partially updates attributes, optional text, and optional TTL of existing live documents
    /// WITHOUT re-sending or overwriting their existing vectors!
    /// Non-existent, deleted, or already-expired document IDs are safely ignored.
    pub async fn patch(&self, ns: &str, patches: Vec<PatchDoc>) -> Result<WriteResult> {
        self.patch_if(ns, patches, WriteCondition::None).await
    }

    /// Partially updates documents guarded by an atomic [`WriteCondition`] (e.g. `IfDocUpdatedAtEq`).
    pub async fn patch_if(
        &self,
        ns: &str,
        patches: Vec<PatchDoc>,
        condition: WriteCondition,
    ) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "patch")?;
        if patches.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "patch documents batch cannot be empty".into(),
            ));
        }
        for p in &patches {
            if p.id.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "patch document id cannot be empty".into(),
                ));
            }
            validate_validity_window(p.valid_from_ms, p.valid_until_ms)?;
            if let Some(imp) = p.importance {
                if !imp.is_finite() {
                    return Err(KallimaError::InvalidArgument(format!(
                        "patch document '{}' importance must be finite, got {imp}",
                        p.id
                    )));
                }
            }
        }

        let Some((handle, _)) = self
            .hydrate(ns, false, SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
            .await?
        else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let out = self
            .submit_write(ns, handle, WriteReqKind::Patch(patches), condition)
            .await?;
        Ok(WriteResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            affected_count: out.affected_count,
        })
    }

    /// Deletes documents by ID via Conditional Put WAL tombstones.
    pub async fn delete(&self, ns: &str, ids: Vec<String>) -> Result<WriteResult> {
        self.delete_if(ns, ids, WriteCondition::None).await
    }

    /// Deletes documents by ID guarded by an atomic [`WriteCondition`].
    pub async fn delete_if(
        &self,
        ns: &str,
        ids: Vec<String>,
        condition: WriteCondition,
    ) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "delete")?;
        if ids.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "delete ids batch cannot be empty".into(),
            ));
        }

        let Some((handle, _)) = self.hydrate(ns, false, SegmentNeeds::DOCS_ONLY).await? else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let out = self
            .submit_write(ns, handle, WriteReqKind::Delete(ids), condition)
            .await?;
        Ok(WriteResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            affected_count: out.affected_count,
        })
    }

    /// Atomically supersedes an existing fact (`old_id`) with a revised document (`new_doc`) in a
    /// single Conditional Put WAL entry: invalidates `old_id` (`valid_until_ms = effective_at_ms`,
    /// `superseded_by = new_doc.id`) while preserving `old_id`'s lossless vector for historical
    /// `ValidityScope::AtMs` recall, and inserts `new_doc`.
    pub async fn supersede(&self, ns: &str, req: SupersedeRequest) -> Result<SupersedeResult> {
        self.supersede_if(ns, req, WriteCondition::None).await
    }

    /// Conditional OCC variant of [`KallimaEngine::supersede`] with optional durable
    /// `idempotency_key` deduplication (survives compaction and cold restarts).
    pub async fn supersede_if(
        &self,
        ns: &str,
        req: SupersedeRequest,
        condition: WriteCondition,
    ) -> Result<SupersedeResult> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, "supersede")?;
        if req.old_id.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "supersede old_id cannot be empty".into(),
            ));
        }
        if req.new_doc.id.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "supersede new_doc.id cannot be empty".into(),
            ));
        }
        if req.old_id == req.new_doc.id {
            return Err(KallimaError::InvalidArgument(format!(
                "supersede old_id and new_doc.id must be distinct (both '{}')",
                req.old_id
            )));
        }
        if let Some(ref v) = req.new_doc.vector {
            if v.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "supersede new_doc vector cannot be empty".into(),
                ));
            }
        }
        validate_named_vectors_input(&req.new_doc.id, &req.new_doc.named_vectors)?;
        validate_validity_window(req.new_doc.valid_from_ms, req.new_doc.valid_until_ms)?;
        if let Some(imp) = req.new_doc.importance {
            if !imp.is_finite() {
                return Err(KallimaError::InvalidArgument(format!(
                    "supersede new_doc '{}' importance must be finite, got {imp}",
                    req.new_doc.id
                )));
            }
        }
        if let Some(ref key) = req.idempotency_key {
            if key.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "supersede idempotency_key cannot be empty".into(),
                ));
            }
        }

        let Some((handle, _)) = self
            .hydrate(ns, false, SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
            .await?
        else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let old_id = req.old_id.clone();
        let fallback_new_id = req.new_doc.id.clone();
        let out = self
            .submit_write(
                ns,
                handle,
                WriteReqKind::Supersede(Box::new(req)),
                condition,
            )
            .await?;
        Ok(SupersedeResult {
            namespace: ns.to_string(),
            wal_seq: out.wal_seq,
            old_id,
            new_id: out.new_id.unwrap_or(fallback_new_id),
            effective_at_ms: out.effective_at_ms,
            deduplicated: out.deduplicated,
        })
    }

    /// Returns the ordered bi-temporal revision lineage chain containing `doc_id`,
    /// ordered from root ancestor (`depth_from_root = 0`) to the latest head version.
    pub async fn lineage(
        &self,
        ns: &str,
        doc_id: &str,
        consistency: ConsistencyLevel,
    ) -> Result<LineageChain> {
        validate_namespace_id(ns)?;
        if doc_id.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "lineage doc_id cannot be empty".into(),
            ));
        }
        self.enforce_pre_hydrate_read_quota(ns)?;
        let Some((handle, cs)) = self
            .hydrate_read(ns, SegmentNeeds::DOCS_ONLY, consistency)
            .await?
        else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let now_ms = self.inner.clock.now_ms();
        let storage_bytes = self.enforce_post_hydrate_read_quota(ns, &handle, now_ms)?;
        let (schema, catalog, segments, delta) = {
            let st = self
                .inner
                .cache
                .read_state_with_needs(&handle, &SegmentNeeds::DOCS_ONLY)
                .await?;
            (
                st.manifest.schema.clone(),
                st.manifest.column_catalog.clone(),
                st.segments.clone(),
                st.delta.clone(),
            )
        };

        // Ensure requested `doc_id` exists and is not TTL-expired.
        if load_effective_live_doc(doc_id, &segments, &delta, false, now_ms, Some(&catalog))?
            .is_none()
        {
            return Err(KallimaError::InvalidArgument(format!(
                "document '{doc_id}' not found or expired in namespace '{ns}'"
            )));
        }

        // Build reverse adjacency map `successor_id -> predecessor_id` across live segments + delta.
        let mut predecessor_of: HashMap<String, String> = HashMap::new();
        for (idx, seg) in segments.iter().enumerate().rev() {
            let newer_segs = &segments[idx + 1..];
            for (old_id, next_id) in seg.reader.docs.collect_superseded_links() {
                if delta.is_shadowed(&old_id)
                    || seg.is_doc_deleted(&old_id)
                    || newer_segs
                        .iter()
                        .any(|ns_seg| ns_seg.has_live_id_unexpired_unchecked(&old_id))
                {
                    continue;
                }
                if seg.get_live_meta(&old_id, now_ms).is_some() {
                    predecessor_of.entry(next_id).or_insert(old_id);
                }
            }
        }
        for (old_id, doc) in &delta.upserts {
            if doc.is_alive(now_ms) {
                if let Some(ref next_id) = doc.superseded_by {
                    predecessor_of.insert(next_id.clone(), old_id.clone());
                }
            }
        }

        // Walk backwards to root ancestor with cycle guard.
        let mut root_id = doc_id.to_string();
        let mut back_visited = HashSet::new();
        back_visited.insert(root_id.clone());
        while let Some(pred) = predecessor_of.get(&root_id) {
            if !back_visited.insert(pred.clone()) {
                break;
            }
            if load_effective_live_doc(pred, &segments, &delta, false, now_ms, Some(&catalog))?
                .is_none()
            {
                break;
            }
            root_id = pred.clone();
        }

        // Walk forwards from `root_id` following `superseded_by` to head with cycle guard.
        let mut docs_chain: Vec<Document> = Vec::new();
        let mut fwd_visited = HashSet::new();
        let mut cur_id = Some(root_id);
        while let Some(id) = cur_id {
            if !fwd_visited.insert(id.clone()) {
                break;
            }
            let Some(mut doc) =
                load_effective_live_doc(&id, &segments, &delta, false, now_ms, Some(&catalog))?
            else {
                break;
            };
            overlay_access_on_doc(&mut doc, &delta, Some(&handle));
            if let Some(ref s) = schema {
                s.apply_read_defaults(&mut doc.attributes, None);
            }
            let next = doc.superseded_by.clone();
            docs_chain.push(doc);
            cur_id = next;
        }

        let total = docs_chain.len();
        let entries: Vec<LineageEntry> = docs_chain
            .into_iter()
            .enumerate()
            .map(|(depth, doc)| {
                let is_head = depth + 1 == total && doc.superseded_by.is_none();
                LineageEntry {
                    doc,
                    is_head,
                    depth_from_root: depth,
                }
            })
            .collect();
        self.inner
            .usage
            .record_read(ns, entries.len() as u64, cs, Some(storage_bytes));
        Ok(LineageChain {
            namespace: ns.to_string(),
            requested_id: doc_id.to_string(),
            entries,
        })
    }

    /// Evaluates a Slice 12 Kleene 3-valued [`Expr`] over a consistent [`ReadSnapshot`], returning
    /// `(matched_ids, truncated, snapshot_epoch)` while enforcing `MAX_BULK_DML_LIMIT` and `condition`.
    async fn evaluate_bulk_dml_targets(
        &self,
        ns: &str,
        op_name: &str,
        predicate: &Expr,
        validity: ValidityScope,
        limit: usize,
        condition: &WriteCondition,
    ) -> Result<(Vec<String>, bool, u64)> {
        validate_namespace_id(ns)?;
        reject_sys_table_mutation(ns, op_name)?;
        if limit > MAX_BULK_DML_LIMIT {
            return Err(KallimaError::InvalidArgument(format!(
                "{op_name} limit {limit} exceeds MAX_BULK_DML_LIMIT ({MAX_BULK_DML_LIMIT})"
            )));
        }
        let limits = &self.inner.cfg.guardrails;
        self.inner
            .circuit_breakers
            .check_expr_regex(limits, predicate)?;
        predicate.validate()?;

        // Confirm namespace exists before opening snapshot.
        let Some((handle, _)) = self.hydrate(ns, false, SegmentNeeds::DOCS_ONLY).await? else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };
        let snapshot = self
            .open_read_snapshot(ns, ConsistencyLevel::Strong)
            .await?;
        let (_, _, eval_now_ms, schema, catalog, segments, delta) = self
            .resolve_read_snapshot_state(ns, &snapshot, SegmentNeeds::DOCS_ONLY)
            .await?;

        // Validate precondition against snapshot state even for `dry_run` or 0-match cases.
        match condition {
            WriteCondition::None => {}
            WriteCondition::IfManifestEpochEq { epoch } => {
                if snapshot.epoch != *epoch {
                    return Err(KallimaError::PreconditionFailed(format!(
                        "manifest epoch mismatch for namespace '{ns}': expected {epoch}, actual {}",
                        snapshot.epoch
                    )));
                }
            }
            WriteCondition::IfDocUpdatedAtEq {
                id,
                expected_updated_at_ms,
            } => {
                let actual = load_effective_live_doc(
                    id,
                    &segments,
                    &delta,
                    false,
                    eval_now_ms,
                    Some(&catalog),
                )?
                .map(|d| d.updated_at_ms);
                if actual != *expected_updated_at_ms {
                    return Err(KallimaError::PreconditionFailed(format!(
                        "document '{id}' updated_at_ms mismatch in namespace '{ns}': expected {expected_updated_at_ms:?}, actual {actual:?}"
                    )));
                }
            }
        }

        if limit == 0 {
            return Ok((Vec::new(), false, snapshot.epoch));
        }

        let matches = collect_matching_live_ids(
            self.memory_manager(),
            &segments,
            &delta,
            None,
            None,
            eval_now_ms,
            validity,
            Some(&catalog),
        )?;
        let mut all_ids = matches.rows;
        all_ids.sort_unstable();

        let mut expr_cols = std::collections::BTreeSet::new();
        predicate.referenced_columns(&mut expr_cols);
        let load_text = expr_cols.contains("_text") || expr_cols.contains("text");
        let proj_refs: HashSet<&str> = expr_cols.iter().map(String::as_str).collect();
        let proj_opt = if proj_refs.is_empty() {
            None
        } else {
            Some(&proj_refs)
        };

        let mut matched = Vec::with_capacity(limit.min(1024));
        let mut truncated = false;
        for id in all_ids {
            if let Some(mut doc) = load_effective_live_doc_projected(
                &id,
                &segments,
                &delta,
                load_text,
                false,
                true,
                proj_opt,
                eval_now_ms,
                Some(&catalog),
            )? {
                overlay_access_on_doc(&mut doc, &delta, Some(&handle));
                if let Some(ref s) = schema {
                    s.apply_read_defaults(&mut doc.attributes, proj_opt);
                }
                // Strict Kleene 3-valued NULL safety: ONLY `KleeneBool::True` matches!
                if eval_doc_predicate_kleene(predicate, &doc)?.is_true() {
                    if matched.len() == limit {
                        truncated = true;
                        break;
                    }
                    matched.push(id);
                }
            }
        }

        Ok((matched, truncated, snapshot.epoch))
    }

    /// Deletes documents matching a Slice 12 Kleene 3-valued [`Expr`] evaluated over a consistent
    /// [`ReadSnapshot`] (bounded by `limit <= MAX_BULK_DML_LIMIT`, committed in `1,000`-op WAL chunks).
    pub async fn delete_where(&self, ns: &str, req: DeleteWhereRequest) -> Result<BulkDmlReport> {
        let (matched_ids, truncated, snapshot_epoch) = self
            .evaluate_bulk_dml_targets(
                ns,
                "delete_where",
                &req.predicate,
                req.validity,
                req.limit,
                &req.condition,
            )
            .await?;

        let matched = matched_ids.len();
        if req.dry_run {
            return Ok(BulkDmlReport {
                namespace: ns.to_string(),
                matched,
                mutated: 0,
                truncated,
                wal_batches: 0,
                last_wal_seq: None,
                snapshot_epoch,
                dry_run: true,
                dry_run_ids: matched_ids,
            });
        }
        if matched_ids.is_empty() {
            return Ok(BulkDmlReport {
                namespace: ns.to_string(),
                matched: 0,
                mutated: 0,
                truncated: false,
                wal_batches: 0,
                last_wal_seq: None,
                snapshot_epoch,
                dry_run: false,
                dry_run_ids: Vec::new(),
            });
        }

        let mut mutated = 0usize;
        let mut wal_batches = 0usize;
        let mut last_wal_seq = None;
        for (chunk_idx, chunk) in matched_ids.chunks(BULK_DML_WAL_CHUNK_SIZE).enumerate() {
            let chunk_cond = match &req.condition {
                WriteCondition::IfManifestEpochEq { epoch } => {
                    WriteCondition::IfManifestEpochEq { epoch: *epoch }
                }
                other if chunk_idx == 0 => other.clone(),
                _ => WriteCondition::None,
            };
            let wr = self.delete_if(ns, chunk.to_vec(), chunk_cond).await?;
            mutated = mutated.saturating_add(wr.affected_count);
            wal_batches += 1;
            last_wal_seq = Some(wr.wal_seq);
        }

        Ok(BulkDmlReport {
            namespace: ns.to_string(),
            matched,
            mutated,
            truncated,
            wal_batches,
            last_wal_seq,
            snapshot_epoch,
            dry_run: false,
            dry_run_ids: Vec::new(),
        })
    }

    /// Patches documents matching a Slice 12 Kleene 3-valued [`Expr`] evaluated over a consistent
    /// [`ReadSnapshot`], preserving all existing lossless vectors and committing in `1,000`-op WAL chunks.
    pub async fn patch_where(&self, ns: &str, req: PatchWhereRequest) -> Result<BulkDmlReport> {
        validate_validity_window(req.valid_from_ms, req.valid_until_ms)?;
        if let Some(imp) = req.importance {
            if !imp.is_finite() {
                return Err(KallimaError::InvalidArgument(format!(
                    "patch_where importance must be finite, got {imp}"
                )));
            }
        }

        let (matched_ids, truncated, snapshot_epoch) = self
            .evaluate_bulk_dml_targets(
                ns,
                "patch_where",
                &req.predicate,
                req.validity,
                req.limit,
                &req.condition,
            )
            .await?;

        let matched = matched_ids.len();
        if req.dry_run {
            return Ok(BulkDmlReport {
                namespace: ns.to_string(),
                matched,
                mutated: 0,
                truncated,
                wal_batches: 0,
                last_wal_seq: None,
                snapshot_epoch,
                dry_run: true,
                dry_run_ids: matched_ids,
            });
        }
        if matched_ids.is_empty() {
            return Ok(BulkDmlReport {
                namespace: ns.to_string(),
                matched: 0,
                mutated: 0,
                truncated: false,
                wal_batches: 0,
                last_wal_seq: None,
                snapshot_epoch,
                dry_run: false,
                dry_run_ids: Vec::new(),
            });
        }

        let mut mutated = 0usize;
        let mut wal_batches = 0usize;
        let mut last_wal_seq = None;
        for (chunk_idx, chunk) in matched_ids.chunks(BULK_DML_WAL_CHUNK_SIZE).enumerate() {
            let chunk_cond = match &req.condition {
                WriteCondition::IfManifestEpochEq { epoch } => {
                    WriteCondition::IfManifestEpochEq { epoch: *epoch }
                }
                other if chunk_idx == 0 => other.clone(),
                _ => WriteCondition::None,
            };
            let patches: Vec<PatchDoc> = chunk
                .iter()
                .map(|id| PatchDoc {
                    id: id.clone(),
                    text: req.text.clone(),
                    set_attributes: req.set_attributes.clone(),
                    unset_attributes: req.unset_attributes.clone(),
                    ttl: req.ttl,
                    valid_from_ms: req.valid_from_ms,
                    valid_until_ms: req.valid_until_ms,
                    importance: req.importance,
                })
                .collect();
            let wr = self.patch_if(ns, patches, chunk_cond).await?;
            mutated = mutated.saturating_add(wr.affected_count);
            wal_batches += 1;
            last_wal_seq = Some(wr.wal_seq);
        }

        Ok(BulkDmlReport {
            namespace: ns.to_string(),
            matched,
            mutated,
            truncated,
            wal_batches,
            last_wal_seq,
            snapshot_epoch,
            dry_run: false,
            dry_run_ids: Vec::new(),
        })
    }

    async fn submit_write(
        &self,
        ns: &str,
        handle: Arc<HotNamespace>,
        req: WriteReqKind,
        condition: WriteCondition,
    ) -> Result<WriteCommitOutcome> {
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        if self.is_shutdown() {
            return Err(KallimaError::EngineClosed);
        }

        let window_ms = self.inner.cfg.write.group_commit_ms;
        // Conditional OCC writes and atomic `Supersede` bypass group-commit batching so their
        // preconditions, idempotency dedup, and timestamp monotonicity evaluate immediately.
        if window_ms == 0 || !condition.is_none() || matches!(req, WriteReqKind::Supersede(_)) {
            let est_bytes = req.estimated_bytes();
            let (tx, rx) = oneshot::channel();
            let item = QueuedWrite {
                op_count: req.op_count(),
                est_bytes,
                req,
                condition,
                handle: handle.clone(),
                resp_tx: tx,
            };
            commit_coalesced_writes(&self.inner, ns, handle, vec![item], false).await;
            return rx.await.unwrap_or_else(|_| {
                Err(KallimaError::Storage(
                    "write response channel closed".into(),
                ))
            });
        }

        let op_count = req.op_count();
        let est_bytes = req.estimated_bytes();
        let max_ops = self.inner.cfg.write.group_commit_max_ops;
        let max_bytes = self.inner.cfg.write.group_commit_max_bytes;
        let (tx, rx) = oneshot::channel();
        let item = QueuedWrite {
            req,
            condition,
            op_count,
            est_bytes,
            handle,
            resp_tx: tx,
        };

        // Strict lock order: `write_queues` -> `queue.inner` (matched identically on flusher exit).
        // `shutdown()` sets the flag while holding `write_queues`, so a flusher spawned here is
        // always visible to it (either as an active flusher or as a queued item it drains).
        let (queue, should_spawn, wake_now) = {
            let mut map = self
                .inner
                .write_queues
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *self.inner.shutdown_rx.borrow() {
                return Err(KallimaError::EngineClosed);
            }
            let queued_writes = &self.inner.queued_writes;
            let q = map
                .entry(ns.to_string())
                .or_insert_with(|| Arc::new(NamespaceWriteQueue::new()))
                .clone();
            let mut qst = q.inner.lock().unwrap_or_else(|e| e.into_inner());
            qst.pending.push_back(item);
            queued_writes.fetch_add(1, Ordering::Relaxed);
            qst.queued_ops = qst.queued_ops.saturating_add(op_count);
            qst.queued_bytes = qst.queued_bytes.saturating_add(est_bytes);
            let spawn = !qst.flusher_active;
            if spawn {
                qst.flusher_active = true;
                // Counted under the queue lock so `shutdown()` (which sets its flag under the same
                // lock) either observes this flusher or rejects the write outright.
                self.inner.active_flushers.fetch_add(1, Ordering::AcqRel);
            }
            let wake = (max_ops > 0 && qst.queued_ops >= max_ops)
                || (max_bytes > 0 && qst.queued_bytes >= max_bytes);
            drop(qst);
            (q, spawn, wake)
        };

        if wake_now {
            queue.notify.notify_one();
        }
        if should_spawn {
            let inner = self.inner.clone();
            let ns_owned = ns.to_string();
            let q_clone = queue.clone();
            let flusher = FlusherGuard {
                inner: inner.clone(),
            };
            tokio::spawn(async move {
                let _flusher = flusher;
                run_group_commit_flusher(inner, ns_owned, q_clone).await;
            });
        }

        rx.await.unwrap_or_else(|_| {
            Err(KallimaError::Storage(
                "group commit response channel closed".into(),
            ))
        })
    }

    /// Executes Hybrid Search (BM25 + Vector + Scalar Filter + RRF + Time-Decay + mandatory TTL gate).
    /// Supports read-only point-in-time queries when `req.as_of` is set, stage-level Query/Fetch
    /// profiling when `req.profile` is true, and cooperative deadlines/guardrails.
    pub async fn query(&self, ns: &str, req: QueryRequest) -> Result<QueryResponse> {
        self.query_with_existence(ns, req, false).await
    }

    async fn query_with_existence(
        &self,
        ns: &str,
        req: QueryRequest,
        require_exists: bool,
    ) -> Result<QueryResponse> {
        let now_ms = self.inner.clock.now_ms();
        let trace_id = ulid::Ulid::new().to_string();
        let collector = Arc::new(QueryProfileCollector::new(
            trace_id.clone(),
            ns.to_string(),
            now_ms,
        ));
        let limits = self
            .inner
            .cfg
            .guardrails
            .apply_override(req.guardrails.as_ref());
        let tracker =
            QueryGuardrailTracker::new(limits.clone(), Some(self.inner.circuit_breakers.clone()));
        let effective_timeout = req.timeout_ms.or(limits.max_execution_ms);
        let ctx = ExecutionContext::builder(self.inner.clock.clone())
            .trace_id(trace_id)
            .timeout_ms(effective_timeout)
            .profile(Some(collector))
            .guardrails(Some(tracker))
            .build();
        self.query_with_context_inner(ns, req, ctx, require_exists)
            .await
    }

    /// Executes Hybrid Search bound to a caller-supplied [`ExecutionContext`] (enabling external
    /// [`CancellationToken`] aborts, custom trace IDs, explicit deadlines, and per-request guardrails).
    pub async fn query_with_context(
        &self,
        ns: &str,
        req: QueryRequest,
        ctx: Arc<ExecutionContext>,
    ) -> Result<QueryResponse> {
        self.query_with_context_inner(ns, req, ctx, false).await
    }

    async fn query_with_context_inner(
        &self,
        ns: &str,
        req: QueryRequest,
        ctx: Arc<ExecutionContext>,
        require_exists: bool,
    ) -> Result<QueryResponse> {
        use tracing::Instrument;
        let ctx = if ctx.guardrails.is_some() {
            ctx
        } else {
            let limits = self
                .inner
                .cfg
                .guardrails
                .apply_override(req.guardrails.as_ref());
            let tracker = QueryGuardrailTracker::new(
                limits.clone(),
                Some(self.inner.circuit_breakers.clone()),
            );
            let deadline_ms = ctx.deadline_ms.or_else(|| {
                req.timeout_ms
                    .or(limits.max_execution_ms)
                    .map(|ms| self.inner.clock.now_ms().saturating_add(ms as i64))
            });
            ExecutionContext::builder(self.inner.clock.clone())
                .trace_id(ctx.trace_id.clone())
                .deadline_ms(deadline_ms)
                .cancel_token(ctx.cancel_token.clone())
                .bypass_cache(ctx.bypass_cache)
                .profile(ctx.profile.clone())
                .guardrails(Some(tracker))
                .build()
        };
        let span = tracing::info_span!(
            "kallima.query",
            trace_id = %ctx.trace_id,
            ns,
            top_k = req.top_k
        );
        let ctx_clone = ctx.clone();
        let res = with_exec_context(
            ctx,
            Box::pin(self.query_inner(ns, req, ctx_clone, require_exists)),
        )
        .instrument(span)
        .await;
        if matches!(res, Err(KallimaError::DeadlineExceeded { .. })) {
            self.inner.circuit_breakers.record_trip("max_execution_ms");
        }
        res
    }

    async fn query_inner(
        &self,
        ns: &str,
        req: QueryRequest,
        ctx: Arc<ExecutionContext>,
        require_exists: bool,
    ) -> Result<QueryResponse> {
        validate_namespace_id(ns)?;
        let limits = ctx
            .guardrails
            .as_ref()
            .map(|g| g.limits().clone())
            .unwrap_or_else(|| {
                self.inner
                    .cfg
                    .guardrails
                    .apply_override(req.guardrails.as_ref())
            });

        // ES-Style Pre-Allocation Circuit Breakers (checked BEFORE any heap allocation or IO!).
        self.inner
            .circuit_breakers
            .check_top_k(&limits, req.top_k)?;
        if let Some(ref f) = req.filter {
            self.inner.circuit_breakers.check_filter_regex(&limits, f)?;
            f.validate()?;
        }
        validate_query_scores(
            req.vector.as_deref(),
            &req.multi_vectors,
            req.graph.as_ref(),
            req.rrf,
        )?;
        let est_dim = req.vector.as_ref().map_or(0, Vec::len)
            + req
                .multi_vectors
                .iter()
                .map(|m| m.vector.len())
                .sum::<usize>();
        let est_working_bytes = estimate_query_working_set_bytes(
            req.top_k,
            est_dim,
            req.include_vectors,
            req.rerank_exact,
        );
        self.inner.circuit_breakers.check_memory_headroom(
            &limits,
            &self.inner.memory,
            est_working_bytes,
        )?;
        let _query_mem_guard = reserve_current_query_memory(est_working_bytes)?;

        ctx.check_interrupt_now()?;
        let t0 = Instant::now();
        let collector = ctx.profile.clone().unwrap_or_else(|| {
            Arc::new(QueryProfileCollector::new(
                ctx.trace_id.clone(),
                ns.to_string(),
                self.inner.clock.now_ms(),
            ))
        });

        if req.top_k == 0 {
            let total_us = t0.elapsed().as_micros() as u64;
            let prof = collector.finalize(CacheStatus::Hot, total_us, 0, 0, 0);
            self.inner.observability.record_query_profile(&prof);
            return Ok(QueryResponse {
                namespace: ns.to_string(),
                took_ms: total_us as f64 / 1000.0,
                cache_status: CacheStatus::Hot,
                results: Vec::new(),
                profile: if req.profile { Some(prof) } else { None },
            });
        }
        self.enforce_pre_hydrate_read_quota(ns)?;

        let named_vectors: BTreeSet<String> =
            req.multi_vectors.iter().map(|nv| nv.name.clone()).collect();
        let has_any_vec = req.vector.is_some() || !named_vectors.is_empty();
        let needs = SegmentNeeds {
            fulltext: req.text.is_some(),
            vector: req.vector.is_some(),
            lossless_vec: req.include_vectors || (has_any_vec && req.rerank_exact),
            lazy_docs_ok: req.graph.is_none(),
            lazy_ft_ok: req.text.is_some(),
            lazy_vec_ok: has_any_vec && !req.include_vectors,
            named_vectors,
            all_named_lossless: req.include_vectors,
            graph: req.graph.is_some(),
        };

        // Graph traversal needs unfiltered intermediate vertices, and access
        // tracking must use the shared live handle rather than a private view.
        let pruning_filter = req.filter.as_ref().filter(|_| {
            self.inner.cfg.scalar_segment_pruning && req.graph.is_none() && !req.record_access
        });
        if let Some(ref as_of) = req.as_of {
            let (snap_manifest, eval_now_ms) = self.resolve_snapshot_manifest(ns, as_of).await?;
            let (snap_handle, cache_status) = self
                .inner
                .cache
                .open_filtered_snapshot(ns, snap_manifest, needs, pruning_filter)
                .await?;
            let quota_now_ms = self.inner.clock.now_ms();
            let storage_bytes = self
                .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                .await?;
            let segments = snap_handle
                .segments
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
            let prepare_phase_us = t0.elapsed().as_micros() as u64;
            let (results, query_phase_us, fetch_phase_us) = self
                .execute_query_on_view(
                    ns,
                    snap_handle.manifest.vector_dim,
                    snap_handle.manifest.named_vector_dims.clone(),
                    snap_handle.manifest.distance_metric,
                    snap_handle.manifest.schema.clone(),
                    snap_handle.manifest.column_catalog.clone(),
                    segments,
                    empty_delta,
                    None,
                    req.clone(),
                    eval_now_ms,
                    collector.clone(),
                    &limits,
                    est_working_bytes,
                )
                .await?;
            self.inner.usage.record_read(
                ns,
                results.len() as u64,
                cache_status,
                Some(storage_bytes),
            );
            let total_us = t0.elapsed().as_micros() as u64;
            collector.observe_peak_mem(self.inner.memory.used_bytes());
            let prof = collector.finalize_with_prepare(
                cache_status,
                total_us,
                results.len(),
                prepare_phase_us,
                query_phase_us,
                fetch_phase_us,
            );
            self.inner.observability.record_query_profile(&prof);
            return Ok(QueryResponse {
                namespace: ns.to_string(),
                took_ms: total_us as f64 / 1000.0,
                cache_status,
                results,
                profile: if req.profile { Some(prof) } else { None },
            });
        }

        let Some((handle, cache_status)) = self
            .hydrate_filtered_read(ns, needs.clone(), req.consistency, pruning_filter)
            .await?
        else {
            if require_exists {
                return Err(KallimaError::NamespaceNotFound(ns.to_string()));
            }
            let total_us = t0.elapsed().as_micros() as u64;
            let prof =
                collector.finalize_with_prepare(CacheStatus::Cold, total_us, 0, total_us, 0, 0);
            self.inner.observability.record_query_profile(&prof);
            return Ok(QueryResponse {
                namespace: ns.to_string(),
                took_ms: total_us as f64 / 1000.0,
                cache_status: CacheStatus::Cold,
                results: Vec::new(),
                profile: if req.profile { Some(prof) } else { None },
            });
        };

        let now_ms = self.inner.clock.now_ms();
        let storage_bytes = self.enforce_post_hydrate_read_quota(ns, &handle, now_ms)?;
        let (manifest_dim, manifest_named_dims, metric, schema, catalog, segments, delta) = {
            let st = self
                .inner
                .cache
                .read_state_with_needs(&handle, &needs)
                .await?;
            let mut named_dims = st.manifest.named_vector_dims.clone();
            for (sp, &d) in &st.delta.named_vector_dims {
                named_dims.entry(sp.clone()).or_insert(d);
            }
            (
                st.manifest.vector_dim,
                named_dims,
                st.manifest.distance_metric,
                st.manifest.schema.clone(),
                st.manifest.column_catalog.clone(),
                st.segments.clone(),
                st.delta.clone(),
            )
        };
        let prepare_phase_us = t0.elapsed().as_micros() as u64;
        let (results, query_phase_us, fetch_phase_us) = self
            .execute_query_on_view(
                ns,
                manifest_dim,
                manifest_named_dims,
                metric,
                schema,
                catalog,
                segments,
                delta,
                Some(handle),
                req.clone(),
                now_ms,
                collector.clone(),
                &limits,
                est_working_bytes,
            )
            .await?;
        self.inner
            .usage
            .record_read(ns, results.len() as u64, cache_status, Some(storage_bytes));

        let total_us = t0.elapsed().as_micros() as u64;
        collector.observe_peak_mem(self.inner.memory.used_bytes());
        let prof = collector.finalize_with_prepare(
            cache_status,
            total_us,
            results.len(),
            prepare_phase_us,
            query_phase_us,
            fetch_phase_us,
        );
        self.inner.observability.record_query_profile(&prof);

        Ok(QueryResponse {
            namespace: ns.to_string(),
            took_ms: total_us as f64 / 1000.0,
            cache_status,
            results,
            profile: if req.profile { Some(prof) } else { None },
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_query_on_view(
        &self,
        ns: &str,
        manifest_dim: Option<usize>,
        manifest_named_dims: BTreeMap<String, usize>,
        metric: DistanceMetric,
        schema: Option<NamespaceSchema>,
        catalog: ColumnCatalog,
        segments: Vec<ActiveSegment>,
        delta: DeltaOverlay,
        hot_handle: Option<Arc<HotNamespace>>,
        req: QueryRequest,
        now_ms: i64,
        collector: Arc<QueryProfileCollector>,
        limits: &QueryGuardrailsConfig,
        est_working_bytes: u64,
    ) -> Result<(Vec<ScoredDoc>, u64, u64)> {
        check_current_interrupt_now()?;
        if let (Some(q_vec), Some(exp_dim)) = (&req.vector, manifest_dim) {
            if q_vec.len() != exp_dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: exp_dim,
                    actual: q_vec.len(),
                });
            }
        }
        for nv in &req.multi_vectors {
            if let Some(&exp_dim) = manifest_named_dims.get(&nv.name) {
                if nv.vector.len() != exp_dim {
                    return Err(KallimaError::DimensionMismatch {
                        expected: exp_dim,
                        actual: nv.vector.len(),
                    });
                }
            }
        }

        let candidate_k = (req.top_k.saturating_mul(4)).max(64);
        // Decide once from requested branches, before any individual branch
        // can return empty. RRF scores depend on the entire branch tail.
        let has_text = req.text.is_some();
        let has_graph = req.graph.is_some();
        let active_branches = usize::from(has_text)
            + usize::from(has_graph)
            + usize::from(req.vector.is_some())
            + req.multi_vectors.len();
        let fusion = active_branches > 1;
        // All vector spaces use the same immutable view, visibility clock and Range budget.
        let timer = crate::observability::lazy::LazyQueryTimer::new(Some(collector.clone()));
        let search = lazy_vectors::LazyVectorQuery {
            engine: self,
            ns,
            segments: &segments,
            delta: &delta,
            req: &req,
            schema: schema.as_ref(),
            catalog: &catalog,
            metric,
            now_ms,
            candidate_k,
            fusion,
            timer: &timer,
        };
        let mut probes = search.primary_probes()?;
        // Keep both reservations until the mmap stage completes. Refuse a
        // query that exceeds its budget instead of changing its result set.
        let _expanded_memory = if let lazy_vectors::ProbePlan::LowDim { bytes, .. } = &probes {
            self.inner.circuit_breakers.check_memory_headroom(
                limits,
                &self.inner.memory,
                est_working_bytes.saturating_add(*bytes),
            )?;
            let query = reserve_current_query_memory(*bytes)?;
            let global = self
                .inner
                .memory
                .try_reserve(MemoryPoolKind::HotReaders, *bytes)?;
            Some((query, global))
        } else {
            None
        };
        search.plan_global_probes(&mut probes)?;
        let lazy_vec_hits = match &req.vector {
            Some(q) => search.search(None, q, &probes).await?,
            None => Vec::new(),
        };
        let mut lazy_named_vec_hits = Vec::with_capacity(req.multi_vectors.len());
        for nv in &req.multi_vectors {
            lazy_named_vec_hits.push(
                search
                    .search(
                        Some(&nv.name),
                        &nv.vector,
                        &lazy_vectors::ProbePlan::Disabled,
                    )
                    .await?,
            );
        }
        let (lazy_query_us, lazy_fetch_us) = timer.phases();
        let docs_gap_limit = self.inner.storage.io_config().docs_range_overfetch_bytes;
        let req = Arc::new(req);
        let delta_shadow_allowance = delta.deleted_ids.len() + delta.upserts.len();
        let fetch_k = candidate_k.saturating_add(delta_shadow_allowance);
        let prepared = self
            .search_lazy_segments(&segments, &req, &catalog, now_ms, fetch_k)
            .await?;
        let index_elapsed_us = prepared.elapsed_us;

        // CPU Stage: Offload all BM25, kcol filter, local VectorReader SIMD, named vector spaces,
        // exact rerank, 1-2 hop CSR graph expansion, Tri-Branch RRF, ACT-R Time-Decay, and Top-K hydration!
        let default_tokenizer = self.inner.cfg.default_tokenizer.clone();
        let collector_cpu = collector.clone();
        let (out, cpu_query_phase_us, cpu_fetch_phase_us) = self
            .inner
            .executor
            .spawn_query_cpu(move || -> Result<(Vec<ScoredDoc>, u64, u64)> {
                let t_qphase = Instant::now();
                let mut prepared = prepared;
                let mut local_rerank_cpu_us = 0u64;

                // 1. Optional BM25 branch across LSM segments (newest -> oldest) + DeltaOverlay
                let bm25_hits: Vec<TextHit> = if let Some(ref q_text) = req.text {
                    let t_bm25 = Instant::now();
                    let mut merged: HashMap<String, f32> = HashMap::new();
                    for (idx, seg) in segments.iter().enumerate().rev() {
                        check_current_interrupt_now()?;
                        if let Some(ref ft) = seg.reader.ft_reader {
                            let newer_segs = &segments[idx + 1..];
                            let (hits, post_allow) = if let Some(hits) = prepared.hits.remove(&idx)
                            {
                                (hits, None)
                            } else {
                                let k = fetch_k.saturating_add(seg.del_bitmap.len());
                                let (filter, allow, k) = if bm25::can_push_down(seg, &req, &catalog)
                                {
                                    (req.filter.as_ref(), None, k)
                                } else {
                                    let allow = evaluate_segment_filter(
                                        seg,
                                        req.filter.as_ref(),
                                        now_ms,
                                        req.validity,
                                        Some(&catalog),
                                    )?;
                                    if matches!(&allow, DocFilterSet::Allow(ids) if ids.is_empty())
                                    {
                                        continue;
                                    }
                                    (None, Some(allow), k.max(seg.reader.docs.len()))
                                };
                                let hits = ft.search_bm25_with_options(
                                    q_text,
                                    &req.fulltext_options,
                                    filter,
                                    now_ms,
                                    k,
                                )?;
                                (hits, allow)
                            };
                            for (i, h) in hits.into_iter().enumerate() {
                                check_current_interrupt(i)?;
                                if let Some(ref allow) = post_allow {
                                    if !allow.allows(&h.doc_id) {
                                        continue;
                                    }
                                }
                                if delta.is_shadowed(&h.doc_id)
                                    || seg.is_doc_deleted(&h.doc_id)
                                    || newer_segs
                                        .iter()
                                        .any(|ns| ns.has_live_id_unexpired_unchecked(&h.doc_id))
                                {
                                    continue;
                                }
                                merged.entry(h.doc_id).or_insert(h.score);
                            }
                        }
                    }
                    drop(prepared);
                    for h in delta.search_bm25_with_options_and_validity(
                        q_text,
                        &req.fulltext_options,
                        &default_tokenizer,
                        req.filter.as_ref(),
                        now_ms,
                        req.validity,
                        candidate_k,
                    )? {
                        merged.insert(h.doc_id, h.score);
                    }
                    let mut list: Vec<TextHit> = merged
                        .into_iter()
                        .map(|(doc_id, score)| TextHit { doc_id, score })
                        .collect();
                    list.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| a.doc_id.cmp(&b.doc_id))
                    });
                    list.truncate(candidate_k);
                    collector_cpu.add_bm25_us(
                        index_elapsed_us.saturating_add(t_bm25.elapsed().as_micros() as u64),
                    );
                    list
                } else {
                    Vec::new()
                };

                let search_stage1 =
                    |reader: &dyn VectorReader,
                     query: &[f32],
                     exact: bool,
                     pred: &dyn DocIdPredicate| {
                        let limit = vector_stage1_k(candidate_k, exact);
                        if fusion {
                            reader.search_for_fusion(
                                query,
                                limit,
                                exact,
                                pred,
                                req.filter.as_ref().map(|f| (f, &catalog, schema.as_ref())),
                            )
                        } else {
                            reader.search(query, limit, Some(pred))
                        }
                    };
                // 2a. Optional primary Vector branch across local mmap `VectorReader`s + `lazy_vec_hits` + `DeltaOverlay`
                let vec_hits: Vec<VectorHit> = if let Some(ref q_vec) = req.vector {
                    let mut q_unit_buf = Vec::new();
                    let q_prepared: &[f32] = if metric == DistanceMetric::Cosine {
                        let norm = crate::simd::norm_sq_f32(q_vec).sqrt();
                        if norm > 0.0 {
                            let inv = 1.0 / norm;
                            q_unit_buf.extend(q_vec.iter().map(|&x| x * inv));
                            &q_unit_buf
                        } else {
                            q_vec
                        }
                    } else {
                        q_vec
                    };

                    let mut merged: HashMap<String, f32> = HashMap::new();
                    for h in lazy_vec_hits {
                        merged.entry(h.doc_id).or_insert(h.score);
                    }
                    for (idx, seg) in segments.iter().enumerate().rev() {
                        check_current_interrupt_now()?;
                        if let Some(ref vr) = seg.reader.vec_reader {
                            let newer_segs = &segments[idx + 1..];
                            let t_f = Instant::now();
                            let base_allow = evaluate_segment_filter(
                                seg,
                                req.filter.as_ref(),
                                now_ms,
                                req.validity,
                                Some(&catalog),
                            )?;
                            collector_cpu.add_filter_us(t_f.elapsed().as_micros() as u64);
                            let pred = SegmentPlusDeltaPredicate::new(
                                &base_allow,
                                seg,
                                newer_segs,
                                &delta,
                            );
                            let should_rerank = req.rerank_exact
                                && seg.reader.docs.has_lossless_vectors()
                                && vr.engine_id() != "flat-f32-v1";
                            let t_s1 = Instant::now();
                            let extra = probes.limit(idx);
                            let unrestricted = matches!(base_allow, DocFilterSet::All);
                            let stage1 = if probes.multiplier() > 1 && unrestricted && should_rerank
                            {
                                if let Some(cap) = probes.cap(idx) {
                                    vr.search_with_probe_cap(q_vec, candidate_k, &pred, cap)?
                                } else {
                                    vr.search_with_probe_multiplier(
                                        q_vec,
                                        candidate_k,
                                        &pred,
                                        probes.multiplier(),
                                    )?
                                }
                            } else if extra > 0 && unrestricted {
                                let limit = vector_stage1_k(candidate_k, should_rerank);
                                if matches!(probes, lazy_vectors::ProbePlan::Single) {
                                    vr.search_adaptive(q_vec, limit, &pred)?
                                } else {
                                    vr.search_with_extra_probes(q_vec, limit, &pred, extra)?
                                }
                            } else {
                                search_stage1(vr.as_ref(), q_vec, should_rerank, &pred)?
                            };
                            collector_cpu.add_vec_fastscan_us(t_s1.elapsed().as_micros() as u64);
                            collector_cpu.add_candidates_stage1(stage1.len() as u64);

                            let t_rr = Instant::now();
                            let mut reranked = 0u64;
                            for (i, h) in stage1.into_iter().enumerate() {
                                check_current_interrupt(i)?;
                                let score = if should_rerank {
                                    reranked += 1;
                                    seg.reader
                                        .docs
                                        .score_doc_exact(&h.doc_id, q_prepared, metric)
                                        .unwrap_or(h.score)
                                } else {
                                    h.score
                                };
                                merged.entry(h.doc_id).or_insert(score);
                            }
                            if should_rerank {
                                let rr_us = t_rr.elapsed().as_micros() as u64;
                                local_rerank_cpu_us = local_rerank_cpu_us.saturating_add(rr_us);
                                collector_cpu.add_rerank_cpu_us(rr_us);
                                collector_cpu.add_reranked_exact(reranked);
                            }
                        }
                    }
                    let t_dvec = Instant::now();
                    for h in delta.search_vector_with_validity(
                        q_vec,
                        metric,
                        req.filter.as_ref(),
                        now_ms,
                        req.validity,
                        candidate_k,
                    ) {
                        merged.insert(h.doc_id, h.score);
                    }
                    collector_cpu.add_vec_fastscan_us(t_dvec.elapsed().as_micros() as u64);
                    let mut list: Vec<VectorHit> = merged
                        .into_iter()
                        .map(|(doc_id, score)| VectorHit { doc_id, score })
                        .collect();
                    list.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| a.doc_id.cmp(&b.doc_id))
                    });
                    list.truncate(candidate_k);
                    list
                } else {
                    Vec::new()
                };

                // 2b. Optional Named Multi-Vector Space branches (`req.multi_vectors`)
                let mut named_vec_branches: Vec<(Vec<VectorHit>, f32)> =
                    Vec::with_capacity(req.multi_vectors.len());
                for (nv, lazy_hits) in req.multi_vectors.iter().zip(lazy_named_vec_hits) {
                    let q_vec = &nv.vector;
                    let mut q_unit_buf = Vec::new();
                    let q_prepared: &[f32] = if metric == DistanceMetric::Cosine {
                        let norm = crate::simd::norm_sq_f32(q_vec).sqrt();
                        if norm > 0.0 {
                            let inv = 1.0 / norm;
                            q_unit_buf.extend(q_vec.iter().map(|&x| x * inv));
                            &q_unit_buf
                        } else {
                            q_vec
                        }
                    } else {
                        q_vec
                    };

                    let mut merged: HashMap<String, f32> = HashMap::new();
                    for h in lazy_hits {
                        merged.entry(h.doc_id).or_insert(h.score);
                    }
                    for (idx, seg) in segments.iter().enumerate().rev() {
                        check_current_interrupt_now()?;
                        if let Some(vr) = seg.reader.named_vec_readers.get(&nv.name) {
                            let newer_segs = &segments[idx + 1..];
                            let t_f = Instant::now();
                            let base_allow = evaluate_segment_filter(
                                seg,
                                req.filter.as_ref(),
                                now_ms,
                                req.validity,
                                Some(&catalog),
                            )?;
                            collector_cpu.add_filter_us(t_f.elapsed().as_micros() as u64);
                            let pred = SegmentPlusDeltaPredicate::new(
                                &base_allow,
                                seg,
                                newer_segs,
                                &delta,
                            );
                            let should_rerank = req.rerank_exact
                                && seg.reader.docs.has_named_lossless_vectors(&nv.name)
                                && vr.engine_id() != "flat-f32-v1";
                            let t_s1 = Instant::now();
                            let stage1 = search_stage1(vr.as_ref(), q_vec, should_rerank, &pred)?;
                            collector_cpu.add_vec_fastscan_us(t_s1.elapsed().as_micros() as u64);
                            collector_cpu.add_candidates_stage1(stage1.len() as u64);

                            let t_rr = Instant::now();
                            let mut reranked = 0u64;
                            for (i, h) in stage1.into_iter().enumerate() {
                                check_current_interrupt(i)?;
                                let score = if should_rerank {
                                    reranked += 1;
                                    seg.reader
                                        .docs
                                        .score_doc_exact_named(
                                            &nv.name, &h.doc_id, q_prepared, metric,
                                        )
                                        .unwrap_or(h.score)
                                } else {
                                    h.score
                                };
                                merged.entry(h.doc_id).or_insert(score);
                            }
                            if should_rerank {
                                let rr_us = t_rr.elapsed().as_micros() as u64;
                                local_rerank_cpu_us = local_rerank_cpu_us.saturating_add(rr_us);
                                collector_cpu.add_rerank_cpu_us(rr_us);
                                collector_cpu.add_reranked_exact(reranked);
                            }
                        }
                    }
                    let t_dvec = Instant::now();
                    for h in delta.search_vector_space_with_validity(
                        Some(&nv.name),
                        q_vec,
                        metric,
                        req.filter.as_ref(),
                        now_ms,
                        req.validity,
                        candidate_k,
                    ) {
                        merged.insert(h.doc_id, h.score);
                    }
                    collector_cpu.add_vec_fastscan_us(t_dvec.elapsed().as_micros() as u64);
                    let mut list: Vec<VectorHit> = merged
                        .into_iter()
                        .map(|(doc_id, score)| VectorHit { doc_id, score })
                        .collect();
                    list.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| a.doc_id.cmp(&b.doc_id))
                    });
                    list.truncate(candidate_k);
                    named_vec_branches.push((list, nv.weight));
                }

                // 2c. Optional Embedded CSR Graph Expansion (`edges.kcol` + `DeltaOverlay`, 1–2 hops, bi-temporal)
                let graph_hits: Vec<GraphHit> = if let Some(ref g_opts) = req.graph {
                    let mut extra_seeds: Vec<String> = Vec::new();
                    if g_opts.seed_from_hits {
                        let seed_limit = req.top_k.clamp(1, 16);
                        let mut seed_doc_ids: Vec<String> = Vec::new();
                        let mut seen_seed_docs: HashSet<String> = HashSet::new();
                        let mut push_doc = |id: &str| {
                            if seed_doc_ids.len() < seed_limit
                                && seen_seed_docs.insert(id.to_string())
                            {
                                seed_doc_ids.push(id.to_string());
                            }
                        };
                        for i in 0..seed_limit {
                            if let Some(h) = bm25_hits.get(i) {
                                push_doc(&h.doc_id);
                            }
                            if let Some(h) = vec_hits.get(i) {
                                push_doc(&h.doc_id);
                            }
                            for (branch, _) in &named_vec_branches {
                                if let Some(h) = branch.get(i) {
                                    push_doc(&h.doc_id);
                                }
                            }
                        }
                        for did in seed_doc_ids {
                            if let Some(ref field) = g_opts.seed_entity_field {
                                if let Some(doc) = load_effective_live_doc_projected(
                                    &did,
                                    &segments,
                                    &delta,
                                    false,
                                    false,
                                    true,
                                    None,
                                    now_ms,
                                    Some(&catalog),
                                )? {
                                    match doc.attributes.get(field) {
                                        Some(AttrValue::String(s)) if !s.is_empty() => {
                                            extra_seeds.push(s.clone());
                                        }
                                        Some(AttrValue::StringList(list)) => {
                                            for s in list {
                                                if !s.is_empty() {
                                                    extra_seeds.push(s.clone());
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            extra_seeds.push(did);
                        }
                    }
                    let (_, hits, _) = expand_graph_over_state(
                        &segments,
                        &delta,
                        g_opts,
                        &extra_seeds,
                        req.validity,
                        now_ms,
                        |id| {
                            doc_matches_filter_and_validity(
                                id,
                                &segments,
                                &delta,
                                req.filter.as_ref(),
                                now_ms,
                                req.validity,
                                Some(&catalog),
                            )
                        },
                    );
                    hits
                } else {
                    Vec::new()
                };

                // 3. Fuse or degrade cleanly across pure-filter, single-branch, and Tri-Branch/Multi-Vector RRF
                let t_rrf = Instant::now();
                let mut all_vec_branches: Vec<(&[VectorHit], f32)> = Vec::with_capacity(
                    usize::from(req.vector.is_some()) + named_vec_branches.len(),
                );
                if req.vector.is_some() {
                    all_vec_branches.push((vec_hits.as_slice(), req.rrf.vector_weight));
                }
                for (hits, w) in &named_vec_branches {
                    all_vec_branches.push((hits.as_slice(), *w));
                }
                let mut candidates: Vec<FusedHit> = if active_branches == 0 {
                    let t_f = Instant::now();
                    let res = collect_pure_filter_candidates(
                        &segments,
                        &delta,
                        req.filter.as_ref(),
                        now_ms,
                        req.validity,
                        Some(&catalog),
                    )?;
                    collector_cpu.add_filter_us(t_f.elapsed().as_micros() as u64);
                    res
                } else if active_branches == 1 {
                    if has_text {
                        bm25_hits
                            .into_iter()
                            .map(|h| FusedHit {
                                doc_id: h.doc_id,
                                score: h.score,
                                bm25_score: Some(h.score),
                                vector_score: None,
                                graph_score: None,
                            })
                            .collect()
                    } else if has_graph {
                        graph_hits
                            .into_iter()
                            .map(|h| FusedHit {
                                doc_id: h.doc_id,
                                score: h.score,
                                bm25_score: None,
                                vector_score: None,
                                graph_score: Some(h.score),
                            })
                            .collect()
                    } else {
                        all_vec_branches[0]
                            .0
                            .iter()
                            .map(|h| FusedHit {
                                doc_id: h.doc_id.clone(),
                                score: h.score,
                                bm25_score: None,
                                vector_score: Some(h.score),
                                graph_score: None,
                            })
                            .collect()
                    }
                } else {
                    let graph_weight = req.graph.as_ref().map_or(0.0, |g| g.weight);
                    rrf_fuse_multi(
                        &bm25_hits,
                        &all_vec_branches,
                        &graph_hits,
                        graph_weight,
                        req.rrf,
                        candidate_k,
                    )
                };

                // 4. Mandatory TTL + bi-temporal validity double-check & optional ACT-R Time-Decay rescoring
                record_current_rows_read(candidates.len() as u64)?;
                candidates.retain(|c| {
                    is_candidate_alive_and_valid(&c.doc_id, &segments, &delta, now_ms, req.validity)
                });

                if let Some(td) = req.time_decay {
                    for c in &mut candidates {
                        if let Some((updated_ms, access_count, last_accessed, importance)) =
                            lookup_decay_meta(&c.doc_id, &segments, &delta, hot_handle.as_deref())
                        {
                            if td.is_actr_enabled() {
                                let ref_ts =
                                    last_accessed.map_or(updated_ms, |la| la.max(updated_ms));
                                c.score = apply_actr_time_decay(
                                    c.score,
                                    ref_ts,
                                    now_ms,
                                    td,
                                    access_count,
                                    importance.unwrap_or(0.0),
                                );
                            } else {
                                c.score = apply_time_decay(c.score, updated_ms, now_ms, td);
                            }
                        }
                    }
                    candidates.sort_by(|a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| a.doc_id.cmp(&b.doc_id))
                    });
                }

                candidates.truncate(req.top_k);
                check_current_result_rows(candidates.len())?;

                // Zero-PUT ACT-R access reinforcement: record final Top-K winners into the bounded
                // in-memory `AccessBuffer` (live queries only; historical `as_of` snapshots pass `None`).
                if req.record_access {
                    if let Some(ref h) = hot_handle {
                        let winner_ids: Vec<String> =
                            candidates.iter().map(|c| c.doc_id.clone()).collect();
                        h.record_accesses(&winner_ids, now_ms);
                    }
                }

                collector_cpu.add_rrf_decay_us(t_rrf.elapsed().as_micros() as u64);
                let query_phase_us = t_qphase
                    .elapsed()
                    .as_micros()
                    .saturating_sub(local_rerank_cpu_us as u128)
                    as u64;

                // 5. Fetch Phase: Hydrate full Document & optional snippets ONLY for final Top-K winners!
                let t_fetch = Instant::now();
                let mut out = Vec::with_capacity(candidates.len());
                // A single allowance covers all windows and segments of this ranking.
                let mut gap_budget = docs_gap_budget(&segments, candidates.len(), docs_gap_limit);
                for window in candidates.chunks(64) {
                    check_current_interrupt_now()?;
                    let t_hyd = Instant::now();
                    let winners = load_query_winners(
                        window,
                        &segments,
                        &delta,
                        &req,
                        now_ms,
                        &catalog,
                        &mut gap_budget,
                    )?;
                    collector_cpu.add_doc_hydrate_us(t_hyd.elapsed().as_micros() as u64);
                    for (c, mut doc, tokenizer) in winners {
                        overlay_access_on_doc(&mut doc, &delta, hot_handle.as_deref());
                        if req.include_attributes {
                            if let Some(ref s) = schema {
                                s.apply_read_defaults(&mut doc.attributes, None);
                            }
                        }
                        let snippet = if req.fulltext_options.include_snippets {
                            let t_snip = Instant::now();
                            let s = req.text.as_deref().and_then(|q_text| {
                                generate_snippet(
                                    &doc,
                                    q_text,
                                    &req.fulltext_options,
                                    tokenizer.unwrap_or(&default_tokenizer),
                                )
                            });
                            collector_cpu.add_snippet_us(t_snip.elapsed().as_micros() as u64);
                            s
                        } else {
                            None
                        };
                        out.push(ScoredDoc {
                            id: doc.id,
                            score: c.score,
                            bm25_score: c.bm25_score,
                            vector_score: c.vector_score,
                            graph_score: c.graph_score,
                            text: doc.text,
                            vector: if req.include_vectors {
                                doc.vector
                            } else {
                                None
                            },
                            named_vectors: if req.include_vectors {
                                doc.named_vectors
                            } else {
                                BTreeMap::new()
                            },
                            attributes: if req.include_attributes {
                                doc.attributes
                            } else {
                                BTreeMap::new()
                            },
                            created_at_ms: doc.created_at_ms,
                            updated_at_ms: doc.updated_at_ms,
                            expires_at_ms: doc.expires_at_ms,
                            valid_from_ms: doc.valid_from_ms,
                            valid_until_ms: doc.valid_until_ms,
                            superseded_by: doc.superseded_by,
                            access_count: doc.access_count,
                            last_accessed_at_ms: doc.last_accessed_at_ms,
                            importance: doc.importance,
                            snippet,
                        });
                    }
                }
                let fetch_phase_us =
                    (t_fetch.elapsed().as_micros() as u64).saturating_add(local_rerank_cpu_us);
                Ok((out, query_phase_us, fetch_phase_us))
            })
            .await?;

        // Account any lazy RaBitQ rerank IO/CPU under Fetch Phase and partition IO/FastScan under Query Phase.
        let total_query_phase_us = cpu_query_phase_us
            .saturating_add(lazy_query_us)
            .saturating_add(index_elapsed_us);
        let total_fetch_phase_us = cpu_fetch_phase_us.saturating_add(lazy_fetch_us);
        Ok((out, total_query_phase_us, total_fetch_phase_us))
    }

    /// Direct $O(|ids|)$ document lookup by ID (merges `DeltaOverlay` + LSM `MmapDocStore` tiers + optional `docs_vec.bin`).
    /// Enforces mandatory TTL gate (`doc.is_alive(now_ms)`) and preserves requested ID order for found live docs.
    pub async fn get(
        &self,
        ns: &str,
        ids: &[String],
        include_vectors: bool,
        consistency: ConsistencyLevel,
    ) -> Result<Vec<Document>> {
        self.get_at(ns, ids, None, include_vectors, consistency)
            .await
    }

    /// Point-in-time variant of [`KallimaEngine::get`] supporting read-only `as_of` snapshots.
    pub async fn get_at(
        &self,
        ns: &str,
        ids: &[String],
        as_of: Option<SnapshotRef>,
        include_vectors: bool,
        consistency: ConsistencyLevel,
    ) -> Result<Vec<Document>> {
        validate_namespace_id(ns)?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.enforce_pre_hydrate_read_quota(ns)?;

        let needs = SegmentNeeds::point();

        let (cache_status, storage_bytes, eval_now_ms, schema, catalog, segments, delta, hot_opt) =
            if let Some(ref target) = as_of {
                let (snap_manifest, eval_ts) = self.resolve_snapshot_manifest(ns, target).await?;
                let (snap_handle, cs) = self
                    .inner
                    .cache
                    .get_or_open_snapshot(ns, snap_manifest, needs)
                    .await?;
                let quota_now_ms = self.inner.clock.now_ms();
                let sb = self
                    .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                    .await?;
                let segs = snap_handle
                    .segments
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
                (
                    cs,
                    sb,
                    eval_ts,
                    snap_handle.manifest.schema.clone(),
                    snap_handle.manifest.column_catalog.clone(),
                    segs,
                    empty_delta,
                    None,
                )
            } else {
                let Some((handle, cs)) = self.hydrate_read(ns, needs.clone(), consistency).await?
                else {
                    return Ok(Vec::new());
                };

                let now_ms = self.inner.clock.now_ms();
                let sb = self.enforce_post_hydrate_read_quota(ns, &handle, now_ms)?;
                let (sc, cat, segs, d) = {
                    let st = self
                        .inner
                        .cache
                        .read_state_with_needs(&handle, &needs)
                        .await?;
                    (
                        st.manifest.schema.clone(),
                        st.manifest.column_catalog.clone(),
                        st.segments.clone(),
                        st.delta.clone(),
                    )
                };
                (cs, sb, now_ms, sc, cat, segs, d, Some(handle))
            };

        // Resolve shadowing, tombstones and TTL before planning any payload IO.
        // Only compacted hits need batch slots. Overlay values are already live.
        let mut out = Vec::with_capacity(ids.len());
        let mut text_batches = BTreeMap::new();
        let mut text_positions = Vec::new();
        let mut vector_batches = BTreeMap::new();
        for id in ids {
            let Some(source) =
                live_doc_source(id, &segments, &delta, eval_now_ms, ValidityScope::All)
            else {
                continue;
            };
            let lazy = matches!(source, LiveDocSource::Segment(reader, _) if reader.docs.is_lazy());
            let Some(mut doc) = source.load_projected(
                id,
                !lazy,
                include_vectors,
                true,
                None,
                eval_now_ms,
                Some(&catalog),
            )?
            else {
                continue;
            };
            if let LiveDocSource::Segment(reader, row) = source {
                if lazy {
                    let (_, rows) = text_batches
                        .entry(reader.seg_id.as_str())
                        .or_insert_with(|| (&reader.docs, Vec::new()));
                    rows.push((text_positions.len(), row));
                    text_positions.push(out.len());
                }
                if include_vectors && reader.docs.needs_point_vectors() {
                    let (_, rows) = vector_batches
                        .entry(reader.seg_id.as_str())
                        .or_insert_with(|| (reader, Vec::new()));
                    rows.push((out.len(), row));
                }
            }
            overlay_access_on_doc(&mut doc, &delta, hot_opt.as_deref());
            if let Some(ref s) = schema {
                s.apply_read_defaults(&mut doc.attributes, None);
            }
            out.push(doc);
        }
        if !text_positions.is_empty() {
            let mut texts = vec![None; text_positions.len()];
            MmapDocStore::load_point_text(text_batches.into_values(), &mut texts).await?;
            for (position, text) in text_positions.into_iter().zip(texts) {
                out[position].text = text;
            }
        }
        for (reader, rows) in vector_batches.into_values() {
            self.inner
                .cache
                .fill_point_vectors(reader, &rows, &mut out)
                .await?;
        }
        self.inner
            .usage
            .record_read(ns, ids.len() as u64, cache_status, Some(storage_bytes));
        Ok(out)
    }

    /// Counts alive documents in `ns` matching optional `filter` using `docs.kcol` Bitmap/ZoneMap indexes
    /// (zero JSON parsing, zero `ft.idx`/`vec.idx`/`docs_vec.bin` download on cold `.kseg v2`!).
    pub async fn count(
        &self,
        ns: &str,
        filter: Option<Filter>,
        consistency: ConsistencyLevel,
    ) -> Result<usize> {
        self.count_at(ns, filter, None, consistency).await
    }

    /// Point-in-time variant of [`KallimaEngine::count`] supporting read-only `as_of` snapshots.
    pub async fn count_at(
        &self,
        ns: &str,
        filter: Option<Filter>,
        as_of: Option<SnapshotRef>,
        consistency: ConsistencyLevel,
    ) -> Result<usize> {
        validate_namespace_id(ns)?;
        if let Some(ref f) = filter {
            f.validate()?;
        }
        self.enforce_pre_hydrate_read_quota(ns)?;

        let (cache_status, storage_bytes, eval_now_ms, catalog, segments, delta) =
            if let Some(ref target) = as_of {
                let (snap_manifest, eval_ts) = self.resolve_snapshot_manifest(ns, target).await?;
                let (snap_handle, cs) = self
                    .inner
                    .cache
                    .get_or_open_snapshot(ns, snap_manifest, SegmentNeeds::DOCS_ONLY)
                    .await?;
                let quota_now_ms = self.inner.clock.now_ms();
                let sb = self
                    .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                    .await?;
                let segs = snap_handle
                    .segments
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
                (
                    cs,
                    sb,
                    eval_ts,
                    snap_handle.manifest.column_catalog.clone(),
                    segs,
                    empty_delta,
                )
            } else {
                let Some((handle, cs)) = self
                    .hydrate_read(ns, SegmentNeeds::DOCS_ONLY, consistency)
                    .await?
                else {
                    return Ok(0);
                };

                let now_ms = self.inner.clock.now_ms();
                let sb = self.enforce_post_hydrate_read_quota(ns, &handle, now_ms)?;
                let (cat, segs, d) = {
                    let st = self
                        .inner
                        .cache
                        .read_state_with_needs(&handle, &SegmentNeeds::DOCS_ONLY)
                        .await?;
                    (
                        st.manifest.column_catalog.clone(),
                        st.segments.clone(),
                        st.delta.clone(),
                    )
                };
                (cs, sb, now_ms, cat, segs, d)
            };

        let cnt = count_matching_live_docs(
            &segments,
            &delta,
            filter.as_ref(),
            eval_now_ms,
            ValidityScope::Current,
            Some(&catalog),
        )?;
        self.inner
            .usage
            .record_read(ns, cnt as u64, cache_status, Some(storage_bytes));
        Ok(cnt)
    }

    /// Captures a first-class immutable [`ReadSnapshot`] binding multi-branch hybrid queries
    /// and multi-page cursor scans to one consistent `(epoch, wal_seq, eval_ts_ms)` state.
    pub async fn open_read_snapshot(
        &self,
        ns: &str,
        consistency: ConsistencyLevel,
    ) -> Result<ReadSnapshot> {
        validate_namespace_id(ns)?;
        self.enforce_pre_hydrate_read_quota(ns)?;
        let Some((handle, _)) = self
            .hydrate_read(ns, SegmentNeeds::DOCS_ONLY, consistency)
            .await?
        else {
            return Ok(ReadSnapshot {
                generation: None,
                namespace: ns.to_string(),
                epoch: 0,
                wal_seq: 0,
                eval_ts_ms: self.inner.clock.now_ms(),
            });
        };

        let eval_ts_ms = self.inner.clock.now_ms();
        let (epoch, wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.manifest.epoch, st.delta.latest_wal_seq)
        };
        Ok(ReadSnapshot {
            generation: handle.generation.clone(),
            namespace: ns.to_string(),
            epoch,
            wal_seq,
            eval_ts_ms,
        })
    }

    /// Resolves an immutable [`ReadSnapshot`] into `(cache_status, storage_bytes, eval_ts_ms, schema, catalog, segments, delta)`.
    /// Fast-paths O(1) against the Hot handle when `(epoch, wal_seq)` matches, and transparently
    /// reconstructs the exact historical `(epoch, wal_seq)` state if concurrent writes or compactions advanced HEAD!
    #[allow(clippy::type_complexity)]
    async fn resolve_read_snapshot_state(
        &self,
        ns: &str,
        snapshot: &ReadSnapshot,
        needs: SegmentNeeds,
    ) -> Result<(
        CacheStatus,
        u64,
        i64,
        Option<NamespaceSchema>,
        ColumnCatalog,
        Vec<ActiveSegment>,
        DeltaOverlay,
    )> {
        if snapshot.namespace != ns {
            return Err(KallimaError::InvalidArgument(format!(
                "ReadSnapshot belongs to namespace '{}', cannot read '{ns}'",
                snapshot.namespace
            )));
        }
        if snapshot.epoch == 0 && snapshot.wal_seq == 0 {
            return Ok((
                CacheStatus::Hot,
                0,
                snapshot.eval_ts_ms,
                None,
                ColumnCatalog::default(),
                Vec::new(),
                DeltaOverlay::new(0),
            ));
        }

        let head = self.inner.storage.inspect_namespace(ns).await?;
        if head.has_tombstone || head.generation != snapshot.generation {
            return Err(KallimaError::SnapshotExpired(format!(
                "namespace '{ns}' has been deleted or recreated"
            )));
        }
        // Fast-path: Hot handle still at exact `(epoch, wal_seq)` with required components loaded!
        if let Some(handle) = self.inner.cache.peek_hot(ns) {
            let hot_hit = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                if handle.generation == snapshot.generation
                    && st.manifest.epoch == snapshot.epoch
                    && st.delta.latest_wal_seq == snapshot.wal_seq
                    && st.segments.iter().all(|s| s.reader.satisfies(&needs))
                {
                    Some((
                        st.manifest.schema.clone(),
                        st.manifest.column_catalog.clone(),
                        st.segments.clone(),
                        st.delta.clone(),
                    ))
                } else {
                    None
                }
            };
            if let Some((sc, cat, segs, d)) = hot_hit {
                let live_now = self.inner.clock.now_ms();
                let manifest = handle
                    .state
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .manifest
                    .clone();
                let sb = self
                    .enforce_snapshot_read_quota(ns, &manifest, live_now)
                    .await?;
                return Ok((CacheStatus::Hot, sb, snapshot.eval_ts_ms, sc, cat, segs, d));
            }
        }

        // Isolated historical snapshot reconstruction: open `snapshot.epoch` + replay WALs `<= snapshot.wal_seq`.
        let snap_manifest = if snapshot.epoch == 0 {
            Manifest::new_empty(ns, snapshot.eval_ts_ms)
        } else {
            load_manifest_epoch_in(
                &self.inner.storage,
                ns,
                snapshot.epoch,
                snapshot.generation.as_deref(),
            )
            .await?
            .ok_or_else(|| {
                KallimaError::SnapshotExpired(format!(
                    "manifest epoch {} no longer available for namespace '{ns}'",
                    snapshot.epoch
                ))
            })?
        };

        let mut pending_wals = Vec::new();
        let mut has_patch = false;
        if snapshot.wal_seq < snap_manifest.compacted_wal_seq {
            return Err(KallimaError::InvalidArgument(format!(
                "snapshot WAL {} precedes compacted WAL {} for '{ns}'",
                snapshot.wal_seq, snap_manifest.compacted_wal_seq
            )));
        }
        for prev in snap_manifest.compacted_wal_seq..snapshot.wal_seq {
            let seq = prev + 1;
            let (batch, len, crc) =
                read_for_generation(&self.inner.storage, ns, seq, snapshot.generation.as_deref())
                    .await?
                    .ok_or_else(|| {
                        KallimaError::SnapshotExpired(format!(
                            "WAL {seq} no longer available for namespace '{ns}', epoch {}",
                            snapshot.epoch
                        ))
                    })?;
            if batch.seq != seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "snapshot WAL sequence {} does not match key {seq} for '{ns}'",
                    batch.seq
                )));
            }
            if batch
                .ops
                .iter()
                .any(|op| matches!(op, WalOp::Patch { .. } | WalOp::Supersede { .. }))
            {
                has_patch = true;
            }
            pending_wals.push((batch, len, crc));
        }
        let open_needs = if has_patch {
            needs.union(&SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
        } else {
            needs
        };

        let (cs, sb, segs, schema, catalog) = if snap_manifest.segments.is_empty() {
            (
                CacheStatus::Warm,
                self.enforce_snapshot_read_quota(ns, &snap_manifest, self.inner.clock.now_ms())
                    .await?,
                Vec::new(),
                snap_manifest.schema.clone(),
                snap_manifest.column_catalog.clone(),
            )
        } else {
            let (snap_handle, cs) = self
                .inner
                .cache
                .get_or_open_snapshot(ns, snap_manifest.clone(), open_needs)
                .await?;
            let quota_now_ms = self.inner.clock.now_ms();
            let sb = self
                .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                .await?;
            let segs = snap_handle
                .segments
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            (
                cs,
                sb,
                segs,
                snap_handle.manifest.schema.clone(),
                snap_handle.manifest.column_catalog.clone(),
            )
        };

        let mut delta = DeltaOverlay::new(snap_manifest.compacted_wal_seq);
        for (batch, len, crc) in pending_wals {
            delta.apply_wal_batch_with_catalog(&batch, len, crc, &segs, Some(&catalog));
        }
        Ok((cs, sb, snapshot.eval_ts_ms, schema, catalog, segs, delta))
    }

    /// Turbopuffer-style grouped `Count` + SQL `SUM/AVG/MIN/MAX` aggregation over live filtered docs.
    /// Uses `docs.kcol` dictionary-accelerated column aggregation (zero JSON parsing, zero `text` read)
    /// when only counting, and Kleene 3-valued [`Expr`] + checked [`AggAccumulator`] for analytical metrics.
    pub async fn aggregate(&self, ns: &str, req: AggregateRequest) -> Result<AggregateResponse> {
        let limits = self
            .inner
            .cfg
            .guardrails
            .apply_override(req.guardrails.as_ref());
        let tracker =
            QueryGuardrailTracker::new(limits.clone(), Some(self.inner.circuit_breakers.clone()));
        let ctx = ExecutionContext::builder(self.inner.clock.clone())
            .timeout_ms(limits.max_execution_ms)
            .guardrails(Some(tracker))
            .build();
        self.aggregate_with_context(ns, req, ctx).await
    }

    /// Executes `aggregate` bound to a caller-supplied [`ExecutionContext`] (enabling external
    /// cancellation, explicit deadlines, and per-request resource guardrails).
    pub async fn aggregate_with_context(
        &self,
        ns: &str,
        req: AggregateRequest,
        ctx: Arc<ExecutionContext>,
    ) -> Result<AggregateResponse> {
        use tracing::Instrument;
        let ctx = if ctx.guardrails.is_some() {
            ctx
        } else {
            let limits = self
                .inner
                .cfg
                .guardrails
                .apply_override(req.guardrails.as_ref());
            let tracker = QueryGuardrailTracker::new(
                limits.clone(),
                Some(self.inner.circuit_breakers.clone()),
            );
            let deadline_ms = ctx.deadline_ms.or_else(|| {
                limits
                    .max_execution_ms
                    .map(|ms| self.inner.clock.now_ms().saturating_add(ms as i64))
            });
            ExecutionContext::builder(self.inner.clock.clone())
                .trace_id(ctx.trace_id.clone())
                .deadline_ms(deadline_ms)
                .cancel_token(ctx.cancel_token.clone())
                .bypass_cache(ctx.bypass_cache)
                .profile(ctx.profile.clone())
                .guardrails(Some(tracker))
                .build()
        };
        let span = tracing::info_span!("kallima.aggregate", trace_id = %ctx.trace_id, ns);
        let ctx_clone = ctx.clone();
        let res = with_exec_context(ctx, Box::pin(self.aggregate_inner(ns, req, ctx_clone)))
            .instrument(span)
            .await;
        if matches!(res, Err(KallimaError::DeadlineExceeded { .. })) {
            self.inner.circuit_breakers.record_trip("max_execution_ms");
        }
        res
    }

    async fn aggregate_inner(
        &self,
        ns: &str,
        req: AggregateRequest,
        ctx: Arc<ExecutionContext>,
    ) -> Result<AggregateResponse> {
        validate_namespace_id(ns)?;
        let limits = ctx
            .guardrails
            .as_ref()
            .map(|g| g.limits().clone())
            .unwrap_or_else(|| {
                self.inner
                    .cfg
                    .guardrails
                    .apply_override(req.guardrails.as_ref())
            });
        if let Some(ref f) = req.filter {
            self.inner.circuit_breakers.check_filter_regex(&limits, f)?;
            f.validate()?;
        }
        if let Some(ref e) = req.expr {
            self.inner.circuit_breakers.check_expr_regex(&limits, e)?;
            e.validate()?;
        }
        for m in &req.metrics {
            m.validate()?;
        }
        ctx.check_interrupt_now()?;
        let t0 = Instant::now();
        if is_sys_table_name(ns) {
            let mut batch = self.read_sys_table(ns).await?;
            record_current_rows_read(batch.num_rows() as u64)?;
            let pred = match (&req.filter, &req.expr) {
                (Some(f), Some(e)) => Some(Expr::and(Expr::from_filter(f), e.clone())),
                (Some(f), None) => Some(Expr::from_filter(f)),
                (None, Some(e)) => Some(e.clone()),
                (None, None) => None,
            };
            if let Some(ref p) = pred {
                batch = batch.filter_expr(p)?;
            }
            let total_matched = batch.num_rows();
            let mut groups = Vec::new();
            if !req.group_by.is_empty() || !req.metrics.is_empty() {
                let mut metrics_with_cnt = vec![AggMetric::count().with_alias("__kallima_row_cnt")];
                metrics_with_cnt.extend(req.metrics.iter().cloned());
                let agg_batch = batch.aggregate(&req.group_by, &metrics_with_cnt)?;
                let limited = if req.limit == 0 {
                    agg_batch.slice(0, 0)
                } else {
                    agg_batch.slice(0, req.limit)
                };
                check_current_result_rows(limited.num_rows())?;
                for row in limited.to_rows() {
                    let mut key = BTreeMap::new();
                    for g in &req.group_by {
                        let av = row.get(g).and_then(ScalarValue::to_attr);
                        key.insert(g.clone(), av);
                    }
                    let cnt = row
                        .get("__kallima_row_cnt")
                        .and_then(ScalarValue::as_i64)
                        .unwrap_or(0)
                        .max(0) as usize;
                    let mut metrics_map = BTreeMap::new();
                    for m in &req.metrics {
                        let mn = m.output_name();
                        if let Some(v) = row.get(&mn) {
                            metrics_map.insert(mn, v.clone());
                        }
                    }
                    groups.push(AggregateGroup {
                        key,
                        count: cnt,
                        metrics: metrics_map,
                    });
                }
            }
            return Ok(AggregateResponse {
                namespace: ns.to_string(),
                total_matched,
                groups,
                cache_status: CacheStatus::Hot,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
        self.enforce_pre_hydrate_read_quota(ns)?;

        let (cache_status, storage_bytes, now_ms, schema, catalog, segments, delta) =
            if let Some(ref target) = req.as_of {
                let (snap_manifest, eval_ts) = self.resolve_snapshot_manifest(ns, target).await?;
                let (snap_handle, cs) = self
                    .inner
                    .cache
                    .get_or_open_snapshot(ns, snap_manifest, SegmentNeeds::DOCS_ONLY)
                    .await?;
                let quota_now_ms = self.inner.clock.now_ms();
                let sb = self
                    .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                    .await?;
                let segs = snap_handle
                    .segments
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
                (
                    cs,
                    sb,
                    eval_ts,
                    snap_handle.manifest.schema.clone(),
                    snap_handle.manifest.column_catalog.clone(),
                    segs,
                    empty_delta,
                )
            } else {
                let Some((handle, cs)) = self
                    .hydrate_read(ns, SegmentNeeds::DOCS_ONLY, req.consistency)
                    .await?
                else {
                    return Ok(AggregateResponse {
                        namespace: ns.to_string(),
                        total_matched: 0,
                        groups: Vec::new(),
                        cache_status: CacheStatus::Cold,
                        took_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                };

                let live_now = self.inner.clock.now_ms();
                let sb = self.enforce_post_hydrate_read_quota(ns, &handle, live_now)?;
                let (sc, cat, segs, d) = {
                    let st = self
                        .inner
                        .cache
                        .read_state_with_needs(&handle, &SegmentNeeds::DOCS_ONLY)
                        .await?;
                    (
                        st.manifest.schema.clone(),
                        st.manifest.column_catalog.clone(),
                        st.segments.clone(),
                        st.delta.clone(),
                    )
                };
                (cs, sb, live_now, sc, cat, segs, d)
            };

        let needs_metrics = !req.metrics.is_empty();
        let has_expr = req.expr.is_some();

        if req.group_by.is_empty() && !needs_metrics && !has_expr {
            let total_matched = count_matching_live_docs(
                &segments,
                &delta,
                req.filter.as_ref(),
                now_ms,
                req.validity,
                Some(&catalog),
            )?;
            self.inner.usage.record_read(
                ns,
                total_matched as u64,
                cache_status,
                Some(storage_bytes),
            );
            return Ok(AggregateResponse {
                namespace: ns.to_string(),
                total_matched,
                groups: Vec::new(),
                cache_status,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        // Fast columnar path for single-column Count-only `group_by` when all segments have `docs.kcol`!
        let all_kcol = segments.iter().all(|s| s.reader.docs.kcol().is_some());
        if !needs_metrics && !has_expr && req.group_by.len() == 1 && all_kcol {
            let mut buckets: HashMap<String, (BTreeMap<String, Option<AttrValue>>, usize)> =
                HashMap::new();
            let mut total_matched = 0usize;
            let g_field = &req.group_by[0];
            let g_default = schema
                .as_ref()
                .and_then(|s| s.fields.get(g_field))
                .and_then(|spec| spec.default_value.as_ref());
            for (idx, seg) in segments.iter().enumerate().rev() {
                if let Some(kcol) = seg.reader.docs.kcol() {
                    let newer_segs = &segments[idx + 1..];
                    let visible = compute_visible_kcol_bitset(
                        seg,
                        kcol,
                        newer_segs,
                        &delta,
                        req.filter.as_ref(),
                        now_ms,
                        req.validity,
                        Some(&catalog),
                    )?;
                    total_matched += visible.count_ones();
                    record_current_rows_read(visible.count_ones() as u64)?;
                    if visible.is_empty() {
                        continue;
                    }
                    for (val_opt, cnt) in kcol.aggregate_single_column_with_catalog(
                        g_field,
                        &visible,
                        req.unwind_list,
                        Some(&catalog),
                    )? {
                        let effective_val = val_opt.or_else(|| g_default.cloned());
                        let mut kmap = BTreeMap::new();
                        kmap.insert(g_field.clone(), effective_val);
                        let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                        buckets.entry(kstr).or_insert((kmap, 0)).1 += cnt;
                    }
                }
            }
            for doc in delta.upserts.values() {
                record_current_rows_read(1)?;
                if !doc.is_alive_and_valid(req.validity, now_ms)
                    || !req
                        .filter
                        .as_ref()
                        .is_none_or(|f| f.matches_attrs(&doc.attributes))
                {
                    continue;
                }
                total_matched += 1;
                if req.unwind_list {
                    if let Some(AttrValue::StringList(items)) = doc.attributes.get(g_field) {
                        if items.is_empty() {
                            let mut kmap = BTreeMap::new();
                            kmap.insert(g_field.clone(), None);
                            let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                            buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
                        } else {
                            for item in items {
                                let mut kmap = BTreeMap::new();
                                kmap.insert(g_field.clone(), Some(AttrValue::String(item.clone())));
                                let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                                buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
                            }
                        }
                        continue;
                    }
                }
                let effective_val = doc
                    .attributes
                    .get(g_field)
                    .cloned()
                    .or_else(|| g_default.cloned());
                let mut kmap = BTreeMap::new();
                kmap.insert(g_field.clone(), effective_val);
                let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
            }

            let mut ranked: Vec<(String, AggregateGroup)> = buckets
                .into_iter()
                .map(|(kstr, (key, count))| {
                    (
                        kstr,
                        AggregateGroup {
                            key,
                            count,
                            metrics: BTreeMap::new(),
                        },
                    )
                })
                .collect();
            ranked.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
            if req.limit > 0 && ranked.len() > req.limit {
                ranked.truncate(req.limit);
            }
            let groups: Vec<AggregateGroup> = ranked
                .into_iter()
                .take(if req.limit == 0 { 0 } else { usize::MAX })
                .map(|(_, g)| g)
                .collect();
            check_current_result_rows(groups.len())?;

            self.inner.usage.record_read(
                ns,
                total_matched as u64,
                cache_status,
                Some(storage_bytes),
            );
            return Ok(AggregateResponse {
                namespace: ns.to_string(),
                total_matched,
                groups,
                cache_status,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        // General analytical path: Filter + Kleene 3-valued Expr + Count/Sum/Avg/Min/Max metrics.
        let matches = collect_matching_live_ids(
            self.memory_manager(),
            &segments,
            &delta,
            req.filter.as_ref(),
            None,
            now_ms,
            req.validity,
            Some(&catalog),
        )?;
        let matched_ids = matches.rows;
        let mut needed_cols: HashSet<String> = req.group_by.iter().cloned().collect();
        for m in &req.metrics {
            if let Some(ref f) = m.field {
                needed_cols.insert(f.clone());
            }
        }
        if let Some(ref e) = req.expr {
            let mut expr_cols = std::collections::BTreeSet::new();
            e.referenced_columns(&mut expr_cols);
            needed_cols.extend(expr_cols);
        }
        let proj_refs: HashSet<&str> = needed_cols.iter().map(String::as_str).collect();
        let proj_opt = if proj_refs.is_empty() {
            None
        } else {
            Some(&proj_refs)
        };
        let need_text = proj_refs.contains("_text") || proj_refs.contains("text");

        let mut total_matched = 0usize;
        let mut agg_mem_guard = reserve_current_query_memory(0)?;
        let mut tracked_buckets = 0usize;
        #[allow(clippy::type_complexity)]
        let mut buckets: HashMap<
            String,
            (
                BTreeMap<String, Option<AttrValue>>,
                usize,
                Vec<AggAccumulator>,
            ),
        > = HashMap::new();

        for (i, id) in matched_ids.iter().enumerate() {
            check_current_interrupt(i)?;
            record_current_rows_read(1)?;
            let Some(mut doc) = load_effective_live_doc_projected(
                id,
                &segments,
                &delta,
                need_text,
                false,
                true,
                proj_opt,
                now_ms,
                Some(&catalog),
            )?
            else {
                continue;
            };
            if let Some(ref s) = schema {
                s.apply_read_defaults(&mut doc.attributes, proj_opt);
            }
            if let Some(ref expr) = req.expr {
                if !eval_doc_predicate_kleene(expr, &doc)?.is_true() {
                    continue;
                }
            }
            total_matched += 1;
            if buckets.len() > tracked_buckets {
                let delta_b = (buckets.len() - tracked_buckets) as u64;
                tracked_buckets = buckets.len();
                agg_mem_guard.grow(delta_b.saturating_mul(256))?;
            }

            let observe_into = |entry: &mut (
                BTreeMap<String, Option<AttrValue>>,
                usize,
                Vec<AggAccumulator>,
            )| {
                entry.1 += 1;
                for (m, acc) in req.metrics.iter().zip(entry.2.iter_mut()) {
                    match (&m.op, &m.field) {
                        (AggOp::Count, None) => acc.observe_row_count(),
                        (_, Some(field)) => {
                            let val = lookup_doc_field(&doc, field);
                            acc.observe(&val);
                        }
                        _ => {}
                    }
                }
            };

            if req.group_by.is_empty() {
                if needs_metrics {
                    let entry = buckets.entry(String::new()).or_insert_with(|| {
                        let accs = req
                            .metrics
                            .iter()
                            .map(|m| AggAccumulator::new(m.op))
                            .collect();
                        (BTreeMap::new(), 0, accs)
                    });
                    observe_into(entry);
                }
                continue;
            }

            if req.unwind_list && req.group_by.len() == 1 {
                let g_field = &req.group_by[0];
                if let Some(AttrValue::StringList(items)) = doc.attributes.get(g_field) {
                    if items.is_empty() {
                        let mut kmap = BTreeMap::new();
                        kmap.insert(g_field.clone(), None);
                        let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                        let entry = buckets.entry(kstr).or_insert_with(|| {
                            let accs = req
                                .metrics
                                .iter()
                                .map(|m| AggAccumulator::new(m.op))
                                .collect();
                            (kmap, 0, accs)
                        });
                        observe_into(entry);
                    } else {
                        for item in items {
                            let mut kmap = BTreeMap::new();
                            kmap.insert(g_field.clone(), Some(AttrValue::String(item.clone())));
                            let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                            let entry = buckets.entry(kstr).or_insert_with(|| {
                                let accs = req
                                    .metrics
                                    .iter()
                                    .map(|m| AggAccumulator::new(m.op))
                                    .collect();
                                (kmap, 0, accs)
                            });
                            observe_into(entry);
                        }
                    }
                    continue;
                }
            }

            let mut kmap = BTreeMap::new();
            for gf in &req.group_by {
                kmap.insert(gf.clone(), doc.attributes.get(gf).cloned());
            }
            let kstr = serde_json::to_string(&kmap).unwrap_or_default();
            let entry = buckets.entry(kstr).or_insert_with(|| {
                let accs = req
                    .metrics
                    .iter()
                    .map(|m| AggAccumulator::new(m.op))
                    .collect();
                (kmap, 0, accs)
            });
            observe_into(entry);
        }

        // Global metrics over 0 matched rows still emit 1 summary group with Count=0 / Sum=Null.
        if req.group_by.is_empty() && needs_metrics && buckets.is_empty() {
            let accs = req
                .metrics
                .iter()
                .map(|m| AggAccumulator::new(m.op))
                .collect();
            buckets.insert(String::new(), (BTreeMap::new(), 0, accs));
        }

        let mut ranked: Vec<(String, AggregateGroup)> = buckets
            .into_iter()
            .map(|(kstr, (key, count, accs))| {
                let metrics = if needs_metrics {
                    finalize_metric_accs(&req.metrics, &accs)
                } else {
                    BTreeMap::new()
                };
                (
                    kstr,
                    AggregateGroup {
                        key,
                        count,
                        metrics,
                    },
                )
            })
            .collect();
        ranked.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
        if req.limit > 0 && ranked.len() > req.limit {
            ranked.truncate(req.limit);
        }
        let groups: Vec<AggregateGroup> = ranked
            .into_iter()
            .take(if req.limit == 0 { 0 } else { usize::MAX })
            .map(|(_, g)| g)
            .collect();
        check_current_result_rows(groups.len())?;

        self.inner
            .usage
            .record_read(ns, total_matched as u64, cache_status, Some(storage_bytes));
        Ok(AggregateResponse {
            namespace: ns.to_string(),
            total_matched,
            groups,
            cache_status,
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Stateless keyset-paginated (`after_id`), snapshot-consistent (`ReadSnapshot`), sortable
    /// (`order_by`), and column-projected scan over live matching documents.
    /// Uses `docs.kcol` column pruning and partial `.kseg v2` HTTP `Range` hydration with
    /// `bypass_cache = true` so full scans never pollute hot caches.
    pub async fn scan(&self, ns: &str, req: ScanRequest) -> Result<ScanResponse> {
        let limits = self
            .inner
            .cfg
            .guardrails
            .apply_override(req.guardrails.as_ref());
        let tracker =
            QueryGuardrailTracker::new(limits.clone(), Some(self.inner.circuit_breakers.clone()));
        let ctx = ExecutionContext::builder(self.inner.clock.clone())
            .bypass_cache(true)
            .timeout_ms(limits.max_execution_ms)
            .guardrails(Some(tracker))
            .build();
        self.scan_with_context(ns, req, ctx).await
    }

    /// Executes `scan` bound to a caller-supplied [`ExecutionContext`] (enabling external
    /// cancellation, explicit deadlines, and per-request resource guardrails).
    pub async fn scan_with_context(
        &self,
        ns: &str,
        req: ScanRequest,
        ctx: Arc<ExecutionContext>,
    ) -> Result<ScanResponse> {
        use tracing::Instrument;
        let ctx = if ctx.guardrails.is_some() {
            ctx
        } else {
            let limits = self
                .inner
                .cfg
                .guardrails
                .apply_override(req.guardrails.as_ref());
            let tracker = QueryGuardrailTracker::new(
                limits.clone(),
                Some(self.inner.circuit_breakers.clone()),
            );
            let deadline_ms = ctx.deadline_ms.or_else(|| {
                limits
                    .max_execution_ms
                    .map(|ms| self.inner.clock.now_ms().saturating_add(ms as i64))
            });
            ExecutionContext::builder(self.inner.clock.clone())
                .trace_id(ctx.trace_id.clone())
                .deadline_ms(deadline_ms)
                .cancel_token(ctx.cancel_token.clone())
                .bypass_cache(true)
                .profile(ctx.profile.clone())
                .guardrails(Some(tracker))
                .build()
        };
        let span = tracing::info_span!(
            "kallima.scan",
            trace_id = %ctx.trace_id,
            ns,
            limit = req.limit
        );
        let ctx_clone = ctx.clone();
        let res = with_exec_context(ctx, Box::pin(self.scan_inner(ns, req, ctx_clone)))
            .instrument(span)
            .await;
        if matches!(res, Err(KallimaError::DeadlineExceeded { .. })) {
            self.inner.circuit_breakers.record_trip("max_execution_ms");
        }
        res
    }

    async fn scan_inner(
        &self,
        ns: &str,
        req: ScanRequest,
        ctx: Arc<ExecutionContext>,
    ) -> Result<ScanResponse> {
        validate_namespace_id(ns)?;
        let limits = ctx
            .guardrails
            .as_ref()
            .map(|g| g.limits().clone())
            .unwrap_or_else(|| {
                self.inner
                    .cfg
                    .guardrails
                    .apply_override(req.guardrails.as_ref())
            });
        if let Some(ref f) = req.filter {
            self.inner.circuit_breakers.check_filter_regex(&limits, f)?;
            f.validate()?;
        }
        if let Some(ref e) = req.expr {
            self.inner.circuit_breakers.check_expr_regex(&limits, e)?;
            e.validate()?;
        }
        ctx.check_interrupt_now()?;
        let t0 = Instant::now();
        if req.limit == 0 {
            return Ok(ScanResponse {
                namespace: ns.to_string(),
                documents: Vec::new(),
                next_cursor: None,
                snapshot: req.snapshot.clone(),
                cache_status: CacheStatus::Hot,
                took_ms: 0.0,
            });
        }
        if is_sys_table_name(ns) {
            let mut batch = self.read_sys_table(ns).await?;
            record_current_rows_read(batch.num_rows() as u64)?;
            let pred = match (&req.filter, &req.expr) {
                (Some(f), Some(e)) => Some(Expr::and(Expr::from_filter(f), e.clone())),
                (Some(f), None) => Some(Expr::from_filter(f)),
                (None, Some(e)) => Some(e.clone()),
                (None, None) => None,
            };
            if let Some(ref p) = pred {
                batch = batch.filter_expr(p)?;
            }
            if !req.order_by.is_empty() {
                batch = batch.sort_by(&req.order_by)?;
            }
            if let Some(ref proj) = req.attribute_projection {
                batch = batch.project(proj)?;
            }
            let has_more = batch.num_rows() > req.limit;
            let sliced = batch.slice(0, req.limit);
            check_current_result_rows(sliced.num_rows())?;
            let documents = sliced.to_documents(ns);
            let next_cursor = if has_more {
                documents.last().map(|d| d.id.clone())
            } else {
                None
            };
            return Ok(ScanResponse {
                namespace: ns.to_string(),
                documents,
                next_cursor,
                snapshot: None,
                cache_status: CacheStatus::Hot,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
        self.enforce_pre_hydrate_read_quota(ns)?;

        let needs = if req.include_vectors {
            SegmentNeeds::DOCS_AND_LOSSLESS_VEC
        } else {
            SegmentNeeds::DOCS_ONLY
        };

        let (cache_status, storage_bytes, now_ms, schema, catalog, segments, delta, bound_snapshot) =
            if let Some(ref snap) = req.snapshot {
                let (cs, sb, eval_ts, sc, cat, segs, d) =
                    self.resolve_read_snapshot_state(ns, snap, needs).await?;
                (cs, sb, eval_ts, sc, cat, segs, d, Some(snap.clone()))
            } else if let Some(ref target) = req.as_of {
                let (snap_manifest, eval_ts) = self.resolve_snapshot_manifest(ns, target).await?;
                let snap_meta = ReadSnapshot {
                    generation: snap_manifest.generation.clone(),
                    namespace: ns.to_string(),
                    epoch: snap_manifest.epoch,
                    wal_seq: snap_manifest.compacted_wal_seq,
                    eval_ts_ms: eval_ts,
                };
                let (snap_handle, cs) = self
                    .inner
                    .cache
                    .get_or_open_snapshot(ns, snap_manifest, needs)
                    .await?;
                let quota_now_ms = self.inner.clock.now_ms();
                let sb = self
                    .enforce_snapshot_read_quota(ns, &snap_handle.manifest, quota_now_ms)
                    .await?;
                let segs = snap_handle
                    .segments
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let empty_delta = DeltaOverlay::new(snap_handle.manifest.compacted_wal_seq);
                (
                    cs,
                    sb,
                    eval_ts,
                    snap_handle.manifest.schema.clone(),
                    snap_handle.manifest.column_catalog.clone(),
                    segs,
                    empty_delta,
                    Some(snap_meta),
                )
            } else {
                let Some((handle, cs)) = self
                    .hydrate_read(ns, needs.clone(), req.consistency)
                    .await?
                else {
                    return Ok(ScanResponse {
                        namespace: ns.to_string(),
                        documents: Vec::new(),
                        next_cursor: None,
                        snapshot: None,
                        cache_status: CacheStatus::Cold,
                        took_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                };

                let live_now = self.inner.clock.now_ms();
                let sb = self.enforce_post_hydrate_read_quota(ns, &handle, live_now)?;
                let (sc, cat, segs, d, snap_meta) = {
                    let st = self
                        .inner
                        .cache
                        .read_state_with_needs(&handle, &needs)
                        .await?;
                    let snap = ReadSnapshot {
                        generation: handle.generation.clone(),
                        namespace: ns.to_string(),
                        epoch: st.manifest.epoch,
                        wal_seq: st.delta.latest_wal_seq,
                        eval_ts_ms: live_now,
                    };
                    (
                        st.manifest.schema.clone(),
                        st.manifest.column_catalog.clone(),
                        st.segments.clone(),
                        st.delta.clone(),
                        snap,
                    )
                };
                (cs, sb, live_now, sc, cat, segs, d, Some(snap_meta))
            };

        let needs_custom_sort = !req.order_by.is_empty();
        let has_expr = req.expr.is_some();
        let id_cursor_opt = if needs_custom_sort {
            None
        } else {
            req.after_id.as_deref()
        };

        let hot_for_overlay = if req.as_of.is_none() && req.snapshot.is_none() {
            self.inner.cache.peek_hot(ns)
        } else {
            None
        };
        let matches = collect_matching_live_ids(
            self.memory_manager(),
            &segments,
            &delta,
            req.filter.as_ref(),
            id_cursor_opt,
            now_ms,
            req.validity,
            Some(&catalog),
        )?;
        let mut matched_ids = matches.rows;
        matched_ids.sort_unstable();

        // Build effective attribute projection covering requested projection + `expr` + `order_by` fields.
        let mut extra_cols: HashSet<String> = HashSet::new();
        if let Some(ref e) = req.expr {
            let mut ec = std::collections::BTreeSet::new();
            e.referenced_columns(&mut ec);
            extra_cols.extend(ec);
        }
        for k in &req.order_by {
            extra_cols.insert(k.field.clone());
        }

        let user_proj_set: Option<HashSet<&str>> = req
            .attribute_projection
            .as_ref()
            .map(|cols| cols.iter().map(String::as_str).collect());

        let mut scan_mem_guard = reserve_current_query_memory(0)?;
        let (documents, has_more) = if !needs_custom_sort && !has_expr {
            let has_more = matched_ids.len() > req.limit;
            if has_more {
                matched_ids.truncate(req.limit);
            }
            check_current_result_rows(matched_ids.len())?;
            let mut docs = Vec::with_capacity(matched_ids.len());
            for (idx, id) in matched_ids.into_iter().enumerate() {
                check_current_interrupt(idx)?;
                record_current_rows_read(1)?;
                if let Some(mut doc) = load_effective_live_doc_projected(
                    &id,
                    &segments,
                    &delta,
                    req.include_text,
                    req.include_vectors,
                    req.include_attributes,
                    user_proj_set.as_ref(),
                    now_ms,
                    Some(&catalog),
                )? {
                    overlay_access_on_doc(&mut doc, &delta, hot_for_overlay.as_deref());
                    if req.include_attributes {
                        if let Some(ref s) = schema {
                            s.apply_read_defaults(&mut doc.attributes, user_proj_set.as_ref());
                        }
                    }
                    scan_mem_guard.grow(estimate_doc_mem_bytes(&doc))?;
                    docs.push(doc);
                }
            }
            (docs, has_more)
        } else {
            let load_attrs = req.include_attributes || !extra_cols.is_empty();
            let load_text =
                req.include_text || extra_cols.contains("_text") || extra_cols.contains("text");
            let combined_proj_owned: Option<Vec<String>> =
                req.attribute_projection.as_ref().map(|p| {
                    let mut set: HashSet<String> = p.iter().cloned().collect();
                    set.extend(extra_cols.iter().cloned());
                    set.into_iter().collect()
                });
            let combined_proj_refs: Option<HashSet<&str>> = combined_proj_owned
                .as_ref()
                .map(|cols| cols.iter().map(String::as_str).collect());

            let mut all_docs = Vec::with_capacity(matched_ids.len().min(4096));
            for (idx, id) in matched_ids.into_iter().enumerate() {
                check_current_interrupt(idx)?;
                record_current_rows_read(1)?;
                if let Some(mut doc) = load_effective_live_doc_projected(
                    &id,
                    &segments,
                    &delta,
                    load_text,
                    req.include_vectors,
                    load_attrs,
                    combined_proj_refs.as_ref(),
                    now_ms,
                    Some(&catalog),
                )? {
                    overlay_access_on_doc(&mut doc, &delta, hot_for_overlay.as_deref());
                    if load_attrs {
                        if let Some(ref s) = schema {
                            s.apply_read_defaults(&mut doc.attributes, combined_proj_refs.as_ref());
                        }
                    }
                    if let Some(ref expr) = req.expr {
                        if !eval_doc_predicate_kleene(expr, &doc)?.is_true() {
                            continue;
                        }
                    }
                    scan_mem_guard.grow(estimate_doc_mem_bytes(&doc))?;
                    all_docs.push(doc);
                }
            }

            if needs_custom_sort {
                sort_documents(&mut all_docs, &req.order_by);
                if let Some(ref cursor_id) = req.after_id {
                    if let Some(pos) = all_docs.iter().position(|d| &d.id == cursor_id) {
                        all_docs.drain(..=pos);
                    }
                }
            }

            let has_more = all_docs.len() > req.limit;
            if has_more {
                all_docs.truncate(req.limit);
            }
            check_current_result_rows(all_docs.len())?;

            // Trim back to exact requested projection / text inclusion after sorting & filtering!
            for doc in &mut all_docs {
                if !req.include_text {
                    doc.text = None;
                }
                if !req.include_attributes {
                    doc.attributes.clear();
                } else if let Some(ref user_proj) = user_proj_set {
                    doc.attributes.retain(|k, _| user_proj.contains(k.as_str()));
                }
            }
            (all_docs, has_more)
        };

        let next_cursor = if has_more {
            documents.last().map(|d| d.id.clone())
        } else {
            None
        };
        self.inner.usage.record_read(
            ns,
            documents.len() as u64,
            cache_status,
            Some(storage_bytes),
        );

        Ok(ScanResponse {
            namespace: ns.to_string(),
            documents,
            next_cursor,
            snapshot: bound_snapshot,
            cache_status,
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Compiles a hybrid [`QueryRequest`] into a frontend-agnostic [`LogicalPlan`].
    pub fn compile_query_plan(ns: &str, req: &QueryRequest) -> Result<LogicalPlan> {
        let table = TableId::parse(ns)?;
        validate_query_scores(
            req.vector.as_deref(),
            &req.multi_vectors,
            req.graph.as_ref(),
            req.rrf,
        )?;
        Ok(LogicalPlan::from_query_request(table, req))
    }

    /// Compiles a [`ScanRequest`] into a frontend-agnostic [`LogicalPlan`].
    pub fn compile_scan_plan(ns: &str, req: &ScanRequest) -> Result<LogicalPlan> {
        let table = TableId::parse(ns)?;
        Ok(LogicalPlan::from_scan_request(table, req))
    }

    /// Compiles an [`AggregateRequest`] into a frontend-agnostic [`LogicalPlan`].
    pub fn compile_aggregate_plan(ns: &str, req: &AggregateRequest) -> Result<LogicalPlan> {
        let table = TableId::parse(ns)?;
        Ok(LogicalPlan::from_aggregate_request(table, req))
    }

    /// Collects merged column statistics (`HLL NDV` + `Top-16 MCV` + `null_fraction` + `min/max`)
    /// and an optional local `KcolReader` Bitmap/ZoneMap oracle with **0 remote segment data IO**.
    ///
    /// - **Hot** namespaces use in-memory readers and the delta. Legacy segments without
    ///   loaded vector readers can use local metadata or fixed-size index headers.
    /// - **Warm** namespaces read manifest metadata + local disk `docs.kcol` footers (**0 remote data GETs**).
    /// - **Cold** namespaces read only manifest metadata (`manifests/{epoch:012}.json`, **0 `.kseg` downloads**).
    async fn collect_table_stats_and_oracle(
        &self,
        ns: &str,
    ) -> Result<(TableStats, Option<NamespaceSchema>, KcolSegmentOracle)> {
        let now_ms = self.inner.clock.now_ms();
        if let Some(hot) = self.inner.cache.peek_hot(ns) {
            let st = hot.state.read().unwrap_or_else(|e| e.into_inner());
            let mut stats = TableStats {
                namespace: ns.to_string(),
                segment_count: st.segments.len(),
                vector_dim: st.manifest.vector_dim.unwrap_or(0),
                vector_engine: st
                    .manifest
                    .segments
                    .last()
                    .map(|s| s.vector_engine.clone())
                    .unwrap_or_else(|| self.inner.cfg.default_vector_engine.clone()),
                fulltext_engine: st
                    .manifest
                    .segments
                    .last()
                    .map(|s| s.fulltext_engine.clone())
                    .unwrap_or_else(|| self.inner.cfg.default_fulltext_engine.clone()),
                is_cold: false,
                vector_nlist_known: true,
                ..TableStats::default()
            };

            for (idx, reference) in st.manifest.segments.iter().enumerate() {
                let reader = st
                    .segments
                    .get(idx)
                    .filter(|s| s.reader.seg_id == reference.seg_id)
                    .map(|s| s.reader.as_ref());
                vector_stats::merge(
                    &mut stats,
                    reference,
                    reader,
                    reader.map(|r| r.seg_dir.as_path()),
                );
            }
            let mut has_kcol_stats = false;
            let mut all_clean_kcol = st.delta.is_empty() && !st.segments.is_empty();
            let mut hot_arcs = Vec::with_capacity(st.segments.len());
            for seg in &st.segments {
                if seg.reader.docs.has_lossless_vectors() {
                    stats.has_lossless_vectors = true;
                }
                if let Some(kcol) = seg.reader.docs.kcol() {
                    let seg_cols =
                        kcol.column_stats_with_catalog(Some(&st.manifest.column_catalog));
                    if !seg_cols.is_empty() {
                        has_kcol_stats = true;
                        stats.merge_column_stats(&seg_cols);
                    }
                    if all_clean_kcol && seg.del_bitmap.is_empty() {
                        hot_arcs.push(Arc::clone(&seg.reader));
                    } else {
                        all_clean_kcol = false;
                    }
                } else {
                    all_clean_kcol = false;
                }
            }

            if stats.vector_dim == 0 {
                if let Some(dim) = st
                    .delta
                    .upserts
                    .values()
                    .find_map(|d| d.vector.as_ref().map(Vec::len))
                {
                    stats.vector_dim = dim;
                }
            }

            let mut live_total = st.manifest.total_live_docs() as i64;
            for (id, doc) in &st.delta.upserts {
                let in_seg = st
                    .segments
                    .iter()
                    .any(|s| s.has_live_id_unexpired_unchecked(id));
                if doc.is_alive(now_ms) {
                    if !in_seg {
                        live_total += 1;
                    }
                } else if in_seg {
                    live_total -= 1;
                }
            }
            for id in &st.delta.deleted_ids {
                if st
                    .segments
                    .iter()
                    .any(|s| s.has_live_id_unexpired_unchecked(id))
                {
                    live_total -= 1;
                }
            }
            stats.total_rows = live_total.max(0) as u64;

            if !st.delta.upserts.is_empty() {
                stats.merge_live_docs(st.delta.upserts.values().filter(|d| d.is_alive(now_ms)));
            }

            stats.stats_source = match (has_kcol_stats, !st.delta.is_empty()) {
                (true, true) => "hot_kcol_footer+delta".into(),
                (true, false) => "hot_kcol_footer".into(),
                (false, true) => "hot_delta".into(),
                (false, false) => "hot_manifest".into(),
            };
            let schema = st.manifest.schema.clone();
            let oracle = if all_clean_kcol {
                KcolSegmentOracle::Hot(hot_arcs, st.manifest.column_catalog.clone())
            } else {
                KcolSegmentOracle::None
            };
            return Ok((stats, schema, oracle));
        }

        // Warm / Cold path: fetch ONLY manifest metadata (0 `.kseg` or `.wal` downloads!).
        let manifest_opt = load_latest_manifest(&self.inner.storage, ns).await?;
        let Some(manifest) = manifest_opt else {
            if has_tombstone(&self.inner.storage, ns).await? {
                return Err(KallimaError::NamespaceDeleted(ns.to_string()));
            }
            let stats = TableStats {
                namespace: ns.to_string(),
                vector_engine: self.inner.cfg.default_vector_engine.clone(),
                fulltext_engine: self.inner.cfg.default_fulltext_engine.clone(),
                is_cold: true,
                stats_source: "empty_namespace".into(),
                vector_nlist_known: true,
                ..TableStats::default()
            };
            return Ok((stats, None, KcolSegmentOracle::None));
        };

        let mut stats = TableStats {
            namespace: ns.to_string(),
            total_rows: manifest.total_live_docs() as u64,
            segment_count: manifest.segments.len(),
            vector_dim: manifest.vector_dim.unwrap_or(0),
            vector_engine: manifest
                .segments
                .last()
                .map(|s| s.vector_engine.clone())
                .unwrap_or_else(|| self.inner.cfg.default_vector_engine.clone()),
            fulltext_engine: manifest
                .segments
                .last()
                .map(|s| s.fulltext_engine.clone())
                .unwrap_or_else(|| self.inner.cfg.default_fulltext_engine.clone()),
            vector_nlist_known: true,
            ..TableStats::default()
        };

        let mut warm_kcols = Vec::new();
        let mut all_clean = !manifest.segments.is_empty();
        for seg_ref in &manifest.segments {
            let seg_dir = self.inner.cache.seg_cache_dir(
                &generation_ns(ns, manifest.generation.as_deref()),
                &seg_ref.seg_id,
            );
            vector_stats::merge(&mut stats, seg_ref, None, Some(&seg_dir));
            if seg_dir.join(DOCS_VEC_FILE).exists() {
                stats.has_lossless_vectors = true;
            }
            let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
            if kcol_path.exists() {
                if let Ok(kcol) = KcolReader::open(&kcol_path) {
                    let seg_cols = kcol.column_stats_with_catalog(Some(&manifest.column_catalog));
                    if !seg_cols.is_empty() {
                        stats.merge_column_stats(&seg_cols);
                    }
                    if seg_ref.del_gen == 0 {
                        warm_kcols.push(kcol);
                    } else {
                        all_clean = false;
                    }
                    continue;
                }
            }
            all_clean = false;
        }

        stats.is_cold = warm_kcols.is_empty() && !manifest.segments.is_empty();
        stats.stats_source =
            if !warm_kcols.is_empty() && warm_kcols.len() == manifest.segments.len() {
                "warm_disk_kcol_footer".into()
            } else if !warm_kcols.is_empty() {
                "partial_warm_kcol_footer+manifest".into()
            } else {
                "cold_manifest_only".into()
            };

        let oracle = if all_clean && warm_kcols.len() == manifest.segments.len() {
            KcolSegmentOracle::Warm(warm_kcols, manifest.column_catalog)
        } else {
            KcolSegmentOracle::None
        };
        Ok((stats, manifest.schema, oracle))
    }

    /// Returns merged namespace-wide column statistics (`HLL NDV` + `Top-16 MCV` + `null_fraction`
    /// + `min/max`) with **0 remote segment data IO**.
    pub async fn table_stats(&self, ns: &str) -> Result<TableStats> {
        if is_sys_table_name(ns) {
            let batch = self.read_sys_table(ns).await?;
            return Ok(TableStats {
                namespace: ns.to_string(),
                total_rows: batch.num_rows() as u64,
                stats_source: "sys_virtual_table".into(),
                vector_nlist_known: true,
                ..TableStats::default()
            });
        }
        validate_namespace_id(ns)?;
        let (stats, _, _) = self.collect_table_stats_and_oracle(ns).await?;
        Ok(stats)
    }

    /// Runs the 3-Stage Query Pipeline (**Binder -> LogicalOptimizer -> Cost-Guided PhysicalPlanner**)
    /// for a hybrid [`QueryRequest`].
    ///
    /// - `analyze = false`: returns logical + physical plan trees, estimated cardinality/selectivity,
    ///   and cost-chosen [`crate::plan::VectorAccessStrategy`] with **0 remote segment data IO**.
    /// - `analyze = true`: executes the query with [`QueryProfile`] attached and annotates operators
    ///   with side-by-side `est_rows` vs `act_rows`, per-stage µs timings, partition pruning, and Range IO.
    pub async fn explain(
        &self,
        ns: &str,
        req: QueryRequest,
        analyze: bool,
    ) -> Result<ExplainReport> {
        validate_namespace_id(ns)?;
        let table = TableId::parse(ns)?;
        validate_query_scores(
            req.vector.as_deref(),
            &req.multi_vectors,
            req.graph.as_ref(),
            req.rrf,
        )?;
        let raw_plan = LogicalPlan::from_query_request(table, &req);
        let (stats, schema, oracle) = self.collect_table_stats_and_oracle(ns).await?;
        let ctx = CatalogContext::from_namespace(ns, schema, Some(&stats));
        let bound = Binder::bind(raw_plan, &ctx)?;
        let optimized = LogicalOptimizer::optimize(bound.plan);

        let (mut physical_plan, chosen_vector_strategy, planner_rules) =
            PhysicalPlanner::plan(&optimized.plan, &stats, &oracle);

        let mut rules = Vec::new();
        if bound.inserted_casts > 0 {
            rules.push("binder_cast_insertion".into());
        }
        rules.extend(optimized.applied_rules);
        rules.extend(planner_rules);

        let logical_plan = optimized.plan.format_tree();
        let estimated_rows = physical_plan.est_rows;
        let estimated_selectivity = physical_plan.est_selectivity;

        if !analyze {
            let physical_plan_text = physical_plan.render_tree(false);
            return Ok(ExplainReport {
                namespace: ns.to_string(),
                analyze: false,
                table_rows: stats.total_rows,
                segment_count: stats.segment_count,
                stats_source: stats.stats_source,
                estimated_rows,
                estimated_selectivity,
                chosen_vector_strategy,
                optimizer_rules_applied: rules,
                logical_plan,
                physical_plan,
                physical_plan_text,
                actual_rows: None,
                profile: None,
            });
        }

        // Dead-branch short-circuit (`Empty` plan): 0 IO, 0 rows!
        if matches!(optimized.plan, LogicalPlan::Empty { .. }) {
            physical_plan.actual_rows = Some(0);
            physical_plan.actual_time_us = Some(0);
            let physical_plan_text = physical_plan.render_tree(true);
            return Ok(ExplainReport {
                namespace: ns.to_string(),
                analyze: true,
                table_rows: stats.total_rows,
                segment_count: stats.segment_count,
                stats_source: stats.stats_source,
                estimated_rows,
                estimated_selectivity,
                chosen_vector_strategy,
                optimizer_rules_applied: rules,
                logical_plan,
                physical_plan,
                physical_plan_text,
                actual_rows: Some(0),
                profile: None,
            });
        }

        let mut exec_req = req;
        exec_req.profile = true;
        let resp = self.query(ns, exec_req).await?;
        let actual_rows = resp.results.len() as u64;
        if let Some(ref prof) = resp.profile {
            physical_plan.annotate_from_profile(prof, actual_rows);
        } else {
            physical_plan.actual_rows = Some(actual_rows);
        }
        let mut physical_plan_text = physical_plan.render_tree(true);
        if let Some(ref prof) = resp.profile {
            physical_plan_text.push_str(&format_explain_analyze_summary(prof));
        }

        Ok(ExplainReport {
            namespace: ns.to_string(),
            analyze: true,
            table_rows: stats.total_rows,
            segment_count: stats.segment_count,
            stats_source: stats.stats_source,
            estimated_rows,
            estimated_selectivity,
            chosen_vector_strategy,
            optimizer_rules_applied: rules,
            logical_plan,
            physical_plan,
            physical_plan_text,
            actual_rows: Some(actual_rows),
            profile: resp.profile,
        })
    }

    /// Runs the 3-Stage Query Pipeline (**Binder -> LogicalOptimizer -> Cost-Guided PhysicalPlanner**)
    /// for a [`ScanRequest`] against either a regular namespace or a fixed-schema `__sys_*` virtual table.
    pub async fn explain_scan(
        &self,
        ns: &str,
        req: ScanRequest,
        analyze: bool,
    ) -> Result<ExplainReport> {
        let is_sys = is_sys_table_name(ns);
        let (table, stats, ctx, oracle) = if is_sys {
            let kind = SysTableKind::parse(ns)?;
            let table = TableId::from_namespace(ns);
            let ctx = CatalogContext::from_fixed_schema(ns, &kind.schema());
            let stats = TableStats {
                namespace: ns.to_string(),
                stats_source: "sys_virtual_table".into(),
                vector_nlist_known: true,
                ..TableStats::default()
            };
            (table, stats, ctx, KcolSegmentOracle::None)
        } else {
            validate_namespace_id(ns)?;
            let table = TableId::parse(ns)?;
            let (stats, schema, oracle) = self.collect_table_stats_and_oracle(ns).await?;
            let ctx = CatalogContext::from_namespace(ns, schema, Some(&stats));
            (table, stats, ctx, oracle)
        };

        let raw_plan = LogicalPlan::from_scan_request(table, &req);
        let bound = Binder::bind(raw_plan, &ctx)?;
        let optimized = LogicalOptimizer::optimize(bound.plan);

        let (mut physical_plan, chosen_vector_strategy, planner_rules) = if is_sys {
            PhysicalPlanner::plan(&optimized.plan, &stats, &NoopStatsOracle)
        } else {
            PhysicalPlanner::plan(&optimized.plan, &stats, &oracle)
        };

        let mut rules = Vec::new();
        if bound.inserted_casts > 0 {
            rules.push("binder_cast_insertion".into());
        }
        rules.extend(optimized.applied_rules);
        rules.extend(planner_rules);

        let logical_plan = optimized.plan.format_tree();
        let estimated_rows = physical_plan.est_rows;
        let estimated_selectivity = physical_plan.est_selectivity;

        if !analyze {
            let physical_plan_text = physical_plan.render_tree(false);
            return Ok(ExplainReport {
                namespace: ns.to_string(),
                analyze: false,
                table_rows: stats.total_rows,
                segment_count: stats.segment_count,
                stats_source: stats.stats_source,
                estimated_rows,
                estimated_selectivity,
                chosen_vector_strategy,
                optimizer_rules_applied: rules,
                logical_plan,
                physical_plan,
                physical_plan_text,
                actual_rows: None,
                profile: None,
            });
        }

        if matches!(optimized.plan, LogicalPlan::Empty { .. }) {
            physical_plan.actual_rows = Some(0);
            physical_plan.actual_time_us = Some(0);
            let physical_plan_text = physical_plan.render_tree(true);
            return Ok(ExplainReport {
                namespace: ns.to_string(),
                analyze: true,
                table_rows: stats.total_rows,
                segment_count: stats.segment_count,
                stats_source: stats.stats_source,
                estimated_rows,
                estimated_selectivity,
                chosen_vector_strategy,
                optimizer_rules_applied: rules,
                logical_plan,
                physical_plan,
                physical_plan_text,
                actual_rows: Some(0),
                profile: None,
            });
        }

        let t0 = Instant::now();
        let actual_rows = if is_sys {
            let batch = self.execute_plan(optimized.plan.clone()).await?;
            batch.num_rows() as u64
        } else {
            let resp = self.scan(ns, req).await?;
            resp.documents.len() as u64
        };
        let elapsed_us = t0.elapsed().as_micros() as u64;
        physical_plan.actual_rows = Some(actual_rows);
        physical_plan.actual_time_us = Some(elapsed_us);
        let physical_plan_text = physical_plan.render_tree(true);

        Ok(ExplainReport {
            namespace: ns.to_string(),
            analyze: true,
            table_rows: stats.total_rows,
            segment_count: stats.segment_count,
            stats_source: stats.stats_source,
            estimated_rows,
            estimated_selectivity,
            chosen_vector_strategy,
            optimizer_rules_applied: rules,
            logical_plan,
            physical_plan,
            physical_plan_text,
            actual_rows: Some(actual_rows),
            profile: None,
        })
    }

    /// Lists all supported read-only system introspection virtual tables (`__sys_*`).
    pub fn sys_table_names() -> &'static [&'static str] {
        &SYS_TABLE_NAMES
    }

    /// Reads one read-only system introspection virtual table (`__sys_namespaces`,
    /// `__sys_segments`, `__sys_memory_pools`, `__sys_slow_queries`, `__sys_usage`,
    /// `__sys_heatmap`) into a typed [`ColumnBatch`].
    pub async fn read_sys_table(&self, table: &str) -> Result<ColumnBatch> {
        let kind = SysTableKind::parse(table)?;
        match kind {
            SysTableKind::Namespaces => {
                let (mut rows, _) = self.inner.cache.introspect_namespaces_and_segments();
                let seen: HashSet<String> = rows.iter().map(|r| r.namespace.clone()).collect();
                if let Ok(all_remote) = self.inner.storage.list_namespaces(None).await {
                    for ns in all_remote {
                        if !seen.contains(&ns) {
                            rows.push(NamespaceCacheSnapshot {
                                namespace: ns,
                                state: "cold",
                                pinned: false,
                                epoch: 0,
                                live_docs: 0,
                                segment_count: 0,
                                segment_bytes: 0,
                                delta_bytes: 0,
                                uncompacted_wals: 0,
                                disk_cache_bytes: 0,
                                last_access_ms: 0,
                            });
                        }
                    }
                    rows.sort_by(|a, b| a.namespace.cmp(&b.namespace));
                }
                build_sys_namespaces_batch(&rows)
            }
            SysTableKind::Segments => {
                let (_, segs) = self.inner.cache.introspect_namespaces_and_segments();
                build_sys_segments_batch(&segs)
            }
            SysTableKind::MemoryPools => {
                let stats = self.memory_stats();
                build_sys_memory_pools_batch(&stats)
            }
            SysTableKind::SlowQueries => {
                let slow = self.slow_queries();
                build_sys_slow_queries_batch(&slow)
            }
            SysTableKind::Usage => {
                let now_ms = self.inner.clock.now_ms();
                let rows = self
                    .inner
                    .usage
                    .all_active_detailed(self.inner.cfg.default_quota.as_ref(), now_ms);
                build_sys_usage_batch(&rows)
            }
            SysTableKind::Heatmap => {
                let hms: Vec<HeatmapSnapshot> = self
                    .inner
                    .observability
                    .available_metrics()
                    .into_iter()
                    .filter_map(|m| self.inner.observability.heatmap(m))
                    .collect();
                build_sys_heatmap_batch(&hms)
            }
        }
    }

    /// Queries a read-only `__sys_*` virtual table with optional filter [`Expr`], `ORDER BY`,
    /// column projection, and `LIMIT` — returning a typed [`ColumnBatch`] ready for Arrow C Stream export.
    pub async fn query_sys_table(
        &self,
        table: &str,
        filter: Option<Expr>,
        order_by: Vec<SortKey>,
        projection: Option<Vec<String>>,
        limit: Option<usize>,
    ) -> Result<ColumnBatch> {
        let mut plan = LogicalPlan::Scan {
            table: TableId::from_namespace(table),
            snapshot: None,
            projection: None,
            filter,
            limit: None,
        };
        if !order_by.is_empty() {
            plan = LogicalPlan::Sort {
                input: Box::new(plan),
                keys: order_by,
            };
        }
        if let Some(cols) = projection {
            plan = LogicalPlan::Project {
                input: Box::new(plan),
                columns: cols,
            };
        }
        if let Some(lim) = limit {
            plan = LogicalPlan::Limit {
                input: Box::new(plan),
                offset: 0,
                limit: lim,
            };
        }
        self.execute_plan(plan).await
    }

    /// Executes a frontend-agnostic [`LogicalPlan`] (`Scan`, `Filter`, `Sort`, `Aggregate`,
    /// `Project`, `Limit`) directly into a vectorized [`ColumnBatch`] — supporting both regular
    /// namespaces and read-only `__sys_*` system introspection virtual tables.
    pub fn execute_plan<'a>(
        &'a self,
        plan: LogicalPlan,
    ) -> futures::future::BoxFuture<'a, Result<ColumnBatch>> {
        Box::pin(async move {
            match plan {
                LogicalPlan::Scan {
                    table,
                    snapshot,
                    projection,
                    filter,
                    limit,
                } => {
                    if is_sys_table_name(&table.namespace) {
                        let mut batch = self.read_sys_table(&table.namespace).await?;
                        if let Some(ref pred) = filter {
                            self.inner
                                .circuit_breakers
                                .check_expr_regex(&self.inner.cfg.guardrails, pred)?;
                            pred.validate()?;
                            batch = batch.filter_expr(pred)?;
                        }
                        if let Some(ref cols) = projection {
                            batch = batch.project(cols)?;
                        }
                        if let Some(lim) = limit {
                            batch = batch.slice(0, lim);
                        }
                        check_current_result_rows(batch.num_rows())?;
                        return Ok(batch);
                    }
                    let ns = table.storage_namespace();
                    let resp = self
                        .scan(
                            &ns,
                            ScanRequest {
                                filter: None,
                                expr: filter,
                                after_id: None,
                                limit: limit.unwrap_or(usize::MAX),
                                include_text: true,
                                include_vectors: false,
                                include_attributes: true,
                                attribute_projection: None,
                                order_by: Vec::new(),
                                consistency: ConsistencyLevel::Strong,
                                as_of: None,
                                validity: ValidityScope::Current,
                                snapshot,
                                guardrails: None,
                            },
                        )
                        .await?;
                    ColumnBatch::from_documents(&resp.documents, projection.as_deref())
                }
                LogicalPlan::Filter { input, predicate } => {
                    self.inner
                        .circuit_breakers
                        .check_expr_regex(&self.inner.cfg.guardrails, &predicate)?;
                    predicate.validate()?;
                    let batch = self.execute_plan(*input).await?;
                    batch.filter_expr(&predicate)
                }
                LogicalPlan::Sort { input, keys } => {
                    let batch = self.execute_plan(*input).await?;
                    batch.sort_by(&keys)
                }
                LogicalPlan::Project { input, columns } => {
                    let batch = self.execute_plan(*input).await?;
                    batch.project(&columns)
                }
                LogicalPlan::Limit {
                    input,
                    offset,
                    limit,
                } => {
                    let batch = self.execute_plan(*input).await?;
                    Ok(batch.slice(offset, limit))
                }
                LogicalPlan::Aggregate {
                    input,
                    group_by,
                    metrics,
                    unwind_list,
                } => match *input {
                    LogicalPlan::Scan {
                        ref table,
                        ref filter,
                        snapshot: None,
                        limit: None,
                        projection: None,
                    } if !is_sys_table_name(&table.namespace) => {
                        let ns = table.storage_namespace();
                        let agg = self
                            .aggregate(
                                &ns,
                                AggregateRequest {
                                    filter: None,
                                    expr: filter.clone(),
                                    group_by: group_by.clone(),
                                    metrics: metrics.clone(),
                                    unwind_list,
                                    limit: 100_000,
                                    consistency: ConsistencyLevel::Strong,
                                    as_of: None,
                                    validity: ValidityScope::Current,
                                    guardrails: None,
                                },
                            )
                            .await?;
                        let mut schema: Vec<(String, crate::dtype::DType)> = Vec::new();
                        let mut col_data: Vec<Vec<ScalarValue>> = Vec::new();
                        for g in &group_by {
                            schema.push((g.clone(), crate::dtype::DType::Null));
                            col_data.push(Vec::with_capacity(agg.groups.len()));
                        }
                        let metric_names: Vec<String> =
                            metrics.iter().map(AggMetric::output_name).collect();
                        for mn in &metric_names {
                            schema.push((mn.clone(), crate::dtype::DType::Null));
                            col_data.push(Vec::with_capacity(agg.groups.len()));
                        }
                        for grp in &agg.groups {
                            for (i, g) in group_by.iter().enumerate() {
                                let v = grp
                                    .key
                                    .get(g)
                                    .and_then(|o| o.as_ref())
                                    .map(ScalarValue::from_attr)
                                    .unwrap_or(ScalarValue::Null);
                                col_data[i].push(v);
                            }
                            for (j, mn) in metric_names.iter().enumerate() {
                                let v = grp.metrics.get(mn).cloned().unwrap_or(ScalarValue::Null);
                                col_data[group_by.len() + j].push(v);
                            }
                        }
                        let mut final_schema = Vec::with_capacity(schema.len());
                        let mut final_cols = Vec::with_capacity(col_data.len());
                        for ((name, _), vals) in schema.into_iter().zip(col_data) {
                            let dt = vals
                                .iter()
                                .find(|v| !v.is_null())
                                .map(ScalarValue::dtype)
                                .unwrap_or(crate::dtype::DType::Null);
                            final_cols.push(crate::plan::ColumnVector::from_scalars(&dt, &vals));
                            final_schema.push((name, dt));
                        }
                        ColumnBatch::new(final_schema, final_cols)
                    }
                    other_input => {
                        // Pushdown cannot discard the scan's snapshot, limit, or projection.
                        let child = self.execute_plan(other_input).await?;
                        child.aggregate_with_unwind(&group_by, &metrics, unwind_list)
                    }
                },
                LogicalPlan::Empty { .. } => Ok(ColumnBatch::empty()),
                other => Err(KallimaError::InvalidArgument(format!(
                    "plan operator not supported by direct batch executor: {}",
                    other.format_tree().trim()
                ))),
            }
        })
    }

    /// Turbopuffer-style zero-rebuild Namespace Clone (`branch_namespace`):
    /// Clones `source_ns`'s immutable `.kseg` stack, active `.del` bitmaps, and uncompacted `.wal` objects
    /// into a brand-new isolated `target_ns` prefix with **0 index rebuild CPU** and **0 embedding API calls**.
    pub async fn branch_namespace(&self, source_ns: &str, target_ns: &str) -> Result<BranchReport> {
        validate_namespace_id(source_ns)?;
        validate_namespace_id(target_ns)?;
        reject_sys_table_mutation(source_ns, "branch")?;
        reject_sys_table_mutation(target_ns, "branch")?;
        if source_ns == target_ns {
            return Err(KallimaError::InvalidArgument(
                "source_ns and target_ns must be distinct".into(),
            ));
        }

        let target_listing = self.inner.storage.inspect_namespace(target_ns).await?;
        if target_listing.has_tombstone
            || target_listing.latest_manifest_epoch.is_some()
            || !target_listing.wal_seqs.is_empty()
        {
            return Err(KallimaError::AlreadyExists(format!(
                "target namespace '{target_ns}' already exists"
            )));
        }

        let src_listing = self.inner.storage.inspect_namespace(source_ns).await?;
        if src_listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(source_ns.to_string()));
        }
        if src_listing.latest_manifest_epoch.is_none() && src_listing.wal_seqs.is_empty() {
            return Err(KallimaError::NamespaceNotFound(source_ns.to_string()));
        }

        let now_ms = self.inner.clock.now_ms();
        let store = &self.inner.storage;
        let src_manifest = match src_listing.latest_manifest_epoch {
            Some(ep) => {
                load_manifest_epoch_in(store, source_ns, ep, src_listing.generation.as_deref())
                    .await?
                    .ok_or_else(|| {
                        KallimaError::SnapshotExpired(format!(
                            "branch source '{source_ns}' lost manifest epoch {ep}"
                        ))
                    })?
            }
            None => Manifest::new_empty(source_ns, now_ms),
        };
        let src_prefix = generation_ns(source_ns, src_listing.generation.as_deref());
        let dst_prefix = generation_ns(target_ns, target_listing.generation.as_deref());
        let mut plan = Vec::new();
        for seg in &src_manifest.segments {
            plan.push((
                store.segment_key(&src_prefix, &seg.seg_id),
                store.segment_key(&dst_prefix, &seg.seg_id),
                None,
            ));
            if seg.del_gen > 0 {
                plan.push((
                    store.del_bitmap_key(&src_prefix, &seg.seg_id, seg.del_gen),
                    store.del_bitmap_key(&dst_prefix, &seg.seg_id, seg.del_gen),
                    None,
                ));
            }
        }
        let mut last_seq = src_manifest.compacted_wal_seq;
        let mut copied_wal_count = 0;
        for &seq in &src_listing.wal_seqs {
            if seq <= src_manifest.compacted_wal_seq {
                continue;
            }
            if last_seq.checked_add(1) != Some(seq) {
                return Err(KallimaError::CorruptArtifact(format!(
                    "branch source '{source_ns}' has a WAL gap between {last_seq} and {seq}"
                )));
            }
            plan.push((
                store.wal_key(&src_prefix, seq),
                store.wal_key(&dst_prefix, seq),
                Some(seq),
            ));
            copied_wal_count += 1;
            last_seq = seq;
        }

        // Uncompacted WALs alone make a namespace readable. Reserve the destination
        // exclusively and keep it hidden until the entire view has been committed.
        let guard_key = store.tombstone_key(&dst_prefix);
        let guard = bytes::Bytes::from(
            serde_json::json!({
                "namespace_id": target_ns,
                "deleted_at_ms": now_ms,
                "branch_id": ulid::Ulid::new().to_string(),
            })
            .to_string(),
        );
        store.put_create(&guard_key, guard.clone()).await?;
        let mut uploaded = Vec::new();
        let mut put_in_flight = false;
        let result = async {
            let reserved = store.inspect_namespace(target_ns).await?;
            if !reserved.has_tombstone
                || reserved.latest_manifest_epoch.is_some()
                || !reserved.wal_seqs.is_empty()
            {
                return Err(KallimaError::AlreadyExists(target_ns.to_string()));
            }
            let generation = match reserved.generation {
                Some(generation) => generation,
                None => store.ensure_generation(target_ns).await?,
            };
            if generation_ns(target_ns, Some(&generation)) != dst_prefix {
                return Err(KallimaError::NamespaceDeleted(target_ns.to_owned()));
            }
            let mut copied_bytes = 0;
            for (src, dst, wal_seq) in plan {
                let mut data = store.get_bytes(&src).await?.ok_or_else(|| {
                    KallimaError::SnapshotExpired(format!("branch source lost {src}"))
                })?;
                if let Some(seq) = wal_seq {
                    let (batch, _) = crate::storage::wal::decode_for_generation(
                        &data,
                        src_listing.generation.as_deref(),
                    )?;
                    data = crate::storage::wal::encode_for_generation(&batch, Some(&generation))?.0;
                    if batch.seq != seq {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "branch WAL {} does not match key {src}",
                            batch.seq
                        )));
                    }
                }
                copied_bytes += data.len() as u64;
                // An unacknowledged WAL write could become visible after rollback. Keep
                // the reservation in that case, just as for an uncertain manifest commit.
                put_in_flight = true;
                store.put_create(&dst, data).await?;
                put_in_flight = false;
                uploaded.push(dst);
            }
            let source = store.inspect_namespace(source_ns).await?;
            if source.has_tombstone || source.generation != src_listing.generation {
                return Err(KallimaError::SnapshotExpired(format!(
                    "branch source '{source_ns}' was deleted or replaced"
                )));
            }
            let target = store.inspect_namespace(target_ns).await?;
            if target.generation.as_ref() != Some(&generation)
                || target.latest_manifest_epoch.is_some()
                || target.wal_seqs.len() != copied_wal_count
                || store.get_bytes(&guard_key).await?.as_ref() != Some(&guard)
            {
                return Err(KallimaError::PreconditionFailed(format!(
                    "branch destination '{target_ns}' changed while copying"
                )));
            }
            let target_manifest = Manifest {
                generation: Some(generation),
                schema_version: MANIFEST_SCHEMA_VERSION,
                namespace_id: target_ns.to_string(),
                epoch: 1,
                active_segment: None,
                pending_gc: Vec::new(),
                pinned_snapshots: BTreeMap::new(),
                created_at_ms: now_ms,
                updated_at_ms: now_ms,
                navigation: Vec::new(),
                ..src_manifest
            };
            put_in_flight = true;
            commit_from_validated_base(store, target_ns, &target_manifest, 0).await?;
            Ok(BranchReport {
                source_namespace: source_ns.to_string(),
                target_namespace: target_ns.to_string(),
                copied_segment_id: target_manifest.segments.last().map(|s| s.seg_id.clone()),
                copied_segment_count: target_manifest.segments.len(),
                copied_wal_count,
                copied_bytes,
            })
        }
        .await;

        // Never purge a prefix owned by someone else. A failed cleanup or uncertain
        // manifest outcome keeps the destination fenced for explicit deletion.
        if store.get_bytes(&guard_key).await?.as_ref() != Some(&guard) {
            return Err(KallimaError::PreconditionFailed(format!(
                "branch reservation for '{target_ns}' lost"
            )));
        }
        if result.is_err() {
            if put_in_flight {
                return result;
            }
            for key in uploaded.iter().rev() {
                store.delete_key(key).await?;
            }
        }
        store.delete_key(&guard_key).await?;
        result
    }

    /// Manually triggers a bounded tiered LSM compaction for `ns`.
    pub async fn compact(&self, ns: &str) -> Result<CompactionReport> {
        reject_sys_table_mutation(ns, "compact")?;
        validate_namespace_id(ns)?;
        let rep = self.inner.compactor.compact_namespace(ns).await?;
        self.sync_scheduler_after_compaction(ns);
        Ok(rep)
    }

    /// Merge every tier into clean, capacity-limited base segments.
    /// The byte limit counts canonical document JSON, vector data and slot
    /// maps per output. It is not a bound on compressed or index file sizes.
    pub async fn compact_bounded(
        &self,
        ns: &str,
        max_rows: usize,
        max_bytes: u64,
    ) -> Result<CompactionReport> {
        reject_sys_table_mutation(ns, "compact_bounded")?;
        validate_namespace_id(ns)?;
        let rep = self
            .inner
            .compactor
            .compact_bounded(ns, max_rows, max_bytes)
            .await?;
        self.sync_scheduler_after_compaction(ns);
        Ok(rep)
    }

    /// Forces a full major compaction into clean base segments (`del_gen == 0`).
    pub async fn compact_full(&self, ns: &str) -> Result<CompactionReport> {
        reject_sys_table_mutation(ns, "compact_full")?;
        validate_namespace_id(ns)?;
        let rep = self.inner.compactor.compact_namespace_full(ns).await?;
        self.sync_scheduler_after_compaction(ns);
        Ok(rep)
    }

    fn sync_scheduler_after_compaction(&self, ns: &str) {
        if let Some(handle) = self.inner.cache.peek_hot(ns) {
            self.note_ns_activity(ns, &handle, true);
        }
    }

    /// Sweeps unreachable crash-orphaned `.kseg` / `.del` / `.wal` objects in `ns` older than `min_age_secs`.
    pub async fn sweep_orphans(&self, ns: &str, min_age_secs: u64) -> Result<OrphanSweepReport> {
        validate_namespace_id(ns)?;
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        self.inner
            .compactor
            .sweep_namespace_orphans(ns, min_age_ms)
            .await
    }

    /// Strictly read-only `--dry-run` orphan sweep planner for a single namespace.
    /// Guarantees zero object deletions while returning exact candidate keys and reclaimable bytes.
    pub async fn plan_sweep_orphans(&self, ns: &str, min_age_secs: u64) -> Result<OrphanSweepPlan> {
        validate_namespace_id(ns)?;
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        self.inner
            .compactor
            .plan_namespace_orphans(ns, min_age_ms)
            .await
    }

    /// Sweeps unreachable crash-orphaned objects across all active namespaces older than `min_age_secs`.
    pub async fn sweep_all_orphans(&self, min_age_secs: u64) -> Result<OrphanSweepReport> {
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        let namespaces = self.list_namespaces(None).await?;
        let mut total = OrphanSweepReport::default();
        for ns in namespaces {
            let rep = self
                .inner
                .compactor
                .sweep_namespace_orphans(&ns, min_age_ms)
                .await?;
            total.namespaces_scanned += rep.namespaces_scanned;
            total.orphan_objects_deleted += rep.orphan_objects_deleted;
            total.orphan_bytes_reclaimed += rep.orphan_bytes_reclaimed;
        }
        Ok(total)
    }

    /// Strictly read-only `--dry-run` orphan sweep planner across all active namespaces.
    pub async fn plan_sweep_all_orphans(&self, min_age_secs: u64) -> Result<OrphanSweepPlan> {
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        let namespaces = self.list_namespaces(None).await?;
        let mut total = OrphanSweepPlan {
            namespaces_scanned: 0,
            dry_run: true,
            orphan_objects: Vec::new(),
            orphan_bytes_reclaimable: 0,
        };
        for ns in namespaces {
            let rep = self
                .inner
                .compactor
                .plan_namespace_orphans(&ns, min_age_ms)
                .await?;
            total.namespaces_scanned += rep.namespaces_scanned;
            total.orphan_bytes_reclaimable = total
                .orphan_bytes_reclaimable
                .saturating_add(rep.orphan_bytes_reclaimable);
            total.orphan_objects.extend(rep.orphan_objects);
        }
        total
            .orphan_objects
            .sort_by(|a, b| a.rel_key.cmp(&b.rel_key));
        Ok(total)
    }

    /// Strictly read-only namespace metadata & storage X-Ray inspection (never creates or mutates objects).
    pub async fn inspect_namespace(&self, ns: &str) -> Result<NamespaceInspection> {
        validate_namespace_id(ns)?;
        let crate::storage::NamespaceInventory {
            objects: metas,
            head: listing,
            ..
        } = self.inner.storage.list_generation_objects(ns).await?;
        if !listing.has_tombstone
            && listing.latest_manifest_epoch.is_none()
            && listing.wal_seqs.is_empty()
            && metas.is_empty()
        {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        }

        let manifest = match listing.latest_manifest_epoch {
            Some(ep) => {
                load_manifest_epoch_in(&self.inner.storage, ns, ep, listing.generation.as_deref())
                    .await?
            }
            None => None,
        };
        let compacted_wal_seq = manifest.as_ref().map_or(0, |m| m.compacted_wal_seq);
        let uncompacted_wal_seqs: Vec<u64> = listing
            .wal_seqs
            .iter()
            .copied()
            .filter(|&seq| seq > compacted_wal_seq)
            .collect();
        let uncompacted_wal_set: HashSet<String> = uncompacted_wal_seqs
            .iter()
            .map(|&seq| StorageClient::wal_rel_key(ns, seq))
            .collect();

        let total_remote_objects = metas.len();
        let total_remote_bytes: u64 = metas.iter().map(|m| m.size_bytes).sum();
        let uncompacted_wal_bytes: u64 = metas
            .iter()
            .filter(|m| uncompacted_wal_set.contains(&m.rel_key))
            .map(|m| m.size_bytes)
            .sum();

        let now_ms = self.inner.clock.now_ms();
        let (
            schema_version,
            epoch,
            updated_at_ms,
            vector_dim,
            named_vector_dims,
            distance_metric,
            segments,
            total_live_docs,
            total_segment_bytes,
            pending_gc_count,
            pending_gc_eligible_count,
            pinned_snapshots,
            quota,
            retention_ms,
            schema,
            column_catalog,
        ) = match manifest {
            Some(m) => {
                let eligible = m
                    .pending_gc
                    .iter()
                    .filter(|g| g.delete_after_ms <= now_ms)
                    .count();
                let pins: Vec<PinnedSnapshot> = m
                    .pinned_snapshots
                    .values()
                    .filter(|p| p.is_active(now_ms))
                    .cloned()
                    .collect();
                let live = m.total_live_docs();
                let seg_bytes = m.total_segment_bytes();
                let pgc_len = m.pending_gc.len();
                (
                    Some(m.schema_version),
                    Some(m.epoch),
                    Some(m.updated_at_ms),
                    m.vector_dim,
                    m.named_vector_dims,
                    Some(m.distance_metric),
                    m.segments,
                    live,
                    seg_bytes,
                    pgc_len,
                    eligible,
                    pins,
                    m.quota,
                    m.retention_ms,
                    m.schema,
                    m.column_catalog,
                )
            }
            None => (
                None,
                None,
                None,
                None,
                BTreeMap::new(),
                None,
                Vec::new(),
                0,
                0,
                0,
                0,
                Vec::new(),
                None,
                None,
                None,
                ColumnCatalog::default(),
            ),
        };

        Ok(NamespaceInspection {
            namespace: ns.to_string(),
            has_tombstone: listing.has_tombstone,
            manifest_epoch_count: listing.manifest_epochs.len(),
            oldest_manifest_epoch: listing.manifest_epochs.first().copied(),
            latest_manifest_epoch: epoch,
            schema_version,
            updated_at_ms,
            compacted_wal_seq,
            uncompacted_wal_count: uncompacted_wal_seqs.len(),
            uncompacted_wal_seqs,
            uncompacted_wal_bytes,
            vector_dim,
            named_vector_dims,
            distance_metric,
            total_live_docs,
            total_segment_bytes,
            segments,
            pending_gc_count,
            pending_gc_eligible_count,
            pinned_snapshots,
            quota,
            retention_ms,
            schema,
            column_catalog,
            total_remote_objects,
            total_remote_bytes,
        })
    }

    /// Strictly read-only `--dry-run` planner for `compact` / `compact --full`.
    /// Never writes any WAL, segment, or manifest object.
    pub async fn plan_compaction(&self, ns: &str, force_full: bool) -> Result<CompactionPlan> {
        reject_sys_table_mutation(ns, "compact")?;
        let insp = self.inspect_namespace(ns).await?;
        if insp.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let max_segments = self.inner.cfg.compaction.max_segments.max(1);
        let has_del_bitmaps = insp.segments.iter().any(|s| s.del_gen > 0);
        let has_multiple_segs = insp.segments.len() > 1;
        let would_perform = if force_full {
            insp.uncompacted_wal_count > 0
                || has_multiple_segs
                || has_del_bitmaps
                || insp.pending_gc_eligible_count > 0
        } else {
            insp.uncompacted_wal_count > 0
                || insp.segments.len() > max_segments
                || insp.pending_gc_eligible_count > 0
        };
        let reason = if !would_perform {
            "clean: no uncompacted WALs, eligible pending GC, or tier overflow".to_string()
        } else if force_full {
            "full major compaction: collapses all tiers, deletion bitmaps, and uncompacted WALs into 1 clean segment".to_string()
        } else if insp.uncompacted_wal_count > 0 {
            format!(
                "tiered compaction: {} uncompacted WAL(s) ({} bytes) pending",
                insp.uncompacted_wal_count, insp.uncompacted_wal_bytes
            )
        } else if insp.segments.len() > max_segments {
            format!(
                "tiered compaction: segment count {} exceeds max_segments {}",
                insp.segments.len(),
                max_segments
            )
        } else {
            format!(
                "gc sweep: {} expired pending_gc object(s) eligible for reclamation",
                insp.pending_gc_eligible_count
            )
        };
        Ok(CompactionPlan {
            namespace: ns.to_string(),
            dry_run: true,
            force_full,
            would_perform,
            reason,
            current_epoch: insp.latest_manifest_epoch.unwrap_or(0),
            uncompacted_wal_count: insp.uncompacted_wal_count,
            uncompacted_wal_bytes: insp.uncompacted_wal_bytes,
            segments_before: insp.segments.len(),
            total_segment_bytes: insp.total_segment_bytes,
            del_bitmaps_active: insp.segments.iter().filter(|s| s.del_gen > 0).count(),
            pending_gc_eligible: insp.pending_gc_eligible_count,
            pinned_snapshots_protected: insp.pinned_snapshots.len(),
        })
    }

    /// Strictly read-only `--dry-run` planner for `restore_namespace(ns, target)`.
    /// Resolves `target`, checks existence of every target segment and deletion bitmap in storage,
    /// and reports which post-target WAL sequences will be skipped without committing any Manifest.
    pub async fn plan_restore(&self, ns: &str, target: SnapshotRef) -> Result<RestorePlan> {
        reject_sys_table_mutation(ns, "restore_namespace")?;
        validate_namespace_id(ns)?;
        let listing = self.inner.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let Some(latest_ep) = listing.latest_manifest_epoch else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };
        let Some(latest) = load_manifest_epoch_in(
            &self.inner.storage,
            ns,
            latest_ep,
            listing.generation.as_deref(),
        )
        .await?
        else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };
        let (target_manifest, _) = self.resolve_snapshot_manifest(ns, &target).await?;
        ensure_restore_reachable(
            &self.inner.storage,
            ns,
            &latest,
            &target_manifest,
            self.inner.clock.now_ms(),
        )
        .await?;
        let physical = generation_ns(ns, latest.generation.as_deref());

        let mut missing_artifacts = Vec::new();
        for seg in &target_manifest.segments {
            let seg_key = self.inner.storage.segment_key(&physical, &seg.seg_id);
            if !self.inner.storage.exists(&seg_key).await? {
                missing_artifacts.push(StorageClient::segment_rel_key(ns, &seg.seg_id));
            }
            if seg.del_gen > 0 {
                let del_key =
                    self.inner
                        .storage
                        .del_bitmap_key(&physical, &seg.seg_id, seg.del_gen);
                if !self.inner.storage.exists(&del_key).await? {
                    missing_artifacts.push(StorageClient::del_bitmap_rel_key(
                        ns,
                        &seg.seg_id,
                        seg.del_gen,
                    ));
                }
            }
        }
        let max_wal = listing.wal_seqs.last().copied().unwrap_or(0);
        let new_compacted_wal_seq = max_wal
            .max(latest.compacted_wal_seq)
            .max(target_manifest.compacted_wal_seq);
        let skipped_wal_seqs: Vec<u64> = listing
            .wal_seqs
            .into_iter()
            .filter(|&seq| seq > target_manifest.compacted_wal_seq)
            .collect();

        Ok(RestorePlan {
            namespace: ns.to_string(),
            dry_run: true,
            current_epoch: latest.epoch,
            target_epoch: target_manifest.epoch,
            next_epoch: latest.epoch.saturating_add(1),
            current_live_docs: latest.total_live_docs(),
            target_live_docs: target_manifest.total_live_docs(),
            target_segment_count: target_manifest.segments.len(),
            target_segment_bytes: target_manifest.total_segment_bytes(),
            new_compacted_wal_seq,
            skipped_wal_seqs,
            all_target_artifacts_present: missing_artifacts.is_empty(),
            missing_artifacts,
        })
    }

    /// Unloads idle Hot namespaces back to Warm state based on `cache.idle_unload_secs`.
    pub fn evict_idle_hot_namespaces(&self) -> usize {
        self.inner.cache.evict_idle_hot()
    }

    /// Unloads all Hot namespaces back to Warm state immediately (Scale-to-Zero RAM release).
    pub fn unload_all_hot_namespaces(&self) -> usize {
        self.inner.cache.unload_all_hot()
    }

    /// Retire the current generation with a single conditional create. No old
    /// writer or DELETE can address a replacement generation. Only the latest
    /// fence remains after reclamation in a quiescent store.
    pub async fn delete_namespace(&self, ns: &str) -> Result<usize> {
        reject_sys_table_mutation(ns, "delete_namespace")?;
        validate_namespace_id(ns)?;
        let hot_handle = self.inner.cache.peek_hot(ns);
        // Resolve the victim before waiting for a writer. A slow delete must
        // not advance the fence twice if another client already replaced it.
        let victim = self.inner.storage.inspect_namespace(ns).await?;
        crate::storage::manifest::load_listed_head(&self.inner.storage, ns, &victim).await?;
        if let Some(handle) = &hot_handle {
            if handle.generation != victim.generation {
                self.inner.cache.check_generation(handle, &victim)?;
            }
        }
        let _wguard = match hot_handle.as_ref() {
            Some(h) => {
                let g = h.write_lock.lock().await;
                h.deleted.store(true, Ordering::Release);
                Some(g)
            }
            None => None,
        };
        // Immediately wake any sleeping Group Commit flusher so queued writers fail fast with NamespaceDeleted.
        if let Some(q) = self
            .inner
            .write_queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(ns)
            .cloned()
        {
            q.notify.notify_one();
        }
        let purged = self
            .inner
            .storage
            .retire_namespace(ns, victim.generation.as_deref())
            .await
            .inspect_err(|_| {
                // A failed purge may or may not have published its fence.
                // Drop this deleted handle so the next call resolves it afresh.
                if let Some(handle) = &hot_handle {
                    self.inner.cache.retire_generation(handle);
                }
            })?;
        // The remote retirement fence is now durable and the old handle
        // is marked deleted. Do not pin its cache while purging the victim.
        drop(_wguard);
        drop(hot_handle);
        self.inner
            .cache
            .purge_retired(ns, victim.generation.as_deref());
        self.inner.storage.invalidate_kenc_cache_for_ns(ns);
        self.inner.scheduler.remove(ns);
        self.inner.scheduler.forget_touched(ns);
        self.inner.usage.remove_namespace(ns);
        Ok(purged)
    }

    /// Installs or rotates a per-tenant AES-256 Key Encryption Key (KEK) on the active
    /// [`crate::storage::KeyProvider`] for `ns`. Returns the newly active key version.
    ///
    /// Existing objects wrapped under older versions remain readable while all subsequent
    /// WAL/Manifest/`.kseg` writes for `ns` wrap fresh per-object DEKs under the new version.
    pub fn set_tenant_key(&self, ns: &str, key_id: &str, key: [u8; 32]) -> Result<u32> {
        reject_sys_table_mutation(ns, "set_tenant_key")?;
        validate_namespace_id(ns)?;
        let provider = self.inner.storage.key_provider().ok_or_else(|| {
            KallimaError::InvalidArgument(
                "client-side encryption (KENC v1) is not enabled on this engine".into(),
            )
        })?;
        let ver = provider.set_tenant_key(ns, key_id, key)?;
        self.inner.storage.invalidate_kenc_cache_for_ns(ns);
        Ok(ver)
    }

    /// Instantly crypto-shreds a tenant namespace by revoking all KEK versions for `ns` on the
    /// active [`crate::storage::KeyProvider`], clearing cached KENC headers, and purging local
    /// Hot/Warm/BlockCache state for `ns` so subsequent reads fail immediately.
    pub fn revoke_tenant_key(&self, ns: &str) -> Result<bool> {
        reject_sys_table_mutation(ns, "revoke_tenant_key")?;
        validate_namespace_id(ns)?;
        let provider = self.inner.storage.key_provider().ok_or_else(|| {
            KallimaError::InvalidArgument(
                "client-side encryption (KENC v1) is not enabled on this engine".into(),
            )
        })?;
        let revoked = provider.revoke_tenant_key(ns)?;
        self.inner.storage.invalidate_kenc_cache_for_ns(ns);
        self.inner.cache.purge_local(ns);
        Ok(revoked)
    }
}

fn should_auto_compact_inner(inner: &EngineInner, delta: &DeltaOverlay) -> bool {
    let c = &inner.cfg.compaction;
    let w = &inner.cfg.write;
    (c.wal_count_threshold > 0 && delta.uncompacted_wal_count >= c.wal_count_threshold)
        || (c.wal_bytes_threshold > 0 && delta.uncompacted_wal_bytes >= c.wal_bytes_threshold)
        || (w.max_delta_bytes_per_ns > 0 && delta.estimated_heap_bytes > w.max_delta_bytes_per_ns)
}

fn spawn_background_compaction_inner(inner: &Arc<EngineInner>, ns: &str) {
    {
        let mut active = inner
            .bg_compacting
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !active.insert(ns.to_string()) {
            return;
        }
    }
    let inner_cloned = inner.clone();
    let ns_owned = ns.to_string();
    tokio::spawn(async move {
        let _ = inner_cloned.compactor.compact_namespace(&ns_owned).await;
        inner_cloned
            .bg_compacting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ns_owned);
    });
}

/// Ephemeral per-namespace Group Commit flusher:
/// - Spawned ONLY while `queue` has pending writes; exits completely when empty (0 idle tasks!)
/// - Waits up to `group_commit_ms` or flushes early when `max_ops` / `max_bytes` / `deleted` triggers
/// - Pipelined double-buffering: drains current batch and releases queue mutex before remote PUT!
async fn run_group_commit_flusher(
    inner: Arc<EngineInner>,
    ns: String,
    queue: Arc<NamespaceWriteQueue>,
) {
    let window_ms = inner.cfg.write.group_commit_ms;
    let max_ops = inner.cfg.write.group_commit_max_ops;
    // A single oversized caller must not make unrelated writes fail admission.
    let max_bytes = [
        inner.cfg.write.group_commit_max_bytes,
        inner.cfg.write.max_delta_bytes_per_ns,
        inner.cfg.write.max_total_delta_bytes,
    ]
    .into_iter()
    .filter(|&v| v > 0)
    .min()
    .unwrap_or(0);

    loop {
        // 1. Wait up to `window_ms` (breaking early on threshold hit, namespace deletion, or
        //    cooperative shutdown so the remaining queued items are flushed immediately).
        if window_ms > 0 {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(window_ms);
            loop {
                let notified = queue.notify.notified();
                let ready = {
                    let qst = queue.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let hit_ops = max_ops > 0 && qst.queued_ops >= max_ops;
                    let hit_bytes = max_bytes > 0 && qst.queued_bytes >= max_bytes;
                    let deleted = qst
                        .pending
                        .front()
                        .is_some_and(|w| w.handle.deleted.load(Ordering::Acquire));
                    hit_ops
                        || hit_bytes
                        || deleted
                        || qst.pending.is_empty()
                        || *inner.shutdown_rx.borrow()
                };
                if ready {
                    break;
                }
                let mut shutdown_changed = inner.shutdown_rx.clone();
                tokio::select! {
                    _ = shutdown_changed.changed() => break,
                    waited = tokio::time::timeout_at(deadline, notified) => {
                        if waited.is_err() {
                            break;
                        }
                    }
                }
            }
        }

        // 2. Drain one bounded batch (always taking at least 1 caller request to preserve atomicity).
        let batch: Vec<QueuedWrite> = {
            let mut qst = queue.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut drained: Vec<QueuedWrite> = Vec::new();
            let mut drained_ops = 0usize;
            let mut drained_bytes = 0usize;
            while let Some(front) = qst.pending.front() {
                if let Some(first) = drained.first() {
                    if first.handle.generation != front.handle.generation {
                        break;
                    }
                    if max_ops > 0 && drained_ops.saturating_add(front.op_count) > max_ops {
                        break;
                    }
                    if max_bytes > 0 && drained_bytes.saturating_add(front.est_bytes) > max_bytes {
                        break;
                    }
                }
                if let Some(item) = qst.pending.pop_front() {
                    inner.queued_writes.fetch_sub(1, Ordering::Relaxed);
                    qst.queued_ops = qst.queued_ops.saturating_sub(item.op_count);
                    qst.queued_bytes = qst.queued_bytes.saturating_sub(item.est_bytes);
                    drained_ops = drained_ops.saturating_add(item.op_count);
                    drained_bytes = drained_bytes.saturating_add(item.est_bytes);
                    drained.push(item);
                }
            }
            drained
        };

        if !batch.is_empty() {
            let handle = inner
                .cache
                .peek_hot(&ns)
                .filter(|h| h.generation == batch[0].handle.generation)
                .unwrap_or_else(|| batch[0].handle.clone());
            commit_coalesced_writes(&inner, &ns, handle, batch, true).await;
        }

        // 3. Atomically exit & remove from `write_queues` iff no new writes arrived while flushing.
        //    Lock order (`write_queues` -> `queue.inner`) matches enqueue identically -> zero races!
        let done = {
            let mut map = inner.write_queues.lock().unwrap_or_else(|e| e.into_inner());
            let mut qst = queue.inner.lock().unwrap_or_else(|e| e.into_inner());
            if qst.pending.is_empty() {
                qst.flusher_active = false;
                if map.get(&ns).is_some_and(|cur| Arc::ptr_eq(cur, &queue)) {
                    map.remove(&ns);
                }
                true
            } else {
                false
            }
        };
        if done {
            break;
        }
    }
}

/// Enforces graduated soft/hard `DeltaOverlay` heap backpressure (HBase/RocksDB anti-cliff pattern):
/// - At `runtime.delta_soft_ratio` (default 75%), wakes async background compaction + gentle linear
///   pacing (`1..=5 ms`) without blocking on synchronous compaction.
/// - At `100%` hard threshold, triggers synchronous compaction backpressure to bound RAM.
///
/// Always called WITHOUT holding `handle.write_lock` so Compactor Step 11 can never deadlock!
async fn enforce_delta_backpressure(
    inner: &Arc<EngineInner>,
    ns: &str,
    handle: &Arc<HotNamespace>,
    incoming_bytes: usize,
) -> Result<()> {
    let max_per_ns = inner.cfg.write.max_delta_bytes_per_ns;
    let max_total = inner.cfg.write.max_total_delta_bytes;
    if max_per_ns == 0 && max_total == 0 {
        return Ok(());
    }
    let soft_ratio = inner.cfg.runtime.delta_soft_ratio.clamp(0.1, 1.0);

    if max_per_ns > 0 {
        let (cur_bytes, cur_wals) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.delta.estimated_heap_bytes,
                st.delta.uncompacted_wal_count,
            )
        };
        let projected = cur_bytes.saturating_add(incoming_bytes);
        let soft_limit = ((max_per_ns as f64) * soft_ratio) as usize;
        if cur_wals > 0 && projected > max_per_ns {
            inner.backpressure_stalls.fetch_add(1, Ordering::Relaxed);
            match inner.compactor.compact_namespace(ns).await {
                Ok(_) => {}
                Err(KallimaError::PreconditionFailed(_)) => {
                    let _ = inner.cache.refresh_if_needed(handle, true).await;
                }
                Err(e) => return Err(e),
            }
        } else if cur_wals > 0 && projected > soft_limit {
            // Graduated soft zone (75%..100%): wake background compaction + smooth micro-pacing.
            if tokio::runtime::Handle::try_current().is_ok() {
                spawn_background_compaction_inner(inner, ns);
            }
            let span = max_per_ns.saturating_sub(soft_limit).max(1);
            let frac = (projected.saturating_sub(soft_limit) as f64 / span as f64).clamp(0.0, 1.0);
            let pace_ms = (1.0 + frac * 4.0).round() as u64;
            tokio::time::sleep(Duration::from_millis(pace_ms)).await;
        }
    }

    if max_total > 0 {
        let soft_total = ((max_total as f64) * soft_ratio) as usize;
        for _ in 0..4 {
            let (total_bytes, heaviest) = inner.cache.delta_memory_snapshot();
            let projected = total_bytes.saturating_add(incoming_bytes);
            if projected <= max_total {
                if projected > soft_total {
                    if let Some((ref victim_ns, victim_bytes)) = heaviest {
                        if victim_bytes > 0 && tokio::runtime::Handle::try_current().is_ok() {
                            spawn_background_compaction_inner(inner, victim_ns);
                        }
                    }
                }
                break;
            }
            let Some((victim_ns, victim_bytes)) = heaviest else {
                break;
            };
            if victim_bytes == 0 {
                break;
            }
            inner.backpressure_stalls.fetch_add(1, Ordering::Relaxed);
            match inner.compactor.compact_namespace(&victim_ns).await {
                Ok(rep) => {
                    if !rep.performed {
                        if let Some(vh) = inner.cache.peek_hot(&victim_ns) {
                            let _ = inner.cache.refresh_if_needed(&vh, true).await;
                        }
                        break;
                    }
                }
                Err(KallimaError::PreconditionFailed(_)) => {
                    if let Some(vh) = inner.cache.peek_hot(&victim_ns) {
                        let _ = inner.cache.refresh_if_needed(&vh, true).await;
                    }
                }
                Err(KallimaError::NamespaceDeleted(_) | KallimaError::NamespaceNotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
    }

    Ok(())
}

/// Preserve actionable errors across group-commit waiters, especially admission failures.
fn fail_writes(requests: Vec<QueuedWrite>, err: KallimaError) {
    let mut items = requests.into_iter();
    if let Some(first) = items.next() {
        for item in items {
            let copy = match &err {
                KallimaError::NamespaceDeleted(ns) => KallimaError::NamespaceDeleted(ns.clone()),
                KallimaError::ResourceExhausted {
                    pool,
                    requested,
                    available,
                } => KallimaError::ResourceExhausted {
                    pool,
                    requested: *requested,
                    available: *available,
                },
                KallimaError::PreconditionFailed(s) => KallimaError::PreconditionFailed(s.clone()),
                KallimaError::UnsupportedManifest(s) => {
                    KallimaError::UnsupportedManifest(s.clone())
                }
                _ => KallimaError::Storage(err.to_string()),
            };
            let _ = item.resp_tx.send(Err(copy));
        }
        let _ = first.resp_tx.send(Err(err));
    }
}

/// While holding this namespace's writer lock, charge net growth before sending a WAL PUT.
/// Other namespaces see pending reservations as well as committed overlays.
fn reserve_delta_growth(
    inner: &EngineInner,
    handle: &HotNamespace,
    batch: &WalBatch,
) -> Result<MemoryReservation> {
    let (current, projected) = {
        let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
        (
            st.delta.estimated_heap_bytes,
            st.delta
                .projected_heap_bytes(batch, &st.segments, &st.manifest.column_catalog),
        )
    };
    let growth = projected.saturating_sub(current) as u64;
    let limit = inner.cfg.write.max_delta_bytes_per_ns;
    if limit > 0 && projected > limit && growth > 0 {
        return Err(KallimaError::ResourceExhausted {
            pool: "delta_overlay",
            requested: growth,
            available: limit.saturating_sub(current) as u64,
        });
    }
    let res = inner
        .memory
        .try_reserve(MemoryPoolKind::DeltaOverlay, growth)?;
    let global = inner.cfg.write.max_total_delta_bytes as u64;
    let used = inner.memory.pool_bytes(MemoryPoolKind::DeltaOverlay);
    if global > 0 && used > global && growth > 0 {
        return Err(KallimaError::ResourceExhausted {
            pool: "delta_overlay",
            requested: growth,
            available: global.saturating_sub(used.saturating_sub(growth)),
        });
    }
    Ok(res)
}

/// A create can succeed at an already compacted sequence if GC raced our preflight LIST.
/// Only acknowledge it when it is still replayable or the committed checksum covers this batch.
async fn verify_wal_position(
    inner: &EngineInner,
    handle: &HotNamespace,
    batch: &WalBatch,
    crc: u32,
) -> Result<()> {
    let ns = &handle.namespace_id;
    let previous = {
        let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
        st.manifest_persisted.then_some(st.manifest.epoch)
    };
    let listing = inner
        .storage
        .inspect_hot_namespace(ns, handle.generation.as_deref(), previous, batch.seq)
        .await?;
    inner.cache.check_generation(handle, &listing)?;
    if let Some(epoch) = listing
        .latest_manifest_epoch
        .filter(|&e| Some(e) != previous)
    {
        let loaded =
            load_manifest_epoch_in(&inner.storage, ns, epoch, listing.generation.as_deref()).await;
        if matches!(&loaded, Err(KallimaError::UnsupportedManifest(_))) {
            // The create already succeeded. A concurrent format transition
            // must not turn this into a definitive rejection of a visible WAL.
            #[cfg(any(test, feature = "experimental-routing"))]
            if let Some(generation) = &handle.generation {
                let log = crate::storage::root_chain::RootLog::for_cursor(
                    inner.storage.clone(),
                    ns,
                    generation.clone(),
                )?;
                return log
                    .confirm_append(batch.seq, crc)
                    .await
                    .map_err(|e| KallimaError::CommitUnknown(e.to_string()));
            }
            return Err(KallimaError::CommitUnknown(format!(
                "format changed while confirming WAL {}",
                batch.seq
            )));
        }
        let head = loaded?.ok_or_else(|| {
            KallimaError::PreconditionFailed(format!(
                "manifest {epoch} changed while confirming WAL {}",
                batch.seq
            ))
        })?;
        if head.compacted_wal_seq >= batch.seq {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            let mut expected = st.manifest.compacted_setsum;
            expected.insert(st.delta.uncompacted_setsum);
            expected.insert(crate::storage::wal::Setsum::from_wal(
                batch.seq,
                batch.ops.len(),
                crc,
            ));
            if head.compacted_wal_seq == batch.seq && head.compacted_setsum == expected {
                return Ok(());
            }
            return Err(KallimaError::PreconditionFailed(format!(
                "cannot confirm WAL {} after concurrent compaction through {}",
                batch.seq, head.compacted_wal_seq
            )));
        }
    }
    if listing.latest_manifest_epoch < previous
        || listing.wal_seqs.binary_search(&batch.seq).is_err()
    {
        return Err(KallimaError::PreconditionFailed(format!(
            "WAL {} no longer visible in {ns}",
            batch.seq
        )));
    }
    Ok(())
}

/// Linearizably commits 1 or more queued write requests (`Upsert` / `Patch` / `Delete` / `Supersede`)
/// into a SINGLE Conditional Put WAL object with per-caller validation error isolation and
/// piggybacked ACT-R `AccessBuffer` flushing.
async fn commit_coalesced_writes(
    inner: &Arc<EngineInner>,
    ns: &str,
    handle: Arc<HotNamespace>,
    requests: Vec<QueuedWrite>,
    from_group_commit: bool,
) {
    struct PerReqCommit {
        affected_count: usize,
        effective_at_ms: i64,
        deduplicated: bool,
        new_id: Option<String>,
    }

    if requests.is_empty() {
        return;
    }

    if handle.deleted.load(Ordering::Acquire) {
        for r in requests {
            let _ = r
                .resp_tx
                .send(Err(KallimaError::NamespaceDeleted(ns.to_string())));
        }
        return;
    }

    // 1. Enforce DeltaOverlay memory backpressure BEFORE acquiring `handle.write_lock`.
    let total_incoming_bytes: usize = requests.iter().map(|r| r.est_bytes).sum();
    if let Err(err) = enforce_delta_backpressure(inner, ns, &handle, total_incoming_bytes).await {
        fail_writes(requests, err);
        return;
    }

    let _wguard = handle.write_lock.lock().await;
    if handle.deleted.load(Ordering::Acquire) {
        for r in requests {
            let _ = r
                .resp_tx
                .send(Err(KallimaError::NamespaceDeleted(ns.to_string())));
        }
        return;
    }

    // Even unconditional writes must see remote GC watermarks and metadata-only changes.
    {
        if let Err(e) = inner.cache.refresh_while_write_locked(&handle).await {
            fail_writes(requests, e);
            return;
        }
    }

    let reads_base = requests.iter().any(|item| {
        matches!(
            &item.req,
            WriteReqKind::Patch(_) | WriteReqKind::Supersede(_)
        )
    });
    let base_needs = SegmentNeeds::DOCS_AND_LOSSLESS_VEC;
    for attempt in 0..MAX_OCC_RETRIES {
        // A query can refresh the manifest while a patch is queued. OCC retries
        // can also replace the base segments. Recheck after every refresh under
        // the writer lock, before projecting delta memory or publishing the WAL.
        let needs_upgrade = reads_base && {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            st.segments.iter().any(|s| !s.reader.satisfies(&base_needs))
        };
        if needs_upgrade {
            if let Err(e) = inner
                .cache
                .upgrade_handle_segments(&handle, &base_needs)
                .await
            {
                fail_writes(requests, e);
                return;
            }
        }
        let now_ms = inner.clock.now_ms();
        let (
            next_seq,
            expected_dim,
            expected_named_dims,
            batch_written_at_ms,
            mut wal_ops,
            per_req_outcomes,
        ) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            let mut dim = st.manifest.vector_dim;
            let mut named_dims: BTreeMap<String, usize> = st.manifest.named_vector_dims.clone();
            for (sp, &d) in &st.delta.named_vector_dims {
                named_dims.entry(sp.clone()).or_insert(d);
            }
            let mut batch_overlay: HashMap<String, BatchDocState> = HashMap::new();
            let mut batch_idem_keys: HashMap<String, String> = HashMap::new();
            let mut ops: Vec<WalOp> = Vec::new();
            let mut outcomes: Vec<Result<PerReqCommit>> = Vec::with_capacity(requests.len());
            let mut batch_ts = now_ms;

            #[allow(clippy::type_complexity)]
            let lookup_alive = |id: &str,
                                overlay: &HashMap<String, BatchDocState>|
             -> Option<(
                i64,
                i64,
                Option<i64>,
                Option<i64>,
                Option<i64>,
                Option<String>,
            )> {
                if let Some(bstate) = overlay.get(id) {
                    return match bstate {
                        BatchDocState::Dead => None,
                        BatchDocState::Alive {
                            created_at_ms,
                            updated_at_ms,
                            expires_at_ms,
                            valid_from_ms,
                            valid_until_ms,
                            superseded_by,
                        } => {
                            if expires_at_ms.is_none_or(|exp| exp > now_ms) {
                                Some((
                                    *created_at_ms,
                                    *updated_at_ms,
                                    *expires_at_ms,
                                    *valid_from_ms,
                                    *valid_until_ms,
                                    superseded_by.clone(),
                                ))
                            } else {
                                None
                            }
                        }
                    };
                }
                if st.delta.deleted_ids.contains(id) {
                    return None;
                }
                if let Some(d) = st.delta.upserts.get(id) {
                    return if d.is_alive(now_ms) {
                        Some((
                            d.created_at_ms,
                            d.updated_at_ms,
                            d.expires_at_ms,
                            d.valid_from_ms,
                            d.valid_until_ms,
                            d.superseded_by.clone(),
                        ))
                    } else {
                        None
                    };
                }
                for seg in st.segments.iter().rev() {
                    if let Some(m) = seg.reader.docs.get_meta(id) {
                        if seg.is_idx_deleted(m.doc_idx) {
                            continue;
                        }
                        if m.expires_at_ms.is_none_or(|exp| exp > now_ms) {
                            let (vf, vu, sb) = seg.reader.docs.get_bitemporal(id);
                            return Some((
                                m.created_at_ms,
                                m.updated_at_ms,
                                m.expires_at_ms,
                                vf,
                                vu,
                                sb,
                            ));
                        } else {
                            return None;
                        }
                    }
                }
                None
            };

            let effective_quota = st
                .manifest
                .quota
                .as_ref()
                .or(inner.cfg.default_quota.as_ref());
            let active_schema = st.manifest.schema.as_ref();
            let base_seg_bytes = st.manifest.total_segment_bytes();
            let mut pending_wal_projected = st.delta.uncompacted_wal_bytes as u64;
            let mut live_docs_projected: u64 = if effective_quota.and_then(|q| q.max_docs).is_some()
            {
                let mut cnt = st.manifest.total_live_docs() as u64;
                for del_id in &st.delta.deleted_ids {
                    if st
                        .segments
                        .iter()
                        .any(|s| s.has_live_id_unexpired_unchecked(del_id))
                    {
                        cnt = cnt.saturating_sub(1);
                    }
                }
                for (uid, udoc) in &st.delta.upserts {
                    let in_segs = st
                        .segments
                        .iter()
                        .any(|s| s.has_live_id_unexpired_unchecked(uid));
                    if udoc.is_alive(now_ms) && !in_segs {
                        cnt = cnt.saturating_add(1);
                    } else if !udoc.is_alive(now_ms) && in_segs {
                        cnt = cnt.saturating_sub(1);
                    }
                }
                cnt
            } else {
                0
            };

            for item in &requests {
                // Check `Supersede` idempotency key FIRST (before OCC `WriteCondition`) so an
                // agent retry after a timed-out winning supersede returns `deduplicated = true`!
                if let WriteReqKind::Supersede(ref sreq) = item.req {
                    if let Some(ref key) = sreq.idempotency_key {
                        let existing_new_id = batch_idem_keys
                            .get(key)
                            .map(String::as_str)
                            .or_else(|| st.delta.idempotency_keys.get(key).map(String::as_str))
                            .or_else(|| st.manifest.find_idempotency_key(key));
                        if let Some(existing_id) = existing_new_id {
                            let eff_ts = lookup_alive(&sreq.old_id, &batch_overlay)
                                .and_then(|t| t.4)
                                .or(sreq.effective_at_ms)
                                .unwrap_or(batch_ts);
                            outcomes.push(Ok(PerReqCommit {
                                affected_count: 0,
                                effective_at_ms: eff_ts,
                                deduplicated: true,
                                new_id: Some(existing_id.to_string()),
                            }));
                            continue;
                        }
                    }
                }

                // Evaluate fine-grained OCC precondition atomically before validating/mutating.
                match &item.condition {
                    WriteCondition::None => {}
                    WriteCondition::IfManifestEpochEq { epoch } => {
                        if st.manifest.epoch != *epoch {
                            outcomes.push(Err(KallimaError::PreconditionFailed(format!(
                                "manifest epoch mismatch for namespace '{ns}': expected {epoch}, actual {}",
                                st.manifest.epoch
                            ))));
                            continue;
                        }
                    }
                    WriteCondition::IfDocUpdatedAtEq {
                        id,
                        expected_updated_at_ms,
                    } => {
                        let actual = lookup_alive(id, &batch_overlay).map(|t| t.1);
                        if actual != *expected_updated_at_ms {
                            outcomes.push(Err(KallimaError::PreconditionFailed(format!(
                                "document '{id}' updated_at_ms mismatch in namespace '{ns}': expected {expected_updated_at_ms:?}, actual {actual:?}"
                            ))));
                            continue;
                        }
                        // Guarantee strict monotonicity on a winning CAS mutation even within the
                        // same millisecond or under a frozen deterministic clock so racing agents
                        // can never both match the same `expected_updated_at_ms`.
                        if let Some(exp) = expected_updated_at_ms {
                            batch_ts = batch_ts.max(exp.saturating_add(1));
                        }
                    }
                }

                match &item.req {
                    WriteReqKind::Upsert(docs, expirations) => {
                        // Validate all primary + named vectors in this caller's request atomically before mutating `dim`/`ops`.
                        let mut req_dim = dim;
                        let mut req_named_dims = named_dims.clone();
                        let mut dim_err = None;
                        'dim_check: for ud in docs {
                            if let Some(ref v) = ud.vector {
                                match req_dim {
                                    Some(exp) if exp != v.len() => {
                                        dim_err = Some(KallimaError::DimensionMismatch {
                                            expected: exp,
                                            actual: v.len(),
                                        });
                                        break;
                                    }
                                    None => req_dim = Some(v.len()),
                                    _ => {}
                                }
                            }
                            for (sp, v) in &ud.named_vectors {
                                match req_named_dims.get(sp).copied() {
                                    Some(exp) if exp != v.len() => {
                                        dim_err = Some(KallimaError::DimensionMismatch {
                                            expected: exp,
                                            actual: v.len(),
                                        });
                                        break 'dim_check;
                                    }
                                    None => {
                                        if req_named_dims.len() >= MAX_NAMED_VECTOR_SPACES {
                                            dim_err = Some(KallimaError::InvalidArgument(format!(
                                                "namespace '{ns}' exceeded maximum {MAX_NAMED_VECTOR_SPACES} named vector spaces when adding '{sp}'"
                                            )));
                                            break 'dim_check;
                                        }
                                        req_named_dims.insert(sp.clone(), v.len());
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if let Some(e) = dim_err {
                            outcomes.push(Err(e));
                            continue;
                        }

                        // Validate & normalize attributes against optional `Manifest.schema` atomically.
                        let mut normalized_attrs: Vec<BTreeMap<String, AttrValue>> =
                            Vec::with_capacity(docs.len());
                        let mut schema_err = None;
                        for ud in docs {
                            let mut attrs = ud.attributes.clone();
                            if let Some(schema) = active_schema {
                                if let Err(e) = schema.apply_to_upsert_attrs(&mut attrs) {
                                    schema_err = Some(e);
                                    break;
                                }
                            }
                            normalized_attrs.push(attrs);
                        }
                        if let Some(e) = schema_err {
                            outcomes.push(Err(e));
                            continue;
                        }

                        // Enforce per-namespace / global write quotas atomically per caller request.
                        let mut net_new_docs = 0u64;
                        if let Some(q) = effective_quota {
                            if let Some(max_docs) = q.max_docs {
                                let mut batch_seen: HashSet<&str> =
                                    HashSet::with_capacity(docs.len());
                                for ud in docs {
                                    if batch_seen.insert(ud.id.as_str())
                                        && lookup_alive(&ud.id, &batch_overlay).is_none()
                                    {
                                        net_new_docs = net_new_docs.saturating_add(1);
                                    }
                                }
                                let projected = live_docs_projected.saturating_add(net_new_docs);
                                if projected > max_docs {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_docs",
                                        current: projected,
                                        limit: max_docs,
                                    }));
                                    continue;
                                }
                            }
                            let req_bytes = item.est_bytes as u64;
                            if let Some(max_wal) = q.max_wal_pending_bytes {
                                let projected_wal = pending_wal_projected.saturating_add(req_bytes);
                                if projected_wal > max_wal {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_wal_pending_bytes",
                                        current: projected_wal,
                                        limit: max_wal,
                                    }));
                                    continue;
                                }
                            }
                            if let Some(max_storage) = q.max_storage_bytes {
                                let projected_storage = base_seg_bytes
                                    .saturating_add(pending_wal_projected)
                                    .saturating_add(req_bytes);
                                if projected_storage > max_storage {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_storage_bytes",
                                        current: projected_storage,
                                        limit: max_storage,
                                    }));
                                    continue;
                                }
                            }
                        }

                        live_docs_projected = live_docs_projected.saturating_add(net_new_docs);
                        pending_wal_projected =
                            pending_wal_projected.saturating_add(item.est_bytes as u64);
                        dim = req_dim;
                        named_dims = req_named_dims;
                        for (idx, (ud, attrs)) in docs.iter().zip(normalized_attrs).enumerate() {
                            let existing = lookup_alive(&ud.id, &batch_overlay);
                            let prev_created = ud
                                .created_at_ms
                                .unwrap_or_else(|| existing.as_ref().map_or(batch_ts, |t| t.0));
                            let doc_updated = match (existing.as_ref(), ud.created_at_ms) {
                                // Initial ingest of a backdated historical memory: honor the explicit
                                // timestamp so time-decay & ACT-R decay reflect true memory age.
                                (None, Some(explicit_ts)) => explicit_ts,
                                _ => batch_ts,
                            };
                            let expires_at_ms =
                                expirations.get(idx).copied().flatten().or_else(|| {
                                    ud.ttl_secs.map(|secs| {
                                        batch_ts.saturating_add((secs as i64).saturating_mul(1000))
                                    })
                                });
                            ops.push(WalOp::Upsert {
                                document: Document {
                                    id: ud.id.clone(),
                                    text: ud.text.clone(),
                                    vector: ud.vector.clone(),
                                    named_vectors: ud.named_vectors.clone(),
                                    attributes: attrs,
                                    created_at_ms: prev_created,
                                    updated_at_ms: doc_updated,
                                    expires_at_ms,
                                    valid_from_ms: ud.valid_from_ms,
                                    valid_until_ms: ud.valid_until_ms,
                                    superseded_by: None,
                                    access_count: 0,
                                    last_accessed_at_ms: None,
                                    importance: ud.importance,
                                },
                            });
                            batch_overlay.insert(
                                ud.id.clone(),
                                BatchDocState::Alive {
                                    created_at_ms: prev_created,
                                    updated_at_ms: doc_updated,
                                    expires_at_ms,
                                    valid_from_ms: ud.valid_from_ms,
                                    valid_until_ms: ud.valid_until_ms,
                                    superseded_by: None,
                                },
                            );
                        }
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: docs.len(),
                            effective_at_ms: batch_ts,
                            deduplicated: false,
                            new_id: None,
                        }));
                    }
                    WriteReqKind::Patch(patches) => {
                        let mut normalized_patches: Vec<PatchDoc> =
                            Vec::with_capacity(patches.len());
                        let mut schema_err = None;
                        for p in patches {
                            let mut cloned = p.clone();
                            if let Some(schema) = active_schema {
                                if let Err(e) = schema.apply_to_patch(&mut cloned) {
                                    schema_err = Some(e);
                                    break;
                                }
                            }
                            if let Some((_, _, _, cur_vf, cur_vu, _)) =
                                lookup_alive(&cloned.id, &batch_overlay)
                            {
                                let next_vf = cloned.valid_from_ms.or(cur_vf);
                                let next_vu = cloned.valid_until_ms.or(cur_vu);
                                if let Err(e) = validate_validity_window(next_vf, next_vu) {
                                    schema_err = Some(e);
                                    break;
                                }
                            }
                            normalized_patches.push(cloned);
                        }
                        if let Some(e) = schema_err {
                            outcomes.push(Err(e));
                            continue;
                        }

                        if let Some(q) = effective_quota {
                            let req_bytes = item.est_bytes as u64;
                            if let Some(max_wal) = q.max_wal_pending_bytes {
                                let projected_wal = pending_wal_projected.saturating_add(req_bytes);
                                if projected_wal > max_wal {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_wal_pending_bytes",
                                        current: projected_wal,
                                        limit: max_wal,
                                    }));
                                    continue;
                                }
                            }
                            if let Some(max_storage) = q.max_storage_bytes {
                                let projected_storage = base_seg_bytes
                                    .saturating_add(pending_wal_projected)
                                    .saturating_add(req_bytes);
                                if projected_storage > max_storage {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_storage_bytes",
                                        current: projected_storage,
                                        limit: max_storage,
                                    }));
                                    continue;
                                }
                            }
                        }
                        pending_wal_projected =
                            pending_wal_projected.saturating_add(item.est_bytes as u64);
                        let mut alive_targets = HashSet::new();
                        for p in normalized_patches {
                            if let Some((created_at_ms, _, mut exp, cur_vf, cur_vu, cur_sb)) =
                                lookup_alive(&p.id, &batch_overlay)
                            {
                                alive_targets.insert(p.id.clone());
                                match p.ttl {
                                    PatchTtl::Keep => {}
                                    PatchTtl::Clear => exp = None,
                                    PatchTtl::SetSecs(secs) => {
                                        exp = Some(
                                            batch_ts
                                                .saturating_add((secs as i64).saturating_mul(1000)),
                                        );
                                    }
                                }
                                let next_vf = p.valid_from_ms.or(cur_vf);
                                let next_vu = p.valid_until_ms.or(cur_vu);
                                batch_overlay.insert(
                                    p.id.clone(),
                                    BatchDocState::Alive {
                                        created_at_ms,
                                        updated_at_ms: batch_ts,
                                        expires_at_ms: exp,
                                        valid_from_ms: next_vf,
                                        valid_until_ms: next_vu,
                                        superseded_by: cur_sb,
                                    },
                                );
                            }
                            ops.push(WalOp::Patch { patch: p });
                        }
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: alive_targets.len(),
                            effective_at_ms: batch_ts,
                            deduplicated: false,
                            new_id: None,
                        }));
                    }
                    WriteReqKind::Delete(ids) => {
                        for id in ids {
                            if lookup_alive(id, &batch_overlay).is_some() {
                                live_docs_projected = live_docs_projected.saturating_sub(1);
                            }
                            batch_overlay.insert(id.clone(), BatchDocState::Dead);
                            ops.push(WalOp::Delete { id: id.clone() });
                        }
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: ids.len(),
                            effective_at_ms: batch_ts,
                            deduplicated: false,
                            new_id: None,
                        }));
                    }
                    WriteReqKind::Supersede(sreq) => {
                        let Some((old_created, _, old_exp, old_vf, _, old_sb)) =
                            lookup_alive(&sreq.old_id, &batch_overlay)
                        else {
                            outcomes.push(Err(KallimaError::InvalidArgument(format!(
                                "supersede target '{}' not found or expired in namespace '{ns}'",
                                sreq.old_id
                            ))));
                            continue;
                        };
                        if let Some(prev_succ) = old_sb {
                            outcomes.push(Err(KallimaError::PreconditionFailed(format!(
                                "document '{}' in namespace '{ns}' was already superseded by '{prev_succ}'",
                                sreq.old_id
                            ))));
                            continue;
                        }

                        let effective_at = sreq.effective_at_ms.unwrap_or(batch_ts);
                        if let Err(e) = validate_validity_window(old_vf, Some(effective_at)) {
                            outcomes.push(Err(e));
                            continue;
                        }
                        let new_valid_from =
                            Some(sreq.new_doc.valid_from_ms.unwrap_or(effective_at));
                        if let Err(e) =
                            validate_validity_window(new_valid_from, sreq.new_doc.valid_until_ms)
                        {
                            outcomes.push(Err(e));
                            continue;
                        }

                        let mut req_dim = dim;
                        if let Some(ref v) = sreq.new_doc.vector {
                            match req_dim {
                                Some(exp) if exp != v.len() => {
                                    outcomes.push(Err(KallimaError::DimensionMismatch {
                                        expected: exp,
                                        actual: v.len(),
                                    }));
                                    continue;
                                }
                                None => req_dim = Some(v.len()),
                                _ => {}
                            }
                        }
                        let mut req_named_dims = named_dims.clone();
                        let mut named_dim_err = None;
                        for (sp, v) in &sreq.new_doc.named_vectors {
                            match req_named_dims.get(sp).copied() {
                                Some(exp) if exp != v.len() => {
                                    named_dim_err = Some(KallimaError::DimensionMismatch {
                                        expected: exp,
                                        actual: v.len(),
                                    });
                                    break;
                                }
                                None => {
                                    if req_named_dims.len() >= MAX_NAMED_VECTOR_SPACES {
                                        named_dim_err = Some(KallimaError::InvalidArgument(format!(
                                            "namespace '{ns}' exceeded maximum {MAX_NAMED_VECTOR_SPACES} named vector spaces when adding '{sp}'"
                                        )));
                                        break;
                                    }
                                    req_named_dims.insert(sp.clone(), v.len());
                                }
                                _ => {}
                            }
                        }
                        if let Some(e) = named_dim_err {
                            outcomes.push(Err(e));
                            continue;
                        }

                        let mut attrs = sreq.new_doc.attributes.clone();
                        if let Some(schema) = active_schema {
                            if let Err(e) = schema.apply_to_upsert_attrs(&mut attrs) {
                                outcomes.push(Err(e));
                                continue;
                            }
                        }

                        let mut net_new_docs = 0u64;
                        if let Some(q) = effective_quota {
                            if let Some(max_docs) = q.max_docs {
                                if lookup_alive(&sreq.new_doc.id, &batch_overlay).is_none() {
                                    net_new_docs = 1;
                                }
                                let projected = live_docs_projected.saturating_add(net_new_docs);
                                if projected > max_docs {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_docs",
                                        current: projected,
                                        limit: max_docs,
                                    }));
                                    continue;
                                }
                            }
                            let req_bytes = item.est_bytes as u64;
                            if let Some(max_wal) = q.max_wal_pending_bytes {
                                let projected_wal = pending_wal_projected.saturating_add(req_bytes);
                                if projected_wal > max_wal {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_wal_pending_bytes",
                                        current: projected_wal,
                                        limit: max_wal,
                                    }));
                                    continue;
                                }
                            }
                            if let Some(max_storage) = q.max_storage_bytes {
                                let projected_storage = base_seg_bytes
                                    .saturating_add(pending_wal_projected)
                                    .saturating_add(req_bytes);
                                if projected_storage > max_storage {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_storage_bytes",
                                        current: projected_storage,
                                        limit: max_storage,
                                    }));
                                    continue;
                                }
                            }
                        }

                        live_docs_projected = live_docs_projected.saturating_add(net_new_docs);
                        pending_wal_projected =
                            pending_wal_projected.saturating_add(item.est_bytes as u64);
                        dim = req_dim;
                        named_dims = req_named_dims;

                        let new_id = sreq.new_doc.id.clone();
                        let new_created = sreq.new_doc.created_at_ms.unwrap_or(batch_ts);
                        let new_expires = sreq.new_doc.ttl_secs.map(|secs| {
                            batch_ts.saturating_add((secs as i64).saturating_mul(1000))
                        });
                        let new_doc = Document {
                            id: new_id.clone(),
                            text: sreq.new_doc.text.clone(),
                            vector: sreq.new_doc.vector.clone(),
                            named_vectors: sreq.new_doc.named_vectors.clone(),
                            attributes: attrs,
                            created_at_ms: new_created,
                            updated_at_ms: batch_ts,
                            expires_at_ms: new_expires,
                            valid_from_ms: new_valid_from,
                            valid_until_ms: sreq.new_doc.valid_until_ms,
                            superseded_by: None,
                            access_count: 0,
                            last_accessed_at_ms: None,
                            importance: sreq.new_doc.importance,
                        };
                        ops.push(WalOp::Supersede {
                            old_id: sreq.old_id.clone(),
                            new_document: new_doc,
                            effective_at_ms: effective_at,
                            idempotency_key: sreq.idempotency_key.clone(),
                        });
                        batch_overlay.insert(
                            sreq.old_id.clone(),
                            BatchDocState::Alive {
                                created_at_ms: old_created,
                                updated_at_ms: batch_ts,
                                expires_at_ms: old_exp,
                                valid_from_ms: old_vf,
                                valid_until_ms: Some(effective_at),
                                superseded_by: Some(new_id.clone()),
                            },
                        );
                        batch_overlay.insert(
                            new_id.clone(),
                            BatchDocState::Alive {
                                created_at_ms: new_created,
                                updated_at_ms: batch_ts,
                                expires_at_ms: new_expires,
                                valid_from_ms: new_valid_from,
                                valid_until_ms: sreq.new_doc.valid_until_ms,
                                superseded_by: None,
                            },
                        );
                        if let Some(ref key) = sreq.idempotency_key {
                            batch_idem_keys.insert(key.clone(), new_id.clone());
                        }
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: 2,
                            effective_at_ms: effective_at,
                            deduplicated: false,
                            new_id: Some(new_id),
                        }));
                    }
                    WriteReqKind::UpsertEdges(edges) => {
                        if let Some(q) = effective_quota {
                            let req_bytes = item.est_bytes as u64;
                            if let Some(max_wal) = q.max_wal_pending_bytes {
                                let projected_wal = pending_wal_projected.saturating_add(req_bytes);
                                if projected_wal > max_wal {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_wal_pending_bytes",
                                        current: projected_wal,
                                        limit: max_wal,
                                    }));
                                    continue;
                                }
                            }
                            if let Some(max_storage) = q.max_storage_bytes {
                                let projected_storage = base_seg_bytes
                                    .saturating_add(pending_wal_projected)
                                    .saturating_add(req_bytes);
                                if projected_storage > max_storage {
                                    inner.usage.record_quota_rejection();
                                    outcomes.push(Err(KallimaError::QuotaExceeded {
                                        namespace: ns.to_string(),
                                        resource: "max_storage_bytes",
                                        current: projected_storage,
                                        limit: max_storage,
                                    }));
                                    continue;
                                }
                            }
                        }
                        pending_wal_projected =
                            pending_wal_projected.saturating_add(item.est_bytes as u64);
                        let recs: Vec<EdgeRecord> = edges
                            .iter()
                            .map(|e| EdgeRecord {
                                id: e.id.clone(),
                                src: e.src.clone(),
                                rel: e.rel.clone(),
                                dst: e.dst.clone(),
                                doc_id: e.doc_id.clone(),
                                weight: e.weight,
                                valid_from_ms: e.valid_from_ms,
                                valid_until_ms: e.valid_until_ms,
                                created_at_ms: batch_ts,
                                updated_at_ms: batch_ts,
                            })
                            .collect();
                        let count = recs.len();
                        ops.push(WalOp::UpsertEdges { edges: recs });
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: count,
                            effective_at_ms: batch_ts,
                            deduplicated: false,
                            new_id: None,
                        }));
                    }
                    WriteReqKind::DeleteEdges(edge_ids) => {
                        let count = edge_ids.len();
                        ops.push(WalOp::DeleteEdges {
                            edge_ids: edge_ids.clone(),
                        });
                        outcomes.push(Ok(PerReqCommit {
                            affected_count: count,
                            effective_at_ms: batch_ts,
                            deduplicated: false,
                            new_id: None,
                        }));
                    }
                }
            }

            (
                st.delta.latest_wal_seq + 1,
                dim,
                named_dims,
                batch_ts,
                ops,
                outcomes,
            )
        };

        // If every queued request failed validation or was an idempotent duplicate, skip remote PUT!
        if wal_ops.is_empty() {
            for (item, outcome) in requests.into_iter().zip(per_req_outcomes) {
                let res = outcome.map(|o| WriteCommitOutcome {
                    wal_seq: next_seq.saturating_sub(1),
                    affected_count: o.affected_count,
                    effective_at_ms: o.effective_at_ms,
                    deduplicated: o.deduplicated,
                    new_id: o.new_id,
                });
                let _ = item.resp_tx.send(res);
            }
            return;
        }

        // Opportunistically piggyback buffered ACT-R accesses onto this WAL batch (0 extra PUTs!).
        // Placed at index 0 so prior read accesses apply BEFORE any overwrite/delete in this batch.
        // RAII `access_guard` rolls back automatically if `append_for_generation` conflicts or fails.
        let committed_op_count = wal_ops.len() as u64;
        let access_guard = handle.begin_access_flush();
        if !access_guard.is_empty() {
            wal_ops.insert(
                0,
                WalOp::RecordAccess {
                    entries: access_guard.entries().to_vec(),
                },
            );
        }

        let batch = WalBatch {
            seq: next_seq,
            written_at_ms: batch_written_at_ms,
            ops: wal_ops,
        };

        let growth = match reserve_delta_growth(inner, &handle, &batch) {
            Ok(res) => res,
            Err(e) => {
                fail_writes(requests, e);
                return;
            }
        };
        match with_io_priority(
            IoPriority::Critical,
            append_for_generation(&inner.storage, ns, &batch, handle.generation.as_deref()),
        )
        .await
        {
            Ok((encoded_len, crc)) => {
                if let Err(e) = verify_wal_position(inner, &handle, &batch, crc).await {
                    fail_writes(requests, e);
                    return;
                }
                let (should_compact, snapshot, storage_bytes) = {
                    let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                    if st.manifest.vector_dim.is_none() {
                        st.manifest.vector_dim = expected_dim;
                    }
                    for (sp, d) in expected_named_dims {
                        st.manifest.named_vector_dims.entry(sp).or_insert(d);
                    }
                    let segs_clone = st.segments.clone();
                    let cat_clone = st.manifest.column_catalog.clone();
                    st.delta.apply_wal_batch_with_catalog(
                        &batch,
                        encoded_len,
                        crc,
                        &segs_clone,
                        Some(&cat_clone),
                    );
                    st.delta_res.absorb(growth);
                    let excess = st
                        .delta_res
                        .bytes()
                        .saturating_sub(st.delta.estimated_heap_bytes as u64);
                    st.delta_res.shrink(excess);
                    debug_assert_eq!(st.delta_res.bytes(), st.delta.estimated_heap_bytes as u64);
                    st.last_sync_ms = now_ms;
                    let total_storage = st
                        .manifest
                        .total_segment_bytes()
                        .saturating_add(st.delta.uncompacted_wal_bytes as u64);
                    (
                        should_auto_compact_inner(inner, &st.delta),
                        DirtySnapshot::from_hot_state(&st.delta, &st.segments),
                        total_storage,
                    )
                };
                // DeltaOverlay now holds the flushed accesses; commit guard so `in_flight` clears
                // with zero transient drop and zero double-counting.
                access_guard.commit();
                drop(_wguard);
                inner.scheduler.note_write(ns, snapshot);
                inner
                    .usage
                    .record_write(ns, committed_op_count, Some(storage_bytes));

                if from_group_commit {
                    inner.group_commit_batches.fetch_add(1, Ordering::Relaxed);
                    inner
                        .group_commit_coalesced_requests
                        .fetch_add(requests.len() as u64, Ordering::Relaxed);
                }

                // With the autonomous scheduler enabled it is the single owner of background
                // compaction (picking the most urgent namespace under background IO priority);
                // otherwise the legacy write-path trigger applies.
                if should_compact && !inner.cfg.scheduler.auto_compact {
                    spawn_background_compaction_inner(inner, ns);
                }

                for (item, outcome) in requests.into_iter().zip(per_req_outcomes) {
                    let res = outcome.map(|o| WriteCommitOutcome {
                        wal_seq: next_seq,
                        affected_count: o.affected_count,
                        effective_at_ms: o.effective_at_ms,
                        deduplicated: o.deduplicated,
                        new_id: o.new_id,
                    });
                    let _ = item.resp_tx.send(res);
                }
                return;
            }
            Err(KallimaError::AlreadyExists(_)) => {
                drop(growth);
                drop(access_guard);
                occ_conflict_backoff(attempt, Arc::as_ptr(inner) as usize).await;
                if let Err(e) = inner.cache.refresh_while_write_locked(&handle).await {
                    fail_writes(requests, e);
                    return;
                }
            }
            Err(e) => {
                drop(access_guard);
                fail_writes(requests, e);
                return;
            }
        }
    }

    let err_msg =
        format!("exceeded {MAX_OCC_RETRIES} conditional WAL retries for namespace '{ns}'");
    for item in requests {
        let _ = item
            .resp_tx
            .send(Err(KallimaError::ConflictExhausted(err_msg.clone())));
    }
}

/// Applies uncompacted `DeltaOverlay::access_overlays` (for segment-resident docs) and
/// live in-memory `HotNamespace::AccessBuffer` counts onto a hydrated `Document`.
#[inline]
fn overlay_access_on_doc(doc: &mut Document, delta: &DeltaOverlay, hot: Option<&HotNamespace>) {
    if !delta.upserts.contains_key(&doc.id) {
        if let Some(&(dc, lts)) = delta.access_overlays.get(&doc.id) {
            doc.access_count = doc.access_count.saturating_add(dc);
            doc.last_accessed_at_ms = Some(doc.last_accessed_at_ms.map_or(lts, |p| p.max(lts)));
        }
    }
    if let Some(h) = hot {
        if let Some((dc, lts)) = h.peek_access(&doc.id) {
            doc.access_count = doc.access_count.saturating_add(dc);
            doc.last_accessed_at_ms = Some(doc.last_accessed_at_ms.map_or(lts, |p| p.max(lts)));
        }
    }
}

fn load_effective_live_doc(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    include_vectors: bool,
    now_ms: i64,
    catalog: Option<&ColumnCatalog>,
) -> Result<Option<Document>> {
    load_effective_live_doc_projected(
        doc_id,
        segments,
        delta,
        true,
        include_vectors,
        true,
        None,
        now_ms,
        catalog,
    )
}

#[derive(Clone, Copy)]
enum LiveDocSource<'a> {
    Overlay(&'a Document),
    Segment(&'a OpenedSegment, u32),
}

/// Resolve against the same view used for ranking. An expired replacement
/// still shadows older versions, whereas a bitmap-deleted row is skipped.
fn live_doc_source<'a>(
    doc_id: &str,
    segments: &'a [ActiveSegment],
    delta: &'a DeltaOverlay,
    now_ms: i64,
    validity: ValidityScope,
) -> Option<LiveDocSource<'a>> {
    if delta.deleted_ids.contains(doc_id) {
        return None;
    }
    if let Some(d) = delta.upserts.get(doc_id) {
        return d
            .is_alive_and_valid(validity, now_ms)
            .then_some(LiveDocSource::Overlay(d));
    }
    for seg in segments.iter().rev() {
        if let Some(meta) = seg.reader.docs.get_meta(doc_id) {
            if seg.is_idx_deleted(meta.doc_idx) {
                continue;
            }
            return (meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
                && meta_matches_validity(meta, validity, now_ms))
            .then_some(LiveDocSource::Segment(&seg.reader, meta.doc_idx));
        }
    }
    None
}

impl LiveDocSource<'_> {
    #[allow(clippy::too_many_arguments)]
    fn load_projected(
        self,
        doc_id: &str,
        include_text: bool,
        include_vectors: bool,
        include_attributes: bool,
        attr_projection: Option<&HashSet<&str>>,
        now_ms: i64,
        catalog: Option<&ColumnCatalog>,
    ) -> Result<Option<Document>> {
        let doc = match self {
            Self::Overlay(d) => {
                let mut cloned = d.clone();
                if !include_text {
                    cloned.text = None;
                }
                if !include_vectors {
                    cloned.vector = None;
                    cloned.named_vectors.clear();
                }
                if !include_attributes {
                    cloned.attributes.clear();
                } else if let Some(proj) = attr_projection {
                    cloned.attributes.retain(|k, _| proj.contains(k.as_str()));
                }
                return Ok(Some(cloned));
            }
            Self::Segment(reader, _) => reader.docs.load_doc_projected_with_catalog(
                doc_id,
                include_text,
                include_vectors,
                include_attributes,
                attr_projection,
                catalog,
            )?,
        };
        Ok(doc.filter(|d| d.is_alive(now_ms)))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_effective_live_doc_projected(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    include_text: bool,
    include_vectors: bool,
    include_attributes: bool,
    attr_projection: Option<&HashSet<&str>>,
    now_ms: i64,
    catalog: Option<&ColumnCatalog>,
) -> Result<Option<Document>> {
    let Some(source) = live_doc_source(doc_id, segments, delta, now_ms, ValidityScope::All) else {
        return Ok(None);
    };
    source.load_projected(
        doc_id,
        include_text,
        include_vectors,
        include_attributes,
        attr_projection,
        now_ms,
        catalog,
    )
}

/// Leave enough of the byte guardrail for all remaining winners, even if
/// every one requires a different, uncached page of the largest size.
fn docs_gap_budget(segments: &[ActiveSegment], winners: usize, limit: u64) -> u64 {
    if limit == 0 || winners < 2 || crate::runtime::current_bypass_cache() {
        return 0;
    }
    let Some(tracker) = crate::runtime::current_guardrails() else {
        return limit;
    };
    let max = tracker.limits().max_bytes_to_read;
    if max == 0 {
        return limit;
    }
    let largest = segments
        .iter()
        .map(|s| s.reader.docs.max_text_frame_bytes())
        .max()
        .unwrap_or(0);
    let required = largest.saturating_mul(winners as u64);
    limit.min(
        max.saturating_sub(tracker.usage().bytes_read)
            .saturating_sub(required),
    )
}

/// Hydrate one bounded window in rank order. Only segment-backed winners
/// using a partial docs reader need a separate batch of text ranges.
fn load_query_winners<'a>(
    hits: &'a [FusedHit],
    segments: &'a [ActiveSegment],
    delta: &'a DeltaOverlay,
    req: &QueryRequest,
    now_ms: i64,
    catalog: &ColumnCatalog,
    gap_budget: &mut u64,
) -> Result<Vec<(&'a FusedHit, Document, Option<&'a str>)>> {
    let mut winners = Vec::with_capacity(hits.len());
    let mut batches = BTreeMap::new();
    let mut positions = Vec::new();
    // A boosted attribute can supply a snippet even when omitted from the result.
    let need_attrs = req.include_attributes || req.fulltext_options.include_snippets;
    for hit in hits {
        record_current_rows_read(1)?;
        let Some(source) = live_doc_source(&hit.doc_id, segments, delta, now_ms, req.validity)
        else {
            continue;
        };
        let deferred = match source {
            LiveDocSource::Segment(reader, row) if reader.docs.is_lazy() => Some((reader, row)),
            _ => None,
        };
        if let Some(doc) = source.load_projected(
            &hit.doc_id,
            deferred.is_none(),
            req.include_vectors,
            need_attrs,
            None,
            now_ms,
            Some(catalog),
        )? {
            if let Some((reader, row)) = deferred {
                let (_, rows) = batches
                    .entry(reader.seg_id.as_str())
                    .or_insert_with(|| (&reader.docs, Vec::new()));
                rows.push((positions.len(), row));
                positions.push(winners.len());
            }
            let tokenizer = match source {
                LiveDocSource::Segment(reader, _) if req.fulltext_options.include_snippets => {
                    reader.ft_reader.as_ref().and_then(|ft| ft.tokenizer_id())
                }
                _ => None,
            };
            winners.push((hit, doc, tokenizer));
        }
    }
    if !positions.is_empty() {
        // Only lazy rows have a slot. Delta and fully materialized hits keep
        // their original text even if remote reads finish out of rank order.
        let mut texts = vec![None; positions.len()];
        MmapDocStore::load_text_batches(batches.into_values(), &mut texts, gap_budget)?;
        for (pos, text) in positions.into_iter().zip(texts) {
            winners[pos].1.text = text;
        }
    }
    check_current_interrupt_now()?;
    Ok(winners)
}

/// Returns `true` when `seg`'s full-text index (`ft.idx`) can safely evaluate `filter` directly
/// without diverging from [`ColumnCatalog`] (`RENAME`, `DROP+ADD`, or `_overflow` keys).
fn segment_ft_filter_safe(seg: &ActiveSegment, filter: &Filter, catalog: &ColumnCatalog) -> bool {
    if catalog.is_empty() {
        return true;
    }
    let Some(kcol) = seg.reader.docs.kcol() else {
        return false;
    };
    let mut fields = Vec::new();
    filter.referenced_fields(&mut fields);
    for field in fields {
        match kcol.resolve_physical_col(field, Some(catalog)) {
            crate::storage::kcol::ResolvedPhysicalCol::Dedicated(idx) => {
                if kcol.physical_col_name(idx) != Some(field) {
                    return false;
                }
            }
            crate::storage::kcol::ResolvedPhysicalCol::Overflow(_) => {
                return false;
            }
            crate::storage::kcol::ResolvedPhysicalCol::Absent => {
                if kcol.has_physical_col_named(field) || kcol.has_overflow_column() {
                    return false;
                }
            }
        }
    }
    true
}

fn kcol_filter_bits(
    kcol: &KcolReader,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<RowBitset> {
    let mut bs = kcol.evaluate_filter_bitset_with_catalog(filter, now_ms, catalog)?;
    if let Some(valid_bs) = kcol.eval_validity_bitset(validity, now_ms) {
        bs.and_with(&valid_bs);
    }
    Ok(bs)
}

fn lazy_vector_predicate<'a>(
    seg: &'a ActiveSegment,
    newer: &'a [ActiveSegment],
    delta: &'a DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<LazyPredicate<'a>> {
    let kcol = seg.reader.docs.kcol().ok_or_else(|| {
        KallimaError::CorruptArtifact("lazy partition range requires docs.kcol".into())
    })?;
    let bs = kcol_filter_bits(kcol, filter, now_ms, validity, catalog)?;
    // Decide before masking. The ID-based predicate exposed an exact set
    // only for explicit filters or a restrictive TTL/validity window.
    if filter.is_some() || bs.count_ones() != kcol.len() {
        return Ok(LazyPredicate::Visible(mask_hidden_rows(
            seg, kcol, newer, delta, bs,
        )));
    }
    if seg.del_bitmap.is_empty() && newer.is_empty() && delta.is_empty() {
        return Ok(LazyPredicate::All);
    }
    // Without a selective predicate, check overlays only on probed rows.
    Ok(LazyPredicate::Overlay { seg, newer, delta })
}

/// Evaluates `filter` + TTL gate + bi-temporal `validity` scope on a segment, preferring
/// `docs.kcol`'s built-in inverted Bitmap & ZoneMap scalar/bi-temporal indexes and falling
/// back transparently for legacy `.kseg v1` segments.
fn evaluate_segment_filter(
    seg: &ActiveSegment,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<DocFilterSet> {
    if let Some(kcol) = seg.reader.docs.kcol() {
        let bs = kcol_filter_bits(kcol, filter, now_ms, validity, catalog)?;
        if filter.is_none() && bs.count_ones() == kcol.len() {
            return Ok(DocFilterSet::All);
        }
        let mut allow = HashSet::with_capacity(bs.count_ones());
        for idx in bs.iter_ones() {
            if !seg.is_idx_deleted(idx) {
                allow.insert(kcol.doc_id(idx).to_string());
            }
        }
        return Ok(DocFilterSet::Allow(allow));
    }
    if catalog.is_some_and(|c| !c.is_empty()) || validity != ValidityScope::All {
        return evaluate_filter_fallback(seg, filter, now_ms, validity, catalog);
    }
    match seg.reader.ft_reader.as_ref() {
        Some(ft) => ft.evaluate_filter(filter, now_ms),
        None => evaluate_filter_fallback(seg, filter, now_ms, validity, catalog),
    }
}

/// Computes the exact bitset of visible (filter-matching, alive, bi-temporally valid, non-deleted,
/// non-shadowed) row indices inside a `docs.kcol` segment — zero `HashSet<String>` allocation!
#[allow(clippy::too_many_arguments)]
fn compute_visible_kcol_bitset(
    seg: &ActiveSegment,
    kcol: &crate::storage::kcol::KcolReader,
    newer_segs: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<crate::storage::kcol::RowBitset> {
    let bs = kcol_filter_bits(kcol, filter, now_ms, validity, catalog)?;
    Ok(mask_hidden_rows(seg, kcol, newer_segs, delta, bs))
}

fn mask_hidden_rows(
    seg: &ActiveSegment,
    kcol: &KcolReader,
    newer_segs: &[ActiveSegment],
    delta: &DeltaOverlay,
    mut bs: RowBitset,
) -> RowBitset {
    if bs.is_empty() {
        return bs;
    }
    let has_del = !seg.del_bitmap.is_empty();
    let has_shadow = !delta.is_empty() || !newer_segs.is_empty();
    if has_del || has_shadow {
        let mut to_clear = Vec::new();
        for idx in bs.iter_ones() {
            if has_del && seg.is_idx_deleted(idx) {
                to_clear.push(idx as usize);
                continue;
            }
            if has_shadow {
                let id = kcol.doc_id(idx);
                if delta.is_shadowed(id)
                    || newer_segs
                        .iter()
                        .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                {
                    to_clear.push(idx as usize);
                }
            }
        }
        for idx in to_clear {
            bs.clear(idx);
        }
    }
    bs
}

#[inline]
fn meta_matches_validity(
    meta: crate::cache::doc_store::DocMetaSlot,
    validity: ValidityScope,
    now_ms: i64,
) -> bool {
    match validity.eval_at_ms(now_ms) {
        None => true,
        Some(t) => is_valid_at(meta.valid_from_ms, meta.valid_until_ms, t),
    }
}

fn count_matching_live_docs(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<usize> {
    let mut count = 0usize;

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];

        if let Some(kcol) = seg.reader.docs.kcol() {
            let bs = compute_visible_kcol_bitset(
                seg, kcol, newer_segs, delta, filter, now_ms, validity, catalog,
            )?;
            count += bs.count_ones();
            continue;
        }

        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
                && meta_matches_validity(meta, validity, now_ms)
        };

        match filter {
            None => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        count += 1;
                    }
                }
            }
            Some(_) => {
                let seg_set = evaluate_segment_filter(seg, filter, now_ms, validity, catalog)?;
                match seg_set {
                    DocFilterSet::All => {
                        for (id, meta) in seg.reader.docs.iter_meta() {
                            if is_visible(id, meta) {
                                count += 1;
                            }
                        }
                    }
                    DocFilterSet::Allow(ids) => {
                        for id in ids {
                            if let Some(meta) = seg.reader.docs.get_meta(&id) {
                                if is_visible(&id, meta) {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if doc.is_alive_and_valid(validity, now_ms)
            && filter.is_none_or(|f| f.matches_attrs(&doc.attributes))
        {
            count += 1;
        }
    }
    Ok(count)
}

// The ID vector is already live before the first projected document or
// decompression buffer is requested. Keep both guards through consumption.
struct MatchedIds {
    rows: Vec<String>,
    id_bytes: u64,
    global: MemoryReservation,
    query: crate::runtime::QueryMemoryGuard,
}

impl MatchedIds {
    fn push(&mut self, id: &str) -> Result<()> {
        check_current_interrupt(self.rows.len())?;
        let cap = self.rows.capacity();
        let next = if self.rows.len() == cap {
            cap.saturating_mul(2).max(4)
        } else {
            cap
        };
        self.id_bytes = self.id_bytes.saturating_add(id.len() as u64);
        let bytes = self
            .id_bytes
            .saturating_add(next.saturating_mul(std::mem::size_of::<String>()) as u64);
        if bytes > self.global.bytes() {
            // Amortize admission for short IDs. Keep small scans precise.
            let target = if bytes > 4096 {
                bytes.saturating_add(4095) & !4095
            } else {
                bytes
            };
            let growth = target - self.global.bytes();
            self.query.grow(growth)?;
            self.global.grow(growth)?;
        }
        if next > cap {
            self.rows.reserve_exact(next - cap);
        }
        self.rows.push(id.to_owned());
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_matching_live_ids(
    memory: &Arc<MemoryManager>,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    after_id: Option<&str>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<MatchedIds> {
    let mut ids_out = MatchedIds {
        rows: Vec::new(),
        id_bytes: 0,
        global: memory.try_reserve(MemoryPoolKind::HotReaders, 0)?,
        query: reserve_current_query_memory(0)?,
    };
    let pass_cursor = |id: &str| after_id.is_none_or(|cur| id > cur);

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];

        if let Some(kcol) = seg.reader.docs.kcol() {
            let bs = compute_visible_kcol_bitset(
                seg, kcol, newer_segs, delta, filter, now_ms, validity, catalog,
            )?;
            for row_idx in bs.iter_ones() {
                let id = kcol.doc_id(row_idx);
                if pass_cursor(id) {
                    ids_out.push(id)?;
                }
            }
            continue;
        }

        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            pass_cursor(id)
                && !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
                && meta_matches_validity(meta, validity, now_ms)
        };

        match filter {
            None => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        ids_out.push(id)?;
                    }
                }
            }
            Some(_) => {
                let seg_set = evaluate_segment_filter(seg, filter, now_ms, validity, catalog)?;
                match seg_set {
                    DocFilterSet::All => {
                        for (id, meta) in seg.reader.docs.iter_meta() {
                            if is_visible(id, meta) {
                                ids_out.push(id)?;
                            }
                        }
                    }
                    DocFilterSet::Allow(ids) => {
                        for id in ids {
                            if let Some(meta) = seg.reader.docs.get_meta(&id) {
                                if is_visible(&id, meta) {
                                    ids_out.push(&id)?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if pass_cursor(&doc.id)
            && doc.is_alive_and_valid(validity, now_ms)
            && filter.is_none_or(|f| f.matches_attrs(&doc.attributes))
        {
            ids_out.push(&doc.id)?;
        }
    }
    Ok(ids_out)
}

fn evaluate_filter_fallback(
    seg: &ActiveSegment,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<DocFilterSet> {
    let mut allow = HashSet::new();
    for (id, meta) in seg.reader.docs.iter_meta() {
        if seg.is_idx_deleted(meta.doc_idx) {
            continue;
        }
        if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
            continue;
        }
        if !meta_matches_validity(meta, validity, now_ms) {
            continue;
        }
        match filter {
            None => {
                allow.insert(id.to_string());
            }
            Some(f) => {
                if let Some(doc) = seg
                    .reader
                    .docs
                    .load_doc_projected_with_catalog(id, false, false, true, None, catalog)?
                {
                    if f.matches_doc(&doc, now_ms) {
                        allow.insert(doc.id);
                    }
                }
            }
        }
    }
    Ok(DocFilterSet::Allow(allow))
}

fn collect_pure_filter_candidates(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> Result<Vec<FusedHit>> {
    let mut rows: Vec<(i64, String)> = Vec::new();

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];

        if let Some(kcol) = seg.reader.docs.kcol() {
            let bs = compute_visible_kcol_bitset(
                seg, kcol, newer_segs, delta, filter, now_ms, validity, catalog,
            )?;
            for row_idx in bs.iter_ones() {
                let (_, updated_at_ms, _) = kcol.timestamps(row_idx);
                rows.push((updated_at_ms, kcol.doc_id(row_idx).to_string()));
            }
            continue;
        }

        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
                && meta_matches_validity(meta, validity, now_ms)
        };

        let seg_set = evaluate_segment_filter(seg, filter, now_ms, validity, catalog)?;
        match seg_set {
            DocFilterSet::All => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        rows.push((meta.updated_at_ms, id.to_string()));
                    }
                }
            }
            DocFilterSet::Allow(ids) => {
                for id in ids {
                    if let Some(meta) = seg.reader.docs.get_meta(&id) {
                        if is_visible(&id, meta) {
                            rows.push((meta.updated_at_ms, id));
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if !doc.is_alive_and_valid(validity, now_ms) {
            continue;
        }
        if filter.is_none_or(|f| f.matches_attrs(&doc.attributes)) {
            rows.push((doc.updated_at_ms, doc.id.clone()));
        }
    }

    // Pure filter mode returns most recently updated memories first.
    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(rows
        .into_iter()
        .map(|(_, doc_id)| FusedHit {
            doc_id,
            score: 1.0,
            bm25_score: None,
            vector_score: None,
            graph_score: None,
        })
        .collect())
}

#[inline]
fn is_candidate_alive_and_valid(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    now_ms: i64,
    validity: ValidityScope,
) -> bool {
    live_doc_source(doc_id, segments, delta, now_ms, validity).is_some()
}

/// Looks up `(updated_at_ms, access_count, last_accessed_at_ms, importance)` for time-decay
/// scoring, merging persisted segment / `DeltaOverlay` state with live `AccessBuffer` counts.
#[inline]
fn lookup_decay_meta(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    hot: Option<&HotNamespace>,
) -> Option<(i64, u64, Option<i64>, Option<f32>)> {
    if delta.deleted_ids.contains(doc_id) {
        return None;
    }
    let (updated_at_ms, mut access_count, mut last_accessed, importance) =
        if let Some(d) = delta.upserts.get(doc_id) {
            (
                d.updated_at_ms,
                d.access_count,
                d.last_accessed_at_ms,
                d.importance,
            )
        } else {
            let mut found = None;
            for seg in segments.iter().rev() {
                if let Some(meta) = seg.reader.docs.get_meta(doc_id) {
                    if seg.is_idx_deleted(meta.doc_idx) {
                        continue;
                    }
                    let (ac, la, imp) = seg.reader.docs.get_actr(doc_id);
                    found = Some((meta.updated_at_ms, ac, la, imp));
                    break;
                }
            }
            let (u, mut ac, mut la, imp) = found?;
            if let Some(&(dc, lts)) = delta.access_overlays.get(doc_id) {
                ac = ac.saturating_add(dc);
                la = Some(la.map_or(lts, |p| p.max(lts)));
            }
            (u, ac, la, imp)
        };
    if let Some(h) = hot {
        if let Some((dc, lts)) = h.peek_access(doc_id) {
            access_count = access_count.saturating_add(dc);
            last_accessed = Some(last_accessed.map_or(lts, |p| p.max(lts)));
        }
    }
    Some((updated_at_ms, access_count, last_accessed, importance))
}

fn push_pending_gc_dedup(
    pending_gc: &mut Vec<PendingGcObject>,
    rel_key: String,
    delete_after_ms: i64,
) {
    if !pending_gc.iter().any(|g| g.rel_key == rel_key) {
        pending_gc.push(PendingGcObject {
            rel_key,
            delete_after_ms,
        });
    }
}

#[inline]
fn estimate_doc_mem_bytes(doc: &Document) -> u64 {
    let mut bytes = 128u64 + doc.id.len() as u64;
    if let Some(ref t) = doc.text {
        bytes = bytes.saturating_add(t.len() as u64);
    }
    if let Some(ref v) = doc.vector {
        bytes = bytes.saturating_add((v.len() as u64).saturating_mul(4));
    }
    for (sp, v) in &doc.named_vectors {
        bytes = bytes.saturating_add(sp.len() as u64 + 32 + (v.len() as u64).saturating_mul(4));
    }
    for (k, v) in &doc.attributes {
        bytes = bytes.saturating_add(k.len() as u64 + estimate_attr_heap_bytes(v) as u64 + 32);
    }
    bytes
}

fn validate_named_vectors_input(doc_id: &str, named: &BTreeMap<String, Vec<f32>>) -> Result<()> {
    if named.len() > MAX_NAMED_VECTOR_SPACES {
        return Err(KallimaError::InvalidArgument(format!(
            "document '{doc_id}' defines {} named vector spaces (max {MAX_NAMED_VECTOR_SPACES})",
            named.len()
        )));
    }
    for (space, vec) in named {
        validate_vector_space_name(space)?;
        if vec.is_empty() {
            return Err(KallimaError::InvalidArgument(format!(
                "document '{doc_id}' named vector '{space}' cannot be empty"
            )));
        }
        if vec.iter().any(|f| !f.is_finite()) {
            return Err(KallimaError::InvalidArgument(format!(
                "document '{doc_id}' named vector '{space}' contains non-finite float values"
            )));
        }
    }
    Ok(())
}

/// Run before opening a namespace or reading a historical snapshot. A non-finite
/// squared norm also catches finite components that overflow f32 normalization.
fn validate_query_scores(
    vector: Option<&[f32]>,
    named: &[NamedVectorQuery],
    graph: Option<&GraphQueryOptions>,
    rrf: RrfConfig,
) -> Result<()> {
    rrf.validate()?;
    if let Some(q) = vector {
        if q.is_empty() || !crate::simd::norm_sq_f32(q).is_finite() {
            return Err(KallimaError::InvalidArgument(
                "query vector must be non-empty with finite values and finite squared norm".into(),
            ));
        }
    }
    validate_multi_vector_queries(named)?;
    if let Some(opts) = graph {
        validate_graph_query_options(opts)?;
    }
    let total_weight = f64::from(rrf.bm25_weight)
        + f64::from(rrf.vector_weight)
        + named.iter().map(|v| f64::from(v.weight)).sum::<f64>()
        + graph.map_or(0.0, |g| f64::from(g.weight));
    if total_weight > f64::from(f32::MAX) * (1.0 + f64::from(rrf.k)) {
        return Err(KallimaError::InvalidArgument(
            "combined branch weights can overflow the fused score".into(),
        ));
    }
    Ok(())
}

fn validate_multi_vector_queries(queries: &[NamedVectorQuery]) -> Result<()> {
    if queries.len() > MAX_NAMED_VECTOR_SPACES {
        return Err(KallimaError::InvalidArgument(format!(
            "multi_vectors count {} exceeds maximum {MAX_NAMED_VECTOR_SPACES}",
            queries.len()
        )));
    }
    for nv in queries {
        validate_vector_space_name(&nv.name)?;
        if nv.vector.is_empty() {
            return Err(KallimaError::InvalidArgument(format!(
                "multi_vectors query for space '{}' cannot have an empty vector",
                nv.name
            )));
        }
        if !crate::simd::norm_sq_f32(&nv.vector).is_finite() {
            return Err(KallimaError::InvalidArgument(format!(
                "multi_vectors query for space '{}' has non-finite components or squared norm",
                nv.name
            )));
        }
        if !nv.weight.is_finite() || nv.weight <= 0.0 {
            return Err(KallimaError::InvalidArgument(format!(
                "multi_vectors weight for space '{}' must be finite and > 0, got {}",
                nv.name, nv.weight
            )));
        }
    }
    Ok(())
}

fn validate_graph_query_options(opts: &GraphQueryOptions) -> Result<()> {
    if opts.hops == 0 || opts.hops > 2 {
        return Err(KallimaError::InvalidArgument(format!(
            "graph.hops must be 1 or 2, got {}",
            opts.hops
        )));
    }
    if !opts.weight.is_finite() || opts.weight <= 0.0 {
        return Err(KallimaError::InvalidArgument(format!(
            "graph.weight must be finite and > 0, got {}",
            opts.weight
        )));
    }
    if !opts.hop_decay.is_finite() || opts.hop_decay <= 0.0 || opts.hop_decay > 1.0 {
        return Err(KallimaError::InvalidArgument(format!(
            "graph.hop_decay must be finite in (0, 1], got {}",
            opts.hop_decay
        )));
    }
    if !opts.min_weight.is_finite() || opts.min_weight < 0.0 {
        return Err(KallimaError::InvalidArgument(format!(
            "graph.min_weight must be finite and >= 0, got {}",
            opts.min_weight
        )));
    }
    if opts.max_expanded_docs == 0 || opts.max_expanded_docs > MAX_GRAPH_EXPANDED_DOCS {
        return Err(KallimaError::InvalidArgument(format!(
            "graph.max_expanded_docs must be in 1..={MAX_GRAPH_EXPANDED_DOCS}, got {}",
            opts.max_expanded_docs
        )));
    }
    Ok(())
}

fn doc_matches_filter_and_validity(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
    validity: ValidityScope,
    catalog: Option<&ColumnCatalog>,
) -> bool {
    let Some(source) = live_doc_source(doc_id, segments, delta, now_ms, validity) else {
        return false;
    };
    let Some(f) = filter else {
        return true;
    };
    match source {
        LiveDocSource::Overlay(d) => f.matches_doc(d, now_ms),
        LiveDocSource::Segment(reader, _) => reader
            .docs
            .load_doc_projected_with_catalog(doc_id, false, false, true, None, catalog)
            .ok()
            .flatten()
            .is_some_and(|doc| f.matches_doc(&doc, now_ms)),
    }
}

/// 1–2 hop bi-temporal CSR graph expansion over `[DeltaOverlay, newest_seg..oldest_seg]`.
/// Enforces exact LWW edge resolution (honoring delta upserts/deletes and minor-compaction
/// LSM edge tombstones), cycle-safe bounded expansion (`<= MAX_GRAPH_EXPANDED_DOCS`), and
/// supports both entity-entity evidence edges (`doc_id = Some(...)`) and doc-to-doc links.
fn expand_graph_over_state(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    opts: &GraphQueryOptions,
    extra_seeds: &[String],
    validity: ValidityScope,
    now_ms: i64,
    eligible: impl Fn(&str) -> bool,
) -> (Vec<ExpandedEntity>, Vec<GraphHit>, Vec<EdgeRecord>) {
    let hops = opts.hops.clamp(1, 2);
    let hop_decay = if opts.hop_decay.is_finite() && opts.hop_decay > 0.0 {
        opts.hop_decay.min(1.0)
    } else {
        0.5
    };
    let min_weight = if opts.min_weight.is_finite() && opts.min_weight > 0.0 {
        opts.min_weight
    } else {
        0.0
    };
    let max_docs = opts.max_expanded_docs.clamp(1, MAX_GRAPH_EXPANDED_DOCS);
    let rel_filter: Option<HashSet<&str>> = if opts.relations.is_empty() {
        None
    } else {
        Some(opts.relations.iter().map(String::as_str).collect())
    };

    let mut seed_set: HashSet<String> = HashSet::new();
    let mut frontier: Vec<(String, f32)> = Vec::new();
    for s in opts.seed_entities.iter().chain(extra_seeds.iter()) {
        if !s.is_empty() && seed_set.insert(s.clone()) {
            frontier.push((s.clone(), 1.0));
        }
    }
    if frontier.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Only build per-segment live edge-ID shadowing sets when >= 2 LSM segments hold `edges.kcol`
    // so an edge updated with different `(src, dst)` in a newer L0 segment shadows older copies.
    let segs_with_edges = segments.iter().filter(|s| s.reader.edges.is_some()).count();
    let seg_live_edge_ids: Vec<Option<HashSet<String>>> = if segs_with_edges > 1 {
        segments
            .iter()
            .map(|s| {
                s.reader
                    .edges
                    .as_ref()
                    .map(|er| er.all_edges().into_iter().map(|e| e.id).collect())
            })
            .collect()
    } else {
        vec![None; segments.len()]
    };

    let mut best_entity: HashMap<String, (f32, u8)> = HashMap::new();
    for (s, _) in &frontier {
        best_entity.insert(s.clone(), (1.0, 0));
    }
    let mut doc_scores: HashMap<String, (f32, u8)> = HashMap::new();
    let mut traversed_edges: BTreeMap<String, EdgeRecord> = BTreeMap::new();
    let max_frontier_nodes = max_docs.saturating_mul(4).max(256);

    for hop in 1..=hops {
        let decay = if hop == 1 { 1.0 } else { hop_decay };
        let mut next_frontier_map: HashMap<String, f32> = HashMap::new();

        for (node, node_score) in &frontier {
            let mut adj: Vec<(EdgeRecord, String)> = Vec::new();
            let mut seen_eids_for_node: HashSet<String> = HashSet::new();

            // 1. Newest layer: uncompacted DeltaOverlay edges.
            for edge in delta.upserted_edges.values() {
                if edge.weight < min_weight {
                    continue;
                }
                if !rel_filter
                    .as_ref()
                    .is_none_or(|rf| rf.contains(edge.rel.as_str()))
                {
                    continue;
                }
                if !edge.is_valid_in(validity, now_ms) {
                    continue;
                }
                let matches_out = matches!(
                    opts.direction,
                    GraphDirection::Outgoing | GraphDirection::Both
                ) && edge.src == *node;
                let matches_in = matches!(
                    opts.direction,
                    GraphDirection::Incoming | GraphDirection::Both
                ) && edge.dst == *node;
                if matches_out && seen_eids_for_node.insert(edge.id.clone()) {
                    adj.push((edge.clone(), edge.dst.clone()));
                } else if matches_in && seen_eids_for_node.insert(edge.id.clone()) {
                    adj.push((edge.clone(), edge.src.clone()));
                }
            }

            // 2. Persisted LSM segments (newest -> oldest) via O(log V + deg) mmap CSR.
            for (seg_idx, seg) in segments.iter().enumerate().rev() {
                let Some(ref er) = seg.reader.edges else {
                    continue;
                };
                let Some(ent_id) = er.entity_id(node) else {
                    continue;
                };
                let is_shadowed = |eid: &str| -> bool {
                    if delta.deleted_edge_ids.contains(eid)
                        || delta.upserted_edges.contains_key(eid)
                    {
                        return true;
                    }
                    for newer_idx in (seg_idx + 1)..segments.len() {
                        if let Some(ref newer_er) = segments[newer_idx].reader.edges {
                            if newer_er.is_tombstoned(eid) {
                                return true;
                            }
                            if let Some(ref live_set) = seg_live_edge_ids[newer_idx] {
                                if live_set.contains(eid) {
                                    return true;
                                }
                            }
                        }
                    }
                    false
                };

                if matches!(
                    opts.direction,
                    GraphDirection::Outgoing | GraphDirection::Both
                ) {
                    for edge_idx in er.outgoing_edges(ent_id) {
                        let Some(edge) = er.edge_record(edge_idx) else {
                            continue;
                        };
                        if edge.weight < min_weight
                            || is_shadowed(&edge.id)
                            || !seen_eids_for_node.insert(edge.id.clone())
                        {
                            continue;
                        }
                        if !rel_filter
                            .as_ref()
                            .is_none_or(|rf| rf.contains(edge.rel.as_str()))
                        {
                            continue;
                        }
                        if !edge.is_valid_in(validity, now_ms) {
                            continue;
                        }
                        let neighbor = edge.dst.clone();
                        adj.push((edge, neighbor));
                    }
                }
                if matches!(
                    opts.direction,
                    GraphDirection::Incoming | GraphDirection::Both
                ) {
                    for edge_idx in er.incoming_edges(ent_id) {
                        let Some(edge) = er.edge_record(edge_idx) else {
                            continue;
                        };
                        if edge.weight < min_weight
                            || is_shadowed(&edge.id)
                            || !seen_eids_for_node.insert(edge.id.clone())
                        {
                            continue;
                        }
                        if !rel_filter
                            .as_ref()
                            .is_none_or(|rf| rf.contains(edge.rel.as_str()))
                        {
                            continue;
                        }
                        if !edge.is_valid_in(validity, now_ms) {
                            continue;
                        }
                        let neighbor = edge.src.clone();
                        adj.push((edge, neighbor));
                    }
                }
            }

            for (edge, neighbor) in adj {
                let edge_score = (*node_score) * edge.weight.max(0.0) * decay;
                if !edge_score.is_finite() || edge_score <= 0.0 {
                    continue;
                }
                if traversed_edges.len() < 1024 {
                    traversed_edges
                        .entry(edge.id.clone())
                        .or_insert_with(|| edge.clone());
                }
                // Update entity best score (skipping overwriting hop-0 seeds' hop depth).
                if !seed_set.contains(&neighbor) {
                    best_entity
                        .entry(neighbor.clone())
                        .and_modify(|(sc, h)| {
                            if edge_score > *sc {
                                *sc = edge_score;
                                *h = hop;
                            }
                        })
                        .or_insert((edge_score, hop));
                    if hop < hops {
                        next_frontier_map
                            .entry(neighbor.clone())
                            .and_modify(|sc| {
                                if edge_score > *sc {
                                    *sc = edge_score;
                                }
                            })
                            .or_insert(edge_score);
                    }
                }
                // Credit evidence document (or reached neighbor directly in doc-to-doc graph mode).
                let target_doc_id = edge.doc_id.as_deref().unwrap_or(neighbor.as_str());
                doc_scores
                    .entry(target_doc_id.to_string())
                    .and_modify(|(sc, h)| {
                        if edge_score > *sc {
                            *sc = edge_score;
                            *h = (*h).min(hop);
                        }
                    })
                    .or_insert((edge_score, hop));
            }
        }

        let mut next_vec: Vec<(String, f32)> = next_frontier_map.into_iter().collect();
        next_vec.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        next_vec.truncate(max_frontier_nodes);
        frontier = next_vec;
        if frontier.is_empty() {
            break;
        }
    }

    let mut entities: Vec<ExpandedEntity> = best_entity
        .into_iter()
        .filter(|(_, (_, h))| *h >= 1)
        .map(|(entity, (score, hops))| ExpandedEntity {
            entity,
            score,
            hops,
        })
        .collect();
    entities.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.hops.cmp(&b.hops))
            .then_with(|| a.entity.cmp(&b.entity))
    });
    entities.truncate(max_docs);

    let mut doc_hits: Vec<GraphHit> = doc_scores
        .into_iter()
        .map(|(doc_id, (score, hops))| GraphHit {
            doc_id,
            score,
            hops,
        })
        .collect();
    doc_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.hops.cmp(&b.hops))
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    // Stop checking lower-ranked evidence as soon as we have enough visible documents.
    let doc_hits = doc_hits
        .into_iter()
        .filter(|hit| eligible(&hit.doc_id))
        .take(max_docs)
        .collect();
    (entities, doc_hits, traversed_edges.into_values().collect())
}

/// Zero-remote-IO index oracle over locally loaded Hot (`Arc<OpenedSegment>`) or Warm (`KcolReader`)
/// segments so [`PhysicalPlanner`] combines exact Bitmap/ZoneMap counts with HLL/MCV footer stats.
enum KcolSegmentOracle {
    None,
    Hot(Vec<Arc<OpenedSegment>>, ColumnCatalog),
    Warm(Vec<KcolReader>, ColumnCatalog),
}

impl KcolSegmentOracle {
    fn sum_kcol<F>(&self, mut f: F) -> Option<u64>
    where
        F: FnMut(&KcolReader, &ColumnCatalog) -> Option<u64>,
    {
        match self {
            Self::None => None,
            Self::Hot(segs, catalog) => {
                if segs.is_empty() {
                    return None;
                }
                let mut total = 0u64;
                for seg in segs {
                    let kcol = seg.docs.kcol()?;
                    total = total.saturating_add(f(kcol, catalog)?);
                }
                Some(total)
            }
            Self::Warm(kcols, catalog) => {
                if kcols.is_empty() {
                    return None;
                }
                let mut total = 0u64;
                for kcol in kcols {
                    total = total.saturating_add(f(kcol, catalog)?);
                }
                Some(total)
            }
        }
    }
}

impl ExactStatsOracle for KcolSegmentOracle {
    fn exact_eq_count(&self, field: &str, value: &ScalarValue) -> Option<u64> {
        let ScalarValue::Utf8(target) = value else {
            return None;
        };
        self.sum_kcol(|k, cat| k.exact_bitmap_eq_count_with_catalog(field, target, Some(cat)))
    }

    fn exact_contains_count(&self, field: &str, value: &str) -> Option<u64> {
        self.sum_kcol(|k, cat| k.exact_bitmap_contains_count_with_catalog(field, value, Some(cat)))
    }

    fn zonemap_range_rows(
        &self,
        field: &str,
        lo: Option<(f64, bool)>,
        hi: Option<(f64, bool)>,
    ) -> Option<u64> {
        self.sum_kcol(|k, cat| k.zonemap_surviving_rows_with_catalog(field, lo, hi, Some(cat)))
    }
}

#[cfg(test)]
mod lazy_vector_tests {
    use super::*;
    use crate::storage::del_bitmap::DeletionBitmap;
    use crate::storage::kcol::write_kcol;

    fn segment(dir: &std::path::Path, docs: &[Document]) -> Result<ActiveSegment> {
        write_kcol(docs, &dir.join(DOCS_KCOL_FILE))?;
        Ok(ActiveSegment {
            reader: Arc::new(OpenedSegment {
                seg_id: "test".into(),
                seg_dir: dir.to_owned(),
                docs: MmapDocStore::open(dir)?,
                ft_reader: None,
                ft_is_lazy: false,
                vec_reader: None,
                lazy_rabitq: None,
                named_vec_readers: BTreeMap::new(),
                named_lazy_rabitq: BTreeMap::new(),
                edges: None,
                has_remote_ft: false,
                has_remote_vec: false,
                has_remote_lossless_vec: false,
                has_remote_edges: false,
                remote_named_vec_spaces: BTreeSet::new(),
                remote_named_lossless_spaces: BTreeSet::new(),
            }),
            del_gen: 0,
            del_bitmap: Arc::new(DeletionBitmap::new()),
        })
    }

    #[test]
    fn lazy_rows_match_id_predicate_and_preserve_filtered_probe_policy() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut docs: Vec<_> = (0..9)
            .map(|i| Document {
                id: format!("d{i}"),
                attributes: BTreeMap::from([("keep".into(), AttrValue::Bool(i != 7))]),
                ..Document::default()
            })
            .collect();
        docs[4].expires_at_ms = Some(20);
        docs[5].valid_from_ms = Some(25);
        docs[6].valid_until_ms = Some(20);
        let mut seg = segment(&dir.path().join("base"), &docs)?;
        let newer = [segment(&dir.path().join("new"), &docs[1..2])?];
        let mut wal = DeltaOverlay::new(0);
        wal.deleted_ids.insert(docs[2].id.clone());
        wal.upserts.insert(docs[3].id.clone(), docs[3].clone());
        let filter = Filter::Eq {
            field: "keep".into(),
            value: AttrValue::Bool(true),
        };
        let empty = DeltaOverlay::new(0);
        assert!(matches!(
            lazy_vector_predicate(&seg, &[], &empty, None, 10, ValidityScope::All, None)?,
            LazyPredicate::All
        ));
        Arc::make_mut(&mut seg.del_bitmap).insert(0);
        let kcol = seg.reader.docs.kcol().unwrap();
        for (later, delta) in [(&[][..], &empty), (&newer[..], &wal)] {
            for (now, scope) in [
                (10, ValidityScope::All),
                (10, ValidityScope::Current),
                (20, ValidityScope::All),
                (20, ValidityScope::AtMs(25)),
            ] {
                for scalar in [None, Some(&filter)] {
                    let base = evaluate_segment_filter(&seg, scalar, now, scope, None)?;
                    let old = SegmentPlusDeltaPredicate::new(&base, &seg, later, delta);
                    let new = lazy_vector_predicate(&seg, later, delta, scalar, now, scope, None)?;
                    assert_eq!(
                        matches!(new, LazyPredicate::Visible(_)),
                        old.exact_allow_set().is_some()
                    );
                    for (row, doc) in docs.iter().enumerate() {
                        assert_eq!(
                            new.allows(kcol, row as u32),
                            old.allows(&doc.id),
                            "row {row}, now {now}, scope {scope:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
