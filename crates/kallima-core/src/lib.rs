//! Kallima Core — Embedded, Object-Storage-Native Hybrid Search & Agent Memory Engine.
//!
//! Strict 5-layer embedded architecture (modeled after SlateDB / LanceDB Embedded / Vortex / Chroma `wal3`):
//! - Layer 0 (`clock`, `config`, `error`, `types`): Pure domain contracts & deterministic clock.
//! - Layer 1 (`storage`): `object_store` abstraction, numbered immutable Manifest CAS, Conditional Put WAL, `.kseg`.
//! - Layer 2 (`index`): Pluggable `FullTextBackend` / `VectorBackend` SPI & `EngineRegistry`.
//! - Layer 3 (`cache`): Single-Flight, Hot Handle LRU, Local Disk LRU, zero-copy `MmapDocStore` & `DeltaOverlay`.
//! - Layer 4 (`query`, `compact`, `engine`): RRF + Time-Decay + TTL hybrid pipeline, bounded `Compactor`, and `KallimaEngine`.

// Library code must never panic on a normal path (AGENTS.md §4): errors are mapped to
// `KallimaError`. Tests may unwrap freely.
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

pub mod cache;
pub mod clock;
pub mod compact;
pub mod config;
pub mod engine;
pub mod error;
pub mod governance;
pub mod index;
pub mod observability;
pub mod query;
pub mod runtime;
pub mod schema;
pub mod simd;
pub mod storage;
pub mod types;

pub use compact::{CompactionReport, MaintenanceScheduler, OrphanSweepReport, SchedulerStats};
pub use config::{
    CacheConfig, CompactionConfig, EngineConfig, IoConfig, ObservabilityConfig, RuntimeConfig,
    SchedulerConfig, StorageConfig, WriteConfig,
};
pub use engine::{
    AggregateGroup, AggregateRequest, AggregateResponse, BranchReport, ConsistencyLevel,
    EngineMetrics, KallimaEngine, QueryRequest, QueryResponse, ScanRequest, ScanResponse,
    ScoredDoc, UpsertDoc, WriteResult,
};
pub use error::{ErrorKind, KallimaError, Result};
pub use governance::{
    NamespaceInspect, NamespaceQuota, NamespaceUsageSnapshot, SegmentInspect, UsageSink,
    VerifyIssue, VerifyOptions, VerifyReport,
};
pub use observability::{HeatmapSnapshot, LogHistogram, QueryProfile, RollingHeatmap};
pub use runtime::{
    CancellationToken, ContainerLimits, ExecutionContext, ExecutorStats, MemoryManager,
    MemoryPoolKind, MemoryPoolStats, MemoryReservation, MemoryStats, RuntimeExecutor,
};
pub use schema::{
    FieldSpec, FieldType, NamespaceSchema, PinnedSnapshot, SchemaMode, SnapshotInfo, SnapshotRef,
    WriteCondition,
};
pub use types::{
    AttrValue, DistanceMetric, Document, Filter, FullTextOptions, PatchDoc, PatchTtl,
    TextMatchMode, DEFAULT_TOKENIZER_ID, TOKENIZER_BILINGUAL_BIGRAM, TOKENIZER_EN_STEM,
    TOKENIZER_JIEBA,
};
