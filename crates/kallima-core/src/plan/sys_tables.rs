//! Read-Only System Introspection Virtual Tables (`__sys_*`, Slice 13).
//!
//! Modeled after ClickHouse `system.*` and DuckDB `duckdb_*()` table functions:
//! exposes internal engine telemetry as standard typed [`ColumnBatch`] tables queryable
//! through Slice 12 [`crate::plan::LogicalPlan`] / [`crate::plan::Expr`] (`Filter`, `ORDER BY`,
//! `GROUP BY` + `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`, `Project`, `Limit`) and zero-copy
//! Apache Arrow C Stream / Polars / DuckDB export.

use crate::cache::{CacheStatus, NamespaceCacheSnapshot, SegmentCacheSnapshot};
use crate::dtype::{DType, ScalarValue};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::governance::UsageIntrospectionRow;
use crate::observability::{HeatmapSnapshot, QueryProfile};
use crate::plan::batch::{ColumnBatch, ColumnVector};
use crate::runtime::MemoryStats;

/// Canonical list of all supported read-only system introspection virtual tables.
pub const SYS_TABLE_NAMES: [&str; 6] = [
    "__sys_namespaces",
    "__sys_segments",
    "__sys_memory_pools",
    "__sys_slow_queries",
    "__sys_usage",
    "__sys_heatmap",
];

/// Returns `true` when `name` refers to the reserved `__sys_*` virtual table namespace.
#[inline]
pub fn is_sys_table_name(name: &str) -> bool {
    name.starts_with("__sys_")
}

/// Rejects any mutating DDL/DML call targeting a read-only `__sys_*` virtual table.
#[inline]
pub fn reject_sys_table_mutation(name: &str, op: &str) -> Result<()> {
    if is_sys_table_name(name) {
        return Err(KallimaError::InvalidArgument(format!(
            "cannot {op} on read-only system virtual table '{name}'"
        )));
    }
    Ok(())
}

/// Enumerated read-only system introspection virtual tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SysTableKind {
    Namespaces,
    Segments,
    MemoryPools,
    SlowQueries,
    Usage,
    Heatmap,
}

impl SysTableKind {
    /// Parses a virtual table name, returning a DuckDB-style `"Did you mean '...'?"` error on typo.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "__sys_namespaces" => Ok(Self::Namespaces),
            "__sys_segments" => Ok(Self::Segments),
            "__sys_memory_pools" => Ok(Self::MemoryPools),
            "__sys_slow_queries" => Ok(Self::SlowQueries),
            "__sys_usage" => Ok(Self::Usage),
            "__sys_heatmap" => Ok(Self::Heatmap),
            other => {
                let hint = format_did_you_mean(other, SYS_TABLE_NAMES);
                Err(KallimaError::InvalidArgument(format!(
                    "unknown system virtual table '{other}'{hint}"
                )))
            }
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Namespaces => "__sys_namespaces",
            Self::Segments => "__sys_segments",
            Self::MemoryPools => "__sys_memory_pools",
            Self::SlowQueries => "__sys_slow_queries",
            Self::Usage => "__sys_usage",
            Self::Heatmap => "__sys_heatmap",
        }
    }

    /// Fixed relational schema for Stage 1 [`crate::plan::Binder`] column & type validation.
    pub fn schema(self) -> Vec<(String, DType)> {
        match self {
            Self::Namespaces => vec![
                ("namespace".into(), DType::Utf8),
                ("state".into(), DType::Utf8),
                ("pinned".into(), DType::Bool),
                ("epoch".into(), DType::U64),
                ("live_docs".into(), DType::U64),
                ("segment_count".into(), DType::U64),
                ("segment_bytes".into(), DType::U64),
                ("delta_bytes".into(), DType::U64),
                ("uncompacted_wals".into(), DType::U64),
                ("disk_cache_bytes".into(), DType::U64),
                ("last_access_ms".into(), DType::I64),
            ],
            Self::Segments => vec![
                ("namespace".into(), DType::Utf8),
                ("seg_id".into(), DType::Utf8),
                ("level".into(), DType::U64),
                ("fulltext_engine".into(), DType::Utf8),
                ("vector_engine".into(), DType::Utf8),
                ("tokenizer_id".into(), DType::Utf8),
                ("kcol_edition".into(), DType::U64),
                ("size_bytes".into(), DType::U64),
                ("doc_count".into(), DType::U64),
                ("live_docs".into(), DType::U64),
                ("del_gen".into(), DType::U64),
                ("tombstones".into(), DType::U64),
                ("cache_state".into(), DType::Utf8),
            ],
            Self::MemoryPools => vec![
                ("pool".into(), DType::Utf8),
                ("budget_bytes".into(), DType::U64),
                ("current_bytes".into(), DType::U64),
                ("peak_bytes".into(), DType::U64),
                ("reservations".into(), DType::U64),
                ("evictions_triggered".into(), DType::U64),
                ("bytes_evicted".into(), DType::U64),
                ("rejections".into(), DType::U64),
            ],
            Self::SlowQueries => vec![
                ("trace_id".into(), DType::Utf8),
                ("namespace".into(), DType::Utf8),
                ("timestamp_ms".into(), DType::I64),
                ("cache_status".into(), DType::Utf8),
                ("result_count".into(), DType::U64),
                ("total_us".into(), DType::U64),
                ("query_phase_us".into(), DType::U64),
                ("fetch_phase_us".into(), DType::U64),
                ("manifest_us".into(), DType::U64),
                ("wal_replay_us".into(), DType::U64),
                ("filter_us".into(), DType::U64),
                ("bm25_us".into(), DType::U64),
                ("vec_coarse_us".into(), DType::U64),
                ("vec_part_io_us".into(), DType::U64),
                ("vec_fastscan_us".into(), DType::U64),
                ("rrf_decay_us".into(), DType::U64),
                ("rerank_io_us".into(), DType::U64),
                ("rerank_cpu_us".into(), DType::U64),
                ("doc_hydrate_us".into(), DType::U64),
                ("snippet_us".into(), DType::U64),
                ("io_queue_wait_us".into(), DType::U64),
                ("cpu_queue_wait_us".into(), DType::U64),
                ("range_gets".into(), DType::U64),
                ("bytes_downloaded".into(), DType::U64),
                ("peak_mem_bytes".into(), DType::U64),
            ],
            Self::Usage => vec![
                ("namespace".into(), DType::Utf8),
                ("read_queries".into(), DType::U64),
                ("write_ops".into(), DType::U64),
                ("rows_scanned".into(), DType::U64),
                ("storage_bytes".into(), DType::U64),
                ("oss_egress_bytes".into(), DType::U64),
                ("hot_hits".into(), DType::U64),
                ("warm_hits".into(), DType::U64),
                ("cold_hits".into(), DType::U64),
                ("current_qps".into(), DType::U64),
                ("egress_last_min_bytes".into(), DType::U64),
                ("quota_max_docs".into(), DType::U64),
                ("quota_max_storage_bytes".into(), DType::U64),
                ("quota_max_qps".into(), DType::U64),
                ("quota_max_egress_bytes_per_min".into(), DType::U64),
                ("storage_utilization_pct".into(), DType::F64),
            ],
            Self::Heatmap => vec![
                ("metric".into(), DType::Utf8),
                ("slot_index".into(), DType::U64),
                ("slot_start_ms".into(), DType::I64),
                ("bucket_index".into(), DType::U64),
                ("bucket_le_us".into(), DType::U64),
                ("count".into(), DType::U64),
                ("slot_total_count".into(), DType::U64),
                ("metric_p99_us".into(), DType::U64),
            ],
        }
    }
}

/// Builds `__sys_namespaces` (`namespace`, `state`, `pinned`, `epoch`, `live_docs`,
/// `segment_count`, `segment_bytes`, `delta_bytes`, `uncompacted_wals`, `disk_cache_bytes`, `last_access_ms`).
pub fn build_sys_namespaces_batch(rows: &[NamespaceCacheSnapshot]) -> Result<ColumnBatch> {
    let n = rows.len();
    let mut c_ns = Vec::with_capacity(n);
    let mut c_state = Vec::with_capacity(n);
    let mut c_pinned = Vec::with_capacity(n);
    let mut c_epoch = Vec::with_capacity(n);
    let mut c_live = Vec::with_capacity(n);
    let mut c_segs = Vec::with_capacity(n);
    let mut c_seg_bytes = Vec::with_capacity(n);
    let mut c_delta_bytes = Vec::with_capacity(n);
    let mut c_wals = Vec::with_capacity(n);
    let mut c_disk = Vec::with_capacity(n);
    let mut c_last_ms = Vec::with_capacity(n);

    for r in rows {
        c_ns.push(ScalarValue::Utf8(r.namespace.clone()));
        c_state.push(ScalarValue::Utf8(r.state.to_string()));
        c_pinned.push(ScalarValue::Bool(r.pinned));
        c_epoch.push(ScalarValue::U64(r.epoch));
        c_live.push(ScalarValue::U64(r.live_docs));
        c_segs.push(ScalarValue::U64(r.segment_count));
        c_seg_bytes.push(ScalarValue::U64(r.segment_bytes));
        c_delta_bytes.push(ScalarValue::U64(r.delta_bytes));
        c_wals.push(ScalarValue::U64(r.uncompacted_wals));
        c_disk.push(ScalarValue::U64(r.disk_cache_bytes));
        c_last_ms.push(ScalarValue::I64(r.last_access_ms));
    }

    let schema = vec![
        ("namespace".into(), DType::Utf8),
        ("state".into(), DType::Utf8),
        ("pinned".into(), DType::Bool),
        ("epoch".into(), DType::U64),
        ("live_docs".into(), DType::U64),
        ("segment_count".into(), DType::U64),
        ("segment_bytes".into(), DType::U64),
        ("delta_bytes".into(), DType::U64),
        ("uncompacted_wals".into(), DType::U64),
        ("disk_cache_bytes".into(), DType::U64),
        ("last_access_ms".into(), DType::I64),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_ns),
        ColumnVector::from_scalars(&DType::Utf8, &c_state),
        ColumnVector::from_scalars(&DType::Bool, &c_pinned),
        ColumnVector::from_scalars(&DType::U64, &c_epoch),
        ColumnVector::from_scalars(&DType::U64, &c_live),
        ColumnVector::from_scalars(&DType::U64, &c_segs),
        ColumnVector::from_scalars(&DType::U64, &c_seg_bytes),
        ColumnVector::from_scalars(&DType::U64, &c_delta_bytes),
        ColumnVector::from_scalars(&DType::U64, &c_wals),
        ColumnVector::from_scalars(&DType::U64, &c_disk),
        ColumnVector::from_scalars(&DType::I64, &c_last_ms),
    ];
    ColumnBatch::new(schema, columns)
}

/// Builds `__sys_segments` (`namespace`, `seg_id`, `level`, `fulltext_engine`, `vector_engine`,
/// `tokenizer_id`, `kcol_edition`, `size_bytes`, `doc_count`, `live_docs`, `del_gen`, `tombstones`, `cache_state`).
pub fn build_sys_segments_batch(rows: &[SegmentCacheSnapshot]) -> Result<ColumnBatch> {
    let n = rows.len();
    let mut c_ns = Vec::with_capacity(n);
    let mut c_seg = Vec::with_capacity(n);
    let mut c_level = Vec::with_capacity(n);
    let mut c_ft = Vec::with_capacity(n);
    let mut c_vec = Vec::with_capacity(n);
    let mut c_tok = Vec::with_capacity(n);
    let mut c_kcol = Vec::with_capacity(n);
    let mut c_sz = Vec::with_capacity(n);
    let mut c_docs = Vec::with_capacity(n);
    let mut c_live = Vec::with_capacity(n);
    let mut c_del = Vec::with_capacity(n);
    let mut c_tomb = Vec::with_capacity(n);
    let mut c_cache = Vec::with_capacity(n);

    for r in rows {
        c_ns.push(ScalarValue::Utf8(r.namespace.clone()));
        c_seg.push(ScalarValue::Utf8(r.seg_id.clone()));
        c_level.push(ScalarValue::U64(r.level));
        c_ft.push(ScalarValue::Utf8(r.fulltext_engine.clone()));
        c_vec.push(ScalarValue::Utf8(r.vector_engine.clone()));
        c_tok.push(ScalarValue::Utf8(r.tokenizer_id.clone()));
        c_kcol.push(ScalarValue::U64(r.kcol_edition));
        c_sz.push(ScalarValue::U64(r.size_bytes));
        c_docs.push(ScalarValue::U64(r.doc_count));
        c_live.push(ScalarValue::U64(r.live_docs));
        c_del.push(ScalarValue::U64(r.del_gen));
        c_tomb.push(ScalarValue::U64(r.tombstones));
        c_cache.push(ScalarValue::Utf8(r.cache_state.clone()));
    }

    let schema = vec![
        ("namespace".into(), DType::Utf8),
        ("seg_id".into(), DType::Utf8),
        ("level".into(), DType::U64),
        ("fulltext_engine".into(), DType::Utf8),
        ("vector_engine".into(), DType::Utf8),
        ("tokenizer_id".into(), DType::Utf8),
        ("kcol_edition".into(), DType::U64),
        ("size_bytes".into(), DType::U64),
        ("doc_count".into(), DType::U64),
        ("live_docs".into(), DType::U64),
        ("del_gen".into(), DType::U64),
        ("tombstones".into(), DType::U64),
        ("cache_state".into(), DType::Utf8),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_ns),
        ColumnVector::from_scalars(&DType::Utf8, &c_seg),
        ColumnVector::from_scalars(&DType::U64, &c_level),
        ColumnVector::from_scalars(&DType::Utf8, &c_ft),
        ColumnVector::from_scalars(&DType::Utf8, &c_vec),
        ColumnVector::from_scalars(&DType::Utf8, &c_tok),
        ColumnVector::from_scalars(&DType::U64, &c_kcol),
        ColumnVector::from_scalars(&DType::U64, &c_sz),
        ColumnVector::from_scalars(&DType::U64, &c_docs),
        ColumnVector::from_scalars(&DType::U64, &c_live),
        ColumnVector::from_scalars(&DType::U64, &c_del),
        ColumnVector::from_scalars(&DType::U64, &c_tomb),
        ColumnVector::from_scalars(&DType::Utf8, &c_cache),
    ];
    ColumnBatch::new(schema, columns)
}

/// Builds `__sys_memory_pools` (`pool`, `budget_bytes`, `current_bytes`, `peak_bytes`,
/// `reservations`, `evictions_triggered`, `bytes_evicted`, `rejections`).
pub fn build_sys_memory_pools_batch(stats: &MemoryStats) -> Result<ColumnBatch> {
    let n = stats.pools.len();
    let mut c_pool = Vec::with_capacity(n);
    let mut c_budget = Vec::with_capacity(n);
    let mut c_cur = Vec::with_capacity(n);
    let mut c_peak = Vec::with_capacity(n);
    let mut c_res = Vec::with_capacity(n);
    let mut c_evict = Vec::with_capacity(n);
    let mut c_evict_b = Vec::with_capacity(n);
    let mut c_rej = Vec::with_capacity(n);

    for p in &stats.pools {
        c_pool.push(ScalarValue::Utf8(p.pool.clone()));
        c_budget.push(ScalarValue::U64(stats.budget_bytes));
        c_cur.push(ScalarValue::U64(p.current_bytes));
        c_peak.push(ScalarValue::U64(p.peak_bytes));
        c_res.push(ScalarValue::U64(p.reservations));
        c_evict.push(ScalarValue::U64(p.evictions_triggered));
        c_evict_b.push(ScalarValue::U64(p.bytes_evicted));
        c_rej.push(ScalarValue::U64(p.rejections));
    }

    let schema = vec![
        ("pool".into(), DType::Utf8),
        ("budget_bytes".into(), DType::U64),
        ("current_bytes".into(), DType::U64),
        ("peak_bytes".into(), DType::U64),
        ("reservations".into(), DType::U64),
        ("evictions_triggered".into(), DType::U64),
        ("bytes_evicted".into(), DType::U64),
        ("rejections".into(), DType::U64),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_pool),
        ColumnVector::from_scalars(&DType::U64, &c_budget),
        ColumnVector::from_scalars(&DType::U64, &c_cur),
        ColumnVector::from_scalars(&DType::U64, &c_peak),
        ColumnVector::from_scalars(&DType::U64, &c_res),
        ColumnVector::from_scalars(&DType::U64, &c_evict),
        ColumnVector::from_scalars(&DType::U64, &c_evict_b),
        ColumnVector::from_scalars(&DType::U64, &c_rej),
    ];
    ColumnBatch::new(schema, columns)
}

/// Builds `__sys_slow_queries` from the engine's bounded `SlowQueryRing`.
pub fn build_sys_slow_queries_batch(profiles: &[QueryProfile]) -> Result<ColumnBatch> {
    let n = profiles.len();
    let mut c_trace = Vec::with_capacity(n);
    let mut c_ns = Vec::with_capacity(n);
    let mut c_ts = Vec::with_capacity(n);
    let mut c_cache = Vec::with_capacity(n);
    let mut c_hits = Vec::with_capacity(n);
    let mut c_total = Vec::with_capacity(n);
    let mut c_qphase = Vec::with_capacity(n);
    let mut c_fphase = Vec::with_capacity(n);
    let mut c_manifest = Vec::with_capacity(n);
    let mut c_wal = Vec::with_capacity(n);
    let mut c_filter = Vec::with_capacity(n);
    let mut c_bm25 = Vec::with_capacity(n);
    let mut c_vec_coarse = Vec::with_capacity(n);
    let mut c_vec_io = Vec::with_capacity(n);
    let mut c_vec_fs = Vec::with_capacity(n);
    let mut c_rrf = Vec::with_capacity(n);
    let mut c_rr_io = Vec::with_capacity(n);
    let mut c_rr_cpu = Vec::with_capacity(n);
    let mut c_hyd = Vec::with_capacity(n);
    let mut c_snip = Vec::with_capacity(n);
    let mut c_io_q = Vec::with_capacity(n);
    let mut c_cpu_q = Vec::with_capacity(n);
    let mut c_rgets = Vec::with_capacity(n);
    let mut c_dl = Vec::with_capacity(n);
    let mut c_pmem = Vec::with_capacity(n);

    for p in profiles {
        let cs = match p.cache_status {
            CacheStatus::Hot => "hot",
            CacheStatus::Warm => "warm",
            CacheStatus::Cold => "cold",
        };
        c_trace.push(ScalarValue::Utf8(p.trace_id.clone()));
        c_ns.push(ScalarValue::Utf8(p.namespace.clone()));
        c_ts.push(ScalarValue::I64(p.timestamp_ms));
        c_cache.push(ScalarValue::Utf8(cs.to_string()));
        c_hits.push(ScalarValue::U64(p.result_count as u64));
        c_total.push(ScalarValue::U64(p.total_us));
        c_qphase.push(ScalarValue::U64(p.query_phase_us));
        c_fphase.push(ScalarValue::U64(p.fetch_phase_us));
        c_manifest.push(ScalarValue::U64(p.manifest_us));
        c_wal.push(ScalarValue::U64(p.wal_replay_us));
        c_filter.push(ScalarValue::U64(p.filter_us));
        c_bm25.push(ScalarValue::U64(p.bm25_us));
        c_vec_coarse.push(ScalarValue::U64(p.vec_coarse_us));
        c_vec_io.push(ScalarValue::U64(p.vec_part_io_us));
        c_vec_fs.push(ScalarValue::U64(p.vec_fastscan_us));
        c_rrf.push(ScalarValue::U64(p.rrf_decay_us));
        c_rr_io.push(ScalarValue::U64(p.rerank_io_us));
        c_rr_cpu.push(ScalarValue::U64(p.rerank_cpu_us));
        c_hyd.push(ScalarValue::U64(p.doc_hydrate_us));
        c_snip.push(ScalarValue::U64(p.snippet_us));
        c_io_q.push(ScalarValue::U64(p.io_queue_wait_us));
        c_cpu_q.push(ScalarValue::U64(p.cpu_queue_wait_us));
        c_rgets.push(ScalarValue::U64(p.range_gets));
        c_dl.push(ScalarValue::U64(p.bytes_downloaded));
        c_pmem.push(ScalarValue::U64(p.peak_mem_bytes));
    }

    let schema = vec![
        ("trace_id".into(), DType::Utf8),
        ("namespace".into(), DType::Utf8),
        ("timestamp_ms".into(), DType::I64),
        ("cache_status".into(), DType::Utf8),
        ("result_count".into(), DType::U64),
        ("total_us".into(), DType::U64),
        ("query_phase_us".into(), DType::U64),
        ("fetch_phase_us".into(), DType::U64),
        ("manifest_us".into(), DType::U64),
        ("wal_replay_us".into(), DType::U64),
        ("filter_us".into(), DType::U64),
        ("bm25_us".into(), DType::U64),
        ("vec_coarse_us".into(), DType::U64),
        ("vec_part_io_us".into(), DType::U64),
        ("vec_fastscan_us".into(), DType::U64),
        ("rrf_decay_us".into(), DType::U64),
        ("rerank_io_us".into(), DType::U64),
        ("rerank_cpu_us".into(), DType::U64),
        ("doc_hydrate_us".into(), DType::U64),
        ("snippet_us".into(), DType::U64),
        ("io_queue_wait_us".into(), DType::U64),
        ("cpu_queue_wait_us".into(), DType::U64),
        ("range_gets".into(), DType::U64),
        ("bytes_downloaded".into(), DType::U64),
        ("peak_mem_bytes".into(), DType::U64),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_trace),
        ColumnVector::from_scalars(&DType::Utf8, &c_ns),
        ColumnVector::from_scalars(&DType::I64, &c_ts),
        ColumnVector::from_scalars(&DType::Utf8, &c_cache),
        ColumnVector::from_scalars(&DType::U64, &c_hits),
        ColumnVector::from_scalars(&DType::U64, &c_total),
        ColumnVector::from_scalars(&DType::U64, &c_qphase),
        ColumnVector::from_scalars(&DType::U64, &c_fphase),
        ColumnVector::from_scalars(&DType::U64, &c_manifest),
        ColumnVector::from_scalars(&DType::U64, &c_wal),
        ColumnVector::from_scalars(&DType::U64, &c_filter),
        ColumnVector::from_scalars(&DType::U64, &c_bm25),
        ColumnVector::from_scalars(&DType::U64, &c_vec_coarse),
        ColumnVector::from_scalars(&DType::U64, &c_vec_io),
        ColumnVector::from_scalars(&DType::U64, &c_vec_fs),
        ColumnVector::from_scalars(&DType::U64, &c_rrf),
        ColumnVector::from_scalars(&DType::U64, &c_rr_io),
        ColumnVector::from_scalars(&DType::U64, &c_rr_cpu),
        ColumnVector::from_scalars(&DType::U64, &c_hyd),
        ColumnVector::from_scalars(&DType::U64, &c_snip),
        ColumnVector::from_scalars(&DType::U64, &c_io_q),
        ColumnVector::from_scalars(&DType::U64, &c_cpu_q),
        ColumnVector::from_scalars(&DType::U64, &c_rgets),
        ColumnVector::from_scalars(&DType::U64, &c_dl),
        ColumnVector::from_scalars(&DType::U64, &c_pmem),
    ];
    ColumnBatch::new(schema, columns)
}

/// Builds `__sys_usage` (per-namespace QPS, OSS egress, cache hit tiers, and quota utilization).
pub fn build_sys_usage_batch(rows: &[UsageIntrospectionRow]) -> Result<ColumnBatch> {
    let n = rows.len();
    let mut c_ns = Vec::with_capacity(n);
    let mut c_rq = Vec::with_capacity(n);
    let mut c_wo = Vec::with_capacity(n);
    let mut c_rows = Vec::with_capacity(n);
    let mut c_sb = Vec::with_capacity(n);
    let mut c_eg = Vec::with_capacity(n);
    let mut c_hot = Vec::with_capacity(n);
    let mut c_warm = Vec::with_capacity(n);
    let mut c_cold = Vec::with_capacity(n);
    let mut c_qps = Vec::with_capacity(n);
    let mut c_eg_min = Vec::with_capacity(n);
    let mut c_q_docs = Vec::with_capacity(n);
    let mut c_q_sb = Vec::with_capacity(n);
    let mut c_q_qps = Vec::with_capacity(n);
    let mut c_q_eg = Vec::with_capacity(n);
    let mut c_util = Vec::with_capacity(n);

    for r in rows {
        c_ns.push(ScalarValue::Utf8(r.snapshot.namespace.clone()));
        c_rq.push(ScalarValue::U64(r.snapshot.read_queries));
        c_wo.push(ScalarValue::U64(r.snapshot.write_ops));
        c_rows.push(ScalarValue::U64(r.snapshot.rows_scanned));
        c_sb.push(ScalarValue::U64(r.snapshot.storage_bytes));
        c_eg.push(ScalarValue::U64(r.snapshot.oss_egress_bytes));
        c_hot.push(ScalarValue::U64(r.snapshot.hot_hits));
        c_warm.push(ScalarValue::U64(r.snapshot.warm_hits));
        c_cold.push(ScalarValue::U64(r.snapshot.cold_hits));
        c_qps.push(ScalarValue::U64(r.current_qps));
        c_eg_min.push(ScalarValue::U64(r.egress_last_min_bytes));
        c_q_docs.push(r.quota_max_docs.map_or(ScalarValue::Null, ScalarValue::U64));
        c_q_sb.push(
            r.quota_max_storage_bytes
                .map_or(ScalarValue::Null, ScalarValue::U64),
        );
        c_q_qps.push(r.quota_max_qps.map_or(ScalarValue::Null, ScalarValue::U64));
        c_q_eg.push(
            r.quota_max_egress_bytes_per_min
                .map_or(ScalarValue::Null, ScalarValue::U64),
        );
        c_util.push(
            r.storage_utilization_pct
                .map_or(ScalarValue::Null, ScalarValue::F64),
        );
    }

    let schema = vec![
        ("namespace".into(), DType::Utf8),
        ("read_queries".into(), DType::U64),
        ("write_ops".into(), DType::U64),
        ("rows_scanned".into(), DType::U64),
        ("storage_bytes".into(), DType::U64),
        ("oss_egress_bytes".into(), DType::U64),
        ("hot_hits".into(), DType::U64),
        ("warm_hits".into(), DType::U64),
        ("cold_hits".into(), DType::U64),
        ("current_qps".into(), DType::U64),
        ("egress_last_min_bytes".into(), DType::U64),
        ("quota_max_docs".into(), DType::U64),
        ("quota_max_storage_bytes".into(), DType::U64),
        ("quota_max_qps".into(), DType::U64),
        ("quota_max_egress_bytes_per_min".into(), DType::U64),
        ("storage_utilization_pct".into(), DType::F64),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_ns),
        ColumnVector::from_scalars(&DType::U64, &c_rq),
        ColumnVector::from_scalars(&DType::U64, &c_wo),
        ColumnVector::from_scalars(&DType::U64, &c_rows),
        ColumnVector::from_scalars(&DType::U64, &c_sb),
        ColumnVector::from_scalars(&DType::U64, &c_eg),
        ColumnVector::from_scalars(&DType::U64, &c_hot),
        ColumnVector::from_scalars(&DType::U64, &c_warm),
        ColumnVector::from_scalars(&DType::U64, &c_cold),
        ColumnVector::from_scalars(&DType::U64, &c_qps),
        ColumnVector::from_scalars(&DType::U64, &c_eg_min),
        ColumnVector::from_scalars(&DType::U64, &c_q_docs),
        ColumnVector::from_scalars(&DType::U64, &c_q_sb),
        ColumnVector::from_scalars(&DType::U64, &c_q_qps),
        ColumnVector::from_scalars(&DType::U64, &c_q_eg),
        ColumnVector::from_scalars(&DType::F64, &c_util),
    ];
    ColumnBatch::new(schema, columns)
}

/// Builds `__sys_heatmap` from rolling 60-slot latency histogram snapshots (emits every active
/// non-zero `(metric, slot_index, bucket_index)` cell plus slot totals & P99).
pub fn build_sys_heatmap_batch(heatmaps: &[HeatmapSnapshot]) -> Result<ColumnBatch> {
    let mut c_metric = Vec::new();
    let mut c_slot_idx = Vec::new();
    let mut c_slot_ms = Vec::new();
    let mut c_bkt_idx = Vec::new();
    let mut c_bkt_le = Vec::new();
    let mut c_cnt = Vec::new();
    let mut c_slot_total = Vec::new();
    let mut c_slot_p99 = Vec::new();

    for hm in heatmaps {
        for (slot_idx, slot) in hm.slots.iter().enumerate() {
            if slot.count == 0 {
                continue;
            }
            for (bi, &cnt) in slot.buckets.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let le = hm.bounds_us.get(bi).copied().unwrap_or(u64::MAX);
                c_metric.push(ScalarValue::Utf8(hm.metric.clone()));
                c_slot_idx.push(ScalarValue::U64(slot_idx as u64));
                c_slot_ms.push(ScalarValue::I64(slot.start_ms));
                c_bkt_idx.push(ScalarValue::U64(bi as u64));
                c_bkt_le.push(ScalarValue::U64(le));
                c_cnt.push(ScalarValue::U64(cnt));
                c_slot_total.push(ScalarValue::U64(slot.count));
                c_slot_p99.push(ScalarValue::U64(hm.p99_us));
            }
        }
    }

    let schema = vec![
        ("metric".into(), DType::Utf8),
        ("slot_index".into(), DType::U64),
        ("slot_start_ms".into(), DType::I64),
        ("bucket_index".into(), DType::U64),
        ("bucket_le_us".into(), DType::U64),
        ("count".into(), DType::U64),
        ("slot_total_count".into(), DType::U64),
        ("metric_p99_us".into(), DType::U64),
    ];
    let columns = vec![
        ColumnVector::from_scalars(&DType::Utf8, &c_metric),
        ColumnVector::from_scalars(&DType::U64, &c_slot_idx),
        ColumnVector::from_scalars(&DType::I64, &c_slot_ms),
        ColumnVector::from_scalars(&DType::U64, &c_bkt_idx),
        ColumnVector::from_scalars(&DType::U64, &c_bkt_le),
        ColumnVector::from_scalars(&DType::U64, &c_cnt),
        ColumnVector::from_scalars(&DType::U64, &c_slot_total),
        ColumnVector::from_scalars(&DType::U64, &c_slot_p99),
    ];
    ColumnBatch::new(schema, columns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::expr::Expr;
    use crate::plan::logical::{AggMetric, SortKey};
    use crate::runtime::MemoryPoolStats;

    #[test]
    fn test_sys_table_parse_did_you_mean_and_batch_query() {
        assert_eq!(
            SysTableKind::parse("__sys_memory_pools").unwrap(),
            SysTableKind::MemoryPools
        );
        let err = SysTableKind::parse("__sys_mem_pools").unwrap_err();
        assert_eq!(err.code(), "KLM-1001");
        assert!(
            err.to_string()
                .contains("Did you mean '__sys_memory_pools'"),
            "got: {err}"
        );
        assert!(reject_sys_table_mutation("__sys_namespaces", "upsert").is_err());

        let stats = MemoryStats {
            budget_bytes: 512 * 1024 * 1024,
            used_bytes: 3000,
            peak_bytes: 4000,
            total_evictions: 1,
            total_bytes_evicted: 512,
            total_rejections: 0,
            pools: vec![
                MemoryPoolStats {
                    pool: "delta_overlay".into(),
                    current_bytes: 2000,
                    peak_bytes: 2500,
                    reservations: 2,
                    evictions_triggered: 0,
                    bytes_evicted: 0,
                    rejections: 0,
                },
                MemoryPoolStats {
                    pool: "hot_readers".into(),
                    current_bytes: 1000,
                    peak_bytes: 1500,
                    reservations: 5,
                    evictions_triggered: 1,
                    bytes_evicted: 512,
                    rejections: 0,
                },
            ],
        };
        let batch = build_sys_memory_pools_batch(&stats).unwrap();
        let filtered = batch
            .filter_expr(&Expr::gt(
                Expr::col("current_bytes"),
                Expr::lit(ScalarValue::I64(1500)),
            ))
            .unwrap();
        assert_eq!(filtered.num_rows(), 1);
        let rows = filtered.to_rows();
        assert_eq!(rows[0]["pool"], ScalarValue::Utf8("delta_overlay".into()));

        let sorted = batch.sort_by(&[SortKey::asc("current_bytes")]).unwrap();
        assert_eq!(
            sorted.to_rows()[0]["pool"],
            ScalarValue::Utf8("hot_readers".into())
        );

        let agg = batch
            .aggregate(&[], &[AggMetric::sum("current_bytes"), AggMetric::count()])
            .unwrap();
        assert_eq!(agg.num_rows(), 1);
        assert_eq!(
            agg.to_rows()[0]["sum_current_bytes"],
            ScalarValue::I64(3000)
        );
    }
}
