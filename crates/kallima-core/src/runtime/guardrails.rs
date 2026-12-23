//! ES-Style Pre-Allocation Circuit Breakers & Per-Query Cooperative Resource Guardrails (Slice 13).
//!
//! Protects 2C2G serverless nodes from pathological single-query blowups *before* heap allocation
//! and cooperatively aborts runaway analytical scans at every `2,048`-row batch boundary or
//! `IoScheduler` Range return without leaking memory or starving concurrent online queries.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::config::QueryGuardrailsConfig;
use crate::error::{KallimaError, Result};
use crate::runtime::memory::MemoryManager;
use crate::types::expr::{Expr, StringOpKind};
use crate::types::{compile_regex_with_limit, Filter};

/// Snapshot of engine-wide circuit-breaker and per-query guardrail trips.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitBreakerStats {
    pub trips_total: u64,
    pub top_k_trips: u64,
    pub expanded_terms_trips: u64,
    pub regex_dfa_trips: u64,
    pub fanout_trips: u64,
    pub memory_headroom_trips: u64,
    pub query_memory_trips: u64,
    pub rows_read_trips: u64,
    pub bytes_read_trips: u64,
    pub result_rows_trips: u64,
    pub execution_timeout_trips: u64,
}

/// Engine-wide atomic registry recording every tripped circuit breaker or guardrail.
#[derive(Default)]
pub struct CircuitBreakerRegistry {
    trips_total: AtomicU64,
    top_k_trips: AtomicU64,
    expanded_terms_trips: AtomicU64,
    regex_dfa_trips: AtomicU64,
    fanout_trips: AtomicU64,
    memory_headroom_trips: AtomicU64,
    query_memory_trips: AtomicU64,
    rows_read_trips: AtomicU64,
    bytes_read_trips: AtomicU64,
    result_rows_trips: AtomicU64,
    execution_timeout_trips: AtomicU64,
}

impl CircuitBreakerRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn record_trip(&self, breaker: &str) {
        self.trips_total.fetch_add(1, Ordering::Relaxed);
        match breaker {
            "max_top_k" => {
                self.top_k_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_expanded_terms" => {
                self.expanded_terms_trips.fetch_add(1, Ordering::Relaxed);
            }
            "regex_dfa_size" => {
                self.regex_dfa_trips.fetch_add(1, Ordering::Relaxed);
            }
            "multi_query_fanout" => {
                self.fanout_trips.fetch_add(1, Ordering::Relaxed);
            }
            "memory_headroom" => {
                self.memory_headroom_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_memory_per_query" => {
                self.query_memory_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_rows_to_read" => {
                self.rows_read_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_bytes_to_read" => {
                self.bytes_read_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_result_rows" => {
                self.result_rows_trips.fetch_add(1, Ordering::Relaxed);
            }
            "max_execution_ms" => {
                self.execution_timeout_trips.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    pub fn stats(&self) -> CircuitBreakerStats {
        CircuitBreakerStats {
            trips_total: self.trips_total.load(Ordering::Relaxed),
            top_k_trips: self.top_k_trips.load(Ordering::Relaxed),
            expanded_terms_trips: self.expanded_terms_trips.load(Ordering::Relaxed),
            regex_dfa_trips: self.regex_dfa_trips.load(Ordering::Relaxed),
            fanout_trips: self.fanout_trips.load(Ordering::Relaxed),
            memory_headroom_trips: self.memory_headroom_trips.load(Ordering::Relaxed),
            query_memory_trips: self.query_memory_trips.load(Ordering::Relaxed),
            rows_read_trips: self.rows_read_trips.load(Ordering::Relaxed),
            bytes_read_trips: self.bytes_read_trips.load(Ordering::Relaxed),
            result_rows_trips: self.result_rows_trips.load(Ordering::Relaxed),
            execution_timeout_trips: self.execution_timeout_trips.load(Ordering::Relaxed),
        }
    }

    /// Pre-allocation breaker: validates `top_k <= limits.max_top_k`.
    pub fn check_top_k(&self, limits: &QueryGuardrailsConfig, top_k: usize) -> Result<()> {
        if limits.max_top_k > 0 && top_k > limits.max_top_k {
            self.record_trip("max_top_k");
            return Err(KallimaError::CircuitBreakerTripped {
                breaker: "max_top_k",
                detail: format!(
                    "requested top_k={top_k} exceeds circuit breaker limit {}",
                    limits.max_top_k
                ),
                limit: limits.max_top_k as u64,
                observed: top_k as u64,
            });
        }
        Ok(())
    }

    /// Pre-allocation breaker: validates multi-query fan-out `<= limits.max_multi_query_fanout`.
    pub fn check_fanout(&self, limits: &QueryGuardrailsConfig, fanout: usize) -> Result<()> {
        if limits.max_multi_query_fanout > 0 && fanout > limits.max_multi_query_fanout {
            self.record_trip("multi_query_fanout");
            return Err(KallimaError::CircuitBreakerTripped {
                breaker: "multi_query_fanout",
                detail: format!(
                    "multi-query fan-out ({fanout} namespaces) exceeds circuit breaker limit {}",
                    limits.max_multi_query_fanout
                ),
                limit: limits.max_multi_query_fanout as u64,
                observed: fanout as u64,
            });
        }
        Ok(())
    }

    /// Pre-allocation breaker: validates every regex inside a [`Filter`] fits within
    /// `limits.max_regex_dfa_bytes` (default 1 MiB) before scanning any rows.
    pub fn check_filter_regex(
        &self,
        limits: &QueryGuardrailsConfig,
        filter: &Filter,
    ) -> Result<()> {
        match filter {
            Filter::Regex { pattern, .. } => {
                if let Err(err) = compile_regex_with_limit(pattern, limits.max_regex_dfa_bytes) {
                    if matches!(err, KallimaError::CircuitBreakerTripped { .. }) {
                        self.record_trip("regex_dfa_size");
                    }
                    return Err(err);
                }
                Ok(())
            }
            Filter::And(clauses) | Filter::Or(clauses) => {
                for c in clauses {
                    self.check_filter_regex(limits, c)?;
                }
                Ok(())
            }
            Filter::Not(inner) => self.check_filter_regex(limits, inner),
            _ => Ok(()),
        }
    }

    /// Pre-allocation breaker: validates every regex inside a frontend-agnostic [`Expr`].
    pub fn check_expr_regex(&self, limits: &QueryGuardrailsConfig, expr: &Expr) -> Result<()> {
        match expr {
            Expr::StringOp {
                op: StringOpKind::Regex,
                expr: inner,
                pattern,
            } => {
                if let Err(err) = compile_regex_with_limit(pattern, limits.max_regex_dfa_bytes) {
                    if matches!(err, KallimaError::CircuitBreakerTripped { .. }) {
                        self.record_trip("regex_dfa_size");
                    }
                    return Err(err);
                }
                self.check_expr_regex(limits, inner)
            }
            Expr::StringOp { expr: inner, .. }
            | Expr::ListOp { expr: inner, .. }
            | Expr::Unary { expr: inner, .. }
            | Expr::Cast { expr: inner, .. }
            | Expr::InList { expr: inner, .. } => self.check_expr_regex(limits, inner),
            Expr::Binary { left, right, .. } => {
                self.check_expr_regex(limits, left)?;
                self.check_expr_regex(limits, right)
            }
            Expr::Column { .. } | Expr::Literal { .. } => Ok(()),
        }
    }

    /// Pre-allocation breaker: checks estimated query working-set memory against BOTH
    /// `limits.max_memory_per_query` and remaining global [`MemoryManager`] headroom
    /// *before* allocating candidate heaps or sort/aggregation buffers.
    pub fn check_memory_headroom(
        &self,
        limits: &QueryGuardrailsConfig,
        memory: &MemoryManager,
        estimated_bytes: u64,
    ) -> Result<()> {
        if estimated_bytes == 0 {
            return Ok(());
        }
        if limits.max_memory_per_query > 0 && estimated_bytes > limits.max_memory_per_query {
            self.record_trip("max_memory_per_query");
            return Err(KallimaError::CircuitBreakerTripped {
                breaker: "max_memory_per_query",
                detail: format!(
                    "estimated query working set ({estimated_bytes}B) exceeds max_memory_per_query ({}B)",
                    limits.max_memory_per_query
                ),
                limit: limits.max_memory_per_query,
                observed: estimated_bytes,
            });
        }
        if limits.enforce_memory_headroom {
            let available = memory.available_bytes();
            if estimated_bytes > available {
                self.record_trip("memory_headroom");
                return Err(KallimaError::CircuitBreakerTripped {
                    breaker: "memory_headroom",
                    detail: format!(
                        "estimated query working set ({estimated_bytes}B) exceeds remaining global MemoryManager headroom ({available}B)"
                    ),
                    limit: available,
                    observed: estimated_bytes,
                });
            }
        }
        Ok(())
    }
}

/// Estimates initial candidate-heap + hydration working-set bytes for a query *before* allocation.
#[inline]
pub fn estimate_query_working_set_bytes(
    top_k: usize,
    vector_dim: usize,
    include_vectors: bool,
    rerank_exact: bool,
) -> u64 {
    let k = top_k as u64;
    let base_per_hit = 512u64; // Doc metadata + attributes + RRF scoring structs
    let vec_bytes = if include_vectors || rerank_exact {
        (vector_dim as u64).saturating_mul(4)
    } else {
        0
    };
    let oversample = if rerank_exact && vector_dim > 0 {
        4u64
    } else {
        1u64
    };
    k.saturating_mul(base_per_hit)
        .saturating_add(k.saturating_mul(oversample).saturating_mul(vec_bytes))
}

/// Snapshot of one query's resource guardrail consumption.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryGuardrailUsage {
    pub rows_read: u64,
    pub bytes_read: u64,
    pub memory_bytes: u64,
    pub peak_memory_bytes: u64,
    pub expanded_terms: u64,
}

/// Per-query cooperative guardrail tracker carried inside [`crate::runtime::ExecutionContext`].
pub struct QueryGuardrailTracker {
    limits: QueryGuardrailsConfig,
    registry: Option<Arc<CircuitBreakerRegistry>>,
    rows_read: AtomicU64,
    bytes_read: AtomicU64,
    memory_bytes: AtomicU64,
    peak_memory_bytes: AtomicU64,
    expanded_terms: AtomicU64,
}

impl QueryGuardrailTracker {
    pub fn new(
        limits: QueryGuardrailsConfig,
        registry: Option<Arc<CircuitBreakerRegistry>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            limits,
            registry,
            rows_read: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            memory_bytes: AtomicU64::new(0),
            peak_memory_bytes: AtomicU64::new(0),
            expanded_terms: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn limits(&self) -> &QueryGuardrailsConfig {
        &self.limits
    }

    pub fn usage(&self) -> QueryGuardrailUsage {
        QueryGuardrailUsage {
            rows_read: self.rows_read.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            memory_bytes: self.memory_bytes.load(Ordering::Acquire),
            peak_memory_bytes: self.peak_memory_bytes.load(Ordering::Relaxed),
            expanded_terms: self.expanded_terms.load(Ordering::Relaxed),
        }
    }

    fn trip(
        &self,
        breaker: &'static str,
        detail: String,
        limit: u64,
        observed: u64,
    ) -> KallimaError {
        if let Some(ref reg) = self.registry {
            reg.record_trip(breaker);
        }
        KallimaError::CircuitBreakerTripped {
            breaker,
            detail,
            limit,
            observed,
        }
    }

    /// Checks accumulated guardrail counters immediately (invoked inside cooperative interrupt polling).
    #[inline]
    pub fn check_limits_now(&self) -> Result<()> {
        if self.limits.max_rows_to_read > 0 {
            let rows = self.rows_read.load(Ordering::Relaxed);
            if rows > self.limits.max_rows_to_read {
                return Err(self.trip(
                    "max_rows_to_read",
                    format!(
                        "query scanned {rows} rows, exceeding max_rows_to_read={}",
                        self.limits.max_rows_to_read
                    ),
                    self.limits.max_rows_to_read,
                    rows,
                ));
            }
        }
        if self.limits.max_bytes_to_read > 0 {
            let bytes = self.bytes_read.load(Ordering::Relaxed);
            if bytes > self.limits.max_bytes_to_read {
                return Err(self.trip(
                    "max_bytes_to_read",
                    format!(
                        "query downloaded {bytes} bytes, exceeding max_bytes_to_read={}",
                        self.limits.max_bytes_to_read
                    ),
                    self.limits.max_bytes_to_read,
                    bytes,
                ));
            }
        }
        if self.limits.max_memory_per_query > 0 {
            let mem = self.memory_bytes.load(Ordering::Acquire);
            if mem > self.limits.max_memory_per_query {
                return Err(self.trip(
                    "max_memory_per_query",
                    format!(
                        "query memory {mem}B exceeds max_memory_per_query={}B",
                        self.limits.max_memory_per_query
                    ),
                    self.limits.max_memory_per_query,
                    mem,
                ));
            }
        }
        Ok(())
    }

    /// Records `delta` rows read and trips `KLM-3010` immediately if `max_rows_to_read` is exceeded.
    #[inline]
    pub fn record_rows_read(&self, delta: u64) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        let next = self.rows_read.fetch_add(delta, Ordering::Relaxed) + delta;
        if self.limits.max_rows_to_read > 0 && next > self.limits.max_rows_to_read {
            return Err(self.trip(
                "max_rows_to_read",
                format!(
                    "query scanned {next} rows, exceeding max_rows_to_read={}",
                    self.limits.max_rows_to_read
                ),
                self.limits.max_rows_to_read,
                next,
            ));
        }
        Ok(())
    }

    /// Records `delta` storage/Range bytes read and trips `KLM-3010` if `max_bytes_to_read` is exceeded.
    #[inline]
    pub fn record_bytes_read(&self, delta: u64) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        let next = self.bytes_read.fetch_add(delta, Ordering::Relaxed) + delta;
        if self.limits.max_bytes_to_read > 0 && next > self.limits.max_bytes_to_read {
            return Err(self.trip(
                "max_bytes_to_read",
                format!(
                    "query downloaded {next} bytes from storage, exceeding max_bytes_to_read={}",
                    self.limits.max_bytes_to_read
                ),
                self.limits.max_bytes_to_read,
                next,
            ));
        }
        Ok(())
    }

    /// Validates expanded fuzzy/prefix term count against `limits.max_expanded_terms` *before*
    /// building expensive boolean queries.
    #[inline]
    pub fn check_expanded_terms(&self, count: usize) -> Result<()> {
        self.expanded_terms
            .fetch_max(count as u64, Ordering::Relaxed);
        if self.limits.max_expanded_terms > 0 && count > self.limits.max_expanded_terms {
            return Err(self.trip(
                "max_expanded_terms",
                format!(
                    "prefix/fuzzy query expanded {count} terms, exceeding max_expanded_terms={}",
                    self.limits.max_expanded_terms
                ),
                self.limits.max_expanded_terms as u64,
                count as u64,
            ));
        }
        Ok(())
    }

    /// Validates output result row count against `limits.max_result_rows`.
    #[inline]
    pub fn check_result_rows(&self, count: usize) -> Result<()> {
        if self.limits.max_result_rows > 0 && count > self.limits.max_result_rows {
            return Err(self.trip(
                "max_result_rows",
                format!(
                    "query result contains {count} rows, exceeding max_result_rows={}",
                    self.limits.max_result_rows
                ),
                self.limits.max_result_rows as u64,
                count as u64,
            ));
        }
        Ok(())
    }

    /// Reserves `bytes` against per-query `max_memory_per_query`, returning an RAII [`QueryMemoryGuard`]
    /// that automatically releases the reservation on Drop (zero leaks on early abort or panic).
    pub fn try_reserve_memory(self: &Arc<Self>, bytes: u64) -> Result<QueryMemoryGuard> {
        if bytes == 0 {
            return Ok(QueryMemoryGuard {
                tracker: Some(self.clone()),
                bytes: 0,
            });
        }
        let mut cur = self.memory_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(bytes);
            if self.limits.max_memory_per_query > 0 && next > self.limits.max_memory_per_query {
                return Err(self.trip(
                    "max_memory_per_query",
                    format!(
                        "query working-set memory ({next}B) exceeds max_memory_per_query={}B",
                        self.limits.max_memory_per_query
                    ),
                    self.limits.max_memory_per_query,
                    next,
                ));
            }
            match self.memory_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_memory_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok(QueryMemoryGuard {
                        tracker: Some(self.clone()),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release_memory(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.memory_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.memory_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// RAII per-query working-set memory reservation guard (guaranteed zero-leak release on Drop).
pub struct QueryMemoryGuard {
    tracker: Option<Arc<QueryGuardrailTracker>>,
    bytes: u64,
}

impl QueryMemoryGuard {
    pub fn empty() -> Self {
        Self {
            tracker: None,
            bytes: 0,
        }
    }

    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grows this reservation atomically by `additional` bytes, rolling back cleanly on failure.
    pub fn grow(&mut self, additional: u64) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        if let Some(ref tracker) = self.tracker {
            let mut extra = tracker.try_reserve_memory(additional)?;
            self.bytes = self.bytes.saturating_add(extra.bytes);
            // Disarm `extra` without leaking its Arc<QueryGuardrailTracker> refcount.
            extra.bytes = 0;
        }
        Ok(())
    }
}

impl Drop for QueryMemoryGuard {
    fn drop(&mut self) {
        if let Some(ref tracker) = self.tracker {
            tracker.release_memory(self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::memory::MemoryPoolKind;

    #[test]
    fn test_pre_allocation_breakers_and_raii_query_memory_guard() {
        let reg = CircuitBreakerRegistry::new();
        let limits = QueryGuardrailsConfig {
            max_top_k: 100,
            max_expanded_terms: 16,
            max_regex_dfa_bytes: 256,
            max_multi_query_fanout: 4,
            enforce_memory_headroom: true,
            max_memory_per_query: 4096,
            max_rows_to_read: 500,
            max_bytes_to_read: 2048,
            max_execution_ms: Some(1000),
            max_result_rows: 50,
        };

        // 1. Oversized top_k
        let err = reg.check_top_k(&limits, 101).unwrap_err();
        assert_eq!(err.code(), "KLM-3010");
        assert!(!err.is_retriable());

        // 2. Oversized fanout
        let err = reg.check_fanout(&limits, 5).unwrap_err();
        assert_eq!(err.code(), "KLM-3010");

        // 3. Oversized regex DFA (256-byte cap tripped before scanning)
        let big_re = Filter::Regex {
            field: "code".into(),
            pattern: "[a-z0-9]{10,40}-[A-Z]{5,20}".into(),
        };
        let err = reg.check_filter_regex(&limits, &big_re).unwrap_err();
        assert_eq!(err.code(), "KLM-3010");

        // 4. Memory headroom check against MemoryManager
        let mm = MemoryManager::new(4096);
        let _hold = mm.try_reserve(MemoryPoolKind::HotReaders, 3500).unwrap();
        let err = reg.check_memory_headroom(&limits, &mm, 1024).unwrap_err();
        assert_eq!(err.code(), "KLM-3010");
        assert!(err.is_retriable());

        // 5. Per-query RAII tracker & zero-leak drop
        let tracker = QueryGuardrailTracker::new(limits.clone(), Some(reg.clone()));
        {
            let mut g = tracker.try_reserve_memory(2048).unwrap();
            assert_eq!(tracker.usage().memory_bytes, 2048);
            g.grow(1024).unwrap();
            assert_eq!(tracker.usage().memory_bytes, 3072);
            assert_eq!(g.grow(2048).unwrap_err().code(), "KLM-3010");
            assert_eq!(tracker.usage().memory_bytes, 3072);
        }
        assert_eq!(tracker.usage().memory_bytes, 0);
        assert_eq!(tracker.usage().peak_memory_bytes, 3072);

        // 6. Cooperative row/byte/term/result limits
        tracker.record_rows_read(400).unwrap();
        assert_eq!(
            tracker.record_rows_read(101).unwrap_err().code(),
            "KLM-3010"
        );
        tracker.record_bytes_read(1024).unwrap();
        assert_eq!(
            tracker.record_bytes_read(1025).unwrap_err().code(),
            "KLM-3010"
        );
        assert_eq!(
            tracker.check_expanded_terms(17).unwrap_err().code(),
            "KLM-3010"
        );
        assert_eq!(
            tracker.check_result_rows(51).unwrap_err().code(),
            "KLM-3010"
        );

        let stats = reg.stats();
        assert_eq!(stats.top_k_trips, 1);
        assert_eq!(stats.fanout_trips, 1);
        assert_eq!(stats.regex_dfa_trips, 1);
        assert_eq!(stats.memory_headroom_trips, 1);
        assert_eq!(stats.query_memory_trips, 1);
        assert_eq!(stats.rows_read_trips, 1);
        assert_eq!(stats.bytes_read_trips, 1);
        assert_eq!(stats.expanded_terms_trips, 1);
        assert_eq!(stats.result_rows_trips, 1);
        assert_eq!(stats.trips_total, 9);
    }
}
