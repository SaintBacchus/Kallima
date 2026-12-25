//! Elasticsearch-style Query Phase vs Fetch Phase `QueryProfile`, lock-free `QueryProfileCollector`,
//! and bounded `SlowQueryRing`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::cache::CacheStatus;

/// Detailed stage-level timing, queue-wait, pruning, and IO bill for a single query.
///
/// Explicitly separates **Query Phase** (coordination, index scoring, RRF) from **Fetch Phase**
/// (exact `f32` vector rerank, document hydration, snippet rendering) so bottlenecks are
/// pinpointed at a glance without external profilers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryProfile {
    pub trace_id: String,
    pub namespace: String,
    pub timestamp_ms: i64,
    pub cache_status: CacheStatus,
    pub total_us: u64,
    pub result_count: usize,

    /// Wall time from query timing start until the read view is ready. Includes
    /// quota checks, snapshot/manifest resolution, WAL replay and reader opens.
    /// Manifest and WAL counters are nested work, not extra phases.
    #[serde(default)]
    pub prepare_phase_us: u64,

    // --- Query Phase (Index Search & Scoring) ---
    pub query_phase_us: u64,
    pub manifest_us: u64,
    pub wal_replay_us: u64,
    pub filter_us: u64,
    pub bm25_us: u64,
    pub vec_coarse_us: u64,
    pub vec_part_io_us: u64,
    pub vec_fastscan_us: u64,
    pub rrf_decay_us: u64,

    // --- Fetch Phase (Exact Rerank & Document Hydration) ---
    /// Wall time. Includes the union of lazy rerank intervals, excluded from Query.
    pub fetch_phase_us: u64,
    /// Cumulative time across rerank tasks. Can exceed Fetch wall time with parallel segments.
    pub rerank_io_us: u64,
    /// Cumulative time across rerank tasks, including local exact scoring.
    pub rerank_cpu_us: u64,
    pub doc_hydrate_us: u64,
    pub snippet_us: u64,

    // --- Queue Wait Breakdown ---
    pub io_queue_wait_us: u64,
    pub cpu_queue_wait_us: u64,

    // --- Pruning & IO Cost Bill ---
    /// Time spent inflating successful S3 namespace LIST responses, included in manifest_us.
    #[serde(default)]
    pub head_gzip_ns: u64,
    /// Compressed response bytes passed to the namespace LIST decoder.
    #[serde(default)]
    pub head_gzip_bytes: u64,
    /// Reused shared candidate windows. Probed partitions count fresh scans only.
    #[serde(default)]
    pub ivf_window_hits: u64,
    /// Bytes between requested IVF leaves read by the ordinary gap rule.
    #[serde(default)]
    pub ivf_base_gap_bytes: u64,
    /// Additional bytes bridged by the optional S3 leaf planner.
    #[serde(default)]
    pub ivf_extra_gap_bytes: u64,
    pub partitions_probed: u64,
    pub partitions_pruned: u64,
    pub partitions_cache_hit: u64,
    pub partitions_fetched: u64,
    pub candidates_stage1: u64,
    pub reranked_exact: u64,
    pub bytes_downloaded: u64,
    pub range_gets: u64,
    /// Peak concurrent physical Range attempts led by this query, including hedges.
    #[serde(default)]
    pub range_peak_inflight: u64,
    /// Peak sum of requested bytes for these attempts, excluding queue and backoff.
    #[serde(default)]
    pub range_peak_bytes: u64,
    /// Primary admissions made with a soft window below the configured ceiling.
    #[serde(default)]
    pub range_width_reductions: u64,
    pub peak_mem_bytes: u64,
}

impl Default for QueryProfile {
    fn default() -> Self {
        Self {
            trace_id: String::new(),
            namespace: String::new(),
            timestamp_ms: 0,
            cache_status: CacheStatus::Hot,
            total_us: 0,
            result_count: 0,
            prepare_phase_us: 0,
            query_phase_us: 0,
            manifest_us: 0,
            wal_replay_us: 0,
            filter_us: 0,
            bm25_us: 0,
            vec_coarse_us: 0,
            vec_part_io_us: 0,
            vec_fastscan_us: 0,
            rrf_decay_us: 0,
            fetch_phase_us: 0,
            rerank_io_us: 0,
            rerank_cpu_us: 0,
            doc_hydrate_us: 0,
            snippet_us: 0,
            io_queue_wait_us: 0,
            cpu_queue_wait_us: 0,
            head_gzip_ns: 0,
            head_gzip_bytes: 0,
            ivf_window_hits: 0,
            ivf_base_gap_bytes: 0,
            ivf_extra_gap_bytes: 0,
            partitions_probed: 0,
            partitions_pruned: 0,
            partitions_cache_hit: 0,
            partitions_fetched: 0,
            candidates_stage1: 0,
            reranked_exact: 0,
            bytes_downloaded: 0,
            range_gets: 0,
            range_peak_inflight: 0,
            range_peak_bytes: 0,
            range_width_reductions: 0,
            peak_mem_bytes: 0,
        }
    }
}

/// Lock-free atomic accumulator attached to [`crate::runtime::ExecutionContext`] for a query.
pub struct QueryProfileCollector {
    trace_id: String,
    namespace: String,
    timestamp_ms: i64,

    manifest_us: AtomicU64,
    wal_replay_us: AtomicU64,
    filter_us: AtomicU64,
    bm25_us: AtomicU64,
    vec_coarse_us: AtomicU64,
    vec_part_io_us: AtomicU64,
    vec_fastscan_us: AtomicU64,
    rrf_decay_us: AtomicU64,

    rerank_io_us: AtomicU64,
    rerank_cpu_us: AtomicU64,
    doc_hydrate_us: AtomicU64,
    snippet_us: AtomicU64,

    io_queue_wait_us: AtomicU64,
    cpu_queue_wait_us: AtomicU64,

    head_gzip_ns: AtomicU64,
    head_gzip_bytes: AtomicU64,
    ivf_window_hits: AtomicU64,
    ivf_base_gap_bytes: AtomicU64,
    ivf_extra_gap_bytes: AtomicU64,
    partitions_probed: AtomicU64,
    partitions_pruned: AtomicU64,
    partitions_cache_hit: AtomicU64,
    partitions_fetched: AtomicU64,
    candidates_stage1: AtomicU64,
    reranked_exact: AtomicU64,
    bytes_downloaded: AtomicU64,
    range_gets: AtomicU64,
    active_ranges: AtomicU64,
    active_bytes: AtomicU64,
    range_peak_inflight: AtomicU64,
    range_peak_bytes: AtomicU64,
    range_width_reductions: AtomicU64,
    peak_mem_bytes: AtomicU64,
}

pub(crate) struct RangeAttempt<'a>(&'a QueryProfileCollector, u64);

impl Drop for RangeAttempt<'_> {
    fn drop(&mut self) {
        self.0.active_bytes.fetch_sub(self.1, Ordering::Relaxed);
        self.0.active_ranges.fetch_sub(1, Ordering::Relaxed);
    }
}

impl QueryProfileCollector {
    pub(crate) fn start_range(&self, bytes: u64) -> RangeAttempt<'_> {
        let count = self.active_ranges.fetch_add(1, Ordering::Relaxed) + 1;
        let size = self.active_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.range_peak_inflight.fetch_max(count, Ordering::Relaxed);
        self.range_peak_bytes.fetch_max(size, Ordering::Relaxed);
        RangeAttempt(self, bytes)
    }

    pub(crate) fn record_narrow_window(&self) {
        self.range_width_reductions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn new(trace_id: String, namespace: String, timestamp_ms: i64) -> Self {
        Self {
            trace_id,
            namespace,
            timestamp_ms,
            manifest_us: AtomicU64::new(0),
            wal_replay_us: AtomicU64::new(0),
            filter_us: AtomicU64::new(0),
            bm25_us: AtomicU64::new(0),
            vec_coarse_us: AtomicU64::new(0),
            vec_part_io_us: AtomicU64::new(0),
            vec_fastscan_us: AtomicU64::new(0),
            rrf_decay_us: AtomicU64::new(0),
            rerank_io_us: AtomicU64::new(0),
            rerank_cpu_us: AtomicU64::new(0),
            doc_hydrate_us: AtomicU64::new(0),
            snippet_us: AtomicU64::new(0),
            io_queue_wait_us: AtomicU64::new(0),
            cpu_queue_wait_us: AtomicU64::new(0),
            head_gzip_ns: AtomicU64::new(0),
            head_gzip_bytes: AtomicU64::new(0),
            ivf_window_hits: AtomicU64::new(0),
            ivf_base_gap_bytes: AtomicU64::new(0),
            ivf_extra_gap_bytes: AtomicU64::new(0),
            partitions_probed: AtomicU64::new(0),
            partitions_pruned: AtomicU64::new(0),
            partitions_cache_hit: AtomicU64::new(0),
            partitions_fetched: AtomicU64::new(0),
            candidates_stage1: AtomicU64::new(0),
            reranked_exact: AtomicU64::new(0),
            bytes_downloaded: AtomicU64::new(0),
            range_gets: AtomicU64::new(0),
            active_ranges: AtomicU64::new(0),
            active_bytes: AtomicU64::new(0),
            range_peak_inflight: AtomicU64::new(0),
            range_peak_bytes: AtomicU64::new(0),
            range_width_reductions: AtomicU64::new(0),
            peak_mem_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn add_manifest_us(&self, us: u64) {
        self.manifest_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_wal_replay_us(&self, us: u64) {
        self.wal_replay_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_filter_us(&self, us: u64) {
        self.filter_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_bm25_us(&self, us: u64) {
        self.bm25_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_vec_coarse_us(&self, us: u64) {
        self.vec_coarse_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_vec_part_io_us(&self, us: u64) {
        self.vec_part_io_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_vec_fastscan_us(&self, us: u64) {
        self.vec_fastscan_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_rrf_decay_us(&self, us: u64) {
        self.rrf_decay_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_rerank_io_us(&self, us: u64) {
        self.rerank_io_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_rerank_cpu_us(&self, us: u64) {
        self.rerank_cpu_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_doc_hydrate_us(&self, us: u64) {
        self.doc_hydrate_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_snippet_us(&self, us: u64) {
        self.snippet_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_io_queue_wait_us(&self, us: u64) {
        self.io_queue_wait_us.fetch_add(us, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_cpu_queue_wait_us(&self, us: u64) {
        self.cpu_queue_wait_us.fetch_add(us, Ordering::Relaxed);
    }

    pub(crate) fn record_head_gzip(&self, ns: u64, bytes: u64) {
        self.head_gzip_ns.fetch_add(ns, Ordering::Relaxed);
        self.head_gzip_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn record_ivf_gaps(&self, base: u64, extra: u64) {
        self.ivf_base_gap_bytes.fetch_add(base, Ordering::Relaxed);
        self.ivf_extra_gap_bytes.fetch_add(extra, Ordering::Relaxed);
    }

    pub(crate) fn record_ivf_window_hit(&self) {
        self.ivf_window_hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_partitions_probed(&self, n: u64) {
        self.partitions_probed.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_partitions_pruned(&self, n: u64) {
        self.partitions_pruned.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_partitions_cache_hit(&self, n: u64) {
        self.partitions_cache_hit.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_partitions_fetched(&self, n: u64) {
        self.partitions_fetched.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_candidates_stage1(&self, n: u64) {
        self.candidates_stage1.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_reranked_exact(&self, n: u64) {
        self.reranked_exact.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_bytes_downloaded(&self, bytes: u64) {
        self.bytes_downloaded.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_range_gets(&self, n: u64) {
        self.range_gets.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn observe_peak_mem(&self, bytes: u64) {
        self.peak_mem_bytes.fetch_max(bytes, Ordering::Relaxed);
    }

    pub fn finalize(
        &self,
        cache_status: CacheStatus,
        total_us: u64,
        result_count: usize,
        query_phase_us: u64,
        fetch_phase_us: u64,
    ) -> QueryProfile {
        self.finalize_with_prepare(
            cache_status,
            total_us,
            result_count,
            0,
            query_phase_us,
            fetch_phase_us,
        )
    }

    pub(crate) fn finalize_with_prepare(
        &self,
        cache_status: CacheStatus,
        total_us: u64,
        result_count: usize,
        prepare_phase_us: u64,
        query_phase_us: u64,
        fetch_phase_us: u64,
    ) -> QueryProfile {
        QueryProfile {
            trace_id: self.trace_id.clone(),
            namespace: self.namespace.clone(),
            timestamp_ms: self.timestamp_ms,
            cache_status,
            total_us,
            result_count,
            prepare_phase_us,
            query_phase_us,
            manifest_us: self.manifest_us.load(Ordering::Relaxed),
            wal_replay_us: self.wal_replay_us.load(Ordering::Relaxed),
            filter_us: self.filter_us.load(Ordering::Relaxed),
            bm25_us: self.bm25_us.load(Ordering::Relaxed),
            vec_coarse_us: self.vec_coarse_us.load(Ordering::Relaxed),
            vec_part_io_us: self.vec_part_io_us.load(Ordering::Relaxed),
            vec_fastscan_us: self.vec_fastscan_us.load(Ordering::Relaxed),
            rrf_decay_us: self.rrf_decay_us.load(Ordering::Relaxed),
            fetch_phase_us,
            rerank_io_us: self.rerank_io_us.load(Ordering::Relaxed),
            rerank_cpu_us: self.rerank_cpu_us.load(Ordering::Relaxed),
            doc_hydrate_us: self.doc_hydrate_us.load(Ordering::Relaxed),
            snippet_us: self.snippet_us.load(Ordering::Relaxed),
            io_queue_wait_us: self.io_queue_wait_us.load(Ordering::Relaxed),
            cpu_queue_wait_us: self.cpu_queue_wait_us.load(Ordering::Relaxed),
            head_gzip_ns: self.head_gzip_ns.load(Ordering::Relaxed),
            head_gzip_bytes: self.head_gzip_bytes.load(Ordering::Relaxed),
            ivf_window_hits: self.ivf_window_hits.load(Ordering::Relaxed),
            ivf_base_gap_bytes: self.ivf_base_gap_bytes.load(Ordering::Relaxed),
            ivf_extra_gap_bytes: self.ivf_extra_gap_bytes.load(Ordering::Relaxed),
            partitions_probed: self.partitions_probed.load(Ordering::Relaxed),
            partitions_pruned: self.partitions_pruned.load(Ordering::Relaxed),
            partitions_cache_hit: self.partitions_cache_hit.load(Ordering::Relaxed),
            partitions_fetched: self.partitions_fetched.load(Ordering::Relaxed),
            candidates_stage1: self.candidates_stage1.load(Ordering::Relaxed),
            reranked_exact: self.reranked_exact.load(Ordering::Relaxed),
            bytes_downloaded: self.bytes_downloaded.load(Ordering::Relaxed),
            range_gets: self.range_gets.load(Ordering::Relaxed),
            range_peak_inflight: self.range_peak_inflight.load(Ordering::Relaxed),
            range_peak_bytes: self.range_peak_bytes.load(Ordering::Relaxed),
            range_width_reductions: self.range_width_reductions.load(Ordering::Relaxed),
            peak_mem_bytes: self.peak_mem_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Bounded ring buffer capturing slow queries exceeding `slow_query_threshold_ms`.
pub struct SlowQueryRing {
    threshold_us: u64,
    cap: usize,
    entries: Mutex<VecDeque<QueryProfile>>,
}

impl SlowQueryRing {
    pub fn new(threshold_ms: u64, max_entries: usize) -> Self {
        Self {
            threshold_us: threshold_ms.saturating_mul(1000),
            cap: max_entries.max(1),
            entries: Mutex::new(VecDeque::new()),
        }
    }

    pub fn maybe_record(&self, profile: &QueryProfile) {
        if profile.total_us < self.threshold_us {
            return;
        }
        let mut q = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() >= self.cap {
            q.pop_front();
        }
        q.push_back(profile.clone());
    }

    pub fn snapshot(&self) -> Vec<QueryProfile> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect()
    }
}
