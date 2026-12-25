//! Full-stack observability hub aggregating rolling latency heatmaps, Prometheus histograms,
//! and the bounded slow-query ring.

pub mod heatmap;
pub(crate) mod lazy;
pub mod profile;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use crate::cache::CacheStatus;
use crate::clock::Clock;
use crate::config::ObservabilityConfig;

pub use heatmap::{
    bucket_index_for_us, HeatmapSlotSnapshot, HeatmapSnapshot, HistogramSnapshot, LogHistogram,
    RollingHeatmap, HISTOGRAM_BOUNDS_US, HISTOGRAM_BUCKETS,
};
pub use profile::{QueryProfile, QueryProfileCollector, SlowQueryRing};

pub const HEATMAP_METRICS: [&str; 10] = [
    "query_e2e_hot",
    "query_e2e_warm",
    "query_e2e_cold",
    "query_phase",
    "fetch_phase",
    "storage_fg",
    "storage_bg",
    "io_queue_wait",
    "cpu_queue_wait",
    "prepare_phase",
];

/// Central per-engine observability hub for rolling heatmaps, Prometheus histograms, and slow queries.
pub struct ObservabilityHub {
    heatmaps: HashMap<&'static str, Arc<RollingHeatmap>>,
    slow_queries: SlowQueryRing,
}

impl ObservabilityHub {
    pub fn new(cfg: &ObservabilityConfig, clock: Arc<dyn Clock>) -> Arc<Self> {
        let mut heatmaps = HashMap::with_capacity(HEATMAP_METRICS.len());
        for &name in &HEATMAP_METRICS {
            heatmaps.insert(
                name,
                Arc::new(RollingHeatmap::new(
                    name,
                    cfg.heatmap_slot_secs,
                    cfg.heatmap_slots,
                    clock.clone(),
                )),
            );
        }
        Arc::new(Self {
            heatmaps,
            slow_queries: SlowQueryRing::new(cfg.slow_query_threshold_ms, cfg.max_slow_queries),
        })
    }

    #[inline]
    pub fn record_latency_us(&self, metric: &str, us: u64) {
        if let Some(hm) = self.heatmaps.get(metric) {
            hm.record_us(us);
        }
    }

    /// Records a finalized query profile across tier E2E, Query Phase, Fetch Phase heatmaps,
    /// and appends to the bounded slow-query ring if above threshold.
    pub fn record_query_profile(&self, profile: &QueryProfile) {
        let tier_metric = match profile.cache_status {
            CacheStatus::Hot => "query_e2e_hot",
            CacheStatus::Warm => "query_e2e_warm",
            CacheStatus::Cold => "query_e2e_cold",
        };
        self.record_latency_us(tier_metric, profile.total_us);
        self.record_latency_us("prepare_phase", profile.prepare_phase_us);
        self.record_latency_us("query_phase", profile.query_phase_us);
        self.record_latency_us("fetch_phase", profile.fetch_phase_us);
        self.slow_queries.maybe_record(profile);
    }

    pub fn available_metrics(&self) -> Vec<&'static str> {
        HEATMAP_METRICS.to_vec()
    }

    pub fn heatmap(&self, metric: &str) -> Option<HeatmapSnapshot> {
        self.heatmaps.get(metric).map(|h| h.snapshot())
    }

    pub fn heatmap_ascii(&self, metric: &str) -> Option<String> {
        self.heatmaps.get(metric).map(|h| h.render_ascii())
    }

    pub fn heatmap_html(&self, metric: &str) -> Option<String> {
        self.heatmaps.get(metric).map(|h| h.render_html())
    }

    pub fn slow_queries(&self) -> Vec<QueryProfile> {
        self.slow_queries.snapshot()
    }

    /// Appends all cumulative latency histograms in standard Prometheus 0.0.4 format (`_bucket`/`_sum`/`_count`).
    pub fn append_prometheus_histograms(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "# HELP kallima_query_e2e_us End-to-end query latency histogram in microseconds by cache tier."
        );
        let _ = writeln!(out, "# TYPE kallima_query_e2e_us histogram");
        for (metric, tier) in [
            ("query_e2e_hot", "hot"),
            ("query_e2e_warm", "warm"),
            ("query_e2e_cold", "cold"),
        ] {
            if let Some(hm) = self.heatmaps.get(metric) {
                hm.cumulative().append_prometheus(
                    out,
                    "kallima_query_e2e_us",
                    Some(&format!("tier=\"{tier}\"")),
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP kallima_prepare_phase_us Read view preparation latency in microseconds."
        );
        let _ = writeln!(out, "# TYPE kallima_prepare_phase_us histogram");
        if let Some(hm) = self.heatmaps.get("prepare_phase") {
            hm.cumulative()
                .append_prometheus(out, "kallima_prepare_phase_us", None);
        }

        let _ = writeln!(
            out,
            "# HELP kallima_query_phase_us Query phase (search/scoring/RRF) latency histogram in microseconds."
        );
        let _ = writeln!(out, "# TYPE kallima_query_phase_us histogram");
        if let Some(hm) = self.heatmaps.get("query_phase") {
            hm.cumulative()
                .append_prometheus(out, "kallima_query_phase_us", None);
        }

        let _ = writeln!(
            out,
            "# HELP kallima_fetch_phase_us Fetch phase (exact rerank/hydration/snippet) latency histogram in microseconds."
        );
        let _ = writeln!(out, "# TYPE kallima_fetch_phase_us histogram");
        if let Some(hm) = self.heatmaps.get("fetch_phase") {
            hm.cumulative()
                .append_prometheus(out, "kallima_fetch_phase_us", None);
        }

        let _ = writeln!(
            out,
            "# HELP kallima_storage_op_us Object-storage operation latency histogram in microseconds by priority class."
        );
        let _ = writeln!(out, "# TYPE kallima_storage_op_us histogram");
        for (metric, prio) in [("storage_fg", "foreground"), ("storage_bg", "background")] {
            if let Some(hm) = self.heatmaps.get(metric) {
                hm.cumulative().append_prometheus(
                    out,
                    "kallima_storage_op_us",
                    Some(&format!("prio=\"{prio}\"")),
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP kallima_queue_wait_us Queue wait latency histogram in microseconds by scheduler pool."
        );
        let _ = writeln!(out, "# TYPE kallima_queue_wait_us histogram");
        for (metric, kind) in [("io_queue_wait", "io"), ("cpu_queue_wait", "cpu")] {
            if let Some(hm) = self.heatmaps.get(metric) {
                hm.cumulative().append_prometheus(
                    out,
                    "kallima_queue_wait_us",
                    Some(&format!("kind=\"{kind}\"")),
                );
            }
        }
    }
}
