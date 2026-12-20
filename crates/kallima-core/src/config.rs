use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Top-level Kallima configuration (defaults tuned for 2C2G low-resource safety).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    #[serde(default)]
    pub compaction: CompactionConfig,
    #[serde(default)]
    pub write: WriteConfig,
    #[serde(default)]
    pub io: IoConfig,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default = "default_fulltext_engine")]
    pub default_fulltext_engine: String,
    #[serde(default = "default_vector_engine")]
    pub default_vector_engine: String,
    #[serde(default = "crate::types::default_tokenizer_id")]
    pub default_tokenizer: String,
    /// Optional global fallback quota applied to namespaces without a per-namespace Manifest quota.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_quota: Option<crate::governance::NamespaceQuota>,
    /// Bounded LRU capacity for per-namespace usage metering & sliding rate windows (default: 4096).
    #[serde(default = "default_usage_max_tracked_namespaces")]
    pub usage_max_tracked_namespaces: usize,
}

fn default_fulltext_engine() -> String {
    "tantivy-split-v1".to_string()
}

fn default_vector_engine() -> String {
    "flat-sq8-v1".to_string()
}

fn default_usage_max_tracked_namespaces() -> usize {
    4096
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            storage: StorageConfig::default(),
            cache: CacheConfig::default(),
            compaction: CompactionConfig::default(),
            write: WriteConfig::default(),
            io: IoConfig::default(),
            scheduler: SchedulerConfig::default(),
            default_fulltext_engine: default_fulltext_engine(),
            default_vector_engine: default_vector_engine(),
            default_tokenizer: crate::types::default_tokenizer_id(),
            default_quota: None,
            usage_max_tracked_namespaces: default_usage_max_tracked_namespaces(),
        }
    }
}

impl EngineConfig {
    /// Production preset: identical to `EngineConfig::default()` but with the autonomous
    /// maintenance scheduler (auto-compaction + budgeted orphan sweeps) opted in.
    pub fn production_defaults() -> Self {
        Self {
            scheduler: SchedulerConfig {
                auto_compact: true,
                auto_orphan_sweep: true,
                ..SchedulerConfig::default()
            },
            ..Self::default()
        }
    }

    pub fn from_toml_str(s: &str) -> crate::error::Result<Self> {
        toml::from_str(s).map_err(|e| crate::error::KallimaError::InvalidArgument(e.to_string()))
    }

    pub fn from_toml_file(path: impl AsRef<std::path::Path>) -> crate::error::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum StorageConfig {
    Local {
        local_root: PathBuf,
    },
    S3 {
        bucket: String,
        #[serde(default = "default_region")]
        region: String,
        endpoint: Option<String>,
        access_key_id: Option<String>,
        secret_access_key: Option<String>,
        #[serde(default)]
        allow_http: bool,
        #[serde(default)]
        virtual_hosted_style: bool,
        prefix: Option<String>,
    },
    /// Native Aliyun OSS backend (uses OpenDAL `services-oss` so `PutMode::Create` maps to
    /// atomic `x-oss-forbid-overwrite: true` instead of unsupported S3 `If-None-Match: *`).
    Oss {
        bucket: String,
        endpoint: String,
        access_key_id: Option<String>,
        access_key_secret: Option<String>,
        prefix: Option<String>,
    },
    /// Native Tencent COS backend (uses OpenDAL `services-cos` -> `x-cos-forbid-overwrite: true`).
    Cos {
        bucket: String,
        endpoint: String,
        secret_id: Option<String>,
        secret_key: Option<String>,
        prefix: Option<String>,
    },
    /// In-memory object store (ideal for deterministic unit tests and ephemeral demos).
    Memory,
}

impl StorageConfig {
    /// Builds `StorageConfig::Oss` from `KALLIMA_OSS_*` environment variables if `KALLIMA_OSS_BUCKET` is set.
    pub fn oss_from_env() -> Option<Self> {
        let bucket = std::env::var("KALLIMA_OSS_BUCKET")
            .ok()
            .filter(|s| !s.trim().is_empty())?;
        let region = std::env::var("KALLIMA_OSS_REGION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "oss-cn-hangzhou".to_string());
        let endpoint = std::env::var("KALLIMA_OSS_ENDPOINT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                let r = if region.starts_with("oss-") {
                    region
                } else {
                    format!("oss-{region}")
                };
                format!("https://{r}.aliyuncs.com")
            });
        let access_key_id = std::env::var("KALLIMA_OSS_ACCESS_KEY_ID")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let access_key_secret = std::env::var("KALLIMA_OSS_SECRET_ACCESS_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let prefix = std::env::var("KALLIMA_OSS_PREFIX")
            .ok()
            .filter(|s| !s.trim().is_empty());

        Some(StorageConfig::Oss {
            bucket,
            endpoint,
            access_key_id,
            access_key_secret,
            prefix,
        })
    }
}

fn default_region() -> String {
    "us-east-1".to_string()
}

impl Default for StorageConfig {
    fn default() -> Self {
        StorageConfig::Local {
            local_root: PathBuf::from("./data/object_store"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    pub dir: PathBuf,
    /// Local ephemeral disk LRU cap in bytes (2C2G default: 2 GiB).
    pub max_disk_bytes: u64,
    /// Max concurrently open hot namespace readers (2C2G default: 64).
    pub max_hot_namespaces: usize,
    /// Idle timeout before unloading hot RAM handles back to Warm state.
    pub idle_unload_secs: u64,
    /// Eventual-consistency freshness window in milliseconds (default: 5000 ms).
    #[serde(default = "default_eventual_window_ms")]
    pub eventual_window_ms: i64,
    /// Max concurrently open read-only historical snapshot handles for `as_of` queries (default: 16).
    #[serde(default = "default_max_snapshot_handles")]
    pub max_snapshot_handles: usize,
}

fn default_eventual_window_ms() -> i64 {
    5_000
}

fn default_max_snapshot_handles() -> usize {
    16
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("./data/cache"),
            max_disk_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            max_hot_namespaces: 64,
            idle_unload_secs: 45,
            eventual_window_ms: default_eventual_window_ms(),
            max_snapshot_handles: default_max_snapshot_handles(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionConfig {
    /// Strict concurrency cap (2C2G default: 1 to avoid concurrent IndexWriter OOM).
    pub concurrency: usize,
    /// Memory budget passed to FullTextBackend::build (default: 15 MiB).
    pub writer_memory_bytes: usize,
    /// Trigger compaction when uncompacted WAL count reaches this threshold.
    pub wal_count_threshold: usize,
    /// Trigger compaction when uncompacted WAL bytes reach this threshold.
    pub wal_bytes_threshold: usize,
    /// Grace period before deleting superseded .kseg and WAL objects (avoids reader 404 window).
    pub gc_grace_period_secs: u64,
    /// Max immutable LSM segments per namespace before forcing a wider tier merge (default: 4).
    #[serde(default = "default_max_segments")]
    pub max_segments: usize,
    /// Geometric size ratio between adjacent LSM tiers (`older.live_docs >= ratio * newer_docs`, default: 4).
    #[serde(default = "default_tier_size_ratio")]
    pub tier_size_ratio: usize,
}

fn default_max_segments() -> usize {
    4
}

fn default_tier_size_ratio() -> usize {
    4
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 16,
            wal_bytes_threshold: 4 * 1024 * 1024,
            gc_grace_period_secs: 300,
            max_segments: default_max_segments(),
            tier_size_ratio: default_tier_size_ratio(),
        }
    }
}

/// Write-path coalescing (Group Commit) and `DeltaOverlay` memory backpressure settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteConfig {
    /// Micro-batch coalescing window in milliseconds (`0` = immediate direct write).
    /// When `> 0`, concurrent `upsert` / `patch` / `delete` calls on the same namespace coalesce
    /// into a single Conditional Put WAL object (reducing object-store PUT fees & OCC retries).
    #[serde(default)]
    pub group_commit_ms: u64,
    /// Flush a coalescing group immediately once queued operations reach this count (default: 256).
    #[serde(default = "default_group_commit_max_ops")]
    pub group_commit_max_ops: usize,
    /// Flush a coalescing group immediately once queued estimated bytes reach this cap (default: 1 MiB).
    #[serde(default = "default_group_commit_max_bytes")]
    pub group_commit_max_bytes: usize,
    /// Per-namespace `DeltaOverlay` heap soft limit in bytes (2C2G default: 16 MiB; `0` disables).
    /// When exceeded with uncompacted WALs present, triggers synchronous compaction backpressure.
    #[serde(default = "default_max_delta_bytes_per_ns")]
    pub max_delta_bytes_per_ns: usize,
    /// Global `DeltaOverlay` heap cap across all Hot namespaces (2C2G default: 64 MiB; `0` disables).
    /// When exceeded, synchronously compacts the heaviest uncompacted namespace to bound RAM.
    #[serde(default = "default_max_total_delta_bytes")]
    pub max_total_delta_bytes: usize,
}

fn default_group_commit_max_ops() -> usize {
    256
}

fn default_group_commit_max_bytes() -> usize {
    1024 * 1024 // 1 MiB
}

fn default_max_delta_bytes_per_ns() -> usize {
    16 * 1024 * 1024 // 16 MiB
}

fn default_max_total_delta_bytes() -> usize {
    64 * 1024 * 1024 // 64 MiB
}

impl Default for WriteConfig {
    fn default() -> Self {
        Self {
            group_commit_ms: 0,
            group_commit_max_ops: default_group_commit_max_ops(),
            group_commit_max_bytes: default_group_commit_max_bytes(),
            max_delta_bytes_per_ns: default_max_delta_bytes_per_ns(),
            max_total_delta_bytes: default_max_total_delta_bytes(),
        }
    }
}

/// Layer 1 async IO scheduler knobs (priority isolation, transient-error retry, Range fan-out).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IoConfig {
    /// Max concurrent foreground read/metadata calls (default: 16).
    #[serde(default = "default_fg_io_concurrency")]
    pub max_foreground_concurrency: usize,
    /// Max concurrent background compaction/GC IO calls (default: 2 on 2C2G).
    #[serde(default = "default_bg_io_concurrency")]
    pub max_background_concurrency: usize,
    /// Max concurrent `get_range` requests fanned out across LSM segments (default: 4).
    #[serde(default = "default_max_parallel_ranges")]
    pub max_parallel_ranges: usize,
    /// Gap threshold in bytes for coalescing adjacent `.kseg v2` Range entries (default: 8 KiB).
    #[serde(default = "default_range_coalesce_gap_bytes")]
    pub range_coalesce_gap_bytes: u64,
    /// Max retries for transient 429/500/503/network errors (default: 3; 0 disables).
    #[serde(default = "default_io_max_retries")]
    pub max_retries: usize,
    /// Initial retry backoff in milliseconds (exponential with jitter, default: 25 ms).
    #[serde(default = "default_io_retry_base_ms")]
    pub retry_base_ms: u64,
}

fn default_fg_io_concurrency() -> usize {
    16
}

fn default_bg_io_concurrency() -> usize {
    2
}

fn default_max_parallel_ranges() -> usize {
    4
}

fn default_range_coalesce_gap_bytes() -> u64 {
    8 * 1024
}

fn default_io_max_retries() -> usize {
    3
}

fn default_io_retry_base_ms() -> u64 {
    25
}

impl Default for IoConfig {
    fn default() -> Self {
        Self {
            max_foreground_concurrency: default_fg_io_concurrency(),
            max_background_concurrency: default_bg_io_concurrency(),
            max_parallel_ranges: default_max_parallel_ranges(),
            range_coalesce_gap_bytes: default_range_coalesce_gap_bytes(),
            max_retries: default_io_max_retries(),
            retry_base_ms: default_io_retry_base_ms(),
        }
    }
}

/// Layer 4 autonomous maintenance scheduler knobs.
///
/// `auto_compact` / `auto_orphan_sweep` default to `false` so existing deterministic tests
/// (which assert exact WAL counts / manifest epochs before calling `compact()`) stay surprise-free;
/// opt in via `EngineConfig::production_defaults()` or explicit fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Enable event-driven background auto-compaction for dirty active namespaces (default: false).
    #[serde(default)]
    pub auto_compact: bool,
    /// Minimum interval between scheduler ticks in ms (default: 500 ms).
    #[serde(default = "default_scheduler_tick_ms")]
    pub tick_interval_ms: u64,
    /// Enable budgeted background orphan sweep over locally touched namespaces (default: false).
    #[serde(default)]
    pub auto_orphan_sweep: bool,
    /// Minimum interval between orphan sweeps of the same namespace in secs (default: 3600).
    #[serde(default = "default_orphan_sweep_interval_secs")]
    pub orphan_sweep_interval_secs: u64,
    /// Hard cap on `LIST` calls per minute spent by background orphan sweeper (default: 30).
    #[serde(default = "default_max_orphan_list_per_min")]
    pub max_orphan_list_per_min: u32,
    /// Tombstone ratio triggering proactive major compaction (default: 0.25).
    #[serde(default = "default_tombstone_trigger_ratio")]
    pub tombstone_trigger_ratio: f64,
}

fn default_scheduler_tick_ms() -> u64 {
    500
}

fn default_orphan_sweep_interval_secs() -> u64 {
    3600
}

fn default_max_orphan_list_per_min() -> u32 {
    30
}

fn default_tombstone_trigger_ratio() -> f64 {
    0.25
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            auto_compact: false,
            tick_interval_ms: default_scheduler_tick_ms(),
            auto_orphan_sweep: false,
            orphan_sweep_interval_secs: default_orphan_sweep_interval_secs(),
            max_orphan_list_per_min: default_max_orphan_list_per_min(),
            tombstone_trigger_ratio: default_tombstone_trigger_ratio(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_example_toml_parses() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.example.toml");
        let cfg = EngineConfig::from_toml_file(path).unwrap();
        assert_eq!(cfg.default_fulltext_engine, "tantivy-split-v1");
        assert_eq!(cfg.default_vector_engine, "flat-sq8-v1");
        assert_eq!(cfg.cache.max_hot_namespaces, 64);
        assert_eq!(cfg.compaction.concurrency, 1);
        assert_eq!(cfg.write.group_commit_ms, 0);
        assert_eq!(cfg.write.max_delta_bytes_per_ns, 16 * 1024 * 1024);
        assert_eq!(cfg.write.max_total_delta_bytes, 64 * 1024 * 1024);
        assert_eq!(cfg.io.max_parallel_ranges, 4);
        assert_eq!(cfg.io.max_background_concurrency, 2);
        assert_eq!(cfg.io.max_retries, 3);
        assert_eq!(cfg.scheduler.tick_interval_ms, 500);
        assert_eq!(cfg.scheduler.max_orphan_list_per_min, 30);
        assert!(!cfg.scheduler.auto_compact && !cfg.scheduler.auto_orphan_sweep);
    }

    #[test]
    fn test_io_and_scheduler_defaults_are_backward_compatible_and_production_opts_in() {
        let legacy = r#"
            [storage]
            backend = "memory"
        "#;
        let cfg = EngineConfig::from_toml_str(legacy).unwrap();
        assert_eq!(cfg.io.max_foreground_concurrency, 16);
        assert_eq!(cfg.io.range_coalesce_gap_bytes, 8 * 1024);
        assert_eq!(cfg.io.retry_base_ms, 25);
        assert_eq!(cfg.scheduler.tombstone_trigger_ratio, 0.25);
        assert_eq!(cfg.scheduler.orphan_sweep_interval_secs, 3600);

        let prod = EngineConfig::production_defaults();
        assert!(prod.scheduler.auto_compact && prod.scheduler.auto_orphan_sweep);
        assert_eq!(
            prod.io.max_parallel_ranges,
            EngineConfig::default().io.max_parallel_ranges
        );
    }
}
