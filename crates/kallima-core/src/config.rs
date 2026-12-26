use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Optional disk admission policy for immutable raw vector rows.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankDiskCache {
    #[default]
    Off,
    Always,
    Repeated,
}

/// Top-level Kallima configuration (defaults tuned for 2C2G low-resource safety).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    /// Reuse exact vector rows under the existing disk cap. Off by default.
    #[serde(default)]
    pub rerank_disk_cache: RerankDiskCache,
    #[serde(default)]
    pub compaction: CompactionConfig,
    #[serde(default)]
    pub write: WriteConfig,
    #[serde(default)]
    pub io: IoConfig,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub observability: ObservabilityConfig,
    #[serde(default)]
    pub guardrails: QueryGuardrailsConfig,
    #[serde(default = "default_fulltext_engine")]
    pub default_fulltext_engine: String,
    #[serde(default = "default_vector_engine")]
    pub default_vector_engine: String,
    /// Allow extra IVF probes for ambiguous high-dimensional cosine queries.
    /// Multiple segments share up to 24 optional probes beyond their normal
    /// prefixes. Off by default because wider searches may need more Range reads.
    #[serde(default)]
    pub adaptive_ivf_probes: bool,
    /// Opt in to wider low-dimensional 2-bit cosine probes (1–8, 1 disables).
    /// Only unfiltered primary exact queries with at most 8 immutable segments
    /// and top_k <= 32 qualify. Increasing this can add substantial Range IO.
    /// Flat v1 retains max(64, 4 * top_k) rows on both paths, half the
    /// default mmap window. Recall can change after a full warm-up compared
    /// to default settings. Budget failures abort instead of reducing probes.
    #[serde(default = "default_low_dim_ivf_probe_multiplier")]
    pub low_dim_ivf_probe_multiplier: usize,
    /// Approximate global probing, off by default. Requires a low-dimensional
    /// probe multiplier of 4, an unfiltered primary cosine query with exact
    /// reranking and 2–8 fully visible, homogeneous flat 2-bit KRBQ segments.
    /// Keep the first three waves per segment and the highest-scoring half
    /// of the fourth wave across segments by centroid score, rounded up.
    /// Exact rerank limits stay unchanged. Recall may decrease.
    #[serde(default)]
    pub global_ivf_probes: bool,
    /// Pool the exact row budget across eligible remote two-bit IVF segments.
    /// Opt in only after measuring recall with the target embedding model.
    #[serde(default)]
    pub shared_ivf_rerank: bool,
    /// Keep at most one shared IVF candidate window per engine. The exact
    /// query vector stays in memory until replacement or engine drop.
    #[serde(default)]
    pub reuse_ivf_window: bool,
    /// At build time place similar flat 2-bit cosine IVF partitions next
    /// to one another. Upgrade all readers before enabling this format flag.
    #[serde(default)]
    pub cluster_ivf_partitions: bool,
    /// Maximum simultaneous lazy IVF segment searches (1, 2 or 4). All segments
    /// share one query's Range slots, byte limits and CPU coordinator.
    #[serde(default = "default_lazy_vector_concurrency")]
    pub lazy_vector_concurrency: usize,
    #[serde(default = "crate::types::default_tokenizer_id")]
    pub default_tokenizer: String,
    /// Optional global fallback quota applied to namespaces without a per-namespace Manifest quota.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_quota: Option<NamespaceQuota>,
    /// Publish bounded exact scalar sets on compaction and use them to skip
    /// disjoint segments during filtered search. Old segments remain readable.
    #[serde(default)]
    pub scalar_segment_pruning: bool,
    /// Bounded LRU capacity for per-namespace usage metering & sliding rate windows (default: 4096).
    #[serde(default = "default_usage_max_tracked_namespaces")]
    pub usage_max_tracked_namespaces: usize,
    /// Optional client-side `KENC v1` chunked AES-256-GCM BYOK encryption configuration.
    #[serde(default)]
    pub encryption: EncryptionConfig,
}

/// Per-namespace multi-tenant resource caps (persisted in `Manifest.quota` or `EngineConfig.default_quota`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceQuota {
    /// Maximum live document count allowed in this namespace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_docs: Option<u64>,
    /// Maximum total remote storage bytes (compacted `.kseg` + pending WAL bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_bytes: Option<u64>,
    /// Maximum uncompacted WAL bytes allowed before writes are rejected until compaction runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wal_pending_bytes: Option<u64>,
    /// Maximum read operations (`query` / `scan` / `aggregate` / `get` / `count`) per sliding 1-second window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_qps: Option<u32>,
    /// Maximum object-storage egress bytes downloaded for this namespace per sliding 60-second window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_egress_bytes_per_min: Option<u64>,
}

impl NamespaceQuota {
    pub fn is_empty(&self) -> bool {
        self.max_docs.is_none()
            && self.max_storage_bytes.is_none()
            && self.max_wal_pending_bytes.is_none()
            && self.max_qps.is_none()
            && self.max_egress_bytes_per_min.is_none()
    }
}

/// Optional client-side envelope encryption (`KENC v1`, 64 KiB AES-256-GCM block framing).
/// Disabled by default (`master_key_hex == None` -> 0 bytes / 0 CPU overhead).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EncryptionConfig {
    /// Optional 64-char hex-encoded 256-bit default master KEK (`32` bytes).
    /// When set, `KallimaEngine::open` initializes an [`InMemoryKeyProvider`] with this fallback KEK
    /// (and per-tenant keys can be added/rotated/revoked at runtime).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_key_hex: Option<String>,
    /// Logical key identifier for `master_key_hex` (default: `"default-kek"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
}

fn default_fulltext_engine() -> String {
    "tantivy-split-v1".to_string()
}

fn default_vector_engine() -> String {
    "flat-sq8-v1".to_string()
}

fn default_low_dim_ivf_probe_multiplier() -> usize {
    1
}

fn default_lazy_vector_concurrency() -> usize {
    1
}

fn default_usage_max_tracked_namespaces() -> usize {
    4096
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            storage: StorageConfig::default(),
            cache: CacheConfig::default(),
            rerank_disk_cache: RerankDiskCache::Off,
            compaction: CompactionConfig::default(),
            write: WriteConfig::default(),
            io: IoConfig::default(),
            scheduler: SchedulerConfig::default(),
            runtime: RuntimeConfig::default(),
            observability: ObservabilityConfig::default(),
            guardrails: QueryGuardrailsConfig::default(),
            default_fulltext_engine: default_fulltext_engine(),
            default_vector_engine: default_vector_engine(),
            adaptive_ivf_probes: false,
            low_dim_ivf_probe_multiplier: default_low_dim_ivf_probe_multiplier(),
            global_ivf_probes: false,
            shared_ivf_rerank: false,
            reuse_ivf_window: false,
            cluster_ivf_partitions: false,
            lazy_vector_concurrency: default_lazy_vector_concurrency(),
            default_tokenizer: crate::types::default_tokenizer_id(),
            default_quota: None,
            scalar_segment_pruning: false,
            usage_max_tracked_namespaces: default_usage_max_tracked_namespaces(),
            encryption: EncryptionConfig::default(),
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

    /// Parses a Kallima storage URI (`local://...`, bare directory path, `oss://bucket[/prefix]`,
    /// `s3://bucket[/prefix]`, `cos://bucket[/prefix]`, or `:memory:` / `memory://`) into a
    /// [`StorageConfig`], honoring optional CLI/env overrides.
    pub fn from_uri(uri: &str, opts: &StorageUriOptions) -> crate::error::Result<Self> {
        let trimmed = uri.trim();
        if trimmed.is_empty() {
            return Err(crate::error::KallimaError::InvalidArgument(
                "storage URI must not be empty".into(),
            ));
        }
        if trimmed == ":memory:" || trimmed == "memory://" {
            return Ok(StorageConfig::Memory);
        }

        if let Some(rest) = trimmed.strip_prefix("oss://") {
            let (bucket, prefix) = split_bucket_and_prefix(rest, opts.prefix.as_deref())?;
            let region = opts
                .region
                .clone()
                .or_else(|| env_non_empty("KALLIMA_OSS_REGION"))
                .unwrap_or_else(|| "oss-cn-hangzhou".to_string());
            let norm_region = if region.starts_with("oss-") {
                region
            } else {
                format!("oss-{region}")
            };
            let endpoint = opts
                .endpoint
                .clone()
                .or_else(|| env_non_empty("KALLIMA_OSS_ENDPOINT"))
                .unwrap_or_else(|| format!("https://{norm_region}.aliyuncs.com"));
            let access_key_id = opts
                .access_key_id
                .clone()
                .or_else(|| env_non_empty("KALLIMA_OSS_ACCESS_KEY_ID"));
            let access_key_secret = opts
                .secret_access_key
                .clone()
                .or_else(|| env_non_empty("KALLIMA_OSS_SECRET_ACCESS_KEY"));
            return Ok(StorageConfig::Oss {
                bucket,
                endpoint,
                access_key_id,
                access_key_secret,
                prefix,
            });
        }

        if let Some(rest) = trimmed.strip_prefix("cos://") {
            let (bucket, prefix) = split_bucket_and_prefix(rest, opts.prefix.as_deref())?;
            let region = opts
                .region
                .clone()
                .or_else(|| env_non_empty("KALLIMA_COS_REGION"))
                .unwrap_or_else(|| "ap-guangzhou".to_string());
            let endpoint = opts
                .endpoint
                .clone()
                .or_else(|| env_non_empty("KALLIMA_COS_ENDPOINT"))
                .unwrap_or_else(|| format!("https://cos.{region}.myqcloud.com"));
            let secret_id = opts
                .access_key_id
                .clone()
                .or_else(|| env_non_empty("KALLIMA_COS_SECRET_ID"));
            let secret_key = opts
                .secret_access_key
                .clone()
                .or_else(|| env_non_empty("KALLIMA_COS_SECRET_KEY"));
            return Ok(StorageConfig::Cos {
                bucket,
                endpoint,
                secret_id,
                secret_key,
                prefix,
            });
        }

        if let Some(rest) = trimmed.strip_prefix("s3://") {
            let (bucket, prefix) = split_bucket_and_prefix(rest, opts.prefix.as_deref())?;
            let region = opts
                .region
                .clone()
                .or_else(|| env_non_empty("KALLIMA_S3_REGION"))
                .or_else(|| env_non_empty("AWS_REGION"))
                .unwrap_or_else(default_region);
            let endpoint = opts
                .endpoint
                .clone()
                .or_else(|| env_non_empty("KALLIMA_S3_ENDPOINT"))
                .or_else(|| env_non_empty("AWS_ENDPOINT_URL"));
            let access_key_id = opts
                .access_key_id
                .clone()
                .or_else(|| env_non_empty("KALLIMA_S3_ACCESS_KEY_ID"))
                .or_else(|| env_non_empty("AWS_ACCESS_KEY_ID"));
            let secret_access_key = opts
                .secret_access_key
                .clone()
                .or_else(|| env_non_empty("KALLIMA_S3_SECRET_ACCESS_KEY"))
                .or_else(|| env_non_empty("AWS_SECRET_ACCESS_KEY"));
            let allow_http = opts.allow_http
                || endpoint
                    .as_deref()
                    .is_some_and(|e| e.starts_with("http://"));
            return Ok(StorageConfig::S3 {
                bucket,
                region,
                endpoint,
                access_key_id,
                secret_access_key,
                allow_http,
                virtual_hosted_style: opts.virtual_hosted_style,
                prefix,
            });
        }

        if let Some(scheme_pos) = trimmed.find("://") {
            let scheme = &trimmed[..scheme_pos];
            if scheme != "local" && scheme != "file" {
                return Err(crate::error::KallimaError::InvalidArgument(format!(
                    "unsupported storage URI scheme '{scheme}://'; expected local://, oss://, s3://, cos://, or :memory:"
                )));
            }
        }

        let raw_path = trimmed
            .strip_prefix("local://")
            .or_else(|| trimmed.strip_prefix("file://"))
            .unwrap_or(trimmed);
        if raw_path.is_empty() {
            return Err(crate::error::KallimaError::InvalidArgument(
                "local storage URI must include a directory path".into(),
            ));
        }
        let base = PathBuf::from(raw_path);
        // Support both Rust `local_root` (`<dir>/ns/...`) and Python SDK layout (`<dir>/objects/ns/...`).
        let objects_sub = base.join("objects");
        let local_root = if !base.join("ns").exists() && objects_sub.is_dir() {
            objects_sub
        } else {
            base
        };
        Ok(StorageConfig::Local { local_root })
    }
}

/// Optional cloud/object-storage overrides passed to [`StorageConfig::from_uri`].
#[derive(Debug, Clone, Default)]
pub struct StorageUriOptions {
    pub region: Option<String>,
    pub endpoint: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub prefix: Option<String>,
    pub allow_http: bool,
    pub virtual_hosted_style: bool,
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn split_bucket_and_prefix(
    rest: &str,
    explicit_prefix: Option<&str>,
) -> crate::error::Result<(String, Option<String>)> {
    let cleaned = rest.trim_matches('/');
    if cleaned.is_empty() {
        return Err(crate::error::KallimaError::InvalidArgument(
            "object-storage URI must include a bucket name (e.g. 'oss://my-bucket')".into(),
        ));
    }
    let (bucket, uri_prefix) = match cleaned.split_once('/') {
        Some((b, p)) => {
            let trimmed_p = p.trim_matches('/');
            (
                b.to_string(),
                if trimmed_p.is_empty() {
                    None
                } else {
                    Some(trimmed_p.to_string())
                },
            )
        }
        None => (cleaned.to_string(), None),
    };
    let explicit_clean = explicit_prefix
        .map(|p| p.trim_matches('/'))
        .filter(|p| !p.is_empty());
    let merged = match (uri_prefix, explicit_clean) {
        (Some(up), Some(ep)) => Some(format!("{up}/{ep}")),
        (Some(up), None) => Some(up),
        (None, Some(ep)) => Some(ep.to_string()),
        (None, None) => None,
    };
    Ok((bucket, merged))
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
    /// Hard cap for managed cache files in logical bytes (default 2 GiB).
    /// Staging can borrow up to a further min(cap / 4, 128 MiB). Excludes
    /// filesystem overhead, unrelated files and external object storage.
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
    /// Maximum number of namespaces allowed to be pinned in Hot RAM simultaneously (default: 8).
    #[serde(default = "default_max_pinned_namespaces")]
    pub max_pinned_namespaces: usize,
}

fn default_eventual_window_ms() -> i64 {
    5_000
}

fn default_max_snapshot_handles() -> usize {
    16
}

fn default_max_pinned_namespaces() -> usize {
    8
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
            max_pinned_namespaces: default_max_pinned_namespaces(),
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
    /// Per-namespace `DeltaOverlay` write admission limit in bytes (2C2G default: 16 MiB; `0` disables).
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
    /// Max concurrent prewarm/prefetch calls (default: 4).
    #[serde(default = "default_prewarm_io_concurrency")]
    pub max_prewarm_concurrency: usize,
    /// Max concurrent background compaction/GC IO calls (default: 2 on 2C2G).
    #[serde(default = "default_bg_io_concurrency")]
    pub max_background_concurrency: usize,
    /// Native S3 ListObjectsV2 MaxKeys for namespace head discovery (1..=1000).
    /// A complete page saves round trips but lists every matching key on each
    /// refresh. Does not cap maintenance inventories or individual log scans.
    #[serde(default = "default_s3_head_page_keys")]
    pub s3_head_page_keys: usize,
    /// Negotiate gzip for native S3 namespace head pages and group old WAL
    /// names on eligible hot reads. No change to Range GETs or log publication.
    #[serde(default)]
    pub s3_compact_head: bool,
    /// On native S3, allow a larger footer probe and bounded extra gaps
    /// between full IVF leaves in a single batch. Off by default.
    #[serde(default)]
    pub s3_coalesce_ranges: bool,
    /// Max concurrent Range reads per execution context, shared across segments and prefetch batches (default: 4).
    #[serde(default = "default_max_parallel_ranges")]
    pub max_parallel_ranges: usize,
    /// Adapt Range concurrency to measured latency and byte headroom, within
    /// `max_parallel_ranges`. Off by default to preserve fixed fan-out.
    #[serde(default)]
    pub adaptive_ranges: bool,
    /// Gap threshold in bytes for coalescing adjacent `.kseg v2` Range entries (default: 8 KiB).
    #[serde(default = "default_range_coalesce_gap_bytes")]
    pub range_coalesce_gap_bytes: u64,
    /// Upper bound on extra compressed bytes read across gaps between `docs.kcol`
    /// text ranges in one ranked query (default 384 KiB). Only the native S3
    /// backend uses measured latency to bridge gaps. Zero keeps reads exact.
    #[serde(default = "default_docs_range_overfetch_bytes")]
    pub docs_range_overfetch_bytes: u64,
    /// Max retries for transient 429/500/503/network errors (default: 3; 0 disables).
    #[serde(default = "default_io_max_retries")]
    pub max_retries: usize,
    /// Initial retry backoff in milliseconds (exponential with jitter, default: 25 ms).
    #[serde(default = "default_io_retry_base_ms")]
    pub retry_base_ms: u64,
    /// Hard cap on total in-flight object-store payload bytes (2C2G default: 64 MiB).
    #[serde(default = "default_max_inflight_bytes")]
    pub max_inflight_bytes: u64,
    /// Token-bucket bandwidth limit for background compaction/GC transfers in bytes/sec (2C2G default: 32 MiB/s; 0 = unlimited).
    #[serde(default = "default_max_bg_bytes_per_sec")]
    pub max_bg_bytes_per_sec: u64,
    /// Optional hedged-read tail-latency delay in ms for small (< 256 KiB) Foreground Range GETs (0 = disabled).
    #[serde(default)]
    pub hedged_read_delay_ms: u64,
}

fn default_fg_io_concurrency() -> usize {
    16
}

fn default_prewarm_io_concurrency() -> usize {
    4
}

fn default_bg_io_concurrency() -> usize {
    2
}

fn default_s3_head_page_keys() -> usize {
    128
}

fn default_max_parallel_ranges() -> usize {
    4
}

fn default_range_coalesce_gap_bytes() -> u64 {
    8 * 1024
}

fn default_docs_range_overfetch_bytes() -> u64 {
    384 * 1024
}

fn default_io_max_retries() -> usize {
    3
}

fn default_io_retry_base_ms() -> u64 {
    25
}

fn default_max_inflight_bytes() -> u64 {
    64 * 1024 * 1024
}

fn default_max_bg_bytes_per_sec() -> u64 {
    32 * 1024 * 1024
}

impl Default for IoConfig {
    fn default() -> Self {
        Self {
            max_foreground_concurrency: default_fg_io_concurrency(),
            max_prewarm_concurrency: default_prewarm_io_concurrency(),
            max_background_concurrency: default_bg_io_concurrency(),
            s3_head_page_keys: default_s3_head_page_keys(),
            s3_compact_head: false,
            s3_coalesce_ranges: false,
            max_parallel_ranges: default_max_parallel_ranges(),
            adaptive_ranges: false,
            range_coalesce_gap_bytes: default_range_coalesce_gap_bytes(),
            docs_range_overfetch_bytes: default_docs_range_overfetch_bytes(),
            max_retries: default_io_max_retries(),
            retry_base_ms: default_io_retry_base_ms(),
            max_inflight_bytes: default_max_inflight_bytes(),
            max_bg_bytes_per_sec: default_max_bg_bytes_per_sec(),
            hedged_read_delay_ms: 0,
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
    /// Bounded random jitter in ms added to background maintenance ticks to avoid compaction storms (default: 250 ms).
    #[serde(default = "default_scheduler_jitter_max_ms")]
    pub jitter_max_ms: u64,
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

fn default_scheduler_jitter_max_ms() -> u64 {
    250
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
            jitter_max_ms: default_scheduler_jitter_max_ms(),
        }
    }
}

/// Unified memory budget, CPU/IO isolation thread pools, and scan-resistant cache knobs (Slice 11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    /// Global heap budget across all 5 memory pools (2C2G default: 512 MiB).
    #[serde(default = "default_memory_budget_bytes")]
    pub memory_budget_bytes: u64,
    /// Dedicated foreground Query CPU pool threads (2C2G default: 2).
    #[serde(default = "default_query_cpu_threads")]
    pub query_cpu_threads: usize,
    /// Dedicated background Compaction/Build CPU pool threads (2C2G default: 1).
    #[serde(default = "default_bg_cpu_threads")]
    pub bg_cpu_threads: usize,
    /// Bounded queue depth for foreground Query CPU tasks (default: 256).
    #[serde(default = "default_max_query_cpu_queue")]
    pub max_query_cpu_queue: usize,
    /// In-memory scan-resistant `SegmentedBlockCache` budget for KRBQ partitions/headers (2C2G default: 64 MiB).
    #[serde(default = "default_block_cache_bytes")]
    pub block_cache_bytes: u64,
    /// Soft backpressure ratio (`0.0..1.0`) for `DeltaOverlay` heap (default: 0.75 wakes async compaction + gentle pacing).
    #[serde(default = "default_delta_soft_ratio")]
    pub delta_soft_ratio: f64,
    /// Fraction of local disk cache budget reserved for high-priority Metadata artifacts (default: 0.15).
    #[serde(default = "default_metadata_disk_reserve_ratio")]
    pub metadata_disk_reserve_ratio: f64,
}

fn default_memory_budget_bytes() -> u64 {
    512 * 1024 * 1024
}

fn default_query_cpu_threads() -> usize {
    2
}

fn default_bg_cpu_threads() -> usize {
    1
}

fn default_max_query_cpu_queue() -> usize {
    256
}

fn default_block_cache_bytes() -> u64 {
    64 * 1024 * 1024
}

fn default_delta_soft_ratio() -> f64 {
    0.75
}

fn default_metadata_disk_reserve_ratio() -> f64 {
    0.15
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: default_memory_budget_bytes(),
            query_cpu_threads: default_query_cpu_threads(),
            bg_cpu_threads: default_bg_cpu_threads(),
            max_query_cpu_queue: default_max_query_cpu_queue(),
            block_cache_bytes: default_block_cache_bytes(),
            delta_soft_ratio: default_delta_soft_ratio(),
            metadata_disk_reserve_ratio: default_metadata_disk_reserve_ratio(),
        }
    }
}

/// Full-stack latency heatmaps and slow-query ring observability knobs (Slice 11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservabilityConfig {
    /// Queries exceeding this wall-clock duration in ms are recorded in the bounded slow-query ring (default: 250 ms).
    #[serde(default = "default_slow_query_threshold_ms")]
    pub slow_query_threshold_ms: u64,
    /// Maximum slow queries retained in memory (default: 64).
    #[serde(default = "default_max_slow_queries")]
    pub max_slow_queries: usize,
    /// Duration of each time column in rolling latency heatmaps in seconds (default: 10 s).
    #[serde(default = "default_heatmap_slot_secs")]
    pub heatmap_slot_secs: u64,
    /// Number of rolling time columns retained in latency heatmaps (default: 60 slots = 10 min).
    #[serde(default = "default_heatmap_slots")]
    pub heatmap_slots: usize,
}

fn default_slow_query_threshold_ms() -> u64 {
    250
}

fn default_max_slow_queries() -> usize {
    64
}

fn default_heatmap_slot_secs() -> u64 {
    10
}

fn default_heatmap_slots() -> usize {
    60
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            slow_query_threshold_ms: default_slow_query_threshold_ms(),
            max_slow_queries: default_max_slow_queries(),
            heatmap_slot_secs: default_heatmap_slot_secs(),
            heatmap_slots: default_heatmap_slots(),
        }
    }
}

/// ES-style pre-allocation circuit breakers & per-query cooperative resource guardrails (Slice 13).
/// All defaults are tuned for 2C2G serverless safety; `0` disables a specific cap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryGuardrailsConfig {
    /// Maximum `top_k` accepted by `query` (0 = unlimited; default: 10_000).
    #[serde(default = "default_max_top_k")]
    pub max_top_k: usize,
    /// Maximum fuzzy/prefix expanded terms per query term (0 = unlimited; default: 128).
    #[serde(default = "default_max_expanded_terms")]
    pub max_expanded_terms: usize,
    /// Maximum compiled regex NFA/DFA size in bytes (0 = 1 MiB default; default: 1 MiB).
    #[serde(default = "default_max_regex_dfa_bytes")]
    pub max_regex_dfa_bytes: usize,
    /// Maximum namespace fan-out for multi-query operations (0 = unlimited; default: 32).
    #[serde(default = "default_max_multi_query_fanout")]
    pub max_multi_query_fanout: usize,
    /// Check estimated working set against remaining global `MemoryManager` headroom before allocating (default: true).
    #[serde(default = "default_guardrail_true")]
    pub enforce_memory_headroom: bool,
    /// Per-query working-set memory cap in bytes (0 = unlimited; 2C2G default: 64 MiB).
    #[serde(default = "default_max_memory_per_query")]
    pub max_memory_per_query: u64,
    /// Cooperative cap on rows read/scanned per query (0 = unlimited; default: 1_000_000).
    #[serde(default = "default_max_rows_to_read")]
    pub max_rows_to_read: u64,
    /// Cooperative cap on storage/Range bytes downloaded per query (0 = unlimited; default: 128 MiB).
    #[serde(default = "default_max_bytes_to_read")]
    pub max_bytes_to_read: u64,
    /// Optional default per-query execution timeout in milliseconds (`None` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_execution_ms: Option<u64>,
    /// Maximum output rows emitted by `scan` / `execute_plan` / `aggregate` (0 = unlimited; default: 100_000).
    #[serde(default = "default_max_result_rows")]
    pub max_result_rows: usize,
}

fn default_max_top_k() -> usize {
    10_000
}

fn default_max_expanded_terms() -> usize {
    128
}

fn default_max_regex_dfa_bytes() -> usize {
    1024 * 1024
}

fn default_max_multi_query_fanout() -> usize {
    32
}

fn default_guardrail_true() -> bool {
    true
}

fn default_max_memory_per_query() -> u64 {
    64 * 1024 * 1024
}

fn default_max_rows_to_read() -> u64 {
    1_000_000
}

fn default_max_bytes_to_read() -> u64 {
    128 * 1024 * 1024
}

fn default_max_result_rows() -> usize {
    100_000
}

impl Default for QueryGuardrailsConfig {
    fn default() -> Self {
        Self {
            max_top_k: default_max_top_k(),
            max_expanded_terms: default_max_expanded_terms(),
            max_regex_dfa_bytes: default_max_regex_dfa_bytes(),
            max_multi_query_fanout: default_max_multi_query_fanout(),
            enforce_memory_headroom: true,
            max_memory_per_query: default_max_memory_per_query(),
            max_rows_to_read: default_max_rows_to_read(),
            max_bytes_to_read: default_max_bytes_to_read(),
            max_execution_ms: None,
            max_result_rows: default_max_result_rows(),
        }
    }
}

/// Optional per-request overrides layered on top of [`EngineConfig::guardrails`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryGuardrailsOverride {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expanded_terms: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_regex_dfa_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_multi_query_fanout: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enforce_memory_headroom: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_per_query: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_to_read: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes_to_read: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_execution_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_result_rows: Option<usize>,
}

impl QueryGuardrailsConfig {
    /// Merges optional per-request overrides on top of engine-level guardrail defaults.
    pub fn apply_override(&self, ov: Option<&QueryGuardrailsOverride>) -> Self {
        let Some(o) = ov else {
            return self.clone();
        };
        Self {
            max_top_k: o.max_top_k.unwrap_or(self.max_top_k),
            max_expanded_terms: o.max_expanded_terms.unwrap_or(self.max_expanded_terms),
            max_regex_dfa_bytes: o.max_regex_dfa_bytes.unwrap_or(self.max_regex_dfa_bytes),
            max_multi_query_fanout: o
                .max_multi_query_fanout
                .unwrap_or(self.max_multi_query_fanout),
            enforce_memory_headroom: o
                .enforce_memory_headroom
                .unwrap_or(self.enforce_memory_headroom),
            max_memory_per_query: o.max_memory_per_query.unwrap_or(self.max_memory_per_query),
            max_rows_to_read: o.max_rows_to_read.unwrap_or(self.max_rows_to_read),
            max_bytes_to_read: o.max_bytes_to_read.unwrap_or(self.max_bytes_to_read),
            max_execution_ms: o.max_execution_ms.or(self.max_execution_ms),
            max_result_rows: o.max_result_rows.unwrap_or(self.max_result_rows),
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
        assert_eq!(cfg.io.docs_range_overfetch_bytes, 384 * 1024);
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

    #[test]
    fn lazy_vector_segments_are_serial_unless_enabled() {
        let legacy: EngineConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy.lazy_vector_concurrency, 1);
        assert_eq!(
            EngineConfig::production_defaults().lazy_vector_concurrency,
            1
        );
        let cfg = EngineConfig::from_toml_str("lazy_vector_concurrency = 4").unwrap();
        let restored: EngineConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(restored.lazy_vector_concurrency, 4);
        assert!(!restored.adaptive_ivf_probes);
        assert!(!restored.shared_ivf_rerank);
        assert!(!restored.reuse_ivf_window);
    }

    #[test]
    fn adaptive_ivf_probes_require_opt_in() {
        let legacy: EngineConfig = serde_json::from_str("{}").unwrap();
        assert!(!legacy.adaptive_ivf_probes);
        assert_eq!(legacy.low_dim_ivf_probe_multiplier, 1);
        assert_eq!(
            EngineConfig::production_defaults().low_dim_ivf_probe_multiplier,
            1
        );
        let low = EngineConfig::from_toml_str("low_dim_ivf_probe_multiplier = 4").unwrap();
        assert_eq!(low.low_dim_ivf_probe_multiplier, 4);
        assert!(!low.adaptive_ivf_probes);
        assert!(!low.global_ivf_probes);
        let cfg = EngineConfig::from_toml_str(
            "adaptive_ivf_probes = true\nshared_ivf_rerank = true\nreuse_ivf_window = true",
        )
        .unwrap();
        let restored: EngineConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(restored.adaptive_ivf_probes);
        assert!(restored.shared_ivf_rerank);
        assert!(restored.reuse_ivf_window);
        assert!(!restored.io.adaptive_ranges);
    }

    #[test]
    fn global_ivf_probes_require_explicit_boolean_opt_in() {
        assert!(!EngineConfig::default().global_ivf_probes);
        assert!(!EngineConfig::production_defaults().global_ivf_probes);
        let legacy: EngineConfig =
            serde_json::from_str(r#"{"low_dim_ivf_probe_multiplier":4}"#).unwrap();
        assert!(!legacy.global_ivf_probes);
        let cfg = EngineConfig::from_toml_str(
            "low_dim_ivf_probe_multiplier = 4\nglobal_ivf_probes = true",
        )
        .unwrap();
        let restored: EngineConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(restored.global_ivf_probes);
        assert_eq!(restored.low_dim_ivf_probe_multiplier, 4);
        assert!(!restored.adaptive_ivf_probes);
        assert!(EngineConfig::from_toml_str("global_ivf_probes = 1").is_err());
        assert!(serde_json::from_str::<EngineConfig>(r#"{"global_ivf_probes":"false"}"#).is_err());
    }

    #[test]
    fn ivf_locality_is_opt_in_for_reads_and_writes_independently() {
        for (build, read) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut input = String::new();
            if build {
                input.push_str("cluster_ivf_partitions = true\n");
            }
            if read {
                input.push_str("[io]\ns3_coalesce_ranges = true");
            }
            let cfg = EngineConfig::from_toml_str(&input).unwrap();
            let restored: EngineConfig =
                serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
            assert_eq!(restored.cluster_ivf_partitions, build);
            assert_eq!(restored.io.s3_coalesce_ranges, read);
        }
    }

    #[test]
    fn s3_head_page_size_defaults_and_round_trips() {
        for legacy in ["", "[io]", "[io]\nmax_parallel_ranges = 2"] {
            assert_eq!(
                EngineConfig::from_toml_str(legacy)
                    .unwrap()
                    .io
                    .s3_head_page_keys,
                128
            );
        }
        assert!(
            !EngineConfig::from_toml_str("[io]")
                .unwrap()
                .io
                .s3_compact_head
        );
        let cfg =
            EngineConfig::from_toml_str("[io]\ns3_head_page_keys = 256\ns3_compact_head = true")
                .unwrap();
        let restored: EngineConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(restored.io.s3_head_page_keys, 256);
        assert!(restored.io.s3_compact_head);
        assert_eq!(restored.io.max_parallel_ranges, 4);
    }

    #[test]
    fn adaptive_ranges_is_opt_in_and_preserves_the_explicit_ceiling() {
        let legacy: EngineConfig = serde_json::from_str(r#"{"io":{}}"#).unwrap();
        assert!(!legacy.io.adaptive_ranges);
        assert_eq!(legacy.io.max_parallel_ranges, 4);
        let cfg =
            EngineConfig::from_toml_str("[io]\nadaptive_ranges = true\nmax_parallel_ranges = 1")
                .unwrap();
        let restored: EngineConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(restored.io.adaptive_ranges);
        assert_eq!(restored.io.max_parallel_ranges, 1);
    }

    #[test]
    fn test_docs_range_overfetch_defaults_and_zero_roundtrip() {
        let legacy: EngineConfig = serde_json::from_str(r#"{"io":{}}"#).unwrap();
        assert_eq!(legacy.io.docs_range_overfetch_bytes, 384 * 1024);

        let cfg: EngineConfig =
            serde_json::from_str(r#"{"io":{"docs_range_overfetch_bytes":0}}"#).unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        let restored: EngineConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.io.docs_range_overfetch_bytes, 0);
    }

    #[test]
    fn test_storage_config_from_uri_all_schemes() {
        let opts = StorageUriOptions::default();
        assert!(matches!(
            StorageConfig::from_uri(":memory:", &opts).unwrap(),
            StorageConfig::Memory
        ));
        assert!(matches!(
            StorageConfig::from_uri("memory://", &opts).unwrap(),
            StorageConfig::Memory
        ));

        match StorageConfig::from_uri("oss://kallima-sg/prod/app", &opts).unwrap() {
            StorageConfig::Oss {
                bucket,
                prefix,
                endpoint,
                ..
            } => {
                assert_eq!(bucket, "kallima-sg");
                assert_eq!(prefix.as_deref(), Some("prod/app"));
                assert!(endpoint.starts_with("https://"));
            }
            other => panic!("expected Oss, got {other:?}"),
        }

        let s3_opts = StorageUriOptions {
            region: Some("ap-southeast-1".into()),
            endpoint: Some("http://127.0.0.1:9000".into()),
            prefix: Some("v2".into()),
            ..StorageUriOptions::default()
        };
        match StorageConfig::from_uri("s3://my-bucket/root", &s3_opts).unwrap() {
            StorageConfig::S3 {
                bucket,
                region,
                allow_http,
                prefix,
                ..
            } => {
                assert_eq!(bucket, "my-bucket");
                assert_eq!(region, "ap-southeast-1");
                assert!(allow_http);
                assert_eq!(prefix.as_deref(), Some("root/v2"));
            }
            other => panic!("expected S3, got {other:?}"),
        }

        match StorageConfig::from_uri("cos://cos-bucket/sub", &opts).unwrap() {
            StorageConfig::Cos { bucket, prefix, .. } => {
                assert_eq!(bucket, "cos-bucket");
                assert_eq!(prefix.as_deref(), Some("sub"));
            }
            other => panic!("expected Cos, got {other:?}"),
        }

        assert!(StorageConfig::from_uri("ftp://unsupported/x", &opts).is_err());
        assert!(StorageConfig::from_uri("oss://", &opts).is_err());
    }
}
