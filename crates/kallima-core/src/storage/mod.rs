pub mod crypto;
pub mod del_bitmap;
pub mod edges;
#[cfg(any(test, feature = "failpoints"))]
pub mod fault_inject;
mod head;
mod head_http;
pub mod io_scheduler;
pub mod kcol;
pub mod kseg;
pub mod layout;
pub mod manifest;
mod multipart;
mod range_cost;
#[cfg(any(test, feature = "experimental-routing"))]
pub mod root_chain;
#[cfg(any(test, feature = "experimental-routing"))]
pub mod routing;
mod staged;
#[cfg(any(test, feature = "experimental-routing"))]
mod validation_tags;
#[cfg(any(test, feature = "experimental-routing"))]
pub(crate) use validation_tags::ValidationTag;
pub mod wal;

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{ObjectStore, PutMode, PutOptions, PutPayload, PutResult};

use crate::config::{IoConfig, StorageConfig};
use crate::error::{KallimaError, Result};
use crate::runtime::QueryMemoryGuard;
pub use crypto::{
    parse_hex_key_32, Aes256Gcm, InMemoryKeyProvider, KencHeader, KeyProvider, WrappedDek,
    KENC_BLOCK_SIZE, KENC_MAGIC, KENC_VERSION,
};
pub use io_scheduler::{
    coalesce_ranges, current_io_priority, is_transient_storage_error, with_io_priority, IoPermit,
    IoPriority, IoScheduler, RangeFetch,
};

/// Validates a namespace identifier against path traversal and illegal characters.
/// Allowed: `[a-zA-Z0-9._-]`, length 1..=128, no leading `.` or `..`.
pub fn validate_namespace_id(ns: &str) -> Result<()> {
    if ns.is_empty() || ns.len() > 128 {
        return Err(KallimaError::InvalidArgument(format!(
            "namespace_id length must be 1..=128, got {}",
            ns.len()
        )));
    }
    if ns.contains("..") || ns.starts_with('.') {
        return Err(KallimaError::InvalidArgument(format!(
            "invalid namespace_id '{ns}': leading dot or '..' forbidden"
        )));
    }
    if !ns
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
    {
        return Err(KallimaError::InvalidArgument(format!(
            "invalid namespace_id '{ns}': only [a-zA-Z0-9._-] allowed"
        )));
    }
    Ok(())
}

/// Ensures `https://<bucket>.<host>` when `virtual_hosted_style_request` is enabled in `object_store::aws`.
fn ensure_bucket_subdomain(endpoint: &str, bucket: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let bucket_prefix = format!("{bucket}.");
        if rest.starts_with(&bucket_prefix) {
            trimmed.to_string()
        } else {
            format!("{scheme}://{bucket}.{rest}")
        }
    } else {
        trimmed.to_string()
    }
}

/// Ensures bare region host (`https://oss-cn-hangzhou.aliyuncs.com`) for OpenDAL `Oss`/`Cos`,
/// stripping leading `<bucket>.` if the caller pasted a bucket-prefixed URL.
#[cfg(feature = "storage-oss")]
fn strip_bucket_subdomain(endpoint: &str, bucket: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let bucket_prefix = format!("{bucket}.");
        if let Some(host) = rest.strip_prefix(&bucket_prefix) {
            return format!("{scheme}://{host}");
        }
    }
    trimmed.to_string()
}

#[cfg(feature = "storage-oss")]
fn build_opendal_oss(
    bucket: &str,
    endpoint: &str,
    access_key_id: Option<&str>,
    access_key_secret: Option<&str>,
) -> Result<Arc<dyn ObjectStore>> {
    let norm_ep = strip_bucket_subdomain(endpoint, bucket);
    let mut builder = opendal::services::Oss::default()
        .bucket(bucket)
        .endpoint(&norm_ep);
    if norm_ep.starts_with("http://127.0.0.1") || norm_ep.starts_with("http://localhost") {
        builder = builder.addressing_style("path");
    }

    let ak = access_key_id
        .map(str::to_string)
        .or_else(|| std::env::var("KALLIMA_OSS_ACCESS_KEY_ID").ok())
        .or_else(|| std::env::var("ALIBABA_CLOUD_ACCESS_KEY_ID").ok());
    let sk = access_key_secret
        .map(str::to_string)
        .or_else(|| std::env::var("KALLIMA_OSS_SECRET_ACCESS_KEY").ok())
        .or_else(|| std::env::var("ALIBABA_CLOUD_ACCESS_KEY_SECRET").ok());

    if let Some(ref k) = ak {
        builder = builder.access_key_id(k);
    }
    if let Some(ref s) = sk {
        builder = builder.access_key_secret(s);
    }

    let op = opendal::Operator::new(builder)
        .map_err(|e| KallimaError::Storage(e.to_string()))?
        .finish();
    Ok(Arc::new(object_store_opendal::OpendalStore::new(op)))
}

#[cfg(feature = "storage-oss")]
fn build_opendal_cos(
    bucket: &str,
    endpoint: &str,
    secret_id: Option<&str>,
    secret_key: Option<&str>,
) -> Result<Arc<dyn ObjectStore>> {
    let norm_ep = strip_bucket_subdomain(endpoint, bucket);
    let mut builder = opendal::services::Cos::default()
        .bucket(bucket)
        .endpoint(&norm_ep);

    let sid = secret_id
        .map(str::to_string)
        .or_else(|| std::env::var("KALLIMA_COS_SECRET_ID").ok())
        .or_else(|| std::env::var("TENCENTCLOUD_SECRET_ID").ok());
    let skey = secret_key
        .map(str::to_string)
        .or_else(|| std::env::var("KALLIMA_COS_SECRET_KEY").ok())
        .or_else(|| std::env::var("TENCENTCLOUD_SECRET_KEY").ok());

    if let Some(ref k) = sid {
        builder = builder.secret_id(k);
    }
    if let Some(ref s) = skey {
        builder = builder.secret_key(s);
    }

    let op = opendal::Operator::new(builder)
        .map_err(|e| KallimaError::Storage(e.to_string()))?
        .finish();
    Ok(Arc::new(object_store_opendal::OpendalStore::new(op)))
}

/// Snapshot of object-store operations performed by a `StorageClient` (for observability & tests).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct StorageMetrics {
    pub gets: u64,
    pub range_gets: u64,
    pub bytes_downloaded: u64,
    pub puts: u64,
    pub lists: u64,
    pub deletes: u64,
    pub conditional_conflicts: u64,
    /// Transient-failure retries performed by the IO scheduler (never counts OCC outcomes).
    #[serde(default)]
    pub retries: u64,
    /// Logical operations executed under `IoPriority::Background` (compaction uploads, GC, sweeps).
    #[serde(default)]
    pub bg_io_ops: u64,
    /// Peak number of concurrent `get_range` requests observed (LSM Range fan-out depth).
    #[serde(default)]
    pub peak_parallel_ranges: u64,
    /// Concurrent identical Range GETs collapsed into a single upstream request.
    #[serde(default)]
    pub range_dedup_hits: u64,
    /// Hedged replica Range GETs issued to shave tail latency.
    #[serde(default)]
    pub hedged_reads: u64,
    /// Cumulative microseconds spent throttling background IO bandwidth.
    #[serde(default)]
    pub bg_throttled_us: u64,
    /// Number of large objects uploaded via streaming multipart (`> 8 MiB`).
    #[serde(default)]
    pub multipart_uploads: u64,
}

/// Default size threshold above which `StorageClient::put_create_file` switches from single-shot
/// atomic `PutMode::Create` to streaming bandwidth-throttled multipart upload (`8 MiB`).
pub const MULTIPART_UPLOAD_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024;
/// Streaming multipart part size (`5 MiB`, exact S3/OSS/COS/R2 minimum part size for 2C2G RSS discipline).
pub const MULTIPART_PART_SIZE_BYTES: usize = 5 * 1024 * 1024;

/// The original flat layout is generation zero, with or without a legacy ULID.
/// A deletion publishes an immutable, monotonically numbered fence. All operations
/// keep the prefix from their original listing, including deletes after a CAS.
fn incarnation(generation: Option<&str>) -> u64 {
    generation
        .and_then(|g| g.strip_prefix("r-"))
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

pub(crate) fn generation_ns<'a>(
    ns: &'a str,
    generation: Option<&str>,
) -> std::borrow::Cow<'a, str> {
    match incarnation(generation) {
        0 => std::borrow::Cow::Borrowed(ns),
        n => std::borrow::Cow::Owned(format!("{ns}/g/{n:020}")),
    }
}

fn fence_number(rel: &str) -> Option<u64> {
    rel.strip_prefix("incarnations/")?.parse().ok()
}

fn data_generation(rel: &str) -> Option<(u64, &str)> {
    if let Some(path) = rel.strip_prefix("g/") {
        let (id, name) = path.split_once('/')?;
        Some((id.parse().ok()?, name))
    } else if rel.starts_with("incarnations/") {
        None
    } else {
        Some((0, rel))
    }
}

/// Summary of all remote objects under `ns/{ns}/` discovered in a single `LIST` call.
#[derive(Debug, Clone, Default)]
pub struct NamespaceRemoteListing {
    /// Identity of the immutable generation marker. Older stores have no marker.
    pub generation: Option<String>,
    pub has_tombstone: bool,
    pub latest_manifest_epoch: Option<u64>,
    pub manifest_epochs: Vec<u64>,
    pub wal_seqs: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct RemoteObjectMeta {
    pub rel_key: String,
    pub location: ObjPath,
    pub size_bytes: u64,
    pub last_modified_ms: i64,
}

#[derive(Default)]
pub(crate) struct NamespaceInventory {
    pub head: NamespaceRemoteListing,
    pub objects: Vec<RemoteObjectMeta>,
    /// Late PUTs that completed after the namespace was purged. These can
    /// never be referenced by any active or future incarnation.
    pub retired: Vec<RemoteObjectMeta>,
}

/// Layer 1 wrapper over `object_store::ObjectStore`:
/// - Isolates `object_store` / `opendal` error types into `KallimaError`
/// - Relies purely on universal `PutMode::Create` (`If-None-Match: *` on S3/R2/MinIO/LocalFS,
///   and `x-oss-forbid-overwrite: true` / `x-cos-forbid-overwrite: true` on Aliyun OSS / Tencent COS)
/// - Tracks operation counts, HTTP Range gets, bytes downloaded & optional simulated latency
/// - Schedules every operation through [`IoScheduler`] (foreground/background priority pools,
///   transient-error retry, coalesced parallel Range fan-out)
const MAX_KENC_HEADER_CACHE: usize = 4096;

#[derive(Clone)]
enum CachedKencEntry {
    Encrypted {
        header: Arc<crypto::KencHeader>,
        gcm: Arc<crypto::Aes256Gcm>,
    },
    Plaintext,
}

#[derive(Default)]
struct TransportCounters {
    gets: AtomicU64,
    range_gets: AtomicU64,
    range_inflight: AtomicU64,
    peak_parallel_ranges: AtomicU64,
    bytes_downloaded: AtomicU64,
    puts: AtomicU64,
    multipart_uploads: AtomicU64,
    lists: AtomicU64,
    deletes: AtomicU64,
    conflicts: AtomicU64,
    /// Weak per-engine observers notified `(namespace, bytes)` on every download for egress metering.
    egress_observers: Mutex<Vec<Weak<EgressObserver>>>,
}

pub struct StorageClient {
    store: Arc<dyn ObjectStore>,
    s3_heads: Option<head::S3Heads>,
    /// Native adaptive Range GETs only. The scheduler owns their retries.
    s3_ranges: Option<Arc<dyn ObjectStore>>,
    prefix: Option<String>,
    simulated_get_delay: Option<Duration>,
    io: IoScheduler,
    shared: Arc<TransportCounters>,
    /// Optional client-side `KENC v1` BYOK envelope KeyProvider (`None` = zero overhead).
    key_provider: Option<Arc<dyn crypto::KeyProvider>>,
    /// Bounded cache of parsed `KENC v1` headers & unwrapped per-object `Aes256Gcm` schedules.
    kenc_headers: Mutex<HashMap<String, CachedKencEntry>>,
    /// Cache immutable generation bodies by LIST ETag. The body survives copies and restores,
    /// unlike provider ETags (which can depend on the local inode).
    generations: Mutex<HashMap<String, (String, String)>>,
    /// Compile-gated deterministic failpoint injector (zero-cost in release builds).
    #[cfg(any(test, feature = "failpoints"))]
    fault_injector: Arc<fault_inject::FaultInjector>,
}

/// Callback invoked `(namespace, bytes)` whenever `StorageClient` downloads bytes for a namespace.
pub type EgressObserver = dyn Fn(&str, u64) + Send + Sync;

struct RangeInflightGuard<'a> {
    inflight: &'a AtomicU64,
}

impl Drop for RangeInflightGuard<'_> {
    fn drop(&mut self) {
        self.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

impl StorageClient {
    pub fn from_config(cfg: &StorageConfig) -> Result<Self> {
        Self::from_config_with_io(cfg, IoConfig::default())
    }

    /// Builds a `StorageClient` whose IO scheduler honors `io_cfg` (priority pool sizes, retry
    /// policy, Range coalescing / fan-out depth).
    pub fn from_config_with_io(cfg: &StorageConfig, io_cfg: IoConfig) -> Result<Self> {
        // MaxKeys=0 can return an empty page even for a non-empty namespace.
        if !(1..=1000).contains(&io_cfg.s3_head_page_keys) {
            return Err(KallimaError::InvalidArgument(
                "io.s3_head_page_keys must be between 1 and 1000".into(),
            ));
        }
        let (store, prefix): (Arc<dyn ObjectStore>, Option<String>) = match cfg {
            StorageConfig::Local { local_root } => {
                fs::create_dir_all(local_root)?;
                let local = LocalFileSystem::new_with_prefix(local_root)
                    .map_err(|e| KallimaError::Storage(e.to_string()))?;
                (Arc::new(local), None)
            }
            StorageConfig::Oss {
                bucket,
                endpoint,
                access_key_id,
                access_key_secret,
                prefix,
            } => {
                #[cfg(feature = "storage-oss")]
                {
                    let oss = build_opendal_oss(
                        bucket,
                        endpoint,
                        access_key_id.as_deref(),
                        access_key_secret.as_deref(),
                    )?;
                    (oss, prefix.clone())
                }
                #[cfg(not(feature = "storage-oss"))]
                {
                    let _ = (bucket, endpoint, access_key_id, access_key_secret, prefix);
                    return Err(KallimaError::UnsupportedEngine(
                        "enable Cargo feature 'storage-oss' for Aliyun OSS".into(),
                    ));
                }
            }
            StorageConfig::Cos {
                bucket,
                endpoint,
                secret_id,
                secret_key,
                prefix,
            } => {
                #[cfg(feature = "storage-oss")]
                {
                    let cos = build_opendal_cos(
                        bucket,
                        endpoint,
                        secret_id.as_deref(),
                        secret_key.as_deref(),
                    )?;
                    (cos, prefix.clone())
                }
                #[cfg(not(feature = "storage-oss"))]
                {
                    let _ = (bucket, endpoint, secret_id, secret_key, prefix);
                    return Err(KallimaError::UnsupportedEngine(
                        "enable Cargo feature 'storage-oss' for Tencent COS".into(),
                    ));
                }
            }
            StorageConfig::S3 {
                bucket,
                region,
                endpoint,
                access_key_id,
                secret_access_key,
                allow_http,
                virtual_hosted_style,
                prefix,
            } => {
                // Auto-upgrade Aliyun OSS / Tencent COS endpoints configured under `backend = "s3"`
                // to native OpenDAL drivers so atomic `PutMode::Create` works without `400 NotImplemented`!
                #[cfg(feature = "storage-oss")]
                if let Some(ep) = endpoint.as_deref() {
                    if ep.contains("aliyuncs.com") {
                        let oss = build_opendal_oss(
                            bucket,
                            ep,
                            access_key_id.as_deref(),
                            secret_access_key.as_deref(),
                        )?;
                        return Ok(Self::new_with_io(oss, prefix.clone(), io_cfg));
                    }
                    if ep.contains("myqcloud.com") {
                        let cos = build_opendal_cos(
                            bucket,
                            ep,
                            access_key_id.as_deref(),
                            secret_access_key.as_deref(),
                        )?;
                        return Ok(Self::new_with_io(cos, prefix.clone(), io_cfg));
                    }
                }

                let mut builder = AmazonS3Builder::from_env()
                    .with_bucket_name(bucket)
                    .with_region(region)
                    .with_allow_http(*allow_http)
                    .with_virtual_hosted_style_request(*virtual_hosted_style);

                if let Some(ep) = endpoint {
                    let normalized_ep = if *virtual_hosted_style {
                        ensure_bucket_subdomain(ep, bucket)
                    } else {
                        ep.clone()
                    };
                    builder = builder.with_endpoint(normalized_ep);
                }
                if let Some(ak) = access_key_id {
                    builder = builder.with_access_key_id(ak);
                }
                if let Some(sk) = secret_access_key {
                    builder = builder.with_secret_access_key(sk);
                }
                let ordered = builder
                    .get_config_value(&object_store::aws::AmazonS3ConfigKey::S3Express)
                    .is_some_and(|v| v == "false");
                let range_builder = io_cfg.adaptive_ranges.then(|| builder.clone());
                if io_cfg.s3_compact_head {
                    builder = builder.with_http_connector(head_http::HeadConnector);
                }
                let s3 = builder
                    .build()
                    .map_err(|e| KallimaError::Storage(e.to_string()))?;
                let s3 = Arc::new(s3);
                let mut client = Self::new_with_io(s3.clone(), prefix.clone(), io_cfg);
                if let Some(builder) = range_builder {
                    // Preserve the endpoint, transport settings and credential
                    // provider. SDK retries otherwise hide 429s and contaminate
                    // startup samples with backoff. Leave all other IO alone.
                    let ranges = builder
                        .with_credentials(Arc::clone(s3.credentials()))
                        .with_retry(object_store::RetryConfig {
                            max_retries: 0,
                            ..Default::default()
                        })
                        .build()
                        .map_err(|e| KallimaError::Storage(e.to_string()))?;
                    client.s3_ranges = Some(Arc::new(ranges));
                }
                client.s3_heads = Some(head::S3Heads::new(s3, ordered));
                return Ok(client);
            }
            StorageConfig::Memory => (Arc::new(InMemory::new()), None),
        };

        Ok(Self::new_with_io(store, prefix, io_cfg))
    }

    pub fn new(store: Arc<dyn ObjectStore>, prefix: Option<String>) -> Self {
        Self::new_with_io(store, prefix, IoConfig::default())
    }

    pub fn new_with_io(
        store: Arc<dyn ObjectStore>,
        prefix: Option<String>,
        io_cfg: IoConfig,
    ) -> Self {
        let clean_prefix = prefix
            .map(|p| p.trim_matches('/').to_string())
            .filter(|p| !p.is_empty());
        Self {
            store,
            prefix: clean_prefix,
            s3_heads: None,
            s3_ranges: None,
            simulated_get_delay: None,
            io: IoScheduler::new(io_cfg),
            shared: Arc::default(),
            key_provider: None,
            kenc_headers: Mutex::new(HashMap::new()),
            generations: Mutex::new(HashMap::new()),
            #[cfg(any(test, feature = "failpoints"))]
            fault_injector: fault_inject::FaultInjector::new(),
        }
    }

    /// Direct reference to the per-client deterministic [`fault_inject::FaultInjector`].
    #[cfg(any(test, feature = "failpoints"))]
    #[inline]
    pub fn fault_injector(&self) -> &Arc<fault_inject::FaultInjector> {
        &self.fault_injector
    }

    /// Synchronous local-cache atomic-rename failpoint hook (no-op in release without `failpoints`).
    #[inline]
    pub(crate) fn check_cache_rename(&self, target: &std::path::Path) -> Result<()> {
        #[cfg(any(test, feature = "failpoints"))]
        {
            self.fault_injector.check_cache_rename(target)
        }
        #[cfg(not(any(test, feature = "failpoints")))]
        {
            let _ = target;
            Ok(())
        }
    }

    #[cfg(any(test, feature = "failpoints"))]
    #[inline]
    async fn check_io_fault(
        &self,
        point: fault_inject::FailpointKind,
        path: &ObjPath,
    ) -> Result<()> {
        self.fault_injector.check_io(point, path.as_ref()).await
    }

    #[cfg(any(test, feature = "failpoints"))]
    #[inline]
    fn maybe_corrupt_read_bytes(
        &self,
        point: fault_inject::FailpointKind,
        path: &ObjPath,
        bytes: Bytes,
    ) -> Bytes {
        let mut vec = bytes.to_vec();
        if self
            .fault_injector
            .maybe_corrupt_read(point, path.as_ref(), &mut vec)
        {
            Bytes::from(vec)
        } else {
            bytes
        }
    }

    /// Attaches a client-side BYOK [`KeyProvider`] enabling transparent `KENC v1` 64 KiB
    /// block-framed AES-256-GCM encryption while preserving 100% of HTTP `Range` cold queries.
    pub fn with_key_provider(mut self, provider: Arc<dyn crypto::KeyProvider>) -> Self {
        self.key_provider = Some(provider);
        self
    }

    /// Returns the attached BYOK [`KeyProvider`], if encryption is enabled.
    #[inline]
    pub fn key_provider(&self) -> Option<&Arc<dyn crypto::KeyProvider>> {
        self.key_provider.as_ref()
    }

    /// Immediately evicts (and zeroizes on drop) all cached `KENC v1` headers & unwrapped DEKs
    /// for `ns`, guaranteeing instant crypto-shredding after `revoke_tenant_key(ns)`.
    pub fn invalidate_kenc_cache_for_ns(&self, ns: &str) {
        let needle = match &self.prefix {
            Some(p) => format!("{p}/ns/{ns}/"),
            None => format!("ns/{ns}/"),
        };
        let mut guard = self.kenc_headers.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|k, _| !k.starts_with(&needle));
    }

    fn invalidate_kenc_entry(&self, path: &ObjPath) {
        if self.key_provider.is_some() {
            let mut guard = self.kenc_headers.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(path.as_ref());
        }
    }

    fn extract_ns_and_rel_key(&self, path: &ObjPath) -> (String, String) {
        let raw = path.as_ref();
        let rel = match &self.prefix {
            Some(p) => raw
                .strip_prefix(p.as_str())
                .and_then(|s| s.strip_prefix('/'))
                .unwrap_or(raw),
            None => raw,
        };
        let ns = self
            .extract_namespace_from_path(path)
            .unwrap_or("_global")
            .to_string();
        (ns, rel.to_string())
    }

    fn cache_kenc_entry(&self, path_key: String, entry: CachedKencEntry) {
        let mut guard = self.kenc_headers.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_KENC_HEADER_CACHE {
            // Simple bounded clear-half eviction to avoid unbounded RAM growth.
            let drop_count = guard.len() / 2;
            let keys: Vec<String> = guard.keys().take(drop_count).cloned().collect();
            for k in keys {
                guard.remove(&k);
            }
        }
        guard.insert(path_key, entry);
    }

    async fn load_or_fetch_kenc_entry(
        &self,
        path: &ObjPath,
        priority: IoPriority,
    ) -> Result<Option<CachedKencEntry>> {
        let Some(ref provider) = self.key_provider else {
            return Ok(Some(CachedKencEntry::Plaintext));
        };
        let path_key = path.as_ref().to_string();
        if let Some(cached) = self
            .kenc_headers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&path_key)
            .cloned()
        {
            return Ok(Some(cached));
        }

        // 1-RTT speculative prefix read (256B covers the full KENC v1 header for key_ids <= 140B).
        let probe_range = 0..crypto::KENC_INITIAL_HEADER_PROBE_BYTES;
        let probe_opt = self
            .get_physical_range(path, probe_range, priority, None)
            .await?;
        let Some(probe) = probe_opt else {
            return Ok(None);
        };

        let Some((header_len, _)) = crypto::KencHeader::parse_prefix(&probe)? else {
            self.cache_kenc_entry(path_key, CachedKencEntry::Plaintext);
            return Ok(Some(CachedKencEntry::Plaintext));
        };

        let full_hdr = if probe.len() >= header_len as usize {
            probe.to_vec()
        } else {
            let rem_range = (probe.len() as u64)..(header_len as u64);
            let rem_opt = self
                .get_physical_range(path, rem_range, priority, None)
                .await?;
            let Some(rem) = rem_opt else {
                return Ok(None);
            };
            let mut combined = Vec::with_capacity(header_len as usize);
            combined.extend_from_slice(&probe);
            combined.extend_from_slice(&rem);
            combined
        };

        let hdr = crypto::KencHeader::parse(&full_hdr)?;
        let (ns_id, _) = self.extract_ns_and_rel_key(path);
        let mut dek = provider.unwrap_dek(&ns_id, &hdr.wrapped_dek)?;
        let gcm = Arc::new(crypto::Aes256Gcm::new(&dek));
        for b in &mut dek {
            // SAFETY: volatile zeroize of unwrapped DEK after expanding AES-256 schedule.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        let entry = CachedKencEntry::Encrypted {
            header: Arc::new(hdr),
            gcm,
        };
        self.cache_kenc_entry(path_key, entry.clone());
        Ok(Some(entry))
    }

    /// Registers a weak per-namespace download observer `(namespace, bytes)` for metering.
    /// Automatically pruned once the owning engine drops.
    pub fn add_egress_observer(&self, observer: Weak<EgressObserver>) {
        let mut guard = self
            .shared
            .egress_observers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(observer);
    }

    fn extract_namespace_from_path<'a>(&self, path: &'a ObjPath) -> Option<&'a str> {
        let raw = path.as_ref();
        let after_prefix = match &self.prefix {
            Some(p) => raw.strip_prefix(p.as_str())?.strip_prefix('/')?,
            None => raw,
        };
        let rest = after_prefix.strip_prefix("ns/")?;
        let (ns, _) = rest.split_once('/')?;
        if ns.is_empty() {
            None
        } else {
            Some(ns)
        }
    }

    fn record_egress(&self, path: &ObjPath, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let Some(ns) = self.extract_namespace_from_path(path) else {
            return;
        };
        let callbacks: Vec<Arc<EgressObserver>> = {
            let mut guard = self
                .shared
                .egress_observers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::with_capacity(guard.len());
            guard.retain(|w| match w.upgrade() {
                Some(cb) => {
                    live.push(cb);
                    true
                }
                None => false,
            });
            live
        };
        for cb in callbacks {
            cb(ns, bytes);
        }
    }

    pub fn with_simulated_get_delay(mut self, delay: Duration) -> Self {
        self.simulated_get_delay = Some(delay);
        self
    }

    /// Deterministic fault injection: the next `n` scheduled operations each fail once with a
    /// transient `503` before their real work runs (exercising the retry loop without touching
    /// `AlreadyExists` / `PreconditionFailed` / `NotFound` classification).
    pub fn with_transient_failures(self, n: u64) -> Self {
        self.io.inject_transient_failures(n);
        self
    }

    /// Runtime variant of [`StorageClient::with_transient_failures`] for an already shared client.
    pub fn add_transient_failures(&self, n: u64) {
        self.io.inject_transient_failures(n);
    }

    pub fn io_config(&self) -> &IoConfig {
        self.io.config()
    }

    pub(crate) fn coalesce_s3_ranges(&self) -> bool {
        if !self.io_config().s3_coalesce_ranges || self.key_provider.is_some() {
            return false;
        }
        #[cfg(test)]
        if self.store.to_string() == "InMemory" {
            return true;
        }
        self.s3_heads.is_some()
    }

    /// An externally supplied client may back multiple engines. Do not
    /// overwrite its active budget when another engine opens on the store.
    pub(crate) fn for_engine(
        &self,
        memory: Arc<crate::runtime::MemoryManager>,
        observability: Arc<crate::observability::ObservabilityHub>,
    ) -> Arc<Self> {
        Arc::new(Self {
            store: self.store.clone(),
            s3_heads: self.s3_heads.clone(),
            s3_ranges: self.s3_ranges.clone(),
            prefix: self.prefix.clone(),
            simulated_get_delay: self.simulated_get_delay,
            io: self.io.for_engine(memory, observability),
            shared: self.shared.clone(),
            key_provider: self.key_provider.clone(),
            kenc_headers: Mutex::default(),
            generations: Mutex::default(),
            #[cfg(any(test, feature = "failpoints"))]
            fault_injector: self.fault_injector.clone(),
        })
    }

    pub fn io_scheduler(&self) -> &IoScheduler {
        &self.io
    }

    /// Attaches unified [`crate::runtime::MemoryManager`] (`InflightIo`) and
    /// [`crate::observability::ObservabilityHub`] to this storage client's IO scheduler.
    pub fn attach_runtime(
        &self,
        memory: Arc<crate::runtime::MemoryManager>,
        observability: Arc<crate::observability::ObservabilityHub>,
    ) {
        self.io.attach_runtime(memory, observability);
    }

    /// Acquires one permit of `priority`'s pool (held until dropped) so tests can saturate the
    /// background pool and prove foreground reads are never blocked by it.
    pub async fn acquire_io_permit(&self, priority: IoPriority) -> Result<IoPermit> {
        self.io.acquire(priority).await
    }

    pub fn metrics(&self) -> StorageMetrics {
        StorageMetrics {
            gets: self.shared.gets.load(Ordering::Relaxed),
            range_gets: self.shared.range_gets.load(Ordering::Relaxed),
            bytes_downloaded: self.shared.bytes_downloaded.load(Ordering::Relaxed),
            puts: self.shared.puts.load(Ordering::Relaxed),
            lists: self.shared.lists.load(Ordering::Relaxed),
            deletes: self.shared.deletes.load(Ordering::Relaxed),
            conditional_conflicts: self.shared.conflicts.load(Ordering::Relaxed),
            retries: self.io.retries(),
            bg_io_ops: self.io.bg_io_ops(),
            peak_parallel_ranges: self.shared.peak_parallel_ranges.load(Ordering::Relaxed),
            range_dedup_hits: self.io.range_dedup_hits(),
            hedged_reads: self.io.hedged_reads(),
            bg_throttled_us: self.io.bg_throttled_us(),
            multipart_uploads: self.shared.multipart_uploads.load(Ordering::Relaxed),
        }
    }

    pub fn key(&self, rel: &str) -> ObjPath {
        match &self.prefix {
            Some(p) => ObjPath::from(format!("{p}/{}", rel.trim_start_matches('/'))),
            None => ObjPath::from(rel.trim_start_matches('/')),
        }
    }

    pub fn ns_prefix(&self, ns: &str) -> ObjPath {
        self.key(&format!("ns/{ns}"))
    }

    pub fn manifests_prefix(&self, ns: &str) -> ObjPath {
        self.key(&format!("ns/{ns}/manifests"))
    }

    pub fn manifest_epoch_rel_key(ns: &str, epoch: u64) -> String {
        format!("ns/{ns}/manifests/{epoch:012}.json")
    }

    pub fn manifest_epoch_key(&self, ns: &str, epoch: u64) -> ObjPath {
        self.key(&Self::manifest_epoch_rel_key(ns, epoch))
    }

    pub fn tombstone_key(&self, ns: &str) -> ObjPath {
        self.key(&format!("ns/{ns}/tombstone.json"))
    }

    pub fn wal_prefix(&self, ns: &str) -> ObjPath {
        self.key(&format!("ns/{ns}/wal"))
    }

    pub fn wal_rel_key(ns: &str, seq: u64) -> String {
        format!("ns/{ns}/wal/{seq:012}.wal")
    }

    pub fn wal_key(&self, ns: &str, seq: u64) -> ObjPath {
        self.key(&Self::wal_rel_key(ns, seq))
    }

    pub fn segment_rel_key(ns: &str, seg_id: &str) -> String {
        format!("ns/{ns}/segments/{seg_id}.kseg")
    }

    pub fn segment_key(&self, ns: &str, seg_id: &str) -> ObjPath {
        self.key(&Self::segment_rel_key(ns, seg_id))
    }

    pub fn del_bitmap_rel_key(ns: &str, seg_id: &str, del_gen: u64) -> String {
        format!("ns/{ns}/segments/{seg_id}.{del_gen:06}.del")
    }

    pub fn del_bitmap_key(&self, ns: &str, seg_id: &str, del_gen: u64) -> ObjPath {
        self.key(&Self::del_bitmap_rel_key(ns, seg_id, del_gen))
    }

    fn cache_generation(&self, ns: &str, tag: &str, id: &str) {
        let mut cache = self.generations.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 4096 {
            cache.clear();
        }
        cache.insert(
            ns.to_owned(),
            (tag.trim_matches('"').to_owned(), id.to_owned()),
        );
    }

    async fn read_generation(&self, ns: &str, path: &ObjPath, tag: Option<&str>) -> Result<String> {
        if let Some(t) = tag {
            let cache = self.generations.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((prev, id)) = cache.get(ns) {
                if prev == t.trim_matches('"') {
                    return Ok(id.clone());
                }
            }
        }
        let bytes = self
            .get_bytes(path)
            .await?
            .ok_or_else(|| KallimaError::NamespaceDeleted(ns.to_string()))?;
        let id = std::str::from_utf8(&bytes)
            .ok()
            .and_then(|v| v.parse::<ulid::Ulid>().ok())
            .ok_or_else(|| KallimaError::CorruptArtifact(format!("invalid generation for {ns}")))?
            .to_string();
        if let Some(t) = tag {
            self.cache_generation(ns, t, &id);
        }
        Ok(id)
    }

    /// Concurrent first writers join the same namespace lifetime via conditional create.
    pub async fn ensure_generation(&self, ns: &str) -> Result<String> {
        let path = self.key(&format!("ns/{ns}/generation"));
        let token = ulid::Ulid::new().to_string();
        match self.put_create(&path, Bytes::from(token.clone())).await {
            Ok(res) => {
                if let Some(t) = res.e_tag.filter(|t| !t.is_empty()) {
                    self.cache_generation(ns, &t, &token);
                }
                Ok(token)
            }
            Err(KallimaError::AlreadyExists(_)) => self.read_generation(ns, &path, None).await,
            Err(err) => Err(err),
        }
    }

    /// Keep maintenance inventories complete. S3 head discovery may instead
    /// use a bounded page or scan the active logs with generation checks.
    async fn inventory(&self, ns: &str, include_objects: bool) -> Result<NamespaceInventory> {
        let prefix = self.ns_prefix(ns);
        let strip = format!("{prefix}/");
        let keys = match &self.s3_heads {
            Some(s3) if !include_objects => match s3.small_head(self, ns, &strip).await? {
                head::HeadPage::Complete(keys) => keys,
                head::HeadPage::Logs(first) => {
                    return Ok(NamespaceInventory {
                        head: self.large_head(ns, None, first).await?,
                        ..Default::default()
                    })
                }
            },
            _ => self.list_metas(&prefix).await?,
        };
        self.inventory_from_keys(ns, strip, keys, include_objects)
            .await
    }

    async fn inventory_from_keys(
        &self,
        ns: &str,
        strip: String,
        keys: Vec<object_store::ObjectMeta>,
        include_objects: bool,
    ) -> Result<NamespaceInventory> {
        let current = keys
            .iter()
            .filter_map(|m| fence_number(m.location.as_ref().strip_prefix(&strip)?))
            .max()
            .unwrap_or(0);
        let mut inventory = NamespaceInventory::default();
        let out = &mut inventory.head;
        if current > 0 {
            out.generation = Some(format!("r-{current}"));
        }
        for meta in keys {
            let Some((id, rel)) = meta
                .location
                .as_ref()
                .strip_prefix(&strip)
                .and_then(data_generation)
            else {
                continue;
            };
            if id != current {
                if include_objects && id < current {
                    let scope = if id == 0 {
                        ns.to_owned()
                    } else {
                        format!("{ns}/g/{id:020}")
                    };
                    inventory.retired.push(RemoteObjectMeta {
                        rel_key: format!("ns/{scope}/{rel}"),
                        location: meta.location,
                        size_bytes: meta.size,
                        last_modified_ms: meta.last_modified.timestamp_millis(),
                    });
                }
                continue;
            }
            if rel == "generation" && current == 0 {
                let tag = meta.e_tag.as_deref().filter(|s| !s.is_empty());
                out.generation = Some(self.read_generation(ns, &meta.location, tag).await?);
            } else if rel == "tombstone.json" {
                out.has_tombstone = true;
            } else if let Some(ep) = rel
                .strip_prefix("manifests/")
                .and_then(|s| s.strip_suffix(".json"))
                .and_then(|s| s.parse::<u64>().ok())
            {
                out.manifest_epochs.push(ep);
            } else if let Some(seq) = rel
                .strip_prefix("wal/")
                .and_then(|s| s.strip_suffix(".wal"))
                .and_then(|s| s.parse::<u64>().ok())
            {
                out.wal_seqs.push(seq);
            }
            if include_objects {
                inventory.objects.push(RemoteObjectMeta {
                    rel_key: format!("ns/{ns}/{rel}"),
                    location: meta.location,
                    size_bytes: meta.size,
                    last_modified_ms: meta.last_modified.timestamp_millis(),
                });
            }
        }
        out.manifest_epochs.sort_unstable();
        out.wal_seqs.sort_unstable();
        out.latest_manifest_epoch = out.manifest_epochs.last().copied();
        Ok(inventory)
    }

    pub async fn inspect_namespace(&self, ns: &str) -> Result<NamespaceRemoteListing> {
        Ok(self.inventory(ns, false).await?.head)
    }

    pub(crate) async fn list_generation_objects(&self, ns: &str) -> Result<NamespaceInventory> {
        self.inventory(ns, true).await
    }

    pub async fn get_bytes(&self, path: &ObjPath) -> Result<Option<Bytes>> {
        Ok(self
            .get_with_meta(path, |_| ())
            .await?
            .map(|(bytes, ())| bytes))
    }

    /// Select metadata from the same GET as the payload, including on retries.
    /// A subsequent LIST or HEAD could already observe a different object.
    async fn get_with_meta<T: Default>(
        &self,
        path: &ObjPath,
        select: impl Fn(&object_store::ObjectMeta) -> T,
    ) -> Result<Option<(Bytes, T)>> {
        use tracing::Instrument;
        let priority = current_io_priority();
        let span = tracing::debug_span!(
            "kallima.storage.get",
            key = path.as_ref(),
            prio = priority.as_str()
        );
        let request = async move {
            self.shared.gets.fetch_add(1, Ordering::Relaxed);
            let delay = self.simulated_get_delay;
            let res = self
                .io
                .execute(priority, || async {
                    #[cfg(any(test, feature = "failpoints"))]
                    if !self.fault_injector.check_get(path.as_ref()).await? {
                        return Ok(None);
                    }
                    if let Some(delay) = delay {
                        tokio::time::sleep(delay).await;
                    }
                    match self.store.get(path).await {
                        Ok(res) => {
                            let metadata = select(&res.meta);
                            let size = res.meta.size;
                            // The GET headers provide the exact length without an
                            // extra HEAD. Admit the body before collecting it.
                            let (_bytes, memory) = self.io.acquire_inflight_bytes(size).await?;
                            let (bytes, memory) = range_cost::bounded_body(res, size, memory)
                                .await
                                .map_err(|e| KallimaError::Storage(e.to_string()))?;
                            #[cfg(any(test, feature = "failpoints"))]
                            let bytes = self.maybe_corrupt_read_bytes(
                                fault_inject::FailpointKind::ReadGet,
                                path,
                                bytes,
                            );
                            let len = bytes.len() as u64;
                            self.shared
                                .bytes_downloaded
                                .fetch_add(len, Ordering::Relaxed);
                            self.record_egress(path, len);
                            if let Some(prof) = crate::runtime::current_profile() {
                                prof.add_bytes_downloaded(len);
                            }
                            let metadata = if len == size { metadata } else { T::default() };
                            Ok(Some((
                                io_scheduler::retain_body(bytes, memory, None)?,
                                metadata,
                            )))
                        }
                        Err(object_store::Error::NotFound { .. }) => Ok(None),
                        Err(e) => Err(KallimaError::Storage(e.to_string())),
                    }
                })
                .await?;
            if let Some((b, _)) = &res {
                let len = b.len() as u64;
                #[cfg(any(test, feature = "experimental-routing"))]
                root_chain::budget::transfer(len, false).await;
                self.io.throttle_background_bytes(priority, len).await?;
                crate::runtime::record_current_bytes_read(len)?;
            }
            match res {
                Some((raw, metadata)) if raw.len() >= 4 && &raw[0..4] == crypto::KENC_MAGIC => {
                    let provider = self.key_provider.as_ref().ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "encrypted KENC v1 object '{}' requires an active KeyProvider",
                            path.as_ref()
                        ))
                    })?;
                    let (ns_id, rel_key) = self.extract_ns_and_rel_key(path);
                    let header = KencHeader::parse(&raw)?;
                    let memory =
                        self.reserve_plain_body(&header, 0, header.plaintext_len, raw.len())?;
                    let plain = crypto::decrypt_kenc_v1(provider.as_ref(), &ns_id, &rel_key, &raw)?;
                    Ok(Some((
                        io_scheduler::retain_body(plain.into(), memory, None)?,
                        metadata,
                    )))
                }
                other => Ok(other),
            }
        };
        io_scheduler::cancellable_read(Box::pin(request))
            .instrument(span)
            .await
    }

    // Input, output and one decrypted block can coexist. The charge for
    // temporary scratch space is shed when the exact output is retained.
    fn reserve_plain_body(
        &self,
        header: &KencHeader,
        first_block: u64,
        len: u64,
        physical: usize,
    ) -> Result<Option<crate::runtime::MemoryReservation>> {
        if len > physical as u64 {
            return Err(KallimaError::CorruptArtifact(
                "invalid KENC payload length".into(),
            ));
        }
        let scratch = header.block_plaintext_len(first_block) as u64;
        self.io.reserve_range_assembly(len.saturating_add(scratch))
    }

    /// Bounded HTTP `Range: bytes=start-(end-1)` read universally supported across LocalFS, InMemory,
    /// AWS S3, R2, MinIO, Aliyun OSS (OpenDAL), and Tencent COS (OpenDAL).
    pub async fn get_range(
        &self,
        path: &ObjPath,
        range: std::ops::Range<u64>,
    ) -> Result<Option<Bytes>> {
        self.get_range_with_priority(path, range, current_io_priority())
            .await
    }

    pub async fn get_range_with_priority(
        &self,
        path: &ObjPath,
        range: std::ops::Range<u64>,
        priority: IoPriority,
    ) -> Result<Option<Bytes>> {
        self.get_range_in_batch(path, range, priority, None).await
    }

    /// A batch may have admitted the entire plaintext response before
    /// dispatch. Encrypted input buffers and header probes remain separate.
    pub(crate) async fn get_range_in_batch(
        &self,
        path: &ObjPath,
        range: Range<u64>,
        priority: IoPriority,
        batch: Option<&Arc<QueryMemoryGuard>>,
    ) -> Result<Option<Bytes>> {
        use tracing::Instrument;
        let span = tracing::debug_span!(
            "kallima.storage.get_range",
            key = path.as_ref(),
            start = range.start,
            end = range.end,
            prio = priority.as_str()
        );
        async move {
            // Fast O(1) KENC v1 Range-to-Block translation when client-side BYOK is enabled.
            if self.key_provider.is_some() {
                let Some(entry) = self.load_or_fetch_kenc_entry(path, priority).await? else {
                    return Ok(None);
                };
                if let CachedKencEntry::Encrypted { header, gcm } = entry {
                    let Some((fb, lb, phys_range, clamped_plain)) =
                        header.translate_plain_range(range.clone())
                    else {
                        return Ok(Some(Bytes::new()));
                    };
                    let Some(phys_bytes) = self
                        .get_physical_range(path, phys_range, priority, None)
                        .await?
                    else {
                        return Ok(None);
                    };
                    let (ns_id, rel_key) = self.extract_ns_and_rel_key(path);
                    let memory = self.reserve_plain_body(
                        &header,
                        fb,
                        clamped_plain.end - clamped_plain.start,
                        phys_bytes.len(),
                    )?;
                    let plain = crypto::decrypt_kenc_v1_blocks(
                        &header,
                        &gcm,
                        &ns_id,
                        &rel_key,
                        fb,
                        lb,
                        &phys_bytes,
                        clamped_plain,
                    )?;
                    return Ok(Some(io_scheduler::retain_body(plain.into(), memory, None)?));
                }
            }

            self.get_physical_range(path, range, priority, batch).await
        }
        .instrument(span)
        .await
    }

    /// All physical reads, including KENC header probes, share range dedup,
    /// concurrency limits, byte accounting and cancellation.
    async fn get_physical_range(
        &self,
        path: &ObjPath,
        range: Range<u64>,
        priority: IoPriority,
        batch: Option<&Arc<QueryMemoryGuard>>,
    ) -> Result<Option<Bytes>> {
        let io = self.io_config();
        let limit = io.max_inflight_bytes;
        let bytes = range.end.saturating_sub(range.start);
        if !io.adaptive_ranges || limit == 0 || bytes <= limit {
            return Ok(self
                .get_physical_chunk(path, range, priority)
                .await?
                .map(|p| p.bytes));
        }

        // Bound the assembly by the first response's real object size. A full
        // chunk can end exactly at EOF; starting another GET there yields 416.
        let first_end = range.start + limit;
        let Some(first) = self
            .get_physical_chunk(path, range.start..first_end, priority)
            .await?
        else {
            return Ok(None);
        };
        let object = first.object.ok_or_else(|| {
            KallimaError::Storage("missing object metadata for split Range".into())
        })?;
        let stop = range.end.min(object.size);
        if stop <= first_end {
            return Ok(Some(first.bytes));
        }

        let bytes = stop - range.start;
        // This joined buffer is the caller's requested output. Only callers
        // without a covering batch need another query-level reservation.
        let query = match batch {
            Some(held) if held.bytes() >= bytes => Arc::clone(held),
            _ => Arc::new(crate::runtime::reserve_current_query_memory(bytes)?),
        };
        let retained = self.io.reserve_range_assembly(bytes)?;
        // The first body still owns its reservation, even after its I/O
        // permit was returned. Release it before requesting another chunk.
        let mut joined = range_cost::assembly_buffer(bytes)?;
        joined.extend_from_slice(&first.bytes);
        drop(first.bytes);
        let mut start = first_end;
        while start < stop {
            let end = start.saturating_add(limit).min(stop);
            let Some(part) = self.get_physical_chunk(path, start..end, priority).await? else {
                return Ok(None);
            };
            if part.object.as_ref() != Some(&object) {
                return Err(KallimaError::Storage(
                    "object changed during split Range".into(),
                ));
            }
            joined.extend_from_slice(&part.bytes);
            start = end;
        }
        Ok(Some(io_scheduler::retain_body(
            joined.into(),
            retained,
            Some(query),
        )?))
    }

    async fn get_physical_chunk(
        &self,
        path: &ObjPath,
        range: Range<u64>,
        priority: IoPriority,
    ) -> Result<Option<range_cost::RangeChunk>> {
        let path_key = path.as_ref().to_string();
        let out = self
            .io
            .execute_chunk_dedup(path_key, range.clone(), priority, true, |memory| {
                let range = &range;
                async move {
                    #[cfg(any(test, feature = "failpoints"))]
                    self.check_io_fault(fault_inject::FailpointKind::ReadRange, path)
                        .await?;
                    self.shared.gets.fetch_add(1, Ordering::Relaxed);
                    self.shared.range_gets.fetch_add(1, Ordering::Relaxed);
                    let now = self.shared.range_inflight.fetch_add(1, Ordering::Relaxed) + 1;
                    self.shared
                        .peak_parallel_ranges
                        .fetch_max(now, Ordering::Relaxed);
                    let _inflight = RangeInflightGuard {
                        inflight: &self.shared.range_inflight,
                    };
                    match self.fetch_range_bytes(path, range.clone(), memory).await {
                        Ok((range_cost::RangeChunk { bytes, object }, memory)) => {
                            #[cfg(any(test, feature = "failpoints"))]
                            let bytes = self.maybe_corrupt_read_bytes(
                                fault_inject::FailpointKind::ReadRange,
                                path,
                                bytes,
                            );
                            let len = bytes.len() as u64;
                            self.shared
                                .bytes_downloaded
                                .fetch_add(len, Ordering::Relaxed);
                            self.record_egress(path, len);
                            if let Some(meta) = &object {
                                let expected = range.end.min(meta.size).saturating_sub(range.start);
                                if len != expected {
                                    return Err(KallimaError::CorruptArtifact(
                                        "invalid Range response length".into(),
                                    ));
                                }
                            }
                            Ok(Some((range_cost::RangeChunk { bytes, object }, memory)))
                        }

                        Err(object_store::Error::NotFound { .. }) => Ok(None),
                        Err(e) => Err(KallimaError::Storage(e.to_string())),
                    }
                }
            })
            .await?;
        if let Some(prof) = crate::runtime::current_profile() {
            prof.add_range_gets(1);
            if let Some(ref b) = out {
                prof.add_bytes_downloaded(b.bytes.len() as u64);
            }
        }
        if let Some(ref b) = out {
            crate::runtime::record_current_bytes_read(b.bytes.len() as u64)?;
        }
        Ok(out)
    }

    /// Coalesces `ranges` whose gap is `<= io.range_coalesce_gap_bytes` into minimal contiguous
    /// spans, then fetches the spans concurrently (at most `io.max_parallel_ranges` in flight).
    /// Results are ordered by span start; `data == None` marks a span on a missing object.
    pub async fn get_ranges_coalesced(
        &self,
        path: &ObjPath,
        ranges: &[Range<u64>],
        priority: IoPriority,
    ) -> Result<Vec<RangeFetch>> {
        self.fetch_merged_ranges(
            path,
            ranges,
            priority,
            self.io.config().range_coalesce_gap_bytes,
            None,
        )
        .await
    }

    /// Sparse query batches are charged by aligned block. Never bridge an
    /// unrequested gap, even when ordinary entry reads allow overfetch.
    pub(crate) async fn get_ranges_exact(
        &self,
        path: &ObjPath,
        ranges: &[Range<u64>],
        priority: IoPriority,
    ) -> Result<Vec<RangeFetch>> {
        self.fetch_merged_ranges(path, ranges, priority, 0, None)
            .await
    }

    pub(crate) async fn get_reserved_ranges_exact(
        &self,
        path: &ObjPath,
        ranges: &[Range<u64>],
        priority: IoPriority,
        batch: &Arc<QueryMemoryGuard>,
    ) -> Result<Vec<RangeFetch>> {
        self.fetch_merged_ranges(path, ranges, priority, 0, Some(batch))
            .await
    }

    async fn fetch_merged_ranges(
        &self,
        path: &ObjPath,
        ranges: &[Range<u64>],
        priority: IoPriority,
        max_gap: u64,
        batch: Option<&Arc<QueryMemoryGuard>>,
    ) -> Result<Vec<RangeFetch>> {
        let spans = coalesce_ranges(ranges, max_gap);
        let batch = batch.filter(|held| {
            spans
                .iter()
                .fold(0u64, |n, span| n.saturating_add(span.end - span.start))
                <= held.bytes()
        });
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let parallel = self.io.config().max_parallel_ranges.max(1);
        let mut out: Vec<RangeFetch> = futures::stream::iter(spans.into_iter().map(|span| {
            let path_ref: &ObjPath = path;
            async move {
                self.get_range_in_batch(path_ref, span.clone(), priority, batch)
                    .await
                    .map(|data| RangeFetch { span, data })
            }
        }))
        .buffer_unordered(parallel)
        .try_collect()
        .await?;
        out.sort_by_key(|f| f.span.start);
        Ok(out)
    }

    pub async fn head_size(&self, path: &ObjPath) -> Result<Option<u64>> {
        if self.key_provider.is_some() {
            let Some(entry) = self
                .load_or_fetch_kenc_entry(path, current_io_priority())
                .await?
            else {
                return Ok(None);
            };
            if let CachedKencEntry::Encrypted { header, .. } = entry {
                return Ok(Some(header.plaintext_len));
            }
        }
        self.io
            .execute(current_io_priority(), || async {
                match self.store.head(path).await {
                    Ok(meta) => Ok(Some(meta.size)),
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Err(e) => Err(KallimaError::Storage(e.to_string())),
                }
            })
            .await
    }

    pub async fn exists(&self, path: &ObjPath) -> Result<bool> {
        self.io
            .execute(current_io_priority(), || async {
                match self.store.head(path).await {
                    Ok(_) => Ok(true),
                    Err(object_store::Error::NotFound { .. }) => Ok(false),
                    Err(e) => Err(KallimaError::Storage(e.to_string())),
                }
            })
            .await
    }

    pub async fn put_overwrite(&self, path: &ObjPath, data: Bytes) -> Result<PutResult> {
        use tracing::Instrument;
        let payload = if let Some(ref provider) = self.key_provider {
            let (ns_id, rel_key) = self.extract_ns_and_rel_key(path);
            Bytes::from(crypto::encrypt_kenc_v1(
                provider.as_ref(),
                &ns_id,
                &rel_key,
                &data,
            )?)
        } else {
            data
        };
        let priority = current_io_priority();
        let len = payload.len() as u64;
        let span = tracing::debug_span!(
            "kallima.storage.put",
            key = path.as_ref(),
            bytes = len,
            prio = priority.as_str()
        );
        async move {
            self.shared.puts.fetch_add(1, Ordering::Relaxed);
            let res = self
                .io
                .execute_with_bytes(priority, len, || async {
                    #[cfg(any(test, feature = "failpoints"))]
                    if let Some(pt) = fault_inject::FaultInjector::classify_put_key(path.as_ref()) {
                        self.check_io_fault(pt, path).await?;
                    }
                    self.store
                        .put(path, PutPayload::from_bytes(payload.clone()))
                        .await
                        .map_err(|e| KallimaError::Storage(e.to_string()))
                })
                .await?;
            self.invalidate_kenc_entry(path);
            Ok(res)
        }
        .instrument(span)
        .await
    }

    /// Atomic `If-None-Match: *` create. Maps conflicts to `KallimaError::AlreadyExists`, which the
    /// IO scheduler classifies as permanent (never retried or swallowed).
    pub async fn put_create(&self, path: &ObjPath, data: Bytes) -> Result<PutResult> {
        let payload = if let Some(ref provider) = self.key_provider {
            let (ns_id, rel_key) = self.extract_ns_and_rel_key(path);
            Bytes::from(crypto::encrypt_kenc_v1(
                provider.as_ref(),
                &ns_id,
                &rel_key,
                &data,
            )?)
        } else {
            data
        };
        self.create_payload(path, payload, None).await
    }

    // A staged file already owns its byte window and memory. Both paths
    // share conditional creation, retries, failpoints and conflict handling.
    async fn create_payload(
        &self,
        path: &ObjPath,
        payload: Bytes,
        admitted: Option<(io_scheduler::Transfer, multipart::UploadLease)>,
    ) -> Result<PutResult> {
        use tracing::Instrument;
        let priority = current_io_priority();
        let len = payload.len() as u64;
        let span = tracing::debug_span!(
            "kallima.storage.put_create",
            key = path.as_ref(),
            bytes = len,
            prio = priority.as_str()
        );
        async move {
            self.shared.puts.fetch_add(1, Ordering::Relaxed);
            let (transfer, lease) = match admitted {
                Some(admitted) => admitted,
                None => (
                    self.io.admit_transfer(priority, len).await?,
                    multipart::UploadLease::default(),
                ),
            };
            let res = self
                .io
                .execute_admitted(transfer, || async {
                    #[cfg(any(test, feature = "failpoints"))]
                    if let Some(pt) = fault_inject::FaultInjector::classify_put_key(path.as_ref()) {
                        self.check_io_fault(pt, path).await?;
                    }
                    #[cfg(any(test, feature = "experimental-routing"))]
                    root_chain::budget::transfer(len, true).await;
                    let opts = PutOptions::from(PutMode::Create);
                    match self
                        .store
                        .put_opts(path, PutPayload::from_bytes(payload.clone()), opts)
                        .await
                    {
                        Ok(res) => {
                            // A lost success response must not pin a committed
                            // object in the engine's transfer pool forever.
                            lease.commit();
                            #[cfg(any(test, feature = "failpoints"))]
                            {
                                use fault_inject::FailpointKind as Point;
                                let response = match fault_inject::FaultInjector::classify_put_key(
                                    path.as_ref(),
                                ) {
                                    Some(Point::ManifestCas) => Some(Point::ManifestCasResponse),
                                    Some(Point::WalPut) => Some(Point::WalPutResponse),
                                    _ => None,
                                };
                                if let Some(point) = response {
                                    self.check_io_fault(point, path).await?;
                                }
                            }
                            Ok(res)
                        }
                        Err(object_store::Error::AlreadyExists { path, .. }) => {
                            self.shared.conflicts.fetch_add(1, Ordering::Relaxed);
                            Err(KallimaError::AlreadyExists(path))
                        }
                        Err(e) => Err(KallimaError::Storage(e.to_string())),
                    }
                })
                .await?;
            self.invalidate_kenc_entry(path);
            Ok(res)
        }
        .instrument(span)
        .await
    }

    /// Streams a staged local file into object storage without loading the entire object into RAM.
    ///
    /// - Files `<= MULTIPART_UPLOAD_THRESHOLD_BYTES` (`8 MiB`) use single-shot atomic `PutMode::Create`.
    /// - Files `> MULTIPART_UPLOAD_THRESHOLD_BYTES` stream in `5 MiB` parts via `ObjectStore::put_multipart`
    ///   with `IoScheduler v2` priority & background bandwidth throttling, calling `abort()` on any error.
    ///   Segment visibility atomicity is strictly guaranteed by Manifest `PutMode::Create` CAS.
    pub async fn put_create_file(
        &self,
        path: &ObjPath,
        file_path: &std::path::Path,
    ) -> Result<u64> {
        self.put_create_file_with_threshold(
            path,
            file_path,
            MULTIPART_UPLOAD_THRESHOLD_BYTES,
            MULTIPART_PART_SIZE_BYTES,
        )
        .await
    }

    /// Streaming file upload with configurable multipart threshold and part size (for testing & tuning).
    ///
    /// The engine budgets staged buffers through acceptance and retries,
    /// including retained multipart bodies and their completion copy.
    /// Committed object storage is outside this budget, even when InMemory
    /// stores the original Bytes in this process. GETs have their own leases.
    pub async fn put_create_file_with_threshold(
        &self,
        path: &ObjPath,
        file_path: &std::path::Path,
        threshold_bytes: u64,
        part_size_bytes: usize,
    ) -> Result<u64> {
        self.put_staged_file(path, file_path, threshold_bytes, part_size_bytes, None)
            .await
    }

    /// A compactor can be cancelled during a blocking file read. Hold its
    /// scratch reservation until the last detached file handle closes.
    pub(crate) async fn put_owned_file(
        &self,
        path: &ObjPath,
        file_path: &std::path::Path,
        owner: Arc<dyn Send + Sync>,
    ) -> Result<u64> {
        self.put_staged_file(
            path,
            file_path,
            MULTIPART_UPLOAD_THRESHOLD_BYTES,
            MULTIPART_PART_SIZE_BYTES,
            Some(owner),
        )
        .await
    }

    async fn put_staged_file(
        &self,
        path: &ObjPath,
        file_path: &std::path::Path,
        threshold_bytes: u64,
        part_size_bytes: usize,
        owner: Option<Arc<dyn Send + Sync>>,
    ) -> Result<u64> {
        use tracing::Instrument;
        let file_len = fs::metadata(file_path)?.len();
        if file_len <= threshold_bytes {
            let input = multipart::Input::open(self, path, file_path, file_len, owner).await?;
            let layout = input.single_layout()?;
            let mut transfer = self
                .io
                .admit_transfer(current_io_priority(), layout.wire)
                .await?;
            if let Some(held) = &mut transfer.memory {
                held.grow(layout.scratch)?;
            }
            let (finished, payload, lease) = input.read(layout, transfer.memory.take()).await?;
            finished.check_length(file_len)?;
            drop(finished);
            self.create_payload(path, payload, Some((transfer, lease)))
                .await?;
            return Ok(file_len);
        }

        let priority = current_io_priority();
        let part_size = part_size_bytes.max(4096);
        let span = tracing::debug_span!(
            "kallima.storage.put_create_file_multipart",
            key = path.as_ref(),
            bytes = file_len,
            part_size = part_size,
            prio = priority.as_str()
        );
        async move {
            crate::runtime::context::check_current_interrupt_now()?;
            if self.exists(path).await? {
                self.shared.conflicts.fetch_add(1, Ordering::Relaxed);
                return Err(KallimaError::AlreadyExists(path.to_string()));
            }

            let upload = self
                .io
                .execute(priority, || async {
                    self.store
                        .put_multipart(path)
                        .await
                        .map_err(|e| KallimaError::Storage(format!("put_multipart init: {e}")))
                })
                .await?;

            let mut guard = multipart::PendingUpload::new(upload);
            let upload = guard.get_mut()?;
            let mut pending = Vec::new();
            let upload_res: Result<u64> = async {
                let mut input =
                    multipart::Input::open(self, path, file_path, file_len, owner).await?;
                let mut uploaded_bytes = 0u64;
                while input.remaining() > 0 {
                    crate::runtime::context::check_current_interrupt_now()?;
                    // Match the GET ordering. Never wait for a priority slot
                    // while holding the byte permits needed by its owner.
                    let _permit = self.io.acquire(priority).await?;
                    let layout = input.layout(part_size)?;
                    let (_bytes, mut memory) = self.io.acquire_inflight_bytes(layout.wire).await?;
                    if let Some(guard) = &mut memory {
                        guard.grow(layout.scratch)?;
                    }
                    let (next, chunk, lease) = input.read(layout, memory).await?;
                    input = next;
                    self.io
                        .throttle_background_bytes(priority, layout.wire)
                        .await?;
                    crate::runtime::context::check_current_interrupt_now()?;
                    #[cfg(any(test, feature = "failpoints"))]
                    self.check_io_fault(fault_inject::FailpointKind::SegmentMultipartUpload, path)
                        .await?;
                    upload
                        .put_part(PutPayload::from_bytes(chunk))
                        .await
                        .map_err(|e| {
                            KallimaError::Storage(format!("multipart put_part failed: {e}"))
                        })?;
                    if lease.retained() {
                        pending.push(lease);
                    }
                    uploaded_bytes = uploaded_bytes.saturating_add(layout.wire);
                }

                crate::runtime::context::check_current_interrupt_now()?;
                let _permit = self.io.acquire(priority).await?;
                #[cfg(any(test, feature = "failpoints"))]
                self.check_io_fault(fault_inject::FailpointKind::SegmentMultipartComplete, path)
                    .await?;
                // InMemory builds the final contiguous object while all its
                // inputs are still live. Budget that extra allocation before
                // complete(). Streaming backends drop the part on acceptance.
                let _assembly = if pending.iter().any(multipart::UploadLease::retained) {
                    self.io.reserve_range_assembly(uploaded_bytes)?
                } else {
                    None
                };
                upload.complete().await.map_err(|e| {
                    KallimaError::Storage(format!("multipart complete failed: {e}"))
                })?;
                Ok(uploaded_bytes)
            }
            .await;

            match upload_res {
                Ok(bytes) => {
                    guard.disarm();
                    for lease in pending {
                        lease.commit();
                    }
                    self.shared.puts.fetch_add(1, Ordering::Relaxed);
                    self.shared
                        .multipart_uploads
                        .fetch_add(1, Ordering::Relaxed);
                    self.invalidate_kenc_entry(path);
                    Ok(bytes)
                }
                Err(err) => {
                    let _ = upload.abort().await;
                    guard.disarm();
                    Err(err)
                }
            }
        }
        .instrument(span)
        .await
    }

    pub async fn list_prefix(&self, prefix: &ObjPath) -> Result<Vec<ObjPath>> {
        Ok(self
            .list_metas(prefix)
            .await?
            .into_iter()
            .map(|m| m.location)
            .collect())
    }

    async fn list_metas(&self, prefix: &ObjPath) -> Result<Vec<object_store::ObjectMeta>> {
        self.shared.lists.fetch_add(1, Ordering::Relaxed);
        self.io
            .execute(current_io_priority(), || async {
                let metas = self
                    .store
                    .list(Some(prefix))
                    .try_collect::<Vec<_>>()
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))?;
                Ok(metas)
            })
            .await
    }

    /// Current generation only. Relative keys are logical, locations are physical.
    pub async fn list_ns_object_metas(&self, ns: &str) -> Result<Vec<RemoteObjectMeta>> {
        Ok(self.list_generation_objects(ns).await?.objects)
    }

    pub async fn delete_key(&self, path: &ObjPath) -> Result<()> {
        self.shared.deletes.fetch_add(1, Ordering::Relaxed);
        let res = self
            .io
            .execute(current_io_priority(), || async {
                #[cfg(any(test, feature = "failpoints"))]
                self.check_io_fault(fault_inject::FailpointKind::GcDelete, path)
                    .await?;
                match self.store.delete(path).await {
                    Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                    Err(e) => Err(KallimaError::Storage(e.to_string())),
                }
            })
            .await;
        self.invalidate_kenc_entry(path);
        res
    }

    /// Lists all active namespaces visible under `ns/` (having manifests or WALs and no tombstone).
    pub async fn list_namespaces(&self, filter_prefix: Option<&str>) -> Result<Vec<String>> {
        let root = self.key("ns");
        let keys = self.list_prefix(&root).await?;
        let strip = format!("{root}/");
        // Keep only the greatest fence per namespace, independent of LIST order.
        let mut states = std::collections::BTreeMap::<&str, (u64, bool, bool)>::new();
        for key in &keys {
            let Some((ns, rel)) = key
                .as_ref()
                .strip_prefix(&strip)
                .and_then(|s| s.split_once('/'))
            else {
                continue;
            };
            if filter_prefix.is_some_and(|p| !ns.starts_with(p)) {
                continue;
            }
            let state = states.entry(ns).or_default();
            let (id, file) = match fence_number(rel) {
                Some(n) => (n, ""),
                None => match data_generation(rel) {
                    Some(pair) => pair,
                    None => continue,
                },
            };
            if id > state.0 {
                *state = (id, false, false);
            }
            if id == state.0 {
                state.1 |= file.starts_with("wal/") || file.starts_with("manifests/");
                state.2 |= file == "tombstone.json";
            }
        }
        Ok(states
            .into_iter()
            .filter(|(_, (_, data, tombstone))| *data && !*tombstone)
            .map(|(ns, _)| ns.to_owned())
            .collect())
    }

    /// Atomically retire the current prefix before reclaiming its objects.
    /// The greatest fence is never removed. Delayed or duplicate purges can
    /// only affect prefixes strictly older than the fence they published.
    pub async fn purge_namespace_objects(&self, ns: &str) -> Result<usize> {
        validate_namespace_id(ns)?;
        let victim = self.inspect_namespace(ns).await?;
        manifest::load_listed_head(self, ns, &victim).await?;
        self.retire_namespace(ns, victim.generation.as_deref())
            .await
    }

    pub(crate) async fn retire_namespace(
        &self,
        ns: &str,
        generation: Option<&str>,
    ) -> Result<usize> {
        let prefix = self.ns_prefix(ns);
        let strip = format!("{prefix}/");
        let next = incarnation(generation)
            .checked_add(1)
            .ok_or_else(|| KallimaError::Storage("namespace incarnation overflow".into()))?;
        let fence = self.key(&format!("ns/{ns}/incarnations/{next:020}"));
        match self.put_create(&fence, Bytes::new()).await {
            Ok(_) | Err(KallimaError::AlreadyExists(_)) => {}
            Err(err) => return Err(err),
        }
        // S3 can return 409 without creating anything. object_store maps this
        // and a real 412 to AlreadyExists. Confirm the durable lower bound
        // before issuing *any* DELETE, including when another purger won.
        let keys = self.list_prefix(&prefix).await?;
        if !keys.iter().any(|key| {
            key.as_ref()
                .strip_prefix(&strip)
                .and_then(fence_number)
                .is_some_and(|n| n >= next)
        }) {
            return Err(KallimaError::Storage(format!(
                "namespace {ns} retirement fence {next} unconfirmed, cleanup aborted"
            )));
        }
        let mut count = 0;
        for key in keys {
            let Some(rel) = key.as_ref().strip_prefix(&strip) else {
                continue;
            };
            let id = fence_number(rel).or_else(|| data_generation(rel).map(|pair| pair.0));
            if id.is_some_and(|n| n < next) {
                self.delete_key(&key).await?;
                count += 1;
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::kseg::{pack_kseg, read_docs_jsonl, unpack_kseg_atomic, SegmentMeta};
    use crate::storage::manifest::{
        commit_next_manifest, create_initial_manifest, load_latest_manifest, Manifest,
    };
    use crate::storage::wal::{
        append_wal_conditional, decode_wal_batch, encode_wal_batch, list_wal_seqs_after,
        read_wal_batch, Setsum, WalBatch, WalOp,
    };
    use crate::types::{DistanceMetric, Document};
    use std::collections::BTreeMap;

    #[test]
    fn reject_invalid_head_limits_before_opening_storage() {
        for size in [0, 1, 128, 256, 1000, 1001, usize::MAX] {
            let cfg = IoConfig {
                s3_head_page_keys: size,
                ..Default::default()
            };
            let client = StorageClient::from_config_with_io(&StorageConfig::Memory, cfg);
            if (1..=1000).contains(&size) {
                assert_eq!(client.unwrap().io_config().s3_head_page_keys, size);
            } else {
                assert!(matches!(client, Err(KallimaError::InvalidArgument(_))));
            }
        }
    }

    #[test]
    fn test_validate_namespace_id() {
        assert!(validate_namespace_id("agent_42.prod-1").is_ok());
        assert!(validate_namespace_id("").is_err());
        assert!(validate_namespace_id("../etc").is_err());
        assert!(validate_namespace_id("a/b").is_err());
        assert!(validate_namespace_id(".hidden").is_err());
    }

    #[test]
    fn test_setsum_commutativity_and_wal_crc() {
        let s1 = Setsum::from_wal(1, 5, 0x1234);
        let s2 = Setsum::from_wal(2, 3, 0xABCD);
        let mut a = Setsum::default();
        a.insert(s1);
        a.insert(s2);
        let mut b = Setsum::default();
        b.insert(s2);
        b.insert(s1);
        assert_eq!(a, b);
        a.remove(s1);
        assert_eq!(a, s2);

        let batch = WalBatch {
            seq: 1,
            written_at_ms: 1000,
            ops: vec![WalOp::Delete { id: "x".into() }],
        };
        let (encoded, _) = encode_wal_batch(&batch).unwrap();
        let (decoded, _) = decode_wal_batch(&encoded).unwrap();
        assert_eq!(decoded.seq, 1);

        let mut corrupted = encoded.to_vec();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(matches!(
            decode_wal_batch(&corrupted),
            Err(KallimaError::CorruptArtifact(_))
        ));
    }

    #[tokio::test]
    async fn test_wal_conditional_put_and_manifest_cas_on_localfs() {
        let tmp = tempfile::tempdir().unwrap();
        let store = StorageClient::from_config(&StorageConfig::Local {
            local_root: tmp.path().to_path_buf(),
        })
        .unwrap();

        // 1. WAL PutMode::Create conflict test
        let b1 = WalBatch {
            seq: 1,
            written_at_ms: 100,
            ops: vec![WalOp::Delete { id: "d1".into() }],
        };
        assert!(append_wal_conditional(&store, "ns1", &b1).await.is_ok());
        let dup = append_wal_conditional(&store, "ns1", &b1).await;
        assert!(matches!(dup, Err(KallimaError::AlreadyExists(_))));
        assert_eq!(
            list_wal_seqs_after(&store, "ns1", 0).await.unwrap(),
            vec![1]
        );
        let (loaded, _, _) = read_wal_batch(&store, "ns1", 1).await.unwrap().unwrap();
        assert_eq!(loaded.seq, 1);

        // 2. Numbered Immutable Manifest CAS conflict test on LocalFileSystem
        let m0 = Manifest::new_empty("ns1", 100);
        let v0 = create_initial_manifest(&store, "ns1", &m0).await.unwrap();
        assert!(matches!(
            create_initial_manifest(&store, "ns1", &m0).await,
            Err(KallimaError::AlreadyExists(_))
        ));

        let mut m1 = v0.clone();
        m1.epoch = 1;
        m1.compacted_wal_seq = 1;
        let v1 = commit_next_manifest(&store, "ns1", &m1, 0).await.unwrap();
        assert_eq!(v1.epoch, 1);

        // Concurrent compactor attempting to commit stale epoch 0 -> 1 must get PreconditionFailed!
        let mut rival = v0.clone();
        rival.epoch = 1;
        rival.compacted_wal_seq = 999;
        let cas_err = commit_next_manifest(&store, "ns1", &rival, 0).await;
        assert!(matches!(cas_err, Err(KallimaError::PreconditionFailed(_))));

        let latest = load_latest_manifest(&store, "ns1").await.unwrap().unwrap();
        assert_eq!(latest.epoch, 1);
        assert_eq!(latest.compacted_wal_seq, 1);

        // Single-LIST namespace inspection check
        let listing = store.inspect_namespace("ns1").await.unwrap();
        assert!(!listing.has_tombstone);
        assert_eq!(listing.latest_manifest_epoch, Some(1));
        assert_eq!(listing.wal_seqs, vec![1]);
    }

    #[test]
    fn test_kseg_pack_and_atomic_unpack() {
        let tmp = tempfile::tempdir().unwrap();
        let docs = vec![Document {
            id: "doc_1".into(),
            text: Some("hello kallima".into()),
            vector: Some(vec![1.0, 0.0]),
            attributes: BTreeMap::new(),
            created_at_ms: 100,
            updated_at_ms: 100,
            expires_at_ms: None,
            ..Document::default()
        }];
        let meta = SegmentMeta {
            schema_version: 1,
            seg_id: "seg_001".into(),
            fulltext_engine: "tantivy-split-v1".into(),
            vector_engine: "flat-sq8-v1".into(),
            tokenizer_id: crate::types::default_tokenizer_id(),
            doc_count: 1,
            vector_count: 1,
            vector_dim: Some(2),
            distance_metric: DistanceMetric::Cosine,
            wal_seq: 3,
            built_at_ms: 100,
            named_vector_spaces: BTreeMap::new(),
            edge_count: 0,
        };
        let kseg_path = tmp.path().join("seg_001.kseg");
        let sz = pack_kseg(&meta, &docs, None, None, &kseg_path).unwrap();
        assert!(sz > 0);

        let bytes = fs::read(&kseg_path).unwrap();
        let target = tmp.path().join("unpacked_seg");
        let loaded_meta = unpack_kseg_atomic(&bytes, &target).unwrap();
        assert_eq!(loaded_meta.seg_id, "seg_001");
        let loaded_docs = read_docs_jsonl(&target).unwrap();
        assert_eq!(loaded_docs.len(), 1);
        assert_eq!(loaded_docs[0].id, "doc_1");
    }
}
