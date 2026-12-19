pub mod del_bitmap;
pub mod kcol;
pub mod kseg;
pub mod manifest;
pub mod wal;

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{ObjectStore, PutMode, PutOptions, PutPayload, PutResult};

use crate::config::StorageConfig;
use crate::error::{KallimaError, Result};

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
}

/// Summary of all remote objects under `ns/{ns}/` discovered in a single `LIST` call.
#[derive(Debug, Clone, Default)]
pub struct NamespaceRemoteListing {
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

/// Layer 1 wrapper over `object_store::ObjectStore`:
/// - Isolates `object_store` / `opendal` error types into `KallimaError`
/// - Relies purely on universal `PutMode::Create` (`If-None-Match: *` on S3/R2/MinIO/LocalFS,
///   and `x-oss-forbid-overwrite: true` / `x-cos-forbid-overwrite: true` on Aliyun OSS / Tencent COS)
/// - Tracks operation counts, HTTP Range gets, bytes downloaded & optional simulated latency
pub struct StorageClient {
    store: Arc<dyn ObjectStore>,
    prefix: Option<String>,
    simulated_get_delay: Option<Duration>,
    gets: AtomicU64,
    range_gets: AtomicU64,
    bytes_downloaded: AtomicU64,
    puts: AtomicU64,
    lists: AtomicU64,
    deletes: AtomicU64,
    conflicts: AtomicU64,
}

impl StorageClient {
    pub fn from_config(cfg: &StorageConfig) -> Result<Self> {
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
                        return Ok(Self::new(oss, prefix.clone()));
                    }
                    if ep.contains("myqcloud.com") {
                        let cos = build_opendal_cos(
                            bucket,
                            ep,
                            access_key_id.as_deref(),
                            secret_access_key.as_deref(),
                        )?;
                        return Ok(Self::new(cos, prefix.clone()));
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
                let s3 = builder
                    .build()
                    .map_err(|e| KallimaError::Storage(e.to_string()))?;
                (Arc::new(s3), prefix.clone())
            }
            StorageConfig::Memory => (Arc::new(InMemory::new()), None),
        };

        Ok(Self::new(store, prefix))
    }

    pub fn new(store: Arc<dyn ObjectStore>, prefix: Option<String>) -> Self {
        let clean_prefix = prefix
            .map(|p| p.trim_matches('/').to_string())
            .filter(|p| !p.is_empty());
        Self {
            store,
            prefix: clean_prefix,
            simulated_get_delay: None,
            gets: AtomicU64::new(0),
            range_gets: AtomicU64::new(0),
            bytes_downloaded: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            lists: AtomicU64::new(0),
            deletes: AtomicU64::new(0),
            conflicts: AtomicU64::new(0),
        }
    }

    pub fn with_simulated_get_delay(mut self, delay: Duration) -> Self {
        self.simulated_get_delay = Some(delay);
        self
    }

    pub fn metrics(&self) -> StorageMetrics {
        StorageMetrics {
            gets: self.gets.load(Ordering::Relaxed),
            range_gets: self.range_gets.load(Ordering::Relaxed),
            bytes_downloaded: self.bytes_downloaded.load(Ordering::Relaxed),
            puts: self.puts.load(Ordering::Relaxed),
            lists: self.lists.load(Ordering::Relaxed),
            deletes: self.deletes.load(Ordering::Relaxed),
            conditional_conflicts: self.conflicts.load(Ordering::Relaxed),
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

    /// Inspects tombstone, latest manifest epoch, and WAL sequence numbers in a SINGLE `LIST` RTT!
    pub async fn inspect_namespace(&self, ns: &str) -> Result<NamespaceRemoteListing> {
        let prefix = self.ns_prefix(ns);
        let keys = self.list_prefix(&prefix).await?;
        let ns_strip = match &self.prefix {
            Some(p) => format!("{p}/ns/{ns}/"),
            None => format!("ns/{ns}/"),
        };

        let mut out = NamespaceRemoteListing::default();
        for k in keys {
            let s = k.as_ref();
            let Some(rel) = s.strip_prefix(&ns_strip) else {
                continue;
            };
            if rel == "tombstone.json" {
                out.has_tombstone = true;
            } else if let Some(m_name) = rel.strip_prefix("manifests/") {
                if let Some(stem) = m_name.strip_suffix(".json") {
                    if let Ok(ep) = stem.parse::<u64>() {
                        out.manifest_epochs.push(ep);
                    }
                }
            } else if let Some(w_name) = rel.strip_prefix("wal/") {
                if let Some(stem) = w_name.strip_suffix(".wal") {
                    if let Ok(seq) = stem.parse::<u64>() {
                        out.wal_seqs.push(seq);
                    }
                }
            }
        }
        out.manifest_epochs.sort_unstable();
        out.wal_seqs.sort_unstable();
        out.latest_manifest_epoch = out.manifest_epochs.last().copied();
        Ok(out)
    }

    pub async fn get_bytes(&self, path: &ObjPath) -> Result<Option<Bytes>> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        if let Some(delay) = self.simulated_get_delay {
            tokio::time::sleep(delay).await;
        }
        match self.store.get(path).await {
            Ok(res) => {
                let bytes = res
                    .bytes()
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))?;
                self.bytes_downloaded
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                Ok(Some(bytes))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    /// Bounded HTTP `Range: bytes=start-(end-1)` read universally supported across LocalFS, InMemory,
    /// AWS S3, R2, MinIO, Aliyun OSS (OpenDAL), and Tencent COS (OpenDAL).
    pub async fn get_range(
        &self,
        path: &ObjPath,
        range: std::ops::Range<u64>,
    ) -> Result<Option<Bytes>> {
        self.gets.fetch_add(1, Ordering::Relaxed);
        self.range_gets.fetch_add(1, Ordering::Relaxed);
        if let Some(delay) = self.simulated_get_delay {
            tokio::time::sleep(delay).await;
        }
        match self.store.get_range(path, range).await {
            Ok(bytes) => {
                self.bytes_downloaded
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                Ok(Some(bytes))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    pub async fn head_size(&self, path: &ObjPath) -> Result<Option<u64>> {
        match self.store.head(path).await {
            Ok(meta) => Ok(Some(meta.size)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    pub async fn exists(&self, path: &ObjPath) -> Result<bool> {
        match self.store.head(path).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    pub async fn put_overwrite(&self, path: &ObjPath, data: Bytes) -> Result<PutResult> {
        self.puts.fetch_add(1, Ordering::Relaxed);
        self.store
            .put(path, PutPayload::from_bytes(data))
            .await
            .map_err(|e| KallimaError::Storage(e.to_string()))
    }

    /// Atomic `If-None-Match: *` create. Maps conflicts to `KallimaError::AlreadyExists`.
    pub async fn put_create(&self, path: &ObjPath, data: Bytes) -> Result<PutResult> {
        self.puts.fetch_add(1, Ordering::Relaxed);
        let opts = PutOptions::from(PutMode::Create);
        match self.store.put_opts(path, PutPayload::from_bytes(data), opts).await {
            Ok(res) => Ok(res),
            Err(object_store::Error::AlreadyExists { path, .. }) => {
                self.conflicts.fetch_add(1, Ordering::Relaxed);
                Err(KallimaError::AlreadyExists(path))
            }
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    pub async fn list_prefix(&self, prefix: &ObjPath) -> Result<Vec<ObjPath>> {
        self.lists.fetch_add(1, Ordering::Relaxed);
        let metas = self
            .store
            .list(Some(prefix))
            .try_collect::<Vec<_>>()
            .await
            .map_err(|e| KallimaError::Storage(e.to_string()))?;
        Ok(metas.into_iter().map(|m| m.location).collect())
    }

    /// Lists all objects under `ns/{ns}/` with their root-relative key, byte size, and `last_modified_ms`.
    pub async fn list_ns_object_metas(&self, ns: &str) -> Result<Vec<RemoteObjectMeta>> {
        let prefix = self.ns_prefix(ns);
        self.lists.fetch_add(1, Ordering::Relaxed);
        let metas = self
            .store
            .list(Some(&prefix))
            .try_collect::<Vec<_>>()
            .await
            .map_err(|e| KallimaError::Storage(e.to_string()))?;

        let root_strip = self.prefix.as_ref().map(|p| format!("{p}/"));
        let mut out = Vec::with_capacity(metas.len());
        for m in metas {
            let full = m.location.as_ref();
            let rel_key = match &root_strip {
                Some(sp) => full.strip_prefix(sp).unwrap_or(full).to_string(),
                None => full.to_string(),
            };
            out.push(RemoteObjectMeta {
                rel_key,
                location: m.location,
                size_bytes: m.size,
                last_modified_ms: m.last_modified.timestamp_millis(),
            });
        }
        Ok(out)
    }

    pub async fn delete_key(&self, path: &ObjPath) -> Result<()> {
        self.deletes.fetch_add(1, Ordering::Relaxed);
        match self.store.delete(path).await {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
            Err(e) => Err(KallimaError::Storage(e.to_string())),
        }
    }

    /// Lists all active namespaces visible under `ns/` (having manifests or WALs and no tombstone).
    pub async fn list_namespaces(&self, filter_prefix: Option<&str>) -> Result<Vec<String>> {
        let root = self.key("ns");
        let keys = self.list_prefix(&root).await?;
        let mut seen = std::collections::BTreeSet::new();
        let mut tombstones = std::collections::HashSet::new();

        let strip_prefix = match &self.prefix {
            Some(p) => format!("{p}/ns/"),
            None => "ns/".to_string(),
        };

        for k in keys {
            let s = k.as_ref();
            let Some(rest) = s.strip_prefix(&strip_prefix) else {
                continue;
            };
            let mut parts = rest.splitn(2, '/');
            let Some(ns) = parts.next() else {
                continue;
            };
            let Some(file) = parts.next() else {
                continue;
            };
            if let Some(fp) = filter_prefix {
                if !ns.starts_with(fp) {
                    continue;
                }
            }
            if file == "tombstone.json" {
                tombstones.insert(ns.to_string());
            } else {
                seen.insert(ns.to_string());
            }
        }

        Ok(seen
            .into_iter()
            .filter(|ns| !tombstones.contains(ns))
            .collect())
    }

    /// Deletes every object under `ns/{ns}/`.
    pub async fn purge_namespace_objects(&self, ns: &str) -> Result<usize> {
        let prefix = self.ns_prefix(ns);
        let keys = self.list_prefix(&prefix).await?;
        let count = keys.len();
        for k in keys {
            self.delete_key(&k).await?;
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
        assert_eq!(list_wal_seqs_after(&store, "ns1", 0).await.unwrap(), vec![1]);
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
        }];
        let meta = SegmentMeta {
            schema_version: 1,
            seg_id: "seg_001".into(),
            fulltext_engine: "tantivy-split-v1".into(),
            vector_engine: "flat-sq8-v1".into(),
            doc_count: 1,
            vector_count: 1,
            vector_dim: Some(2),
            distance_metric: DistanceMetric::Cosine,
            wal_seq: 3,
            built_at_ms: 100,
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
