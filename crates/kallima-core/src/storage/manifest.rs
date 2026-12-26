use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::config::NamespaceQuota;
use crate::error::{KallimaError, Result};
pub use crate::schema::{ColumnCatalog, NamespaceSchema, PinnedSnapshot};
use crate::storage::wal::Setsum;
use crate::storage::{generation_ns, NamespaceRemoteListing, StorageClient};
use crate::types::DistanceMetric;

pub const MANIFEST_SCHEMA_VERSION: u32 = 3;

fn check_schema_version(version: u32, ns: &str, epoch: u64) -> Result<()> {
    if !(1..=MANIFEST_SCHEMA_VERSION).contains(&version) {
        return Err(KallimaError::UnsupportedManifest(format!(
            "{ns} epoch {epoch} has schema_version {version}, supported versions are 1..={MANIFEST_SCHEMA_VERSION}"
        )));
    }
    Ok(())
}

// Older engines treated unknown tokenizer IDs as bilingual-bigram-v1.
// Gate their reads at the manifest boundary, including branches and metadata
// commits. Derive the feature from live segments so downgrades can remove it.
const TOKENIZER_V2: &str = "tokenizer_v2";

#[derive(Serialize)]
struct StoredManifest<'a> {
    #[serde(flatten)]
    manifest: &'a Manifest,
    #[serde(skip_serializing_if = "Option::is_none")]
    required_features: Option<[&'static str; 1]>,
}

impl<'a> StoredManifest<'a> {
    fn new(manifest: &'a Manifest) -> Self {
        Self {
            manifest,
            required_features: manifest.tokenizer_v2().map(|_| [TOKENIZER_V2]),
        }
    }
}

/// Inspect only the format contract before interpreting the body as a single WAL.
/// Serde skips unrelated fields without constructing a JSON tree. A future layout
/// need not even contain the fields required by today's Manifest.
fn check_format(bytes: &[u8], ns: &str, epoch: u64) -> Result<()> {
    #[derive(Deserialize)]
    struct Requirements {
        schema_version: u32,
        #[serde(default)]
        required_features: Vec<String>,
    }
    let requirements: Requirements = serde_json::from_slice(bytes).map_err(|e| {
        KallimaError::CorruptArtifact(format!("corrupt manifest epoch {epoch} for {ns}: {e}"))
    })?;
    check_schema_version(requirements.schema_version, ns, epoch)?;
    if let Some(feature) = requirements
        .required_features
        .iter()
        .find(|f| *f != TOKENIZER_V2)
    {
        return Err(KallimaError::UnsupportedManifest(format!(
            "{ns} epoch {epoch} requires feature {feature:?}"
        )));
    }
    Ok(())
}

/// Reference to an immutable `.kseg` bundle (and optional `.del` bitmap sidecar) in a namespace's LSM stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentRef {
    pub seg_id: String,
    pub fulltext_engine: String,
    pub vector_engine: String,
    /// Tokenizer ID used to build this segment's full-text index (defaults to `"bilingual-bigram-v1"`).
    #[serde(default = "crate::types::default_tokenizer_id")]
    pub tokenizer_id: String,
    pub size_bytes: u64,
    /// Optional plaintext probe length from the last docs frame through the
    /// KSG2 trailer. Only a read hint, never a substitute for the directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docs_tail_bytes: Option<u64>,
    /// Actual primary IVF leaf count at build time. Zero records an absent
    /// primary index. Older manifests may omit the statistic entirely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_nlist: Option<usize>,
    /// Optional immutable, exact values for selected promoted scalar columns.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::storage::kcol::ScalarSummary::decode"
    )]
    pub scalar_summary: Option<crate::storage::kcol::ScalarSummary>,
    pub doc_count: usize,
    /// LSM tier level (`0` = freshly flushed WAL mini-segment, `1+` = merged tiers).
    #[serde(default)]
    pub level: u8,
    /// Immutable deletion-bitmap generation (`0` = no `.del` file; `g > 0` = `{seg_id}.{g:06}.del`).
    #[serde(default)]
    pub del_gen: u64,
    /// Number of rows masked out in `del_gen`.
    #[serde(default)]
    pub deleted_count: usize,
}

impl SegmentRef {
    #[inline]
    pub fn live_docs(&self) -> usize {
        self.doc_count.saturating_sub(self.deleted_count)
    }
}

/// The optional payload is held inside the final immutable segment. It
/// never contributes an object key or affects which segments are visible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavigationRef {
    pub epoch: u64,
    pub host: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space: Option<String>,
    pub offset: u64,
    pub len: u64,
    pub crc32: u32,
}

pub(crate) const MAX_NAVIGATION_BYTES: usize = 16 << 20;
pub(crate) const MAX_NAVIGATION_SEGMENTS: usize = 4096;

impl NavigationRef {
    // An unknown optional hint cannot make a valid authoritative root unreadable.
    fn decode<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<Self>, D::Error> {
        let value = serde_json::Value::deserialize(d)?;
        if !value
            .as_array()
            .is_some_and(|v| v.len() <= 1 + crate::types::MAX_NAMED_VECTOR_SPACES)
        {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_value(value).unwrap_or_default())
    }
}

/// Deferred garbage-collection entry recorded in Manifest so superseded objects are only
/// deleted after `delete_after_ms` (preventing concurrent cold-reader 404 windows).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingGcObject {
    /// Relative key under the storage client root, e.g. `ns/foo/wal/000000000001.wal`.
    pub rel_key: String,
    pub delete_after_ms: i64,
}

/// Authoritative per-namespace metadata stored as numbered immutable files at
/// `ns/{ns}/manifests/{epoch:012}.json` (SlateDB pattern).
///
/// `segments` is ordered **OLDEST -> NEWEST** (L2/L1 base tiers followed by newer L0 tiers)
/// so newer segments naturally shadow older segments in Last-Write-Wins order.
/// Retains `active_segment` deserialization compatibility for v1 single-segment manifests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// Runtime binding from the same LIST as this epoch. Never trust a path
    /// embedded in serialized metadata to choose a different incarnation.
    #[serde(skip)]
    pub generation: Option<String>,
    pub schema_version: u32,
    pub namespace_id: String,
    pub epoch: u64,
    pub compacted_wal_seq: u64,
    /// Ordered LSM segment stack (`oldest -> newest`).
    #[serde(default)]
    pub segments: Vec<SegmentRef>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "NavigationRef::decode"
    )]
    pub navigation: Vec<NavigationRef>,
    /// Legacy v1 single-segment field (automatically migrated into `segments` on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_segment: Option<SegmentRef>,
    pub vector_dim: Option<usize>,
    /// Per-space fixed dimensions for heterogeneous named multi-vector spaces (`<= 8` spaces/ns,
    /// 0 bytes in JSON when unused).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_vector_dims: BTreeMap<String, usize>,
    pub distance_metric: DistanceMetric,
    /// Commutative checksum over compacted WALs (inspired by Chroma wal3 Setsum).
    #[serde(default)]
    pub compacted_setsum: Setsum,
    #[serde(default)]
    pub pending_gc: Vec<PendingGcObject>,
    /// Optional per-namespace multi-tenant quota persisted durably (0 RAM when namespace is dormant).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota: Option<NamespaceQuota>,
    /// Optional per-namespace time-travel history retention window in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention_ms: Option<i64>,
    /// Named snapshot pins (`tag -> PinnedSnapshot`) protected from GC and orphan sweeping.
    #[serde(default)]
    pub pinned_snapshots: BTreeMap<String, PinnedSnapshot>,
    /// Optional per-namespace attribute schema (`Flexible` / `Strict` + zero-rewrite defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<NamespaceSchema>,
    /// Immutable `ColumnId: u32` registry & dynamic `_overflow` cap (Slice 15).
    /// Serialized safely via Manifest epoch CAS; WAL writes never allocate `ColumnId`s.
    #[serde(default, skip_serializing_if = "ColumnCatalog::is_empty")]
    pub column_catalog: ColumnCatalog,
    /// Bounded FIFO ring of recent `supersede` idempotency keys `(key, new_doc_id)` (`<= 1024`,
    /// 0 bytes when unused) ensuring durable deduplication across compaction and cold restarts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_idempotency_keys: Vec<(String, String)>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

/// Hard upper bound on persisted `Manifest::recent_idempotency_keys` entries per namespace.
pub const MAX_MANIFEST_IDEMPOTENCY_KEYS: usize = 1024;

impl Manifest {
    // Even a mixed source requires a capable reader. Routed full-text
    // operations additionally require every segment to use the same ID.
    pub(crate) fn tokenizer_v2(&self) -> Option<&str> {
        use crate::types::{TOKENIZER_BILINGUAL_BIGRAM_V2, TOKENIZER_EN_STEM_V2};
        let segments = if self.segments.is_empty() {
            self.active_segment.as_slice()
        } else {
            &self.segments
        };
        segments.iter().find_map(|r| match r.tokenizer_id.as_str() {
            id @ (TOKENIZER_BILINGUAL_BIGRAM_V2 | TOKENIZER_EN_STEM_V2) => Some(id),
            _ => None,
        })
    }

    pub fn new_empty(namespace_id: &str, now_ms: i64) -> Self {
        Self {
            generation: None,
            schema_version: MANIFEST_SCHEMA_VERSION,
            namespace_id: namespace_id.to_string(),
            epoch: 0,
            compacted_wal_seq: 0,
            segments: Vec::new(),
            navigation: Vec::new(),
            active_segment: None,
            vector_dim: None,
            named_vector_dims: BTreeMap::new(),
            distance_metric: DistanceMetric::Cosine,
            compacted_setsum: Setsum::default(),
            pending_gc: Vec::new(),
            quota: None,
            retention_ms: None,
            pinned_snapshots: BTreeMap::new(),
            schema: None,
            column_catalog: ColumnCatalog::default(),
            recent_idempotency_keys: Vec::new(),
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        }
    }

    /// Looks up a previously committed `supersede` idempotency key, returning its `new_doc_id`.
    #[inline]
    pub fn find_idempotency_key(&self, key: &str) -> Option<&str> {
        self.recent_idempotency_keys
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, doc_id)| doc_id.as_str())
    }

    /// Records `(key, new_doc_id)` while preserving the strict `MAX_MANIFEST_IDEMPOTENCY_KEYS` bound.
    pub fn record_idempotency_key(&mut self, key: String, doc_id: String) {
        if let Some(pos) = self
            .recent_idempotency_keys
            .iter()
            .position(|(k, _)| k == &key)
        {
            self.recent_idempotency_keys[pos].1 = doc_id;
            return;
        }
        self.recent_idempotency_keys.push((key, doc_id));
        if self.recent_idempotency_keys.len() > MAX_MANIFEST_IDEMPOTENCY_KEYS {
            let excess = self.recent_idempotency_keys.len() - MAX_MANIFEST_IDEMPOTENCY_KEYS;
            self.recent_idempotency_keys.drain(0..excess);
        }
    }

    /// Normalizes legacy v1 `active_segment` into `segments` on load.
    pub fn normalize(&mut self) {
        if self.segments.is_empty() {
            if let Some(legacy) = self.active_segment.take() {
                self.segments.push(legacy);
            }
        } else {
            self.active_segment = None;
        }
    }

    /// Bound the aggregate range before the first speculative request.
    /// The fetched payload must independently match the complete view.
    pub(crate) fn navigation_for(
        &self,
        space: Option<&str>,
    ) -> Option<(&SegmentRef, &NavigationRef)> {
        if !(2..=MAX_NAVIGATION_SEGMENTS).contains(&self.segments.len())
            || self.navigation.len() > 1 + crate::types::MAX_NAMED_VECTOR_SPACES
        {
            return None;
        }
        let host = self.segments.last()?;
        let start = self.navigation.first()?.offset;
        let mut end = start;
        let mut found = None;
        for hint in &self.navigation {
            if hint.epoch != self.epoch
                || hint.host != self.segments.len() - 1
                || hint.offset != end
                || hint.len == 0
            {
                return None;
            }
            end = end.checked_add(hint.len)?;
            if hint.space.as_deref() == space && found.replace(hint).is_some() {
                return None;
            }
        }
        if start == 0
            || end - start > MAX_NAVIGATION_BYTES as u64
            || end.checked_add(super::kseg::KSEG_V2_TRAILER_LEN as u64)? >= host.size_bytes
        {
            return None;
        }
        Some((host, found?))
    }

    pub fn total_live_docs(&self) -> usize {
        self.segments.iter().map(SegmentRef::live_docs).sum()
    }

    pub fn total_segment_bytes(&self) -> u64 {
        self.segments.iter().map(|s| s.size_bytes).sum()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tombstone {
    pub namespace_id: String,
    pub deleted_at_ms: i64,
}

/// Lists all manifest epochs present for `ns`, sorted ascending.
pub async fn list_manifest_epochs(store: &StorageClient, ns: &str) -> Result<Vec<u64>> {
    Ok(store.inspect_namespace(ns).await?.manifest_epochs)
}

/// Loads a specific manifest epoch (normalizing v1 single-segment manifests transparently).
pub async fn load_manifest_epoch(
    store: &StorageClient,
    ns: &str,
    epoch: u64,
) -> Result<Option<Manifest>> {
    let listing = store.inspect_namespace(ns).await?;
    if listing.has_tombstone {
        return Err(KallimaError::NamespaceDeleted(ns.to_owned()));
    }
    load_manifest_epoch_in(store, ns, epoch, listing.generation.as_deref()).await
}

pub(crate) async fn load_manifest_epoch_in(
    store: &StorageClient,
    ns: &str,
    epoch: u64,
    generation: Option<&str>,
) -> Result<Option<Manifest>> {
    Ok(load_manifest_with_bytes(store, ns, epoch, generation)
        .await?
        .map(|(manifest, _)| manifest))
}

pub(crate) async fn load_manifest_with_bytes(
    store: &StorageClient,
    ns: &str,
    epoch: u64,
    generation: Option<&str>,
) -> Result<Option<(Manifest, Bytes)>> {
    let key = store.manifest_epoch_key(&generation_ns(ns, generation), epoch);
    let Some(bytes) = store.get_bytes(&key).await? else {
        return Ok(None);
    };
    let mut manifest = decode_manifest(&bytes, ns, epoch)?;
    manifest.generation = generation.map(str::to_owned);
    Ok(Some((manifest, bytes)))
}

/// All consumers of stored manifests, including fsck, must use this boundary.
pub(crate) fn decode_manifest(bytes: &[u8], ns: &str, epoch: u64) -> Result<Manifest> {
    check_format(bytes, ns, epoch)?;
    let mut manifest: Manifest = serde_json::from_slice(bytes).map_err(|e| {
        KallimaError::CorruptArtifact(format!("corrupt manifest epoch {epoch} for {ns}: {e}"))
    })?;
    if manifest.namespace_id != ns || manifest.epoch != epoch {
        return Err(KallimaError::CorruptArtifact(format!(
            "manifest identity mismatch for {ns} at epoch {epoch}"
        )));
    }
    manifest.normalize();
    Ok(manifest)
}

/// Never fall back to an older epoch on a transient GET miss.
pub async fn load_latest_manifest(store: &StorageClient, ns: &str) -> Result<Option<Manifest>> {
    let listing = store.inspect_namespace(ns).await?;
    load_listed_manifest(store, ns, &listing).await
}

pub(crate) async fn load_listed_manifest(
    store: &StorageClient,
    ns: &str,
    listing: &NamespaceRemoteListing,
) -> Result<Option<Manifest>> {
    if listing.has_tombstone {
        return Err(KallimaError::NamespaceDeleted(ns.to_owned()));
    }
    load_listed_head(store, ns, listing).await
}

// Deletion may clean an interrupted, tombstoned branch. It must still verify
// any published head before retiring the entire namespace generation.
pub(crate) async fn load_listed_head(
    store: &StorageClient,
    ns: &str,
    listing: &NamespaceRemoteListing,
) -> Result<Option<Manifest>> {
    let Some(ep) = listing.latest_manifest_epoch else {
        return Ok(None);
    };
    load_manifest_epoch_in(store, ns, ep, listing.generation.as_deref())
        .await?
        .ok_or_else(|| {
            KallimaError::PreconditionFailed(format!("manifest {ep} disappeared for {ns}"))
        })
        .map(Some)
}

/// A create can succeed for a retired prefix or a previously collected epoch.
/// Neither outcome authorizes GC or cache installation. Do not report a CAS
/// loss here, since a newer manifest might already reference our artifacts.
async fn confirm_publication(
    store: &StorageClient,
    ns: &str,
    manifest: &Manifest,
) -> Result<Manifest> {
    // The PUT has succeeded. Confirmation can itself perform a GET of the
    // generation marker. Neither its admission failure nor a stale listing
    // proves that this publisher lost the CAS. Do not expose either cleanup
    // signal to callers that own the newly referenced segment objects.
    let head = store.inspect_namespace(ns).await.map_err(|e| match e {
        KallimaError::PreconditionFailed(_)
        | KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        } => KallimaError::Storage(format!(
            "manifest {} created for {ns}, confirmation failed: {e}",
            manifest.epoch
        )),
        other => other,
    })?;
    if head.generation != manifest.generation {
        return Err(KallimaError::NamespaceDeleted(ns.to_owned()));
    }
    if head.latest_manifest_epoch != Some(manifest.epoch) {
        return Err(KallimaError::SnapshotExpired(format!(
            "manifest {} superseded for {ns}",
            manifest.epoch
        )));
    }
    Ok(manifest.clone())
}

/// Creates the initial epoch-0 manifest via `PutMode::Create` (`If-None-Match: *`).
pub async fn create_initial_manifest(
    store: &StorageClient,
    ns: &str,
    manifest: &Manifest,
) -> Result<Manifest> {
    let listing = store.inspect_namespace(ns).await?;
    create_initial_manifest_in(store, ns, manifest, &listing).await
}

/// Engine metadata writers on a WAL-only namespace must compete for
/// epoch 1 with compaction and sweep. The public bootstrap primitive above
/// retains its explicit epoch-0 contract for importers and legacy stores.
pub(crate) async fn publish_first_metadata(
    store: &StorageClient,
    ns: &str,
    mut manifest: Manifest,
    listing: &NamespaceRemoteListing,
) -> Result<Manifest> {
    if listing.wal_seqs.is_empty() {
        return create_initial_manifest_in(store, ns, &manifest, listing).await;
    }
    manifest.generation = listing.generation.clone();
    manifest.epoch = 1;
    commit_from_validated_base(store, ns, &manifest, 0).await
}

async fn create_initial_manifest_in(
    store: &StorageClient,
    ns: &str,
    manifest: &Manifest,
    listing: &NamespaceRemoteListing,
) -> Result<Manifest> {
    check_schema_version(manifest.schema_version, ns, manifest.epoch)?;
    if manifest.epoch != 0 {
        return Err(KallimaError::InvalidArgument(
            "initial manifest must have epoch 0".into(),
        ));
    }
    if listing.has_tombstone {
        return Err(KallimaError::NamespaceDeleted(ns.to_string()));
    }
    if listing.latest_manifest_epoch.is_some() {
        return Err(KallimaError::AlreadyExists(ns.to_string()));
    }
    let mut manifest = manifest.clone();
    manifest.generation = listing.generation.clone();
    if manifest.generation.is_none() && listing.wal_seqs.is_empty() {
        manifest.generation = Some(store.ensure_generation(ns).await?);
    }
    let key = store.manifest_epoch_key(&generation_ns(ns, manifest.generation.as_deref()), 0);
    let bytes = serde_json::to_vec_pretty(&StoredManifest::new(&manifest))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let _ = store.put_create(&key, Bytes::from(bytes)).await?;
    confirm_publication(store, ns, &manifest).await
}

/// Atomically commits the next manifest epoch (`expected_prev_epoch + 1`) using `PutMode::Create`.
/// External callers can construct a Manifest without loading the current layout.
pub async fn commit_next_manifest(
    store: &StorageClient,
    ns: &str,
    next_manifest: &Manifest,
    expected_prev_epoch: u64,
) -> Result<Manifest> {
    let listing = store.inspect_namespace(ns).await?;
    load_listed_manifest(store, ns, &listing).await?;
    if listing.generation != next_manifest.generation
        || listing.latest_manifest_epoch.unwrap_or(0) != expected_prev_epoch
    {
        store
            .shared
            .conflicts
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Err(KallimaError::PreconditionFailed(format!(
            "manifest base changed for {ns} at epoch {expected_prev_epoch}"
        )));
    }
    commit_from_validated_base(store, ns, next_manifest, expected_prev_epoch).await
}

/// Engine callers have already loaded a compatible base or verified an empty head.
/// A lost response may turn into AlreadyExists when the IO scheduler retries the PUT.
/// Only report a CAS loss if a different commit is durably visible at this epoch.
pub(crate) async fn commit_from_validated_base(
    store: &StorageClient,
    ns: &str,
    next_manifest: &Manifest,
    expected_prev_epoch: u64,
) -> Result<Manifest> {
    commit_observing_durability(store, ns, next_manifest, expected_prev_epoch, || {}).await
}

// Resolve local ownership immediately when the immutable create is known
// durable. Confirmation may fail independently or see a subsequent writer.
pub(crate) async fn commit_observing_durability(
    store: &StorageClient,
    ns: &str,
    next_manifest: &Manifest,
    expected_prev_epoch: u64,
    durable: impl FnOnce(),
) -> Result<Manifest> {
    check_schema_version(next_manifest.schema_version, ns, next_manifest.epoch)?;
    let target_epoch = expected_prev_epoch.checked_add(1).ok_or_else(|| {
        KallimaError::InvalidArgument(format!("manifest epoch overflow for {ns}"))
    })?;
    if next_manifest.namespace_id != ns {
        return Err(KallimaError::InvalidArgument(format!(
            "manifest namespace mismatch for {ns}"
        )));
    }
    if next_manifest.epoch != target_epoch {
        return Err(KallimaError::InvalidArgument(format!(
            "next manifest epoch must be {target_epoch}, got {}",
            next_manifest.epoch
        )));
    }
    let key = store.manifest_epoch_key(
        &generation_ns(ns, next_manifest.generation.as_deref()),
        target_epoch,
    );
    // The id belongs to this PUT, never to the in-memory Manifest cloned for the next epoch.
    // Legacy readers ignore the extra field. Retries share the same serialized payload.
    #[derive(Serialize, Deserialize)]
    struct Commit<T> {
        commit_id: Option<String>,
        #[serde(flatten)]
        manifest: T,
    }
    let commit = Commit {
        commit_id: Some(ulid::Ulid::new().to_string()),
        manifest: StoredManifest::new(next_manifest),
    };
    let bytes = Bytes::from(
        serde_json::to_vec_pretty(&commit)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
    );
    match store.put_create(&key, bytes.clone()).await {
        Ok(_) => {
            durable();
            confirm_publication(store, ns, next_manifest).await
        }
        // InflightIo admission happens before the first transport attempt.
        Err(
            e @ KallimaError::ResourceExhausted {
                pool: "inflight_io",
                ..
            },
        ) => Err(e),
        Err(err) => match store.get_bytes(&key).await {
            Ok(Some(stored)) if stored == bytes => {
                durable();
                confirm_publication(store, ns, next_manifest).await
            }
            Ok(Some(stored)) => {
                check_format(&stored, ns, target_epoch)?;
                let winner: Commit<Manifest> = serde_json::from_slice(&stored).map_err(|e| {
                    KallimaError::CorruptArtifact(format!("unreadable CAS winner {key}: {e}"))
                })?;
                if winner.commit_id == commit.commit_id
                    || winner.manifest.epoch != target_epoch
                    || winner.manifest.namespace_id != ns
                {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "unexpected CAS winner at {key}"
                    )));
                }
                Err(KallimaError::PreconditionFailed(key.to_string()))
            }
            // A delayed PUT might still commit. The caller must keep staged objects until GC.
            Ok(None) | Err(_) => Err(KallimaError::Storage(format!(
                "manifest commit outcome unknown for {key}: {err}"
            ))),
        },
    }
}

pub async fn write_tombstone(store: &StorageClient, ns: &str, now_ms: i64) -> Result<()> {
    let listing = store.inspect_namespace(ns).await?;
    load_listed_head(store, ns, &listing).await?;
    let key = store.tombstone_key(&generation_ns(ns, listing.generation.as_deref()));
    let tomb = Tombstone {
        namespace_id: ns.to_string(),
        deleted_at_ms: now_ms,
    };
    let bytes =
        serde_json::to_vec(&tomb).map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let _ = store.put_overwrite(&key, Bytes::from(bytes)).await?;
    Ok(())
}

pub async fn has_tombstone(store: &StorageClient, ns: &str) -> Result<bool> {
    Ok(store.inspect_namespace(ns).await?.has_tombstone)
}

#[cfg(test)]
#[tokio::test]
async fn generation_get_oom_after_put_is_not_permission_to_delete_its_outputs() -> Result<()> {
    use crate::clock::SystemClock;
    use crate::observability::ObservabilityHub;
    use crate::runtime::MemoryManager;

    let ns = "admission";
    let store = StorageClient::from_config(&crate::StorageConfig::Memory)?;
    let mut next = Manifest::new_empty(ns, 1);
    next.epoch = 1;
    next.generation = Some(store.ensure_generation(ns).await?);
    let memory = MemoryManager::new(1 << 20);
    // An engine on the same store starts with an empty generation cache.
    let writer = store.for_engine(
        memory.clone(),
        ObservabilityHub::new(&Default::default(), std::sync::Arc::new(SystemClock)),
    );
    memory.inject_oom_after(0);
    assert!(matches!(
        commit_from_validated_base(&writer, ns, &next, 0).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert!(load_latest_manifest(&store, ns).await?.is_none());
    memory.inject_oom_after(1);
    assert!(matches!(
        commit_from_validated_base(&writer, ns, &next, 0).await,
        Err(KallimaError::Storage(msg)) if msg.contains("confirmation failed")
    ));
    assert_eq!(load_latest_manifest(&store, ns).await?.unwrap().epoch, 1);
    Ok(())
}
