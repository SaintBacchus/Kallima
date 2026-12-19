use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::cache::delta::{DeltaOverlay, SegmentPlusDeltaPredicate};
use crate::cache::{
    ActiveSegment, CacheMetrics, CacheStatus, HotNamespace, NamespaceCacheManager,
};
use crate::clock::{Clock, SystemClock};
use crate::compact::{CompactionReport, Compactor, OrphanSweepReport};
use crate::config::EngineConfig;
use crate::error::{KallimaError, Result};
use crate::index::default_registry;
use crate::index::spi::{DocFilterSet, EngineRegistry};
use crate::query::{apply_time_decay, rrf_fuse, FusedHit, RrfConfig, TimeDecayConfig};
use crate::storage::manifest::{
    commit_next_manifest, load_manifest_epoch, write_tombstone, Manifest, MANIFEST_SCHEMA_VERSION,
};
use crate::storage::wal::{append_wal_conditional, WalBatch, WalOp};
use crate::storage::{validate_namespace_id, StorageClient, StorageMetrics};
use crate::types::{AttrValue, Document, Filter, PatchDoc, TextHit, VectorHit};

const MAX_OCC_RETRIES: usize = 32;

async fn occ_conflict_backoff(attempt: usize, instance_salt: usize) {
    // Decorrelated micro-jitter (1..=11 ms) breaks lockstep collisions across processes or instances.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mix = (instance_salt as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos)
        .wrapping_add((attempt as u64) * 31);
    let jitter_ms = (mix % 11) + 1;
    tokio::time::sleep(std::time::Duration::from_millis(jitter_ms)).await;
}

/// Input document payload for `KallimaEngine::upsert`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertDoc {
    pub id: String,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    #[serde(default)]
    pub attributes: BTreeMap<String, AttrValue>,
    /// Optional relative TTL in seconds from current clock timestamp.
    pub ttl_secs: Option<u64>,
    /// Optional explicit creation timestamp in milliseconds (allows backdating historical memories).
    pub created_at_ms: Option<i64>,
}

/// Read consistency mode for read/query/scan/aggregate operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsistencyLevel {
    /// Checks object storage for newer WALs / Manifest epochs to guarantee strict Read-After-Write.
    #[default]
    Strong,
    /// Trusts local Hot state within `cache.eventual_window_ms` (zero object-store RTTs).
    Eventual,
}

/// Hybrid search & memory recall request for `KallimaEngine::query`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    pub top_k: usize,
    pub filter: Option<Filter>,
    #[serde(default)]
    pub rrf: RrfConfig,
    pub time_decay: Option<TimeDecayConfig>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    #[serde(default = "default_true")]
    pub include_attributes: bool,
    #[serde(default)]
    pub include_vectors: bool,
}

fn default_true() -> bool {
    true
}

fn default_scan_limit() -> usize {
    1024
}

fn default_agg_limit() -> usize {
    100
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            text: None,
            vector: None,
            top_k: 10,
            filter: None,
            rrf: RrfConfig::default(),
            time_decay: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredDoc {
    pub id: String,
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub vector_score: Option<f32>,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    pub attributes: BTreeMap<String, AttrValue>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub namespace: String,
    pub took_ms: f64,
    pub cache_status: CacheStatus,
    pub results: Vec<ScoredDoc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteResult {
    pub namespace: String,
    pub wal_seq: u64,
    pub affected_count: usize,
}

/// Turbopuffer-style grouped count aggregation request (`KallimaEngine::aggregate`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateRequest {
    pub filter: Option<Filter>,
    #[serde(default)]
    pub group_by: Vec<String>,
    /// When true and grouping by a `StringList` tag field, counts each tag element separately.
    #[serde(default)]
    pub unwind_list: bool,
    #[serde(default = "default_agg_limit")]
    pub limit: usize,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
}

impl Default for AggregateRequest {
    fn default() -> Self {
        Self {
            filter: None,
            group_by: Vec::new(),
            unwind_list: false,
            limit: 100,
            consistency: ConsistencyLevel::Strong,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateGroup {
    pub key: BTreeMap<String, Option<AttrValue>>,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregateResponse {
    pub namespace: String,
    pub total_matched: usize,
    pub groups: Vec<AggregateGroup>,
    pub cache_status: CacheStatus,
    pub took_ms: f64,
}

/// Stateless keyset-paginated & column-pruned scan request (`KallimaEngine::scan`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanRequest {
    pub filter: Option<Filter>,
    /// Keyset cursor (`doc.id > after_id` in ascending lexicographical order).
    pub after_id: Option<String>,
    #[serde(default = "default_scan_limit")]
    pub limit: usize,
    #[serde(default = "default_true")]
    pub include_text: bool,
    #[serde(default)]
    pub include_vectors: bool,
    #[serde(default = "default_true")]
    pub include_attributes: bool,
    /// Optional attribute column whitelist (when set, keeps only matching keys in `doc.attributes`).
    pub attribute_projection: Option<Vec<String>>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
}

impl Default for ScanRequest {
    fn default() -> Self {
        Self {
            filter: None,
            after_id: None,
            limit: 1024,
            include_text: true,
            include_vectors: false,
            include_attributes: true,
            attribute_projection: None,
            consistency: ConsistencyLevel::Strong,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResponse {
    pub namespace: String,
    pub documents: Vec<Document>,
    pub next_cursor: Option<String>,
    pub cache_status: CacheStatus,
    pub took_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchReport {
    pub source_namespace: String,
    pub target_namespace: String,
    pub copied_segment_id: Option<String>,
    #[serde(default)]
    pub copied_segment_count: usize,
    pub copied_wal_count: usize,
    pub copied_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EngineMetrics {
    pub cache: CacheMetrics,
    pub storage: StorageMetrics,
    pub compactions_completed: u64,
    pub compaction_conflicts: u64,
    pub ttl_purged_docs: u64,
}

struct EngineInner {
    cfg: EngineConfig,
    storage: Arc<StorageClient>,
    cache: Arc<NamespaceCacheManager>,
    compactor: Arc<Compactor>,
    clock: Arc<dyn Clock>,
    bg_compacting: Mutex<HashSet<String>>,
}

/// Primary embedded facade for Kallima (`Layer 4`).
/// Cheaply cloneable (`Arc`-backed), thread-safe, and completely free of HTTP/daemon dependencies.
#[derive(Clone)]
pub struct KallimaEngine {
    inner: Arc<EngineInner>,
}

impl KallimaEngine {
    /// Opens an embedded `KallimaEngine` with default compiled-in backends and `SystemClock`.
    pub fn open(cfg: EngineConfig) -> Result<Self> {
        let storage = Arc::new(StorageClient::from_config(&cfg.storage)?);
        let registry = default_registry();
        let clock = Arc::new(SystemClock);
        Self::open_with(cfg, registry, clock, storage)
    }

    /// Opens an embedded `KallimaEngine` with custom `EngineRegistry`, `Clock`, and `StorageClient`
    /// (enables zero-friction custom backend drop-ins and deterministic clock/fault-injection testing).
    pub fn open_with(
        cfg: EngineConfig,
        registry: EngineRegistry,
        clock: Arc<dyn Clock>,
        storage: Arc<StorageClient>,
    ) -> Result<Self> {
        // Fail fast if configured default engine IDs are not registered.
        let _ = registry.get_fulltext(&cfg.default_fulltext_engine)?;
        let _ = registry.get_vector(&cfg.default_vector_engine)?;

        let registry = Arc::new(registry);
        let cache = Arc::new(NamespaceCacheManager::new(
            cfg.cache.clone(),
            storage.clone(),
            registry.clone(),
            clock.clone(),
        )?);
        let compactor = Arc::new(Compactor::new(
            cfg.compaction.clone(),
            cfg.default_fulltext_engine.clone(),
            cfg.default_vector_engine.clone(),
            storage.clone(),
            registry,
            cache.clone(),
            clock.clone(),
        ));

        let idle_unload_secs = cfg.cache.idle_unload_secs;
        let inner = Arc::new(EngineInner {
            cfg,
            storage,
            cache,
            compactor,
            clock,
            bg_compacting: Mutex::new(HashSet::new()),
        });

        // Spawn a Weak-backed background idle reaper when running inside a Tokio runtime so
        // Hot handles automatically demote to Warm after `idle_unload_secs` and exit cleanly on Drop.
        if idle_unload_secs > 0 && tokio::runtime::Handle::try_current().is_ok() {
            let weak = Arc::downgrade(&inner);
            let tick_secs = (idle_unload_secs / 2).clamp(1, 15);
            tokio::spawn(async move {
                let interval = std::time::Duration::from_secs(tick_secs);
                loop {
                    tokio::time::sleep(interval).await;
                    let Some(strong) = weak.upgrade() else {
                        break;
                    };
                    let _ = strong.cache.evict_idle_hot();
                }
            });
        }

        Ok(Self { inner })
    }

    pub fn metrics(&self) -> EngineMetrics {
        let (compactions_completed, compaction_conflicts, ttl_purged_docs) =
            self.inner.compactor.stats();
        EngineMetrics {
            cache: self.inner.cache.metrics(),
            storage: self.inner.storage.metrics(),
            compactions_completed,
            compaction_conflicts,
            ttl_purged_docs,
        }
    }

    /// Lists active namespaces (optionally filtered by prefix).
    pub async fn list_namespaces(&self, prefix: Option<&str>) -> Result<Vec<String>> {
        self.inner.storage.list_namespaces(prefix).await
    }

    /// Upserts a batch of documents into `ns` via lock-free Conditional Put WAL (`If-None-Match: *`).
    /// Implicitly creates the namespace on first write.
    pub async fn upsert(&self, ns: &str, docs: Vec<UpsertDoc>) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        if docs.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "upsert documents batch cannot be empty".into(),
            ));
        }
        for d in &docs {
            if d.id.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "document id cannot be empty".into(),
                ));
            }
            if let Some(ref v) = d.vector {
                if v.is_empty() {
                    return Err(KallimaError::InvalidArgument(
                        "document vector cannot be empty".into(),
                    ));
                }
            }
        }

        let (handle, _) = self
            .inner
            .cache
            .get_or_hydrate(ns, true)
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(ns.to_string()))?;

        let _wguard = handle.write_lock.lock().await;
        if handle.deleted.load(std::sync::atomic::Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let affected_count = docs.len();

        for _attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let (next_seq, expected_dim, material_docs) = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                let mut dim = st.manifest.vector_dim;
                let mut out_docs = Vec::with_capacity(docs.len());

                for ud in &docs {
                    if let Some(ref v) = ud.vector {
                        match dim {
                            Some(exp) if exp != v.len() => {
                                return Err(KallimaError::DimensionMismatch {
                                    expected: exp,
                                    actual: v.len(),
                                });
                            }
                            None => dim = Some(v.len()),
                            _ => {}
                        }
                    }

                    // Preserve original created_at_ms ONLY when updating a currently alive document
                    // (never resurrect created_at_ms across a delta Delete tombstone, segment `.del` mask, or expired TTL!).
                    let prev_created = if let Some(explicit) = ud.created_at_ms {
                        explicit
                    } else if st.delta.deleted_ids.contains(&ud.id) {
                        now_ms
                    } else if let Some(d) = st.delta.upserts.get(&ud.id) {
                        if d.is_alive(now_ms) {
                            d.created_at_ms
                        } else {
                            now_ms
                        }
                    } else {
                        let mut found = None;
                        for seg in st.segments.iter().rev() {
                            if let Some(m) = seg.reader.docs.get_meta(&ud.id) {
                                if seg.is_idx_deleted(m.doc_idx) {
                                    continue;
                                }
                                if m.expires_at_ms.is_none_or(|exp| exp > now_ms) {
                                    found = Some(m.created_at_ms);
                                } else {
                                    found = Some(now_ms);
                                }
                                break;
                            }
                        }
                        found.unwrap_or(now_ms)
                    };

                    let expires_at_ms = ud
                        .ttl_secs
                        .map(|secs| now_ms.saturating_add((secs as i64).saturating_mul(1000)));

                    out_docs.push(Document {
                        id: ud.id.clone(),
                        text: ud.text.clone(),
                        vector: ud.vector.clone(),
                        attributes: ud.attributes.clone(),
                        created_at_ms: prev_created,
                        updated_at_ms: now_ms,
                        expires_at_ms,
                    });
                }

                (st.delta.latest_wal_seq + 1, dim, out_docs)
            };

            let batch = WalBatch {
                seq: next_seq,
                written_at_ms: now_ms,
                ops: material_docs
                    .into_iter()
                    .map(|document| WalOp::Upsert { document })
                    .collect(),
            };

            match append_wal_conditional(&self.inner.storage, ns, &batch).await {
                Ok((encoded_len, crc)) => {
                    let should_compact = {
                        let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                        if st.manifest.vector_dim.is_none() {
                            st.manifest.vector_dim = expected_dim;
                        }
                        let segs_clone = st.segments.clone();
                        st.delta
                            .apply_wal_batch(&batch, encoded_len, crc, &segs_clone);
                        st.last_sync_ms = now_ms;
                        self.should_auto_compact(&st.delta)
                    };
                    drop(_wguard);
                    if should_compact {
                        self.spawn_background_compaction(ns);
                    }
                    return Ok(WriteResult {
                        namespace: ns.to_string(),
                        wal_seq: next_seq,
                        affected_count,
                    });
                }
                Err(KallimaError::AlreadyExists(_)) => {
                    // Another writer committed `next_seq`; jitter briefly to break lockstep, sync, and retry!
                    occ_conflict_backoff(_attempt, Arc::as_ptr(&self.inner) as usize).await;
                    self.inner.cache.refresh_while_write_locked(&handle).await?;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "exceeded {MAX_OCC_RETRIES} conditional WAL retries for namespace '{ns}'"
        )))
    }

    /// Partially updates attributes, optional text, and optional TTL of existing live documents
    /// WITHOUT re-sending or overwriting their existing vectors!
    /// Non-existent, deleted, or already-expired document IDs are safely ignored.
    pub async fn patch(&self, ns: &str, patches: Vec<PatchDoc>) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        if patches.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "patch documents batch cannot be empty".into(),
            ));
        }
        for p in &patches {
            if p.id.is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "patch document id cannot be empty".into(),
                ));
            }
        }

        let Some((handle, _)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let _wguard = handle.write_lock.lock().await;
        if handle.deleted.load(std::sync::atomic::Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }

        for _attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let (next_seq, affected_count) = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                let mut alive_targets = HashSet::new();
                for p in &patches {
                    if is_candidate_alive(&p.id, &st.segments, &st.delta, now_ms) {
                        alive_targets.insert(p.id.as_str());
                    }
                }
                (st.delta.latest_wal_seq + 1, alive_targets.len())
            };

            let batch = WalBatch {
                seq: next_seq,
                written_at_ms: now_ms,
                ops: patches
                    .iter()
                    .cloned()
                    .map(|patch| WalOp::Patch { patch })
                    .collect(),
            };

            match append_wal_conditional(&self.inner.storage, ns, &batch).await {
                Ok((encoded_len, crc)) => {
                    let should_compact = {
                        let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                        let segs_clone = st.segments.clone();
                        st.delta
                            .apply_wal_batch(&batch, encoded_len, crc, &segs_clone);
                        st.last_sync_ms = now_ms;
                        self.should_auto_compact(&st.delta)
                    };
                    drop(_wguard);
                    if should_compact {
                        self.spawn_background_compaction(ns);
                    }
                    return Ok(WriteResult {
                        namespace: ns.to_string(),
                        wal_seq: next_seq,
                        affected_count,
                    });
                }
                Err(KallimaError::AlreadyExists(_)) => {
                    occ_conflict_backoff(_attempt, Arc::as_ptr(&self.inner) as usize).await;
                    self.inner.cache.refresh_while_write_locked(&handle).await?;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "exceeded {MAX_OCC_RETRIES} conditional WAL patch retries for namespace '{ns}'"
        )))
    }

    /// Deletes documents by ID via Conditional Put WAL tombstones.
    pub async fn delete(&self, ns: &str, ids: Vec<String>) -> Result<WriteResult> {
        validate_namespace_id(ns)?;
        if ids.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "delete ids batch cannot be empty".into(),
            ));
        }

        let Some((handle, _)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Err(KallimaError::NamespaceNotFound(ns.to_string()));
        };

        let _wguard = handle.write_lock.lock().await;
        if handle.deleted.load(std::sync::atomic::Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let affected_count = ids.len();

        for _attempt in 0..MAX_OCC_RETRIES {
            let now_ms = self.inner.clock.now_ms();
            let next_seq = handle
                .state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .delta
                .latest_wal_seq
                + 1;

            let batch = WalBatch {
                seq: next_seq,
                written_at_ms: now_ms,
                ops: ids.iter().cloned().map(|id| WalOp::Delete { id }).collect(),
            };

            match append_wal_conditional(&self.inner.storage, ns, &batch).await {
                Ok((encoded_len, crc)) => {
                    let should_compact = {
                        let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                        let segs_clone = st.segments.clone();
                        st.delta
                            .apply_wal_batch(&batch, encoded_len, crc, &segs_clone);
                        st.last_sync_ms = now_ms;
                        self.should_auto_compact(&st.delta)
                    };
                    drop(_wguard);
                    if should_compact {
                        self.spawn_background_compaction(ns);
                    }
                    return Ok(WriteResult {
                        namespace: ns.to_string(),
                        wal_seq: next_seq,
                        affected_count,
                    });
                }
                Err(KallimaError::AlreadyExists(_)) => {
                    occ_conflict_backoff(_attempt, Arc::as_ptr(&self.inner) as usize).await;
                    self.inner.cache.refresh_while_write_locked(&handle).await?;
                }
                Err(e) => return Err(e),
            }
        }

        Err(KallimaError::ConflictExhausted(format!(
            "exceeded {MAX_OCC_RETRIES} conditional WAL delete retries for namespace '{ns}'"
        )))
    }

    /// Executes Hybrid Search (BM25 + Vector + Scalar Filter + RRF + Time-Decay + mandatory TTL gate).
    pub async fn query(&self, ns: &str, req: QueryRequest) -> Result<QueryResponse> {
        validate_namespace_id(ns)?;
        let t0 = Instant::now();
        if req.top_k == 0 {
            return Ok(QueryResponse {
                namespace: ns.to_string(),
                took_ms: 0.0,
                cache_status: CacheStatus::Hot,
                results: Vec::new(),
            });
        }

        let Some((handle, cache_status)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Ok(QueryResponse {
                namespace: ns.to_string(),
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cache_status: CacheStatus::Cold,
                results: Vec::new(),
            });
        };

        // If already Hot in RAM, honor Strong vs Eventual consistency sync policy.
        if cache_status == CacheStatus::Hot {
            self.inner
                .cache
                .refresh_if_needed(&handle, req.consistency == ConsistencyLevel::Strong)
                .await?;
        }

        let now_ms = self.inner.clock.now_ms();
        let results = self.execute_query_on_handle(&handle, &req, now_ms)?;

        Ok(QueryResponse {
            namespace: ns.to_string(),
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cache_status,
            results,
        })
    }

    fn execute_query_on_handle(
        &self,
        handle: &HotNamespace,
        req: &QueryRequest,
        now_ms: i64,
    ) -> Result<Vec<ScoredDoc>> {
        let (manifest_dim, metric, segments, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest.vector_dim,
                st.manifest.distance_metric,
                st.segments.clone(),
                st.delta.clone(),
            )
        };

        if let (Some(q_vec), Some(exp_dim)) = (&req.vector, manifest_dim) {
            if q_vec.len() != exp_dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: exp_dim,
                    actual: q_vec.len(),
                });
            }
        }

        let candidate_k = (req.top_k.saturating_mul(4)).max(64);
        let delta_shadow_allowance = delta.deleted_ids.len() + delta.upserts.len();

        // 1. Optional BM25 branch across LSM segments (newest -> oldest) + DeltaOverlay
        let bm25_hits: Vec<TextHit> = if let Some(ref q_text) = req.text {
            let mut merged: HashMap<String, f32> = HashMap::new();
            for (idx, seg) in segments.iter().enumerate().rev() {
                if let Some(ref ft) = seg.reader.ft_reader {
                    let newer_segs = &segments[idx + 1..];
                    let seg_fetch_k =
                        candidate_k + delta_shadow_allowance + seg.del_bitmap.len();
                    for h in ft.search_bm25(q_text, req.filter.as_ref(), now_ms, seg_fetch_k)? {
                        if delta.is_shadowed(&h.doc_id)
                            || seg.is_doc_deleted(&h.doc_id)
                            || newer_segs
                                .iter()
                                .any(|ns| ns.has_live_id_unexpired_unchecked(&h.doc_id))
                        {
                            continue;
                        }
                        merged.entry(h.doc_id).or_insert(h.score);
                    }
                }
            }
            for h in delta.search_bm25(q_text, req.filter.as_ref(), now_ms, candidate_k) {
                merged.insert(h.doc_id, h.score);
            }
            let mut list: Vec<TextHit> = merged
                .into_iter()
                .map(|(doc_id, score)| TextHit { doc_id, score })
                .collect();
            list.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            list.truncate(candidate_k);
            list
        } else {
            Vec::new()
        };

        // 2. Optional Vector branch across LSM segments (newest -> oldest) + DeltaOverlay
        let vec_hits: Vec<VectorHit> = if let Some(ref q_vec) = req.vector {
            let mut merged: HashMap<String, f32> = HashMap::new();
            for (idx, seg) in segments.iter().enumerate().rev() {
                if let Some(ref vr) = seg.reader.vec_reader {
                    let newer_segs = &segments[idx + 1..];
                    let base_allow = match seg.reader.ft_reader.as_ref() {
                        Some(ft) => ft.evaluate_filter(req.filter.as_ref(), now_ms)?,
                        None => evaluate_filter_fallback(seg, req.filter.as_ref(), now_ms)?,
                    };
                    let pred =
                        SegmentPlusDeltaPredicate::new(&base_allow, seg, newer_segs, &delta);
                    for h in vr.search(q_vec, candidate_k, Some(&pred))? {
                        merged.entry(h.doc_id).or_insert(h.score);
                    }
                }
            }
            for h in delta.search_vector(q_vec, metric, req.filter.as_ref(), now_ms, candidate_k) {
                merged.insert(h.doc_id, h.score);
            }
            let mut list: Vec<VectorHit> = merged
                .into_iter()
                .map(|(doc_id, score)| VectorHit { doc_id, score })
                .collect();
            list.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            list.truncate(candidate_k);
            list
        } else {
            Vec::new()
        };

        // 3. Fuse or degrade cleanly across 4 modes
        let mut candidates: Vec<FusedHit> = match (&req.text, &req.vector) {
            (Some(_), Some(_)) => rrf_fuse(&bm25_hits, &vec_hits, req.rrf, candidate_k),
            (Some(_), None) => bm25_hits
                .into_iter()
                .map(|h| FusedHit {
                    doc_id: h.doc_id,
                    score: h.score,
                    bm25_score: Some(h.score),
                    vector_score: None,
                })
                .collect(),
            (None, Some(_)) => vec_hits
                .into_iter()
                .map(|h| FusedHit {
                    doc_id: h.doc_id,
                    score: h.score,
                    bm25_score: None,
                    vector_score: Some(h.score),
                })
                .collect(),
            (None, None) => {
                collect_pure_filter_candidates(&segments, &delta, req.filter.as_ref(), now_ms)?
            }
        };

        // 4. Mandatory TTL double-check + optional Time-Decay rescoring (using O(1) timestamp metadata)
        candidates.retain(|c| is_candidate_alive(&c.doc_id, &segments, &delta, now_ms));

        if let Some(td) = req.time_decay {
            for c in &mut candidates {
                if let Some(updated_ms) = lookup_updated_at(&c.doc_id, &segments, &delta) {
                    c.score = apply_time_decay(c.score, updated_ms, now_ms, td);
                }
            }
            candidates.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
        }

        candidates.truncate(req.top_k);

        // 5. Hydrate full Document ONLY for final Top-K winners!
        let mut out = Vec::with_capacity(candidates.len());
        for c in candidates {
            if let Some(doc) = load_effective_live_doc(
                &c.doc_id,
                &segments,
                &delta,
                req.include_vectors,
                now_ms,
            )? {
                out.push(ScoredDoc {
                    id: doc.id,
                    score: c.score,
                    bm25_score: c.bm25_score,
                    vector_score: c.vector_score,
                    text: doc.text,
                    vector: if req.include_vectors {
                        doc.vector
                    } else {
                        None
                    },
                    attributes: if req.include_attributes {
                        doc.attributes
                    } else {
                        BTreeMap::new()
                    },
                    created_at_ms: doc.created_at_ms,
                    updated_at_ms: doc.updated_at_ms,
                    expires_at_ms: doc.expires_at_ms,
                });
            }
        }

        Ok(out)
    }

    /// Direct $O(|ids|)$ document lookup by ID (merges `DeltaOverlay` + LSM `MmapDocStore` tiers + optional `docs_vec.bin`).
    /// Enforces mandatory TTL gate (`doc.is_alive(now_ms)`) and preserves requested ID order for found live docs.
    pub async fn get(
        &self,
        ns: &str,
        ids: &[String],
        include_vectors: bool,
        consistency: ConsistencyLevel,
    ) -> Result<Vec<Document>> {
        validate_namespace_id(ns)?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let Some((handle, cache_status)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Ok(Vec::new());
        };
        if cache_status == CacheStatus::Hot {
            self.inner
                .cache
                .refresh_if_needed(&handle, consistency == ConsistencyLevel::Strong)
                .await?;
        }

        let now_ms = self.inner.clock.now_ms();
        let (segments, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.segments.clone(), st.delta.clone())
        };

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(doc) =
                load_effective_live_doc(id, &segments, &delta, include_vectors, now_ms)?
            {
                out.push(doc);
            }
        }
        Ok(out)
    }

    /// Counts alive documents in `ns` matching optional `filter` (zero JSON parsing when `filter` is `None`).
    pub async fn count(
        &self,
        ns: &str,
        filter: Option<Filter>,
        consistency: ConsistencyLevel,
    ) -> Result<usize> {
        validate_namespace_id(ns)?;
        let Some((handle, cache_status)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Ok(0);
        };
        if cache_status == CacheStatus::Hot {
            self.inner
                .cache
                .refresh_if_needed(&handle, consistency == ConsistencyLevel::Strong)
                .await?;
        }

        let now_ms = self.inner.clock.now_ms();
        let (segments, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.segments.clone(), st.delta.clone())
        };

        count_matching_live_docs(&segments, &delta, filter.as_ref(), now_ms)
    }

    /// Turbopuffer-style grouped `Count` aggregation over live filtered documents.
    pub async fn aggregate(&self, ns: &str, req: AggregateRequest) -> Result<AggregateResponse> {
        validate_namespace_id(ns)?;
        let t0 = Instant::now();
        let Some((handle, cache_status)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Ok(AggregateResponse {
                namespace: ns.to_string(),
                total_matched: 0,
                groups: Vec::new(),
                cache_status: CacheStatus::Cold,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        };
        if cache_status == CacheStatus::Hot {
            self.inner
                .cache
                .refresh_if_needed(&handle, req.consistency == ConsistencyLevel::Strong)
                .await?;
        }

        let now_ms = self.inner.clock.now_ms();
        let (segments, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.segments.clone(), st.delta.clone())
        };

        if req.group_by.is_empty() {
            let total_matched =
                count_matching_live_docs(&segments, &delta, req.filter.as_ref(), now_ms)?;
            return Ok(AggregateResponse {
                namespace: ns.to_string(),
                total_matched,
                groups: Vec::new(),
                cache_status,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let matched_ids =
            collect_matching_live_ids(&segments, &delta, req.filter.as_ref(), None, now_ms)?;
        let total_matched = matched_ids.len();

        // Group deterministically using canonical JSON key serialization for map bucketing.
        let mut buckets: HashMap<String, (BTreeMap<String, Option<AttrValue>>, usize)> =
            HashMap::new();

        for id in &matched_ids {
            let Some(doc) = load_effective_live_doc(id, &segments, &delta, false, now_ms)? else {
                continue;
            };

            if req.unwind_list && req.group_by.len() == 1 {
                let g_field = &req.group_by[0];
                if let Some(AttrValue::StringList(items)) = doc.attributes.get(g_field) {
                    if items.is_empty() {
                        let mut kmap = BTreeMap::new();
                        kmap.insert(g_field.clone(), None);
                        let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                        buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
                    } else {
                        for item in items {
                            let mut kmap = BTreeMap::new();
                            kmap.insert(g_field.clone(), Some(AttrValue::String(item.clone())));
                            let kstr = serde_json::to_string(&kmap).unwrap_or_default();
                            buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
                        }
                    }
                    continue;
                }
            }

            let mut kmap = BTreeMap::new();
            for gf in &req.group_by {
                kmap.insert(gf.clone(), doc.attributes.get(gf).cloned());
            }
            let kstr = serde_json::to_string(&kmap).unwrap_or_default();
            buckets.entry(kstr).or_insert((kmap, 0)).1 += 1;
        }

        let mut ranked: Vec<(String, AggregateGroup)> = buckets
            .into_iter()
            .map(|(kstr, (key, count))| (kstr, AggregateGroup { key, count }))
            .collect();
        ranked.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
        if req.limit > 0 && ranked.len() > req.limit {
            ranked.truncate(req.limit);
        }
        let groups = ranked
            .into_iter()
            .take(if req.limit == 0 { 0 } else { usize::MAX })
            .map(|(_, g)| g)
            .collect();

        Ok(AggregateResponse {
            namespace: ns.to_string(),
            total_matched,
            groups,
            cache_status,
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Stateless keyset-paginated (`after_id`) & column-projected scan over live matching documents.
    /// Powers both cursor pagination and zero-copy Arrow / DuckDB / Polars streaming exports!
    pub async fn scan(&self, ns: &str, req: ScanRequest) -> Result<ScanResponse> {
        validate_namespace_id(ns)?;
        let t0 = Instant::now();
        if req.limit == 0 {
            return Ok(ScanResponse {
                namespace: ns.to_string(),
                documents: Vec::new(),
                next_cursor: None,
                cache_status: CacheStatus::Hot,
                took_ms: 0.0,
            });
        }

        let Some((handle, cache_status)) = self.inner.cache.get_or_hydrate(ns, false).await? else {
            return Ok(ScanResponse {
                namespace: ns.to_string(),
                documents: Vec::new(),
                next_cursor: None,
                cache_status: CacheStatus::Cold,
                took_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        };
        if cache_status == CacheStatus::Hot {
            self.inner
                .cache
                .refresh_if_needed(&handle, req.consistency == ConsistencyLevel::Strong)
                .await?;
        }

        let now_ms = self.inner.clock.now_ms();
        let (segments, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (st.segments.clone(), st.delta.clone())
        };

        let mut matched_ids = collect_matching_live_ids(
            &segments,
            &delta,
            req.filter.as_ref(),
            req.after_id.as_deref(),
            now_ms,
        )?;
        matched_ids.sort_unstable();

        let has_more = matched_ids.len() > req.limit;
        if has_more {
            matched_ids.truncate(req.limit);
        }

        let proj_set: Option<HashSet<&str>> = req
            .attribute_projection
            .as_ref()
            .map(|cols| cols.iter().map(String::as_str).collect());

        let mut documents = Vec::with_capacity(matched_ids.len());
        for id in matched_ids {
            if let Some(mut doc) =
                load_effective_live_doc(&id, &segments, &delta, req.include_vectors, now_ms)?
            {
                if !req.include_text {
                    doc.text = None;
                }
                if !req.include_vectors {
                    doc.vector = None;
                }
                if !req.include_attributes {
                    doc.attributes.clear();
                } else if let Some(ref allow_cols) = proj_set {
                    doc.attributes
                        .retain(|k, _| allow_cols.contains(k.as_str()));
                }
                documents.push(doc);
            }
        }

        let next_cursor = if has_more {
            documents.last().map(|d| d.id.clone())
        } else {
            None
        };

        Ok(ScanResponse {
            namespace: ns.to_string(),
            documents,
            next_cursor,
            cache_status,
            took_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Turbopuffer-style zero-rebuild Namespace Clone (`branch_namespace`):
    /// Clones `source_ns`'s immutable `.kseg` stack, active `.del` bitmaps, and uncompacted `.wal` objects
    /// into a brand-new isolated `target_ns` prefix with **0 index rebuild CPU** and **0 embedding API calls**.
    pub async fn branch_namespace(&self, source_ns: &str, target_ns: &str) -> Result<BranchReport> {
        validate_namespace_id(source_ns)?;
        validate_namespace_id(target_ns)?;
        if source_ns == target_ns {
            return Err(KallimaError::InvalidArgument(
                "source_ns and target_ns must be distinct".into(),
            ));
        }

        let target_listing = self.inner.storage.inspect_namespace(target_ns).await?;
        if target_listing.has_tombstone
            || target_listing.latest_manifest_epoch.is_some()
            || !target_listing.wal_seqs.is_empty()
        {
            return Err(KallimaError::AlreadyExists(format!(
                "target namespace '{target_ns}' already exists"
            )));
        }

        let src_listing = self.inner.storage.inspect_namespace(source_ns).await?;
        if src_listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(source_ns.to_string()));
        }
        if src_listing.latest_manifest_epoch.is_none() && src_listing.wal_seqs.is_empty() {
            return Err(KallimaError::NamespaceNotFound(source_ns.to_string()));
        }

        let now_ms = self.inner.clock.now_ms();
        let src_manifest = match src_listing.latest_manifest_epoch {
            Some(ep) => load_manifest_epoch(&self.inner.storage, source_ns, ep)
                .await?
                .unwrap_or_else(|| Manifest::new_empty(source_ns, now_ms)),
            None => Manifest::new_empty(source_ns, now_ms),
        };

        let mut copied_bytes = 0u64;
        let mut copied_segment_id = None;
        let mut copied_segment_count = 0usize;

        for seg_ref in &src_manifest.segments {
            let src_seg_key = self.inner.storage.segment_key(source_ns, &seg_ref.seg_id);
            let seg_bytes = self
                .inner
                .storage
                .get_bytes(&src_seg_key)
                .await?
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing source segment '{}' while branching '{source_ns}'",
                        seg_ref.seg_id
                    ))
                })?;
            copied_bytes += seg_bytes.len() as u64;
            let dst_seg_key = self.inner.storage.segment_key(target_ns, &seg_ref.seg_id);
            let _ = self.inner.storage.put_create(&dst_seg_key, seg_bytes).await?;

            if seg_ref.del_gen > 0 {
                let src_del_key =
                    self.inner
                        .storage
                        .del_bitmap_key(source_ns, &seg_ref.seg_id, seg_ref.del_gen);
                let del_bytes = self
                    .inner
                    .storage
                    .get_bytes(&src_del_key)
                    .await?
                    .ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing source deletion bitmap '{}.{:06}.del' while branching '{source_ns}'",
                            seg_ref.seg_id, seg_ref.del_gen
                        ))
                    })?;
                copied_bytes += del_bytes.len() as u64;
                let dst_del_key =
                    self.inner
                        .storage
                        .del_bitmap_key(target_ns, &seg_ref.seg_id, seg_ref.del_gen);
                let _ = self.inner.storage.put_create(&dst_del_key, del_bytes).await?;
            }

            copied_segment_id = Some(seg_ref.seg_id.clone());
            copied_segment_count += 1;
        }

        let mut copied_wal_count = 0usize;
        for &seq in &src_listing.wal_seqs {
            if seq > src_manifest.compacted_wal_seq {
                let src_wal_key = self.inner.storage.wal_key(source_ns, seq);
                if let Some(wal_bytes) = self.inner.storage.get_bytes(&src_wal_key).await? {
                    copied_bytes += wal_bytes.len() as u64;
                    let dst_wal_key = self.inner.storage.wal_key(target_ns, seq);
                    let _ = self.inner.storage.put_create(&dst_wal_key, wal_bytes).await?;
                    copied_wal_count += 1;
                }
            }
        }

        let target_manifest = Manifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            namespace_id: target_ns.to_string(),
            epoch: 1,
            compacted_wal_seq: src_manifest.compacted_wal_seq,
            segments: src_manifest.segments.clone(),
            active_segment: None,
            vector_dim: src_manifest.vector_dim,
            distance_metric: src_manifest.distance_metric,
            compacted_setsum: src_manifest.compacted_setsum,
            pending_gc: Vec::new(),
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        };
        let _ = commit_next_manifest(&self.inner.storage, target_ns, &target_manifest, 0).await?;

        Ok(BranchReport {
            source_namespace: source_ns.to_string(),
            target_namespace: target_ns.to_string(),
            copied_segment_id,
            copied_segment_count,
            copied_wal_count,
            copied_bytes,
        })
    }

    /// Manually triggers a bounded tiered LSM compaction for `ns`.
    pub async fn compact(&self, ns: &str) -> Result<CompactionReport> {
        validate_namespace_id(ns)?;
        self.inner.compactor.compact_namespace(ns).await
    }

    /// Forces a full major compaction for `ns`, collapsing all LSM tiers and deletion bitmaps
    /// into a single clean base `.kseg` (`del_gen == 0`).
    pub async fn compact_full(&self, ns: &str) -> Result<CompactionReport> {
        validate_namespace_id(ns)?;
        self.inner.compactor.compact_namespace_full(ns).await
    }

    /// Sweeps unreachable crash-orphaned `.kseg` / `.del` / `.wal` objects in `ns` older than `min_age_secs`.
    pub async fn sweep_orphans(&self, ns: &str, min_age_secs: u64) -> Result<OrphanSweepReport> {
        validate_namespace_id(ns)?;
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        self.inner
            .compactor
            .sweep_namespace_orphans(ns, min_age_ms)
            .await
    }

    /// Sweeps unreachable crash-orphaned objects across all active namespaces older than `min_age_secs`.
    pub async fn sweep_all_orphans(&self, min_age_secs: u64) -> Result<OrphanSweepReport> {
        let min_age_ms = (min_age_secs as i64).saturating_mul(1000);
        let namespaces = self.list_namespaces(None).await?;
        let mut total = OrphanSweepReport::default();
        for ns in namespaces {
            let rep = self
                .inner
                .compactor
                .sweep_namespace_orphans(&ns, min_age_ms)
                .await?;
            total.namespaces_scanned += rep.namespaces_scanned;
            total.orphan_objects_deleted += rep.orphan_objects_deleted;
            total.orphan_bytes_reclaimed += rep.orphan_bytes_reclaimed;
        }
        Ok(total)
    }

    /// Unloads idle Hot namespaces back to Warm state based on `cache.idle_unload_secs`.
    pub fn evict_idle_hot_namespaces(&self) -> usize {
        self.inner.cache.evict_idle_hot()
    }

    /// Unloads all Hot namespaces back to Warm state immediately (Scale-to-Zero RAM release).
    pub fn unload_all_hot_namespaces(&self) -> usize {
        self.inner.cache.unload_all_hot()
    }

    /// Permanently deletes an entire namespace:
    /// 1. Locks any active local HotNamespace `write_lock` & marks `deleted = true` to block in-flight local writers;
    /// 2. Writes `tombstone.json` to block concurrent access immediately;
    /// 3. Evicts local Hot handle & Warm disk cache directory;
    /// 4. Purges all objects under `ns/{ns}/` (including tombstone) leaving 0 leaked objects.
    pub async fn delete_namespace(&self, ns: &str) -> Result<usize> {
        validate_namespace_id(ns)?;
        let hot_handle = self.inner.cache.peek_hot(ns);
        let _wguard = match hot_handle.as_ref() {
            Some(h) => {
                let g = h.write_lock.lock().await;
                h.deleted.store(true, std::sync::atomic::Ordering::Release);
                Some(g)
            }
            None => None,
        };
        let now_ms = self.inner.clock.now_ms();
        write_tombstone(&self.inner.storage, ns, now_ms).await?;
        self.inner.cache.purge_local(ns);
        let purged = self.inner.storage.purge_namespace_objects(ns).await?;
        Ok(purged)
    }

    fn should_auto_compact(&self, delta: &DeltaOverlay) -> bool {
        let c = &self.inner.cfg.compaction;
        (c.wal_count_threshold > 0 && delta.uncompacted_wal_count >= c.wal_count_threshold)
            || (c.wal_bytes_threshold > 0 && delta.uncompacted_wal_bytes >= c.wal_bytes_threshold)
    }

    fn spawn_background_compaction(&self, ns: &str) {
        {
            let mut active = self
                .inner
                .bg_compacting
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !active.insert(ns.to_string()) {
                return;
            }
        }
        let inner = self.inner.clone();
        let ns_owned = ns.to_string();
        tokio::spawn(async move {
            let _ = inner.compactor.compact_namespace(&ns_owned).await;
            inner
                .bg_compacting
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&ns_owned);
        });
    }
}

fn load_effective_live_doc(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    include_vectors: bool,
    now_ms: i64,
) -> Result<Option<Document>> {
    if delta.deleted_ids.contains(doc_id) {
        return Ok(None);
    }
    if let Some(d) = delta.upserts.get(doc_id) {
        if !d.is_alive(now_ms) {
            return Ok(None);
        }
        let mut cloned = d.clone();
        if !include_vectors {
            cloned.vector = None;
        }
        return Ok(Some(cloned));
    }
    for seg in segments.iter().rev() {
        if let Some(meta) = seg.reader.docs.get_meta(doc_id) {
            if seg.is_idx_deleted(meta.doc_idx) {
                continue;
            }
            if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
                return Ok(None);
            }
            if let Some(doc) = seg.reader.docs.load_doc_with_vector(doc_id, include_vectors)? {
                if doc.is_alive(now_ms) {
                    return Ok(Some(doc));
                }
            }
            return Ok(None);
        }
    }
    Ok(None)
}

fn count_matching_live_docs(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
) -> Result<usize> {
    let mut count = 0usize;

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];
        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
        };

        match filter {
            None => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        count += 1;
                    }
                }
            }
            Some(_) => {
                let seg_set = match seg.reader.ft_reader.as_ref() {
                    Some(ft) => ft.evaluate_filter(filter, now_ms)?,
                    None => evaluate_filter_fallback(seg, filter, now_ms)?,
                };
                match seg_set {
                    DocFilterSet::All => {
                        for (id, meta) in seg.reader.docs.iter_meta() {
                            if is_visible(id, meta) {
                                count += 1;
                            }
                        }
                    }
                    DocFilterSet::Allow(ids) => {
                        for id in ids {
                            if let Some(meta) = seg.reader.docs.get_meta(&id) {
                                if is_visible(&id, meta) {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if doc.is_alive(now_ms) && filter.is_none_or(|f| f.matches_attrs(&doc.attributes)) {
            count += 1;
        }
    }
    Ok(count)
}

fn collect_matching_live_ids(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    after_id: Option<&str>,
    now_ms: i64,
) -> Result<Vec<String>> {
    let mut ids_out = Vec::new();
    let pass_cursor = |id: &str| after_id.is_none_or(|cur| id > cur);

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];
        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            pass_cursor(id)
                && !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
        };

        match filter {
            None => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        ids_out.push(id.to_string());
                    }
                }
            }
            Some(_) => {
                let seg_set = match seg.reader.ft_reader.as_ref() {
                    Some(ft) => ft.evaluate_filter(filter, now_ms)?,
                    None => evaluate_filter_fallback(seg, filter, now_ms)?,
                };
                match seg_set {
                    DocFilterSet::All => {
                        for (id, meta) in seg.reader.docs.iter_meta() {
                            if is_visible(id, meta) {
                                ids_out.push(id.to_string());
                            }
                        }
                    }
                    DocFilterSet::Allow(ids) => {
                        for id in ids {
                            if let Some(meta) = seg.reader.docs.get_meta(&id) {
                                if is_visible(&id, meta) {
                                    ids_out.push(id);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if pass_cursor(&doc.id)
            && doc.is_alive(now_ms)
            && filter.is_none_or(|f| f.matches_attrs(&doc.attributes))
        {
            ids_out.push(doc.id.clone());
        }
    }
    Ok(ids_out)
}

fn evaluate_filter_fallback(
    seg: &ActiveSegment,
    filter: Option<&Filter>,
    now_ms: i64,
) -> Result<DocFilterSet> {
    let mut allow = HashSet::new();
    for (id, meta) in seg.reader.docs.iter_meta() {
        if seg.is_idx_deleted(meta.doc_idx) {
            continue;
        }
        if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
            continue;
        }
        match filter {
            None => {
                allow.insert(id.to_string());
            }
            Some(f) => {
                if let Some(doc) = seg.reader.docs.load_doc(id)? {
                    if f.matches_doc(&doc, now_ms) {
                        allow.insert(doc.id);
                    }
                }
            }
        }
    }
    Ok(DocFilterSet::Allow(allow))
}

fn collect_pure_filter_candidates(
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
) -> Result<Vec<FusedHit>> {
    let mut rows: Vec<(i64, String)> = Vec::new();

    for (idx, seg) in segments.iter().enumerate().rev() {
        let newer_segs = &segments[idx + 1..];
        let is_visible = |id: &str, meta: crate::cache::doc_store::DocMetaSlot| -> bool {
            !delta.is_shadowed(id)
                && !seg.is_idx_deleted(meta.doc_idx)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
                && meta.expires_at_ms.is_none_or(|exp| exp > now_ms)
        };

        let seg_set = match seg.reader.ft_reader.as_ref() {
            Some(ft) => ft.evaluate_filter(filter, now_ms)?,
            None => evaluate_filter_fallback(seg, filter, now_ms)?,
        };
        match seg_set {
            DocFilterSet::All => {
                for (id, meta) in seg.reader.docs.iter_meta() {
                    if is_visible(id, meta) {
                        rows.push((meta.updated_at_ms, id.to_string()));
                    }
                }
            }
            DocFilterSet::Allow(ids) => {
                for id in ids {
                    if let Some(meta) = seg.reader.docs.get_meta(&id) {
                        if is_visible(&id, meta) {
                            rows.push((meta.updated_at_ms, id));
                        }
                    }
                }
            }
        }
    }

    for doc in delta.upserts.values() {
        if !doc.is_alive(now_ms) {
            continue;
        }
        if filter.is_none_or(|f| f.matches_attrs(&doc.attributes)) {
            rows.push((doc.updated_at_ms, doc.id.clone()));
        }
    }

    // Pure filter mode returns most recently updated memories first.
    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(rows
        .into_iter()
        .map(|(_, doc_id)| FusedHit {
            doc_id,
            score: 1.0,
            bm25_score: None,
            vector_score: None,
        })
        .collect())
}

#[inline]
fn is_candidate_alive(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
    now_ms: i64,
) -> bool {
    if delta.deleted_ids.contains(doc_id) {
        return false;
    }
    if let Some(d) = delta.upserts.get(doc_id) {
        return d.is_alive(now_ms);
    }
    for seg in segments.iter().rev() {
        if let Some(meta) = seg.reader.docs.get_meta(doc_id) {
            if seg.is_idx_deleted(meta.doc_idx) {
                continue;
            }
            return meta.expires_at_ms.is_none_or(|exp| exp > now_ms);
        }
    }
    false
}

#[inline]
fn lookup_updated_at(
    doc_id: &str,
    segments: &[ActiveSegment],
    delta: &DeltaOverlay,
) -> Option<i64> {
    if delta.deleted_ids.contains(doc_id) {
        return None;
    }
    if let Some(d) = delta.upserts.get(doc_id) {
        return Some(d.updated_at_ms);
    }
    for seg in segments.iter().rev() {
        if let Some(meta) = seg.reader.docs.get_meta(doc_id) {
            if seg.is_idx_deleted(meta.doc_idx) {
                continue;
            }
            return Some(meta.updated_at_ms);
        }
    }
    None
}
