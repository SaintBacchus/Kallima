use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::cache::delta::{BasePlusDeltaPredicate, DeltaOverlay};
use crate::cache::{CacheMetrics, CacheStatus, HotNamespace, NamespaceCacheManager, OpenedSegment};
use crate::clock::{Clock, SystemClock};
use crate::compact::{CompactionReport, Compactor};
use crate::config::EngineConfig;
use crate::error::{KallimaError, Result};
use crate::index::default_registry;
use crate::index::spi::{DocFilterSet, EngineRegistry};
use crate::query::{apply_time_decay, rrf_fuse, FusedHit, RrfConfig, TimeDecayConfig};
use crate::storage::manifest::write_tombstone;
use crate::storage::wal::{append_wal_conditional, WalBatch, WalOp};
use crate::storage::{validate_namespace_id, StorageClient, StorageMetrics};
use crate::types::{AttrValue, Document, Filter, TextHit, VectorHit};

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

/// Read consistency mode for `KallimaEngine::query`.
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

                    // Preserve original created_at_ms on updates unless caller specified one.
                    let prev_created = ud
                        .created_at_ms
                        .or_else(|| st.delta.upserts.get(&ud.id).map(|d| d.created_at_ms))
                        .or_else(|| {
                            st.base
                                .as_ref()
                                .and_then(|b| b.docs.get_meta(&ud.id).map(|m| m.created_at_ms))
                        })
                        .unwrap_or(now_ms);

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
                        st.delta.apply_wal_batch(&batch, encoded_len, crc);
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
                        st.delta.apply_wal_batch(&batch, encoded_len, crc);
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
        let (manifest_dim, metric, base, delta) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest.vector_dim,
                st.manifest.distance_metric,
                st.base.clone(),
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
        // Oversample base segment slightly by shadowed count so deletions don't starve Top-K.
        let base_fetch_k = candidate_k + delta.deleted_ids.len() + delta.upserts.len();

        // 1. Optional BM25 branch
        let bm25_hits: Vec<TextHit> = if let Some(ref q_text) = req.text {
            let mut merged: HashMap<String, f32> = HashMap::new();
            if let Some(ref b) = base {
                if let Some(ref ft) = b.ft_reader {
                    for h in ft.search_bm25(q_text, req.filter.as_ref(), now_ms, base_fetch_k)? {
                        if !delta.is_shadowed(&h.doc_id) {
                            merged.insert(h.doc_id, h.score);
                        }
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

        // 2. Optional Vector branch
        let vec_hits: Vec<VectorHit> = if let Some(ref q_vec) = req.vector {
            let mut merged: HashMap<String, f32> = HashMap::new();
            if let Some(ref b) = base {
                if let Some(ref vr) = b.vec_reader {
                    let base_allow = match b.ft_reader.as_ref() {
                        Some(ft) => ft.evaluate_filter(req.filter.as_ref(), now_ms)?,
                        None => evaluate_filter_fallback(b, req.filter.as_ref(), now_ms)?,
                    };
                    let pred = BasePlusDeltaPredicate::new(&base_allow, &delta);
                    for h in vr.search(q_vec, candidate_k, Some(&pred))? {
                        merged.insert(h.doc_id, h.score);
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
                collect_pure_filter_candidates(base.as_deref(), &delta, req.filter.as_ref(), now_ms)?
            }
        };

        // 4. Mandatory TTL double-check + optional Time-Decay rescoring (using O(1) timestamp metadata)
        candidates.retain(|c| is_candidate_alive(&c.doc_id, base.as_deref(), &delta, now_ms));

        if let Some(td) = req.time_decay {
            for c in &mut candidates {
                if let Some(updated_ms) =
                    lookup_updated_at(&c.doc_id, base.as_deref(), &delta)
                {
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
            let doc_opt = if let Some(d) = delta.upserts.get(&c.doc_id) {
                Some(d.clone())
            } else if let Some(ref b) = base {
                b.docs.load_doc_with_vector(&c.doc_id, req.include_vectors)?
            } else {
                None
            };

            if let Some(doc) = doc_opt {
                if !doc.is_alive(now_ms) {
                    continue;
                }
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

    /// Manually triggers a bounded compaction for `ns`.
    pub async fn compact(&self, ns: &str) -> Result<CompactionReport> {
        validate_namespace_id(ns)?;
        self.inner.compactor.compact_namespace(ns).await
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

fn evaluate_filter_fallback(
    base: &OpenedSegment,
    filter: Option<&Filter>,
    now_ms: i64,
) -> Result<DocFilterSet> {
    let mut allow = HashSet::new();
    for (id, meta) in base.docs.iter_meta() {
        if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
            continue;
        }
        match filter {
            None => {
                allow.insert(id.to_string());
            }
            Some(f) => {
                if let Some(doc) = base.docs.load_doc(id)? {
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
    base: Option<&OpenedSegment>,
    delta: &DeltaOverlay,
    filter: Option<&Filter>,
    now_ms: i64,
) -> Result<Vec<FusedHit>> {
    let mut rows: Vec<(i64, String)> = Vec::new();

    if let Some(b) = base {
        let base_set = match b.ft_reader.as_ref() {
            Some(ft) => ft.evaluate_filter(filter, now_ms)?,
            None => evaluate_filter_fallback(b, filter, now_ms)?,
        };
        match base_set {
            DocFilterSet::All => {
                for (id, meta) in b.docs.iter_meta() {
                    if !delta.is_shadowed(id)
                        && meta.expires_at_ms.map_or(true, |exp| exp > now_ms)
                    {
                        rows.push((meta.updated_at_ms, id.to_string()));
                    }
                }
            }
            DocFilterSet::Allow(ids) => {
                for id in ids {
                    if !delta.is_shadowed(&id) {
                        let ts = b.docs.get_meta(&id).map_or(0, |m| m.updated_at_ms);
                        rows.push((ts, id));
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
    base: Option<&OpenedSegment>,
    delta: &DeltaOverlay,
    now_ms: i64,
) -> bool {
    if delta.deleted_ids.contains(doc_id) {
        return false;
    }
    if let Some(d) = delta.upserts.get(doc_id) {
        return d.is_alive(now_ms);
    }
    if let Some(b) = base {
        if let Some(meta) = b.docs.get_meta(doc_id) {
            return meta.expires_at_ms.map_or(true, |exp| exp > now_ms);
        }
    }
    false
}

#[inline]
fn lookup_updated_at(
    doc_id: &str,
    base: Option<&OpenedSegment>,
    delta: &DeltaOverlay,
) -> Option<i64> {
    if let Some(d) = delta.upserts.get(doc_id) {
        return Some(d.updated_at_ms);
    }
    base.and_then(|b| b.docs.get_meta(doc_id).map(|m| m.updated_at_ms))
}
