//! High-semantics AI Agent long-term memory service shared by `kallima mcp` and `kallima hook`.
//!
//! Translates LLM-friendly memory operations (`remember`, `recall`, `supersede`, `lineage`,
//! `relate`, `graph`, `forget`, `namespaces`, `snapshot`, `stats`) onto `KallimaEngine`'s
//! bi-temporal, ACT-R, CSR graph (`edges.kcol`), and hybrid BM25+Vector primitives.
//!
//! Design invariants:
//! - Embedding requests live strictly outside `kallima-core` and are 100% **fail-open**:
//!   if no embedding URL is configured or the endpoint times out / errors, operations
//!   transparently degrade to `BM25 + Graph + Bi-Temporal + ACT-R` without failing the caller.
//! - Missing namespaces on read paths return empty results instead of hard errors so
//!   coding agents never break on fresh workspaces.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use kallima_core::query::TimeDecayConfig;
use kallima_core::{
    AttrValue, ConsistencyLevel, DeleteWhereRequest, ErrorCode, Expr, Filter, FullTextOptions,
    GraphDirection, GraphExpandRequest, GraphQueryOptions, KallimaEngine, KallimaError,
    QueryRequest, ScanRequest, SnapshotRef, SupersedeRequest, UpsertDoc, UpsertEdge, ValidityScope,
    VerifyOptions,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Validated memory document kinds optimized for Coding & Personal AI Agents.
pub const DEFAULT_MEMORY_KIND: &str = "fact";
pub const GLOBAL_MEMORY_NAMESPACE: &str = "global";

/// Configuration for the optional, fail-open OpenAI/Ollama/DashScope embedding bridge.
#[derive(Debug, Clone, Default)]
pub struct EmbeddingConfig {
    pub url: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
}

impl EmbeddingConfig {
    pub fn from_flags_and_env(
        url: Option<String>,
        model: Option<String>,
        api_key_env: Option<String>,
        timeout_ms: u64,
    ) -> Self {
        let url = url.or_else(|| env_non_empty("KALLIMA_EMBED_URL"));
        let model = model.or_else(|| env_non_empty("KALLIMA_EMBED_MODEL"));
        let api_key = api_key_env
            .as_deref()
            .and_then(env_non_empty)
            .or_else(|| env_non_empty("KALLIMA_EMBED_API_KEY"));
        Self {
            url,
            model,
            api_key,
            timeout_ms: timeout_ms.clamp(100, 15_000),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.url.as_deref().is_some_and(|u| !u.trim().is_empty())
    }
}

/// Fail-open HTTP client for OpenAI-compatible (`/v1/embeddings`) and Ollama (`/api/embeddings`) APIs.
#[derive(Clone)]
pub struct EmbeddingClient {
    cfg: EmbeddingConfig,
    http: Option<reqwest::Client>,
}

impl EmbeddingClient {
    pub fn new(cfg: EmbeddingConfig) -> Self {
        let http = if cfg.is_enabled() {
            reqwest::Client::builder()
                .timeout(Duration::from_millis(cfg.timeout_ms.max(100)))
                .connect_timeout(Duration::from_millis(cfg.timeout_ms.clamp(100, 1500)))
                .build()
                .ok()
        } else {
            None
        };
        Self { cfg, http }
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.is_enabled() && self.http.is_some()
    }

    /// Best-effort text embedding.
    ///
    /// Returns `(Some(vec), None)` on success, `(None, None)` when unconfigured, or
    /// `(None, Some(reason))` on any network/timeout/protocol failure — NEVER returns `Err`.
    pub async fn embed_best_effort(&self, text: &str) -> (Option<Vec<f32>>, Option<String>) {
        let (Some(url), Some(http)) = (self.cfg.url.as_deref(), self.http.as_ref()) else {
            return (None, None);
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return (None, None);
        }
        let model = self
            .cfg
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("text-embedding-3-small");

        // Ollama `/api/embeddings` accepts `prompt`, while OpenAI-compatible `/v1/embeddings` accepts `input`.
        let is_ollama_legacy = url.trim_end_matches('/').ends_with("/api/embeddings");
        let payload = if is_ollama_legacy {
            json!({ "model": model, "prompt": trimmed })
        } else {
            json!({ "model": model, "input": trimmed })
        };

        let mut req = http.post(url).json(&payload);
        if let Some(ref key) = self.cfg.api_key {
            req = req.bearer_auth(key);
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                return (
                    None,
                    Some(format!("embedding request failed (degraded to BM25): {e}")),
                );
            }
        };

        if !resp.status().is_success() {
            return (
                None,
                Some(format!(
                    "embedding HTTP {} (degraded to BM25)",
                    resp.status()
                )),
            );
        }

        let body: Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                return (
                    None,
                    Some(format!(
                        "embedding JSON parse failed (degraded to BM25): {e}"
                    )),
                );
            }
        };

        // OpenAI format: { "data": [ { "embedding": [...] } ] }
        let arr_opt = body
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .and_then(|item| item.get("embedding"))
            .and_then(|e| e.as_array())
            // Ollama legacy format: { "embedding": [...] }
            .or_else(|| body.get("embedding").and_then(|e| e.as_array()));

        let Some(arr) = arr_opt else {
            return (
                None,
                Some("embedding response missing vector payload (degraded to BM25)".into()),
            );
        };

        let mut vec = Vec::with_capacity(arr.len());
        for v in arr {
            if let Some(f) = v.as_f64() {
                if f.is_finite() {
                    vec.push(f as f32);
                    continue;
                }
            }
            return (
                None,
                Some(
                    "embedding response contained non-finite coordinate (degraded to BM25)".into(),
                ),
            );
        }
        if vec.is_empty() {
            return (
                None,
                Some("embedding response was empty (degraded to BM25)".into()),
            );
        }
        (Some(vec), None)
    }
}

pub fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Expands leading `~/` inside `local://~/...` or `~/...` paths into `$HOME`.
pub fn expand_tilde_uri(raw: &str) -> String {
    let home = std::env::var("HOME").ok().filter(|s| !s.is_empty());
    let Some(home) = home else {
        return raw.to_string();
    };
    let home = home.trim_end_matches('/');
    if let Some(rest) = raw.strip_prefix("local://~/") {
        return format!("local://{home}/{rest}");
    }
    if raw == "local://~" {
        return format!("local://{home}");
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return format!("{home}/{rest}");
    }
    if raw == "~" {
        return home.to_string();
    }
    raw.to_string()
}

/// Default zero-config local memory store URI (`local://<HOME>/.kallima/memory`).
pub fn default_memory_uri() -> String {
    let base = std::env::var("HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".kallima")
        .join("memory");
    format!("local://{}", base.display())
}

/// Deterministically maps a workspace directory path into a valid Kallima namespace slug.
///
/// Example: `/home/antigravity/SaintBacchus/Kallima` -> `proj_kallima`.
pub fn workspace_to_namespace(workspace_path: &str) -> String {
    let trimmed = workspace_path.trim().trim_end_matches(['/', '\\']);
    let leaf = std::path::Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    let mut slug = String::with_capacity(leaf.len() + 5);
    slug.push_str("proj_");
    let mut last_sep = true;
    for ch in leaf.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            slug.push(lower);
            last_sep = false;
        } else if (ch == '-' || ch == '_' || ch == '.' || ch == ' ') && !last_sep {
            slug.push('_');
            last_sep = true;
        }
        if slug.len() >= 60 {
            break;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug == "proj" || slug.is_empty() {
        "default".to_string()
    } else {
        slug
    }
}

/// Sanitizes an arbitrary caller-provided namespace string into a valid Kallima namespace ID.
pub fn normalize_namespace(ns: Option<&str>, fallback: &str) -> String {
    let raw = ns
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback);
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            out.push(ch);
        } else if ch == '/' || ch == ' ' || ch == ':' {
            out.push('_');
        }
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches(['_', '.', '-']).to_string();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RelationInput {
    pub src: String,
    pub relation: String,
    pub dst: String,
    #[serde(default)]
    pub weight: Option<f32>,
    #[serde(default)]
    pub valid_from_ms: Option<i64>,
    #[serde(default)]
    pub valid_until_ms: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RememberInput {
    pub content: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub importance: Option<f32>,
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    #[serde(default)]
    pub valid_from_ms: Option<i64>,
    #[serde(default)]
    pub valid_until_ms: Option<i64>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub relations: Vec<RelationInput>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RecallInput {
    pub query: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub include_global: Option<bool>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub seed_entities: Vec<String>,
    #[serde(default)]
    pub enable_graph: Option<bool>,
    #[serde(default)]
    pub graph_hops: Option<u8>,
    #[serde(default)]
    pub record_access: Option<bool>,
    #[serde(default)]
    pub validity: Option<String>,
    #[serde(default)]
    pub as_of_tag: Option<String>,
    #[serde(default)]
    pub as_of_epoch: Option<u64>,
    #[serde(default)]
    pub as_of_ts: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SupersedeInput {
    pub old_id: String,
    pub new_content: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub new_id: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub importance: Option<f32>,
    #[serde(default)]
    pub effective_at_ms: Option<i64>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub relations: Vec<RelationInput>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RelateInput {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub doc_id: Option<String>,
    pub relations: Vec<RelationInput>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphInput {
    #[serde(default)]
    pub namespace: Option<String>,
    pub seeds: Vec<String>,
    #[serde(default)]
    pub relations: Vec<String>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default)]
    pub hops: Option<u8>,
    #[serde(default)]
    pub min_weight: Option<f32>,
    #[serde(default)]
    pub validity: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ForgetInput {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub ids: Vec<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SnapshotInput {
    #[serde(default)]
    pub namespace: Option<String>,
    pub action: String,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub epoch: Option<u64>,
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecalledItem {
    pub id: String,
    pub namespace: String,
    pub score: f32,
    pub content: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
    pub access_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

pub struct MemoryService<'a> {
    pub engine: &'a KallimaEngine,
    pub default_namespace: String,
    pub embedder: EmbeddingClient,
}

impl<'a> MemoryService<'a> {
    pub fn new(
        engine: &'a KallimaEngine,
        default_namespace: String,
        embedder: EmbeddingClient,
    ) -> Self {
        Self {
            engine,
            default_namespace: normalize_namespace(Some(&default_namespace), "default"),
            embedder,
        }
    }

    pub fn resolve_ns(&self, ns: Option<&str>) -> String {
        normalize_namespace(ns, &self.default_namespace)
    }

    fn build_doc_attrs(
        kind: &str,
        tags: &[String],
        entities: &[String],
        source: Option<&str>,
    ) -> BTreeMap<String, AttrValue> {
        let mut attrs = BTreeMap::new();
        attrs.insert("kind".to_string(), AttrValue::String(kind.to_string()));
        if !tags.is_empty() {
            attrs.insert("tags".to_string(), AttrValue::StringList(tags.to_vec()));
        }
        if !entities.is_empty() {
            attrs.insert(
                "entities".to_string(),
                AttrValue::StringList(entities.to_vec()),
            );
        }
        if let Some(src) = source.map(str::trim).filter(|s| !s.is_empty()) {
            attrs.insert("source".to_string(), AttrValue::String(src.to_string()));
        }
        attrs
    }

    /// Validate the whole relation batch before committing any document. Tuple
    /// components are length-prefixed in UTF-8 bytes so separators, Unicode, case
    /// and common prefixes cannot conflate unrelated relationships.
    fn build_edges(
        relations: &[RelationInput],
        doc_id: Option<&str>,
    ) -> Result<Vec<UpsertEdge>, KallimaError> {
        relations
            .iter()
            .map(|r| {
                let src = r.src.trim();
                let rel = r.relation.trim();
                let dst = r.dst.trim();
                if src.is_empty() || rel.is_empty() || dst.is_empty() {
                    return Err(KallimaError::InvalidArgument(
                        "each relation requires non-empty src, relation and dst".into(),
                    ));
                }
                let weight = r.weight.unwrap_or(1.0);
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(KallimaError::InvalidArgument(
                        "relation weight must be finite and positive".into(),
                    ));
                }
                kallima_core::types::validate_validity_window(r.valid_from_ms, r.valid_until_ms)?;
                Ok(UpsertEdge {
                    id: format!(
                        "edge2_{}:{src}{}:{rel}{}:{dst}",
                        src.len(),
                        rel.len(),
                        dst.len()
                    ),
                    src: src.to_owned(),
                    rel: rel.to_owned(),
                    dst: dst.to_owned(),
                    doc_id: doc_id.map(str::to_string),
                    weight,
                    valid_from_ms: r.valid_from_ms,
                    valid_until_ms: r.valid_until_ms,
                })
            })
            .collect()
    }

    /// The document and edges use separate WAL operations. Leave the receipt
    /// with the dispatcher before awaiting the second write, including if the
    /// host's timeout drops this future before its response arrives.
    async fn write_evidence(
        &self,
        ns: &str,
        id: &str,
        wal_seq: u64,
        mut edges: Vec<UpsertEdge>,
        progress: &mut Option<Value>,
    ) -> Result<usize, KallimaError> {
        if edges.is_empty() {
            return Ok(0);
        }
        *progress = Some(json!({
            "namespace": ns, "id": id, "wal_seq": wal_seq,
            "partial_commit": true, "document_committed": true, "edges_confirmed": false,
        }));
        for edge in &mut edges {
            edge.doc_id = Some(id.to_owned());
        }
        Ok(self.engine.upsert_edges(ns, edges).await?.affected_count)
    }

    pub async fn remember(&self, input: RememberInput) -> Result<Value, KallimaError> {
        self.remember_with_progress(input, &mut None).await
    }

    pub(crate) async fn remember_with_progress(
        &self,
        input: RememberInput,
        progress: &mut Option<Value>,
    ) -> Result<Value, KallimaError> {
        let edges = Self::build_edges(&input.relations, None)?;
        let content = input.content.trim().to_string();
        if content.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "memory content must not be empty".into(),
            ));
        }
        let ns = self.resolve_ns(input.namespace.as_deref());
        let doc_id = input
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("mem_{}", ulid::Ulid::new()));
        let kind = input
            .kind
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_MEMORY_KIND)
            .to_string();

        // Automatically collect entity names referenced in inline relations so `seed_from_hits` finds them.
        let mut entities = input.entities.clone();
        for r in &input.relations {
            for candidate in [&r.src, &r.dst] {
                let c = candidate.trim();
                if !c.is_empty() && !entities.iter().any(|e| e == c) {
                    entities.push(c.to_string());
                }
            }
        }

        let (vector, embed_warning) = self.embedder.embed_best_effort(&content).await;
        let has_vector = vector.is_some();

        let doc = UpsertDoc {
            id: doc_id.clone(),
            text: Some(content),
            vector,
            named_vectors: BTreeMap::new(),
            attributes: Self::build_doc_attrs(
                &kind,
                &input.tags,
                &entities,
                input.source.as_deref(),
            ),
            ttl_secs: input.ttl_secs,
            created_at_ms: None,
            valid_from_ms: input.valid_from_ms,
            valid_until_ms: input.valid_until_ms,
            importance: Some(input.importance.unwrap_or(0.5).clamp(0.0, 1.0)),
        };

        // Fail-open retry without vector if existing namespace has a different vector dimension.
        let (write_res, degraded_mode) = match self.engine.upsert(&ns, vec![doc.clone()]).await {
            Ok(res) => (res, embed_warning.map(|_| "bm25_only".to_string())),
            Err(e) if e.error_code() == ErrorCode::DIMENSION_MISMATCH && doc.vector.is_some() => {
                let mut fallback_doc = doc;
                fallback_doc.vector = None;
                let res = self.engine.upsert(&ns, vec![fallback_doc]).await?;
                (res, Some("bm25_only_dim_mismatch".to_string()))
            }
            Err(e) => return Err(e),
        };

        let edges_written = self
            .write_evidence(&ns, &doc_id, write_res.wal_seq, edges, progress)
            .await?;

        Ok(json!({
            "ok": true,
            "id": doc_id,
            "namespace": ns,
            "kind": kind,
            "wal_seq": write_res.wal_seq,
            "has_vector": has_vector && degraded_mode.is_none(),
            "edges_written": edges_written,
            "degraded_mode": degraded_mode,
        }))
    }

    pub async fn recall(&self, input: RecallInput) -> Result<Value, KallimaError> {
        let query_text = input.query.trim().to_string();
        if query_text.is_empty() && input.seed_entities.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "recall requires non-empty `query` or `seed_entities`".into(),
            ));
        }

        let primary_ns = self.resolve_ns(input.namespace.as_deref());
        let include_global =
            input.include_global.unwrap_or(true) && primary_ns != GLOBAL_MEMORY_NAMESPACE;
        let top_k = input.top_k.unwrap_or(6).clamp(1, 50);
        let validity = parse_validity(input.validity.as_deref())?;
        let as_of = build_snapshot_ref(input.as_of_tag.clone(), input.as_of_epoch, input.as_of_ts);
        let enable_graph = input.enable_graph.unwrap_or(true);
        let graph_hops = input.graph_hops.unwrap_or(2).clamp(1, 2);
        let record_access = input.record_access.unwrap_or(true) && as_of.is_none();

        let (query_vec, embed_warning) = if !query_text.is_empty() {
            self.embedder.embed_best_effort(&query_text).await
        } else {
            (None, None)
        };

        let filter = build_recall_filter(input.kind.as_deref(), &input.tags);

        let mut target_namespaces = vec![primary_ns.clone()];
        if include_global {
            target_namespaces.push(GLOBAL_MEMORY_NAMESPACE.to_string());
        }

        let mut all_hits: Vec<RecalledItem> = Vec::new();
        let mut queried_namespaces: Vec<String> = Vec::new();
        let mut degraded_mode = embed_warning.map(|_| "bm25_only".to_string());

        for ns in target_namespaces {
            let graph_opts = if enable_graph {
                Some(GraphQueryOptions {
                    seed_entities: input.seed_entities.clone(),
                    relations: Vec::new(),
                    direction: GraphDirection::Both,
                    hops: graph_hops,
                    hop_decay: 0.6,
                    max_expanded_docs: 32,
                    weight: 1.5,
                    min_weight: 0.0,
                    seed_from_hits: true,
                    seed_entity_field: Some("entities".to_string()),
                })
            } else {
                None
            };

            let req = QueryRequest {
                text: if query_text.is_empty() {
                    None
                } else {
                    Some(query_text.clone())
                },
                vector: query_vec.clone(),
                graph: graph_opts,
                top_k,
                filter: filter.clone(),
                time_decay: Some(TimeDecayConfig {
                    half_life_secs: 30.0 * 86_400.0,
                    weight: 0.25,
                    access_boost_beta: 0.4,
                    importance_boost_gamma: 0.6,
                }),
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
                rerank_exact: true,
                fulltext_options: FullTextOptions {
                    include_snippets: true,
                    ..FullTextOptions::default()
                },
                as_of: as_of.clone(),
                validity,
                record_access,
                ..QueryRequest::default()
            };

            let resp = match self.engine.query(&ns, req.clone()).await {
                Ok(r) => r,
                Err(e) if e.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => continue,
                Err(e)
                    if e.error_code() == ErrorCode::DIMENSION_MISMATCH && req.vector.is_some() =>
                {
                    degraded_mode = Some("bm25_only_dim_mismatch".to_string());
                    let mut fallback = req;
                    fallback.vector = None;
                    match self.engine.query(&ns, fallback).await {
                        Ok(r) => r,
                        Err(e2) if e2.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => continue,
                        Err(e2) => return Err(e2),
                    }
                }
                Err(e) => return Err(e),
            };

            queried_namespaces.push(ns.clone());
            for hit in resp.results {
                all_hits.push(scored_doc_to_item(&ns, hit));
            }
        }

        all_hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        all_hits.truncate(top_k);

        Ok(json!({
            "ok": true,
            "namespace": primary_ns,
            "queried_namespaces": queried_namespaces,
            "total": all_hits.len(),
            "hits": all_hits,
            "degraded_mode": degraded_mode,
        }))
    }

    pub async fn supersede(&self, input: SupersedeInput) -> Result<Value, KallimaError> {
        self.supersede_with_progress(input, &mut None).await
    }

    pub(crate) async fn supersede_with_progress(
        &self,
        input: SupersedeInput,
        progress: &mut Option<Value>,
    ) -> Result<Value, KallimaError> {
        let edges = Self::build_edges(&input.relations, None)?;
        let old_id = input.old_id.trim().to_string();
        let new_content = input.new_content.trim().to_string();
        if old_id.is_empty() || new_content.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "supersede requires non-empty `old_id` and `new_content`".into(),
            ));
        }
        let ns = self.resolve_ns(input.namespace.as_deref());
        let new_id = input
            .new_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("mem_{}", ulid::Ulid::new()));
        let kind = input
            .kind
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_MEMORY_KIND)
            .to_string();

        let mut entities = input.entities.clone();
        for r in &input.relations {
            for candidate in [&r.src, &r.dst] {
                let c = candidate.trim();
                if !c.is_empty() && !entities.iter().any(|e| e == c) {
                    entities.push(c.to_string());
                }
            }
        }

        let (vector, embed_warning) = self.embedder.embed_best_effort(&new_content).await;
        let new_doc = UpsertDoc {
            id: new_id.clone(),
            text: Some(new_content),
            vector,
            named_vectors: BTreeMap::new(),
            attributes: Self::build_doc_attrs(
                &kind,
                &input.tags,
                &entities,
                input.source.as_deref(),
            ),
            ttl_secs: None,
            created_at_ms: None,
            valid_from_ms: input.effective_at_ms,
            valid_until_ms: None,
            importance: Some(input.importance.unwrap_or(0.75).clamp(0.0, 1.0)),
        };

        let req = SupersedeRequest {
            old_id: old_id.clone(),
            new_doc: new_doc.clone(),
            effective_at_ms: input.effective_at_ms,
            idempotency_key: input.idempotency_key,
        };

        let (res, degraded_mode) = match self.engine.supersede(&ns, req.clone()).await {
            Ok(r) => (r, embed_warning.map(|_| "bm25_only".to_string())),
            Err(e)
                if e.error_code() == ErrorCode::DIMENSION_MISMATCH
                    && req.new_doc.vector.is_some() =>
            {
                let mut fallback = req;
                fallback.new_doc.vector = None;
                let r = self.engine.supersede(&ns, fallback).await?;
                (r, Some("bm25_only_dim_mismatch".to_string()))
            }
            Err(e) => return Err(e),
        };

        let edges_written = self
            .write_evidence(&ns, &res.new_id, res.wal_seq, edges, progress)
            .await?;

        Ok(json!({
            "ok": true,
            "namespace": res.namespace,
            "old_id": res.old_id,
            "new_id": res.new_id,
            "effective_at_ms": res.effective_at_ms,
            "wal_seq": res.wal_seq,
            "deduplicated": res.deduplicated,
            "edges_written": edges_written,
            "degraded_mode": degraded_mode,
        }))
    }

    pub async fn lineage(&self, namespace: Option<&str>, id: &str) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(namespace);
        let chain = self
            .engine
            .lineage(&ns, id.trim(), ConsistencyLevel::Strong)
            .await?;
        let entries: Vec<Value> = chain
            .entries
            .into_iter()
            .map(|e| {
                json!({
                    "id": e.doc.id,
                    "depth_from_root": e.depth_from_root,
                    "is_head": e.is_head,
                    "content": e.doc.text.unwrap_or_default(),
                    "superseded_by": e.doc.superseded_by,
                    "valid_from_ms": e.doc.valid_from_ms,
                    "valid_until_ms": e.doc.valid_until_ms,
                    "created_at_ms": e.doc.created_at_ms,
                    "updated_at_ms": e.doc.updated_at_ms,
                })
            })
            .collect();
        Ok(json!({
            "ok": true,
            "namespace": chain.namespace,
            "requested_id": chain.requested_id,
            "length": entries.len(),
            "entries": entries,
        }))
    }

    pub async fn relate(&self, input: RelateInput) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(input.namespace.as_deref());
        let edges = Self::build_edges(&input.relations, input.doc_id.as_deref())?;
        if edges.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "relate requires at least one valid `{src, relation, dst}` edge".into(),
            ));
        }
        let res = self.engine.upsert_edges(&ns, edges).await?;
        Ok(json!({
            "ok": true,
            "namespace": ns,
            "wal_seq": res.wal_seq,
            "edges_written": res.affected_count,
        }))
    }

    pub async fn graph(&self, input: GraphInput) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(input.namespace.as_deref());
        if input.seeds.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "graph requires at least one seed entity".into(),
            ));
        }
        let direction = match input
            .direction
            .as_deref()
            .unwrap_or("both")
            .to_ascii_lowercase()
            .as_str()
        {
            "outgoing" | "out" => GraphDirection::Outgoing,
            "incoming" | "in" => GraphDirection::Incoming,
            _ => GraphDirection::Both,
        };
        let validity = parse_validity(input.validity.as_deref())?;
        let req = GraphExpandRequest {
            options: GraphQueryOptions {
                seed_entities: input.seeds,
                relations: input.relations,
                direction,
                hops: input.hops.unwrap_or(2).clamp(1, 2),
                min_weight: input.min_weight.unwrap_or(0.0),
                ..GraphQueryOptions::default()
            },
            consistency: ConsistencyLevel::Strong,
            as_of: None,
            validity,
        };
        match self.engine.expand_graph(&ns, req).await {
            Ok(resp) => Ok(json!({
                "ok": true,
                "namespace": resp.namespace,
                "took_ms": resp.took_ms,
                "entities": resp.entities,
                "edges": resp.edges,
                "doc_hits": resp.doc_hits,
            })),
            Err(e) if e.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => Ok(json!({
                "ok": true,
                "namespace": ns,
                "entities": [],
                "edges": [],
                "doc_hits": [],
                "namespace_exists": false,
            })),
            Err(e) => Err(e),
        }
    }

    pub async fn forget(&self, input: ForgetInput) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(input.namespace.as_deref());
        if !input.ids.is_empty() {
            if input.dry_run {
                return Ok(json!({
                    "ok": true,
                    "namespace": ns,
                    "dry_run": true,
                    "would_delete_ids": input.ids,
                }));
            }
            let res = self.engine.delete(&ns, input.ids).await?;
            return Ok(json!({
                "ok": true,
                "namespace": ns,
                "dry_run": false,
                "deleted": res.affected_count,
                "wal_seq": res.wal_seq,
            }));
        }

        let mut clauses: Vec<Filter> = Vec::new();
        if let Some(k) = input
            .kind
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            clauses.push(Filter::Eq {
                field: "kind".to_string(),
                value: AttrValue::String(k.to_string()),
            });
        }
        if let Some(t) = input
            .tag
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            clauses.push(Filter::Contains {
                field: "tags".to_string(),
                value: t.to_string(),
            });
        }
        if clauses.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "forget requires `ids` or at least one selector (`kind` / `tag`)".into(),
            ));
        }
        let filter = if clauses.len() == 1 {
            clauses.remove(0)
        } else {
            Filter::And(clauses)
        };
        let mut req = DeleteWhereRequest::new(Expr::from_filter(&filter));
        req.dry_run = input.dry_run;
        match self.engine.delete_where(&ns, req).await {
            Ok(report) => Ok(json!({
                "ok": true,
                "namespace": report.namespace,
                "dry_run": report.dry_run,
                "matched": report.matched,
                "deleted": report.mutated,
                "dry_run_ids": report.dry_run_ids,
            })),
            Err(e) if e.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => Ok(json!({
                "ok": true,
                "namespace": ns,
                "dry_run": input.dry_run,
                "matched": 0,
                "deleted": 0,
            })),
            Err(e) => Err(e),
        }
    }

    pub async fn namespaces(&self, prefix: Option<&str>) -> Result<Value, KallimaError> {
        let list = self.engine.list_namespaces(prefix).await?;
        let mut items = Vec::with_capacity(list.len());
        for ns in list {
            if let Ok(info) = self.engine.inspect_namespace(&ns).await {
                items.push(json!({
                    "namespace": ns,
                    "epoch": info.latest_manifest_epoch,
                    "segments": info.segments.len(),
                    "pending_wals": info.uncompacted_wal_count,
                    "pinned_snapshots": info.pinned_snapshots.len(),
                }));
            } else {
                items.push(json!({ "namespace": ns }));
            }
        }
        Ok(json!({
            "ok": true,
            "default_namespace": self.default_namespace,
            "count": items.len(),
            "namespaces": items,
        }))
    }

    pub async fn snapshot(&self, input: SnapshotInput) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(input.namespace.as_deref());
        match input.action.trim().to_ascii_lowercase().as_str() {
            "list" => match self.engine.inspect_namespace(&ns).await {
                Ok(info) => Ok(json!({
                    "ok": true,
                    "namespace": ns,
                    "current_epoch": info.latest_manifest_epoch,
                    "pinned_snapshots": info.pinned_snapshots,
                })),
                Err(e) if e.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => Ok(json!({
                    "ok": true,
                    "namespace": ns,
                    "pinned_snapshots": [],
                    "namespace_exists": false,
                })),
                Err(e) => Err(e),
            },
            "create" => {
                let tag = input
                    .tag
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        KallimaError::InvalidArgument(
                            "snapshot create requires non-empty `tag`".into(),
                        )
                    })?;
                let snap = self.engine.pin_snapshot(&ns, tag, input.ttl_secs).await?;
                Ok(json!({
                    "ok": true,
                    "namespace": ns,
                    "snapshot": snap,
                }))
            }
            "restore" => {
                let target = if let Some(tag) = input.tag.filter(|s| !s.trim().is_empty()) {
                    SnapshotRef::Tag(tag)
                } else if let Some(ep) = input.epoch {
                    SnapshotRef::Epoch(ep)
                } else {
                    return Err(KallimaError::InvalidArgument(
                        "snapshot restore requires `tag` or `epoch`".into(),
                    ));
                };
                if input.dry_run {
                    let plan = self.engine.plan_restore(&ns, target).await?;
                    return Ok(json!({
                        "ok": true,
                        "dry_run": true,
                        "plan": plan,
                    }));
                }
                let manifest = self.engine.restore_namespace(&ns, target).await?;
                Ok(json!({
                    "ok": true,
                    "dry_run": false,
                    "namespace": ns,
                    "restored_epoch": manifest.epoch,
                }))
            }
            other => Err(KallimaError::InvalidArgument(format!(
                "unsupported snapshot action '{other}'; expected 'list', 'create', or 'restore'"
            ))),
        }
    }

    pub async fn stats(
        &self,
        namespace: Option<&str>,
        deep_fsck: bool,
    ) -> Result<Value, KallimaError> {
        let ns = self.resolve_ns(namespace);
        let inspect = match self.engine.inspect_namespace(&ns).await {
            Ok(info) => Some(info),
            Err(e) if e.error_code() == ErrorCode::NAMESPACE_NOT_FOUND => None,
            Err(e) => return Err(e),
        };
        let is_wal_only = inspect
            .as_ref()
            .is_some_and(|i| i.latest_manifest_epoch.is_none() && i.uncompacted_wal_count > 0);
        let fsck = if inspect.is_some() && !is_wal_only {
            let opts = VerifyOptions {
                verify_checksums: deep_fsck,
                detect_orphans: false,
            };
            self.engine.verify_namespace(&ns, opts).await.ok()
        } else {
            None
        };
        let mem = self.engine.memory_stats();
        Ok(json!({
            "ok": true,
            "namespace": ns,
            "exists": inspect.is_some(),
            "wal_only": is_wal_only,
            "inspection": inspect,
            "healthy": if is_wal_only { Some(true) } else { fsck.as_ref().map(|r| r.healthy) },
            "fsck_issues": fsck.as_ref().map(|r| &r.issues),
            "memory_used_bytes": mem.used_bytes,
            "memory_budget_bytes": mem.budget_bytes,
            "embedding_enabled": self.embedder.is_enabled(),
        }))
    }

    /// Retrieves top active high-priority memories (`decision`/`architecture`/`preference`/`bugfix`)
    /// for automatic `SessionStart` context injection (fast, local-first, bounded).
    pub async fn session_bootstrap_memories(
        &self,
        ns: &str,
        include_global: bool,
        limit: usize,
    ) -> Vec<RecalledItem> {
        let mut target_ns = vec![ns.to_string()];
        if include_global && ns != GLOBAL_MEMORY_NAMESPACE {
            target_ns.push(GLOBAL_MEMORY_NAMESPACE.to_string());
        }

        let mut items: Vec<RecalledItem> = Vec::new();
        for target in target_ns {
            let scan_req = ScanRequest {
                limit: 128,
                include_text: true,
                include_vectors: false,
                include_attributes: true,
                consistency: ConsistencyLevel::Strong,
                validity: ValidityScope::Current,
                ..ScanRequest::default()
            };
            let Ok(page) = self.engine.scan(&target, scan_req).await else {
                continue;
            };
            for doc in page.documents {
                let kind = attr_string(&doc.attributes, "kind").unwrap_or_else(|| "fact".into());
                // Skip low-signal auto-archived episodes during SessionStart bootstrap.
                if kind == "episode" && doc.importance.unwrap_or(0.0) < 0.7 {
                    continue;
                }
                let imp = doc.importance.unwrap_or(0.5);
                let kind_bonus = match kind.as_str() {
                    "architecture" | "decision" => 0.35,
                    "preference" => 0.30,
                    "bugfix" => 0.20,
                    _ => 0.0,
                };
                let access_bonus = ((doc.access_count as f32) + 1.0).ln() * 0.12;
                let rank_score = imp + kind_bonus + access_bonus;
                items.push(RecalledItem {
                    id: doc.id,
                    namespace: target.clone(),
                    score: rank_score,
                    content: doc.text.unwrap_or_default(),
                    kind,
                    tags: attr_string_list(&doc.attributes, "tags"),
                    entities: attr_string_list(&doc.attributes, "entities"),
                    importance: doc.importance,
                    access_count: doc.access_count,
                    source: attr_string(&doc.attributes, "source"),
                    superseded_by: doc.superseded_by,
                    snippet: None,
                    created_at_ms: doc.created_at_ms,
                    updated_at_ms: doc.updated_at_ms,
                });
            }
        }

        items.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
        });
        items.truncate(limit);
        items
    }
}

fn build_recall_filter(kind: Option<&str>, tags: &[String]) -> Option<Filter> {
    let mut clauses = Vec::new();
    if let Some(k) = kind.map(str::trim).filter(|s| !s.is_empty()) {
        clauses.push(Filter::Eq {
            field: "kind".to_string(),
            value: AttrValue::String(k.to_string()),
        });
    }
    for t in tags {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            clauses.push(Filter::Contains {
                field: "tags".to_string(),
                value: trimmed.to_string(),
            });
        }
    }
    if clauses.is_empty() {
        None
    } else if clauses.len() == 1 {
        Some(clauses.remove(0))
    } else {
        Some(Filter::And(clauses))
    }
}

fn parse_validity(raw: Option<&str>) -> Result<ValidityScope, KallimaError> {
    let s = raw.unwrap_or("current").trim();
    if s.is_empty() || s.eq_ignore_ascii_case("current") {
        Ok(ValidityScope::Current)
    } else if s.eq_ignore_ascii_case("all") {
        Ok(ValidityScope::All)
    } else if let Some(ms_str) = s.strip_prefix("at:") {
        let ms: i64 = ms_str.trim().parse().map_err(|_| {
            KallimaError::InvalidArgument(format!(
                "invalid validity timestamp '{s}'; expected 'at:<unix_ms>'"
            ))
        })?;
        Ok(ValidityScope::AtMs(ms))
    } else {
        Err(KallimaError::InvalidArgument(format!(
            "invalid validity '{s}'; expected 'current', 'all', or 'at:<unix_ms>'"
        )))
    }
}

fn build_snapshot_ref(
    tag: Option<String>,
    epoch: Option<u64>,
    ts: Option<i64>,
) -> Option<SnapshotRef> {
    if let Some(t) = tag.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        Some(SnapshotRef::Tag(t))
    } else if let Some(ep) = epoch {
        Some(SnapshotRef::Epoch(ep))
    } else {
        ts.map(SnapshotRef::TimestampMs)
    }
}

fn attr_string(attrs: &BTreeMap<String, AttrValue>, key: &str) -> Option<String> {
    match attrs.get(key) {
        Some(AttrValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn attr_string_list(attrs: &BTreeMap<String, AttrValue>, key: &str) -> Vec<String> {
    match attrs.get(key) {
        Some(AttrValue::StringList(v)) => v.clone(),
        Some(AttrValue::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn scored_doc_to_item(ns: &str, hit: kallima_core::ScoredDoc) -> RecalledItem {
    let kind = attr_string(&hit.attributes, "kind").unwrap_or_else(|| "fact".into());
    let tags = attr_string_list(&hit.attributes, "tags");
    let entities = attr_string_list(&hit.attributes, "entities");
    let source = attr_string(&hit.attributes, "source");
    RecalledItem {
        id: hit.id,
        namespace: ns.to_string(),
        score: hit.score,
        content: hit.text.unwrap_or_default(),
        kind,
        tags,
        entities,
        importance: hit.importance,
        access_count: hit.access_count,
        source,
        superseded_by: hit.superseded_by,
        snippet: hit.snippet,
        created_at_ms: hit.created_at_ms,
        updated_at_ms: hit.updated_at_ms,
    }
}
