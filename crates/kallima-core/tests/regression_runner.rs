//! ClickHouse-Style Declarative Data-Driven Regression Runner (`tests/regression/`).
//!
//! Executes `.ktest` files against live embedded `KallimaEngine` instances (with deterministic
//! `ManualClock`, per-client `FaultInjector`, `MemoryManager` OOM hooks, and exact egress tracking)
//! and verifies canonical output line-by-line against committed `.reference` files.
//!
//! Suites:
//! - `tests/regression/0_fast/`   (`150+` curated cases across Slices 1–20, runs on every PR)
//! - `tests/regression/1_matrix/` (multi-engine × multi-cache-tier differential matrix)
//! - `tests/regression/2_chaos/`  (deterministic failpoint & OOM-injection recovery suites)
//!
//! Updating golden `.reference` files intentionally:
//!   KALLIMA_UPDATE_GOLDEN=1 cargo test -p kallima-core --test regression_runner

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::stream::{self, StreamExt};
use kallima_core::clock::ManualClock;
use kallima_core::config::{
    CacheConfig, CompactionConfig, EncryptionConfig, EngineConfig, StorageConfig, StorageUriOptions,
};
use kallima_core::dtype::ScalarValue;
use kallima_core::governance::{NamespaceQuota, VerifyOptions};
use kallima_core::index::default_registry;
use kallima_core::schema::{FieldSpec, NamespaceSchema, SnapshotRef, WriteCondition};
use kallima_core::storage::crypto::{parse_hex_key_32, InMemoryKeyProvider, KeyProvider};
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, Filter, PatchDoc};
use kallima_core::{
    AggregateRequest, ConsistencyLevel, DeleteWhereRequest, GraphExpandRequest, KallimaEngine,
    KallimaError, MultiQueryRequest, PatchWhereRequest, QueryRequest, ScanRequest,
    SupersedeRequest, UpsertDoc, UpsertEdge, WarmMode,
};
use object_store::memory::InMemory;
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tempfile::TempDir;

const DEFAULT_START_MS: i64 = 1_760_000_000_000;

fn regression_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/regression")
}

fn update_golden_enabled() -> bool {
    std::env::var("KALLIMA_UPDATE_GOLDEN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Default)]
struct MatrixCell {
    fulltext: Option<String>,
    vector: Option<String>,
    cache_mode: Option<String>,
}

impl MatrixCell {
    fn label(&self) -> String {
        format!(
            "ft={} vec={} cache={}",
            self.fulltext.as_deref().unwrap_or("default"),
            self.vector.as_deref().unwrap_or("default"),
            self.cache_mode.as_deref().unwrap_or("default"),
        )
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct KtestConfigOverrides {
    fulltext_engine: Option<String>,
    vector_engine: Option<String>,
    tokenizer: Option<String>,
    wal_count_threshold: Option<usize>,
    gc_grace_period_secs: Option<u64>,
    encryption_key_hex: Option<String>,
    encryption_key_id: Option<String>,
    max_top_k: Option<usize>,
    max_result_rows: Option<usize>,
    max_rows_to_read: Option<usize>,
    max_bytes_to_read: Option<u64>,
    max_expanded_terms: Option<usize>,
    regex_dfa_size_limit: Option<usize>,
    multi_query_fanout: Option<usize>,
    memory_budget_bytes: Option<u64>,
    max_pinned_namespaces: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct UpsertWrapper {
    docs: Vec<UpsertDoc>,
    #[serde(default)]
    condition: WriteCondition,
}

#[derive(Debug, Clone, Deserialize)]
struct PatchWrapper {
    patches: Vec<PatchDoc>,
    #[serde(default)]
    condition: WriteCondition,
}

#[derive(Debug, Clone, Deserialize)]
struct SupersedeWrapper {
    #[serde(flatten)]
    req: SupersedeRequest,
    #[serde(default)]
    condition: WriteCondition,
}

struct KtestSession {
    store: Arc<InMemory>,
    clock: Arc<ManualClock>,
    storage: Arc<StorageClient>,
    engine: Option<KallimaEngine>,
    cache_dir: TempDir,
    overrides: KtestConfigOverrides,
    cell: MatrixCell,
    egress_baseline: u64,
    pending_cold_restart_after_compact: bool,
    extra_tenant_keys: Vec<(String, String, [u8; 32])>,
    revoked_tenants: Vec<String>,
}

impl KtestSession {
    fn new(overrides: KtestConfigOverrides, cell: MatrixCell) -> Self {
        let store = Arc::new(InMemory::new());
        let clock = Arc::new(ManualClock::new(DEFAULT_START_MS));
        let cache_dir = TempDir::new().expect("create ktest cache tempdir");
        let (storage, engine) = Self::build_engine(
            store.clone(),
            clock.clone(),
            cache_dir.path(),
            &overrides,
            &cell,
            &[],
            &[],
        );
        let egress_baseline = storage.metrics().bytes_downloaded;
        Self {
            store,
            clock,
            storage,
            engine: Some(engine),
            cache_dir,
            overrides,
            cell,
            egress_baseline,
            pending_cold_restart_after_compact: false,
            extra_tenant_keys: Vec::new(),
            revoked_tenants: Vec::new(),
        }
    }

    fn build_engine(
        store: Arc<InMemory>,
        clock: Arc<ManualClock>,
        cache_path: &Path,
        ov: &KtestConfigOverrides,
        cell: &MatrixCell,
        extra_keys: &[(String, String, [u8; 32])],
        revoked: &[String],
    ) -> (Arc<StorageClient>, KallimaEngine) {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Memory,
            cache: CacheConfig {
                dir: cache_path.to_path_buf(),
                idle_unload_secs: 0,
                max_pinned_namespaces: ov.max_pinned_namespaces.unwrap_or(8),
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                wal_count_threshold: ov.wal_count_threshold.unwrap_or(0),
                wal_bytes_threshold: 0,
                gc_grace_period_secs: ov.gc_grace_period_secs.unwrap_or(0),
                ..CompactionConfig::default()
            },
            default_fulltext_engine: cell
                .fulltext
                .clone()
                .or_else(|| ov.fulltext_engine.clone())
                .unwrap_or_else(|| "tantivy-split-v1".to_string()),
            default_vector_engine: cell
                .vector
                .clone()
                .or_else(|| ov.vector_engine.clone())
                .unwrap_or_else(|| "flat-sq8-v1".to_string()),
            default_tokenizer: ov
                .tokenizer
                .clone()
                .unwrap_or_else(|| "bilingual-bigram-v1".to_string()),
            ..EngineConfig::default()
        };
        cfg.scheduler.auto_compact = false;
        cfg.scheduler.auto_orphan_sweep = false;
        // Speed up retry backoffs in deterministic chaos tests while still verifying retries!
        cfg.io.retry_base_ms = 2;
        cfg.io.max_retries = 3;

        if let Some(v) = ov.max_top_k {
            cfg.guardrails.max_top_k = v;
        }
        if let Some(v) = ov.max_result_rows {
            cfg.guardrails.max_result_rows = v;
        }
        if let Some(v) = ov.max_rows_to_read {
            cfg.guardrails.max_rows_to_read = v as u64;
        }
        if let Some(v) = ov.max_bytes_to_read {
            cfg.guardrails.max_bytes_to_read = v;
        }
        if let Some(v) = ov.max_expanded_terms {
            cfg.guardrails.max_expanded_terms = v;
        }
        if let Some(v) = ov.regex_dfa_size_limit {
            cfg.guardrails.max_regex_dfa_bytes = v;
        }
        if let Some(v) = ov.multi_query_fanout {
            cfg.guardrails.max_multi_query_fanout = v;
        }
        if let Some(v) = ov.memory_budget_bytes {
            cfg.runtime.memory_budget_bytes = v;
        }

        let mut storage = StorageClient::new_with_io(store, None, cfg.io.clone());
        if let Some(ref hex) = ov.encryption_key_hex {
            let key = parse_hex_key_32(hex).expect("valid hex key in @config");
            let kid = ov
                .encryption_key_id
                .clone()
                .unwrap_or_else(|| "ktest-master".to_string());
            let provider = InMemoryKeyProvider::from_master_key(kid, key);
            for (ns, tkid, tkey) in extra_keys {
                let _ = provider.set_tenant_key(ns, tkid, *tkey);
            }
            for ns in revoked {
                let _ = provider.revoke_tenant_key(ns);
            }
            cfg.encryption = EncryptionConfig {
                master_key_hex: Some(hex.clone()),
                key_id: ov.encryption_key_id.clone(),
            };
            storage = storage.with_key_provider(Arc::new(provider));
        }

        let storage = Arc::new(storage);
        let engine = KallimaEngine::open_with(cfg, default_registry(), clock, storage.clone())
            .expect("open ktest engine");
        (storage, engine)
    }

    fn eng(&self) -> &KallimaEngine {
        self.engine.as_ref().expect("engine is open")
    }

    async fn cold_restart(&mut self) {
        if let Some(old) = self.engine.take() {
            old.shutdown().await;
        }
        self.cache_dir = TempDir::new().expect("fresh cold cache tempdir");
        let (storage, engine) = Self::build_engine(
            self.store.clone(),
            self.clock.clone(),
            self.cache_dir.path(),
            &self.overrides,
            &self.cell,
            &self.extra_tenant_keys,
            &self.revoked_tenants,
        );
        self.storage = storage;
        self.engine = Some(engine);
        self.egress_baseline = self.storage.metrics().bytes_downloaded;
        self.pending_cold_restart_after_compact = false;
    }

    async fn maybe_apply_matrix_cold_tier(&mut self) {
        if self.pending_cold_restart_after_compact
            && self.cell.cache_mode.as_deref() == Some("cold_range")
        {
            self.cold_restart().await;
        }
    }

    async fn shutdown(&mut self) {
        if let Some(old) = self.engine.take() {
            old.shutdown().await;
        }
    }
}

fn parse_matrix_line(rest: &str) -> Vec<MatrixCell> {
    let mut ft_vals: Vec<Option<String>> = vec![None];
    let mut vec_vals: Vec<Option<String>> = vec![None];
    let mut cache_vals: Vec<Option<String>> = vec![None];

    for tok in rest.split_whitespace() {
        let Some((k, v)) = tok.split_once('=') else {
            panic!("invalid @matrix token '{tok}' (expected key=v1,v2)");
        };
        let vals: Vec<Option<String>> = v
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| Some(s.to_string()))
            .collect();
        match k.trim() {
            "fulltext" | "ft" => ft_vals = vals,
            "vector" | "vec" => vec_vals = vals,
            "cache" => cache_vals = vals,
            other => panic!("unknown @matrix dimension '{other}'"),
        }
    }

    let mut cells = Vec::new();
    for ft in &ft_vals {
        for vec in &vec_vals {
            for c in &cache_vals {
                cells.push(MatrixCell {
                    fulltext: ft.clone(),
                    vector: vec.clone(),
                    cache_mode: c.clone(),
                });
            }
        }
    }
    cells
}

fn deterministic_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let cluster = seed % 8;
    for d in 0..dim {
        let base = if d % 8 == cluster { 1.0_f32 } else { 0.05_f32 };
        let jitter = (((seed * 37 + d * 13) % 97) as f32) * 0.002;
        v.push(base + jitter);
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    }
}

fn format_attr_value(v: &AttrValue) -> String {
    match v {
        AttrValue::Bool(b) => b.to_string(),
        AttrValue::I64(i) => i.to_string(),
        AttrValue::F64(f) => format!("{f:.4}"),
        AttrValue::String(s) => format!("\"{s}\""),
        AttrValue::StringList(xs) => format!("[{}]", xs.join(",")),
    }
}

fn format_scalar_value(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null => "null".to_string(),
        ScalarValue::Bool(b) => b.to_string(),
        ScalarValue::I64(i) => i.to_string(),
        ScalarValue::U64(u) => u.to_string(),
        ScalarValue::F64(f) => format!("{f:.2}"),
        ScalarValue::Utf8(s) => format!("\"{s}\""),
        other => format!("{other:?}"),
    }
}

fn format_attrs_map(attrs: &BTreeMap<String, AttrValue>) -> String {
    let parts: Vec<String> = attrs
        .iter()
        .map(|(k, v)| format!("{k}={}", format_attr_value(v)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn parse_failpoint_directive(rest: &str) -> FaultRule {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    assert!(
        parts.len() >= 2,
        "invalid @failpoint syntax (expected '<point> <action> [key=..] [skip=..] [count=..]'): {rest}"
    );
    let point = FailpointKind::parse_name(parts[0])
        .unwrap_or_else(|| panic!("unknown failpoint '{}'", parts[0]));
    let action_tok = parts[1];
    let action = if action_tok.eq_ignore_ascii_case("error") {
        FaultAction::StorageError("simulated crash".to_string())
    } else if action_tok.eq_ignore_ascii_case("http429") {
        FaultAction::Http429
    } else if action_tok.eq_ignore_ascii_case("http503") {
        FaultAction::Http503
    } else if action_tok.eq_ignore_ascii_case("enospc") {
        FaultAction::Enospc
    } else if action_tok.eq_ignore_ascii_case("already_exists") {
        FaultAction::AlreadyExists
    } else if let Some(ms) = action_tok.strip_prefix("slow_ms=") {
        FaultAction::SlowTailMs(ms.parse().expect("valid slow_ms"))
    } else if let Some(spec) = action_tok.strip_prefix("flip_bit=") {
        let (off_s, mask_s) = spec
            .split_once(':')
            .expect("flip_bit=<offset>:<mask_decimal_or_hex>");
        let off: usize = off_s.parse().expect("valid flip_bit offset");
        let mask: u8 = if let Some(h) = mask_s.strip_prefix("0x") {
            u8::from_str_radix(h, 16).expect("valid hex mask")
        } else {
            mask_s.parse().expect("valid dec mask")
        };
        FaultAction::FlipBitRead {
            byte_offset: off,
            bit_mask: mask,
        }
    } else {
        panic!("unknown failpoint action '{action_tok}'");
    };

    let mut rule = FaultRule::once(point, action);
    for kv in &parts[2..] {
        if let Some(v) = kv.strip_prefix("key=") {
            rule.key_contains = Some(v.to_string());
        } else if let Some(v) = kv.strip_prefix("skip=") {
            rule.skip_hits = v.parse().expect("valid skip");
        } else if let Some(v) = kv.strip_prefix("count=") {
            rule.trigger_count = v.parse().expect("valid count");
        } else {
            panic!("unknown @failpoint option '{kv}'");
        }
    }
    rule
}

fn parse_logical_lines(content: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        out.push((idx + 1, trimmed.to_string()));
    }
    out
}

async fn execute_single_directive(
    session: &mut KtestSession,
    cmd: &str,
    rest: &str,
    out: &mut Vec<String>,
) -> kallima_core::Result<()> {
    // Debug builds reserve poll-frame space for every await in a match,
    // including mutually exclusive commands. Keep the handlers as
    // siblings so the engine has stack space left while either one runs.
    if try_execute_write(session, cmd, rest, out).await?
        || try_execute_control(session, cmd, rest, out).await?
    {
        return Ok(());
    }
    execute_read_directive(session, cmd, rest, out).await
}

async fn try_execute_write(
    session: &mut KtestSession,
    cmd: &str,
    rest: &str,
    out: &mut Vec<String>,
) -> kallima_core::Result<bool> {
    let result: kallima_core::Result<()> = match cmd {
        "@clock" => {
            if let Some(delta) = rest.strip_prefix('+') {
                let ms: i64 = delta
                    .trim()
                    .parse()
                    .map_err(|e| KallimaError::InvalidArgument(format!("bad @clock delta: {e}")))?;
                session.clock.advance_ms(ms);
            } else {
                let ms: i64 = rest
                    .trim()
                    .parse()
                    .map_err(|e| KallimaError::InvalidArgument(format!("bad @clock ts: {e}")))?;
                session.clock.set_ms(ms);
            }
            Ok(())
        }
        "@upsert" => {
            let (ns, payload) = split_first_word(rest);
            let val: JsonValue = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@upsert json: {e}")))?;
            if val.is_array() {
                let docs: Vec<UpsertDoc> = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@upsert docs: {e}")))?;
                session.eng().upsert(ns, docs).await?;
            } else if val.get("docs").is_some() {
                let w: UpsertWrapper = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@upsert wrapper: {e}")))?;
                session.eng().upsert_if(ns, w.docs, w.condition).await?;
            } else {
                let doc: UpsertDoc = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@upsert doc: {e}")))?;
                session.eng().upsert(ns, vec![doc]).await?;
            }
            Ok(())
        }
        "@upsert_bulk" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(KallimaError::InvalidArgument(
                    "@upsert_bulk <ns> <count> <dim> [prefix] [with_named]".into(),
                ));
            }
            let ns = parts[0];
            let count: usize = parts[1].parse().map_err(|_| {
                KallimaError::InvalidArgument(format!("bad bulk count '{}'", parts[1]))
            })?;
            let dim: usize = parts[2].parse().map_err(|_| {
                KallimaError::InvalidArgument(format!("bad bulk dim '{}'", parts[2]))
            })?;
            let prefix = parts.get(3).copied().unwrap_or("bulkdoc");
            let with_named = parts.get(4).copied() == Some("with_named");
            let mut docs = Vec::with_capacity(count);
            for i in 0..count {
                let mut attributes = BTreeMap::new();
                attributes.insert(
                    "bucket".to_string(),
                    AttrValue::String(format!("b{}", i % 20)),
                );
                attributes.insert("seq".to_string(), AttrValue::I64(i as i64));
                let rare = if i == 7 {
                    "quasar_unique_beacon"
                } else {
                    "common_payload_block"
                };
                let mut named_vectors = BTreeMap::new();
                if with_named {
                    named_vectors.insert("small".to_string(), deterministic_vec(i + 11, 8));
                    named_vectors
                        .insert("large".to_string(), deterministic_vec(i + 97, dim.max(128)));
                }
                docs.push(UpsertDoc {
                    id: format!("{prefix}_{i:04}"),
                    text: Some(format!(
                        "{rare} document {i} padding alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
                    )),
                    vector: if dim > 0 {
                        Some(deterministic_vec(i, dim))
                    } else {
                        None
                    },
                    named_vectors,
                    attributes,
                    created_at_ms: None,
                    ttl_secs: None,
                    valid_from_ms: None,
                    valid_until_ms: None,
                    importance: None,
                });
            }
            session.eng().upsert(ns, docs).await?;
            Ok(())
        }
        "@patch" => {
            let (ns, payload) = split_first_word(rest);
            let val: JsonValue = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@patch json: {e}")))?;
            if val.is_array() {
                let patches: Vec<PatchDoc> = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@patch docs: {e}")))?;
                session.eng().patch(ns, patches).await?;
            } else if val.get("patches").is_some() {
                let w: PatchWrapper = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@patch wrapper: {e}")))?;
                session.eng().patch_if(ns, w.patches, w.condition).await?;
            } else {
                let p: PatchDoc = serde_json::from_value(val)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@patch doc: {e}")))?;
                session.eng().patch(ns, vec![p]).await?;
            }
            Ok(())
        }
        "@delete" => {
            let (ns, ids_str) = split_first_word(rest);
            let ids: Vec<String> = ids_str
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            session.eng().delete(ns, ids).await?;
            Ok(())
        }
        "@supersede" => {
            let (ns, payload) = split_first_word(rest);
            let w: SupersedeWrapper = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@supersede json: {e}")))?;
            let res = session.eng().supersede_if(ns, w.req, w.condition).await?;
            out.push(format!(
                "SUPERSEDE {} -> {} dedup={}",
                res.old_id, res.new_id, res.deduplicated
            ));
            Ok(())
        }
        "@delete_where" => {
            let (ns, payload) = split_first_word(rest);
            let req: DeleteWhereRequest = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@delete_where json: {e}")))?;
            let rep = session.eng().delete_where(ns, req).await?;
            out.push(format!(
                "DELETE_WHERE matched={} mutated={} dry_run={}",
                rep.matched, rep.mutated, rep.dry_run
            ));
            Ok(())
        }
        "@patch_where" => {
            let (ns, payload) = split_first_word(rest);
            let req: PatchWhereRequest = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@patch_where json: {e}")))?;
            let rep = session.eng().patch_where(ns, req).await?;
            out.push(format!(
                "PATCH_WHERE matched={} mutated={} dry_run={}",
                rep.matched, rep.mutated, rep.dry_run
            ));
            Ok(())
        }
        "@edges" => {
            let (ns, after_ns) = split_first_word(rest);
            let (action, payload) = split_first_word(after_ns);
            match action {
                "upsert" => {
                    let edges: Vec<UpsertEdge> = serde_json::from_str(payload).map_err(|e| {
                        KallimaError::InvalidArgument(format!("@edges upsert json: {e}"))
                    })?;
                    session.eng().upsert_edges(ns, edges).await?;
                }
                "delete" => {
                    let ids: Vec<String> = serde_json::from_str(payload).map_err(|e| {
                        KallimaError::InvalidArgument(format!("@edges delete json: {e}"))
                    })?;
                    session.eng().delete_edges(ns, ids).await?;
                }
                other => {
                    return Err(KallimaError::InvalidArgument(format!(
                        "unknown @edges action '{other}'"
                    )));
                }
            }
            Ok(())
        }
        _ => return Ok(false),
    };
    result.map(|()| true)
}

async fn try_execute_control(
    session: &mut KtestSession,
    cmd: &str,
    rest: &str,
    out: &mut Vec<String>,
) -> kallima_core::Result<bool> {
    let result: kallima_core::Result<()> = match cmd {
        "@ddl" => {
            let (ns, after_ns) = split_first_word(rest);
            let (op, payload) = split_first_word(after_ns);
            match op {
                "add_column" => {
                    let (col, spec_json) = split_first_word(payload);
                    let spec: FieldSpec = serde_json::from_str(spec_json).map_err(|e| {
                        KallimaError::InvalidArgument(format!("add_column FieldSpec: {e}"))
                    })?;
                    session.eng().add_column(ns, col, spec).await?;
                }
                "rename_column" => {
                    let (old_name, new_name) = split_first_word(payload);
                    session.eng().rename_column(ns, old_name, new_name).await?;
                }
                "drop_column" => {
                    session.eng().drop_column(ns, payload.trim()).await?;
                }
                "set_schema" => {
                    let schema: NamespaceSchema = serde_json::from_str(payload).map_err(|e| {
                        KallimaError::InvalidArgument(format!("set_schema json: {e}"))
                    })?;
                    session.eng().set_namespace_schema(ns, Some(schema)).await?;
                }
                "set_quota" => {
                    let quota: NamespaceQuota = serde_json::from_str(payload).map_err(|e| {
                        KallimaError::InvalidArgument(format!("set_quota json: {e}"))
                    })?;
                    session.eng().set_namespace_quota(ns, Some(quota)).await?;
                }
                "set_retention_ms" => {
                    let ms: i64 = payload.trim().parse().map_err(|e| {
                        KallimaError::InvalidArgument(format!("set_retention_ms: {e}"))
                    })?;
                    session.eng().set_namespace_retention(ns, Some(ms)).await?;
                }
                "branch" => {
                    let dst = payload.trim();
                    let rep = session.eng().branch_namespace(ns, dst).await?;
                    out.push(format!(
                        "BRANCH {} -> {} segs={} wals={}",
                        ns, dst, rep.copied_segment_count, rep.copied_wal_count
                    ));
                }
                other => {
                    return Err(KallimaError::InvalidArgument(format!(
                        "unknown @ddl op '{other}'"
                    )));
                }
            }
            Ok(())
        }
        "@compact" => {
            let (ns, mode) = split_first_word(rest);
            let rep = if mode == "minor" {
                session.eng().compact(ns).await?
            } else {
                session.eng().compact_full(ns).await?
            };
            session.pending_cold_restart_after_compact = true;
            out.push(format!(
                "COMPACT {} docs={} epoch={}",
                ns, rep.live_docs, rep.new_epoch
            ));
            Ok(())
        }
        "@cold_restart" => {
            session.cold_restart().await;
            Ok(())
        }
        "@snapshot" => {
            let (ns, after_ns) = split_first_word(rest);
            let (op, payload) = split_first_word(after_ns);
            match op {
                "create" | "pin" => {
                    let (tag, ttl_str) = split_first_word(payload);
                    let ttl = if ttl_str.is_empty() {
                        None
                    } else {
                        Some(ttl_str.parse::<u64>().map_err(|e| {
                            KallimaError::InvalidArgument(format!("bad snapshot ttl: {e}"))
                        })?)
                    };
                    let pin = session.eng().pin_snapshot(ns, tag, ttl).await?;
                    out.push(format!(
                        "SNAPSHOT_PIN {} {} epoch={}",
                        ns, pin.name, pin.epoch
                    ));
                }
                "delete" | "unpin" => {
                    let removed = session.eng().unpin_snapshot(ns, payload.trim()).await?;
                    out.push(format!(
                        "SNAPSHOT_UNPIN {} removed={}",
                        payload.trim(),
                        removed
                    ));
                }
                "list" => {
                    let snaps = session.eng().list_snapshots(ns).await?;
                    let summary: Vec<String> = snaps
                        .iter()
                        .map(|s| {
                            format!(
                                "ep{}(docs={},pins=[{}])",
                                s.epoch,
                                s.live_docs,
                                s.pinned_names.join(",")
                            )
                        })
                        .collect();
                    out.push(format!("SNAPSHOTS {}: {}", ns, summary.join(" ")));
                }
                "restore" => {
                    let target: SnapshotRef = serde_json::from_str(payload).map_err(|e| {
                        KallimaError::InvalidArgument(format!("restore SnapshotRef: {e}"))
                    })?;
                    let man = session.eng().restore_namespace(ns, target).await?;
                    out.push(format!("RESTORE {} new_epoch={}", ns, man.epoch));
                }
                other => {
                    return Err(KallimaError::InvalidArgument(format!(
                        "unknown @snapshot op '{other}'"
                    )));
                }
            }
            Ok(())
        }
        "@warm" => {
            let (ns, mode_s) = split_first_word(rest);
            let mode = match mode_s {
                "metadata" => WarmMode::MetadataOnly,
                "coarse" => WarmMode::VectorCoarse,
                "full" | "" => WarmMode::Full,
                other => {
                    return Err(KallimaError::InvalidArgument(format!(
                        "unknown @warm mode '{other}'"
                    )));
                }
            };
            let rep = session.eng().warm_namespace(ns, mode).await?;
            out.push(format!(
                "WARM {} segments={} epoch={}",
                ns, rep.segment_count, rep.epoch
            ));
            Ok(())
        }
        "@pin" => {
            let ns = rest.trim();
            let pinned = session.eng().pin_namespace(ns).await?;
            out.push(format!("PIN {} pinned={}", ns, pinned));
            Ok(())
        }
        "@unpin" => {
            let ns = rest.trim();
            let removed = session.eng().unpin_namespace(ns)?;
            out.push(format!("UNPIN {} removed={}", ns, removed));
            Ok(())
        }
        "@sweep_orphans" => {
            let (ns, flag) = split_first_word(rest);
            if flag == "dry_run" {
                let plan = session.eng().plan_sweep_orphans(ns, 0).await?;
                out.push(format!(
                    "SWEEP_PLAN {} candidates={}",
                    ns,
                    plan.orphan_objects.len()
                ));
            } else {
                let rep = session.eng().sweep_orphans(ns, 0).await?;
                out.push(format!(
                    "SWEEP {} deleted={}",
                    ns, rep.orphan_objects_deleted
                ));
            }
            Ok(())
        }
        "@fsck" => {
            let (ns, mode) = split_first_word(rest);
            let opts = VerifyOptions {
                verify_checksums: mode != "fast",
                detect_orphans: true,
            };
            let rep = session.eng().verify_namespace(ns, opts).await?;
            out.push(format!(
                "FSCK {} healthy={} issues={} orphans={}",
                ns,
                rep.healthy,
                rep.issues.len(),
                rep.orphan_objects.len()
            ));
            Ok(())
        }
        "@encryption" => {
            let (op, after_op) = split_first_word(rest);
            match op {
                "set_key" => {
                    let parts: Vec<&str> = after_op.split_whitespace().collect();
                    if parts.len() != 3 {
                        return Err(KallimaError::InvalidArgument(
                            "@encryption set_key <ns> <key_id> <hex>".into(),
                        ));
                    }
                    let key = parse_hex_key_32(parts[2])?;
                    let ver = session.eng().set_tenant_key(parts[0], parts[1], key)?;
                    session.extra_tenant_keys.push((
                        parts[0].to_string(),
                        parts[1].to_string(),
                        key,
                    ));
                    session.revoked_tenants.retain(|x| x != parts[0]);
                    out.push(format!("ENC_SET_KEY {} version={}", parts[0], ver));
                }
                "revoke_key" => {
                    let ns = after_op.trim();
                    let ok = session.eng().revoke_tenant_key(ns)?;
                    session.revoked_tenants.push(ns.to_string());
                    out.push(format!("ENC_REVOKE_KEY {} ok={}", ns, ok));
                }
                other => {
                    return Err(KallimaError::InvalidArgument(format!(
                        "unknown @encryption op '{other}'"
                    )));
                }
            }
            Ok(())
        }
        "@failpoint" => {
            let rule = parse_failpoint_directive(rest);
            session.storage.fault_injector().add_rule(rule);
            Ok(())
        }
        "@clear_failpoints" => {
            session.storage.fault_injector().clear();
            Ok(())
        }
        "@assert_failpoint_fired" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert!(
                parts.len() == 3 && parts[1] == ">=",
                "syntax: @assert_failpoint_fired <point> >= <n>"
            );
            let pt = FailpointKind::parse_name(parts[0]).expect("known failpoint");
            let min_n: u64 = parts[2].parse().expect("valid min count");
            let got = session.storage.fault_injector().fired_count(pt);
            assert!(
                got >= min_n,
                "expected failpoint {} fired >= {min_n}, got {got}",
                pt.as_str()
            );
            out.push(format!("FAILPOINT_FIRED {} ok", pt.as_str()));
            Ok(())
        }
        "@inject_oom" => {
            let n: u64 = rest
                .trim()
                .parse()
                .map_err(|e| KallimaError::InvalidArgument(format!("bad @inject_oom: {e}")))?;
            session.eng().memory_manager().inject_oom_after(n);
            Ok(())
        }
        "@assert_oom_rejections" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert!(
                parts.len() == 2 && parts[0] == ">=",
                "syntax: @assert_oom_rejections >= <n>"
            );
            let min_n: u64 = parts[1].parse().expect("valid min count");
            let got = session.eng().memory_stats().total_rejections;
            assert!(
                got >= min_n,
                "expected memory_manager total_rejections >= {min_n}, got {got}"
            );
            out.push(format!("OOM_REJECTIONS >= {min_n} ok"));
            Ok(())
        }
        "@reset_egress" => {
            session.egress_baseline = session.storage.metrics().bytes_downloaded;
            Ok(())
        }
        "@assert_egress_pct" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert!(
                parts.len() == 3 && parts[1] == "<=",
                "syntax: @assert_egress_pct <ns> <= <pct>"
            );
            let ns = parts[0];
            let max_pct: f64 = parts[2].parse().expect("valid pct");
            let insp = session.eng().inspect_namespace(ns).await?;
            let total_seg_bytes: u64 = insp.segments.iter().map(|s| s.size_bytes).sum();
            let dl = session
                .storage
                .metrics()
                .bytes_downloaded
                .saturating_sub(session.egress_baseline);
            let pct = if total_seg_bytes == 0 {
                0.0
            } else {
                (dl as f64) * 100.0 / (total_seg_bytes as f64)
            };
            assert!(
                pct <= max_pct,
                "egress {dl}B / {total_seg_bytes}B ({pct:.2}%) exceeded threshold <= {max_pct:.2}% for {ns}"
            );
            out.push(format!("EGRESS_OK {} <= {:.1}%", ns, max_pct));
            Ok(())
        }
        _ => return Ok(false),
    };
    result.map(|()| true)
}

async fn execute_read_directive(
    session: &mut KtestSession,
    cmd: &str,
    rest: &str,
    out: &mut Vec<String>,
) -> kallima_core::Result<()> {
    match cmd {
        "@get" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, after_ns) = split_first_word(rest);
            let (ids_part, extra) = split_first_word(after_ns);
            let ids: Vec<String> = ids_part
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let as_of: Option<SnapshotRef> =
                if let Some(js) = extra.strip_prefix("as_of=") {
                    Some(serde_json::from_str(js).map_err(|e| {
                        KallimaError::InvalidArgument(format!("@get as_of json: {e}"))
                    })?)
                } else {
                    None
                };
            let docs = session
                .eng()
                .get_at(ns, &ids, as_of, false, ConsistencyLevel::Strong)
                .await?;
            if docs.is_empty() {
                out.push("GET []".to_string());
            } else {
                let items: Vec<String> = docs
                    .iter()
                    .map(|d| {
                        format!(
                            "{}(text={:?},attrs={})",
                            d.id,
                            d.text.as_deref().unwrap_or(""),
                            format_attrs_map(&d.attributes)
                        )
                    })
                    .collect();
                out.push(format!("GET {}", items.join(" | ")));
            }
            Ok(())
        }
        "@count" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, filter_json) = split_first_word(rest);
            let filter: Option<Filter> = if filter_json.is_empty() {
                None
            } else {
                Some(serde_json::from_str(filter_json).map_err(|e| {
                    KallimaError::InvalidArgument(format!("@count filter json: {e}"))
                })?)
            };
            let n = session
                .eng()
                .count(ns, filter, ConsistencyLevel::Strong)
                .await?;
            out.push(format!("COUNT {ns}={n}"));
            Ok(())
        }
        "@scan" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, payload) = split_first_word(rest);
            let mut req: ScanRequest = if payload.is_empty() {
                ScanRequest::default()
            } else {
                serde_json::from_str(payload)
                    .map_err(|e| KallimaError::InvalidArgument(format!("@scan json: {e}")))?
            };
            req.consistency = ConsistencyLevel::Strong;
            let resp = session.eng().scan(ns, req).await?;
            let ids: Vec<String> = resp.documents.iter().map(|d| d.id.clone()).collect();
            out.push(format!(
                "SCAN [{}] has_more={}",
                ids.join(","),
                resp.next_cursor.is_some()
            ));
            Ok(())
        }
        "@aggregate" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, payload) = split_first_word(rest);
            let mut req: AggregateRequest = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@aggregate json: {e}")))?;
            req.consistency = ConsistencyLevel::Strong;
            let resp = session.eng().aggregate(ns, req).await?;
            let mut parts = Vec::new();
            for b in &resp.groups {
                let mut m_parts = Vec::new();
                for (k, v) in &b.metrics {
                    m_parts.push(format!("{k}={}", format_scalar_value(v)));
                }
                let metrics_s = if m_parts.is_empty() {
                    String::new()
                } else {
                    format!(",{}", m_parts.join(","))
                };
                let key_s = b
                    .key
                    .iter()
                    .map(|(k, v)| match v {
                        Some(av) => format!("{k}={}", format_attr_value(av)),
                        None => format!("{k}=null"),
                    })
                    .collect::<Vec<_>>()
                    .join("&");
                parts.push(format!("({key_s}:count={}{metrics_s})", b.count));
            }
            out.push(format!(
                "AGG total={} {}",
                resp.total_matched,
                parts.join(" ")
            ));
            Ok(())
        }
        "@query" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, payload) = split_first_word(rest);
            let mut req: QueryRequest = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@query json: {e}")))?;
            req.consistency = ConsistencyLevel::Strong;
            let show_snippets = req.fulltext_options.include_snippets;
            let resp = session.eng().query(ns, req).await?;
            let items: Vec<String> = resp
                .results
                .iter()
                .map(|r| {
                    if show_snippets {
                        format!("{}(snip={:?})", r.id, r.snippet.as_deref().unwrap_or(""))
                    } else {
                        r.id.clone()
                    }
                })
                .collect();
            out.push(format!("QUERY [{}]", items.join(",")));
            Ok(())
        }
        "@multi_query" => {
            session.maybe_apply_matrix_cold_tier().await;
            let req: MultiQueryRequest = serde_json::from_str(rest)
                .map_err(|e| KallimaError::InvalidArgument(format!("@multi_query json: {e}")))?;
            let resp = session.eng().multi_query(req).await?;
            let items: Vec<String> = resp
                .results
                .iter()
                .map(|r| format!("{}:{}", r.namespace, r.doc.id))
                .collect();
            out.push(format!("MULTI_QUERY [{}]", items.join(",")));
            Ok(())
        }
        "@expand_graph" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, payload) = split_first_word(rest);
            let mut req: GraphExpandRequest = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@expand_graph json: {e}")))?;
            req.consistency = ConsistencyLevel::Strong;
            let resp = session.eng().expand_graph(ns, req).await?;
            let items: Vec<String> = resp
                .entities
                .iter()
                .map(|e| format!("{}@h{}", e.entity, e.hops))
                .collect();
            out.push(format!("GRAPH [{}]", items.join(",")));
            Ok(())
        }
        "@explain" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, after_ns) = split_first_word(rest);
            let (mode_or_json, maybe_json) = split_first_word(after_ns);
            let (analyze, json_str) = if mode_or_json == "analyze" {
                (true, maybe_json)
            } else {
                (false, after_ns)
            };
            let req: QueryRequest = serde_json::from_str(json_str)
                .map_err(|e| KallimaError::InvalidArgument(format!("@explain json: {e}")))?;
            let rep = session.eng().explain(ns, req, analyze).await?;
            let strat = rep
                .chosen_vector_strategy
                .map(|s| format!("{s:?}"))
                .unwrap_or_else(|| "None".to_string());
            out.push(format!(
                "EXPLAIN {} analyze={} strategy={} has_actual={}",
                ns,
                analyze,
                strat,
                rep.actual_rows.is_some()
            ));
            Ok(())
        }
        "@table_stats" => {
            session.maybe_apply_matrix_cold_tier().await;
            let ns = rest.trim();
            let stats = session.eng().table_stats(ns).await?;
            let mut col_names: Vec<String> = stats.columns.keys().cloned().collect();
            col_names.sort();
            out.push(format!(
                "STATS {} rows={} cols=[{}]",
                ns,
                stats.total_rows,
                col_names.join(",")
            ));
            Ok(())
        }
        "@lineage" => {
            session.maybe_apply_matrix_cold_tier().await;
            let (ns, doc_id) = split_first_word(rest);
            let chain = session
                .eng()
                .lineage(ns, doc_id.trim(), ConsistencyLevel::Strong)
                .await?;
            let ids: Vec<String> = chain.entries.iter().map(|e| e.doc.id.clone()).collect();
            out.push(format!("LINEAGE [{}]", ids.join("->")));
            Ok(())
        }
        "@sys" => {
            let table = rest.trim();
            let batch = session.eng().read_sys_table(table).await?;
            let col_names: Vec<&str> = batch.schema.iter().map(|(n, _)| n.as_str()).collect();
            out.push(format!(
                "SYS {} cols=[{}] rows>0={}",
                table,
                col_names.join(","),
                batch.num_rows() > 0
            ));
            Ok(())
        }
        "@inspect" => {
            let ns = rest.trim();
            let insp = session.eng().inspect_namespace(ns).await?;
            out.push(format!(
                "INSPECT {} epoch={:?} segs={} wals={}",
                ns,
                insp.latest_manifest_epoch,
                insp.segments.len(),
                insp.uncompacted_wal_seqs.len()
            ));
            Ok(())
        }
        "@plan_compact" => {
            let (ns, mode) = split_first_word(rest);
            let plan = session.eng().plan_compaction(ns, mode == "full").await?;
            out.push(format!(
                "PLAN_COMPACT {} would={} full={} wals={}",
                ns, plan.would_perform, plan.force_full, plan.uncompacted_wal_count
            ));
            Ok(())
        }
        "@plan_restore" => {
            let (ns, payload) = split_first_word(rest);
            let target: SnapshotRef = serde_json::from_str(payload)
                .map_err(|e| KallimaError::InvalidArgument(format!("@plan_restore json: {e}")))?;
            let plan = session.eng().plan_restore(ns, target).await?;
            out.push(format!(
                "PLAN_RESTORE {} target_epoch={} next_epoch={}",
                ns, plan.target_epoch, plan.next_epoch
            ));
            Ok(())
        }
        "@uri_parse" => {
            let cfg = StorageConfig::from_uri(rest.trim(), &StorageUriOptions::default())?;
            let kind = match cfg {
                StorageConfig::Memory => "memory",
                StorageConfig::Local { .. } => "local",
                StorageConfig::S3 { .. } => "s3",
                StorageConfig::Oss { .. } => "oss",
                StorageConfig::Cos { .. } => "cos",
            };
            out.push(format!("URI_OK {kind}"));
            Ok(())
        }
        other => Err(KallimaError::InvalidArgument(format!(
            "unknown .ktest directive '{other}'"
        ))),
    }
}

async fn run_ktest_script_for_cell(
    ktest_label: &str,
    lines: &[(usize, String)],
    overrides: KtestConfigOverrides,
    cell: MatrixCell,
) -> Vec<String> {
    let mut session = KtestSession::new(overrides, cell.clone());
    let mut out = Vec::new();
    let mut expected_err: Option<String> = None;

    for (lineno, line) in lines {
        let (cmd, rest) = split_first_word(line);
        if cmd == "@matrix" || cmd == "@config" {
            continue;
        }
        if cmd == "@expect_error" {
            expected_err = Some(rest.trim().to_string());
            continue;
        }

        let res = execute_single_directive(&mut session, cmd, rest, &mut out).await;
        if let Some(want_code) = expected_err.take() {
            match res {
                Ok(()) => panic!(
                    "{ktest_label}:{lineno} ({}): expected error '{want_code}', but directive '{line}' succeeded",
                    cell.label()
                ),
                Err(err) => {
                    let got_code = err.error_code().as_str();
                    assert_eq!(
                        got_code, want_code,
                        "{ktest_label}:{lineno} ({}): expected error '{want_code}', got '{got_code}' ({err})",
                        cell.label()
                    );
                    out.push(format!("ERR {got_code}"));
                }
            }
        } else if let Err(err) = res {
            panic!(
                "{ktest_label}:{lineno} ({}): directive '{line}' failed unexpectedly: {} ({err})",
                cell.label(),
                err.error_code().as_str()
            );
        }
    }

    session.shutdown().await;
    out
}

async fn run_ktest_file(ktest_path: PathBuf) {
    let raw = fs::read_to_string(&ktest_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", ktest_path.display()));
    let lines = parse_logical_lines(&raw);
    let label = ktest_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.ktest")
        .to_string();

    let mut overrides = KtestConfigOverrides::default();
    let mut cells = vec![MatrixCell::default()];

    for (_, line) in &lines {
        let (cmd, rest) = split_first_word(line);
        if cmd == "@config" {
            overrides = serde_json::from_str(rest)
                .unwrap_or_else(|e| panic!("{}: bad @config json: {e}", ktest_path.display()));
        } else if cmd == "@matrix" {
            cells = parse_matrix_line(rest);
        }
    }

    let mut canonical_output: Option<String> = None;
    for cell in cells {
        let out_lines =
            run_ktest_script_for_cell(&label, &lines, overrides.clone(), cell.clone()).await;
        let rendered = if out_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", out_lines.join("\n"))
        };
        if let Some(ref first) = canonical_output {
            assert_eq!(
                &rendered,
                first,
                "MATRIX DIVERGENCE in {} for cell [{}]:\n--- cell 0 ---\n{first}\n--- {} ---\n{rendered}",
                ktest_path.display(),
                cell.label(),
                cell.label()
            );
        } else {
            canonical_output = Some(rendered);
        }
    }

    let actual = canonical_output.unwrap_or_default();
    let ref_path = ktest_path.with_extension("reference");
    if update_golden_enabled() {
        fs::write(&ref_path, &actual)
            .unwrap_or_else(|e| panic!("failed to write {}: {e}", ref_path.display()));
        return;
    }

    let expected = fs::read_to_string(&ref_path).unwrap_or_else(|e| {
        panic!(
            "missing .reference file {} (run with KALLIMA_UPDATE_GOLDEN=1 to generate): {e}",
            ref_path.display()
        )
    });
    assert_eq!(
        actual,
        expected,
        "REGRESSION MISMATCH in {}:\n--- expected ({}) ---\n{expected}\n--- actual ---\n{actual}",
        ktest_path.display(),
        ref_path.display()
    );
}

fn discover_ktests(dir: &Path) -> Vec<PathBuf> {
    if !dir.exists() {
        return Vec::new();
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to list {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ktest"))
        .collect();
    files.sort();
    files
}

async fn run_suite_dir(subdir: &str, min_cases: usize, concurrency: usize) {
    let dir = regression_root().join(subdir);
    let files = discover_ktests(&dir);
    assert!(
        files.len() >= min_cases,
        "expected >= {min_cases} .ktest cases in {}, found {}",
        dir.display(),
        files.len()
    );

    let total = files.len();
    stream::iter(files.into_iter().map(run_ktest_file))
        .buffer_unordered(concurrency.max(1))
        .collect::<Vec<()>>()
        .await;
    eprintln!("[regression/{subdir}] passed {total} declarative .ktest cases");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_regression_0_fast() {
    run_suite_dir("0_fast", 150, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_regression_1_matrix() {
    run_suite_dir("1_matrix", 8, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_regression_2_chaos() {
    run_suite_dir("2_chaos", 10, 1).await;
}
