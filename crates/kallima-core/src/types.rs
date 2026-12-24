pub mod expr;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

use crate::error::{KallimaError, Result};

/// Bounded global cache of compiled regexes (prevents per-row recompilation and unbounded RAM on 2C2G).
const MAX_CACHED_REGEXES: usize = 256;
/// Default maximum compiled regex NFA/DFA size in bytes (1 MiB, ES-style circuit breaker).
pub const MAX_REGEX_COMPILED_BYTES: usize = 1024 * 1024;

static REGEX_CACHE: OnceLock<Mutex<HashMap<String, Regex>>> = OnceLock::new();

/// Compiles (or fetches from the bounded cache) a Rust `regex::Regex` with a 1 MiB compiled-DFA cap.
/// Invalid syntax returns `InvalidArgument`; exceeding compiled DFA cap trips `KLM-3010 CircuitBreakerTripped`.
pub fn compile_cached_regex(pattern: &str) -> Result<Regex> {
    compile_regex_with_limit(pattern, MAX_REGEX_COMPILED_BYTES)
}

/// Compiles a Rust `regex::Regex` enforcing a strict compiled-size & DFA cap (`max_bytes`).
/// Trips `KLM-3010 CircuitBreakerTripped { breaker: "regex_dfa_size" }` before executing any scan
/// if the pattern's NFA/DFA exceeds `max_bytes`.
pub fn compile_regex_with_limit(pattern: &str, max_bytes: usize) -> Result<Regex> {
    let limit = if max_bytes == 0 {
        MAX_REGEX_COMPILED_BYTES
    } else {
        max_bytes
    };
    let use_default_cache = limit == MAX_REGEX_COMPILED_BYTES;
    if use_default_cache {
        let cache = REGEX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(re) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(pattern)
            .cloned()
        {
            return Ok(re);
        }
    }
    let compiled = RegexBuilder::new(pattern)
        .size_limit(limit)
        .dfa_size_limit(limit)
        .build()
        .map_err(|e| match e {
            regex::Error::CompiledTooBig(lim) => KallimaError::CircuitBreakerTripped {
                breaker: "regex_dfa_size",
                detail: format!("regex pattern exceeds compiled DFA/NFA budget ({lim} bytes)"),
                limit: lim as u64,
                observed: (lim as u64).saturating_add(1),
            },
            other => {
                KallimaError::InvalidArgument(format!("invalid regex pattern '{pattern}': {other}"))
            }
        })?;
    if use_default_cache {
        let cache = REGEX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_CACHED_REGEXES {
            guard.clear();
        }
        guard.insert(pattern.to_string(), compiled.clone());
    }
    Ok(compiled)
}

/// Scalar or multi-tag attribute value attached to a Document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Bool(bool),
    I64(i64),
    F64(f64),
    String(String),
    StringList(Vec<String>),
}

impl AttrValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            AttrValue::I64(v) => Some(*v as f64),
            AttrValue::F64(v) => Some(*v),
            _ => None,
        }
    }
}

#[inline]
fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Event-time validity scope composing with Slice 9 Transaction-Time `as_of` for true 2D Bi-Temporal queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode", content = "at_ms")]
pub enum ValidityScope {
    /// Only facts currently valid at query evaluation time (`valid_from_ms <= now_ms` and `valid_until_ms > now_ms`).
    #[default]
    Current,
    /// Only facts valid at an explicit event-time timestamp `at_ms` (`valid_from_ms <= at_ms` and `valid_until_ms > at_ms`).
    AtMs(i64),
    /// All alive (non-TTL-expired) facts regardless of validity interval (includes superseded & future facts).
    All,
}

impl ValidityScope {
    /// Resolves the event-time evaluation point (`None` for `ValidityScope::All`).
    #[inline]
    pub fn eval_at_ms(self, now_ms: i64) -> Option<i64> {
        match self {
            ValidityScope::Current => Some(now_ms),
            ValidityScope::AtMs(t) => Some(t),
            ValidityScope::All => None,
        }
    }
}

/// Evaluates half-open event-time validity `[valid_from_ms, valid_until_ms)` at `at_ms`.
/// `None` bounds represent `-inf` / `+inf`, preserving 100% compatibility with non-bitemporal documents.
#[inline]
pub fn is_valid_at(valid_from_ms: Option<i64>, valid_until_ms: Option<i64>, at_ms: i64) -> bool {
    valid_from_ms.is_none_or(|vf| vf <= at_ms) && valid_until_ms.is_none_or(|vu| vu > at_ms)
}

/// Validates that a bi-temporal validity window is non-inverted (`valid_until_ms >= valid_from_ms`).
pub fn validate_validity_window(
    valid_from_ms: Option<i64>,
    valid_until_ms: Option<i64>,
) -> Result<()> {
    if let (Some(vf), Some(vu)) = (valid_from_ms, valid_until_ms) {
        if vu < vf {
            return Err(KallimaError::InvalidArgument(format!(
                "invalid validity window: valid_until_ms ({vu}) < valid_from_ms ({vf})"
            )));
        }
    }
    Ok(())
}

/// Maximum number of heterogeneous named vector spaces per namespace (`vec.{name}.idx`).
pub const MAX_NAMED_VECTOR_SPACES: usize = 8;

/// Hard upper bound on document IDs returned by 1–2 hop graph expansion in a single query.
pub const MAX_GRAPH_EXPANDED_DOCS: usize = 256;

/// Validates a named vector space identifier so artifact names (`vec.{name}.idx`,
/// `docs_vec.{name}.bin`) are strictly filesystem- and `.kseg`-safe.
pub fn validate_vector_space_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 {
        return Err(KallimaError::InvalidArgument(format!(
            "named vector space '{name}' must be 1..=64 ASCII characters"
        )));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(KallimaError::InvalidArgument(format!(
            "named vector space '{name}' must start with an ASCII letter or digit"
        )));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
    {
        return Err(KallimaError::InvalidArgument(format!(
            "named vector space '{name}' may only contain ASCII letters, digits, '_' or '-'"
        )));
    }
    Ok(())
}

/// Core memory / search document stored in Kallima.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    /// Optional heterogeneous named vector spaces (`space_name -> f32 vector`, max 8 spaces/ns).
    /// Each space is indexed & HTTP-Range-addressable independently (`vec.{name}.idx` + `docs_vec.{name}.bin`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_vectors: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    pub attributes: BTreeMap<String, AttrValue>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
    /// Event-time start of validity (inclusive, `None` = `-inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    /// Event-time end of validity (exclusive, `None` = `+inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    /// Forward lineage link to the newer document ID that superseded this memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Cumulative ACT-R recall count (reinforced opportunistically with 0 read-path OSS PUTs).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub access_count: u64,
    /// Timestamp (ms) of the most recent recorded recall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_accessed_at_ms: Option<i64>,
    /// Optional ACT-R importance scalar (`>= 0.0`, e.g. `0.0..=1.0`) boosting effective half-life.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
}

impl Document {
    /// Returns true if the document is still alive (not expired) at `now_ms`.
    #[inline]
    pub fn is_alive(&self, now_ms: i64) -> bool {
        self.expires_at_ms.is_none_or(|exp| exp > now_ms)
    }

    /// Returns true if the document's event-time validity interval matches `scope` evaluated at `now_ms`.
    #[inline]
    pub fn is_valid_in(&self, scope: ValidityScope, now_ms: i64) -> bool {
        match scope.eval_at_ms(now_ms) {
            None => true,
            Some(at_ms) => is_valid_at(self.valid_from_ms, self.valid_until_ms, at_ms),
        }
    }

    /// Combined TTL liveness + bi-temporal validity check.
    #[inline]
    pub fn is_alive_and_valid(&self, scope: ValidityScope, now_ms: i64) -> bool {
        self.is_alive(now_ms) && self.is_valid_in(scope, now_ms)
    }

    /// Returns true if this document carries any bi-temporal fields.
    #[inline]
    pub fn has_bitemporal_fields(&self) -> bool {
        self.valid_from_ms.is_some()
            || self.valid_until_ms.is_some()
            || self.superseded_by.is_some()
    }

    /// Returns true if this document carries any ACT-R reinforcement fields.
    #[inline]
    pub fn has_actr_fields(&self) -> bool {
        self.access_count > 0 || self.last_accessed_at_ms.is_some() || self.importance.is_some()
    }
}

#[inline]
fn default_edge_weight() -> f32 {
    1.0
}

#[inline]
fn default_graph_hops() -> u8 {
    1
}

#[inline]
fn default_graph_hop_decay() -> f32 {
    0.6
}

#[inline]
fn default_graph_max_expanded_docs() -> usize {
    64
}

#[inline]
fn default_graph_weight() -> f32 {
    1.0
}

#[inline]
fn default_named_vec_weight() -> f32 {
    1.0
}

/// Directed, weighted, bi-temporal knowledge-graph edge stored in `edges.kcol` (`KEDG v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeRecord {
    pub id: String,
    pub src: String,
    pub rel: String,
    pub dst: String,
    /// Optional supporting memory document ID linked to this edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_id: Option<String>,
    /// Positive edge strength (`default = 1.0`, finite and `>= 0.0`).
    #[serde(default = "default_edge_weight")]
    pub weight: f32,
    /// Inclusive event-time validity start (`None` = `-inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    /// Exclusive event-time validity end (`None` = `+inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    #[serde(default)]
    pub created_at_ms: i64,
    #[serde(default)]
    pub updated_at_ms: i64,
}

impl Default for EdgeRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            src: String::new(),
            rel: String::new(),
            dst: String::new(),
            doc_id: None,
            weight: 1.0,
            valid_from_ms: None,
            valid_until_ms: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }
}

impl EdgeRecord {
    #[inline]
    pub fn is_valid_in(&self, scope: ValidityScope, now_ms: i64) -> bool {
        match scope.eval_at_ms(now_ms) {
            None => true,
            Some(at_ms) => is_valid_at(self.valid_from_ms, self.valid_until_ms, at_ms),
        }
    }

    #[inline]
    pub fn has_bitemporal_fields(&self) -> bool {
        self.valid_from_ms.is_some() || self.valid_until_ms.is_some()
    }
}

/// Traversal direction for 1–2 hop embedded CSR graph expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphDirection {
    Outgoing,
    Incoming,
    #[default]
    Both,
}

/// Bi-temporal 1–2 hop graph expansion options fused into Tri-Branch Score-Calibrated RRF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphQueryOptions {
    /// Explicit starting entities for 1–2 hop CSR traversal.
    #[serde(default)]
    pub seed_entities: Vec<String>,
    /// Optional relation whitelist (empty = traverse all relations).
    #[serde(default)]
    pub relations: Vec<String>,
    /// Traversal direction (`outgoing`, `incoming`, `both`; default `both`).
    #[serde(default)]
    pub direction: GraphDirection,
    /// Number of hops (`1` or `2`; clamped to `1..=2`, default `1`).
    #[serde(default = "default_graph_hops")]
    pub hops: u8,
    /// Per-hop multiplicative decay (`0.0..=1.0`, default `0.6`).
    #[serde(default = "default_graph_hop_decay")]
    pub hop_decay: f32,
    /// Max expanded document IDs (`<= MAX_GRAPH_EXPANDED_DOCS = 256`, default `64`).
    #[serde(default = "default_graph_max_expanded_docs")]
    pub max_expanded_docs: usize,
    /// Graph branch weight in Tri-Branch Score-Calibrated RRF (default `1.0`).
    #[serde(default = "default_graph_weight")]
    pub weight: f32,
    /// Minimum edge weight threshold (`default = 0.0`).
    #[serde(default)]
    pub min_weight: f32,
    /// When `true`, also seeds traversal from top BM25/Vector hit `doc_id`s and `seed_entity_field`.
    #[serde(default)]
    pub seed_from_hits: bool,
    /// Optional attribute key on hit docs containing entity names (`String` or `StringList`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_entity_field: Option<String>,
}

impl Default for GraphQueryOptions {
    fn default() -> Self {
        Self {
            seed_entities: Vec::new(),
            relations: Vec::new(),
            direction: GraphDirection::Both,
            hops: 1,
            hop_decay: 0.6,
            max_expanded_docs: 64,
            weight: 1.0,
            min_weight: 0.0,
            seed_from_hits: false,
            seed_entity_field: None,
        }
    }
}

impl GraphQueryOptions {
    #[inline]
    pub fn clamped_hops(&self) -> u8 {
        self.hops.clamp(1, 2)
    }

    #[inline]
    pub fn clamped_max_expanded_docs(&self) -> usize {
        self.max_expanded_docs.clamp(1, MAX_GRAPH_EXPANDED_DOCS)
    }
}

/// Ranked hit produced by 1–2 hop embedded CSR graph expansion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphHit {
    pub doc_id: String,
    pub score: f32,
    #[serde(default)]
    pub hops: u8,
}

/// Single named vector space query branch inside `QueryRequest::multi_vectors`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedVectorQuery {
    pub name: String,
    pub vector: Vec<f32>,
    #[serde(default = "default_named_vec_weight")]
    pub weight: f32,
}

impl NamedVectorQuery {
    pub fn new(name: impl Into<String>, vector: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            vector,
            weight: 1.0,
        }
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
}

/// Per-space vector count and dimension recorded inside `SegmentMeta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedVectorSpaceMeta {
    pub vector_count: usize,
    pub vector_dim: usize,
}

/// TTL mutation policy for partial document patches (`KallimaEngine::patch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode", content = "secs")]
pub enum PatchTtl {
    /// Preserve the existing `expires_at_ms` unchanged.
    #[default]
    Keep,
    /// Clear TTL so the document never expires (`expires_at_ms = None`).
    Clear,
    /// Set a new TTL relative to the patch timestamp (`written_at_ms + secs * 1000`).
    SetSecs(u64),
}

/// Vector-preserving partial update payload for `KallimaEngine::patch`.
/// Updates selected attributes, optional text, optional TTL, and optional bi-temporal / ACT-R fields
/// without re-sending or losing the vector.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchDoc {
    pub id: String,
    /// Optional replacement text (`None` keeps existing `doc.text`).
    #[serde(default)]
    pub text: Option<String>,
    /// Attributes to insert or overwrite.
    #[serde(default)]
    pub set_attributes: BTreeMap<String, AttrValue>,
    /// Attribute keys to remove.
    #[serde(default)]
    pub unset_attributes: Vec<String>,
    /// TTL update policy (`Keep` by default).
    #[serde(default)]
    pub ttl: PatchTtl,
    /// Optional replacement `valid_from_ms` (`None` keeps existing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from_ms: Option<i64>,
    /// Optional replacement `valid_until_ms` (`None` keeps existing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until_ms: Option<i64>,
    /// Optional replacement ACT-R `importance` (`None` keeps existing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<f32>,
}

impl PatchDoc {
    /// Single source of truth for applying a partial patch onto an existing live `Document`
    /// across Hot `DeltaOverlay`, Cold WAL replay, Compaction, and reference-oracle tests.
    pub fn apply_to(&self, doc: &mut Document, written_at_ms: i64) {
        if let Some(ref new_text) = self.text {
            doc.text = Some(new_text.clone());
        }
        for key in &self.unset_attributes {
            doc.attributes.remove(key);
        }
        for (k, v) in &self.set_attributes {
            doc.attributes.insert(k.clone(), v.clone());
        }
        match self.ttl {
            PatchTtl::Keep => {}
            PatchTtl::Clear => {
                doc.expires_at_ms = None;
            }
            PatchTtl::SetSecs(secs) => {
                doc.expires_at_ms =
                    Some(written_at_ms.saturating_add((secs as i64).saturating_mul(1000)));
            }
        }
        if let Some(vf) = self.valid_from_ms {
            doc.valid_from_ms = Some(vf);
        }
        if let Some(vu) = self.valid_until_ms {
            doc.valid_until_ms = Some(vu);
        }
        if let Some(imp) = self.importance {
            doc.importance = Some(imp);
        }
        doc.updated_at_ms = written_at_ms;
    }
}

/// Lightweight input record for VectorBackend builds (decoupled from full text/attributes).
#[derive(Debug, Clone)]
pub struct VectorRecord {
    pub doc_id: String,
    pub vector: Vec<f32>,
}

/// Supported vector similarity / distance metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    Cosine,
    Dot,
    L2,
}

/// Matching mode for full-text BM25 retrieval (`FullTextOptions::mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextMatchMode {
    /// Bag-of-words OR BM25 (default).
    #[default]
    Standard,
    /// Positional phrase match allowing up to `slop` intervening terms / transpositions.
    Phrase {
        #[serde(default)]
        slop: u32,
    },
    /// Prefix match over indexed terms (e.g. `"ser"` matches `"serverless"`).
    Prefix,
    /// Typo-tolerant fuzzy match (Damerau-Levenshtein edit distance `<= distance.min(2)`).
    Fuzzy {
        #[serde(default = "default_fuzziness")]
        distance: u8,
    },
}

fn default_fuzziness() -> u8 {
    1
}

fn default_snippet_max_chars() -> usize {
    160
}

/// Advanced full-text search options attached to `QueryRequest` (all fields serde-defaulted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullTextOptions {
    #[serde(default)]
    pub mode: TextMatchMode,
    /// Optional per-attribute BM25 boosts (e.g. `{"title": 3.0, "summary": 1.5}`).
    /// `doc.text` has implicit weight `1.0` unless explicitly overridden via `"text"`.
    #[serde(default)]
    pub field_boosts: BTreeMap<String, f32>,
    /// Return a UTF-8 safe highlighted match snippet (`<em>...</em>`) in `ScoredDoc.snippet`.
    #[serde(default)]
    pub include_snippets: bool,
    /// Maximum Unicode character length of the returned snippet fragment (default: 160).
    #[serde(default = "default_snippet_max_chars")]
    pub snippet_max_chars: usize,
}

impl Default for FullTextOptions {
    fn default() -> Self {
        Self {
            mode: TextMatchMode::Standard,
            field_boosts: BTreeMap::new(),
            include_snippets: false,
            snippet_max_chars: default_snippet_max_chars(),
        }
    }
}

/// Scalar and multi-tag filter expression evaluated together with the mandatory TTL gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    Eq {
        field: String,
        value: AttrValue,
    },
    Ne {
        field: String,
        value: AttrValue,
    },
    Gt {
        field: String,
        value: AttrValue,
    },
    Gte {
        field: String,
        value: AttrValue,
    },
    Lt {
        field: String,
        value: AttrValue,
    },
    Lte {
        field: String,
        value: AttrValue,
    },
    In {
        field: String,
        values: Vec<AttrValue>,
    },
    /// True when `field` is present in `attributes` (any type).
    Exists {
        field: String,
    },
    /// True when `field` is absent from `attributes`.
    IsNull {
        field: String,
    },
    /// True when `field` is a `String` starting with `prefix`, or a `StringList` with any element starting with `prefix`.
    Prefix {
        field: String,
        prefix: String,
    },
    /// True when `field` is a `String` matching Rust `regex::Regex`, or a `StringList` with any matching element.
    Regex {
        field: String,
        pattern: String,
    },
    /// True when `field` is an `AttrValue::StringList` containing `value`.
    Contains {
        field: String,
        value: String,
    },
    /// True when `field` is an `AttrValue::StringList` containing at least one of `values`.
    ContainsAny {
        field: String,
        values: Vec<String>,
    },
    /// True when `field` is an `AttrValue::StringList` containing every element of `values` (non-empty).
    ContainsAll {
        field: String,
        values: Vec<String>,
    },
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    /// Validates any dynamic predicates (e.g. `Filter::Regex` syntax) before query execution.
    pub fn validate(&self) -> Result<()> {
        match self {
            Filter::Regex { pattern, .. } => {
                let _ = compile_cached_regex(pattern)?;
                Ok(())
            }
            Filter::And(clauses) | Filter::Or(clauses) => {
                for c in clauses {
                    c.validate()?;
                }
                Ok(())
            }
            Filter::Not(inner) => inner.validate(),
            _ => Ok(()),
        }
    }

    /// Collects all attribute field names referenced by this [`Filter`] tree.
    pub fn referenced_fields<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Filter::Eq { field, .. }
            | Filter::Ne { field, .. }
            | Filter::Gt { field, .. }
            | Filter::Gte { field, .. }
            | Filter::Lt { field, .. }
            | Filter::Lte { field, .. }
            | Filter::In { field, .. }
            | Filter::Exists { field }
            | Filter::IsNull { field }
            | Filter::Prefix { field, .. }
            | Filter::Regex { field, .. }
            | Filter::Contains { field, .. }
            | Filter::ContainsAny { field, .. }
            | Filter::ContainsAll { field, .. } => out.push(field.as_str()),
            Filter::And(clauses) | Filter::Or(clauses) => {
                for c in clauses {
                    c.referenced_fields(out);
                }
            }
            Filter::Not(inner) => inner.referenced_fields(out),
        }
    }

    /// Reference evaluator against an in-memory attribute map (single source of truth).
    pub fn matches_attrs(&self, attrs: &BTreeMap<String, AttrValue>) -> bool {
        match self {
            Filter::Eq { field, value } => attrs.get(field).is_some_and(|v| attr_eq(v, value)),
            Filter::Ne { field, value } => attrs.get(field).is_some_and(|v| !attr_eq(v, value)),
            Filter::Gt { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_gt()),
            Filter::Gte { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_ge()),
            Filter::Lt { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_lt()),
            Filter::Lte { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_le()),
            Filter::In { field, values } => attrs
                .get(field)
                .is_some_and(|v| values.iter().any(|cand| attr_eq(v, cand))),
            Filter::Exists { field } => attrs.contains_key(field),
            Filter::IsNull { field } => !attrs.contains_key(field),
            Filter::Prefix { field, prefix } => match attrs.get(field) {
                Some(AttrValue::String(s)) => s.starts_with(prefix),
                Some(AttrValue::StringList(items)) => items.iter().any(|x| x.starts_with(prefix)),
                _ => false,
            },
            Filter::Regex { field, pattern } => {
                let Ok(re) = compile_cached_regex(pattern) else {
                    return false;
                };
                match attrs.get(field) {
                    Some(AttrValue::String(s)) => re.is_match(s),
                    Some(AttrValue::StringList(items)) => items.iter().any(|x| re.is_match(x)),
                    _ => false,
                }
            }
            Filter::Contains { field, value } => match attrs.get(field) {
                Some(AttrValue::StringList(items)) => items.iter().any(|x| x == value),
                _ => false,
            },
            Filter::ContainsAny { field, values } => {
                if values.is_empty() {
                    return false;
                }
                match attrs.get(field) {
                    Some(AttrValue::StringList(items)) => values
                        .iter()
                        .any(|target| items.iter().any(|x| x == target)),
                    _ => false,
                }
            }
            Filter::ContainsAll { field, values } => {
                if values.is_empty() {
                    return false;
                }
                match attrs.get(field) {
                    Some(AttrValue::StringList(items)) => values
                        .iter()
                        .all(|target| items.iter().any(|x| x == target)),
                    _ => false,
                }
            }
            Filter::And(clauses) => clauses.iter().all(|c| c.matches_attrs(attrs)),
            Filter::Or(clauses) => clauses.iter().any(|c| c.matches_attrs(attrs)),
            Filter::Not(inner) => !inner.matches_attrs(attrs),
        }
    }

    pub fn matches_doc(&self, doc: &Document, now_ms: i64) -> bool {
        doc.is_alive(now_ms) && self.matches_attrs(&doc.attributes)
    }
}

fn attr_eq(a: &AttrValue, b: &AttrValue) -> bool {
    match (a, b) {
        (AttrValue::Bool(x), AttrValue::Bool(y)) => x == y,
        (AttrValue::String(x), AttrValue::String(y)) => x == y,
        (AttrValue::StringList(x), AttrValue::StringList(y)) => x == y,
        (AttrValue::I64(x), AttrValue::I64(y)) => x == y,
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= f64::EPSILON,
            _ => false,
        },
    }
}

fn attr_cmp(a: &AttrValue, b: &AttrValue) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (AttrValue::I64(x), AttrValue::I64(y)) => Some(x.cmp(y)),
        (AttrValue::String(x), AttrValue::String(y)) => Some(x.cmp(y)),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.partial_cmp(&y),
            _ => None,
        },
    }
}

/// Ranked hit from a FullTextReader.
#[derive(Debug, Clone, PartialEq)]
pub struct TextHit {
    pub doc_id: String,
    pub score: f32,
}

/// Ranked hit from a VectorReader. Higher score is always better.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorHit {
    pub doc_id: String,
    pub score: f32,
}

/// Built-in tokenizer registry IDs (recorded in `SegmentMeta.tokenizer_id` for zero-downtime migration).
pub const TOKENIZER_BILINGUAL_BIGRAM: &str = "bilingual-bigram-v1";
pub const TOKENIZER_BILINGUAL_BIGRAM_V2: &str = "bilingual-bigram-v2";
pub const TOKENIZER_EN_STEM_V2: &str = "en-stem-v2";
pub const TOKENIZER_EN_STEM: &str = "en-stem-v1";
pub const TOKENIZER_JIEBA: &str = "jieba-v1";
pub const DEFAULT_TOKENIZER_ID: &str = TOKENIZER_BILINGUAL_BIGRAM;

pub fn default_tokenizer_id() -> String {
    DEFAULT_TOKENIZER_ID.to_string()
}

/// Validates that `tokenizer_id` is supported by the compiled binary.
pub fn validate_tokenizer_id(tokenizer_id: &str) -> Result<()> {
    match tokenizer_id {
        TOKENIZER_BILINGUAL_BIGRAM
        | TOKENIZER_EN_STEM
        | TOKENIZER_BILINGUAL_BIGRAM_V2
        | TOKENIZER_EN_STEM_V2 => Ok(()),
        TOKENIZER_JIEBA => {
            #[cfg(feature = "tokenizer-jieba")]
            {
                Ok(())
            }
            #[cfg(not(feature = "tokenizer-jieba"))]
            {
                Err(KallimaError::UnsupportedEngine(
                    "jieba-v1 (compile with cargo feature 'tokenizer-jieba')".into(),
                ))
            }
        }
        other => {
            let hint = crate::error::format_did_you_mean(
                other,
                [
                    TOKENIZER_BILINGUAL_BIGRAM,
                    TOKENIZER_BILINGUAL_BIGRAM_V2,
                    TOKENIZER_EN_STEM,
                    TOKENIZER_EN_STEM_V2,
                    TOKENIZER_JIEBA,
                ],
            );
            Err(KallimaError::UnsupportedEngine(format!(
                "tokenizer '{other}'{hint}"
            )))
        }
    }
}

/// Tokenizes `input` using the specified registered tokenizer ID.
pub fn tokenize_with(tokenizer_id: &str, input: &str) -> Vec<String> {
    match tokenizer_id {
        TOKENIZER_BILINGUAL_BIGRAM_V2 => tokenize_v2(input, false),
        TOKENIZER_EN_STEM_V2 => tokenize_v2(input, true),
        TOKENIZER_EN_STEM => tokenize_en_stem(input),
        TOKENIZER_JIEBA => tokenize_jieba_or_fallback(input),
        _ => tokenize_bilingual(input),
    }
}

/// Snowball English (Porter2), shared by the indexer and the highlighter.
/// Leave identifiers, numbers and CJK terms untouched.
pub(crate) fn stem_en_v2(word: &str) -> String {
    static STEMMER: OnceLock<rust_stemmers::Stemmer> = OnceLock::new();
    if !word.bytes().all(|b| b.is_ascii_alphabetic()) {
        return word.to_owned();
    }
    STEMMER
        .get_or_init(|| rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::English))
        .stem(word)
        .into_owned()
}

/// A stop character can be part of a name or a compound. Preserve every
/// adjacent pair in a continuous CJK span, never crossing punctuation or
/// ASCII. Emit a singleton only for an isolated character. English-only
/// stopword input keeps the historical fallback, with "not" always indexed.
fn tokenize_v2(input: &str, stem: bool) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut fallback = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            let mut word = String::from(ch.to_ascii_lowercase());
            while let Some(c) = chars.next_if(|c| c.is_ascii_alphanumeric() || *c == '_') {
                word.push(c.to_ascii_lowercase());
            }
            if word != "not" && is_en_stopword(&word) {
                if tokens.is_empty() {
                    fallback.push(word);
                }
            } else {
                tokens.push(word);
            }
        } else if is_cjk(ch) {
            let mut prev = ch;
            let start = tokens.len();
            while let Some(c) = chars.next_if(|c| is_cjk(*c)) {
                let mut pair = String::with_capacity(8);
                pair.push(prev);
                pair.push(c);
                tokens.push(pair);
                prev = c;
            }
            if tokens.len() == start {
                tokens.push(ch.to_string());
            }
        }
    }
    if tokens.is_empty() {
        tokens = fallback;
    }
    if stem {
        for token in &mut tokens {
            if token.is_ascii() {
                *token = stem_en_v2(token);
            }
        }
    }
    tokens
}

#[cfg(feature = "tokenizer-jieba")]
fn global_jieba() -> &'static jieba_rs::Jieba {
    static JIEBA: OnceLock<jieba_rs::Jieba> = OnceLock::new();
    JIEBA.get_or_init(jieba_rs::Jieba::new)
}

fn tokenize_jieba_or_fallback(input: &str) -> Vec<String> {
    #[cfg(feature = "tokenizer-jieba")]
    {
        let jieba = global_jieba();
        let mut raw = Vec::new();
        let mut filtered = Vec::new();
        let mut ascii_buf = String::new();
        let mut cjk_buf = String::new();

        let flush_ascii = |buf: &mut String, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
            if !buf.is_empty() {
                let tok = std::mem::take(buf);
                if !is_en_stopword(&tok) {
                    filtered.push(tok.clone());
                }
                raw.push(tok);
            }
        };
        let flush_cjk = |buf: &mut String, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
            if buf.is_empty() {
                return;
            }
            let text = std::mem::take(buf);
            for tok in jieba.cut(&text, true) {
                let word = tok.word;
                if word.is_empty() {
                    continue;
                }
                let mut chars = word.chars();
                let is_single_stop = matches!(
                    (chars.next(), chars.next()),
                    (Some(c), None) if is_cjk_stopchar(c)
                );
                let owned = word.to_string();
                if !is_single_stop {
                    filtered.push(owned.clone());
                }
                raw.push(owned);
            }
        };

        for ch in input.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                flush_cjk(&mut cjk_buf, &mut raw, &mut filtered);
                ascii_buf.push(ch.to_ascii_lowercase());
            } else if is_cjk(ch) {
                flush_ascii(&mut ascii_buf, &mut raw, &mut filtered);
                cjk_buf.push(ch);
            } else {
                flush_ascii(&mut ascii_buf, &mut raw, &mut filtered);
                flush_cjk(&mut cjk_buf, &mut raw, &mut filtered);
            }
        }
        flush_ascii(&mut ascii_buf, &mut raw, &mut filtered);
        flush_cjk(&mut cjk_buf, &mut raw, &mut filtered);

        if filtered.is_empty() {
            raw
        } else {
            filtered
        }
    }
    #[cfg(not(feature = "tokenizer-jieba"))]
    {
        tokenize_bilingual(input)
    }
}

/// Lightweight ASCII suffix stemmer applied on top of `tokenize_bilingual` (`"en-stem-v1"`).
fn tokenize_en_stem(input: &str) -> Vec<String> {
    tokenize_bilingual(input)
        .into_iter()
        .map(|tok| {
            if tok.is_ascii() && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
                stem_en_ascii(&tok)
            } else {
                tok
            }
        })
        .collect()
}

/// Lightweight, deterministic ASCII English suffix stemmer (zero external crates).
pub fn stem_en_ascii(word: &str) -> String {
    let mut s = word.to_string();
    if s.len() <= 3 {
        return s;
    }
    // Step 1: Plurals
    if s.len() > 4 && s.ends_with("ies") {
        s.truncate(s.len() - 3);
        s.push('y');
    } else if s.len() > 4
        && (s.ends_with("sses")
            || s.ends_with("shes")
            || s.ends_with("ches")
            || s.ends_with("xes")
            || s.ends_with("zes"))
    {
        s.truncate(s.len() - 2);
    } else if s.len() > 3
        && s.ends_with('s')
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
    {
        s.pop();
    }

    // Step 2: Common verb / adverb / noun suffixes
    if s.len() > 5 && s.ends_with("ing") {
        s.truncate(s.len() - 3);
        dedup_trailing_consonant(&mut s);
    } else if s.len() > 4 && s.ends_with("ed") {
        s.truncate(s.len() - 2);
        dedup_trailing_consonant(&mut s);
    } else if s.len() > 4 && s.ends_with("ly") {
        s.truncate(s.len() - 2);
    } else if s.len() > 6 && (s.ends_with("ment") || s.ends_with("ness")) {
        s.truncate(s.len() - 4);
    }
    s
}

fn dedup_trailing_consonant(s: &mut String) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len >= 3 {
        let last = bytes[len - 1];
        let prev = bytes[len - 2];
        if last == prev && !matches!(last, b'a' | b'e' | b'i' | b'o' | b'u' | b'l' | b's' | b'z') {
            s.pop();
        }
    }
}

/// Optimal String Alignment (Damerau-Levenshtein with adjacent transpositions = cost 1),
/// returning `Some(dist)` iff `dist <= max_dist`. Operates on Unicode scalar values.
pub fn damerau_levenshtein_bounded(a: &str, b: &str, max_dist: usize) -> Option<usize> {
    if a == b {
        return Some(0);
    }
    if max_dist == 0 {
        return None;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if m.abs_diff(n) > max_dist {
        return None;
    }
    if m == 0 {
        return (n <= max_dist).then_some(n);
    }
    if n == 0 {
        return (m <= max_dist).then_some(m);
    }

    let mut prev2 = vec![0usize; n + 1];
    let mut prev1: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for i in 1..=m {
        curr[0] = i;
        let mut row_min = curr[0];
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            let mut val = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && ac[i - 1] == bc[j - 2] && ac[i - 2] == bc[j - 1] {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
            if val < row_min {
                row_min = val;
            }
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    let dist = prev1[n];
    (dist <= max_dist).then_some(dist)
}

/// Lightweight bilingual tokenizer shared across delta/SQLite/Tantivy adapters:
/// - Splits ASCII alphanumeric words (lowercased)
/// - Emits CJK bigrams and non-stopword unigrams so Chinese/Japanese/Korean phrases work
///   without bundling large external dictionaries, while suppressing stopword noise in hybrid RRF.
pub fn tokenize_bilingual(input: &str) -> Vec<String> {
    let mut raw_tokens = Vec::new();
    let mut filtered_tokens = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
        if !buf.is_empty() {
            let tok = std::mem::take(buf);
            if !is_en_stopword(&tok) {
                filtered.push(tok.clone());
            }
            raw.push(tok);
        }
    };
    let flush_cjk = |run: &mut Vec<char>, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        // Fallback `raw` retains full unigrams + bigrams if input consists solely of stopchars.
        for &ch in run.iter() {
            raw.push(ch.to_string());
        }
        for w in run.windows(2) {
            let mut bg = String::with_capacity(8);
            bg.push(w[0]);
            bg.push(w[1]);
            raw.push(bg);
        }

        // Partition around CJK stopchars into content spans:
        // - 1-char content span (e.g. "猫" in "我的猫") emits a unigram
        // - >=2-char content span emits overlapping bigrams ONLY, eliminating noisy single-char collisions
        let mut span_start: Option<usize> = None;
        for idx in 0..=run.len() {
            let is_content = idx < run.len() && !is_cjk_stopchar(run[idx]);
            match (span_start, is_content) {
                (None, true) => span_start = Some(idx),
                (Some(s), false) => {
                    let sub = &run[s..idx];
                    if sub.len() == 1 {
                        filtered.push(sub[0].to_string());
                    } else {
                        for w in sub.windows(2) {
                            let mut bigram = String::with_capacity(8);
                            bigram.push(w[0]);
                            bigram.push(w[1]);
                            filtered.push(bigram);
                        }
                    }
                    span_start = None;
                }
                _ => {}
            }
        }
        run.clear();
    };

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
            flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
    flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);

    if filtered_tokens.is_empty() {
        raw_tokens
    } else {
        filtered_tokens
    }
}

#[inline]
fn is_en_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "a"
            | "an"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "to"
            | "of"
            | "in"
            | "on"
            | "for"
            | "at"
            | "by"
            | "with"
            | "and"
            | "or"
            | "as"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "what"
            | "when"
            | "where"
            | "why"
            | "how"
            | "who"
            | "which"
            | "does"
            | "do"
            | "did"
            | "can"
            | "will"
            | "would"
            | "should"
            | "could"
            | "has"
            | "have"
            | "had"
            | "not"
            | "from"
            | "into"
            | "about"
    )
}

#[inline]
fn is_cjk_stopchar(ch: char) -> bool {
    matches!(
        ch,
        '的' | '了'
            | '在'
            | '是'
            | '和'
            | '与'
            | '或'
            | '有'
            | '吗'
            | '呢'
            | '啊'
            | '吧'
            | '着'
            | '过'
            | '什'
            | '么'
            | '哪'
            | '些'
            | '这'
            | '那'
            | '个'
            | '为'
            | '对'
            | '把'
            | '被'
            | '给'
            | '让'
            | '从'
            | '到'
            | '中'
            | '上'
            | '下'
            | '不'
            | '也'
            | '都'
            | '就'
            | '而'
            | '及'
            | '以'
            | '之'
            | '于'
            | '要'
            | '会'
            | '能'
            | '可'
            | '并'
            | '将'
            | '已'
            | '如'
            | '何'
            | '请'
            | '问'
    )
}

#[inline]
pub fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0xF900..=0xFAFF
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

/// Analytical break-even row count below which direct row scoring (`ScalarIndexDirectRowRange`)
/// beats IVF/RaBitQ partition probing (`PartitionBloomPrunedVectorScan`).
///
/// Placed in Layer 0 (pure math, zero external deps) so Layer 2 (`ivf-rabitq`), Layer 3
/// (`LazyRabitqHandle`), and Layer 4 (`PhysicalPlanner`) share a single cost-guided source of truth
/// instead of scattered hardcoded `<= 256` / `<= 512` magic constants.
#[inline]
pub fn cost_guided_direct_row_cutoff(
    total_rows: usize,
    vector_dim: usize,
    nlist: usize,
    is_cold: bool,
) -> usize {
    if total_rows == 0 {
        return 0;
    }
    let dim = vector_dim.max(64) as f64;
    let parts = nlist.max(1) as f64;
    let avg_part_rows = (total_rows as f64) / parts;
    let nprobe = ((parts / 12.0).round() as usize).clamp(4, 16) as f64;

    if is_cold {
        let per_row_cost = 0.65 + (dim / 768.0) * 0.25;
        let partition_scan_cost = nprobe * (16.0 + avg_part_rows * 0.018 * (dim / 768.0));
        let breakeven = (partition_scan_cost / per_row_cost).round() as usize;
        breakeven.clamp(128, 512).min(total_rows)
    } else {
        let per_row_cost = 0.45 + (dim / 768.0) * 0.18;
        let partition_scan_cost = nprobe * (18.0 + avg_part_rows * 0.065 * (dim / 768.0));
        let breakeven = (partition_scan_cost / per_row_cost).round() as usize;
        breakeven.clamp(256, 1024).min(total_rows)
    }
}
