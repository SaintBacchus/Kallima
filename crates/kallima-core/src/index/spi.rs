use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{KallimaError, Result};
use crate::schema::{ColumnCatalog, NamespaceSchema};
use crate::types::{
    DistanceMetric, Document, Filter, FullTextOptions, TextHit, VectorHit, VectorRecord,
};

/// Optional staging allowance supplied by a compacting caller. Each reserve
/// call admits additional bytes against the same directory reservation.
/// Older path-only plugins use the caller's estimate as a compatibility hint.
#[derive(Clone)]
pub struct BuildDiskBudget {
    pub reserve: Arc<dyn Fn(u64) -> Result<()> + Send + Sync>,
    pub fallback_bytes: u64,
}

/// Resource budget passed to `FullTextBackend::build` and `VectorBackend::build`.
/// Keeps index building strictly bounded on 2C2G hosts.
#[derive(Debug, Clone, Copy)]
pub struct BuildBudget {
    /// Maximum writer heap budget in bytes (default: 15 MiB for 2C2G safety).
    pub writer_memory_bytes: usize,
    /// Maximum worker threads during build (default: 1 for 2C2G safety).
    pub num_threads: usize,
}

impl Default for BuildBudget {
    fn default() -> Self {
        Self {
            writer_memory_bytes: 15 * 1024 * 1024,
            num_threads: 1,
        }
    }
}

impl BuildBudget {
    /// The configured background pool and the CPU quota are aggregate limits.
    /// Reserve room for every permitted compaction, even if only one is active
    /// when the first job starts. Backends never launch nested parallel stages.
    pub(crate) fn per_build(self, concurrent: usize) -> Self {
        if self.num_threads <= 1 {
            return self.with_cpu_limit(1, concurrent);
        }
        let limits = crate::runtime::detect_container_limits();
        let cpus = limits.cgroup_cpu_cores.map_or(limits.effective_cpus, |n| {
            limits.effective_cpus.min(n.floor() as usize)
        });
        self.with_cpu_limit(cpus, concurrent)
    }

    fn with_cpu_limit(mut self, cpus: usize, concurrent: usize) -> Self {
        self.num_threads = (self.num_threads.min(cpus) / concurrent.max(1)).clamp(1, 32);
        self
    }
}

/// Self-describing metadata returned after building an index artifact.
#[derive(Debug, Clone)]
pub struct IndexArtifact {
    pub engine_id: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub doc_count: usize,
}

/// Result of evaluating a scalar filter + TTL gate in a FullTextReader.
#[derive(Debug, Clone)]
pub enum DocFilterSet {
    /// Every document in the segment passes (no scalar filter and no expired docs).
    All,
    /// Only documents whose ID is in this allow-set pass.
    Allow(HashSet<String>),
}

/// Predicate interface passed into `VectorReader::search` for pre-filtering.
pub trait DocIdPredicate: Send + Sync {
    fn allows(&self, doc_id: &str) -> bool;

    /// Optional exact allow-set hint so vector engines (e.g., IVF/Flat) can fast-path
    /// ultra-selective filters (e.g., <= 1% selectivity).
    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        None
    }
}

impl DocIdPredicate for DocFilterSet {
    #[inline]
    fn allows(&self, doc_id: &str) -> bool {
        match self {
            DocFilterSet::All => true,
            DocFilterSet::Allow(set) => set.contains(doc_id),
        }
    }

    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        match self {
            DocFilterSet::All => None,
            DocFilterSet::Allow(set) => Some(set),
        }
    }
}

impl DocIdPredicate for HashSet<String> {
    #[inline]
    fn allows(&self, doc_id: &str) -> bool {
        self.contains(doc_id)
    }

    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        Some(self)
    }
}

/// Layer 2 SPI: Factory for building and opening a pluggable Full-Text + Scalar Filter engine.
/// Separating `Backend` (build/open) from `Reader` (lightweight read-only handle) ensures
/// write-time index buffers are NEVER kept resident for hot or dormant namespaces.
pub trait FullTextBackend: Send + Sync {
    fn engine_id(&self) -> &'static str;

    /// Account for a backend allocator floor even when the configured
    /// single-writer hint is lower. Never scale it by the number of lanes.
    fn min_writer_memory_bytes(&self) -> usize {
        0
    }

    fn build(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact>;

    /// Builds an index using a specific registered tokenizer ID (defaults to `build`).
    fn build_with_tokenizer(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
    ) -> Result<IndexArtifact> {
        require_default_tokenizer(self.engine_id(), tokenizer_id)?;
        self.build(docs, output_path, budget)
    }

    /// Streaming variant of [`FullTextBackend::build_with_tokenizer`] consuming documents one by one
    /// (e.g., straight from `KcolReader::open_sequential`) so callers can release bulk `Vec<Document>`
    /// memory before full-text indexing runs on 2C2G hosts.
    fn build_streaming_with_tokenizer(
        &self,
        doc_count_hint: usize,
        docs_iter: &mut dyn Iterator<Item = Result<Document>>,
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
    ) -> Result<IndexArtifact> {
        let mut docs = Vec::with_capacity(doc_count_hint);
        for item in docs_iter {
            docs.push(item?);
        }
        self.build_with_tokenizer(&docs, output_path, budget, tokenizer_id)
    }

    /// Compaction can provide a shared disk budget without changing the
    /// public fields or Copy semantics of BuildBudget. Implementations that
    /// can meter their own writers override the estimate-based fallback.
    fn build_streaming_with_disk_budget(
        &self,
        doc_count_hint: usize,
        docs_iter: &mut dyn Iterator<Item = Result<Document>>,
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        (disk.reserve)(disk.fallback_bytes)?;
        self.build_streaming_with_tokenizer(
            doc_count_hint,
            docs_iter,
            output_path,
            budget,
            tokenizer_id,
        )
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>>;

    /// Opens a built artifact using the tokenizer ID recorded in `SegmentMeta` / `SegmentRef`.
    fn open_with_tokenizer(
        &self,
        artifact_path: &Path,
        tokenizer_id: &str,
    ) -> Result<Box<dyn FullTextReader>> {
        require_default_tokenizer(self.engine_id(), tokenizer_id)?;
        self.open(artifact_path)
    }
}

// A plugin using the legacy build/open defaults cannot promise to honor a
// different tokenizer. Only a plugin implementing the versioned SPI may do so.
fn require_default_tokenizer(engine: &str, id: &str) -> Result<()> {
    if id != crate::types::DEFAULT_TOKENIZER_ID {
        return Err(KallimaError::UnsupportedEngine(format!(
            "{engine} does not support tokenizer {id}"
        )));
    }
    Ok(())
}

/// A borrowed primary key and its unscored body term frequencies.
pub type BodyPostingVisitor<'a> = dyn FnMut(&str, &[u32]) -> Result<()> + 'a;

/// Lightweight, thread-safe read-only handle for BM25 and scalar/TTL filtering.
pub trait FullTextReader: Send + Sync {
    fn engine_id(&self) -> &'static str;

    /// Tokenizer recorded in the artifact, also used for hit highlighting.
    fn tokenizer_id(&self) -> Option<&str> {
        None
    }

    /// Whether a body term summary built with this tokenizer can safely rule
    /// out a postings lookup. A caller-supplied fallback is not proof of the
    /// tokenizer used to build the index.
    fn supports_body_summary(&self, _tokenizer_id: &str) -> bool {
        false
    }

    /// Visit each matching physical document once, before visibility filtering.
    /// The caller supplies tokenized terms. Standard OR frequencies follow the
    /// caller's distinct token order, including zeroes. A phrase (with possible
    /// repeated terms) returns a single frequency for the complete phrase.
    fn body_postings(
        &self,
        _tokens: &[String],
        _phrase_slop: Option<u32>,
        _emit: &mut BodyPostingVisitor<'_>,
    ) -> Result<()> {
        Err(KallimaError::UnsupportedManifest(format!(
            "{} does not expose body postings",
            self.engine_id()
        )))
    }

    fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>>;

    /// Advanced BM25 search supporting Phrase/Prefix/Fuzzy modes and multi-field boosts.
    /// Defaults to `search_bm25` for backward compatibility with custom backends.
    fn search_bm25_with_options(
        &self,
        query: &str,
        options: &FullTextOptions,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        let _ = options;
        self.search_bm25(query, filter, now_ms, top_k)
    }

    fn evaluate_filter(&self, filter: Option<&Filter>, now_ms: i64) -> Result<DocFilterSet>;
}

/// Canonical discrete filter tokens + creation timestamp for a single vector slot,
/// passed to [`VectorBackend::build_streaming_with_summaries`] so partitioned vector indexes
/// (e.g. `KRBQ` Flag `1 << 3`) populate per-partition Bloom & time-range summaries during
/// streaming index construction without retaining full `Document` payloads in RAM.
#[derive(Debug, Clone, Default)]
pub struct VectorFilterSummaryRecord {
    pub created_at_ms: i64,
    /// Pre-canonicalized `(field_key, value_tag)` pairs (using immutable physical `#<col_id>`
    /// for catalog columns and raw attribute name for `_overflow` keys).
    pub tokens: Vec<(String, String)>,
}

/// Formats canonical discrete Bloom value tag(s) for an [`crate::types::AttrValue`].
/// Integral `F64` values (e.g. `42.0`) normalize to the same `"i:42"` tag as `I64(42)` so
/// cross-type `I64 <-> F64` equality queries never suffer false negatives.
pub fn canonical_attr_value_tags(val: &crate::types::AttrValue, out: &mut Vec<String>) {
    use crate::types::AttrValue;
    match val {
        AttrValue::Bool(b) => out.push(if *b { "b:1".into() } else { "b:0".into() }),
        AttrValue::I64(i) => out.push(format!("i:{i}")),
        AttrValue::F64(f) => {
            if f.is_finite()
                && f.fract() == 0.0
                && *f >= (i64::MIN as f64)
                && *f <= (i64::MAX as f64)
            {
                out.push(format!("i:{}", *f as i64));
            } else if f.is_finite() {
                let norm = if *f == 0.0 { 0.0f64 } else { *f };
                out.push(format!("f:{:016x}", norm.to_bits()));
            }
        }
        AttrValue::String(s) => out.push(format!("s:{s}")),
        AttrValue::StringList(list) => {
            for item in list {
                out.push(format!("s:{item}"));
            }
        }
    }
}

/// Extracts canonical `(field_key, value_tag)` Bloom tokens + `created_at_ms` from `doc`.
/// Uses immutable physical `#<col_id>` for active catalog columns so online `RENAME COLUMN`
/// retains 100% zero-false-negative Bloom pruning without rebuilding vector indexes.
pub fn extract_doc_filter_summary(
    doc: &Document,
    catalog: Option<&crate::schema::ColumnCatalog>,
) -> VectorFilterSummaryRecord {
    let mut tokens = Vec::with_capacity(doc.attributes.len());
    let mut tags = Vec::new();
    for (field, val) in &doc.attributes {
        tags.clear();
        canonical_attr_value_tags(val, &mut tags);
        if tags.is_empty() {
            continue;
        }
        let field_key = match catalog.and_then(|c| c.active_id_for_name(field)) {
            Some(cid) => format!("#{cid}"),
            None => field.clone(),
        };
        for tag in tags.drain(..) {
            tokens.push((field_key.clone(), tag));
        }
    }
    VectorFilterSummaryRecord {
        created_at_ms: doc.created_at_ms,
        tokens,
    }
}

/// Layer 2 SPI: Factory for building and opening a pluggable Vector engine.
pub trait VectorBackend: Send + Sync {
    fn engine_id(&self) -> &'static str;

    /// A backend with an explicit probe ratio can decline per-query expansion.
    fn supports_adaptive_probes(&self) -> bool {
        false
    }

    /// Optional first-wave probe budget for a Range reader serving RRF.
    /// Backends without partitioned Range access need no override.
    fn fusion_nprobe(&self, _partitions: usize) -> Option<usize> {
        None
    }

    fn build(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact>;

    /// Streaming out-of-core index builder for large namespaces under 2C2G memory budgets.
    /// Backends that do not override this fall back to collecting the stream into `build`.
    fn build_streaming<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
    ) -> Result<IndexArtifact> {
        let mut records = Vec::with_capacity(total_hint);
        for item in stream_factory()? {
            records.push(item?);
        }
        self.build(&records, dim, metric, output_path, budget)
    }

    /// Streaming out-of-core index builder with optional per-slot filter summary callback
    /// (`slot_idx -> VectorFilterSummaryRecord`) for zero-false-negative partition pruning.
    #[allow(clippy::too_many_arguments)]
    fn build_streaming_with_summaries<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
    ) -> Result<IndexArtifact> {
        let _ = summary_for_slot;
        self.build_streaming(total_hint, dim, metric, output_path, budget, stream_factory)
    }

    /// Charge staging space before extending any index or spill file.
    /// Legacy path-only backends get one upfront allowance. They must stay
    /// within it, or override this hook to meter each write. Compaction also
    /// verifies the completed tree before accepting a new artifact.
    #[allow(clippy::too_many_arguments)]
    fn build_streaming_with_disk_budget<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        (disk.reserve)(disk.fallback_bytes)?;
        self.build_streaming_with_summaries(
            total_hint,
            dim,
            metric,
            output_path,
            budget,
            stream_factory,
            summary_for_slot,
        )
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>>;
}

/// Lightweight, thread-safe read-only handle for vector similarity search with pre-filtering.
pub trait VectorReader: Send + Sync {
    /// Exact number of leaf partitions, if exposed by this index.
    fn partition_count(&self) -> Option<usize> {
        None
    }

    fn engine_id(&self) -> &'static str;
    fn dim(&self) -> usize;
    fn metric(&self) -> DistanceMetric;
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<VectorHit>>;

    /// Single, fully visible primary vector branch. Preserve the visibility
    /// predicate and the normal search contract for all other implementations.
    fn search_adaptive(
        &self,
        query: &[f32],
        top_k: usize,
        predicate: &dyn DocIdPredicate,
    ) -> Result<Vec<VectorHit>> {
        self.search(query, top_k, Some(predicate))
    }

    /// Return the descending cosine scores of optional partitions after
    /// the normal prefix, using only the in-memory coarse index. Empty by
    /// default so backends must explicitly support shared probe budgets.
    fn extra_probe_scores(&self, _query: &[f32]) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }

    /// Allow up to max_extra additional probes from the prefix proposed by
    /// extra_probe_scores. Visibility and candidate-shortfall rules still apply.
    fn search_with_extra_probes(
        &self,
        query: &[f32],
        top_k: usize,
        predicate: &dyn DocIdPredicate,
        _max_extra: usize,
    ) -> Result<Vec<VectorHit>> {
        self.search(query, top_k, Some(predicate))
    }

    /// Extra scratch to reserve for this reader before a wider search.
    /// Must be independent of cache residency. Unsupported readers need none.
    fn probe_multiplier_memory(&self, _multiplier: usize, _candidate_k: usize, _gap: u64) -> u64 {
        0
    }

    /// Optional wider primary exact search. Unsupported readers keep their
    /// ordinary Stage 1 budget and always apply the visibility predicate.
    fn search_with_probe_multiplier(
        &self,
        query: &[f32],
        candidate_k: usize,
        predicate: &dyn DocIdPredicate,
        _multiplier: usize,
    ) -> Result<Vec<VectorHit>> {
        self.search(query, vector_stage1_k(candidate_k, true), Some(predicate))
    }

    /// Optional cross-segment planning for the flat two-bit cosine reader.
    /// Return the protected prefix length and at most 48 scores in the
    /// fourth wave, descending by total_cmp then ascending by leaf ID.
    /// Opting in also requires implementing search_with_probe_cap.
    fn global_probe_tail(
        &self,
        _query: &[f32],
        _candidate_k: usize,
    ) -> Result<Option<(usize, Vec<f32>)>> {
        Ok(None)
    }

    /// Apply a planner-selected prefix of the ordinary 4x leaf list,
    /// retaining the original candidate window and visibility predicate.
    fn search_with_probe_cap(
        &self,
        query: &[f32],
        candidate_k: usize,
        predicate: &dyn DocIdPredicate,
        _cap: usize,
    ) -> Result<Vec<VectorHit>> {
        self.search_with_probe_multiplier(query, candidate_k, predicate, 4)
    }

    /// Produce one branch of a multi-branch query before exact rescoring.
    /// Readers with a Range counterpart can match its partition selection.
    /// The predicate remains authoritative, even when summaries are available.
    fn search_for_fusion(
        &self,
        query: &[f32],
        stage1_k: usize,
        _rerank_exact: bool,
        predicate: &dyn DocIdPredicate,
        _filter: Option<(&Filter, &ColumnCatalog, Option<&NamespaceSchema>)>,
    ) -> Result<Vec<VectorHit>> {
        self.search(query, stage1_k, Some(predicate))
    }
}

/// Shared budget for quantized candidates before exact rescoring.
pub(crate) fn vector_stage1_k(candidate_k: usize, rerank_exact: bool) -> usize {
    if rerank_exact {
        candidate_k.saturating_mul(2).max(128)
    } else {
        candidate_k
    }
}

/// Registry enabling zero-downtime backend swaps or custom hand-rolled engine drop-ins.
/// Old segments are opened via the `engine_id` recorded in `seg_meta.json`, while new
/// compactions build with the currently configured default backend.
#[derive(Default)]
pub struct EngineRegistry {
    fulltext: HashMap<String, Arc<dyn FullTextBackend>>,
    vector: HashMap<String, Arc<dyn VectorBackend>>,
}

impl EngineRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_fulltext(&mut self, backend: Arc<dyn FullTextBackend>) {
        self.fulltext
            .insert(backend.engine_id().to_string(), backend);
    }

    pub fn register_vector(&mut self, backend: Arc<dyn VectorBackend>) {
        self.vector.insert(backend.engine_id().to_string(), backend);
    }

    pub fn get_fulltext(&self, engine_id: &str) -> Result<Arc<dyn FullTextBackend>> {
        self.fulltext.get(engine_id).cloned().ok_or_else(|| {
            let hint = crate::error::format_did_you_mean(
                engine_id,
                self.fulltext.keys().map(String::as_str),
            );
            KallimaError::UnsupportedEngine(format!("{engine_id}{hint}"))
        })
    }

    pub fn get_vector(&self, engine_id: &str) -> Result<Arc<dyn VectorBackend>> {
        self.vector.get(engine_id).cloned().ok_or_else(|| {
            let hint = crate::error::format_did_you_mean(
                engine_id,
                self.vector.keys().map(String::as_str),
            );
            KallimaError::UnsupportedEngine(format!("{engine_id}{hint}"))
        })
    }

    pub fn fulltext_ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = self.fulltext.keys().map(String::as_str).collect();
        ids.sort_unstable();
        ids
    }

    pub fn vector_ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = self.vector.keys().map(String::as_str).collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod build_budget_tests {
    use super::BuildBudget;

    #[test]
    fn compactions_share_the_smaller_cpu_limit() {
        let b = BuildBudget {
            num_threads: 16,
            ..Default::default()
        };
        assert_eq!(b.with_cpu_limit(8, 1).num_threads, 8);
        assert_eq!(b.with_cpu_limit(5, 2).num_threads, 2);
        assert_eq!(b.with_cpu_limit(32, 4).num_threads, 4);
        assert_eq!(b.with_cpu_limit(0, 0).num_threads, 1);
        assert_eq!(b.with_cpu_limit(2, 4).num_threads, 1);
        assert_eq!(BuildBudget::default().with_cpu_limit(32, 1).num_threads, 1);
    }
}
