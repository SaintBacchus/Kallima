use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{KallimaError, Result};
use crate::types::{
    DistanceMetric, Document, Filter, FullTextOptions, TextHit, VectorHit, VectorRecord,
};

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
        let _ = tokenizer_id;
        self.build(docs, output_path, budget)
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>>;

    /// Opens a built artifact using the tokenizer ID recorded in `SegmentMeta` / `SegmentRef`.
    fn open_with_tokenizer(
        &self,
        artifact_path: &Path,
        tokenizer_id: &str,
    ) -> Result<Box<dyn FullTextReader>> {
        let _ = tokenizer_id;
        self.open(artifact_path)
    }
}

/// Lightweight, thread-safe read-only handle for BM25 and scalar/TTL filtering.
pub trait FullTextReader: Send + Sync {
    fn engine_id(&self) -> &'static str;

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

/// Layer 2 SPI: Factory for building and opening a pluggable Vector engine.
pub trait VectorBackend: Send + Sync {
    fn engine_id(&self) -> &'static str;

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

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>>;
}

/// Lightweight, thread-safe read-only handle for vector similarity search with pre-filtering.
pub trait VectorReader: Send + Sync {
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
