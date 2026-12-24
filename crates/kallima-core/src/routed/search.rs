//! Experimental search over a verified WAL snapshot and optional immutable
//! KSEG accelerators. The WAL is still authoritative. A segment contributes
//! only rows proven equal to a visible replacement, never an independent hit.
use super::*;
use crate::cache::{delta::score_exact, ActiveSegment};
use crate::index::fulltext::scorer::{score_docs_bm25_with_options_checked, FieldTokenizedDoc};
use crate::plan::{batch::ColumnBatch, logical::AggMetric};
use crate::query::{rrf_fuse, FusedHit, RrfConfig};
use crate::storage::routing::Route;
use crate::types::{tokenize_with, DistanceMetric, Filter, FullTextOptions, TextHit, VectorHit};
use std::collections::{BTreeSet, HashSet};

pub struct SharedRange<'a> {
    pub partition: u64,
    pub segment: &'a ActiveSegment,
}

#[derive(Default, Clone)]
pub struct RoutedQuery {
    pub text: Option<String>,
    pub options: FullTextOptions,
    pub vector: Option<Vec<f32>>,
    pub filter: Option<Filter>,
    pub rrf: RrfConfig,
    /// Number of globally ranked candidates retained per branch for fusion.
    /// Defaults to top_k. Smaller values are rejected.
    pub branch_k: Option<usize>,
    pub top_k: usize,
}

impl RoutedQuery {
    pub(super) fn validate_rrf(&self) -> Result<()> {
        self.rrf.validate()
    }
}

#[derive(Default, Debug)]
pub struct RoutedHits {
    /// Visible immutable and incremental candidates entering global BM25.
    pub posting_candidates: usize,
    pub text: Vec<TextHit>,
    pub vector: Vec<VectorHit>,
    pub fused: Vec<FusedHit>,
    /// Distinct shared sources scheduled, including canonical text scans.
    pub segment_searches: usize,
    /// Actual VectorReader calls, excluding exact tail scans.
    pub vector_searches: usize,
    /// Reusable canonical rows before the query filter.
    pub indexed_rows: usize,
    /// Eligible vectors evaluated exhaustively, including underfilled ANN lists.
    pub exact_rows: usize,
    /// Physical segments scored by exhaustive vector reads, including
    /// sparse allow-lists. The incremental tail has no physical segment.
    pub exact_fallbacks: usize,
}

struct Source<'a> {
    segment: Option<&'a ActiveSegment>,
    rows: Vec<&'a Document>,
    vector_ids: HashSet<String>,
}

pub struct RoutedPlan<'a> {
    snapshot: &'a RoutedSnapshot,
    sources: Vec<Source<'a>>,
}

fn invalid(msg: &str) -> KallimaError {
    KallimaError::InvalidArgument(msg.into())
}

impl RoutedSnapshot {
    pub fn routes(&self) -> impl Iterator<Item = Route> + '_ {
        self.directory.ranges()
    }

    /// Collapse all route references to one physical scan per KSEG and bitmap.
    /// A missing acceleration hint cannot hide a live row. Edits, newly written
    /// IDs, and rows not covered by an available index stay in the exact tail.
    pub fn search_plan<'a>(&'a self, refs: &[SharedRange<'a>]) -> Result<RoutedPlan<'a>> {
        let partitions: BTreeSet<_> = self.routes().map(|r| r.partition).collect();
        let mut unique = BTreeMap::new();
        for SharedRange { partition, segment } in refs {
            if !partitions.contains(partition) {
                return Err(invalid("partition is outside the pinned routing table"));
            }
            let (prior, ranges) = unique
                .entry(segment.reader.seg_id.as_str())
                .or_insert_with(|| (*segment, BTreeSet::new()));
            if prior.del_gen != segment.del_gen
                || prior.del_bitmap != segment.del_bitmap
                || prior.reader.seg_dir != segment.reader.seg_dir
            {
                return Err(invalid("conflicting identities for one shared segment"));
            }
            ranges.insert(*partition);
        }
        let mut covered = HashSet::new();
        let mut sources = Vec::new();
        for (segment, partitions) in unique.into_values() {
            let mut rows = Vec::new();
            for (id, meta) in segment.reader.docs.iter_meta() {
                if segment.is_idx_deleted(meta.doc_idx)
                    || covered.contains(id)
                    || !partitions.contains(&self.directory.route(id))
                {
                    continue;
                }
                let Some(doc) = self.get(id) else { continue };
                // Timestamps alone cannot identify a version (e.g. delete and
                // reinsert in one tick). Compare the lossless row once per plan.
                if meta.updated_at_ms == doc.updated_at_ms
                    && segment.reader.docs.load_doc_with_vector(id, true)?.as_ref() == Some(doc)
                {
                    covered.insert(doc.id.as_str());
                    rows.push(doc);
                }
            }
            if !rows.is_empty() {
                sources.push(Source {
                    segment: Some(segment),
                    vector_ids: rows
                        .iter()
                        .filter(|d| d.vector.is_some())
                        .map(|d| d.id.clone())
                        .collect(),
                    rows,
                });
            }
        }
        let rows = self
            .documents
            .values()
            .filter(|d| !covered.contains(d.id.as_str()))
            .collect();
        sources.push(Source {
            segment: None,
            vector_ids: HashSet::new(),
            rows,
        });
        Ok(RoutedPlan {
            snapshot: self,
            sources,
        })
    }
}

impl RoutedPlan<'_> {
    pub fn aggregate(
        &self,
        filter: Option<&Filter>,
        group_by: &[String],
        metrics: &[AggMetric],
    ) -> Result<ColumnBatch> {
        if let Some(f) = filter {
            f.validate()?;
        }
        let rows: Vec<_> = self
            .snapshot
            .documents
            .values()
            .filter(|d| filter.is_none_or(|f| f.matches_attrs(&d.attributes)))
            .collect();
        let fields: Vec<_> = group_by
            .iter()
            .chain(metrics.iter().filter_map(|m| m.field.as_ref()))
            .cloned()
            .chain(std::iter::once("_id".to_string()))
            .collect();
        ColumnBatch::from_rows(&rows, Some(&fields))?.aggregate(group_by, metrics)
    }

    /// Global text scoring uses the canonical rows because local BM25 scores
    /// do not share document frequency or average field length. Vector readers
    /// receive the exact same visibility mask before their own candidate cut.
    pub fn search(&self, query: &RoutedQuery) -> Result<RoutedHits> {
        let mut hits = RoutedHits::default();
        if let Some(f) = &query.filter {
            f.validate()?;
        }
        let k = query.branch_k.unwrap_or(query.top_k);
        if k < query.top_k {
            return Err(invalid("branch_k is smaller than top_k"));
        }
        if query.top_k == 0 {
            return Ok(hits);
        }
        if query.vector.is_none() && query.text.is_none() {
            return Err(invalid("missing search branch"));
        }
        if query
            .options
            .field_boosts
            .values()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(invalid("invalid field boost"));
        }
        query.validate_rrf()?;
        if query.text.is_some() {
            self.snapshot.body.check()?;
        }
        let tokenizer = self.snapshot.root().body_tokenizer();
        let q = query.vector.as_deref().map(normalized).transpose()?;
        let tokens = query
            .text
            .as_deref()
            .map(|s| tokenize_with(tokenizer, s))
            .unwrap_or_default();
        let extra: Vec<_> = query
            .options
            .field_boosts
            .iter()
            .filter(|(name, boost)| name.as_str() != "text" && **boost > 0.)
            .map(|(name, _)| name.as_str())
            .collect();
        let mut corpus = Vec::new();
        for source in &self.sources {
            if source.segment.is_some() {
                hits.segment_searches += 1;
                hits.indexed_rows += source.rows.len();
            }
            if !tokens.is_empty() {
                for doc in source.eligible(query.filter.as_ref()) {
                    corpus.push(FieldTokenizedDoc::from_document(doc, tokenizer, &extra));
                }
            }
            if let Some(q) = &q {
                source.score_vectors(self.snapshot, query.filter.as_ref(), q, k, &mut hits)?;
            }
        }
        // The scorer merges all matching fields by ID and sorts before
        // truncating. Count that same list before applying the branch limit.
        hits.text =
            score_docs_bm25_with_options_checked(&tokens, &query.options, &corpus, corpus.len())?;
        hits.posting_candidates = hits.text.len();
        hits.text.truncate(k);
        hits.vector.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.vector.truncate(k);
        hits.fused = rrf_fuse(&hits.text, &hits.vector, query.rrf, query.top_k);
        Ok(hits)
    }
}

pub(super) fn normalized(q: &[f32]) -> Result<Vec<f32>> {
    let norm = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    if q.is_empty() || !norm.is_finite() {
        return Err(invalid("invalid query vector"));
    }
    Ok(q.iter()
        .map(|v| if norm > 0. { v / norm } else { 0. })
        .collect())
}

impl Source<'_> {
    fn eligible<'a>(&'a self, filter: Option<&'a Filter>) -> impl Iterator<Item = &'a Document> {
        self.rows
            .iter()
            .copied()
            .filter(move |doc| filter.is_none_or(|f| f.matches_attrs(&doc.attributes)))
    }

    fn score_vectors(
        &self,
        snapshot: &RoutedSnapshot,
        filter: Option<&Filter>,
        q: &[f32],
        k: usize,
        hits: &mut RoutedHits,
    ) -> Result<()> {
        if let Some(reader) = self.segment.and_then(|s| s.reader.vec_reader.as_deref()) {
            // Reuse the frozen allow-set on unfiltered ANN requests. No pass
            // over the entire vector column is needed after plan creation.
            let filtered: Option<HashSet<_>> = filter.map(|f| {
                self.eligible(Some(f))
                    .filter(|d| d.vector.is_some())
                    .map(|d| d.id.clone())
                    .collect()
            });
            let mask = filtered.as_ref().unwrap_or(&self.vector_ids);
            if mask.is_empty() {
                return Ok(());
            }
            if reader.metric() != DistanceMetric::Cosine {
                return Err(invalid("expected a cosine index"));
            }
            if reader.dim() != q.len() {
                return Err(KallimaError::DimensionMismatch {
                    expected: reader.dim(),
                    actual: q.len(),
                });
            }
            let limit = k.min(mask.len());
            hits.vector_searches += 1;
            let selected = reader.search(q, limit, Some(mask))?;
            let mut ids = HashSet::new();
            for h in selected {
                if !mask.contains(&h.doc_id) || !ids.insert(h.doc_id) {
                    return Err(KallimaError::CorruptArtifact(
                        "vector reader violated visibility mask".into(),
                    ));
                }
            }
            if ids.len() >= limit {
                for id in ids {
                    let doc = snapshot.get(&id).ok_or_else(|| {
                        KallimaError::CorruptArtifact("lost visible vector".into())
                    })?;
                    rerank(doc, q, hits)?;
                }
                return Ok(());
            }
        }
        // Unindexed tail or underfilled ANN list. Exhaust this source instead
        // of padding with stale hits or guessing an oversampling factor.
        let before = hits.exact_rows;
        for doc in self.eligible(filter).filter(|d| d.vector.is_some()) {
            hits.exact_rows += 1;
            rerank(doc, q, hits)?;
        }
        if self.segment.is_some() && hits.exact_rows > before {
            hits.exact_fallbacks += 1;
        }
        Ok(())
    }
}

fn rerank(doc: &Document, q: &[f32], hits: &mut RoutedHits) -> Result<()> {
    let vector = doc
        .vector
        .as_ref()
        .ok_or_else(|| KallimaError::CorruptArtifact("missing vector".into()))?;
    if vector.len() != q.len() {
        return Err(KallimaError::DimensionMismatch {
            expected: vector.len(),
            actual: q.len(),
        });
    }
    hits.vector.push(VectorHit {
        doc_id: doc.id.clone(),
        score: score_exact(q, vector, DistanceMetric::Cosine),
    });
    Ok(())
}
