use std::collections::{BTreeMap, HashMap, HashSet};

use crate::cache::ActiveSegment;
use crate::error::Result;
use crate::index::fulltext::scorer::{score_docs_bm25_with_options_checked, FieldTokenizedDoc};
use crate::index::spi::DocIdPredicate;
use crate::storage::wal::{Setsum, WalBatch, WalOp};
use crate::types::{
    tokenize_with, AttrValue, DistanceMetric, Document, EdgeRecord, Filter, FullTextOptions,
    TextHit, ValidityScope, VectorHit, DEFAULT_TOKENIZER_ID,
};

/// Estimates heap RAM consumed by an attribute value (beyond inline enum storage).
#[inline]
pub fn estimate_attr_heap_bytes(val: &AttrValue) -> usize {
    match val {
        AttrValue::Bool(_) | AttrValue::I64(_) | AttrValue::F64(_) => 0,
        AttrValue::String(s) => s.len(),
        AttrValue::StringList(items) => {
            items.len() * std::mem::size_of::<String>()
                + items.iter().map(String::len).sum::<usize>()
        }
    }
}

/// Estimates heap RAM consumed by a single `Document` resident inside `DeltaOverlay::upserts`.
pub fn estimate_document_heap_bytes(doc: &Document) -> usize {
    let mut bytes = std::mem::size_of::<Document>() + 64 + doc.id.len();
    if let Some(ref t) = doc.text {
        bytes += t.len();
    }
    if let Some(ref v) = doc.vector {
        bytes += v.len() * std::mem::size_of::<f32>();
    }
    for (space, v) in &doc.named_vectors {
        bytes += space.len() + 48 + v.len() * std::mem::size_of::<f32>();
    }
    if let Some(ref sup) = doc.superseded_by {
        bytes += sup.len();
    }
    for (k, v) in &doc.attributes {
        bytes += k.len() + 48 + estimate_attr_heap_bytes(v);
    }
    bytes
}

/// Estimates heap RAM consumed by a single `EdgeRecord` resident inside `DeltaOverlay::upserted_edges`.
pub fn estimate_edge_heap_bytes(edge: &EdgeRecord) -> usize {
    let mut bytes = std::mem::size_of::<EdgeRecord>()
        + 64
        + edge.id.len()
        + edge.src.len()
        + edge.rel.len()
        + edge.dst.len();
    if let Some(ref did) = edge.doc_id {
        bytes += did.len();
    }
    bytes
}

#[inline]
fn estimate_tombstone_heap_bytes(id: &str) -> usize {
    std::mem::size_of::<String>() + 32 + id.len()
}

/// Lightweight in-memory overlay for uncompacted WAL operations.
/// Eliminates the need to keep a heavy 15 MiB `Tantivy::IndexWriter` resident per hot namespace!
#[derive(Debug, Default, Clone)]
pub struct DeltaOverlay {
    pub upserts: HashMap<String, Document>,
    pub deleted_ids: HashSet<String>,
    /// Uncompacted graph edges keyed by `edge.id` (accurately metered in `DeltaOverlay` pool).
    pub upserted_edges: HashMap<String, EdgeRecord>,
    /// Uncompacted graph edge tombstones keyed by `edge.id`.
    pub deleted_edge_ids: HashSet<String>,
    /// Named vector space dimensions observed in uncompacted WAL upserts/supersedes.
    pub named_vector_dims: BTreeMap<String, usize>,
    /// Lightweight uncompacted ACT-R access reinforcement deltas (`doc_id -> (delta, last_accessed_at_ms)`).
    /// Avoids copying base segment documents/vectors into `upserts` on `WalOp::RecordAccess`.
    pub access_overlays: HashMap<String, (u64, i64)>,
    /// Uncompacted `supersede` idempotency keys (`idempotency_key -> new_doc_id`).
    pub idempotency_keys: HashMap<String, String>,
    pub latest_wal_seq: u64,
    pub uncompacted_wal_count: usize,
    pub uncompacted_wal_bytes: usize,
    /// Exact incrementally maintained heap estimate of `upserts` + `deleted_ids` + edges (for backpressure).
    pub estimated_heap_bytes: usize,
    pub uncompacted_setsum: Setsum,
}

impl DeltaOverlay {
    pub fn new(compacted_wal_seq: u64) -> Self {
        Self {
            latest_wal_seq: compacted_wal_seq,
            ..Self::default()
        }
    }

    pub fn recompute_heap_bytes(&self) -> usize {
        let up: usize = self
            .upserts
            .values()
            .map(estimate_document_heap_bytes)
            .sum();
        let del: usize = self
            .deleted_ids
            .iter()
            .map(|id| estimate_tombstone_heap_bytes(id))
            .sum();
        let e_up: usize = self
            .upserted_edges
            .values()
            .map(estimate_edge_heap_bytes)
            .sum();
        let e_del: usize = self
            .deleted_edge_ids
            .iter()
            .map(|id| estimate_tombstone_heap_bytes(id))
            .sum();
        up.saturating_add(del)
            .saturating_add(e_up)
            .saturating_add(e_del)
    }

    /// Project the exact metered footprint without cloning the resident overlay. Staging
    /// only touched keys also handles repeated operations and segment-backed patches.
    pub(crate) fn projected_heap_bytes(
        &self,
        batch: &WalBatch,
        segments: &[ActiveSegment],
        catalog: &crate::schema::ColumnCatalog,
    ) -> usize {
        let mut touched = Self::new(self.latest_wal_seq);
        let seed_doc = |dst: &mut Self, id: &str| {
            if let Some(doc) = self.upserts.get(id) {
                dst.upserts
                    .entry(id.to_owned())
                    .or_insert_with(|| doc.clone());
            } else if self.deleted_ids.contains(id) {
                dst.deleted_ids.insert(id.to_owned());
            }
        };
        let seed_edge = |dst: &mut Self, id: &str| {
            if let Some(edge) = self.upserted_edges.get(id) {
                dst.upserted_edges
                    .entry(id.to_owned())
                    .or_insert_with(|| edge.clone());
            } else if self.deleted_edge_ids.contains(id) {
                dst.deleted_edge_ids.insert(id.to_owned());
            }
        };
        for op in &batch.ops {
            match op {
                WalOp::Upsert { document } => seed_doc(&mut touched, &document.id),
                WalOp::Patch { patch } => seed_doc(&mut touched, &patch.id),
                WalOp::Delete { id } => seed_doc(&mut touched, id),
                WalOp::Supersede {
                    old_id,
                    new_document,
                    idempotency_key,
                    ..
                } => {
                    seed_doc(&mut touched, old_id);
                    seed_doc(&mut touched, &new_document.id);
                    if let Some(k) = idempotency_key {
                        if let Some(v) = self.idempotency_keys.get(k) {
                            touched.idempotency_keys.insert(k.clone(), v.clone());
                        }
                    }
                }
                WalOp::RecordAccess { .. } => {}
                WalOp::UpsertEdges { edges } => {
                    for edge in edges {
                        seed_edge(&mut touched, &edge.id);
                    }
                }
                WalOp::DeleteEdges { edge_ids } => {
                    for id in edge_ids {
                        seed_edge(&mut touched, id);
                    }
                }
            }
        }
        let before = touched.recompute_heap_bytes();
        touched.estimated_heap_bytes = before;
        touched.apply_wal_batch_with_catalog(batch, 0, 0, segments, Some(catalog));
        self.estimated_heap_bytes
            .saturating_sub(before)
            .saturating_add(touched.estimated_heap_bytes)
    }

    pub fn apply_wal_batch(
        &mut self,
        batch: &WalBatch,
        encoded_bytes: usize,
        crc32: u32,
        segments: &[ActiveSegment],
    ) {
        self.apply_wal_batch_with_catalog(batch, encoded_bytes, crc32, segments, None);
    }

    pub fn apply_wal_batch_with_catalog(
        &mut self,
        batch: &WalBatch,
        encoded_bytes: usize,
        crc32: u32,
        segments: &[ActiveSegment],
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) {
        if batch.seq <= self.latest_wal_seq {
            return;
        }
        for op in &batch.ops {
            match op {
                WalOp::Upsert { document } => {
                    self.access_overlays.remove(&document.id);
                    for (space, vec) in &document.named_vectors {
                        if !vec.is_empty() {
                            self.named_vector_dims
                                .entry(space.clone())
                                .or_insert(vec.len());
                        }
                    }
                    if self.deleted_ids.remove(&document.id) {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_sub(estimate_tombstone_heap_bytes(&document.id));
                    }
                    let new_sz = estimate_document_heap_bytes(document);
                    if let Some(old) = self.upserts.insert(document.id.clone(), document.clone()) {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_sub(estimate_document_heap_bytes(&old));
                    }
                    self.estimated_heap_bytes = self.estimated_heap_bytes.saturating_add(new_sz);
                }
                WalOp::Patch { patch } => {
                    if self.deleted_ids.contains(&patch.id) {
                        continue;
                    }
                    if let Some(doc) = self.upserts.get_mut(&patch.id) {
                        if doc.is_alive(batch.written_at_ms) {
                            let old_sz = estimate_document_heap_bytes(doc);
                            patch.apply_to(doc, batch.written_at_ms);
                            let new_sz = estimate_document_heap_bytes(doc);
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_sub(old_sz)
                                .saturating_add(new_sz);
                        }
                    } else {
                        // Search LSM segments newest -> oldest for the latest unmasked live version.
                        for seg in segments.iter().rev() {
                            if let Some(meta) = seg.reader.docs.get_meta(&patch.id) {
                                if seg.is_idx_deleted(meta.doc_idx) {
                                    continue;
                                }
                                if let Ok(Some(mut doc)) = seg
                                    .reader
                                    .docs
                                    .load_doc_with_vector_and_catalog(&patch.id, true, catalog)
                                {
                                    if doc.is_alive(batch.written_at_ms) {
                                        if let Some((delta_cnt, last_acc)) =
                                            self.access_overlays.remove(&doc.id)
                                        {
                                            doc.access_count =
                                                doc.access_count.saturating_add(delta_cnt);
                                            doc.last_accessed_at_ms = Some(
                                                doc.last_accessed_at_ms
                                                    .map_or(last_acc, |p| p.max(last_acc)),
                                            );
                                        }
                                        patch.apply_to(&mut doc, batch.written_at_ms);
                                        let new_sz = estimate_document_heap_bytes(&doc);
                                        self.upserts.insert(doc.id.clone(), doc);
                                        self.estimated_heap_bytes =
                                            self.estimated_heap_bytes.saturating_add(new_sz);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                WalOp::Delete { id } => {
                    self.access_overlays.remove(id);
                    if let Some(old) = self.upserts.remove(id) {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_sub(estimate_document_heap_bytes(&old));
                    }
                    if self.deleted_ids.insert(id.clone()) {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_add(estimate_tombstone_heap_bytes(id));
                    }
                }
                WalOp::Supersede {
                    old_id,
                    new_document,
                    effective_at_ms,
                    idempotency_key,
                } => {
                    if let Some(ref key) = idempotency_key {
                        if self.idempotency_keys.contains_key(key) {
                            continue;
                        }
                    }
                    // 1. Invalidate `old_id` while preserving its lossless primary & named vectors.
                    if !self.deleted_ids.contains(old_id) {
                        if let Some(old_doc) = self.upserts.get_mut(old_id) {
                            let old_sz = estimate_document_heap_bytes(old_doc);
                            old_doc.valid_until_ms = Some(*effective_at_ms);
                            old_doc.superseded_by = Some(new_document.id.clone());
                            old_doc.updated_at_ms = batch.written_at_ms;
                            let new_sz = estimate_document_heap_bytes(old_doc);
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_sub(old_sz)
                                .saturating_add(new_sz);
                        } else {
                            for seg in segments.iter().rev() {
                                if let Some(meta) = seg.reader.docs.get_meta(old_id) {
                                    if seg.is_idx_deleted(meta.doc_idx) {
                                        continue;
                                    }
                                    if let Ok(Some(mut old_doc)) = seg
                                        .reader
                                        .docs
                                        .load_doc_with_vector_and_catalog(old_id, true, catalog)
                                    {
                                        if let Some((delta_cnt, last_acc)) =
                                            self.access_overlays.remove(&old_doc.id)
                                        {
                                            old_doc.access_count =
                                                old_doc.access_count.saturating_add(delta_cnt);
                                            old_doc.last_accessed_at_ms = Some(
                                                old_doc
                                                    .last_accessed_at_ms
                                                    .map_or(last_acc, |p| p.max(last_acc)),
                                            );
                                        }
                                        old_doc.valid_until_ms = Some(*effective_at_ms);
                                        old_doc.superseded_by = Some(new_document.id.clone());
                                        old_doc.updated_at_ms = batch.written_at_ms;
                                        let new_sz = estimate_document_heap_bytes(&old_doc);
                                        self.upserts.insert(old_doc.id.clone(), old_doc);
                                        self.estimated_heap_bytes =
                                            self.estimated_heap_bytes.saturating_add(new_sz);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    // 2. Insert `new_document`.
                    self.access_overlays.remove(&new_document.id);
                    for (space, vec) in &new_document.named_vectors {
                        if !vec.is_empty() {
                            self.named_vector_dims
                                .entry(space.clone())
                                .or_insert(vec.len());
                        }
                    }
                    if self.deleted_ids.remove(&new_document.id) {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_sub(estimate_tombstone_heap_bytes(&new_document.id));
                    }
                    let new_sz = estimate_document_heap_bytes(new_document);
                    if let Some(prev) = self
                        .upserts
                        .insert(new_document.id.clone(), new_document.clone())
                    {
                        self.estimated_heap_bytes = self
                            .estimated_heap_bytes
                            .saturating_sub(estimate_document_heap_bytes(&prev));
                    }
                    self.estimated_heap_bytes = self.estimated_heap_bytes.saturating_add(new_sz);
                    if let Some(ref key) = idempotency_key {
                        self.idempotency_keys
                            .insert(key.clone(), new_document.id.clone());
                    }
                }
                WalOp::RecordAccess { entries } => {
                    for (doc_id, delta_cnt, last_acc_ms) in entries {
                        if *delta_cnt == 0 || self.deleted_ids.contains(doc_id) {
                            continue;
                        }
                        if let Some(doc) = self.upserts.get_mut(doc_id) {
                            doc.access_count = doc.access_count.saturating_add(*delta_cnt);
                            doc.last_accessed_at_ms = Some(
                                doc.last_accessed_at_ms
                                    .map_or(*last_acc_ms, |prev| prev.max(*last_acc_ms)),
                            );
                        } else {
                            let entry = self
                                .access_overlays
                                .entry(doc_id.clone())
                                .or_insert((0, *last_acc_ms));
                            entry.0 = entry.0.saturating_add(*delta_cnt);
                            entry.1 = entry.1.max(*last_acc_ms);
                        }
                    }
                }
                WalOp::UpsertEdges { edges } => {
                    for edge in edges {
                        if self.deleted_edge_ids.remove(&edge.id) {
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_sub(estimate_tombstone_heap_bytes(&edge.id));
                        }
                        let new_sz = estimate_edge_heap_bytes(edge);
                        if let Some(prev) =
                            self.upserted_edges.insert(edge.id.clone(), edge.clone())
                        {
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_sub(estimate_edge_heap_bytes(&prev));
                        }
                        self.estimated_heap_bytes =
                            self.estimated_heap_bytes.saturating_add(new_sz);
                    }
                }
                WalOp::DeleteEdges { edge_ids } => {
                    for id in edge_ids {
                        if let Some(prev) = self.upserted_edges.remove(id) {
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_sub(estimate_edge_heap_bytes(&prev));
                        }
                        if self.deleted_edge_ids.insert(id.clone()) {
                            self.estimated_heap_bytes = self
                                .estimated_heap_bytes
                                .saturating_add(estimate_tombstone_heap_bytes(id));
                        }
                    }
                }
            }
        }
        self.latest_wal_seq = batch.seq;
        self.uncompacted_wal_count += 1;
        self.uncompacted_wal_bytes += encoded_bytes;
        self.uncompacted_setsum
            .insert(Setsum::from_wal(batch.seq, batch.ops.len(), crc32));
    }

    /// Returns true if `doc_id` from a base segment has been updated or deleted in Delta.
    #[inline]
    pub fn is_shadowed(&self, doc_id: &str) -> bool {
        self.upserts.contains_key(doc_id) || self.deleted_ids.contains(doc_id)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.upserts.is_empty()
            && self.deleted_ids.is_empty()
            && self.upserted_edges.is_empty()
            && self.deleted_edge_ids.is_empty()
            && self.access_overlays.is_empty()
    }

    /// Evaluates standard BM25 (k1 = 1.2, b = 0.75) over alive, filter-matching delta documents.
    pub fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Vec<TextHit> {
        self.search_bm25_with_options(
            query,
            &FullTextOptions::default(),
            DEFAULT_TOKENIZER_ID,
            filter,
            now_ms,
            top_k,
        )
        .unwrap_or_default()
    }

    /// Evaluates advanced BM25 (Standard, Phrase+slop, Prefix, Fuzzy, multi-field boosts) over
    /// alive, filter-matching uncompacted delta documents with 100% parity with compacted segments.
    pub fn search_bm25_with_options(
        &self,
        query: &str,
        options: &FullTextOptions,
        tokenizer_id: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        self.search_bm25_with_options_and_validity(
            query,
            options,
            tokenizer_id,
            filter,
            now_ms,
            ValidityScope::Current,
            top_k,
        )
    }

    /// Bi-temporal-aware variant of [`DeltaOverlay::search_bm25_with_options`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_bm25_with_options_and_validity(
        &self,
        query: &str,
        options: &FullTextOptions,
        tokenizer_id: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        validity: ValidityScope,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        if let Some(f) = filter {
            f.validate()?;
        }
        if top_k == 0 || self.upserts.is_empty() {
            return Ok(Vec::new());
        }
        crate::types::validate_tokenizer_id(tokenizer_id)?;
        let q_tokens = tokenize_with(tokenizer_id, query);
        if q_tokens.is_empty() {
            return Ok(Vec::new());
        }

        let extra_fields: Vec<&str> = options
            .field_boosts
            .iter()
            .filter(|(k, v)| k.as_str() != "text" && **v > 0.0)
            .map(|(k, _)| k.as_str())
            .collect();

        let eligible: Vec<FieldTokenizedDoc<'_>> = self
            .upserts
            .values()
            .filter(|doc| {
                doc.is_alive_and_valid(validity, now_ms)
                    && filter.is_none_or(|f| f.matches_attrs(&doc.attributes))
            })
            .map(|doc| FieldTokenizedDoc::from_document(doc, tokenizer_id, &extra_fields))
            .filter(|d| !d.body_segments.is_empty() || !d.attr_segments.is_empty())
            .collect();

        score_docs_bm25_with_options_checked(&q_tokens, options, &eligible, top_k)
    }

    /// Evaluates exact vector similarity over alive, currently-valid, filter-matching delta documents.
    pub fn search_vector(
        &self,
        query: &[f32],
        metric: DistanceMetric,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Vec<VectorHit> {
        self.search_vector_with_validity(
            query,
            metric,
            filter,
            now_ms,
            ValidityScope::Current,
            top_k,
        )
    }

    /// Bi-temporal-aware variant of [`DeltaOverlay::search_vector`].
    pub fn search_vector_with_validity(
        &self,
        query: &[f32],
        metric: DistanceMetric,
        filter: Option<&Filter>,
        now_ms: i64,
        validity: ValidityScope,
        top_k: usize,
    ) -> Vec<VectorHit> {
        self.search_vector_space_with_validity(None, query, metric, filter, now_ms, validity, top_k)
    }

    /// Bi-temporal-aware exact vector search over a named multi-vector space (`space = Some("title")`)
    /// or the primary vector (`space = None`).
    #[allow(clippy::too_many_arguments)]
    pub fn search_vector_space_with_validity(
        &self,
        space: Option<&str>,
        query: &[f32],
        metric: DistanceMetric,
        filter: Option<&Filter>,
        now_ms: i64,
        validity: ValidityScope,
        top_k: usize,
    ) -> Vec<VectorHit> {
        if top_k == 0 || self.upserts.is_empty() {
            return Vec::new();
        }

        let q_norm = if metric == DistanceMetric::Cosine {
            let n = query.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 0.0 {
                query.iter().map(|x| x / n).collect::<Vec<f32>>()
            } else {
                vec![0.0; query.len()]
            }
        } else {
            Vec::new()
        };
        let q_ref = if metric == DistanceMetric::Cosine {
            q_norm.as_slice()
        } else {
            query
        };

        let mut hits = Vec::new();
        for doc in self.upserts.values() {
            if !doc.is_alive_and_valid(validity, now_ms) {
                continue;
            }
            if let Some(f) = filter {
                if !f.matches_attrs(&doc.attributes) {
                    continue;
                }
            }
            let vec_opt = match space {
                None => doc.vector.as_ref(),
                Some(name) => doc.named_vectors.get(name),
            };
            let Some(vec) = vec_opt else {
                continue;
            };
            if vec.len() != q_ref.len() {
                continue;
            }
            let score = score_exact(q_ref, vec, metric);
            hits.push(VectorHit {
                doc_id: doc.id.clone(),
                score,
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(top_k);
        hits
    }
}

/// Use the same f32 reduction order as the materialized routed plan.
/// An unaligned little-endian KDVC row may otherwise differ by a few
/// ULPs from the identical vector in a WAL replacement, breaking ties.
pub(crate) fn score_routed_row(unit: &[f32], bytes: &[u8], scratch: &mut Vec<f32>) -> Result<f32> {
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() || words.len() != unit.len() {
        return Err(crate::error::KallimaError::CorruptArtifact(
            "invalid rerank row dimension".into(),
        ));
    }
    scratch.clear();
    scratch.extend(words.iter().map(|b| f32::from_le_bytes(*b)));
    if scratch.iter().any(|v| !v.is_finite()) {
        return Err(crate::error::KallimaError::CorruptArtifact(
            "non-finite vector row in rerank".into(),
        ));
    }
    Ok(score_exact(unit, scratch, DistanceMetric::Cosine))
}

pub(crate) fn score_exact(q: &[f32], v: &[f32], metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::Cosine => {
            let dot = crate::simd::dot_f32(q, v);
            let v_norm_sq = crate::simd::norm_sq_f32(v);
            if v_norm_sq > 0.0 {
                dot / v_norm_sq.sqrt()
            } else {
                0.0
            }
        }
        DistanceMetric::Dot => crate::simd::dot_f32(q, v),
        DistanceMetric::L2 => -crate::simd::l2_sq_f32(q, v),
    }
}

/// Composite predicate combining segment `DocFilterSet` with:
/// - `!seg.is_doc_deleted(id)` (per-segment `.del` bitmap mask),
/// - not shadowed by any newer LSM segment (`newer_segs`), and
/// - `!delta.is_shadowed(id)` (uncompacted WAL overlay).
pub struct SegmentPlusDeltaPredicate<'a> {
    pub base_allow: &'a dyn DocIdPredicate,
    pub seg: &'a ActiveSegment,
    pub newer_segs: &'a [ActiveSegment],
    pub delta: &'a DeltaOverlay,
    pub filtered_allow_cache: Option<HashSet<String>>,
}

impl<'a> SegmentPlusDeltaPredicate<'a> {
    pub fn new(
        base_allow: &'a dyn DocIdPredicate,
        seg: &'a ActiveSegment,
        newer_segs: &'a [ActiveSegment],
        delta: &'a DeltaOverlay,
    ) -> Self {
        let is_unmasked = |id: &str| {
            !delta.is_shadowed(id)
                && !seg.is_doc_deleted(id)
                && !newer_segs
                    .iter()
                    .any(|ns| ns.has_live_id_unexpired_unchecked(id))
        };
        let filtered_allow_cache = base_allow.exact_allow_set().map(|set| {
            set.iter()
                .filter(|id| is_unmasked(id.as_str()))
                .cloned()
                .collect()
        });
        Self {
            base_allow,
            seg,
            newer_segs,
            delta,
            filtered_allow_cache,
        }
    }
}

impl DocIdPredicate for SegmentPlusDeltaPredicate<'_> {
    #[inline]
    fn allows(&self, doc_id: &str) -> bool {
        !self.delta.is_shadowed(doc_id)
            && !self.seg.is_doc_deleted(doc_id)
            && !self
                .newer_segs
                .iter()
                .any(|ns| ns.has_live_id_unexpired_unchecked(doc_id))
            && self.base_allow.allows(doc_id)
    }

    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        self.filtered_allow_cache.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{PatchDoc, PatchTtl};
    use std::collections::BTreeMap;

    #[test]
    fn test_delta_overlay_heap_accounting_exactness() {
        let mut delta = DeltaOverlay::new(0);
        assert_eq!(delta.estimated_heap_bytes, 0);

        let b1 = WalBatch {
            seq: 1,
            written_at_ms: 1000,
            ops: vec![
                WalOp::Upsert {
                    document: Document {
                        id: "d1".into(),
                        text: Some("hello world".into()),
                        vector: Some(vec![1.0; 128]),
                        attributes: BTreeMap::from([(
                            "tags".into(),
                            AttrValue::StringList(vec!["a".into(), "bb".into()]),
                        )]),
                        created_at_ms: 1000,
                        updated_at_ms: 1000,
                        expires_at_ms: None,
                        ..Document::default()
                    },
                },
                WalOp::Upsert {
                    document: Document {
                        id: "d2".into(),
                        text: Some("second".into()),
                        vector: None,
                        attributes: BTreeMap::new(),
                        created_at_ms: 1000,
                        updated_at_ms: 1000,
                        expires_at_ms: None,
                        ..Document::default()
                    },
                },
            ],
        };
        delta.apply_wal_batch(&b1, 100, 1, &[]);
        assert_eq!(delta.estimated_heap_bytes, delta.recompute_heap_bytes());
        assert!(delta.estimated_heap_bytes > 512);

        // Overwrite d1, patch d2, delete d1, re-upsert d1 -> incremental MUST stay exact!
        let b2 = WalBatch {
            seq: 2,
            written_at_ms: 2000,
            ops: vec![
                WalOp::Patch {
                    patch: PatchDoc {
                        id: "d2".into(),
                        text: Some("patched longer text for d2".into()),
                        set_attributes: BTreeMap::from([(
                            "k".into(),
                            AttrValue::String("value_123456".into()),
                        )]),
                        unset_attributes: Vec::new(),
                        ttl: PatchTtl::Keep,
                        ..PatchDoc::default()
                    },
                },
                WalOp::Delete { id: "d1".into() },
                WalOp::Delete { id: "d1".into() }, // idempotent delete
            ],
        };
        delta.apply_wal_batch(&b2, 50, 2, &[]);
        assert_eq!(delta.estimated_heap_bytes, delta.recompute_heap_bytes());

        let b3 = WalBatch {
            seq: 3,
            written_at_ms: 3000,
            ops: vec![WalOp::Upsert {
                document: Document {
                    id: "d1".into(),
                    text: Some("reborn".into()),
                    vector: Some(vec![0.5; 4]),
                    attributes: BTreeMap::new(),
                    created_at_ms: 3000,
                    updated_at_ms: 3000,
                    expires_at_ms: None,
                    ..Document::default()
                },
            }],
        };
        delta.apply_wal_batch(&b3, 30, 3, &[]);
        assert_eq!(delta.estimated_heap_bytes, delta.recompute_heap_bytes());
    }
}
