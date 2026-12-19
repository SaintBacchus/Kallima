use std::collections::{HashMap, HashSet};

use crate::cache::ActiveSegment;
use crate::index::spi::DocIdPredicate;
use crate::storage::wal::{Setsum, WalBatch, WalOp};
use crate::types::{
    tokenize_bilingual, AttrValue, DistanceMetric, Document, Filter, TextHit, VectorHit,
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
    for (k, v) in &doc.attributes {
        bytes += k.len() + 48 + estimate_attr_heap_bytes(v);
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
    pub latest_wal_seq: u64,
    pub uncompacted_wal_count: usize,
    pub uncompacted_wal_bytes: usize,
    /// Exact incrementally maintained heap estimate of `upserts` + `deleted_ids` (for backpressure).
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
        up.saturating_add(del)
    }

    pub fn apply_wal_batch(
        &mut self,
        batch: &WalBatch,
        encoded_bytes: usize,
        crc32: u32,
        segments: &[ActiveSegment],
    ) {
        if batch.seq <= self.latest_wal_seq {
            return;
        }
        for op in &batch.ops {
            match op {
                WalOp::Upsert { document } => {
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
                                if let Ok(Some(mut doc)) =
                                    seg.reader.docs.load_doc_with_vector(&patch.id, true)
                                {
                                    if doc.is_alive(batch.written_at_ms) {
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
        self.upserts.is_empty() && self.deleted_ids.is_empty()
    }

    /// Evaluates standard BM25 (k1 = 1.2, b = 0.75) over alive, filter-matching delta documents.
    pub fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Vec<TextHit> {
        if top_k == 0 || self.upserts.is_empty() {
            return Vec::new();
        }
        let q_tokens = tokenize_bilingual(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }

        // Tokenize alive & filter-eligible delta docs.
        let mut eligible: Vec<(&str, HashMap<String, usize>, usize)> = Vec::new();
        let mut total_len = 0usize;
        for doc in self.upserts.values() {
            if !doc.is_alive(now_ms) {
                continue;
            }
            if let Some(f) = filter {
                if !f.matches_attrs(&doc.attributes) {
                    continue;
                }
            }
            let Some(ref text) = doc.text else {
                continue;
            };
            let toks = tokenize_bilingual(text);
            let dlen = toks.len();
            total_len += dlen;
            let mut tf_map = HashMap::with_capacity(dlen);
            for t in toks {
                *tf_map.entry(t).or_insert(0) += 1;
            }
            eligible.push((doc.id.as_str(), tf_map, dlen));
        }

        if eligible.is_empty() {
            return Vec::new();
        }

        let n_docs = eligible.len() as f32;
        let avgdl = (total_len as f32 / n_docs).max(1.0);
        let k1 = 1.2f32;
        let b = 0.75f32;

        // Deduplicate query terms while computing document frequencies.
        let mut q_unique = Vec::new();
        let mut seen = HashSet::new();
        for qt in q_tokens {
            if seen.insert(qt.clone()) {
                let df = eligible
                    .iter()
                    .filter(|(_, tf, _)| tf.contains_key(&qt))
                    .count() as f32;
                if df > 0.0 {
                    let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
                    q_unique.push((qt, idf));
                }
            }
        }

        if q_unique.is_empty() {
            return Vec::new();
        }

        let mut hits = Vec::new();
        for (doc_id, tf_map, dlen) in &eligible {
            let mut score = 0.0f32;
            let norm = k1 * (1.0 - b + b * (*dlen as f32 / avgdl));
            for (qt, idf) in &q_unique {
                if let Some(&tf) = tf_map.get(qt) {
                    let tf_f = tf as f32;
                    score += idf * (tf_f * (k1 + 1.0)) / (tf_f + norm);
                }
            }
            if score > 0.0 {
                hits.push(TextHit {
                    doc_id: (*doc_id).to_string(),
                    score,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Evaluates exact vector similarity over alive, filter-matching delta documents.
    pub fn search_vector(
        &self,
        query: &[f32],
        metric: DistanceMetric,
        filter: Option<&Filter>,
        now_ms: i64,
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
            if !doc.is_alive(now_ms) {
                continue;
            }
            if let Some(f) = filter {
                if !f.matches_attrs(&doc.attributes) {
                    continue;
                }
            }
            let Some(ref vec) = doc.vector else {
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

fn score_exact(q: &[f32], v: &[f32], metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::Cosine => {
            let mut dot = 0.0f32;
            let mut v_norm_sq = 0.0f32;
            for (&qi, &vi) in q.iter().zip(v.iter()) {
                dot += qi * vi;
                v_norm_sq += vi * vi;
            }
            if v_norm_sq > 0.0 {
                dot / v_norm_sq.sqrt()
            } else {
                0.0
            }
        }
        DistanceMetric::Dot => q.iter().zip(v.iter()).map(|(a, b)| a * b).sum(),
        DistanceMetric::L2 => {
            let sq: f32 = q
                .iter()
                .zip(v.iter())
                .map(|(a, b)| {
                    let d = a - b;
                    d * d
                })
                .sum();
            -sq
        }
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
                && !newer_segs.iter().any(|ns| ns.has_live_id_unexpired_unchecked(id))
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
                },
            }],
        };
        delta.apply_wal_batch(&b3, 30, 3, &[]);
        assert_eq!(delta.estimated_heap_bytes, delta.recompute_heap_bytes());
    }
}
