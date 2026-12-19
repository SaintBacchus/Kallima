use std::collections::{HashMap, HashSet};

use crate::cache::doc_store::MmapDocStore;
use crate::index::spi::DocIdPredicate;
use crate::storage::wal::{Setsum, WalBatch, WalOp};
use crate::types::{tokenize_bilingual, DistanceMetric, Document, Filter, TextHit, VectorHit};

/// Lightweight in-memory overlay for uncompacted WAL operations.
/// Eliminates the need to keep a heavy 15 MiB `Tantivy::IndexWriter` resident per hot namespace!
#[derive(Debug, Default, Clone)]
pub struct DeltaOverlay {
    pub upserts: HashMap<String, Document>,
    pub deleted_ids: HashSet<String>,
    pub latest_wal_seq: u64,
    pub uncompacted_wal_count: usize,
    pub uncompacted_wal_bytes: usize,
    pub uncompacted_setsum: Setsum,
}

impl DeltaOverlay {
    pub fn new(compacted_wal_seq: u64) -> Self {
        Self {
            latest_wal_seq: compacted_wal_seq,
            ..Self::default()
        }
    }

    pub fn apply_wal_batch(
        &mut self,
        batch: &WalBatch,
        encoded_bytes: usize,
        crc32: u32,
        base_docs: Option<&MmapDocStore>,
    ) {
        if batch.seq <= self.latest_wal_seq {
            return;
        }
        for op in &batch.ops {
            match op {
                WalOp::Upsert { document } => {
                    self.deleted_ids.remove(&document.id);
                    self.upserts.insert(document.id.clone(), document.clone());
                }
                WalOp::Patch { patch } => {
                    if self.deleted_ids.contains(&patch.id) {
                        continue;
                    }
                    if let Some(doc) = self.upserts.get_mut(&patch.id) {
                        if doc.is_alive(batch.written_at_ms) {
                            patch.apply_to(doc, batch.written_at_ms);
                        }
                    } else if let Some(b_docs) = base_docs {
                        if let Ok(Some(mut doc)) = b_docs.load_doc_with_vector(&patch.id, true) {
                            if doc.is_alive(batch.written_at_ms) {
                                patch.apply_to(&mut doc, batch.written_at_ms);
                                self.upserts.insert(doc.id.clone(), doc);
                            }
                        }
                    }
                }
                WalOp::Delete { id } => {
                    self.upserts.remove(id);
                    self.deleted_ids.insert(id.clone());
                }
            }
        }
        self.latest_wal_seq = batch.seq;
        self.uncompacted_wal_count += 1;
        self.uncompacted_wal_bytes += encoded_bytes;
        self.uncompacted_setsum
            .insert(Setsum::from_wal(batch.seq, batch.ops.len(), crc32));
    }

    /// Returns true if `doc_id` from the base segment has been updated or deleted in Delta.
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

/// Composite predicate combining base-segment `DocFilterSet` with `!delta.is_shadowed(id)`
/// so base vector search automatically skips stale overridden or deleted documents!
pub struct BasePlusDeltaPredicate<'a> {
    pub base_allow: &'a dyn DocIdPredicate,
    pub delta: &'a DeltaOverlay,
    pub filtered_allow_cache: Option<HashSet<String>>,
}

impl<'a> BasePlusDeltaPredicate<'a> {
    pub fn new(base_allow: &'a dyn DocIdPredicate, delta: &'a DeltaOverlay) -> Self {
        let filtered_allow_cache = base_allow.exact_allow_set().map(|set| {
            set.iter()
                .filter(|id| !delta.is_shadowed(id))
                .cloned()
                .collect()
        });
        Self {
            base_allow,
            delta,
            filtered_allow_cache,
        }
    }
}

impl DocIdPredicate for BasePlusDeltaPredicate<'_> {
    #[inline]
    fn allows(&self, doc_id: &str) -> bool {
        !self.delta.is_shadowed(doc_id) && self.base_allow.allows(doc_id)
    }

    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        self.filtered_allow_cache.as_ref()
    }
}
