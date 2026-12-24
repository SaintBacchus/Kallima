//! Query one physical KCOL segment. Ownership is decided on the pinned
//! snapshot before a partition can consume any of the candidate budget.
use super::{text::Local, Manifest, NamespaceSchema, SegmentNeeds};
use crate::error::{KallimaError, Result};
use crate::index::spi::DocIdPredicate;
use crate::runtime::check_current_interrupt;
use crate::storage::kcol::{KcolReader, RowBitset};
use crate::types::{DistanceMetric, Filter, ValidityScope, VectorHit};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

pub(in crate::routed) struct Request<'a> {
    pub unit: &'a [f32],
    pub space: Option<&'a str>,
    pub filter: Option<&'a Filter>,
    pub schema: Option<&'a NamespaceSchema>,
    pub now: i64,
    pub validity: ValidityScope,
    pub k: usize,
}

#[derive(Default)]
pub(in crate::routed) struct SegmentHits {
    pub hits: Vec<VectorHit>,
    pub indexed_rows: usize,
    pub vector_searches: usize,
    pub exact_rows: usize,
    pub exact_fallbacks: usize,
}

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("inconsistent legacy vector data".into())
}

struct Mask<'a> {
    docs: &'a KcolReader,
    rows: RowBitset,
    small: Option<HashSet<String>>,
}

impl DocIdPredicate for Mask<'_> {
    fn allows(&self, id: &str) -> bool {
        self.docs
            .get_idx(id)
            .is_some_and(|row| self.rows.contains(row as usize))
    }

    fn exact_allow_set(&self) -> Option<&HashSet<String>> {
        self.small.as_ref()
    }
}

impl Request<'_> {
    pub(in crate::routed) async fn search(
        &self,
        local: &Local,
        source: &Manifest,
        object: usize,
        visible: impl Fn(u32) -> bool,
    ) -> Result<SegmentHits> {
        let reference = source.segments.get(object).ok_or_else(damaged)?;
        let rabitq = reference.vector_engine.starts_with("ivf-rabitq");
        let needs = SegmentNeeds {
            lazy_docs_ok: true,
            // The cache gates partition reads on the engine. Request only
            // this space even if the fallback sidecar must be materialized.
            lazy_vec_ok: true,
            vector: self.space.is_none() && rabitq,
            named_vectors: self.space.into_iter().map(str::to_owned).collect(),
            lossless_vec: true,
            ..SegmentNeeds::DOCS_ONLY
        };
        let segment = local.open(source, reference, needs).await?;
        let reader = &segment.reader;
        let docs = &reader.docs;
        let kcol = docs.kcol().ok_or_else(|| {
            KallimaError::UnsupportedManifest("routed vector search requires KCOL".into())
        })?;
        let (lazy, local_dim, expected) = match self.space {
            Some(name) => (
                reader.named_lazy_rabitq.get(name),
                docs.named_vector_dim(name),
                source.named_vector_dims.get(name).copied(),
            ),
            None => (
                reader.lazy_rabitq.as_ref(),
                docs.vector_dim(),
                source.vector_dim,
            ),
        };
        if let Some(handle) = lazy {
            let h = &handle.coarse().header;
            if !handle.can_range_rerank()
                || handle.engine_id() != reference.vector_engine
                || h.metric != DistanceMetric::Cosine
                || h.num_vecs > kcol.len()
                || Some(h.dim) != expected
            {
                return Err(damaged());
            }
        }
        if source.distance_metric != DistanceMetric::Cosine
            || local_dim.is_some_and(|dim| Some(dim) != expected)
        {
            return Err(damaged());
        }
        let has_vectors = lazy.is_some() || local_dim.is_some();
        if has_vectors {
            let dim = expected.filter(|&dim| dim > 0).ok_or_else(damaged)?;
            if self.unit.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: self.unit.len(),
                });
            }
        }

        let mut out = SegmentHits::default();
        let mut rows = RowBitset::empty(kcol.len());
        for i in 0..kcol.len() {
            check_current_interrupt(i)?;
            let row = i as u32;
            if segment.is_idx_deleted(row)
                || !visible(row)
                || kcol.timestamps(row).2.is_some_and(|t| t <= self.now)
                || !kcol.is_valid_at(row, self.validity, self.now)
            {
                continue;
            }
            out.indexed_rows += 1;
            if !has_vectors {
                continue;
            }
            if let Some(filter) = self.filter {
                let mut doc = kcol
                    .load_doc_projected_with_catalog(
                        row,
                        false,
                        true,
                        None,
                        Some(&source.column_catalog),
                    )?
                    .ok_or_else(damaged)?;
                if let Some(schema) = self.schema {
                    schema.apply_read_defaults(&mut doc.attributes, None);
                }
                if !filter.matches_attrs(&doc.attributes) {
                    continue;
                }
            }
            rows.set(i);
        }
        let count = rows.count_ones();
        if count == 0 || self.k == 0 {
            return Ok(out);
        }
        if let Some(handle) = lazy {
            // Sparse spaces may have fewer vectors than visible documents.
            // The reader intersects this predicate with its KDVC slot map.
            let small = (count <= self.k.min(512)).then(|| {
                rows.iter_ones()
                    .map(|i| kcol.doc_id(i).to_owned())
                    .collect()
            });
            let mask = Mask {
                docs: kcol,
                rows,
                small,
            };
            let (hits, exact) = handle
                .search_routed(self.unit, self.k.min(count), docs, &mask)
                .await?;
            let mut seen = HashSet::new();
            if hits.len() > self.k
                || hits.iter().any(|h| {
                    !h.score.is_finite()
                        || !mask.allows(&h.doc_id)
                        || !seen.insert(h.doc_id.as_str())
                })
            {
                return Err(damaged());
            }
            out.hits = hits;
            out.vector_searches = 1;
            out.exact_rows = exact;
        } else {
            // Non-partitioned engines and KDVC-only segments have a local
            // lossless sidecar. Score only eligible rows, one at a time.
            let mut top = Top::default();
            let mut scratch = Vec::new();
            for (i, row) in rows.iter_ones().enumerate() {
                check_current_interrupt(i)?;
                let raw = match self.space {
                    Some(space) => docs.raw_named_vector_bytes_by_idx(space, row),
                    None => docs.raw_vector_bytes_by_idx(row),
                };
                let Some(raw) = raw else { continue };
                let score = crate::cache::delta::score_routed_row(self.unit, raw, &mut scratch)?;
                top.push(self.k, kcol.doc_id(row), score)?;
                out.exact_rows += 1;
            }
            out.hits = top.finish();
        }
        out.exact_fallbacks = usize::from(out.exact_rows != 0);
        Ok(out)
    }
}

// The worst retained score, then largest ID, is at the heap root.
struct Ranked(VectorHit);

impl Ranked {
    fn compare(&self, id: &str, score: f32) -> Ordering {
        score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.doc_id.as_str().cmp(id))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for Ranked {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.compare(&rhs.0.doc_id, rhs.0.score)
    }
}

#[derive(Default)]
pub(in crate::routed) struct Top(BinaryHeap<Ranked>);

impl Top {
    pub(in crate::routed) fn push(&mut self, k: usize, id: &str, score: f32) -> Result<()> {
        if !score.is_finite() {
            return Err(damaged());
        }
        if self.0.len() >= k {
            if self
                .0
                .peek()
                .is_none_or(|worst| !worst.compare(id, score).is_gt())
            {
                return Ok(());
            }
            self.0.pop();
        }
        self.0.push(Ranked(VectorHit {
            doc_id: id.to_owned(),
            score,
        }));
        Ok(())
    }

    pub(in crate::routed) fn finish(self) -> Vec<VectorHit> {
        self.0.into_sorted_vec().into_iter().map(|h| h.0).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_merge_breaks_ties_by_id() -> Result<()> {
        let mut top = Top::default();
        top.push(0, "ignored", 1.)?;
        for (id, score) in [("z", 0.), ("y", 0.), ("x", 0.), ("w", 1.), ("a", -1.)] {
            top.push(2, id, score)?;
        }
        assert!(top.push(2, "invalid", f32::NAN).is_err());
        let hits = top.finish();
        assert_eq!(
            hits.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>(),
            ["w", "x"]
        );
        Ok(())
    }
}
