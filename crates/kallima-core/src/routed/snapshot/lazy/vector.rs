//! One physical scan per vector source at a fixed cut. Historical scores
//! are always reranked with f32, so the exact tail uses the same scale.
use super::visible::Owners;
use super::*;
use crate::cache::delta::score_exact;
use crate::query::rrf_fuse;
use crate::runtime::check_current_interrupt_now as check;
use crate::storage::root_chain::with_scratch_limit;
use crate::types::{validate_vector_space_name, DistanceMetric};
use legacy::vector::{Request, Top};

fn invalid() -> KallimaError {
    KallimaError::InvalidArgument(
        "expected a cosine query with candidate_k >= branch_k >= top_k".into(),
    )
}

impl LazySnapshot {
    /// Rank one primary (None) or named vector space. candidate_k is a
    /// per-segment rerank budget on indexed sources. Unindexed rows and
    /// incremental replacements are scored exactly and reported separately.
    pub async fn search_vector(
        &self,
        q: &RoutedQuery,
        space: Option<&str>,
        candidate_k: usize,
    ) -> Result<RoutedHits> {
        check()?;
        Self::check_cut(&self.reader.log, &self.root).await?;
        let result =
            with_scratch_limit(2 << 30, Box::pin(self.rank_vectors(q, space, candidate_k))).await;
        Self::check_cut(&self.reader.log, &self.root).await?;
        result
    }

    async fn rank_vectors(
        &self,
        q: &RoutedQuery,
        space: Option<&str>,
        candidate_k: usize,
    ) -> Result<RoutedHits> {
        q.validate_rrf()?;
        let k = q.branch_k.unwrap_or(q.top_k);
        if q.text.is_some() || k < q.top_k || candidate_k < k {
            return Err(invalid());
        }
        if let Some(space) = space {
            validate_vector_space_name(space)?;
        }
        if let Some(filter) = &q.filter {
            filter.validate()?;
        }
        let query = q.vector.as_deref().ok_or_else(invalid)?;
        let unit = search::normalized(query)?;
        let mut hits = RoutedHits::default();
        if q.top_k == 0 {
            return Ok(hits);
        }
        let (edits, source, state) = pending::Pending::open(self, None).await?;
        let dim = match space {
            None => state.vector_dim,
            Some(name) => state.named_dims.get(name).copied(),
        };
        if let Some(expected) = dim {
            if expected != query.len() {
                return Err(KallimaError::DimensionMismatch {
                    expected,
                    actual: query.len(),
                });
            }
        }
        let base = source.as_ref().filter(|s| !s.segments.is_empty());
        let count = if base.is_some() {
            self.reader.log.legacy_key_count(&self.root)?
        } else {
            0
        };
        let mut top = Top::default();
        let owners = Owners::build(self, edits, base, count, &state, |row| {
            if q.filter
                .as_ref()
                .is_some_and(|f| !f.matches_attrs(&row.attributes))
            {
                return Ok(());
            }
            let vector = match space {
                None => row.vector.as_ref(),
                Some(name) => row.named_vectors.get(name),
            };
            if let Some(vector) = vector {
                if vector.len() != unit.len() {
                    return Err(KallimaError::DimensionMismatch {
                        expected: vector.len(),
                        actual: unit.len(),
                    });
                }
                top.push(
                    k,
                    &row.id,
                    score_exact(&unit, vector, DistanceMetric::Cosine),
                )?;
                hits.exact_rows += 1;
            }
            Ok(())
        })
        .await?;
        if let Some(source) = base {
            let local = self
                .cache
                .get_or_try_init(|| async { legacy::text::Local::new(self.reader.store.clone()) })
                .await?;
            let req = Request {
                // The full routed plan passes the same normalized input to
                // both the quantized reader and the exact score function.
                unit: &unit,
                space,
                filter: q.filter.as_ref(),
                schema: state.schema.as_ref(),
                now: self.eval_ts_ms(),
                validity: self.validity(),
                k: candidate_k,
            };
            for object in 0..source.segments.len() {
                check()?;
                let rows = req
                    .search(local, source, object, |row| {
                        owners.visible(object as u32, row)
                    })
                    .await?;
                hits.segment_searches += 1;
                hits.indexed_rows += rows.indexed_rows;
                hits.exact_rows += rows.exact_rows;
                hits.vector_searches += rows.vector_searches;
                hits.exact_fallbacks += rows.exact_fallbacks;
                for hit in rows.hits {
                    top.push(k, &hit.doc_id, hit.score)?;
                }
            }
        }
        hits.vector = top.finish();
        hits.fused = rrf_fuse(&[], &hits.vector, q.rrf, q.top_k);
        Ok(hits)
    }

    /// Fuse global rankings, never shard-local ranks. Both branches read
    /// this same immutable root and each validates it after its final I/O.
    pub async fn search_hybrid(
        &self,
        q: &RoutedQuery,
        space: Option<&str>,
        candidate_k: usize,
    ) -> Result<RoutedHits> {
        let k = q.branch_k.unwrap_or(q.top_k);
        if q.text.is_none() || q.vector.is_none() || k < q.top_k || k > candidate_k {
            return Err(invalid());
        }
        let mut branch = q.clone();
        branch.text = None;
        let mut hits = self.search_vector(&branch, space, candidate_k).await?;
        branch.vector = None;
        branch.text.clone_from(&q.text);
        let text = self.search_text(&branch).await?;
        hits.posting_candidates = text.posting_candidates;
        hits.exact_rows += text.exact_rows;
        hits.text = text.text;
        hits.fused = rrf_fuse(&hits.text, &hits.vector, q.rrf, q.top_k);
        Ok(hits)
    }
}
