//! Exact global BM25 over published body postings and visible incremental rows.
use super::visible::Owners;
use super::*;
use crate::cache::{ActiveSegment, SegmentNeeds};
use crate::runtime::{check_current_interrupt, check_current_interrupt_now as check};
use crate::storage::root_chain::{
    points::{Pruning, LEADERS},
    with_scratch_limit,
};
use crate::types::{tokenize_with, TextHit, TextMatchMode};
use legacy::text::{BodyCompatibility, Local};
use rank::Corpus;
mod negative;
mod rank;
pub(super) use negative::Negatives;

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("inconsistent body postings or lengths".into())
}

struct Terms {
    tokens: Vec<String>,
    slop: Option<u32>,
    boost: f32,
}

impl Terms {
    fn new(q: &RoutedQuery, tokenizer: &str) -> Result<Self> {
        if let Some(f) = &q.filter {
            f.validate()?;
        }
        q.validate_rrf()?;
        if q.text.is_none()
            || q.vector.is_some()
            || q.branch_k.is_some_and(|n| n < q.top_k)
            || q.options
                .field_boosts
                .iter()
                .any(|(name, b)| !b.is_finite() || *b < 0. || (name != "text" && *b != 0.))
        {
            return Err(KallimaError::InvalidArgument(
                "expected a body-only BM25 or phrase query".into(),
            ));
        }
        let mut tokens = tokenize_with(tokenizer, q.text.as_deref().unwrap_or_default());
        let slop = match q.options.mode {
            TextMatchMode::Standard => {
                let mut seen = BTreeSet::new();
                tokens.retain(|s| seen.insert(s.clone()));
                None
            }
            TextMatchMode::Phrase { slop } => Some(slop),
            _ => {
                return Err(KallimaError::InvalidArgument(
                    "unsupported routed body query mode".into(),
                ))
            }
        };
        Ok(Self {
            tokens,
            slop,
            boost: q.options.field_boosts.get("text").copied().unwrap_or(1.),
        })
    }

    fn incremental(&self, corpus: &mut Corpus, doc: Document, tokenizer: &str) -> Result<()> {
        let tokens = tokenize_with(tokenizer, doc.text.as_deref().unwrap_or_default());
        let len = u32::try_from(tokens.len()).map_err(|_| damaged())?;
        corpus.include(len)?;
        let tf: Vec<u32> = if let Some(slop) = self.slop {
            let matches =
                crate::index::fulltext::scorer::count_phrase_matches(&tokens, &self.tokens, slop);
            vec![u32::try_from(matches).map_err(|_| damaged())?]
        } else {
            self.tokens
                .iter()
                .map(|q| tokens.iter().filter(|t| *t == q).count() as u32)
                .collect()
        };
        if tf.iter().any(|n| *n > 0) {
            corpus.observe(&doc.id, len, &tf)?;
        }
        Ok(())
    }
}

impl LazySnapshot {
    /// Score a body query on a single cut. Immutable KCOL layers require
    /// prepare_text_index. Use get_many to hydrate the final ranked IDs.
    pub async fn search_text(&self, q: &RoutedQuery) -> Result<RoutedHits> {
        check()?;
        Self::check_cut(&self.reader.log, &self.root).await?;
        let mut record = None;
        let result = with_scratch_limit(2 << 30, Box::pin(self.search_body(q, &mut record)))
            .await
            .map(|mut hits| {
                hits.fused = crate::query::rrf_fuse(&hits.text, &[], q.rrf, q.top_k);
                hits
            });
        Self::check_cut(&self.reader.log, &self.root).await?;
        let hits = result?;
        check()?;
        if let Some(entry) = record {
            self.negatives.publish(entry);
        }
        Ok(hits)
    }

    async fn search_body(
        &self,
        q: &RoutedQuery,
        record: &mut Option<negative::Evidence>,
    ) -> Result<RoutedHits> {
        let tokenizer = self.root.body_tokenizer();
        let terms = Arc::new(Terms::new(q, tokenizer)?);
        let mut hits = RoutedHits::default();
        if q.top_k == 0 || terms.tokens.is_empty() || terms.boost == 0. {
            return Ok(hits);
        }
        let log = &self.reader.log;
        let (edits, source, state) = pending::Pending::open(self, None).await?;
        if let Some(m) = &source {
            BodyCompatibility::for_source(&self.root, m).check()?;
        }
        let stats = log.text_stats(&self.root).await?;
        let base = source.as_ref().filter(|s| !s.segments.is_empty());
        if base.is_some() && stats.is_none() {
            return Err(KallimaError::PreconditionFailed(
                "publish a body length index for the legacy layer".into(),
            ));
        }
        let mut corpus = Corpus::new(&terms)?;
        let owners = Owners::build(
            self,
            edits,
            base,
            stats.as_ref().map_or(0, |s| s.key_count()),
            &state,
            |doc| {
                if q.filter
                    .as_ref()
                    .is_none_or(|f| f.matches_attrs(&doc.attributes))
                {
                    hits.exact_rows += 1;
                    terms.incremental(&mut corpus, doc, tokenizer)?;
                }
                Ok(())
            },
        )
        .await?;
        if let (Some(m), Some(stats)) = (base, stats) {
            let plan = self.negatives.plan(&terms, q, m.segments.len(), record);
            // Do not refetch probabilistic evidence after a complete exact
            // walk. A predicate changes both eligible rows and corpus totals.
            let mut pruning = if q.filter.is_none() && !plan.has_evidence() {
                stats.pruning(log, m, &terms.tokens).await?
            } else {
                None
            };
            let now = self.eval_ts_ms();
            let at = self.validity().eval_at_ms(now);
            let reusable = |index: &Pruning, object: usize| {
                index
                    .visible(object, now, at)
                    .filter(|_| owners.unchanged(object as u32))
            };
            // Resolve the catalog before fetching any Bloom or posting pages.
            // A new ID can change the corpus without masking a single base row.
            let global = pruning
                .as_ref()
                .filter(|p| (0..m.segments.len()).all(|i| reusable(p, i).is_some()))
                .map(|p| p.totals);
            if let (Some(totals), Some(index)) = (global, &pruning) {
                let counts = negative::Summary::try_from(totals)?;
                corpus.merge(counts)?;
                hits.indexed_rows += counts.rows;
                let top = q.branch_k.unwrap_or(q.top_k);
                if top <= LEADERS
                    && hits.exact_rows == 0
                    && terms.slop.is_none()
                    && terms.tokens.len() == 1
                {
                    if let Some((df, blocks)) = stats.impacts(log, index, &terms.tokens[0]).await? {
                        let selected = corpus.competitive(df, blocks, terms.boost, top);
                        let ids = stats
                            .leaders(log, selected.iter().map(|(_, block)| block))
                            .await?;
                        hits.text = rank::merge_leaders(selected, ids, top);
                        hits.posting_candidates = usize::try_from(df).map_err(|_| damaged())?;
                        hits.segment_searches = m.segments.len();
                        return Ok(hits);
                    }
                }
            }
            let candidates = if let Some(p) = &mut pruning {
                stats
                    .candidates(log, m, p, &terms.tokens, terms.slop.is_some())
                    .await?
            } else {
                Vec::new()
            };
            for (obj, reference) in m.segments.iter().enumerate() {
                check()?;
                hits.segment_searches += 1;
                if let Some(summary) = plan.absent(obj) {
                    corpus.merge(summary)?;
                    hits.indexed_rows += summary.rows;
                    continue;
                }
                let published = pruning
                    .as_ref()
                    .and_then(|p| reusable(p, obj))
                    .map(negative::Summary::try_from)
                    .transpose()?;
                if let Some(summary) = published {
                    if global.is_none() {
                        corpus.merge(summary)?;
                        hits.indexed_rows += summary.rows;
                    }
                    if candidates.get(obj) == Some(&false) {
                        if let Some(entry) = record.as_mut() {
                            entry.mark(obj, summary);
                        }
                        continue;
                    }
                }
                let local = self
                    .cache
                    .get_or_try_init(|| async { Local::new(self.reader.store.clone()) })
                    .await?;
                let needs = SegmentNeeds {
                    lazy_ft_ok: true,
                    lazy_docs_ok: true,
                    ..SegmentNeeds::BM25
                };
                let (seg, mut lengths) = tokio::try_join!(
                    local.open(m, reference, needs),
                    stats.lengths(log, obj, &reference.seg_id, reference.doc_count)
                )?;
                let kcol = seg.reader.docs.kcol().ok_or_else(damaged)?;
                let summary = if let Some(counts) = published {
                    // Deleted slots already have a zero in the length index.
                    counts
                } else {
                    let mut summary = negative::Summary::default();
                    for (i, len) in lengths.iter_mut().enumerate() {
                        check_current_interrupt(i)?;
                        let row = i as u32;
                        let hidden = seg.is_idx_deleted(row)
                            || !owners.visible(obj as u32, row)
                            || kcol
                                .timestamps(row)
                                .2
                                .is_some_and(|t| t <= self.eval_ts_ms())
                            || !kcol.is_valid_at(row, self.validity(), self.eval_ts_ms());
                        if hidden {
                            *len = 0;
                            continue;
                        }
                        if let Some(filter) = &q.filter {
                            let mut doc = kcol
                                .load_doc_projected_with_catalog(
                                    row,
                                    false,
                                    true,
                                    None,
                                    Some(&m.column_catalog),
                                )?
                                .ok_or_else(damaged)?;
                            if let Some(schema) = &state.schema {
                                schema.apply_read_defaults(&mut doc.attributes, None);
                            }
                            if !filter.matches_attrs(&doc.attributes) {
                                *len = 0;
                                continue;
                            }
                        }
                        summary.rows += 1;
                        if *len > 0 {
                            summary.docs += 1;
                            // A physical segment has at most u32::MAX rows.
                            summary.length += u64::from(*len);
                        }
                    }
                    hits.indexed_rows += summary.rows;
                    corpus.merge(summary)?;
                    summary
                };
                let matched =
                    postings(local.clone(), seg, terms.clone(), lengths, &mut corpus).await?;
                if let Some(entry) = record.as_mut().filter(|_| !matched) {
                    entry.mark(obj, summary);
                }
            }
        }
        corpus.finish(&terms, q.branch_k.unwrap_or(q.top_k), &mut hits)?;
        Ok(hits)
    }
}

// Backends can synchronously fault in posting blocks. Keep this work off
// the async executor. Backpressure also bounds in-flight matching rows.
async fn postings(
    local: Arc<Local>,
    seg: ActiveSegment,
    terms: Arc<Terms>,
    lengths: Vec<u32>,
    corpus: &mut Corpus,
) -> Result<bool> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(128);
    // Standalone routed readers have no KallimaEngine owner. Share one
    // bounded pool across all their snapshots instead of one per namespace.
    use crate::runtime::RuntimeExecutor;
    static EXECUTOR: tokio::sync::OnceCell<RuntimeExecutor> = tokio::sync::OnceCell::const_new();
    let executor = EXECUTOR
        .get_or_try_init(|| async { RuntimeExecutor::new(&Default::default(), None) })
        .await?;
    let task = executor.spawn_query_cpu(move || {
        let _cache = local;
        let reader = seg.reader.ft_reader.as_deref().ok_or_else(damaged)?;
        reader.body_postings(&terms.tokens, terms.slop, &mut |id, tf| {
            let row = seg.reader.docs.get_meta(id).ok_or_else(damaged)?.doc_idx;
            let length = *lengths.get(row as usize).ok_or_else(damaged)?;
            if length != 0 {
                tx.blocking_send((id.to_owned(), length, tf.to_vec()))
                    .map_err(|_| KallimaError::Cancelled("posting consumer dropped".into()))?;
            }
            Ok(())
        })
    });
    let collect = async {
        let mut matched = false;
        while let Some((id, len, tf)) = rx.recv().await {
            check()?;
            corpus.observe(&id, len, &tf)?;
            matched = true;
        }
        Ok(matched)
    };
    let (_, matched) = tokio::try_join!(task, collect)?;
    Ok(matched)
}
