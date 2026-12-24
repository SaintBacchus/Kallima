//! Exact global BM25 over published body postings and visible incremental rows.
use super::visible::Owners;
use super::*;
use crate::cache::{ActiveSegment, SegmentNeeds};
use crate::runtime::{check_current_interrupt, check_current_interrupt_now as check};
use crate::storage::root_chain::with_scratch_limit;
use crate::types::{tokenize_with, TextHit, TextMatchMode, DEFAULT_TOKENIZER_ID};
use legacy::text::Local;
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
    fn new(q: &RoutedQuery) -> Result<Self> {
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
        let mut tokens = tokenize_with(DEFAULT_TOKENIZER_ID, q.text.as_deref().unwrap_or_default());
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

    fn incremental(&self, corpus: &mut Corpus, doc: Document) -> Result<()> {
        let tokens = tokenize_with(
            DEFAULT_TOKENIZER_ID,
            doc.text.as_deref().unwrap_or_default(),
        );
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
        let result = with_scratch_limit(2 << 30, Box::pin(self.search_body(q, &mut record))).await;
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
        let terms = Arc::new(Terms::new(q)?);
        let mut hits = RoutedHits::default();
        if q.top_k == 0 || terms.tokens.is_empty() || terms.boost == 0. {
            return Ok(hits);
        }
        let log = &self.reader.log;
        let (edits, source, state) = pending::Pending::open(self, None).await?;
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
                    terms.incremental(&mut corpus, doc)?;
                }
                Ok(())
            },
        )
        .await?;
        if let (Some(m), Some(stats)) = (base, stats) {
            let plan = self.negatives.plan(&terms, q, m.segments.len(), record);
            // Do not refetch probabilistic evidence after a complete exact
            // walk. A predicate changes both eligible rows and corpus totals.
            let pruning = if q.filter.is_none() && !plan.has_evidence() {
                stats
                    .pruning(log, m, &terms.tokens, terms.slop.is_some())
                    .await?
            } else {
                None
            };
            let now = self.eval_ts_ms();
            let at = self.validity().eval_at_ms(now);
            let reusable = |object: usize| {
                pruning
                    .as_ref()?
                    .visible(object, now, at)
                    .filter(|_| owners.unchanged(object as u32))
            };
            // Include the exact global corpus once when every segment still
            // has its published visibility, even if all terms are absent.
            let global = pruning
                .as_ref()
                .filter(|_| (0..m.segments.len()).all(|i| reusable(i).is_some()));
            if let Some(index) = global {
                let counts = negative::Summary::try_from(index.totals)?;
                corpus.merge(counts)?;
                hits.indexed_rows += counts.rows;
            }
            for (obj, reference) in m.segments.iter().enumerate() {
                check()?;
                hits.segment_searches += 1;
                if let Some(summary) = plan.absent(obj) {
                    corpus.merge(summary)?;
                    hits.indexed_rows += summary.rows;
                    continue;
                }
                let published = reusable(obj).map(negative::Summary::try_from).transpose()?;
                if let Some(summary) = published {
                    if global.is_none() {
                        corpus.merge(summary)?;
                        hits.indexed_rows += summary.rows;
                    }
                    if pruning.as_ref().is_some_and(|p| !p.candidates[obj]) {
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
        hits.fused = crate::query::rrf_fuse(&hits.text, &[], q.rrf, q.top_k);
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
