//! Retain only matching rows while global document frequencies accumulate.
//! The bounded spool also handles a query matching the whole collection.
use super::*;
use crate::storage::root_chain::{points::Impact, Spool};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// Share the precise f32 operation order of scorer::score_single_field
// between exhaustive scoring and the block cutoff.
fn idf(n: f32, df: u64) -> f32 {
    let d = df as f32;
    (1.0 + (n - d + 0.5) / (d + 0.5)).ln()
}

const K1: f32 = 1.2;
fn norm(length: u32, average: f32) -> f32 {
    const B: f32 = 0.75;
    K1 * (1.0 - B + B * (length as f32 / average))
}

fn contribution(idf: f32, tf: u32, norm: f32) -> f32 {
    let tf = tf as f32;
    idf * (tf * (K1 + 1.0)) / (tf + norm)
}

struct Ranked(TextHit);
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
        rhs.0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.doc_id.cmp(&rhs.0.doc_id))
    }
}

pub(super) struct Corpus {
    docs: u64,
    length: u64,
    df: Vec<u64>,
    rows: Spool,
    candidates: usize,
}

impl Corpus {
    pub(super) fn new(query: &Terms) -> Result<Self> {
        let n = if query.slop.is_some() {
            1
        } else {
            query.tokens.len()
        };
        Ok(Self {
            docs: 0,
            length: 0,
            df: vec![0; n],
            rows: Spool::new(32768, 8 << 20)?,
            candidates: 0,
        })
    }

    pub(super) fn include(&mut self, length: u32) -> Result<()> {
        if length > 0 {
            self.docs += 1;
            self.length = self
                .length
                .checked_add(u64::from(length))
                .ok_or_else(damaged)?;
        }
        Ok(())
    }

    pub(super) fn merge(&mut self, summary: negative::Summary) -> Result<()> {
        self.docs = self.docs.checked_add(summary.docs).ok_or_else(damaged)?;
        self.length = self
            .length
            .checked_add(summary.length)
            .ok_or_else(damaged)?;
        Ok(())
    }

    pub(super) fn observe(&mut self, id: &str, length: u32, tf: &[u32]) -> Result<()> {
        if length == 0 || tf.len() != self.df.len() || tf.iter().all(|&t| t == 0) {
            return Err(damaged());
        }
        let mut row = length.to_le_bytes().to_vec();
        for (df, &freq) in self.df.iter_mut().zip(tf) {
            *df += u64::from(freq > 0);
            row.extend_from_slice(&freq.to_le_bytes());
        }
        self.rows.insert(id, row)?;
        self.candidates += 1;
        Ok(())
    }

    // Each block score is an exact upper bound for all its members.
    // Include every equal score at the cutoff, even across distinct
    // (tf, length) pairs that round to the same f32.
    pub(super) fn competitive(
        &self,
        df: u64,
        blocks: Vec<Impact>,
        boost: f32,
        top: usize,
    ) -> Vec<(f32, Impact)> {
        let n = self.docs as f32;
        let average = (self.length as f32 / n).max(1.0);
        let weight = idf(n, df);
        let mut ranked: Vec<_> = blocks
            .into_iter()
            .filter_map(|block| {
                let score = contribution(weight, block.0, norm(block.1, average)) * boost;
                (score > 0.).then_some((score, block))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut remaining = top as u64;
        for (score, block) in &ranked {
            remaining = remaining.saturating_sub(block.2);
            if remaining == 0 {
                let end = ranked.partition_point(|(s, _)| s >= score);
                ranked.truncate(end);
                break;
            }
        }
        ranked
    }

    pub(super) fn finish(self, terms: &Terms, top: usize, hits: &mut RoutedHits) -> Result<()> {
        if self.candidates == 0 {
            return Ok(());
        }
        if self.candidates as u64 > self.docs {
            return Err(damaged());
        }
        let n = self.docs as f32;
        let average = (self.length as f32 / n).max(1.0);
        let weight = if terms.slop.is_some() {
            terms.tokens.len() as f32
        } else {
            1.0
        };
        let idfs: Vec<_> = self.df.iter().map(|&df| idf(n, df) * weight).collect();
        let mut heap = BinaryHeap::new();
        let mut seen = 0;
        for row in self.rows.sorted()? {
            crate::runtime::check_current_interrupt(seen)?;
            let (id, raw) = row?;
            let (words, tail) = raw.as_chunks::<4>();
            if !tail.is_empty() || words.len() != idfs.len() + 1 {
                return Err(damaged());
            }
            let norm = norm(u32::from_le_bytes(words[0]), average);
            let mut score = 0.0;
            for (&idf, word) in idfs.iter().zip(&words[1..]) {
                score += contribution(idf, u32::from_le_bytes(*word), norm);
            }
            score *= terms.boost;
            if score > 0.0 {
                heap.push(Ranked(TextHit { doc_id: id, score }));
                if heap.len() > top {
                    heap.pop();
                }
            }
            seen += 1;
        }
        if seen != self.candidates {
            return Err(damaged());
        }
        hits.posting_candidates = seen;
        hits.text = heap.into_sorted_vec().into_iter().map(|v| v.0).collect();
        Ok(())
    }
}

pub(super) fn merge_leaders(
    blocks: Vec<(f32, Impact)>,
    ids: Vec<Vec<String>>,
    top: usize,
) -> Vec<TextHit> {
    let mut heap = BinaryHeap::new();
    for ((score, _), group) in blocks.into_iter().zip(ids) {
        for doc_id in group {
            heap.push(Ranked(TextHit { doc_id, score }));
            if heap.len() > top {
                heap.pop();
            }
        }
    }
    heap.into_sorted_vec().into_iter().map(|v| v.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TOKENIZER_BILINGUAL_BIGRAM;

    #[test]
    fn cutoff_keeps_equal_scores_across_blocks_and_omits_rounded_zero() -> Result<()> {
        let terms = Terms {
            tokens: vec!["term".into()],
            slop: None,
            boost: 1.,
        };
        let mut c = Corpus::new(&terms)?;
        c.docs = 100;
        c.length = 300;
        // At average length three, doubling TF from one to two and
        // increasing length from one to three preserves the exact score.
        let blocks = || -> Result<Vec<Impact>> {
            serde_json::from_str("[[1,1,16,[0,1,1,0]],[1,5,16,[1,1,1,0]],[2,3,16,[2,1,1,0]]]")
                .map_err(|_| damaged())
        };
        let ranked = c.competitive(48, blocks()?, 1., 1);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0.to_bits(), ranked[1].0.to_bits());
        let winners = merge_leaders(ranked, vec![vec!["z".into()], vec!["a".into()]], 1);
        assert_eq!(winners[0].doc_id, "a");
        c.docs = 10_000_000;
        c.length = 3 * c.docs;
        assert!(c.competitive(c.docs, blocks()?, 1., 10).is_empty());
        Ok(())
    }

    #[test]
    fn spill_order_and_tie_cut_match_full_corpus() -> Result<()> {
        let terms = Terms {
            tokens: vec!["a".into(), "b".into()],
            slop: None,
            boost: 0.75,
        };
        let mut c = Corpus::new(&terms)?;
        c.rows = Spool::new(2, 4096)?;
        let mut docs = Vec::new();
        for i in (0..64).rev() {
            let doc = Document {
                id: format!("k{i}"),
                text: Some(["b", "a b", "a a a", "c", "a b b", ""][i % 6].into()),
                ..Default::default()
            };
            terms.incremental(&mut c, doc.clone(), TOKENIZER_BILINGUAL_BIGRAM)?;
            docs.push(doc);
        }
        let mut hits = RoutedHits::default();
        c.finish(&terms, 7, &mut hits)?;
        use crate::index::fulltext::scorer::{
            score_docs_bm25_with_options_checked, FieldTokenizedDoc,
        };
        let corpus: Vec<_> = docs
            .iter()
            .map(|d| FieldTokenizedDoc::from_document(d, TOKENIZER_BILINGUAL_BIGRAM, &[]))
            .collect();
        let mut options = crate::FullTextOptions::default();
        options.field_boosts.insert("text".into(), 0.75);
        let expected = score_docs_bm25_with_options_checked(&terms.tokens, &options, &corpus, 7)?;
        assert_eq!(hits.text, expected);
        assert!(hits.posting_candidates > 7);
        Ok(())
    }
}
