//! Retain only matching rows while global document frequencies accumulate.
//! The bounded spool also handles a query matching the whole collection.
use super::*;
use crate::storage::root_chain::Spool;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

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
        let idfs: Vec<_> = self
            .df
            .iter()
            .map(|&df| {
                let d = df as f32;
                (1.0 + (n - d + 0.5) / (d + 0.5)).ln() * weight
            })
            .collect();
        let mut heap = BinaryHeap::new();
        let mut seen = 0;
        for row in self.rows.sorted()? {
            crate::runtime::check_current_interrupt(seen)?;
            let (id, raw) = row?;
            let (words, tail) = raw.as_chunks::<4>();
            if !tail.is_empty() || words.len() != idfs.len() + 1 {
                return Err(damaged());
            }
            let length = u32::from_le_bytes(words[0]) as f32;
            // Match scorer::score_single_field, including operation order.
            const K1: f32 = 1.2;
            const B: f32 = 0.75;
            let norm = K1 * (1.0 - B + B * (length / average));
            let mut score = 0.0;
            for (&idf, word) in idfs.iter().zip(&words[1..]) {
                let tf = u32::from_le_bytes(*word) as f32;
                score += idf * (tf * (K1 + 1.0)) / (tf + norm);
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

#[cfg(test)]
mod tests {
    use super::*;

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
            terms.incremental(&mut c, doc.clone())?;
            docs.push(doc);
        }
        let mut hits = RoutedHits::default();
        c.finish(&terms, 7, &mut hits)?;
        use crate::index::fulltext::scorer::{
            score_docs_bm25_with_options_checked, FieldTokenizedDoc,
        };
        let corpus: Vec<_> = docs
            .iter()
            .map(|d| FieldTokenizedDoc::from_document(d, DEFAULT_TOKENIZER_ID, &[]))
            .collect();
        let mut options = crate::FullTextOptions::default();
        options.field_boosts.insert("text".into(), 0.75);
        let expected = score_docs_bm25_with_options_checked(&terms.tokens, &options, &corpus, 7)?;
        assert_eq!(hits.text, expected);
        assert!(hits.posting_candidates > 7);
        Ok(())
    }
}
