//! Exact single-term BM25 impact blocks. Sampling only nominates terms.
//! Every retained block counts the full layer and keeps the smallest IDs
//! in its score equivalence class, independent of the eventual query boost.
use super::terms::Pruning;
use super::*;
use std::collections::{BinaryHeap, HashMap};

pub(crate) const LEADERS: usize = 16;
const TERMS: usize = 128;
const TERM_BYTES: usize = 64;
const ID_BYTES: usize = 64;
// A few very long documents can create thousands of singleton blocks.
// Bound both the per-term directory and the total number of retained IDs.
const BLOCKS: usize = 8192;
const TOTAL_IDS: usize = 2 << 20;

#[derive(Default)]
pub(crate) struct Sample(BTreeMap<String, u32>);

impl Sample {
    // Bounded Misra-Gries counters over distinct terms per sampled body.
    pub(crate) fn observe(&mut self, tokens: Vec<String>) {
        let unique: BTreeSet<_> = tokens
            .into_iter()
            .take(256)
            .filter(|s| s.len() <= TERM_BYTES)
            .collect();
        for token in unique {
            if let Some(n) = self.0.get_mut(&token) {
                *n += 1;
            } else if self.0.len() < 4096 {
                self.0.insert(token, 1);
            } else {
                self.0.retain(|_, n| {
                    *n -= 1;
                    *n != 0
                });
            }
        }
    }

    pub(crate) fn select(self) -> Impacts {
        let mut terms: Vec<_> = self.0.into_iter().collect();
        terms.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        terms.truncate(TERMS);
        let mut impacts = Impacts::default();
        for (name, _) in terms {
            impacts.lookup.insert(name, impacts.terms.len());
            impacts.terms.push(Some(Term::default()));
        }
        impacts
    }
}

#[derive(Default)]
struct Block {
    count: u64,
    ids: BinaryHeap<String>,
}

#[derive(Default)]
struct Term {
    tf: u32,
    retained: usize,
    blocks: BTreeMap<(u32, u32), Block>,
}

#[derive(Default)]
pub(crate) struct Impacts {
    lookup: HashMap<String, usize>,
    terms: Vec<Option<Term>>,
    touched: Vec<usize>,
    retained: usize,
}

impl Impacts {
    pub(crate) fn row(&mut self, id: &str, tokens: &[String]) {
        for token in tokens {
            if let Some(&i) = self.lookup.get(token) {
                if let Some(term) = &mut self.terms[i] {
                    if term.tf == 0 {
                        self.touched.push(i);
                    }
                    term.tf += 1;
                }
            }
        }
        for i in self.touched.drain(..) {
            let slot = &mut self.terms[i];
            let Some(term) = slot else { continue };
            let key = (std::mem::take(&mut term.tf), tokens.len() as u32);
            let add = term
                .blocks
                .get(&key)
                .is_none_or(|block| block.ids.len() < LEADERS);
            // Never re-admit a dropped term. Even one omitted posting could
            // change its IDF or displace the last winner.
            if id.len() > ID_BYTES
                || (add && self.retained == TOTAL_IDS)
                || (term.blocks.len() == BLOCKS && !term.blocks.contains_key(&key))
            {
                self.retained -= term.retained;
                *slot = None;
                continue;
            }
            let block = term.blocks.entry(key).or_default();
            block.count += 1;
            if add {
                term.retained += 1;
                self.retained += 1;
                if block.count == 1 {
                    block.ids.reserve_exact(1);
                }
                block.ids.push(id.to_owned());
            } else if let Some(mut last) = block.ids.peek_mut() {
                if id < last.as_str() {
                    *last = id.to_owned();
                }
            }
        }
    }

    pub(super) fn write(mut self, file: &mut Packed, docs: u64) -> Result<Directory> {
        let mut directory = Vec::new();
        let terms: BTreeMap<_, _> = self.lookup.into_iter().collect();
        for (name, i) in terms {
            let Some(term) = self.terms[i].take() else {
                continue;
            };
            let df: u64 = term.blocks.values().map(|b| b.count).sum();
            if df < docs.div_ceil(100).max(32) {
                continue;
            }
            let start = file.size;
            let mut blocks = Vec::new();
            for ((tf, len), block) in term.blocks {
                crate::runtime::check_current_interrupt_now()?;
                let ids = file.page(&encode(&block.ids.into_sorted_vec())?)?;
                blocks.push(Impact(tf, len, block.count, ids));
            }
            let page = file.page(&encode(&(&name, df, blocks))?)?;
            directory.push((name, start, page));
        }
        Ok(directory)
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Impact(pub u32, pub u32, pub u64, Span);

pub(super) type Directory = Vec<(String, u64, Span)>;

// Check the extent of the impact area before using either it or the
// preceding Bloom pages. Child pages are verified only when addressed.
pub(super) fn check(index: &Index, directory: &Directory, mut end: u64) -> Result<u64> {
    if index.impacts == directory.is_empty()
        || directory.len() > TERMS
        || !directory.windows(2).all(|p| p[0].0 < p[1].0)
    {
        return Err(invalid());
    }
    for (name, start, span) in directory.iter().rev() {
        if name.is_empty()
            || name.len() > TERM_BYTES
            || *start >= span.0
            || span.range(index)?.end != end
            || span.1 > 2 << 20
            || span.2 > 1 << 20
        {
            return Err(invalid());
        }
        end = *start;
    }
    Ok(end)
}

impl Root {
    pub(crate) fn has_text_impacts(&self) -> bool {
        self.view
            .legacy_index
            .as_ref()
            .is_some_and(Index::has_impacts)
    }
}

impl TextStats {
    pub(crate) async fn impacts(
        &self,
        log: &RootLog,
        plan: &Pruning,
        token: &str,
    ) -> Result<Option<(u64, Vec<Impact>)>> {
        let Some((_, start, span)) = plan.impacts.iter().find(|item| item.0 == token) else {
            return Ok(None);
        };
        let (name, df, blocks): (String, u64, Vec<Impact>) = self.index.page(log, *span).await?;
        if name != token
            || df < plan.totals.docs.div_ceil(100).max(32)
            || df > plan.totals.docs
            || blocks.len() > BLOCKS
            || !blocks
                .windows(2)
                .all(|p| (p[0].0, p[0].1) < (p[1].0, p[1].1))
        {
            return Err(invalid());
        }
        let (mut remaining, mut length, mut next) = (df, plan.totals.length, *start);
        for &Impact(tf, len, count, page) in &blocks {
            if tf == 0
                || tf > len
                || count == 0
                || page.0 != next
                || page.1 > 16384
                || page.2 > 8192
            {
                return Err(invalid());
            }
            next = page.range(&self.index)?.end;
            remaining = remaining.checked_sub(count).ok_or_else(invalid)?;
            length = length
                .checked_sub(count.checked_mul(u64::from(len)).ok_or_else(invalid)?)
                .ok_or_else(invalid)?;
        }
        if next != span.0 || remaining != 0 || length < plan.totals.docs - df {
            return Err(invalid());
        }
        Ok(Some((df, blocks)))
    }

    pub(crate) async fn leaders<'a>(
        &self,
        log: &RootLog,
        selected: impl Iterator<Item = &'a Impact>,
    ) -> Result<Vec<Vec<String>>> {
        let groups: Vec<_> = selected.collect();
        let mut result = Vec::with_capacity(groups.len());
        // If a boost causes many scores to round to the same value, cap
        // in-flight compressed data at 1 MiB and still resolve every tie.
        for batch in groups.chunks(64) {
            let spans: Vec<_> = batch.iter().map(|block| block.3).collect();
            let pages = self.index.pages(log, &spans).await?;
            for (block, data) in batch.iter().zip(pages) {
                let ids: Vec<String> = block.3.decode(&data)?;
                if ids.len() as u64 != block.2.min(LEADERS as u64)
                    || !ids.windows(2).all(|p| p[0] < p[1])
                    || ids.iter().any(|id| id.is_empty() || id.len() > ID_BYTES)
                {
                    return Err(invalid());
                }
                result.push(ids);
            }
        }
        let mut seen = BTreeSet::new();
        if result.iter().flatten().any(|id| !seen.insert(id)) {
            return Err(invalid());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_a_term_discards_the_entire_history_and_never_readmits_it() {
        let mut sample = Sample::default();
        sample.observe(vec!["large".into(), "regular".into(), "long".into()]);
        let mut index = sample.select();
        index.row("first", &["long".into()]);
        index.row(&"z".repeat(ID_BYTES + 1), &["long".into()]);
        // Generate distinct real (tf,length) pairs without a huge body.
        let pairs = (1..).flat_map(|len| (1..=len).map(move |tf| (tf, len)));
        for (i, (tf, len)) in pairs.take(BLOCKS + 1).enumerate() {
            let mut tokens = vec!["large".to_string(); tf];
            tokens.resize(len, "other".into());
            index.row(&i.to_string(), &tokens);
            if i + 1 == BLOCKS {
                assert_eq!(index.retained, BLOCKS);
            }
        }
        index.row("last", &["large".into(), "long".into(), "regular".into()]);
        assert!(index.terms[index.lookup["large"]].is_none());
        assert!(index.terms[index.lookup["long"]].is_none());
        assert!(index.terms[index.lookup["regular"]].is_some());
        assert_eq!(index.retained, 1);
    }
}
