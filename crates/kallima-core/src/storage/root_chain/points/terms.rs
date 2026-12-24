//! Version 1 of the cross-segment body index. Each segment owns a blocked
//! Bloom filter. Transpose its blocks on disk so one term needs only one
//! checksummed page per bounded group, regardless of the number of readers.
use super::*;
use crate::storage::manifest::{Manifest, SegmentRef};
use crate::storage::routing::hash_id;
use crate::types::TOKENIZER_BILINGUAL_BIGRAM;

const BLOCK_BYTES: usize = 64;
const GROUP_BYTES: usize = 32 << 20;
const MAX_BUCKETS: usize = 1024;
const MAX_PAGE: usize = 64 << 10;

// Both masks are powers of two. Low bits select the block (and its page).
// The remaining eight six-bit fields select one bit in each 64-bit lane.
fn blocks(rows: usize) -> usize {
    // Budget up to 64 bits per row before power-of-two rounding. A
    // saturated 1 MiB filter admits extra candidates, never false negatives.
    rows.div_ceil(8).clamp(1, 1 << 14).next_power_of_two()
}

fn bit(hash: u64, lane: usize) -> u64 {
    1 << ((hash >> (16 + 6 * lane)) & 63)
}

#[derive(Default, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Totals {
    pub rows: u64,
    pub docs: u64,
    pub length: u64,
}

impl Totals {
    fn add(&mut self, other: Self) -> Result<()> {
        self.rows = self.rows.checked_add(other.rows).ok_or_else(invalid)?;
        self.docs = self.docs.checked_add(other.docs).ok_or_else(invalid)?;
        self.length = self.length.checked_add(other.length).ok_or_else(invalid)?;
        Ok(())
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Summary {
    del_gen: u64,
    counts: Totals,
    expires: Option<i64>,
    from: Option<i64>,
    until: Option<i64>,
}

pub(crate) struct BodyFilter {
    summary: Summary,
    data: Vec<[u64; 8]>,
}

impl BodyFilter {
    pub(crate) fn new(rows: usize, del_gen: u64) -> Self {
        Self {
            summary: Summary {
                del_gen,
                ..Default::default()
            },
            data: vec![[0; 8]; blocks(rows)],
        }
    }

    /// Every live physical row, including empty bodies and future versions.
    /// The intersection of all validity windows is a sufficient condition
    /// for reusing the totals. An empty intersection is perfectly legal.
    pub(crate) fn row(
        &mut self,
        tokens: &[String],
        expires: Option<i64>,
        from: Option<i64>,
        until: Option<i64>,
    ) {
        let s = &mut self.summary;
        s.counts.rows += 1;
        s.counts.docs += u64::from(!tokens.is_empty());
        // KCOL row count and individual token count both fit u32.
        s.counts.length += tokens.len() as u64;
        s.expires = s.expires.into_iter().chain(expires).min();
        s.from = s.from.max(from);
        s.until = s.until.into_iter().chain(until).min();
        let mask = self.data.len() - 1;
        for term in tokens {
            let hash = hash_id(term);
            let block = &mut self.data[hash as usize & mask];
            for (lane, word) in block.iter_mut().enumerate() {
                *word |= bit(hash, lane);
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Group {
    end: usize,
    pages: Vec<Span>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    table: Option<Span>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    totals: Totals,
    segments: Vec<Summary>,
    groups: Vec<Group>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokenizer_v2: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    impacts: impacts::Directory,
}

#[derive(Default)]
pub(super) struct Writer {
    catalog: Catalog,
    pending: Vec<Vec<[u64; 8]>>,
    bytes: usize,
    buckets: usize,
    inline: usize,
}

impl Builder {
    pub(crate) fn add_body_filter(
        &mut self,
        object: usize,
        filter: BodyFilter,
        tokenizer: &str,
    ) -> Result<()> {
        let catalog = &mut self.terms.catalog;
        if catalog.segments.len() != object || self.lengths.len() != object + 1 {
            return Err(invalid());
        }
        if object == 0 && tokenizer != TOKENIZER_BILINGUAL_BIGRAM {
            catalog.tokenizer_v2 = Some(tokenizer.into());
        }
        if catalog.tokenizer() != tokenizer {
            return Err(invalid());
        }
        self.terms.push(&mut self.file, filter)
    }
}

impl Writer {
    fn push(&mut self, file: &mut Packed, filter: BodyFilter) -> Result<()> {
        let bytes = filter.data.len() * BLOCK_BYTES;
        let buckets = filter.data.len().min(MAX_BUCKETS);
        // Even a tiny segment in a heterogeneous group must not turn a
        // term probe into a multi-megabyte download.
        if self.bytes + bytes > GROUP_BYTES
            || (self.bytes != 0 && self.bytes + bytes > self.buckets.min(buckets) * MAX_PAGE)
        {
            self.flush(file)?;
        }
        self.buckets = if self.bytes == 0 {
            buckets
        } else {
            self.buckets.min(buckets)
        };
        self.catalog.totals.add(filter.summary.counts)?;
        self.catalog.segments.push(filter.summary);
        self.pending.push(filter.data);
        self.bytes += bytes;
        Ok(())
    }

    fn flush(&mut self, file: &mut Packed) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let buckets = self.buckets;
        let mut pages = Vec::with_capacity(buckets);
        let mut page = Vec::with_capacity(self.bytes / buckets);
        for bucket in 0..buckets {
            crate::runtime::check_current_interrupt_now()?;
            page.clear();
            for segment in &self.pending {
                for block in segment.iter().skip(bucket).step_by(buckets) {
                    for lane in block {
                        page.extend_from_slice(&lane.to_le_bytes());
                    }
                }
            }
            pages.push(file.page(&page)?);
        }
        // Keep small indexes at two reads (catalog + bucket). Larger ones
        // store page tables separately so the catalog scales with segments,
        // rather than with the number of Bloom buckets.
        let table = if self.inline + pages.len() <= MAX_BUCKETS {
            self.inline += pages.len();
            None
        } else {
            let table = file.page(&encode(&pages)?)?;
            pages = Vec::new();
            Some(table)
        };
        self.catalog.groups.push(Group {
            end: self.catalog.segments.len(),
            pages,
            table,
        });
        self.pending.clear();
        self.bytes = 0;
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        file: &mut Packed,
        count: usize,
        impacts: Impacts,
    ) -> Result<(Option<Span>, bool)> {
        if self.catalog.segments.is_empty() {
            return Ok((None, false));
        }
        if self.catalog.segments.len() != count {
            return Err(invalid());
        }
        self.flush(file)?;
        self.catalog.impacts = impacts.write(file, self.catalog.totals.docs)?;
        Ok((
            Some(file.page(&encode(&self.catalog)?)?),
            !self.catalog.impacts.is_empty(),
        ))
    }
}

impl Index {
    pub(in crate::storage::root_chain) fn has_terms(&self) -> bool {
        self.terms.is_some()
    }
}

impl Root {
    pub(crate) fn has_text_pruning(&self) -> bool {
        self.view
            .legacy_index
            .as_ref()
            .is_some_and(Index::has_terms)
    }
}

pub(crate) struct Pruning {
    pub totals: Totals,
    summaries: Vec<Summary>,
    groups: Vec<Group>,
    end: u64,
    pub(super) impacts: impacts::Directory,
}

impl Pruning {
    pub(crate) fn has_impacts_for(&self, tokens: &[String]) -> bool {
        tokens.iter().all(|token| {
            self.impacts
                .binary_search_by(|entry| entry.0.cmp(token))
                .is_ok()
        })
    }

    pub(crate) fn visible(&self, object: usize, now: i64, at: Option<i64>) -> Option<Totals> {
        let s = self.summaries.get(object)?;
        (s.expires.is_none_or(|t| now < t)
            && at.is_none_or(|t| crate::types::is_valid_at(s.from, s.until, t)))
        .then_some(s.counts)
    }
}

impl Catalog {
    fn tokenizer(&self) -> &str {
        self.tokenizer_v2
            .as_deref()
            .unwrap_or(TOKENIZER_BILINGUAL_BIGRAM)
    }

    fn check(&self, source: &[SegmentRef]) -> Result<()> {
        if self.segments.len() != source.len() || source.is_empty() {
            return Err(invalid());
        }
        let mut totals = Totals::default();
        for (s, r) in self.segments.iter().zip(source) {
            let c = s.counts;
            if r.fulltext_engine != "tantivy-split-v2"
                || r.tokenizer_id != self.tokenizer()
                || s.del_gen != r.del_gen
                || c.rows
                    != r.doc_count
                        .checked_sub(r.deleted_count)
                        .ok_or_else(invalid)? as u64
                || c.docs > c.rows
                || c.length < c.docs
                || c.length > c.docs * u64::from(u32::MAX)
            {
                return Err(invalid());
            }
            totals.add(c)?;
        }
        if totals != self.totals {
            return Err(invalid());
        }
        if self.groups.last().map(|g| g.end) != Some(source.len()) {
            return Err(invalid());
        }
        Ok(())
    }
}

impl Group {
    async fn resolve(
        &mut self,
        log: &RootLog,
        index: &Index,
        refs: &[SegmentRef],
        mut previous: u64,
        end: u64,
    ) -> Result<u64> {
        let limit = if let Some(table) = self.table {
            if !self.pages.is_empty()
                || table.0 < previous
                || table.range(index)?.end > end
                || table.2 as usize > MAX_PAGE
            {
                return Err(invalid());
            }
            self.pages = index.page(log, table).await?;
            table.0
        } else {
            end
        };
        let mut sizes = refs.iter().map(|r| blocks(r.doc_count));
        let buckets = sizes.clone().min().ok_or_else(invalid)?.min(MAX_BUCKETS);
        let size = sizes
            .try_fold(0usize, |n, b| n.checked_add(b * BLOCK_BYTES))
            .ok_or_else(invalid)?;
        if size > GROUP_BYTES || self.pages.len() != buckets || size / buckets > MAX_PAGE {
            return Err(invalid());
        }
        for &span in &self.pages {
            let range = span.range(index)?;
            if range.start < previous || range.end > limit || span.2 as usize != size / buckets {
                return Err(invalid());
            }
            previous = range.end;
        }

        if let Some(table) = self.table {
            if previous != table.0 {
                return Err(invalid());
            }
            return Ok(table.range(index)?.end);
        }
        Ok(previous)
    }
}

fn contains(page: &[u8], block: usize, hash: u64) -> Result<bool> {
    let data = page
        .get(block * BLOCK_BYTES..(block + 1) * BLOCK_BYTES)
        .ok_or_else(invalid)?;
    Ok(data
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .all(|(lane, word)| u64::from_le_bytes(*word) & bit(hash, lane) != 0))
}

impl Group {
    async fn probe<T>(
        &self,
        index: &Index,
        log: &RootLog,
        refs: &[SegmentRef],
        hashes: &[u64],
        candidates: &mut [T],
        record: impl Fn(&mut T, usize, bool) -> bool,
    ) -> Result<()> {
        let buckets = self.pages.len();
        let mut probes = BTreeMap::<usize, Vec<(usize, u64)>>::new();
        for (term, &hash) in hashes.iter().enumerate() {
            probes
                .entry(hash as usize % buckets)
                .or_default()
                .push((term, hash));
        }
        // At most 64 distinct pages, each at most 64 KiB before compression.
        let spans: Vec<_> = probes.keys().map(|&i| self.pages[i]).collect();
        let pages = index.pages(log, &spans).await?;
        for ((span, data), keys) in spans.into_iter().zip(pages).zip(probes.values()) {
            let page = span.decompress(&data)?;
            let mut base = 0;
            for (i, (r, candidate)) in refs.iter().zip(candidates.iter_mut()).enumerate() {
                crate::runtime::check_current_interrupt(i)?;
                let n = blocks(r.doc_count);
                for &(term, hash) in keys {
                    let block = base + (hash as usize % n) / buckets;
                    if record(candidate, term, contains(&page, block, hash)?) {
                        break;
                    }
                }
                base += n / buckets;
            }
        }
        Ok(())
    }
}

impl TextStats {
    pub(crate) async fn pruning(
        &self,
        log: &RootLog,
        source: &Manifest,
        tokens: &[String],
    ) -> Result<Option<Pruning>> {
        let Some(span) = self.index.terms else {
            return Ok(None);
        };
        if !cfg!(feature = "ft-tantivy")
            || tokens.is_empty()
            || tokens.len() > 64
            || tokens.iter().any(|t| t.len() > 256)
        {
            return Ok(None);
        }
        self.check_segments(log, source)?;
        let catalog: Catalog = self.index.page(log, span).await?;
        catalog.check(&source.segments)?;
        let end = impacts::check(&self.index, &catalog.impacts, span.0)?;
        Ok(Some(Pruning {
            totals: catalog.totals,
            summaries: catalog.segments,
            groups: catalog.groups,
            end,
            impacts: catalog.impacts,
        }))
    }

    pub(crate) async fn candidates(
        &self,
        log: &RootLog,
        source: &Manifest,
        plan: &mut Pruning,
        tokens: &[String],
        phrase: bool,
    ) -> Result<Vec<bool>> {
        // An OR survives any positive. A phrase needs every term.
        self.probe(log, source, plan, tokens, phrase, |candidate, _, found| {
            if found != phrase {
                *candidate = !phrase;
                return true;
            }
            false
        })
        .await
    }

    /// Bit i denotes a possible match for query token i. Retain the
    /// per-term evidence from the same grouped reads as an ordinary OR.
    pub(crate) async fn term_masks(
        &self,
        log: &RootLog,
        source: &Manifest,
        plan: &mut Pruning,
        tokens: &[String],
    ) -> Result<Vec<u64>> {
        if tokens.len() > u64::BITS as usize {
            return Err(invalid());
        }
        self.probe(log, source, plan, tokens, 0u64, |mask, term, found| {
            *mask |= u64::from(found) << term;
            false
        })
        .await
    }

    async fn probe<T: Clone>(
        &self,
        log: &RootLog,
        source: &Manifest,
        plan: &mut Pruning,
        tokens: &[String],
        initial: T,
        record: impl Fn(&mut T, usize, bool) -> bool,
    ) -> Result<Vec<T>> {
        let hashes: Vec<_> = tokens.iter().map(|t| hash_id(t)).collect();
        let mut candidates = vec![initial; source.segments.len()];
        let (mut first, mut previous) = (0, 0);
        for group in &mut plan.groups {
            let range = first..group.end;
            let refs = source.segments.get(range.clone()).ok_or_else(invalid)?;
            previous = group
                .resolve(log, &self.index, refs, previous, plan.end)
                .await?;
            group
                .probe(
                    &self.index,
                    log,
                    refs,
                    &hashes,
                    &mut candidates[range],
                    &record,
                )
                .await?;
            first = group.end;
        }
        Ok(candidates)
    }
}

#[cfg(all(test, feature = "ft-tantivy"))]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn transposed_groups_keep_late_terms_and_reject_damaged_directories() -> Result<()> {
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let log = RootLog::bind(store.clone(), "body-groups").await?;
        let mut source = Manifest::new_empty("body-groups", 0);
        let mut builder = Builder::new()?;
        // Two differently sized filters share a page. The tiny last one
        // forces a group boundary rather than one oversized shared page.
        for (i, (id, n)) in [("first", 33_000), ("second", 70_000), ("last", 1)]
            .into_iter()
            .enumerate()
        {
            let mut filter = BodyFilter::new(n, 0);
            filter.row(&[id.into(), "shared".into()], Some(8), Some(2), Some(6));
            for _ in 1..n {
                filter.row(&[], None, None, None);
            }
            let mut lengths = vec![0; n];
            lengths[0] = 2;
            builder.add_lengths(i, id, &lengths)?;
            builder.add_body_filter(i, filter, TOKENIZER_BILINGUAL_BIGRAM)?;
            source.segments.push(SegmentRef {
                seg_id: id.into(),
                fulltext_engine: "tantivy-split-v2".into(),
                vector_engine: "flat-f32-v1".into(),
                tokenizer_id: TOKENIZER_BILINGUAL_BIGRAM.into(),
                size_bytes: 1,
                docs_tail_bytes: None,
                vector_nlist: None,
                scalar_summary: None,
                doc_count: n,
                level: 0,
                del_gen: 0,
                deleted_count: 0,
            });
        }
        let index = builder.publish(&log, 1).await?;
        let span = index.terms.ok_or_else(invalid)?;
        let stats = index
            .read_lengths(&log, index.lengths.ok_or_else(invalid)?)
            .await?;
        let mut catalog: Catalog = index.page(&log, span).await?;
        assert_eq!(catalog.groups.len(), 2);
        assert!(catalog.groups[1].table.is_some());
        let mut keys = vec!["first".to_string(); 64];
        keys[1] = "last".into();
        keys[63] = "shared".into();
        let mut choice = stats
            .pruning(&log, &source, &keys)
            .await?
            .ok_or_else(invalid)?;
        let start = store.metrics().range_gets;
        assert_eq!(
            stats.term_masks(&log, &source, &mut choice, &keys).await?,
            [u64::MAX - 2, 1 << 63, (1 << 63) | 2],
        );
        let grouped = store.metrics().range_gets - start;
        let mut choice = stats
            .pruning(&log, &source, &keys)
            .await?
            .ok_or_else(invalid)?;
        let start = store.metrics().range_gets;
        assert_eq!(
            stats
                .candidates(&log, &source, &mut choice, &keys, false)
                .await?,
            [true; 3]
        );
        assert_eq!(store.metrics().range_gets - start, grouped);
        for (text, phrase, expected) in [
            ("last", false, [false, false, true]),
            ("first second", false, [true, true, false]),
            ("second shared second", true, [false, true, false]),
            ("first last", true, [false; 3]),
            ("shared", false, [true; 3]),
        ] {
            let keys = text
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>();
            let start = store.metrics().range_gets;
            let mut choice = stats
                .pruning(&log, &source, &keys)
                .await?
                .ok_or_else(invalid)?;
            assert_eq!(
                stats
                    .candidates(&log, &source, &mut choice, &keys, phrase)
                    .await?,
                expected
            );
            assert_eq!(choice.totals.rows, 103_001);
            assert_eq!((choice.totals.docs, choice.totals.length), (3, 6));
            assert!(choice.visible(2, 7, Some(2)).is_some());
            assert!(choice.visible(2, 7, Some(6)).is_none());
            assert!(choice.visible(2, 8, None).is_none());
            if keys.len() == 1 {
                assert_eq!(store.metrics().range_gets - start, 4);
            }
        }
        catalog.tokenizer_v2 = Some(crate::types::TOKENIZER_BILINGUAL_BIGRAM_V2.into());
        assert!(catalog.check(&source.segments).is_err());
        catalog.tokenizer_v2 = None;
        catalog.totals.docs += 1;
        assert!(catalog.check(&source.segments).is_err());
        catalog.totals.docs -= 1;
        catalog.groups[0].pages.swap(0, 1);
        assert!(catalog.groups[0]
            .resolve(&log, &index, &source.segments[..2], 0, span.0)
            .await
            .is_err());
        catalog.groups[0].pages.swap(0, 1);
        source.segments[1].del_gen += 1;
        assert!(catalog.check(&source.segments).is_err());
        source.segments.swap(0, 1);
        assert!(stats.check_segments(&log, &source).is_err());
        Ok(())
    }
}
