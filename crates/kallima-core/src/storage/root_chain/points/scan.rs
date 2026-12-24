//! Sequential use of the primary index, including an inclusive cursor seek.
//! Fetch contiguous compressed pages together, but check every page separately.
use super::*;
mod ahead;
use crate::runtime::check_current_interrupt_now;
use crate::storage::current_io_priority;
pub(crate) use ahead::Ahead;
use std::ops::Range;

impl Span {
    pub(super) fn range(self, index: &Index) -> Result<Range<u64>> {
        let Self(start, len, raw, _) = self;
        let end = start
            .checked_add(u64::from(len))
            .filter(|n| *n <= index.size)
            .ok_or_else(invalid)?;
        if len == 0 || raw as usize > LIMIT || len as usize > LIMIT * 2 {
            return Err(invalid());
        }
        Ok(start..end)
    }

    pub(crate) fn cost(self) -> usize {
        self.1 as usize + self.2 as usize
    }

    pub(crate) fn decode<T: serde::de::DeserializeOwned>(self, bytes: &[u8]) -> Result<T> {
        serde_json::from_slice(&self.decompress(bytes)?).map_err(corrupt)
    }

    pub(super) fn decompress(self, bytes: &[u8]) -> Result<Vec<u8>> {
        if bytes.len() != self.1 as usize || crc32fast::hash(bytes) != self.3 {
            return Err(invalid());
        }
        let page = zstd::bulk::decompress(bytes, self.2 as usize).map_err(corrupt)?;
        if page.len() != self.2 as usize {
            return Err(invalid());
        }
        Ok(page)
    }
}

impl Index {
    pub(super) async fn fences(&self, log: &RootLog) -> Result<Vec<Fence>> {
        let dirs: Vec<Fence> = self.page(log, self.directory).await?;
        if dirs.len() as u64 != self.count.div_ceil((LEAF * FANOUT) as u64) || !ordered(dirs.iter())
        {
            return Err(invalid());
        }
        Ok(dirs)
    }

    pub(super) fn check_branch(
        &self,
        dir: &Fence,
        ordinal: usize,
        leaves: &[Filtered],
    ) -> Result<()> {
        let left = self.count - (ordinal * LEAF * FANOUT) as u64;
        if leaves.len() as u64 != left.div_ceil(LEAF as u64).min(FANOUT as u64)
            || !ordered(leaves.iter().map(|b| &b.0))
            || leaves.first().is_none_or(|f| (f.0).0 != dir.0)
            || leaves.last().is_none_or(|f| (f.0).1 != dir.1)
        {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) fn decode_leaf(&self, fence: &Fence, ordinal: usize, page: &[u8]) -> Result<Leaf> {
        let leaf: Leaf = fence.2.decode(page)?;
        let left = self.count - (ordinal * LEAF) as u64;
        if leaf.len() as u64 != left.min(LEAF as u64)
            || leaf.first().is_none_or(|p| p.0 != fence.0)
            || leaf.last().is_none_or(|p| p.0 != fence.1)
            || leaf.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(invalid());
        }
        Ok(leaf)
    }

    pub(crate) async fn pages(&self, log: &RootLog, spans: &[Span]) -> Result<Vec<Bytes>> {
        check_current_interrupt_now()?;
        let ranges = spans
            .iter()
            .map(|s| s.range(self))
            .collect::<Result<Vec<_>>>()?;
        let reads = log
            .store
            .get_ranges_exact(&self.path(log), &ranges, current_io_priority())
            .await?;
        ranges
            .into_iter()
            .map(|r| {
                let i = reads.partition_point(|part| part.span.end <= r.start);
                let part = reads
                    .get(i)
                    .filter(|p| p.span.start <= r.start && r.end <= p.span.end)
                    .ok_or_else(invalid)?;
                let data = part
                    .data
                    .as_ref()
                    .filter(|v| v.len() as u64 == part.span.end - part.span.start)
                    .ok_or_else(invalid)?;
                Ok(data.slice(
                    (r.start - part.span.start) as usize..(r.end - part.span.start) as usize,
                ))
            })
            .collect()
    }
}

pub(crate) struct LeafScan {
    pub(crate) index: Index,
    dirs: Vec<Fence>,
    next_dir: usize,
    leaves: Vec<Filtered>,
    next_leaf: usize,
    start: Option<String>,
}

fn ordered<'a>(fences: impl Iterator<Item = &'a Fence>) -> bool {
    let mut last = None;
    for f in fences {
        if f.0 > f.1 || last.is_some_and(|p: &String| p >= &f.0) {
            return false;
        }
        last = Some(&f.1);
    }
    true
}

impl RootLog {
    pub(crate) async fn scan_legacy(
        &self,
        root: &Root,
        start: Option<&str>,
    ) -> Result<Option<LeafScan>> {
        self.check_scope(root)?;
        let Some(index) = &root.view.legacy_index else {
            return Ok(None);
        };
        index.check(root.view.legacy_binding()?)?;
        LeafScan::open(index.clone(), self, start).await.map(Some)
    }
}

impl LeafScan {
    pub(super) async fn open(index: Index, log: &RootLog, start: Option<&str>) -> Result<Self> {
        let dirs = index.fences(log).await?;
        let next_dir = dirs.partition_point(|d| start.is_some_and(|k| d.1.as_str() < k));
        Ok(Self {
            index,
            dirs,
            next_dir,
            leaves: Vec::new(),
            next_leaf: 0,
            start: start.map(str::to_owned),
        })
    }

    // A batch ends at a branch boundary or the leaf byte budget. Callers
    // can combine several batches without re-reading the last partial leaf.
    pub(crate) async fn read(&mut self, log: &RootLog, wanted: usize) -> Result<Leaf> {
        if self.next_leaf == self.leaves.len() {
            let Some(dir) = self.dirs.get(self.next_dir) else {
                return Ok(Vec::new());
            };
            let leaves: Vec<Filtered> = self.index.page(log, dir.2).await?;
            self.index.check_branch(dir, self.next_dir, &leaves)?;
            self.next_dir += 1;
            self.next_leaf = leaves
                .partition_point(|p| self.start.as_deref().is_some_and(|k| (p.0).1.as_str() < k));
            self.leaves = leaves;
        }
        let mut cost = 0;
        let mut spans = Vec::new();
        for leaf in self.leaves[self.next_leaf..]
            .iter()
            .take(wanted.div_ceil(LEAF).max(1))
        {
            let span = (leaf.0).2;
            cost += span.cost();
            if cost > LIMIT && !spans.is_empty() {
                break;
            }
            spans.push(span);
        }
        let pages = self.index.pages(log, &spans).await?;
        let mut rows = Vec::new();
        for page in pages {
            check_current_interrupt_now()?;
            let fence = &self.leaves[self.next_leaf].0;
            let ordinal = (self.next_dir - 1) * FANOUT + self.next_leaf;
            let leaf = self.index.decode_leaf(fence, ordinal, &page)?;
            let skip = self
                .start
                .take()
                .map_or(0, |k| leaf.partition_point(|p| p.0 < k));
            rows.extend(leaf.into_iter().skip(skip));
            self.next_leaf += 1;
        }
        Ok(rows)
    }
}
