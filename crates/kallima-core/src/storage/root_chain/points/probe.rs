//! Batch by level, retaining only addresses and references to requested keys.
//! Contiguous pages share a Range, but each page keeps its own CRC and fences.
use super::*;
use crate::runtime::check_current_interrupt_now;

struct Probe<'a> {
    ordinal: usize,
    fence: Fence,
    keys: Vec<&'a str>,
}

fn push<'a>(probes: &mut Vec<Probe<'a>>, ordinal: usize, fence: &Fence, key: &'a str) {
    // Input keys and validated fences are ordered, so a page cannot recur.
    if let Some(last) = probes.last_mut().filter(|p| p.ordinal == ordinal) {
        last.keys.push(key);
    } else {
        probes.push(Probe {
            ordinal,
            fence: fence.clone(),
            keys: vec![key],
        });
    }
}

// Bound both compressed and decoded page bytes. An individually large
// valid page can still make progress by itself.
fn spans(probes: &[Probe<'_>]) -> Vec<Span> {
    let mut out = Vec::new();
    let mut bytes = 0;
    for p in probes.iter().take(64) {
        let page = p.fence.2;
        bytes += page.cost();
        if bytes > LIMIT && !out.is_empty() {
            break;
        }
        out.push(page);
    }
    out
}

impl Index {
    pub(super) async fn locate(
        &self,
        log: &RootLog,
        keys: &BTreeSet<&str>,
    ) -> Result<BTreeMap<String, Location>> {
        let mut hits = BTreeMap::new();
        if keys.is_empty() {
            return Ok(hits);
        }
        let dirs = self.fences(log).await?;
        let mut branches = Vec::new();
        for &key in keys {
            let i = dirs.partition_point(|d| d.1.as_str() < key);
            if let Some(dir) = dirs.get(i).filter(|d| d.covers(key)) {
                push(&mut branches, i, dir, key);
            }
        }
        let mut pending = branches.as_slice();
        while !pending.is_empty() {
            let ranges = spans(pending);
            let (batch, tail) = pending.split_at(ranges.len());
            pending = tail;
            let mut targets = Vec::new();
            let pages = self.pages(log, &ranges).await?;
            for (branch, page) in batch.iter().zip(pages) {
                check_current_interrupt_now()?;
                let leaves: Vec<Filtered> = branch.fence.2.decode(&page)?;
                self.check_branch(&branch.fence, branch.ordinal, &leaves)?;
                for &key in &branch.keys {
                    let j = leaves.partition_point(|p| (p.0).1.as_str() < key);
                    let Some(Filtered(fence, filter)) = leaves.get(j) else {
                        continue;
                    };
                    if fence.covers(key) && bits(key).iter().all(|&(i, mask)| filter[i] & mask != 0)
                    {
                        push(&mut targets, branch.ordinal * FANOUT + j, fence, key);
                    }
                }
            }
            let mut remaining = targets.as_slice();
            while !remaining.is_empty() {
                let ranges = spans(remaining);
                let (batch, tail) = remaining.split_at(ranges.len());
                remaining = tail;
                let pages = self.pages(log, &ranges).await?;
                for (target, page) in batch.iter().zip(pages) {
                    check_current_interrupt_now()?;
                    let rows = self.decode_leaf(&target.fence, target.ordinal, &page)?;
                    for &key in &target.keys {
                        if let Ok(pos) = rows.binary_search_by(|p| p.0.as_str().cmp(key)) {
                            hits.insert(key.to_owned(), rows[pos].1);
                        }
                    }
                }
            }
        }
        Ok(hits)
    }
}
