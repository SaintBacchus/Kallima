//! Build-time navigation hints for the exact lookup path in sparse_terms.
//! Each hint is an ordinary KHOT slice of the original .term file. There is
//! no second dictionary, and readers can use any subset or none of them.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use tantivy::directory::{Directory, MmapDirectory};
use tantivy::termdict::TermDictionary;
use tantivy_fst::raw::Fst;

use super::sparse_terms::{MAX_FST, MIN_FST, NODE_BYTES};

const NODE_BUDGET: usize = 8 * 1024;
const TOP_TERMS: usize = 32;
const PATH_LIMIT: usize = 64;
const MAX_SLICES: usize = 192;

pub(super) type Slice = (String, u64, Vec<u8>);

#[derive(Default)]
pub(super) struct Hints {
    pub navigation: Vec<Slice>,
    pub term_info: Vec<Slice>,
}

/// The body probe runs first, before other field reads are recorded. Match
/// exactly the type, metadata and FST reads from TermDictionary::open.
pub(super) fn collect(
    dir: &MmapDirectory,
    name: &str,
    reads: &[Range<usize>],
    terms: &TermDictionary,
) -> Option<Hints> {
    let [kind, meta, map, ..] = reads else {
        return None;
    };
    if kind.len() != 4
        || meta.len() != 12
        || meta.end != kind.start
        || !(MIN_FST..=MAX_FST).contains(&map.len())
        || map.end > meta.start
    {
        return None;
    }
    let file = dir.open_read(Path::new(name)).ok()?;
    let footer = file.read_bytes_slice(meta.start..kind.end).ok()?;
    let data = file.read_bytes_slice(map.clone()).ok()?;
    if footer[..8] != ((meta.start - map.end) as u64).to_le_bytes()
        || footer[8..12] != 1u32.to_le_bytes()
        || footer[12..] != 1u32.to_le_bytes()
        || data[..8] != 2u64.to_le_bytes()
        || data[8..16] != [0; 8]
        || data[data.len() - 8..] != ((data.len() - 17) as u64).to_le_bytes()
    {
        return None;
    }
    let fst = Fst::new(data.as_slice()).ok()?;
    if fst.len() != terms.num_terms() {
        return None;
    }
    let mut nodes = BTreeMap::new();
    let mut remaining = NODE_BUDGET;
    let mut add = |addr: usize| {
        if addr == 0 {
            return false;
        }
        if nodes.contains_key(&addr) {
            return true;
        }
        let size = fst.node(addr).as_slice().len().max(3);
        if size > NODE_BYTES || size > remaining {
            return false;
        }
        remaining -= size;
        nodes.insert(addr, nodes.len() + 1);
        true
    };
    let root = fst.root();
    if !add(root.addr()) {
        return None;
    }
    for tr in root.transitions() {
        add(tr.addr);
    }

    // Corpus document frequency is available at pack time, without any
    // query logs. Keep a bounded heap of ordinals, not a vocabulary copy.
    let mut top = BinaryHeap::new();
    let mut stream = terms.stream().ok()?;
    while stream.advance() {
        let freq = stream.value().doc_freq;
        if freq > 1 {
            let rank = Reverse((freq, Reverse(stream.term_ord())));
            if top.len() < TOP_TERMS {
                top.push(rank);
            } else if let Some(mut worst) = top.peek_mut() {
                if rank < *worst {
                    *worst = rank;
                }
            }
        }
    }
    let mut popular = Vec::new();
    let mut key = Vec::new();
    for Reverse((_, Reverse(ord))) in top.into_sorted_vec() {
        popular.push(ord);
        if !terms.ord_to_term(ord, &mut key).ok()? {
            return None;
        }
        let mut node = root;
        for &b in key.iter().take(PATH_LIMIT) {
            let addr = node.transition_addr(node.find_input(b)?);
            if !add(addr) {
                break;
            }
            node = fst.node(addr);
        }
    }

    // Complete short, unbranched suffixes below the first two bytes. This
    // also covers rare keys that share a popular prefix, at very low cost.
    let mut short = Vec::new();
    for first in root.transitions().filter(|t| t.addr != 0) {
        if !add(first.addr) {
            continue;
        }
        for second in fst.node(first.addr).transitions() {
            let mut addr = second.addr;
            let mut chain = Vec::new();
            while addr != 0 && chain.len() < 24 {
                let node = fst.node(addr);
                if node.len() != 1 {
                    break;
                }
                chain.push(addr);
                addr = node.transition_addr(0);
            }
            if addr == 0 && chain.iter().copied().all(&mut add) && short.len() < TOP_TERMS {
                // A completed path can answer a positive lookup too. Use the
                // dictionary itself to resolve its original term ordinal.
                key.clear();
                key.extend([first.inp, second.inp]);
                key.extend(chain.iter().map(|&a| fst.node(a).transition(0).inp));
                if let Some(ord) = fst.get(&key) {
                    short.push(ord.value());
                }
            }
        }
    }

    // Nodes encode backwards. Keep the final three bytes even for a one-byte
    // node so a reader can prove its encoded size before using a partial hit.
    let mut spans = vec![(0, 0..16)];
    for (addr, priority) in nodes {
        let start = addr + 1 - fst.node(addr).as_slice().len().max(3);
        let (rank, last) = spans.last_mut()?;
        if start <= last.end {
            last.end = addr + 1;
            *rank = (*rank).min(priority);
        } else {
            spans.push((priority, start..addr + 1));
        }
    }
    // The root is last, immediately followed by the term count and address.
    spans.last_mut()?.1.end = map.len();
    if spans.len() > MAX_SLICES {
        // Bound per-slice KHOT metadata without evicting the root or
        // preferring prefixes just because they sort early in the file.
        spans.sort_unstable_by_key(|(priority, _)| *priority);
        spans.truncate(MAX_SLICES);
        spans.sort_unstable_by_key(|(_, r)| r.start);
    }
    let mut out: Vec<_> = spans
        .into_iter()
        .map(|(_, r)| {
            (
                name.to_owned(),
                (map.start + r.start) as u64,
                data[r].to_vec(),
            )
        })
        .collect();
    out.push((
        name.to_owned(),
        meta.start as u64,
        footer.as_slice().to_vec(),
    ));
    let info = map.end..meta.start;
    let term_info = (info.len() <= super::term_info::MAX_STORE)
        .then(|| file.read_bytes_slice(info).ok())
        .flatten()
        .and_then(|store| {
            super::term_info::collect(
                name,
                map.end,
                store.as_slice(),
                fst.len(),
                popular.into_iter().chain(short),
            )
        })
        .unwrap_or_default();
    Some(Hints {
        navigation: out,
        term_info,
    })
}

/// Translate file-relative KHOT offsets to offsets in one field FST.
#[derive(Clone, Copy)]
pub(super) struct Window<'a> {
    pub start: usize,
    pub slices: &'a [(usize, Arc<[u8]>)],
}

impl<'a> Window<'a> {
    /// A partial hot slice cannot satisfy a directory or packed block read.
    pub fn get(&self, range: Range<usize>) -> Option<&'a [u8]> {
        let start = self.start.checked_add(range.start)?;
        let end = self.start.checked_add(range.end)?;
        let i = self.slices.partition_point(|(off, _)| *off <= start);
        let (base, data) = self.slices.get(i.checked_sub(1)?)?;
        data.get(start - base..end - base)
    }

    /// Number of contiguous original bytes cached immediately before end.
    pub fn covered(&self, end: usize) -> usize {
        let pos = self.start + end;
        let n = self.slices.partition_point(|(off, _)| *off < pos);
        if n == 0 {
            return 0;
        }
        let (off, data) = &self.slices[n - 1];
        if pos - off > data.len() {
            return 0;
        }
        end.min(pos - off)
    }

    pub fn fill(&self, dest: &mut [u8]) -> bool {
        if self.covered(16) < 16 || self.covered(dest.len()) < 16 {
            return false;
        }
        for (off, data) in self.slices {
            let src = self.start.saturating_sub(*off);
            let dst = off.saturating_sub(self.start);
            if src < data.len() && dst < dest.len() {
                let len = (data.len() - src).min(dest.len() - dst);
                dest[dst..dst + len].copy_from_slice(&data[src..src + len]);
            }
        }
        true
    }
}
