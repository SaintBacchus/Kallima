//! Query-local exact lookups in large Tantivy 0.22 FST dictionaries.
//!
//! Tantivy normally opens a field by reading its entire FST. Here its own
//! dictionary reader still locates the field, reads the original term-info
//! store and scores the original postings. Only the term -> ordinal map is
//! projected onto the exact keys of a private, single-query searcher.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use tantivy::directory::OwnedBytes;
use tantivy::schema::Field;
use tantivy::{ReloadPolicy, Searcher, SegmentReader};
use tantivy_fst::raw::Fst;

use super::tantivy_hotcache::{Ksp2BlockFetcher, FT_RANGE_BLOCK_SIZE as BLOCK};
use super::term_hotcache::Window;
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_guardrails, reserve_current_query_memory, QueryMemoryGuard,
};

pub(super) const MIN_FST: usize = 256 * 1024;
pub(super) const MAX_FST: usize = 8 * 1024 * 1024;
// FST v2 nodes are encoded backwards from their address. At most 256
// transitions with a byte, two u64s each, a 256-byte index and a trailer.
pub(super) const NODE_BYTES: usize = 5 * 1024;
// Temporary FST builder registry, key buffers and in-flight Range copies.
const SCRATCH: u64 = 2 * 1024 * 1024;

fn fits(bytes: u64) -> bool {
    current_guardrails().is_none_or(|g| {
        let limit = g.limits().max_memory_per_query;
        limit == 0 || bytes <= limit.saturating_sub(g.usage().memory_bytes)
    })
}

struct Probe {
    fetcher: Arc<dyn Ksp2BlockFetcher>,
    keys: BTreeSet<String>,
    type_at: Option<u64>,
    info_range: Option<Range<u64>>,
    info: Option<(u64, OwnedBytes)>,
    guard: Option<QueryMemoryGuard>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Probe>> = const { RefCell::new(None) };
}

pub(super) enum Lookup {
    Full,
    Empty,
    BodyEmpty,
    Projected {
        searcher: Searcher,
        _guard: QueryMemoryGuard,
    },
}

// Private control signal across Tantivy's synchronous io::Result boundary.
// A real I/O error (including WouldBlock) must never be treated as a miss.
#[derive(Debug, thiserror::Error)]
enum Stop {
    #[error("use shared dictionary")]
    Full,
    #[error("no matching body terms")]
    Empty,
}

fn backend(err: tantivy::TantivyError) -> KallimaError {
    check_current_interrupt_now()
        .err()
        .unwrap_or_else(|| KallimaError::Backend {
            engine: "tantivy-split-v2",
            message: err.to_string(),
        })
}

pub(super) fn eligible(fetcher: &dyn Ksp2BlockFetcher, tokens: &[String]) -> bool {
    tokens.len() <= 64
        && tokens.iter().map(String::len).sum::<usize>() <= 4096
        && fetcher.prefetch_budget() >= 4 * BLOCK
        && fits(MIN_FST as u64 + SCRATCH)
}

pub(super) fn open(
    shared: &Searcher,
    body: Field,
    fetcher: &Arc<dyn Ksp2BlockFetcher>,
    tokens: &[String],
    can_skip: bool,
) -> Result<Lookup> {
    if shared.segment_readers().len() != 1 || !eligible(fetcher.as_ref(), tokens) {
        return Ok(Lookup::Full);
    }
    // SegmentReader caches each opened dictionary. A projection must never
    // enter a shared reader, even briefly or on a failed query.
    let reader = shared
        .index()
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .map_err(backend)?;
    let searcher = reader.searcher();
    let [segment] = searcher.segment_readers() else {
        return Ok(Lookup::Full);
    };
    Ok(match probe(segment, body, fetcher, tokens)? {
        Projection::Full => Lookup::Full,
        Projection::Empty if can_skip => Lookup::Empty,
        Projection::Empty => Lookup::BodyEmpty,
        Projection::Hit(guard) => Lookup::Projected {
            searcher,
            _guard: guard,
        },
    })
}

// Unlike a general Tantivy query, our explicit body walk can consume and
// release one private reader at a time. A miss is local to its dictionary.
pub(super) fn walk_segments(
    shared: &Searcher,
    body: Field,
    fetcher: &Arc<dyn Ksp2BlockFetcher>,
    tokens: &[String],
    mut visit: impl FnMut(&SegmentReader) -> Result<()>,
) -> Result<()> {
    let segments = shared.index().searchable_segments().map_err(backend)?;
    if !segments.iter().map(|s| s.id()).eq(shared
        .segment_readers()
        .iter()
        .map(SegmentReader::segment_id))
    {
        return Err(KallimaError::CorruptArtifact(
            "KSP2 segment list changed".into(),
        ));
    }
    for segment in segments {
        check_current_interrupt_now()?;
        let reader = SegmentReader::open(&segment).map_err(backend)?;
        let projection = probe(&reader, body, fetcher, tokens)?;
        if !matches!(projection, Projection::Empty) {
            // A small or unsupported dictionary is opened normally here.
            visit(&reader)?;
        }
        drop(reader);
        drop(projection);
    }
    check_current_interrupt_now()
}

enum Projection {
    Full,
    Empty,
    Hit(QueryMemoryGuard),
}

fn probe(
    segment: &SegmentReader,
    body: Field,
    fetcher: &Arc<dyn Ksp2BlockFetcher>,
    tokens: &[String],
) -> Result<Projection> {
    check_current_interrupt_now()?;
    struct Restore(Option<Probe>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0.take());
        }
    }
    let _restore = Restore(ACTIVE.replace(Some(Probe {
        fetcher: fetcher.clone(),
        keys: tokens.iter().cloned().collect(),
        type_at: None,
        info_range: None,
        info: None,
        guard: None,
    })));
    if let Err(error) = segment.inverted_index(body) {
        check_current_interrupt_now()?;
        if let tantivy::TantivyError::IoError(io) = &error {
            if let Some(stop) = io.get_ref().and_then(|e| e.downcast_ref::<Stop>()) {
                return Ok(match stop {
                    Stop::Full => Projection::Full,
                    Stop::Empty => Projection::Empty,
                });
            }
        }
        return Err(backend(error));
    }
    Ok(ACTIVE
        .take()
        .and_then(|p| p.guard)
        .map_or(Projection::Full, Projection::Hit))
}

// Match only the field dictionary reads made by TermDictionary::open:
// type (4 bytes), info-store size and FST version (12), then the exact
// FST range ending immediately before that store. All other reads pass through.
pub(super) fn read(
    fetcher: &Arc<dyn Ksp2BlockFetcher>,
    range: Range<u64>,
    hot: Window<'_>,
    ordinary: impl FnOnce() -> io::Result<OwnedBytes>,
) -> io::Result<OwnedBytes> {
    // Storage callbacks may reenter the reader. Never borrow TLS across I/O.
    let Some(mut p) = ACTIVE.take() else {
        return ordinary();
    };
    let result = (|| {
        if !Arc::ptr_eq(fetcher, &p.fetcher) {
            return ordinary();
        }
        let len = (range.end - range.start) as usize;
        if let Some((base, data)) = &p.info {
            if range.start >= *base && range.end - base <= data.len() as u64 {
                let start = (range.start - base) as usize;
                return Ok(data.slice(start..start + len));
            }
        }
        if let Some(info) = p.info_range.take().filter(|i| i.start == range.end) {
            if !(MIN_FST..=MAX_FST).contains(&len) || !fits(len as u64 + SCRATCH) {
                return Err(io::Error::other(Stop::Full));
            }
            // The term-info store immediately follows the root. Coalesce
            // small stores into the same request and pin for Tantivy's three
            // subreads even if block cache admission fails.
            let extra = info.end - info.start;
            let tail = if extra <= super::term_info::MAX_STORE as u64
                && extra + 4 * BLOCK <= fetcher.prefetch_budget()
                && fits(len as u64 + SCRATCH + extra)
            {
                extra
            } else {
                0
            };
            let reserve = |bytes| {
                reserve_current_query_memory(bytes).map_err(|_| io::Error::other(Stop::Full))
            };
            let _scratch = reserve(SCRATCH)?;
            p.guard = Some(reserve(len as u64 + tail)?);
            return project(fetcher.as_ref(), range, &mut p, tail as usize, hot);
        }
        let data = ordinary()?;
        if p.type_at.take() == Some(range.end)
            && data.len() == 12
            && data[8..] == 1u32.to_le_bytes()
        {
            let mut raw = [0; 8];
            raw.copy_from_slice(&data[..8]);
            p.info_range = range
                .start
                .checked_sub(u64::from_le_bytes(raw))
                .map(|start| start..range.start);
        } else if data.as_slice() == 1u32.to_le_bytes() {
            p.type_at = Some(range.start);
        }
        Ok(data)
    })();
    ACTIVE.set(Some(p));
    result
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid KSP2 field FST")
}

struct Pages<'a> {
    source: &'a dyn Ksp2BlockFetcher,
    hot: Option<Window<'a>>,
    range: Range<u64>,
    loaded: BTreeSet<u64>,
    bytes: Vec<u8>,
}

impl Pages<'_> {
    fn node(&mut self, addr: usize) -> io::Result<()> {
        let start = addr.saturating_sub(NODE_BYTES - 1);
        let first = (self.range.start + start as u64) / BLOCK;
        let last = (self.range.start + addr as u64) / BLOCK;
        if (first..=last).all(|b| self.loaded.contains(&b)) {
            return Ok(());
        }
        // The state, optional count and pack sizes are in the final three
        // bytes. Only use the node if the entire backwards encoding is hot.
        // A hit never marks the surrounding 16 KiB block as resident.
        if let Some(hot) = self.hot {
            let available = hot.covered(addr + 1);
            if available >= 3 {
                let len = (self.range.end - self.range.start) as usize;
                let size = std::panic::catch_unwind(|| {
                    Fst::new(&self.bytes[..len]).map(|fst| fst.node(addr).as_slice().len())
                })
                .map_err(|_| invalid())?
                .map_err(|_| invalid())?;
                if size <= NODE_BYTES && size <= available {
                    return Ok(());
                }
            }
        }
        // FST children precede their parent. Cover nearby children in the
        // same GET on a path miss, never expand a resident node.
        let window = self
            .source
            .prefetch_budget()
            .min(5 * BLOCK)
            .saturating_sub(BLOCK) as usize;
        let range = start.min((addr + 1).saturating_sub(window))..addr + 1;
        self.load(std::slice::from_ref(&range))
    }

    fn load(&mut self, ranges: &[Range<usize>]) -> io::Result<()> {
        let mut ids = BTreeSet::new();
        for range in ranges {
            let first = (self.range.start + range.start as u64) / BLOCK;
            let last = (self.range.start + range.end as u64 - 1) / BLOCK;
            ids.extend((first..=last).filter(|b| !self.loaded.contains(b)));
        }
        if ids.is_empty() {
            return Ok(());
        }
        check_current_interrupt_now().map_err(io::Error::other)?;
        let ids: Vec<_> = ids.into_iter().collect();
        let batched = if ids.len() as u64 * BLOCK <= self.source.prefetch_budget() {
            match self.source.fetch_block_set(&ids) {
                Err(KallimaError::ResourceExhausted { pool, .. })
                    if pool == crate::runtime::MemoryPoolKind::InflightIo.as_str() =>
                {
                    None
                }
                result => Some(result.map_err(io::Error::other)?),
            }
        } else {
            None
        };
        let blocks = if let Some(blocks) = batched {
            blocks
        } else {
            ids.iter()
                .map(|&id| {
                    let mut blocks = self.source.fetch_blocks(id, id).map_err(io::Error::other)?;
                    if blocks.len() != 1 {
                        return Err(invalid());
                    }
                    blocks.pop().ok_or_else(invalid)
                })
                .collect::<io::Result<Vec<_>>>()?
        };
        check_current_interrupt_now().map_err(io::Error::other)?;
        if blocks.len() != ids.len() {
            return Err(invalid());
        }
        for (id, data) in ids.into_iter().zip(blocks) {
            let start = id * BLOCK;
            if data.len() as u64 != BLOCK.min(self.source.total_len().saturating_sub(start)) {
                return Err(invalid());
            }
            let src = self.range.start.saturating_sub(start) as usize;
            let dst = start.saturating_sub(self.range.start) as usize;
            let n = (BLOCK as usize - src).min(self.bytes.len() - dst);
            self.bytes[dst..dst + n].copy_from_slice(data.get(src..src + n).ok_or_else(invalid)?);
            self.loaded.insert(id);
        }
        Ok(())
    }
}

fn project(
    source: &dyn Ksp2BlockFetcher,
    range: Range<u64>,
    probe: &mut Probe,
    tail: usize,
    hot: Window<'_>,
) -> io::Result<OwnedBytes> {
    let len = (range.end - range.start) as usize;
    let mut pages = Pages {
        source,
        hot: None,
        range,
        loaded: BTreeSet::new(),
        bytes: vec![0; len + tail],
    };
    if hot.fill(&mut pages.bytes[..len]) {
        pages.hot = Some(hot);
    } else {
        // Keep the original combined Range plan for older splits.
        pages.load(&[0..16, len - 16 - NODE_BYTES..len + tail])?;
    }
    let mut root = [0; 8];
    root.copy_from_slice(&pages.bytes[len - 8..len]);
    if pages.bytes[..8] != 2u64.to_le_bytes() || pages.bytes[8..16] != [0; 8] {
        return Err(io::Error::other(Stop::Full));
    }
    if u64::from_le_bytes(root) != (len - 17) as u64 {
        return Err(invalid());
    }

    // Decode only complete nodes using the pinned tantivy-fst version. It
    // assumes trusted offsets, so reject malformed transitions at the boundary.
    let mut hits = Vec::new();
    for key in &probe.keys {
        check_current_interrupt_now().map_err(io::Error::other)?;
        let mut addr = len - 17;
        for &b in key.as_bytes() {
            if addr == 0 {
                break;
            }
            pages.node(addr)?;
            let next = std::panic::catch_unwind(|| {
                let fst = Fst::new(&pages.bytes[..len]).map_err(|_| invalid())?;
                let node = fst.node(addr);
                if node.as_slice().len() > NODE_BYTES {
                    return Err(invalid());
                }
                Ok(node.find_input(b).map(|i| node.transition_addr(i)))
            })
            .map_err(|_| invalid())??;
            let Some(next) = next else {
                break;
            };
            if next >= addr || (next != 0 && next < 16) {
                return Err(invalid());
            }
            addr = next;
        }
        // get() also consults the terminal node for the final output.
        if addr != 0 {
            pages.node(addr)?;
        }
        let ordinal = std::panic::catch_unwind(|| {
            let fst = Fst::new(&pages.bytes[..len]).map_err(|_| invalid())?;
            let ord = fst.get(key).map(|o| o.value());
            if ord.is_some_and(|n| n >= fst.len() as u64) {
                return Err(invalid());
            }
            Ok(ord)
        })
        .map_err(|_| invalid())??;
        if let Some(ord) = ordinal {
            hits.push((key, ord));
        }
    }
    // A hot path can rule out the body clause without fetching any term info.
    // Older splits already loaded it with the root: always check those bytes.
    let body_empty = hits.is_empty();
    if tail > 0 && (!body_empty || pages.hot.is_none()) {
        let terms = u64::from_le_bytes(
            pages.bytes[len - 16..len - 8]
                .try_into()
                .map_err(|_| invalid())?,
        );
        let sparse = pages.hot.and_then(|window| {
            super::term_info::project(
                window,
                len,
                &mut pages.bytes[len..],
                usize::try_from(terms).ok()?,
                hits.iter().map(|&(_, ord)| ord),
            )
        });
        let missing = sparse.unwrap_or(len..len + tail);
        if !missing.is_empty() {
            pages.load(std::slice::from_ref(&missing))?;
        }
        if tail < 16 || pages.bytes[len + 8..len + 16] != pages.bytes[len - 16..len - 8] {
            return Err(invalid());
        }
    }
    if body_empty {
        return Err(io::Error::other(Stop::Empty));
    }
    // Never expose a map with missing pages. Emit a complete query-only FST
    // with original ordinals. Keep the FileSlice length by putting unused
    // padding after the header: v2 edges are relative, except the null edge.
    let mut builder = tantivy_fst::MapBuilder::memory();
    for &(key, ord) in &hits {
        builder.insert(key, ord).map_err(|_| invalid())?;
    }
    let compact = builder.into_inner().map_err(|_| invalid())?;
    if compact.len() > len || compact.len() < 33 {
        return Err(io::Error::other(Stop::Full));
    }
    let dst = len - compact.len() + 16;
    pages.bytes[dst..len].copy_from_slice(&compact[16..]);
    pages.bytes[len - 8..len].copy_from_slice(&root);
    let projected = Fst::new(&pages.bytes[..len]).map_err(|_| invalid())?;
    if hits
        .iter()
        .any(|&(key, ord)| projected.get(key).map(|o| o.value()) != Some(ord))
    {
        return Err(io::Error::other(Stop::Full));
    }
    let bytes = OwnedBytes::new(pages.bytes);
    if tail > 0 {
        probe.info = Some((pages.range.end, bytes.slice(len..len + tail)));
    }
    Ok(bytes.slice(0..len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Cold;
    impl Ksp2BlockFetcher for Cold {
        fn total_len(&self) -> u64 {
            BLOCK
        }
        fn fetch_blocks(&self, _: u64, _: u64) -> Result<Vec<Arc<[u8]>>> {
            Err(KallimaError::Storage("uncached node".into()))
        }
    }

    #[test]
    fn a_partial_node_cannot_answer_a_query() {
        let mut builder = tantivy_fst::MapBuilder::memory();
        for b in b'a'..=b'z' {
            builder.insert([b], u64::from(b - b'a')).unwrap();
        }
        let data = builder.into_inner().unwrap();
        let root = data.len() - 17;
        let size = Fst::new(&data[..]).unwrap().root().as_slice().len();
        assert!(size > 3);
        for cached in [0, 2, 3, size - 1, size] {
            let start = root + 1 - cached;
            let slices = vec![
                (0, Arc::from(&data[..16])),
                (start, Arc::from(&data[start..])),
            ];
            let window = Window {
                start: 0,
                slices: &slices,
            };
            let mut pages = Pages {
                source: &Cold,
                range: 0..data.len() as u64,
                hot: Some(window),
                loaded: BTreeSet::new(),
                bytes: vec![0; data.len()],
            };
            assert!(window.fill(&mut pages.bytes));
            if cached == size {
                pages.node(root).unwrap();
                assert!(pages.loaded.is_empty());
            } else {
                let err = pages.node(root).unwrap_err();
                assert!(err.to_string().contains("uncached node"));
            }
        }
    }
}
