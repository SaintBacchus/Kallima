//! Query-local exact lookups in large Tantivy 0.22 FST dictionaries.
//!
//! Tantivy normally opens a field by reading its entire FST. Here its own
//! dictionary reader still locates each field and interprets the exact
//! term-info blocks and postings at their original ordinals. Only the
//! requested keys can be reached on this private, single-query searcher.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use tantivy::directory::OwnedBytes;
use tantivy::schema::Field;
use tantivy::{ReloadPolicy, Searcher, SegmentReader};
use tantivy_fst::raw::Fst;

use super::tantivy_hotcache::{
    retained_reader_bytes, Ksp2BlockFetcher, FT_RANGE_BLOCK_SIZE as BLOCK,
};
use super::term_hotcache::Window;
use super::term_info;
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
    field_len: u64,
    type_at: Option<u64>,
    info_range: Option<Range<u64>>,
    info: Option<(u64, OwnedBytes)>,
    guard: Option<QueryMemoryGuard>,
    keep_empty: bool,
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
        _guards: Vec<QueryMemoryGuard>,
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
    if !eligible(fetcher.as_ref(), tokens) {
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
    // Do not score independent per-segment queries. Searcher computes BM25
    // statistics across *all* segments, including those without a matching
    // term. Keep a private empty map there, but retain the original token
    // counts, field norms, document addresses and native TopDocs tie order.
    let multi = searcher.segment_readers().len() > 1;
    let mut guards = Vec::new();
    for segment in searcher.segment_readers() {
        match probe(segment, body, fetcher, tokens, multi)? {
            Projection::Full => {} // Unsupported or small field; read normally.
            Projection::Empty if multi => return Ok(Lookup::Full),
            Projection::Empty if can_skip => return Ok(Lookup::Empty),
            Projection::Empty => return Ok(Lookup::BodyEmpty),
            Projection::Hit(guard) => guards.push(guard),
        }
    }
    if guards.is_empty() {
        return Ok(Lookup::Full);
    }
    Ok(Lookup::Projected {
        searcher,
        _guards: guards,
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
        let projection = probe(&reader, body, fetcher, tokens, false)?;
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
    keep_empty: bool,
) -> Result<Projection> {
    check_current_interrupt_now()?;
    struct Restore(Option<Probe>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0.take());
        }
    }
    // A .term is a composite file. Tantivy splits the field's FileSlice
    // *before* requesting FST bytes. Absolute KSP2 bounds alone cannot
    // prevent a bad length from underflowing that split into another field.
    let sizes = segment.space_usage()?;
    let field_bytes = |component: &tantivy::space_usage::PerFieldSpaceUsage| {
        component
            .fields()
            .find(|(f, _)| **f == body)
            .map(|(_, usage)| usage.total().get_bytes())
    };
    let field_len = field_bytes(sizes.termdict()).unwrap_or(0);
    let postings = field_bytes(sizes.postings());
    if postings.is_some_and(|n| n < 8 || field_len < 16) {
        return Err(invalid().into());
    }
    let _restore = Restore(ACTIVE.replace(Some(Probe {
        fetcher: fetcher.clone(),
        keys: tokens.iter().cloned().collect(),
        field_len,
        type_at: None,
        info_range: None,
        info: None,
        guard: None,
        keep_empty,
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
    let Some(p) = ACTIVE.take() else {
        return Ok(Projection::Full);
    };
    // Check the native decoder's result before BM25 can use a corrupt
    // frequency as a miss or slice a posting outside the component.
    if p.info.is_some() {
        let postings = postings.unwrap_or(0).saturating_sub(8);
        let positions = field_bytes(sizes.positions()).unwrap_or(0);
        let with_positions = segment
            .schema()
            .get_field_entry(body)
            .field_type()
            .get_index_record_option()
            == Some(tantivy::schema::IndexRecordOption::WithFreqsAndPositions);
        let index = segment.inverted_index(body).map_err(backend)?;
        for key in p.keys {
            let term = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                index.terms().get(key.as_bytes())
            }))
            .map_err(|_| invalid())??;
            if term.is_some_and(|t| {
                t.doc_freq == 0
                    || t.doc_freq > segment.max_doc()
                    || t.postings_range.is_empty()
                    || t.postings_range.end as u64 > postings
                    || t.positions_range.start > t.positions_range.end
                    || (with_positions && t.positions_range.is_empty())
                    || t.positions_range.end as u64 > positions
            }) {
                return Err(invalid().into());
            }
        }
    }
    Ok(p.guard.map_or(Projection::Full, Projection::Hit))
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
            let extra = info.end - info.start;
            if len < 32 || extra < 16 {
                return Err(invalid());
            }
            // A compact FST can still be followed by a very large store.
            // Reserve both private buffers before touching remote pages.
            let large_store = extra > term_info::MAX_STORE as u64;
            if (len < MIN_FST && !large_store)
                || len > MAX_FST
                || extra > term_info::MAX_PAGED_STORE as u64
                || !fits(len as u64 + SCRATCH + extra)
            {
                return Err(io::Error::other(Stop::Full));
            }
            let reserve = |bytes| {
                reserve_current_query_memory(bytes).map_err(|_| io::Error::other(Stop::Full))
            };
            let _scratch = reserve(SCRATCH)?;
            p.guard = Some(reserve(len as u64 + extra)?);
            return project(fetcher.as_ref(), range, &mut p, extra as usize, hot);
        }
        let data = ordinary()?;
        if p.type_at.take() == Some(range.end)
            && data.len() == 12
            && data[8..] == 1u32.to_le_bytes()
        {
            let mut raw = [0; 8];
            raw.copy_from_slice(&data[..8]);
            let store = u64::from_le_bytes(raw);
            // 12-byte FST footer + 4-byte dictionary type, at least 32
            // bytes for the FST itself and 16 for the TermInfo header.
            if !(16..=p.field_len.saturating_sub(16 + 32)).contains(&store) {
                return Err(invalid());
            }
            let start = range.start.checked_sub(store).ok_or_else(invalid)?;
            p.info_range = Some(start..range.start);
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
    fn missing(&self, addr: usize) -> io::Result<Option<Range<usize>>> {
        let start = addr.saturating_sub(NODE_BYTES - 1);
        let first = (self.range.start + start as u64) / BLOCK;
        let last = (self.range.start + addr as u64) / BLOCK;
        if (first..=last).all(|b| self.loaded.contains(&b)) {
            return Ok(None);
        }
        // The state, optional count and pack sizes are in the final three
        // bytes. Only use the node if the entire backwards encoding is hot.
        // A hit never marks the surrounding 16 KiB block as resident.
        if let Some(hot) = self.hot {
            let available = hot.covered(addr + 1);
            if available >= 3 {
                let len = (self.range.end - self.range.start) as usize;
                let bytes = &self.bytes[..len];
                let size = std::panic::catch_unwind(|| {
                    Fst::new(bytes).map(|fst| fst.node(addr).as_slice().len())
                })
                .map_err(|_| invalid())?
                .map_err(|_| invalid())?;
                if size <= NODE_BYTES && size <= available {
                    return Ok(None);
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
        Ok(Some(range))
    }

    fn load(&mut self, ranges: &[Range<usize>]) -> io::Result<()> {
        let mut ids = BTreeSet::new();
        for range in ranges {
            if range.start >= range.end || range.end > self.bytes.len() {
                return Err(invalid());
            }
            let first = (self.range.start + range.start as u64) / BLOCK;
            let last = (self.range.start + range.end as u64 - 1) / BLOCK;
            ids.extend((first..=last).filter(|b| !self.loaded.contains(b)));
        }
        if ids.is_empty() {
            return Ok(());
        }
        check_current_interrupt_now().map_err(io::Error::other)?;
        let ids: Vec<_> = ids.into_iter().collect();
        let limit = (self.source.prefetch_budget().min(SCRATCH / 2) / BLOCK).max(1) as usize;
        for batch in ids.chunks(limit) {
            self.load_batch(batch)?;
        }
        Ok(())
    }

    fn load_batch(&mut self, ids: &[u64]) -> io::Result<()> {
        let batched = if ids.len() as u64 * BLOCK <= self.source.prefetch_budget() {
            match self.source.fetch_leased_block_set(ids) {
                Err(KallimaError::ResourceExhausted { pool, .. })
                    if pool == crate::runtime::MemoryPoolKind::InflightIo.as_str()
                        || pool
                            == crate::runtime::MemoryPoolKind::BlockAndPartitionCache.as_str() =>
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
                    let mut blocks = self
                        .source
                        .fetch_leased_blocks(id, id)
                        .map_err(io::Error::other)?;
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
        for (&id, data) in ids.iter().zip(blocks) {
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
    // The query guard limits a single request. The global charge covers
    // every concurrently live projection, including slices held by Tantivy.
    // This is an optional plan. Admission pressure falls back to direct reads.
    let reserve = |bytes| {
        source.reserve_reader_bytes(bytes).map_err(|e| match e {
            KallimaError::ResourceExhausted { .. } => io::Error::other(Stop::Full),
            other => io::Error::other(other),
        })
    };
    let output = reserve((len + tail) as u64)?;
    let mut pages = Pages {
        source,
        hot: None,
        range,
        loaded: BTreeSet::new(),
        bytes: vec![0; len + tail],
    };
    let paged = tail > term_info::MAX_STORE;
    if hot.fill(&mut pages.bytes[..len]) {
        pages.hot = Some(hot);
    } else {
        // Older small stores share the root read. Never attach the entire
        // large store to the root when navigation hints are absent.
        let end = if paged { len } else { len + tail };
        pages.load(&[0..16, len.saturating_sub(16 + NODE_BYTES)..end])?;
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
    let terms = u64::from_le_bytes(
        pages.bytes[len - 16..len - 8]
            .try_into()
            .map_err(|_| invalid())?,
    );
    let terms = usize::try_from(terms).map_err(|_| invalid())?;
    let expected = term_info::directory_len(terms)
        .filter(|&n| n <= tail)
        .ok_or_else(invalid)?;

    // Advance every term through resident nodes before asking the scheduler
    // for another round. Each path stops at its first missing node, including
    // the terminal node whose final output is consumed by get(). No child
    // address is inferred from a partially populated page.
    let mut paths: Vec<_> = probe
        .keys
        .iter()
        .map(|key| (key.as_bytes(), len - 17))
        .collect();
    let mut ranges = Vec::new();
    if paged && pages.hot.is_none() {
        ranges.push(len..len + expected);
    }
    loop {
        check_current_interrupt_now().map_err(io::Error::other)?;
        for (remaining, addr) in &mut paths {
            while *addr != 0 {
                if let Some(range) = pages.missing(*addr)? {
                    ranges.push(range);
                    break;
                }
                let Some((&byte, rest)) = remaining.split_first() else {
                    *addr = 0;
                    break;
                };
                let next = std::panic::catch_unwind(|| {
                    let fst = Fst::new(&pages.bytes[..len]).map_err(|_| invalid())?;
                    let node = fst.node(*addr);
                    if node.as_slice().len() > NODE_BYTES {
                        return Err(invalid());
                    }
                    Ok(node.find_input(byte).map(|i| node.transition_addr(i)))
                })
                .map_err(|_| invalid())??;
                let next = next.unwrap_or_default();
                if next >= *addr || (next != 0 && next < 16) {
                    return Err(invalid());
                }
                *addr = next;
                *remaining = rest;
            }
        }
        if ranges.is_empty() {
            break;
        }
        pages.load(&ranges)?;
        ranges.clear();
    }

    let mut hits = Vec::new();
    for key in &probe.keys {
        check_current_interrupt_now().map_err(io::Error::other)?;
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
    if !body_empty || pages.hot.is_none() || probe.keep_empty {
        // The packed directory's 39-byte records bound its temporary
        // Vec<Range<usize>>. Transport blocks have independent leases.
        let _directory = reserve(expected as u64)?;
        if paged {
            let directory = len..len + expected;
            pages.load(std::slice::from_ref(&directory))?;
            let mut ranges = term_info::packed_ranges(
                &pages.bytes[directory],
                terms,
                tail,
                hits.iter().map(|&(_, ord)| ord),
            )
            .ok_or_else(invalid)?;
            for r in &mut ranges {
                *r = len + r.start..len + r.end;
            }
            pages.load(&ranges)?;
        } else {
            let sparse = pages.hot.and_then(|window| {
                term_info::project(
                    window,
                    len,
                    &mut pages.bytes[len..],
                    terms,
                    hits.iter().map(|&(_, ord)| ord),
                )
            });
            let full = sparse.is_none();
            let missing = sparse.unwrap_or(len..len + tail);
            if !missing.is_empty() {
                pages.load(std::slice::from_ref(&missing))?;
            }
            // Missing or unusable KHOT hints select a full small-store
            // read, not an unchecked directory. A zero or stale offset
            // can otherwise route a valid term to another packed block.
            if full {
                term_info::packed_ranges(
                    &pages.bytes[len..len + expected],
                    terms,
                    tail,
                    std::iter::empty(),
                )
                .ok_or_else(invalid)?;
            }
        }
        if pages.bytes[len..len + 8] != ((expected - 16) as u64).to_le_bytes()
            || pages.bytes[len + 8..len + 16] != pages.bytes[len - 16..len - 8]
        {
            return Err(invalid());
        }
    }
    if body_empty && !probe.keep_empty {
        return Err(io::Error::other(Stop::Empty));
    }
    // Never expose a map with missing pages. Emit a complete query-only FST
    // with original ordinals. Keep the FileSlice length by putting unused
    // padding after the header: v2 edges are relative, except the null edge.
    // The builder's node registry and compact FST coexist with the pages.
    // Reserve only for this phase, after all remote blocks were released.
    let _builder = reserve(SCRATCH)?;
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
    if projected.len() != hits.len()
        || hits
            .iter()
            .any(|&(key, ord)| projected.get(key).map(|o| o.value()) != Some(ord))
    {
        return Err(io::Error::other(Stop::Full));
    }
    let bytes = retained_reader_bytes(pages.bytes, output);
    probe.info = Some((pages.range.end, bytes.slice(len..len + tail)));
    Ok(bytes.slice(0..len))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exercise the real Tantivy writer and reader, including the inline
    // reference ordinal of a block, a distant ordinal and the short tail.
    struct Dictionary {
        data: Vec<u8>,
        reads: std::sync::Mutex<Vec<Range<u64>>>,
        memory: Arc<crate::runtime::MemoryManager>,
    }

    impl std::fmt::Debug for Dictionary {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Dictionary")
        }
    }

    impl Ksp2BlockFetcher for Dictionary {
        fn reserve_reader_bytes(
            &self,
            n: u64,
        ) -> Result<Option<crate::runtime::MemoryReservation>> {
            self.memory
                .try_reserve(crate::runtime::MemoryPoolKind::HotReaders, n)
                .map(Some)
        }

        fn total_len(&self) -> u64 {
            self.data.len() as u64
        }
        fn prefetch_budget(&self) -> u64 {
            1 << 20
        }
        fn fetch_blocks(&self, first: u64, last: u64) -> Result<Vec<Arc<[u8]>>> {
            (first..=last)
                .map(|block| {
                    let r = block * BLOCK..((block + 1) * BLOCK).min(self.total_len());
                    self.reads.lock().unwrap().push(r.clone());
                    Ok(Arc::from(&self.data[r.start as usize..r.end as usize]))
                })
                .collect()
        }
    }

    #[test]
    fn native_info_store_boundary_projects_only_complete_requested_blocks() -> io::Result<()> {
        use tantivy::directory::FileSlice;
        use tantivy::postings::TermInfo;
        use tantivy::termdict::{TermDictionary, TermDictionaryBuilder};

        for n in [103_712usize, 103_713, 103_714] {
            let mut builder = TermDictionaryBuilder::create(Vec::new())?;
            let key = |i: usize| {
                format!(
                    "{i:06}x{:016x}",
                    (i as u64).wrapping_mul(6364136223846793005)
                )
            };
            for i in 0..n {
                builder.insert(
                    key(i),
                    &TermInfo {
                        doc_freq: 1,
                        postings_range: i..i + 1,
                        positions_range: i..i + 1,
                    },
                )?;
            }
            let data = builder.finish()?;
            let end = data.len() - 16;
            let size = u64::from_le_bytes(data[end..end + 8].try_into().unwrap()) as usize;
            assert_eq!(size.cmp(&term_info::MAX_STORE), n.cmp(&103_713));
            let map = end - size;
            let memory = crate::runtime::MemoryManager::new(end as u64 + SCRATCH);
            let source = Arc::new(Dictionary {
                data,
                reads: Default::default(),
                memory: memory.clone(),
            });
            let mut probe = Probe {
                fetcher: source.clone(),
                keys: [key(1), key(256), key(n / 2), key(n - 1), "unknown".into()]
                    .into_iter()
                    .collect(),
                field_len: source.total_len(),
                type_at: None,
                info_range: None,
                info: None,
                guard: None,
                keep_empty: false,
            };
            let hot = Window {
                start: 0,
                slices: &[],
            };
            memory.inject_oom_after(0);
            let err = project(source.as_ref(), 0..map as u64, &mut probe, size, hot).unwrap_err();
            assert!(matches!(
                err.get_ref().and_then(|e| e.downcast_ref::<Stop>()),
                Some(Stop::Full)
            ));
            assert!(source.reads.lock().unwrap().is_empty());
            assert_eq!(memory.used_bytes(), 0);
            let fst = project(source.as_ref(), 0..map as u64, &mut probe, size, hot)?;
            let (_, info) = probe.info.take().unwrap();
            assert_eq!(memory.stats().peak_bytes, end as u64 + SCRATCH);
            assert_eq!(memory.used_bytes(), end as u64);
            let mut bytes = fst.as_slice().to_vec();
            drop(fst);
            assert_eq!(memory.used_bytes(), end as u64);
            bytes.extend_from_slice(&info);
            drop(info);
            assert_eq!(memory.used_bytes(), 0);
            bytes.extend_from_slice(&source.data[end..]);
            let full = TermDictionary::open(FileSlice::from(source.data.clone()))?;
            let sparse = TermDictionary::open(FileSlice::from(bytes))?;
            for word in &probe.keys {
                assert_eq!(sparse.get(word)?, full.get(word)?, "{word}");
            }
            let fetched: u64 = source
                .reads
                .lock()
                .unwrap()
                .iter()
                .map(|r| {
                    r.end
                        .min(end as u64)
                        .saturating_sub(r.start.max(map as u64))
                })
                .sum();
            if size > term_info::MAX_STORE {
                assert!(fetched < size as u64 / 2, "term info: {fetched} of {size}");
                let mut corrupt = source.data.clone();
                corrupt[map + 16] = 1; // Invalid first packed-data offset.
                let damaged = Dictionary {
                    data: corrupt,
                    reads: Default::default(),
                    memory: memory.clone(),
                };
                assert!(project(&damaged, 0..map as u64, &mut probe, size, hot).is_err());
                assert_eq!(memory.used_bytes(), 0);
            } else {
                // A legacy split without optional hot slices keeps the old
                // root + whole small-store plan through the exact boundary.
                assert_eq!(fetched, size as u64);
            }
        }
        Ok(())
    }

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
                assert!(pages.missing(root).unwrap().is_none());
                assert!(pages.loaded.is_empty());
            } else {
                let range = pages.missing(root).unwrap().unwrap();
                let err = pages.load(&[range]).unwrap_err();
                assert!(err.to_string().contains("uncached node"));
            }
        }
    }
}
