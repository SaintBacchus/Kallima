//! Late materialization of the text column in seekable KSG2 document entries.
//! The full docs.kcol path is reserved for complete, normally unpacked files.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use object_store::path::Path as ObjPath;

use super::{
    BlockCacheKey, DiskReservation, LazyDiskTracker, NamespaceCacheManager, SegmentedBlockCache,
};
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_bypass_cache, current_guardrails,
    reserve_current_query_memory, MemoryManager, MemoryPoolKind,
};
use crate::storage::kcol::{DecodedChunk, KcolReader, KCOL_BLOCK_SIZE};
use crate::storage::kseg::{DocsFrame, KsegV2Footer, DOCS_KCOL_FILE};
use crate::storage::{current_io_priority, IoPriority, RangeFetch, StorageClient};

pub(super) const META_FILE: &str = "docs.kcol.meta";
pub(super) const BLOCKS_DIR: &str = "docs_blocks";
const MERGE_WINDOW: u64 = 512 * 1024;

/// Only pay for gaps when removing a complete round of parallel GETs.
/// For a fixed number of requests the cheapest cover joins the smallest gaps:
/// each removed boundary saves one request and adds exactly its gap length.
/// The input is a sorted batch of at most 64 missing compressed frames.
fn bridge_gaps(
    ranges: &mut Vec<Range<u64>>,
    cached: &[u64],
    parallel: usize,
    cost: Option<(u64, u64)>,
    budget: u64,
) -> u64 {
    let Some((startup_us, bytes_per_sec)) = cost else {
        return 0;
    };
    // Ignore sub-5 ms startup (local endpoints / scheduler jitter). Require
    // twice the predicted transfer cost to fit the remaining startup time.
    let saved_per_round = u128::from(startup_us.saturating_sub(5_000)) * u128::from(bytes_per_sec);
    if saved_per_round == 0 || budget == 0 || ranges.len() <= parallel {
        return 0;
    }
    let mut spans = crate::storage::coalesce_ranges(ranges, 0);
    let rounds = spans.len().div_ceil(parallel);
    if rounds <= 1 {
        return 0;
    }
    let mut gaps = Vec::new();
    for (i, pair) in spans.windows(2).enumerate() {
        let gap = pair[0].end..pair[1].start;
        if !cached.iter().any(|offset| gap.contains(offset)) {
            gaps.push((gap.end - gap.start, i));
        }
    }
    gaps.sort_unstable();
    let (mut extra, mut best, mut joined, mut charge) = (0u64, 0u128, 0, 0);
    for (i, &(gap, _)) in gaps.iter().enumerate() {
        extra = extra.saturating_add(gap);
        if extra > budget {
            break;
        }
        let remaining = spans.len() - (i + 1);
        if !remaining.is_multiple_of(parallel) {
            continue;
        }
        let saved = (rounds - remaining / parallel) as u128 * saved_per_round;
        let gain = saved.saturating_sub(u128::from(extra) * 2_000_000);
        if gain > best {
            (best, joined, charge) = (gain, i + 1, extra);
        }
    }
    if joined > 0 {
        // Make selected neighbours contiguous for the caller's final union.
        // CRC, decode and cache admission still use the original frames.
        for &(_, i) in &gaps[..joined] {
            spans[i + 1].start = spans[i].end;
        }
        *ranges = spans;
    }
    charge
}

fn directory(footer: &KsegV2Footer) -> Result<Vec<DocsFrame>> {
    let invalid = || KallimaError::CorruptArtifact("invalid docs.kcol frame directory".into());
    let entry = footer.entry(DOCS_KCOL_FILE).ok_or_else(invalid)?;
    let frames = footer
        .docs_ranges
        .as_ref()
        .ok_or_else(invalid)?
        .frames(entry)?;
    if frames.len() != footer.meta.doc_count.div_ceil(KCOL_BLOCK_SIZE) + 2 {
        return Err(invalid());
    }
    Ok(frames)
}

// The scheduler can merge adjacent frames. Slice out exactly the bytes covered
// by this frame's CRC before decoding or publishing them.
fn frame_bytes<'a>(spans: &'a [RangeFetch], frame: &DocsFrame) -> Result<&'a [u8]> {
    range_bytes(spans, &frame.range)
}

/// Plan whole text frames only. An indivisible large first frame can exceed
/// the read-ahead window but must still pass normal transport admission.
fn merge_span(frames: &[DocsFrame], page: usize, limit: u64) -> Result<Range<u64>> {
    let invalid = || KallimaError::CorruptArtifact("invalid merge page index".into());
    let first = frames.get(page).ok_or_else(invalid)?;
    let mut span = first.range.clone();
    for frame in &frames[page + 1..] {
        if frame.range.start != span.end {
            return Err(invalid());
        }
        if frame.range.end - span.start > limit {
            break;
        }
        span.end = frame.range.end;
    }
    Ok(span)
}

fn range_bytes<'a>(spans: &'a [RangeFetch], range: &Range<u64>) -> Result<&'a [u8]> {
    spans
        .iter()
        .find_map(|s| {
            if range.start < s.span.start || range.end > s.span.end {
                return None;
            }
            let start = (range.start - s.span.start) as usize;
            let end = (range.end - s.span.start) as usize;
            s.data.as_ref()?.get(start..end)
        })
        .ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("missing or short docs.kcol range {range:?}"))
        })
}

fn decode_frame(
    frame: &DocsFrame,
    wire: &[u8],
    memory: Option<&Arc<MemoryManager>>,
) -> Result<DecodedChunk> {
    // Leave a byte for the decoder's overflow check, avoiding a Vec doubling
    // on the final read. The response is separately owned by the I/O path.
    let mut chunk = DecodedChunk::allocate(memory, frame.raw_len.saturating_add(1))?;
    frame.decode_into(wire, &mut chunk.bytes)?;
    Ok(chunk)
}

pub(super) fn metadata_cached(dir: &Path) -> bool {
    dir.join(DOCS_KCOL_FILE).exists() || dir.join(META_FILE).exists()
}

/// The manifest only sizes the tail GET. Use the checked frame directory to
/// decide whether its response actually contains the complete last frame.
pub(super) struct MetadataRead<'a> {
    first: DocsFrame,
    last: DocsFrame,
    suffix: &'a [u8],
    missing: Range<u64>,
}

impl<'a> MetadataRead<'a> {
    pub(super) fn plan(
        dir: &Path,
        footer: Option<&KsegV2Footer>,
        tail: Option<(u64, &'a [u8])>,
    ) -> Result<Option<Self>> {
        let Some(footer) = footer.filter(|f| f.docs_ranges.is_some() && !metadata_cached(dir))
        else {
            return Ok(None);
        };
        let frames = directory(footer)?;
        let first = frames[0].clone();
        let last = frames[frames.len() - 1].clone();
        let suffix = tail
            .and_then(|(start, bytes)| {
                let s = usize::try_from(last.range.start.saturating_sub(start)).ok()?;
                let e = usize::try_from(last.range.end.checked_sub(start)?).ok()?;
                bytes.get(s..e)
            })
            .unwrap_or_default();
        let missing = last.range.start..last.range.end - suffix.len() as u64;
        Ok(Some(Self {
            first,
            last,
            suffix,
            missing,
        }))
    }

    /// Only join a required, immediately adjacent index read. If the tail
    /// missed the suffix, leave all independent requests free to run in parallel.
    pub(super) fn join_index(&self, index: Range<u64>) -> Option<Range<u64>> {
        (self.missing.is_empty() && !index.is_empty() && index.end == self.first.range.start)
            .then_some(index.start..self.first.range.end)
    }

    /// Fetch the missing frames. An optional adjacent index probe precedes
    /// the first frame in the response and is returned without copying.
    pub(super) async fn fetch(
        &self,
        manager: &NamespaceCacheManager,
        key: &ObjPath,
        dir: &Path,
        joined: Option<Range<u64>>,
    ) -> Result<bytes::Bytes> {
        let storage = &manager.storage;
        let memory = &manager.memory;
        let mut ranges = vec![joined.unwrap_or_else(|| self.first.range.clone())];
        if !self.missing.is_empty() {
            ranges.push(self.missing.clone());
        }
        let len = self
            .first
            .raw_len
            .checked_add(self.last.raw_len)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| KallimaError::CorruptArtifact("KCOL metadata length overflow".into()))?;
        let disk = manager.reserve_disk(&dir.join(META_FILE), len)?;
        let spans = storage
            .get_ranges_exact(key, &ranges, current_io_priority())
            .await?;
        check_current_interrupt_now()?;
        let mut scratch = DecodedChunk::reader_metadata(memory, len)?;
        let data = &mut scratch.bytes;
        self.first
            .decode_into(frame_bytes(&spans, &self.first)?, data)?;
        if self.missing.is_empty() {
            self.last.decode_into(self.suffix, data)?;
        } else {
            let rest = range_bytes(&spans, &self.missing)?;
            if self.suffix.is_empty() {
                self.last.decode_into(rest, data)?;
            } else {
                // A short probe may already have part of the frame. Reassemble
                // before CRC and Zstd validation, without re-reading the overlap.
                let mut joined = DecodedChunk::reader_metadata(
                    memory,
                    self.last.range.end - self.last.range.start,
                )?;
                joined.bytes.extend_from_slice(rest);
                joined.bytes.extend_from_slice(self.suffix);
                self.last.decode_into(&joined, data)?;
            }
        }
        check_current_interrupt_now()?;
        data.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
        disk.write_atomic(storage, data)?;
        // frame_bytes already checked that the first frame lies inside this
        // response, including the bytes up to its starting offset.
        let index_len = self.first.range.start - ranges[0].start;
        match spans.first().and_then(|s| s.data.as_ref()) {
            Some(bytes) if index_len <= bytes.len() as u64 => Ok(bytes.slice(..index_len as usize)),
            _ => Err(KallimaError::CorruptArtifact(
                "missing adjacent index probe".into(),
            )),
        }
    }
}

pub(super) struct LazyDocs {
    key: ObjPath,
    dir: PathBuf,
    storage: Arc<StorageClient>,
    cache: Arc<SegmentedBlockCache>,
    disk: LazyDiskTracker,
    runtime: tokio::runtime::Handle,
    frames: Vec<DocsFrame>,
    doc_count: usize,
    pub(super) max_text_frame_bytes: u64,
}

impl LazyDocs {
    pub(super) fn new(
        manager: &NamespaceCacheManager,
        ns: &str,
        seg_id: &str,
        dir: &Path,
        footer: &KsegV2Footer,
    ) -> Result<Self> {
        let frames = directory(footer)?;
        let max_text_frame_bytes = frames[1..frames.len() - 1]
            .iter()
            .map(|f| f.range.end - f.range.start)
            .max()
            .unwrap_or(0);
        Ok(Self {
            key: manager.storage.segment_key(ns, seg_id),
            dir: dir.join(BLOCKS_DIR),
            storage: manager.storage.clone(),
            cache: manager.block_cache.clone(),
            disk: LazyDiskTracker::new(&manager.residency, ns),
            runtime: tokio::runtime::Handle::try_current()
                .map_err(|err| KallimaError::Storage(err.to_string()))?,
            frames,
            max_text_frame_bytes,
            doc_count: footer.meta.doc_count,
        })
    }

    #[cfg(any(test, feature = "experimental-routing"))]
    pub(super) fn text_frame(&self, page: usize) -> Option<DocsFrame> {
        self.frames.get(page + 1).cloned()
    }

    pub(super) fn frame_bytes(&self) -> u64 {
        (self.frames.capacity() * std::mem::size_of::<DocsFrame>()) as u64
    }

    pub(super) fn open_metadata(
        &self,
        dir: &Path,
        memory: &Arc<crate::runtime::MemoryManager>,
        pool: MemoryPoolKind,
    ) -> Result<KcolReader> {
        let _lengths = memory.try_reserve(pool, (self.frames.len() * size_of::<u64>()) as u64)?;
        let lengths: Vec<_> = self.frames.iter().map(|f| f.raw_len).collect();
        let reader =
            KcolReader::open_accounted(&dir.join(META_FILE), true, Some(&lengths), memory, pool)?;
        if reader.len() != self.doc_count {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol row count differs from segment metadata".into(),
            ));
        }
        Ok(reader)
    }

    // WAL inheritance is sparse. Fetch exactly one CRC-checked frame
    // on the existing runtime, without populating the foreground LRU.
    pub(super) async fn merge_text(&self, reader: &KcolReader, idx: u32) -> Result<Option<String>> {
        check_current_interrupt_now()?;
        let page = idx as usize / KCOL_BLOCK_SIZE;
        let missing = || KallimaError::CorruptArtifact("missing WAL base text frame".into());
        let frame = self.frames[1..self.frames.len() - 1]
            .get(page)
            .ok_or_else(missing)?;
        let wire = self
            .storage
            .get_range_with_priority(&self.key, frame.range.clone(), IoPriority::Background)
            .await?
            .ok_or_else(missing)?;
        check_current_interrupt_now()?;
        let chunk = decode_frame(frame, &wire, reader.memory())?;
        let mut out = [None];
        reader.text_rows(page, &chunk, &[(0, idx)], &mut out)?;
        Ok(out[0].take())
    }

    /// Called on a dedicated background CPU thread. A window belongs to one
    /// merge cursor and never enters the query block cache or the disk LRU.
    /// Storage retains the transfer's memory lease for the lifetime of Bytes.
    pub(super) fn merge_page(
        &self,
        page: usize,
        window: &mut Option<RangeFetch>,
        memory: &Arc<MemoryManager>,
    ) -> Result<DecodedChunk> {
        check_current_interrupt_now()?;
        let pages = &self.frames[1..self.frames.len() - 1];
        let frame = pages
            .get(page)
            .ok_or_else(|| KallimaError::CorruptArtifact("missing KCOL merge frame".into()))?;
        if !window.as_ref().is_some_and(|cached| {
            cached.span.start <= frame.range.start && frame.range.end <= cached.span.end
        }) {
            *window = None;
            let limit = match self.storage.io_config().max_inflight_bytes {
                0 => MERGE_WINDOW,
                n => n.min(MERGE_WINDOW),
            };
            let span = merge_span(pages, page, limit)?;
            let data = self.runtime.block_on(self.storage.get_range_with_priority(
                &self.key,
                span.clone(),
                IoPriority::Background,
            ))?;
            check_current_interrupt_now()?;
            if data.as_ref().map(|b| b.len() as u64) != Some(span.end - span.start) {
                return Err(KallimaError::CorruptArtifact(
                    "missing or short KCOL merge window".into(),
                ));
            }
            *window = Some(RangeFetch { span, data });
        }
        let wire = frame_bytes(window.as_slice(), frame)?;
        decode_frame(frame, wire, Some(memory))
    }

    fn page_path(&self, page: usize) -> PathBuf {
        self.dir.join(format!("p_{page:08}.bin"))
    }

    fn cache_key(&self, page: usize) -> BlockCacheKey {
        BlockCacheKey::new(self.key.as_ref(), format!("docs_{page:08}"))
    }

    fn cached(
        &self,
        page: usize,
        reader: &KcolReader,
        rows: &[(usize, u32)],
        out: &mut [Option<String>],
    ) -> Result<bool> {
        let memory = reader.memory();
        let key = self.cache_key(page);
        let bypass = current_bypass_cache();
        if let Some(chunk) = self.cache.get_leased(&key, bypass) {
            reader.text_rows(page, &chunk, rows, out)?;
            return Ok(true);
        }
        let path = self.page_path(page);
        let frame = &self.frames[page + 1];
        let len = frame.range.end - frame.range.start;
        // Do not read an unbounded damaged file or turn admission failures
        // into cache misses. Pin both buffers only during outer decompression.
        let chunk = {
            let lease = self.disk.lease_disk(&path);
            let Ok(mut file) = fs::File::open(&path) else {
                return Ok(false);
            };
            let corrupt = |file| {
                drop(file);
                lease.discard(&path);
                Ok(false)
            };
            if file.metadata().map(|m| m.len()).ok() != Some(len) {
                return corrupt(file);
            }
            let mut wire = DecodedChunk::allocate(memory, len)?;
            wire.bytes.resize(len as usize, 0);
            if file.read_exact(&mut wire.bytes).is_err() {
                return corrupt(file);
            }
            if KcolReader::needs_stream(frame.raw_len.saturating_add(1)) {
                let result = frame.reader(&wire).and_then(|stream| {
                    reader.stream_text_rows(page, frame.raw_len, stream, rows, out)
                });
                match result {
                    Err(KallimaError::CorruptArtifact(_)) => return Ok(false),
                    Err(e) => return Err(e),
                    Ok(()) => {
                        if !bypass {
                            self.disk.touch(&path);
                        }
                        return Ok(true);
                    }
                }
            }
            match decode_frame(frame, &wire, memory) {
                Ok(chunk) => chunk,
                Err(KallimaError::CorruptArtifact(_)) => return corrupt(file),
                Err(e) => return Err(e),
            }
        };
        reader.text_rows(page, &chunk, rows, out)?;
        if !bypass {
            self.disk.touch(&path);
            self.cache.insert_row(key, &chunk, false);
        }
        Ok(true)
    }

    fn batch_limit(&self) -> u64 {
        // A zero scheduler byte limit means unbounded. Retain our local 1 MiB cap.
        let mut limit = match self.storage.io_config().max_inflight_bytes {
            0 => 1024 * 1024,
            n => n.min(1024 * 1024),
        };
        if let Some(tracker) = current_guardrails() {
            let max = tracker.limits().max_memory_per_query;
            if max != 0 {
                limit = limit.min(max.saturating_sub(tracker.usage().memory_bytes));
            }
        }
        limit
    }

    /// Resolve cache hits on the CPU worker. Plan misses in stable segment
    /// order so the ranking's shared overfetch allowance is deterministic.
    pub(super) fn plan_text_reads<'a>(
        &'a self,
        reader: &'a KcolReader,
        rows: Vec<(usize, u32)>,
        out: &mut [Option<String>],
        gap_budget: &mut u64,
        reads: &mut Vec<TextRead<'a>>,
    ) -> Result<()> {
        let mut groups: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
        for (slot, row) in rows {
            if row as usize >= reader.len() || slot >= out.len() {
                return Err(KallimaError::CorruptArtifact(
                    "KCOL row or output slot out of bounds".into(),
                ));
            }
            groups
                .entry(row as usize / KCOL_BLOCK_SIZE)
                .or_default()
                .push((slot, row));
        }
        let mut pages = VecDeque::new();
        let mut cached = Vec::new();
        for (page, rows) in groups {
            check_current_interrupt_now()?;
            if self.cached(page, reader, &rows, out)? {
                cached.push(self.frames[page + 1].range.start);
            } else {
                pages.push_back((page, rows));
            }
        }

        let limit = self.batch_limit();
        let io = self.storage.io_config();
        let base = reads.len();
        while !pages.is_empty() {
            check_current_interrupt_now()?;
            let mut ranges = Vec::new();
            let mut bytes = 0u64;
            for &(page, _) in &pages {
                let range = &self.frames[page + 1].range;
                let next = bytes.saturating_add(range.end - range.start);
                if next > limit && !ranges.is_empty() {
                    break;
                }
                bytes = next;
                ranges.push(range.clone());
            }
            if *gap_budget > 0 && self.storage.key_provider().is_none() {
                // Encrypted ranges are rounded to KENC blocks on the wire.
                // Only cost plaintext spans when those are the actual GETs.
                let extra = bridge_gaps(
                    &mut ranges,
                    &cached,
                    io.max_parallel_ranges
                        .min(io.max_foreground_concurrency)
                        .max(1),
                    self.storage.range_cost(),
                    (*gap_budget)
                        .min(limit.saturating_sub(bytes))
                        .min(bytes.saturating_mul(2)),
                );
                *gap_budget -= extra;
            }
            // Coalesce only within this object, then schedule each resulting
            // span independently. Gap bytes have no corresponding output rows.
            for span in crate::storage::coalesce_ranges(&ranges, 0) {
                let count =
                    pages.partition_point(|(idx, _)| self.frames[*idx + 1].range.end <= span.end);
                if count == 0 {
                    return Err(KallimaError::CorruptArtifact(
                        "KCOL range covers no requested page".into(),
                    ));
                }
                reads.push(TextRead {
                    source: self,
                    reader,
                    span,
                    ordinal: reads.len() - base,
                    pages: pages.drain(..count).collect(),
                });
            }
        }
        Ok(())
    }
}

type TextPage = (usize, Vec<(usize, u32)>);

pub(super) struct TextRead<'a> {
    source: &'a LazyDocs,
    reader: &'a KcolReader,
    span: Range<u64>,
    ordinal: usize,
    pages: Vec<TextPage>,
}

impl TextRead<'_> {
    fn reserve_pages(&self) -> Vec<Option<DiskReservation>> {
        self.pages
            .iter()
            .map(|(page, _)| {
                if current_bypass_cache() {
                    return None;
                }
                let range = &self.source.frames[*page + 1].range;
                self.source
                    .disk
                    .reserve_disk(&self.source.page_path(*page), range.end - range.start)
                    .ok()
            })
            .collect()
    }

    fn decode(
        &self,
        response: RangeFetch,
        out: &mut [Option<String>],
        writes: Vec<Option<DiskReservation>>,
    ) -> Result<()> {
        for ((page, rows), write) in self.pages.iter().zip(writes) {
            check_current_interrupt_now()?;
            let frame = &self.source.frames[*page + 1];
            let wire = frame_bytes(std::slice::from_ref(&response), frame)?;
            let chunk = if KcolReader::needs_stream(frame.raw_len.saturating_add(1)) {
                self.reader.stream_text_rows(
                    *page,
                    frame.raw_len,
                    frame.reader(wire)?,
                    rows,
                    out,
                )?;
                None
            } else {
                let chunk = decode_frame(frame, wire, self.reader.memory())?;
                self.reader.text_rows(*page, &chunk, rows, out)?;
                Some(chunk)
            };
            if !current_bypass_cache() {
                if let Some(permit) = write {
                    let _ = permit.write_atomic(&self.source.storage, wire);
                }
                if let Some(chunk) = chunk {
                    self.source
                        .cache
                        .insert_row(self.source.cache_key(*page), &chunk, false);
                }
            }
        }
        Ok(())
    }
}

/// Poll on the calling query worker, with its execution context, permits,
/// cancellation and byte accounting. No detached work survives an error.
pub(super) fn fetch_text_reads(
    reads: &mut [TextRead<'_>],
    out: &mut [Option<String>],
) -> Result<()> {
    let Some(first) = reads.first() else {
        return Ok(());
    };
    let runtime = first.source.runtime.clone();
    runtime.block_on(fetch_text_reads_async(reads, out))
}

/// Async point readers must not nest a runtime inside the caller's executor.
pub(super) async fn fetch_text_reads_async(
    reads: &mut [TextRead<'_>],
    out: &mut [Option<String>],
) -> Result<()> {
    // Offer each segment one turn before a second span of any segment.
    // Stable sorting preserves segment order within each round.
    reads.sort_by_key(|read| read.ordinal);
    let mut reads: &[TextRead<'_>] = reads;
    let Some(first) = reads.first() else {
        return Ok(());
    };
    let io = first.source.storage.io_config();
    let parallel = io
        .max_parallel_ranges
        .min(io.max_foreground_concurrency)
        .max(1);
    let priority = current_io_priority();
    while !reads.is_empty() {
        check_current_interrupt_now()?;
        let limit = first.source.batch_limit();
        let mut bytes = 0u64;
        let mut count = 0;
        for read in reads {
            let next = bytes.saturating_add(read.span.end - read.span.start);
            if next > limit && count != 0 {
                break;
            }
            bytes = next;
            count += 1;
        }
        let reservation = Arc::new(reserve_current_query_memory(bytes)?);
        let batch_guard = &reservation;
        let (batch, rest) = reads.split_at(count);
        {
            let mut pending = futures::stream::iter(batch.iter().map(|read| async move {
                check_current_interrupt_now()?;
                let span = read.span.clone();
                let writes = read.reserve_pages();
                let data = read
                    .source
                    .storage
                    .get_range_in_batch(&read.source.key, span.clone(), priority, Some(batch_guard))
                    .await?;
                Ok::<_, KallimaError>((read, RangeFetch { span, data }, writes))
            }))
            .buffer_unordered(parallel);
            while let Some((read, response, writes)) = pending.try_next().await? {
                read.decode(response, out, writes)?;
            }
        }
        reads = rest;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::coalesce_ranges;

    const FAST: Option<(u64, u64)> = Some((20_000, 100_000_000));

    #[test]
    fn compaction_window_never_splits_a_frame_or_lies_about_coverage() -> Result<()> {
        let frames = [40..60, 60..91, 91..100, 100..132].map(|range| DocsFrame {
            range,
            raw_len: 7,
            crc32: 0,
        });
        assert_eq!(merge_span(&frames, 0, 51)?, 40..91);
        assert_eq!(merge_span(&frames, 0, 50)?, 40..60);
        assert_eq!(merge_span(&frames, 1, 12)?, 60..91);
        assert_eq!(merge_span(&frames, 2, 44)?, 91..132);
        assert!(merge_span(&frames, 4, 128).is_err());
        let short = RangeFetch {
            span: 40..91,
            data: Some(bytes::Bytes::from(vec![0; 50])),
        };
        assert!(frame_bytes(&[short], &frames[1]).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn missing_metadata_reserves_expanded_bytes_before_range() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let manager = NamespaceCacheManager::new(
            crate::config::CacheConfig {
                dir: dir.path().to_owned(),
                max_disk_bytes: 203,
                ..Default::default()
            },
            Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?),
            Arc::new(crate::index::default_registry()),
            Arc::new(crate::clock::ManualClock::new(1)),
        )?;
        let frame = |range| DocsFrame {
            range,
            raw_len: 100,
            crc32: 0,
        };
        let metadata = MetadataRead {
            first: frame(3..9),
            last: frame(10..16),
            suffix: &[],
            missing: 10..16,
        };
        let key = manager.storage.segment_key("docs", "test");
        let path = manager.seg_cache_dir("docs", "test");
        assert!(matches!(
            metadata.fetch(&manager, &key, &path, None).await,
            Err(KallimaError::ResourceExhausted {
                pool: "disk_cache",
                requested: 204,
                ..
            })
        ));
        assert_eq!(manager.storage.metrics().range_gets, 0);
        assert_eq!(manager.metrics().disk_reserved_bytes, 0);
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn nested_decoding_pins_each_live_buffer_once() -> Result<()> {
        let raw = vec![42; 4096];
        let inner = zstd::bulk::compress(&raw, 3)?;
        let wire = zstd::bulk::compress(&inner, 3)?;
        let mut frame = DocsFrame {
            range: 0..wire.len() as u64,
            raw_len: inner.len() as u64,
            crc32: crc32fast::hash(&wire),
        };
        let memory = MemoryManager::new(raw.len() as u64);
        let page = decode_frame(&frame, &wire, Some(&memory))?;
        assert_eq!(memory.used_bytes(), frame.raw_len + 1);
        assert_eq!(&*page, inner);
        assert!(matches!(
            DecodedChunk::decode(&page, true, Some(&memory)),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(memory.used_bytes(), frame.raw_len + 1);
        drop(page);
        assert_eq!(memory.used_bytes(), 0);
        frame.crc32 ^= 1;
        assert!(matches!(
            decode_frame(&frame, &wire, Some(&memory)),
            Err(KallimaError::CorruptArtifact(_))
        ));
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn pay_for_only_the_cheapest_complete_rounds() {
        // The first two pages are already contiguous. Six physical requests
        // with two slots can become four at a cost of 20 B, or two for 85 B.
        let input = vec![0..5, 5..10, 20..30, 90..100, 110..120, 155..165, 195..205];
        for (budget, charge, expected) in [
            (
                19,
                0,
                vec![0..10, 20..30, 90..100, 110..120, 155..165, 195..205],
            ),
            (20, 20, vec![0..30, 90..120, 155..165, 195..205]),
            (84, 20, vec![0..30, 90..120, 155..165, 195..205]),
            (85, 85, vec![0..30, 90..205]),
        ] {
            let mut plan = input.clone();
            assert_eq!(bridge_gaps(&mut plan, &[], 2, FAST, budget), charge);
            assert_eq!(coalesce_ranges(&plan, 0), expected);
        }
        let mut plan = input;
        // A cache hit inside the cheapest gap makes that boundary ineligible.
        assert_eq!(bridge_gaps(&mut plan, &[12], 2, FAST, 85), 40);
        assert_eq!(
            coalesce_ranges(&plan, 0),
            [0..10, 20..30, 90..120, 155..205]
        );
    }

    #[test]
    fn changing_bandwidth_or_latency_changes_the_selected_cover() {
        let input = vec![
            0..1_000,
            2_000..3_000,
            4_000..5_000,
            105_000..106_000,
            206_000..207_000,
        ];
        for (parallel, cost, budget, extra) in [
            (2, None, u64::MAX, 0),
            (2, FAST, 0, 0),
            (5, FAST, u64::MAX, 0),
            (2, Some((4_000, 100_000_000)), u64::MAX, 0),
            (2, Some((20_000, 100_000)), u64::MAX, 0),
            (2, Some((20_000, 1_000_000)), u64::MAX, 1_000),
            (2, FAST, u64::MAX, 102_000),
            (1, FAST, u64::MAX, 202_000),
        ] {
            let mut plan = input.clone();
            assert_eq!(bridge_gaps(&mut plan, &[], parallel, cost, budget), extra);
            let actual = coalesce_ranges(&plan, 0);
            assert_eq!(
                actual.iter().map(|r| r.end - r.start).sum::<u64>(),
                5_000 + extra
            );
            assert!(input
                .iter()
                .all(|r| actual.iter().any(|s| s.start <= r.start && r.end <= s.end)));
        }
    }

    #[tokio::test]
    async fn merged_wire_bytes_are_metered_and_frames_checked_independently() -> Result<()> {
        let storage = StorageClient::new(Arc::new(object_store::memory::InMemory::new()), None);
        let key = ObjPath::from("segment.kseg");
        let mut object = Vec::new();
        let mut frames = Vec::new();
        for text in ["first page", "other page"] {
            let encoded = zstd::bulk::compress(text.as_bytes(), 3)?;
            let start = object.len() as u64;
            object.extend_from_slice(&encoded);
            frames.push(DocsFrame {
                range: start..object.len() as u64,
                raw_len: text.len() as u64,
                crc32: crc32fast::hash(&encoded),
            });
            object.extend_from_slice(b"unrequested");
        }
        storage.put_create(&key, object.into()).await?;
        let mut ranges = frames.iter().map(|f| f.range.clone()).collect();
        let extra = bridge_gaps(&mut ranges, &[], 1, FAST, 11);
        assert_eq!(extra, 11);
        let spans = storage
            .get_ranges_exact(&key, &ranges, current_io_priority())
            .await?;
        assert_eq!(spans.len(), 1);
        assert_eq!(storage.metrics().range_gets, 1);
        assert_eq!(storage.metrics().bytes_downloaded, frames[1].range.end);
        for (frame, text) in frames.iter().zip(["first page", "other page"]) {
            let bytes = frame_bytes(&spans, frame)?;
            assert_eq!(frame.decode(bytes)?, text.as_bytes());
            let mut bad = frame.clone();
            bad.crc32 ^= 1;
            assert!(bad.decode(bytes).is_err());
        }
        Ok(())
    }
}
