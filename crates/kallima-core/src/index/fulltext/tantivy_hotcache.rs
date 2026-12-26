//! Quickwit-style `KSPL v2` (`tantivy-split-v2`) single-file split with build-time-recorded
//! zstd `Hotcache` + lazy 16 KiB block-cached `RangeCachedDirectory`.
//!
//! # On-Disk Layout (`ft.idx` stored `EntryEncoding::Raw` inside `.kseg v2`)
//! ```text
//! [raw inner Tantivy files ...][SplitV2Footer JSON][hotcache_zstd (KHOT)][32B KSP2 trailer]
//! ```
//!
//! # 32-Byte `KSP2` Trailer (little-endian)
//! - `[0..8]`   `footer_len: u64`
//! - `[8..16]`  `hotcache_len: u64`
//! - `[16..20]` `payload_crc32: u32` (CRC32 over `[SplitV2Footer JSON || hotcache_zstd]`)
//! - `[20..24]` `version: u32` (`= 2`)
//! - `[24..28]` `reserved: u32` (`= 0`)
//! - `[28..32]` `magic: [u8; 4]` (`= *b"KSP2"`)
//!
//! # Strict 5-Layer Isolation
//! All `tantivy::*` types remain strictly inside `index/fulltext/`. Layer 3 (`cache/`) supplies
//! an opaque [`Ksp2BlockFetcher`] backed by [`crate::cache::block_cache::SegmentedBlockCache`],
//! local `ft_blocks/` disk LRU, and `StorageClient::get_ranges_coalesced` (`IoScheduler v2`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tantivy::directory::error::{DeleteError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, FileHandle, MmapDirectory, OwnedBytes, WatchCallback, WatchHandle, WritePtr,
};
use tantivy::postings::TermInfo;
use tantivy::schema::IndexRecordOption;
use tantivy::{HasLen, Index, InvertedIndexReader, ReloadPolicy};

use crate::error::{KallimaError, Result};
use crate::index::spi::FullTextReader;

use super::tantivy_backend::{resolve_fields, TantivyReader, TOKENIZER_META_FILE, TOKENIZER_NAME};
use super::term_hotcache::{self, Hints, Slice};

pub const KSP2_MAGIC: &[u8; 4] = b"KSP2";
pub const KSP2_VERSION: u32 = 2;
pub const KSP2_TRAILER_LEN: usize = 32;
pub const HOTCACHE_MAGIC: &[u8; 4] = b"KHOT";
pub const HOTCACHE_VERSION: u32 = 1;

/// Aligned remote Range block size (`16 KiB`) for `RangeCachedDirectory` misses.
/// Matches Tantivy's native `16 KiB` compressed store blocks and `4 KiB` FST/sstable blocks,
/// minimizing cold BM25 read amplification (`< 2%` of `ft.idx`) while staying sub-block aligned
/// inside `KENC v1` `64 KiB` AEAD chunks.
pub const FT_RANGE_BLOCK_SIZE: u64 = 16 * 1024;

/// Initial speculative tail probe (`32 KiB`) when hydrating `ft_hotcache.bin` on cold open.
pub const KSP2_INITIAL_TAIL_PROBE_BYTES: u64 = 32 * 1024;

/// Merge recorded hotcache byte ranges separated by at most this gap.
const HOTCACHE_COALESCE_GAP: usize = 1024;

/// Always include full contents of tiny files (`<= 4 KiB`) in `Hotcache`.
const HOTCACHE_TINY_FILE_BYTES: usize = 4096;

/// Cap the extra resident bytes even for highly compressible fast fields.
/// The final wire budget is checked separately against the existing probe.
const MAX_FAST_FILE_BYTES: usize = 64 * 1024;

/// Hard cap on any single non-metadata hotcache slice (raw bytes before zstd compression) so
/// `.term` FSTs compress cleanly into `Hotcache` while multi-MiB postings/store stay remote.
const HOTCACHE_MAX_SINGLE_SLICE_BYTES: usize = 256 * 1024;

/// Opaque 16 KiB aligned block fetcher implemented by Layer 3 (`cache/`).
pub trait Ksp2BlockFetcher: Send + Sync + std::fmt::Debug {
    /// Total byte length of the raw `ft.idx` entry inside `.kseg v2`.
    fn total_len(&self) -> u64;

    /// Fetches aligned `FT_RANGE_BLOCK_SIZE` blocks `first_block..=last_block` (inclusive).
    /// Each returned `Arc<[u8]>` covers `[b * 16 KiB .. min((b + 1) * 16 KiB, total_len)]`.
    fn fetch_blocks(&self, first_block: u64, last_block: u64) -> Result<Vec<Arc<[u8]>>>;

    /// Implementations with a memory budget can attach a lease to each
    /// returned buffer. Existing external fetchers retain their Arc storage.
    fn fetch_leased_blocks(&self, first: u64, last: u64) -> Result<Vec<bytes::Bytes>> {
        Ok(self
            .fetch_blocks(first, last)?
            .into_iter()
            .map(bytes::Bytes::from_owner)
            .collect())
    }

    fn fetch_leased_block_set(&self, blocks: &[u64]) -> Result<Vec<bytes::Bytes>> {
        Ok(self
            .fetch_block_set(blocks)?
            .into_iter()
            .map(bytes::Bytes::from_owner)
            .collect())
    }

    /// Global charge for reader-owned buffers distinct from the source blocks.
    /// Standalone fetchers without an engine budget keep their existing behavior.
    fn reserve_reader_bytes(
        &self,
        _bytes: u64,
    ) -> Result<Option<crate::runtime::MemoryReservation>> {
        Ok(None)
    }

    /// Maximum logical bytes pinned by one query batch. Zero disables planning.
    fn prefetch_budget(&self) -> u64 {
        0
    }

    /// Fetch sorted, unique block IDs, returning one buffer per ID in order.
    fn fetch_block_set(&self, blocks: &[u64]) -> Result<Vec<Arc<[u8]>>> {
        let mut out = Vec::with_capacity(blocks.len());
        for &block in blocks {
            out.extend(self.fetch_blocks(block, block)?);
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ksp2Trailer {
    pub footer_len: u64,
    pub hotcache_len: u64,
    pub payload_crc32: u32,
    pub version: u32,
}

impl Ksp2Trailer {
    pub fn to_bytes(&self) -> [u8; KSP2_TRAILER_LEN] {
        let mut out = [0u8; KSP2_TRAILER_LEN];
        out[0..8].copy_from_slice(&self.footer_len.to_le_bytes());
        out[8..16].copy_from_slice(&self.hotcache_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.payload_crc32.to_le_bytes());
        out[20..24].copy_from_slice(&self.version.to_le_bytes());
        out[24..28].copy_from_slice(&0u32.to_le_bytes());
        out[28..32].copy_from_slice(KSP2_MAGIC);
        out
    }

    pub fn bundle_len(&self) -> Option<u64> {
        self.footer_len
            .checked_add(self.hotcache_len)
            .and_then(|n| n.checked_add(KSP2_TRAILER_LEN as u64))
    }
}

/// Parses a 32-byte `KSP2` trailer from the end of `tail`. Returns `None` if magic != `KSP2`.
pub fn parse_ksp2_trailer(tail: &[u8]) -> Option<Ksp2Trailer> {
    if tail.len() < KSP2_TRAILER_LEN {
        return None;
    }
    let t = &tail[tail.len() - KSP2_TRAILER_LEN..];
    if &t[28..32] != KSP2_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([t[20], t[21], t[22], t[23]]);
    if version != KSP2_VERSION {
        return None;
    }
    let footer_len = u64::from_le_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
    let hotcache_len = u64::from_le_bytes([t[8], t[9], t[10], t[11], t[12], t[13], t[14], t[15]]);
    let payload_crc32 = u32::from_le_bytes([t[16], t[17], t[18], t[19]]);
    Some(Ksp2Trailer {
        footer_len,
        hotcache_len,
        payload_crc32,
        version,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitV2Footer {
    /// Inner Tantivy filename -> `(byte_offset_in_ft_idx, byte_len)`.
    pub entries: HashMap<String, (u64, u64)>,
    #[serde(default)]
    pub tokenizer_id: String,
    #[serde(default)]
    pub raw_hotcache_bytes: u64,
}

type HotSliceList = Vec<(usize, Arc<[u8]>)>;
type HotSliceMap = HashMap<String, HotSliceList>;

/// Decoded in-memory `KSPL v2` metadata + `Hotcache` slice map.
#[derive(Debug, Clone)]
pub struct Ksp2HotcacheBundle {
    pub footer: SplitV2Footer,
    /// Inner filename -> sorted non-overlapping `(file_offset, immutable_bytes)`.
    hot_slices: Arc<HotSliceMap>,
    pub compressed_hotcache_bytes: usize,
}

impl Ksp2HotcacheBundle {
    /// Parses and CRC32-verifies a `[SplitV2Footer JSON][hotcache_zstd][32B KSP2 trailer]` bundle
    /// (the exact bytes stored in `seg_dir/ft_hotcache.bin`).
    pub fn from_bundle_bytes(bundle: &[u8]) -> Result<Self> {
        Self::from_budgeted_bundle(bundle, None)
    }

    pub(crate) fn from_budgeted_bundle(
        bundle: &[u8],
        mut reservation: Option<&mut crate::runtime::MemoryReservation>,
    ) -> Result<Self> {
        let trailer = parse_ksp2_trailer(bundle).ok_or_else(|| {
            KallimaError::CorruptArtifact("invalid or missing KSP2 trailer".into())
        })?;
        let expected_len = trailer
            .bundle_len()
            .ok_or_else(|| KallimaError::CorruptArtifact("KSP2 trailer length overflow".into()))?
            as usize;
        if bundle.len() < expected_len {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KSP2 bundle: got {} bytes, expected at least {expected_len}",
                bundle.len()
            )));
        }
        let start = bundle.len() - expected_len;
        let payload_end = bundle.len() - KSP2_TRAILER_LEN;
        let payload = &bundle[start..payload_end];
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != trailer.payload_crc32 {
            return Err(KallimaError::CorruptArtifact(format!(
                "KSP2 bundle CRC32 mismatch: expected 0x{:08x}, got 0x{:08x}",
                trailer.payload_crc32, actual_crc
            )));
        }
        let fl = trailer.footer_len as usize;
        if let Some(guard) = &mut reservation {
            guard.grow(trailer.footer_len.saturating_mul(3))?;
        }
        let footer: SplitV2Footer = serde_json::from_slice(&payload[..fl])
            .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt KSP2 footer JSON: {e}")))?;
        let hotcache_zstd = &payload[fl..];
        // Do not trust a declared uncompressed length. Charge decoded bytes
        // before Vec growth, with room for realloc and the final Arc slices.
        let corrupt = |e| KallimaError::CorruptArtifact(format!("corrupt KSP2 zstd hotcache: {e}"));
        let mut decoder = zstd::stream::Decoder::new(hotcache_zstd).map_err(corrupt)?;
        let mut hot_raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = decoder.read(&mut buf).map_err(corrupt)?;
            if n == 0 {
                break;
            }
            if let Some(guard) = &mut reservation {
                guard.grow(n as u64 * 4)?;
            }
            hot_raw.extend_from_slice(&buf[..n]);
        }
        if let Some(guard) = &mut reservation {
            let count = hot_raw
                .get(8..12)
                .map(|n| u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize)
                .unwrap_or(0);
            if count > hot_raw.len() / 14 {
                return Err(KallimaError::CorruptArtifact(
                    "invalid KHOT slice count".into(),
                ));
            }
            guard.grow(count as u64 * 192)?;
        }
        let hot_slices = decode_hotcache_blob(&hot_raw)?;
        let raw_len = hot_raw.len() as u64;
        drop(hot_raw);
        if let Some(guard) = reservation {
            guard.shrink(raw_len * 3);
        }
        Ok(Self {
            footer,
            hot_slices: Arc::new(hot_slices),
            compressed_hotcache_bytes: hotcache_zstd.len(),
        })
    }

    // Corruption tests need the body extent in each composite file and
    // must not accidentally use the healthy copy of a damaged KHOT slice.
    #[cfg(test)]
    pub(super) fn cold_body_fields(&mut self, src: &Path) -> Result<Vec<Range<usize>>> {
        let (_, ranges, _, _) = record_hotcache_ranges(src)?;
        let mut fields = Vec::new();
        for (name, reads) in ranges {
            if !name.ends_with(".term") {
                continue;
            }
            let [kind, meta, map, ..] = reads.as_slice() else {
                return Err(KallimaError::CorruptArtifact("missing body ranges".into()));
            };
            assert_eq!((kind.len(), meta.len(), meta.end), (4, 12, kind.start));
            let base = self.footer.entries[&name].0 as usize;
            fields.push(base + map.start..base + kind.end);
            Arc::make_mut(&mut self.hot_slices).remove(&name);
        }
        Ok(fields)
    }

    pub fn hot_slice_count(&self) -> usize {
        self.hot_slices.values().map(Vec::len).sum()
    }

    pub fn hot_raw_bytes(&self) -> usize {
        self.hot_slices
            .values()
            .flat_map(|v| v.iter())
            .map(|(_, b)| b.len())
            .sum()
    }
}

/// Parses `SplitV2Footer` (and verifies CRC32) from a complete local mmap'd `KSP2` file,
/// returning `(footer, footer_start_offset)` for zero-copy local `SplitDirectory` opens.
pub(super) fn parse_ksp2_footer_from_file_bytes(bytes: &[u8]) -> Result<(SplitV2Footer, usize)> {
    let trailer = parse_ksp2_trailer(bytes)
        .ok_or_else(|| KallimaError::CorruptArtifact("invalid KSP2 split file trailer".into()))?;
    let bundle_len = trailer
        .bundle_len()
        .ok_or_else(|| KallimaError::CorruptArtifact("KSP2 trailer length overflow".into()))?
        as usize;
    if bundle_len > bytes.len() {
        return Err(KallimaError::CorruptArtifact(format!(
            "KSP2 bundle len {bundle_len} exceeds file len {}",
            bytes.len()
        )));
    }
    let footer_start = bytes.len() - bundle_len;
    let payload_end = bytes.len() - KSP2_TRAILER_LEN;
    let payload = &bytes[footer_start..payload_end];
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != trailer.payload_crc32 {
        return Err(KallimaError::CorruptArtifact(format!(
            "KSP2 file CRC32 mismatch: expected 0x{:08x}, got 0x{:08x}",
            trailer.payload_crc32, actual_crc
        )));
    }
    let fl = trailer.footer_len as usize;
    let footer: SplitV2Footer = serde_json::from_slice(&payload[..fl])
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt KSP2 footer JSON: {e}")))?;
    Ok((footer, footer_start))
}

// ============================================================================
// Build-Time Hotcache Recording & KSPL v2 Packing
// ============================================================================

#[derive(Debug, Clone)]
struct RecordingDirectory {
    inner: MmapDirectory,
    recorded: Arc<Mutex<HashMap<String, Vec<Range<usize>>>>>,
}

impl RecordingDirectory {
    fn open(dir: &Path) -> Result<Self> {
        let inner = MmapDirectory::open(dir).map_err(|e| KallimaError::Backend {
            engine: "tantivy-split-v2",
            message: format!("MmapDirectory::open failed during hotcache recording: {e}"),
        })?;
        Ok(Self {
            inner,
            recorded: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn key_for(path: &Path) -> String {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    }

    fn record_range(&self, name: &str, range: Range<usize>) {
        if name.is_empty() || range.is_empty() {
            return;
        }
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(name.to_string())
            .or_default()
            .push(range);
    }

    fn recorded_for(&self, name: &str) -> Vec<Range<usize>> {
        self.recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
            .unwrap_or_default()
    }

    fn take_recorded(&self) -> HashMap<String, Vec<Range<usize>>> {
        std::mem::take(&mut *self.recorded.lock().unwrap_or_else(|e| e.into_inner()))
    }

    // Run only after draining both earlier passes. Use Tantivy itself to
    // translate field-local offsets to physical .idx ranges. These reads
    // must never reach the ordinary gap coalescer or its much larger cap.
    fn record_postings(&self, inv: &InvertedIndexReader, terms: &[TermInfo]) -> Option<Vec<Slice>> {
        for info in terms {
            inv.read_block_postings_from_terminfo(info, IndexRecordOption::WithFreqs)
                .ok()?;
        }
        let mut recorded = self.take_recorded().into_iter();
        let (name, ranges) = recorded.next()?;
        if recorded.next().is_some() || !name.ends_with(".idx") || ranges.len() != terms.len() {
            return None;
        }
        let file = self.inner.open_read(Path::new(&name)).ok()?;
        let mut out = Vec::with_capacity(ranges.len());
        let mut end = 0;
        for (span, info) in ranges.into_iter().zip(terms) {
            if span.start < end || span.end > file.len() || span.len() != info.postings_range.len()
            {
                return None;
            }
            end = span.end;
            let offset = span.start as u64;
            let bytes = file.read_bytes_slice(span).ok()?;
            out.push((name.clone(), offset, bytes.as_slice().to_vec()));
        }
        Some(out)
    }
}

#[derive(Debug)]
struct RecordingFileHandle {
    inner: Arc<dyn FileHandle>,
    name: String,
    recorded: Arc<Mutex<HashMap<String, Vec<Range<usize>>>>>,
}

impl HasLen for RecordingFileHandle {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl FileHandle for RecordingFileHandle {
    fn read_bytes(&self, range: Range<usize>) -> std::io::Result<OwnedBytes> {
        if !range.is_empty() && !self.name.is_empty() {
            self.recorded
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(self.name.clone())
                .or_default()
                .push(range.clone());
        }
        self.inner.read_bytes(range)
    }
}

impl Directory for RecordingDirectory {
    fn get_file_handle(
        &self,
        path: &Path,
    ) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        let handle = self.inner.get_file_handle(path)?;
        Ok(Arc::new(RecordingFileHandle {
            inner: handle,
            name: Self::key_for(path),
            recorded: self.recorded.clone(),
        }))
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        self.inner.delete(path)
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        self.inner.exists(path)
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::wrap_io_error(
            std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            path.to_owned(),
        ))
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        let bytes = self.inner.atomic_read(path)?;
        let key = Self::key_for(path);
        self.record_range(&key, 0..bytes.len());
        Ok(bytes)
    }

    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::PermissionDenied.into())
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        self.inner.sync_directory()
    }

    fn watch(&self, watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        self.inner.watch(watch_callback)
    }

    fn acquire_lock(
        &self,
        lock: &tantivy::directory::Lock,
    ) -> std::result::Result<tantivy::directory::DirectoryLock, tantivy::directory::error::LockError>
    {
        self.inner.acquire_lock(lock)
    }
}

fn is_always_full_metadata_file(name: &str) -> bool {
    matches!(name, "meta.json" | ".managed.json" | TOKENIZER_META_FILE)
}

fn coalesce_ranges_usize(mut ranges: Vec<Range<usize>>, file_len: usize) -> Vec<Range<usize>> {
    ranges.retain(|r| r.start < r.end && r.start < file_len);
    for r in &mut ranges {
        if r.end > file_len {
            r.end = file_len;
        }
    }
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if let Some(last) = merged.last_mut() {
            if r.start <= last.end.saturating_add(HOTCACHE_COALESCE_GAP) {
                if r.end > last.end {
                    last.end = r.end;
                }
                continue;
            }
        }
        merged.push(r);
    }
    merged
}

/// Runs a lightweight read-only probe against `src_dir` via [`RecordingDirectory`] to record:
/// 1. `open_ranges`: exact byte ranges read by `Index::open` + `IndexReader` + `searcher()`
///    (ALWAYS included in `Hotcache` so `open_lazy_tantivy_split_v2` executes with 0 remote IO).
/// 2. `probe_ranges`: additional FST/fieldnorm/fast-field/store-checkpoint header ranges
///    (capped individually at `HOTCACHE_MAX_SINGLE_SLICE_BYTES` so `Hotcache` stays compact).
/// 3. Optional navigation, term information and exact posting slices, dropped
///    in reverse order if the final compressed bundle exceeds the tail probe.
#[allow(clippy::type_complexity)]
fn record_hotcache_ranges(
    src_dir: &Path,
) -> Result<(
    HashMap<String, Vec<Range<usize>>>,
    HashMap<String, Vec<Range<usize>>>,
    Hints,
    HashSet<PathBuf>,
)> {
    let rec_dir = RecordingDirectory::open(src_dir)?;
    let index = Index::open(rec_dir.clone()).map_err(|e| KallimaError::Backend {
        engine: "tantivy-split-v2",
        message: format!("hotcache probe Index::open failed: {e}"),
    })?;
    index.tokenizers().register(
        TOKENIZER_NAME,
        tantivy::tokenizer::WhitespaceTokenizer::default(),
    );

    let fields = resolve_fields(&index.schema())?;
    let reader = index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .map_err(|e| KallimaError::Backend {
            engine: "tantivy-split-v2",
            message: format!("hotcache probe IndexReader failed: {e}"),
        })?;
    let searcher = reader.searcher();
    let open_ranges = rec_dir.take_recorded();

    let mut hints = Hints::default();
    let mut postings = None;
    let mut remaining = KSP2_INITIAL_TAIL_PROBE_BYTES as usize;
    for seg_reader in searcher.segment_readers() {
        // 1. Term dictionary FST / sstable index blocks (body, attr_body, attrs).
        if let Ok(inv) = seg_reader.inverted_index(fields.body) {
            // Record each dictionary independently. Do not scan an unbounded
            // number of vocabularies for a fixed-size optional hint budget.
            if remaining > 0 {
                let name = format!("{}.term", seg_reader.segment_id().uuid_string());
                let reads = rec_dir.recorded_for(&name);
                if let Some((body, terms)) =
                    term_hotcache::collect(&rec_dir.inner, &name, &reads, inv.terms())
                {
                    remaining = remaining.saturating_sub(
                        body.navigation
                            .iter()
                            .map(|(_, _, b)| b.len())
                            .sum::<usize>(),
                    );
                    hints.navigation.extend(body.navigation);
                    hints.term_info.extend(body.term_info);
                    if searcher.segment_readers().len() == 1 && !terms.is_empty() {
                        postings = Some((inv.clone(), terms));
                    }
                }
            }
            let _ = inv.terms().get(b"__kallima_hotcache_probe__");
        }
        if let Some(af) = fields.attr_body {
            if let Ok(inv) = seg_reader.inverted_index(af) {
                let _ = inv.terms().get(b"__kallima_hotcache_probe__");
            }
        }
        if let Ok(inv) = seg_reader.inverted_index(fields.attrs) {
            let _ = inv.terms().get(b"__kallima_hotcache_probe__");
        }
        // 2. Fieldnorms metadata/footers for BM25 length normalization.
        let _ = seg_reader.fieldnorms_readers().get_field(fields.body);
        if let Some(af) = fields.attr_body {
            let _ = seg_reader.fieldnorms_readers().get_field(af);
        }
        // 3. Fast field metadata for TTL `expires_at_ms` range gate (triggers min/max header read).
        if let Ok(col) = seg_reader.fast_fields().i64("expires_at_ms") {
            let _ = col.min_value();
            let _ = col.max_value();
        }
        // 4. Store checkpoint index so top-K `doc_id` lookups read only the target compressed block.
        let _ = seg_reader.get_store_reader(0);
    }

    let probe_ranges = rec_dir.take_recorded();
    if let Some((inv, terms)) = postings {
        hints.postings = rec_dir.record_postings(&inv, &terms).unwrap_or_default();
    }
    // The staging directory can still contain inputs of a completed merge.
    // Only the committed components belong in the split or its fast-field count.
    let live_files = index
        .searchable_segment_metas()
        .map_err(|e| KallimaError::Backend {
            engine: "tantivy-split-v2",
            message: format!("enumerate committed Tantivy segments: {e}"),
        })?
        .into_iter()
        .flat_map(|segment| segment.list_files())
        .collect();
    Ok((open_ranges, probe_ranges, hints, live_files))
}

fn encode_hotcache_blob(mut slices: Vec<&Slice>) -> Vec<u8> {
    let total_est: usize = 12
        + slices
            .iter()
            .map(|(n, _, d)| 2 + n.len() + 8 + 4 + d.len())
            .sum::<usize>();
    let mut out = Vec::with_capacity(total_est);
    out.extend_from_slice(HOTCACHE_MAGIC);
    out.extend_from_slice(&HOTCACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&(slices.len() as u32).to_le_bytes());
    // Keep the canonical file/offset order on disk even when hints are
    // appended separately so that a size fallback can drop them as a group.
    slices.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (name, off, data) in slices {
        let nb = name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn decode_hotcache_blob(raw: &[u8]) -> Result<HotSliceMap> {
    if raw.len() < 12 || &raw[0..4] != HOTCACHE_MAGIC {
        return Err(KallimaError::CorruptArtifact(
            "invalid KHOT hotcache magic".into(),
        ));
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != HOTCACHE_VERSION {
        return Err(KallimaError::CorruptArtifact(format!(
            "unsupported KHOT hotcache version {version}"
        )));
    }
    let count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut cursor = 12usize;
    let mut map: HotSliceMap = HashMap::new();
    for _ in 0..count {
        if cursor + 2 > raw.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated KHOT entry name_len".into(),
            ));
        }
        let name_len = u16::from_le_bytes([raw[cursor], raw[cursor + 1]]) as usize;
        cursor += 2;
        if cursor + name_len + 12 > raw.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated KHOT entry header".into(),
            ));
        }
        let name = std::str::from_utf8(&raw[cursor..cursor + name_len])
            .map_err(|e| KallimaError::CorruptArtifact(format!("invalid UTF-8 in KHOT: {e}")))?
            .to_string();
        cursor += name_len;
        let off = u64::from_le_bytes([
            raw[cursor],
            raw[cursor + 1],
            raw[cursor + 2],
            raw[cursor + 3],
            raw[cursor + 4],
            raw[cursor + 5],
            raw[cursor + 6],
            raw[cursor + 7],
        ]) as usize;
        cursor += 8;
        let data_len = u32::from_le_bytes([
            raw[cursor],
            raw[cursor + 1],
            raw[cursor + 2],
            raw[cursor + 3],
        ]) as usize;
        cursor += 4;
        if cursor + data_len > raw.len() {
            return Err(KallimaError::CorruptArtifact(
                "truncated KHOT entry data".into(),
            ));
        }
        let data: Arc<[u8]> = Arc::from(&raw[cursor..cursor + data_len]);
        cursor += data_len;
        map.entry(name).or_default().push((off, data));
    }
    for slices in map.values_mut() {
        slices.sort_by_key(|(off, _)| *off);
    }
    Ok(map)
}

/// Packs a Tantivy build directory into a `KSPL v2` (`tantivy-split-v2`) single file with
/// streaming raw file concatenation, build-time-recorded zstd `Hotcache`, and 32B `KSP2` trailer.
pub(super) fn pack_dir_split_v2_file<W: Write>(
    src_dir: &Path,
    create: impl FnOnce() -> std::io::Result<W>,
    tokenizer_id: &str,
) -> Result<()> {
    let (open_ranges_map, probe_ranges_map, hints, live_files) = record_hotcache_ranges(src_dir)?;
    let mut files = Vec::new();
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if live_files.contains(Path::new(&name))
            || name.to_str().is_some_and(is_always_full_metadata_file)
        {
            files.push(entry.path());
        }
    }
    files.sort();

    let mut w = BufWriter::with_capacity(64 * 1024, create()?);
    let mut entries = HashMap::new();
    let mut offset = 0u64;
    let mut hot_slices: Vec<(String, u64, Vec<u8>)> = Vec::new();
    let single_fast = files
        .iter()
        .filter(|p| p.extension().is_some_and(|s| s == "fast"))
        .count()
        == 1;
    let mut full_fast = None;

    // Stream inner files one at a time using a 64 KiB buffer so peak RAM stays tiny even at 1M docs.
    let mut copy_buf = vec![0u8; 64 * 1024];
    for path in &files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let file_len = fs::metadata(path)?.len();
        let file_len_usize = file_len as usize;

        // Determine hotcache slices for this inner file before streaming it out:
        // 1. Metadata & tiny files (<= 4 KiB) are always stored whole.
        // 2. Mandatory `open_ranges` are ALWAYS retained so cold `Index::open` does 0 remote IO.
        // 3. Optional `probe_ranges` are filtered individually by `HOTCACHE_MAX_SINGLE_SLICE_BYTES`
        //    before coalescing with `open_ranges`, guaranteeing compact Hotcache even at 1M docs.
        let ranges_to_cache: Vec<Range<usize>> =
            if is_always_full_metadata_file(&name) || file_len_usize <= HOTCACHE_TINY_FILE_BYTES {
                if file_len_usize > 0 {
                    vec![Range {
                        start: 0,
                        end: file_len_usize,
                    }]
                } else {
                    Vec::new()
                }
            } else {
                let mut combined = Vec::new();
                if let Some(mandatory) = open_ranges_map.get(&name) {
                    combined.extend(mandatory.iter().cloned());
                }
                if let Some(optional) = probe_ranges_map.get(&name) {
                    for r in coalesce_ranges_usize(optional.clone(), file_len_usize) {
                        if r.len() <= HOTCACHE_MAX_SINGLE_SLICE_BYTES {
                            combined.push(r);
                        }
                    }
                }
                coalesce_ranges_usize(combined, file_len_usize)
            };

        if !ranges_to_cache.is_empty() {
            let mut rf = File::open(path)?;
            for r in ranges_to_cache {
                use std::io::Seek;
                rf.seek(std::io::SeekFrom::Start(r.start as u64))?;
                let mut slice_buf = vec![0u8; r.len()];
                rf.read_exact(&mut slice_buf)?;
                hot_slices.push((name.clone(), r.start as u64, slice_buf));
            }
        }

        // Stream full raw inner file into dst_file.
        let mut rf = File::open(path)?;
        // Keep the metadata slices until the full file passes the wire
        // budget. Copy the exact same bytes to the split and to KHOT.
        let written = if single_fast
            && name.ends_with(".fast")
            && file_len > HOTCACHE_TINY_FILE_BYTES as u64
            && file_len <= MAX_FAST_FILE_BYTES as u64
        {
            let mut data = vec![0; file_len_usize];
            rf.read_exact(&mut data)?;
            w.write_all(&data)?;
            full_fast = Some((name.clone(), 0, data));
            file_len
        } else {
            let mut written = 0u64;
            loop {
                let n = rf.read(&mut copy_buf)?;
                if n == 0 {
                    break;
                }
                w.write_all(&copy_buf[..n])?;
                written = written.saturating_add(n as u64);
            }
            written
        };
        entries.insert(name, (offset, written));
        offset = offset.saturating_add(written);
    }

    let footer = SplitV2Footer {
        entries,
        tokenizer_id: tokenizer_id.to_string(),
        raw_hotcache_bytes: 0,
    };
    let (footer_bytes, hot_zstd) = encode_bundle(footer, hot_slices, hints, full_fast)?;

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&footer_bytes);
    hasher.update(&hot_zstd);
    let payload_crc32 = hasher.finalize();

    let trailer = Ksp2Trailer {
        footer_len: footer_bytes.len() as u64,
        hotcache_len: hot_zstd.len() as u64,
        payload_crc32,
        version: KSP2_VERSION,
    };

    w.write_all(&footer_bytes)?;
    w.write_all(&hot_zstd)?;
    w.write_all(&trailer.to_bytes())?;
    w.flush()?;
    Ok(())
}

fn encode_bundle(
    mut footer: SplitV2Footer,
    mut slices: Vec<Slice>,
    hints: Hints,
    mut full_fast: Option<Slice>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    // Never split or shadow an existing open-time slice. A partially
    // covered hint can fall back to a Range read.
    let base = slices.len();
    let mut fallback = Vec::new();
    for group in [hints.navigation, hints.term_info, hints.postings] {
        let before = slices.len();
        for (name, start, bytes) in group {
            if slices[..base].iter().any(|(file, offset, data)| {
                *file == name
                    && *offset < start + bytes.len() as u64
                    && start < *offset + data.len() as u64
            }) {
                continue;
            }
            slices.push((name, start, bytes));
        }
        if slices.len() > before {
            fallback.push(before);
        }
    }
    // Check the actual compressed wire size, including the JSON footer and
    // trailer. Never turn a one-probe open into two requests.
    loop {
        // Substitute whole-file coverage only for this encoding attempt.
        // Never let a nested metadata slice shadow a complete column read.
        let mut selected: Vec<_> = slices.iter().collect();
        if let Some(fast) = &full_fast {
            selected.retain(|s| s.0 != fast.0);
            selected.push(fast);
        }
        footer.raw_hotcache_bytes = selected.iter().map(|s| s.2.len() as u64).sum();
        let json =
            serde_json::to_vec(&footer).map_err(|e| KallimaError::Serialization(e.to_string()))?;
        let compressed = zstd::bulk::compress(&encode_hotcache_blob(selected), 3)?;
        if (full_fast.is_none() && fallback.is_empty())
            || json.len() + compressed.len() + KSP2_TRAILER_LEN
                <= KSP2_INITIAL_TAIL_PROBE_BYTES as usize
        {
            return Ok((json, compressed));
        }
        // Restore the previous open plan before dropping any older hints.
        if full_fast.take().is_some() {
            continue;
        }
        if let Some(count) = fallback.pop() {
            slices.truncate(count);
        }
    }
}

// ============================================================================
// Lazy RangeCachedDirectory & LazyTantivyHandle
// ============================================================================

struct ArcSliceRef<T>(T, usize, usize);

// Both immutable buffers retain a stable backing address across moves.
// For demand reads the Bytes owner also pins the cache reservation.
unsafe impl stable_deref_trait::StableDeref for ArcSliceRef<Arc<[u8]>> {}
unsafe impl stable_deref_trait::StableDeref for ArcSliceRef<bytes::Bytes> {}

impl<T: AsRef<[u8]>> Deref for ArcSliceRef<T> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0.as_ref()[self.1..self.2]
    }
}

// OwnedBytes slices can outlive both the source blocks and their reader.
// Attach the charge to the contiguous allocation instead of its first user.
struct ReaderBuffer {
    data: Vec<u8>,
    _charge: crate::runtime::MemoryReservation,
}

impl AsRef<[u8]> for ReaderBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

pub(super) fn retained_reader_bytes(
    data: Vec<u8>,
    reservation: Option<crate::runtime::MemoryReservation>,
) -> OwnedBytes {
    let Some(charge) = reservation else {
        return OwnedBytes::new(data);
    };
    let len = data.len();
    let bytes = bytes::Bytes::from_owner(ReaderBuffer {
        data,
        _charge: charge,
    });
    OwnedBytes::new(ArcSliceRef(bytes, 0, len))
}

#[derive(Debug, Clone)]
pub(super) struct RangeCachedDirectory {
    entries: Arc<HashMap<String, (u64, u64)>>,
    hot_slices: Arc<HotSliceMap>,
    pub(super) fetcher: Arc<dyn Ksp2BlockFetcher>,
}

impl RangeCachedDirectory {
    pub(super) fn large_terms(&self) -> bool {
        self.entries.iter().any(|(name, &(_, len))| {
            name.ends_with(".term") && len >= super::sparse_terms::MIN_FST as u64
        })
    }

    // Only open the string dictionary if *every* read is local. In particular,
    // an older split with just the .fast metadata must never pay a probe GET.
    pub(super) fn cached_doc_ids(
        &self,
        searcher: &tantivy::Searcher,
    ) -> Option<tantivy::columnar::StrColumn> {
        let [segment] = searcher.segment_readers() else {
            return None;
        };
        let name = format!("{}.fast", segment.segment_id().uuid_string());
        let &(_, len) = self.entries.get(&name)?;
        let [(0, data)] = self.hot_slices.get(&name)?.as_slice() else {
            return None;
        };
        if len != data.len() as u64 || data.len() > MAX_FAST_FILE_BYTES {
            return None;
        }
        let column = segment.fast_fields().str("doc_id").ok()??;
        (column.num_rows() == segment.max_doc()
            && column.ords().get_cardinality() == tantivy::columnar::Cardinality::Full)
            .then_some(column)
    }

    fn key_for(path: &Path) -> String {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    }
}

#[derive(Debug)]
struct RangeCachedFileHandle {
    name: String,
    file_offset: u64,
    file_len: usize,
    hot_slices: Option<Arc<HotSliceList>>,
    fetcher: Arc<dyn Ksp2BlockFetcher>,
}

impl HasLen for RangeCachedFileHandle {
    fn len(&self) -> usize {
        self.file_len
    }
}

impl RangeCachedFileHandle {
    fn lookup_hotcache(&self, range: &Range<usize>) -> Option<OwnedBytes> {
        let slices = self.hot_slices.as_ref()?;
        // Find the last slice whose start <= range.start.
        let idx = slices.partition_point(|(off, _)| *off <= range.start);
        if idx == 0 {
            return None;
        }
        let (s_off, ref data) = slices[idx - 1];
        let s_end = s_off.checked_add(data.len())?;
        if range.end <= s_end {
            let local_start = range.start - s_off;
            let local_end = range.end - s_off;
            Some(OwnedBytes::new(ArcSliceRef(
                data.clone(),
                local_start,
                local_end,
            )))
        } else {
            None
        }
    }
}

impl FileHandle for RangeCachedFileHandle {
    fn read_bytes(&self, range: Range<usize>) -> std::io::Result<OwnedBytes> {
        if range.start > range.end || range.end > self.file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "RangeCachedFileHandle '{}': range {:?} out of bounds (len={})",
                    self.name, range, self.file_len
                ),
            ));
        }
        if range.is_empty() {
            return Ok(OwnedBytes::empty());
        }
        if self.name.ends_with(".term") {
            if range.len() >= super::sparse_terms::MIN_FST {
                if let Some(hit) = self.lookup_hotcache(&range) {
                    return Ok(hit);
                }
            }
            let start = self
                .file_offset
                .checked_add(range.start as u64)
                .ok_or_else(|| std::io::Error::other("KSP2 term offset overflow"))?;
            let end = self
                .file_offset
                .checked_add(range.end as u64)
                .filter(|&n| n <= self.fetcher.total_len())
                .ok_or_else(|| std::io::Error::other("KSP2 term range out of bounds"))?;
            let hot = term_hotcache::Window {
                start: range.start,
                slices: self.hot_slices.as_ref().map_or(&[], |s| s.as_slice()),
            };
            return super::sparse_terms::read(&self.fetcher, start..end, hot, || {
                self.read_direct(range)
            });
        }
        self.read_direct(range)
    }
}

impl RangeCachedFileHandle {
    fn read_direct(&self, range: Range<usize>) -> std::io::Result<OwnedBytes> {
        // Fast path: 0-copy, 0-IO hit in preloaded Hotcache!
        if let Some(hit) = self.lookup_hotcache(&range) {
            return Ok(hit);
        }

        // Slow path: aligned 16 KiB block fetch via Layer 3 cache/IoScheduler.
        let abs_start = self
            .file_offset
            .checked_add(range.start as u64)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow")
            })?;
        let abs_end = self
            .file_offset
            .checked_add(range.end as u64)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow")
            })?;
        if abs_end > self.fetcher.total_len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "RangeCachedFileHandle '{}': absolute range {abs_start}..{abs_end} exceeds total_len {}",
                    self.name,
                    self.fetcher.total_len()
                ),
            ));
        }

        let first_block = abs_start / FT_RANGE_BLOCK_SIZE;
        let last_block = (abs_end - 1) / FT_RANGE_BLOCK_SIZE;
        let replay =
            super::query_ranges::intercept(&self.fetcher, &self.name, first_block, last_block)?;
        // A planning probe returned above. Admit a real multi-block copy
        // before issuing reads. Single-block slices already own a lease.
        let output = if first_block == last_block {
            None
        } else {
            self.fetcher
                .reserve_reader_bytes(range.len() as u64)
                .map_err(std::io::Error::other)?
        };
        let blocks = match replay {
            Some(blocks) => blocks,
            None => self
                .fetcher
                .fetch_leased_blocks(first_block, last_block)
                .map_err(|e| std::io::Error::other(e.to_string()))?,
        };

        let expected_blocks = (last_block - first_block + 1) as usize;
        if blocks.len() != expected_blocks {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "RangeCachedFileHandle '{}': expected {expected_blocks} blocks, got {}",
                    self.name,
                    blocks.len()
                ),
            ));
        }

        if first_block == last_block {
            let block_origin = first_block * FT_RANGE_BLOCK_SIZE;
            let local_start = (abs_start - block_origin) as usize;
            let local_end = (abs_end - block_origin) as usize;
            if local_end > blocks[0].len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated cached block in RangeCachedFileHandle",
                ));
            }
            return Ok(OwnedBytes::new(ArcSliceRef(
                blocks[0].clone(),
                local_start,
                local_end,
            )));
        }

        // Stitch across multiple aligned 16 KiB blocks.
        let mut out = Vec::with_capacity(range.len());
        for (idx, blk) in blocks.iter().enumerate() {
            let b_id = first_block + idx as u64;
            let b_origin = b_id * FT_RANGE_BLOCK_SIZE;
            let slice_start = abs_start.saturating_sub(b_origin) as usize;
            let slice_end = abs_end
                .min(b_origin + blk.len() as u64)
                .saturating_sub(b_origin) as usize;
            if slice_start > slice_end || slice_end > blk.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated multi-block span in RangeCachedFileHandle",
                ));
            }
            out.extend_from_slice(&blk[slice_start..slice_end]);
        }
        Ok(retained_reader_bytes(out, output))
    }
}

impl Directory for RangeCachedDirectory {
    fn get_file_handle(
        &self,
        path: &Path,
    ) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        let key = Self::key_for(path);
        let &(file_offset, file_len_u64) = self
            .entries
            .get(&key)
            .ok_or_else(|| OpenReadError::FileDoesNotExist(path.to_path_buf()))?;
        let hot = self.hot_slices.get(&key).map(|v| Arc::new(v.clone()));
        Ok(Arc::new(RangeCachedFileHandle {
            name: key,
            file_offset,
            file_len: file_len_u64 as usize,
            hot_slices: hot,
            fetcher: self.fetcher.clone(),
        }))
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        Err(DeleteError::IoError {
            io_error: Arc::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "RangeCachedDirectory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        Ok(self.entries.contains_key(&Self::key_for(path)))
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::IoError {
            io_error: Arc::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "RangeCachedDirectory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        let handle = self.get_file_handle(path)?;
        let len = handle.len();
        let bytes = handle
            .read_bytes(0..len)
            .map_err(|e| OpenReadError::IoError {
                io_error: Arc::new(e),
                filepath: path.to_path_buf(),
            })?;
        Ok(bytes.as_slice().to_vec())
    }

    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "RangeCachedDirectory is read-only",
        ))
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        Ok(())
    }

    fn watch(&self, _watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(WatchHandle::empty())
    }

    fn acquire_lock(
        &self,
        _lock: &tantivy::directory::Lock,
    ) -> std::result::Result<tantivy::directory::DirectoryLock, tantivy::directory::error::LockError>
    {
        Ok(tantivy::directory::DirectoryLock::from(Box::new(())))
    }
}

/// Opens a lazy HTTP-Range-backed [`FullTextReader`] (`LazyTantivyHandle`) from a preloaded
/// [`Ksp2HotcacheBundle`] and a Layer 3 [`Ksp2BlockFetcher`].
///
/// Cold open performs **0 remote Range GETs** because every file slice touched by `Index::open`
/// and `IndexReader` creation is already served from `bundle.hot_slices`.
pub fn open_lazy_tantivy_split_v2(
    bundle: Ksp2HotcacheBundle,
    fetcher: Arc<dyn Ksp2BlockFetcher>,
    fallback_tokenizer_id: &str,
) -> Result<Box<dyn FullTextReader>> {
    let resolved_tokenizer = if !bundle.footer.tokenizer_id.is_empty() {
        bundle.footer.tokenizer_id.clone()
    } else {
        fallback_tokenizer_id.to_string()
    };
    // A legacy fallback cannot certify summary compatibility. Check the
    // redundant marker, when present, from the hotcache without a Range GET.
    let verified_tokenizer = !bundle.footer.tokenizer_id.is_empty()
        && (!bundle.footer.entries.contains_key(TOKENIZER_META_FILE)
            || matches!(bundle.hot_slices.get(TOKENIZER_META_FILE).map(Vec::as_slice),
                Some([(0, bytes)]) if bytes.as_ref() == resolved_tokenizer.as_bytes()));
    let dir = RangeCachedDirectory {
        entries: Arc::new(bundle.footer.entries),
        hot_slices: bundle.hot_slices,
        fetcher,
    };
    let index = Index::open(dir.clone()).map_err(|e| KallimaError::Backend {
        engine: "tantivy-split-v2",
        message: format!("lazy KSP2 Index::open failed: {e}"),
    })?;
    TantivyReader::from_opened_index(
        "tantivy-split-v2",
        index,
        resolved_tokenizer,
        verified_tokenizer,
        None,
        Some(dir),
    )
}

#[cfg(test)]
mod hotcache_tests {
    use super::*;

    #[test]
    fn stitched_output_pins_only_its_own_bytes_through_the_last_slice() -> std::io::Result<()> {
        use crate::runtime::{MemoryManager, MemoryPoolKind, MemoryReservation};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Blocks(Arc<MemoryManager>, AtomicUsize);
        impl std::fmt::Debug for Blocks {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("Blocks")
            }
        }
        impl Ksp2BlockFetcher for Blocks {
            fn total_len(&self) -> u64 {
                2 * FT_RANGE_BLOCK_SIZE
            }

            fn reserve_reader_bytes(&self, n: u64) -> Result<Option<MemoryReservation>> {
                self.0.try_reserve(MemoryPoolKind::HotReaders, n).map(Some)
            }

            fn fetch_blocks(&self, first: u64, last: u64) -> Result<Vec<Arc<[u8]>>> {
                self.1.fetch_add(1, Ordering::Relaxed);
                Ok((first..=last)
                    .map(|i| Arc::<[u8]>::from(vec![i as u8; FT_RANGE_BLOCK_SIZE as usize]))
                    .collect())
            }
        }

        let n = FT_RANGE_BLOCK_SIZE as usize;
        let memory = MemoryManager::new(n as u64);
        let blocks = Arc::new(Blocks(memory.clone(), AtomicUsize::new(0)));
        let file = RangeCachedFileHandle {
            name: "a.idx".into(),
            file_offset: 0,
            file_len: 2 * n,
            hot_slices: None,
            fetcher: blocks.clone(),
        };
        assert!(file.read_bytes(0..n + 1).is_err());
        assert_eq!(blocks.1.load(Ordering::Relaxed), 0);
        let one = file.read_bytes(0..n)?;
        assert_eq!(memory.used_bytes(), 0);
        let data = file.read_bytes(1..n + 1)?;
        let last = data.slice(n - 1..n);
        assert_eq!(memory.used_bytes(), n as u64);
        drop((one, file, data, blocks));
        assert_eq!(last.as_slice(), &[1]);
        assert_eq!(memory.used_bytes(), n as u64);
        drop(last);
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn whole_fast_file_replaces_metadata_only_if_the_bundle_still_fits() -> Result<()> {
        let name = "a.fast".to_string();
        let len = MAX_FAST_FILE_BYTES;
        let footer = SplitV2Footer {
            tokenizer_id: "default".into(),
            entries: HashMap::from([
                (name.clone(), (0, len as u64)),
                ("a.idx".into(), (len as u64, 128)),
            ]),
            raw_hotcache_bytes: 0,
        };
        let encode = |data: &[u8], whole: bool| {
            let base = vec![
                (name.clone(), 16, data[16..100].to_vec()),
                (name.clone(), 4096, data[4096..4104].to_vec()),
            ];
            let hints = Hints {
                postings: vec![("a.idx".into(), 32, vec![3; 64])],
                ..Default::default()
            };
            encode_bundle(
                footer.clone(),
                base,
                hints,
                whole.then(|| (name.clone(), 0, data.to_vec())),
            )
        };
        let mut data = vec![9u8; len];
        let (json, compressed) = encode(&data, true)?;
        let saved: SplitV2Footer = serde_json::from_slice(&json).unwrap();
        assert_eq!(saved.raw_hotcache_bytes, (len + 64) as u64);
        let raw = zstd::stream::decode_all(compressed.as_slice())?;
        let slices = decode_hotcache_blob(&raw)?;
        assert_eq!(slices[&name].len(), 1);
        assert_eq!(slices[&name][0].0, 0);
        assert_eq!(slices[&name][0].1.as_ref(), data);
        assert_eq!(slices["a.idx"][0].1.as_ref(), &[3; 64]);

        // Incompressible IDs must preserve the previous bundle byte for byte,
        // including both mandatory metadata ranges and optional postings.
        let mut state = 23u64;
        for byte in &mut data {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = (state >> 48) as u8;
        }
        assert_eq!(encode(&data, true)?, encode(&data, false)?);
        Ok(())
    }

    #[test]
    fn optional_navigation_preserves_sorted_open_slices_and_single_probe() -> Result<()> {
        // Incompressible bytes place the mandatory slice just inside the
        // initial probe. Adding navigation must not force a second GET.
        let mut state = 23u64;
        let mut bytes = |n| {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 48) as u8
                })
                .collect::<Vec<_>>()
        };
        let mandatory = bytes(31 * 1024);
        let footer = SplitV2Footer {
            tokenizer_id: "default".into(),
            entries: HashMap::from([("a.term".into(), (0, 64 * 1024))]),
            raw_hotcache_bytes: mandatory.len() as u64,
        };
        let base = vec![("a.term".into(), 12 * 1024, mandatory)];
        let original = encode_bundle(footer.clone(), base.clone(), Hints::default(), None)?;
        assert!(original.0.len() + original.1.len() + KSP2_TRAILER_LEN <= 32 * 1024);
        let large = vec![("a.term".into(), 0, bytes(4096))];
        assert_eq!(
            encode_bundle(
                footer.clone(),
                base.clone(),
                Hints {
                    navigation: large.clone(),
                    ..Default::default()
                },
                None
            )?,
            original
        );

        let small = vec![
            ("a.term".into(), 64, bytes(16)),
            ("a.term".into(), 12 * 1024, bytes(8)),
        ];
        let info = vec![("a.term".into(), 128, bytes(32))];
        let previous = encode_bundle(
            footer.clone(),
            base.clone(),
            Hints {
                navigation: small.clone(),
                term_info: info.clone(),
                ..Default::default()
            },
            None,
        )?;
        // Oversized posting hints must not evict either older shortcut.
        let with_postings = encode_bundle(
            footer.clone(),
            base.clone(),
            Hints {
                navigation: small.clone(),
                term_info: info,
                postings: vec![("a.idx".into(), 20, bytes(4096))],
            },
            None,
        )?;
        assert_eq!(with_postings, previous);
        let with_info = encode_bundle(
            footer.clone(),
            base.clone(),
            Hints {
                navigation: small.clone(),
                term_info: large,
                ..Default::default()
            },
            None,
        )?;
        let (json, zstd) = encode_bundle(
            footer,
            base,
            Hints {
                navigation: small,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!((&json, &zstd), (&with_info.0, &with_info.1));
        let saved: SplitV2Footer = serde_json::from_slice(&json).unwrap();
        assert_eq!(saved.raw_hotcache_bytes, 31 * 1024 + 16);
        let raw = zstd::stream::decode_all(zstd.as_slice())?;
        // The first entry is the optional one at offset 64, even though it
        // was added after the mandatory (higher-offset) entry.
        assert_eq!(&raw[20..28], &64u64.to_le_bytes());
        assert_eq!(decode_hotcache_blob(&raw)?["a.term"].len(), 2);
        Ok(())
    }
}
