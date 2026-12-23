//! Late materialization of the text column in seekable KSG2 document entries.
//! The full docs.kcol path is reserved for complete, normally unpacked files.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use object_store::path::Path as ObjPath;

use super::{
    write_file_atomic, BlockCacheKey, LazyDiskTracker, NamespaceCacheManager, SegmentedBlockCache,
};
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_bypass_cache, current_guardrails,
    reserve_current_query_memory,
};
use crate::storage::kcol::{KcolReader, KCOL_BLOCK_SIZE};
use crate::storage::kseg::{DocsFrame, KsegV2Footer, DOCS_KCOL_FILE};
use crate::storage::{current_io_priority, RangeFetch, StorageClient};

pub(super) const META_FILE: &str = "docs.kcol.meta";
pub(super) const BLOCKS_DIR: &str = "docs_blocks";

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
    let range = &frame.range;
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

/// Download only the two frames surrounding the independently compressed text.
/// The checksum on this compact cache file covers both uncompressed sections.
pub(super) async fn ensure_metadata(
    storage: &StorageClient,
    key: &ObjPath,
    dir: &Path,
    footer: &KsegV2Footer,
) -> Result<bool> {
    let path = dir.join(META_FILE);
    if dir.join(DOCS_KCOL_FILE).exists() || path.exists() {
        return Ok(true);
    }
    let frames = directory(footer)?;
    let first = &frames[0];
    let last = &frames[frames.len() - 1];
    let ranges = [first.range.clone(), last.range.clone()];
    let spans = storage
        .get_ranges_exact(key, &ranges, current_io_priority())
        .await?;
    check_current_interrupt_now()?;
    let mut data = first.decode(frame_bytes(&spans, first)?)?;
    last.decode_into(frame_bytes(&spans, last)?, &mut data)?;
    check_current_interrupt_now()?;
    data.extend_from_slice(&crc32fast::hash(&data).to_le_bytes());
    write_file_atomic(storage, &path, &data)?;
    Ok(false)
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
}

impl LazyDocs {
    pub(super) fn new(
        manager: &NamespaceCacheManager,
        ns: &str,
        seg_id: &str,
        dir: &Path,
        footer: &KsegV2Footer,
    ) -> Result<Self> {
        Ok(Self {
            key: manager.storage.segment_key(ns, seg_id),
            dir: dir.join(BLOCKS_DIR),
            storage: manager.storage.clone(),
            cache: manager.block_cache.clone(),
            disk: LazyDiskTracker::new(&manager.residency, ns),
            runtime: tokio::runtime::Handle::try_current()
                .map_err(|err| KallimaError::Storage(err.to_string()))?,
            frames: directory(footer)?,
            doc_count: footer.meta.doc_count,
        })
    }

    pub(super) fn open_metadata(&self, dir: &Path) -> Result<KcolReader> {
        let lengths: Vec<_> = self.frames.iter().map(|f| f.raw_len).collect();
        let reader = KcolReader::open_metadata(&dir.join(META_FILE), &lengths)?;
        if reader.len() != self.doc_count {
            return Err(KallimaError::CorruptArtifact(
                "docs.kcol row count differs from segment metadata".into(),
            ));
        }
        Ok(reader)
    }

    fn page_path(&self, page: usize) -> PathBuf {
        self.dir.join(format!("p_{page:08}.bin"))
    }

    fn cache_key(&self, page: usize) -> BlockCacheKey {
        BlockCacheKey::new(self.key.as_ref(), format!("docs_{page:08}"))
    }

    fn cached(&self, page: usize) -> Option<Arc<[u8]>> {
        let key = self.cache_key(page);
        let bypass = current_bypass_cache();
        if let Some(chunk) = self.cache.get(&key, bypass) {
            return Some(chunk);
        }
        let path = self.page_path(page);
        // Disk stores the original checksummed frame. Refetch a damaged cache
        // page, but propagate any error in newly downloaded data.
        let bytes = fs::read(&path).ok()?;
        let chunk: Arc<[u8]> = self.frames[page + 1].decode(&bytes).ok()?.into();
        if !bypass {
            self.disk.touch(&path);
            self.cache.insert(key, chunk.clone(), false);
        }
        Some(chunk)
    }

    /// Called on a query CPU worker, after filtering and global ranking. The
    /// output slots retain rank order even if reads finish out of order.
    pub(super) fn load_text_batch(
        &self,
        reader: &KcolReader,
        indices: &[u32],
    ) -> Result<Vec<Option<String>>> {
        let mut groups: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
        for (slot, &row) in indices.iter().enumerate() {
            if row as usize >= reader.len() {
                return Err(KallimaError::CorruptArtifact(
                    "KCOL row out of bounds".into(),
                ));
            }
            groups
                .entry(row as usize / KCOL_BLOCK_SIZE)
                .or_default()
                .push((slot, row));
        }
        let mut out = vec![None; indices.len()];
        let mut missing = Vec::new();
        for (&page, rows) in &groups {
            check_current_interrupt_now()?;
            if let Some(chunk) = self.cached(page) {
                reader.text_rows(page, &chunk, rows, &mut out)?;
            } else {
                missing.push(page);
            }
        }

        // A page is indivisible. Limit the sum of wire buffers held for a batch
        // and decode one page at a time. Never depend on cache admission.
        let mut limit = self
            .storage
            .io_config()
            .max_inflight_bytes
            .clamp(1, 1024 * 1024);
        if let Some(tracker) = current_guardrails() {
            let max = tracker.limits().max_memory_per_query;
            if max != 0 {
                limit = limit.min(max.saturating_sub(tracker.usage().memory_bytes));
            }
        }
        let mut pages = missing.as_slice();
        while !pages.is_empty() {
            check_current_interrupt_now()?;
            let mut ranges = Vec::new();
            let mut bytes = 0u64;
            for &page in pages {
                let range = &self.frames[page + 1].range;
                let next = bytes.saturating_add(range.end - range.start);
                if next > limit && !ranges.is_empty() {
                    break;
                }
                bytes = next;
                ranges.push(range.clone());
            }
            let _reservation = reserve_current_query_memory(bytes)?;
            let spans = self.runtime.block_on(self.storage.get_ranges_exact(
                &self.key,
                &ranges,
                current_io_priority(),
            ))?;
            let (batch, rest) = pages.split_at(ranges.len());
            for &page in batch {
                check_current_interrupt_now()?;
                let frame = &self.frames[page + 1];
                let wire = frame_bytes(&spans, frame)?;
                let chunk = frame.decode(wire)?;
                reader.text_rows(page, &chunk, &groups[&page], &mut out)?;
                if !current_bypass_cache() {
                    let path = self.page_path(page);
                    if write_file_atomic(&self.storage, &path, wire).is_ok() {
                        self.disk.published(path);
                    }
                    self.cache.insert(self.cache_key(page), chunk.into(), false);
                }
            }
            pages = rest;
        }
        Ok(out)
    }
}
