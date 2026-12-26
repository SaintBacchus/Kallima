//! Layer 3 Lazy HTTP `Range` Hydration & 16 KiB Block-Cached Fetcher for `tantivy-split-v2`
//! (`KSPL v2` `Hotcache`).
//!
//! Strictly obeys the 5-layer isolation invariant: contains ZERO `tantivy::*` imports.
//! Hydrates `seg_dir/ft_hotcache.bin` on cold BM25 wakeup and reuses complete probed blocks.
//! Serves on-demand `16 KiB` block misses via:
//! 1. Scan-resistant in-memory [`SegmentedBlockCache`] (`MemoryPoolKind::BlockAndPartitionCache`)
//! 2. Local evictable disk cache `seg_dir/ft_blocks/b_{id:08}.bin`
//! 3. Per-block single-flight dedup with coalesced demand reads and exact sparse prefetches.

#[cfg(feature = "ft-tantivy")]
use std::collections::HashMap;
#[cfg(feature = "ft-tantivy")]
use std::fs;
#[cfg(feature = "ft-tantivy")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ft-tantivy")]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(feature = "ft-tantivy")]
use std::time::Duration;

#[cfg(feature = "ft-tantivy")]
use super::{disk_budget::BlockWrite, write_file_atomic, DiskReservation};
#[cfg(feature = "ft-tantivy")]
use object_store::path::Path as ObjPath;

#[cfg(feature = "ft-tantivy")]
use super::LazyDiskTracker;
#[cfg(feature = "ft-tantivy")]
use crate::cache::block_cache::{BlockCacheKey, SegmentedBlockCache};
#[cfg(feature = "ft-tantivy")]
use crate::error::{KallimaError, Result};
#[cfg(feature = "ft-tantivy")]
use crate::index::fulltext::tantivy_hotcache::{
    open_lazy_tantivy_split_v2, parse_ksp2_trailer, Ksp2BlockFetcher, Ksp2HotcacheBundle,
    FT_RANGE_BLOCK_SIZE, KSP2_INITIAL_TAIL_PROBE_BYTES,
};
#[cfg(feature = "ft-tantivy")]
use crate::index::spi::FullTextReader;
#[cfg(feature = "ft-tantivy")]
use crate::runtime::context::{check_current_interrupt_now, current_bypass_cache};
#[cfg(feature = "ft-tantivy")]
use crate::storage::kseg::{EntryEncoding, KsegEntrySpec};
#[cfg(feature = "ft-tantivy")]
use crate::storage::{current_io_priority, StorageClient};

pub const FT_HOTCACHE_FILE: &str = "ft_hotcache.bin";
pub const FT_BLOCKS_CACHE_DIR: &str = "ft_blocks";

#[cfg(feature = "ft-tantivy")]
fn block_cache_key(seg_key: &str, block_idx: u64) -> BlockCacheKey {
    BlockCacheKey::new(seg_key, format!("ft2_b_{block_idx:08}"))
}

#[cfg(feature = "ft-tantivy")]
fn block_disk_path(seg_dir: &Path, block_idx: u64) -> PathBuf {
    seg_dir
        .join(FT_BLOCKS_CACHE_DIR)
        .join(format!("b_{block_idx:08}.bin"))
}

/// Ensures `seg_dir/ft_hotcache.bin` exists locally by downloading ONLY the `KSP2` tail
/// (`[SplitV2Footer JSON][hotcache_zstd][32B KSP2 trailer]`) from `ft.idx` via 1–2 bounded
/// HTTP `Range` GETs. Returns `Ok(true)` if `ft_hotcache.bin` was already Warm on disk.
#[cfg(feature = "ft-tantivy")]
pub async fn ensure_ksp2_hotcache(
    storage: &StorageClient,
    seg_key: &ObjPath,
    ft_entry: &KsegEntrySpec,
    seg_dir: &Path,
) -> Result<bool> {
    hydrate_ksp2_hotcache(storage, seg_key, ft_entry, seg_dir, None, None).await
}

/// For consecutive KSEG opens on one cut, a large validated bundle is
/// a hint about the next tail. Leave room for one complete preceding
/// dictionary block, still subject to the joint metadata reservation.
#[cfg(feature = "ft-tantivy")]
#[derive(Default)]
pub(super) struct TailHint(std::sync::atomic::AtomicU64);

#[cfg(feature = "ft-tantivy")]
impl TailHint {
    pub(super) fn probe_bytes(&self) -> u64 {
        let previous = self.0.load(std::sync::atomic::Ordering::Relaxed);
        if previous <= KSP2_INITIAL_TAIL_PROBE_BYTES {
            return KSP2_INITIAL_TAIL_PROBE_BYTES;
        }
        let b = FT_RANGE_BLOCK_SIZE;
        previous.min(5 * b).next_multiple_of(b) + b
    }
}

#[cfg(feature = "ft-tantivy")]
pub(super) struct JoinedProbe<'a> {
    pub bytes: bytes::Bytes,
    pub len: u64,
    pub hint: Option<&'a TailHint>,
    pub disk: Option<DiskReservation>,
}

// Until the trailer is validated only its fixed size is known. Reserve it
// even when a neighboring metadata read supplies the probe.
#[cfg(feature = "ft-tantivy")]
pub(super) fn reserve_probe(
    manager: &super::NamespaceCacheManager,
    dir: &Path,
) -> Result<DiskReservation> {
    manager.reserve_disk(
        &dir.join(FT_HOTCACHE_FILE),
        crate::index::fulltext::tantivy_hotcache::KSP2_TRAILER_LEN as u64,
    )
}

/// A neighbouring KCOL metadata read can supply the exact initial probe.
/// In either path validate the bundle and admit complete blocks identically.
#[cfg(feature = "ft-tantivy")]
pub(super) async fn hydrate_ksp2_hotcache(
    storage: &StorageClient,
    seg_key: &ObjPath,
    ft_entry: &KsegEntrySpec,
    seg_dir: &Path,
    mut prefetched: Option<JoinedProbe<'_>>,
    manager: Option<&super::NamespaceCacheManager>,
) -> Result<bool> {
    if ft_entry.encoding != EntryEncoding::Raw || ft_entry.compressed_len != ft_entry.raw_len {
        return Err(KallimaError::CorruptArtifact(
            "lazy KSPL v2 Hotcache requires Raw ft.idx entry".into(),
        ));
    }
    let hot_path = seg_dir.join(FT_HOTCACHE_FILE);
    if hot_path.exists() {
        return Ok(true);
    }

    let ft_end = ft_entry
        .offset
        .checked_add(ft_entry.raw_len)
        .ok_or_else(|| KallimaError::CorruptArtifact("KSP2 ft.idx entry offset overflow".into()))?;
    let probe_len = ft_entry.raw_len.min(
        prefetched
            .as_ref()
            .map_or(KSP2_INITIAL_TAIL_PROBE_BYTES, |joined| joined.len),
    );
    let hint = prefetched.as_ref().and_then(|joined| joined.hint);
    let probe_start = ft_end.saturating_sub(probe_len);
    let mut disk = match prefetched.as_mut().and_then(|p| p.disk.take()) {
        Some(permit) => Some(permit),
        None => manager.map(|m| reserve_probe(m, seg_dir)).transpose()?,
    };
    let probe = match prefetched {
        Some(joined) => joined.bytes,
        None => storage
            .get_range_with_priority(seg_key, probe_start..ft_end, current_io_priority())
            .await?
            .ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing KSP2 tail range {probe_start}..{ft_end} in {seg_key}"
                ))
            })?,
    };
    if probe.len() as u64 != probe_len {
        return Err(KallimaError::CorruptArtifact(format!(
            "invalid KSP2 tail probe length in {seg_key}"
        )));
    }

    let trailer = parse_ksp2_trailer(&probe).ok_or_else(|| {
        KallimaError::CorruptArtifact(format!(
            "invalid KSP2 trailer at end of ft.idx in {seg_key}"
        ))
    })?;
    let bundle_len = trailer.bundle_len().ok_or_else(|| {
        KallimaError::CorruptArtifact("KSP2 trailer bundle length overflow".into())
    })?;
    if bundle_len > ft_entry.raw_len {
        return Err(KallimaError::CorruptArtifact(format!(
            "KSP2 bundle len {bundle_len} exceeds ft.idx raw_len {}",
            ft_entry.raw_len
        )));
    }

    if let Some(permit) = &mut disk {
        permit.grow_to(bundle_len)?;
    }
    let mut scratch = manager
        .map(|m| {
            m.memory
                .try_reserve(crate::runtime::MemoryPoolKind::HotReaders, bundle_len)
        })
        .transpose()?;
    let bundle_bytes: Vec<u8> = if bundle_len <= probe.len() as u64 {
        let start = probe.len() - bundle_len as usize;
        probe[start..].to_vec()
    } else {
        let bundle_start = ft_end.saturating_sub(bundle_len);
        let prefix = storage
            .get_range_with_priority(seg_key, bundle_start..probe_start, current_io_priority())
            .await?
            .ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing KSP2 hotcache prefix {bundle_start}..{probe_start} in {seg_key}"
                ))
            })?;
        let mut combined = Vec::with_capacity(bundle_len as usize);
        combined.extend_from_slice(&prefix);
        combined.extend_from_slice(&probe);
        combined
    };

    // Validate trailer CRC32 + zstd Hotcache integrity before persisting to local disk.
    let _ = Ksp2HotcacheBundle::from_budgeted_bundle(&bundle_bytes, scratch.as_mut())?;
    match disk {
        Some(permit) => permit.write_atomic(storage, &bundle_bytes)?,
        None => write_file_atomic(storage, &hot_path, &bundle_bytes)?,
    }
    if let Some(hint) = hint {
        hint.0
            .store(bundle_len, std::sync::atomic::Ordering::Relaxed);
    }

    // The first probe block may be partial. Keep only complete entry-relative
    // blocks with data preceding the bundle, including a short final block.
    // These bytes came free with the mandatory probe. No additional reads.
    if !current_bypass_cache() {
        let start = ft_entry.raw_len - probe_len;
        let first = start.div_ceil(FT_RANGE_BLOCK_SIZE);
        let end = (ft_entry.raw_len - bundle_len).div_ceil(FT_RANGE_BLOCK_SIZE);
        for b in first..end {
            let offset = (b * FT_RANGE_BLOCK_SIZE - start) as usize;
            let limit = (offset + FT_RANGE_BLOCK_SIZE as usize).min(probe.len());
            let path = block_disk_path(seg_dir, b);
            let bytes = &probe[offset..limit];
            if let Some(manager) = manager {
                if let Ok(permit) = manager.reserve_disk(&path, bytes.len() as u64) {
                    let _ = permit.write_atomic(storage, bytes);
                }
            } else {
                let _ = write_file_atomic(storage, &path, bytes);
            }
        }
    }
    Ok(false)
}

#[cfg(feature = "ft-tantivy")]
#[derive(Default)]
struct InflightResult {
    done: bool,
    bytes: Option<bytes::Bytes>,
}

#[cfg(feature = "ft-tantivy")]
type InflightWaiter = Arc<(Mutex<InflightResult>, Condvar)>;
#[cfg(feature = "ft-tantivy")]
type InflightMap = Mutex<HashMap<u64, InflightWaiter>>;

#[cfg(feature = "ft-tantivy")]
struct InflightBlockGuard<'a> {
    map: &'a InflightMap,
    claimed: Vec<(usize, u64, InflightWaiter)>,
}

#[cfg(feature = "ft-tantivy")]
impl Drop for InflightBlockGuard<'_> {
    fn drop(&mut self) {
        {
            let mut g = self.map.lock().unwrap_or_else(|e| e.into_inner());
            for (_, b, _) in &self.claimed {
                g.remove(b);
            }
        }
        for (_, _, notify) in &self.claimed {
            notify.0.lock().unwrap_or_else(|e| e.into_inner()).done = true;
            notify.1.notify_all();
        }
    }
}

/// Layer 3 aligned `16 KiB` block fetcher backed by `SegmentedBlockCache` + `ft_blocks/` disk LRU
/// + per-block single-flight dedup shared by demand and sparse reads.
#[cfg(feature = "ft-tantivy")]
pub struct KsegFtBlockFetcher {
    seg_dir: PathBuf,
    seg_key: ObjPath,
    seg_key_str: String,
    ft_entry_offset: u64,
    ft_entry_len: u64,
    storage: Arc<StorageClient>,
    block_cache: Arc<SegmentedBlockCache>,
    rt_handle: tokio::runtime::Handle,
    inflight: InflightMap,
    disk: Option<LazyDiskTracker>,
    _hotcache: Option<crate::runtime::MemoryReservation>,
}

#[cfg(feature = "ft-tantivy")]
impl std::fmt::Debug for KsegFtBlockFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KsegFtBlockFetcher")
            .field("seg_key", &self.seg_key_str)
            .field("ft_entry_offset", &self.ft_entry_offset)
            .field("ft_entry_len", &self.ft_entry_len)
            .finish()
    }
}

#[cfg(feature = "ft-tantivy")]
impl KsegFtBlockFetcher {
    fn prefetch_limit(&self) -> u64 {
        if current_bypass_cache() {
            return 0;
        }
        self.storage.io_config().max_inflight_bytes.min(1024 * 1024)
    }

    fn block_len(&self, block_idx: u64) -> u64 {
        self.ft_entry_len
            .saturating_sub(block_idx.saturating_mul(FT_RANGE_BLOCK_SIZE))
            .min(FT_RANGE_BLOCK_SIZE)
    }

    fn block_disk_path(&self, block_idx: u64) -> PathBuf {
        block_disk_path(&self.seg_dir, block_idx)
    }

    fn try_read_local(&self, block_idx: u64, bypass_cache: bool) -> Result<Option<bytes::Bytes>> {
        let expected = self.block_len(block_idx) as usize;
        let key = block_cache_key(&self.seg_key_str, block_idx);
        if let Some(hit) = self.block_cache.get_leased(&key, bypass_cache) {
            if hit.len() == expected {
                return Ok(Some(hit));
            }
        }
        let disk_path = self.block_disk_path(block_idx);
        let lease = self.disk.as_ref().map(|d| d.lease_disk(&disk_path));
        let block = SegmentedBlockCache::read_file(
            Some(&self.block_cache),
            key,
            bypass_cache,
            &disk_path,
            expected,
            expected,
        )?;
        if block.is_none() {
            if let Some(lease) =
                lease.filter(|_| fs::metadata(&disk_path).is_ok_and(|m| m.len() != expected as u64))
            {
                lease.discard(&disk_path);
            }
        } else if !bypass_cache {
            if let Some(disk) = &self.disk {
                disk.touch(&disk_path);
            }
        }
        Ok(block)
    }

    /// Both entry points validate their block IDs before allocating result slots or doing I/O.
    fn fetch_batch(
        &self,
        count: usize,
        block_at: impl Fn(usize) -> u64,
        exact: bool,
    ) -> Result<Vec<bytes::Bytes>> {
        if self
            .ft_entry_offset
            .checked_add(self.ft_entry_len)
            .is_none()
        {
            return Err(KallimaError::CorruptArtifact(
                "KSP2 ft.idx entry offset overflow".into(),
            ));
        }
        let bypass = current_bypass_cache();
        let mut results: Vec<Option<bytes::Bytes>> = vec![None; count];

        // Loop handles the rare case where a peer inflight fetch failed and we take over cleanly.
        for _attempt in 0..3 {
            check_current_interrupt_now()?;
            let mut missing: Vec<(usize, u64)> = Vec::new();
            for (slot, res) in results.iter_mut().enumerate() {
                if res.is_some() {
                    continue;
                }
                let b = block_at(slot);
                if let Some(local) = self.try_read_local(b, bypass)? {
                    *res = Some(local);
                } else {
                    missing.push((slot, b));
                }
            }
            if missing.is_empty() {
                break;
            }

            // Single-Flight partition missing blocks into blocks we own vs blocks being fetched by a peer.
            let mut to_wait: Vec<(usize, InflightWaiter)> = Vec::new();
            let mut claimed: Vec<(usize, u64, InflightWaiter)> = Vec::new();
            {
                let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                for (slot, b) in missing {
                    if let Some(peer) = map.get(&b) {
                        to_wait.push((slot, peer.clone()));
                    } else {
                        let notify =
                            Arc::new((Mutex::new(InflightResult::default()), Condvar::new()));
                        map.insert(b, notify.clone());
                        claimed.push((slot, b, notify));
                    }
                }
            }
            let guard = InflightBlockGuard {
                map: &self.inflight,
                claimed,
            };

            if !guard.claimed.is_empty() {
                // Build coalesced contiguous byte ranges inside `.kseg v2` for all owned blocks.
                let mut ranges: Vec<std::ops::Range<u64>> = Vec::with_capacity(guard.claimed.len());
                for &(_, b, _) in &guard.claimed {
                    let start = self.ft_entry_offset + b * FT_RANGE_BLOCK_SIZE;
                    ranges.push(start..start + self.block_len(b));
                }

                let writes = guard
                    .claimed
                    .iter()
                    .map(|&(_, b, _)| {
                        BlockWrite::prepare(
                            self.disk.as_ref(),
                            self.block_disk_path(b),
                            self.block_len(b),
                            bypass,
                        )
                    })
                    .collect::<Vec<_>>();
                let priority = current_io_priority();
                let spans = if exact {
                    self.rt_handle.block_on(self.storage.get_ranges_exact(
                        &self.seg_key,
                        &ranges,
                        priority,
                    ))?
                } else {
                    self.rt_handle.block_on(self.storage.get_ranges_coalesced(
                        &self.seg_key,
                        &ranges,
                        priority,
                    ))?
                };
                check_current_interrupt_now()?;

                // Both the claims and the returned spans are sorted. Advance only when
                // the next block lies beyond the span (adjacent blocks share one GET).
                let mut spans = spans.iter().peekable();
                for ((&(slot, b, ref notify), range), write) in
                    guard.claimed.iter().zip(ranges).zip(writes)
                {
                    while spans.peek().is_some_and(|sp| sp.span.end <= range.start) {
                        spans.next();
                    }
                    let span = spans
                        .peek()
                        .filter(|sp| range.start >= sp.span.start && range.end <= sp.span.end)
                        .ok_or_else(|| {
                            KallimaError::CorruptArtifact(format!(
                                "missing coalesced range for KSP2 block {b} in {}",
                                self.seg_key_str
                            ))
                        })?;
                    let data = span.data.as_ref().ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing bytes for KSP2 block {b} in {}",
                            self.seg_key_str
                        ))
                    })?;
                    let s = (range.start - span.span.start) as usize;
                    let e = (range.end - span.span.start) as usize;
                    if e > data.len() {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "truncated KSP2 block {b} in {}",
                            self.seg_key_str
                        )));
                    }
                    let blk_bytes = &data[s..e];
                    if let Some(write) = write {
                        write.save(&self.storage, blk_bytes);
                    }
                    let block = SegmentedBlockCache::copy_block(
                        Some(&self.block_cache),
                        block_cache_key(&self.seg_key_str, b),
                        bypass,
                        blk_bytes,
                    )?;
                    // A tight budget may evict this block immediately, even before
                    // peers wake up. Hand them the same bytes without a cache reread.
                    notify.0.lock().unwrap_or_else(|e| e.into_inner()).bytes = Some(block.clone());
                    results[slot] = Some(block);
                }
            }

            // Release our owned inflight entries before waiting on peer blocks to avoid any cycle.
            drop(guard);

            for (slot, notify) in to_wait {
                let mut result = notify.0.lock().unwrap_or_else(|e| e.into_inner());
                while !result.done {
                    check_current_interrupt_now()?;
                    result = notify
                        .1
                        .wait_timeout(result, Duration::from_millis(10))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                check_current_interrupt_now()?;
                results[slot] = result.bytes.clone();
            }
        }

        results
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| {
                    KallimaError::Storage(format!(
                        "failed to fetch KSP2 block {} from {}",
                        block_at(i),
                        self.seg_key_str
                    ))
                })
            })
            .collect()
    }
}

#[cfg(feature = "ft-tantivy")]
impl Ksp2BlockFetcher for KsegFtBlockFetcher {
    fn reserve_reader_bytes(
        &self,
        bytes: u64,
    ) -> Result<Option<crate::runtime::MemoryReservation>> {
        self.block_cache
            .memory()
            .try_reserve(crate::runtime::MemoryPoolKind::HotReaders, bytes)
            .map(Some)
    }

    fn total_len(&self) -> u64 {
        self.ft_entry_len
    }

    fn fetch_blocks(&self, first_block: u64, last_block: u64) -> Result<Vec<Arc<[u8]>>> {
        Ok(self
            .fetch_leased_blocks(first_block, last_block)?
            .into_iter()
            .map(|b| Arc::from(b.as_ref()))
            .collect())
    }

    fn fetch_leased_blocks(&self, first_block: u64, last_block: u64) -> Result<Vec<bytes::Bytes>> {
        check_current_interrupt_now()?;
        if first_block > last_block {
            return Ok(Vec::new());
        }
        if self.block_len(last_block) == 0 {
            return Err(KallimaError::CorruptArtifact(format!(
                "KSP2 block {last_block} out of bounds for ft.idx len {}",
                self.ft_entry_len
            )));
        }
        let count = usize::try_from(last_block - first_block + 1)
            .map_err(|_| KallimaError::CorruptArtifact("KSP2 block count overflow".into()))?;
        self.fetch_batch(count, |slot| first_block + slot as u64, false)
    }

    fn prefetch_budget(&self) -> u64 {
        self.prefetch_limit()
            .min(self.block_cache.memory_headroom() / 2)
    }

    fn fetch_block_set(&self, blocks: &[u64]) -> Result<Vec<Arc<[u8]>>> {
        Ok(self
            .fetch_leased_block_set(blocks)?
            .into_iter()
            .map(|b| Arc::from(b.as_ref()))
            .collect())
    }

    fn fetch_leased_block_set(&self, blocks: &[u64]) -> Result<Vec<bytes::Bytes>> {
        check_current_interrupt_now()?;
        // Headroom is a planning hint and may change between probe and fetch.
        let mut remaining = self.prefetch_limit();
        for (i, &b) in blocks.iter().enumerate() {
            let len = self.block_len(b);
            if len == 0 || (i > 0 && blocks[i - 1] >= b) {
                return Err(KallimaError::InvalidArgument(format!(
                    "KSP2 prefetch expects strictly increasing, in-bounds blocks, got {b} at {i}"
                )));
            }
            remaining = remaining.checked_sub(len).ok_or_else(|| {
                KallimaError::InvalidArgument("KSP2 prefetch exceeds byte budget".into())
            })?;
        }
        self.fetch_batch(blocks.len(), |slot| blocks[slot], true)
    }
}

/// Opens a lazy `tantivy-split-v2` [`FullTextReader`] (`LazyTantivyHandle`) from local
/// `seg_dir/ft_hotcache.bin` with on-demand `16 KiB` block caching.
#[cfg(feature = "ft-tantivy")]
#[allow(clippy::too_many_arguments)]
pub fn open_lazy_ft_from_cached_hotcache(
    seg_dir: PathBuf,
    seg_key: ObjPath,
    storage: Arc<StorageClient>,
    block_cache: Arc<SegmentedBlockCache>,
    ft_entry: &KsegEntrySpec,
    tokenizer_id: &str,
    rt_handle: tokio::runtime::Handle,
) -> Result<Box<dyn FullTextReader>> {
    open_tracked_lazy_ft(
        seg_dir,
        seg_key,
        storage,
        block_cache,
        ft_entry,
        tokenizer_id,
        rt_handle,
        None,
    )
}

#[cfg(feature = "ft-tantivy")]
#[allow(clippy::too_many_arguments)]
pub(super) fn open_tracked_lazy_ft(
    seg_dir: PathBuf,
    seg_key: ObjPath,
    storage: Arc<StorageClient>,
    block_cache: Arc<SegmentedBlockCache>,
    ft_entry: &KsegEntrySpec,
    tokenizer_id: &str,
    rt_handle: tokio::runtime::Handle,
    disk: Option<LazyDiskTracker>,
) -> Result<Box<dyn FullTextReader>> {
    let path = seg_dir.join(FT_HOTCACHE_FILE);
    let len = fs::metadata(&path)?.len();
    let mut charge = block_cache
        .memory()
        .try_reserve(crate::runtime::MemoryPoolKind::HotReaders, len)?;
    let hot_bytes = fs::read(&path)?;
    let bundle = Ksp2HotcacheBundle::from_budgeted_bundle(&hot_bytes, Some(&mut charge))?;
    drop(hot_bytes);
    charge.shrink(len);
    let seg_key_str = seg_key.to_string();
    let fetcher = Arc::new(KsegFtBlockFetcher {
        seg_dir,
        seg_key,
        seg_key_str,
        ft_entry_offset: ft_entry.offset,
        ft_entry_len: ft_entry.raw_len,
        storage,
        block_cache,
        rt_handle,
        inflight: Mutex::new(HashMap::new()),
        disk,
        _hotcache: Some(charge),
    });
    open_lazy_tantivy_split_v2(bundle, fetcher, tokenizer_id)
}

#[cfg(test)]
#[cfg(feature = "ft-tantivy")]
mod tests {
    use super::*;
    use crate::cache::NamespaceCacheManager;
    use crate::clock::ManualClock;
    use crate::config::{CacheConfig, IoConfig};
    use crate::index::default_registry;
    use crate::index::fulltext::tantivy_hotcache::{Ksp2Trailer, KSP2_VERSION};
    use crate::runtime::context::SyncExecContextGuard;
    use crate::runtime::{with_exec_context, ExecutionContext, MemoryManager};
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    use crate::storage::IoPriority;
    use object_store::memory::InMemory;

    #[test]
    fn consecutive_tail_hint_is_bounded_and_can_shrink() {
        let hint = TailHint::default();
        let b = FT_RANGE_BLOCK_SIZE;
        for (size, expected) in [
            (0, 2 * b),
            (2 * b + 1, 4 * b),
            (u64::MAX, 6 * b),
            (17, 2 * b),
        ] {
            hint.0.store(size, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(hint.probe_bytes(), expected);
        }
    }

    fn test_fetcher(dir: &Path, cfg: IoConfig, len: u64) -> KsegFtBlockFetcher {
        let storage = Arc::new(StorageClient::new_with_io(
            Arc::new(InMemory::new()),
            None,
            cfg,
        ));
        let key = storage.segment_key("books/g/r-2", "s");
        KsegFtBlockFetcher {
            seg_dir: dir.to_owned(),
            seg_key_str: key.to_string(),
            seg_key: key,
            ft_entry_offset: 13,
            ft_entry_len: len,
            storage,
            block_cache: SegmentedBlockCache::new(1024 * 1024, MemoryManager::new(2 * 1024 * 1024)),
            rt_handle: tokio::runtime::Handle::current(),
            inflight: Mutex::new(HashMap::new()),
            disk: None,
            _hotcache: None,
        }
    }

    #[tokio::test]
    async fn sparse_reads_are_exact_bounded_and_reusable_by_demand() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let b = FT_RANGE_BLOCK_SIZE;
        let cfg = IoConfig {
            max_inflight_bytes: 2 * b + 7,
            range_coalesce_gap_bytes: 4 * b,
            ..Default::default()
        };
        let f = test_fetcher(dir.path(), cfg, 3 * b + 7);
        let mut data = vec![99; f.ft_entry_offset as usize];
        data.extend((0..f.ft_entry_len).map(|i| (i / b) as u8));
        f.storage.put_create(&f.seg_key, data.into()).await?;
        tokio::task::spawn_blocking(move || -> Result<()> {
            assert_eq!(f.prefetch_budget(), 2 * b + 7);
            assert!(f.fetch_block_set(&[])?.is_empty());
            for invalid in [&[1, 0][..], &[1, 1], &[4], &[u64::MAX], &[0, 1, 2]] {
                assert!(f.fetch_block_set(invalid).is_err());
            }
            assert!(f.fetch_blocks(0, u64::MAX).is_err());
            {
                let ctx = ExecutionContext::background(Arc::new(ManualClock::new(1)));
                let _guard = SyncExecContextGuard::enter(Some(ctx));
                assert_eq!(f.prefetch_budget(), 0);
                assert!(f.fetch_block_set(&[0]).is_err());
            }
            assert_eq!(f.storage.metrics().range_gets, 0);
            let blocks = f.fetch_leased_block_set(&[0, 1, 3])?;
            assert_eq!(blocks.len(), 3);
            assert_eq!(blocks[0].as_ref(), vec![0; b as usize]);
            assert_eq!(blocks[1].as_ref(), vec![1; b as usize]);
            assert_eq!(blocks[2].as_ref(), &[3; 7]);
            assert_eq!(f.storage.metrics().range_gets, 2);
            assert_eq!(f.storage.metrics().bytes_downloaded, 2 * b + 7);
            assert!(!f.block_disk_path(2).exists());
            assert_eq!(blocks[0].as_ptr(), f.fetch_leased_blocks(0, 0)?[0].as_ptr());

            f.storage.fault_injector().add_rule(FaultRule::once(
                FailpointKind::ReadRange,
                FaultAction::StorageError("failed range".into()),
            ));
            assert!(f.fetch_block_set(&[1, 2]).is_err());
            assert!(f.inflight.lock().unwrap().is_empty());
            let retry = f.fetch_blocks(1, 3)?;
            assert_eq!(retry[1].as_ref(), vec![2; b as usize]);
            assert_eq!(f.storage.metrics().bytes_downloaded, 3 * b + 7);
            Ok(())
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn sparse_and_demand_share_flights_and_allow_independent_cancellation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = IoConfig {
            max_foreground_concurrency: 1,
            ..Default::default()
        };
        let f = Arc::new(test_fetcher(dir.path(), cfg, 3 * FT_RANGE_BLOCK_SIZE));
        let len = (f.ft_entry_offset + f.ft_entry_len) as usize;
        f.storage
            .put_create(&f.seg_key, vec![42; len].into())
            .await?;
        let permit = f.storage.acquire_io_permit(IoPriority::Foreground).await?;
        let owner = f.clone();
        let leader = tokio::task::spawn_blocking(move || owner.fetch_leased_block_set(&[0, 2]));
        let wait_for_claims = |refs| {
            let f = f.clone();
            tokio::time::timeout(Duration::from_secs(5), async move {
                loop {
                    {
                        let map = f.inflight.lock().unwrap();
                        if map.len() == 2 && map.values().all(|v| Arc::strong_count(v) >= refs) {
                            return;
                        }
                    }
                    tokio::task::yield_now().await;
                }
            })
        };
        wait_for_claims(2).await.unwrap(); // map and owner
        let reader = f.clone();
        let follower = tokio::task::spawn_blocking(move || reader.fetch_leased_blocks(0, 0));
        let ctx = ExecutionContext::default_system();
        let token = ctx.cancel_token.clone();
        let other = f.clone();
        let cancelled = tokio::task::spawn_blocking(move || {
            let _guard = SyncExecContextGuard::enter(Some(ctx));
            other.fetch_blocks(2, 2)
        });
        wait_for_claims(3).await.unwrap(); // one follower per block
        token.cancel();
        let err = tokio::time::timeout(Duration::from_secs(5), cancelled)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(err, Err(KallimaError::Cancelled(_))));
        drop(permit);
        let fetched = leader.await.unwrap()?;
        let shared = follower.await.unwrap()?;
        assert_eq!(fetched[0].as_ptr(), shared[0].as_ptr());
        f.block_cache.invalidate_prefix("");
        let memory = f.block_cache.memory();
        assert_eq!(memory.used_bytes(), 2 * FT_RANGE_BLOCK_SIZE);
        drop(fetched);
        assert_eq!(memory.used_bytes(), FT_RANGE_BLOCK_SIZE);
        drop(shared);
        assert_eq!(memory.used_bytes(), 0);
        assert!(f.inflight.lock().unwrap().is_empty());
        assert_eq!(f.storage.metrics().range_gets, 2);
        Ok(())
    }

    #[tokio::test]
    async fn probe_caches_only_complete_blocks_after_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let b = FT_RANGE_BLOCK_SIZE;
        let f = test_fetcher(dir.path(), IoConfig::default(), 3 * b + 127);
        assert_eq!(f.prefetch_budget(), 1024 * 1024);
        let entry = KsegEntrySpec {
            name: "ft.idx".into(),
            offset: f.ft_entry_offset,
            raw_len: f.ft_entry_len,
            compressed_len: f.ft_entry_len,
            encoding: EntryEncoding::Raw,
            crc32: 0,
        };
        let invalid = KsegEntrySpec {
            offset: u64::MAX,
            ..entry.clone()
        };
        assert!(
            ensure_ksp2_hotcache(&f.storage, &f.seg_key, &invalid, &f.seg_dir)
                .await
                .is_err()
        );
        assert_eq!(f.storage.metrics().range_gets, 0);
        let hydrate = || ensure_ksp2_hotcache(&f.storage, &f.seg_key, &entry, &f.seg_dir);
        let footer = br#"{"entries":{}}"#;
        let hot = zstd::bulk::compress(b"KHOT\x01\0\0\0\0\0\0\0", 3)?;
        let mut bundle = footer.to_vec();
        bundle.extend_from_slice(&hot);
        bundle.extend_from_slice(
            &Ksp2Trailer {
                footer_len: footer.len() as u64,
                hotcache_len: hot.len() as u64,
                payload_crc32: crc32fast::hash(&bundle),
                version: KSP2_VERSION,
            }
            .to_bytes(),
        );
        let mut data = vec![11; entry.end() as usize - bundle.len()];
        data.extend_from_slice(&bundle);
        f.storage
            .put_create(&f.seg_key, data.clone().into())
            .await?;
        f.storage.fault_injector().add_rule(FaultRule::once(
            FailpointKind::CacheAtomicRename,
            FaultAction::Enospc,
        ));
        assert!(hydrate().await.is_err());
        assert!(!f.seg_dir.join(FT_BLOCKS_CACHE_DIR).exists());
        let ctx = ExecutionContext::background(Arc::new(ManualClock::new(1)));
        assert!(!with_exec_context(ctx, hydrate()).await?);
        assert!(!f.seg_dir.join(FT_BLOCKS_CACHE_DIR).exists());
        fs::remove_file(f.seg_dir.join(FT_HOTCACHE_FILE))?;
        assert!(!hydrate().await?);
        assert!(hydrate().await?);
        assert_eq!(f.storage.metrics().range_gets, 3);
        assert_eq!(f.block_cache.stats().entries, 0);
        assert!(!f.block_disk_path(1).exists()); // probe starts 127 bytes into block 1
        let start = (entry.offset + 2 * b) as usize;
        assert_eq!(
            f.try_read_local(2, false)?.unwrap().as_ref(),
            &data[start..start + b as usize]
        );
        assert_eq!(
            f.try_read_local(3, false)?.unwrap().as_ref(),
            &data[start + b as usize..]
        );

        // When the bundle begins exactly on a block boundary, its own block
        // already lives in ft_hotcache.bin and must not be copied again.
        let aligned = test_fetcher(
            &dir.path().join("aligned"),
            IoConfig::default(),
            3 * b + bundle.len() as u64,
        );
        let aligned_entry = KsegEntrySpec {
            raw_len: aligned.ft_entry_len,
            compressed_len: aligned.ft_entry_len,
            ..entry
        };
        let mut data = vec![11; (aligned_entry.offset + 3 * b) as usize];
        data.extend_from_slice(&bundle);
        aligned
            .storage
            .put_create(&aligned.seg_key, data.into())
            .await?;
        ensure_ksp2_hotcache(
            &aligned.storage,
            &aligned.seg_key,
            &aligned_entry,
            &aligned.seg_dir,
        )
        .await?;
        assert!(aligned.block_disk_path(2).exists());
        assert!(!aligned.block_disk_path(3).exists());
        Ok(())
    }

    #[tokio::test]
    async fn lazy_ft_disk_accounts_once_and_evicts_without_losing_results() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let storage = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let clock = Arc::new(ManualClock::new(1));
        let b = FT_RANGE_BLOCK_SIZE;
        let cache = NamespaceCacheManager::new(
            CacheConfig {
                dir: dir.path().to_owned(),
                max_disk_bytes: 2 * b + 4,
                ..Default::default()
            },
            storage.clone(),
            Arc::new(default_registry()),
            clock.clone(),
        )?;
        let ns = "books/g/r-2";
        let seg_dir = cache.seg_cache_dir(ns, "s");
        fs::create_dir_all(&seg_dir)?;
        let header = seg_dir.join(FT_HOTCACHE_FILE);
        fs::write(&header, b"head")?;
        cache.record_disk_usage(ns);
        let key = storage.segment_key(ns, "s");
        let len = 3 * b + 7;
        storage
            .put_create(&key, vec![3u8; len as usize].into())
            .await?;
        let fetcher = KsegFtBlockFetcher {
            seg_dir,
            seg_key_str: key.to_string(),
            seg_key: key,
            ft_entry_offset: 0,
            ft_entry_len: len,
            storage: storage.clone(),
            block_cache: SegmentedBlockCache::new(0, cache.memory.clone()),
            rt_handle: tokio::runtime::Handle::current(),
            inflight: Mutex::new(HashMap::new()),
            disk: Some(LazyDiskTracker::new(&cache.residency, ns)),
            _hotcache: None,
        };
        tokio::task::spawn_blocking(move || -> Result<()> {
            storage.fault_injector().add_rule(FaultRule::once(
                FailpointKind::CacheAtomicRename,
                FaultAction::Enospc,
            ));
            assert_eq!(fetcher.fetch_blocks(0, 0)?[0].len(), b as usize);
            assert!(!fetcher.block_disk_path(0).exists());
            assert_eq!(cache.metrics().disk_cache_bytes, 4);
            fetcher.fetch_blocks(0, 1)?;
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + 2 * b);
            // Re-publish a missing file whose old size is still in the ledger.
            fs::remove_file(fetcher.block_disk_path(1))?;
            fetcher.fetch_blocks(1, 1)?;
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + 2 * b);
            assert_eq!(cache.metrics().disk_block_evictions, 0);

            clock.advance_ms(1);
            fetcher.fetch_blocks(0, 0)?; // refresh block 0's disk recency
            clock.advance_ms(1);
            fetcher.fetch_blocks(2, 2)?;
            assert!(fetcher.block_disk_path(0).exists());
            assert!(!fetcher.block_disk_path(1).exists());
            let blocks = fetcher.fetch_blocks(3, 3)?;
            assert_eq!(blocks[0].as_ref(), &[3u8; 7]);
            assert_eq!(cache.metrics().disk_block_evictions, 2);
            assert!(!fetcher.block_disk_path(1).exists());
            assert!(fetcher.block_disk_path(2).exists());
            assert!(header.exists());
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + b + 7);
            cache.record_disk_usage("books");
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + b + 7);
            assert_eq!(cache.metrics().warm_namespaces, 1);

            cache.pin_namespace("books")?;
            // Pins protect the existing files. A miss still serves the query
            // without making a second full block fit in less than one block.
            let denied = cache.metrics().disk_rejections;
            assert_eq!(
                fetcher.fetch_blocks(0, 0)?[0].as_ref(),
                vec![3u8; b as usize]
            );
            assert_eq!(cache.metrics().disk_rejections, denied + 1);
            assert!(!fetcher.block_disk_path(0).exists());
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + b + 7);

            // Repair a short cached copy under the same pin and quota.
            let bad = fetcher.block_disk_path(2);
            fs::write(&bad, b"short")?;
            fetcher.fetch_blocks(2, 2)?;
            assert_eq!(fs::metadata(&bad)?.len(), b);
            assert_eq!(cache.metrics().disk_reserved_bytes, 0);
            assert!(cache.metrics().disk_peak_bytes <= 4 + 2 * b);
            assert!(cache.unpin_namespace("books"));
            cache.enforce_disk_budget(None);
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + b + 7);
            assert_eq!(cache.disk_blocks_snapshot().len(), 3);
            Ok(())
        })
        .await
        .unwrap()
    }
}
