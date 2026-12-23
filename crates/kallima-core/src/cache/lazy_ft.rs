//! Layer 3 Lazy HTTP `Range` Hydration & 16 KiB Block-Cached Fetcher for `tantivy-split-v2`
//! (`KSPL v2` `Hotcache`).
//!
//! Strictly obeys the 5-layer isolation invariant: contains ZERO `tantivy::*` imports.
//! Hydrates ONLY `seg_dir/ft_hotcache.bin` on cold BM25 wakeup (`1%–3%` of `ft.idx`) and
//! serves on-demand `16 KiB` block misses via:
//! 1. Scan-resistant in-memory [`SegmentedBlockCache`] (`MemoryPoolKind::BlockAndPartitionCache`)
//! 2. Local evictable disk cache `seg_dir/ft_blocks/b_{id:08}.bin`
//! 3. Per-block Single-Flight dedup + `StorageClient::get_ranges_coalesced` (`IoScheduler v2`)

#[cfg(feature = "ft-tantivy")]
use std::collections::HashMap;
#[cfg(feature = "ft-tantivy")]
use std::fs;
#[cfg(feature = "ft-tantivy")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ft-tantivy")]
use std::sync::{Arc, Condvar, Mutex};

#[cfg(feature = "ft-tantivy")]
use object_store::path::Path as ObjPath;
#[cfg(feature = "ft-tantivy")]
use ulid::Ulid;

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
fn write_file_atomic(storage: &StorageClient, path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", Ulid::new()));
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = storage.check_cache_rename(path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        if path.exists() {
            return Ok(());
        }
        return Err(e.into());
    }
    Ok(())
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
    if ft_entry.encoding != EntryEncoding::Raw {
        return Err(KallimaError::CorruptArtifact(
            "lazy KSPL v2 Hotcache requires Raw ft.idx entry".into(),
        ));
    }
    let hot_path = seg_dir.join(FT_HOTCACHE_FILE);
    if hot_path.exists() {
        return Ok(true);
    }

    let ft_end = ft_entry.end();
    let probe_len = ft_entry.raw_len.min(KSP2_INITIAL_TAIL_PROBE_BYTES);
    let probe_start = ft_end.saturating_sub(probe_len);
    let probe = storage
        .get_range_with_priority(seg_key, probe_start..ft_end, current_io_priority())
        .await?
        .ok_or_else(|| {
            KallimaError::CorruptArtifact(format!(
                "missing KSP2 tail range {probe_start}..{ft_end} in {seg_key}"
            ))
        })?;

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
    let _ = Ksp2HotcacheBundle::from_bundle_bytes(&bundle_bytes)?;
    write_file_atomic(storage, &hot_path, &bundle_bytes)?;
    Ok(false)
}

#[cfg(feature = "ft-tantivy")]
#[derive(Default)]
struct InflightResult {
    done: bool,
    bytes: Option<Arc<[u8]>>,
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
/// + per-block Single-Flight dedup + `StorageClient::get_ranges_coalesced`.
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
    fn block_cache_key(&self, block_idx: u64) -> BlockCacheKey {
        BlockCacheKey::new(self.seg_key_str.clone(), format!("ft2_b_{block_idx:08}"))
    }

    fn block_disk_path(&self, block_idx: u64) -> PathBuf {
        self.seg_dir
            .join(FT_BLOCKS_CACHE_DIR)
            .join(format!("b_{block_idx:08}.bin"))
    }

    fn try_read_local(&self, block_idx: u64, bypass_cache: bool) -> Option<Arc<[u8]>> {
        if let Some(hit) = self
            .block_cache
            .get(&self.block_cache_key(block_idx), bypass_cache)
        {
            return Some(hit);
        }
        let disk_path = self.block_disk_path(block_idx);
        if let Ok(bytes) = fs::read(&disk_path) {
            if !bytes.is_empty() {
                if !bypass_cache {
                    if let Some(disk) = &self.disk {
                        disk.touch(&disk_path);
                    }
                }
                let arc: Arc<[u8]> = Arc::from(bytes);
                self.block_cache
                    .insert(self.block_cache_key(block_idx), arc.clone(), bypass_cache);
                return Some(arc);
            }
        }
        None
    }
}

#[cfg(feature = "ft-tantivy")]
impl Ksp2BlockFetcher for KsegFtBlockFetcher {
    fn total_len(&self) -> u64 {
        self.ft_entry_len
    }

    fn fetch_blocks(&self, first_block: u64, last_block: u64) -> Result<Vec<Arc<[u8]>>> {
        check_current_interrupt_now()?;
        if first_block > last_block {
            return Ok(Vec::new());
        }
        let count = (last_block - first_block + 1) as usize;
        let bypass = current_bypass_cache();
        let mut results: Vec<Option<Arc<[u8]>>> = vec![None; count];

        // Loop handles the rare case where a peer inflight fetch failed and we take over cleanly.
        for _attempt in 0..3 {
            let mut missing: Vec<(usize, u64)> = Vec::new();
            for (slot, res) in results.iter_mut().enumerate() {
                if res.is_some() {
                    continue;
                }
                let b = first_block + slot as u64;
                if let Some(local) = self.try_read_local(b, bypass) {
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
                    let rel_start = b.saturating_mul(FT_RANGE_BLOCK_SIZE);
                    let rel_end = rel_start
                        .saturating_add(FT_RANGE_BLOCK_SIZE)
                        .min(self.ft_entry_len);
                    if rel_start >= rel_end {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "KSP2 block {b} out of bounds for ft.idx len {}",
                            self.ft_entry_len
                        )));
                    }
                    ranges.push(self.ft_entry_offset + rel_start..self.ft_entry_offset + rel_end);
                }

                let priority = current_io_priority();
                let spans = self.rt_handle.block_on(self.storage.get_ranges_coalesced(
                    &self.seg_key,
                    &ranges,
                    priority,
                ))?;

                for &(slot, b, ref notify) in &guard.claimed {
                    let rel_start = b.saturating_mul(FT_RANGE_BLOCK_SIZE);
                    let rel_end = rel_start
                        .saturating_add(FT_RANGE_BLOCK_SIZE)
                        .min(self.ft_entry_len);
                    let abs_s = self.ft_entry_offset + rel_start;
                    let abs_e = self.ft_entry_offset + rel_end;
                    let span = spans
                        .iter()
                        .find(|sp| abs_s >= sp.span.start && abs_e <= sp.span.end)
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
                    let s = (abs_s - span.span.start) as usize;
                    let e = (abs_e - span.span.start) as usize;
                    if e > data.len() {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "truncated KSP2 block {b} in {}",
                            self.seg_key_str
                        )));
                    }
                    let blk_bytes = &data[s..e];
                    let path = self.block_disk_path(b);
                    if write_file_atomic(&self.storage, &path, blk_bytes).is_ok() {
                        if let Some(disk) = &self.disk {
                            disk.published(path);
                        }
                    }
                    let arc: Arc<[u8]> = Arc::from(blk_bytes);
                    self.block_cache
                        .insert(self.block_cache_key(b), arc.clone(), bypass);
                    // A tight budget may evict this block immediately, even before
                    // peers wake up. Hand them the same bytes without a cache reread.
                    notify.0.lock().unwrap_or_else(|e| e.into_inner()).bytes = Some(arc.clone());
                    results[slot] = Some(arc);
                }
            }

            // Release our owned inflight entries before waiting on peer blocks to avoid any cycle.
            drop(guard);

            for (slot, notify) in to_wait {
                let mut result = notify.0.lock().unwrap_or_else(|e| e.into_inner());
                while !result.done {
                    result = notify.1.wait(result).unwrap_or_else(|e| e.into_inner());
                }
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
                        first_block + i as u64,
                        self.seg_key_str
                    ))
                })
            })
            .collect()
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
    let hot_bytes = fs::read(seg_dir.join(FT_HOTCACHE_FILE))?;
    let bundle = Ksp2HotcacheBundle::from_bundle_bytes(&hot_bytes)?;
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
    });
    open_lazy_tantivy_split_v2(bundle, fetcher, tokenizer_id)
}

#[cfg(all(test, feature = "ft-tantivy"))]
mod tests {
    use super::*;
    use crate::cache::NamespaceCacheManager;
    use crate::clock::ManualClock;
    use crate::config::CacheConfig;
    use crate::index::default_registry;
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    use object_store::memory::InMemory;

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
            fetcher.fetch_blocks(0, 0)?;
            assert_eq!(cache.metrics().disk_cache_bytes, 4 + 2 * b + 7);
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
