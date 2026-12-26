use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::Poll;

use futures::stream::BoxStream;
use futures::StreamExt;
use kallima_core::cache::block_cache::SegmentedBlockCache;
use kallima_core::cache::lazy_ft::{FT_BLOCKS_CACHE_DIR, FT_HOTCACHE_FILE};
use kallima_core::cache::lazy_rabitq::{ensure_krbq_coarse_header, LazyRabitqHandle};
use kallima_core::clock::ManualClock;
use kallima_core::config::{EngineConfig, IoConfig, StorageConfig};
use kallima_core::engine::{
    ConsistencyLevel, KallimaEngine, QueryRequest, ScoredDoc, UpsertDoc, WarmMode,
};
use kallima_core::index::default_registry;
#[cfg(feature = "ft-tantivy")]
use kallima_core::index::fulltext::tantivy_hotcache::{
    parse_ksp2_trailer, FT_RANGE_BLOCK_SIZE, KSP2_INITIAL_TAIL_PROBE_BYTES,
};
use kallima_core::index::spi::{
    BuildBudget, VectorBackend, VectorFilterSummaryRecord, VectorReader,
};
use kallima_core::index::vector::ivf_rabitq::{
    rebalance_krbq_partitions, IvfRabitqVectorBackend, IvfRabitqVectorReader, KrbqHeader,
    KrbqPartitionSummary, KRBQ_VERSION_2, MAX_L1_SUPER_CENTROIDS,
};
use kallima_core::runtime::{ExecutionContext, MemoryManager, QueryGuardrailTracker};
use kallima_core::simd::{dot_f32, norm_sq_f32};
use kallima_core::storage::kcol::{write_kcol_with_catalog, KCOL_BLOCK_SIZE};
use kallima_core::storage::kseg::{
    pack_kseg_from_staged_files, parse_kseg_v2_footer, parse_kseg_v2_trailer,
    write_docs_vec_bin_streaming, SegmentMeta, DOCS_KCOL_FILE, DOCS_VEC_FILE, FT_ARTIFACT_FILE,
    KSEG_V2_FOOTER_CACHE_FILE, VEC_ARTIFACT_FILE,
};
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::{InMemoryKeyProvider, StorageClient, KENC_MAGIC};
use kallima_core::types::{
    AttrValue, DistanceMetric, Document, Filter, FullTextOptions, TextMatchMode, VectorRecord,
};
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tempfile::tempdir;
use tokio::sync::oneshot;

#[path = "hotcache_hierarchical_and_crypto/lazy_vectors.rs"]
mod lazy_vectors;
#[path = "hotcache_hierarchical_and_crypto/scalar_pruning.rs"]
mod scalar_pruning;
#[path = "hotcache_hierarchical_and_crypto/vector_navigation.rs"]
mod vector_navigation;

#[derive(Debug, Clone)]
struct RecordedRead {
    path: String,
    range: Range<u64>,
}

#[derive(Debug, Default)]
struct TextProbe {
    pages: BTreeMap<String, Range<u64>>,
    active: HashSet<String>,
    peak: usize,
}

#[cfg(feature = "ft-tantivy")]
#[derive(Debug, Default)]
struct FtProbe {
    data: BTreeMap<String, Range<u64>>,
    seen: HashSet<String>,
    workers: HashSet<std::thread::ThreadId>,
    active: usize,
    peak: usize,
    gate: Option<Arc<tokio::sync::Barrier>>,
    cancel_on_pair: bool,
}

/// Wraps `InMemory` ObjectStore to record every byte range read AND allow raw byte inspection/tampering.
#[derive(Debug)]
struct RecordingObjectStore {
    inner: InMemory,
    reads: Arc<Mutex<Vec<RecordedRead>>>,
    vectors: Mutex<lazy_vectors::Probe>,
    text_probe: Mutex<TextProbe>,
    #[cfg(feature = "ft-tantivy")]
    ft_probe: Mutex<FtProbe>,
    pause_list: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

impl RecordingObjectStore {
    fn new() -> Self {
        Self {
            inner: InMemory::new(),
            reads: Arc::new(Mutex::new(Vec::new())),
            vectors: Mutex::default(),
            text_probe: Mutex::default(),
            #[cfg(feature = "ft-tantivy")]
            ft_probe: Mutex::default(),
            pause_list: Mutex::new(None),
        }
    }

    fn clear_reads(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn snapshot_reads(&self) -> Vec<RecordedRead> {
        self.reads.lock().unwrap().clone()
    }

    // Probe only the first cold data block of each split. Two requests for
    // different blocks within the same split cannot satisfy the rendezvous.
    #[cfg(feature = "ft-tantivy")]
    async fn observe_ft_block(&self, key: &str, range: &Range<u64>) -> object_store::Result<()> {
        let gate = {
            let mut p = self.ft_probe.lock().unwrap();
            let Some(data) = p.data.get(key) else {
                return Ok(());
            };
            if range.start < data.start
                || range.end > data.end
                || !(range.start - data.start).is_multiple_of(FT_RANGE_BLOCK_SIZE)
                || !(range.end - range.start).is_multiple_of(FT_RANGE_BLOCK_SIZE)
                || !p.seen.insert(key.to_string())
            {
                return Ok(());
            }
            p.workers.insert(std::thread::current().id());
            p.active += 1;
            p.peak = p.peak.max(p.active);
            p.gate.as_ref().filter(|_| p.seen.len() <= 2).cloned()
        };
        // Another worker may cancel this read while it is still suspended at
        // the barrier. Count a dropped future as finished, just like a response.
        struct ActiveRead<'a>(&'a Mutex<FtProbe>);
        impl Drop for ActiveRead<'_> {
            fn drop(&mut self) {
                self.0.lock().unwrap().active -= 1;
            }
        }
        let active = ActiveRead(&self.ft_probe);
        let result = if let Some(gate) = gate {
            // The watchdog only prevents a serial regression from hanging the suite.
            tokio::time::timeout(std::time::Duration::from_secs(10), gate.wait())
                .await
                .map(|_| ())
                .map_err(|e| object_store::Error::Generic {
                    store: "KSP2 cross-segment rendezvous",
                    source: Box::new(e),
                })
        } else {
            tokio::task::yield_now().await;
            Ok(())
        };
        drop(active);
        let probe = self.ft_probe.lock().unwrap();
        if probe.cancel_on_pair && probe.seen.len() == 2 {
            kallima_core::runtime::current_exec_context()
                .unwrap()
                .cancel_token
                .cancel();
        }
        result
    }

    async fn raw_get(&self, path: &ObjPath) -> Vec<u8> {
        self.inner
            .get(path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .to_vec()
    }

    async fn raw_put_overwrite(&self, path: &ObjPath, bytes: Vec<u8>) {
        self.inner
            .put(path, PutPayload::from_bytes(bytes.into()))
            .await
            .unwrap();
    }
}

impl fmt::Display for RecordingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordingObjectStore")
    }
}

impl ObjectStore for RecordingObjectStore {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<PutResult>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.put_opts(location, payload, opts).await })
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 ObjPath,
        opts: PutMultipartOptions,
    ) -> Pin<
        Box<
            dyn Future<Output = object_store::Result<Box<dyn MultipartUpload>>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.put_multipart_opts(location, opts).await })
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 ObjPath,
        options: GetOptions,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<GetResult>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let reads = self.reads.clone();
        let path_str = location.to_string();
        Box::pin(async move {
            let res = self.inner.get_opts(location, options).await?;
            let range = res.range.clone();
            self.observe_vector(&path_str, &range).await;
            #[cfg(feature = "ft-tantivy")]
            self.observe_ft_block(&path_str, &range).await?;
            // Only pause the exact winning KCOL pages, never FT or metadata.
            // One pending poll exposes overlap without waiting for a peer.
            let mut first = true;
            futures::future::poll_fn(|cx| {
                let mut probe = self.text_probe.lock().unwrap();
                if probe.pages.get(&path_str) != Some(&range) {
                    return Poll::Ready(());
                }
                if std::mem::take(&mut first) {
                    assert!(probe.active.insert(path_str.clone()));
                    probe.peak = probe.peak.max(probe.active.len());
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    assert!(probe.active.remove(&path_str));
                    Poll::Ready(())
                }
            })
            .await;
            reads.lock().unwrap().push(RecordedRead {
                path: path_str,
                range,
            });
            Ok(res)
        })
    }

    fn delete<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 ObjPath,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<()>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.delete(location).await })
    }

    fn list(
        &self,
        prefix: Option<&ObjPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let listing = self.inner.list(prefix);
        let Some((ready, resume)) = self.pause_list.lock().unwrap().take() else {
            return listing;
        };
        futures::stream::once(async move {
            let snapshot = listing.collect::<Vec<_>>().await;
            ready.send(()).unwrap();
            resume.await.unwrap();
            futures::stream::iter(snapshot)
        })
        .flatten()
        .boxed()
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 ObjPath>,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<ListResult>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.list_with_delimiter(prefix).await })
    }

    fn copy<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 ObjPath,
        to: &'life2 ObjPath,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<()>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.copy(from, to).await })
    }

    fn copy_if_not_exists<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 ObjPath,
        to: &'life2 ObjPath,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<()>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.copy_if_not_exists(from, to).await })
    }
}

fn make_clustered_unit_vec(seed: usize, center: &[f32], noise_scale: f32) -> Vec<f32> {
    let dim = center.len();
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    for &c in center {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        v.push(c + noise_scale * u);
    }
    let n = norm_sq_f32(&v).sqrt();
    if n > 0.0 {
        for e in &mut v {
            *e /= n;
        }
    }
    v
}

fn make_unit_vec(seed: usize, dim: usize) -> Vec<f32> {
    let zeros = vec![0.0f32; dim];
    make_clustered_unit_vec(seed, &zeros, 1.0)
}

fn range_overlap(a: &Range<u64>, b: &Range<u64>) -> u64 {
    let s = a.start.max(b.start);
    let e = a.end.min(b.end);
    e.saturating_sub(s)
}

struct RankedTiers {
    dir: tempfile::TempDir,
    store: Arc<RecordingObjectStore>,
    clock: Arc<ManualClock>,
    cfg: EngineConfig,
    pages: BTreeMap<String, Range<u64>>,
    #[cfg(feature = "ft-tantivy")]
    ft_data: BTreeMap<String, Range<u64>>,
}

async fn build_ranked_tiers(tiers: &[usize]) -> RankedTiers {
    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let dir = tempdir().unwrap();
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        default_fulltext_engine: "tantivy-split-v2".into(),
        ..EngineConfig::default()
    };
    cfg.cache.dir = dir.path().join("writer");
    cfg.compaction.tier_size_ratio = 2;
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    let writer = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    // One match per retained tier. Punctuation keeps each compressed
    // text section above 256 KiB while every document has exactly two tokens.
    let mut seed = 13u32;
    for &tier in tiers {
        for page in 0..4 * tier {
            let docs = (0..KCOL_BLOCK_SIZE)
                .map(|i| {
                    let row = page * KCOL_BLOCK_SIZE + i;
                    let mut id = format!("{tier}-{row:04}");
                    let text = if row == 0 {
                        format!("needle tier{tier}")
                    } else {
                        // Keep the first .store block outside the hotcache
                        // tail probe even in the smallest (1024-row) tier.
                        for _ in 0..128 {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            id.push(char::from(b'a' + (seed >> 28) as u8));
                        }
                        let mut text = String::from("other token ");
                        for _ in 0..640 / tier {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            text.push(char::from(b"!#$%&()*+,-./:;<"[(seed >> 28) as usize]));
                        }
                        text
                    };
                    UpsertDoc {
                        id,
                        text: Some(text),
                        ..UpsertDoc::default()
                    }
                })
                .collect();
            writer.upsert("tiers", docs).await.unwrap();
        }
        writer.compact("tiers").await.unwrap();
    }
    drop(writer);
    let manifest = load_latest_manifest(&storage, "tiers")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), tiers.len());
    let mut pages = BTreeMap::new();
    #[cfg(feature = "ft-tantivy")]
    let mut ft_data = BTreeMap::new();
    for segment in &manifest.segments {
        let key = storage.segment_key("tiers", &segment.seg_id);
        let bytes = store.raw_get(&key).await;
        let (offset, len, crc) = parse_kseg_v2_trailer(&bytes).unwrap();
        let footer =
            parse_kseg_v2_footer(&bytes[offset as usize..offset as usize + len as usize], crc)
                .unwrap();
        let entry = footer.entry(DOCS_KCOL_FILE).unwrap();
        let frames = footer.docs_ranges.as_ref().unwrap().frames(entry).unwrap();
        pages.insert(key.to_string(), frames[1].range.clone());
        #[cfg(feature = "ft-tantivy")]
        {
            let ft = footer.entry(FT_ARTIFACT_FILE).unwrap();
            let split = &bytes[ft.offset as usize..ft.end() as usize];
            let bundle = parse_ksp2_trailer(split).unwrap().bundle_len().unwrap();
            // Exclude both the speculative tail GET and any second GET for
            // the rest of a larger hotcache bundle.
            let tail = bundle.max(KSP2_INITIAL_TAIL_PROBE_BYTES);
            assert!(ft.raw_len >= tail + FT_RANGE_BLOCK_SIZE);
            ft_data.insert(key.to_string(), ft.offset..ft.end() - tail);
        }
    }

    RankedTiers {
        dir,
        store,
        clock,
        cfg,
        pages,
        #[cfg(feature = "ft-tantivy")]
        ft_data,
    }
}

#[cfg(feature = "ft-tantivy")]
#[tokio::test]
async fn lazy_metadata_pairs_ranges_and_treats_tail_length_as_a_hint() {
    use kallima_core::storage::manifest::commit_next_manifest;

    let RankedTiers {
        dir,
        store,
        clock,
        mut cfg,
        ..
    } = build_ranked_tiers(&[1]).await;
    let storage = StorageClient::new(store.clone(), None);
    let mut manifest = load_latest_manifest(&storage, "tiers")
        .await
        .unwrap()
        .unwrap();
    let seg = &manifest.segments[0];
    let key = storage.segment_key("tiers", &seg.seg_id);
    let bytes = store.raw_get(&key).await;
    let size = bytes.len() as u64;
    let (offset, len, crc) = parse_kseg_v2_trailer(&bytes).unwrap();
    let footer =
        parse_kseg_v2_footer(&bytes[offset as usize..offset as usize + len as usize], crc).unwrap();
    let ft = footer.entry(FT_ARTIFACT_FILE).unwrap();
    let docs = footer.entry(DOCS_KCOL_FILE).unwrap();
    let frames = footer.docs_ranges.as_ref().unwrap().frames(docs).unwrap();
    assert_eq!(ft.end(), docs.offset);
    assert_eq!(docs.end(), offset);
    let tail = frames.last().unwrap().range.start..size;
    let prefix = ft.end() - KSP2_INITIAL_TAIL_PROBE_BYTES..frames[0].range.end;
    let hint = size - tail.start;
    assert_eq!(seg.docs_tail_bytes, Some(hint));

    // Each epoch points at the same immutable segment. A missing or stale
    // hint must never override the checksummed frame directory.
    for (case, value) in [
        ("exact", Some(hint)),
        ("bad-prefix", Some(hint)),
        ("bad-suffix", Some(hint)),
        ("small-budget", Some(hint)),
        ("absent", None),
        ("short", Some(hint - 1)),
        ("almost-full", Some(size - 1)),
        ("oversized", Some(u64::MAX)),
    ] {
        if value != Some(hint) {
            let prev = manifest.epoch;
            manifest.epoch += 1;
            manifest.segments[0].docs_tail_bytes = value;
            commit_next_manifest(&storage, "tiers", &manifest, prev)
                .await
                .unwrap();
        }
        cfg.cache.dir = dir.path().join(case);
        let mut io = cfg.io.clone();
        if case == "small-budget" {
            io.max_inflight_bytes = 4096;
        }
        let reader = KallimaEngine::open_with(
            cfg.clone(),
            default_registry(),
            clock.clone(),
            Arc::new(StorageClient::new_with_io(store.clone(), None, io)),
        )
        .unwrap();
        store.clear_reads();
        let request = QueryRequest {
            text: Some("needle".into()),
            top_k: 1,
            ..QueryRequest::default()
        };
        if matches!(case, "bad-prefix" | "bad-suffix") {
            let mut corrupted = bytes.clone();
            let pos = if case == "bad-prefix" {
                docs.offset
            } else {
                tail.start
            };
            corrupted[pos as usize] ^= 1;
            store.raw_put_overwrite(&key, corrupted).await;
            let result = reader.query("tiers", request).await;
            store.raw_put_overwrite(&key, bytes.clone()).await;
            assert!(
                matches!(
                    result,
                    Err(kallima_core::error::KallimaError::CorruptArtifact(_))
                ),
                "{case}"
            );
            let local = cfg
                .cache
                .dir
                .join("ns/tiers")
                .join(format!("seg_{}", manifest.segments[0].seg_id));
            assert!(!local.join("docs.kcol.meta").exists());
            assert!(!local.join(FT_HOTCACHE_FILE).exists());
            continue;
        }
        let hits = reader.query("tiers", request).await.unwrap().results;
        assert_eq!(hits.len(), 1, "{case}");
        assert_eq!(hits[0].id, "1-0000");
        assert_eq!(hits[0].text.as_deref(), Some("needle tier1"));
        let reads: Vec<_> = store
            .snapshot_reads()
            .into_iter()
            .filter(|r| r.path == key.as_ref())
            .map(|r| r.range)
            .collect();
        assert!(!reads.is_empty(), "{case}");
        assert!(reads.iter().all(|r| r.start > 0 && r.end <= size), "{case}");
        let winner = &frames[1].range;
        let fetched: u64 = reads.iter().map(|r| range_overlap(r, winner)).sum();
        assert_eq!(fetched, winner.end - winner.start, "{case}");
        for metadata in [&frames[0].range, &frames.last().unwrap().range] {
            let fetched: u64 = reads.iter().map(|r| range_overlap(r, metadata)).sum();
            assert_eq!(fetched, metadata.end - metadata.start, "{case}");
        }
        if case == "small-budget" {
            assert!(!reads.contains(&prefix));
            assert!(reads.contains(&frames[0].range));
        }
        if case == "exact" {
            // Keep requests covering the KSP2 trailer or anything after it.
            // There should be no duplicate probe or adjacent text overlap.
            let ranges: Vec<_> = reads.iter().filter(|r| r.end >= ft.end()).collect();
            assert_eq!(ranges, [&tail, &prefix, winner]);
        }
    }
}

// Equal term frequencies and lengths give the largest tier the highest IDF.
fn assert_ranked_tiers(hits: &[ScoredDoc]) {
    assert_eq!(hits.len(), 3);
    for (hit, tier) in hits.iter().zip([4, 2, 1]) {
        assert_eq!(hit.id, format!("{tier}-0000"));
        assert_eq!(hit.text, Some(format!("needle tier{tier}")));
    }
}

#[cfg(feature = "ft-tantivy")]
#[tokio::test]
async fn cold_bm25_blocks_overlap_only_with_range_slots_and_query_workers() {
    let RankedTiers {
        dir,
        store,
        clock,
        mut cfg,
        ft_data,
        ..
    } = build_ranked_tiers(&[4, 2, 1]).await;
    let request = QueryRequest {
        text: Some("needle".into()),
        top_k: 3,
        profile: true,
        ..QueryRequest::default()
    };
    let budget = cfg.guardrails.max_memory_per_query;
    for (slots, workers, bytes, peak) in [
        (2, 2, budget, 2),
        (1, 2, budget, 1),
        (2, 1, budget, 1),
        // Three 64-hit buffers would use more than half of this query's budget.
        (2, 2, 160 * 1024, 1),
    ] {
        cfg.cache.dir = dir.path().join(format!("ft-{slots}-{workers}-{bytes}"));
        cfg.guardrails.max_memory_per_query = bytes;
        cfg.io.max_parallel_ranges = slots;
        cfg.runtime.query_cpu_threads = workers;
        let client = StorageClient::new_with_io(store.clone(), None, cfg.io.clone());
        let reader = KallimaEngine::open_with(
            cfg.clone(),
            default_registry(),
            clock.clone(),
            Arc::new(client),
        )
        .unwrap();
        *store.ft_probe.lock().unwrap() = FtProbe {
            data: ft_data.clone(),
            gate: (peak == 2).then(|| Arc::new(tokio::sync::Barrier::new(2))),
            ..FtProbe::default()
        };
        let result = reader.query("tiers", request.clone()).await.unwrap();
        assert_ranked_tiers(&result.results);
        let profile = result.profile.unwrap();
        assert!(profile.query_phase_us >= profile.bm25_us);
        let probe = store.ft_probe.lock().unwrap();
        assert_eq!(probe.seen.len(), 3);
        assert_eq!(probe.peak, peak, "slots={slots}, workers={workers}");
        assert_eq!(probe.active, 0);
        assert!((peak..=workers).contains(&probe.workers.len()));
    }

    // Cancel from a worker after the two different splits rendezvous.
    // Neither the third split nor a partial ranking should escape the error.
    cfg.guardrails.max_memory_per_query = budget;
    cfg.cache.dir = dir.path().join("ft-cancel");
    let tracker = QueryGuardrailTracker::new(cfg.guardrails.clone(), None);
    let ctx = ExecutionContext::builder(clock.clone())
        .guardrails(Some(tracker.clone()))
        .build();
    let client = StorageClient::new_with_io(store.clone(), None, cfg.io.clone());
    let reader =
        KallimaEngine::open_with(cfg, default_registry(), clock, Arc::new(client)).unwrap();
    *store.ft_probe.lock().unwrap() = FtProbe {
        data: ft_data,
        gate: Some(Arc::new(tokio::sync::Barrier::new(2))),
        cancel_on_pair: true,
        ..FtProbe::default()
    };
    let cancelled = reader
        .query_with_context("tiers", request.clone(), ctx.clone())
        .await;
    assert!(matches!(
        cancelled,
        Err(kallima_core::error::KallimaError::Cancelled(_))
    ));
    assert!(ctx.cancel_token.is_cancelled());
    assert_eq!(tracker.usage().memory_bytes, 0);
    {
        let mut probe = store.ft_probe.lock().unwrap();
        assert_eq!(probe.seen.len(), 2);
        assert_eq!(probe.active, 0);
        *probe = FtProbe::default();
    }
    assert_ranked_tiers(&reader.query("tiers", request).await.unwrap().results);
}

#[tokio::test]
async fn ranked_text_pages_share_range_slots_across_segments() {
    let RankedTiers {
        dir,
        store,
        clock,
        mut cfg,
        pages,
        ..
    } = build_ranked_tiers(&[4, 2, 1]).await;
    let request = QueryRequest {
        text: Some("needle".into()),
        top_k: 3,
        ..QueryRequest::default()
    };
    let byte_limit = cfg.io.max_inflight_bytes;
    // Each indivisible compressed page exceeds the last byte budget.
    assert!(pages.values().all(|p| p.end - p.start > 4096));
    for (parallel, bytes, peak) in [(2, byte_limit, 2), (1, byte_limit, 1), (3, 4096, 1)] {
        cfg.cache.dir = dir.path().join(format!("reader-{parallel}"));
        cfg.io.max_parallel_ranges = parallel;
        cfg.io.max_inflight_bytes = bytes;
        let client = StorageClient::new_with_io(store.clone(), None, cfg.io.clone());
        let reader = KallimaEngine::open_with(
            cfg.clone(),
            default_registry(),
            clock.clone(),
            Arc::new(client),
        )
        .unwrap();
        *store.text_probe.lock().unwrap() = TextProbe {
            pages: pages.clone(),
            ..TextProbe::default()
        };
        for cold in [true, false] {
            store.clear_reads();
            let hits = reader
                .query("tiers", request.clone())
                .await
                .unwrap()
                .results;
            assert_ranked_tiers(&hits);
            let reads = store.snapshot_reads();
            for (key, page) in &pages {
                let fetched: u64 = reads
                    .iter()
                    .filter(|r| &r.path == key)
                    .map(|r| range_overlap(&r.range, page))
                    .sum();
                assert_eq!(
                    fetched,
                    if cold { page.end - page.start } else { 0 },
                    "{key}"
                );
            }
            assert_eq!(store.text_probe.lock().unwrap().peak, peak);
        }
    }

    // A bad page must abort the entire ranking, release the shared reservation
    // and leave the same reader able to fetch a clean copy on retry.
    *store.text_probe.lock().unwrap() = TextProbe::default();
    cfg.cache.dir = dir.path().join("corrupt");
    cfg.io.max_parallel_ranges = 2;
    cfg.io.max_inflight_bytes = byte_limit;
    let client = StorageClient::new_with_io(store.clone(), None, cfg.io.clone());
    let tracker = QueryGuardrailTracker::new(cfg.guardrails.clone(), None);
    let ctx = ExecutionContext::builder(clock.clone())
        .guardrails(Some(tracker.clone()))
        .build();
    let reader =
        KallimaEngine::open_with(cfg, default_registry(), clock, Arc::new(client)).unwrap();
    let (key, page) = pages.first_key_value().unwrap();
    let key = ObjPath::from(key.as_str());
    let original = store.raw_get(&key).await;
    let mut bad = original.clone();
    bad[page.start as usize] ^= 1;
    store.raw_put_overwrite(&key, bad).await;
    let failed = reader
        .query_with_context("tiers", request.clone(), ctx)
        .await;
    assert!(matches!(
        failed,
        Err(kallima_core::error::KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(tracker.usage().memory_bytes, 0);
    store.raw_put_overwrite(&key, original).await;
    let retry = reader.query("tiers", request).await.unwrap();
    assert_eq!(retry.results.len(), 3);
    for (hit, tier) in retry.results.iter().zip([4, 2, 1]) {
        assert_eq!(hit.text, Some(format!("needle tier{tier}")));
    }
}

/// Pillar 1: Quickwit-style `tantivy-split-v2` (`KSPL v2` `Hotcache`) end-to-end test:
/// - Verifies `< 5%` of `ft.idx` downloaded on a cold single-term BM25 query over a multi-MiB index
/// - Verifies only winning text pages are fetched, including no text on a miss and reuse on disk
/// - Verifies bit-exact BM25 score parity against local mmap `tantivy-split-v1` across
///   Standard (EN + ZH), Phrase, Prefix, Fuzzy, field_boosts, Filter, and TTL expiry
/// - Verifies 2nd query hits `SegmentedBlockCache` (0 additional Range GETs) and `WarmMode::Full` upgrades cleanly.
#[tokio::test]
async fn test_tantivy_split_v2_hotcache_cold_bm25_parity_and_sub_5pct_egress() {
    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let write_cache_v1 = tempdir().unwrap();
    let write_cache_v2 = tempdir().unwrap();

    let mut cfg_v1 = EngineConfig {
        storage: StorageConfig::Memory,
        default_fulltext_engine: "tantivy-split-v1".to_string(),
        ..EngineConfig::default()
    };
    cfg_v1.cache.dir = write_cache_v1.path().to_path_buf();
    cfg_v1.cache.idle_unload_secs = 0;
    cfg_v1.compaction.wal_count_threshold = 0;

    let mut cfg_v2 = cfg_v1.clone();
    cfg_v2.cache.dir = write_cache_v2.path().to_path_buf();
    cfg_v2.default_fulltext_engine = "tantivy-split-v2".to_string();

    let eng_v1 = KallimaEngine::open_with(
        cfg_v1.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();
    let eng_v2 = KallimaEngine::open_with(
        cfg_v2.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    // Build a realistic 10,000-doc corpus with a Zipfian vocabulary (~4,000 terms, ~85 tokens/doc)
    // so the clean single-segment `ft.idx` exceeds 2.5 MiB and demonstrates `< 5%` cold egress.
    let n_docs = 10_000usize;
    let make_doc = |i: usize| {
        let mut text = String::with_capacity(900);
        use std::fmt::Write as _;
        let _ = write!(&mut text, "docgrp_{} ", i / 32);
        let mut h: u64 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..84 {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            let v = h.wrapping_mul(0x2545_F491_4F6C_DD1D);
            // Skewed vocabulary (Zipf-like mix of common + medium + tail terms across ~4,000 words).
            let tok = if (v & 3) == 0 {
                v % 256
            } else {
                256 + (v % 3_840)
            };
            let _ = write!(&mut text, "word{tok:04} ");
        }
        // Inject rare targeted terms & bilingual phrases on a few specific documents.
        let mut attrs = BTreeMap::new();
        attrs.insert("bucket".into(), AttrValue::I64((i % 20) as i64));
        let mut ttl_secs = None;
        if i == 42 || i == 3141 || i == 5555 {
            text.push_str(" zephyrkallima quantum ledger 枯叶蝶热缓存");
            attrs.insert(
                "title".into(),
                AttrValue::String("zephyrkallima architectural guide".into()),
            );
        }
        if i == 3141 {
            // Expires after clock advances 200 seconds.
            ttl_secs = Some(100);
        }
        if i == 1337 {
            text.push_str(" zephyrkallimz fuzzy neighbor quickwit split");
            attrs.insert("title".into(), AttrValue::String("fuzzy test".into()));
        }
        UpsertDoc {
            id: format!("doc_{i:05}"),
            text: Some(text),
            vector: None,
            named_vectors: BTreeMap::new(),
            attributes: attrs,
            ttl_secs,
            created_at_ms: Some(1_700_000_000_000 + i as i64),
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        }
    };

    // Write in 1,000-doc batches and compact to 1 immutable `.kseg v2` per namespace.
    for start in (0..n_docs).step_by(1000) {
        let chunk: Vec<_> = (start..(start + 1000).min(n_docs)).map(make_doc).collect();
        eng_v1.upsert("ns_v1", chunk.clone()).await.unwrap();
        eng_v2.upsert("ns_v2", chunk).await.unwrap();
    }
    eng_v1.compact_full("ns_v1").await.unwrap();
    {
        // Pause a strong GET after listing the WAL-only namespace. A concurrent
        // BM25 refresh installs a new partial reader before GET clones its view.
        let dir = tempdir().unwrap();
        let mut cfg = cfg_v2.clone();
        cfg.cache.dir = dir.path().to_owned();
        let reader =
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone())
                .unwrap();
        let ids = [make_doc(42).id];
        let get = || reader.get("ns_v2", &ids, false, ConsistencyLevel::Strong);
        let original = get().await.unwrap();
        assert_eq!(original.len(), 1);
        let (ready, listed) = oneshot::channel();
        let (resume, paused) = oneshot::channel();
        *store.pause_list.lock().unwrap() = Some((ready, paused));
        let (result, ()) = tokio::join!(get(), async {
            listed.await.unwrap();
            eng_v2.compact_full("ns_v2").await.unwrap();
            let hits = reader
                .query(
                    "ns_v2",
                    QueryRequest {
                        text: Some("zephyrkallima".into()),
                        consistency: ConsistencyLevel::Strong,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(hits.results.len(), 3);
            let m = load_latest_manifest(&storage, "ns_v2")
                .await
                .unwrap()
                .unwrap();
            let local = dir
                .path()
                .join("ns/ns_v2")
                .join(format!("seg_{}", m.segments[0].seg_id));
            assert!(local.join("docs.kcol.meta").exists());
            assert!(!local.join(DOCS_KCOL_FILE).exists());
            resume.send(()).unwrap();
        });
        assert_eq!(result.unwrap(), original);
    }

    // Locate `ft.idx` entry byte bounds inside `ns_v2`'s `.kseg v2`.
    let m2 = load_latest_manifest(&storage, "ns_v2")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m2.segments.len(), 1);
    let seg2 = &m2.segments[0];
    assert_eq!(seg2.fulltext_engine, "tantivy-split-v2");
    let seg2_key = storage.segment_key("ns_v2", &seg2.seg_id);
    let seg2_raw = store.raw_get(&seg2_key).await;
    let (foff, flen, fcrc) = parse_kseg_v2_trailer(&seg2_raw).unwrap();
    let footer2 = parse_kseg_v2_footer(
        &seg2_raw[foff as usize..(foff as usize + flen as usize)],
        fcrc,
    )
    .unwrap();
    let ft_entry = footer2.entry(FT_ARTIFACT_FILE).unwrap();
    assert!(
        ft_entry.raw_len > 2 * 1024 * 1024,
        "expected multi-MiB ft.idx, got {} bytes",
        ft_entry.raw_len
    );
    let ft_byte_range = ft_entry.offset..ft_entry.end();
    let docs_entry = footer2.entry(DOCS_KCOL_FILE).unwrap();
    let frames = footer2
        .docs_ranges
        .as_ref()
        .unwrap()
        .frames(docs_entry)
        .unwrap();
    let pages = &frames[1..frames.len() - 1];
    assert_eq!(pages.len(), n_docs.div_ceil(KCOL_BLOCK_SIZE));

    // Compaction sorts these fixed-width IDs lexicographically, so the numeric suffix
    // gives the KCOL row. Rebuild the source document independently of either reader.
    let row = |hit: &ScoredDoc| {
        hit.id
            .strip_prefix("doc_")
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    let check_content = |hits: &[ScoredDoc]| {
        for hit in hits {
            let expected = make_doc(row(hit));
            assert_eq!(hit.id, expected.id);
            assert_eq!(hit.text, expected.text);
            assert_eq!(hit.attributes, expected.attributes);
        }
    };
    let check_pages = |reads: &[RecordedRead], hits: &[ScoredDoc]| {
        let wanted: HashSet<_> = hits.iter().map(|hit| row(hit) / KCOL_BLOCK_SIZE).collect();
        for (index, page) in pages.iter().enumerate() {
            // Count actual bytes, including coalesced ranges and any duplicate downloads.
            let received: u64 = reads
                .iter()
                .filter(|r| r.path == seg2_key.as_ref())
                .map(|r| range_overlap(&r.range, &page.range))
                .sum();
            let expected = if wanted.contains(&index) {
                page.range.end - page.range.start
            } else {
                0
            };
            assert_eq!(received, expected, "unexpected bytes for text page {index}");
        }
    };

    // Open a completely fresh Cold reader for `ns_v2` (empty cache dir!).
    let cold_cache_v2 = tempdir().unwrap();
    let mut cold_cfg_v2 = cfg_v2.clone();
    cold_cfg_v2.cache.dir = cold_cache_v2.path().to_path_buf();
    let cold_v2 = KallimaEngine::open_with(
        cold_cfg_v2,
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    // 1. Cold single-term BM25 query on `ns_v2`: must download `< 5%` of `ft.idx`!
    store.clear_reads();
    let q_rare = QueryRequest {
        text: Some("zephyrkallima".into()),
        top_k: 10,
        consistency: ConsistencyLevel::Strong,
        ..QueryRequest::default()
    };
    let r_v1_rare = eng_v1.query("ns_v1", q_rare.clone()).await.unwrap();
    store.clear_reads();
    let r_v2_rare = cold_v2.query("ns_v2", q_rare.clone()).await.unwrap();

    let reads_cold = store.snapshot_reads();
    check_pages(&reads_cold, &r_v2_rare.results);
    check_content(&r_v2_rare.results);
    let ft_bytes_downloaded: u64 = reads_cold
        .iter()
        .filter(|r| r.path == seg2_key.as_ref())
        .map(|r| range_overlap(&r.range, &ft_byte_range))
        .sum();
    let seg2_cache_dir = cold_cache_v2
        .path()
        .join("ns")
        .join("ns_v2")
        .join(format!("seg_{}", seg2.seg_id));
    let hot_len = std::fs::metadata(seg2_cache_dir.join(FT_HOTCACHE_FILE))
        .map(|m| m.len())
        .unwrap_or(0);
    let ratio = ft_bytes_downloaded as f64 / ft_entry.raw_len as f64;
    eprintln!(
        "[slice19-hotcache] ft.idx={} bytes, hotcache={} bytes, cold_bm25_downloaded={} bytes ({:.2}%)",
        ft_entry.raw_len,
        hot_len,
        ft_bytes_downloaded,
        ratio * 100.0
    );
    assert!(
        ratio < 0.05,
        "expected < 5% of ft.idx downloaded on cold BM25, got {:.2}% ({} / {} bytes)",
        ratio * 100.0,
        ft_bytes_downloaded,
        ft_entry.raw_len
    );

    // Local cache must contain `ft_hotcache.bin` and `ft_blocks/`, NOT full `ft.idx`!
    assert!(seg2_cache_dir.join(FT_HOTCACHE_FILE).exists());
    assert!(seg2_cache_dir.join(FT_BLOCKS_CACHE_DIR).exists());
    assert!(!seg2_cache_dir.join(FT_ARTIFACT_FILE).exists());
    assert!(seg2_cache_dir.join("docs.kcol.meta").is_file());
    assert!(!seg2_cache_dir.join(DOCS_KCOL_FILE).exists());
    let docs_blocks = seg2_cache_dir.join("docs_blocks");
    assert_eq!(fs::read_dir(&docs_blocks).unwrap().count(), 3);

    // The first query creates lazy blocks after hydration. The metrics must reflect
    // them immediately, without a vector query, a rescan, or a restart.
    let file_bytes = |path: &std::path::Path| -> u64 {
        fs::read_dir(path)
            .unwrap()
            .map(|entry| entry.unwrap().metadata().unwrap())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .sum()
    };
    let base = file_bytes(&seg2_cache_dir);
    let block_bytes = file_bytes(&seg2_cache_dir.join(FT_BLOCKS_CACHE_DIR));
    let text_bytes = file_bytes(&docs_blocks);
    assert!(block_bytes > 0);
    assert!(text_bytes > 0);
    assert_eq!(
        cold_v2.metrics().cache.disk_cache_bytes,
        base + block_bytes + text_bytes
    );

    // A fresh miss may hydrate metadata only. Three matches with top_k=1 must
    // then read just the winner's page, even if more candidates were scored.
    {
        let dir = tempdir().unwrap();
        let mut cfg = cfg_v2.clone();
        cfg.cache.dir = dir.path().to_owned();
        let open = || {
            KallimaEngine::open_with(
                cfg.clone(),
                default_registry(),
                clock.clone(),
                storage.clone(),
            )
            .unwrap()
        };
        let probe = open();
        let mut query = q_rare.clone();
        query.text = Some("absentkallimaterm".into());
        store.clear_reads();
        let miss = probe.query("ns_v2", query).await.unwrap();
        assert!(miss.results.is_empty());
        check_pages(&store.snapshot_reads(), &[]);
        let mut one = q_rare.clone();
        one.top_k = 1;
        store.clear_reads();
        let first = probe.query("ns_v2", one.clone()).await.unwrap();
        assert_eq!(first.results.len(), 1);
        assert_eq!(first.results[0].id, r_v2_rare.results[0].id);
        check_pages(&store.snapshot_reads(), &first.results);
        check_content(&first.results);
        drop(probe);

        let reopened = open();
        store.clear_reads();
        let warm = reopened.query("ns_v2", one.clone()).await.unwrap();
        assert_eq!(warm.results.len(), 1);
        assert_eq!(warm.results[0].id, first.results[0].id);
        check_content(&warm.results);
        assert!(!store
            .snapshot_reads()
            .iter()
            .any(|r| r.path == seg2_key.as_ref()));

        // An interrupted eviction can remove the footer or leave a damaged local
        // block. Reopen, recover the index and fetch only the lost winner page.
        drop(reopened);
        let local = dir
            .path()
            .join("ns/ns_v2")
            .join(format!("seg_{}", seg2.seg_id));
        let page = row(&first.results[0]) / KCOL_BLOCK_SIZE;
        let block = local.join("docs_blocks").join(format!("p_{page:08}.bin"));
        let saved = fs::read(&block).unwrap();
        fs::write(&block, b"truncated").unwrap();
        fs::remove_file(local.join(KSEG_V2_FOOTER_CACHE_FILE)).unwrap();
        let reopened = open();
        store.clear_reads();
        let recovered = reopened.query("ns_v2", one).await.unwrap();
        assert_eq!(recovered.results.len(), 1);
        assert_eq!(recovered.results[0].id, first.results[0].id);
        check_content(&recovered.results);
        check_pages(&store.snapshot_reads(), &recovered.results);
        assert_eq!(fs::read(&block).unwrap(), saved);

        // Point reads retain the partial cache. The short last page is
        // fetched exactly once, even for duplicate IDs with a miss between.
        store.clear_reads();
        let full = local.join(DOCS_KCOL_FILE);
        assert!(!full.exists());
        let last = make_doc(n_docs - 1);
        let docs = reopened
            .get(
                "ns_v2",
                &[last.id.clone(), "absent".into(), last.id.clone()],
                false,
                ConsistencyLevel::Strong,
            )
            .await
            .unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0], docs[1]);
        assert_eq!(docs[0].id, last.id);
        assert_eq!(docs[0].text, last.text);
        assert_eq!(docs[0].attributes, last.attributes);
        assert!(!full.exists());
        for (index, page) in pages.iter().enumerate() {
            let received: u64 = store
                .snapshot_reads()
                .iter()
                .filter(|r| r.path == seg2_key.as_ref())
                .map(|r| range_overlap(&r.range, &page.range))
                .sum();
            let wanted =
                index == pages.len() - 1 && index != row(&first.results[0]) / KCOL_BLOCK_SIZE;
            assert_eq!(
                received,
                if wanted {
                    page.range.end - page.range.start
                } else {
                    0
                }
            );
        }
        // Bulk users may still explicitly upgrade the lazy reader.
        reopened
            .count("ns_v2", None, ConsistencyLevel::Strong)
            .await
            .unwrap();
        assert_eq!(fs::metadata(full).unwrap().len(), docs_entry.raw_len);
    }

    // Give a separate cold reader room for metadata only. Bypass every lazy
    // block immediately while still returning all matching document IDs.
    {
        let tight_dir = tempdir().unwrap();
        let mut cfg = cfg_v2.clone();
        cfg.cache.dir = tight_dir.path().to_owned();
        cfg.cache.max_disk_bytes = base;
        cfg.runtime.block_cache_bytes = 0;
        let tight =
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone())
                .unwrap();
        let hits = tight.query("ns_v2", q_rare.clone()).await.unwrap();
        check_content(&hits.results);
        assert_eq!(
            hits.results.iter().map(|h| &h.id).collect::<Vec<_>>(),
            r_v2_rare.results.iter().map(|h| &h.id).collect::<Vec<_>>()
        );
        let stats = tight.metrics().cache;
        assert!(stats.disk_rejections > 0);
        assert_eq!(stats.disk_reserved_bytes, 0);
        assert!(stats.disk_peak_bytes <= base);
        assert_eq!(stats.disk_cache_bytes, base);
        let dir = tight_dir
            .path()
            .join("ns/ns_v2")
            .join(format!("seg_{}", seg2.seg_id));
        assert!(dir.join(FT_HOTCACHE_FILE).exists());
        // Pre-admission may skip creation of the block directories entirely.
        for path in [dir.join(FT_BLOCKS_CACHE_DIR), dir.join("docs_blocks")] {
            if path.try_exists().unwrap() {
                assert_eq!(fs::read_dir(path).unwrap().count(), 0);
            }
        }
    }

    // Exact score & ranking parity between `tantivy-split-v2` (lazy) and `tantivy-split-v1` (mmap)!
    assert_eq!(r_v1_rare.results.len(), 3);
    assert_eq!(r_v2_rare.results.len(), r_v1_rare.results.len());
    for (a, b) in r_v1_rare.results.iter().zip(r_v2_rare.results.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.text, b.text);
        assert_eq!(a.attributes, b.attributes);
        assert!(
            (a.score - b.score).abs() < 1e-6,
            "BM25 score mismatch for {}: v1={} vs v2={}",
            a.id,
            a.score,
            b.score
        );
    }

    // 2. Second identical query hits `Hotcache` + `SegmentedBlockCache` -> 0 remote segment Range GETs!
    store.clear_reads();
    let r_v2_hot = cold_v2.query("ns_v2", q_rare.clone()).await.unwrap();
    assert_eq!(r_v2_hot.results.len(), 3);
    check_content(&r_v2_hot.results);
    let seg_reads_second: usize = store
        .snapshot_reads()
        .iter()
        .filter(|r| r.path == seg2_key.as_ref())
        .count();
    assert_eq!(
        seg_reads_second, 0,
        "expected 0 segment Range GETs on cached repeat BM25 query"
    );

    // 3. Bit-exact parity across Phrase, Prefix, Fuzzy, Bilingual ZH, field_boosts, and Filter!
    let mut boosts = BTreeMap::new();
    boosts.insert("title".into(), 3.0f32);
    boosts.insert("text".into(), 1.0f32);
    let parity_queries = vec![
        // Chinese bilingual bigram
        QueryRequest {
            text: Some("枯叶蝶热缓存".into()),
            top_k: 5,
            ..QueryRequest::default()
        },
        // Phrase query
        QueryRequest {
            text: Some("zephyrkallima quantum ledger".into()),
            top_k: 5,
            fulltext_options: FullTextOptions {
                mode: TextMatchMode::Phrase { slop: 0 },
                ..FullTextOptions::default()
            },
            ..QueryRequest::default()
        },
        // Prefix query
        QueryRequest {
            text: Some("zephyrkall".into()),
            top_k: 10,
            fulltext_options: FullTextOptions {
                mode: TextMatchMode::Prefix,
                ..FullTextOptions::default()
            },
            ..QueryRequest::default()
        },
        // Fuzzy query (matches `zephyrkallima` AND `zephyrkallimz`)
        QueryRequest {
            text: Some("zephyrkallima".into()),
            top_k: 10,
            fulltext_options: FullTextOptions {
                mode: TextMatchMode::Fuzzy { distance: 1 },
                ..FullTextOptions::default()
            },
            ..QueryRequest::default()
        },
        // Field boosts + Filter
        QueryRequest {
            text: Some("architectural guide".into()),
            top_k: 5,
            filter: Some(Filter::Eq {
                field: "bucket".into(),
                value: AttrValue::I64(2),
            }),
            fulltext_options: FullTextOptions {
                field_boosts: boosts,
                ..FullTextOptions::default()
            },
            ..QueryRequest::default()
        },
    ];
    for q in parity_queries {
        let rv1 = eng_v1.query("ns_v1", q.clone()).await.unwrap();
        let rv2 = cold_v2.query("ns_v2", q).await.unwrap();
        assert!(!rv1.results.is_empty());
        assert_eq!(rv1.results.len(), rv2.results.len());
        for (a, b) in rv1.results.iter().zip(rv2.results.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.text, b.text);
            assert_eq!(a.attributes, b.attributes);
            assert!((a.score - b.score).abs() < 1e-5);
        }
    }

    // 4. Advance deterministic ManualClock past TTL of `doc_03141` -> must be excluded on both!
    clock.advance_ms(200_000);
    let rv1_ttl = eng_v1.query("ns_v1", q_rare.clone()).await.unwrap();
    let rv2_ttl = cold_v2.query("ns_v2", q_rare.clone()).await.unwrap();
    assert_eq!(rv1_ttl.results.len(), 2);
    assert_eq!(rv2_ttl.results.len(), 2);
    assert!(rv2_ttl.results.iter().all(|d| d.id != "doc_03141"));

    // Reproduce an interrupted cold hydration with metadata but no footer.
    // Full prewarming must merge into the incomplete directory.
    fs::remove_file(seg2_cache_dir.join(KSEG_V2_FOOTER_CACHE_FILE)).unwrap();
    cold_v2
        .warm_namespace("ns_v2", WarmMode::Full)
        .await
        .unwrap();
    assert!(seg2_cache_dir.join(FT_ARTIFACT_FILE).exists());
    assert!(seg2_cache_dir.join(DOCS_KCOL_FILE).is_file());
    let rv2_full = cold_v2.query("ns_v2", q_rare).await.unwrap();
    assert_eq!(rv2_full.results.len(), 2);
    check_content(&rv2_full.results);
}

/// Pillar 2: 2-Level Hierarchical `KRBQ v2` + Multi-Thread Pass 2 byte-exact parity +
/// `< 512 KiB` L1 cold header + L1/L2 Bloom pruning + LazyRabitqHandle Range recall >= 0.95.
#[tokio::test]
async fn test_krbq_v2_hierarchical_mt_pass2_byte_identical_and_cold_range_recall() {
    let dir = tempdir().unwrap();
    let n = 2_400usize;
    let dim = 64usize;
    let num_clusters = 24usize;
    let centers: Vec<Vec<f32>> = (0..num_clusters)
        .map(|c| make_unit_vec(1000 + c * 37, dim))
        .collect();

    let mut records = Vec::with_capacity(n);
    let mut docs = Vec::with_capacity(n);
    for i in 0..n {
        let cluster = i % num_clusters;
        let vec = make_clustered_unit_vec(50_000 + i, &centers[cluster], 0.12);
        let mut attrs = BTreeMap::new();
        // Put cluster 0 exclusively in `tenant_tag = "vip"` so L1 & L2 Bloom filters prune cleanly!
        let tag = if cluster == 0 { "vip" } else { "std" };
        attrs.insert("tier".into(), AttrValue::String(tag.into()));
        attrs.insert("cluster".into(), AttrValue::I64(cluster as i64));
        records.push(VectorRecord {
            doc_id: format!("v_{i:05}"),
            vector: vec.clone(),
        });
        docs.push(Document {
            id: format!("v_{i:05}"),
            text: None,
            vector: Some(vec),
            attributes: attrs,
            created_at_ms: 1_700_000_000_000 + (cluster as i64) * 1000,
            updated_at_ms: 1_700_000_000_000,
            ..Document::default()
        });
    }

    let backend = IvfRabitqVectorBackend::new_4bit().with_hierarchical_threshold(400);
    let idx_t1 = dir.path().join("krbq_v2_t1.idx");
    let idx_t4 = dir.path().join("krbq_v2_t4.idx");
    let stream_factory = || -> kallima_core::Result<Box<dyn Iterator<Item = kallima_core::Result<VectorRecord>> + '_>> {
        Ok(Box::new(records.iter().cloned().map(Ok)))
    };
    let summary_fn = |slot: usize| -> VectorFilterSummaryRecord {
        let d = &docs[slot];
        let tier = if slot.is_multiple_of(num_clusters) {
            "s:vip"
        } else {
            "s:std"
        };
        VectorFilterSummaryRecord {
            created_at_ms: d.created_at_ms,
            tokens: vec![("tier".into(), tier.into())],
        }
    };

    let budget_1 = BuildBudget {
        writer_memory_bytes: 2 * 1024 * 1024,
        num_threads: 1,
    };
    let budget_4 = BuildBudget {
        writer_memory_bytes: 2 * 1024 * 1024,
        num_threads: 4,
    };
    backend
        .build_streaming_with_summaries(
            n,
            dim,
            DistanceMetric::Cosine,
            &idx_t1,
            &budget_1,
            &stream_factory,
            Some(&summary_fn),
        )
        .unwrap();
    backend
        .build_streaming_with_summaries(
            n,
            dim,
            DistanceMetric::Cosine,
            &idx_t4,
            &budget_4,
            &stream_factory,
            Some(&summary_fn),
        )
        .unwrap();

    // 1. Multi-thread Pass 2 (`num_threads = 4`) MUST produce 100% byte-identical `.idx` vs `num_threads = 1`!
    let bytes_t1 = fs::read(&idx_t1).unwrap();
    let bytes_t4 = fs::read(&idx_t4).unwrap();
    assert_eq!(
        bytes_t1, bytes_t4,
        "KRBQ v2 multi-thread Pass 2 must be 100% byte-identical to single-thread Pass 2"
    );

    let hdr = KrbqHeader::parse(&bytes_t1).unwrap();
    assert_eq!(hdr.version, KRBQ_VERSION_2);
    assert!(hdr.is_hierarchical());
    assert!(hdr.nlist >= 16);
    assert!(
        hdr.coarse_prefix_bytes() < 512 * 1024,
        "KRBQ v2 L1 prefix must be < 512 KiB, got {} bytes",
        hdr.coarse_prefix_bytes()
    );

    // 2. Verify local mmap `IvfRabitqVectorReader::open` transparently opens & searches `KRBQ v2`!
    let local_reader = IvfRabitqVectorReader::open(&idx_t1, 0.16).unwrap();
    assert!(local_reader.coarse().is_hierarchical());
    assert!(local_reader.coarse().l1_groups.len() <= MAX_L1_SUPER_CENTROIDS);
    let q0 = make_clustered_unit_vec(999_001, &centers[3], 0.08);
    let local_hits = local_reader.search(&q0, 10, None).unwrap();
    assert_eq!(local_hits.len(), 10);

    // 3. Pack `.kseg v2` with `KRBQ v2` `vec.idx` + `docs_vec.bin` onto `RecordingObjectStore`
    //    and exercise full 2-level cold Range search via `LazyRabitqHandle`!
    let kcol_path = dir.path().join("docs.kcol");
    let docs_vec_path = dir.path().join("docs_vec.bin");
    let kseg_path = dir.path().join("seg_v2.kseg");
    write_kcol_with_catalog(&docs, &kcol_path, None).unwrap();
    let vec_slots: Vec<i32> = (0..n as i32).collect();
    let vec_stream = records.iter().map(|r| {
        let mut bytes = Vec::with_capacity(dim * 4);
        for &f in &r.vector {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        Ok(std::borrow::Cow::Owned(bytes))
    });
    write_docs_vec_bin_streaming(n, dim, &vec_slots, vec_stream, &docs_vec_path).unwrap();
    let meta = SegmentMeta {
        schema_version: 2,
        seg_id: "seg_krbq_v2".into(),
        wal_seq: 1,
        built_at_ms: 1_700_000_000_000,
        doc_count: n,
        vector_count: n,
        vector_dim: Some(dim),
        distance_metric: DistanceMetric::Cosine,
        fulltext_engine: "none".into(),
        vector_engine: "ivf-rabitq-v1".into(),
        tokenizer_id: "bilingual-bigram-v1".into(),
        named_vector_spaces: BTreeMap::new(),
        edge_count: 0,
    };
    pack_kseg_from_staged_files(
        &meta,
        &kcol_path,
        None,
        Some(&idx_t1),
        Some(&docs_vec_path),
        &kseg_path,
    )
    .unwrap();

    let kseg_bytes = fs::read(&kseg_path).unwrap();
    let (foff, flen, fcrc) = parse_kseg_v2_trailer(&kseg_bytes).unwrap();
    let footer = parse_kseg_v2_footer(
        &kseg_bytes[foff as usize..(foff as usize + flen as usize)],
        fcrc,
    )
    .unwrap();
    let vec_entry = footer.entry(VEC_ARTIFACT_FILE).unwrap().clone();
    let dv_entry = footer.entry(DOCS_VEC_FILE).unwrap().clone();

    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let seg_key = ObjPath::from("ns/hier/segments/seg_krbq_v2.kseg");
    store.raw_put_overwrite(&seg_key, kseg_bytes).await;

    let seg_cache_dir = dir.path().join("lazy_cache");
    let (coarse_hdr, was_warm) =
        ensure_krbq_coarse_header(&storage, &seg_key, &vec_entry, &seg_cache_dir)
            .await
            .unwrap();
    assert!(!was_warm);
    assert!(coarse_hdr.is_hierarchical());
    assert!(
        coarse_hdr.directory.is_empty(),
        "lazy KRBQ v2 header must cache ONLY L1 prefix, not all L2 blocks"
    );
    assert_eq!(
        fs::metadata(seg_cache_dir.join("vec_header.bin"))
            .unwrap()
            .len() as usize,
        hdr.coarse_prefix_bytes()
    );

    let mem = MemoryManager::new(64 * 1024 * 1024);
    let block_cache = SegmentedBlockCache::new(16 * 1024 * 1024, mem);
    let lazy = LazyRabitqHandle::open_from_cached_header_with_cache(
        seg_cache_dir.clone(),
        seg_key.clone(),
        storage.clone(),
        Some(block_cache),
        vec_entry,
        Some(dv_entry),
        n,
        n,
        dim,
    )
    .unwrap();

    // Measure Recall@10 across 12 queries vs exact f32 brute-force Oracle!
    let mut total_recall = 0.0f64;
    let n_queries = 12usize;
    for qi in 0..n_queries {
        let q = make_clustered_unit_vec(88_000 + qi, &centers[qi % num_clusters], 0.10);
        // Exact Oracle
        let mut oracle: Vec<(u32, f32)> = records
            .iter()
            .enumerate()
            .map(|(i, r)| (i as u32, dot_f32(&q, &r.vector)))
            .collect();
        oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let truth: HashSet<u32> = oracle.iter().take(10).map(|x| x.0).collect();

        let (hits, _stats) = lazy
            .search_dense_slots_async(&q, &q, DistanceMetric::Cosine, 10, true, false, |_| true)
            .await
            .unwrap();
        let got: HashSet<u32> = hits.iter().map(|x| x.0).collect();
        let matched = truth.intersection(&got).count();
        total_recall += matched as f64 / 10.0;
    }
    let avg_recall = total_recall / n_queries as f64;
    assert!(
        avg_recall >= 0.95,
        "KRBQ v2 2-level lazy Range Recall@10 must be >= 0.95, got {:.3}",
        avg_recall
    );

    // Repeat query 0: L2 blocks & leaf partitions must hit `SegmentedBlockCache`!
    let q_rep = make_clustered_unit_vec(88_000, &centers[0], 0.10);
    store.clear_reads();
    let (hits_rep, _) = lazy
        .search_dense_slots_async(
            &q_rep,
            &q_rep,
            DistanceMetric::Cosine,
            10,
            false,
            false,
            |_| true,
        )
        .await
        .unwrap();
    assert_eq!(hits_rep.len(), 10);
    assert_eq!(
        store.snapshot_reads().len(),
        0,
        "cached L2 + leaf blocks should require 0 remote Range GETs on repeat query"
    );

    // Filtered query with L1 + L2 Bloom summary pruning (`tier == "vip"`, only 1/24 of docs):
    let vip_pred = |sum: &KrbqPartitionSummary| sum.may_contain_token("tier", "s:vip");
    let (vip_hits, vip_stats) = lazy
        .search_dense_slots_with_summary_async(
            &q_rep,
            &q_rep,
            DistanceMetric::Cosine,
            10,
            true,
            true,
            Some(&vip_pred),
            |slot| (slot as usize).is_multiple_of(num_clusters),
        )
        .await
        .unwrap();
    assert_eq!(vip_hits.len(), 10);
    assert!(vip_hits
        .iter()
        .all(|(s, _)| (*s as usize).is_multiple_of(num_clusters)));
    assert!(
        vip_stats.partitions_pruned_bloom > 0,
        "KRBQ v2 L1/L2 Bloom summaries must prune non-matching partitions"
    );
}

/// Pillar 2b: Deterministic local IVF partition split/merge rebalancing helper.
#[test]
fn test_krbq_local_partition_split_and_merge_rebalance() {
    let dim = 16usize;
    let c0 = make_unit_vec(1, dim);
    let c1 = make_unit_vec(2, dim);
    let c2 = make_unit_vec(3, dim);
    let c3 = make_unit_vec(4, dim);
    let c4 = make_unit_vec(5, dim);

    let mut vectors = Vec::new();
    let mut assignments = Vec::new();
    // Partition 0: oversized (72 vectors across two distinct sub-clusters)
    for i in 0..36 {
        vectors.extend_from_slice(&make_clustered_unit_vec(100 + i, &c0, 0.08));
        assignments.push(0);
    }
    for i in 0..36 {
        vectors.extend_from_slice(&make_clustered_unit_vec(200 + i, &c1, 0.08));
        assignments.push(0);
    }
    // Partition 1 & 2: normal (14 vectors each)
    for i in 0..14 {
        vectors.extend_from_slice(&make_clustered_unit_vec(300 + i, &c2, 0.08));
        assignments.push(1);
    }
    for i in 0..14 {
        vectors.extend_from_slice(&make_clustered_unit_vec(400 + i, &c3, 0.08));
        assignments.push(2);
    }
    // Partition 3 & 4: tiny underfilled (2 vectors each)
    for i in 0..2 {
        vectors.extend_from_slice(&make_clustered_unit_vec(500 + i, &c4, 0.05));
        assignments.push(3);
    }
    for i in 0..2 {
        vectors.extend_from_slice(&make_clustered_unit_vec(600 + i, &c2, 0.05));
        assignments.push(4);
    }

    let mut centroids = Vec::new();
    for c in [&c0, &c2, &c3, &c4, &c1] {
        centroids.extend_from_slice(c);
    }

    let (new_centroids, new_assign, stats) = rebalance_krbq_partitions(
        &vectors,
        dim,
        DistanceMetric::Cosine,
        &centroids,
        &assignments,
        5,
        24,
    )
    .unwrap();

    assert_eq!(stats.initial_partitions, 5);
    assert!(
        stats.splits_performed >= 2,
        "oversized partition must split"
    );
    assert!(stats.merges_performed >= 2, "tiny partitions must merge");
    assert_eq!(new_centroids.len(), stats.final_partitions * dim);
    assert_eq!(new_assign.len(), assignments.len());

    let mut counts = vec![0usize; stats.final_partitions];
    for &a in &new_assign {
        assert!(a < stats.final_partitions);
        counts[a] += 1;
    }
    for (pid, &cnt) in counts.iter().enumerate() {
        assert!(
            (5..=24).contains(&cnt),
            "rebalanced partition {pid} has count {cnt}, expected 5..=24"
        );
        let norm = norm_sq_f32(&new_centroids[pid * dim..(pid + 1) * dim]).sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "Cosine centroid must stay unit-normalized"
        );
    }
}

/// Pillar 3: End-to-end `KENC v1` chunked AES-256-GCM BYOK encryption inside `KallimaEngine`:
/// - All objects on ObjectStore are `KENC v1` ciphertext (0 plaintext leaks!)
/// - Preserves `.kseg v2` HTTP `Range` cold search on BOTH `tantivy-split-v2` and `ivf-rabitq-v1`
/// - Supports `branch_namespace` across tenant keys, `set_tenant_key` rotation, and instant
///   `revoke_tenant_key` crypto-shredding without affecting sibling tenants!
#[tokio::test]
async fn test_kenc_v1_end_to_end_encrypted_range_cold_search_and_byok_shredding() {
    let store = Arc::new(RecordingObjectStore::new());
    let kp = Arc::new(InMemoryKeyProvider::from_master_key(
        "master-v1",
        [0x11u8; 32],
    ));
    kp.rotate_tenant_key("tenant_a", "kek-a-v1", [0xAAu8; 32]);
    kp.rotate_tenant_key("tenant_b", "kek-b-v1", [0xBBu8; 32]);
    let storage = Arc::new(StorageClient::new(store.clone(), None).with_key_provider(kp.clone()));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let write_cache = tempdir().unwrap();
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        default_fulltext_engine: "tantivy-split-v2".into(),
        default_vector_engine: "ivf-rabitq-v1".into(),
        ..EngineConfig::default()
    };
    cfg.cache.dir = write_cache.path().to_path_buf();
    cfg.cache.idle_unload_secs = 0;
    cfg.compaction.wal_count_threshold = 0;

    let engine = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    let dim = 384usize;
    let secret_a = "TOP_SECRET_ALPHA_PROJECT_OMEGA_991";
    let secret_b = "TOP_SECRET_BETA_VAULT_KEY_774";

    let mut docs_a = Vec::with_capacity(1_200);
    for i in 0..1_200 {
        let mut text = format!(
            "encrypted tenant alpha record_{i:04} filler_{} chunk_{} payload_{} block_{}",
            i % 97,
            i % 53,
            i % 41,
            i % 29
        );
        if i == 77 {
            text.push(' ');
            text.push_str(secret_a);
        }
        docs_a.push(UpsertDoc {
            id: format!("a_{i:04}"),
            text: Some(text),
            vector: Some(make_unit_vec(10_000 + i, dim)),
            named_vectors: BTreeMap::new(),
            attributes: BTreeMap::new(),
            ttl_secs: None,
            created_at_ms: Some(1_700_000_000_000 + i as i64),
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        });
    }
    engine.upsert("tenant_a", docs_a).await.unwrap();
    engine.compact_full("tenant_a").await.unwrap();

    engine
        .upsert(
            "tenant_b",
            vec![UpsertDoc {
                id: "b_0001".into(),
                text: Some(format!("tenant beta confidential {secret_b}")),
                vector: Some(make_unit_vec(99, dim)),
                named_vectors: BTreeMap::new(),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: Some(1_700_000_000_000),
                valid_from_ms: None,
                valid_until_ms: None,
                importance: None,
            }],
        )
        .await
        .unwrap();
    engine.compact_full("tenant_b").await.unwrap();

    // 1. Inspect raw ObjectStore bytes: every object MUST start with `KENC` and leak 0 plaintext!
    let keys_a = storage
        .list_prefix(&ObjPath::from("ns/tenant_a/"))
        .await
        .unwrap();
    assert!(!keys_a.is_empty());
    let mut kseg_a_key = None;
    let mut kseg_a_cipher_len = 0u64;
    for key in &keys_a {
        let raw = store.raw_get(key).await;
        assert!(
            raw.starts_with(KENC_MAGIC),
            "object {key} must be KENC v1 encrypted!"
        );
        assert!(
            !raw.windows(secret_a.len())
                .any(|w| w == secret_a.as_bytes()),
            "plaintext secret leaked inside encrypted object {key}!"
        );
        if key.as_ref().ends_with(".kseg") {
            kseg_a_key = Some(key.clone());
            kseg_a_cipher_len = raw.len() as u64;
        }
    }
    let kseg_a_key = kseg_a_key.unwrap();

    // 2. Cold encrypted `.kseg v2` Range query on fresh cache dir: preserves Range egress savings!
    let cold_cache = tempdir().unwrap();
    let mut cold_cfg = cfg.clone();
    cold_cfg.cache.dir = cold_cache.path().to_path_buf();
    let cold_engine =
        KallimaEngine::open_with(cold_cfg, default_registry(), clock.clone(), storage.clone())
            .unwrap();

    store.clear_reads();
    let q_bm25 = QueryRequest {
        text: Some(secret_a.into()),
        top_k: 5,
        ..QueryRequest::default()
    };
    let r_a = cold_engine.query("tenant_a", q_bm25.clone()).await.unwrap();
    assert_eq!(r_a.results.len(), 1);
    assert_eq!(r_a.results[0].id, "a_0077");

    let kseg_bytes_read: u64 = store
        .snapshot_reads()
        .iter()
        .filter(|r| r.path == kseg_a_key.as_ref())
        .map(|r| r.range.end.saturating_sub(r.range.start))
        .sum();
    eprintln!(
        "[slice19-kenc] encrypted kseg={} bytes, cold_bm25_downloaded={} bytes ({:.2}%)",
        kseg_a_cipher_len,
        kseg_bytes_read,
        (kseg_bytes_read as f64 / kseg_a_cipher_len as f64) * 100.0
    );
    assert!(
        kseg_bytes_read * 3 < kseg_a_cipher_len,
        "encrypted cold BM25 should use HTTP Range and download < 33% of encrypted kseg ({kseg_bytes_read} vs {kseg_a_cipher_len})"
    );

    // Cold encrypted vector query on `tenant_a`:
    let r_vec = cold_engine
        .query(
            "tenant_a",
            QueryRequest {
                vector: Some(make_unit_vec(10_077, dim)),
                top_k: 5,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_vec.results[0].id, "a_0077");

    // 3. `branch_namespace` cleanly decrypts under `tenant_a` and re-encrypts under `tenant_clone`!
    cold_engine
        .set_tenant_key("tenant_clone", "kek-clone-v1", [0xCCu8; 32])
        .unwrap();
    cold_engine
        .branch_namespace("tenant_a", "tenant_clone")
        .await
        .unwrap();
    let r_clone = cold_engine
        .query("tenant_clone", q_bm25.clone())
        .await
        .unwrap();
    assert_eq!(r_clone.results.len(), 1);
    assert_eq!(r_clone.results[0].id, "a_0077");

    // 4. Key rotation on `tenant_a`: old segments + new WAL writes both remain readable!
    let new_ver = cold_engine
        .set_tenant_key("tenant_a", "kek-a-v2", [0x22u8; 32])
        .unwrap();
    assert_eq!(new_ver, 2);
    cold_engine
        .upsert(
            "tenant_a",
            vec![UpsertDoc {
                id: "a_rotated".into(),
                text: Some("post rotation secret entry".into()),
                vector: Some(make_unit_vec(777, dim)),
                named_vectors: BTreeMap::new(),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: Some(1_700_000_001_000),
                valid_from_ms: None,
                valid_until_ms: None,
                importance: None,
            }],
        )
        .await
        .unwrap();
    let got_both = cold_engine
        .get(
            "tenant_a",
            &["a_0077".into(), "a_rotated".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got_both.len(), 2);

    // 5. Instant per-tenant crypto-shredding: `revoke_tenant_key("tenant_a")` immediately blocks
    //    `tenant_a` (purging Hot/Warm/BlockCache), while `tenant_b` & `tenant_clone` stay 100% healthy!
    assert!(cold_engine.revoke_tenant_key("tenant_a").unwrap());
    let err_shred = cold_engine.query("tenant_a", q_bm25.clone()).await;
    assert!(
        err_shred.is_err(),
        "crypto-shredded tenant_a must immediately fail reads"
    );

    let r_b = cold_engine
        .query(
            "tenant_b",
            QueryRequest {
                text: Some(secret_b.into()),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_b.results.len(), 1);
    assert_eq!(r_b.results[0].id, "b_0001");

    let r_clone_after = cold_engine.query("tenant_clone", q_bm25).await.unwrap();
    assert_eq!(r_clone_after.results.len(), 1);
    assert_eq!(r_clone_after.results[0].id, "a_0077");
}

/// Pillar 3b: `KENC v1` streaming multipart upload + arbitrary cross-block Range reads +
/// 1-bit ciphertext tamper rejection + cross-tenant AAD attack rejection.
#[tokio::test]
async fn test_kenc_v1_streaming_multipart_and_tamper_rejection() {
    let dir = tempdir().unwrap();
    let store = Arc::new(RecordingObjectStore::new());
    let kp = Arc::new(InMemoryKeyProvider::from_master_key("m1", [0x55u8; 32]));
    let storage =
        StorageClient::new_with_io(store.clone(), None, IoConfig::default()).with_key_provider(kp);

    // Build a 300 KiB deterministic payload spanning 5 KENC blocks (4 * 64 KiB + 44 KiB).
    let plain: Vec<u8> = (0..300 * 1024usize)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8)
        .collect();
    let local_file = dir.path().join("payload.bin");
    fs::write(&local_file, &plain).unwrap();

    let key = ObjPath::from("ns/tenant_mp/segments/seg_mp.kseg");
    storage
        .put_create_file_with_threshold(&key, &local_file, 128 * 1024, 64 * 1024)
        .await
        .unwrap();

    // Head size reports exact plaintext length!
    assert_eq!(
        storage.head_size(&key).await.unwrap(),
        Some(plain.len() as u64)
    );

    // Full decrypt matches plaintext byte-for-byte.
    let full = storage.get_bytes(&key).await.unwrap().unwrap();
    assert_eq!(full.as_ref(), plain.as_slice());

    // Arbitrary cross-block Range read (spans blocks 1, 2, 3) matches plaintext byte-for-byte!
    let slice_range = 70_000u64..210_000u64;
    let ranged = storage
        .get_range(&key, slice_range.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ranged.as_ref(),
        &plain[slice_range.start as usize..slice_range.end as usize]
    );

    // Cross-tenant AAD attack: copying raw ciphertext bytes to another namespace key MUST fail!
    let raw_cipher = store.raw_get(&key).await;
    assert!(raw_cipher.starts_with(KENC_MAGIC));
    let forged_key = ObjPath::from("ns/tenant_evil/segments/seg_mp.kseg");
    store
        .raw_put_overwrite(&forged_key, raw_cipher.clone())
        .await;
    assert!(
        storage.get_bytes(&forged_key).await.is_err(),
        "copying KENC v1 ciphertext to a different namespace/path must fail AAD verification"
    );

    // 1-bit tamper in block 2 ciphertext -> full GET and Range hitting block 2 MUST fail,
    // while Range strictly inside untouched block 0 still authenticates cleanly!
    let mut tampered = raw_cipher;
    let tamper_pos = tampered.len() / 2;
    tampered[tamper_pos] ^= 0x01;
    store.raw_put_overwrite(&key, tampered).await;
    storage.invalidate_kenc_cache_for_ns("tenant_mp");

    assert!(storage.get_bytes(&key).await.is_err());
    assert!(storage.get_range(&key, 130_000..160_000).await.is_err());
    let untouched_b0 = storage.get_range(&key, 100..4096).await.unwrap().unwrap();
    assert_eq!(untouched_b0.as_ref(), &plain[100..4096]);
}

#[tokio::test]
async fn point_batches_resolve_visibility_before_reading_payloads() {
    let RankedTiers {
        dir,
        store,
        clock,
        mut cfg,
        pages,
        ..
    } = build_ranked_tiers(&[4, 2, 1]).await;
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    cfg.cache.dir = dir.path().join("point-writer");
    let writer = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();
    let epoch = load_latest_manifest(&storage, "tiers")
        .await
        .unwrap()
        .unwrap()
        .epoch;
    writer
        .upsert(
            "tiers",
            vec![UpsertDoc {
                id: "4-0000".into(),
                text: Some("replacement".into()),
                ttl_secs: Some(2),
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    writer
        .delete("tiers", vec!["2-0000".to_owned()])
        .await
        .unwrap();
    cfg.cache.dir = dir.path().join("point-reader");
    let reader = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();
    let ids = ["1-0000", "missing", "2-0000", "4-0000", "1-0000"].map(str::to_owned);
    let get = || reader.get("tiers", &ids, true, ConsistencyLevel::Strong);
    let payload_reads = || {
        store
            .snapshot_reads()
            .iter()
            .filter(|r| {
                pages
                    .get(&r.path)
                    .is_some_and(|p| range_overlap(&r.range, p) > 0)
            })
            .count()
    };
    store.clear_reads();
    let result = get().await.unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result[0].text.as_deref(), Some("needle tier1"));
    assert_eq!(result[1].text.as_deref(), Some("replacement"));
    assert_eq!(result[0], result[2]);
    assert_eq!(payload_reads(), 1);
    clock.advance_ms(2000);
    store.clear_reads();
    assert_eq!(get().await.unwrap(), vec![result[0].clone(); 2]);
    assert_eq!(payload_reads(), 0);
    let historical = reader
        .get_at(
            "tiers",
            &ids,
            Some(kallima_core::schema::SnapshotRef::Epoch(epoch)),
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(
        historical
            .iter()
            .map(|d| d.text.as_deref().unwrap())
            .collect::<Vec<_>>(),
        [
            "needle tier1",
            "needle tier2",
            "needle tier4",
            "needle tier1"
        ]
    );
    assert_eq!(payload_reads(), 2);
}
