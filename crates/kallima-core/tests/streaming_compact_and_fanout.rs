use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::BoxStream;
use kallima_core::cache::CacheStatus;
use kallima_core::clock::ManualClock;
use kallima_core::config::{
    CacheConfig, CompactionConfig, EngineConfig, QueryGuardrailsConfig, StorageConfig,
};
use kallima_core::dtype::ScalarValue;
use kallima_core::error::KallimaError;
use kallima_core::index::default_registry;
use kallima_core::index::spi::BuildBudget;
use kallima_core::index::vector::ivf_rabitq::{
    IvfRabitqVectorReader, KrbqCoarseIndex, KRBQ_FLAG_HAS_FILTER_SUMMARIES,
};
use kallima_core::plan::{BinaryOp, Expr};
use kallima_core::storage::StorageClient;
use kallima_core::types::VectorRecord;
use kallima_core::{
    AttrValue, ConsistencyLevel, DistanceMetric, Filter, KallimaEngine, MultiQueryRequest,
    MultiQueryTarget, PatchDoc, PatchTtl, QueryGuardrailsOverride, QueryRequest, UpsertDoc,
    VerifyOptions, WarmMode,
};
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, UploadPart,
};

fn det_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += x * x;
        v.push(x);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for x in &mut v {
        *x *= inv;
    }
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn clustered_vec(cluster: usize, idx_in_cluster: usize, dim: usize) -> Vec<f32> {
    let base = det_vec(cluster * 10_007 + 13, dim);
    let noise = det_vec(cluster * 1_000_003 + idx_in_cluster * 97 + 7, dim);
    let mut out = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    for d in 0..dim {
        let x = base[d] + 0.08 * noise[d];
        norm_sq += x * x;
        out.push(x);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn open_with_clock(cfg: EngineConfig, clock: Arc<ManualClock>) -> KallimaEngine {
    let storage = Arc::new(
        StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone()).expect("storage client"),
    );
    KallimaEngine::open_with(cfg, default_registry(), clock, storage).expect("open engine")
}

fn make_local_engine(
    obj_root: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    clock: Arc<ManualClock>,
    vec_engine: &str,
) -> KallimaEngine {
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root,
        },
        cache: CacheConfig {
            dir: cache_dir,
            max_hot_namespaces: 64,
            idle_unload_secs: 30,
            max_pinned_namespaces: 8,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_vector_engine: vec_engine.to_string(),
        ..EngineConfig::default()
    };
    open_with_clock(cfg, clock)
}

/// Fault-injecting `ObjectStore` wrapper that fails on the Nth `put_part` call and counts `abort()` calls.
#[derive(Debug)]
struct FailingMultipartStore {
    inner: InMemory,
    fail_on_part: usize,
    abort_calls: Arc<AtomicUsize>,
}

struct FailingUpload {
    inner: Box<dyn MultipartUpload>,
    parts_seen: usize,
    fail_on_part: usize,
    abort_calls: Arc<AtomicUsize>,
}

impl fmt::Debug for FailingUpload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FailingUpload")
            .field("parts_seen", &self.parts_seen)
            .finish()
    }
}

impl MultipartUpload for FailingUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.parts_seen += 1;
        if self.parts_seen == self.fail_on_part {
            return Box::pin(async {
                Err(object_store::Error::Generic {
                    store: "failing_multipart",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "injected multipart part failure",
                    )),
                })
            });
        }
        self.inner.put_part(data)
    }

    fn complete<'life0, 'async_trait>(
        &'life0 mut self,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<PutResult>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { self.inner.complete().await })
    }

    fn abort<'life0, 'async_trait>(
        &'life0 mut self,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<()>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            self.abort_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.abort().await
        })
    }
}

impl fmt::Display for FailingMultipartStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FailingMultipartStore")
    }
}

impl ObjectStore for FailingMultipartStore {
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
        Box::pin(async move {
            let inner = self.inner.put_multipart_opts(location, opts).await?;
            Ok(Box::new(FailingUpload {
                inner,
                parts_seen: 0,
                fail_on_part: self.fail_on_part,
                abort_calls: self.abort_calls.clone(),
            }) as Box<dyn MultipartUpload>)
        })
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
        Box::pin(async move { self.inner.get_opts(location, options).await })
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
        self.inner.list(prefix)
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

#[tokio::test]
async fn test_multipart_upload_abort_on_failure_leaves_zero_corrupt_object() {
    let tmp = tempfile::tempdir().unwrap();
    let abort_calls = Arc::new(AtomicUsize::new(0));
    let store = Arc::new(FailingMultipartStore {
        inner: InMemory::new(),
        fail_on_part: 2,
        abort_calls: abort_calls.clone(),
    });
    let client = StorageClient::new(store, None);

    let staged_file = tmp.path().join("big_seg.kseg");
    std::fs::write(&staged_file, vec![0xABu8; 20 * 1024]).unwrap();
    let key = client.segment_key("ns_abort", "seg_fail");

    let err = client
        .put_create_file_with_threshold(&key, &staged_file, 4096, 4096)
        .await
        .expect_err("2nd part failure must abort multipart upload");
    assert!(
        err.to_string().contains("injected multipart part failure"),
        "unexpected err: {err}"
    );
    assert_eq!(abort_calls.load(Ordering::SeqCst), 1);
    assert!(
        !client.exists(&key).await.unwrap(),
        "aborted multipart upload must leave ZERO visible object"
    );
    assert_eq!(client.metrics().multipart_uploads, 0);
}

#[tokio::test]
async fn cancelled_multipart_upload_aborts_without_deleting_a_key() {
    use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    use std::task::Poll;
    use std::time::Duration;
    let tmp = tempfile::tempdir().unwrap();
    let abort_calls = Arc::new(AtomicUsize::new(0));
    let client = StorageClient::new(
        Arc::new(FailingMultipartStore {
            inner: InMemory::new(),
            fail_on_part: usize::MAX,
            abort_calls: abort_calls.clone(),
        }),
        None,
    );
    let path = tmp.path().join("bundle");
    std::fs::write(&path, [7u8; 8192]).unwrap();
    let key = client.segment_key("cancel", "aborted");
    let point = FailpointKind::SegmentMultipartComplete;
    client
        .fault_injector()
        .add_rule(FaultRule::once(point, FaultAction::SlowTailMs(20)));
    let mut operation = Box::pin(client.put_create_file_with_threshold(&key, &path, 0, 4096));
    let paused = std::future::poll_fn(|cx| {
        assert!(operation.as_mut().poll(cx).is_pending());
        if client.fault_injector().fired_count(point) == 1 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    });
    tokio::time::timeout(Duration::from_secs(10), paused)
        .await
        .unwrap();
    assert_eq!(abort_calls.load(Ordering::SeqCst), 0);
    drop(operation);
    tokio::time::timeout(Duration::from_secs(10), async {
        while abort_calls.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(abort_calls.load(Ordering::SeqCst), 1);
    assert!(!client.exists(&key).await.unwrap());
    assert_eq!(client.metrics().multipart_uploads, 0);
}

#[tokio::test]
async fn test_streaming_compaction_multipart_upload_patch_preservation_and_cold_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("objects");
    let clock = Arc::new(ManualClock::new(10_000));
    let engine = make_local_engine(
        obj_root.clone(),
        tmp.path().join("cache_a"),
        clock.clone(),
        "ivf-rabitq-v1",
    );

    let dim = 768usize;
    let total_docs = 3_000usize; // 3000 * 768 * 4B = ~9.2 MiB docs_vec.bin -> > 8 MiB multipart!
    let expected_patched_vec = det_vec(42, dim);

    // Segment 1: 1,500 docs (including doc_0042 to be patched and doc_0007 to be deleted)
    for chunk_start in (0..1_500).step_by(500) {
        let batch: Vec<UpsertDoc> = (chunk_start..chunk_start + 500)
            .map(|i| {
                let mut attrs = BTreeMap::new();
                attrs.insert("bucket".into(), AttrValue::I64((i % 10) as i64));
                UpsertDoc {
                    id: format!("doc_{i:04}"),
                    text: Some(format!("streaming compaction record {i}")),
                    vector: Some(det_vec(i, dim)),
                    attributes: attrs,
                    ttl_secs: if i == 10 { Some(5) } else { None },
                    created_at_ms: None,
                    ..Default::default()
                }
            })
            .collect();
        engine.upsert("stream_ns", batch).await.unwrap();
    }
    engine.compact("stream_ns").await.unwrap();

    // Segment 2 WAL: 1,500 more docs + vector-preserving patch on doc_0042 + delete doc_0007
    for chunk_start in (1_500..total_docs).step_by(500) {
        let batch: Vec<UpsertDoc> = (chunk_start..chunk_start + 500)
            .map(|i| {
                let mut attrs = BTreeMap::new();
                attrs.insert("bucket".into(), AttrValue::I64((i % 10) as i64));
                UpsertDoc {
                    id: format!("doc_{i:04}"),
                    text: Some(format!("streaming compaction record {i}")),
                    vector: Some(det_vec(i, dim)),
                    attributes: attrs,
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }
            })
            .collect();
        engine.upsert("stream_ns", batch).await.unwrap();
    }
    let mut patch_attrs = BTreeMap::new();
    patch_attrs.insert("patched".into(), AttrValue::Bool(true));
    engine
        .patch(
            "stream_ns",
            vec![PatchDoc {
                id: "doc_0042".into(),
                text: Some("patched vector preserved text".into()),
                set_attributes: patch_attrs,
                unset_attributes: Vec::new(),
                ttl: PatchTtl::Keep,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    engine
        .delete("stream_ns", vec!["doc_0007".into()])
        .await
        .unwrap();

    // Expire doc_0010 (ttl_secs = 5) deterministically via ManualClock
    clock.advance_ms(10_000);

    let report = engine.compact_full("stream_ns").await.unwrap();
    assert!(report.performed);
    assert_eq!(report.segments_after, 1);
    assert_eq!(report.live_docs, total_docs - 2); // doc_0007 deleted + doc_0010 TTL-expired
    assert_eq!(report.ttl_purged_docs, 1);
    assert!(
        report.segment_size_bytes > 8 * 1024 * 1024,
        "expected > 8 MiB segment to trigger multipart upload, got {}",
        report.segment_size_bytes
    );
    assert!(
        engine.metrics().storage.multipart_uploads >= 1,
        "expected streaming put_create_file to use multipart upload"
    );

    // Cold reopen on a completely fresh cache directory verifying bit-exact vector preservation
    let cold_engine = make_local_engine(
        obj_root,
        tmp.path().join("cache_b"),
        clock.clone(),
        "ivf-rabitq-v1",
    );
    let docs = cold_engine
        .get(
            "stream_ns",
            &[
                "doc_0042".into(),
                "doc_0007".into(),
                "doc_0010".into(),
                "doc_2999".into(),
            ],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].id, "doc_0042");
    assert_eq!(
        docs[0].attributes.get("patched"),
        Some(&AttrValue::Bool(true))
    );
    assert_eq!(
        docs[0].vector.as_ref().unwrap(),
        &expected_patched_vec,
        "patched doc must preserve bit-exact 768d f32 vector across streaming compaction"
    );
    assert_eq!(docs[1].id, "doc_2999");
    assert_eq!(docs[1].vector.as_ref().unwrap(), &det_vec(2999, dim));

    let fsck = cold_engine
        .verify_namespace("stream_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(fsck.healthy, "fsck issues: {:?}", fsck.issues);
}

#[tokio::test]
async fn test_krbq_flag3_bloom_pruning_zero_false_negatives_egress_drop_and_rename_compat() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("objects");
    let clock = Arc::new(ManualClock::new(1_000_000));
    let engine = make_local_engine(
        obj_root.clone(),
        tmp.path().join("cache_build"),
        clock.clone(),
        "ivf-rabitq-v1",
    );

    // 16 well-separated clusters * 256 docs = 4,096 docs x 64d; each cluster owns one tenant
    let dim = 64usize;
    let num_clusters = 16usize;
    let per_cluster = 256usize;
    let mut all_vecs: Vec<(String, usize, Vec<f32>)> =
        Vec::with_capacity(num_clusters * per_cluster);
    for c in 0..num_clusters {
        clock.set_ms(1_000_000 + (c as i64) * 100_000);
        let batch: Vec<UpsertDoc> = (0..per_cluster)
            .map(|j| {
                let id = format!("c{c:02}_d{j:03}");
                let v = clustered_vec(c, j, dim);
                all_vecs.push((id.clone(), c, v.clone()));
                let mut attrs = BTreeMap::new();
                attrs.insert("tenant".into(), AttrValue::String(format!("t_{c:02}")));
                attrs.insert("cluster_num".into(), AttrValue::I64(c as i64));
                UpsertDoc {
                    id,
                    text: Some(format!("cluster {c} item {j}")),
                    vector: Some(v),
                    attributes: attrs,
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }
            })
            .collect();
        engine.upsert("bloom_ns", batch).await.unwrap();
    }
    let rep = engine.compact_full("bloom_ns").await.unwrap();
    assert_eq!(rep.live_docs, num_clusters * per_cluster);

    // Compute exact brute-force Oracle Top-10 for tenant == "t_03"
    let target_cluster = 3usize;
    let q_vec = clustered_vec(target_cluster, 123, dim);
    let mut oracle: Vec<(String, f32)> = all_vecs
        .iter()
        .filter(|(_, c, _)| *c == target_cluster)
        .map(|(id, _, v)| (id.clone(), dot(&q_vec, v)))
        .collect();
    oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let oracle_top10: HashSet<String> = oracle.iter().take(10).map(|(id, _)| id.clone()).collect();

    // 1. Cold filtered query using LazyRabitqHandle + KRBQ Flag 1<<3 Bloom pruning
    let cold_filt = make_local_engine(
        obj_root.clone(),
        tmp.path().join("cache_cold_filt"),
        clock.clone(),
        "ivf-rabitq-v1",
    );
    let warm_rep = cold_filt
        .warm_namespace("bloom_ns", WarmMode::VectorCoarse)
        .await
        .unwrap();
    assert_eq!(warm_rep.cache_status, CacheStatus::Cold);

    let dl_before_filt = cold_filt.metrics().storage.bytes_downloaded;
    let resp_filt = cold_filt
        .query(
            "bloom_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                top_k: 10,
                filter: Some(Filter::Eq {
                    field: "tenant".into(),
                    value: AttrValue::String("t_03".into()),
                }),
                profile: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let dl_filt = cold_filt.metrics().storage.bytes_downloaded - dl_before_filt;
    let prof_filt = resp_filt.profile.as_ref().expect("profile requested");

    let hit_ids: HashSet<String> = resp_filt.results.iter().map(|d| d.id.clone()).collect();
    let recall = hit_ids.intersection(&oracle_top10).count() as f64 / 10.0;
    assert!(
        recall >= 0.99,
        "KRBQ Bloom pruning must have ZERO false negatives; recall={recall}"
    );
    assert!(
        prof_filt.partitions_pruned >= 40,
        "expected >= 40 pruned partitions out of ~64, got pruned={} probed={}",
        prof_filt.partitions_pruned,
        prof_filt.partitions_probed
    );

    // Compare filtered partition egress vs unfiltered cold query on identical VectorCoarse state
    let cold_unfilt = make_local_engine(
        obj_root.clone(),
        tmp.path().join("cache_cold_unfilt"),
        clock.clone(),
        "ivf-rabitq-v1",
    );
    cold_unfilt
        .warm_namespace("bloom_ns", WarmMode::VectorCoarse)
        .await
        .unwrap();
    let dl_before_unfilt = cold_unfilt.metrics().storage.bytes_downloaded;
    let _ = cold_unfilt
        .query(
            "bloom_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                top_k: 10,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let dl_unfilt = cold_unfilt.metrics().storage.bytes_downloaded - dl_before_unfilt;
    assert!(
        dl_filt * 2 <= dl_unfilt,
        "expected >= 50% filtered egress reduction via KRBQ Bloom pruning: filt={dl_filt} vs unfilt={dl_unfilt}"
    );

    // 2. Online Slice 15 `RENAME COLUMN tenant -> org` MUST preserve zero-FN Bloom pruning without rebuilding vec.idx!
    engine
        .rename_column("bloom_ns", "tenant", "org")
        .await
        .unwrap();

    let cold_renamed = make_local_engine(
        obj_root.clone(),
        tmp.path().join("cache_cold_renamed"),
        clock.clone(),
        "ivf-rabitq-v1",
    );
    cold_renamed
        .warm_namespace("bloom_ns", WarmMode::VectorCoarse)
        .await
        .unwrap();
    let resp_ren = cold_renamed
        .query(
            "bloom_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                top_k: 10,
                filter: Some(Filter::Eq {
                    field: "org".into(),
                    value: AttrValue::String("t_03".into()),
                }),
                profile: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let ren_ids: HashSet<String> = resp_ren.results.iter().map(|d| d.id.clone()).collect();
    assert_eq!(
        ren_ids, oracle_top10,
        "online RENAME COLUMN must keep 100% zero-FN Bloom pruning on existing vec.idx"
    );
    let prof_ren = resp_ren.profile.as_ref().unwrap();
    assert!(
        prof_ren.partitions_pruned >= 40,
        "renamed column must still prune >= 40 partitions, got {}",
        prof_ren.partitions_pruned
    );

    // 3. Direct time-range Expr pruning check on KrbqPartitionSummary + legacy Flag 1<<3 backward compat
    let vec_dir = tmp.path().join("cache_cold_filt/ns/bloom_ns");
    let hdr_bytes = std::fs::read_dir(&vec_dir)
        .unwrap()
        .flatten()
        .find_map(|e| {
            let p = e.path().join("vec_header.bin");
            p.exists().then(|| std::fs::read(p).unwrap())
        })
        .expect("vec_header.bin cached");
    let coarse = KrbqCoarseIndex::from_prefix_bytes(&hdr_bytes).unwrap();
    assert_ne!(coarse.header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES, 0);
    assert!(coarse.has_filter_summaries());

    let recent_expr = Expr::Binary {
        left: Box::new(Expr::col("created_at_ms")),
        op: BinaryOp::Gte,
        right: Box::new(Expr::lit(ScalarValue::I64(2_400_000))),
    };
    let time_kept = coarse
        .summaries
        .iter()
        .filter(|s| s.may_match_expr(&recent_expr, None, None))
        .count();
    assert!(
        time_kept > 0 && time_kept < coarse.summaries.len() / 2,
        "expected time-range summary to prune > 50% partitions, kept {time_kept}/{}",
        coarse.summaries.len()
    );

    // Pre-Slice-16 backward compatibility: `build_streaming` (without summaries) clears Flag 1<<3 and works identically
    let legacy_path = tmp.path().join("legacy_no_flag3.idx");
    let reg = default_registry();
    let vb = reg.get_vector("ivf-rabitq-v1").unwrap();
    let legacy_recs: Vec<VectorRecord> = all_vecs
        .iter()
        .take(512)
        .map(|(id, _, v)| VectorRecord {
            doc_id: id.clone(),
            vector: v.clone(),
        })
        .collect();
    vb.build_streaming(
        legacy_recs.len(),
        dim,
        DistanceMetric::Cosine,
        &legacy_path,
        &BuildBudget::default(),
        &|| Ok(Box::new(legacy_recs.iter().cloned().map(Ok))),
    )
    .unwrap();
    let legacy_reader = IvfRabitqVectorReader::open(&legacy_path, 0.16).unwrap();
    assert_eq!(
        legacy_reader.coarse().header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES,
        0
    );
    assert!(!legacy_reader.coarse().has_filter_summaries());
    let legacy_hits = legacy_reader
        .search_with_bounds(&all_vecs[0].2, 5, None)
        .unwrap();
    assert_eq!(legacy_hits[0].0, all_vecs[0].0);
}

#[tokio::test]
async fn test_warm_namespace_modes_single_flight_and_pin_eviction_exemption() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("objects");
    let clock = Arc::new(ManualClock::new(50_000));

    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache_pin"),
            max_hot_namespaces: 2,
            idle_unload_secs: 30,
            max_pinned_namespaces: 2,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            ..CompactionConfig::default()
        },
        default_vector_engine: "ivf-rabitq-v1".to_string(),
        ..EngineConfig::default()
    };
    let engine = open_with_clock(cfg.clone(), clock.clone());

    for ns in ["ns_vip", "ns_vip2", "ns_a", "ns_b", "ns_c"] {
        let docs: Vec<UpsertDoc> = (0..64)
            .map(|i| UpsertDoc {
                id: format!("{ns}_d{i}"),
                text: Some(format!("namespace {ns} memory item {i}")),
                vector: Some(det_vec(i + ns.len() * 100, 32)),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            })
            .collect();
        engine.upsert(ns, docs).await.unwrap();
        engine.compact_full(ns).await.unwrap();
    }

    // Open fresh engine so all namespaces start Cold
    let cold_cfg = EngineConfig {
        cache: CacheConfig {
            dir: tmp.path().join("cache_cold"),
            ..cfg.cache.clone()
        },
        ..cfg
    };
    let cold = open_with_clock(cold_cfg, clock.clone());

    // 1. Progressive WarmModes under IoPriority::Prewarm
    let w_meta = cold
        .warm_namespace("ns_vip", WarmMode::MetadataOnly)
        .await
        .unwrap();
    assert_eq!(w_meta.cache_status, CacheStatus::Cold);
    assert_eq!(w_meta.live_docs, 64);

    let w_coarse = cold
        .warm_namespace("ns_vip", WarmMode::VectorCoarse)
        .await
        .unwrap();
    assert_eq!(w_coarse.mode, WarmMode::VectorCoarse);

    let w_full = cold.warm_namespace("ns_vip", WarmMode::Full).await.unwrap();
    assert_eq!(w_full.mode, WarmMode::Full);

    // Concurrent warm_namespace Single-Flight collapse on a Cold namespace
    let futs = (0..8).map(|_| cold.warm_namespace("ns_a", WarmMode::MetadataOnly));
    let results = futures::future::try_join_all(futs).await.unwrap();
    let cold_count = results
        .iter()
        .filter(|r| r.cache_status == CacheStatus::Cold)
        .count();
    assert_eq!(
        cold_count, 1,
        "Single-Flight must collapse 8 concurrent warm_namespace calls into 1 Cold load"
    );

    // 2. Pin cap enforcement & eviction immunity (Hot LRU + Idle Unload + MemoryEvictor)
    assert!(cold.pin_namespace("ns_vip").await.unwrap());
    assert!(!cold.pin_namespace("ns_vip").await.unwrap()); // idempotent
    assert!(cold.pin_namespace("ns_vip2").await.unwrap());
    assert_eq!(cold.pinned_namespaces(), vec!["ns_vip", "ns_vip2"]);

    // 3rd pin must fail with QuotaExceeded (max_pinned_namespaces = 2)
    let cap_err = cold
        .pin_namespace("ns_a")
        .await
        .expect_err("exceeding max_pinned_namespaces must fail");
    assert!(matches!(
        cap_err,
        KallimaError::QuotaExceeded {
            resource: "pinned_namespaces",
            limit: 2,
            ..
        }
    ));

    // Verify `__sys_namespaces` surfaces `pinned == true` for pinned namespaces
    let sys_ns = cold
        .query_sys_table("__sys_namespaces", None, Vec::new(), None, None)
        .await
        .unwrap();
    let ns_idx = sys_ns.column_index("namespace").unwrap();
    let pin_idx = sys_ns.column_index("pinned").unwrap();
    let mut vip_pinned = false;
    for r in 0..sys_ns.num_rows() {
        if sys_ns.columns[ns_idx].get_scalar(r) == ScalarValue::Utf8("ns_vip".into()) {
            vip_pinned = sys_ns.columns[pin_idx].get_scalar(r) == ScalarValue::Bool(true);
        }
    }
    assert!(
        vip_pinned,
        "__sys_namespaces must report pinned=true for ns_vip"
    );

    // Overflow max_hot_namespaces (=2) by querying ns_a, ns_b, ns_c
    for ns in ["ns_a", "ns_b", "ns_c"] {
        let _ = cold
            .query(
                ns,
                QueryRequest {
                    text: Some("memory".into()),
                    top_k: 3,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
    }

    // Advance clock past idle_unload_secs (30s) and run idle eviction
    clock.advance_ms(60_000);
    let evicted = cold.evict_idle_hot_namespaces();
    assert!(evicted >= 1);

    // Pinned namespaces MUST still hit Hot RAM!
    let vip_q = cold
        .query(
            "ns_vip",
            QueryRequest {
                text: Some("memory".into()),
                top_k: 3,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(vip_q.cache_status, CacheStatus::Hot);

    // Unpin ns_vip -> advance clock -> now idle unload evicts it cleanly to Warm!
    assert!(cold.unpin_namespace("ns_vip").unwrap());
    assert!(!cold.unpin_namespace("ns_vip").unwrap());
    clock.advance_ms(60_000);
    let evicted_after = cold.evict_idle_hot_namespaces();
    assert!(evicted_after >= 1);
    let vip_after = cold
        .query(
            "ns_vip",
            QueryRequest {
                text: Some("memory".into()),
                top_k: 3,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(vip_after.cache_status, CacheStatus::Warm);
}

#[tokio::test]
async fn test_multi_query_weighted_rrf_parallel_fanout_and_guardrail() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("objects");
    let clock = Arc::new(ManualClock::new(100_000));

    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache_mq"),
            ..CacheConfig::default()
        },
        guardrails: QueryGuardrailsConfig {
            max_multi_query_fanout: 4,
            ..QueryGuardrailsConfig::default()
        },
        ..EngineConfig::default()
    };
    let engine = open_with_clock(cfg.clone(), clock.clone());

    let mut special_attr = BTreeMap::new();
    special_attr.insert("tag".into(), AttrValue::String("special".into()));

    engine
        .upsert(
            "ns_alpha",
            vec![
                UpsertDoc {
                    id: "a1".into(),
                    text: Some("rust serverless hybrid search".into()),
                    vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    attributes: special_attr.clone(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "a2".into(),
                    text: Some("rust serverless hybrid search general".into()),
                    vector: Some(vec![0.99, 0.1, 0.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
            ],
        )
        .await
        .unwrap();
    engine.compact_full("ns_alpha").await.unwrap();

    engine
        .upsert(
            "ns_beta",
            vec![UpsertDoc {
                id: "b1".into(),
                text: Some("rust serverless hybrid search".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    engine.compact_full("ns_beta").await.unwrap();

    engine
        .upsert(
            "ns_gamma",
            vec![UpsertDoc {
                id: "g1".into(),
                text: Some("rust serverless hybrid search".into()),
                vector: Some(vec![0.9, 0.2, 0.0, 0.0]),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    engine.compact_full("ns_gamma").await.unwrap();

    // Open fresh engine and warm ONLY ns_alpha so per-namespace telemetry distinguishes Hot vs Cold
    let reader = open_with_clock(
        EngineConfig {
            cache: CacheConfig {
                dir: tmp.path().join("cache_mq_reader"),
                ..cfg.cache.clone()
            },
            ..cfg
        },
        clock,
    );
    reader
        .warm_namespace("ns_alpha", WarmMode::Full)
        .await
        .unwrap();

    let resp = reader
        .multi_query(MultiQueryRequest {
            targets: vec![
                MultiQueryTarget::new("ns_alpha")
                    .with_weight(1.0)
                    .with_filter(Filter::Eq {
                        field: "tag".into(),
                        value: AttrValue::String("special".into()),
                    }),
                MultiQueryTarget::new("ns_beta").with_weight(3.0),
                MultiQueryTarget::new("ns_gamma").with_weight(1.0),
                MultiQueryTarget::new("ns_does_not_exist").with_weight(1.0),
            ],
            text: Some("rust serverless hybrid search".into()),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            top_k: 5,
            max_concurrency: 4,
            skip_missing: true,
            ..MultiQueryRequest::default()
        })
        .await
        .unwrap();

    // Target order preserved in telemetry; ns_alpha Hot, ns_beta/ns_gamma Cold, missing skipped!
    assert_eq!(resp.per_namespace.len(), 4);
    assert_eq!(resp.per_namespace[0].namespace, "ns_alpha");
    assert_eq!(resp.per_namespace[0].cache_status, Some(CacheStatus::Hot));
    assert_eq!(resp.per_namespace[0].hits_returned, 1); // per-target filter excluded a2!
    assert_eq!(resp.per_namespace[1].namespace, "ns_beta");
    assert_eq!(resp.per_namespace[1].cache_status, Some(CacheStatus::Cold));
    assert_eq!(resp.per_namespace[2].namespace, "ns_gamma");
    assert_eq!(resp.per_namespace[2].cache_status, Some(CacheStatus::Cold));
    assert_eq!(resp.per_namespace[3].namespace, "ns_does_not_exist");
    assert!(resp.per_namespace[3].skipped);

    // Weighted RRF: ns_beta (weight 3.0) Rank-1 (`3/61`) MUST outrank ns_alpha/ns_gamma (`1/61`)!
    assert_eq!(resp.results.len(), 3);
    assert_eq!(resp.results[0].namespace, "ns_beta");
    assert_eq!(resp.results[0].doc.id, "b1");
    assert!((resp.results[0].fused_score - (3.0 / 61.0)).abs() < 1e-5);

    // Slice 13 circuit breaker: fan-out > max_multi_query_fanout trips BEFORE spawning tasks!
    let cb_err = reader
        .multi_query(MultiQueryRequest {
            targets: vec![
                MultiQueryTarget::new("ns_alpha"),
                MultiQueryTarget::new("ns_beta"),
                MultiQueryTarget::new("ns_gamma"),
            ],
            text: Some("rust".into()),
            guardrails: Some(QueryGuardrailsOverride {
                max_multi_query_fanout: Some(2),
                ..QueryGuardrailsOverride::default()
            }),
            ..MultiQueryRequest::default()
        })
        .await
        .expect_err("exceeding max_multi_query_fanout must trip circuit breaker");
    assert!(matches!(
        cb_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "multi_query_fanout",
            limit: 2,
            ..
        }
    ));
}
