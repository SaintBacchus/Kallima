use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use kallima_core::clock::ManualClock;
use kallima_core::config::{EngineConfig, StorageConfig};
use kallima_core::engine::{
    ConsistencyLevel, GraphExpandRequest, KallimaEngine, PatchWhereRequest, QueryRequest,
    SupersedeRequest, UpsertDoc, UpsertEdge,
};
use kallima_core::error::KallimaError;
use kallima_core::governance::VerifyOptions;
use kallima_core::index::default_registry;
use kallima_core::plan::Expr;
use kallima_core::schema::SnapshotRef;
use kallima_core::simd::norm_sq_f32;
use kallima_core::storage::kseg::{
    named_docs_vec_file, named_vec_artifact_file, parse_kseg_v2_footer, parse_kseg_v2_trailer,
    KsegV2Footer, DOCS_KCOL_FILE, DOCS_VEC_FILE, EDGES_KCOL_FILE, FT_ARTIFACT_FILE,
    VEC_ARTIFACT_FILE,
};
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::StorageClient;
use kallima_core::types::{
    AttrValue, Filter, GraphDirection, GraphQueryOptions, NamedVectorQuery, PatchDoc, PatchTtl,
    ValidityScope, MAX_NAMED_VECTOR_SPACES,
};
use object_store::memory::InMemory;
use object_store::path::Path as ObjPath;
use object_store::{
    GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tempfile::tempdir;

fn make_unit_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(1);
    for _ in 0..dim {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        v.push(f);
    }
    let n = norm_sq_f32(&v).sqrt();
    if n > 0.0 {
        for e in &mut v {
            *e /= n;
        }
    }
    v
}

#[derive(Debug, Clone)]
struct RecordedRead {
    path: String,
    range: Range<u64>,
}

/// Wraps an `InMemory` ObjectStore and records every byte range read via `get_opts`/`get_range`.
#[derive(Debug)]
struct RecordingObjectStore {
    inner: InMemory,
    reads: Arc<Mutex<Vec<RecordedRead>>>,
}

impl RecordingObjectStore {
    fn new() -> Self {
        Self {
            inner: InMemory::new(),
            reads: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn clear_reads(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn snapshot_reads(&self) -> Vec<RecordedRead> {
        self.reads.lock().unwrap().clone()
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
            reads.lock().unwrap().push(RecordedRead {
                path: path_str,
                range: res.range.clone(),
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

async fn read_kseg_v2_footer(storage: &StorageClient, ns: &str, seg_id: &str) -> KsegV2Footer {
    let key = storage.segment_key(ns, seg_id);
    let raw = storage
        .get_bytes(&key)
        .await
        .unwrap()
        .expect("segment object must exist");
    let (footer_offset, footer_len, footer_crc32) =
        parse_kseg_v2_trailer(&raw).expect("expected valid .kseg v2 trailer");
    let start = footer_offset as usize;
    let end = start + footer_len as usize;
    parse_kseg_v2_footer(&raw[start..end], footer_crc32).expect("valid .kseg v2 footer")
}

fn overlap_bytes(a: &Range<u64>, b: &Range<u64>) -> u64 {
    let start = a.start.max(b.start);
    let end = a.end.min(b.end);
    end.saturating_sub(start)
}

#[tokio::test]
async fn test_zero_byte_overhead_when_graph_and_named_vectors_unused() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: store_dir.clone(),
        },
        ..Default::default()
    };
    cfg.cache.dir = root.path().join("cache");
    cfg.compaction.wal_count_threshold = 999;
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let eng = KallimaEngine::open_with(cfg, default_registry(), clock, storage.clone()).unwrap();

    eng.upsert(
        "plain_ns",
        vec![
            UpsertDoc {
                id: "d1".into(),
                text: Some("plain document without graph or named vectors".into()),
                vector: Some(make_unit_vec(1, 16)),
                ..Default::default()
            },
            UpsertDoc {
                id: "d2".into(),
                text: Some("second plain document".into()),
                vector: Some(make_unit_vec(2, 16)),
                ..Default::default()
            },
        ],
    )
    .await
    .unwrap();
    let rep = eng.compact_full("plain_ns").await.unwrap();
    assert!(rep.performed);

    let manifest = load_latest_manifest(&storage, "plain_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 1);
    assert!(manifest.named_vector_dims.is_empty());

    let footer = read_kseg_v2_footer(&storage, "plain_ns", &manifest.segments[0].seg_id).await;
    assert_eq!(footer.meta.edge_count, 0);
    assert!(footer.meta.named_vector_spaces.is_empty());
    assert!(
        footer.entry(EDGES_KCOL_FILE).is_none(),
        "unused namespace MUST NOT emit edges.kcol"
    );
    for entry in &footer.entries {
        assert!(
            !entry.name.starts_with("vec.") || entry.name == VEC_ARTIFACT_FILE,
            "unexpected named vector artifact in plain namespace: {}",
            entry.name
        );
        assert!(
            !entry.name.starts_with("docs_vec.") || entry.name == DOCS_VEC_FILE,
            "unexpected named docs_vec artifact in plain namespace: {}",
            entry.name
        );
    }

    let vr = eng
        .verify_namespace("plain_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(vr.healthy, "verify issues: {:?}", vr.issues);
}

#[tokio::test]
async fn test_graph_memory_lifecycle_bitemporal_tombstones_and_cold_restart() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let clock = Arc::new(ManualClock::new(1_000_100));

    let open_engine = |cache_sub: &str| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: store_dir.clone(),
            },
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 999;
        cfg.compaction.max_segments = 4;
        cfg.compaction.tier_size_ratio = 4;
        cfg.compaction.gc_grace_period_secs = 0;
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
    };

    let eng = open_engine("cache_main");
    eng.upsert(
        "graph_ns",
        vec![
            UpsertDoc {
                id: "mem_alice".into(),
                text: Some("Alice leads distributed storage".into()),
                ..Default::default()
            },
            UpsertDoc {
                id: "mem_bob".into(),
                text: Some("Bob designed CSR edge compaction".into()),
                ..Default::default()
            },
            UpsertDoc {
                id: "mem_carol".into(),
                text: Some("Carol authored KEDG v1 format".into()),
                ..Default::default()
            },
            UpsertDoc {
                id: "mem_dave".into(),
                text: Some("Dave reviewed minor LSM tombstones".into()),
                ..Default::default()
            },
            UpsertDoc {
                id: "mem_old_co".into(),
                text: Some("Alice previously worked at OldCo".into()),
                ..Default::default()
            },
        ],
    )
    .await
    .unwrap();

    eng.upsert_edges(
        "graph_ns",
        vec![
            UpsertEdge {
                id: "e1".into(),
                src: "alice".into(),
                rel: "works_with".into(),
                dst: "bob".into(),
                doc_id: Some("mem_bob".into()),
                weight: 1.0,
                ..Default::default()
            },
            UpsertEdge {
                id: "e2".into(),
                src: "bob".into(),
                rel: "authored".into(),
                dst: "carol".into(),
                doc_id: Some("mem_carol".into()),
                weight: 0.8,
                ..Default::default()
            },
            UpsertEdge {
                id: "e3".into(),
                src: "alice".into(),
                rel: "mentions".into(),
                dst: "dave".into(),
                doc_id: Some("mem_dave".into()),
                weight: 0.2,
                ..Default::default()
            },
            // Cycle back to alice to verify 2-hop cycle termination & score stability
            UpsertEdge {
                id: "e4".into(),
                src: "carol".into(),
                rel: "cites".into(),
                dst: "alice".into(),
                doc_id: Some("mem_alice".into()),
                weight: 0.9,
                ..Default::default()
            },
            // Bi-temporal historical edge expired before clock=1_000_100
            UpsertEdge {
                id: "e5".into(),
                src: "alice".into(),
                rel: "worked_at".into(),
                dst: "old_co".into(),
                doc_id: Some("mem_old_co".into()),
                weight: 1.0,
                valid_from_ms: Some(1_000_000),
                valid_until_ms: Some(1_000_050),
            },
        ],
    )
    .await
    .unwrap();

    // 1. Validate expand_graph on WAL delta before compaction
    let r_cur = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    min_weight: 0.5,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r_cur
            .doc_hits
            .iter()
            .map(|h| h.doc_id.as_str())
            .collect::<Vec<_>>(),
        vec!["mem_bob"],
        "1-hop Current with min_weight=0.5 must exclude low-weight dave and expired old_co"
    );

    // Bi-temporal AtMs(1_000_020) includes old_co
    let r_at = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["worked_at".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                validity: ValidityScope::AtMs(1_000_020),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_at.doc_hits.len(), 1);
    assert_eq!(r_at.doc_hits[0].doc_id, "mem_old_co");

    // Bi-temporal All includes old_co
    let r_all = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["worked_at".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                validity: ValidityScope::All,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_all.doc_hits.len(), 1);
    assert_eq!(r_all.doc_hits[0].doc_id, "mem_old_co");

    // 2-hop with hop_decay=0.5 + cycle safety
    let r_2hop = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["works_with".into(), "authored".into(), "cites".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 2,
                    hop_decay: 0.5,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let hit_map: BTreeMap<&str, (f32, u8)> = r_2hop
        .doc_hits
        .iter()
        .map(|h| (h.doc_id.as_str(), (h.score, h.hops)))
        .collect();
    assert_eq!(hit_map["mem_bob"].1, 1);
    assert!((hit_map["mem_bob"].0 - 1.0).abs() < 1e-4);
    assert_eq!(hit_map["mem_carol"].1, 2);
    assert!((hit_map["mem_carol"].0 - 0.4).abs() < 1e-4);

    // Incoming & Both directions
    let r_in = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["carol".into()],
                    direction: GraphDirection::Incoming,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r_in.entities
            .iter()
            .map(|e| e.entity.as_str())
            .collect::<Vec<_>>(),
        vec!["bob"]
    );

    let r_both = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["bob".into()],
                    direction: GraphDirection::Both,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let mut both_ents: Vec<&str> = r_both.entities.iter().map(|e| e.entity.as_str()).collect();
    both_ents.sort_unstable();
    assert_eq!(both_ents, vec!["alice", "carol"]);

    // 2. Compact full -> edges.kcol persisted & pin snapshot "v1"
    let c1 = eng.compact_full("graph_ns").await.unwrap();
    assert!(c1.performed);
    eng.pin_snapshot("graph_ns", "v1", None).await.unwrap();

    let raw_storage = StorageClient::from_config(&StorageConfig::Local {
        local_root: store_dir.clone(),
    })
    .unwrap();
    let m1 = load_latest_manifest(&raw_storage, "graph_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m1.segments.len(), 1);
    let f1 = read_kseg_v2_footer(&raw_storage, "graph_ns", &m1.segments[0].seg_id).await;
    assert_eq!(f1.meta.edge_count, 5);

    // 3. Minor L0 compaction with delete_edges(["e1"]) + new edge "e6":
    //    LSM tombstone MUST shadow e1 in the older base segment!
    eng.delete_edges("graph_ns", vec!["e1".into()])
        .await
        .unwrap();
    eng.upsert_edges(
        "graph_ns",
        vec![UpsertEdge {
            id: "e6".into(),
            src: "bob".into(),
            rel: "reviews".into(),
            dst: "dave".into(),
            doc_id: Some("mem_dave".into()),
            weight: 0.75,
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    let c_minor = eng.compact("graph_ns").await.unwrap();
    assert!(c_minor.performed);
    assert_eq!(
        c_minor.segments_after, 2,
        "expected minor L0 compaction leaving base segment intact"
    );

    // Verify e1 is shadowed immediately
    let r_after_del = eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["works_with".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(
        r_after_del.doc_hits.is_empty(),
        "minor L0 tombstone must shadow deleted e1 across segments"
    );

    // 4. Cold restart (brand new cache dir): tombstone persists, e6 visible, AND as_of="v1" still sees e1!
    let cold_eng = open_engine("cache_cold");
    let r_cold_del = cold_eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["works_with".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(r_cold_del.doc_hits.is_empty());

    let r_cold_e6 = cold_eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["bob".into()],
                    relations: vec!["reviews".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_cold_e6.doc_hits.len(), 1);
    assert_eq!(r_cold_e6.doc_hits[0].doc_id, "mem_dave");

    let r_v1 = cold_eng
        .expand_graph(
            "graph_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["alice".into()],
                    relations: vec!["works_with".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                as_of: Some(SnapshotRef::Tag("v1".into())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r_v1.doc_hits.len(),
        1,
        "time-travel snapshot v1 must still observe e1"
    );
    assert_eq!(r_v1.doc_hits[0].doc_id, "mem_bob");

    // 5. Full compaction purges edge tombstones cleanly & passes fsck
    let c_full = cold_eng.compact_full("graph_ns").await.unwrap();
    assert!(c_full.performed);
    assert_eq!(c_full.segments_after, 1);
    let m_full = load_latest_manifest(&raw_storage, "graph_ns")
        .await
        .unwrap()
        .unwrap();
    let f_full = read_kseg_v2_footer(&raw_storage, "graph_ns", &m_full.segments[0].seg_id).await;
    assert_eq!(
        f_full.meta.edge_count, 5,
        "5 live edges remain (e2,e3,e4,e5,e6); e1 tombstone purged"
    );
    let vr = cold_eng
        .verify_namespace("graph_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(vr.healthy, "fsck issues: {:?}", vr.issues);

    // 6. Edge-only prefix segment retention: deleting all docs in an older segment MUST NOT drop its live edges!
    eng.upsert(
        "edge_only_ns",
        vec![UpsertDoc {
            id: "temp_doc".into(),
            text: Some("ephemeral doc".into()),
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    eng.upsert_edges(
        "edge_only_ns",
        vec![UpsertEdge {
            id: "e_keep".into(),
            src: "n1".into(),
            rel: "knows".into(),
            dst: "n2".into(),
            doc_id: Some("doc_target".into()),
            weight: 1.0,
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    eng.compact_full("edge_only_ns").await.unwrap();

    // Delete temp_doc (base segment now has 0 live docs, ONLY e_keep!) and insert doc_target
    eng.delete("edge_only_ns", vec!["temp_doc".into()])
        .await
        .unwrap();
    eng.upsert(
        "edge_only_ns",
        vec![UpsertDoc {
            id: "doc_target".into(),
            text: Some("surviving target doc".into()),
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    eng.compact("edge_only_ns").await.unwrap();

    let kept = eng
        .expand_graph(
            "edge_only_ns",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["n1".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        kept.doc_hits.len(),
        1,
        "edge-only prefix segment must never be dropped during compaction"
    );
    assert_eq!(kept.doc_hits[0].doc_id, "doc_target");
}

#[tokio::test]
async fn test_tri_branch_rrf_graph_hybrid_and_seed_from_hits() {
    let root = tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: root.path().join("store"),
        },
        ..Default::default()
    };
    cfg.cache.dir = root.path().join("cache");
    cfg.compaction.wal_count_threshold = 999;
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let eng = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();

    let mk_attrs = |pairs: &[(&str, AttrValue)]| {
        let mut m = BTreeMap::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        m
    };

    eng.upsert(
        "tri_ns",
        vec![
            UpsertDoc {
                id: "d_seed".into(),
                text: Some("kubernetes autoscaler architecture incident".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: mk_attrs(&[
                    ("entity", AttrValue::String("svc_autoscaler".into())),
                    ("tier", AttrValue::String("prod".into())),
                ]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_linked".into(),
                text: Some("opaque internal memo 9941".into()),
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                attributes: mk_attrs(&[("tier", AttrValue::String("prod".into()))]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_secret".into(),
                text: Some("opaque restricted secret memo".into()),
                vector: Some(vec![0.0, 0.0, 0.0, 1.0]),
                attributes: mk_attrs(&[("tier", AttrValue::String("secret".into()))]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_expired".into(),
                text: Some("opaque ephemeral memo".into()),
                vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                attributes: mk_attrs(&[("tier", AttrValue::String("prod".into()))]),
                ttl_secs: Some(5),
                ..Default::default()
            },
        ],
    )
    .await
    .unwrap();

    eng.upsert_edges(
        "tri_ns",
        vec![
            UpsertEdge {
                id: "g1".into(),
                src: "svc_autoscaler".into(),
                rel: "depends_on".into(),
                dst: "node_linked".into(),
                doc_id: Some("d_linked".into()),
                weight: 1.0,
                ..Default::default()
            },
            UpsertEdge {
                id: "g2".into(),
                src: "svc_autoscaler".into(),
                rel: "depends_on".into(),
                dst: "node_secret".into(),
                doc_id: Some("d_secret".into()),
                weight: 1.0,
                ..Default::default()
            },
            UpsertEdge {
                id: "g3".into(),
                src: "svc_autoscaler".into(),
                rel: "depends_on".into(),
                dst: "node_expired".into(),
                doc_id: Some("d_expired".into()),
                weight: 1.0,
                ..Default::default()
            },
        ],
    )
    .await
    .unwrap();

    // Advance clock past d_expired TTL and compact
    clock.advance_ms(10_000);
    eng.compact_full("tri_ns").await.unwrap();

    // 1. Explicit seed_entities + scalar filter + TTL enforcement
    let resp = eng
        .query(
            "tri_ns",
            QueryRequest {
                text: Some("kubernetes autoscaler".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                graph: Some(GraphQueryOptions {
                    seed_entities: vec!["svc_autoscaler".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    weight: 1.5,
                    ..Default::default()
                }),
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("prod".into()),
                }),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    let ids: Vec<&str> = resp.results.iter().map(|r| r.id.as_str()).collect();
    assert!(ids.contains(&"d_seed"));
    assert!(
        ids.contains(&"d_linked"),
        "graph branch must pull d_linked despite zero lexical/vector overlap"
    );
    assert!(
        !ids.contains(&"d_secret"),
        "scalar filter must reject d_secret"
    );
    assert!(!ids.contains(&"d_expired"), "TTL must exclude d_expired");
    let linked_hit = resp.results.iter().find(|r| r.id == "d_linked").unwrap();
    assert!(
        linked_hit.graph_score.is_some_and(|s| s > 0.0),
        "expected positive graph_score on d_linked, got {:?}",
        linked_hit.graph_score
    );

    // 2. Auto-seeding from Stage-1 hits (`seed_from_hits = true` + `seed_entity_field = Some("entity")`)
    let auto_resp = eng
        .query(
            "tri_ns",
            QueryRequest {
                text: Some("kubernetes autoscaler".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                graph: Some(GraphQueryOptions {
                    seed_entities: Vec::new(),
                    seed_from_hits: true,
                    seed_entity_field: Some("entity".into()),
                    direction: GraphDirection::Outgoing,
                    hops: 1,
                    weight: 1.2,
                    ..Default::default()
                }),
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("prod".into()),
                }),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let auto_linked = auto_resp
        .results
        .iter()
        .find(|r| r.id == "d_linked")
        .expect("seed_from_hits must auto-seed svc_autoscaler and recall d_linked");
    assert!(auto_linked.graph_score.is_some_and(|s| s > 0.0));
}

#[tokio::test]
async fn test_named_multi_vector_spaces_validation_fusion_and_persistence() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let open_engine = |cache_sub: &str| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: store_dir.clone(),
            },
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 999;
        cfg.compaction.gc_grace_period_secs = 0;
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
    };

    let eng = open_engine("cache_mv");

    // 1. Validation: invalid space names rejected
    let err_name = eng
        .upsert(
            "mv_ns",
            vec![UpsertDoc {
                id: "bad_name".into(),
                named_vectors: BTreeMap::from([("bad/space".into(), vec![1.0, 0.0])]),
                ..Default::default()
            }],
        )
        .await
        .unwrap_err();
    assert!(matches!(err_name, KallimaError::InvalidArgument(_)));

    // 2. Heterogeneous spaces: primary (32d) + "title" (16d) + "body" (64d)
    let mut t_a = vec![0.0f32; 16];
    t_a[0] = 1.0;
    let mut t_b = vec![0.0f32; 16];
    t_b[1] = 1.0;
    let mut b_a = vec![0.0f32; 64];
    b_a[0] = 1.0;
    let mut b_b = vec![0.0f32; 64];
    b_b[1] = 1.0;

    eng.upsert(
        "mv_ns",
        vec![
            UpsertDoc {
                id: "doc_title_match".into(),
                text: Some("alpha document".into()),
                vector: Some(make_unit_vec(10, 32)),
                named_vectors: BTreeMap::from([
                    ("title".into(), t_a.clone()),
                    ("body".into(), b_b.clone()),
                ]),
                attributes: BTreeMap::from([("group".into(), AttrValue::String("g1".into()))]),
                ..Default::default()
            },
            UpsertDoc {
                id: "doc_body_match".into(),
                text: Some("beta document".into()),
                vector: Some(make_unit_vec(20, 32)),
                named_vectors: BTreeMap::from([
                    ("title".into(), t_b.clone()),
                    ("body".into(), b_a.clone()),
                ]),
                attributes: BTreeMap::from([("group".into(), AttrValue::String("g1".into()))]),
                ..Default::default()
            },
        ],
    )
    .await
    .unwrap();

    // Dimension mismatch on existing named space rejected
    let err_dim = eng
        .upsert(
            "mv_ns",
            vec![UpsertDoc {
                id: "bad_dim".into(),
                named_vectors: BTreeMap::from([("title".into(), vec![1.0; 8])]),
                ..Default::default()
            }],
        )
        .await
        .unwrap_err();
    assert!(matches!(
        err_dim,
        KallimaError::DimensionMismatch {
            expected: 16,
            actual: 8
        }
    ));

    // Compact & pin snapshot "snap_v1"
    eng.compact_full("mv_ns").await.unwrap();
    eng.pin_snapshot("mv_ns", "snap_v1", None).await.unwrap();

    // Weighted multi_vectors RRF fusion switches rank #1 based on space weights
    let q_title_heavy = eng
        .query(
            "mv_ns",
            QueryRequest {
                multi_vectors: vec![
                    NamedVectorQuery {
                        name: "title".into(),
                        vector: t_a.clone(),
                        weight: 5.0,
                    },
                    NamedVectorQuery {
                        name: "body".into(),
                        vector: b_a.clone(),
                        weight: 0.5,
                    },
                ],
                top_k: 2,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q_title_heavy.results[0].id, "doc_title_match");
    assert_eq!(q_title_heavy.results[0].named_vectors["title"].len(), 16);
    assert_eq!(q_title_heavy.results[0].named_vectors["body"].len(), 64);

    let q_body_heavy = eng
        .query(
            "mv_ns",
            QueryRequest {
                multi_vectors: vec![
                    NamedVectorQuery {
                        name: "title".into(),
                        vector: t_a.clone(),
                        weight: 0.5,
                    },
                    NamedVectorQuery {
                        name: "body".into(),
                        vector: b_a.clone(),
                        weight: 5.0,
                    },
                ],
                top_k: 2,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q_body_heavy.results[0].id, "doc_body_match");

    // Preservation across patch, patch_where, supersede, compact_full, branch_namespace & restore
    eng.patch(
        "mv_ns",
        vec![PatchDoc {
            id: "doc_title_match".into(),
            text: Some("alpha patched text".into()),
            set_attributes: BTreeMap::from([("patched".into(), AttrValue::Bool(true))]),
            unset_attributes: Vec::new(),
            ttl: PatchTtl::Keep,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: Some(2.0),
        }],
    )
    .await
    .unwrap();

    eng.patch_where(
        "mv_ns",
        PatchWhereRequest {
            predicate: Expr::from_filter(&Filter::Eq {
                field: "group".into(),
                value: AttrValue::String("g1".into()),
            }),
            validity: ValidityScope::Current,
            text: None,
            set_attributes: BTreeMap::from([("bulk_tag".into(), AttrValue::I64(7))]),
            unset_attributes: Vec::new(),
            ttl: PatchTtl::Keep,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
            limit: 100,
            condition: Default::default(),
            dry_run: false,
        },
    )
    .await
    .unwrap();

    clock.advance_ms(5_000);
    eng.supersede(
        "mv_ns",
        SupersedeRequest {
            old_id: "doc_body_match".into(),
            new_doc: UpsertDoc {
                id: "doc_body_v2".into(),
                text: Some("beta v2 superseded".into()),
                vector: Some(make_unit_vec(21, 32)),
                named_vectors: BTreeMap::from([
                    ("title".into(), t_b.clone()),
                    ("body".into(), b_a.clone()),
                ]),
                ..Default::default()
            },
            effective_at_ms: None,
            idempotency_key: None,
        },
    )
    .await
    .unwrap();

    eng.compact_full("mv_ns").await.unwrap();

    // Branch preserves all named vectors
    eng.branch_namespace("mv_ns", "mv_branch").await.unwrap();
    let cold = open_engine("cache_mv_cold");
    let got_br = cold
        .get(
            "mv_branch",
            &[
                "doc_title_match".into(),
                "doc_body_match".into(),
                "doc_body_v2".into(),
            ],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got_br.len(), 3);
    for d in &got_br {
        assert_eq!(
            d.named_vectors.get("title").map(|v| v.len()),
            Some(16),
            "doc {} lost 'title' named vector",
            d.id
        );
        assert_eq!(
            d.named_vectors.get("body").map(|v| v.len()),
            Some(64),
            "doc {} lost 'body' named vector",
            d.id
        );
    }
    let d_tm = got_br.iter().find(|d| d.id == "doc_title_match").unwrap();
    assert_eq!(d_tm.attributes.get("patched"), Some(&AttrValue::Bool(true)));
    assert_eq!(d_tm.attributes.get("bulk_tag"), Some(&AttrValue::I64(7)));

    // Restore back to snap_v1 restores original named_vectors & removes doc_body_v2
    cold.restore_namespace("mv_ns", SnapshotRef::Tag("snap_v1".into()))
        .await
        .unwrap();
    let got_restored = cold
        .get(
            "mv_ns",
            &["doc_title_match".into(), "doc_body_v2".into()],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got_restored.len(), 1);
    assert_eq!(got_restored[0].id, "doc_title_match");
    assert_eq!(got_restored[0].named_vectors["title"].len(), 16);
    assert_eq!(got_restored[0].named_vectors["body"].len(), 64);

    // 3. Enforce MAX_NAMED_VECTOR_SPACES = 8 (9th space rejected!)
    let mut eight_spaces = BTreeMap::new();
    for i in 1..=MAX_NAMED_VECTOR_SPACES {
        eight_spaces.insert(format!("s{i}"), make_unit_vec(i, 4));
    }
    eng.upsert(
        "limit_ns",
        vec![UpsertDoc {
            id: "d1".into(),
            named_vectors: eight_spaces,
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    let err_9th = eng
        .upsert(
            "limit_ns",
            vec![UpsertDoc {
                id: "d2".into(),
                named_vectors: BTreeMap::from([("s9".into(), make_unit_vec(9, 4))]),
                ..Default::default()
            }],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err_9th, KallimaError::InvalidArgument(_)),
        "expected InvalidArgument for 9th named vector space, got {err_9th:?}"
    );
}

async fn assert_strict_zero_byte_range_isolation_for_engine(vector_engine: &str) {
    let root = tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let rec_store = Arc::new(RecordingObjectStore::new());

    let open_engine = |cache_sub: &str| {
        let mut cfg = EngineConfig {
            default_vector_engine: vector_engine.to_string(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 999;
        cfg.compaction.gc_grace_period_secs = 0;
        let storage = Arc::new(StorageClient::new(rec_store.clone(), None));
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
    };

    let ns = format!("iso_{}", vector_engine.replace('-', "_"));
    let writer = open_engine("cache_writer");

    // 220 docs: primary 32d + "title" 16d + "body" 256d (> 220 KiB!) + text + 50 edges
    let total_docs = 220usize;
    let mut docs = Vec::with_capacity(total_docs);
    let mut target_title_vec = Vec::new();
    for i in 0..total_docs {
        let tv = make_unit_vec(1_000 + i, 16);
        if i == 42 {
            target_title_vec = tv.clone();
        }
        docs.push(UpsertDoc {
            id: format!("doc_{i:04}"),
            text: Some(format!(
                "document #{i} serverless hybrid retrieval engine benchmark text payload"
            )),
            vector: Some(make_unit_vec(i + 1, 32)),
            named_vectors: BTreeMap::from([
                ("title".into(), tv),
                ("body".into(), make_unit_vec(10_000 + i, 256)),
            ]),
            ..Default::default()
        });
    }
    writer.upsert(&ns, docs).await.unwrap();

    let edges: Vec<UpsertEdge> = (0..50)
        .map(|i| UpsertEdge {
            id: format!("edge_{i:03}"),
            src: format!("ent_{i:03}"),
            rel: "relates".into(),
            dst: format!("ent_{:03}", i + 1),
            doc_id: Some(format!("doc_{:04}", i + 1)),
            weight: 1.0,
            ..Default::default()
        })
        .collect();
    writer.upsert_edges(&ns, edges).await.unwrap();

    let rep = writer.compact_full(&ns).await.unwrap();
    assert!(rep.performed);
    assert!(
        rep.segment_size_bytes > 200 * 1024,
        "[{vector_engine}] expected > 200 KiB .kseg v2 (well above 64 KiB Range threshold), got {}",
        rep.segment_size_bytes
    );

    let inspector = StorageClient::new(rec_store.clone(), None);
    let manifest = load_latest_manifest(&inspector, &ns)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let seg_id = manifest.segments[0].seg_id.clone();
    let seg_key = inspector.segment_key(&ns, &seg_id).to_string();
    let footer = read_kseg_v2_footer(&inspector, &ns, &seg_id).await;

    let span_of = |name: &str| -> Range<u64> {
        let e = footer
            .entry(name)
            .unwrap_or_else(|| panic!("[{vector_engine}] missing .kseg entry '{name}'"));
        e.offset..(e.offset + e.compressed_len)
    };

    let span_ft = span_of(FT_ARTIFACT_FILE);
    let span_edges = span_of(EDGES_KCOL_FILE);
    let span_prim_vec = span_of(VEC_ARTIFACT_FILE);
    let span_prim_dvec = span_of(DOCS_VEC_FILE);
    let span_body_vec = span_of(&named_vec_artifact_file("body"));
    let span_body_dvec = span_of(&named_docs_vec_file("body"));
    let span_title_vec = span_of(&named_vec_artifact_file("title"));
    let span_title_dvec = span_of(&named_docs_vec_file("title"));
    drop(writer);

    // =========================================================================
    // 1. Cold named-vector query on ONLY "title" (include_vectors=false, rerank_exact=true):
    //    MUST download STRICTLY 0 BYTES of body, primary vec/docs_vec, ft.idx, or edges.kcol!
    // =========================================================================
    rec_store.clear_reads();
    let cold_title = open_engine("cache_cold_title");
    let q = cold_title
        .query(
            &ns,
            QueryRequest {
                multi_vectors: vec![NamedVectorQuery {
                    name: "title".into(),
                    vector: target_title_vec,
                    weight: 1.0,
                }],
                top_k: 5,
                include_vectors: false,
                rerank_exact: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q.results[0].id, "doc_0042");
    assert!(
        q.results[0].vector_score.unwrap_or(0.0) > 0.99,
        "[{vector_engine}] expected exact reranked cosine ~1.0, got {:?}",
        q.results[0].vector_score
    );

    let reads_title = rec_store.snapshot_reads();
    let seg_reads_title: Vec<&Range<u64>> = reads_title
        .iter()
        .filter(|r| r.path == seg_key)
        .map(|r| &r.range)
        .collect();
    assert!(
        !seg_reads_title.is_empty(),
        "[{vector_engine}] expected Range reads on {seg_key}"
    );

    for (forbidden_name, forbidden_span) in [
        ("vec.body.idx", &span_body_vec),
        ("docs_vec.body.bin", &span_body_dvec),
        ("vec.idx", &span_prim_vec),
        ("docs_vec.bin", &span_prim_dvec),
        ("ft.idx", &span_ft),
        ("edges.kcol", &span_edges),
    ] {
        let overlapped: u64 = seg_reads_title
            .iter()
            .map(|r| overlap_bytes(r, forbidden_span))
            .sum();
        assert_eq!(
            overlapped, 0,
            "[{vector_engine}] cold 'title' query downloaded {overlapped} bytes of forbidden entry '{forbidden_name}' ({forbidden_span:?}); reads={seg_reads_title:?}"
        );
    }

    // Confirm local disk cache did not materialize untouched entries
    let seg_dir = root
        .path()
        .join("cache_cold_title")
        .join("ns")
        .join(&ns)
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir.join(DOCS_KCOL_FILE).exists());
    assert!(!seg_dir.join(named_vec_artifact_file("body")).exists());
    assert!(!seg_dir.join(named_docs_vec_file("body")).exists());
    assert!(!seg_dir.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir.join(DOCS_VEC_FILE).exists());
    assert!(!seg_dir.join(FT_ARTIFACT_FILE).exists());
    assert!(!seg_dir.join(EDGES_KCOL_FILE).exists());

    // Cold negative lookups must not read the end of the last vector
    // column as part of a speculative footer probe.
    let cold_point = open_engine("cache_cold_point");
    rec_store.clear_reads();
    assert!(cold_point
        .get(&ns, &["absent".into()], true, ConsistencyLevel::Strong)
        .await
        .unwrap()
        .is_empty());
    let reads = rec_store.snapshot_reads();
    assert!(reads.iter().any(|r| r.path == seg_key));
    for read in reads.iter().filter(|r| r.path == seg_key) {
        for span in [&span_prim_dvec, &span_body_dvec, &span_title_dvec] {
            assert_eq!(overlap_bytes(&read.range, span), 0);
        }
    }
    let ids = ["doc_0042".to_string()];
    let get = || cold_point.get(&ns, &ids, true, ConsistencyLevel::Strong);
    rec_store.clear_reads();
    let (a, b) = tokio::join!(get(), get());
    assert_eq!(a.unwrap(), b.unwrap());
    let reads = rec_store.snapshot_reads();
    for (span, dim) in [
        (&span_prim_dvec, 32),
        (&span_body_dvec, 256),
        (&span_title_dvec, 16),
    ] {
        let bytes: u64 = reads
            .iter()
            .filter(|r| r.path == seg_key)
            .map(|r| overlap_bytes(&r.range, span))
            .sum();
        // Raw columns share the header, one 4-byte slot and one row.
        // A compressed legacy column still needs one complete CRC-checked fill.
        let expected = if vector_engine.starts_with("ivf-rabitq") {
            20 + 4 + 4 * dim
        } else {
            span.end - span.start
        };
        assert_eq!(bytes, expected);
    }

    // A title-only reader can subsequently resolve every vector projection
    // for a point hit, without opening unrelated indexes. A miss needs none.
    rec_store.clear_reads();
    let miss = cold_title
        .get(&ns, &["missing".into()], true, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert!(miss.is_empty());
    assert!(!rec_store.snapshot_reads().iter().any(|r| r.path == seg_key));
    let ids = ["doc_0042".into(), "doc_0000".into(), "doc_0042".into()];
    let results = cold_title
        .get(&ns, &ids, true, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(results.len(), 3);
    for (doc, i) in results.iter().zip([42, 0, 42]) {
        assert_eq!(doc.id, format!("doc_{i:04}"));
        assert_eq!(doc.vector, Some(make_unit_vec(i + 1, 32)));
        assert_eq!(doc.named_vectors["title"], make_unit_vec(1_000 + i, 16));
        assert_eq!(doc.named_vectors["body"], make_unit_vec(10_000 + i, 256));
    }
    for read in rec_store
        .snapshot_reads()
        .iter()
        .filter(|r| r.path == seg_key)
    {
        for forbidden in [
            &span_ft,
            &span_edges,
            &span_prim_vec,
            &span_body_vec,
            &span_title_vec,
        ] {
            assert_eq!(overlap_bytes(&read.range, forbidden), 0);
        }
    }
    rec_store.clear_reads();
    let projected = cold_title
        .get(&ns, &ids, false, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(projected.len(), results.len());
    assert!(projected
        .iter()
        .all(|doc| doc.vector.is_none() && doc.named_vectors.is_empty()));
    assert!(!rec_store.snapshot_reads().iter().any(|r| r.path == seg_key));

    // =========================================================================
    // 2. Cold standalone expand_graph:
    //    MUST download STRICTLY 0 BYTES of ANY vector space or ft.idx!
    // =========================================================================
    rec_store.clear_reads();
    let cold_graph = open_engine("cache_cold_graph");
    let gr = cold_graph
        .expand_graph(
            &ns,
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["ent_000".into()],
                    direction: GraphDirection::Outgoing,
                    hops: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(gr.doc_hits.len(), 2);
    assert_eq!(gr.doc_hits[0].doc_id, "doc_0001");
    assert_eq!(gr.doc_hits[1].doc_id, "doc_0002");

    let reads_graph = rec_store.snapshot_reads();
    let seg_size = rep.segment_size_bytes;
    let seg_reads_graph: Vec<&Range<u64>> = reads_graph
        .iter()
        .filter(|r| r.path == seg_key)
        .map(|r| &r.range)
        .collect();
    assert!(
        !seg_reads_graph.is_empty(),
        "[{vector_engine}] expected Range reads on {seg_key}"
    );
    // Separate the single 1-RTT 4 KiB `.kseg v2` footer tail prefetch from entry data Range GETs.
    let tail_reads: Vec<&Range<u64>> = seg_reads_graph
        .iter()
        .copied()
        .filter(|r| r.end == seg_size && (r.end - r.start) <= 4096)
        .collect();
    assert_eq!(
        tail_reads.len(),
        1,
        "[{vector_engine}] expected exactly 1 footer tail read, got {seg_reads_graph:?}"
    );
    let data_reads_graph: Vec<&Range<u64>> = seg_reads_graph
        .iter()
        .copied()
        .filter(|r| !(r.end == seg_size && (r.end - r.start) <= 4096))
        .collect();
    for (forbidden_name, forbidden_span) in [
        ("vec.idx", &span_prim_vec),
        ("docs_vec.bin", &span_prim_dvec),
        ("vec.title.idx", &span_title_vec),
        ("docs_vec.title.bin", &span_title_dvec),
        ("vec.body.idx", &span_body_vec),
        ("docs_vec.body.bin", &span_body_dvec),
        ("ft.idx", &span_ft),
    ] {
        let overlapped: u64 = data_reads_graph
            .iter()
            .map(|r| overlap_bytes(r, forbidden_span))
            .sum();
        assert_eq!(
            overlapped, 0,
            "[{vector_engine}] cold expand_graph data Range read downloaded {overlapped} bytes of forbidden entry '{forbidden_name}' ({forbidden_span:?}); data_reads={data_reads_graph:?}"
        );
    }
    let total_graph_bytes: u64 = seg_reads_graph.iter().map(|r| r.end - r.start).sum();
    assert!(
        total_graph_bytes * 20 < seg_size,
        "[{vector_engine}] expected >95% egress savings on cold expand_graph, downloaded {total_graph_bytes} / {seg_size} bytes"
    );
    let seg_dir_graph = root
        .path()
        .join("cache_cold_graph")
        .join("ns")
        .join(&ns)
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir_graph.join(EDGES_KCOL_FILE).exists());
    assert!(!seg_dir_graph.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_graph.join(DOCS_VEC_FILE).exists());
    assert!(!seg_dir_graph
        .join(named_vec_artifact_file("title"))
        .exists());
    assert!(!seg_dir_graph.join(named_docs_vec_file("title")).exists());
    assert!(!seg_dir_graph.join(named_vec_artifact_file("body")).exists());
    assert!(!seg_dir_graph.join(named_docs_vec_file("body")).exists());
    assert!(!seg_dir_graph.join(FT_ARTIFACT_FILE).exists());
}

#[tokio::test]
async fn test_named_multivector_strict_zero_byte_range_isolation_flat_sq8() {
    assert_strict_zero_byte_range_isolation_for_engine("flat-sq8-v1").await;
}

#[tokio::test]
async fn test_named_multivector_strict_zero_byte_range_isolation_ivf_rabitq() {
    assert_strict_zero_byte_range_isolation_for_engine("ivf-rabitq-v1").await;
}

#[tokio::test]
async fn lazy_reranking_uses_only_the_requested_vector_space() -> kallima_core::Result<()> {
    let root = tempdir()?;
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let open = |cache: &str| {
        let mut cfg = EngineConfig {
            default_vector_engine: "ivf-rabitq-v1".into(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache);
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone())
    };
    let writer = open("writer")?;
    for (ns, dim) in [("opposite", 64), ("other_dim", 32), ("no_primary", 0)] {
        let docs = (0..512)
            .map(|i| {
                let title = make_unit_vec(i, 64);
                let vector = match dim {
                    0 => None,
                    64 => Some(title.iter().map(|x| -x).collect()),
                    _ => Some(make_unit_vec(i, dim)),
                };
                UpsertDoc {
                    id: i.to_string(),
                    vector,
                    named_vectors: BTreeMap::from([("title".into(), title)]),
                    attributes: BTreeMap::from([("rank".into(), AttrValue::I64(i as i64))]),
                    ..Default::default()
                }
            })
            .collect();
        writer.upsert(ns, docs).await?;
        writer.compact(ns).await?;
        for preload in [false, true] {
            let reader = open(&format!("{ns}-{preload}"))?;
            if preload {
                reader
                    .get(ns, &["0".into()], true, ConsistencyLevel::Strong)
                    .await?;
                reader.unload_all_hot_namespaces();
            }
            // Cover both the partition rerank path and direct lookup for selective predicates.
            for filter in [
                None,
                Some(Filter::Eq {
                    field: "rank".into(),
                    value: AttrValue::I64(0),
                }),
            ] {
                let result = reader
                    .query(
                        ns,
                        QueryRequest {
                            multi_vectors: vec![NamedVectorQuery::new(
                                "title",
                                make_unit_vec(0, 64),
                            )],
                            top_k: 3,
                            filter,
                            rerank_exact: true,
                            ..Default::default()
                        },
                    )
                    .await?;
                assert_eq!(
                    result.results.first().map(|h| h.id.as_str()),
                    Some("0"),
                    "{ns}, preload={preload}"
                );
                assert!(result.results[0].score > 0.999, "{ns}, preload={preload}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn graph_limits_apply_only_to_eligible_evidence() -> kallima_core::Result<()> {
    let db = KallimaEngine::open_in_memory()?;
    let docs = ["gone", "hidden", "visible"].map(|id| UpsertDoc {
        id: id.into(),
        text: Some(id.into()),
        attributes: BTreeMap::from([("show".into(), AttrValue::Bool(id == "visible"))]),
        ..Default::default()
    });
    db.upsert("ns", docs.into()).await?;
    let edges = [("gone", 3.), ("hidden", 2.), ("visible", 1.)].map(|(id, weight)| UpsertEdge {
        id: format!("edge-{id}"),
        src: "root".into(),
        dst: id.into(),
        doc_id: Some(id.into()),
        rel: "link".into(),
        weight,
        ..Default::default()
    });
    db.upsert_edges("ns", edges.into()).await?;
    db.delete("ns", vec!["gone".into()]).await?;
    let options = GraphQueryOptions {
        seed_entities: vec!["root".into()],
        max_expanded_docs: 1,
        ..Default::default()
    };
    for compacted in [false, true] {
        if compacted {
            db.compact("ns").await?;
        }
        let expanded = db
            .expand_graph(
                "ns",
                GraphExpandRequest {
                    options: options.clone(),
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(expanded.doc_hits.len(), 1);
        assert_eq!(expanded.doc_hits[0].doc_id, "hidden");
        let hits = db
            .query(
                "ns",
                QueryRequest {
                    graph: Some(options.clone()),
                    filter: Some(Filter::Eq {
                        field: "show".into(),
                        value: AttrValue::Bool(true),
                    }),
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(hits.results.len(), 1);
        assert_eq!(hits.results[0].id, "visible");
    }
    Ok(())
}

#[tokio::test]
async fn point_reads_sparse_raw_rows_on_tiny_segments() -> kallima_core::Result<()> {
    use kallima_core::storage::kseg::{EntryEncoding, DOCS_VEC_HEADER_SIZE};

    let root = tempdir()?;
    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let open = |cache: &str| {
        let mut cfg = EngineConfig {
            default_vector_engine: "ivf-rabitq-v1".into(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache);
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone())
    };
    let ns = "sparse_point";
    let docs: Vec<_> = (0..16)
        .map(|i| {
            let mut doc = UpsertDoc {
                id: format!("d{i:02}"),
                text: Some("item".into()),
                ..Default::default()
            };
            if !matches!(i, 1 | 5 | 8) {
                let mut v = make_unit_vec(i, 32);
                v[0] = -0.0;
                doc.vector = Some(v);
            }
            if !matches!(i, 1 | 2 | 10) {
                doc.named_vectors
                    .insert("title".into(), make_unit_vec(i + 100, 16));
            }
            doc
        })
        .collect();
    let writer = open("writer")?;
    writer.upsert(ns, docs.clone()).await?;
    let report = writer.compact_full(ns).await?;
    assert!(report.performed && report.segment_size_bytes < 64 * 1024);
    drop(writer);
    let manifest = load_latest_manifest(&storage, ns).await?.unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let seg = &manifest.segments[0].seg_id;
    let key = storage.segment_key(ns, seg);
    let footer = read_kseg_v2_footer(&storage, ns, seg).await;

    let reader = open("reader")?;
    let order = [7, 3, 1, 4, 7, 2, 8];
    let ids = order.map(|i: usize| docs[i].id.clone());
    let get = || reader.get(ns, &ids, true, ConsistencyLevel::Strong);
    store.clear_reads();
    let hits = get().await?;
    assert_eq!(hits.len(), order.len());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (hit, i) in hits.iter().zip(order) {
        let want = &docs[i];
        assert_eq!(hit.id, want.id);
        assert_eq!(
            hit.vector.as_deref().map(bits),
            want.vector.as_deref().map(bits)
        );
        assert_eq!(hit.named_vectors.len(), want.named_vectors.len());
        assert_eq!(
            hit.named_vectors.get("title").map(|v| bits(v)),
            want.named_vectors.get("title").map(|v| bits(v))
        );
    }
    let reads = store.snapshot_reads();
    let ranges = |span: Range<u64>| {
        let mut spans: Vec<_> = reads
            .iter()
            .filter(|r| r.path == key.as_ref() && overlap_bytes(&r.range, &span) > 0)
            .map(|r| r.range.start.max(span.start)..r.range.end.min(span.end))
            .collect();
        spans.sort_by_key(|r| r.start);
        spans
    };
    for name in [VEC_ARTIFACT_FILE, "vec.title.idx", FT_ARTIFACT_FILE] {
        let e = footer.entry(name).unwrap();
        assert!(ranges(e.offset..e.end()).is_empty(), "{name}");
    }
    // Physical slots, not document ordinals. Only adjacent hits share a request.
    for (name, width, ends) in [
        (DOCS_VEC_FILE, 128, [1, 4, 5, 6]),
        ("docs_vec.title.bin", 64, [1, 3, 5, 7]),
    ] {
        let e = footer.entry(name).unwrap();
        assert_eq!(e.encoding, EntryEncoding::Raw);
        let base = e.offset + DOCS_VEC_HEADER_SIZE as u64 + 16 * 4;
        let [a, b, c, d] = ends.map(|slot: u64| base + slot * width);
        assert_eq!(ranges(base..e.end()), [a..b, c..d], "{name}");
    }
    store.clear_reads();
    assert_eq!(get().await?, hits);
    assert!(!store
        .snapshot_reads()
        .iter()
        .any(|r| r.path == key.as_ref()));

    // Reopen partial KSG2 without its directory. A locally complete
    // docs.kcol does not mean that its vector columns are present.
    let directory = root
        .path()
        .join("reader/ns")
        .join(ns)
        .join(format!("seg_{seg}"))
        .join(kallima_core::storage::kseg::KSEG_V2_FOOTER_CACHE_FILE);
    std::fs::remove_file(&directory)?;
    let reopened = open("reader")?;
    assert_eq!(
        reopened
            .get(ns, &ids, true, ConsistencyLevel::Strong)
            .await?,
        hits
    );
    assert!(directory.exists());
    // Old packers could infer a primary dimension without storing it.
    let mut local_footer = footer.clone();
    local_footer.meta.vector_dim = None;
    std::fs::write(&directory, serde_json::to_vec(&local_footer).unwrap())?;
    let legacy = open("reader")?;
    assert_eq!(
        legacy.get(ns, &ids, true, ConsistencyLevel::Strong).await?,
        hits
    );

    // A malformed uncached row must not poison subsequent reads of the same slot.
    let original = storage.get_bytes(&key).await?.unwrap();
    let slots = footer.entry(DOCS_VEC_FILE).unwrap().offset as usize + DOCS_VEC_HEADER_SIZE;
    // A dense slot number may be in bounds yet illegally shared by two hits.
    let test_ids = [docs[0].id.clone(), docs[2].id.clone()];
    for (case, bad_slot) in [-2i32, 13, 0].into_iter().enumerate() {
        let mut broken = original.to_vec();
        broken[slots + 8..slots + 12].copy_from_slice(&bad_slot.to_le_bytes());
        storage.put_overwrite(&key, broken.into()).await?;
        let fresh = open(&format!("bad-slot-{case}"))?;
        assert!(matches!(
            fresh
                .get(ns, &test_ids, true, ConsistencyLevel::Strong)
                .await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    // A valid permutation is resolved via actual slots, not physical ordinals.
    let mut permuted = original.to_vec();
    permuted[slots..slots + 4].copy_from_slice(&1i32.to_le_bytes());
    permuted[slots + 8..slots + 12].copy_from_slice(&0i32.to_le_bytes());
    storage.put_overwrite(&key, permuted.into()).await?;
    let swapped = open("permuted")?
        .get(ns, &test_ids, true, ConsistencyLevel::Strong)
        .await?;
    assert_eq!(swapped[0].vector, docs[2].vector);
    assert_eq!(swapped[1].vector, docs[0].vector);

    let mut corrupt = original.to_vec();
    let last = footer.entry(DOCS_VEC_FILE).unwrap().end() as usize - 128;
    corrupt[last..last + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    storage.put_overwrite(&key, corrupt.into()).await?;
    let last_id = [docs[15].id.clone()];
    let fetch = || reader.get(ns, &last_id, true, ConsistencyLevel::Strong);
    assert!(matches!(
        fetch().await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    storage.put_overwrite(&key, original).await?;
    assert_eq!(fetch().await?[0].vector, docs[15].vector);
    Ok(())
}
