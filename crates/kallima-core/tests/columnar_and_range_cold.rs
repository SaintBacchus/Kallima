use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::Arc;

use bytes::Bytes;
use kallima_core::clock::ManualClock;
use kallima_core::config::{EngineConfig, StorageConfig};
use kallima_core::engine::{
    AggregateRequest, ConsistencyLevel, KallimaEngine, QueryRequest, ScanRequest, UpsertDoc,
};
use kallima_core::index::default_registry;
use kallima_core::index::spi::BuildBudget;
use kallima_core::simd::{dot_f32, norm_sq_f32};
use kallima_core::storage::kseg::{
    pack_kseg_v1_legacy, parse_kseg_v2_trailer, SegmentMeta, DOCS_KCOL_FILE, DOCS_VEC_FILE,
    FT_ARTIFACT_FILE, VEC_ARTIFACT_FILE,
};
use kallima_core::storage::manifest::{
    create_initial_manifest, load_latest_manifest, Manifest, SegmentRef,
};
use kallima_core::storage::StorageClient;
use kallima_core::types::{
    AttrValue, DistanceMetric, Document, Filter, PatchDoc, PatchTtl, VectorRecord,
};
use tempfile::tempdir;

fn make_unit_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    for _ in 0..dim {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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

#[tokio::test]
async fn test_kseg_v2_http_range_partial_cold_queries_cut_egress_over_90_percent() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let dim = 512usize;
    let total_docs = 500usize;

    let open_engine = |cache_sub: &str| {
        let mut cfg = EngineConfig::default();
        cfg.storage = StorageConfig::Local {
            local_root: store_dir.clone(),
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 999;
        cfg.compaction.gc_grace_period_secs = 0;
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
    };

    // 1. Build a realistic vector-heavy `.kseg v2` (> 1 MiB) with 500 x 512d docs + rich attributes + TTL
    let cats = ["infra", "memory", "agent", "storage", "query"];
    let tag_pool = ["rust", "s3", "oss", "kcol", "simd", "vip"];
    let mut docs = Vec::with_capacity(total_docs);
    let mut vec_by_id: HashMap<String, Vec<f32>> = HashMap::new();
    for i in 0..total_docs {
        let v = make_unit_vec(i + 7, dim);
        let id = format!("doc_{i:04}");
        vec_by_id.insert(id.clone(), v.clone());
        let mut attrs = BTreeMap::new();
        attrs.insert("category".into(), AttrValue::String(cats[i % cats.len()].into()));
        attrs.insert("priority".into(), AttrValue::I64((i % 50) as i64));
        attrs.insert("score".into(), AttrValue::F64((i % 20) as f64 * 0.5));
        attrs.insert("verified".into(), AttrValue::Bool(i % 2 == 0));
        attrs.insert(
            "tags".into(),
            AttrValue::StringList(vec![
                tag_pool[i % tag_pool.len()].into(),
                tag_pool[(i * 3 + 1) % tag_pool.len()].into(),
            ]),
        );
        docs.push(UpsertDoc {
            id,
            text: Some(if i % 10 == 0 {
                format!("kubernetes cluster autoscaler incident #{i} 内存冷热分离")
            } else {
                format!("agent long-term memory entry #{i} object storage serverless")
            }),
            vector: Some(v),
            attributes: attrs,
            created_at_ms: None,
            ttl_secs: if i < 20 { Some(5) } else { None },
        });
    }

    let writer = open_engine("cache_writer");
    writer.upsert("range_ns", docs).await.unwrap();
    let rep = writer.compact("range_ns").await.unwrap();
    assert!(rep.performed);
    let seg_size_bytes = rep.segment_size_bytes;
    assert!(
        seg_size_bytes > 800 * 1024,
        "expected > 800 KiB vector-heavy .kseg v2, got {seg_size_bytes} bytes"
    );

    // Fetch seg_id from manifest to inspect local partial cache dirs directly
    let raw_storage = StorageClient::from_config(&StorageConfig::Local {
        local_root: store_dir.clone(),
    })
    .unwrap();
    let manifest = load_latest_manifest(&raw_storage, "range_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let seg_id = manifest.segments[0].seg_id.clone();

    // Advance clock past TTL of first 20 docs (480 live docs remain)
    clock.advance_ms(10_000);
    drop(writer);

    // =========================================================================
    // Cold Instance A: count + aggregate + projected scan + get(no vec) -> ONLY `docs.kcol`!
    // =========================================================================
    let eng_a = open_engine("cache_cold_a");
    let cnt_all = eng_a
        .count("range_ns", None, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(cnt_all, 480);

    let cnt_flt = eng_a
        .count(
            "range_ns",
            Some(Filter::And(vec![
                Filter::Eq {
                    field: "category".into(),
                    value: AttrValue::String("infra".into()),
                },
                Filter::Gte {
                    field: "priority".into(),
                    value: AttrValue::I64(25),
                },
                Filter::Contains {
                    field: "tags".into(),
                    value: "vip".into(),
                },
            ])),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert!(cnt_flt > 0 && cnt_flt < 480);

    let agg_cat = eng_a
        .aggregate(
            "range_ns",
            AggregateRequest {
                group_by: vec!["category".into()],
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(agg_cat.total_matched, 480);
    assert_eq!(agg_cat.groups.len(), 5);
    assert_eq!(
        agg_cat.groups.iter().map(|g| g.count).sum::<usize>(),
        480
    );

    let agg_tags = eng_a
        .aggregate(
            "range_ns",
            AggregateRequest {
                group_by: vec!["tags".into()],
                unwind_list: true,
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(agg_tags.total_matched, 480);
    assert_eq!(agg_tags.groups.len(), 6);

    let scan_resp = eng_a
        .scan(
            "range_ns",
            ScanRequest {
                filter: Some(Filter::Eq {
                    field: "verified".into(),
                    value: AttrValue::Bool(true),
                }),
                limit: 15,
                include_text: false,
                include_vectors: false,
                include_attributes: true,
                attribute_projection: Some(vec!["category".into(), "priority".into()]),
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(scan_resp.documents.len(), 15);
    for d in &scan_resp.documents {
        assert!(d.text.is_none());
        assert!(d.vector.is_none());
        assert_eq!(d.attributes.len(), 2);
        assert!(d.attributes.contains_key("category"));
        assert!(d.attributes.contains_key("priority"));
    }

    let got_docs = eng_a
        .get("range_ns", &["doc_0025".into()], false, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(got_docs.len(), 1);
    assert!(got_docs[0].vector.is_none());

    let m_a = eng_a.metrics().storage;
    let pct_a = (m_a.bytes_downloaded as f64 / seg_size_bytes as f64) * 100.0;
    eprintln!(
        "[Cold DOCS_ONLY] seg={} KiB, downloaded={} KiB ({pct_a:.2}%), range_gets={}",
        seg_size_bytes / 1024,
        m_a.bytes_downloaded / 1024,
        m_a.range_gets
    );
    assert!(m_a.range_gets >= 2, "expected HTTP Range reads for footer + docs.kcol");
    assert!(
        m_a.bytes_downloaded * 15 < seg_size_bytes,
        "expected > 93% egress reduction on cold DOCS_ONLY, downloaded {} / {} bytes",
        m_a.bytes_downloaded,
        seg_size_bytes
    );
    let seg_dir_a = root
        .path()
        .join("cache_cold_a")
        .join("ns")
        .join("range_ns")
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir_a.join(DOCS_KCOL_FILE).exists());
    assert!(!seg_dir_a.join(FT_ARTIFACT_FILE).exists());
    assert!(!seg_dir_a.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_a.join(DOCS_VEC_FILE).exists());

    // Progressive lazy upgrade on the SAME Hot instance A:
    // Step 1: BM25 -> fetches ONLY `ft.idx` via Range!
    let bm25_up = eng_a
        .query(
            "range_ns",
            QueryRequest {
                text: Some("kubernetes".into()),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(bm25_up.results.len(), 5);
    assert!(seg_dir_a.join(FT_ARTIFACT_FILE).exists());
    assert!(!seg_dir_a.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_a.join(DOCS_VEC_FILE).exists());

    // Step 2: Vector (rerank_exact=false) -> fetches ONLY `vec.idx` via Range!
    let q_vec = vec_by_id["doc_0042"].clone();
    let vec_q_up = eng_a
        .query(
            "range_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                top_k: 5,
                rerank_exact: false,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(vec_q_up.results[0].id, "doc_0042");
    assert!(seg_dir_a.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_a.join(DOCS_VEC_FILE).exists());

    // Step 3: Vector (rerank_exact=true) -> fetches `docs_vec.bin` via Range & gives exact f32 score!
    let vec_ex_up = eng_a
        .query(
            "range_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                top_k: 5,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert!(seg_dir_a.join(DOCS_VEC_FILE).exists());
    assert_eq!(vec_ex_up.results[0].id, "doc_0042");
    let exact_top = dot_f32(&q_vec, &vec_by_id["doc_0042"]);
    assert!((vec_ex_up.results[0].vector_score.unwrap() - exact_top).abs() < 1e-5);

    // =========================================================================
    // Cold Instance B: pure BM25 cold query -> coalesced Range GET (footer + docs.kcol+ft.idx)!
    // =========================================================================
    let eng_b = open_engine("cache_cold_b");
    let bm25_cold = eng_b
        .query(
            "range_ns",
            QueryRequest {
                text: Some("kubernetes 内存冷热分离".into()),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(bm25_cold.results.len(), 5);
    let m_b = eng_b.metrics().storage;
    let pct_b = (m_b.bytes_downloaded as f64 / seg_size_bytes as f64) * 100.0;
    eprintln!(
        "[Cold BM25] seg={} KiB, downloaded={} KiB ({pct_b:.2}%), range_gets={}",
        seg_size_bytes / 1024,
        m_b.bytes_downloaded / 1024,
        m_b.range_gets
    );
    assert_eq!(
        m_b.range_gets, 2,
        "expected 2 Range GETs (tail footer + single coalesced docs.kcol+ft.idx range)"
    );
    assert!(m_b.bytes_downloaded * 5 < seg_size_bytes);
    let seg_dir_b = root
        .path()
        .join("cache_cold_b")
        .join("ns")
        .join("range_ns")
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir_b.join(DOCS_KCOL_FILE).exists());
    assert!(seg_dir_b.join(FT_ARTIFACT_FILE).exists());
    assert!(!seg_dir_b.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_b.join(DOCS_VEC_FILE).exists());

    // =========================================================================
    // Cold Instance C: filtered vector (rerank_exact=false) -> skips ft.idx AND docs_vec.bin!
    // =========================================================================
    let eng_c = open_engine("cache_cold_c");
    let vec_cold = eng_c
        .query(
            "range_ns",
            QueryRequest {
                vector: Some(q_vec.clone()),
                filter: Some(Filter::And(vec![
                    Filter::Eq {
                        field: "category".into(),
                        value: AttrValue::String(cats[42 % cats.len()].into()),
                    },
                    Filter::Gte {
                        field: "priority".into(),
                        value: AttrValue::I64(40),
                    },
                ])),
                top_k: 5,
                rerank_exact: false,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert!(!vec_cold.results.is_empty());
    assert_eq!(vec_cold.results[0].id, "doc_0042");
    let m_c = eng_c.metrics().storage;
    let pct_c = (m_c.bytes_downloaded as f64 / seg_size_bytes as f64) * 100.0;
    eprintln!(
        "[Cold VecQuant+Filter] seg={} KiB, downloaded={} KiB ({pct_c:.2}%), range_gets={}",
        seg_size_bytes / 1024,
        m_c.bytes_downloaded / 1024,
        m_c.range_gets
    );
    assert!(m_c.bytes_downloaded * 3 < seg_size_bytes);
    let seg_dir_c = root
        .path()
        .join("cache_cold_c")
        .join("ns")
        .join("range_ns")
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir_c.join(DOCS_KCOL_FILE).exists());
    assert!(seg_dir_c.join(VEC_ARTIFACT_FILE).exists());
    assert!(!seg_dir_c.join(FT_ARTIFACT_FILE).exists());
    assert!(!seg_dir_c.join(DOCS_VEC_FILE).exists());

    // =========================================================================
    // Cold Instance D: cold upsert + L0 tiered compaction -> untouched S_0 NEVER downloads docs_vec.bin!
    // =========================================================================
    let eng_d = open_engine("cache_cold_d");
    eng_d
        .upsert(
            "range_ns",
            vec![UpsertDoc {
                id: "doc_new_l0".into(),
                text: Some("brand new l0 document".into()),
                vector: Some(make_unit_vec(9999, dim)),
                attributes: BTreeMap::from([("category".into(), AttrValue::String("infra".into()))]),
                created_at_ms: None,
                ttl_secs: None,
            }],
        )
        .await
        .unwrap();
    let rep_l0 = eng_d.compact("range_ns").await.unwrap();
    assert!(rep_l0.performed);
    assert_eq!(rep_l0.segments_after, 2);
    assert_eq!(rep_l0.merged_segments, 0);
    let m_d = eng_d.metrics().storage;
    eprintln!(
        "[Cold L0 Compact] S_0={} KiB, total downloaded={} KiB",
        seg_size_bytes / 1024,
        m_d.bytes_downloaded / 1024
    );
    assert!(m_d.bytes_downloaded * 10 < seg_size_bytes);
    let seg_dir_d = root
        .path()
        .join("cache_cold_d")
        .join("ns")
        .join("range_ns")
        .join(format!("seg_{seg_id}"));
    assert!(!seg_dir_d.join(DOCS_VEC_FILE).exists());

    // =========================================================================
    // Cold Instance E: uncompacted WalOp::Patch on S_0 preserves lossless 512d vector!
    // =========================================================================
    let eng_patcher = open_engine("cache_patcher");
    eng_patcher
        .patch(
            "range_ns",
            vec![PatchDoc {
                id: "doc_0042".into(),
                text: None,
                set_attributes: BTreeMap::from([("patched".into(), AttrValue::Bool(true))]),
                unset_attributes: Vec::new(),
                ttl: PatchTtl::Keep,
            }],
        )
        .await
        .unwrap();
    drop(eng_patcher);

    let eng_e = open_engine("cache_cold_e");
    // Even if first operation on cold instance is `count` (DOCS_ONLY), `WalOp::Patch` replay must
    // preserve `doc_0042`'s original 512d vector!
    let c_e = eng_e
        .count(
            "range_ns",
            Some(Filter::Eq {
                field: "patched".into(),
                value: AttrValue::Bool(true),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(c_e, 1);
    let fetched = eng_e
        .get("range_ns", &["doc_0042".into()], true, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(fetched.len(), 1);
    assert_eq!(fetched[0].vector.as_ref().unwrap(), &vec_by_id["doc_0042"]);
}

#[tokio::test]
async fn test_legacy_kseg_v1_backward_compatibility_and_zero_downtime_v2_upgrade() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let storage = Arc::new(
        StorageClient::from_config(&StorageConfig::Local {
            local_root: store_dir.clone(),
        })
        .unwrap(),
    );

    // 1. Construct a genuine legacy `.kseg v1` (`tar.zst` with `docs.jsonl` + `docs_vec.bin`, NO `KSG2`!)
    let dim = 256usize;
    let mut docs = Vec::new();
    let mut vec_records = Vec::new();
    for i in 0..120usize {
        let v = make_unit_vec(i + 1, dim);
        let id = format!("leg_{i:03}");
        vec_records.push(VectorRecord {
            doc_id: id.clone(),
            vector: v.clone(),
        });
        docs.push(Document {
            id,
            text: Some(format!("legacy v1 document #{i} 历史段向后兼容")),
            vector: Some(v),
            attributes: BTreeMap::from([
                (
                    "group".into(),
                    AttrValue::String(if i % 2 == 0 { "g0" } else { "g1" }.into()),
                ),
                ("rank".into(), AttrValue::I64(i as i64)),
            ]),
            created_at_ms: 1_700_000_000_000,
            updated_at_ms: 1_700_000_000_000,
            expires_at_ms: None,
        });
    }

    let reg = default_registry();
    let build_tmp = tempdir().unwrap();
    let ft_path = build_tmp.path().join("ft.idx");
    let vec_path = build_tmp.path().join("vec.idx");
    let kseg_v1_path = build_tmp.path().join("legacy_seg.kseg");
    let budget = BuildBudget::default();
    reg.get_fulltext("tantivy-split-v1")
        .unwrap()
        .build(&docs, &ft_path, &budget)
        .unwrap();
    reg.get_vector("flat-sq8-v1")
        .unwrap()
        .build(&vec_records, dim, DistanceMetric::Cosine, &vec_path, &budget)
        .unwrap();

    let seg_id = "SEG_LEGACY_V1";
    let meta = SegmentMeta {
        schema_version: 1,
        seg_id: seg_id.into(),
        fulltext_engine: "tantivy-split-v1".into(),
        vector_engine: "flat-sq8-v1".into(),
        doc_count: docs.len(),
        vector_count: docs.len(),
        vector_dim: Some(dim),
        distance_metric: DistanceMetric::Cosine,
        wal_seq: 1,
        built_at_ms: 1_700_000_000_000,
    };
    let v1_len =
        pack_kseg_v1_legacy(&meta, &docs, Some(&ft_path), Some(&vec_path), &kseg_v1_path).unwrap();
    let v1_bytes = fs::read(&kseg_v1_path).unwrap();
    assert!(parse_kseg_v2_trailer(&v1_bytes).is_none());

    storage
        .put_overwrite(&storage.segment_key("legacy_ns", seg_id), Bytes::from(v1_bytes))
        .await
        .unwrap();
    let mut manifest = Manifest::new_empty("legacy_ns", 1_700_000_000_000);
    manifest.epoch = 0;
    manifest.compacted_wal_seq = 1;
    manifest.vector_dim = Some(dim);
    manifest.segments.push(SegmentRef {
        seg_id: seg_id.into(),
        fulltext_engine: "tantivy-split-v1".into(),
        vector_engine: "flat-sq8-v1".into(),
        size_bytes: v1_len,
        doc_count: docs.len(),
        level: 1,
        del_gen: 0,
        deleted_count: 0,
    });
    create_initial_manifest(&storage, "legacy_ns", &manifest)
        .await
        .unwrap();

    // 2. Open fresh KallimaEngine cold against the legacy `.kseg v1` -> all reads work seamlessly!
    let open_eng = |cache_sub: &str| {
        let mut cfg = EngineConfig::default();
        cfg.storage = StorageConfig::Local {
            local_root: store_dir.clone(),
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.gc_grace_period_secs = 0;
        KallimaEngine::open(cfg).unwrap()
    };

    let eng1 = open_eng("cache_v1");
    assert_eq!(
        eng1.count("legacy_ns", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        120
    );
    let agg = eng1
        .aggregate(
            "legacy_ns",
            AggregateRequest {
                group_by: vec!["group".into()],
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(agg.total_matched, 120);
    assert_eq!(agg.groups.len(), 2);

    let q_res = eng1
        .query(
            "legacy_ns",
            QueryRequest {
                text: Some("历史段向后兼容".into()),
                vector: Some(docs[10].vector.clone().unwrap()),
                top_k: 5,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q_res.results[0].id, "leg_010");

    // 3. Upsert 1 doc + compact_full -> transparently upgrades to `.kseg v2` (`KSG2` + `docs.kcol`)!
    eng1.upsert(
        "legacy_ns",
        vec![UpsertDoc {
            id: "leg_120".into(),
            text: Some("upgraded v2 trigger".into()),
            vector: Some(make_unit_vec(999, dim)),
            attributes: BTreeMap::from([("group".into(), AttrValue::String("g0".into()))]),
            created_at_ms: None,
            ttl_secs: None,
        }],
    )
    .await
    .unwrap();
    let upg = eng1.compact_full("legacy_ns").await.unwrap();
    assert!(upg.performed);
    assert_eq!(upg.live_docs, 121);
    drop(eng1);

    // 4. Verify the new segment is `.kseg v2` and cold `count` now uses partial HTTP Range!
    let eng2 = open_eng("cache_v2_cold");
    assert_eq!(
        eng2.count("legacy_ns", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        121
    );
    let m2 = eng2.metrics().storage;
    assert!(m2.range_gets >= 2);
    assert!(m2.bytes_downloaded * 5 < upg.segment_size_bytes);
}
