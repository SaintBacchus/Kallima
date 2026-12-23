use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use kallima_core::clock::{Clock, ManualClock, SystemClock};
use kallima_core::index::default_registry;
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateRequest, AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, Document,
    EngineConfig, Filter, KallimaEngine, PatchDoc, PatchTtl, QueryRequest, ScanRequest,
    StorageConfig, UpsertDoc,
};

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn make_vec(rng: &mut Rng64, dim: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32_signed()).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-5 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        v[0] = 1.0;
    }
    v
}

async fn assert_namespaces_equivalent(
    eng_a: &KallimaEngine,
    ns_a: &str,
    eng_b: &KallimaEngine,
    ns_b: &str,
    probe_vec: &[f32],
) {
    // 1. Total live count & filtered counts
    let total_a = eng_a
        .count(ns_a, None, ConsistencyLevel::Strong)
        .await
        .unwrap();
    let total_b = eng_b
        .count(ns_b, None, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(
        total_a, total_b,
        "total count mismatch between {ns_a} and {ns_b}"
    );

    let filters = [
        Filter::Eq {
            field: "category".into(),
            value: AttrValue::String("cat_0".into()),
        },
        Filter::Eq {
            field: "category".into(),
            value: AttrValue::String("updated_cat".into()),
        },
        Filter::ContainsAny {
            field: "tags".into(),
            values: vec!["tag_hot".into(), "tag_patched".into()],
        },
        Filter::Gt {
            field: "priority".into(),
            value: AttrValue::I64(50),
        },
    ];

    for f in &filters {
        let ca = eng_a
            .count(ns_a, Some(f.clone()), ConsistencyLevel::Strong)
            .await
            .unwrap();
        let cb = eng_b
            .count(ns_b, Some(f.clone()), ConsistencyLevel::Strong)
            .await
            .unwrap();
        assert_eq!(ca, cb, "filtered count mismatch for {f:?}");
    }

    // 2. Grouped aggregations (scalar + unwound StringList tags)
    for (gb, unwind) in [
        (vec!["category".to_string()], false),
        (vec!["tags".to_string()], true),
    ] {
        let agg_a = eng_a
            .aggregate(
                ns_a,
                AggregateRequest {
                    filter: None,
                    group_by: gb.clone(),
                    unwind_list: unwind,
                    limit: 50,
                    consistency: ConsistencyLevel::Strong,
                    as_of: None,
                    ..AggregateRequest::default()
                },
            )
            .await
            .unwrap();
        let agg_b = eng_b
            .aggregate(
                ns_b,
                AggregateRequest {
                    filter: None,
                    group_by: gb.clone(),
                    unwind_list: unwind,
                    limit: 50,
                    consistency: ConsistencyLevel::Strong,
                    as_of: None,
                    ..AggregateRequest::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(agg_a.total_matched, agg_b.total_matched);
        assert_eq!(agg_a.groups, agg_b.groups, "aggregate mismatch for {gb:?}");
    }

    // 3. Full keyset scan including lossless f32 vectors!
    let mut all_a: Vec<Document> = Vec::new();
    let mut cur = None;
    loop {
        let page = eng_a
            .scan(
                ns_a,
                ScanRequest {
                    after_id: cur,
                    limit: 257,
                    include_text: true,
                    include_vectors: true,
                    include_attributes: true,
                    ..ScanRequest::default()
                },
            )
            .await
            .unwrap();
        cur = page.next_cursor;
        all_a.extend(page.documents);
        if cur.is_none() {
            break;
        }
    }

    let mut all_b: Vec<Document> = Vec::new();
    let mut cur_b = None;
    loop {
        let page = eng_b
            .scan(
                ns_b,
                ScanRequest {
                    after_id: cur_b,
                    limit: 500,
                    include_text: true,
                    include_vectors: true,
                    include_attributes: true,
                    ..ScanRequest::default()
                },
            )
            .await
            .unwrap();
        cur_b = page.next_cursor;
        all_b.extend(page.documents);
        if cur_b.is_none() {
            break;
        }
    }
    assert_eq!(
        all_a, all_b,
        "full lossless scan mismatch between {ns_a} and {ns_b}"
    );

    // 4. Stale ghost-text & ghost-filter rejection + Vector/Hybrid search checks
    for q_text in [
        "legacy_ghost_token",
        "omega_updated_token",
        "patched_memory_token",
    ] {
        let qa = eng_a
            .query(
                ns_a,
                QueryRequest {
                    text: Some(q_text.into()),
                    top_k: 50,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
        let qb = eng_b
            .query(
                ns_b,
                QueryRequest {
                    text: Some(q_text.into()),
                    top_k: 50,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
        let mut ids_a: Vec<String> = qa.results.into_iter().map(|r| r.id).collect();
        let mut ids_b: Vec<String> = qb.results.into_iter().map(|r| r.id).collect();
        ids_a.sort();
        ids_b.sort();
        assert_eq!(ids_a, ids_b, "BM25 hit set mismatch for query '{q_text}'");
    }

    let va = eng_a
        .query(
            ns_a,
            QueryRequest {
                vector: Some(probe_vec.to_vec()),
                top_k: 20,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let vb = eng_b
        .query(
            ns_b,
            QueryRequest {
                vector: Some(probe_vec.to_vec()),
                top_k: 20,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let vec_ids_a: Vec<String> = va.results.into_iter().map(|r| r.id).collect();
    let vec_ids_b: Vec<String> = vb.results.into_iter().map(|r| r.id).collect();
    assert_eq!(
        vec_ids_a, vec_ids_b,
        "Vector top-20 mismatch between multi-seg and single-seg"
    );
}

#[tokio::test]
async fn test_lsm_tiered_compaction_deletion_bitmap_and_write_amplification() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_lsm = tmp.path().join("obj_lsm");
    let obj_oracle = tmp.path().join("obj_oracle");
    let clock = Arc::new(ManualClock::new(1_798_000_000_000));

    let make_engine = |obj_root: &std::path::Path, cache_name: &str| {
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: obj_root.to_path_buf(),
            },
            cache: CacheConfig {
                dir: tmp.path().join(cache_name),
                max_disk_bytes: 256 * 1024 * 1024,
                max_hot_namespaces: 16,
                idle_unload_secs: 0,
                eventual_window_ms: 0,
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                concurrency: 1,
                writer_memory_bytes: 15 * 1024 * 1024,
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                gc_grace_period_secs: 0,
                max_segments: 4,
                tier_size_ratio: 4,
            },
            default_fulltext_engine: "tantivy-split-v1".into(),
            default_vector_engine: "flat-sq8-v1".into(),
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        (
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store.clone())
                .unwrap(),
            store,
        )
    };

    let (lsm_eng, lsm_store) = make_engine(&obj_lsm, "cache_lsm");
    let (oracle_eng, _) = make_engine(&obj_oracle, "cache_oracle");

    // 1. Seed 2,000 base documents (64d) in 4 streaming batches of 500 docs (2C2G friendly).
    let mut rng = Rng64::new(0x51CE_0002);
    let probe_vec = make_vec(&mut rng, 64);
    let mut saved_vecs: BTreeMap<String, Vec<f32>> = BTreeMap::new();

    for chunk in 0..4usize {
        let mut batch = Vec::with_capacity(500);
        for offset in 0..500usize {
            let i = chunk * 500 + offset;
            let id = format!("doc_{i:04}");
            let v = make_vec(&mut rng, 64);
            if i < 40 {
                saved_vecs.insert(id.clone(), v.clone());
            }
            let text = if i < 8 {
                format!("base memory {i} legacy_ghost_token 枯叶蝶记忆片段")
            } else {
                format!("base memory {i} standard_corpus_token 架构索引段落")
            };
            let attrs = BTreeMap::from([
                (
                    "category".into(),
                    AttrValue::String(format!("cat_{}", i % 5)),
                ),
                ("priority".into(), AttrValue::I64((i % 100) as i64)),
                (
                    "tags".into(),
                    AttrValue::StringList(vec![
                        format!("grp_{}", i % 7),
                        if i % 10 == 0 {
                            "tag_hot".into()
                        } else {
                            "tag_cold".into()
                        },
                    ]),
                ),
            ]);
            batch.push(UpsertDoc {
                id,
                text: Some(text),
                vector: Some(v),
                attributes: attrs,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            });
        }
        lsm_eng.upsert("lsm_ns", batch.clone()).await.unwrap();
        oracle_eng.upsert("oracle_ns", batch).await.unwrap();
    }

    let rep0 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    assert!(rep0.performed);
    assert_eq!(rep0.live_docs, 2000);
    assert_eq!(rep0.segments_after, 1);
    let base_seg_bytes = rep0.segment_size_bytes;
    assert!(base_seg_bytes > 200_000);

    let m0 = load_latest_manifest(&lsm_store, "lsm_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m0.segments.len(), 1);
    let s0_seg_id = m0.segments[0].seg_id.clone();

    let mut total_incremental_written = 0u64;

    // Round 1: Overwrite 8 base docs (eliminating `legacy_ghost_token`!) + insert 4 new docs -> L0 flush + S_0 `.del`!
    clock.advance_ms(1_000);
    let mut r1_docs = Vec::new();
    for i in 0..8usize {
        r1_docs.push(UpsertDoc {
            id: format!("doc_{i:04}"),
            text: Some(format!("updated memory {i} omega_updated_token 新版本记忆")),
            vector: Some(make_vec(&mut rng, 64)),
            attributes: BTreeMap::from([
                ("category".into(), AttrValue::String("updated_cat".into())),
                ("priority".into(), AttrValue::I64(99)),
                ("tags".into(), AttrValue::StringList(vec!["tag_hot".into()])),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        });
    }
    for i in 2000..2004usize {
        r1_docs.push(UpsertDoc {
            id: format!("doc_{i:04}"),
            text: Some(format!("fresh l0 memory {i} omega_updated_token")),
            vector: Some(make_vec(&mut rng, 64)),
            attributes: BTreeMap::from([
                ("category".into(), AttrValue::String("cat_0".into())),
                ("priority".into(), AttrValue::I64(77)),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        });
    }
    lsm_eng.upsert("lsm_ns", r1_docs.clone()).await.unwrap();
    oracle_eng.upsert("oracle_ns", r1_docs).await.unwrap();

    let rep1 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    total_incremental_written += rep1.written_bytes;

    assert_eq!(rep1.segments_before, 1);
    assert_eq!(
        rep1.segments_after, 2,
        "S_0 must NOT be rewritten; L0 S_1 must be added"
    );
    assert_eq!(rep1.merged_segments, 0);
    assert_eq!(rep1.updated_del_bitmaps, 1);
    assert_eq!(rep1.live_docs, 2004);

    let m1 = load_latest_manifest(&lsm_store, "lsm_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        m1.segments[0].seg_id, s0_seg_id,
        "S_0 seg_id must be untouched"
    );
    assert_eq!(m1.segments[0].del_gen, 1);
    assert_eq!(m1.segments[0].deleted_count, 8);
    assert_namespaces_equivalent(&lsm_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;

    // Round 2: Vector-preserving Patch on 6 docs in S_0 (2 with 10s TTL) + 2 docs in S_1!
    clock.advance_ms(1_000);
    let mut patches = Vec::new();
    for i in 10..16usize {
        patches.push(PatchDoc {
            id: format!("doc_{i:04}"),
            text: Some(format!("patched memory {i} patched_memory_token")),
            set_attributes: BTreeMap::from([
                ("category".into(), AttrValue::String("updated_cat".into())),
                (
                    "tags".into(),
                    AttrValue::StringList(vec!["tag_patched".into()]),
                ),
            ]),
            unset_attributes: Vec::new(),
            ttl: if i >= 14 {
                PatchTtl::SetSecs(10)
            } else {
                PatchTtl::Keep
            },
            ..Default::default()
        });
    }
    for i in 2000..2002usize {
        patches.push(PatchDoc {
            id: format!("doc_{i:04}"),
            text: None,
            set_attributes: BTreeMap::from([(
                "tags".into(),
                AttrValue::StringList(vec!["tag_patched".into()]),
            )]),
            unset_attributes: Vec::new(),
            ttl: PatchTtl::Keep,
            ..Default::default()
        });
    }
    lsm_eng.patch("lsm_ns", patches.clone()).await.unwrap();
    oracle_eng.patch("oracle_ns", patches).await.unwrap();

    let rep2 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    total_incremental_written += rep2.written_bytes;

    let m2 = load_latest_manifest(&lsm_store, "lsm_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        m2.segments[0].seg_id, s0_seg_id,
        "S_0 must remain untouched across patches"
    );
    assert_eq!(m2.segments[0].del_gen, 2);
    assert_eq!(m2.segments[0].deleted_count, 14);

    // Verify lossless f32 vectors were preserved for patched S_0 docs!
    let got_patched = lsm_eng
        .get(
            "lsm_ns",
            &["doc_0010".into(), "doc_0012".into()],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got_patched.len(), 2);
    assert_eq!(got_patched[0].vector.as_ref(), saved_vecs.get("doc_0010"));
    assert_eq!(got_patched[1].vector.as_ref(), saved_vecs.get("doc_0012"));
    assert_namespaces_equivalent(&lsm_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;

    // Round 3: Pure Delete Fast Path (10 docs from S_0 + 2 docs from S_1 -> ZERO `.kseg` built!)
    clock.advance_ms(1_000);
    let mut del_ids: Vec<String> = (20..30).map(|i| format!("doc_{i:04}")).collect();
    del_ids.push("doc_0000".into());
    del_ids.push("doc_2003".into());
    lsm_eng.delete("lsm_ns", del_ids.clone()).await.unwrap();
    oracle_eng.delete("oracle_ns", del_ids).await.unwrap();

    let rep3 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    total_incremental_written += rep3.written_bytes;

    assert!(rep3.performed);
    assert_eq!(
        rep3.merged_segments, 0,
        "pure delete must build 0 .kseg files"
    );
    assert_eq!(rep3.updated_del_bitmaps, 2);
    assert!(
        rep3.written_bytes < 2048,
        "pure delete written_bytes must be tiny .del sidecars (< 2 KiB), got {} B",
        rep3.written_bytes
    );
    assert_eq!(rep3.live_docs, 1992);
    assert_namespaces_equivalent(&lsm_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;

    // Round 4: Pure TTL Expiration via `.del` bitmap (advance 15s so doc_0014 & doc_0015 expire -> ZERO `.kseg` built!)
    clock.advance_ms(15_000);
    let rep4 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    total_incremental_written += rep4.written_bytes;

    assert!(rep4.performed);
    assert_eq!(rep4.ttl_purged_docs, 2);
    assert_eq!(
        rep4.merged_segments, 0,
        "pure TTL purge under 25% threshold must build 0 .kseg"
    );
    assert!(rep4.updated_del_bitmaps >= 1);
    assert!(rep4.written_bytes < 2048);
    assert_eq!(rep4.live_docs, 1990);
    assert_namespaces_equivalent(&lsm_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;

    // Round 5: Re-upsert previously `.del`-masked IDs (`doc_0020`, `doc_0021`, `doc_0014`) + 4 new docs!
    // Must NOT resurrect dead created_at_ms from masked rows in S_0!
    clock.advance_ms(5_000);
    let expected_reborn_ts = clock.now_ms();
    let mut r5_docs = Vec::new();
    for id in ["doc_0020", "doc_0021", "doc_0014", "doc_2004", "doc_2005"] {
        r5_docs.push(UpsertDoc {
            id: id.into(),
            text: Some(format!("reborn memory {id} omega_updated_token")),
            vector: Some(make_vec(&mut rng, 64)),
            attributes: BTreeMap::from([(
                "category".into(),
                AttrValue::String("reborn_cat".into()),
            )]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        });
    }
    lsm_eng.upsert("lsm_ns", r5_docs.clone()).await.unwrap();
    oracle_eng.upsert("oracle_ns", r5_docs).await.unwrap();

    let reborn_check = lsm_eng
        .get(
            "lsm_ns",
            &["doc_0020".into(), "doc_0014".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(reborn_check.len(), 2);
    assert_eq!(reborn_check[0].created_at_ms, expected_reborn_ts);
    assert_eq!(reborn_check[1].created_at_ms, expected_reborn_ts);

    let rep5 = lsm_eng.compact("lsm_ns").await.unwrap();
    oracle_eng.compact_full("oracle_ns").await.unwrap();
    total_incremental_written += rep5.written_bytes;

    let m5 = load_latest_manifest(&lsm_store, "lsm_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        m5.segments[0].seg_id, s0_seg_id,
        "S_0 must STILL be untouched after 5 incremental compaction cycles"
    );
    assert!(m5.segments.len() >= 2);

    // Write-Amplification Verification: 5 incremental compactions combined wrote < 10% of 1 single S_0 rebuild!
    assert!(
        total_incremental_written * 10 < base_seg_bytes,
        "expected 5 incremental compactions ({total_incremental_written} B) to write < 10% of base segment ({base_seg_bytes} B)"
    );

    // Zero-Rebuild Branching of Multi-Segment + `.del` Namespace + Cold Restart Verification!
    let branch_rep = lsm_eng
        .branch_namespace("lsm_ns", "lsm_branched")
        .await
        .unwrap();
    assert!(branch_rep.copied_segment_count >= 2);

    let (cold_eng, _) = make_engine(&obj_lsm, "cache_brand_new_cold");
    assert_namespaces_equivalent(&cold_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;
    assert_namespaces_equivalent(
        &cold_eng,
        "lsm_branched",
        &oracle_eng,
        "oracle_ns",
        &probe_vec,
    )
    .await;

    // Major Compaction (`compact_full`) collapses all tiers + `.del` sidecars into 1 clean `.kseg`!
    let rep_full = lsm_eng.compact_full("lsm_ns").await.unwrap();
    assert!(rep_full.performed);
    assert_eq!(rep_full.segments_after, 1);
    let m_full = load_latest_manifest(&lsm_store, "lsm_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m_full.segments.len(), 1);
    assert_eq!(m_full.segments[0].del_gen, 0);
    assert_eq!(m_full.segments[0].deleted_count, 0);
    assert_namespaces_equivalent(&lsm_eng, "lsm_ns", &oracle_eng, "oracle_ns", &probe_vec).await;

    // Second immediate `compact_full` on already-clean single segment must be a zero-write no-op!
    let rep_noop = lsm_eng.compact_full("lsm_ns").await.unwrap();
    assert!(!rep_noop.performed);
    assert_eq!(rep_noop.written_bytes, 0);
}

#[tokio::test]
async fn test_legacy_v1_manifest_migration_and_crash_orphan_sweeper_safety() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("obj");
    // Start ManualClock ahead of SystemClock so deterministic clock advances control object age!
    let start_ms = SystemClock.now_ms() + 10_000;
    let clock = Arc::new(ManualClock::new(start_ms));

    let make_engine = |cache_name: &str| {
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: obj_root.clone(),
            },
            cache: CacheConfig {
                dir: tmp.path().join(cache_name),
                max_disk_bytes: 128 * 1024 * 1024,
                max_hot_namespaces: 16,
                idle_unload_secs: 0,
                eventual_window_ms: 0,
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                concurrency: 1,
                writer_memory_bytes: 15 * 1024 * 1024,
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                // 60s grace period ensures `pending_gc` holds superseded items during our orphan sweep!
                gc_grace_period_secs: 60,
                max_segments: 4,
                tier_size_ratio: 4,
            },
            default_fulltext_engine: "tantivy-split-v1".into(),
            default_vector_engine: "flat-sq8-v1".into(),
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        (
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store.clone())
                .unwrap(),
            store,
        )
    };

    // Part A: Legacy v1 `active_segment` JSON schema backward compatibility
    {
        let (eng, store) = make_engine("cache_v1_writer");
        let mut docs = Vec::new();
        for i in 0..80usize {
            docs.push(UpsertDoc {
                id: format!("v1_{i:03}"),
                text: Some(format!("legacy v1 doc {i}")),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            });
        }
        eng.upsert("legacy_ns", docs).await.unwrap();
        eng.compact("legacy_ns").await.unwrap();

        let m = load_latest_manifest(&store, "legacy_ns")
            .await
            .unwrap()
            .unwrap();
        let seg = &m.segments[0];
        let v1_json = serde_json::json!({
            "schema_version": 1,
            "namespace_id": "legacy_ns",
            "epoch": m.epoch,
            "compacted_wal_seq": m.compacted_wal_seq,
            "active_segment": {
                "seg_id": seg.seg_id,
                "fulltext_engine": seg.fulltext_engine,
                "vector_engine": seg.vector_engine,
                "size_bytes": seg.size_bytes,
                "doc_count": seg.doc_count
            },
            "vector_dim": 4,
            "distance_metric": "cosine",
            "pending_gc": [],
            "created_at_ms": m.created_at_ms,
            "updated_at_ms": m.updated_at_ms
        });
        store
            .put_overwrite(
                &store.manifest_epoch_key("legacy_ns", m.epoch),
                Bytes::from(serde_json::to_vec_pretty(&v1_json).unwrap()),
            )
            .await
            .unwrap();

        // Brand-new Cold engine must normalize `active_segment` -> `segments` seamlessly!
        let (cold_v1, _) = make_engine("cache_v1_cold");
        assert_eq!(
            cold_v1
                .count("legacy_ns", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            80
        );
        cold_v1
            .delete("legacy_ns", vec!["v1_000".into(), "v1_001".into()])
            .await
            .unwrap();
        let rep = cold_v1.compact("legacy_ns").await.unwrap();
        assert_eq!(rep.live_docs, 78);
        assert_eq!(rep.updated_del_bitmaps, 1);
    }

    // Part B: Crash Orphan `.kseg` & `.del` Sweeper Safety
    let (eng, store) = make_engine("cache_orphan_main");
    let mut base_docs = Vec::new();
    for i in 0..120usize {
        base_docs.push(UpsertDoc {
            id: format!(" item_{i:03}").trim().to_string(),
            text: Some(format!("orphan test doc {i}")),
            vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
            attributes: BTreeMap::new(),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        });
    }
    eng.upsert("orphan_ns", base_docs).await.unwrap();
    eng.compact("orphan_ns").await.unwrap();

    // Create L0 segment + `.del` bitmap on S_0 + `pending_gc` items (inside 60s grace period!)
    eng.upsert(
        "orphan_ns",
        vec![UpsertDoc {
            id: "item_000".into(),
            text: Some("updated item 000 in L0".into()),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            attributes: BTreeMap::new(),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    )
    .await
    .unwrap();
    let rep_l0 = eng.compact("orphan_ns").await.unwrap();
    assert_eq!(rep_l0.segments_after, 2);
    assert_eq!(rep_l0.updated_del_bitmaps, 1);

    // Also append 1 uncompacted WAL (`seq = 3`) that MUST remain protected!
    eng.upsert(
        "orphan_ns",
        vec![UpsertDoc {
            id: "item_uncompacted".into(),
            text: Some("live uncompacted wal doc".into()),
            vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
            attributes: BTreeMap::new(),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    )
    .await
    .unwrap();

    // Inject 2 simulated SIGKILL crash-orphan files (unreferenced `.kseg` + `.del`)!
    let orphan_kseg = store.segment_key("orphan_ns", "01JCRASHORPHANSEG000000000");
    let orphan_del = store.del_bitmap_key("orphan_ns", "01JCRASHORPHANSEG000000000", 1);
    store
        .put_create(&orphan_kseg, Bytes::from(vec![0xAB; 4096]))
        .await
        .unwrap();
    store
        .put_create(&orphan_del, Bytes::from(vec![0xCD; 128]))
        .await
        .unwrap();

    let future_key = store.key("ns/orphan_ns/future/layout.json");
    store
        .put_create(&future_key, Bytes::from_static(b"unknown"))
        .await
        .unwrap();
    let count_before = store.list_ns_object_metas("orphan_ns").await.unwrap().len();
    let head_before = load_latest_manifest(&store, "orphan_ns")
        .await
        .unwrap()
        .unwrap();

    // 1. With `min_age_secs = 3600` BEFORE advancing clock, young orphans (< 1h) MUST be protected
    //    (just like an in-flight remote compactor's newly uploaded `.kseg`)!
    let young_sweep = eng.sweep_orphans("orphan_ns", 3600).await.unwrap();
    assert_eq!(young_sweep.orphan_objects_deleted, 0);
    assert!(store.exists(&orphan_kseg).await.unwrap());
    assert!(store.exists(&orphan_del).await.unwrap());

    // 2. Advance ManualClock by 3,700s (> 3600s) and run `sweep_orphans("orphan_ns", 3600)`!
    //    Notice `pending_gc` items from epoch 1 -> 2 are STILL registered in epoch 2's `pending_gc`
    //    (since no compaction ran after advancing clock), so `pending_gc` items + active `.kseg` + active `.del`
    //    + uncompacted `000000000003.wal` MUST all remain 100% protected, while ONLY the 2 crash orphans are deleted!
    clock.advance_ms(3_700_000);
    let plan = eng.plan_sweep_orphans("orphan_ns", 3600).await.unwrap();
    assert_eq!(plan.orphan_objects.len(), 2);
    assert_eq!(
        store
            .inspect_namespace("orphan_ns")
            .await
            .unwrap()
            .latest_manifest_epoch,
        Some(head_before.epoch)
    );

    // Even a transiently missing grace-period manifest invalidates the plan.
    use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    eng.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains(format!("manifests/{:012}.json", head_before.epoch - 1)),
    );
    assert!(eng.sweep_orphans("orphan_ns", 3600).await.is_err());
    assert_eq!(eng.fault_injector().fired_count(FailpointKind::ReadGet), 1);

    // No deletion is allowed unless the sweep wins its manifest slot.
    eng.fault_injector().add_rule(FaultRule::once(
        FailpointKind::ManifestCas,
        FaultAction::StorageError("sweep barrier unavailable".into()),
    ));
    assert!(eng.sweep_orphans("orphan_ns", 3600).await.is_err());
    assert!(store.exists(&orphan_kseg).await.unwrap());
    assert!(store.exists(&orphan_del).await.unwrap());

    let sweep_ns = eng.sweep_orphans("orphan_ns", 3600).await.unwrap();
    assert_eq!(sweep_ns.namespaces_scanned, 1);
    assert_eq!(sweep_ns.orphan_objects_deleted, 2);
    assert_eq!(sweep_ns.orphan_bytes_reclaimed, 4096 + 128);

    assert!(!store.exists(&orphan_kseg).await.unwrap());
    assert!(!store.exists(&orphan_del).await.unwrap());
    assert!(store.exists(&future_key).await.unwrap());
    let barrier = load_latest_manifest(&store, "orphan_ns")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(barrier.epoch, head_before.epoch + 1);
    assert_eq!(barrier.segments, head_before.segments);
    assert_eq!(barrier.compacted_wal_seq, head_before.compacted_wal_seq);
    assert_eq!(barrier.compacted_setsum, head_before.compacted_setsum);
    let prior_key = StorageClient::manifest_epoch_rel_key("orphan_ns", head_before.epoch);
    assert!(barrier.pending_gc.iter().any(|g| g.rel_key == prior_key));
    let count_after = store.list_ns_object_metas("orphan_ns").await.unwrap().len();
    assert_eq!(
        count_after + 2,
        count_before + 1,
        "two deletions and one new sweep manifest"
    );

    // `sweep_all_orphans(3600)` scans both `legacy_ns` and `orphan_ns`: `orphan_ns` is now clean (0),
    // while `legacy_ns` had 1 unreferenced compacted WAL left behind when Part A overwrote `pending_gc: []`!
    let sweep_all = eng.sweep_all_orphans(3600).await.unwrap();
    assert_eq!(sweep_all.namespaces_scanned, 2);
    assert_eq!(sweep_all.orphan_objects_deleted, 1);
    assert!(sweep_all.orphan_bytes_reclaimed > 0);

    // 3. Brand-new Cold engine must read all 121 live docs cleanly!
    let (cold_verify, _) = make_engine("cache_orphan_cold_verify");
    assert_eq!(
        cold_verify
            .count("orphan_ns", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        121
    );
    let fetched = cold_verify
        .get(
            "orphan_ns",
            &["item_000".into(), "item_uncompacted".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 2);
    assert_eq!(fetched[0].text.as_deref(), Some("updated item 000 in L0"));
}
