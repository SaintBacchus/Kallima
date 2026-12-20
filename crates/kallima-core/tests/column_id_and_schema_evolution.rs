use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::config::{
    CacheConfig, CompactionConfig, EngineConfig, StorageConfig, WriteConfig,
};
use kallima_core::dtype::{DType, ScalarValue};
use kallima_core::index::default_registry;
use kallima_core::plan::{AggMetric, SortKey};
use kallima_core::storage::kcol::KcolReader;
use kallima_core::storage::kseg::DOCS_KCOL_FILE;
use kallima_core::storage::layout::{KcolV2Column, KcolV2Reader, KcolV2Writer};
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateRequest, AttrValue, ColumnCatalog, ConsistencyLevel, FieldSpec, FieldType, Filter,
    KallimaEngine, NamespaceSchema, PatchDoc, PatchTtl, QueryRequest, ScanRequest, SchemaMode,
    SnapshotRef, UpsertDoc, DEFAULT_MAX_PROMOTED_COLUMNS, OVERFLOW_COLUMN_ID, OVERFLOW_COLUMN_NAME,
};

fn build_local_engine(
    objects_dir: &std::path::Path,
    cache_dir: &std::path::Path,
    clock: Arc<ManualClock>,
) -> KallimaEngine {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: objects_dir.to_path_buf(),
        },
        cache: CacheConfig {
            dir: cache_dir.to_path_buf(),
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            gc_grace_period_secs: 600,
            max_segments: 8,
            ..CompactionConfig::default()
        },
        write: WriteConfig::default(),
        ..EngineConfig::default()
    };
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).expect("storage"));
    KallimaEngine::open_with(cfg, default_registry(), clock, storage).expect("open engine")
}

#[tokio::test]
async fn test_online_rename_column_multi_segment_cold_restart_and_time_travel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_dir = tmp.path().join("objects");
    let cache_a = tmp.path().join("cache_a");
    let cache_b = tmp.path().join("cache_b");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let eng = build_local_engine(&obj_dir, &cache_a, clock.clone());
    let ns = "s15_rename";

    // Batch 1 -> Segment 1 (score: I64, tag: String)
    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "d1".into(),
                text: Some("alpha serverless storage architecture".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::from([
                    ("score".into(), AttrValue::I64(10)),
                    ("tag".into(), AttrValue::String("core".into())),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
            UpsertDoc {
                id: "d2".into(),
                text: Some("beta serverless storage engine".into()),
                vector: Some(vec![0.9, 0.1, 0.0, 0.0]),
                attributes: BTreeMap::from([
                    ("score".into(), AttrValue::I64(40)),
                    ("tag".into(), AttrValue::String("core".into())),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert batch 1");
    let rep1 = eng.compact(ns).await.expect("compact 1");
    assert!(rep1.performed);

    // Pin snapshot before rename
    let pin = eng
        .pin_snapshot(ns, "before_rename", None)
        .await
        .expect("pin before_rename");

    let cat_before = eng.get_column_catalog(ns).await.expect("catalog before");
    let orig_score_id = cat_before
        .active_id_for_name("score")
        .expect("score promoted in catalog");
    assert!(orig_score_id >= 1);

    let storage = StorageClient::from_config(&StorageConfig::Local {
        local_root: obj_dir.clone(),
    })
    .expect("storage");
    let manifest_before = load_latest_manifest(&storage, ns)
        .await
        .expect("load manifest")
        .expect("manifest exists");
    let seg1_id = manifest_before.segments[0].seg_id.clone();

    // Batch 2 stays in uncompacted WAL — rename_column MUST trigger Seal Barrier automatically!
    clock.advance_ms(1_000);
    eng.upsert(
        ns,
        vec![UpsertDoc {
            id: "d3".into(),
            text: Some("gamma serverless memory query".into()),
            vector: Some(vec![0.8, 0.2, 0.0, 0.0]),
            attributes: BTreeMap::from([
                ("score".into(), AttrValue::I64(70)),
                ("tag".into(), AttrValue::String("edge".into())),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    )
    .await
    .expect("upsert batch 2");

    // Online RENAME COLUMN with pending WAL: verifies automatic Seal Barrier freezes `d3` before rename!
    clock.advance_ms(1_000);
    let seal_rename_ep = eng
        .rename_column(ns, "score", "temp_rating")
        .await
        .expect("rename_column with seal barrier");
    assert!(seal_rename_ep > pin.epoch);
    assert!(!seg1_id.is_empty());

    let seg_ids_before: Vec<String> = load_latest_manifest(&storage, ns)
        .await
        .expect("manifest before zero-rewrite rename")
        .expect("exists")
        .segments
        .into_iter()
        .map(|s| s.seg_id)
        .collect();

    // Online RENAME COLUMN on sealed state: strictly ZERO segment rewrites!
    clock.advance_ms(1_000);
    let rename_ep = eng
        .rename_column(ns, "temp_rating", "rating")
        .await
        .expect("zero-rewrite rename_column");
    assert_eq!(rename_ep, seal_rename_ep + 1);

    // Verify immutable ColumnId preserved and segment IDs are 100% unchanged!
    let cat_after = eng.get_column_catalog(ns).await.expect("catalog after");
    assert_eq!(cat_after.active_id_for_name("score"), None);
    assert_eq!(cat_after.active_id_for_name("temp_rating"), None);
    assert_eq!(cat_after.active_id_for_name("rating"), Some(orig_score_id));

    let seg_ids_after: Vec<String> = load_latest_manifest(&storage, ns)
        .await
        .expect("manifest after")
        .expect("exists")
        .segments
        .into_iter()
        .map(|s| s.seg_id)
        .collect();
    assert_eq!(
        seg_ids_after, seg_ids_before,
        "Online RENAME COLUMN on sealed segments must rewrite ZERO segments"
    );

    // Verify ALL 6 read paths immediately reflect `rating` and mask `score`!
    let got = eng
        .get(
            ns,
            &["d1".into(), "d2".into(), "d3".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get after rename");
    assert_eq!(got.len(), 3);
    for (doc, expected) in got.iter().zip([10i64, 40, 70]) {
        assert!(!doc.attributes.contains_key("score"));
        assert_eq!(
            doc.attributes.get("rating"),
            Some(&AttrValue::I64(expected))
        );
    }

    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Gt {
                field: "rating".into(),
                value: AttrValue::I64(25),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count rating > 25"),
        2
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Exists {
                field: "score".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count old score exists"),
        0
    );

    // Hybrid query (BM25 + vector + filter on renamed `rating`)
    let q_res = eng
        .query(
            ns,
            QueryRequest {
                text: Some("serverless".into()),
                vector: Some(vec![0.9, 0.1, 0.0, 0.0]),
                top_k: 5,
                filter: Some(Filter::Gte {
                    field: "rating".into(),
                    value: AttrValue::I64(40),
                }),
                ..QueryRequest::default()
            },
        )
        .await
        .expect("hybrid query after rename");
    let q_ids: Vec<&str> = q_res.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(q_ids.len(), 2);
    assert!(q_ids.contains(&"d2") && q_ids.contains(&"d3"));
    assert!(q_res
        .results
        .iter()
        .all(|r| r.attributes.contains_key("rating") && !r.attributes.contains_key("score")));

    // Scan with projection & order_by on renamed column
    let scan_res = eng
        .scan(
            ns,
            ScanRequest {
                attribute_projection: Some(vec!["rating".into()]),
                order_by: vec![SortKey::desc("rating")],
                ..ScanRequest::default()
            },
        )
        .await
        .expect("scan after rename");
    let scan_ids: Vec<&str> = scan_res.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(scan_ids, vec!["d3", "d2", "d1"]);

    // Fast single-column group_by AND analytical SUM on renamed column
    let agg_fast = eng
        .aggregate(
            ns,
            AggregateRequest {
                group_by: vec!["rating".into()],
                ..AggregateRequest::default()
            },
        )
        .await
        .expect("fast agg after rename");
    assert_eq!(agg_fast.total_matched, 3);
    assert_eq!(agg_fast.groups.len(), 3);

    let agg_sum = eng
        .aggregate(
            ns,
            AggregateRequest {
                metrics: vec![AggMetric::sum("rating")],
                ..AggregateRequest::default()
            },
        )
        .await
        .expect("sum agg after rename");
    assert_eq!(
        agg_sum.groups[0].metrics.get("sum_rating"),
        Some(&ScalarValue::I64(120))
    );

    // Table stats & Explain reflect renamed column
    let stats = eng.table_stats(ns).await.expect("table_stats");
    assert!(stats.columns.contains_key("rating"));
    assert!(!stats.columns.contains_key("score"));
    let exp = eng
        .explain(
            ns,
            QueryRequest {
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                filter: Some(Filter::Gt {
                    field: "rating".into(),
                    value: AttrValue::I64(50),
                }),
                top_k: 5,
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .expect("explain after rename");
    assert_eq!(exp.table_rows, 3);

    // Post-rename WAL upsert & Patch on old segment doc `d1`
    clock.advance_ms(1_000);
    eng.upsert(
        ns,
        vec![UpsertDoc {
            id: "d4".into(),
            text: Some("delta post rename doc".into()),
            vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
            attributes: BTreeMap::from([
                ("rating".into(), AttrValue::I64(90)),
                ("tag".into(), AttrValue::String("new".into())),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    )
    .await
    .expect("post-rename upsert");
    eng.patch(
        ns,
        vec![PatchDoc {
            id: "d1".into(),
            text: None,
            set_attributes: BTreeMap::from([("rating".into(), AttrValue::I64(55))]),
            unset_attributes: Vec::new(),
            ttl: PatchTtl::Keep,
            ..Default::default()
        }],
    )
    .await
    .expect("patch d1 after rename");

    let got_d1 = eng
        .get(ns, &["d1".into()], false, ConsistencyLevel::Strong)
        .await
        .expect("get patched d1");
    assert_eq!(
        got_d1[0].attributes.get("rating"),
        Some(&AttrValue::I64(55))
    );
    assert_eq!(
        got_d1[0].attributes.get("tag"),
        Some(&AttrValue::String("core".into()))
    );
    assert!(!got_d1[0].attributes.contains_key("score"));

    eng.shutdown().await;

    // Cold Restart with completely empty cache directory!
    let eng_cold = build_local_engine(&obj_dir, &cache_b, clock.clone());
    let cold_docs = eng_cold
        .get(
            ns,
            &["d1".into(), "d2".into(), "d3".into(), "d4".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("cold get");
    let ratings: Vec<i64> = cold_docs
        .iter()
        .map(|d| match d.attributes.get("rating") {
            Some(AttrValue::I64(v)) => *v,
            other => panic!("expected rating I64, got {other:?}"),
        })
        .collect();
    assert_eq!(ratings, vec![55, 40, 70, 90]);

    // Time Travel `as_of("before_rename")` STILL sees old column name `score` (10, 40)!
    let tt_docs = eng_cold
        .get_at(
            ns,
            &["d1".into(), "d2".into()],
            Some(SnapshotRef::Tag("before_rename".into())),
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("time travel get before_rename");
    assert_eq!(tt_docs.len(), 2);
    assert_eq!(
        tt_docs[0].attributes.get("score"),
        Some(&AttrValue::I64(10))
    );
    assert_eq!(
        tt_docs[1].attributes.get("score"),
        Some(&AttrValue::I64(40))
    );
    assert!(!tt_docs[0].attributes.contains_key("rating"));
    assert_eq!(
        eng_cold
            .count_at(
                ns,
                Some(Filter::Eq {
                    field: "score".into(),
                    value: AttrValue::I64(40),
                }),
                Some(SnapshotRef::Tag("before_rename".into())),
                ConsistencyLevel::Strong,
            )
            .await
            .expect("time travel count score==40"),
        1
    );

    // Post-rename full compaction keeps the exact same immutable ColumnId for `rating`!
    eng_cold.compact_full(ns).await.expect("compact_full");
    let cat_final = eng_cold.get_column_catalog(ns).await.expect("cat final");
    assert_eq!(cat_final.active_id_for_name("rating"), Some(orig_score_id));
    assert_eq!(
        eng_cold
            .count(
                ns,
                Some(Filter::Gte {
                    field: "rating".into(),
                    value: AttrValue::I64(55),
                }),
                ConsistencyLevel::Strong,
            )
            .await
            .expect("count after compact_full"),
        3
    );
    eng_cold.shutdown().await;
}

#[tokio::test]
async fn test_online_drop_and_readd_same_name_zero_bleed_through_and_restore() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_dir = tmp.path().join("objects");
    let cache_a = tmp.path().join("cache_a");
    let cache_b = tmp.path().join("cache_b");
    let clock = Arc::new(ManualClock::new(1_700_100_000_000));
    let eng = build_local_engine(&obj_dir, &cache_a, clock.clone());
    let ns = "s15_drop_add";

    // Segment 1: `score` is I64 (100, 200)
    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "d1".into(),
                text: Some("memory record alpha".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::from([
                    ("score".into(), AttrValue::I64(100)),
                    ("category".into(), AttrValue::String("legacy".into())),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
            UpsertDoc {
                id: "d2".into(),
                text: Some("memory record beta".into()),
                vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                attributes: BTreeMap::from([
                    ("score".into(), AttrValue::I64(200)),
                    ("category".into(), AttrValue::String("legacy".into())),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert seg1");
    eng.compact(ns).await.expect("compact seg1");
    eng.pin_snapshot(ns, "v1_i64", None)
        .await
        .expect("pin v1_i64");

    let cat1 = eng.get_column_catalog(ns).await.expect("cat1");
    let old_score_id = cat1.active_id_for_name("score").expect("old score id");

    // Typo error emits DuckDB-style `"Did you mean '...'?"`
    let typo_err = eng.drop_column(ns, "categor").await.unwrap_err();
    assert!(
        typo_err.to_string().contains("Did you mean 'category'?"),
        "expected Did you mean hint, got: {typo_err}"
    );

    // Online DROP COLUMN score (I64) — permanently retires `old_score_id`!
    clock.advance_ms(1_000);
    eng.drop_column(ns, "score").await.expect("drop score");

    let cat_dropped = eng.get_column_catalog(ns).await.expect("cat dropped");
    assert_eq!(cat_dropped.active_id_for_name("score"), None);
    assert!(cat_dropped.is_id_dropped(old_score_id));

    let after_drop_docs = eng
        .get(
            ns,
            &["d1".into(), "d2".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get after drop");
    assert!(!after_drop_docs[0].attributes.contains_key("score"));
    assert!(!after_drop_docs[1].attributes.contains_key("score"));
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Exists {
                field: "score".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count exists score after drop"),
        0
    );

    // Online ADD COLUMN score (String, default = "unrated") — allocates strictly newer ColumnId!
    clock.advance_ms(1_000);
    eng.add_column(
        ns,
        "score",
        FieldSpec {
            field_type: FieldType::String,
            nullable: true,
            default_value: Some(AttrValue::String("unrated".into())),
        },
    )
    .await
    .expect("add new score string");

    let cat_readded = eng.get_column_catalog(ns).await.expect("cat readded");
    let new_score_id = cat_readded
        .active_id_for_name("score")
        .expect("new score id");
    assert!(
        new_score_id > old_score_id,
        "re-added column must allocate a fresh strictly higher ColumnId"
    );
    assert!(cat_readded.is_id_dropped(old_score_id));

    // Write new doc `d3` with String `score = "gold"` -> compact (multi-segment LSM: seg1=old I64, seg2=new Utf8!)
    clock.advance_ms(1_000);
    eng.upsert(
        ns,
        vec![UpsertDoc {
            id: "d3".into(),
            text: Some("memory record gamma".into()),
            vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
            attributes: BTreeMap::from([
                ("score".into(), AttrValue::String("gold".into())),
                ("category".into(), AttrValue::String("modern".into())),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    )
    .await
    .expect("upsert d3");
    eng.compact(ns).await.expect("compact seg2");

    // Verify ZERO bleed-through from Segment 1's retired I64(100)/I64(200)!
    let docs = eng
        .get(
            ns,
            &["d1".into(), "d2".into(), "d3".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get after readd");
    assert_eq!(
        docs[0].attributes.get("score"),
        Some(&AttrValue::String("unrated".into()))
    );
    assert_eq!(
        docs[1].attributes.get("score"),
        Some(&AttrValue::String("unrated".into()))
    );
    assert_eq!(
        docs[2].attributes.get("score"),
        Some(&AttrValue::String("gold".into()))
    );

    // Filter for stale I64 value returns 0; filter for new String value returns 1!
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Eq {
                field: "score".into(),
                value: AttrValue::I64(100),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count stale score==100"),
        0
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Eq {
                field: "score".into(),
                value: AttrValue::String("gold".into()),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count new score==gold"),
        1
    );

    // BM25 + Filter query must NOT match stale I64 in ft.idx!
    let bm25_stale = eng
        .query(
            ns,
            QueryRequest {
                text: Some("memory record".into()),
                filter: Some(Filter::Eq {
                    field: "score".into(),
                    value: AttrValue::I64(100),
                }),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .expect("bm25 stale filter");
    assert!(bm25_stale.results.is_empty());

    let bm25_gold = eng
        .query(
            ns,
            QueryRequest {
                text: Some("memory record".into()),
                filter: Some(Filter::Eq {
                    field: "score".into(),
                    value: AttrValue::String("gold".into()),
                }),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .expect("bm25 gold filter");
    assert_eq!(bm25_gold.results.len(), 1);
    assert_eq!(bm25_gold.results[0].id, "d3");

    // Fast single-column group_by respects both ColumnId isolation and read-time default!
    let agg = eng
        .aggregate(
            ns,
            AggregateRequest {
                group_by: vec!["score".into()],
                ..AggregateRequest::default()
            },
        )
        .await
        .expect("agg score");
    let group_counts: BTreeMap<String, usize> = agg
        .groups
        .iter()
        .map(|g| match g.key.get("score").and_then(|v| v.as_ref()) {
            Some(AttrValue::String(s)) => (s.clone(), g.count),
            other => panic!("unexpected score bucket: {other:?}"),
        })
        .collect();
    assert_eq!(group_counts.get("unrated"), Some(&2));
    assert_eq!(group_counts.get("gold"), Some(&1));

    // Table stats for `score` must contain ONLY new String stats (NOT stale I64 100/200!)
    let stats = eng.table_stats(ns).await.expect("table_stats");
    let score_stats = stats.columns.get("score").expect("score stats");
    assert_eq!(
        score_stats.min_value,
        Some(ScalarValue::Utf8("gold".into()))
    );
    assert_eq!(
        score_stats.max_value,
        Some(ScalarValue::Utf8("gold".into()))
    );

    eng.shutdown().await;

    // Cold Restart + Time Travel `as_of("v1_i64")` + Restore!
    let eng_cold = build_local_engine(&obj_dir, &cache_b, clock.clone());
    let cold_d1 = eng_cold
        .get(ns, &["d1".into()], false, ConsistencyLevel::Strong)
        .await
        .expect("cold get d1");
    assert_eq!(
        cold_d1[0].attributes.get("score"),
        Some(&AttrValue::String("unrated".into()))
    );

    let tt_d1 = eng_cold
        .get_at(
            ns,
            &["d1".into()],
            Some(SnapshotRef::Tag("v1_i64".into())),
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("time travel v1_i64");
    assert_eq!(tt_d1[0].attributes.get("score"), Some(&AttrValue::I64(100)));
    assert_eq!(
        eng_cold
            .count_at(
                ns,
                Some(Filter::Eq {
                    field: "score".into(),
                    value: AttrValue::I64(100),
                }),
                Some(SnapshotRef::Tag("v1_i64".into())),
                ConsistencyLevel::Strong,
            )
            .await
            .expect("tt count score==100"),
        1
    );

    // Restore back to `v1_i64` restores original `ColumnCatalog`!
    eng_cold
        .restore_namespace(ns, SnapshotRef::Tag("v1_i64".into()))
        .await
        .expect("restore v1_i64");
    let restored_cat = eng_cold
        .get_column_catalog(ns)
        .await
        .expect("restored catalog");
    assert_eq!(restored_cat.active_id_for_name("score"), Some(old_score_id));
    let restored_d1 = eng_cold
        .get(ns, &["d1".into()], false, ConsistencyLevel::Strong)
        .await
        .expect("get after restore");
    assert_eq!(
        restored_d1[0].attributes.get("score"),
        Some(&AttrValue::I64(100))
    );
    eng_cold.shutdown().await;
}

#[tokio::test]
async fn test_wal_zero_id_allocation_concurrent_writers_and_compaction_cas() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_dir = tmp.path().join("objects");
    let cache_1 = tmp.path().join("cache_1");
    let cache_2 = tmp.path().join("cache_2");
    let clock = Arc::new(ManualClock::new(1_700_200_000_000));
    let eng1 = build_local_engine(&obj_dir, &cache_1, clock.clone());
    let eng2 = build_local_engine(&obj_dir, &cache_2, clock.clone());
    let ns = "s15_concurrent_wal";

    // Two independent serverless instances concurrently create the SAME schemaless column in WAL!
    let w1 = eng1.upsert(
        ns,
        vec![UpsertDoc {
            id: "w1_doc".into(),
            text: Some("writer one".into()),
            vector: None,
            attributes: BTreeMap::from([("tenant_score".into(), AttrValue::I64(11))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    );
    let w2 = eng2.upsert(
        ns,
        vec![UpsertDoc {
            id: "w2_doc".into(),
            text: Some("writer two".into()),
            vector: None,
            attributes: BTreeMap::from([("tenant_score".into(), AttrValue::I64(22))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }],
    );
    let (r1, r2) = tokio::join!(w1, w2);
    r1.expect("writer 1 succeeds");
    r2.expect("writer 2 succeeds");

    // Hard invariant: WAL NEVER allocates ColumnIds (catalog remains empty before compaction)!
    assert!(eng1
        .get_column_catalog(ns)
        .await
        .expect("cat before compact")
        .is_empty());

    // Concurrent compaction CAS: one winner (or both sequential) assigns ONE canonical ColumnId!
    let (c1, c2) = tokio::join!(eng1.compact(ns), eng2.compact(ns));
    assert!(
        c1.is_ok() || c2.is_ok(),
        "at least one concurrent compaction must win CAS"
    );
    // Ensure any remaining WALs are fully compacted if one raced ahead.
    let _ = eng1.compact(ns).await;

    let cat = eng1
        .get_column_catalog(ns)
        .await
        .expect("cat after compact");
    let cid = cat
        .active_id_for_name("tenant_score")
        .expect("tenant_score promoted with single canonical ColumnId");
    assert_eq!(cid, 1);

    assert_eq!(
        eng2.count(
            ns,
            Some(Filter::Gt {
                field: "tenant_score".into(),
                value: AttrValue::I64(0),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count both writers"),
        2
    );
    eng1.shutdown().await;
    eng2.shutdown().await;
}

#[tokio::test]
async fn test_dynamic_key_explosion_guard_256_and_overflow_column_id_0() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_dir = tmp.path().join("objects");
    let cache_a = tmp.path().join("cache_a");
    let cache_b = tmp.path().join("cache_b");
    let clock = Arc::new(ManualClock::new(1_700_300_000_000));
    let eng = build_local_engine(&obj_dir, &cache_a, clock.clone());
    let ns = "s15_overflow";

    // Declare 2 schema columns (exempt from the 256 dynamic cap!)
    let schema = NamespaceSchema::new(SchemaMode::Flexible)
        .with_field(
            "pinned_a",
            FieldSpec {
                field_type: FieldType::String,
                nullable: true,
                default_value: None,
            },
        )
        .with_field(
            "pinned_b",
            FieldSpec {
                field_type: FieldType::I64,
                nullable: true,
                default_value: None,
            },
        );
    eng.set_namespace_schema(ns, Some(schema))
        .await
        .expect("set flexible schema");

    // Write docs with 320 dynamic keys:
    // - dyn_000..dyn_255 appear on BOTH d_freq1 and d_freq2 (freq = 2) -> promoted to dedicated ColumnIds
    // - dyn_256..dyn_319 appear ONLY on d_tail (freq = 1) -> packed into `_overflow` (ColumnId = 0)!
    let mut attrs_freq1 = BTreeMap::new();
    let mut attrs_freq2 = BTreeMap::new();
    attrs_freq1.insert("pinned_a".into(), AttrValue::String("ok".into()));
    attrs_freq1.insert("pinned_b".into(), AttrValue::I64(1));
    attrs_freq2.insert("pinned_a".into(), AttrValue::String("ok".into()));
    attrs_freq2.insert("pinned_b".into(), AttrValue::I64(2));
    for i in 0..DEFAULT_MAX_PROMOTED_COLUMNS {
        let k = format!("dyn_{i:03}");
        attrs_freq1.insert(k.clone(), AttrValue::I64(i as i64));
        attrs_freq2.insert(k, AttrValue::I64((i as i64) + 1000));
    }

    let mut attrs_tail = BTreeMap::new();
    attrs_tail.insert("pinned_a".into(), AttrValue::String("tail".into()));
    for i in DEFAULT_MAX_PROMOTED_COLUMNS..320 {
        let k = format!("dyn_{i:03}");
        if i == 290 {
            attrs_tail.insert(k, AttrValue::String("err_overflow_42".into()));
        } else {
            attrs_tail.insert(k, AttrValue::I64(i as i64));
        }
    }

    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "d_freq1".into(),
                text: Some("frequent columns doc one".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: attrs_freq1,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
            UpsertDoc {
                id: "d_freq2".into(),
                text: Some("frequent columns doc two".into()),
                vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                attributes: attrs_freq2,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
            UpsertDoc {
                id: "d_tail".into(),
                text: Some("overflow long tail doc".into()),
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                attributes: attrs_tail,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert 320-key docs");
    eng.compact_full(ns).await.expect("compact_full");

    let cat = eng.get_column_catalog(ns).await.expect("catalog");
    assert_eq!(cat.dynamic_promoted_count(), DEFAULT_MAX_PROMOTED_COLUMNS);
    assert_eq!(cat.columns.len(), DEFAULT_MAX_PROMOTED_COLUMNS + 2);
    assert!(cat.active_id_for_name("pinned_a").is_some());
    assert!(cat.active_id_for_name("dyn_000").is_some());
    assert!(cat.active_id_for_name("dyn_255").is_some());
    assert_eq!(cat.active_id_for_name("dyn_256"), None);
    assert_eq!(cat.active_id_for_name("dyn_290"), None);
    assert_eq!(cat.active_id_for_name("dyn_319"), None);

    // Inspect physical `docs.kcol` footer: `_overflow` has ColumnId = Some(0)!
    let storage = StorageClient::from_config(&StorageConfig::Local {
        local_root: obj_dir.clone(),
    })
    .expect("storage");
    let m = load_latest_manifest(&storage, ns)
        .await
        .expect("load manifest")
        .expect("exists");
    let seg_id = &m.segments[0].seg_id;
    let kcol_path = cache_a
        .join("ns")
        .join(ns)
        .join(format!("seg_{seg_id}"))
        .join(DOCS_KCOL_FILE);
    let kcol = KcolReader::open(&kcol_path).expect("open docs.kcol");
    assert!(kcol.has_overflow_column());
    let col_ids = kcol.column_ids();
    assert_eq!(
        col_ids.get(OVERFLOW_COLUMN_NAME),
        Some(&Some(OVERFLOW_COLUMN_ID))
    );
    assert!(!col_ids.contains_key("dyn_290"));

    // Verify full Filter, Query, Scan, Aggregate fidelity on `_overflow` keys!
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Eq {
                field: "dyn_290".into(),
                value: AttrValue::String("err_overflow_42".into()),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count overflow eq"),
        1
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Prefix {
                field: "dyn_290".into(),
                prefix: "err_over".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count overflow prefix"),
        1
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Regex {
                field: "dyn_290".into(),
                pattern: r"^err_overflow_\d+$".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count overflow regex"),
        1
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Gt {
                field: "dyn_315".into(),
                value: AttrValue::I64(300),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count overflow gt"),
        1
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::IsNull {
                field: "dyn_290".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count overflow is_null"),
        2
    );

    // BM25 + Vector query filtered by `_overflow` key
    let q_ov = eng
        .query(
            ns,
            QueryRequest {
                text: Some("long tail".into()),
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                filter: Some(Filter::Eq {
                    field: "dyn_290".into(),
                    value: AttrValue::String("err_overflow_42".into()),
                }),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .expect("hybrid query on overflow key");
    assert_eq!(q_ov.results.len(), 1);
    assert_eq!(q_ov.results[0].id, "d_tail");
    assert_eq!(
        q_ov.results[0].attributes.get("dyn_290"),
        Some(&AttrValue::String("err_overflow_42".into()))
    );

    // Scan projection on `_overflow` key
    let scan_ov = eng
        .scan(
            ns,
            ScanRequest {
                filter: Some(Filter::Exists {
                    field: "dyn_290".into(),
                }),
                attribute_projection: Some(vec!["dyn_290".into(), "pinned_a".into()]),
                ..ScanRequest::default()
            },
        )
        .await
        .expect("scan overflow");
    assert_eq!(scan_ov.documents.len(), 1);
    assert_eq!(scan_ov.documents[0].attributes.len(), 2);
    assert_eq!(
        scan_ov.documents[0].attributes.get("dyn_290"),
        Some(&AttrValue::String("err_overflow_42".into()))
    );

    // Single-column group_by on `_overflow` key
    let agg_ov = eng
        .aggregate(
            ns,
            AggregateRequest {
                group_by: vec!["dyn_290".into()],
                ..AggregateRequest::default()
            },
        )
        .await
        .expect("agg overflow");
    assert_eq!(agg_ov.total_matched, 3);
    assert!(agg_ov.groups.iter().any(|g| {
        g.key.get("dyn_290") == Some(&Some(AttrValue::String("err_overflow_42".into())))
            && g.count == 1
    }));

    // Drop an overflow key cleanly masks ONLY that key!
    eng.drop_column(ns, "dyn_290")
        .await
        .expect("drop overflow key dyn_290");
    let cat_after_ov_drop = eng.get_column_catalog(ns).await.expect("cat after ov drop");
    assert!(cat_after_ov_drop.is_overflow_name_dropped("dyn_290"));
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Exists {
                field: "dyn_290".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("count dropped overflow key"),
        0
    );
    assert_eq!(
        eng.count(
            ns,
            Some(Filter::Eq {
                field: "dyn_315".into(),
                value: AttrValue::I64(315),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .expect("sibling overflow key still intact"),
        1
    );

    eng.shutdown().await;

    // Cold Restart confirms overflow persistence & dropped overflow key masking!
    let eng_cold = build_local_engine(&obj_dir, &cache_b, clock);
    let cold_tail = eng_cold
        .get(ns, &["d_tail".into()], false, ConsistencyLevel::Strong)
        .await
        .expect("cold get d_tail");
    assert!(!cold_tail[0].attributes.contains_key("dyn_290"));
    assert_eq!(
        cold_tail[0].attributes.get("dyn_315"),
        Some(&AttrValue::I64(315))
    );
    eng_cold.shutdown().await;
}

#[test]
fn test_kcol_v2_column_id_binding_rename_drop_add_and_legacy_fallback() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let tagged_path = tmp.path().join("tagged.kcol2");
    let legacy_path = tmp.path().join("legacy.kcol2");

    // 1. Write a tagged KCOL v2 file (`score` -> id 1, `tag` -> id 2)
    let mut cat = ColumnCatalog::default();
    let score_e = cat
        .add_column("score", DType::I64, None, 1)
        .expect("add score");
    let tag_e = cat
        .add_column("tag", DType::Utf8, None, 1)
        .expect("add tag");
    assert_eq!(score_e.id, 1);
    assert_eq!(tag_e.id, 2);

    let cols = vec![
        KcolV2Column::new(
            "score",
            DType::I64,
            vec![
                ScalarValue::I64(10),
                ScalarValue::I64(20),
                ScalarValue::I64(30),
            ],
        )
        .with_column_id(score_e.id),
        KcolV2Column::new(
            "tag",
            DType::Utf8,
            vec![
                ScalarValue::Utf8("a".into()),
                ScalarValue::Utf8("b".into()),
                ScalarValue::Utf8("c".into()),
            ],
        )
        .with_column_id(tag_e.id),
    ];
    KcolV2Writer::default()
        .write_columns(&tagged_path, &cols)
        .expect("write tagged kcol2");

    let reader = KcolV2Reader::open(&tagged_path).expect("open tagged kcol2");

    // Online RENAME: score -> rating (same id = 1)
    cat.rename_column("score", "rating").expect("rename");
    assert!(reader
        .read_column_with_catalog("score", Some(&cat))
        .expect("read old score")
        .is_none());
    let rating_col = reader
        .read_column_with_catalog("rating", Some(&cat))
        .expect("read renamed rating")
        .expect("rating resolves via ColumnId 1");
    assert_eq!(rating_col.len(), 3);
    let stats_renamed = reader.footer().column_stats_with_catalog(Some(&cat));
    assert!(stats_renamed.contains_key("rating"));
    assert!(!stats_renamed.contains_key("score"));

    // Online DROP `rating` (retires id = 1) + ADD `rating` (Utf8, id = 3): ZERO bleed-through!
    cat.drop_column("rating", 2).expect("drop rating");
    let new_rating = cat
        .add_column("rating", DType::Utf8, None, 3)
        .expect("readd rating");
    assert_eq!(new_rating.id, 3);
    assert!(reader
        .read_column_with_catalog("rating", Some(&cat))
        .expect("read readded rating on old file")
        .is_none());
    assert!(!reader
        .footer()
        .column_stats_with_catalog(Some(&cat))
        .contains_key("rating"));

    // 2. Write a pre-Slice-15 untagged KCOL v2 file (`column_id == 0`)
    let legacy_cols = vec![KcolV2Column::new(
        "legacy_score",
        DType::I64,
        vec![ScalarValue::I64(7), ScalarValue::I64(8)],
    )];
    KcolV2Writer::default()
        .write_columns(&legacy_path, &legacy_cols)
        .expect("write legacy kcol2");
    let legacy_reader = KcolV2Reader::open(&legacy_path).expect("open legacy kcol2");

    // Readable with empty catalog
    let empty_cat = ColumnCatalog::default();
    assert!(legacy_reader
        .read_column_with_catalog("legacy_score", Some(&empty_cat))
        .expect("read legacy")
        .is_some());

    // Adopt + RENAME binds untagged legacy column seamlessly
    let mut legacy_cat = ColumnCatalog::default();
    legacy_cat
        .adopt_legacy_column("legacy_score", DType::I64, 1)
        .expect("adopt");
    legacy_cat
        .rename_column("legacy_score", "modern_score")
        .expect("rename legacy");
    assert!(legacy_reader
        .read_column_with_catalog("modern_score", Some(&legacy_cat))
        .expect("read renamed legacy")
        .is_some());

    // DROP + ADD same name masks legacy untagged bytes permanently!
    legacy_cat
        .drop_column("modern_score", 2)
        .expect("drop legacy");
    legacy_cat
        .add_column("legacy_score", DType::Utf8, None, 3)
        .expect("readd legacy_score");
    assert!(legacy_reader
        .read_column_with_catalog("legacy_score", Some(&legacy_cat))
        .expect("masked legacy")
        .is_none());
}
