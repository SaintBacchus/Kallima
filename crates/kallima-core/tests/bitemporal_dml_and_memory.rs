use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::cache::{AccessBuffer, MAX_ACCESS_BUFFER_ENTRIES};
use kallima_core::clock::ManualClock;
use kallima_core::config::{CacheConfig, CompactionConfig, EngineConfig, StorageConfig};
use kallima_core::dtype::ScalarValue;
use kallima_core::error::KallimaError;
use kallima_core::index::default_registry;
use kallima_core::plan::Expr;
use kallima_core::query::TimeDecayConfig;
use kallima_core::storage::kcol::{write_kcol, KcolReader};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateRequest, AttrValue, ConsistencyLevel, DeleteWhereRequest, Document, Filter,
    KallimaEngine, MultiQueryRequest, MultiQueryTarget, PatchWhereRequest, QueryRequest,
    ScanRequest, SnapshotRef, SupersedeRequest, UpsertDoc, ValidityScope, VerifyOptions,
    WriteCondition, MAX_BULK_DML_LIMIT,
};

fn unit_vec(idx: usize, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[idx % dim] = 1.0;
    v
}

fn open_local_engine(
    obj_root: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    clock: Arc<ManualClock>,
) -> KallimaEngine {
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root,
        },
        cache: CacheConfig {
            dir: cache_dir,
            max_hot_namespaces: 64,
            idle_unload_secs: 60,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        ..EngineConfig::default()
    };
    let storage = Arc::new(
        StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone()).expect("storage client"),
    );
    KallimaEngine::open_with(cfg, default_registry(), clock, storage).expect("open engine")
}

#[tokio::test]
async fn test_bitemporal_validity_2d_and_zero_overhead_kcol() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_root = tmp.path().join("obj");
    let cache1 = tmp.path().join("cache1");
    let cache2 = tmp.path().join("cache2");
    let clock = Arc::new(ManualClock::new(10_000));

    let eng = open_local_engine(obj_root.clone(), cache1, clock.clone());
    let ns = "bitemp_2d";

    // Four documents covering past, current, future, and unbounded intervals:
    // - past:    [1_000, 5_000)   (invalid at 10_000, valid at 1_000 & 4_999, invalid at 5_000)
    // - current: [5_000, 15_000)  (valid at 5_000 & 10_000, invalid at 15_000)
    // - future:  [20_000, +inf)   (invalid at 10_000, valid at 20_000)
    // - always:  (-inf, +inf)     (valid everywhere)
    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "past".to_string(),
                text: Some("quantum policy memorandum alpha".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "kind".to_string(),
                    AttrValue::String("fact".into()),
                )]),
                valid_from_ms: Some(1_000),
                valid_until_ms: Some(5_000),
                ..Default::default()
            },
            UpsertDoc {
                id: "current".to_string(),
                text: Some("quantum policy memorandum beta".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "kind".to_string(),
                    AttrValue::String("fact".into()),
                )]),
                valid_from_ms: Some(5_000),
                valid_until_ms: Some(15_000),
                ..Default::default()
            },
            UpsertDoc {
                id: "future".to_string(),
                text: Some("quantum policy memorandum gamma".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "kind".to_string(),
                    AttrValue::String("fact".into()),
                )]),
                valid_from_ms: Some(20_000),
                valid_until_ms: None,
                ..Default::default()
            },
            UpsertDoc {
                id: "always".to_string(),
                text: Some("quantum policy memorandum delta".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "kind".to_string(),
                    AttrValue::String("fact".into()),
                )]),
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert");

    // Verify half-open [valid_from_ms, valid_until_ms) semantics across delta, compacted, and cold restart!
    for stage in ["delta", "compacted", "cold_restart"] {
        let active_eng = if stage == "cold_restart" {
            open_local_engine(obj_root.clone(), cache2.clone(), clock.clone())
        } else {
            if stage == "compacted" {
                eng.compact_full(ns).await.expect("compact_full");
            }
            eng.clone()
        };

        // ValidityScope::Current at now=10_000 -> {always, current}
        let q_cur = active_eng
            .query(
                ns,
                QueryRequest {
                    text: Some("quantum policy".to_string()),
                    vector: Some(unit_vec(0, 8)),
                    top_k: 10,
                    validity: ValidityScope::Current,
                    ..Default::default()
                },
            )
            .await
            .expect("query current");
        let mut cur_ids: Vec<_> = q_cur.results.iter().map(|r| r.id.as_str()).collect();
        cur_ids.sort();
        assert_eq!(cur_ids, vec!["always", "current"], "stage={stage}");

        // Half-open boundary at t = 1_000 (inclusive start of `past`) -> {always, past}
        let s_1000 = active_eng
            .scan(
                ns,
                ScanRequest {
                    validity: ValidityScope::AtMs(1_000),
                    ..Default::default()
                },
            )
            .await
            .expect("scan 1000");
        let ids_1000: Vec<_> = s_1000.documents.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids_1000, vec!["always", "past"], "stage={stage}");

        // Half-open boundary at t = 5_000 (exclusive end of `past`, inclusive start of `current`) -> {always, current}
        let s_5000 = active_eng
            .scan(
                ns,
                ScanRequest {
                    validity: ValidityScope::AtMs(5_000),
                    ..Default::default()
                },
            )
            .await
            .expect("scan 5000");
        let ids_5000: Vec<_> = s_5000.documents.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids_5000, vec!["always", "current"], "stage={stage}");

        // Future boundary at t = 20_000 -> {always, future}
        let agg_20000 = active_eng
            .aggregate(
                ns,
                AggregateRequest {
                    group_by: vec!["kind".to_string()],
                    validity: ValidityScope::AtMs(20_000),
                    ..Default::default()
                },
            )
            .await
            .expect("agg 20000");
        assert_eq!(agg_20000.total_matched, 2, "stage={stage}");

        // ValidityScope::All -> all 4 alive docs
        let s_all = active_eng
            .scan(
                ns,
                ScanRequest {
                    validity: ValidityScope::All,
                    ..Default::default()
                },
            )
            .await
            .expect("scan all");
        assert_eq!(s_all.documents.len(), 4, "stage={stage}");
    }

    // True 2D Bi-Temporal: pin Transaction-Time snapshot "tx_v1" before deleting `past`,
    // then query `(as_of = "tx_v1", validity = AtMs(2_000))` vs `(as_of = None, validity = AtMs(2_000))`!
    eng.pin_snapshot(ns, "tx_v1", None)
        .await
        .expect("pin tx_v1");
    eng.delete(ns, vec!["past".to_string()])
        .await
        .expect("delete past");
    eng.compact_full(ns).await.expect("compact after delete");

    let q_2d_old_tx = eng
        .query(
            ns,
            QueryRequest {
                text: Some("quantum policy".to_string()),
                top_k: 10,
                as_of: Some(SnapshotRef::Tag("tx_v1".to_string())),
                validity: ValidityScope::AtMs(2_000),
                ..Default::default()
            },
        )
        .await
        .expect("2d query old tx");
    let mut ids_old_tx: Vec<_> = q_2d_old_tx.results.iter().map(|r| r.id.as_str()).collect();
    ids_old_tx.sort();
    assert_eq!(ids_old_tx, vec!["always", "past"]);

    let q_2d_cur_tx = eng
        .query(
            ns,
            QueryRequest {
                text: Some("quantum policy".to_string()),
                top_k: 10,
                as_of: None,
                validity: ValidityScope::AtMs(2_000),
                ..Default::default()
            },
        )
        .await
        .expect("2d query cur tx");
    let ids_cur_tx: Vec<_> = q_2d_cur_tx.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids_cur_tx, vec!["always"]);

    // Zero-overhead KCOL verification: when no bi-temporal or ACT-R fields are set,
    // `docs.kcol` writes 0 bytes of bi-temporal or ACT-R sections (`has_bitemporal == false`, `has_actr == false`).
    let plain_docs: Vec<Document> = (0..64)
        .map(|i| Document {
            id: format!("p_{i:03}"),
            text: Some(format!("plain document {i}")),
            vector: None,
            attributes: BTreeMap::from([("k".to_string(), AttrValue::I64(i))]),
            created_at_ms: 1_000 + i,
            updated_at_ms: 1_000 + i,
            expires_at_ms: None,
            ..Default::default()
        })
        .collect();
    let plain_kcol = tmp.path().join("plain.kcol");
    let plain_bytes = write_kcol(&plain_docs, &plain_kcol).expect("write plain kcol");
    let plain_reader = KcolReader::open(&plain_kcol).expect("open plain kcol");
    assert!(!plain_reader.has_bitemporal());
    assert!(!plain_reader.has_actr());
    assert_eq!(plain_reader.bitemporal(0), (None, None, None));
    assert_eq!(plain_reader.actr(0), (0, None, None));

    let mut bt_docs = plain_docs.clone();
    bt_docs[0].valid_from_ms = Some(100);
    bt_docs[0].valid_until_ms = Some(200);
    bt_docs[0].superseded_by = Some("p_001".to_string());
    bt_docs[0].access_count = 7;
    bt_docs[0].last_accessed_at_ms = Some(150);
    bt_docs[0].importance = Some(1.5);
    let bt_kcol = tmp.path().join("bt.kcol");
    let bt_bytes = write_kcol(&bt_docs, &bt_kcol).expect("write bt kcol");
    let bt_reader = KcolReader::open(&bt_kcol).expect("open bt kcol");
    assert!(bt_reader.has_bitemporal());
    assert!(bt_reader.has_actr());
    assert!(bt_bytes > plain_bytes);
    assert_eq!(
        bt_reader.bitemporal(0),
        (Some(100), Some(200), Some("p_001"))
    );
    assert_eq!(bt_reader.actr(0), (7, Some(150), Some(1.5)));
}

#[tokio::test]
async fn test_atomic_supersede_vector_preservation_occ_idempotency_and_lineage() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_root = tmp.path().join("obj");
    let cache1 = tmp.path().join("cache1");
    let cache2 = tmp.path().join("cache2");
    let clock = Arc::new(ManualClock::new(1_000));

    let eng = open_local_engine(obj_root.clone(), cache1, clock.clone());
    let ns = "agent_facts";

    let v_beijing = unit_vec(1, 8);
    let v_shanghai = unit_vec(2, 8);
    let v_tokyo = unit_vec(3, 8);

    eng.upsert(
        ns,
        vec![UpsertDoc {
            id: "fact_v1".to_string(),
            text: Some("Alice lives in Beijing China".to_string()),
            vector: Some(v_beijing.clone()),
            attributes: BTreeMap::from([(
                "entity".to_string(),
                AttrValue::String("alice_city".into()),
            )]),
            valid_from_ms: Some(1_000),
            importance: Some(0.5),
            ..Default::default()
        }],
    )
    .await
    .expect("upsert v1");

    // Advance clock and atomically supersede fact_v1 -> fact_v2 with durable idempotency_key
    clock.set_ms(2_000);
    let sup1 = eng
        .supersede(
            ns,
            SupersedeRequest {
                old_id: "fact_v1".to_string(),
                new_doc: UpsertDoc {
                    id: "fact_v2".to_string(),
                    text: Some("Alice moved to Shanghai China".to_string()),
                    vector: Some(v_shanghai.clone()),
                    attributes: BTreeMap::from([(
                        "entity".to_string(),
                        AttrValue::String("alice_city".into()),
                    )]),
                    importance: Some(0.8),
                    ..Default::default()
                },
                effective_at_ms: Some(2_000),
                idempotency_key: Some("move-shanghai-req-001".to_string()),
            },
        )
        .await
        .expect("supersede v1->v2");
    assert!(!sup1.deduplicated);
    assert_eq!(sup1.old_id, "fact_v1");
    assert_eq!(sup1.new_id, "fact_v2");
    assert_eq!(sup1.effective_at_ms, 2_000);

    // Double-supersede on already-superseded fact_v1 MUST fail with PreconditionFailed
    let double_err = eng
        .supersede(
            ns,
            SupersedeRequest {
                old_id: "fact_v1".to_string(),
                new_doc: UpsertDoc {
                    id: "fact_v2_branch".to_string(),
                    text: Some("conflicting branch".to_string()),
                    ..Default::default()
                },
                effective_at_ms: Some(2_100),
                idempotency_key: None,
            },
        )
        .await
        .expect_err("double supersede must fail");
    assert!(matches!(
        double_err,
        KallimaError::PreconditionFailed { .. }
    ));

    // Idempotent retry (even with a stale OCC condition that would otherwise fail!) MUST deduplicate with 0 WAL writes
    let puts_before_retry = eng.metrics().storage.puts;
    let retry1 = eng
        .supersede_if(
            ns,
            SupersedeRequest {
                old_id: "fact_v1".to_string(),
                new_doc: UpsertDoc {
                    id: "fact_v2".to_string(),
                    text: Some("Alice moved to Shanghai China".to_string()),
                    vector: Some(v_shanghai.clone()),
                    ..Default::default()
                },
                effective_at_ms: Some(2_000),
                idempotency_key: Some("move-shanghai-req-001".to_string()),
            },
            WriteCondition::IfDocUpdatedAtEq {
                id: "fact_v1".to_string(),
                expected_updated_at_ms: Some(1_000), // now stale!
            },
        )
        .await
        .expect("idempotent retry must succeed");
    assert!(retry1.deduplicated);
    assert_eq!(retry1.wal_seq, sup1.wal_seq);
    assert_eq!(retry1.new_id, "fact_v2");
    assert_eq!(eng.metrics().storage.puts, puts_before_retry);

    // OCC mismatch on live fact_v2 MUST reject cleanly
    let occ_err = eng
        .supersede_if(
            ns,
            SupersedeRequest {
                old_id: "fact_v2".to_string(),
                new_doc: UpsertDoc {
                    id: "fact_v3_bad".to_string(),
                    text: Some("stale attempt".to_string()),
                    ..Default::default()
                },
                effective_at_ms: Some(3_000),
                idempotency_key: None,
            },
            WriteCondition::IfDocUpdatedAtEq {
                id: "fact_v2".to_string(),
                expected_updated_at_ms: Some(999_999),
            },
        )
        .await
        .expect_err("stale OCC supersede must fail");
    assert!(matches!(occ_err, KallimaError::PreconditionFailed { .. }));

    // Valid second hop: fact_v2 -> fact_v3 at t = 3_000
    clock.set_ms(3_000);
    let v2_ts = eng
        .get(
            ns,
            &["fact_v2".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get v2")[0]
        .updated_at_ms;
    let sup2 = eng
        .supersede_if(
            ns,
            SupersedeRequest {
                old_id: "fact_v2".to_string(),
                new_doc: UpsertDoc {
                    id: "fact_v3".to_string(),
                    text: Some("Alice relocated to Tokyo Japan".to_string()),
                    vector: Some(v_tokyo.clone()),
                    attributes: BTreeMap::from([(
                        "entity".to_string(),
                        AttrValue::String("alice_city".into()),
                    )]),
                    ..Default::default()
                },
                effective_at_ms: Some(3_000),
                idempotency_key: Some("move-tokyo-req-002".to_string()),
            },
            WriteCondition::IfDocUpdatedAtEq {
                id: "fact_v2".to_string(),
                expected_updated_at_ms: Some(v2_ts),
            },
        )
        .await
        .expect("supersede v2->v3");
    assert!(!sup2.deduplicated);

    // Verify Current vs Historical vector search (lossless vector preservation!) AND 3-hop lineage
    // across uncompacted delta, compacted segment, and fresh cold-restarted engine!
    clock.set_ms(4_000);
    for stage in ["delta", "compacted", "cold_restart"] {
        let active_eng = if stage == "cold_restart" {
            open_local_engine(obj_root.clone(), cache2.clone(), clock.clone())
        } else {
            if stage == "compacted" {
                eng.compact_full(ns).await.expect("compact_full");
            }
            eng.clone()
        };

        // Current query returns ONLY fact_v3
        let cur = active_eng
            .query(
                ns,
                QueryRequest {
                    text: Some("Alice".to_string()),
                    top_k: 10,
                    validity: ValidityScope::Current,
                    ..Default::default()
                },
            )
            .await
            .expect("query current");
        assert_eq!(cur.results.len(), 1, "stage={stage}");
        assert_eq!(cur.results[0].id, "fact_v3", "stage={stage}");

        // Historical vector search at t = 1_500 finds superseded fact_v1 with exact cosine ~1.0!
        let hist_v1 = active_eng
            .query(
                ns,
                QueryRequest {
                    vector: Some(v_beijing.clone()),
                    top_k: 5,
                    rerank_exact: true,
                    include_vectors: true,
                    validity: ValidityScope::AtMs(1_500),
                    ..Default::default()
                },
            )
            .await
            .expect("historical vector query at 1500");
        assert_eq!(hist_v1.results.len(), 1, "stage={stage}");
        assert_eq!(hist_v1.results[0].id, "fact_v1", "stage={stage}");
        assert!(
            (hist_v1.results[0].vector_score.unwrap_or(0.0) - 1.0).abs() < 1e-4,
            "stage={stage}: expected lossless vector preservation, got {:?}",
            hist_v1.results[0].vector_score
        );
        assert_eq!(
            hist_v1.results[0].superseded_by.as_deref(),
            Some("fact_v2"),
            "stage={stage}"
        );
        assert_eq!(hist_v1.results[0].valid_until_ms, Some(2_000));

        // Multi-hop lineage from ANY node (root, middle, head) returns full ordered root->head chain!
        for probe in ["fact_v1", "fact_v2", "fact_v3"] {
            let chain = active_eng
                .lineage(ns, probe, ConsistencyLevel::Strong)
                .await
                .expect("lineage");
            assert_eq!(chain.requested_id, probe);
            let ids: Vec<_> = chain.entries.iter().map(|e| e.doc.id.as_str()).collect();
            assert_eq!(ids, vec!["fact_v1", "fact_v2", "fact_v3"], "stage={stage}");
            assert_eq!(chain.entries[0].depth_from_root, 0);
            assert!(!chain.entries[0].is_head);
            assert_eq!(chain.entries[1].depth_from_root, 1);
            assert!(!chain.entries[1].is_head);
            assert_eq!(chain.entries[2].depth_from_root, 2);
            assert!(chain.entries[2].is_head);
        }

        // Durable idempotency_key survives compaction + cold restart!
        if stage == "cold_restart" {
            let puts_before = active_eng.metrics().storage.puts;
            let cold_retry = active_eng
                .supersede(
                    ns,
                    SupersedeRequest {
                        old_id: "fact_v1".to_string(),
                        new_doc: UpsertDoc {
                            id: "fact_v2".to_string(),
                            text: Some("Alice moved to Shanghai China".to_string()),
                            ..Default::default()
                        },
                        effective_at_ms: Some(2_000),
                        idempotency_key: Some("move-shanghai-req-001".to_string()),
                    },
                )
                .await
                .expect("cold restart idempotency retry must deduplicate");
            assert!(cold_retry.deduplicated);
            assert_eq!(cold_retry.new_id, "fact_v2");
            assert_eq!(active_eng.metrics().storage.puts, puts_before);

            let fsck = active_eng
                .verify_namespace(ns, VerifyOptions::default())
                .await
                .expect("verify_namespace");
            assert!(fsck.healthy, "fsck issues: {:?}", fsck.issues);
        }
    }
}

#[tokio::test]
async fn test_conditioned_bulk_dml_delete_where_and_patch_where() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clock = Arc::new(ManualClock::new(50_000));
    let eng = open_local_engine(
        tmp.path().join("obj"),
        tmp.path().join("cache"),
        clock.clone(),
    );
    let ns = "bulk_dml";

    // Seed mixed records including a doc with NULL `score` & `tier` to verify Kleene NULL safety
    let v_keep = unit_vec(4, 8);
    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "d_null".to_string(),
                text: Some("missing score and tier should never match comparisons".to_string()),
                vector: Some(v_keep.clone()),
                attributes: BTreeMap::from([(
                    "status".to_string(),
                    AttrValue::String("draft".into()),
                )]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_low_1".to_string(),
                text: Some("low score candidate one".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([
                    ("score".to_string(), AttrValue::I64(10)),
                    ("tier".to_string(), AttrValue::String("free".into())),
                    ("status".to_string(), AttrValue::String("draft".into())),
                ]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_low_2".to_string(),
                text: Some("low score candidate two".to_string()),
                vector: Some(unit_vec(1, 8)),
                attributes: BTreeMap::from([
                    ("score".to_string(), AttrValue::I64(20)),
                    ("tier".to_string(), AttrValue::String("free".into())),
                    ("status".to_string(), AttrValue::String("draft".into())),
                ]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_low_3".to_string(),
                text: Some("low score candidate three".to_string()),
                vector: Some(unit_vec(2, 8)),
                attributes: BTreeMap::from([
                    ("score".to_string(), AttrValue::I64(30)),
                    ("tier".to_string(), AttrValue::String("free".into())),
                    ("status".to_string(), AttrValue::String("draft".into())),
                ]),
                ..Default::default()
            },
            UpsertDoc {
                id: "d_high".to_string(),
                text: Some("high score vip record".to_string()),
                vector: Some(v_keep.clone()),
                attributes: BTreeMap::from([
                    ("score".to_string(), AttrValue::I64(95)),
                    ("tier".to_string(), AttrValue::String("vip".into())),
                    ("status".to_string(), AttrValue::String("draft".into())),
                ]),
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert");
    eng.compact_full(ns).await.expect("compact");

    // 1. Over-limit (> MAX_BULK_DML_LIMIT) rejected cleanly
    let over_err = eng
        .delete_where(
            ns,
            DeleteWhereRequest {
                predicate: Expr::lt(Expr::col("score"), Expr::lit(ScalarValue::I64(50))),
                limit: MAX_BULK_DML_LIMIT + 1,
                ..DeleteWhereRequest::new(Expr::lit(ScalarValue::Bool(false)))
            },
        )
        .await
        .expect_err("limit > MAX_BULK_DML_LIMIT must fail");
    assert!(matches!(over_err, KallimaError::InvalidArgument(_)));

    // 2. Dry-run returns exact matched IDs without mutating or writing any WAL
    let dry = eng
        .delete_where(
            ns,
            DeleteWhereRequest {
                predicate: Expr::lt(Expr::col("score"), Expr::lit(ScalarValue::I64(50))),
                dry_run: true,
                limit: 10,
                validity: ValidityScope::Current,
                condition: WriteCondition::None,
            },
        )
        .await
        .expect("dry run");
    assert_eq!(dry.matched, 3);
    assert_eq!(dry.mutated, 0);
    assert_eq!(dry.wal_batches, 0);
    assert!(dry.dry_run);
    assert_eq!(dry.dry_run_ids, vec!["d_low_1", "d_low_2", "d_low_3"]);
    assert_eq!(
        eng.count(ns, None, ConsistencyLevel::Strong)
            .await
            .expect("count"),
        5
    );

    // 3. Stale epoch OCC condition rejected BEFORE committing any WAL
    let occ_err = eng
        .delete_where(
            ns,
            DeleteWhereRequest {
                predicate: Expr::lt(Expr::col("score"), Expr::lit(ScalarValue::I64(50))),
                condition: WriteCondition::IfManifestEpochEq { epoch: 999 },
                ..DeleteWhereRequest::new(Expr::lit(ScalarValue::Bool(false)))
            },
        )
        .await
        .expect_err("stale epoch OCC must fail");
    assert!(matches!(occ_err, KallimaError::PreconditionFailed { .. }));

    // 4. Truncated delete_where (`limit = 2` out of 3 matching) + Kleene NULL safety (`d_null` untouched!)
    let trunc_del = eng
        .delete_where(
            ns,
            DeleteWhereRequest {
                predicate: Expr::ne(
                    Expr::col("tier"),
                    Expr::lit(ScalarValue::Utf8("vip".into())),
                ),
                limit: 2,
                validity: ValidityScope::Current,
                condition: WriteCondition::None,
                dry_run: false,
            },
        )
        .await
        .expect("truncated delete_where");
    assert_eq!(trunc_del.matched, 2);
    assert_eq!(trunc_del.mutated, 2);
    assert!(trunc_del.truncated);
    assert_eq!(trunc_del.wal_batches, 1);

    // Verify `d_null` (NULL tier) and `d_high` (tier="vip") and remaining `d_low_3` survived!
    let survivors = eng
        .scan(ns, ScanRequest::default())
        .await
        .expect("scan survivors");
    let survivor_ids: Vec<_> = survivors.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(survivor_ids, vec!["d_high", "d_low_3", "d_null"]);

    // 5. Conditioned `patch_where` preserves lossless vectors and updates attributes + importance + valid_until_ms!
    let patch_rep = eng
        .patch_where(
            ns,
            PatchWhereRequest {
                predicate: Expr::eq(
                    Expr::col("status"),
                    Expr::lit(ScalarValue::Utf8("draft".into())),
                ),
                set_attributes: BTreeMap::from([(
                    "status".to_string(),
                    AttrValue::String("published".into()),
                )]),
                importance: Some(2.25),
                valid_until_ms: Some(9_000_000),
                ..PatchWhereRequest::new(Expr::lit(ScalarValue::Bool(false)))
            },
        )
        .await
        .expect("patch_where");
    assert_eq!(patch_rep.matched, 3);
    assert_eq!(patch_rep.mutated, 3);
    assert!(!patch_rep.truncated);
    assert_eq!(patch_rep.wal_batches, 1);

    eng.compact_full(ns).await.expect("compact after patch");
    let got_high = eng
        .get(ns, &["d_high".to_string()], true, ConsistencyLevel::Strong)
        .await
        .expect("get d_high");
    assert_eq!(got_high.len(), 1);
    assert_eq!(
        got_high[0].attributes.get("status"),
        Some(&AttrValue::String("published".into()))
    );
    assert_eq!(got_high[0].importance, Some(2.25));
    assert_eq!(got_high[0].valid_until_ms, Some(9_000_000));
    assert_eq!(got_high[0].vector.as_ref(), Some(&v_keep));

    // 6. Chunked WAL execution (`> BULK_DML_WAL_CHUNK_SIZE = 1_000` docs -> `wal_batches == 2`)
    let ns_chunk = "bulk_chunked";
    let docs: Vec<UpsertDoc> = (0..1_250)
        .map(|i| UpsertDoc {
            id: format!("c_{i:04}"),
            text: Some(format!("ephemeral trace {i}")),
            attributes: BTreeMap::from([(
                "bucket".to_string(),
                AttrValue::String("ephemeral".into()),
            )]),
            ..Default::default()
        })
        .collect();
    eng.upsert(ns_chunk, docs).await.expect("upsert 1250");
    eng.compact_full(ns_chunk).await.expect("compact 1250");

    let chunk_patch = eng
        .patch_where(
            ns_chunk,
            PatchWhereRequest {
                predicate: Expr::eq(
                    Expr::col("bucket"),
                    Expr::lit(ScalarValue::Utf8("ephemeral".into())),
                ),
                set_attributes: BTreeMap::from([("marked".to_string(), AttrValue::Bool(true))]),
                limit: 2_000,
                ..PatchWhereRequest::new(Expr::lit(ScalarValue::Bool(false)))
            },
        )
        .await
        .expect("chunked patch_where");
    assert_eq!(chunk_patch.matched, 1_250);
    assert_eq!(chunk_patch.mutated, 1_250);
    assert_eq!(chunk_patch.wal_batches, 2);
    assert!(!chunk_patch.truncated);

    let chunk_del = eng
        .delete_where(
            ns_chunk,
            DeleteWhereRequest {
                predicate: Expr::eq(Expr::col("marked"), Expr::lit(ScalarValue::Bool(true))),
                limit: 2_000,
                ..DeleteWhereRequest::new(Expr::lit(ScalarValue::Bool(false)))
            },
        )
        .await
        .expect("chunked delete_where");
    assert_eq!(chunk_del.matched, 1_250);
    assert_eq!(chunk_del.mutated, 1_250);
    assert_eq!(chunk_del.wal_batches, 2);
    assert_eq!(
        eng.count(ns_chunk, None, ConsistencyLevel::Strong)
            .await
            .expect("count after chunk del"),
        0
    );
}

#[tokio::test]
async fn test_actr_access_reinforced_decay_zero_put_reads_and_durable_flush() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let obj_root = tmp.path().join("obj");
    let cache1 = tmp.path().join("cache1");
    let cache2 = tmp.path().join("cache2");
    let clock = Arc::new(ManualClock::new(100_000));

    let eng = open_local_engine(obj_root.clone(), cache1, clock.clone());
    let ns = "actr_memory";

    // Two memories with identical text & vector, separated by 1 hour:
    // - `mem_old_hot` created at t = 100_000 with high importance (1.5)
    // - `mem_new_cold` created at t = 3_700_000 (1 hour fresher) with importance 0.0
    eng.upsert(
        ns,
        vec![
            UpsertDoc {
                id: "mem_old_hot".to_string(),
                text: Some("production postgres connection pool configuration guide".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "tag".to_string(),
                    AttrValue::String("hot_cand".into()),
                )]),
                created_at_ms: Some(100_000),
                importance: Some(1.5),
                ..Default::default()
            },
            UpsertDoc {
                id: "mem_new_cold".to_string(),
                text: Some("production postgres connection pool configuration guide".to_string()),
                vector: Some(unit_vec(0, 8)),
                attributes: BTreeMap::from([(
                    "tag".to_string(),
                    AttrValue::String("cold_cand".into()),
                )]),
                created_at_ms: Some(3_700_000),
                importance: Some(0.0),
                ..Default::default()
            },
        ],
    )
    .await
    .expect("upsert");
    eng.compact_full(ns).await.expect("compact initial");

    // Advance clock to 2 hours after mem_old_hot (1 hour after mem_new_cold)
    clock.set_ms(7_300_000);

    // Baseline plain time-decay (beta = 0, gamma = 0): fresher `mem_new_cold` ranks #1
    let plain = eng
        .query(
            ns,
            QueryRequest {
                text: Some("postgres connection pool".to_string()),
                vector: Some(unit_vec(0, 8)),
                top_k: 2,
                time_decay: Some(TimeDecayConfig {
                    half_life_secs: 3600.0,
                    weight: 0.9,
                    access_boost_beta: 0.0,
                    importance_boost_gamma: 0.0,
                }),
                record_access: false,
                ..Default::default()
            },
        )
        .await
        .expect("plain decay query");
    assert_eq!(plain.results[0].id, "mem_new_cold");
    assert_eq!(plain.results[1].id, "mem_old_hot");
    assert!(
        plain.results[0].score > plain.results[1].score * 1.4,
        "plain decay must strongly favor 1h fresher doc, got {} vs {}",
        plain.results[0].score,
        plain.results[1].score
    );

    // Reinforce `mem_old_hot` 5 times via `record_access = true`: MUST perform STRICTLY 0 OSS PUTs!
    let puts_before_reads = eng.metrics().storage.puts;
    for _ in 0..5 {
        let r = eng
            .query(
                ns,
                QueryRequest {
                    text: Some("postgres connection pool".to_string()),
                    filter: Some(Filter::Eq {
                        field: "tag".to_string(),
                        value: AttrValue::String("hot_cand".into()),
                    }),
                    top_k: 1,
                    record_access: true,
                    ..Default::default()
                },
            )
            .await
            .expect("record_access read");
        assert_eq!(r.results.len(), 1);
        assert_eq!(r.results[0].id, "mem_old_hot");
    }
    assert_eq!(
        eng.metrics().storage.puts,
        puts_before_reads,
        "record_access=true reads MUST issue 0 object storage PUTs"
    );

    // Read-your-own-reinforcement is immediately visible via `get()`
    let hot_doc = eng
        .get(
            ns,
            &["mem_old_hot".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get mem_old_hot");
    assert_eq!(hot_doc[0].access_count, 5);
    assert_eq!(hot_doc[0].last_accessed_at_ms, Some(7_300_000));

    // ACT-R decay (beta = 1.5, gamma = 1.0): reinforced `mem_old_hot` now OUTRANKS fresher `mem_new_cold`!
    let actr = eng
        .query(
            ns,
            QueryRequest {
                text: Some("postgres connection pool".to_string()),
                vector: Some(unit_vec(0, 8)),
                top_k: 2,
                time_decay: Some(TimeDecayConfig {
                    half_life_secs: 3600.0,
                    weight: 0.9,
                    access_boost_beta: 1.5,
                    importance_boost_gamma: 1.0,
                }),
                record_access: false,
                ..Default::default()
            },
        )
        .await
        .expect("actr decay query");
    assert_eq!(actr.results[0].id, "mem_old_hot");
    assert_eq!(actr.results[0].access_count, 5);
    assert!(actr.results[0].score > actr.results[1].score * 1.4);

    // Opportunistic piggyback flush on next write (must NOT double-count!)
    clock.set_ms(7_310_000);
    eng.upsert(
        ns,
        vec![UpsertDoc {
            id: "unrelated_doc".to_string(),
            text: Some("unrelated bookkeeping note".to_string()),
            ..Default::default()
        }],
    )
    .await
    .expect("piggyback write");
    let after_piggyback = eng
        .get(
            ns,
            &["mem_old_hot".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get after piggyback");
    assert_eq!(
        after_piggyback[0].access_count, 5,
        "piggybacked WAL flush must not double-count"
    );

    // Record 3 more accesses (total = 8), then flush directly via compact_full (must not double-count!)
    clock.set_ms(7_320_000);
    for _ in 0..3 {
        let _ = eng
            .query(
                ns,
                QueryRequest {
                    text: Some("postgres connection pool".to_string()),
                    filter: Some(Filter::Eq {
                        field: "tag".to_string(),
                        value: AttrValue::String("hot_cand".into()),
                    }),
                    top_k: 1,
                    record_access: true,
                    ..Default::default()
                },
            )
            .await
            .expect("3 more reads");
    }
    eng.compact_full(ns)
        .await
        .expect("compact_full flushing access buffer");
    let after_compact = eng
        .get(
            ns,
            &["mem_old_hot".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("get after compact");
    assert_eq!(after_compact[0].access_count, 8);
    assert_eq!(after_compact[0].last_accessed_at_ms, Some(7_320_000));

    // Cold restart on empty cache dir: durable access_count = 8 and importance = 1.5 survive!
    let cold_eng = open_local_engine(obj_root.clone(), cache2, clock.clone());
    let cold_doc = cold_eng
        .get(
            ns,
            &["mem_old_hot".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .expect("cold get");
    assert_eq!(cold_doc[0].access_count, 8);
    assert_eq!(cold_doc[0].last_accessed_at_ms, Some(7_320_000));
    assert_eq!(cold_doc[0].importance, Some(1.5));

    // Two-phase AccessBuffer invariant test: bounded 4,096-entry FIFO cap + rollback/commit safety
    let mut buf = AccessBuffer::default();
    for i in 0..(MAX_ACCESS_BUFFER_ENTRIES + 200) {
        buf.record(&format!("doc_{i:05}"), 1_000 + i as i64);
    }
    assert_eq!(buf.len(), MAX_ACCESS_BUFFER_ENTRIES);
    let claimed = buf.begin_flush();
    assert_eq!(claimed.len(), MAX_ACCESS_BUFFER_ENTRIES);
    // Peek during in-flight remains monotonic (no transient drop!)
    let sample_id = format!("doc_{:05}", MAX_ACCESS_BUFFER_ENTRIES + 199);
    assert_eq!(buf.peek(&sample_id).map(|(c, _)| c), Some(1));
    // Rollback preserves entries without losing or doubling them
    buf.rollback_flush(&claimed);
    assert_eq!(buf.len(), MAX_ACCESS_BUFFER_ENTRIES);
    assert_eq!(buf.peek(&sample_id).map(|(c, _)| c), Some(1));
    // Commit clears only the flushed batch while keeping concurrent new arrivals
    let claimed2 = buf.begin_flush();
    buf.record(&sample_id, 999_999);
    assert_eq!(buf.peek(&sample_id), Some((2, 999_999)));
    buf.commit_flush(&claimed2);
    assert_eq!(buf.peek(&sample_id), Some((1, 999_999)));
}

#[tokio::test]
async fn test_bitemporal_and_actr_multi_query_and_branch() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let clock = Arc::new(ManualClock::new(5_000));
    let eng = open_local_engine(
        tmp.path().join("obj"),
        tmp.path().join("cache"),
        clock.clone(),
    );

    eng.upsert(
        "ns_a",
        vec![UpsertDoc {
            id: "a1".to_string(),
            text: Some("agent episodic memory fact".to_string()),
            vector: Some(unit_vec(0, 8)),
            valid_from_ms: Some(1_000),
            importance: Some(2.0),
            ..Default::default()
        }],
    )
    .await
    .expect("upsert ns_a");
    eng.supersede(
        "ns_a",
        SupersedeRequest {
            old_id: "a1".to_string(),
            new_doc: UpsertDoc {
                id: "a2".to_string(),
                text: Some("agent episodic memory updated".to_string()),
                vector: Some(unit_vec(1, 8)),
                importance: Some(2.5),
                ..Default::default()
            },
            effective_at_ms: Some(4_000),
            idempotency_key: None,
        },
    )
    .await
    .expect("supersede a1->a2");
    eng.compact_full("ns_a").await.expect("compact ns_a");

    // Branch preserves bi-temporal & ACT-R metadata cleanly
    eng.branch_namespace("ns_a", "ns_b")
        .await
        .expect("branch ns_a -> ns_b");

    // Historical multi_query at t = 2_000 sees `a1` across both namespaces AND records access!
    let mq = eng
        .multi_query(MultiQueryRequest {
            targets: vec![MultiQueryTarget::new("ns_a"), MultiQueryTarget::new("ns_b")],
            text: Some("agent episodic memory".to_string()),
            top_k: 4,
            validity: ValidityScope::AtMs(2_000),
            record_access: true,
            ..Default::default()
        })
        .await
        .expect("multi_query historical");
    assert_eq!(mq.results.len(), 2);
    assert!(mq.results.iter().all(|h| h.doc.id == "a1"));

    let a1_after = eng
        .get("ns_a", &["a1".to_string()], false, ConsistencyLevel::Strong)
        .await
        .expect("get a1");
    assert_eq!(a1_after[0].access_count, 1);
    assert_eq!(a1_after[0].importance, Some(2.0));
}
