use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::clock::{Clock, ManualClock};
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateRequest, AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig,
    FieldSpec, FieldType, Filter, KallimaEngine, KallimaError, NamespaceSchema, PatchDoc, PatchTtl,
    QueryRequest, ScanRequest, SchemaMode, SnapshotRef, StorageConfig, UpsertDoc, VerifyOptions,
    WriteCondition,
};

fn make_doc(id: &str, text: &str, vec: Vec<f32>, attrs: Vec<(&str, AttrValue)>) -> UpsertDoc {
    UpsertDoc {
        id: id.to_string(),
        text: Some(text.to_string()),
        vector: Some(vec),
        attributes: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        ttl_secs: None,
        created_at_ms: None,
        ..Default::default()
    }
}

fn open_test_engine(
    obj_root: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    clock: Arc<ManualClock>,
) -> (KallimaEngine, Arc<StorageClient>) {
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root,
        },
        cache: CacheConfig {
            dir: cache_dir,
            max_disk_bytes: 128 * 1024 * 1024,
            max_hot_namespaces: 16,
            idle_unload_secs: 0,
            eventual_window_ms: 0,
            max_snapshot_handles: 4,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            // Aggressive 0-sec grace period to stress-test pinned snapshot & retention GC protection!
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        ..EngineConfig::default()
    };
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock, storage.clone()).unwrap();
    (engine, storage)
}

#[tokio::test]
async fn test_time_travel_epochs_tags_and_gc_protection() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let (engine, storage) =
        open_test_engine(obj_root.clone(), tmp.path().join("cache_a"), clock.clone());
    let ns = "ns_time_travel";

    // Epoch 1: initial docs (t = T0)
    let t0 = clock.now_ms();
    engine
        .upsert(
            ns,
            vec![
                make_doc(
                    "doc_1",
                    "rust serverless memory engine v1",
                    vec![1.0, 0.0, 0.0, 0.0],
                    vec![
                        ("version", AttrValue::I64(1)),
                        ("cat", AttrValue::String("core".into())),
                    ],
                ),
                make_doc(
                    "doc_2",
                    "distributed object store v1",
                    vec![0.0, 1.0, 0.0, 0.0],
                    vec![
                        ("version", AttrValue::I64(1)),
                        ("cat", AttrValue::String("storage".into())),
                    ],
                ),
            ],
        )
        .await
        .unwrap();
    let c1 = engine.compact(ns).await.unwrap();
    assert!(c1.performed);
    assert_eq!(c1.new_epoch, 1);

    // Pin "v1" at t = T0 + 1000
    clock.advance_ms(1_000);
    let pin_v1 = engine.pin_snapshot(ns, "v1", None).await.unwrap();
    assert_eq!(pin_v1.epoch, 1);

    // Record timestamp right after v1 (for TimestampMs time travel)
    let t_after_v1 = clock.now_ms();

    // Also test pin_snapshot auto-flushing uncompacted WALs + TTL expiry on a temporary pin
    clock.advance_ms(5_000);
    engine
        .upsert(
            ns,
            vec![make_doc(
                "doc_3",
                "temporary beta document",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![
                    ("version", AttrValue::I64(2)),
                    ("cat", AttrValue::String("beta".into())),
                ],
            )],
        )
        .await
        .unwrap();
    // Do NOT compact manually — pin_snapshot must auto-flush pending WAL first!
    let pin_temp = engine.pin_snapshot(ns, "temp_ttl", Some(30)).await.unwrap();
    assert!(pin_temp.expires_at_ms.is_some());
    assert_eq!(
        engine
            .count_at(
                ns,
                None,
                Some(SnapshotRef::Tag("temp_ttl".into())),
                ConsistencyLevel::Strong
            )
            .await
            .unwrap(),
        3
    );

    // Further destructive mutations at t + 10s: delete doc_1, mutate doc_2, add doc_4, then compact_full!
    clock.advance_ms(10_000);
    engine.delete(ns, vec!["doc_1".into()]).await.unwrap();
    engine
        .upsert(
            ns,
            vec![
                make_doc(
                    "doc_2",
                    "mutated storage engine v3",
                    vec![0.0, 1.0, 0.0, 0.0],
                    vec![
                        ("version", AttrValue::I64(3)),
                        ("cat", AttrValue::String("storage".into())),
                    ],
                ),
                make_doc(
                    "doc_4",
                    "fresh v3 document",
                    vec![0.0, 0.0, 0.0, 1.0],
                    vec![
                        ("version", AttrValue::I64(3)),
                        ("cat", AttrValue::String("new".into())),
                    ],
                ),
            ],
        )
        .await
        .unwrap();
    let c_full = engine.compact_full(ns).await.unwrap();
    assert!(c_full.performed);
    assert_eq!(c_full.live_docs, 3); // doc_2 (v3), doc_3, doc_4

    // Run aggressive orphan sweep (`min_age_secs = 0`) — must NEVER delete pinned "v1" artifacts!
    let sweep = engine.sweep_orphans(ns, 0).await.unwrap();
    assert_eq!(sweep.orphan_objects_deleted, 0);

    // fsck (`verify_namespace`) must report 100% healthy even with non-contiguous surviving pinned epoch 1!
    let fsck = engine
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        fsck.healthy,
        "expected healthy fsck with pinned snapshot, got issues: {:?}",
        fsck.issues
    );

    // Live queries reflect v3 state
    assert_eq!(
        engine
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        3
    );
    assert!(engine
        .get(ns, &["doc_1".into()], false, ConsistencyLevel::Strong)
        .await
        .unwrap()
        .is_empty());

    // Time Travel via Tag("v1"): exact historical docs, counts, aggregates, scans, and hybrid scores!
    assert_eq!(
        engine
            .count_at(
                ns,
                None,
                Some(SnapshotRef::Tag("v1".into())),
                ConsistencyLevel::Strong
            )
            .await
            .unwrap(),
        2
    );
    let hist_docs = engine
        .get_at(
            ns,
            &["doc_1".into(), "doc_2".into(), "doc_4".into()],
            Some(SnapshotRef::Tag("v1".into())),
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(hist_docs.len(), 2);
    assert_eq!(hist_docs[0].id, "doc_1");
    assert_eq!(hist_docs[1].id, "doc_2");
    assert_eq!(hist_docs[1].attributes["version"], AttrValue::I64(1));
    assert_eq!(
        hist_docs[0].vector.as_deref(),
        Some(&[1.0, 0.0, 0.0, 0.0][..])
    );

    // Hybrid query as_of Tag("v1"): doc_1 ranks #1 (exact BM25 + cosine 1.0); doc_2 ranks #2 (vector branch)
    let q_hist = engine
        .query(
            ns,
            QueryRequest {
                text: Some("serverless memory".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                top_k: 5,
                profile: true,
                as_of: Some(SnapshotRef::Tag("v1".into())),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let timing = q_hist.profile.as_ref().unwrap();
    assert!(
        timing.prepare_phase_us + timing.query_phase_us + timing.fetch_phase_us <= timing.total_us
    );
    assert_eq!(q_hist.results.len(), 2);
    assert_eq!(q_hist.results[0].id, "doc_1");
    assert!(q_hist.results[0].score > q_hist.results[1].score);

    // Pure BM25 query as_of Tag("v1") matches only doc_1
    let bm25_hist = engine
        .query(
            ns,
            QueryRequest {
                text: Some("serverless memory".into()),
                top_k: 5,
                as_of: Some(SnapshotRef::Tag("v1".into())),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(bm25_hist.results.len(), 1);
    assert_eq!(bm25_hist.results[0].id, "doc_1");

    // Aggregate & Scan as_of TimestampMs(t_after_v1)
    let agg_hist = engine
        .aggregate(
            ns,
            AggregateRequest {
                group_by: vec!["cat".into()],
                as_of: Some(SnapshotRef::TimestampMs(t_after_v1)),
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(agg_hist.total_matched, 2);
    assert_eq!(agg_hist.groups.len(), 2);

    let scan_hist = engine
        .scan(
            ns,
            ScanRequest {
                as_of: Some(SnapshotRef::Epoch(pin_v1.epoch)),
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    let scan_ids: Vec<&str> = scan_hist.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(scan_ids, vec!["doc_1", "doc_2"]);

    // Verify list_snapshots annotates epoch 1 with pinned tag "v1"
    let snaps = engine.list_snapshots(ns).await.unwrap();
    let ep1_info = snaps
        .iter()
        .find(|s| s.epoch == 1)
        .expect("epoch 1 retained");
    assert!(ep1_info.pinned_names.contains(&"v1".to_string()));
    assert_eq!(ep1_info.live_docs, 2);

    // Cold restart with fresh cache dir still serves Tag("v1") cleanly!
    let (cold_engine, _) = open_test_engine(
        obj_root.clone(),
        tmp.path().join("cache_cold"),
        clock.clone(),
    );
    let cold_hist = cold_engine
        .get_at(
            ns,
            &["doc_1".into()],
            Some(SnapshotRef::Tag("v1".into())),
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cold_hist.len(), 1);
    assert_eq!(cold_hist[0].id, "doc_1");

    // Advance clock past "temp_ttl" 30s expiration -> Tag("temp_ttl") now rejected as expired!
    clock.advance_ms(35_000);
    let expired_res = engine
        .count_at(
            ns,
            None,
            Some(SnapshotRef::Tag("temp_ttl".into())),
            ConsistencyLevel::Strong,
        )
        .await;
    assert!(matches!(expired_res, Err(KallimaError::InvalidArgument(_))));

    // Record segment count in object storage before unpinning "v1"
    let objs_before_unpin = storage.list_ns_object_metas(ns).await.unwrap();
    let segs_before_unpin = objs_before_unpin
        .iter()
        .filter(|o| o.rel_key.ends_with(".kseg"))
        .count();
    assert!(
        segs_before_unpin >= 2,
        "pinned v1 segment must still exist on disk"
    );

    // Unpin "v1" and run pure-GC compaction -> old pinned segment and manifests are reclaimed!
    assert!(engine.unpin_snapshot(ns, "v1").await.unwrap());
    assert!(!engine.unpin_snapshot(ns, "v1").await.unwrap());

    let gc_rep = engine.compact(ns).await.unwrap();
    assert!(gc_rep.performed, "expected pure-GC compaction after unpin");
    assert!(
        gc_rep.gc_deleted_objects >= 2,
        "expected >=2 deleted objects after unpinning v1, got {}",
        gc_rep.gc_deleted_objects
    );

    let objs_after_gc = storage.list_ns_object_metas(ns).await.unwrap();
    let segs_after_gc = objs_after_gc
        .iter()
        .filter(|o| o.rel_key.ends_with(".kseg"))
        .count();
    assert_eq!(
        segs_after_gc, 1,
        "only latest segment should remain after unpin + GC"
    );

    // Verify per-namespace retention_ms protects unpinned epochs even when gc_grace_period_secs == 0
    engine
        .set_namespace_retention(ns, Some(60_000))
        .await
        .unwrap();
    assert_eq!(
        engine.get_namespace_retention(ns).await.unwrap(),
        Some(60_000)
    );
    let before_ret_epoch = engine
        .list_snapshots(ns)
        .await
        .unwrap()
        .last()
        .unwrap()
        .epoch;
    clock.advance_ms(1_000);
    engine
        .upsert(
            ns,
            vec![make_doc(
                "doc_5",
                "retention test",
                vec![1.0, 0.0, 0.0, 0.0],
                vec![],
            )],
        )
        .await
        .unwrap();
    engine.compact_full(ns).await.unwrap();
    // Immediately after compaction (within 60s retention), `before_ret_epoch` is STILL queryable!
    assert!(engine
        .count_at(
            ns,
            None,
            Some(SnapshotRef::Epoch(before_ret_epoch)),
            ConsistencyLevel::Strong
        )
        .await
        .is_ok());

    // Advance clock past 60s retention -> pure-GC compaction reclaims it!
    clock.advance_ms(65_000);
    let ret_gc = engine.compact(ns).await.unwrap();
    assert!(ret_gc.performed && ret_gc.gc_deleted_objects >= 1);

    let final_fsck = engine
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        final_fsck.healthy,
        "final fsck issues: {:?}",
        final_fsck.issues
    );
    assert!(t0 < t_after_v1);
}

#[tokio::test]
async fn test_zero_rebuild_restore_namespace_and_continued_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_700_000_100_000));
    let (engine, _) = open_test_engine(
        obj_root.clone(),
        tmp.path().join("cache_main"),
        clock.clone(),
    );
    let ns = "ns_restore";

    // Epoch 1: known-good state with 2 docs
    engine
        .upsert(
            ns,
            vec![
                make_doc(
                    "k1",
                    "alpha baseline memory",
                    vec![1.0, 0.0, 0.0, 0.0],
                    vec![("stage", AttrValue::String("good".into()))],
                ),
                make_doc(
                    "k2",
                    "beta baseline memory",
                    vec![0.0, 1.0, 0.0, 0.0],
                    vec![("stage", AttrValue::String("good".into()))],
                ),
            ],
        )
        .await
        .unwrap();
    let c1 = engine.compact(ns).await.unwrap();
    assert_eq!(c1.new_epoch, 1);

    let pin = engine.pin_snapshot(ns, "known_good", None).await.unwrap();
    assert_eq!(pin.epoch, 1);

    // Corrupting mutations: delete k1, overwrite k2, add bad docs, compact, AND leave uncompacted WALs!
    clock.advance_ms(5_000);
    engine.delete(ns, vec!["k1".into()]).await.unwrap();
    engine
        .upsert(
            ns,
            vec![make_doc(
                "bad_compacted",
                "corrupted compacted data",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![("stage", AttrValue::String("bad".into()))],
            )],
        )
        .await
        .unwrap();
    let c2 = engine.compact_full(ns).await.unwrap();
    assert!(c2.new_epoch > 1);

    // Uncompacted post-compaction WALs that MUST be discarded cleanly by restore!
    clock.advance_ms(2_000);
    engine
        .upsert(
            ns,
            vec![make_doc(
                "bad_wal_only",
                "stale wal mutation after good",
                vec![0.0, 0.0, 0.0, 1.0],
                vec![("stage", AttrValue::String("bad_wal".into()))],
            )],
        )
        .await
        .unwrap();
    engine.delete(ns, vec!["k2".into()]).await.unwrap();
    assert_eq!(
        engine
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        2
    ); // bad_compacted + bad_wal_only

    // O(1) zero-rebuild restore to "known_good" (epoch 1)
    clock.advance_ms(2_000);
    let restored_manifest = engine
        .restore_namespace(ns, SnapshotRef::Tag("known_good".into()))
        .await
        .unwrap();
    assert!(restored_manifest.epoch > c2.new_epoch);
    assert_eq!(restored_manifest.total_live_docs(), 2);

    // Immediately verify Hot state matches epoch 1 EXACTLY (no stale WALs replayed!)
    assert_eq!(
        engine
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        2
    );
    let docs_hot = engine
        .get(
            ns,
            &[
                "k1".into(),
                "k2".into(),
                "bad_compacted".into(),
                "bad_wal_only".into(),
            ],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    let ids_hot: Vec<&str> = docs_hot.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids_hot, vec!["k1", "k2"]);
    assert_eq!(
        docs_hot[0].attributes["stage"],
        AttrValue::String("good".into())
    );

    // Verify Cold restart (brand new engine + empty cache) ALSO never replays discarded pre-restore WALs!
    let (cold_engine, _) = open_test_engine(
        obj_root.clone(),
        tmp.path().join("cache_cold"),
        clock.clone(),
    );
    assert_eq!(
        cold_engine
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        2
    );
    let cold_ids: Vec<String> = cold_engine
        .scan(ns, ScanRequest::default())
        .await
        .unwrap()
        .documents
        .into_iter()
        .map(|d| d.id)
        .collect();
    assert_eq!(cold_ids, vec!["k1", "k2"]);

    // Continue writing + patching + compacting after restore cleanly!
    clock.advance_ms(3_000);
    engine
        .upsert(
            ns,
            vec![make_doc(
                "k3_post_restore",
                "new memory after restore",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![("stage", AttrValue::String("recovered".into()))],
            )],
        )
        .await
        .unwrap();
    engine
        .patch(
            ns,
            vec![PatchDoc {
                id: "k1".into(),
                text: None,
                set_attributes: BTreeMap::from([(
                    "stage".into(),
                    AttrValue::String("patched".into()),
                )]),
                unset_attributes: vec![],
                ttl: PatchTtl::Keep,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    let c_post = engine.compact_full(ns).await.unwrap();
    assert!(c_post.performed);
    assert_eq!(c_post.live_docs, 3);

    let post_docs = engine
        .get(
            ns,
            &[
                "k1".into(),
                "k2".into(),
                "k3_post_restore".into(),
                "bad_wal_only".into(),
            ],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(post_docs.len(), 3);
    assert_eq!(
        post_docs[0].attributes["stage"],
        AttrValue::String("patched".into())
    );
    assert_eq!(
        post_docs[2].attributes["stage"],
        AttrValue::String("recovered".into())
    );

    let fsck = engine
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        fsck.healthy,
        "fsck after restore+write+compact had issues: {:?}",
        fsck.issues
    );
}

#[tokio::test]
async fn test_conditional_occ_doc_version_and_strict_schema_evolution() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_700_000_200_000));
    let (engine_a, _) =
        open_test_engine(obj_root.clone(), tmp.path().join("cache_a"), clock.clone());
    let (engine_b, _) =
        open_test_engine(obj_root.clone(), tmp.path().join("cache_b"), clock.clone());
    let ns = "ns_occ_schema";

    // --- Part A: Conditional Write OCC (`IfDocUpdatedAtEq` & `IfManifestEpochEq`) ---

    // 1. Insert-only (`expected_updated_at_ms: None`)
    let w1 = engine_a
        .upsert_if(
            ns,
            vec![make_doc(
                "shared",
                "initial agent state",
                vec![1.0, 0.0, 0.0, 0.0],
                vec![("owner", AttrValue::String("init".into()))],
            )],
            WriteCondition::IfDocUpdatedAtEq {
                id: "shared".into(),
                expected_updated_at_ms: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(w1.affected_count, 1);

    // Second insert-only on same doc must fail with PreconditionFailed!
    let dup = engine_a
        .upsert_if(
            ns,
            vec![make_doc(
                "shared",
                "duplicate",
                vec![1.0, 0.0, 0.0, 0.0],
                vec![],
            )],
            WriteCondition::IfDocUpdatedAtEq {
                id: "shared".into(),
                expected_updated_at_ms: None,
            },
        )
        .await;
    assert!(matches!(dup, Err(KallimaError::PreconditionFailed(_))));

    let orig_ts = engine_a
        .get(ns, &["shared".into()], false, ConsistencyLevel::Strong)
        .await
        .unwrap()[0]
        .updated_at_ms;

    // 2. Concurrent Agents racing `patch_if(IfDocUpdatedAtEq)` across BOTH engines on a frozen clock!
    let mut handles = Vec::new();
    for i in 0..8 {
        let eng = if i % 2 == 0 {
            engine_a.clone()
        } else {
            engine_b.clone()
        };
        let ns_owned = ns.to_string();
        handles.push(tokio::spawn(async move {
            eng.patch_if(
                &ns_owned,
                vec![PatchDoc {
                    id: "shared".into(),
                    text: None,
                    set_attributes: BTreeMap::from([(
                        "owner".into(),
                        AttrValue::String(format!("agent_{i}")),
                    )]),
                    unset_attributes: vec![],
                    ttl: PatchTtl::Keep,
                    ..Default::default()
                }],
                WriteCondition::IfDocUpdatedAtEq {
                    id: "shared".into(),
                    expected_updated_at_ms: Some(orig_ts),
                },
            )
            .await
        }));
    }

    let mut wins = 0usize;
    let mut precondition_failures = 0usize;
    for h in handles {
        match h.await.unwrap() {
            Ok(_) => wins += 1,
            Err(KallimaError::PreconditionFailed(_)) => precondition_failures += 1,
            Err(other) => panic!("unexpected error in concurrent CAS race: {other}"),
        }
    }
    assert_eq!(wins, 1, "EXACTLY 1 racing agent must win CAS");
    assert_eq!(
        precondition_failures, 7,
        "all other 7 agents must get PreconditionFailed"
    );

    let winner_doc = engine_a
        .get(ns, &["shared".into()], false, ConsistencyLevel::Strong)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert!(
        winner_doc.updated_at_ms > orig_ts,
        "winning CAS must strictly advance updated_at_ms"
    );

    // 3. `IfManifestEpochEq`: compact to epoch 1, verify matching epoch succeeds & stale epoch fails.
    let rep = engine_a.compact(ns).await.unwrap();
    assert_eq!(rep.new_epoch, 1);

    let stale_ep = engine_a
        .delete_if(
            ns,
            vec!["shared".into()],
            WriteCondition::IfManifestEpochEq { epoch: 0 },
        )
        .await;
    assert!(matches!(stale_ep, Err(KallimaError::PreconditionFailed(_))));

    engine_a
        .upsert_if(
            ns,
            vec![make_doc(
                "legacy_seg_doc",
                "built before strict schema existed",
                vec![0.0, 1.0, 0.0, 0.0],
                vec![
                    ("owner", AttrValue::String("legacy".into())),
                    ("score", AttrValue::I64(5)),
                ],
            )],
            WriteCondition::IfManifestEpochEq { epoch: 1 },
        )
        .await
        .unwrap();
    engine_a.compact_full(ns).await.unwrap();

    // --- Part B: Optional Strict Schema & Zero-Rewrite Schema Evolution ---

    // Record segment ID BEFORE setting schema to prove zero segment rewrite!
    let segs_before: Vec<String> = engine_a
        .list_snapshots(ns)
        .await
        .unwrap()
        .iter()
        .map(|s| format!("{}:{}", s.epoch, s.segment_count))
        .collect();
    assert!(!segs_before.is_empty());

    let schema_v1 = NamespaceSchema {
        mode: SchemaMode::Strict,
        fields: BTreeMap::from([
            (
                "owner".into(),
                FieldSpec {
                    field_type: FieldType::String,
                    nullable: false,
                    default_value: Some(AttrValue::String("unknown".into())),
                },
            ),
            (
                "score".into(),
                FieldSpec {
                    field_type: FieldType::F64,
                    nullable: false,
                    default_value: Some(AttrValue::F64(1.5)),
                },
            ),
            (
                "tier".into(),
                FieldSpec {
                    field_type: FieldType::String,
                    nullable: true,
                    default_value: Some(AttrValue::String("bronze".into())),
                },
            ),
        ]),
    };
    engine_a
        .set_namespace_schema(ns, Some(schema_v1.clone()))
        .await
        .unwrap();
    assert_eq!(
        engine_a.get_namespace_schema(ns).await.unwrap(),
        Some(schema_v1.clone())
    );

    // Legacy segment doc immediately serves `tier = "bronze"` default AND `score = F64(5.0)` widening
    // on `get`, `query`, and `scan` WITHOUT rewriting the legacy segment!
    let legacy_get = engine_a
        .get(
            ns,
            &["legacy_seg_doc".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        legacy_get.attributes["tier"],
        AttrValue::String("bronze".into())
    );
    assert_eq!(legacy_get.attributes["score"], AttrValue::F64(5.0));

    let legacy_query = engine_a
        .query(
            ns,
            QueryRequest {
                text: Some("before strict schema".into()),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(legacy_query.results[0].id, "legacy_seg_doc");
    assert_eq!(
        legacy_query.results[0].attributes["tier"],
        AttrValue::String("bronze".into())
    );

    let legacy_scan = engine_a
        .scan(
            ns,
            ScanRequest {
                filter: Some(Filter::Eq {
                    field: "owner".into(),
                    value: AttrValue::String("legacy".into()),
                }),
                attribute_projection: Some(vec!["tier".into()]),
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(legacy_scan.documents.len(), 1);
    assert_eq!(
        legacy_scan.documents[0].attributes.get("tier"),
        Some(&AttrValue::String("bronze".into()))
    );
    assert!(
        !legacy_scan.documents[0].attributes.contains_key("owner"),
        "column projection must not leak unprojected fields"
    );

    // Strict write validation:
    // 1. Unknown field rejected
    let unknown_err = engine_a
        .upsert(
            ns,
            vec![make_doc(
                "strict_bad_1",
                "unknown attr",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![("bogus_col", AttrValue::Bool(true))],
            )],
        )
        .await;
    assert!(matches!(unknown_err, Err(KallimaError::InvalidArgument(_))));

    // 2. Mismatched type rejected (`score` expects F64, got String)
    let type_err = engine_a
        .upsert(
            ns,
            vec![make_doc(
                "strict_bad_2",
                "wrong type",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![("score", AttrValue::String("not_a_float".into()))],
            )],
        )
        .await;
    assert!(matches!(type_err, Err(KallimaError::InvalidArgument(_))));

    // 3. Safe `I64 -> F64` widening coercion + automatic default fill accepted!
    engine_a
        .upsert(
            ns,
            vec![make_doc(
                "strict_ok",
                "valid coerced doc",
                vec![0.0, 0.0, 1.0, 0.0],
                vec![
                    ("owner", AttrValue::String("alice".into())),
                    ("score", AttrValue::I64(99)),
                ],
            )],
        )
        .await
        .unwrap();
    let strict_doc = engine_a
        .get(ns, &["strict_ok".into()], false, ConsistencyLevel::Strong)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(strict_doc.attributes["score"], AttrValue::F64(99.0));
    assert_eq!(
        strict_doc.attributes["tier"],
        AttrValue::String("bronze".into())
    );

    // 4. Patch unknown field or wrong type rejected in Strict mode
    let bad_patch = engine_a
        .patch(
            ns,
            vec![PatchDoc {
                id: "strict_ok".into(),
                text: None,
                set_attributes: BTreeMap::from([("score".into(), AttrValue::Bool(false))]),
                unset_attributes: vec![],
                ttl: PatchTtl::Keep,
                ..Default::default()
            }],
        )
        .await;
    assert!(matches!(bad_patch, Err(KallimaError::InvalidArgument(_))));

    // 5. Destructive schema narrowing (`F64 -> I64`) rejected in Strict mode!
    let mut bad_evolve = schema_v1.clone();
    bad_evolve.fields.insert(
        "score".into(),
        FieldSpec {
            field_type: FieldType::I64,
            nullable: false,
            default_value: Some(AttrValue::I64(1)),
        },
    );
    let narrow_err = engine_a.set_namespace_schema(ns, Some(bad_evolve)).await;
    assert!(matches!(narrow_err, Err(KallimaError::InvalidArgument(_))));

    // 6. Additive compatible evolution (new field with default_value) succeeds without segment rewrite!
    let mut good_evolve = schema_v1.clone();
    good_evolve.fields.insert(
        "region".into(),
        FieldSpec {
            field_type: FieldType::String,
            nullable: false,
            default_value: Some(AttrValue::String("sg".into())),
        },
    );
    engine_a
        .set_namespace_schema(ns, Some(good_evolve))
        .await
        .unwrap();
    let legacy_evolved = engine_a
        .get(
            ns,
            &["legacy_seg_doc".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        legacy_evolved.attributes["region"],
        AttrValue::String("sg".into())
    );
}

fn history_docs(n: usize) -> Vec<UpsertDoc> {
    (0..n)
        .map(|i| UpsertDoc {
            id: format!("id{i}"),
            text: Some(format!("historical document {i}")),
            ..UpsertDoc::default()
        })
        .collect()
}

#[tokio::test]
async fn test_manifest_response_lost_and_uncertain_readback_preserve_committed_data() {
    use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    let tmp = tempfile::tempdir().unwrap();
    let obj = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let (eng, _) = open_test_engine(obj.clone(), tmp.path().join("writer"), clock.clone());
    let ns = "lost_ack";
    eng.upsert(ns, history_docs(10)).await.unwrap();
    let injector = eng.fault_injector();
    injector.add_rule(FaultRule::once(
        FailpointKind::ManifestCasResponse,
        FaultAction::Http503,
    ));
    let committed = eng.compact(ns).await.unwrap();
    assert_eq!(injector.fired_count(FailpointKind::ManifestCasResponse), 1);
    assert_eq!(committed.live_docs, 10);
    let (cold, _) = open_test_engine(obj.clone(), tmp.path().join("cold"), clock.clone());
    assert!(
        cold.verify_namespace(ns, VerifyOptions::default())
            .await
            .unwrap()
            .healthy
    );
    assert_eq!(
        cold.count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        10
    );

    eng.delete(ns, vec!["id0".into()]).await.unwrap();
    injector.add_rule(FaultRule::once(
        FailpointKind::ManifestCasResponse,
        FaultAction::Http503,
    ));
    injector.add_rule(
        FaultRule::once(
            FailpointKind::ReadGet,
            FaultAction::StorageError("readback unavailable".into()),
        )
        .with_key_contains("manifests/000000000002.json"),
    );
    let err = eng.compact(ns).await.unwrap_err();
    assert!(err.to_string().contains("outcome unknown"), "{err}");
    assert_eq!(injector.fired_count(FailpointKind::ManifestCasResponse), 2);
    assert_eq!(injector.fired_count(FailpointKind::ReadGet), 1);
    let (cold, _) = open_test_engine(obj, tmp.path().join("cold_2"), clock);
    assert_eq!(
        cold.count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        9
    );
    // The failed readback also prevented immediate GC of the prior epoch and WAL.
    // Only those two objects may be swept. The newly referenced bitmap must survive.
    let swept = cold.sweep_orphans(ns, 0).await.unwrap();
    assert_eq!(swept.orphan_objects_deleted, 2);
    assert!(
        cold.verify_namespace(ns, VerifyOptions::default())
            .await
            .unwrap()
            .healthy
    );
}

#[tokio::test]
async fn test_restore_allocates_an_independent_deletion_bitmap() {
    let tmp = tempfile::tempdir().unwrap();
    let obj = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let (eng, _) = open_test_engine(obj.clone(), tmp.path().join("writer"), clock.clone());
    let ns = "bitmap";
    eng.upsert(ns, history_docs(10)).await.unwrap();
    eng.compact(ns).await.unwrap();
    eng.pin_snapshot(ns, "A", None).await.unwrap();
    eng.delete(ns, vec!["id1".into()]).await.unwrap();
    assert_eq!(eng.compact(ns).await.unwrap().updated_del_bitmaps, 1);
    eng.pin_snapshot(ns, "B", None).await.unwrap();
    eng.restore_namespace(ns, SnapshotRef::Tag("A".into()))
        .await
        .unwrap();
    eng.delete(ns, vec!["id2".into()]).await.unwrap();
    assert_eq!(eng.compact(ns).await.unwrap().updated_del_bitmaps, 1);
    let (cold, _) = open_test_engine(obj, tmp.path().join("cold"), clock);
    for (tag, expected) in [
        (Some("A"), vec!["id1", "id2"]),
        (Some("B"), vec!["id2"]),
        (None, vec!["id1"]),
    ] {
        let rows = cold
            .get_at(
                ns,
                &["id1".into(), "id2".into()],
                tag.map(|s| SnapshotRef::Tag(s.into())),
                false,
                ConsistencyLevel::Strong,
            )
            .await
            .unwrap();
        assert_eq!(
            rows.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            expected
        );
    }
    assert!(
        cold.verify_namespace(ns, VerifyOptions::default())
            .await
            .unwrap()
            .healthy
    );
}

#[tokio::test]
async fn test_wal_only_snapshot_rejects_expired_cursor() {
    let tmp = tempfile::tempdir().unwrap();
    let (eng, _) = open_test_engine(
        tmp.path().join("obj"),
        tmp.path().join("cache"),
        Arc::new(ManualClock::new(1_700_000_000_000)),
    );
    let ns = "cursor";
    eng.upsert(ns, history_docs(2)).await.unwrap();
    let page = eng
        .scan(
            ns,
            ScanRequest {
                limit: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(page.next_cursor.is_some());
    assert_eq!(page.snapshot.as_ref().unwrap().epoch, 0);
    eng.compact(ns).await.unwrap();
    let err = eng
        .scan(
            ns,
            ScanRequest {
                limit: 1,
                after_id: page.next_cursor,
                snapshot: page.snapshot,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "KLM-1006");
    assert_eq!(
        eng.count(ns, None, ConsistencyLevel::Strong).await.unwrap(),
        2
    );
}

#[tokio::test]
async fn test_branch_aborts_on_listed_manifest_or_wal_disappearing() {
    use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    let tmp = tempfile::tempdir().unwrap();
    let (eng, store) = open_test_engine(
        tmp.path().join("obj"),
        tmp.path().join("cache"),
        Arc::new(ManualClock::new(1_700_000_000_000)),
    );
    let ns = "source";
    eng.upsert(ns, history_docs(2)).await.unwrap();
    eng.compact(ns).await.unwrap();
    for doc in history_docs(4).into_iter().skip(2) {
        eng.upsert(ns, vec![doc]).await.unwrap();
    }
    for missing in [
        "source/manifests/000000000001.json",
        "source/wal/000000000003.wal",
    ] {
        eng.fault_injector().add_rule(
            FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
                .with_key_contains(missing),
        );
        let err = eng.branch_namespace(ns, "copy").await.unwrap_err();
        assert_eq!(err.code(), "KLM-1006");
        let state = store.inspect_namespace("copy").await.unwrap();
        assert!(
            !state.has_tombstone
                && state.latest_manifest_epoch.is_none()
                && state.wal_seqs.is_empty()
        );
        assert_eq!(eng.list_namespaces(None).await.unwrap(), vec![ns]);
    }
    // An error while staging the second WAL cannot publish the first WAL by itself.
    eng.fault_injector().add_rule(
        FaultRule::once(FailpointKind::WalPut, FaultAction::Enospc)
            .with_key_contains("copy/wal/000000000003.wal"),
    );
    assert!(eng.branch_namespace(ns, "copy").await.is_err());
    assert!(store.inspect_namespace("copy").await.unwrap().has_tombstone);
    assert_eq!(eng.list_namespaces(None).await.unwrap(), vec![ns]);
    eng.delete_namespace("copy").await.unwrap();
    let report = eng.branch_namespace(ns, "copy").await.unwrap();
    assert_eq!(report.copied_wal_count, 2);
    assert_eq!(
        eng.count("copy", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        4
    );
}
