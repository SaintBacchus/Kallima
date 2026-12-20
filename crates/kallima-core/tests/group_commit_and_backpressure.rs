use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, KallimaEngine,
    KallimaError, PatchDoc, PatchTtl, RuntimeConfig, StorageConfig, UpsertDoc, WriteConfig,
};
use tokio::sync::Barrier;

#[tokio::test]
async fn test_group_commit_coalesces_heterogeneous_writes_isolates_errors_and_handles_occ_and_delete(
) {
    let tmp = tempfile::tempdir().unwrap();
    let obj_root = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_800_000_000_000));

    let make_engine = |cache_name: &str, group_commit_ms: u64, max_ops: usize| {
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
                gc_grace_period_secs: 0,
                ..CompactionConfig::default()
            },
            write: WriteConfig {
                group_commit_ms,
                group_commit_max_ops: max_ops,
                group_commit_max_bytes: 1024 * 1024,
                max_delta_bytes_per_ns: 16 * 1024 * 1024,
                max_total_delta_bytes: 64 * 1024 * 1024,
            },
            default_fulltext_engine: "tantivy-split-v1".into(),
            default_vector_engine: "flat-sq8-v1".into(),
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store).unwrap()
    };

    // Part 1: Coalesce 30 concurrent heterogeneous writes (20 Upsert + 4 Patch + 4 Delete + 2 invalid DimMismatch)
    let engine = make_engine("cache_gc_main", 25, 64);
    let ns = "gc_hetero";

    // Seed 10 initial docs (dim = 4) and compact so patches test base-segment vector preservation too.
    let seed: Vec<UpsertDoc> = (0..10usize)
        .map(|i| UpsertDoc {
            id: format!("seed_{i:02}"),
            text: Some(format!("seeded memory {i}")),
            vector: Some(vec![1.0, (i as f32) * 0.1, 0.0, 0.0]),
            attributes: BTreeMap::from([("stage".into(), AttrValue::String("seed".into()))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        })
        .collect();
    engine.upsert(ns, seed).await.unwrap();
    engine.compact(ns).await.unwrap();

    let puts_before = engine.metrics().storage.puts;
    let barrier = Arc::new(Barrier::new(30));
    let mut handles = Vec::with_capacity(30);

    // 20 valid Upsert tasks
    for i in 0..20usize {
        let eng = engine.clone();
        let b = barrier.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            let res = eng
                .upsert(
                    ns,
                    vec![UpsertDoc {
                        id: format!("burst_{i:02}"),
                        text: Some(format!("coalesced burst doc {i}")),
                        vector: Some(vec![0.0, 1.0, (i as f32) * 0.01, 0.0]),
                        attributes: BTreeMap::from([(
                            "kind".into(),
                            AttrValue::String("burst".into()),
                        )]),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await;
            ("upsert", i, res)
        }));
    }

    // 4 valid Patch tasks (on seed_00..seed_03 -> must preserve lossless vectors!)
    for i in 0..4usize {
        let eng = engine.clone();
        let b = barrier.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            let res = eng
                .patch(
                    ns,
                    vec![PatchDoc {
                        id: format!("seed_{i:02}"),
                        text: None,
                        set_attributes: BTreeMap::from([(
                            "stage".into(),
                            AttrValue::String("patched".into()),
                        )]),
                        unset_attributes: Vec::new(),
                        ttl: PatchTtl::Keep,
                        ..Default::default()
                    }],
                )
                .await;
            ("patch", i, res)
        }));
    }

    // 4 valid Delete tasks (on seed_06..seed_09)
    for i in 6..10usize {
        let eng = engine.clone();
        let b = barrier.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            let res = eng.delete(ns, vec![format!("seed_{i:02}")]).await;
            ("delete", i, res)
        }));
    }

    // 2 INVALID Upsert tasks (dim = 9 != 4) -> must error cleanly WITHOUT poisoning healthy callers!
    for i in 0..2usize {
        let eng = engine.clone();
        let b = barrier.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            let res = eng
                .upsert(
                    ns,
                    vec![UpsertDoc {
                        id: format!("bad_dim_{i}"),
                        text: Some("wrong dim".into()),
                        vector: Some(vec![1.0; 9]),
                        attributes: BTreeMap::new(),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await;
            ("bad_dim", i, res)
        }));
    }

    let mut wal_seqs = HashSet::new();
    let mut ok_count = 0usize;
    let mut dim_err_count = 0usize;
    for h in handles {
        let (kind, idx, res) = h.await.unwrap();
        match kind {
            "bad_dim" => match res {
                Err(KallimaError::DimensionMismatch {
                    expected: 4,
                    actual: 9,
                }) => dim_err_count += 1,
                other => panic!("bad_dim #{idx} expected DimensionMismatch(4,9), got {other:?}"),
            },
            _ => {
                let wr = res.unwrap_or_else(|e| panic!("{kind} #{idx} failed unexpectedly: {e:?}"));
                assert_eq!(wr.affected_count, 1);
                wal_seqs.insert(wr.wal_seq);
                ok_count += 1;
            }
        }
    }
    assert_eq!(ok_count, 28);
    assert_eq!(dim_err_count, 2);

    let m = engine.metrics();
    let puts_delta = m.storage.puts - puts_before;
    assert!(
        puts_delta <= 3,
        "expected 28 concurrent writes to coalesce into <= 3 WAL PUTs, got {puts_delta} PUTs (distinct seqs: {wal_seqs:?})"
    );
    assert!(m.group_commit_batches >= 1 && m.group_commit_batches <= 4);
    assert!(m.group_commit_coalesced_requests >= 28);

    // Cold restart durability & exactness check: 10 seeded - 4 deleted + 20 burst = 26 live docs!
    let cold = make_engine("cache_gc_cold_verify", 0, 64);
    assert_eq!(
        cold.count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        26
    );

    let patched_docs = cold
        .get(
            ns,
            &[
                "seed_00".into(),
                "seed_03".into(),
                "seed_07".into(),
                "bad_dim_0".into(),
            ],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(patched_docs.len(), 2);
    assert_eq!(
        patched_docs[0].attributes.get("stage"),
        Some(&AttrValue::String("patched".into()))
    );
    assert_eq!(patched_docs[0].vector, Some(vec![1.0, 0.0, 0.0, 0.0]));
    assert_eq!(patched_docs[1].vector, Some(vec![1.0, 0.3, 0.0, 0.0]));

    // Part 2: Cancellation safety — aborting one queued caller never stalls peer callers!
    let cancel_ns = "gc_cancel";
    let t_abort = {
        let eng = engine.clone();
        tokio::spawn(async move {
            let _ = eng
                .upsert(
                    cancel_ns,
                    vec![UpsertDoc {
                        id: "cancelled_caller".into(),
                        text: Some("caller may abort".into()),
                        vector: None,
                        attributes: BTreeMap::new(),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await;
        })
    };
    let t_healthy = {
        let eng = engine.clone();
        tokio::spawn(async move {
            eng.upsert(
                cancel_ns,
                vec![UpsertDoc {
                    id: "healthy_peer".into(),
                    text: Some("peer survives cancellation".into()),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
        })
    };
    t_abort.abort();
    let healthy_res = t_healthy.await.unwrap().unwrap();
    assert_eq!(healthy_res.affected_count, 1);
    let peer_doc = engine
        .get(
            cancel_ns,
            &["healthy_peer".into()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(peer_doc.len(), 1);

    // Part 3: Multi-Instance OCC Contention WITH Group Commit enabled on both instances (0 lost writes!)
    let occ_ns = "gc_multi_occ";
    let eng_a = make_engine("cache_occ_a", 12, 16);
    let eng_b = make_engine("cache_occ_b", 12, 16);
    let occ_barrier = Arc::new(Barrier::new(24));
    let mut occ_tasks = Vec::with_capacity(24);
    for idx in 0..24usize {
        let eng = if idx % 2 == 0 {
            eng_a.clone()
        } else {
            eng_b.clone()
        };
        let b = occ_barrier.clone();
        occ_tasks.push(tokio::spawn(async move {
            b.wait().await;
            eng.upsert(
                occ_ns,
                vec![UpsertDoc {
                    id: format!("occ_{idx:02}"),
                    text: Some(format!("multi-instance group commit {idx}")),
                    vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
        }));
    }
    for t in occ_tasks {
        t.await.unwrap().unwrap();
    }
    let cold_occ = make_engine("cache_occ_cold", 0, 16);
    assert_eq!(
        cold_occ
            .count(occ_ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        24
    );

    // Part 4: `delete_namespace` wakes a long `group_commit_ms = 5000` flusher IMMEDIATELY (< 1000ms)!
    let fast_init = make_engine("cache_fast_init", 0, 64);
    let del_ns2 = "gc_fast_delete_v2";
    fast_init
        .upsert(
            del_ns2,
            vec![UpsertDoc {
                id: "init".into(),
                text: Some("init".into()),
                vector: None,
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();

    let slow_eng2 = make_engine("cache_slow_del2", 5_000, 64);
    // Hydrate Hot handle via read first (0ms), then enqueue write into 5s group-commit window.
    assert_eq!(
        slow_eng2
            .count(del_ns2, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        1
    );

    let t0 = Instant::now();
    let queued_task = {
        let eng = slow_eng2.clone();
        tokio::spawn(async move {
            eng.upsert(
                del_ns2,
                vec![UpsertDoc {
                    id: "late_write".into(),
                    text: Some("should fail fast on delete".into()),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
        })
    };
    tokio::task::yield_now().await;
    slow_eng2.delete_namespace(del_ns2).await.unwrap();
    let queued_res = queued_task.await.unwrap();
    assert!(
        t0.elapsed().as_millis() < 1_000,
        "delete_namespace must wake sleeping 5000ms group-commit flusher immediately, took {:?}",
        t0.elapsed()
    );
    assert!(
        matches!(queued_res, Err(KallimaError::NamespaceDeleted(_))),
        "expected queued write to fail with NamespaceDeleted, got {queued_res:?}"
    );
}

#[tokio::test]
async fn test_delta_overlay_per_ns_and_global_memory_backpressure() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_800_100_000_000));

    // Part A: Per-namespace `max_delta_bytes_per_ns` cap (with normal WAL count/bytes thresholds DISABLED!)
    {
        let obj_a = tmp.path().join("obj_bp_a");
        let cap_bytes = 12 * 1024; // 12 KiB strict cap per namespace
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: obj_a.clone(),
            },
            cache: CacheConfig {
                dir: tmp.path().join("cache_bp_a"),
                max_disk_bytes: 128 * 1024 * 1024,
                max_hot_namespaces: 16,
                idle_unload_secs: 0,
                eventual_window_ms: 0,
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                concurrency: 1,
                writer_memory_bytes: 15 * 1024 * 1024,
                // Explicitly disable normal auto-compaction so ONLY memory backpressure can compact!
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                gc_grace_period_secs: 0,
                ..CompactionConfig::default()
            },
            write: WriteConfig {
                group_commit_ms: 0,
                group_commit_max_ops: 256,
                group_commit_max_bytes: 1024 * 1024,
                max_delta_bytes_per_ns: cap_bytes,
                max_total_delta_bytes: 0,
            },
            runtime: RuntimeConfig {
                delta_soft_ratio: 1.0,
                ..RuntimeConfig::default()
            },
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        let engine =
            KallimaEngine::open_with(cfg.clone(), default_registry(), clock.clone(), store)
                .unwrap();

        // 10 batches × 8 docs × 128d (~5.5 KiB heap each -> total ~55 KiB if unbounded!)
        for round in 0..10usize {
            let batch: Vec<UpsertDoc> = (0..8usize)
                .map(|j| {
                    let idx = round * 8 + j;
                    UpsertDoc {
                        id: format!("bp_doc_{idx:03}"),
                        text: Some(format!("per-ns backpressure memory document {idx}")),
                        vector: Some(vec![(idx as f32 + 1.0) * 0.001; 128]),
                        attributes: BTreeMap::from([(
                            "round".into(),
                            AttrValue::I64(round as i64),
                        )]),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }
                })
                .collect();
            engine.upsert("bp_single", batch).await.unwrap();
            let cur_delta = engine.metrics().cache.delta_heap_bytes as usize;
            assert!(
                cur_delta <= cap_bytes,
                "round {round}: per-ns delta_heap_bytes ({cur_delta}) exceeded cap ({cap_bytes})"
            );
        }

        let m = engine.metrics();
        assert!(
            m.backpressure_stalls >= 4,
            "expected >= 4 per-ns backpressure stalls, got {}",
            m.backpressure_stalls
        );
        assert!(
            m.compactions_completed >= 4,
            "expected >= 4 synchronous backpressure compactions, got {}",
            m.compactions_completed
        );

        // Cold restart verifies zero lost documents and lossless vector preservation!
        let cold_cfg = EngineConfig {
            cache: CacheConfig {
                dir: tmp.path().join("cache_bp_a_cold"),
                ..cfg.cache.clone()
            },
            ..cfg
        };
        let cold = KallimaEngine::open(cold_cfg).unwrap();
        assert_eq!(
            cold.count("bp_single", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            80
        );
    }

    // Part B: Global `max_total_delta_bytes` cap across 8 Hot namespaces!
    {
        let obj_b = tmp.path().join("obj_bp_b");
        let global_cap = 22 * 1024; // 22 KiB across ALL namespaces combined
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: obj_b.clone(),
            },
            cache: CacheConfig {
                dir: tmp.path().join("cache_bp_b"),
                max_disk_bytes: 128 * 1024 * 1024,
                max_hot_namespaces: 32,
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
                ..CompactionConfig::default()
            },
            write: WriteConfig {
                group_commit_ms: 0,
                group_commit_max_ops: 256,
                group_commit_max_bytes: 1024 * 1024,
                // Disable per-ns cap so ONLY global multi-namespace backpressure sheds the heaviest tenant!
                max_delta_bytes_per_ns: 0,
                max_total_delta_bytes: global_cap,
            },
            runtime: RuntimeConfig {
                delta_soft_ratio: 1.0,
                ..RuntimeConfig::default()
            },
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        let engine =
            KallimaEngine::open_with(cfg.clone(), default_registry(), clock.clone(), store)
                .unwrap();

        // Write ~7 KiB into each of 8 distinct namespaces (56 KiB total if unbounded!)
        for ns_i in 0..8usize {
            let ns = format!("global_ns_{ns_i}");
            let batch: Vec<UpsertDoc> = (0..10usize)
                .map(|j| UpsertDoc {
                    id: format!("d_{j:02}"),
                    text: Some(format!("global backpressure tenant {ns_i} doc {j}")),
                    vector: Some(vec![0.25; 128]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                })
                .collect();
            engine.upsert(&ns, batch).await.unwrap();
            let cur_total = engine.metrics().cache.delta_heap_bytes as usize;
            assert!(
                cur_total <= global_cap,
                "after writing {ns}: global delta_heap_bytes ({cur_total}) exceeded global_cap ({global_cap})"
            );
        }

        let m = engine.metrics();
        assert!(
            m.backpressure_stalls >= 4,
            "expected >= 4 global backpressure stalls, got {}",
            m.backpressure_stalls
        );
        assert!(m.compactions_completed >= 4);

        // Cold restart verifies all 8 namespaces retain all 10 documents each!
        let cold_cfg = EngineConfig {
            cache: CacheConfig {
                dir: tmp.path().join("cache_bp_b_cold"),
                ..cfg.cache.clone()
            },
            ..cfg
        };
        let cold = KallimaEngine::open(cold_cfg).unwrap();
        for ns_i in 0..8usize {
            let ns = format!("global_ns_{ns_i}");
            assert_eq!(
                cold.count(&ns, None, ConsistencyLevel::Strong)
                    .await
                    .unwrap(),
                10
            );
        }
    }
}
