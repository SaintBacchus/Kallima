use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use kallima_core::cache::CacheStatus;
use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::query::{RrfConfig, TimeDecayConfig};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, Filter,
    KallimaEngine, QueryRequest, StorageConfig, UpsertDoc,
};

fn test_config(obj_dir: &std::path::Path, cache_dir: &std::path::Path) -> EngineConfig {
    EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_dir.to_path_buf(),
        },
        cache: CacheConfig {
            dir: cache_dir.to_path_buf(),
            max_disk_bytes: 64 * 1024 * 1024,
            max_hot_namespaces: 16,
            idle_unload_secs: 30,
            eventual_window_ms: 5_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            // Disable background auto-compaction in deterministic tests so we control exact timing.
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 60,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        ..EngineConfig::default()
    }
}

#[tokio::test]
async fn test_hybrid_search_all_modes_bilingual_lww_and_time_decay() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    let cfg = test_config(&tmp.path().join("obj"), &tmp.path().join("cache"));
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();

    // Insert old memory at t0
    engine
        .upsert(
            "agent_alice",
            vec![UpsertDoc {
                id: "mem_old".into(),
                text: Some("User deploys Rust services on Cloudflare R2 对象存储冷热分离".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::from([
                    ("category".into(), AttrValue::String("preference".into())),
                    ("importance".into(), AttrValue::I64(5)),
                    ("verified".into(), AttrValue::Bool(true)),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();

    // Advance 14 days and insert equally matching recent memory + another category doc
    clock.advance_ms(14 * 86_400 * 1000);
    engine
        .upsert(
            "agent_alice",
            vec![
                UpsertDoc {
                    id: "mem_new".into(),
                    text: Some(
                        "User deploys Rust services on Cloudflare R2 对象存储冷热分离".into(),
                    ),
                    vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    attributes: BTreeMap::from([
                        ("category".into(), AttrValue::String("preference".into())),
                        ("importance".into(), AttrValue::I64(4)),
                        ("verified".into(), AttrValue::Bool(true)),
                    ]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "mem_task".into(),
                    text: Some("Benchmark vector quantization latency 智能体记忆衰减测试".into()),
                    vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                    attributes: BTreeMap::from([
                        ("category".into(), AttrValue::String("task".into())),
                        ("importance".into(), AttrValue::I64(2)),
                        ("verified".into(), AttrValue::Bool(false)),
                    ]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
            ],
        )
        .await
        .unwrap();

    // 1. Bilingual Chinese BM25 search (uncompacted Delta path)
    let zh_res = engine
        .query(
            "agent_alice",
            QueryRequest {
                text: Some("记忆衰减测试".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(zh_res.results[0].id, "mem_task");

    // 2. Time-Decay ordering check (mem_new must strictly outrank identical mem_old)
    let decay_res = engine
        .query(
            "agent_alice",
            QueryRequest {
                text: Some("Cloudflare R2".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                top_k: 5,
                filter: Some(Filter::And(vec![
                    Filter::Eq {
                        field: "category".into(),
                        value: AttrValue::String("preference".into()),
                    },
                    Filter::Gte {
                        field: "importance".into(),
                        value: AttrValue::I64(4),
                    },
                ])),
                rrf: RrfConfig::default(),
                time_decay: Some(TimeDecayConfig {
                    half_life_secs: 7.0 * 86_400.0,
                    weight: 0.5,
                    ..Default::default()
                }),
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
                rerank_exact: true,
                fulltext_options: Default::default(),
                as_of: None,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(decay_res.results.len(), 2);
    assert_eq!(decay_res.results[0].id, "mem_new");
    assert_eq!(decay_res.results[1].id, "mem_old");
    assert!(decay_res.results[0].score > decay_res.results[1].score);

    // 3. Compact into immutable `.kseg` and re-verify + test Delta LWW override & Delete shadowing!
    let rep = engine.compact("agent_alice").await.unwrap();
    assert!(rep.performed);
    assert_eq!(rep.live_docs, 3);

    // Update mem_old in Delta after compaction + delete mem_task
    clock.advance_ms(1_000);
    engine
        .upsert(
            "agent_alice",
            vec![UpsertDoc {
                id: "mem_old".into(),
                text: Some("Updated preference: migrated to S3 compatible MinIO".into()),
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                attributes: BTreeMap::from([
                    ("category".into(), AttrValue::String("preference".into())),
                    ("importance".into(), AttrValue::I64(5)),
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    engine
        .delete("agent_alice", vec!["mem_task".into()])
        .await
        .unwrap();

    // Deleted mem_task must be completely invisible
    let after_del = engine
        .query(
            "agent_alice",
            QueryRequest {
                text: Some("衰减测试".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert!(after_del.results.is_empty());

    // Old text "Cloudflare" on mem_old must be shadowed; only mem_new matches "Cloudflare" now!
    let lww_check = engine
        .query(
            "agent_alice",
            QueryRequest {
                text: Some("Cloudflare".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(lww_check.results.len(), 1);
    assert_eq!(lww_check.results[0].id, "mem_new");

    // Pure filter mode (no text, no vector)
    let pure_flt = engine
        .query(
            "agent_alice",
            QueryRequest {
                filter: Some(Filter::In {
                    field: "importance".into(),
                    values: vec![AttrValue::I64(4), AttrValue::I64(5)],
                }),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(pure_flt.results.len(), 2);
    // Most recently updated (mem_old) comes first in pure-filter listing
    assert_eq!(pure_flt.results[0].id, "mem_old");
}

#[tokio::test]
async fn test_ttl_immediate_forgetting_physical_purge_and_deferred_gc() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    let cfg = test_config(&tmp.path().join("obj"), &tmp.path().join("cache"));
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let engine =
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone()).unwrap();

    engine
        .upsert(
            "ns_ttl",
            vec![
                UpsertDoc {
                    id: "ephemeral".into(),
                    text: Some("temporary session token context".into()),
                    vector: Some(vec![1.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: Some(10), // expires in 10s
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "permanent".into(),
                    text: Some("permanent architecture rule context".into()),
                    vector: Some(vec![0.8, 0.6]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
            ],
        )
        .await
        .unwrap();

    // Compact while both are alive -> 2 live docs in epoch 1
    let r1 = engine.compact("ns_ttl").await.unwrap();
    assert_eq!(r1.live_docs, 2);

    // Advance clock 11s -> ephemeral MUST be invisible immediately even BEFORE re-compaction!
    clock.advance_ms(11_000);
    let q = engine
        .query(
            "ns_ttl",
            QueryRequest {
                text: Some("context".into()),
                vector: Some(vec![1.0, 0.0]),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q.results.len(), 1);
    assert_eq!(q.results[0].id, "permanent");

    // Compact now -> physically purges expired doc from new `.kseg`!
    let r2 = engine.compact("ns_ttl").await.unwrap();
    assert!(r2.performed);
    assert_eq!(r2.ttl_purged_docs, 1);
    assert_eq!(r2.live_docs, 1);

    // Advance clock past 60s GC grace period and trigger compaction to drain pending_gc!
    clock.advance_ms(65_000);
    let r3 = engine.compact("ns_ttl").await.unwrap();
    assert!(r3.gc_deleted_objects >= 2);
}

#[tokio::test]
async fn test_stateless_cold_restart_warm_reopen_and_disk_lru() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_dir = tmp.path().join("obj");
    let cache_dir = tmp.path().join("cache");
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));

    {
        let cfg = test_config(&obj_dir, &cache_dir);
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        let engine =
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();

        engine
            .upsert(
                "ns_recover",
                vec![UpsertDoc {
                    id: "d1".into(),
                    text: Some("compacted base memory".into()),
                    vector: Some(vec![1.0, 0.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
        engine.compact("ns_recover").await.unwrap();

        // Append an uncompacted WAL after compaction
        engine
            .upsert(
                "ns_recover",
                vec![UpsertDoc {
                    id: "d2".into(),
                    text: Some("uncompacted delta memory".into()),
                    vector: Some(vec![0.0, 1.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
    }

    // Simulate complete node wipe: destroy entire local cache directory!
    fs::remove_dir_all(&cache_dir).unwrap();

    // A cap smaller than the mandatory local index used to be ignored.
    // Fail cleanly without publishing a partial reader or leaking reservations.
    {
        let mut tight = test_config(&obj_dir, &cache_dir);
        tight.cache.max_disk_bytes = 1024;
        let storage = Arc::new(StorageClient::from_config(&tight.storage).unwrap());
        let db =
            KallimaEngine::open_with(tight, default_registry(), clock.clone(), storage).unwrap();
        let result = db
            .query(
                "ns_recover",
                QueryRequest {
                    text: Some("memory".into()),
                    ..Default::default()
                },
            )
            .await;
        assert!(matches!(
            result,
            Err(kallima_core::error::KallimaError::ResourceExhausted {
                pool: "disk_cache",
                ..
            })
        ));
        let usage = db.metrics().cache;
        assert!(usage.disk_cache_bytes <= 1024);
        assert_eq!(usage.disk_reserved_bytes, 0);
        assert_eq!(usage.hot_namespaces, 0);
    }
    // A separate empty root with space for the compulsory files must
    // retain the cold -> hot -> warm and zero-redownload contract.
    let cfg2 = test_config(&obj_dir, &tmp.path().join("cache_recovered"));
    let storage2 = Arc::new(StorageClient::from_config(&cfg2.storage).unwrap());
    let engine2 =
        KallimaEngine::open_with(cfg2, default_registry(), clock.clone(), storage2).unwrap();

    // 1. First query after cache wipe must be Cold and recover BOTH compacted + uncompacted docs!
    let r_cold = engine2
        .query(
            "ns_recover",
            QueryRequest {
                text: Some("memory".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_cold.cache_status, CacheStatus::Cold);
    assert_eq!(r_cold.results.len(), 2);

    // 2. Second query must hit Hot RAM handle!
    let r_hot = engine2
        .query(
            "ns_recover",
            QueryRequest {
                text: Some("memory".into()),
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_hot.cache_status, CacheStatus::Hot);

    // 3. Advance clock past idle_unload_secs (30s) -> unload Hot handle to Warm disk cache!
    clock.advance_ms(35_000);
    assert_eq!(engine2.evict_idle_hot_namespaces(), 1);
    assert_eq!(engine2.metrics().cache.hot_namespaces, 0);
    assert_eq!(engine2.metrics().cache.warm_namespaces, 1);

    // 4. Query again -> reopens from local NVMe (`CacheStatus::Warm`) without re-downloading `.kseg`!
    let gets_before = engine2.metrics().storage.gets;
    let r_warm = engine2
        .query(
            "ns_recover",
            QueryRequest {
                text: Some("memory".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r_warm.cache_status, CacheStatus::Warm);
    assert_eq!(r_warm.results.len(), 2);
    // Only manifest (1 GET) + 1 uncompacted WAL (1 GET) read; `.kseg` was NOT downloaded!
    assert_eq!(engine2.metrics().storage.gets - gets_before, 2);

    // 5. Charge the actual footprint of one recovered reader. Build the
    // second namespace independently so its staging cost is not part of
    // the read-only LRU exercise.
    clock.advance_ms(35_000);
    engine2.evict_idle_hot_namespaces();
    let writer = KallimaEngine::open(test_config(&obj_dir, &tmp.path().join("writer"))).unwrap();
    writer
        .upsert(
            "ns_second",
            vec![UpsertDoc {
                id: "s1".into(),
                text: Some("compacted base memory".into()),
                vector: Some(vec![1., 0., 0.]),
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    writer.compact("ns_second").await.unwrap();
    // Footer CRCs and generated identifiers can differ in encoded length.
    // Measure both cold footprints. Either must fit, never their sum.
    let second =
        KallimaEngine::open(test_config(&obj_dir, &tmp.path().join("measure_second"))).unwrap();
    let result = second
        .query(
            "ns_second",
            QueryRequest {
                text: Some("memory".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(result.results.len(), 1);
    let first_bytes = engine2.metrics().cache.disk_cache_bytes;
    let second_bytes = second.metrics().cache.disk_cache_bytes;
    let limit = first_bytes.max(second_bytes);
    assert!(limit < first_bytes + second_bytes);
    let mut cfg = test_config(&obj_dir, &tmp.path().join("lru"));
    cfg.cache.max_disk_bytes = limit;
    let backend = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let lru = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), backend).unwrap();
    for ns in ["ns_recover", "ns_second", "ns_recover"] {
        let request = QueryRequest {
            text: Some("memory".into()),
            ..Default::default()
        };
        let result = lru.query(ns, request).await.unwrap();
        assert_eq!(result.results.len(), if ns == "ns_second" { 1 } else { 2 });
        assert!(lru.metrics().cache.disk_cache_bytes <= limit);
        assert_eq!(lru.metrics().cache.disk_reserved_bytes, 0);
        clock.advance_ms(35_000);
        lru.evict_idle_hot_namespaces();
    }
    assert!(lru.metrics().cache.disk_block_evictions >= 1);
}

#[tokio::test]
async fn test_multi_instance_occ_zero_loss_and_single_flight_stampede() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_dir = tmp.path().join("obj");

    // 1. Multi-Instance OCC Contention: 4 independent embedded engines sharing one object store!
    let mut engines = Vec::new();
    for idx in 0..4 {
        let cfg = test_config(&obj_dir, &tmp.path().join(format!("cache_{idx}")));
        engines.push(KallimaEngine::open(cfg).unwrap());
    }

    let mut tasks = Vec::new();
    for writer_id in 0..8usize {
        let eng = engines[writer_id % engines.len()].clone();
        tasks.push(tokio::spawn(async move {
            for seq in 0..10usize {
                eng.upsert(
                    "shared_ns",
                    vec![UpsertDoc {
                        id: format!("w{writer_id}_d{seq}"),
                        text: Some(format!(
                            "concurrent memory from writer {writer_id} item {seq}"
                        )),
                        vector: Some(vec![1.0, (writer_id as f32) * 0.1]),
                        attributes: BTreeMap::new(),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await
                .unwrap();
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }

    // Verify 100% of the 80 concurrent writes survived with zero loss!
    let all_docs = engines[0]
        .query(
            "shared_ns",
            QueryRequest {
                top_k: 200,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(all_docs.results.len(), 80);

    // Compact `shared_ns` so there are 0 uncompacted WALs, then test 64-way Single-Flight cold start!
    engines[0].compact("shared_ns").await.unwrap();

    let sf_cfg = test_config(&obj_dir, &tmp.path().join("cache_sf"));
    let delayed_store = Arc::new(
        StorageClient::from_config(&sf_cfg.storage)
            .unwrap()
            .with_simulated_get_delay(Duration::from_millis(20)),
    );
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    let sf_engine =
        KallimaEngine::open_with(sf_cfg, default_registry(), clock, delayed_store.clone()).unwrap();

    let mut readers = Vec::with_capacity(64);
    for _ in 0..64 {
        let eng = sf_engine.clone();
        readers.push(tokio::spawn(async move {
            let res = eng
                .query(
                    "shared_ns",
                    QueryRequest {
                        text: Some("concurrent memory".into()),
                        consistency: ConsistencyLevel::Eventual,
                        top_k: 5,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(res.results.len(), 5);
        }));
    }
    for r in readers {
        r.await.unwrap();
    }

    // Single-Flight invariant: 64 concurrent cold queries issued ONLY 1 LIST + 3 GETs (generation + manifest + .kseg)!
    let sm = delayed_store.metrics();
    assert_eq!(sm.lists, 1, "expected 1 LIST, got {}", sm.lists);
    assert_eq!(
        sm.gets, 3,
        "expected 3 GETs (generation + manifest + kseg), got {}",
        sm.gets
    );
}

#[tokio::test]
async fn test_zero_downtime_engine_swap_and_delete_namespace_zero_leak() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_dir = tmp.path().join("obj");

    // Step 1: Build & compact using sqlite-fts5-v1 + flat-f32-v1
    let mut cfg_v1 = test_config(&obj_dir, &tmp.path().join("cache_1"));
    cfg_v1.default_fulltext_engine = "sqlite-fts5-v1".into();
    cfg_v1.default_vector_engine = "flat-f32-v1".into();
    let eng_v1 = KallimaEngine::open(cfg_v1).unwrap();

    eng_v1
        .upsert(
            "swap_ns",
            vec![UpsertDoc {
                id: "m1".into(),
                text: Some("swappable layered storage engine 可插拔检索引擎".into()),
                vector: Some(vec![0.6, 0.8, 0.0, 0.0]),
                attributes: BTreeMap::from([("tag".into(), AttrValue::String("spi".into()))]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    eng_v1.compact("swap_ns").await.unwrap();
    drop(eng_v1);

    // Step 2: Open with default tantivy-split-v1 + flat-sq8-v1 -> seamlessly reads legacy segment,
    // and compacting transparently migrates the segment to the new default engines!
    let cfg_v2 = test_config(&obj_dir, &tmp.path().join("cache_2"));
    let storage_v2 = Arc::new(StorageClient::from_config(&cfg_v2.storage).unwrap());
    let eng_v2 = KallimaEngine::open_with(
        cfg_v2,
        default_registry(),
        Arc::new(ManualClock::new(1_766_000_000_000)),
        storage_v2.clone(),
    )
    .unwrap();

    let before_migrate = eng_v2
        .query(
            "swap_ns",
            QueryRequest {
                text: Some("可插拔".into()),
                vector: Some(vec![0.6, 0.8, 0.0, 0.0]),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(before_migrate.results.len(), 1);
    assert_eq!(before_migrate.results[0].id, "m1");

    let mig_rep = eng_v2.compact("swap_ns").await.unwrap();
    assert!(
        mig_rep.performed,
        "compaction should rebuild into new default engine IDs"
    );

    let after_migrate = eng_v2
        .query(
            "swap_ns",
            QueryRequest {
                text: Some("swappable".into()),
                vector: Some(vec![0.6, 0.8, 0.0, 0.0]),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(after_migrate.results.len(), 1);

    // Namespace listing & zero-leak physical deletion check
    let listed: HashSet<String> = eng_v2
        .list_namespaces(None)
        .await
        .unwrap()
        .into_iter()
        .collect();
    assert!(listed.contains("swap_ns"));

    let purged = eng_v2.delete_namespace("swap_ns").await.unwrap();
    assert!(purged > 0);
    let keys = storage_v2
        .list_prefix(&storage_v2.ns_prefix("swap_ns"))
        .await
        .unwrap();
    assert_eq!(
        keys,
        [storage_v2.key("ns/swap_ns/incarnations/00000000000000000001")]
    );
    assert!(!eng_v2
        .list_namespaces(None)
        .await
        .unwrap()
        .iter()
        .any(|n| n == "swap_ns"));
    assert!(!tmp.path().join("cache_2/ns/swap_ns").exists());
}

#[tokio::test]
async fn test_scale_to_zero_multi_tenant_lru_and_fd_bounds() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = test_config(&tmp.path().join("obj"), &tmp.path().join("cache"));
    cfg.cache.max_hot_namespaces = 8;
    cfg.cache.max_disk_bytes = 256 * 1024; // 256 KiB cap -> forces continuous Disk LRU eviction
    let engine = KallimaEngine::open(cfg).unwrap();

    let count_fds = || -> usize {
        fs::read_dir("/proc/self/fd")
            .map(|it| it.count())
            .unwrap_or(0)
    };
    let baseline_fds = count_fds();

    // Stream 120 isolated tenant namespaces one by one without retaining vectors in test memory.
    for i in 0..120usize {
        let ns = format!("tenant_{i:04}");
        engine
            .upsert(
                &ns,
                vec![UpsertDoc {
                    id: "m0".into(),
                    text: Some(format!("isolated agent memory for tenant {i}")),
                    vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
        if i % 4 == 0 {
            engine.compact(&ns).await.unwrap();
        }
        assert!(engine.metrics().cache.hot_namespaces <= 8);
    }

    // Unload all Hot namespaces -> 0 open handles in RAM, disk cache strictly <= 256 KiB, zero FD leak!
    engine.unload_all_hot_namespaces();
    let m = engine.metrics();
    assert_eq!(m.cache.hot_namespaces, 0);
    assert!(
        m.cache.disk_cache_bytes <= 256 * 1024,
        "disk cache {} exceeded 256 KiB cap",
        m.cache.disk_cache_bytes
    );

    let after_fds = count_fds();
    assert!(
        after_fds <= baseline_fds + 16,
        "FD leak detected: baseline={baseline_fds}, after={after_fds}"
    );

    // Cold wake any evicted tenant seamlessly from object storage
    let woken = engine
        .query(
            "tenant_0000",
            QueryRequest {
                text: Some("isolated agent memory".into()),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(woken.results.len(), 1);
}
