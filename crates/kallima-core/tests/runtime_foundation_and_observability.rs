use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use kallima_core::cache::{BlockCacheKey, DiskBlockTier, SegmentedBlockCache};
use kallima_core::clock::{Clock, ManualClock};
use kallima_core::config::{
    CacheConfig, CompactionConfig, EngineConfig, IoConfig, ObservabilityConfig, RuntimeConfig,
    StorageConfig,
};
use kallima_core::error::KallimaError;
use kallima_core::index::default_registry;
use kallima_core::runtime::env::{
    parse_cgroup_v1_cpu_quota, parse_cgroup_v1_memory_limit, parse_cgroup_v2_cpu_max,
    parse_cgroup_v2_memory_max, parse_proc_meminfo_total_bytes, resolve_container_limits,
};
use kallima_core::runtime::{
    check_current_interrupt, CancellationToken, ExecutionContext, MemoryManager, MemoryPoolKind,
    RuntimeExecutor,
};
use kallima_core::storage::{with_io_priority, IoPriority, StorageClient};
use kallima_core::{
    AttrValue, ConsistencyLevel, FullTextOptions, KallimaEngine, QueryRequest, UpsertDoc,
};

fn make_vec(dim: usize, seed: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let f = ((x & 0xFFFF) as f32 / 32768.0) - 1.0;
        norm_sq += f * f;
        v.push(f);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for c in &mut v {
        *c *= inv;
    }
    v
}

#[test]
fn test_cgroup_detection_and_auto_detect_sizing() {
    // cgroup v2 & v1 parsing
    assert_eq!(parse_cgroup_v2_memory_max("max"), None);
    assert_eq!(
        parse_cgroup_v2_memory_max("2147483648\n"),
        Some(2 * 1024 * 1024 * 1024)
    );
    assert_eq!(parse_cgroup_v2_cpu_max("max 100000"), None);
    assert_eq!(parse_cgroup_v2_cpu_max("200000 100000"), Some(2.0));
    assert_eq!(parse_cgroup_v1_memory_limit("9223372036854771712"), None);
    assert_eq!(
        parse_cgroup_v1_memory_limit("1073741824"),
        Some(1024 * 1024 * 1024)
    );
    assert_eq!(parse_cgroup_v1_cpu_quota("-1", "100000"), None);
    assert_eq!(parse_cgroup_v1_cpu_quota("150000", "100000"), Some(1.5));
    assert_eq!(
        parse_proc_meminfo_total_bytes("MemTotal:       2097152 kB\n"),
        Some(2 * 1024 * 1024 * 1024)
    );

    // 2C2G container inside a large 32C/64G host preserves exact AGENTS.md 2C2G red lines.
    let lim_2c2g = resolve_container_limits(
        Some(2 * 1024 * 1024 * 1024),
        Some(2.0),
        Some(64 * 1024 * 1024 * 1024),
        32,
    );
    let cfg_2c2g = EngineConfig::from_container_limits(&lim_2c2g);
    assert_eq!(cfg_2c2g.cache.max_hot_namespaces, 64);
    assert_eq!(cfg_2c2g.compaction.concurrency, 1);
    assert_eq!(cfg_2c2g.runtime.memory_budget_bytes, 512 * 1024 * 1024);
    assert_eq!(cfg_2c2g.runtime.query_cpu_threads, 2);
    assert_eq!(cfg_2c2g.runtime.bg_cpu_threads, 1);

    // Tiny 256 MiB container clamps safely to >= 128 MiB budget.
    let lim_tiny = resolve_container_limits(
        Some(256 * 1024 * 1024),
        Some(1.0),
        Some(16 * 1024 * 1024 * 1024),
        8,
    );
    let cfg_tiny = EngineConfig::from_container_limits(&lim_tiny);
    assert!(cfg_tiny.runtime.memory_budget_bytes >= 128 * 1024 * 1024);
    assert!(cfg_tiny.runtime.memory_budget_bytes <= 256 * 1024 * 1024);
    assert_eq!(cfg_tiny.runtime.query_cpu_threads, 1);

    // Larger 16C / 32 GiB host scales proportionally.
    let lim_big = resolve_container_limits(None, None, Some(32 * 1024 * 1024 * 1024), 16);
    let cfg_big = EngineConfig::from_container_limits(&lim_big);
    assert!(cfg_big.runtime.memory_budget_bytes > 16 * 1024 * 1024 * 1024);
    assert_eq!(cfg_big.runtime.query_cpu_threads, 16);
    assert_eq!(cfg_big.runtime.bg_cpu_threads, 4);
    assert!(cfg_big.cache.max_hot_namespaces > 64);

    // Live host probe never panics and returns sensible positive budgets.
    let auto = EngineConfig::auto_detect();
    assert!(auto.runtime.memory_budget_bytes >= 128 * 1024 * 1024);
    assert!(auto.runtime.query_cpu_threads >= 1);
}

#[tokio::test]
async fn test_memory_manager_eviction_ladder_raii_zero_leak_and_oom_injection() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_000_000));
    let obj_root = tmp.path().join("obj");
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            max_hot_namespaces: 16,
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        runtime: RuntimeConfig {
            memory_budget_bytes: 128 * 1024, // Tight 128 KiB budget to exercise cooperative eviction ladder!
            block_cache_bytes: 64 * 1024,
            ..RuntimeConfig::default()
        },
        ..EngineConfig::default()
    };
    let storage =
        Arc::new(StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone()).unwrap());
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();

    // Open 3 hot namespaces -> each reserves HotReaders memory.
    for i in 0..3 {
        let ns = format!("ns_{i}");
        engine
            .upsert(
                &ns,
                vec![UpsertDoc {
                    id: format!("d_{i}"),
                    text: Some("memory eviction ladder test".into()),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
        clock.advance_ms(1_000);
    }
    let before = engine.memory_stats();
    assert!(before.used_bytes > 0);
    assert_eq!(engine.metrics().cache.hot_namespaces, 3);

    // Requesting a large CompactionSpill reservation triggers cooperative HotReaders eviction!
    {
        let spill = engine
            .memory_manager()
            .try_reserve(MemoryPoolKind::CompactionSpill, 100 * 1024)
            .unwrap();
        assert_eq!(spill.bytes(), 100 * 1024);
        assert!(engine.memory_stats().total_evictions >= 1);
    }
    // After RAII drop, CompactionSpill bytes return strictly to 0.
    assert_eq!(
        engine
            .memory_manager()
            .pool_bytes(MemoryPoolKind::CompactionSpill),
        0
    );

    // Deterministic OOM fault injection rejects cleanly with ResourceExhausted.
    engine.memory_manager().inject_oom_after(0);
    let oom = engine
        .memory_manager()
        .try_reserve(MemoryPoolKind::InflightIo, 4096);
    assert!(matches!(
        oom,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
}

#[tokio::test]
async fn test_scan_resistant_block_cache_and_block_level_disk_lru_metadata_tier() {
    // Part A: SegmentedBlockCache resists sequential scan pollution & honors bypass_cache.
    let mem = MemoryManager::new(1024 * 1024);
    let bc = SegmentedBlockCache::new(4_096, mem.clone());
    for i in 0..3 {
        let key = BlockCacheKey::new("seg_hot", format!("p_{i:05}"));
        assert!(bc.insert(key.clone(), Arc::from(vec![i as u8; 800]), false));
        assert!(bc.get(&key, false).is_some()); // 2nd access -> Protected (75% segment)
    }
    assert_eq!(bc.stats().protected_bytes, 2_400);

    for i in 0..100 {
        let key = BlockCacheKey::new("seg_scan", format!("scan_{i:05}"));
        let _ = bc.insert(key, Arc::from(vec![7u8; 512]), false);
    }
    for i in 0..3 {
        let key = BlockCacheKey::new("seg_hot", format!("p_{i:05}"));
        assert!(
            bc.get(&key, false).is_some(),
            "hot protected block p_{i:05} must survive cold sequential scan"
        );
    }

    // Part B: Block-level local Disk LRU evicts cold `partitions/p_*.bin` independently
    // while keeping High-Priority Metadata (`kseg_v2_footer.json`, `vec_header.bin`, `docs.kcol`) pinned!
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(10_000));
    let obj_root = tmp.path().join("rabitq_obj");
    let cache_dir = tmp.path().join("rabitq_cache");

    let dim = 128;
    let build_cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: tmp.path().join("build_cache"),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            ..CompactionConfig::default()
        },
        write: kallima_core::WriteConfig {
            max_delta_bytes_per_ns: 64 * 1024 * 1024,
            max_total_delta_bytes: 128 * 1024 * 1024,
            ..Default::default()
        },
        default_vector_engine: "ivf-rabitq-v1".into(),
        ..EngineConfig::default()
    };
    let builder = KallimaEngine::open_with(
        build_cfg.clone(),
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&build_cfg.storage).unwrap()),
    )
    .unwrap();

    // Insert 400 x 128d docs (> 64 KiB `.kseg v2` so lazy KRBQ partition Range activates).
    let docs: Vec<UpsertDoc> = (0..400)
        .map(|i| UpsertDoc {
            id: format!("doc_{i:04}"),
            text: Some(format!("block disk lru document number {i}")),
            vector: Some(make_vec(dim, i)),
            attributes: BTreeMap::new(),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        })
        .collect();
    builder.upsert("disk_ns", docs).await.unwrap();
    let rep = builder.compact_full("disk_ns").await.unwrap();
    assert!(rep.performed);

    // Cold reader with tight `max_disk_bytes` smaller than metadata + all partitions.
    let read_cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root,
        },
        cache: CacheConfig {
            dir: cache_dir.clone(),
            max_disk_bytes: 48 * 1024, // Tiny 48 KiB local NVMe cap forces block-level partition eviction!
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        default_vector_engine: "ivf-rabitq-v1".into(),
        ..EngineConfig::default()
    };
    let reader = KallimaEngine::open_with(
        read_cfg.clone(),
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&read_cfg.storage).unwrap()),
    )
    .unwrap();

    // Run 4 distinct vector queries across different centroids to populate multiple `partitions/p_*.bin`.
    for q in 0..4 {
        clock.advance_ms(1_000);
        let resp = reader
            .query(
                "disk_ns",
                QueryRequest {
                    vector: Some(make_vec(dim, q * 97)),
                    top_k: 5,
                    consistency: ConsistencyLevel::Eventual,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(resp.results.len(), 5);
    }

    // Verify block-level evictions occurred, segment directory was NOT wiped, and Metadata files survived!
    let m = reader.metrics();
    assert!(
        m.disk_block_evictions > 0,
        "tight max_disk_bytes should trigger block-level partition evictions"
    );
    let ns_dir = cache_dir.join("ns").join("disk_ns");
    let seg_dir = std::fs::read_dir(&ns_dir)
        .unwrap()
        .flatten()
        .find(|e| e.file_name().to_string_lossy().starts_with("seg_"))
        .expect("segment directory must remain intact (never wiped whole-dir)")
        .path();
    assert!(
        seg_dir.join("kseg_v2_footer.json").exists(),
        "High-Priority Metadata kseg_v2_footer.json must survive partition eviction"
    );
    assert!(
        seg_dir.join("vec_header.bin").exists(),
        "High-Priority Metadata vec_header.bin must survive partition eviction"
    );
    assert!(
        seg_dir.join("docs.kcol").exists(),
        "High-Priority Metadata docs.kcol must survive partition eviction"
    );

    // Subsequent query transparently re-fetches any evicted partition via Range with zero errors!
    let resp_after = reader
        .query(
            "disk_ns",
            QueryRequest {
                vector: Some(make_vec(dim, 0)),
                top_k: 5,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(resp_after.results.len(), 5);
    let _ = DiskBlockTier::Metadata;
}

#[tokio::test]
async fn test_executor_cpu_isolation_and_cooperative_cancellation() {
    let clock = Arc::new(ManualClock::new(50_000));
    let rt_cfg = RuntimeConfig {
        query_cpu_threads: 2,
        bg_cpu_threads: 1,
        max_query_cpu_queue: 32,
        ..RuntimeConfig::default()
    };
    let executor = Arc::new(RuntimeExecutor::new(&rt_cfg, None).unwrap());

    // 1. Saturate the single Background CPU worker deterministically via oneshot + Condvar (ZERO thread::sleep!).
    let (bg_started_tx, bg_started_rx) = tokio::sync::oneshot::channel::<()>();
    let release_gate = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_bg = release_gate.clone();
    let exec_bg = executor.clone();
    let bg_task = tokio::spawn(async move {
        exec_bg
            .spawn_bg_cpu(move || {
                let _ = bg_started_tx.send(());
                let (lock, cvar) = &*gate_bg;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cvar.wait(released).unwrap();
                }
                Ok(42usize)
            })
            .await
    });

    // Await non-blockingly until background OS worker is actively running & saturating the bg CPU pool.
    bg_started_rx.await.unwrap();
    assert_eq!(executor.stats().bg_inflight, 1);

    // Foreground Query CPU tasks complete instantaneously despite 100% Background CPU saturation!
    let t0 = Instant::now();
    let mut fg_sum = 0usize;
    for i in 0..8 {
        let v = executor.spawn_query_cpu(move || Ok(i * 2)).await.unwrap();
        fg_sum += v;
    }
    assert_eq!(fg_sum, 56);
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "foreground Query CPU pool must never queue behind saturated Background CPU pool"
    );

    // Release background gate cleanly.
    {
        let (lock, cvar) = &*release_gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }
    assert_eq!(bg_task.await.unwrap().unwrap(), 42);

    // 2. Cooperative per-2048-row CancellationToken aborts tight CPU loop in < 50 ms!
    let token = CancellationToken::new();
    let ctx = ExecutionContext::builder(clock.clone())
        .cancel_token(token.clone())
        .build();
    let (cancel_started_tx, cancel_started_rx) = tokio::sync::oneshot::channel::<()>();
    let exec_cancel = executor.clone();
    let cancel_fut = tokio::spawn(async move {
        exec_cancel
            .spawn_query_cpu_with(ctx, move || {
                let _ = cancel_started_tx.send(());
                for iter in 0..usize::MAX {
                    check_current_interrupt(iter)?;
                    std::hint::black_box(iter);
                }
                Ok(())
            })
            .await
    });
    cancel_started_rx.await.unwrap();
    let t_cancel = Instant::now();
    token.cancel();
    let cancel_res = cancel_fut.await.unwrap();
    assert!(
        matches!(cancel_res, Err(KallimaError::Cancelled(_))),
        "expected Cancelled, got {cancel_res:?}"
    );
    assert!(
        t_cancel.elapsed() < Duration::from_millis(50),
        "cooperative cancellation took {:?}, expected fast abort",
        t_cancel.elapsed()
    );

    // 3. Deterministic DeadlineExceeded via ManualClock on KallimaEngine::query_with_context!
    let tmp = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: tmp.path().join("c"),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        ..EngineConfig::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&StorageConfig::Memory).unwrap()),
    )
    .unwrap();
    let expired_ctx = ExecutionContext::builder(clock.clone())
        .deadline_ms(Some(clock.now_ms() - 1))
        .build();
    let dl_res = engine
        .query_with_context("any_ns", QueryRequest::default(), expired_ctx)
        .await;
    assert!(matches!(dl_res, Err(KallimaError::DeadlineExceeded { .. })));
}

#[tokio::test]
async fn test_io_scheduler_v2_four_tier_dedup_bandwidth_and_hedged_reads() {
    // Part A: 16-way concurrent identical Range GET collapses into 1 upstream GET (15 dedup hits)!
    let io_dedup = IoConfig {
        max_foreground_concurrency: 16,
        max_retries: 0,
        ..IoConfig::default()
    };
    let storage = Arc::new(
        StorageClient::from_config_with_io(&StorageConfig::Memory, io_dedup)
            .unwrap()
            .with_simulated_get_delay(Duration::from_millis(25)),
    );
    let key = storage.key("ns/dedup/seg.kseg");
    let payload = Bytes::from(vec![0xABu8; 32 * 1024]);
    storage.put_overwrite(&key, payload.clone()).await.unwrap();

    let mut handles = Vec::new();
    for _ in 0..16 {
        let st = storage.clone();
        let k = key.clone();
        handles.push(tokio::spawn(async move {
            st.get_range_with_priority(&k, 1024..9216, IoPriority::Foreground)
                .await
        }));
    }
    for h in handles {
        let got = h.await.unwrap().unwrap().unwrap();
        assert_eq!(got.len(), 8192);
        assert!(got.iter().all(|&b| b == 0xAB));
    }
    let m = storage.metrics();
    assert_eq!(
        m.range_gets, 1,
        "16 concurrent identical Range GETs must issue strictly 1 upstream GET"
    );
    assert_eq!(
        m.range_dedup_hits, 15,
        "15 followers must be satisfied via Range-level Single-Flight dedup"
    );

    // Part B: 4-tier priority isolation (`Critical` & `Foreground` never blocked by saturated `Background` or `Prewarm`).
    let _bg1 = storage
        .acquire_io_permit(IoPriority::Background)
        .await
        .unwrap();
    let _bg2 = storage
        .acquire_io_permit(IoPriority::Background)
        .await
        .unwrap();
    let _crit = storage
        .acquire_io_permit(IoPriority::Critical)
        .await
        .unwrap();
    assert_eq!(storage.io_scheduler().inflight(IoPriority::Critical), 1);
    assert_eq!(storage.io_scheduler().inflight(IoPriority::Background), 2);
    drop(_crit);
    drop(_bg1);
    drop(_bg2);

    // Part C: Background bandwidth limiter throttles `Background` uploads while leaving `Critical` unthrottled.
    let io_bw = IoConfig {
        max_bg_bytes_per_sec: 128 * 1024, // 128 KiB/s background cap
        max_retries: 0,
        ..IoConfig::default()
    };
    let bw_store =
        Arc::new(StorageClient::from_config_with_io(&StorageConfig::Memory, io_bw).unwrap());
    let big = Bytes::from(vec![1u8; 96 * 1024]); // exceeds 0.25s burst (64 KiB) -> forces throttle!
    with_io_priority(
        IoPriority::Background,
        bw_store.put_overwrite(&bw_store.key("ns/bw/bg1.bin"), big.clone()),
    )
    .await
    .unwrap();
    with_io_priority(
        IoPriority::Background,
        bw_store.put_overwrite(&bw_store.key("ns/bw/bg2.bin"), big.clone()),
    )
    .await
    .unwrap();
    assert!(
        bw_store.metrics().bg_throttled_us > 0,
        "background token-bucket limiter must pace large Background writes"
    );

    // Part D: Optional Hedged Read fires replica when primary exceeds `hedged_read_delay_ms`.
    let io_hedge = IoConfig {
        hedged_read_delay_ms: 5,
        max_retries: 0,
        ..IoConfig::default()
    };
    let hedge_store = Arc::new(
        StorageClient::from_config_with_io(&StorageConfig::Memory, io_hedge)
            .unwrap()
            .with_simulated_get_delay(Duration::from_millis(30)),
    );
    let hk = hedge_store.key("ns/hedge/part.bin");
    hedge_store
        .put_overwrite(&hk, Bytes::from(vec![0x42u8; 8192]))
        .await
        .unwrap();
    let res = hedge_store
        .get_range_with_priority(&hk, 0..4096, IoPriority::Foreground)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(res.len(), 4096);
    assert!(
        hedge_store.metrics().hedged_reads >= 1,
        "slow Foreground Range GET (< 256 KiB) should issue 1 hedged read"
    );
}

#[tokio::test]
async fn test_query_profile_query_fetch_split_slow_ring_prometheus_and_heatmaps() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(200_000));
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        observability: ObservabilityConfig {
            slow_query_threshold_ms: 0, // Capture every query in slow_queries() for verification!
            max_slow_queries: 8,
            heatmap_slot_secs: 10,
            heatmap_slots: 12,
        },
        ..EngineConfig::default()
    };
    let storage =
        Arc::new(StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone()).unwrap());
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();

    let docs: Vec<UpsertDoc> = (0..40)
        .map(|i| {
            let mut attrs = BTreeMap::new();
            attrs.insert("category".into(), AttrValue::String("memory".into()));
            UpsertDoc {
                id: format!("m_{i:02}"),
                text: Some(format!(
                    "Kallima serverless hybrid search engine latency heatmap doc {i}"
                )),
                vector: Some(make_vec(16, i)),
                attributes: attrs,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }
        })
        .collect();
    engine.upsert("obs_ns", docs).await.unwrap();
    engine.compact("obs_ns").await.unwrap();

    // Run profiled hybrid query with snippets.
    let resp = engine
        .query(
            "obs_ns",
            QueryRequest {
                text: Some("latency heatmap".into()),
                vector: Some(make_vec(16, 3)),
                top_k: 5,
                rerank_exact: true,
                fulltext_options: FullTextOptions {
                    include_snippets: true,
                    ..Default::default()
                },
                profile: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(resp.results.len(), 5);
    let prof = resp.profile.expect("profile=true must attach QueryProfile");
    assert_eq!(prof.namespace, "obs_ns");
    assert!(!prof.trace_id.is_empty());
    assert_eq!(prof.result_count, 5);
    assert!(prof.prepare_phase_us + prof.query_phase_us + prof.fetch_phase_us <= prof.total_us);
    // Old slow-query records must still decode after the new field is introduced.
    let mut old = serde_json::to_value(&prof).unwrap();
    assert_eq!(
        old.as_object_mut().unwrap().remove("prepare_phase_us"),
        Some(prof.prepare_phase_us.into())
    );
    let decoded: kallima_core::observability::QueryProfile = serde_json::from_value(old).unwrap();
    assert_eq!(decoded.prepare_phase_us, 0);
    assert_eq!(decoded.query_phase_us, prof.query_phase_us);
    assert!(prof.total_us > 0);
    assert!(prof.candidates_stage1 > 0);

    // Advance deterministic clock and run two hot queries across 2 rolling heatmap slots
    // (the first query right after compact() warms the newly compacted segment).
    clock.advance_ms(10_000);
    let r2 = engine
        .query(
            "obs_ns",
            QueryRequest {
                text: Some("serverless".into()),
                top_k: 3,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r2.cache_status, kallima_core::cache::CacheStatus::Hot);

    clock.advance_ms(10_000);
    let r3 = engine
        .query(
            "obs_ns",
            QueryRequest {
                text: Some("hybrid search".into()),
                top_k: 3,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r3.cache_status, kallima_core::cache::CacheStatus::Hot);

    // Slow-query ring captured all 3 queries.
    let slow = engine.slow_queries();
    assert_eq!(slow.len(), 3);

    // Query CPU executor actually executed our queries (zero CPU on IO threads!).
    assert!(engine.executor_stats().query_completed >= 3);

    // Rolling latency heatmap JSON / ASCII / HTML outputs.
    let snap = engine
        .latency_heatmap("query_e2e_hot")
        .expect("query_e2e_hot metric exists");
    assert!(snap.total_count >= 2);
    assert_eq!(snap.slots.len(), 12);
    assert_eq!(snap.bounds_us.len(), 64);
    let ascii = engine.latency_heatmap_ascii("query_e2e_hot").unwrap();
    assert!(ascii.contains("Kallima Latency Heatmap: query_e2e_hot"));
    let html = engine.latency_heatmap_html("query_e2e_hot").unwrap();
    assert!(html.contains("<canvas id=\"hm\""));

    // Prometheus text exposition includes unified memory pools + strictly monotonic histogram buckets!
    let prom = engine.render_prometheus_text();
    assert!(prom.contains("kallima_memory_budget_bytes "));
    assert!(prom.contains("kallima_memory_pool_bytes{pool=\"hot_readers\"}"));
    assert!(prom.contains("# TYPE kallima_query_e2e_us histogram"));
    assert!(prom.contains("# TYPE kallima_query_phase_us histogram"));
    assert!(prom.contains("# TYPE kallima_prepare_phase_us histogram"));
    assert_eq!(
        engine.latency_heatmap("prepare_phase").unwrap().total_count,
        3
    );
    assert!(prom.contains("# TYPE kallima_fetch_phase_us histogram"));
    assert!(prom.contains("# TYPE kallima_queue_wait_us histogram"));

    // Verify monotonic cumulative buckets for `kallima_query_e2e_us{tier="hot"}`.
    let mut prev = 0u64;
    let mut bucket_lines = 0usize;
    for line in prom.lines() {
        if line.starts_with("kallima_query_e2e_us_bucket{tier=\"hot\",") {
            let v: u64 = line.split_whitespace().last().unwrap().parse().unwrap();
            assert!(v >= prev, "Prometheus histogram buckets must be monotonic");
            prev = v;
            bucket_lines += 1;
        }
    }
    assert_eq!(bucket_lines, 64);
    assert!(prev >= 2);

    // An absent namespace spends its time resolving the view. No search ran.
    for top_k in [0, 10] {
        let p = engine
            .query(
                "missing_profile",
                QueryRequest {
                    text: Some("empty".into()),
                    top_k,
                    profile: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap()
            .profile
            .unwrap();
        assert_eq!(
            (p.result_count, p.query_phase_us, p.fetch_phase_us),
            (0, 0, 0)
        );
        assert_eq!(p.prepare_phase_us, if top_k == 0 { 0 } else { p.total_us });
    }
}
