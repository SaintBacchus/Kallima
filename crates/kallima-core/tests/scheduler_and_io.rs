//! Slice 6 verification harness (`docs/SLICE_6_TO_10_DESIGN.md` §6.4).
//!
//! Layer 1 async IO scheduler (foreground/background priority isolation, transient retry that
//! preserves OCC outcomes, coalesced parallel Range fan-out) and Layer 4 autonomous maintenance
//! scheduler (event-driven bounded dirty set, urgency-scored auto-compaction, CAS surrender,
//! exponential backoff, budgeted orphan sweeps, cooperative `shutdown()`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use kallima_core::cache::NamespaceCacheManager;
use kallima_core::clock::{Clock, ManualClock};
use kallima_core::compact::{CompactionOutcome, Compactor, DirtySnapshot, MaintenanceScheduler};
use kallima_core::index::default_registry;
use kallima_core::storage::manifest::{commit_next_manifest, create_initial_manifest, Manifest};
use kallima_core::storage::wal::{append_wal_conditional, WalBatch, WalOp};
use kallima_core::storage::{with_io_priority, IoPriority, StorageClient};
use kallima_core::types::Document;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, IoConfig,
    KallimaEngine, KallimaError, SchedulerConfig, StorageConfig, UpsertDoc, WriteConfig,
};

const BASE_MS: i64 = 1_900_000_000_000;

fn small_doc(id: usize) -> UpsertDoc {
    UpsertDoc {
        id: format!("d_{id:06}"),
        text: Some(format!("scheduler io memory {id} kallima")),
        vector: None,
        attributes: BTreeMap::from([("batch".into(), AttrValue::I64(id as i64))]),
        ttl_secs: None,
        created_at_ms: None,
        ..Default::default()
    }
}

/// High-entropy text (6 bits per character) so zstd cannot shrink a `.kseg` below the 64 KiB
/// partial-Range threshold.
fn noisy_text(seed: u64, len: usize) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut x = seed | 1;
    let mut out = String::with_capacity(len + 16);
    while out.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        for shift in [0, 6, 12, 18, 24, 30, 36, 42, 48, 54] {
            out.push(ALPHABET[((x >> shift) & 0x3f) as usize] as char);
        }
    }
    out
}

fn noisy_doc(id: usize) -> UpsertDoc {
    UpsertDoc {
        id: format!("n_{id:06}"),
        text: Some(noisy_text(id as u64 * 0x9E37_79B9 + 7, 800)),
        vector: None,
        attributes: BTreeMap::from([("bucket".into(), AttrValue::I64((id % 7) as i64))]),
        ttl_secs: None,
        created_at_ms: None,
        ..Default::default()
    }
}

async fn wait_until(max: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let t0 = Instant::now();
    while !pred() {
        if t0.elapsed() >= max {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    true
}

fn local_store(root: PathBuf) -> StorageConfig {
    StorageConfig::Local { local_root: root }
}

fn engine_cfg(obj_root: PathBuf, cache_dir: PathBuf) -> EngineConfig {
    EngineConfig {
        storage: local_store(obj_root),
        cache: CacheConfig {
            dir: cache_dir,
            max_disk_bytes: 256 * 1024 * 1024,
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
            max_segments: 4,
            tier_size_ratio: 4,
        },
        write: WriteConfig {
            group_commit_ms: 0,
            group_commit_max_ops: 256,
            group_commit_max_bytes: 1024 * 1024,
            max_delta_bytes_per_ns: 16 * 1024 * 1024,
            max_total_delta_bytes: 0,
        },
        io: IoConfig::default(),
        scheduler: SchedulerConfig::default(),
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        default_tokenizer: kallima_core::DEFAULT_TOKENIZER_ID.into(),
        default_quota: None,
        usage_max_tracked_namespaces: 4096,
        ..EngineConfig::default()
    }
}

fn io_sum(m: &kallima_core::storage::StorageMetrics) -> u64 {
    m.gets + m.lists + m.puts + m.deletes
}

#[tokio::test]
async fn test_io_scheduler_transient_retry_and_occ_preservation() {
    let tmp = tempfile::tempdir().unwrap();
    let local = local_store(tmp.path().join("obj"));
    let io = IoConfig {
        max_retries: 3,
        retry_base_ms: 1,
        ..IoConfig::default()
    };
    let store = StorageClient::from_config_with_io(&local, io.clone()).unwrap();

    let key = store.key("ns/retry_ns/wal/000000000001.wal");
    let original = Bytes::from_static(b"wal-payload-v1");
    store.put_overwrite(&key, original.clone()).await.unwrap();

    // 1. Two injected transient 503s are retried away; content is intact and both retries counted.
    let before = store.metrics().retries;
    store.add_transient_failures(2);
    let got = store.get_bytes(&key).await.unwrap();
    assert_eq!(got.as_deref(), Some(&original[..]));
    assert_eq!(store.metrics().retries - before, 2);
    assert_eq!(store.io_scheduler().remaining_injected_failures(), 0);
    assert_eq!(
        store.metrics().gets,
        1,
        "retries do not double-count logical GETs"
    );

    // 2. `AlreadyExists` from a Conditional Put is returned on the first real attempt: 0 retries,
    //    and the existing object is never overwritten.
    let before = store.metrics().retries;
    let conflict = store
        .put_create(&key, Bytes::from_static(b"must-not-overwrite"))
        .await;
    assert!(matches!(conflict, Err(KallimaError::AlreadyExists(_))));
    assert_eq!(store.metrics().retries, before);
    assert_eq!(store.metrics().conditional_conflicts, 1);
    assert_eq!(
        store.get_bytes(&key).await.unwrap().unwrap().as_ref(),
        &original[..]
    );

    // 3. A transient failure right before an OCC conflict retries ONLY the transient part.
    store.add_transient_failures(1);
    let before = store.metrics().retries;
    let r = store
        .put_create(&key, Bytes::from_static(b"still-not-overwritten"))
        .await;
    assert!(matches!(r, Err(KallimaError::AlreadyExists(_))));
    assert_eq!(store.metrics().retries - before, 1);

    // 4. `NotFound` reads stay `Ok(None)` (neither retried nor turned into an error).
    let missing = store.key("ns/retry_ns/wal/000000000009.wal");
    assert!(store.get_bytes(&missing).await.unwrap().is_none());
    assert!(store.get_range(&missing, 0..4).await.unwrap().is_none());
    assert!(store
        .get_ranges_coalesced(&missing, &[0..4, 10..20], IoPriority::Foreground)
        .await
        .unwrap()
        .iter()
        .all(|f| f.data.is_none()));

    // 5. `PreconditionFailed` (numbered Manifest CAS) is permanent even with retries enabled:
    //    a rival committing an already-taken epoch is rejected on the first attempt.
    let before = store.metrics().retries;
    let m0 = Manifest::new_empty("retry_ns", 100);
    let v0 = create_initial_manifest(&store, "retry_ns", &m0)
        .await
        .unwrap();
    let mut winner = v0.clone();
    winner.epoch = 1;
    commit_next_manifest(&store, "retry_ns", &winner, 0)
        .await
        .unwrap();
    let mut rival = v0.clone();
    rival.epoch = 1;
    rival.compacted_wal_seq = 999;
    let err = commit_next_manifest(&store, "retry_ns", &rival, 0)
        .await
        .unwrap_err();
    assert!(matches!(err, KallimaError::PreconditionFailed(_)));
    assert_eq!(store.metrics().retries, before);
    assert_eq!(store.metrics().conditional_conflicts, 3);

    // 6. `max_retries = 0` disables retrying: the transient error surfaces verbatim.
    let io0 = IoConfig {
        max_retries: 0,
        ..IoConfig::default()
    };
    let store0 = StorageClient::from_config_with_io(&local, io0)
        .unwrap()
        .with_transient_failures(1);
    let err = store0.get_bytes(&key).await.unwrap_err();
    assert!(matches!(&err, KallimaError::Storage(m) if m.contains("503")));
    assert_eq!(store0.metrics().retries, 0);

    // 7. More transient failures than the retry budget: exactly `max_retries` retries, then the
    //    last transient error is returned (never a panic, never a silent success).
    let store3 = StorageClient::from_config_with_io(&local, io)
        .unwrap()
        .with_transient_failures(5);
    let err = store3.get_bytes(&key).await.unwrap_err();
    assert!(matches!(err, KallimaError::Storage(_)));
    assert_eq!(store3.metrics().retries, 3);
    assert_eq!(store3.io_scheduler().remaining_injected_failures(), 1);
}

#[tokio::test]
async fn test_io_scheduler_priority_isolation_and_parallel_range() {
    let tmp = tempfile::tempdir().unwrap();
    let io = IoConfig {
        max_foreground_concurrency: 16,
        max_background_concurrency: 2,
        max_parallel_ranges: 4,
        range_coalesce_gap_bytes: 8 * 1024,
        max_retries: 0,
        retry_base_ms: 1,
        ..IoConfig::default()
    };
    let store = Arc::new(
        StorageClient::from_config_with_io(&local_store(tmp.path().join("prio_obj")), io.clone())
            .unwrap()
            .with_simulated_get_delay(Duration::from_millis(10)),
    );

    let payload: Vec<u8> = (0..65_536u32).map(|i| (i % 251) as u8).collect();
    let key = store.key("ns/prio/blob.bin");
    store
        .put_overwrite(&key, Bytes::from(payload.clone()))
        .await
        .unwrap();

    // A. Saturate the background pool (2 permits): a background op blocks while a foreground read
    //    completes immediately — heavy compaction/GC IO can never starve foreground P99.
    let bg1 = store
        .acquire_io_permit(IoPriority::Background)
        .await
        .unwrap();
    let bg2 = store
        .acquire_io_permit(IoPriority::Background)
        .await
        .unwrap();
    assert_eq!(store.io_scheduler().inflight(IoPriority::Background), 2);

    let fg = tokio::time::timeout(Duration::from_secs(2), store.get_bytes(&key)).await;
    assert!(
        matches!(fg, Ok(Ok(Some(_)))),
        "foreground read must not wait on a saturated background pool"
    );

    let bg_store = store.clone();
    let bg_key = key.clone();
    let mut bg_op = tokio::spawn(with_io_priority(IoPriority::Background, async move {
        bg_store.get_bytes(&bg_key).await
    }));
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut bg_op)
            .await
            .is_err(),
        "background op must block while its pool is saturated"
    );
    drop(bg2);
    let bg_res = tokio::time::timeout(Duration::from_secs(2), bg_op)
        .await
        .unwrap()
        .unwrap();
    assert!(bg_res.unwrap().is_some());
    drop(bg1);
    assert_eq!(store.io_scheduler().inflight(IoPriority::Background), 0);
    assert_eq!(store.io_scheduler().inflight(IoPriority::Foreground), 0);
    assert!(store.metrics().bg_io_ops >= 1);
    assert_eq!(
        store.metrics().peak_parallel_ranges,
        0,
        "full GETs are not Range fan-outs"
    );

    // B. Coalesced multi-Range fetch: neighbours within `range_coalesce_gap_bytes` share one span
    //    and every requested byte range matches the payload exactly.
    let want = [
        0u64..100,
        200..300,
        5_000..5_100,
        9_000..9_100,
        20_000..20_100,
    ];
    let spans = store
        .get_ranges_coalesced(&key, &want, IoPriority::Foreground)
        .await
        .unwrap();
    let spans_of: Vec<_> = spans.iter().map(|s| s.span.clone()).collect();
    assert_eq!(spans_of, vec![0..9_100, 20_000..20_100]);
    for r in &want {
        let span = spans
            .iter()
            .find(|s| r.start >= s.span.start && r.end <= s.span.end)
            .unwrap();
        let data = span.data.as_ref().unwrap();
        let s = (r.start - span.span.start) as usize;
        let e = (r.end - span.span.start) as usize;
        assert_eq!(&data[s..e], &payload[r.start as usize..r.end as usize]);
    }
    let strict = StorageClient::from_config_with_io(
        &local_store(tmp.path().join("prio_obj")),
        IoConfig {
            range_coalesce_gap_bytes: 0,
            ..io.clone()
        },
    )
    .unwrap();
    let spans = strict
        .get_ranges_coalesced(&key, &want, IoPriority::Foreground)
        .await
        .unwrap();
    assert_eq!(spans.len(), 5, "gap 0 keeps disjoint ranges separate");

    // C. 4-segment LSM cold hydration fans Range GETs out across segments concurrently.
    let obj_root = tmp.path().join("lsm_obj");
    let clock = Arc::new(ManualClock::new(BASE_MS));
    let mut writer_cfg = engine_cfg(obj_root.clone(), tmp.path().join("lsm_writer_cache"));
    writer_cfg.compaction.tier_size_ratio = 2;
    let writer_store = Arc::new(StorageClient::from_config(&writer_cfg.storage).unwrap());
    let writer =
        KallimaEngine::open_with(writer_cfg, default_registry(), clock.clone(), writer_store)
            .unwrap();

    // Geometric sizes (3200 / 800 / 400 / 200, each >= 2x the next) keep the tiered compactor at
    // exactly 4 segments, each > 64 KiB so hydration takes the partial HTTP Range path.
    let ns = "lsm_four_segments";
    let mut total = 0usize;
    for (round, n) in [3200usize, 800, 400, 200].into_iter().enumerate() {
        let base = round * 10_000;
        let docs = (0..n).map(|i| noisy_doc(base + i)).collect();
        writer.upsert(ns, docs).await.unwrap();
        let rep = writer.compact(ns).await.unwrap();
        assert!(rep.performed, "round {round} must produce a segment");
        total += n;
    }
    assert_eq!(writer.compact(ns).await.unwrap().segments_after, 4);

    let open_cold = |tag: &str, max_parallel: usize| {
        let mut cfg = engine_cfg(
            obj_root.clone(),
            tmp.path().join(format!("lsm_cache_{tag}")),
        );
        cfg.io.max_parallel_ranges = max_parallel;
        // The scheduler is on, yet a clean namespace parked at `max_segments` (4) must not be
        // tracked or re-compacted: the segment term only prioritizes already-dirty namespaces.
        cfg.scheduler = SchedulerConfig {
            auto_compact: true,
            tick_interval_ms: 10,
            ..SchedulerConfig::default()
        };
        let storage = Arc::new(
            StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone())
                .unwrap()
                .with_simulated_get_delay(Duration::from_millis(15)),
        );
        let storage_metrics = storage.clone();
        let engine =
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap();
        (engine, storage_metrics)
    };

    let (cold4, storage4) = open_cold("parallel4", 4);
    assert_eq!(
        cold4
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        total
    );
    let m4 = storage4.metrics();
    assert!(
        m4.peak_parallel_ranges >= 2 && m4.peak_parallel_ranges <= 4,
        "expected concurrent Range fan-out across 4 segments, peak = {}",
        m4.peak_parallel_ranges
    );
    assert_eq!(m4.peak_parallel_ranges, 4);
    assert!(m4.range_gets >= 4);
    assert_eq!(storage4.io_scheduler().inflight(IoPriority::Foreground), 0);

    // Same hydration with `max_parallel_ranges = 1` is strictly serial.
    let (cold1, storage1) = open_cold("serial1", 1);
    assert_eq!(
        cold1
            .count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        total
    );
    assert_eq!(storage1.metrics().peak_parallel_ranges, 1);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(cold4.scheduler_stats().dirty_namespaces, 0);
    assert_eq!(cold4.scheduler_stats().auto_compactions_triggered, 0);
    cold4.shutdown().await;
    cold1.shutdown().await;
}

#[tokio::test]
async fn test_autonomous_scheduler_urgency_auto_compaction_and_graceful_shutdown() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(BASE_MS));

    // ---- Scenario A: urgency-driven auto-compaction, dirty-queue drain, zero dormant scanning ----
    let mut cfg = engine_cfg(tmp.path().join("auto_obj"), tmp.path().join("auto_cache_a"));
    cfg.compaction.wal_count_threshold = 4;
    cfg.scheduler = SchedulerConfig {
        auto_compact: true,
        tick_interval_ms: 10,
        ..SchedulerConfig::default()
    };
    cfg.cache.idle_unload_secs = 1;
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&local_store(tmp.path().join("auto_obj"))).unwrap()),
    )
    .unwrap();
    assert!(!engine.is_shutdown());

    for i in 0..8 {
        engine.upsert("ns_high", vec![small_doc(i)]).await.unwrap();
    }
    for i in 0..4 {
        engine
            .upsert("ns_low", vec![small_doc(100 + i)])
            .await
            .unwrap();
    }
    for i in 0..2 {
        engine
            .upsert("ns_idle", vec![small_doc(200 + i)])
            .await
            .unwrap();
    }
    // Dormant namespace: one write + manual compaction leaves it clean and untracked forever.
    engine
        .upsert("ns_dormant", vec![small_doc(300)])
        .await
        .unwrap();
    engine.compact("ns_dormant").await.unwrap();

    assert!(
        wait_until(Duration::from_secs(20), || {
            let s = engine.scheduler_stats();
            s.dirty_namespaces == 1 && s.auto_compactions_triggered >= 2
        })
        .await,
        "eligible namespaces must be auto-compacted until only the sub-threshold one remains: {:?}",
        engine.scheduler_stats()
    );
    let stats = engine.scheduler_stats();
    assert!(stats.auto_compactions_completed >= 2);
    assert_eq!(stats.cas_surrenders, 0);
    assert_eq!(stats.transient_backoffs, 0);
    assert_eq!(
        stats.tracked_touched_namespaces, 0,
        "orphan sweeps are disabled"
    );
    assert_eq!(
        engine
            .count("ns_high", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        8
    );
    assert_eq!(
        engine
            .count("ns_low", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        4
    );
    assert_eq!(
        engine
            .count("ns_idle", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        2
    );
    assert_eq!(
        engine
            .count("ns_dormant", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        1
    );
    assert_eq!(engine.scheduler_stats().dirty_namespaces, 1);

    // Zero dormant scanning: with nothing eligible, ticks perform zero remote IO even after the
    // clock jumps (the idle reaper may unload handles, but never touches object storage).
    tokio::time::sleep(Duration::from_millis(100)).await;
    let quiet = engine.metrics().storage;
    clock.advance_ms(60_000);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let after = engine.metrics().storage;
    assert_eq!(
        io_sum(&after),
        io_sum(&quiet),
        "idle ticks must not issue IO"
    );
    assert_eq!(engine.scheduler_stats().dirty_namespaces, 1);

    // Cooperative shutdown: flushes/awaits everything, idempotent, writes rejected afterwards.
    let t0 = Instant::now();
    tokio::time::timeout(Duration::from_secs(5), engine.shutdown())
        .await
        .unwrap();
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert!(engine.is_shutdown());
    assert!(matches!(
        engine.upsert("ns_idle", vec![small_doc(400)]).await,
        Err(KallimaError::EngineClosed)
    ));
    engine.shutdown().await;
    assert_eq!(
        engine
            .count("ns_high", None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        8,
        "reads stay valid after shutdown"
    );
    let closed = engine.metrics().storage;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(io_sum(&engine.metrics().storage), io_sum(&closed));

    // ---- Scenario B: exponential backoff on transient failure (ManualClock, no retries) ----
    {
        let obj = tmp.path().join("backoff_obj");
        let io = IoConfig {
            max_retries: 0,
            ..IoConfig::default()
        };
        let storage =
            Arc::new(StorageClient::from_config_with_io(&local_store(obj.clone()), io).unwrap());
        let registry = Arc::new(default_registry());
        let cache = Arc::new(
            NamespaceCacheManager::new(
                CacheConfig {
                    dir: tmp.path().join("backoff_cache"),
                    max_disk_bytes: 256 * 1024 * 1024,
                    max_hot_namespaces: 16,
                    idle_unload_secs: 0,
                    eventual_window_ms: 0,
                    ..CacheConfig::default()
                },
                storage.clone(),
                registry.clone(),
                clock.clone(),
            )
            .unwrap(),
        );
        let comp_cfg = CompactionConfig {
            wal_count_threshold: 4,
            ..engine_cfg(obj.clone(), tmp.path().join("x")).compaction
        };
        let compactor = Compactor::new(
            comp_cfg.clone(),
            "tantivy-split-v1".into(),
            "flat-sq8-v1".into(),
            kallima_core::DEFAULT_TOKENIZER_ID.into(),
            storage.clone(),
            registry,
            cache.clone(),
            clock.clone(),
        );
        let sched = MaintenanceScheduler::new(
            SchedulerConfig {
                auto_compact: true,
                tick_interval_ms: 100,
                ..SchedulerConfig::default()
            },
            comp_cfg.clone(),
            clock.clone(),
        );
        let ns = "ns_backoff";
        for seq in 1..=4u64 {
            let batch = WalBatch {
                seq,
                written_at_ms: clock.now_ms(),
                ops: vec![WalOp::Upsert {
                    document: Document {
                        id: format!("b_{seq}"),
                        text: Some(format!("backoff doc {seq}")),
                        vector: None,
                        attributes: BTreeMap::new(),
                        created_at_ms: clock.now_ms(),
                        updated_at_ms: clock.now_ms(),
                        expires_at_ms: None,
                        ..Default::default()
                    },
                }],
            };
            append_wal_conditional(&storage, ns, &batch).await.unwrap();
        }
        sched.observe(
            ns,
            DirtySnapshot {
                uncompacted_wals: 4,
                ..Default::default()
            },
        );
        let now = clock.now_ms();
        assert_eq!(sched.most_urgent(now).map(|(n, _)| n), Some(ns.to_string()));

        storage.add_transient_failures(1);
        let report = sched.run_tick(&compactor, &cache).await;
        assert_eq!(report.compaction, Some(CompactionOutcome::BackedOff));
        assert_eq!(sched.stats().transient_backoffs, 1);
        assert_eq!(sched.stats().auto_compactions_completed, 0);
        assert!(
            sched.most_urgent(now).is_none(),
            "backoff must suppress immediate retries"
        );
        assert!(
            sched.most_urgent(now + 200).is_some(),
            "2^1 * tick = 200 ms backoff"
        );

        // Only once the injected clock passes the backoff does the next tick retry (and succeed).
        assert_eq!(sched.run_tick(&compactor, &cache).await.compaction, None);
        clock.advance_ms(200);
        let report = sched.run_tick(&compactor, &cache).await;
        assert_eq!(report.compaction, Some(CompactionOutcome::Compacted));
        assert_eq!(sched.stats().auto_compactions_completed, 1);
        assert_eq!(sched.stats().dirty_namespaces, 0);

        let verify = engine_cfg(obj, tmp.path().join("backoff_verify_cache"));
        let cold = KallimaEngine::open_with(
            verify,
            default_registry(),
            clock.clone(),
            Arc::new(
                StorageClient::from_config(&local_store(tmp.path().join("backoff_obj"))).unwrap(),
            ),
        )
        .unwrap();
        assert_eq!(
            cold.count(ns, None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            4
        );
    }

    // ---- Scenario C: clean CAS surrender against a faster competing compactor ----
    {
        let obj = tmp.path().join("cas_obj");
        let mut a_cfg = engine_cfg(obj.clone(), tmp.path().join("cas_cache_a"));
        a_cfg.compaction.wal_count_threshold = 4;
        a_cfg.compaction.gc_grace_period_secs = 300;
        a_cfg.scheduler = SchedulerConfig {
            auto_compact: true,
            tick_interval_ms: 10,
            ..SchedulerConfig::default()
        };
        let a_store = StorageClient::from_config_with_io(&a_cfg.storage, a_cfg.io.clone())
            .unwrap()
            .with_simulated_get_delay(Duration::from_millis(200));
        let a =
            KallimaEngine::open_with(a_cfg, default_registry(), clock.clone(), Arc::new(a_store))
                .unwrap();
        for i in 0..4 {
            a.upsert("ns_cas", vec![small_doc(i)]).await.unwrap();
        }
        // Wait until the slow scheduler instance has *started* its compaction (it now spends
        // >= 800 ms reading WALs), then let a fast instance win the manifest CAS.
        assert!(
            wait_until(Duration::from_secs(10), || {
                a.metrics().auto_compactions_triggered == 1
            })
            .await
        );

        let mut b_cfg = engine_cfg(obj.clone(), tmp.path().join("cas_cache_b"));
        b_cfg.compaction.wal_count_threshold = 4;
        b_cfg.compaction.gc_grace_period_secs = 300;
        let b = KallimaEngine::open_with(
            b_cfg,
            default_registry(),
            clock.clone(),
            Arc::new(StorageClient::from_config(&local_store(obj.clone())).unwrap()),
        )
        .unwrap();
        let rep = b.compact("ns_cas").await.unwrap();
        assert!(rep.performed && rep.new_epoch == 1);

        assert!(
            wait_until(Duration::from_secs(20), || a
                .scheduler_stats()
                .cas_surrenders
                == 1)
            .await,
            "losing compactor must surrender on PreconditionFailed: {:?}",
            a.scheduler_stats()
        );
        let s = a.scheduler_stats();
        assert_eq!(s.auto_compactions_completed, 0);
        assert_eq!(s.dirty_namespaces, 0);
        assert_eq!(s.transient_backoffs, 0);
        // The loser cleaned up its uncommitted upload; only the winner's segment remains.
        let seg_dir = obj.join("ns").join("ns_cas").join("segments");
        let segs: Vec<_> = std::fs::read_dir(&seg_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            segs.len(),
            1,
            "loser must delete its orphaned upload: {segs:?}"
        );
        assert_eq!(
            a.count("ns_cas", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            4
        );
        a.shutdown().await;
    }

    // ---- Scenario E: tombstone ratio triggers a proactive MAJOR compaction ----
    {
        let mut tomb_cfg = engine_cfg(tmp.path().join("tomb_obj"), tmp.path().join("tomb_cache"));
        // WAL thresholds disabled so only tombstone pressure can drive the scheduler.
        tomb_cfg.compaction.wal_count_threshold = 0;
        tomb_cfg.compaction.wal_bytes_threshold = 0;
        tomb_cfg.compaction.gc_grace_period_secs = 300;
        tomb_cfg.scheduler = SchedulerConfig {
            auto_compact: true,
            tick_interval_ms: 10,
            tombstone_trigger_ratio: 0.25,
            ..SchedulerConfig::default()
        };
        let tomb = KallimaEngine::open_with(
            tomb_cfg,
            default_registry(),
            clock.clone(),
            Arc::new(
                StorageClient::from_config(&local_store(tmp.path().join("tomb_obj"))).unwrap(),
            ),
        )
        .unwrap();
        let docs = (0..10).map(small_doc).collect();
        tomb.upsert("ns_tomb", docs).await.unwrap();
        let base = tomb.compact("ns_tomb").await.unwrap();
        assert_eq!(base.segments_after, 1);
        assert_eq!(tomb.scheduler_stats().dirty_namespaces, 0);

        // 2 of 10 deleted (20% < 25%): tracked but not eligible.
        tomb.delete("ns_tomb", vec!["d_000000".into(), "d_000001".into()])
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(tomb.scheduler_stats().auto_compactions_triggered, 0);

        // A third delete crosses 25% -> major compaction purges tombstones and WALs.
        tomb.delete("ns_tomb", vec!["d_000002".into()])
            .await
            .unwrap();
        assert!(
            wait_until(Duration::from_secs(20), || {
                tomb.scheduler_stats().auto_compactions_completed >= 1
            })
            .await
        );
        assert!(
            wait_until(Duration::from_secs(10), || {
                tomb.scheduler_stats().dirty_namespaces == 0
            })
            .await
        );
        assert_eq!(
            tomb.count("ns_tomb", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            7
        );
        let listing = std::fs::read_dir(
            tmp.path()
                .join("tomb_obj")
                .join("ns")
                .join("ns_tomb")
                .join("segments"),
        )
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect::<Vec<_>>();
        assert!(
            !listing.iter().any(|f| f.ends_with(".del")),
            "major compaction must collapse deletion bitmaps: {listing:?}"
        );
        tomb.shutdown().await;
    }

    // ---- Scenario D: a sleeping group-commit flusher drains on shutdown instead of waiting ----
    {
        let mut gc_cfg = engine_cfg(tmp.path().join("gc_obj"), tmp.path().join("gc_cache"));
        gc_cfg.write.group_commit_ms = 5_000;
        gc_cfg.scheduler = SchedulerConfig {
            auto_compact: true,
            tick_interval_ms: 10,
            ..SchedulerConfig::default()
        };
        let gc_engine = KallimaEngine::open_with(
            gc_cfg,
            default_registry(),
            clock.clone(),
            Arc::new(StorageClient::from_config(&local_store(tmp.path().join("gc_obj"))).unwrap()),
        )
        .unwrap();
        assert_eq!(
            gc_engine
                .count("ns_gc", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            0
        );
        let eng = gc_engine.clone();
        let queued = tokio::spawn(async move { eng.upsert("ns_gc", vec![small_doc(1)]).await });
        assert!(
            wait_until(Duration::from_secs(5), || {
                gc_engine.metrics().pending_group_commit_writes == 1
            })
            .await,
            "write must be parked in the group-commit queue"
        );
        let t0 = Instant::now();
        tokio::time::timeout(Duration::from_secs(3), gc_engine.shutdown())
            .await
            .unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "shutdown must not wait for the 5 s coalescing window"
        );
        let wr = queued.await.unwrap().unwrap();
        assert_eq!(wr.affected_count, 1);
        assert_eq!(gc_engine.metrics().pending_group_commit_writes, 0);
        assert_eq!(
            gc_engine
                .count("ns_gc", None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            1
        );
        assert!(matches!(
            gc_engine.upsert("ns_gc", vec![small_doc(2)]).await,
            Err(KallimaError::EngineClosed)
        ));
    }
}

#[tokio::test]
async fn test_autonomous_orphan_sweeper_respects_list_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(BASE_MS));
    let obj_root = tmp.path().join("sweep_obj");

    let mut cfg = engine_cfg(obj_root.clone(), tmp.path().join("sweep_cache"));
    cfg.scheduler = SchedulerConfig {
        auto_compact: false,
        tick_interval_ms: 10,
        auto_orphan_sweep: true,
        orphan_sweep_interval_secs: 3600,
        max_orphan_list_per_min: 4,
        tombstone_trigger_ratio: 0.25,
        ..SchedulerConfig::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&local_store(obj_root.clone())).unwrap()),
    )
    .unwrap();

    // Simulate a crashed compactor that uploaded a `.kseg` but never committed its manifest.
    // Written BEFORE `ns_a` is touched so the very first sweep of `ns_a` already sees it.
    let seg_dir = obj_root.join("ns").join("ns_a").join("segments");
    std::fs::create_dir_all(&seg_dir).unwrap();
    let orphan = seg_dir.join("01JORPHANSWEEPTEST0000000.kseg");
    std::fs::write(&orphan, vec![0x5Au8; 2048]).unwrap();
    for ns in ["ns_a", "ns_b", "ns_c"] {
        engine.upsert(ns, vec![small_doc(1)]).await.unwrap();
    }

    // First writes use 3 LISTs each for hydration, preflight and WAL confirmation. The budget allows 4 LIST calls per
    // minute = 2 sweeps (up to 2 LISTs each). Only the first has candidates and needs CAS confirmation.
    assert!(
        wait_until(Duration::from_secs(10), || {
            engine.scheduler_stats().auto_orphan_sweeps == 2
        })
        .await
    );
    tokio::time::sleep(Duration::from_millis(150)).await;
    let stats = engine.scheduler_stats();
    assert_eq!(
        stats.auto_orphan_sweeps, 2,
        "LIST budget must cap sweeps per minute"
    );
    assert!(stats.orphan_list_calls_last_min <= 4);
    assert_eq!(engine.metrics().storage.lists, 3 * 3 + 3);
    assert!(
        !orphan.exists(),
        "orphan in the first-swept namespace must be reclaimed"
    );
    assert_eq!(stats.tracked_touched_namespaces, 3);

    // Sliding the window one minute forward releases budget only for namespaces whose sweep
    // interval has elapsed: `ns_c` (never swept) runs, `ns_a`/`ns_b` are still inside 3600 s.
    clock.advance_ms(60_001);
    assert!(
        wait_until(Duration::from_secs(10), || {
            engine.scheduler_stats().auto_orphan_sweeps == 3
        })
        .await
    );
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(engine.scheduler_stats().auto_orphan_sweeps, 3);
    assert_eq!(engine.metrics().storage.lists, 3 * 3 + 4);

    // After the full interval every namespace is due again: the budget admits exactly two more.
    clock.advance_ms(3_600_000);
    assert!(
        wait_until(Duration::from_secs(10), || {
            engine.scheduler_stats().auto_orphan_sweeps == 5
        })
        .await
    );
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(engine.scheduler_stats().auto_orphan_sweeps, 5);
    assert_eq!(engine.metrics().storage.lists, 3 * 3 + 6);

    engine.shutdown().await;

    // Live data survived every sweep.
    let verify_cfg = engine_cfg(obj_root, tmp.path().join("sweep_verify_cache"));
    let verify = KallimaEngine::open_with(
        verify_cfg,
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&local_store(tmp.path().join("sweep_obj"))).unwrap()),
    )
    .unwrap();
    for ns in ["ns_a", "ns_b", "ns_c"] {
        assert_eq!(
            verify
                .count(ns, None, ConsistencyLevel::Strong)
                .await
                .unwrap(),
            1
        );
    }
}
