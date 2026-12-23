use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, KallimaEngine,
    KallimaError, NamespaceQuota, NamespaceUsageSnapshot, QueryRequest, StorageConfig, UpsertDoc,
    UsageSink, VerifyIssue, VerifyOptions,
};

fn mk_doc(id: &str, text: &str, vec: Vec<f32>) -> UpsertDoc {
    let mut attributes = BTreeMap::new();
    attributes.insert("tag".into(), AttrValue::String("v1".into()));
    UpsertDoc {
        id: id.into(),
        text: Some(text.into()),
        vector: Some(vec),
        attributes,
        ttl_secs: None,
        created_at_ms: None,
        ..Default::default()
    }
}

#[tokio::test]
async fn test_per_namespace_quotas_docs_storage_qps_and_egress() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());
    let cfg = EngineConfig {
        storage: storage_cfg.clone(),
        cache: CacheConfig {
            dir: tmp.path().join("cache_a"),
            ..Default::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 1000,
            ..Default::default()
        },
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    // 1. Set quota on a brand-new namespace (creates epoch 0, 0 RAM tracked for dormant namespaces)
    let ep = engine
        .set_namespace_quota(
            "tenant_q",
            Some(NamespaceQuota {
                max_docs: Some(2),
                max_qps: Some(2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(ep, 0);
    // Dormant namespace with quota persisted in Manifest must NOT consume UsageLedger RAM!
    assert_eq!(engine.metrics().usage_tracked_namespaces, 0);

    // 2. Enforce `max_docs = 2`: 2 new docs succeed, 3rd fails with QuotaExceeded("max_docs")
    engine
        .upsert(
            "tenant_q",
            vec![
                mk_doc("d1", "hello world alpha", vec![1.0, 0.0, 0.0, 0.0]),
                mk_doc("d2", "hello world beta", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .await
        .unwrap();

    let err = engine
        .upsert(
            "tenant_q",
            vec![mk_doc("d3", "overflow doc", vec![0.0, 0.0, 1.0, 0.0])],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            KallimaError::QuotaExceeded {
                resource: "max_docs",
                current: 3,
                limit: 2,
                ..
            }
        ),
        "expected max_docs QuotaExceeded, got {err:?}"
    );

    // Updating an existing live doc ID is allowed even at max_docs cap!
    engine
        .upsert(
            "tenant_q",
            vec![mk_doc(
                "d1",
                "hello world alpha updated",
                vec![1.0, 0.0, 0.0, 0.0],
            )],
        )
        .await
        .unwrap();

    // Deleting 1 doc frees a slot so d3 now succeeds!
    engine.delete("tenant_q", vec!["d2".into()]).await.unwrap();
    engine
        .upsert(
            "tenant_q",
            vec![mk_doc("d3", "hello world gamma", vec![0.0, 0.0, 1.0, 0.0])],
        )
        .await
        .unwrap();

    // 3. Enforce `max_qps = 2` deterministically via ManualClock (zero thread::sleep!)
    let q = QueryRequest {
        text: Some("hello".into()),
        top_k: 5,
        ..Default::default()
    };
    engine.query("tenant_q", q.clone()).await.unwrap();
    clock.advance_ms(200);
    engine.query("tenant_q", q.clone()).await.unwrap();
    clock.advance_ms(200);
    let qps_err = engine.query("tenant_q", q.clone()).await.unwrap_err();
    assert!(
        matches!(
            qps_err,
            KallimaError::QuotaExceeded {
                resource: "max_qps",
                current: 2,
                limit: 2,
                ..
            }
        ),
        "expected max_qps QuotaExceeded, got {qps_err:?}"
    );

    // Advance clock past the 1s sliding window -> query succeeds again!
    clock.advance_ms(1_000);
    engine.query("tenant_q", q.clone()).await.unwrap();

    // 4. Compact & verify quota persists across Compaction AND cold restart!
    engine.compact_full("tenant_q").await.unwrap();
    let persisted = engine.get_namespace_quota("tenant_q").await.unwrap();
    assert_eq!(persisted.as_ref().and_then(|q| q.max_docs), Some(2));

    // Set tight `max_storage_bytes` + `max_egress_bytes_per_min`
    engine
        .set_namespace_quota(
            "tenant_q",
            Some(NamespaceQuota {
                max_docs: Some(2),
                max_storage_bytes: Some(100), // already smaller than compacted segment
                max_egress_bytes_per_min: Some(64), // smaller than a cold `.kseg` download
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    // Cold engine instance against same object storage enforces persisted quotas!
    let mut cfg_cold = cfg.clone();
    cfg_cold.cache.dir = tmp.path().join("cache_cold");
    let engine_cold =
        KallimaEngine::open_with(cfg_cold, default_registry(), clock.clone(), storage.clone())
            .unwrap();

    // Storage quota rejects writes on cold restart
    let storage_err = engine_cold
        .upsert(
            "tenant_q",
            vec![mk_doc(
                "d1",
                "too large for 100 byte storage cap",
                vec![1.0, 0.0, 0.0, 0.0],
            )],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            storage_err,
            KallimaError::QuotaExceeded {
                resource: "max_storage_bytes",
                ..
            }
        ),
        "expected max_storage_bytes QuotaExceeded, got {storage_err:?}"
    );

    // Cold read triggers download exceeding 64 B/min egress cap -> rejected with max_egress_bytes_per_min!
    let egress_err = engine_cold
        .count("tenant_q", None, ConsistencyLevel::Strong)
        .await
        .unwrap_err();
    assert!(
        matches!(
            egress_err,
            KallimaError::QuotaExceeded {
                resource: "max_egress_bytes_per_min",
                ..
            }
        ),
        "expected max_egress_bytes_per_min QuotaExceeded, got {egress_err:?}"
    );

    // Advance 61s so the sliding 60-sec egress window expires -> Warm/Hot read succeeds!
    clock.advance_ms(61_000);
    let cnt = engine_cold
        .count("tenant_q", None, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(cnt, 2);
    assert!(engine_cold.metrics().quota_rejections >= 2);
}

struct RecordingSink {
    events: Mutex<Vec<NamespaceUsageSnapshot>>,
}

impl UsageSink for RecordingSink {
    fn on_usage_flush(&self, snapshot: NamespaceUsageSnapshot) {
        self.events.lock().unwrap().push(snapshot);
    }
}

#[tokio::test]
async fn test_usage_ledger_tracks_per_ns_egress_and_bounded_lru() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());
    let cfg = EngineConfig {
        storage: storage_cfg,
        cache: CacheConfig {
            dir: tmp.path().join("cache_1"),
            ..Default::default()
        },
        usage_max_tracked_namespaces: 3, // tiny LRU cap to test eviction
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )
    .unwrap();

    // Populate and compact two namespaces with > 64 KiB `.kseg v2` segments so
    // `DOCS_ONLY` count deterministically exercises HTTP `Range` partial hydration
    // instead of the `<= 64 KiB` tiny-segment 1-RTT full-GET fast path.
    let make_vec = |seed: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(256);
        let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..256 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            v.push(((x >> 40) as f32) / ((1u32 << 24) as f32) - 0.5);
        }
        v
    };
    for ns in ["ns_a", "ns_b"] {
        let docs: Vec<UpsertDoc> = (0..80)
            .map(|i| {
                mk_doc(
                    &format!("doc_{i}"),
                    &format!("Document {i} for namespace {ns} with searchable text"),
                    make_vec(i + 1),
                )
            })
            .collect();
        engine.upsert(ns, docs).await.unwrap();
        engine.compact_full(ns).await.unwrap();
    }

    // Open a cold engine with fresh cache to measure exact per-namespace `.kseg v2` Range egress!
    let mut cfg_cold = cfg;
    cfg_cold.cache.dir = tmp.path().join("cache_cold");
    let cold_storage = Arc::new(StorageClient::from_config(&cfg_cold.storage).unwrap());
    let cold_eng = KallimaEngine::open_with(
        cfg_cold,
        default_registry(),
        clock.clone(),
        cold_storage.clone(),
    )
    .unwrap();
    let sink = Arc::new(RecordingSink {
        events: Mutex::new(Vec::new()),
    });
    cold_eng.set_usage_sink(Some(sink.clone()));

    let cnt_a = cold_eng
        .count("ns_a", None, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(cnt_a, 80);
    let q_b = cold_eng
        .query(
            "ns_b",
            QueryRequest {
                text: Some("searchable".into()),
                vector: Some(make_vec(1)),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(!q_b.results.is_empty());

    let ua = cold_eng.namespace_usage("ns_a").expect("ns_a tracked");
    let ub = cold_eng.namespace_usage("ns_b").expect("ns_b tracked");
    assert!(ua.oss_egress_bytes > 0, "ns_a egress must be attributed");
    assert!(ub.oss_egress_bytes > 0, "ns_b egress must be attributed");
    // ns_b hydrated ft+vec+docs_vec while ns_a only hydrated docs.kcol via Range!
    assert!(
        ub.oss_egress_bytes > ua.oss_egress_bytes * 2,
        "full hybrid query egress ({}) should significantly exceed DOCS_ONLY count egress ({})",
        ub.oss_egress_bytes,
        ua.oss_egress_bytes
    );
    assert_eq!(
        ua.oss_egress_bytes + ub.oss_egress_bytes,
        cold_storage.metrics().bytes_downloaded,
        "sum of per-namespace egress must exactly match StorageClient.bytes_downloaded"
    );
    assert_eq!(ua.read_queries, 1);
    assert_eq!(ua.cold_hits, 1);
    assert_eq!(ub.read_queries, 1);
    assert_eq!(ub.cold_hits, 1);

    // Write to ns_c and ns_d to exceed `usage_max_tracked_namespaces = 3` -> LRU evicts `ns_a`!
    cold_eng
        .upsert("ns_c", vec![mk_doc("c1", "c", vec![1.0, 0.0, 0.0, 0.0])])
        .await
        .unwrap();
    cold_eng
        .upsert("ns_d", vec![mk_doc("d1", "d", vec![1.0, 0.0, 0.0, 0.0])])
        .await
        .unwrap();

    assert_eq!(cold_eng.metrics().usage_tracked_namespaces, 3);
    assert!(
        cold_eng.namespace_usage("ns_a").is_none(),
        "oldest ns_a should be LRU-evicted"
    );
    {
        let flushed = sink.events.lock().unwrap();
        assert!(
            flushed.iter().any(|s| s.namespace == "ns_a"),
            "UsageSink must receive evicted ns_a snapshot"
        );
    }
    let drained = cold_eng.drain_usage_events();
    assert!(
        drained.len() >= 4,
        "drained events should include evicted + active snapshots"
    );
}

#[tokio::test]
async fn test_verify_namespace_detects_corrupt_kseg_del_and_orphans() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());
    let cfg = EngineConfig {
        storage: storage_cfg,
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            ..Default::default()
        },
        compaction: CompactionConfig {
            gc_grace_period_secs: 0,
            max_segments: 4,
            tier_size_ratio: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let engine =
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone()).unwrap();

    // 1. Build a healthy namespace with base `.kseg` + `.del` bitmap sidecar + uncompacted WAL
    let base_docs: Vec<UpsertDoc> = (0..20)
        .map(|i| {
            mk_doc(
                &format!("d{i}"),
                &format!("base doc {i}"),
                vec![1.0, 0.0, 0.0, 0.0],
            )
        })
        .collect();
    engine.upsert("fsck_ns", base_docs).await.unwrap();
    engine.compact_full("fsck_ns").await.unwrap();

    // Delete 1 doc and run tiered compaction -> produces a `.del` bitmap (`del_gen == 1`)!
    engine.delete("fsck_ns", vec!["d0".into()]).await.unwrap();
    engine.compact("fsck_ns").await.unwrap();

    // Add 1 uncompacted WAL so verify checks WALs too
    engine
        .upsert(
            "fsck_ns",
            vec![mk_doc("d_wal", "uncompacted", vec![0.0, 1.0, 0.0, 0.0])],
        )
        .await
        .unwrap();

    // Clean baseline check must be 100% healthy!
    let clean = engine
        .verify_namespace("fsck_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(clean.healthy, "clean namespace must be healthy: {clean:?}");
    assert_eq!(clean.checked_segments, 1);
    assert_eq!(clean.checked_del_bitmaps, 1);
    assert_eq!(clean.checked_wals, 1);
    assert!(clean.orphan_objects.is_empty());

    let manifest = load_latest_manifest(&storage, "fsck_ns")
        .await
        .unwrap()
        .unwrap();
    let seg = &manifest.segments[0];
    let seg_key = storage.segment_key("fsck_ns", &seg.seg_id);
    let del_key = storage.del_bitmap_key("fsck_ns", &seg.seg_id, seg.del_gen);
    let orig_seg = storage.get_bytes(&seg_key).await.unwrap().unwrap();
    let orig_del = storage.get_bytes(&del_key).await.unwrap().unwrap();

    // Fast checks read manifests, but no segment, deletion bitmap or WAL bodies.
    let fast = VerifyOptions {
        verify_checksums: false,
        ..Default::default()
    };
    let gets = storage.metrics().gets;
    let quick = engine.verify_namespace("fsck_ns", fast).await.unwrap();
    assert!(quick.healthy);
    assert_eq!(
        (
            quick.checked_segments,
            quick.checked_del_bitmaps,
            quick.checked_wals
        ),
        (1, 1, 1)
    );
    assert_eq!(
        storage.metrics().gets - gets,
        1,
        "only the current manifest"
    );
    storage.delete_key(&seg_key).await.unwrap();
    storage.delete_key(&del_key).await.unwrap();
    let missing = engine.verify_namespace("fsck_ns", fast).await.unwrap();
    assert!(!missing.healthy);
    assert!(missing
        .issues
        .iter()
        .any(|i| matches!(i, VerifyIssue::MissingSegment { .. })));
    assert!(missing
        .issues
        .iter()
        .any(|i| matches!(i, VerifyIssue::MissingDelBitmap { .. })));
    storage
        .put_overwrite(&seg_key, orig_seg.clone())
        .await
        .unwrap();
    storage
        .put_overwrite(&del_key, orig_del.clone())
        .await
        .unwrap();

    // 2. Inject an unreachable orphan `.kseg` object -> detected without deleting it!
    let orphan_key = storage.segment_key("fsck_ns", "ORPHAN_CRASH_SEG");
    storage
        .put_overwrite(&orphan_key, Bytes::from_static(b"orphan_payload"))
        .await
        .unwrap();
    let rep_orphan = engine
        .verify_namespace("fsck_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(!rep_orphan.healthy);
    assert_eq!(rep_orphan.orphan_objects.len(), 1);
    assert!(rep_orphan
        .issues
        .iter()
        .any(|i| matches!(i, VerifyIssue::OrphanObjectsFound { count: 1 })));
    // Clean up orphan before next fault
    storage.delete_key(&orphan_key).await.unwrap();

    // 3. Flip 1 byte inside `.kseg` payload -> `CorruptSegment` detected via entry CRC32!
    let mut bad_seg = orig_seg.to_vec();
    bad_seg[16] ^= 0xFF;
    storage
        .put_overwrite(&seg_key, Bytes::from(bad_seg))
        .await
        .unwrap();
    let rep_kseg = engine
        .verify_namespace("fsck_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(!rep_kseg.healthy);
    assert!(
        rep_kseg
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::CorruptSegment { .. })),
        "expected CorruptSegment, got {:?}",
        rep_kseg.issues
    );
    // Restore clean `.kseg`
    storage.put_overwrite(&seg_key, orig_seg).await.unwrap();

    // 4. Flip 1 byte inside `.del` bitmap -> `CorruptDelBitmap` detected via KDEL CRC32!
    let mut bad_del = orig_del.to_vec();
    let last_idx = bad_del.len() - 1;
    bad_del[last_idx] ^= 0xAA;
    storage
        .put_overwrite(&del_key, Bytes::from(bad_del))
        .await
        .unwrap();
    let rep_del = engine
        .verify_namespace("fsck_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(!rep_del.healthy);
    assert!(
        rep_del
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::CorruptDelBitmap { .. })),
        "expected CorruptDelBitmap, got {:?}",
        rep_del.issues
    );
    // Restore clean `.del` -> healthy again!
    storage.put_overwrite(&del_key, orig_del).await.unwrap();
    let restored = engine
        .verify_namespace("fsck_ns", VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        restored.healthy,
        "restored namespace must be healthy: {restored:?}"
    );
}

#[tokio::test]
async fn test_prometheus_text_format_validity() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());
    let cfg = EngineConfig {
        storage: storage_cfg,
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock, storage).unwrap();

    let before = engine.render_prometheus_text();
    engine
        .set_namespace_quota(
            "prom_ns",
            Some(NamespaceQuota {
                max_docs: Some(1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    engine
        .upsert(
            "prom_ns",
            vec![mk_doc("p1", "hello prometheus", vec![1.0, 0.0])],
        )
        .await
        .unwrap();
    // Trigger 1 quota rejection
    let _ = engine
        .upsert("prom_ns", vec![mk_doc("p2", "overflow", vec![0.0, 1.0])])
        .await;
    engine.compact_full("prom_ns").await.unwrap();

    let after = engine.render_prometheus_text();
    assert_ne!(before, after);

    // Validate Prometheus exposition text format 0.0.4: every non-comment line is `<metric>[{labels}] <number>`
    let mut help_count = 0usize;
    let mut type_count = 0usize;
    let mut samples: BTreeMap<String, f64> = BTreeMap::new();
    for line in after.lines() {
        if line.is_empty() {
            continue;
        }
        if line.starts_with("# HELP ") {
            help_count += 1;
        } else if line.starts_with("# TYPE ") {
            type_count += 1;
        } else {
            let mut parts = line.split_whitespace();
            let key = parts.next().expect("metric key");
            let val_str = parts.next().expect("metric value");
            assert!(
                parts.next().is_none(),
                "unexpected trailing tokens in: {line}"
            );
            let val: f64 = val_str.parse().expect("numeric prometheus value");
            samples.insert(key.to_string(), val);
        }
    }

    assert!(help_count >= 15 && help_count == type_count);
    assert_eq!(samples.get("kallima_quota_rejections_total"), Some(&1.0));
    assert_eq!(
        samples.get("kallima_compactions_completed_total"),
        Some(&1.0)
    );
    assert_eq!(samples.get("kallima_usage_tracked_namespaces"), Some(&1.0));
    assert!(
        samples
            .get("kallima_storage_requests_total{op=\"put\"}")
            .copied()
            .unwrap_or(0.0)
            >= 2.0
    );
}
