use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::clock::{Clock, ManualClock};
use kallima_core::config::{
    CacheConfig, EngineConfig, QueryGuardrailsConfig, QueryGuardrailsOverride, StorageConfig,
};
use kallima_core::dtype::{ScalarValue, TableId};
use kallima_core::engine::{AggregateRequest, KallimaEngine, QueryRequest, ScanRequest};
use kallima_core::error::KallimaError;
use kallima_core::governance::NamespaceQuota;
use kallima_core::index::default_registry;
use kallima_core::plan::{AggMetric, Expr, LogicalPlan, SortKey};
use kallima_core::runtime::memory::MemoryPoolKind;
use kallima_core::runtime::{ExecutionContext, QueryGuardrailTracker};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, ConsistencyLevel, Filter, FullTextOptions, PatchDoc, SnapshotRef, TextMatchMode,
    UpsertDoc,
};
use tempfile::TempDir;

fn make_engine(
    cache_dir: &TempDir,
    clock: Arc<ManualClock>,
    tweak: impl FnOnce(&mut EngineConfig),
) -> KallimaEngine {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: cache_dir.path().to_path_buf(),
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.observability.slow_query_threshold_ms = 0; // capture every query profile deterministically
    tweak(&mut cfg);
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).expect("storage"));
    KallimaEngine::open_with(cfg, default_registry(), clock, storage).expect("open engine")
}

fn make_doc(id: &str, text: &str, vec: Option<Vec<f32>>, cat: &str, score: i64) -> UpsertDoc {
    let mut attributes = BTreeMap::new();
    attributes.insert("category".into(), AttrValue::String(cat.into()));
    attributes.insert("score".into(), AttrValue::I64(score));
    UpsertDoc {
        id: id.into(),
        text: Some(text.into()),
        vector: vec,
        attributes,
        ttl_secs: None,
        created_at_ms: None,
        ..Default::default()
    }
}

#[tokio::test]
async fn test_es_circuit_breakers_pre_allocation_and_stats() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let engine = make_engine(&tmp, clock, |cfg| {
        // Admit the 15 MiB Tantivy build. Step 5 explicitly pins all but 1 KiB.
        cfg.runtime.memory_budget_bytes = 16 * 1024 * 1024;
        cfg.guardrails.max_top_k = 10;
        cfg.guardrails.max_expanded_terms = 4;
        cfg.guardrails.max_regex_dfa_bytes = 2048;
        cfg.guardrails.max_multi_query_fanout = 3;
    });

    // Seed 12 docs with distinct prefix/fuzzy-matching terms ("metric00".."metric11" + "kazz".."klzz").
    let mut docs = Vec::new();
    for i in 0..12 {
        let term = format!("metric{i:02}");
        let fuzzy_term = format!("k{}", (b'a' + (i as u8)) as char);
        let text = format!("{term} alpha{i:02} {fuzzy_term}zz shared_token");
        docs.push(make_doc(
            &format!("d{i:02}"),
            &text,
            Some(vec![1.0, (i as f32) * 0.1, 0.0, 0.0]),
            "ops",
            i as i64,
        ));
    }
    engine.upsert("ns_cb", docs).await.unwrap();

    // 1. max_top_k pre-allocation breaker
    let err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                top_k: 25,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "KLM-3010");
    assert!(!err.is_retriable());
    assert!(
        matches!(
            err,
            KallimaError::CircuitBreakerTripped {
                breaker: "max_top_k",
                limit: 10,
                observed: 25,
                ..
            }
        ),
        "unexpected err: {err}"
    );

    // Per-request override can relax max_top_k for an admin call.
    let ok_resp = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                top_k: 12,
                guardrails: Some(QueryGuardrailsOverride {
                    max_top_k: Some(20),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(ok_resp.results.len(), 12);

    // 2. regex_dfa_size pre-allocation breaker vs normal syntax error (KLM-1001)
    let huge_regex = "(a|b|c|d){200}(e|f|g|h){200}";
    let regex_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                filter: Some(Filter::Regex {
                    field: "category".into(),
                    pattern: huge_regex.into(),
                }),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(regex_err.code(), "KLM-3010");
    assert!(
        matches!(
            regex_err,
            KallimaError::CircuitBreakerTripped {
                breaker: "regex_dfa_size",
                ..
            }
        ),
        "unexpected regex err: {regex_err}"
    );

    // Same breaker also guards Expr::StringOp(Regex) in system table queries.
    let sys_regex_err = engine
        .query_sys_table(
            "__sys_namespaces",
            Some(Expr::from_filter(&Filter::Regex {
                field: "namespace".into(),
                pattern: huge_regex.into(),
            })),
            Vec::new(),
            None,
            None,
        )
        .await
        .unwrap_err();
    assert_eq!(sys_regex_err.code(), "KLM-3010");

    // Syntax error in regex still maps to KLM-1001 (not a circuit breaker trip).
    let bad_syntax = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                filter: Some(Filter::Regex {
                    field: "category".into(),
                    pattern: "[unclosed".into(),
                }),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(bad_syntax.code(), "KLM-1001");

    // 3. max_expanded_terms on DeltaOverlay (Prefix + Fuzzy)
    let prefix_delta_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("metric".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Prefix,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(prefix_delta_err.code(), "KLM-3010");
    assert!(
        matches!(
            prefix_delta_err,
            KallimaError::CircuitBreakerTripped {
                breaker: "max_expanded_terms",
                ..
            }
        ),
        "got: {prefix_delta_err}"
    );

    let fuzzy_delta_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("kzzz".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Fuzzy { distance: 1 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(fuzzy_delta_err.code(), "KLM-3010");
    assert!(matches!(
        fuzzy_delta_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_expanded_terms",
            ..
        }
    ));

    // Compact into tantivy-split-v1 and verify the exact same breaker trips on compacted segment!
    let rep = engine.compact_full("ns_cb").await.unwrap();
    assert!(rep.performed);

    let prefix_seg_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("metric".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Prefix,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(prefix_seg_err.code(), "KLM-3010");
    assert!(matches!(
        prefix_seg_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_expanded_terms",
            ..
        }
    ));

    let fuzzy_seg_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("kzzz".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Fuzzy { distance: 1 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(fuzzy_seg_err.code(), "KLM-3010");
    assert!(matches!(
        fuzzy_seg_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_expanded_terms",
            ..
        }
    ));

    // Relaxing max_expanded_terms per-request allows the prefix query to succeed.
    let prefix_ok = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("metric".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Prefix,
                    ..Default::default()
                },
                guardrails: Some(QueryGuardrailsOverride {
                    max_expanded_terms: Some(64),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(prefix_ok.results.len(), 5);

    // 4. multi_query_fanout pre-allocation breaker
    assert!(engine.check_multi_query_fanout(3, None).is_ok());
    let fanout_err = engine.check_multi_query_fanout(8, None).unwrap_err();
    assert_eq!(fanout_err.code(), "KLM-3010");
    assert!(matches!(
        fanout_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "multi_query_fanout",
            limit: 3,
            observed: 8,
            ..
        }
    ));
    // Per-request override permits fanout=8.
    assert!(engine
        .check_multi_query_fanout(
            8,
            Some(&QueryGuardrailsOverride {
                max_multi_query_fanout: Some(16),
                ..Default::default()
            }),
        )
        .is_ok());

    // 5. memory_headroom pre-allocation breaker (retriable = true)
    let avail = engine.memory_manager().available_bytes();
    let pin_bytes = avail.saturating_sub(1024); // leave only 1 KiB global headroom
    let pinned = engine
        .memory_manager()
        .try_reserve(MemoryPoolKind::InflightIo, pin_bytes)
        .expect("reserve global headroom");
    let headroom_err = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                top_k: 10,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(headroom_err.code(), "KLM-3010");
    assert!(
        headroom_err.is_retriable(),
        "memory_headroom trip should be retriable"
    );
    assert!(matches!(
        headroom_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "memory_headroom",
            ..
        }
    ));
    drop(pinned);

    // Once headroom is freed, the exact same query succeeds cleanly.
    let recovered = engine
        .query(
            "ns_cb",
            QueryRequest {
                text: Some("shared_token".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                top_k: 10,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(recovered.results.len(), 10);

    // 6. Verify exact CircuitBreakerStats counters
    let stats = engine.circuit_breaker_stats();
    assert_eq!(stats.top_k_trips, 1);
    assert_eq!(stats.regex_dfa_trips, 2);
    assert_eq!(stats.expanded_terms_trips, 4);
    assert_eq!(stats.fanout_trips, 1);
    assert_eq!(stats.memory_headroom_trips, 1);
    assert_eq!(stats.trips_total, 9);
}

#[tokio::test]
async fn test_per_query_cooperative_guardrails_and_raii_zero_leak() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let engine = make_engine(&tmp, clock.clone(), |_| {});

    let mut docs = Vec::new();
    for i in 0..40 {
        let payload = format!("row-{i:03} {}", "x".repeat(256));
        docs.push(make_doc(
            &format!("r{i:03}"),
            &payload,
            Some(vec![(i as f32) * 0.01, 1.0, 0.25, 0.5]),
            &format!("grp_{}", i % 8),
            i as i64,
        ));
    }
    engine.upsert("ns_guard", docs).await.unwrap();
    engine.compact_full("ns_guard").await.unwrap();

    // 1. max_rows_to_read on scan & aggregate
    let scan_rows_err = engine
        .scan(
            "ns_guard",
            ScanRequest {
                limit: 40,
                guardrails: Some(QueryGuardrailsOverride {
                    max_rows_to_read: Some(10),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(scan_rows_err.code(), "KLM-3010");
    assert!(matches!(
        scan_rows_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_rows_to_read",
            ..
        }
    ));

    let agg_rows_err = engine
        .aggregate(
            "ns_guard",
            AggregateRequest {
                group_by: vec!["category".into()],
                metrics: vec![AggMetric::count(), AggMetric::sum("score")],
                guardrails: Some(QueryGuardrailsOverride {
                    max_rows_to_read: Some(12),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(agg_rows_err.code(), "KLM-3010");
    assert!(matches!(
        agg_rows_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_rows_to_read",
            ..
        }
    ));

    // 2. max_result_rows on scan & aggregate
    let scan_res_err = engine
        .scan(
            "ns_guard",
            ScanRequest {
                limit: 20,
                guardrails: Some(QueryGuardrailsOverride {
                    max_result_rows: Some(5),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(scan_res_err.code(), "KLM-3010");
    assert!(matches!(
        scan_res_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_result_rows",
            ..
        }
    ));

    let agg_res_err = engine
        .aggregate(
            "ns_guard",
            AggregateRequest {
                group_by: vec!["category".into()],
                metrics: vec![AggMetric::count()],
                guardrails: Some(QueryGuardrailsOverride {
                    max_result_rows: Some(3), // 8 distinct categories > 3
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(agg_res_err.code(), "KLM-3010");
    assert!(matches!(
        agg_res_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_result_rows",
            ..
        }
    ));

    // 3. max_memory_per_query mid-scan abort + RAII zero-leak check
    let mem_limits = QueryGuardrailsConfig {
        max_memory_per_query: 2048, // 2 KiB cap: 40 rows x ~350 B exceeds it mid-scan
        ..Default::default()
    };
    let tracker =
        QueryGuardrailTracker::new(mem_limits, Some(engine.circuit_breaker_registry().clone()));
    let ctx = ExecutionContext::builder(clock.clone())
        .guardrails(Some(tracker.clone()))
        .build();
    let mem_err = engine
        .scan_with_context(
            "ns_guard",
            ScanRequest {
                limit: 40,
                include_text: true,
                include_attributes: true,
                ..Default::default()
            },
            ctx,
        )
        .await
        .unwrap_err();
    assert_eq!(mem_err.code(), "KLM-3010");
    assert!(matches!(
        mem_err,
        KallimaError::CircuitBreakerTripped {
            breaker: "max_memory_per_query",
            ..
        }
    ));
    let usage = tracker.usage();
    assert_eq!(
        usage.memory_bytes, 0,
        "RAII QueryMemoryGuard must release all reserved query memory on abort (got {}B)",
        usage.memory_bytes
    );
    assert!(
        usage.peak_memory_bytes > 0 && usage.peak_memory_bytes <= 2048,
        "peak memory must be tracked accurately before abort (got {}B)",
        usage.peak_memory_bytes
    );

    // 4. max_bytes_to_read during cold object-storage fetch
    engine.unload_all_hot_namespaces();
    let cache_entries: Vec<_> = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    for entry in cache_entries {
        let p = entry.path();
        if p.is_dir() {
            let _ = std::fs::remove_dir_all(&p);
        } else {
            let _ = std::fs::remove_file(&p);
        }
    }
    let bytes_err = engine
        .scan(
            "ns_guard",
            ScanRequest {
                limit: 10,
                guardrails: Some(QueryGuardrailsOverride {
                    max_bytes_to_read: Some(64), // way smaller than manifest + segment footer
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(bytes_err.code(), "KLM-3010");
    assert!(
        matches!(
            bytes_err,
            KallimaError::CircuitBreakerTripped {
                breaker: "max_bytes_to_read",
                ..
            }
        ),
        "got: {bytes_err}"
    );

    // Re-running with generous max_bytes_to_read completes cleanly.
    let ok_scan = engine
        .scan(
            "ns_guard",
            ScanRequest {
                limit: 10,
                guardrails: Some(QueryGuardrailsOverride {
                    max_bytes_to_read: Some(16 * 1024 * 1024),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(ok_scan.documents.len(), 10);

    // 5. max_execution_ms deterministic deadline trip via ManualClock (zero thread::sleep!)
    let expired_ctx = ExecutionContext::builder(clock.clone())
        .deadline_ms(Some(clock.now_ms() - 1))
        .build();
    let timeout_err = engine
        .query_with_context(
            "ns_guard",
            QueryRequest {
                text: Some("row-001".into()),
                top_k: 5,
                ..Default::default()
            },
            expired_ctx,
        )
        .await
        .unwrap_err();
    assert_eq!(timeout_err.code(), "KLM-3004");

    let stats = engine.circuit_breaker_stats();
    assert_eq!(stats.rows_read_trips, 2);
    assert_eq!(stats.result_rows_trips, 2);
    assert_eq!(stats.query_memory_trips, 1);
    assert_eq!(stats.bytes_read_trips, 1);
    assert_eq!(stats.execution_timeout_trips, 1);
}

#[tokio::test]
async fn test_sys_virtual_tables_all_six_plan_aggregate_and_readonly_guards() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let engine = make_engine(&tmp, clock.clone(), |cfg| {
        cfg.observability.slow_query_threshold_ms = 0; // record every query into __sys_slow_queries
    });

    // Verify canonical registry list.
    assert_eq!(
        KallimaEngine::sys_table_names(),
        &[
            "__sys_namespaces",
            "__sys_segments",
            "__sys_memory_pools",
            "__sys_slow_queries",
            "__sys_usage",
            "__sys_heatmap",
        ]
    );

    // Populate ns_warm -> compact -> unload to warm.
    engine
        .upsert(
            "ns_warm",
            vec![
                make_doc(
                    "w1",
                    "warm segment alpha",
                    Some(vec![1.0, 0.0, 0.0, 0.0]),
                    "archive",
                    10,
                ),
                make_doc(
                    "w2",
                    "warm segment beta",
                    Some(vec![0.0, 1.0, 0.0, 0.0]),
                    "archive",
                    20,
                ),
            ],
        )
        .await
        .unwrap();
    engine.compact_full("ns_warm").await.unwrap();
    engine.unload_all_hot_namespaces();

    // Populate ns_hot (10 docs) -> compact_full -> delete 1 doc (10% < 25% tombstone threshold ->
    // emits deletion bitmap with tombstones = 1, del_gen >= 1!) -> set quota -> query!
    let mut hot_docs = vec![
        make_doc(
            "h1",
            "hot hybrid search rust",
            Some(vec![1.0, 0.0, 0.0, 0.0]),
            "core",
            100,
        ),
        make_doc(
            "h2",
            "hot hybrid search vector",
            Some(vec![0.8, 0.2, 0.0, 0.0]),
            "core",
            200,
        ),
        make_doc(
            "h3",
            "to be deleted tombstone",
            Some(vec![0.0, 0.0, 1.0, 0.0]),
            "tmp",
            5,
        ),
    ];
    for i in 4..=10 {
        hot_docs.push(make_doc(
            &format!("h{i}"),
            &format!("background memory record {i}"),
            Some(vec![0.0, 0.0, 0.0, 1.0]),
            "bg",
            i as i64,
        ));
    }
    engine.upsert("ns_hot", hot_docs).await.unwrap();
    engine.compact_full("ns_hot").await.unwrap();
    engine.delete("ns_hot", vec!["h3".into()]).await.unwrap();
    engine.compact("ns_hot").await.unwrap(); // creates deletion bitmap (tombstones = 1, del_gen >= 1)
    engine
        .set_namespace_quota(
            "ns_hot",
            Some(NamespaceQuota {
                max_docs: Some(1_000),
                max_storage_bytes: Some(10 * 1024 * 1024),
                max_wal_pending_bytes: None,
                max_qps: Some(500),
                max_egress_bytes_per_min: None,
            }),
        )
        .await
        .unwrap();

    let q_resp = engine
        .query(
            "ns_hot",
            QueryRequest {
                text: Some("hybrid search".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                top_k: 5,
                profile: true,
                consistency: ConsistencyLevel::Strong,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q_resp.results.len(), 5);

    // 1. __sys_namespaces: Hot + Warm states visible, filterable & sortable via LogicalPlan.
    let ns_plan = LogicalPlan::Sort {
        input: Box::new(LogicalPlan::Scan {
            table: TableId::from_namespace("__sys_namespaces"),
            snapshot: None,
            projection: Some(vec![
                "namespace".into(),
                "state".into(),
                "live_docs".into(),
                "segment_count".into(),
            ]),
            filter: None,
            limit: None,
        }),
        keys: vec![SortKey::asc("namespace")],
    };
    let ns_batch = engine.execute_plan(ns_plan).await.unwrap();
    let ns_rows = ns_batch.to_rows();
    assert_eq!(ns_rows.len(), 2);
    assert_eq!(ns_rows[0]["namespace"], ScalarValue::Utf8("ns_hot".into()));
    assert_eq!(ns_rows[0]["state"], ScalarValue::Utf8("hot".into()));
    assert_eq!(ns_rows[0]["live_docs"], ScalarValue::U64(9));
    assert_eq!(ns_rows[1]["namespace"], ScalarValue::Utf8("ns_warm".into()));
    assert_eq!(ns_rows[1]["state"], ScalarValue::Utf8("warm".into()));

    // 2. __sys_segments: engine IDs, kcol_edition == 1, del_gen >= 1, tombstones == 1.
    let seg_batch = engine
        .query_sys_table(
            "__sys_segments",
            Some(Expr::eq(
                Expr::col("namespace"),
                Expr::lit(ScalarValue::Utf8("ns_hot".into())),
            )),
            vec![SortKey::asc("seg_id")],
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(seg_batch.num_rows(), 1);
    let seg_row = &seg_batch.to_rows()[0];
    assert_eq!(
        seg_row["fulltext_engine"],
        ScalarValue::Utf8("tantivy-split-v1".into())
    );
    assert_eq!(
        seg_row["vector_engine"],
        ScalarValue::Utf8("flat-sq8-v1".into())
    );
    assert_eq!(seg_row["kcol_edition"], ScalarValue::U64(1));
    assert_eq!(seg_row["tombstones"], ScalarValue::U64(1));
    assert!(seg_row["del_gen"].as_i64().unwrap_or(0) >= 1);

    // 3. __sys_memory_pools + LogicalPlan::Aggregate (SUM / MAX / COUNT)
    let mem_agg_plan = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::Scan {
            table: TableId::from_namespace("__sys_memory_pools"),
            snapshot: None,
            projection: None,
            filter: None,
            limit: None,
        }),
        group_by: vec![],
        metrics: vec![
            AggMetric::count(),
            AggMetric::sum("current_bytes"),
            AggMetric::max("budget_bytes"),
        ],
        unwind_list: false,
    };
    let mem_agg = engine.execute_plan(mem_agg_plan).await.unwrap();
    assert_eq!(mem_agg.num_rows(), 1);
    let mem_row = &mem_agg.to_rows()[0];
    assert!(mem_row["count"].as_i64().unwrap() >= 4);
    assert!(mem_row["max_budget_bytes"].as_i64().unwrap() > 0);

    // 4. __sys_slow_queries via query_sys_table & engine.scan("__sys_slow_queries")
    let sq_batch = engine
        .query_sys_table(
            "__sys_slow_queries",
            Some(Expr::eq(
                Expr::col("namespace"),
                Expr::lit(ScalarValue::Utf8("ns_hot".into())),
            )),
            vec![SortKey::desc("total_us")],
            Some(vec![
                "trace_id".into(),
                "namespace".into(),
                "cache_status".into(),
                "result_count".into(),
                "total_us".into(),
                "prepare_phase_us".into(),
                "query_phase_us".into(),
                "fetch_phase_us".into(),
            ]),
            Some(10),
        )
        .await
        .unwrap();
    assert!(
        sq_batch.num_rows() >= 1,
        "expected slow query row with threshold_ms=0"
    );
    assert_eq!(sq_batch.to_rows()[0]["result_count"], ScalarValue::U64(5));

    let sq_scan = engine
        .scan(
            "__sys_slow_queries",
            ScanRequest {
                limit: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(!sq_scan.documents.is_empty());

    // 5. __sys_usage: quota caps & utilization populated
    let usage_batch = engine
        .query_sys_table(
            "__sys_usage",
            Some(Expr::eq(
                Expr::col("namespace"),
                Expr::lit(ScalarValue::Utf8("ns_hot".into())),
            )),
            Vec::new(),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(usage_batch.num_rows(), 1);
    let u_row = &usage_batch.to_rows()[0];
    assert!(u_row["read_queries"].as_i64().unwrap() >= 1);
    assert_eq!(u_row["quota_max_docs"], ScalarValue::U64(1_000));
    assert_eq!(u_row["quota_max_qps"], ScalarValue::U64(500));

    // Also test engine.aggregate("__sys_namespaces") grouped by state
    let ns_agg = engine
        .aggregate(
            "__sys_namespaces",
            AggregateRequest {
                group_by: vec!["state".into()],
                metrics: vec![AggMetric::count(), AggMetric::sum("live_docs")],
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(ns_agg.total_matched, 2);
    assert_eq!(ns_agg.groups.len(), 2);

    // 6. __sys_heatmap: GROUP BY metric with SUM(count)
    let hm_plan = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::Scan {
            table: TableId::from_namespace("__sys_heatmap"),
            snapshot: None,
            projection: None,
            filter: None,
            limit: None,
        }),
        group_by: vec!["metric".into()],
        metrics: vec![AggMetric::sum("count"), AggMetric::max("metric_p99_us")],
        unwind_list: false,
    };
    let hm_agg = engine.execute_plan(hm_plan).await.unwrap();
    assert!(
        hm_agg.num_rows() >= 1,
        "expected at least one recorded latency heatmap series"
    );

    // 7. Typo suggestion ("Did you mean '...'?")
    let typo_err = engine.read_sys_table("__sys_mem_pools").await.unwrap_err();
    assert_eq!(typo_err.code(), "KLM-1001");
    assert!(
        typo_err
            .to_string()
            .contains("Did you mean '__sys_memory_pools'"),
        "got: {typo_err}"
    );

    // 8. Exhaustive read-only guards on EVERY mutating API targeting __sys_*
    let err_upsert = engine
        .upsert("__sys_namespaces", vec![make_doc("x", "no", None, "c", 1)])
        .await
        .unwrap_err();
    assert_eq!(err_upsert.code(), "KLM-1001");
    assert!(err_upsert
        .to_string()
        .contains("read-only system virtual table"));

    let err_patch = engine
        .patch(
            "__sys_segments",
            vec![PatchDoc {
                id: "x".into(),
                ..Default::default()
            }],
        )
        .await
        .unwrap_err();
    assert_eq!(err_patch.code(), "KLM-1001");

    assert_eq!(
        engine
            .delete("__sys_usage", vec!["x".into()])
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .delete_namespace("__sys_heatmap")
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .branch_namespace("__sys_namespaces", "clone_ns")
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .branch_namespace("ns_hot", "__sys_namespaces")
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine.compact("__sys_segments").await.unwrap_err().code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .compact_full("__sys_segments")
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .set_namespace_quota("__sys_usage", None)
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .set_namespace_retention("__sys_usage", Some(60_000))
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .set_namespace_schema("__sys_usage", None)
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .pin_snapshot("__sys_usage", "v1", None)
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .unpin_snapshot("__sys_usage", "v1")
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
    assert_eq!(
        engine
            .restore_namespace("__sys_usage", SnapshotRef::Epoch(0))
            .await
            .unwrap_err()
            .code(),
        "KLM-1001"
    );
}
