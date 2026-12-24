use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::config::{CacheConfig, CompactionConfig, EngineConfig, StorageConfig};
use kallima_core::dtype::{DType, ScalarValue, TableId};
use kallima_core::index::default_registry;
use kallima_core::plan::{
    choose_vector_strategy, estimate_expr_selectivity, reorder_and_conjuncts, BinaryOp, Binder,
    CatalogContext, Expr, LogicalOptimizer, LogicalPlan, NoopStatsOracle, PhysicalPlanner,
    StringOpKind, VectorAccessStrategy,
};
use kallima_core::schema::{FieldSpec, FieldType, NamespaceSchema, SchemaMode};
use kallima_core::storage::kcol::{write_kcol, KcolReader};
use kallima_core::storage::layout::{
    ColumnStats, ColumnStatsBuilder, HyperLogLog10, KcolV2Column, KcolV2Reader, KcolV2WriteOptions,
    KcolV2Writer, TableStats,
};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, Document, Filter, KallimaEngine, QueryRequest, ScanRequest, UpsertDoc,
};

fn build_engine(
    root: &std::path::Path,
    cache_dir: &std::path::Path,
    clock: Arc<ManualClock>,
    vector_engine: &str,
) -> KallimaEngine {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: root.to_path_buf(),
        },
        cache: CacheConfig {
            dir: cache_dir.to_path_buf(),
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_vector_engine: vector_engine.to_string(),
        ..EngineConfig::default()
    };
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    KallimaEngine::open_with(cfg, default_registry(), clock, storage).unwrap()
}

#[test]
fn test_hll_ndv_merge_accuracy_50k_and_kcol_v2_v1_footer_stats() {
    // 1. Multi-segment 50k synthetic distribution: merge 5 separate segments via O(1024) HLL max!
    let segments = 5usize;
    let rows_per_seg = 10_000usize;
    let mut merged_uid: Option<ColumnStats> = None;
    let mut merged_bucket: Option<ColumnStats> = None;
    let mut merged_cat: Option<ColumnStats> = None;

    for s in 0..segments {
        let mut b_uid = ColumnStatsBuilder::new();
        let mut b_bucket = ColumnStatsBuilder::new();
        let mut b_cat = ColumnStatsBuilder::new().with_index_flags(true, false);

        for i in 0..rows_per_seg {
            let gid = s * rows_per_seg + i;
            b_uid.push_scalar(&ScalarValue::Utf8(format!("uid_{gid:06}")));
            b_bucket.push_scalar(&ScalarValue::I64((gid % 200) as i64));

            let mod1000 = gid % 1000;
            if mod1000 < 100 {
                b_cat.push_scalar(&ScalarValue::Null);
            } else if mod1000 < 700 {
                b_cat.push_scalar(&ScalarValue::Utf8("hot".into()));
            } else if mod1000 < 800 {
                b_cat.push_scalar(&ScalarValue::Utf8("warm".into()));
            } else if mod1000 < 802 {
                b_cat.push_scalar(&ScalarValue::Utf8("rare".into()));
            } else {
                b_cat.push_scalar(&ScalarValue::Utf8(format!("tail_{}", gid % 500)));
            }
        }

        let st_uid = b_uid.finish();
        let st_bucket = b_bucket.finish();
        let st_cat = b_cat.finish();

        // Compact footer JSON serialization check (< 2 KiB per column with 10-bit HLL).
        let uid_json = serde_json::to_vec(&st_uid).unwrap();
        assert!(
            uid_json.len() < 2048,
            "HLL column stats JSON must stay compact (< 2 KiB), got {} bytes",
            uid_json.len()
        );
        let rt_uid: ColumnStats = serde_json::from_slice(&uid_json).unwrap();
        assert!((rt_uid.ndv() - st_uid.ndv()).abs() < 1e-6);

        merged_uid = Some(match merged_uid {
            Some(prev) => prev.merge(&st_uid),
            None => st_uid,
        });
        merged_bucket = Some(match merged_bucket {
            Some(prev) => prev.merge(&st_bucket),
            None => st_bucket,
        });
        merged_cat = Some(match merged_cat {
            Some(prev) => prev.merge(&st_cat),
            None => st_cat,
        });
    }

    let uid = merged_uid.unwrap();
    let bucket = merged_bucket.unwrap();
    let cat = merged_cat.unwrap();

    // Verify <= 6% relative NDV error on 50k unique values & 200 buckets.
    let err_50k = (uid.ndv() - 50_000.0).abs() / 50_000.0;
    assert!(
        err_50k <= 0.06,
        "merged 50k HLL NDV={} exceeded 6% relative error ({:.2}%)",
        uid.ndv(),
        err_50k * 100.0
    );
    let err_200 = (bucket.ndv() - 200.0).abs() / 200.0;
    assert!(
        err_200 <= 0.06,
        "merged 200-bucket HLL NDV={} exceeded 6% relative error ({:.2}%)",
        bucket.ndv(),
        err_200 * 100.0
    );

    // Verify MCV skew accuracy and null_fraction on `category`.
    assert_eq!(cat.total_rows, 50_000);
    assert!((cat.null_fraction() - 0.10).abs() < 1e-6);
    assert_eq!(cat.mcv[0].value, ScalarValue::Utf8("hot".into()));
    let sel_hot = cat.estimate_eq(&ScalarValue::Utf8("hot".into()));
    let sel_warm = cat.estimate_eq(&ScalarValue::Utf8("warm".into()));
    let sel_rare = cat.estimate_eq(&ScalarValue::Utf8("rare".into()));
    assert!((sel_hot - 0.60).abs() < 0.02, "sel_hot={sel_hot}");
    assert!((sel_warm - 0.10).abs() < 0.02, "sel_warm={sel_warm}");
    assert!(sel_rare < 0.02, "sel_rare={sel_rare}");

    // Verify empty HLL merge identity.
    let empty_hll = HyperLogLog10::new();
    assert_eq!(empty_hll.estimate(), 0.0);

    // 2. KCOL v2 footer roundtrip embeds ColumnStats (zero extra RTT!).
    let tmp = tempfile::tempdir().unwrap();
    let v2_path = tmp.path().join("stats_test.kcol2");
    let n = 1000usize;
    let scores: Vec<ScalarValue> = (0..n)
        .map(|i| {
            if i % 10 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::I64(i as i64)
            }
        })
        .collect();
    let tiers: Vec<ScalarValue> = (0..n)
        .map(|i| {
            if i < 700 {
                ScalarValue::Utf8("gold".into())
            } else if i < 950 {
                ScalarValue::Utf8("silver".into())
            } else {
                ScalarValue::Utf8("bronze".into())
            }
        })
        .collect();
    let writer = KcolV2Writer::new(KcolV2WriteOptions {
        chunk_size: 128,
        bitmap_max_cardinality: 64,
    });
    let cols = vec![
        KcolV2Column::new("score", DType::I64, scores),
        KcolV2Column::new("tier", DType::Utf8, tiers),
    ];
    let _footer = writer.write_columns(&v2_path, &cols).unwrap();
    let reader = KcolV2Reader::open(&v2_path).unwrap();
    let v2_stats = reader.footer().column_stats();
    assert_eq!(v2_stats.len(), 2);
    let score_st = v2_stats.get("score").unwrap();
    assert_eq!(score_st.total_rows, 1000);
    assert!((score_st.null_fraction() - 0.10).abs() < 1e-6);
    assert!(score_st.has_zonemap);
    assert_eq!(score_st.min_value, Some(ScalarValue::I64(1)));
    assert_eq!(score_st.max_value, Some(ScalarValue::I64(999)));
    let lo_v = ScalarValue::I64(200);
    let hi_v = ScalarValue::I64(400);
    let range_sel = score_st.estimate_range(Some((&lo_v, true)), Some((&hi_v, true)));
    assert!((range_sel - 0.18).abs() < 0.04, "range_sel={range_sel}");

    let tier_st = v2_stats.get("tier").unwrap();
    assert!(tier_st.has_bitmap_index);
    assert!((tier_st.estimate_eq(&ScalarValue::Utf8("gold".into())) - 0.70).abs() < 0.02);

    // 3. KCOL v1 (`docs.kcol`) footer stats + exact Bitmap/ZoneMap oracle methods.
    let v1_path = tmp.path().join("docs.kcol");
    let docs: Vec<Document> = (0..400)
        .map(|i| {
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "env".into(),
                AttrValue::String(if i < 5 { "canary" } else { "prod" }.into()),
            );
            attrs.insert("latency".into(), AttrValue::I64(i as i64));
            attrs.insert(
                "tags".into(),
                AttrValue::StringList(if i < 12 {
                    vec!["vip".into(), "alert".into()]
                } else {
                    vec!["normal".into()]
                }),
            );
            Document {
                id: format!("d_{i:04}"),
                text: Some(format!("doc {i}")),
                vector: None,
                attributes: attrs,
                created_at_ms: 1_700_000_000_000 + i as i64 * 1000,
                updated_at_ms: 1_700_000_000_000 + i as i64 * 1000,
                expires_at_ms: None,
                ..Default::default()
            }
        })
        .collect();
    write_kcol(&docs, &v1_path).unwrap();
    let kcol = KcolReader::open(&v1_path).unwrap();
    let kcol_stats = kcol.column_stats();
    assert!(kcol_stats.contains_key("env"));
    assert!(kcol_stats.contains_key("latency"));
    assert!(kcol_stats.contains_key("created_at_ms"));
    assert_eq!(kcol.exact_bitmap_eq_count("env", "canary"), Some(5));
    assert_eq!(kcol.exact_bitmap_eq_count("env", "prod"), Some(395));
    assert_eq!(kcol.exact_bitmap_contains_count("tags", "vip"), Some(12));
    // Latency is sorted 0..400 in 256-row ZoneMap blocks -> block 0 ([0..255]) survives [0..50], block 1 ([256..399]) is pruned!
    assert_eq!(
        kcol.zonemap_surviving_rows("latency", Some((0.0, true)), Some((50.0, true))),
        Some(256)
    );
}

#[test]
fn test_three_stage_pipeline_binder_optimizer_and_cost_guided_planner() {
    // Stage 1: Binder strict schema validation + "Did you mean?" + widening cast + defaults.
    let mut fields = BTreeMap::new();
    fields.insert(
        "score".into(),
        FieldSpec {
            field_type: FieldType::I64,
            nullable: true,
            default_value: None,
        },
    );
    fields.insert(
        "status".into(),
        FieldSpec {
            field_type: FieldType::String,
            nullable: true,
            default_value: Some(AttrValue::String("active".into())),
        },
    );
    fields.insert(
        "category".into(),
        FieldSpec {
            field_type: FieldType::String,
            nullable: true,
            default_value: None,
        },
    );
    let schema = NamespaceSchema {
        mode: SchemaMode::Strict,
        fields,
    };
    let ctx = CatalogContext::from_namespace("orders", Some(schema), None);

    // Typo column -> KLM-1001 + "Did you mean 'score'?"
    let typo_plan = LogicalPlan::Scan {
        table: TableId::from_namespace("orders"),
        snapshot: None,
        projection: None,
        filter: Some(Expr::gt(Expr::col("scor"), Expr::lit(ScalarValue::I64(10)))),
        limit: Some(10),
    };
    let err = Binder::bind(typo_plan, &ctx).unwrap_err();
    assert_eq!(err.code(), "KLM-1001");
    assert!(
        err.to_string().contains("Did you mean 'score'?"),
        "expected Did you mean hint, got: {err}"
    );

    // Valid widening comparison (`score: I64 > 3.5: F64`) inserts explicit Cast & tracks default_projections.
    let cast_plan = LogicalPlan::Scan {
        table: TableId::from_namespace("orders"),
        snapshot: None,
        projection: None,
        filter: Some(Expr::gt(
            Expr::col("score"),
            Expr::lit(ScalarValue::F64(3.5)),
        )),
        limit: Some(10),
    };
    let bound = Binder::bind(cast_plan, &ctx).unwrap();
    assert!(bound.inserted_casts >= 1);
    assert_eq!(
        bound.default_projections.get("status"),
        Some(&ScalarValue::Utf8("active".into()))
    );

    // Stage 2: LogicalOptimizer rules (constant folding, Kleene NULL, IN-list dedup/collapse, pushdown, pruning, dead-branch).
    let dead_plan = LogicalPlan::Filter {
        input: Box::new(LogicalPlan::Scan {
            table: TableId::from_namespace("orders"),
            snapshot: None,
            projection: None,
            filter: None,
            limit: None,
        }),
        predicate: Expr::and(
            Expr::gt(
                Expr::Binary {
                    left: Box::new(Expr::lit(ScalarValue::I64(1))),
                    op: BinaryOp::Add,
                    right: Box::new(Expr::lit(ScalarValue::I64(2))),
                },
                Expr::lit(ScalarValue::I64(10)),
            ),
            Expr::eq(
                Expr::col("category"),
                Expr::lit(ScalarValue::Utf8("books".into())),
            ),
        ),
    };
    let opt_dead = LogicalOptimizer::optimize(dead_plan);
    assert!(matches!(opt_dead.plan, LogicalPlan::Empty { .. }));
    assert!(opt_dead
        .applied_rules
        .contains(&"constant_folding".to_string()));
    assert!(opt_dead
        .applied_rules
        .contains(&"dead_branch_elimination".to_string()));

    // Kleene 3-valued logic: `(NULL = NULL) OR (score > 5)` -> `NULL OR (score > 5)` (NOT dead, NOT true!).
    let kleene_plan = LogicalPlan::Project {
        input: Box::new(LogicalPlan::Project {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(LogicalPlan::Scan {
                    table: TableId::from_namespace("orders"),
                    snapshot: None,
                    projection: None,
                    filter: None,
                    limit: None,
                }),
                predicate: Expr::and(
                    Expr::or(
                        Expr::eq(Expr::lit(ScalarValue::Null), Expr::lit(ScalarValue::Null)),
                        Expr::gt(Expr::col("score"), Expr::lit(ScalarValue::I64(5))),
                    ),
                    Expr::InList {
                        expr: Box::new(Expr::col("category")),
                        list: vec![ScalarValue::Utf8("z".into()), ScalarValue::Utf8("z".into())],
                        negated: false,
                    },
                ),
            }),
            columns: vec!["id".into(), "score".into(), "category".into()],
        }),
        columns: vec!["id".into(), "score".into()],
    };
    let opt_k = LogicalOptimizer::optimize(kleene_plan);
    assert!(opt_k
        .applied_rules
        .contains(&"in_list_normalization".to_string()));
    assert!(opt_k
        .applied_rules
        .contains(&"predicate_pushdown".to_string()));
    assert!(opt_k
        .applied_rules
        .contains(&"projection_pruning".to_string()));
    assert!(!matches!(opt_k.plan, LogicalPlan::Empty { .. }));

    // Stage 3: Cost-Guided PhysicalPlanner across 0.1% / 5% / 80% selectivities + AND reordering.
    let mut b_cat = ColumnStatsBuilder::new().with_index_flags(true, false);
    let mut b_note = ColumnStatsBuilder::new();
    for i in 0..50_000usize {
        let c = if i < 50 {
            "sel_0p1" // 0.1% -> 50 rows
        } else if i < 2_550 {
            "sel_5p" // 5.0% -> 2,500 rows
        } else if i < 42_550 {
            "sel_80p" // 80.0% -> 40,000 rows
        } else {
            "other"
        };
        b_cat.push_scalar(&ScalarValue::Utf8(c.into()));
        b_note.push_scalar(&ScalarValue::Utf8(format!("note_{i}")));
    }
    let mut stats = TableStats {
        namespace: "mem_50k".into(),
        total_rows: 50_000,
        segment_count: 1,
        vector_dim: 384,
        vector_engine: "ivf-rabitq-v1".into(),
        fulltext_engine: "tantivy-split-v1".into(),
        vector_nlist: 128,
        vector_nlist_known: true,
        has_lossless_vectors: true,
        is_cold: false,
        stats_source: "hot_kcol_footer".into(),
        columns: BTreeMap::new(),
    };
    stats.columns.insert("category".into(), b_cat.finish());
    stats.columns.insert("note".into(), b_note.finish());

    let sel_0p1 = estimate_expr_selectivity(
        &Expr::eq(
            Expr::col("category"),
            Expr::lit(ScalarValue::Utf8("sel_0p1".into())),
        ),
        &stats,
        &NoopStatsOracle,
    );
    let sel_5p = estimate_expr_selectivity(
        &Expr::eq(
            Expr::col("category"),
            Expr::lit(ScalarValue::Utf8("sel_5p".into())),
        ),
        &stats,
        &NoopStatsOracle,
    );
    let sel_80p = estimate_expr_selectivity(
        &Expr::eq(
            Expr::col("category"),
            Expr::lit(ScalarValue::Utf8("sel_80p".into())),
        ),
        &stats,
        &NoopStatsOracle,
    );

    assert!((sel_0p1 - 0.001).abs() < 0.002, "sel_0p1={sel_0p1}");
    assert!((sel_5p - 0.05).abs() < 0.005, "sel_5p={sel_5p}");
    assert!((sel_80p - 0.80).abs() < 0.005, "sel_80p={sel_80p}");

    assert_eq!(
        choose_vector_strategy(&stats, true, sel_0p1, 10).strategy,
        VectorAccessStrategy::ScalarIndexDirectRowRange
    );
    assert_eq!(
        choose_vector_strategy(&stats, true, sel_5p, 10).strategy,
        VectorAccessStrategy::PartitionBloomPrunedVectorScan
    );
    assert_eq!(
        choose_vector_strategy(&stats, true, sel_80p, 10).strategy,
        VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter
    );

    // Multi-predicate AND reordering places cheap selective Bitmap equality before Regex.
    let bad_and = Expr::and(
        Expr::StringOp {
            expr: Box::new(Expr::col("note")),
            op: StringOpKind::Regex,
            pattern: "^note_4.*$".into(),
        },
        Expr::eq(
            Expr::col("category"),
            Expr::lit(ScalarValue::Utf8("sel_0p1".into())),
        ),
    );
    let (reordered, changed) = reorder_and_conjuncts(&bad_and, &stats, &NoopStatsOracle);
    assert!(changed);
    let s = reordered.format_compact();
    assert!(
        s.find("category =").unwrap() < s.find("Regex(").unwrap(),
        "expected cheap selective category eq before Regex, got: {s}"
    );

    // PhysicalPlanner::plan emits chosen strategy & cost_based_predicate_reorder rule.
    let vec_plan = LogicalPlan::VectorSearch {
        table: TableId::from_namespace("mem_50k"),
        query_vector: vec![0.1; 384],
        top_k: 10,
        metric: kallima_core::DistanceMetric::Cosine,
        filter: Some(bad_and),
        rerank_exact: true,
    };
    let (phys, strat, extra_rules) = PhysicalPlanner::plan(&vec_plan, &stats, &NoopStatsOracle);
    assert_eq!(strat, Some(VectorAccessStrategy::ScalarIndexDirectRowRange));
    assert!(extra_rules.contains(&"cost_based_predicate_reorder".to_string()));
    let tree = phys.render_tree(false);
    assert!(tree.contains("ScalarIndexDirectRowRange"));
}

#[tokio::test]
async fn test_engine_table_stats_explain_zero_io_and_explain_analyze() {
    let tmp = tempfile::tempdir().unwrap();
    let storage_root = tmp.path().join("objects");
    let cache_hot = tmp.path().join("cache_hot");
    let cache_cold = tmp.path().join("cache_cold");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let engine = build_engine(&storage_root, &cache_hot, clock.clone(), "ivf-rabitq-v1");
    let ns = "planner_e2e";
    let dim = 32usize;

    // 1. Ingest 2,000 docs across 2 LSM segments.
    let make_vec = |i: usize| -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        v[(i * 7 + 3) % dim] += 0.5;
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect()
    };

    let seg1_docs: Vec<UpsertDoc> = (0..1_800)
        .map(|i| {
            let tier = if i < 6 {
                "ultra_rare"
            } else if i < 156 {
                "mid_tier"
            } else {
                "common_tier"
            };
            let mut attrs = BTreeMap::new();
            attrs.insert("tier".into(), AttrValue::String(tier.into()));
            attrs.insert("score".into(), AttrValue::I64((i % 500) as i64));
            attrs.insert("user_key".into(), AttrValue::String(format!("u_{i:05}")));
            UpsertDoc {
                id: format!("d_{i:05}"),
                text: Some(format!("memory document {i} in {tier} cluster")),
                vector: Some(make_vec(i)),
                attributes: attrs,
                ttl_secs: None,
                created_at_ms: Some(1_700_000_000_000 + i as i64 * 100),
                ..Default::default()
            }
        })
        .collect();
    engine.upsert(ns, seg1_docs).await.unwrap();
    engine.compact(ns).await.unwrap();

    let seg2_docs: Vec<UpsertDoc> = (1_800..2_000)
        .map(|i| {
            let tier = if i < 1_850 { "mid_tier" } else { "common_tier" };
            let mut attrs = BTreeMap::new();
            attrs.insert("tier".into(), AttrValue::String(tier.into()));
            attrs.insert("score".into(), AttrValue::I64((i % 500) as i64));
            attrs.insert("user_key".into(), AttrValue::String(format!("u_{i:05}")));
            UpsertDoc {
                id: format!("d_{i:05}"),
                text: Some(format!("second tier memory {i} in {tier}")),
                vector: Some(make_vec(i)),
                attributes: attrs,
                ttl_secs: None,
                created_at_ms: Some(1_700_000_000_000 + i as i64 * 100),
                ..Default::default()
            }
        })
        .collect();
    engine.upsert(ns, seg2_docs).await.unwrap();
    engine.compact(ns).await.unwrap();

    // Warm up the namespace in Hot RAM first so Hot explain has 0 storage calls!
    let _ = engine
        .query(
            ns,
            QueryRequest {
                vector: Some(make_vec(0)),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();

    // 2. Hot `table_stats` & `explain(analyze=false)` perform 0 storage GETs / 0 Range GETs!
    let m_before_hot = engine.metrics();
    let stats = engine.table_stats(ns).await.unwrap();
    assert_eq!(stats.total_rows, 2_000);
    assert_eq!(stats.segment_count, 2);
    assert_eq!(stats.stats_source, "hot_kcol_footer");
    let uk_stats = stats.columns.get("user_key").unwrap();
    let uk_err = (uk_stats.ndv() - 2_000.0).abs() / 2_000.0;
    assert!(
        uk_err <= 0.08,
        "merged user_key NDV={} err={uk_err}",
        uk_stats.ndv()
    );

    // Ultra-selective filter (6 / 2000 = 0.3%) -> ScalarIndexDirectRowRange!
    let exp_rare = engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(1)),
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("ultra_rare".into()),
                }),
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .unwrap();
    assert!(!exp_rare.analyze);
    assert_eq!(
        exp_rare.chosen_vector_strategy,
        Some(VectorAccessStrategy::ScalarIndexDirectRowRange)
    );
    assert!(exp_rare.actual_rows.is_none());
    assert!(exp_rare.profile.is_none());
    assert!(exp_rare
        .physical_plan_text
        .contains("ScalarIndexDirectRowRange"));
    assert!(exp_rare.estimated_selectivity < 0.01);

    // High-selectivity filter (~90% common_tier) -> VectorFastScanLateMaterializedPostFilter!
    let exp_common = engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(200)),
                top_k: 10,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("common_tier".into()),
                }),
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .unwrap();
    assert_eq!(
        exp_common.chosen_vector_strategy,
        Some(VectorAccessStrategy::VectorFastScanLateMaterializedPostFilter)
    );
    assert!(exp_common.estimated_selectivity > 0.80);

    // Deterministic output check: running explain twice yields byte-identical plan trees.
    let exp_rare_again = engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(1)),
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("ultra_rare".into()),
                }),
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .unwrap();
    assert_eq!(exp_rare.logical_plan, exp_rare_again.logical_plan);
    assert_eq!(
        exp_rare.physical_plan_text,
        exp_rare_again.physical_plan_text
    );

    let m_after_hot = engine.metrics();
    assert_eq!(
        m_after_hot.storage.gets, m_before_hot.storage.gets,
        "Hot table_stats + explain(analyze=false) must perform 0 storage GETs"
    );
    assert_eq!(
        m_after_hot.storage.range_gets, m_before_hot.storage.range_gets,
        "Hot explain(analyze=false) must perform 0 Range GETs"
    );
    assert_eq!(
        m_after_hot.storage.bytes_downloaded, m_before_hot.storage.bytes_downloaded,
        "Hot explain(analyze=false) must download 0 bytes"
    );

    // 3. EXPLAIN ANALYZE executes query with QueryProfile & renders Est vs Act + Execution Summary.
    let exp_analyze = engine
        .explain(
            ns,
            QueryRequest {
                text: Some("ultra_rare".into()),
                vector: Some(make_vec(1)),
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("ultra_rare".into()),
                }),
                ..QueryRequest::default()
            },
            true,
        )
        .await
        .unwrap();
    assert!(exp_analyze.analyze);
    assert_eq!(exp_analyze.actual_rows, Some(5));
    assert!(exp_analyze.profile.is_some());
    assert!(
        exp_analyze.physical_plan_text.contains("act_rows="),
        "expected act_rows in EXPLAIN ANALYZE tree:\n{}",
        exp_analyze.physical_plan_text
    );
    assert!(
        exp_analyze
            .physical_plan_text
            .contains("Execution Summary:"),
        "expected Execution Summary footer:\n{}",
        exp_analyze.physical_plan_text
    );

    // 4. Dead-branch `IN []` short-circuits under EXPLAIN ANALYZE with 0 rows and 0 query execution!
    let exp_dead = engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(1)),
                top_k: 5,
                filter: Some(Filter::In {
                    field: "tier".into(),
                    values: Vec::new(),
                }),
                ..QueryRequest::default()
            },
            true,
        )
        .await
        .unwrap();
    assert_eq!(exp_dead.actual_rows, Some(0));
    assert!(exp_dead.profile.is_none());
    assert!(exp_dead.physical_plan_text.contains("EmptyResult"));

    // 5. Warm EXPLAIN (evicted from RAM, local disk `docs.kcol` present) -> 0 `.kseg` downloads!
    let _ = engine.unload_all_hot_namespaces();
    let m_before_warm = engine.metrics();
    let exp_warm = engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(1)),
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: AttrValue::String("ultra_rare".into()),
                }),
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .unwrap();
    let m_after_warm = engine.metrics();
    assert_eq!(exp_warm.stats_source, "warm_disk_kcol_footer");
    assert_eq!(
        exp_warm.chosen_vector_strategy,
        Some(VectorAccessStrategy::ScalarIndexDirectRowRange)
    );
    assert_eq!(
        m_after_warm.storage.range_gets, m_before_warm.storage.range_gets,
        "Warm explain(analyze=false) must issue 0 Range GETs"
    );

    // 6. Pure Cold EXPLAIN (fresh engine with empty local cache dir) -> 0 `.kseg` downloads (manifest JSON only)!
    let cold_engine = build_engine(&storage_root, &cache_cold, clock.clone(), "ivf-rabitq-v1");
    let m_before_cold = cold_engine.metrics();
    let exp_cold = cold_engine
        .explain(
            ns,
            QueryRequest {
                vector: Some(make_vec(1)),
                top_k: 5,
                ..QueryRequest::default()
            },
            false,
        )
        .await
        .unwrap();
    let m_after_cold = cold_engine.metrics();
    assert_eq!(exp_cold.stats_source, "cold_manifest_only");
    assert_eq!(exp_cold.table_rows, 2_000);
    assert_eq!(
        m_after_cold.storage.range_gets,
        m_before_cold.storage.range_gets
    );
    assert!(
        m_after_cold.storage.bytes_downloaded - m_before_cold.storage.bytes_downloaded < 8192,
        "Cold explain must only read tiny manifest JSON, downloaded {} bytes",
        m_after_cold.storage.bytes_downloaded - m_before_cold.storage.bytes_downloaded
    );

    // 7. `explain_scan` on `__sys_memory_pools`: validates fixed schema (typo -> Did you mean) and runs analyze=true!
    let bad_sys = engine
        .explain_scan(
            "__sys_memory_pools",
            ScanRequest {
                expr: Some(Expr::gt(
                    Expr::col("curent_bytes"),
                    Expr::lit(ScalarValue::U64(0)),
                )),
                ..ScanRequest::default()
            },
            false,
        )
        .await
        .unwrap_err();
    assert_eq!(bad_sys.code(), "KLM-1001");
    assert!(
        bad_sys
            .to_string()
            .contains("Did you mean 'current_bytes'?"),
        "got: {bad_sys}"
    );

    let ok_sys = engine
        .explain_scan(
            "__sys_memory_pools",
            ScanRequest {
                expr: Some(Expr::binary(
                    Expr::col("current_bytes"),
                    BinaryOp::Gte,
                    Expr::lit(ScalarValue::U64(0)),
                )),
                ..ScanRequest::default()
            },
            true,
        )
        .await
        .unwrap();
    assert!(ok_sys.analyze);
    assert!(ok_sys.actual_rows.unwrap_or(0) >= 4);
    assert!(ok_sys.physical_plan_text.contains("ColumnarScan"));
}
