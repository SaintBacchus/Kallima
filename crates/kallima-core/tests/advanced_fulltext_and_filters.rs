use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, Filter,
    FullTextOptions, KallimaEngine, KallimaError, QueryRequest, StorageConfig, TextMatchMode,
    UpsertDoc, TOKENIZER_BILINGUAL_BIGRAM, TOKENIZER_EN_STEM,
};

fn build_corpus() -> Vec<UpsertDoc> {
    let mk = |id: &str,
              text: Option<&str>,
              title: Option<&str>,
              category: Option<&str>,
              tags: Option<&[&str]>,
              code: Option<&str>| {
        let mut attributes = BTreeMap::new();
        if let Some(t) = title {
            attributes.insert("title".into(), AttrValue::String(t.into()));
        }
        if let Some(c) = category {
            attributes.insert("category".into(), AttrValue::String(c.into()));
        }
        if let Some(ts) = tags {
            attributes.insert(
                "tags".into(),
                AttrValue::StringList(ts.iter().map(|s| (*s).to_string()).collect()),
            );
        }
        if let Some(cd) = code {
            attributes.insert("code".into(), AttrValue::String(cd.into()));
        }
        UpsertDoc {
            id: id.into(),
            text: text.map(String::from),
            vector: Some(vec![0.5, 0.5, 0.5, 0.5]),
            attributes,
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        }
    };

    vec![
        mk(
            "d_exact_phrase",
            Some("Kallima is a serverless object storage engine built for agent memory."),
            Some("Serverless Architecture Overview"),
            Some("infra-storage"),
            Some(&["rust-core", "oss-native", "serverless"]),
            Some("ERR-4041"),
        ),
        mk(
            "d_slop_phrase",
            Some("Kallima builds an ultra fast object distributed storage engine on cloud."),
            Some("Cloud Deployment Notes"),
            Some("infra-cloud"),
            Some(&["cloud-ops", "distributed"]),
            Some("ERR-5032"),
        ),
        mk(
            "d_title_boost",
            Some("General background document about latency budgets and caching."),
            Some("Kallima Vector Engine Deep Dive"),
            Some("guide-perf"),
            Some(&["vector-search", "benchmark"]),
            Some("DOC-1001"),
        ),
        mk(
            "d_body_only",
            Some("Deep dive into the Kallima vector engine with multiple repeated vector engine terms."),
            Some("Weekly Status Update"),
            Some("notes-weekly"),
            Some(&["status"]),
            None, // intentionally missing `code` for Exists / IsNull tests
        ),
        mk(
            "d_zh_phrase",
            Some("枯叶蝶是面向智能体记忆的分布式存储引擎，原生支持对象存储冷热分离。"),
            Some("分布式存储引擎架构设计"),
            Some("zh-arch"),
            Some(&["中文检索", "分布式"]),
            Some("ZH-2026"),
        ),
        mk(
            "d_zh_reversed",
            Some("引擎设计中关于存储模块的独立评测报告，不涉及连续短语。"),
            Some("模块评测"),
            Some("zh-eval"),
            Some(&["评测报告"]),
            None,
        ),
        mk(
            "d_title_only_no_text",
            None,
            Some("Exclusive Title Match for Kallima"),
            Some("meta-only"),
            None,
            Some("META-99"),
        ),
    ]
}

async fn assert_fulltext_and_filter_matrix(engine: &KallimaEngine, ns: &str, stage: &str) {
    // 1. Exact Phrase (slop = 0) vs Sloppy Phrase (slop = 1)
    let exact_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("object storage".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Phrase { slop: 0 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let exact_ids: HashSet<&str> = exact_res.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        exact_ids,
        HashSet::from(["d_exact_phrase"]),
        "[{stage}] Phrase(slop=0) mismatch"
    );

    let slop_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("object storage".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Phrase { slop: 1 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let slop_ids: HashSet<&str> = slop_res.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        slop_ids,
        HashSet::from(["d_exact_phrase", "d_slop_phrase"]),
        "[{stage}] Phrase(slop=1) mismatch"
    );

    // Chinese Phrase(slop=0): matches "存储引擎" in `d_zh_phrase`, excludes reversed `d_zh_reversed`
    let zh_phrase = engine
        .query(
            ns,
            QueryRequest {
                text: Some("存储引擎".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Phrase { slop: 0 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let zh_phrase_ids: HashSet<&str> = zh_phrase.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        zh_phrase_ids,
        HashSet::from(["d_zh_phrase"]),
        "[{stage}] Chinese Phrase(slop=0) mismatch"
    );

    // 2. Prefix full-text mode ("serverl" -> "serverless")
    let prefix_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("serverl".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Prefix,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let prefix_ids: HashSet<&str> = prefix_res.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        prefix_ids,
        HashSet::from(["d_exact_phrase"]),
        "[{stage}] Prefix mode mismatch"
    );

    // 3. Fuzzy typo recovery ("kalima" -> "kallima" edit distance 1)
    let fuzzy_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("kalima".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Fuzzy { distance: 1 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let fuzzy_ids: HashSet<&str> = fuzzy_res.results.iter().map(|r| r.id.as_str()).collect();
    assert!(
        fuzzy_ids.contains("d_exact_phrase")
            && fuzzy_ids.contains("d_slop_phrase")
            && fuzzy_ids.contains("d_body_only"),
        "[{stage}] Fuzzy typo recovery missed expected docs: {fuzzy_ids:?}"
    );

    // 4. Multi-field boost (`title^5.0` overrides body-only doc, and finds text=None docs!)
    let mut boosts = BTreeMap::new();
    boosts.insert("title".into(), 5.0);
    let boost_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("vector engine".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Standard,
                    field_boosts: boosts.clone(),
                    include_snippets: true,
                    snippet_max_chars: 120,
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(
        boost_res.results.len() >= 2,
        "[{stage}] multi-field boost returned too few hits"
    );
    assert_eq!(
        boost_res.results[0].id, "d_title_boost",
        "[{stage}] title^5.0 boost must rank d_title_boost #1 over d_body_only"
    );
    let top_snip = boost_res.results[0]
        .snippet
        .as_deref()
        .expect("snippet expected when include_snippets=true");
    assert!(
        top_snip.contains("<em>Vector</em>") && top_snip.contains("<em>Engine</em>"),
        "[{stage}] boosted title snippet mismatch: {top_snip}"
    );

    // Document with `text: None` still found via boosted `title`!
    let title_only_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("exclusive".into()),
                top_k: 10,
                fulltext_options: FullTextOptions {
                    field_boosts: boosts,
                    include_snippets: true,
                    snippet_max_chars: 80,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(title_only_res.results.len(), 1, "[{stage}] title-only hit");
    assert_eq!(title_only_res.results[0].id, "d_title_only_no_text");
    assert!(
        title_only_res.results[0]
            .snippet
            .as_deref()
            .unwrap_or("")
            .contains("<em>Exclusive</em>"),
        "[{stage}] title-only snippet missing highlight"
    );

    // 5. Chinese snippet highlight with merged overlapping bigrams
    let zh_snip_res = engine
        .query(
            ns,
            QueryRequest {
                text: Some("分布式存储引擎".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    include_snippets: true,
                    snippet_max_chars: 80,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(zh_snip_res.results[0].id, "d_zh_phrase");
    let zh_snip = zh_snip_res.results[0]
        .snippet
        .as_deref()
        .expect("Chinese snippet expected");
    assert!(
        zh_snip.contains("<em>分布式存储引擎</em>"),
        "[{stage}] Chinese snippet did not merge bigrams cleanly: {zh_snip}"
    );

    // 6. Extended Filter DSL: Exists, IsNull, Prefix, Regex (pure filter + count parity)
    let cnt_exists = engine
        .count(
            ns,
            Some(Filter::Exists {
                field: "code".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cnt_exists, 5, "[{stage}] Exists(code) count");

    let cnt_null = engine
        .count(
            ns,
            Some(Filter::IsNull {
                field: "code".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cnt_null, 2, "[{stage}] IsNull(code) count");

    let cnt_prefix_scalar = engine
        .count(
            ns,
            Some(Filter::Prefix {
                field: "category".into(),
                prefix: "infra-".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cnt_prefix_scalar, 2, "[{stage}] Prefix(category, infra-)");

    let cnt_prefix_list = engine
        .count(
            ns,
            Some(Filter::Prefix {
                field: "tags".into(),
                prefix: "rust-".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cnt_prefix_list, 1, "[{stage}] Prefix(tags, rust-)");

    let cnt_regex_scalar = engine
        .count(
            ns,
            Some(Filter::Regex {
                field: "code".into(),
                pattern: r"^ERR-[45]\d{3}$".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(
        cnt_regex_scalar, 2,
        "[{stage}] Regex(code, ^ERR-[45]\\d{{3}}$)"
    );

    let cnt_regex_list = engine
        .count(
            ns,
            Some(Filter::Regex {
                field: "tags".into(),
                pattern: r"^中文".into(),
            }),
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(cnt_regex_list, 1, "[{stage}] Regex(tags, ^中文)");

    // Combined Regex filter + Phrase full-text query
    let combined = engine
        .query(
            ns,
            QueryRequest {
                text: Some("object storage".into()),
                top_k: 10,
                filter: Some(Filter::Regex {
                    field: "code".into(),
                    pattern: r"^ERR-4".into(),
                }),
                fulltext_options: FullTextOptions {
                    mode: TextMatchMode::Phrase { slop: 1 },
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(combined.results.len(), 1, "[{stage}] Regex + Phrase");
    assert_eq!(combined.results[0].id, "d_exact_phrase");

    // 7. Invalid regex MUST return KallimaError::InvalidArgument
    let bad_re = engine
        .query(
            ns,
            QueryRequest {
                filter: Some(Filter::Regex {
                    field: "code".into(),
                    pattern: "[unclosed".into(),
                }),
                top_k: 5,
                ..Default::default()
            },
        )
        .await;
    assert!(
        matches!(bad_re, Err(KallimaError::InvalidArgument(_))),
        "[{stage}] invalid regex must fail with InvalidArgument, got {bad_re:?}"
    );
}

#[tokio::test]
async fn test_slice7_parity_delta_vs_tantivy_vs_sqlite_and_kcol() {
    for ft_engine in ["tantivy-split-v1", "sqlite-fts5-v1"] {
        let tmp = tempfile::tempdir().unwrap();
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: tmp.path().join("objects"),
            },
            cache: CacheConfig {
                dir: tmp.path().join("cache"),
                ..Default::default()
            },
            compaction: CompactionConfig {
                wal_count_threshold: 1000,
                ..Default::default()
            },
            default_fulltext_engine: ft_engine.to_string(),
            default_tokenizer: TOKENIZER_BILINGUAL_BIGRAM.to_string(),
            ..Default::default()
        };
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        let engine = KallimaEngine::open_with(
            cfg.clone(),
            default_registry(),
            clock.clone(),
            storage.clone(),
        )
        .unwrap();

        engine.upsert("s7_ns", build_corpus()).await.unwrap();

        // Stage A: Pure uncompacted DeltaOverlay
        assert_fulltext_and_filter_matrix(&engine, "s7_ns", &format!("{ft_engine}/delta")).await;

        // Stage B: Compacted segment (`ft.idx` + `docs.kcol`)
        let rep = engine.compact_full("s7_ns").await.unwrap();
        assert!(rep.performed);
        assert_fulltext_and_filter_matrix(&engine, "s7_ns", &format!("{ft_engine}/compacted"))
            .await;

        // Stage C: Cold restart with fresh cache dir (verifies self-describing artifact persistence)
        let mut cfg_cold = cfg.clone();
        cfg_cold.cache.dir = tmp.path().join("cache_cold");
        let engine_cold =
            KallimaEngine::open_with(cfg_cold, default_registry(), clock, storage).unwrap();
        assert_fulltext_and_filter_matrix(&engine_cold, "s7_ns", &format!("{ft_engine}/cold"))
            .await;
    }
}

#[tokio::test]
async fn test_slice7_en_stem_and_zero_downtime_tokenizer_migration() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());

    // 1. Build segment with default `bilingual-bigram-v1`
    let cfg_v1 = EngineConfig {
        storage: storage_cfg.clone(),
        cache: CacheConfig {
            dir: tmp.path().join("cache_v1"),
            ..Default::default()
        },
        default_tokenizer: TOKENIZER_BILINGUAL_BIGRAM.to_string(),
        ..Default::default()
    };
    let eng_v1 =
        KallimaEngine::open_with(cfg_v1, default_registry(), clock.clone(), storage.clone())
            .unwrap();
    eng_v1
        .upsert(
            "tok_ns",
            vec![UpsertDoc {
                id: "stem_doc".into(),
                text: Some("Serverless engines running distributed indexing jobs".into()),
                vector: None,
                attributes: BTreeMap::new(),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    eng_v1.compact_full("tok_ns").await.unwrap();

    // Without stemming, querying "indexed" does NOT match "indexing"
    let miss = eng_v1
        .query(
            "tok_ns",
            QueryRequest {
                text: Some("indexed".into()),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(miss.results.is_empty());

    // 2. Reopen with `en-stem-v1` and trigger zero-downtime compaction migration!
    let cfg_v2 = EngineConfig {
        storage: storage_cfg,
        cache: CacheConfig {
            dir: tmp.path().join("cache_v2"),
            ..Default::default()
        },
        default_tokenizer: TOKENIZER_EN_STEM.to_string(),
        ..Default::default()
    };
    let eng_v2 = KallimaEngine::open_with(cfg_v2, default_registry(), clock, storage).unwrap();

    // Old segment still opens cleanly BEFORE compaction using its recorded tokenizer
    let pre = eng_v2
        .query(
            "tok_ns",
            QueryRequest {
                text: Some("indexing".into()),
                top_k: 5,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(pre.results.len(), 1);

    // Compaction detects `seg_ref.tokenizer_id != default_tokenizer` and rebuilds automatically!
    let mig = eng_v2.compact("tok_ns").await.unwrap();
    assert!(
        mig.performed,
        "Compaction must automatically rebuild segments when tokenizer_id changes"
    );

    // After migration, "indexed" / "run" / "engine" all match via `en-stem-v1`!
    let hit = eng_v2
        .query(
            "tok_ns",
            QueryRequest {
                text: Some("indexed".into()),
                top_k: 5,
                fulltext_options: FullTextOptions {
                    include_snippets: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(hit.results.len(), 1);
    assert_eq!(hit.results[0].id, "stem_doc");
    assert!(hit.results[0]
        .snippet
        .as_deref()
        .unwrap_or("")
        .contains("<em>indexing</em>"));
}

#[cfg(feature = "tokenizer-jieba")]
#[tokio::test]
async fn test_slice7_jieba_chinese_word_segmentation() {
    use kallima_core::TOKENIZER_JIEBA;

    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: tmp.path().join("objects"),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            ..Default::default()
        },
        default_tokenizer: TOKENIZER_JIEBA.to_string(),
        ..Default::default()
    };
    let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock, storage).unwrap();

    engine
        .upsert(
            "jieba_ns",
            vec![
                UpsertDoc {
                    id: "real_hit".into(),
                    text: Some("我们正在北京清华大学研究分布式数据库与向量检索".into()),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                },
                UpsertDoc {
                    id: "cross_boundary_noise".into(),
                    // Contains characters "清" + "华" only across unrelated words ("高清" + "华为")
                    text: Some("高清华为显示器促销活动".into()),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                },
            ],
        )
        .await
        .unwrap();

    // Verify in Delta AND after Compaction that Jieba avoids false cross-word bigram collision!
    for stage in ["delta", "compacted"] {
        if stage == "compacted" {
            engine.compact_full("jieba_ns").await.unwrap();
        }
        let res = engine
            .query(
                "jieba_ns",
                QueryRequest {
                    text: Some("清华大学".into()),
                    top_k: 5,
                    fulltext_options: FullTextOptions {
                        include_snippets: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            res.results.len(),
            1,
            "[{stage}] Jieba should only match real_hit"
        );
        assert_eq!(res.results[0].id, "real_hit");
        assert!(res.results[0]
            .snippet
            .as_deref()
            .unwrap_or("")
            .contains("<em>清华大学</em>"));
    }
}
