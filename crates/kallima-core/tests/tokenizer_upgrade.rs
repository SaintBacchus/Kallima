//! Token streams are versioned artifacts, even when the process default changes.
use kallima_core::types::{tokenize_with, validate_tokenizer_id};
use kallima_core::{
    TOKENIZER_BILINGUAL_BIGRAM as V1, TOKENIZER_BILINGUAL_BIGRAM_V2 as V2,
    TOKENIZER_EN_STEM_V2 as STEM,
};

#[test]
fn names_phrases_and_negation_are_versioned() {
    assert_eq!(tokenize_with(V1, "中国"), ["国"]);
    assert_eq!(tokenize_with(V1, "中国人民"), ["国人", "人民"]);
    assert_eq!(tokenize_with(V1, "not active"), ["active"]);
    assert_eq!(tokenize_with(V2, "中国 上海"), ["中国", "上海"]);
    assert_eq!(
        tokenize_with(V2, "中国人民，不可能"),
        ["中国", "国人", "人民", "不可", "可能"]
    );
    assert_eq!(tokenize_with(V2, "猫A_2上海"), ["猫", "a_2", "上海"]);
    assert_eq!(tokenize_with(V2, "NOT active"), ["not", "active"]);
    assert_eq!(
        tokenize_with(STEM, "no not never activating activation"),
        ["no", "not", "never", "activ", "activ"]
    );
    assert_eq!(tokenize_with(STEM, "上海ABC_1"), ["上海", "abc_1"]);
    assert!(validate_tokenizer_id("bilingual-bigram-v99").is_err());
    assert_eq!(
        validate_tokenizer_id("jieba-v1").is_ok(),
        cfg!(feature = "tokenizer-jieba")
    );
}

#[cfg(any(feature = "ft-tantivy", feature = "ft-sqlite"))]
#[tokio::test]
async fn old_segment_new_delta_migration_and_pinned_view() -> kallima_core::Result<()> {
    use kallima_core::storage::{
        manifest::{create_initial_manifest, load_latest_manifest, Manifest},
        StorageClient,
    };
    use kallima_core::{
        CacheConfig, EngineConfig, FullTextOptions, KallimaEngine, QueryRequest, SnapshotRef,
        StorageConfig, TextMatchMode, UpsertDoc,
    };
    let query = |text: &str| QueryRequest {
        text: Some(text.into()),
        fulltext_options: FullTextOptions {
            mode: TextMatchMode::Phrase { slop: 0 },
            include_snippets: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let row = |id: &str, text: &str| UpsertDoc {
        id: id.into(),
        text: Some(text.into()),
        ..Default::default()
    };
    for backend in kallima_core::index::default_registry().fulltext_ids() {
        let tmp = tempfile::tempdir()?;
        let storage = StorageConfig::Local {
            local_root: tmp.path().join("objects"),
        };
        let store = StorageClient::from_config(&storage)?;
        let open = |path: &str, tok: &str| {
            KallimaEngine::open(EngineConfig {
                storage: storage.clone(),
                cache: CacheConfig {
                    dir: tmp.path().join(path),
                    ..Default::default()
                },
                default_tokenizer: tok.into(),
                default_fulltext_engine: backend.to_string(),
                ..Default::default()
            })
        };
        let before = open("old", V1)?;
        before
            .upsert(
                "docs",
                vec![
                    row("old", "中国人民 上海市 not active indexing"),
                    row("yes", "active"),
                ],
            )
            .await?;
        before.compact_full("docs").await?;
        before.pin_snapshot("docs", "old", None).await?;
        before
            .upsert("first", vec![row("v1", "中国人民 not active")])
            .await?;
        before.compact_full("first").await?;
        before.shutdown().await;
        let db = open("new", STEM)?;
        assert!(db.query("docs", query("中国")).await?.results.is_empty());
        db.upsert("docs", vec![row("delta", "中国人民 not active")])
            .await?;
        let mixed = db.query("docs", query("中国")).await?;
        assert_eq!(mixed.results.len(), 1);
        assert_eq!(mixed.results[0].id, "delta");
        assert!(db.compact_full("docs").await?.performed);
        let head = load_latest_manifest(&store, "docs").await?.unwrap();
        assert!(head.segments.iter().all(|s| s.tokenizer_id == STEM));
        assert_eq!(db.query("docs", query("中国")).await?.results.len(), 2);
        assert_eq!(db.query("docs", query("上海")).await?.results.len(), 1);
        assert_eq!(
            db.query("docs", query("not active")).await?.results.len(),
            2
        );
        let mut old = query("中国");
        old.as_of = Some(SnapshotRef::Tag("old".into()));
        assert!(db.query("docs", old).await?.results.is_empty());
        db.shutdown().await;

        // A v1-configured process still scores and highlights with the segment's ID.
        let reopened = open("read", V1)?;
        let hits = reopened.query("docs", query("indexed")).await?.results;
        assert_eq!(hits.len(), 1);
        assert!(hits[0]
            .snippet
            .as_ref()
            .is_some_and(|s| s.contains("<em>indexing</em>")));
        // Import a real v1 segment beside a v2 segment. Only the v2 rows
        // can match 中国 until the v1 rows have been reindexed.
        let first = load_latest_manifest(&store, "first").await?.unwrap();
        let mut mixed = Manifest::new_empty("mixed", 0);
        for (origin, segment) in [("first", &first.segments[0]), ("docs", &head.segments[0])] {
            let raw = store
                .get_bytes(&store.segment_key(origin, &segment.seg_id))
                .await?
                .unwrap();
            store
                .put_create(&store.segment_key("mixed", &segment.seg_id), raw)
                .await?;
            mixed.segments.push(segment.clone());
        }
        create_initial_manifest(&store, "mixed", &mixed).await?;
        let migration = open("mixed", STEM)?;
        assert_eq!(
            migration.query("mixed", query("中国")).await?.results.len(),
            2
        );
        assert_eq!(
            migration.query("mixed", query("人民")).await?.results.len(),
            3
        );
        migration.compact_full("mixed").await?;
        assert_eq!(
            migration.query("mixed", query("中国")).await?.results.len(),
            3
        );
        let mut legacy = Manifest::new_empty("legacy", 0);
        legacy.active_segment = Some(head.segments[0].clone());
        create_initial_manifest(&store, "legacy", &legacy).await?;
        for (name, epoch) in [("docs", head.epoch), ("legacy", 0)] {
            let raw = store
                .get_bytes(&store.manifest_epoch_key(name, epoch))
                .await?
                .unwrap();
            let obj: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            assert_eq!(
                obj["required_features"],
                serde_json::json!(["tokenizer_v2"])
            );
        }
    }
    Ok(())
}
