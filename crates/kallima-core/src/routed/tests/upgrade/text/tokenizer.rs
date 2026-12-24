//! The tokenizer of a sealed corpus survives index rebuilds and WAL edits.
use super::*;
use crate::types::{
    TOKENIZER_BILINGUAL_BIGRAM, TOKENIZER_BILINGUAL_BIGRAM_V2, TOKENIZER_EN_STEM_V2,
};

const BODY: &str = "中国人民 not activation";
const NOW: i64 = 1_300;

async fn source(objects: &Arc<InMemory>, tokenizer: &str) -> TestResult {
    let temp = tempfile::tempdir()?;
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: temp.path().join("split"),
            ..Default::default()
        },
        default_fulltext_engine: "tantivy-split-v2".into(),
        default_tokenizer: tokenizer.into(),
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        Arc::new(ManualClock::new(1_000)),
        client(objects),
    )?;
    let rows = (0..40)
        .map(|n| row(&format!("r{n:02}"), BODY, true))
        .collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    engine
        .upsert(NS, vec![row("other", "上海市", false)])
        .await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn versions_bind_seal_lengths_pruning_impacts_and_incremental_scoring() -> TestResult {
    for tokenizer in [
        TOKENIZER_BILINGUAL_BIGRAM,
        TOKENIZER_BILINGUAL_BIGRAM_V2,
        TOKENIZER_EN_STEM_V2,
    ] {
        let objects = Arc::new(InMemory::new());
        Box::pin(source(&objects, tokenizer)).await?;
        Upgrade::begin(client(&objects), NS, ISOLATED)
            .await?
            .seal()
            .await?;
        let sealed = Upgrade::resume(client(&objects), NS, ISOLATED)
            .await?
            .finish()
            .await?;
        assert_eq!(sealed.body_tokenizer(), tokenizer);
        let writer = RoutedWriter::open(client(&objects), NS).await?;
        let log = writer.root_log();
        let lengths = writer.prepare_text_lengths().await?;
        let v2 = tokenizer != TOKENIZER_BILINGUAL_BIGRAM;
        let mut frame: serde_json::Value = serde_json::from_slice(&lengths.bytes())?;
        let required = frame["required_features"]
            .as_array_mut()
            .ok_or("features")?;
        assert_eq!(required.iter().any(|v| v == "routed_tokenizer_v2"), v2);
        if v2 {
            required.retain(|v| v != "routed_tokenizer_v2");
            assert!(matches!(
                log.recover(serde_json::to_vec(&frame)?.into()).await,
                Err(KallimaError::UnsupportedManifest(_))
            ));
        } else {
            assert!(!frame.to_string().contains("tokenizer_v2"));
        }
        let old = log.commit(&lengths).await?;
        assert!(!old.has_text_pruning());
        let prior = writer.lazy_snapshot(NOW, Current).await?;
        let prior_oracle = writer.snapshot(NOW, Current).await?;
        let indexed = log.commit(&writer.prepare_text_index().await?).await?;
        assert!(indexed.has_text_pruning() && indexed.has_text_impacts());
        let oracle = writer.snapshot(NOW, Current).await?;
        let view = LazySnapshot::open(client(&objects), NS, NOW, Current).await?;
        for (word, present) in [
            ("中国", v2),
            ("not", v2),
            ("activate", tokenizer == TOKENIZER_EN_STEM_V2),
            ("人民", true),
        ] {
            let hits = compare(&view, &oracle, query(word)).await?;
            assert_eq!(
                hits.posting_candidates,
                if present { 40 } else { 0 },
                "{tokenizer} {word}"
            );
        }
        let mut phrase = query("中国人民");
        phrase.options.mode = TextMatchMode::Phrase { slop: 0 };
        assert_eq!(
            compare(&view, &oracle, phrase).await?.posting_candidates,
            40
        );

        let change = Change {
            op: WalOp::Upsert {
                document: Document {
                    id: "delta".into(),
                    text: Some(BODY.into()),
                    ..Default::default()
                },
            },
            condition: WriteCondition::None,
        };
        writer.write(&[change], NOW).await?;
        let rebuilt = log.commit(&writer.prepare_primary_index().await?).await?;
        assert_eq!(rebuilt.body_tokenizer(), tokenizer);
        assert!(rebuilt.has_text_impacts());
        let next = writer.lazy_snapshot(NOW, Current).await?;
        let materialized = writer.snapshot(NOW, Current).await?;
        let hits = compare(&next, &materialized, query("中国")).await?;
        assert_eq!(hits.posting_candidates, if v2 { 41 } else { 0 });
        assert_eq!(hits.exact_rows, 1);
        // First use of the old lengths-only cut happens after rebuilding.
        let before = compare(&prior, &prior_oracle, query("中国")).await?;
        assert_eq!(before.posting_candidates, if v2 { 40 } else { 0 });
        assert_eq!(before.exact_rows, 0);
    }
    Ok(())
}

#[tokio::test]
async fn mixed_source_cannot_publish_or_query_a_single_global_text_index() -> TestResult {
    let objects = Arc::new(InMemory::new());
    Box::pin(source(&objects, TOKENIZER_BILINGUAL_BIGRAM)).await?;
    let store = client(&objects);
    let mut manifest = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing manifest")?;
    assert_eq!(manifest.segments.len(), 2);
    // Deliberately inconsistent metadata must be rejected before sampling
    // or relying on the source's actual postings.
    manifest.segments[1].tokenizer_id = TOKENIZER_BILINGUAL_BIGRAM_V2.into();
    let epoch = manifest.epoch;
    manifest.epoch += 1;
    crate::storage::manifest::commit_next_manifest(&store, NS, &manifest, epoch).await?;
    Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    assert!(matches!(
        writer.prepare_text_lengths().await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert!(matches!(
        writer.prepare_text_index().await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    writer
        .root_log()
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let view = writer.lazy_snapshot(NOW, Current).await?;
    let eager = writer.snapshot(NOW, Current).await?;
    assert_eq!(view.get("r00").await?.as_ref(), eager.get("r00"));
    assert!(eager.get("r00").is_some());
    let q = query("中国");
    assert!(matches!(
        view.search_text(&q).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert!(matches!(
        eager.search_plan(&[])?.search(&q),
        Err(KallimaError::UnsupportedManifest(_))
    ));
    Ok(())
}
