//! Compare exact global corpus statistics and final ordering with the
//! independently tokenized, fully materialized snapshot on the same cut.
use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::{AttrValue, Filter, TextMatchMode, ValidityScope::Current};

fn row(id: &str, body: &str, blue: bool) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some(body.into()),
        attributes: BTreeMap::from([("blue".into(), AttrValue::Bool(blue))]),
        ..Default::default()
    }
}

async fn fixture(
    objects: &Arc<InMemory>,
) -> std::result::Result<RoutedWriter, Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let clock = Arc::new(ManualClock::new(1_000));
    let store = client(objects);
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: temp.path().join("split"),
            ..Default::default()
        },
        default_fulltext_engine: "tantivy-split-v2".into(),
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store.clone())?;
    let mut rows = vec![
        row(LEFT, "common oldleft search engine", true),
        row(RIGHT, "common oldright 搜索 引擎", false),
        row("tie-b", "isolated pair", true),
        row("gone", "maskedtoken common", true),
        row("replaced", "maskedtoken common", false),
        row("phrase", "rust rust rust search engine", true),
        row("gap", "rust serverless rust search engine", false),
        row("zh", "搜索 世界 引擎", true),
        row("none", "!!!", false),
        row("ttl", "deadline common", true),
        row("valid", "window common", true),
    ];
    rows[9].ttl_secs = Some(1);
    rows[10].valid_until_ms = Some(1_800);
    // At 40 and 41 terms the native field-norm byte is identical. Exact
    // lengths must rank the shorter text first despite reverse ID order.
    for (id, n) in [("length-b", 39), ("length-a", 40)] {
        rows.push(row(id, &format!("longterm {}", "common ".repeat(n)), true));
    }
    for i in 0..16 {
        rows.push(row(
            &format!("background-{i:02}"),
            "common common common",
            i % 2 == 0,
        ));
    }
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    clock.set_ms(1_100);
    engine.delete(NS, vec!["gone".into()]).await?;
    engine
        .upsert(
            NS,
            vec![
                row("tie-a", "isolated pair", true),
                row("replaced", "freshterm common", true),
                row("rare", "uniqueterm 搜索 引擎", false),
                row("other", "common rare engine", false),
            ],
        )
        .await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    let manifest = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing segments")?;
    assert_eq!(manifest.segments.len(), 2);
    assert_eq!(manifest.segments[0].deleted_count, 2);
    assert!(manifest
        .segments
        .iter()
        .all(|s| s.fulltext_engine == "tantivy-split-v2"));
    Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    Ok(RoutedWriter::open(client(objects), NS).await?)
}

fn query(text: &str) -> RoutedQuery {
    RoutedQuery {
        text: Some(text.into()),
        top_k: 3,
        ..Default::default()
    }
}

async fn compare(
    view: &LazySnapshot,
    oracle: &RoutedSnapshot,
    mut q: RoutedQuery,
) -> Result<RoutedHits> {
    assert_eq!(view.root(), oracle.root());
    let expected = oracle.search_plan(&[])?;
    let reference = expected.search(&q)?;
    let hits = view.search_text(&q).await?;
    assert_eq!(hits.text, reference.text, "{:?}", q.text);
    assert_eq!(hits.fused, reference.fused);
    assert!(hits.vector.is_empty());
    if q.text.as_deref() == Some("") {
        assert_eq!((hits.segment_searches, hits.posting_candidates), (0, 0));
    } else {
        assert_eq!(hits.segment_searches, 2);
        let eligible = oracle
            .iter()
            .filter(|d| {
                q.filter
                    .as_ref()
                    .is_none_or(|f| f.matches_attrs(&d.attributes))
            })
            .count();
        assert_eq!(hits.indexed_rows + hits.exact_rows, eligible);
        q.top_k = oracle.count();
        q.branch_k = None;
        assert_eq!(hits.posting_candidates, expected.search(&q)?.text.len());
    }
    Ok(hits)
}

#[tokio::test]
async fn global_body_statistics_survive_masks_repartition_and_routed_replacements() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = Box::pin(fixture(&objects)).await?;
    let log = writer.root_log();
    let before = writer.lazy_snapshot(1_799, Current).await?;
    let proposal = writer.prepare_text_index().await?;
    log.commit(&proposal).await?;
    // The older root cannot borrow the new length index.
    assert!(matches!(
        before.search_text(&query("common")).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    log.switch(TopologyChange::Split {
        parent: 1,
        at: 1 << 63,
    })
    .await?;
    let snapshot = writer.snapshot(1_799, Current).await?;
    assert_eq!(snapshot.routes().count(), 2);
    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, 1_799, Current).await?;
    for skip in [0, 1] {
        store.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: 0,
                    bit_mask: 2,
                },
            )
            .with_key_contains("/points/")
            .with_skip_hits(skip),
        );
        assert!(matches!(
            view.search_text(&query("nohits")).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    for text in [
        "",
        "nohits",
        "uniqueterm",
        "common",
        "common common rare",
        "引擎 搜索",
        "deadline window",
        "freshterm",
    ] {
        let hits = compare(&view, &snapshot, query(text)).await?;
        assert_eq!(hits.exact_rows, 0);
    }
    assert!(compare(&view, &snapshot, query("maskedtoken"))
        .await?
        .text
        .is_empty());
    for (text, expected) in [
        ("isolated", ["tie-a", "tie-b"]),
        ("longterm", ["length-b", "length-a"]),
    ] {
        let hits = compare(&view, &snapshot, query(text)).await?;
        assert!(hits.text.iter().map(|h| h.doc_id.as_str()).eq(expected));
    }
    for text in ["rust rust", "搜索 引擎", "search engine"] {
        for slop in [0, 1] {
            let mut q = query(text);
            q.options.mode = TextMatchMode::Phrase { slop };
            compare(&view, &snapshot, q).await?;
        }
    }
    let filtered = || {
        let mut q = query("common rare");
        q.filter = Some(Filter::Eq {
            field: "blue".into(),
            value: AttrValue::Bool(true),
        });
        q.branch_k = Some(9);
        q.options.field_boosts.insert("text".into(), 1.25);
        q
    };
    compare(&view, &snapshot, filtered()).await?;

    // The two IDs route to opposite partitions. Both edits shadow indexed
    // rows, including for queries where their replacements do not match.
    writer
        .write(
            &[
                Change {
                    op: WalOp::Patch {
                        patch: PatchDoc {
                            id: LEFT.into(),
                            text: Some("newleft common 搜索 引擎".into()),
                            ..Default::default()
                        },
                    },
                    condition: WriteCondition::None,
                },
                Change {
                    op: WalOp::Delete { id: RIGHT.into() },
                    condition: WriteCondition::None,
                },
            ],
            1_800,
        )
        .await?;
    for now in [1_999, 2_000] {
        let cold = LazySnapshot::open(client(&objects), NS, now, Current).await?;
        let oracle = writer.snapshot(now, Current).await?;
        let hidden = compare(&cold, &oracle, query("oldleft oldright window")).await?;
        assert!(hidden.text.is_empty());
        let hits = compare(&cold, &oracle, query("deadline newleft")).await?;
        assert_eq!(hits.exact_rows, 1);
        assert_eq!(hits.posting_candidates, if now < 2_000 { 2 } else { 1 });
        compare(&cold, &oracle, filtered()).await?;
        let mut phrase = query("搜索 引擎");
        phrase.options.mode = TextMatchMode::Phrase { slop: 0 };
        compare(&cold, &oracle, phrase).await?;
    }
    assert_eq!(
        compare(&view, &snapshot, query("oldleft oldright"))
            .await?
            .text
            .len(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn negative_segments_reuse_only_complete_unfiltered_evidence_on_one_cut() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = Box::pin(fixture(&objects)).await?;
    let log = writer.root_log();
    log.commit(&writer.prepare_text_index().await?).await?;
    let oracle = writer.snapshot(1_799, Current).await?;
    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, 1_799, Current).await?;
    // A failure after the first segment cannot publish partial evidence.
    for _ in 0..2 {
        store.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: 0,
                    bit_mask: 1,
                },
            )
            .with_key_contains("/points/")
            .with_skip_hits(2),
        );
        assert!(matches!(
            view.search_text(&query("nohits")).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    let ranges = || store.metrics().range_gets;
    let start = ranges();
    compare(&view, &oracle, query("nohits")).await?;
    let retry = ranges() - start;
    let start = ranges();
    compare(&view, &oracle, query("NOHITS")).await?;
    let miss = ranges() - start;
    assert!(retry >= miss + 2);
    let ctx = crate::runtime::ExecutionContext::background(Arc::new(ManualClock::new(1_799)));
    let start = ranges();
    crate::runtime::with_exec_context(ctx, compare(&view, &oracle, query("nohits"))).await?;
    assert!(ranges() - start >= miss + 2);

    let mut filtered = query("uniqueterm");
    filtered.filter = Some(Filter::Eq {
        field: "blue".into(),
        value: AttrValue::Bool(true),
    });
    assert!(compare(&view, &oracle, filtered).await?.text.is_empty());
    // A matching segment stays live and gets rescored under a new boost.
    assert_eq!(
        compare(&view, &oracle, query("uniqueterm"))
            .await?
            .text
            .len(),
        1
    );
    let mut boosted = query("uniqueterm");
    boosted.options.field_boosts.insert("text".into(), 1.75);
    let start = ranges();
    compare(&view, &oracle, boosted).await?;
    assert_eq!(ranges() - start, miss + 1);
    let start = ranges();
    compare(&view, &oracle, query("nohits uniqueterm")).await?;
    assert_eq!(ranges() - start, miss + 1);
    let mut phrase = query("nohits uniqueterm");
    phrase.options.mode = TextMatchMode::Phrase { slop: 1 };
    let start = ranges();
    compare(&view, &oracle, phrase).await?;
    assert_eq!(ranges() - start, miss);

    let mut filtered = query("nohits");
    filtered.filter = Some(Filter::Eq {
        field: "blue".into(),
        value: AttrValue::Bool(false),
    });
    let start = ranges();
    compare(&view, &oracle, filtered).await?;
    assert_eq!(ranges() - start, miss + 2);

    let checkpoint = log.prepare(Some(oracle.root()), &oracle.directory, true)?;
    log.commit(&checkpoint).await?;
    assert!(matches!(
        view.search_text(&query("nohits")).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    Ok(())
}
