//! Compare sparse spaces and shared physical segments with one pinned WAL cut.
use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::{AttrValue, Filter, ValidityScope::Current};

fn row(id: &str) -> UpsertDoc {
    let mut doc = UpsertDoc {
        id: id.into(),
        text: Some(format!("orchid {id}")),
        vector: match id {
            "sparse" | "missing" => None,
            "keep" | "named-a" => Some(vec![0., 1.]),
            "base" | "noise" => Some(vec![-1., 0.]),
            _ => Some(vec![1., 0.]),
        },
        ttl_secs: (id == "ttl").then_some(1),
        valid_from_ms: (id == "future").then_some(3_000),
        ..Default::default()
    };
    let alt = match id {
        LEFT | RIGHT | "gone" | "keep" | "named-a" => vec![0., 0., 1.],
        "sparse" => vec![0., 1., 0.],
        _ => return doc,
    };
    doc.named_vectors.insert("alt".into(), alt);
    doc
}

async fn fixture(
    objects: &Arc<InMemory>,
) -> std::result::Result<RoutedWriter, Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let store = client(objects);
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(store.clone(), clock.clone(), temp.path().join("flat"))?;
    let ids = [
        LEFT, RIGHT, "gone", "tie-b", "keep", "sparse", "missing", "ttl", "future", "base", "noise",
    ];
    engine
        .upsert(NS, ids.into_iter().map(row).collect())
        .await?;
    engine.compact(NS).await?;
    clock.set_ms(1_100);
    engine.delete(NS, vec!["gone".into()]).await?;
    engine
        .upsert(NS, vec![row("tie-a"), row("named-a")])
        .await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    let manifest = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing manifest")?;
    assert_eq!(manifest.segments.len(), 2);
    assert_eq!(manifest.segments[0].deleted_count, 1);
    let upgrade = Upgrade::begin(store, NS, ISOLATED).await?;
    upgrade.finish().await?;
    let writer = RoutedWriter::open(client(objects), NS).await?;
    let log = writer.root_log();
    log.commit(&writer.prepare_text_index().await?).await?;
    // An index added in a later commit cannot prove an indexed cutover.
    assert!(matches!(
        Box::pin(upgrade.finish_indexed()).await,
        Err(crate::KallimaError::PreconditionFailed(_))
    ));
    log.switch(TopologyChange::Split {
        parent: 1,
        at: 1 << 63,
    })
    .await?;
    // Replace the primary vector while removing alt entirely. The other
    // partition deletes its former top hit in both spaces.
    writer
        .write(
            &[
                Change {
                    op: WalOp::Upsert {
                        document: Document {
                            id: LEFT.into(),
                            text: Some("orchid orchid".into()),
                            vector: Some(vec![0., -1.]),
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
    Ok(writer)
}

#[tokio::test]
async fn shared_segments_mask_before_ranking_and_fuse_global_branches() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = Box::pin(fixture(&objects)).await?;
    let snapshot = writer.snapshot(2_000, Current).await?;
    let view = LazySnapshot::open(client(&objects), NS, 2_000, Current).await?;
    assert_eq!(view.root(), snapshot.root());
    assert_eq!(snapshot.routes().count(), 2);
    let oracle = snapshot.search_plan(&[])?;
    let q = RoutedQuery {
        vector: Some(vec![1., 0.]),
        top_k: 2,
        branch_k: Some(4),
        ..Default::default()
    };
    assert!(matches!(
        view.search_vector(&q, None, 3).await,
        Err(KallimaError::InvalidArgument(_))
    ));
    let expected = oracle.search(&q)?;
    let hits = view.search_vector(&q, None, 4).await?;
    assert_eq!(hits.vector, expected.vector);
    assert_eq!(hits.fused, expected.fused);
    assert_eq!((hits.segment_searches, hits.exact_fallbacks), (2, 2));
    assert_eq!(hits.exact_rows, expected.exact_rows);
    assert!(hits
        .vector
        .iter()
        .take(2)
        .map(|h| h.doc_id.as_str())
        .eq(["tie-a", "tie-b"]));
    let named = RoutedQuery {
        vector: Some(vec![0., 0., 1.]),
        top_k: 4,
        ..Default::default()
    };
    let alt = view.search_vector(&named, Some("alt"), 4).await?;
    assert_eq!(alt.exact_rows, 3);
    assert!(alt.vector.iter().map(|h| (h.doc_id.as_str(), h.score)).eq([
        ("keep", 1.),
        ("named-a", 1.),
        ("sparse", 0.)
    ]));
    #[cfg(feature = "ft-tantivy")]
    {
        let q = RoutedQuery {
            text: Some("orchid".into()),
            ..q
        };
        let expected = oracle.search(&q)?;
        let mixed = view.search_hybrid(&q, None, 4).await?;
        assert_eq!(mixed.text, expected.text);
        assert_eq!(mixed.vector, expected.vector);
        assert_eq!(mixed.fused, expected.fused);
        assert_eq!(mixed.exact_rows, hits.exact_rows + 1);
    }
    Ok(())
}

fn axis(i: usize) -> Vec<f32> {
    let mut v = vec![0.; 64];
    v[i % 64] = 1.;
    v
}

#[tokio::test]
async fn sparse_ivf_named_slot_ranges_and_exact_filtered_reads() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: temp.path().join("ivf"),
            ..Default::default()
        },
        default_vector_engine: "ivf-rabitq-v1".into(),
        #[cfg(not(feature = "ft-tantivy"))]
        default_fulltext_engine: "sqlite-fts5-v1".into(),
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        Arc::new(ManualClock::new(1_000)),
        store.clone(),
    )?;
    let rows = (0..512)
        .map(|i| {
            let mut row = UpsertDoc {
                id: format!("d{i:04}"),
                attributes: BTreeMap::from([
                    ("rank".into(), AttrValue::I64(i as i64)),
                    ("near".into(), AttrValue::F64(1.0 + f64::EPSILON)),
                ]),
                vector: Some(vec![1.; 32]),
                ..Default::default()
            };
            if i % 2 == 1 {
                row.named_vectors.insert("title".into(), axis(i));
            }
            row
        })
        .collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    writer
        .root_log()
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let cold = client(&objects);
    cold.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound).with_key_contains(".kseg"),
    );
    let view = LazySnapshot::open(cold.clone(), NS, 2_000, Current).await?;
    let before = cold.metrics().range_gets;
    let at = |i| {
        Some(Filter::Eq {
            field: "rank".into(),
            value: AttrValue::I64(i),
        })
    };
    let mut q = RoutedQuery {
        vector: Some(axis(501)),
        filter: at(501),
        top_k: 1,
        ..Default::default()
    };
    let space = Some("title");
    let direct = view.search_vector(&q, space, 16).await?;
    assert_eq!(
        (
            direct.vector_searches,
            direct.exact_fallbacks,
            direct.exact_rows
        ),
        (1, 1, 1)
    );
    assert_eq!(direct.vector.len(), 1);
    assert_eq!(
        (direct.vector[0].doc_id.as_str(), direct.vector[0].score),
        ("d0501", 1.)
    );
    assert!(cold.metrics().range_gets > before);
    // Adjacent row has a primary vector, but no title slot.
    q.filter = at(500);
    assert!(view.search_vector(&q, space, 16).await?.vector.is_empty());
    q.filter = None;
    let ann = view.search_vector(&q, space, 16).await?;
    assert_eq!((ann.vector_searches, ann.exact_fallbacks), (1, 0));
    assert_eq!(ann.vector.len(), 1);
    assert_eq!(ann.vector[0].score, 1.);
    let i: usize = ann.vector[0].doc_id[1..].parse()?;
    assert_eq!(i % 64, 501 % 64);
    // The exact predicate accepts this integer against every "near"
    // float. A second test using type-tagged Bloom keys could reject it.
    q.filter = Some(Filter::Eq {
        field: "near".into(),
        value: AttrValue::I64(1),
    });
    let filtered = view.search_vector(&q, space, 16).await?;
    assert_eq!(filtered.vector, ann.vector);
    assert_eq!(cold.fault_injector().fired_count(FailpointKind::ReadGet), 0);
    Ok(())
}

#[cfg(feature = "ft-tantivy")]
#[tokio::test]
async fn indexed_cutover_exposes_text_and_vectors_in_one_root() -> TestResult {
    let dir = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let engine = KallimaEngine::open_with(
        EngineConfig {
            storage: StorageConfig::Memory,
            cache: CacheConfig {
                dir: dir.path().join("build"),
                ..Default::default()
            },
            default_fulltext_engine: "tantivy-split-v2".into(),
            default_vector_engine: "ivf-rabitq-v1".into(),
            ..Default::default()
        },
        default_registry(),
        Arc::new(ManualClock::new(1000)),
        store.clone(),
    )?;
    let docs = (0..512)
        .map(|i| UpsertDoc {
            id: format!("doc{i:04}"),
            text: Some(if i == 17 { "orchid rare" } else { "orchid" }.into()),
            vector: Some(axis(i)),
            ..Default::default()
        })
        .collect();
    engine.upsert(NS, docs).await?;
    let built = engine.compact_bounded(NS, 256, 1 << 22).await?;
    assert_eq!(built.segments_after, 2);
    engine.shutdown().await;
    let ticket = Upgrade::begin(store.clone(), NS, ISOLATED).await?;
    ticket.seal().await?;
    assert!(LazySnapshot::open(client(&objects), NS, 2000, Current)
        .await
        .is_err());
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadRange, FaultAction::NotFound).with_key_contains(".kseg"),
    );
    assert!(Box::pin(ticket.finish_indexed()).await.is_err());
    assert!(LazySnapshot::open(client(&objects), NS, 2000, Current)
        .await
        .is_err());
    let retry = Upgrade::resume(client(&objects), NS, ISOLATED).await?;
    let (a, b) = tokio::join!(
        Box::pin(retry.finish_indexed()),
        Box::pin(ticket.finish_indexed()),
    );
    let first = a?;
    assert_eq!(b?, first);
    assert_eq!(first.epoch(), 3);
    assert!(first.has_text_index());
    assert!(first.primary_index_bytes() > 0);
    assert_eq!(Box::pin(ticket.finish_indexed()).await?, first);
    let view = LazySnapshot::open(client(&objects), NS, 2000, Current).await?;
    assert_eq!(view.root(), &first);
    let q = RoutedQuery {
        text: Some("rare".into()),
        top_k: 10,
        ..Default::default()
    };
    let hits = view.search_text(&q).await?;
    assert_eq!(hits.text.len(), 1);
    assert_eq!(hits.text[0].doc_id, "doc0017");
    let q = RoutedQuery {
        vector: Some(axis(17)),
        top_k: 10,
        ..Default::default()
    };
    let hits = view.search_vector(&q, None, 30).await?;
    assert_eq!(hits.vector.len(), 10);
    assert_eq!(hits.vector_searches, 2);
    assert_eq!(hits.exact_fallbacks, 0);
    for (i, hit) in hits.vector[..8].iter().enumerate() {
        assert_eq!(hit.doc_id, format!("doc{:04}", 17 + 64 * i));
        assert_eq!(hit.score, 1.0);
    }
    assert_eq!(
        view.get_many(&["doc0017"]).await?[0]
            .as_ref()
            .and_then(|doc| doc.text.as_deref()),
        Some("orchid rare")
    );
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    writer
        .root_log()
        .switch(TopologyChange::Split {
            parent: 1,
            at: 1 << 63,
        })
        .await?;
    assert_eq!(Box::pin(retry.finish_indexed()).await?, first);
    Ok(())
}
