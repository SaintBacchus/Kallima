//! Exercise the single-term cutoff through independent v3 and v4 clients.
use super::*;

const NOW: i64 = 1_799;

async fn indexed(
    objects: &Arc<InMemory>,
    nonempty: usize,
    bloom_only: bool,
) -> std::result::Result<RoutedWriter, Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let clock = Arc::new(ManualClock::new(1_000));
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: temp.path().join("split"),
            ..Default::default()
        },
        default_fulltext_engine: "tantivy-split-v2".into(),
        ..Default::default()
    };
    let store = client(objects);
    let engine = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store.clone())?;
    // Interleave ties across segments. Keep the second batch small enough
    // to avoid coalescing the two segments during compaction.
    let second = |n: usize| (n < 32 || (96..128).contains(&n)) && n.is_multiple_of(2);
    for last in [false, true] {
        let mut rows = Vec::new();
        for n in (0..nonempty + 10).rev().filter(|&n| second(n) == last) {
            let text = match n {
                0..48 => "cobalt cobalt cobalt",
                48..96 => "cobalt filler filler filler",
                96..121 => "orchard",
                121..128 => "orchard orchard",
                // Almost eligible by document frequency, despite 62 posting
                // positions. Empty bodies must not change the denominator.
                128..159 => "scarce scarce",
                _ if n < nonempty => "filler",
                _ => "!!!",
            };
            let mut doc = row(&format!("r-{n:04}"), text, n >= 48);
            match n {
                0 => doc.valid_until_ms = Some(2_000),
                1 => doc.ttl_secs = Some(2),
                _ => {}
            }
            rows.push(doc);
        }
        engine.upsert(NS, rows).await?;
        engine.compact(NS).await?;
        clock.set_ms(1_100);
    }
    engine.shutdown().await;
    let source = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing v3 data")?;
    assert_eq!(source.segments.len(), 2);
    Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    let writer = RoutedWriter::open(client(objects), NS).await?;
    let proposal = if bloom_only {
        writer.prepare_text_pruning().await?
    } else {
        writer.prepare_text_index().await?
    };
    writer.root_log().commit(&proposal).await?;
    Ok(writer)
}

// Count actual reads of either form without changing the bytes or causing
// retries. Each control starts cold, with no cached reader or posting blocks.
async fn tracked(objects: &Arc<InMemory>, now: i64) -> Result<(LazySnapshot, Arc<StorageClient>)> {
    let store = client(objects);
    for point in [FailpointKind::ReadGet, FailpointKind::ReadRange] {
        store.fault_injector().add_rule(
            FaultRule::once(point, FaultAction::SlowTailMs(0)).with_key_contains(".kseg"),
        );
    }
    let view = LazySnapshot::open(store.clone(), NS, now, Current).await?;
    Ok((view, store))
}

#[tokio::test]
async fn frequent_terms_preserve_global_ties_scores_and_counters_without_kseg() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = Box::pin(indexed(&objects, 3_200, false)).await?;
    let oracle = writer.snapshot(NOW, Current).await?;
    let (view, store) = tracked(&objects, NOW).await?;
    for (k, branch, boost) in [(16, None, 1.), (3, Some(16), 1.75), (1, None, 0.625)] {
        let mut q = query("COBALT");
        q.top_k = k;
        q.branch_k = branch;
        q.options.field_boosts.insert("text".into(), boost);
        let hits = compare(&view, &oracle, q).await?;
        assert_eq!((hits.indexed_rows, hits.exact_rows), (3_210, 0));
        assert_eq!(hits.posting_candidates, 96);
        assert_eq!(hits.text.len(), branch.unwrap_or(k));
        for (i, hit) in hits.text.iter().enumerate() {
            assert_eq!(hit.doc_id, format!("r-{i:04}"));
        }
    }
    // Exactly 32/3200 nonempty bodies, with only 16 in each segment.
    // The seven higher-scoring rows have larger IDs. Fill the remainder
    // from the smaller IDs of a separate (term frequency, length) group.
    let mut boundary = query("orchard");
    boundary.top_k = 16;
    let hits = compare(&view, &oracle, boundary).await?;
    assert_eq!(hits.posting_candidates, 32);
    assert_eq!(hits.text[0].doc_id, "r-0121");
    assert_eq!(hits.text[7].doc_id, "r-0096");
    assert_eq!(store.fault_injector().total_fired(), 0);

    let mut wide = query("cobalt");
    wide.top_k = 17;
    let mut branch = query("cobalt");
    branch.branch_k = Some(17);
    let mut filtered = query("cobalt");
    filtered.filter = Some(Filter::Eq {
        field: "blue".into(),
        value: AttrValue::Bool(true),
    });
    let mut phrase = query("cobalt cobalt");
    phrase.options.mode = TextMatchMode::Phrase { slop: 0 };
    for q in [wide, branch, filtered, phrase, query("cobalt orchard")] {
        let (cold, probe) = tracked(&objects, NOW).await?;
        compare(&cold, &oracle, q).await?;
        assert!(probe.fault_injector().total_fired() > 0);
    }

    // The two rows at the top leave via distinct validity and TTL boundaries.
    for (now, count) in [(2_000, 95), (3_000, 94)] {
        let timed = writer.snapshot(now, Current).await?;
        let (cold, _) = tracked(&objects, now).await?;
        let hits = compare(&cold, &timed, query("cobalt")).await?;
        assert_eq!(hits.posting_candidates, count);
    }
    let change = |op| Change {
        op,
        condition: WriteCondition::None,
    };
    writer
        .write(
            &[
                change(WalOp::Delete {
                    id: "r-0000".into(),
                }),
                change(WalOp::Patch {
                    patch: PatchDoc {
                        id: "r-0001".into(),
                        text: Some("replaced".into()),
                        ..Default::default()
                    },
                }),
            ],
            1_800,
        )
        .await?;
    let edited = writer.snapshot(1_801, Current).await?;
    let (cold, _) = tracked(&objects, 1_801).await?;
    let mut q = query("cobalt");
    q.top_k = 16;
    let changed = compare(&cold, &edited, q.clone()).await?;
    assert_eq!((changed.posting_candidates, changed.exact_rows), (94, 1));
    assert_eq!(changed.text[15].doc_id, "r-0017");
    // Neither the old evidence nor the new masks may escape their own cut.
    compare(&view, &oracle, q).await?;
    assert_eq!(store.fault_injector().total_fired(), 0);
    Ok(())
}

#[tokio::test]
async fn frequent_threshold_rounds_up_and_counts_documents_instead_of_positions() -> TestResult {
    // Each control misses exactly one of the two independent thresholds.
    for (count, term, df) in [(200, "scarce", 31), (3_201, "orchard", 32)] {
        let objects = Arc::new(InMemory::new());
        let writer = Box::pin(indexed(&objects, count, false)).await?;
        let oracle = writer.snapshot(NOW, Current).await?;
        let (view, probe) = tracked(&objects, NOW).await?;
        let hits = compare(&view, &oracle, query(term)).await?;
        assert_eq!(hits.posting_candidates, df);
        assert!(probe.fault_injector().total_fired() > 0);
    }
    Ok(())
}

#[tokio::test]
async fn impact_upgrade_checks_pages_and_ignores_stale_blocks_on_append() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = Box::pin(indexed(&objects, 200, true)).await?;
    let log = writer.root_log();
    let old = log.commit(&writer.prepare_primary_index().await?).await?;
    assert!(old.has_text_pruning() && !old.has_text_impacts());
    let old_oracle = writer.snapshot(NOW, Current).await?;
    let (old_view, old_store) = tracked(&objects, NOW).await?;
    assert!(log
        .commit(&writer.prepare_text_index().await?)
        .await?
        .has_text_impacts());
    let rebuilt = log.commit(&writer.prepare_text_lengths().await?).await?;
    assert!(rebuilt.has_text_impacts());
    let prior = compare(&old_view, &old_oracle, query("cobalt")).await?;
    assert!(old_store.fault_injector().total_fired() > 0);

    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, NOW, Current).await?;
    // Length directory, term catalog, block metadata, winning IDs.
    for skip in [2, 3] {
        store.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: 0,
                    bit_mask: 1,
                },
            )
            .with_key_contains("/points/")
            .with_skip_hits(skip),
        );
        assert!(matches!(
            view.search_text(&query("cobalt")).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    let before = store.metrics().range_gets;
    assert_eq!(view.search_text(&query("cobalt")).await?.text, prior.text);
    assert_eq!(store.metrics().range_gets - before, 4);
    writer
        .write(
            &[Change {
                op: WalOp::Upsert {
                    document: Document {
                        id: "added".into(),
                        text: Some("cobalt cobalt cobalt".into()),
                        ..Default::default()
                    },
                },
                condition: WriteCondition::None,
            }],
            1_800,
        )
        .await?;
    let oracle = writer.snapshot(1_801, Current).await?;
    let (view, store) = tracked(&objects, 1_801).await?;
    let hits = compare(&view, &oracle, query("cobalt")).await?;
    assert_eq!(hits.text[0].doc_id, "added");
    assert_eq!((hits.posting_candidates, hits.exact_rows), (97, 1));
    assert!(store.fault_injector().total_fired() > 0);
    Ok(())
}
