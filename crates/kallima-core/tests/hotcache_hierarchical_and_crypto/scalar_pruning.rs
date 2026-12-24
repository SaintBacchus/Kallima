use super::*;
use kallima_core::schema::SnapshotRef;
use kallima_core::types::PatchDoc;

fn eq(field: &str, value: AttrValue) -> Filter {
    Filter::Eq {
        field: field.into(),
        value,
    }
}

fn bucket(value: &str) -> Filter {
    eq("bucket", AttrValue::String(value.into()))
}

fn row(i: usize, bucket: &str) -> UpsertDoc {
    let mut attrs = BTreeMap::from([
        ("bucket".into(), AttrValue::String(bucket.into())),
        ("flag".into(), AttrValue::Bool(bucket == "old")),
        (
            "n".into(),
            AttrValue::I64(if bucket == "old" { 1 } else { 2 }),
        ),
        ("items".into(), AttrValue::StringList(vec!["tag".into()])),
        ("unique".into(), AttrValue::I64(i as i64)),
        (
            "mixed".into(),
            if i.is_multiple_of(2) {
                AttrValue::I64(1)
            } else {
                AttrValue::String("1".into())
            },
        ),
    ]);
    if i == 0 {
        attrs.insert("optional".into(), AttrValue::String(String::new()));
    }
    UpsertDoc {
        id: format!("d{i:03}"),
        text: Some("needle".into()),
        vector: Some(make_unit_vec(i, 16)),
        attributes: attrs,
        ttl_secs: (i == 1).then_some(1),
        ..Default::default()
    }
}

#[tokio::test]
async fn scalar_pruning_skips_whole_objects_without_resurrecting_shadowed_rows(
) -> kallima_core::Result<()> {
    const NS: &str = "scalar";
    let store = Arc::new(RecordingObjectStore::new());
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let dir = tempdir()?;
    let open = |cache: &str, enabled: bool| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Memory,
            default_vector_engine: "ivf-rabitq-v1".into(),
            scalar_segment_pruning: enabled,
            ..Default::default()
        };
        cfg.cache.dir = dir.path().join(cache);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        cfg.compaction.tier_size_ratio = 2;
        KallimaEngine::open_with(
            cfg,
            default_registry(),
            clock.clone(),
            Arc::new(StorageClient::new(store.clone(), None)),
        )
    };
    let writer = open("writer", true)?;
    writer
        .upsert(NS, (0..40).map(|i| row(i, "old")).collect())
        .await?;
    writer.compact(NS).await?;
    writer.delete(NS, vec![row(2, "old").id]).await?;
    writer
        .upsert(
            NS,
            std::iter::once(3)
                .chain(40..47)
                .map(|i| row(i, "new"))
                .collect(),
        )
        .await?;
    writer.compact(NS).await?;
    let storage = StorageClient::new(store.clone(), None);
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), 2);
    assert!(manifest.segments[0].del_gen > 0);
    for seg in &manifest.segments {
        let summary = seg.scalar_summary.as_ref().unwrap();
        assert!(serde_json::to_vec(summary).unwrap().len() <= 2048);
    }
    let old = manifest.segments[0].seg_id.clone();
    let new = manifest.segments[1].seg_id.clone();
    clock.advance_ms(2_000);
    writer.upsert(NS, vec![row(4, "wal")]).await?;
    writer.delete(NS, vec![row(5, "old").id]).await?;

    let oracle = open("oracle", false)?;
    let query = |filter: Filter| QueryRequest {
        filter: Some(filter),
        text: Some("needle".into()),
        vector: Some(make_unit_vec(0, 16)),
        top_k: 64,
        ..Default::default()
    };
    let requests = [
        (query(bucket("old")), vec![&old]),
        (
            query(Filter::In {
                field: "bucket".into(),
                values: vec![
                    AttrValue::String("new".into()),
                    AttrValue::String("none".into()),
                ],
            }),
            vec![&new],
        ),
        (query(bucket("absent")), vec![]),
        (query(bucket("wal")), vec![]),
        (
            query(Filter::And(vec![
                bucket("old"),
                eq("flag", AttrValue::Bool(false)),
            ])),
            vec![],
        ),
        (
            query(Filter::Or(vec![bucket("new"), eq("n", AttrValue::I64(2))])),
            vec![&new],
        ),
        (
            query(eq("optional", AttrValue::String(String::new()))),
            vec![&old, &new],
        ),
        (
            query(eq("mixed", AttrValue::String("1".into()))),
            vec![&old, &new],
        ),
        (query(eq("n", AttrValue::F64(2.0))), vec![&old, &new]),
        (
            query(Filter::Contains {
                field: "items".into(),
                value: "tag".into(),
            }),
            vec![&old, &new],
        ),
        (
            query(Filter::Not(Box::new(bucket("new")))),
            vec![&old, &new],
        ),
        (query(eq("unique", AttrValue::I64(39))), vec![&old]),
        (
            QueryRequest {
                as_of: Some(SnapshotRef::Epoch(manifest.epoch)),
                ..query(bucket("old"))
            },
            vec![&old],
        ),
    ];
    for (i, (req, expected)) in requests.into_iter().enumerate() {
        let reader = open(&format!("case-{i}"), true)?;
        let truth = oracle.query(NS, req.clone()).await?;
        store.clear_reads();
        let actual = reader.query(NS, req).await?;
        assert_eq!(
            serde_json::to_value(&actual.results).unwrap(),
            serde_json::to_value(&truth.results).unwrap(),
            "case {i}"
        );
        if i == 0 {
            assert!(!actual.results.is_empty());
            assert!(actual
                .results
                .iter()
                .all(|r| !matches!(r.id.as_str(), "d001" | "d002" | "d003" | "d004" | "d005")));
        }
        if i == 3 {
            assert_eq!(actual.results[0].id, "d004");
        }
        let reads = store.snapshot_reads();
        for id in [&old, &new] {
            assert_eq!(
                reads
                    .iter()
                    .any(|r| r.path.ends_with(&format!("/{id}.kseg"))),
                expected.contains(&id),
                "case {i}, {id}"
            );
        }
        // A subset cannot serve a later unfiltered query on the same engine.
        if i == 2 {
            let all = QueryRequest {
                top_k: 64,
                ..Default::default()
            };
            assert_eq!(
                reader.query(NS, all.clone()).await?.results.len(),
                oracle.query(NS, all).await?.results.len()
            );
        }
    }
    // A private miss may cache the complete root but never a subset of
    // readers. Changing the filter must open the newly selected segment.
    let cached = open("cached-root", true)?;
    assert!(cached
        .query(NS, query(bucket("absent")))
        .await?
        .results
        .is_empty());
    store.clear_reads();
    assert!(!cached
        .query(NS, query(bucket("new")))
        .await?
        .results
        .is_empty());
    let reads = store.snapshot_reads();
    assert!(!reads.iter().any(|r| r.path.contains("/manifests/")));
    assert!(!reads
        .iter()
        .any(|r| r.path.ends_with(&format!("/{old}.kseg"))));
    assert!(reads
        .iter()
        .any(|r| r.path.ends_with(&format!("/{new}.kseg"))));
    // A WAL-only change still shadows the selected record at the same epoch.
    writer.upsert(NS, vec![row(40, "wal")]).await?;
    let after_wal = cached.query(NS, query(bucket("new"))).await?;
    assert!(!after_wal.results.iter().any(|r| r.id == "d040"));
    writer
        .patch(
            NS,
            vec![PatchDoc {
                id: "d006".into(),
                set_attributes: BTreeMap::from([(
                    "bucket".into(),
                    AttrValue::String("patched".into()),
                )]),
                ..Default::default()
            }],
        )
        .await?;
    let patched = open("patched", true)?
        .query(NS, query(bucket("patched")))
        .await?;
    assert_eq!(patched.results[0].id, "d006");

    // A writer without the opt-in keeps earlier summaries but emits no
    // summary of its own. The new unknown segment cannot be ruled out.
    let legacy = open("legacy-writer", false)?;
    legacy.upsert(NS, vec![row(70, "legacy")]).await?;
    legacy.compact(NS).await?;
    let mixed = load_latest_manifest(&storage, NS).await?.unwrap();
    assert!(mixed
        .segments
        .iter()
        .any(|seg| seg.scalar_summary.is_some()));
    let last = mixed.segments.last().unwrap();
    assert!(last.scalar_summary.is_none());
    store.clear_reads();
    assert_eq!(
        cached.query(NS, query(bucket("legacy"))).await?.results[0].id,
        "d070"
    );
    assert!(store
        .snapshot_reads()
        .iter()
        .any(|r| r.path.contains("/manifests/")));
    let reader = open("mixed-reader", true)?;
    store.clear_reads();
    let result = reader.query(NS, query(bucket("legacy"))).await?;
    assert_eq!(result.results[0].id, "d070");
    for seg in &mixed.segments {
        let suffix = format!("/{}.kseg", seg.seg_id);
        assert_eq!(
            store
                .snapshot_reads()
                .iter()
                .any(|r| r.path.ends_with(&suffix)),
            seg.scalar_summary.is_none()
        );
    }
    Ok(())
}
