//! Use physical v3 indexes and an independent single-stream visibility oracle.
#![cfg(any(feature = "ft-tantivy", feature = "ft-sqlite"))]

use super::*;
use crate::cache::{delta::DeltaOverlay, ActiveSegment, NamespaceCacheManager, SegmentNeeds};
use crate::clock::ManualClock;
use crate::index::default_registry;
use crate::query::{rrf_fuse, RrfConfig};
use crate::storage::manifest::load_latest_manifest;
use crate::{
    AggMetric, AttrValue, CacheConfig, DistanceMetric, EngineConfig, Filter, KallimaEngine,
    PatchDoc, PatchTtl, ScanRequest, StorageConfig, UpsertDoc, ValidityScope,
};

const NOW: i64 = 1_200;
const QUERY: [f32; 2] = [1.0, 0.0];

fn row(id: &str, text: &str, vector: [f32; 2]) -> Document {
    Document {
        id: id.into(),
        text: Some(text.into()),
        vector: Some(vector.to_vec()),
        ..Default::default()
    }
}

fn change(op: WalOp) -> Change {
    Change {
        op,
        condition: WriteCondition::None,
    }
}

fn shared_ranges<'a>(view: &RoutedSnapshot, segments: &'a [ActiveSegment]) -> Vec<SharedRange<'a>> {
    segments
        .iter()
        .flat_map(|segment| {
            view.routes().map(move |route| SharedRange {
                partition: route.partition,
                segment,
            })
        })
        .collect()
}

async fn insert(
    single: &KallimaEngine,
    writer: &RoutedWriter,
    rows: &[Document],
    now: i64,
) -> Result<()> {
    let docs = rows
        .iter()
        .map(|d| UpsertDoc {
            id: d.id.clone(),
            text: d.text.clone(),
            vector: d.vector.clone(),
            attributes: d.attributes.clone(),
            ..Default::default()
        })
        .collect();
    single.upsert(NS, docs).await?;
    let changes: Vec<_> = rows
        .iter()
        .cloned()
        .map(|document| change(WalOp::Upsert { document }))
        .collect();
    writer.write(&changes, now).await?;
    Ok(())
}

#[tokio::test]
async fn shared_segments_score_once_against_the_global_visible_corpus() -> TestResult {
    let temp = tempfile::tempdir()?;
    let clock = Arc::new(ManualClock::new(100));
    let store = client(&Arc::new(InMemory::new()));
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: temp.path().join("build"),
            ..Default::default()
        },
        default_vector_engine: "flat-f32-v1".into(),
        #[cfg(not(feature = "ft-tantivy"))]
        default_fulltext_engine: "sqlite-fts5-v1".into(),
        ..Default::default()
    };
    let single = KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store.clone())?;
    let writer = start(&client(&Arc::new(InMemory::new()))).await?;
    let stale = "orchid orchid orchid orchid orchid orchid";
    let other = [0.0, 1.0];
    // The first three highest lexical matches will be patched, deleted or expired.
    // The two tiers have different term frequencies and average field lengths.
    let seed = [
        row(LEFT, stale, other),
        row(RIGHT, stale, QUERY),
        row("expired", stale, QUERY),
        row("anchor", "orchid", [0.8, 0.6]),
        row("pine", "pine", other),
        row("oak", "oak", other),
        row("elm", "elm", other),
        row("ash", "ash", other),
        row("ruby", "orchid orchid", [0.6, 0.8]),
        row("amber", "orchid and wild flowers", [-1.0, 0.0]),
    ];
    for batch in seed.chunks(8) {
        insert(&single, &writer, batch, 100).await?;
        single.compact(NS).await?;
    }
    let manifest = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing manifest")?;
    assert_eq!(manifest.segments.len(), 2);
    let cache = NamespaceCacheManager::new(
        CacheConfig {
            dir: temp.path().join("read"),
            ..Default::default()
        },
        store,
        Arc::new(default_registry()),
        clock.clone(),
    )?;
    let needs = SegmentNeeds {
        lossless_vec: true,
        ..SegmentNeeds::HYBRID_QUANTIZED
    };
    let (segments, _) = cache
        .open_manifest_segments_with(NS, &manifest.segments, &[], needs.clone())
        .await?;

    // Keep new attributes in the WAL only, so the shared base requires no catalog remapping.
    let attrs = |n| {
        BTreeMap::from([
            ("group".into(), AttrValue::String("new".into())),
            ("units".into(), AttrValue::I64(n)),
        ])
    };
    clock.set_ms(200);
    let patches = vec![
        PatchDoc {
            id: LEFT.into(),
            text: Some("willow".into()),
            set_attributes: attrs(7),
            ..Default::default()
        },
        PatchDoc {
            id: "expired".into(),
            ttl: PatchTtl::SetSecs(1),
            ..Default::default()
        },
    ];
    single.patch(NS, patches.clone()).await?;
    let changes: Vec<_> = patches
        .into_iter()
        .map(|patch| change(WalOp::Patch { patch }))
        .collect();
    writer.write(&changes, 200).await?;
    single.delete(NS, vec![RIGHT.into()]).await?;
    writer
        .write(&[change(WalOp::Delete { id: RIGHT.into() })], 200)
        .await?;
    let mut tail = row("tail", "orchid in the garden", [-0.6, 0.8]);
    tail.attributes = attrs(9);
    insert(&single, &writer, &[tail], 200).await?;

    clock.set_ms(NOW);
    let visible = single
        .scan(
            NS,
            ScanRequest {
                include_vectors: true,
                ..Default::default()
            },
        )
        .await?;
    let mut oracle = DeltaOverlay::new(0);
    for doc in visible.documents {
        oracle.upserts.insert(doc.id.clone(), doc);
    }
    assert_eq!(oracle.upserts.len(), 9);
    let view = writer.snapshot(NOW, ValidityScope::Current).await?;
    let mut refs = shared_ranges(&view, &segments);
    assert_eq!(refs.len(), 4);
    let mut conflicting = segments[0].clone();
    conflicting.del_gen += 1;
    refs.push(SharedRange {
        partition: 2,
        segment: &conflicting,
    });
    assert!(view.search_plan(&refs).is_err());
    refs.pop();
    assert!(view
        .search_plan(&[SharedRange {
            partition: 0,
            segment: &segments[0]
        }])
        .is_err());
    // A repeated range cannot schedule a second scan of the same rows.
    refs.push(SharedRange {
        partition: 2,
        segment: &segments[0],
    });
    let plan = view.search_plan(&refs)?;
    let query = RoutedQuery {
        text: Some("orchid".into()),
        vector: Some(QUERY.to_vec()),
        top_k: 10,
        ..Default::default()
    };
    let hits = plan.search(&query)?;
    assert_eq!(
        (
            hits.segment_searches,
            hits.vector_searches,
            hits.indexed_rows
        ),
        (2, 2, 7)
    );
    let text = oracle.search_bm25("orchid", None, NOW, 10);
    let vector = oracle.search_vector(&QUERY, DistanceMetric::Cosine, None, NOW, 10);
    assert_eq!(hits.text, text);
    assert_eq!(hits.vector, vector);
    assert_eq!(
        hits.fused,
        rrf_fuse(&text, &vector, RrfConfig::default(), 10)
    );
    let exact = view.search_plan(&[])?.search(&query)?;
    assert_eq!(hits.fused, exact.fused);
    assert_eq!((hits.exact_rows, exact.exact_rows), (2, 9));
    assert_eq!((hits.exact_fallbacks, exact.exact_fallbacks), (0, 0));
    assert_eq!((hits.posting_candidates, exact.posting_candidates), (4, 4));
    let mut masked = segments[0].clone();
    let slot = masked
        .reader
        .docs
        .get_meta("anchor")
        .ok_or("missing live anchor")?;
    Arc::make_mut(&mut masked.del_bitmap).insert(slot.doc_idx);
    masked.del_gen += 1;
    // The accelerator may lack a row present in this snapshot. Do not lose
    // the canonical version, and never mutate the original bitmap in place.
    let partial = view
        .search_plan(&[
            SharedRange {
                partition: 2,
                segment: &masked,
            },
            SharedRange {
                partition: 3,
                segment: &masked,
            },
        ])?
        .search(&query)?;
    assert_eq!(partial.indexed_rows, 4);
    assert_eq!(partial.fused, exact.fused);
    assert!(!segments[0].is_doc_deleted("anchor"));

    let mut query = query;
    query.top_k = 1;
    let first = plan.search(&query)?;
    assert_eq!(first.posting_candidates, 4);
    assert_eq!(first.text.first(), text.first());
    assert_eq!(first.vector.first(), vector.first());
    assert_eq!(first.text[0].doc_id, "ruby");
    assert_eq!(first.vector[0].doc_id, "anchor");

    query.branch_k = Some(10);
    let wider = plan.search(&query)?;
    assert_eq!(wider.fused, hits.fused[..1]);
    query.branch_k = None;
    let filter = Filter::Eq {
        field: "group".into(),
        value: AttrValue::String("new".into()),
    };
    query.filter = Some(filter.clone());
    query.top_k = 10;
    let filtered = plan.search(&query)?;
    assert_eq!(filtered.posting_candidates, 1);
    assert_eq!(filtered.exact_fallbacks, 0);
    assert_eq!(
        filtered.text,
        oracle.search_bm25("orchid", Some(&filter), NOW, 10)
    );
    assert_eq!(
        filtered.vector,
        oracle.search_vector(&QUERY, DistanceMetric::Cosine, Some(&filter), NOW, 10)
    );
    let all = plan.aggregate(None, &[], &[AggMetric::count()])?;
    assert_eq!(all.value_at(0, "count").as_i64(), Some(9));
    let totals = plan.aggregate(
        Some(&filter),
        &["group".into()],
        &[AggMetric::count(), AggMetric::sum("units")],
    )?;
    assert_eq!(totals.num_rows(), 1);
    assert_eq!(totals.value_at(0, "count").as_i64(), Some(2));
    assert_eq!(totals.value_at(0, "sum_units").as_i64(), Some(16));

    // Exercise both physical fallbacks. Leave one source unindexed and
    // give the other a disjoint vector index so its allow-list returns
    // too few candidates. Repeated range references still count once.
    let (mut fallback, _) = cache
        .open_manifest_segments_with(NS, &manifest.segments, &[], needs)
        .await?;
    let disjoint = Arc::get_mut(&mut fallback[0].reader)
        .ok_or("shared reader")?
        .vec_reader
        .take();
    Arc::get_mut(&mut fallback[1].reader)
        .ok_or("shared reader")?
        .vec_reader = disjoint;
    let plan = view.search_plan(&shared_ranges(&view, &fallback))?;
    let masked = plan.search(&query)?;
    assert_eq!((masked.exact_fallbacks, masked.exact_rows), (0, 2));
    assert_eq!(masked.fused, filtered.fused);
    query.filter = None;
    let all = plan.search(&query)?;
    assert_eq!(
        (all.vector_searches, all.exact_fallbacks, all.exact_rows),
        (1, 2, 9)
    );
    assert_eq!(all.fused, exact.fused);
    assert_eq!(all.vector, exact.vector);
    query.text = Some("neverpresent".into());
    let absent = plan.search(&query)?;
    assert_eq!(absent.posting_candidates, 0);
    assert!(absent.text.is_empty());
    Ok(())
}

#[tokio::test]
async fn heterogeneous_values_and_overflowed_group_sums_survive_projection() -> TestResult {
    let writer = start(&client(&Arc::new(InMemory::new()))).await?;
    let mut batch = Vec::new();
    for (id, group, x, y) in [
        ("a", "first", AttrValue::I64(1), 1),
        ("b", "first", AttrValue::String("x".into()), 1),
        ("c", "second", AttrValue::I64(2), i64::MAX),
        ("d", "second", AttrValue::I64(3), 1),
    ] {
        let document = Document {
            id: id.into(),
            attributes: BTreeMap::from([
                ("bucket".into(), AttrValue::String(group.into())),
                ("x".into(), x),
                ("y".into(), AttrValue::I64(y)),
            ]),
            ..Default::default()
        };
        batch.push(change(WalOp::Upsert { document }));
    }
    writer.write(&batch, 10).await?;
    let snapshot = writer.snapshot(10, ValidityScope::Current).await?;
    let plan = snapshot.search_plan(&[])?;
    let result = plan.aggregate(
        None,
        &["bucket".into()],
        &[AggMetric::count_field("x"), AggMetric::sum("y")],
    )?;
    assert_eq!(result.num_rows(), 2);
    for i in 0..2 {
        assert_eq!(result.value_at(i, "count_x").as_i64(), Some(2));
    }
    assert_eq!(result.value_at(0, "sum_y").as_i64(), Some(2));
    assert_eq!(
        result.value_at(1, "sum_y").as_f64(),
        Some(i64::MAX as f64 + 1.)
    );
    Ok(())
}
