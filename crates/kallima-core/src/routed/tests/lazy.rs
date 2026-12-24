use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::{PatchDoc, PatchTtl, ValidityScope::All};
use FailpointKind::ReadGet;

fn missing(store: &StorageClient, path: &str, count: u64) {
    store
        .fault_injector()
        .add_rule(FaultRule::repeat(ReadGet, count, FaultAction::NotFound).with_key_contains(path));
}

async fn seeded(store: &Arc<StorageClient>, now: i64) -> Result<RoutedWriter> {
    let writer = start(store).await?;
    let batch = [LEFT, RIGHT].map(|id| put(id, WriteCondition::None));
    writer.write(&batch, now).await?;
    Ok(writer)
}

async fn assert_expired(view: &LazySnapshot) {
    let query = RoutedQuery {
        vector: Some(vec![1., 0.]),
        top_k: 1,
        ..Default::default()
    };
    assert!(matches!(
        view.search_vector(&query, None, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        view.get(LEFT).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        view.materialize().await,
        Err(KallimaError::SnapshotExpired(_))
    ));
}

#[tokio::test]
async fn open_never_bootstraps_a_missing_namespace_and_checks_the_directory() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    assert!(LazySnapshot::open(store.clone(), NS, 100, All)
        .await
        .is_err());
    assert!(store.inspect_namespace(NS).await?.generation.is_none());
    start(&client(&objects)).await?;
    missing(&store, "/routing/", 1);
    assert!(matches!(
        LazySnapshot::open(store.clone(), NS, 100, All).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    let empty = LazySnapshot::open(store.clone(), NS, 100, All).await?;
    assert_eq!(empty.root().wal_seq(), 0);
    assert_eq!(empty.get(LEFT).await?, None);
    assert_eq!(empty.materialize().await?.count(), 0);
    assert_eq!((store.metrics().puts, store.metrics().deletes), (0, 0));
    Ok(())
}

#[tokio::test]
async fn missing_sibling_wal_is_deferred_but_never_yields_a_partial_read() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = seeded(&client(&objects), 100).await?;
    let store = client(&objects);
    missing(&store, "/streams/", 1);
    let view = LazySnapshot::open(store.clone(), NS, 100, All).await?;
    assert_eq!(store.fault_injector().fired_count(ReadGet), 0);
    store.fault_injector().clear();
    assert_eq!(view.root().wal_seq(), 1);
    // LEFT is in stream 2. The other half of the same commit is mandatory.
    missing(&store, "/streams/3/", 2);
    assert!(matches!(
        view.get(LEFT).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert!(matches!(
        view.materialize().await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(store.fault_injector().fired_count(ReadGet), 2);
    let expected = writer.snapshot(100, All).await?;
    assert_eq!(view.get(LEFT).await?, expected.get(LEFT).cloned());
    assert_eq!(view.materialize().await?.count(), 2);
    assert_eq!((store.metrics().puts, store.metrics().deletes), (0, 0));
    Ok(())
}

#[tokio::test]
async fn point_read_checks_later_runs_even_after_finding_the_requested_id() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store, 100).await?;
    let proposal = writer.log.prepare_compaction(1, 1 << 20).await?;
    let root = writer.log.commit(&proposal).await?;
    assert_eq!(root.run_count(), 2);
    missing(&store, "/runs/", 1);
    let view = writer.lazy_snapshot(100, All).await?;
    assert_eq!(view.root(), &root);
    assert_eq!(store.fault_injector().fired_count(ReadGet), 0);
    store.fault_injector().clear();
    let damage = FaultAction::FlipBitRead {
        byte_offset: 16,
        bit_mask: 1,
    };
    store.fault_injector().add_rule(
        FaultRule::once(ReadGet, damage)
            .with_key_contains("/runs/")
            .with_skip_hits(1),
    );
    assert!(matches!(
        view.get(LEFT).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(store.fault_injector().fired_count(ReadGet), 1);
    let rows = view.materialize().await?;
    assert_eq!(rows.count(), 2);
    assert_eq!(view.get(RIGHT).await?, rows.get(RIGHT).cloned());
    Ok(())
}

#[tokio::test]
async fn frozen_ttl_and_topology_survive_tail_writes_until_checkpoint() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = seeded(&client(&objects), 100).await?;
    let patch = Change {
        op: WalOp::Patch {
            patch: PatchDoc {
                id: LEFT.into(),
                ttl: PatchTtl::SetSecs(1),
                ..Default::default()
            },
        },
        condition: left_at(100),
    };
    writer.write(&[patch], 200).await?;
    let before = LazySnapshot::open(client(&objects), NS, 1199, All).await?;
    let at_expiry = writer.lazy_snapshot(1200, All).await?;
    let expected = writer.snapshot(1199, All).await?;
    let log = &writer.log;
    log.switch(TopologyChange::Merge { left: 2, right: 3 })
        .await?;
    writer
        .write(&[put(LEFT, WriteCondition::None)], 1300)
        .await?;
    log.switch(TopologyChange::Split {
        parent: 4,
        at: 1 << 63,
    })
    .await?;
    let current = writer.snapshot(1300, All).await?;
    assert_eq!(current.get(LEFT).map(|d| d.updated_at_ms), Some(1300));
    assert_eq!(before.get(LEFT).await?, expected.get(LEFT).cloned());
    assert_eq!(at_expiry.get(LEFT).await?, None);
    assert_eq!(at_expiry.materialize().await?.count(), 1);
    let frozen = before.materialize().await?;
    assert_eq!(frozen.root(), expected.root());
    assert_eq!(frozen.eval_ts_ms(), 1199);
    assert_eq!(frozen.page(10)?.documents, expected.page(10)?.documents);

    let checkpoint = log.prepare(Some(current.root()), &current.directory, true)?;
    log.commit(&checkpoint).await?;
    // A still-present object is not proof that its epoch remains active.
    assert_expired(&before).await;
    let gc = log.plan_gc(i64::MAX, 0).await?;
    log.quarantine(&gc).await?;
    log.sweep().await?;
    assert_expired(&at_expiry).await;
    assert_eq!(frozen.count(), 2);
    Ok(())
}

#[tokio::test]
async fn same_epoch_in_a_new_generation_cannot_replace_the_frozen_root() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let old = seeded(&store, 100).await?;
    let view = LazySnapshot::open(client(&objects), NS, 100, All).await?;
    store.retire_namespace(NS, old.log.generation()).await?;
    let fresh = seeded(&client(&objects), 200).await?;
    assert_ne!(fresh.log.generation(), old.log.generation());
    let current = fresh.lazy_snapshot(200, All).await?;
    assert_eq!(current.root().epoch(), view.root().epoch());
    assert_expired(&view).await;
    assert_eq!(current.get(LEFT).await?.map(|d| d.updated_at_ms), Some(200));
    Ok(())
}

#[tokio::test]
async fn vector_tail_before_and_after_compaction_checks_limits_and_damage() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store, 100).await?;
    let mut q = RoutedQuery {
        vector: Some(vec![1., 0.]),
        top_k: 1,
        branch_k: Some(2),
        ..Default::default()
    };
    for compacted in [false, true] {
        if compacted {
            let change = writer.log.prepare_compaction(1, 1 << 20).await?;
            writer.log.commit(&change).await?;
        }
        let view = writer.lazy_snapshot(100, All).await?;
        let hits = view.search_vector(&q, Some("alt"), 2).await?;
        assert_eq!(
            (hits.segment_searches, hits.exact_rows, hits.exact_fallbacks),
            (0, 2, 0)
        );
        assert_eq!(
            hits.vector
                .iter()
                .map(|h| h.doc_id.as_str())
                .collect::<Vec<_>>(),
            [LEFT, RIGHT]
        );
        assert!(view.search_vector(&q, Some("../alt"), 2).await.is_err());
        assert!(view.search_vector(&q, None, 1).await.is_err());
    }
    let view = writer.lazy_snapshot(100, All).await?;
    q.vector = Some(vec![f32::NAN, 1.]);
    assert!(view.search_vector(&q, None, 2).await.is_err());
    q.vector = Some(vec![1.]);
    assert!(matches!(
        view.search_vector(&q, None, 2).await,
        Err(KallimaError::DimensionMismatch { .. })
    ));
    q.vector = Some(vec![1., 0.]);
    missing(&store, "/runs/", 1);
    assert!(view.search_vector(&q, None, 2).await.is_err());
    assert_eq!(store.fault_injector().fired_count(ReadGet), 1);
    Ok(())
}
