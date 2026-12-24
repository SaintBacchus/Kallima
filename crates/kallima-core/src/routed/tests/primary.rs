use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::ValidityScope::Current;
use FailpointKind::{ReadGet, ReadRange};

// These distinct keys set the same two filter bits. Both are within the
// indexed leaf's fences even when the second key has never been written.
const A: &str = "memory-4116841";
const B: &str = "memory-12802084";
const EXPIRES: &str = "expiring";
const KEYS: [&str; 8] = [RIGHT, B, LEFT, EXPIRES, A, "absent", LEFT, B];

fn upsert(id: &str) -> Change {
    put(id, WriteCondition::None)
}

fn delete(id: &str) -> Change {
    Change {
        op: WalOp::Delete { id: id.into() },
        condition: WriteCondition::None,
    }
}

async fn compacted(store: &Arc<StorageClient>) -> Result<RoutedWriter> {
    let writer = start(store).await?;
    writer
        .write(&[LEFT, RIGHT, EXPIRES, A].map(upsert), 10)
        .await?;
    let mut expiring = upsert(EXPIRES);
    if let WalOp::Upsert { document } = &mut expiring.op {
        document.expires_at_ms = Some(30);
    }
    writer.write(&[expiring, delete(RIGHT)], 20).await?;
    let proposal = writer.log.prepare_compaction(1, 1 << 20).await?;
    assert_eq!(writer.log.commit(&proposal).await?.run_count(), 4);
    Ok(writer)
}

async fn publish(writer: &RoutedWriter) -> Result<Root> {
    let proposal = writer.prepare_primary_index().await?;
    let root = writer.log.commit(&proposal).await?;
    assert!(root.primary_index_bytes() > 0);
    Ok(root)
}

async fn compare(view: &LazySnapshot, oracle: &RoutedSnapshot) -> Result<()> {
    assert_eq!(view.root(), oracle.root());
    let expected = KEYS.map(|id| oracle.get(id).cloned());
    assert_eq!(view.get_many(&KEYS).await?, expected);
    for (id, row) in KEYS.into_iter().zip(expected) {
        assert_eq!(view.get(id).await?, row);
    }
    Ok(())
}

#[tokio::test]
async fn indexed_runs_follow_the_original_cut_through_switches_and_replacement() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = compacted(&client(&objects)).await?;
    let log = &writer.log;
    let old = writer.lazy_snapshot(29, Current).await?;
    let original = writer.snapshot(29, Current).await?;
    assert_eq!(old.root().primary_index_bytes(), 0);
    let indexed = publish(&writer).await?;
    let size = indexed.primary_index_bytes();
    let first = LazySnapshot::open(client(&objects), NS, 29, Current).await?;
    let frozen = writer.snapshot(29, Current).await?;
    assert!(frozen.get(EXPIRES).is_some());
    assert!(frozen.get(RIGHT).is_none());
    let expired = writer.lazy_snapshot(30, Current).await?;
    assert_eq!(expired.get(EXPIRES).await?, None);
    compare(&expired, &writer.snapshot(30, Current).await?).await?;

    log.switch(TopologyChange::Merge { left: 2, right: 3 })
        .await?;
    writer
        .write(&[delete(LEFT), upsert(RIGHT), upsert(B)], 40)
        .await?;
    log.switch(TopologyChange::Split {
        parent: 4,
        at: 1 << 63,
    })
    .await?;
    let after = writer.lazy_snapshot(40, Current).await?;
    assert_eq!(after.root().primary_index_bytes(), size);
    compare(&after, &writer.snapshot(40, Current).await?).await?;
    assert_eq!(after.get(LEFT).await?, None);
    assert!(after.get(RIGHT).await?.is_some());

    writer
        .write(&[upsert(LEFT), delete(RIGHT), upsert(RIGHT)], 50)
        .await?;
    let tail = writer.lazy_snapshot(50, Current).await?;
    assert_eq!(tail.root().primary_index_bytes(), size);
    let current = writer.snapshot(50, Current).await?;
    compare(&tail, &current).await?;
    // Even a point lookup in stream 5 must validate its sibling in stream 6.
    writer
        .store
        .fault_injector()
        .add_rule(FaultRule::once(ReadGet, FaultAction::NotFound).with_key_contains("/streams/6/"));
    assert!(matches!(
        tail.get(LEFT).await,
        Err(KallimaError::CorruptArtifact(_))
    ));

    let replaced = log
        .commit(&log.prepare_compaction(2, 1 << 20).await?)
        .await?;
    assert_eq!(replaced.primary_index_bytes(), 0);
    compare(
        &writer.lazy_snapshot(50, Current).await?,
        &writer.snapshot(50, Current).await?,
    )
    .await?;
    publish(&writer).await?;
    compare(
        &writer.lazy_snapshot(50, Current).await?,
        &writer.snapshot(50, Current).await?,
    )
    .await?;
    compare(&tail, &current).await?;
    compare(&first, &frozen).await?;
    compare(&old, &original).await?;
    Ok(())
}

#[tokio::test]
async fn published_worker_runs_use_global_locations_and_local_sequences() -> TestResult {
    let writer = compacted(&client(&Arc::new(InMemory::new()))).await?;
    let log = &writer.log;
    publish(&writer).await?;
    writer.write(&[upsert(B)], 40).await?;
    let ticket = log.begin_build(vec!["m".into()], 1, 1 << 20).await?;
    for part in [1, 0] {
        let output = log.build_part(&ticket, part).await?;
        let partial = log.accept_part(&ticket, output).await?;
        assert!(partial.primary_index_bytes() > 0);
    }
    let next = log.publish_build(&ticket).await?;
    assert_eq!(next.primary_index_bytes(), 0);
    assert_eq!(next.run_count(), 5);
    publish(&writer).await?;
    let view = writer.lazy_snapshot(40, Current).await?;
    compare(&view, &writer.snapshot(40, Current).await?).await?;
    Ok(())
}

#[tokio::test]
async fn indexed_misses_check_exact_keys_and_damaged_pages_fail_closed() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = compacted(&store).await?;
    publish(&writer).await?;
    let view = writer.lazy_snapshot(25, Current).await?;
    let filter = |id: &str| crc32fast::hash(id.as_bytes()) & 0x07ff_07ff;
    assert_eq!(filter(A), filter(B));
    let before = store.metrics().range_gets;
    store
        .fault_injector()
        .add_rule(FaultRule::once(ReadGet, FaultAction::NotFound).with_key_contains("/runs/"));
    assert_eq!(view.get(B).await?, None);
    assert_eq!(store.metrics().range_gets - before, 3);
    assert_eq!(store.fault_injector().fired_count(ReadGet), 0);
    assert!(matches!(
        view.get(A).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(store.fault_injector().fired_count(ReadGet), 1);
    for skip in 0..3 {
        let damage = FaultAction::FlipBitRead {
            byte_offset: 0,
            bit_mask: 1,
        };
        store.fault_injector().add_rule(
            FaultRule::once(ReadRange, damage)
                .with_key_contains("/points/")
                .with_skip_hits(skip),
        );
        assert!(matches!(
            view.get_many(&[B, A]).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    assert_eq!(store.fault_injector().fired_count(ReadRange), 3);
    compare(&view, &writer.snapshot(25, Current).await?).await?;
    let key = store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .into_iter()
        .find(|k| k.as_ref().ends_with(".kpi"))
        .ok_or("missing index")?;
    store.delete_key(&key).await?;
    for id in [A, B, "outside"] {
        assert!(view.get(id).await.is_err());
    }
    Ok(())
}
