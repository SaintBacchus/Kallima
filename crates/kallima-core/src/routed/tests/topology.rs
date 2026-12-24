//! Force both orderings at the numbered root slot with independent clients.
use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::{PatchDoc, PatchTtl, ValidityScope::Current};
use std::future::{poll_fn, Future};
use std::task::Poll;

const SPLIT: TopologyChange = TopologyChange::Split {
    parent: 1,
    at: 1 << 63,
};
const MERGE: TopologyChange = TopologyChange::Merge { left: 2, right: 3 };

async fn single(objects: &Arc<InMemory>) -> Result<(RoutedWriter, RootLog)> {
    let store = client(objects);
    let log = RootLog::bind(store.clone(), NS).await?;
    let dir = Directory::single(store, NS, log.generation()).await?;
    log.commit(&log.prepare(None, &dir, false)?).await?;
    Ok((RoutedWriter::open(client(objects), NS).await?, log))
}

#[tokio::test]
async fn split_fences_prepared_writes_and_pinned_parent_survives_merge_and_gc() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let (writer, log) = single(&objects).await?;
    let seed = [
        put(LEFT, WriteCondition::None),
        put(RIGHT, WriteCondition::None),
    ];
    writer.write(&seed, 100).await?;
    let original = writer.snapshot(100, Current).await?;
    let parent = writer.pin_snapshot("before", &original).await?;
    let edits = [
        Change {
            op: WalOp::Patch {
                patch: PatchDoc {
                    id: LEFT.into(),
                    text: Some("replacement".into()),
                    ttl: PatchTtl::SetSecs(1),
                    ..Default::default()
                },
            },
            condition: left_at(100),
        },
        Change {
            op: WalOp::Delete { id: RIGHT.into() },
            condition: WriteCondition::None,
        },
    ];
    let stale = writer.prepare(&edits, 200).await?;
    let split = log.switch(SPLIT).await?;
    assert_eq!((split.epoch(), split.wal_seq()), (parent.epoch() + 1, 1));
    assert!(matches!(
        writer.commit(&stale).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let untouched = writer.snapshot(200, Current).await?;
    assert_eq!(untouched.page(10)?.documents, original.page(10)?.documents);
    assert_eq!(
        (
            untouched.directory.route(LEFT),
            untouched.directory.route(RIGHT)
        ),
        (2, 3)
    );

    assert_eq!(writer.write(&edits, 200).await?.wal_seq, 2);
    let (before, expected) = writer.replay().await?;
    assert_eq!(
        before.stream_heads(),
        &BTreeMap::from([(1, 1), (2, 1), (3, 1)])
    );
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[LEFT].text.as_deref(), Some("replacement"));
    assert_eq!(expected[LEFT].vector, Some(vec![1.0, 0.0]));
    assert_eq!(expected[LEFT].expires_at_ms, Some(1_200));
    let merged = log.switch(MERGE).await?;
    assert_eq!((merged.epoch(), merged.wal_seq()), (before.epoch() + 1, 2));
    assert_eq!(merged.stream_heads(), before.stream_heads());
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?, (merged, expected));
    let current = cold.snapshot(1_199, Current).await?;
    assert_eq!(current.directory.route(LEFT), 4);
    assert_eq!(current.directory.route(RIGHT), 4);
    assert_eq!(current.count(), 1);
    assert_eq!(cold.snapshot(1_200, Current).await?.count(), 0);

    // The abandoned parent fragment is collectible. The committed one and
    // the pre-split pin must remain readable without the retired root chain.
    let checkpoint = log.prepare(Some(current.root()), &current.directory, true)?;
    log.commit(&checkpoint).await?;
    let gc = log.plan_gc(i64::MAX, 0).await?;
    assert!(!gc.candidates().any(|key| key.starts_with("routing/")));
    assert_eq!(
        gc.candidates()
            .filter(|k| k.starts_with("streams/1/"))
            .count(),
        1
    );
    log.quarantine(&gc).await?;
    assert_eq!(log.sweep().await?, gc.candidates().count());
    let reopened = RoutedWriter::open(client(&objects), NS).await?;
    let pinned = reopened.pinned_snapshot("before", Current).await?;
    assert_eq!(pinned.root(), original.root());
    assert_eq!(pinned.page(10)?.documents, original.page(10)?.documents);
    assert_eq!(reopened.snapshot(1_200, Current).await?.count(), 0);
    Ok(())
}

#[tokio::test]
async fn merge_preserves_a_winning_cross_partition_revision_and_its_receipt() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let (writer, log) = single(&objects).await?;
    writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
    log.switch(SPLIT).await?;
    let controller = client(&objects);
    let merger = RootLog::bind(controller.clone(), NS).await?;
    let point = FailpointKind::ManifestCas;
    controller
        .fault_injector()
        .add_rule(FaultRule::once(point, FaultAction::SlowTailMs(10)));
    let change = merger.switch(MERGE);
    tokio::pin!(change);
    // Stop polling the future at CAS. The ordering does not depend on how
    // long the write below takes or on the runtime's scheduling policy.
    poll_fn(|cx| {
        assert!(change.as_mut().poll(cx).is_pending());
        if controller.fault_injector().fired_count(point) == 1 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    let revise = [Change {
        op: WalOp::Supersede {
            old_id: LEFT.into(),
            new_document: Document {
                id: RIGHT.into(),
                vector: Some(vec![0.0, 1.0]),
                ..Default::default()
            },
            effective_at_ms: 15,
            idempotency_key: Some("move".into()),
        },
        condition: left_at(10),
    }];
    let receipt = writer.write(&revise, 20).await?;
    let (winner, rows) = writer.replay().await?;
    assert_eq!(receipt.wal_seq, 2);
    assert_eq!(rows[LEFT].superseded_by.as_deref(), Some(RIGHT));
    assert_eq!(rows[RIGHT].valid_from_ms, Some(15));
    let merged = change.await?;
    assert_eq!((merged.epoch(), merged.wal_seq()), (winner.epoch() + 1, 2));
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let retry = cold.write(&revise, 30).await?;
    let mut expected = receipt.revisions;
    assert_eq!(expected.len(), 1);
    assert!(!expected[0].deduplicated);
    expected[0].deduplicated = true;
    assert_eq!(retry.revisions, expected);
    assert_eq!(cold.replay().await?, (merged, rows));
    assert_eq!(
        cold.write(&[put("after", WriteCondition::None)], 40)
            .await?
            .wal_seq,
        3
    );
    let (after, _) = writer.replay().await?;
    assert_eq!(after.stream_heads().get(&4), Some(&1));
    Ok(())
}
