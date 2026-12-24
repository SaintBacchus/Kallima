//! A run upload is staging. Only one numbered root can replace the whole
//! journal cut, and old roots keep their own physical inputs until released.
use super::*;
use crate::storage::root_chain::{Isolation, TopologyChange, Upgrade};
use crate::storage::wal::append_wal_conditional;
use crate::{PatchDoc, ValidityScope::Current};

const MAX_BYTES: u64 = 1 << 20;

fn delete(id: &str) -> Change {
    Change {
        op: WalOp::Delete { id: id.into() },
        condition: WriteCondition::None,
    }
}

fn replace(text: &str, condition: WriteCondition) -> Change {
    Change {
        op: WalOp::Patch {
            patch: PatchDoc {
                id: LEFT.into(),
                text: Some(text.into()),
                ..Default::default()
            },
        },
        condition,
    }
}

async fn checkpoint(writer: &RoutedWriter) -> Result<()> {
    let view = writer.snapshot(100, Current).await?;
    let proposal = writer
        .log
        .prepare(Some(view.root()), &view.directory, true)?;
    let next = writer.log.commit(&proposal).await?;
    assert_eq!(next.checkpoint_epoch(), view.root().epoch());
    Ok(())
}

#[tokio::test]
async fn partial_runs_cannot_retire_a_parent_or_split_a_committed_batch() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let mut log = RootLog::bind(store.clone(), NS).await?;
    log.enable_incremental_validation();
    let single = Directory::single(store.clone(), NS, log.generation()).await?;
    log.commit(&log.prepare(None, &single, false)?).await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let initial = [LEFT, RIGHT, "anchor"].map(|id| put(id, WriteCondition::None));
    writer.write(&initial, 10).await?;
    log.switch(TopologyChange::Split {
        parent: 1,
        at: 1 << 63,
    })
    .await?;
    let batch = [
        replace("first", left_at(10)),
        delete(RIGHT),
        put("fresh", WriteCondition::None),
        replace("final", WriteCondition::None),
    ];
    assert_eq!(writer.write(&batch, 20).await?.wal_seq, 2);
    // Remove the historical roots as an independent reason to retain the
    // input WAL. The current cut alone must protect both child fragments.
    checkpoint(&writer).await?;
    let before = writer.replay().await?;
    assert_eq!((before.0.compacted_seq(), before.0.run_count()), (0, 0));
    assert_eq!(
        before.0.stream_heads(),
        &BTreeMap::from([(1, 1), (2, 1), (3, 1)])
    );
    assert_eq!(before.1.len(), 3);
    assert_eq!(before.1[LEFT].text.as_deref(), Some("final"));
    assert_eq!(before.1[LEFT].named_vectors["alt"], [0.5, 0.5]);
    assert!(!before.1.contains_key(RIGHT));

    let fault = FailpointKind::RunPut;
    store.fault_injector().add_rule(
        FaultRule::once(fault, FaultAction::StorageError("second run".into())).with_skip_hits(1),
    );
    assert!(log.prepare_compaction(1, MAX_BYTES).await.is_err());
    assert_eq!(store.fault_injector().fired_count(fault), 1);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?, before);
    let orphan = log.plan_gc(i64::MAX, 0).await?;
    assert!(orphan
        .candidates()
        .any(|k| k.starts_with("runs/") && k.ends_with(".krun")));
    assert!(!orphan.candidates().any(|k| k.starts_with("streams/")));
    log.quarantine(&orphan).await?;
    assert_eq!(log.sweep().await?, orphan.candidates().count());

    let journal = cold.snapshot(30, Current).await?;
    let base = cold.pin_snapshot("journal", &journal).await?;
    let retry = log.prepare_compaction(1, MAX_BYTES).await?;
    assert_eq!(writer.replay().await?.0, base);
    let first = log.commit(&retry).await?;
    assert_eq!((first.compacted_seq(), first.wal_seq()), (2, 2));
    // Three current rows and one tombstone, despite two edits to LEFT.
    assert_eq!(first.run_count(), 4);
    assert_eq!(first.stream_heads(), before.0.stream_heads());
    assert_eq!(writer.replay().await?.1, before.1);
    let packed = writer.snapshot(30, Current).await?;
    writer.pin_snapshot("packed", &packed).await?;

    log.switch(TopologyChange::Merge { left: 2, right: 3 })
        .await?;
    let next = [
        put(RIGHT, WriteCondition::None),
        replace("merged", left_at(before.1[LEFT].updated_at_ms)),
        delete("anchor"),
    ];
    assert_eq!(cold.write(&next, 40).await?.wal_seq, 3);
    let (tail, expected) = writer.replay().await?;
    assert_eq!(tail.compacted_seq(), 2);
    assert_eq!(tail.stream_heads().get(&4), Some(&1));
    assert_eq!(expected[LEFT].text.as_deref(), Some("merged"));
    assert_eq!(expected[RIGHT].created_at_ms, 40);
    assert!(!expected.contains_key("anchor"));
    assert_eq!(expected["fresh"], before.1["fresh"]);
    let second = log
        .commit(&log.prepare_compaction(2, MAX_BYTES).await?)
        .await?;
    assert_eq!(
        (second.compacted_seq(), second.wal_seq(), second.run_count()),
        (3, 3, 2)
    );
    assert_eq!(cold.replay().await?, (second, expected.clone()));

    checkpoint(&cold).await?;
    let held = log.plan_gc(i64::MAX, 0).await?;
    let wals: Vec<_> = held
        .candidates()
        .filter(|k| k.starts_with("streams/"))
        .collect();
    assert_eq!(wals.len(), 1);
    assert!(wals[0].starts_with("streams/4/"));
    assert!(!held.candidates().any(|k| k.starts_with("runs/")));
    log.quarantine(&held).await?;
    assert_eq!(log.sweep().await?, held.candidates().count());
    let reopened = RoutedWriter::open(client(&objects), NS).await?;
    for (name, original) in [("journal", &journal), ("packed", &packed)] {
        let pinned = reopened.pinned_snapshot(name, Current).await?;
        assert_eq!(pinned.root(), original.root());
        assert_eq!(pinned.page(10)?.documents, original.page(10)?.documents);
    }
    reopened.unpin_snapshot("journal").await?;
    let free = log.plan_gc(i64::MAX, 0).await?;
    for stream in 1..=3 {
        let prefix = format!("streams/{stream}/");
        assert_eq!(
            free.candidates().filter(|k| k.starts_with(&prefix)).count(),
            1
        );
    }
    assert!(!free.candidates().any(|k| k.starts_with("runs/")));
    log.quarantine(&free).await?;
    assert_eq!(log.sweep().await?, free.candidates().count());
    assert_eq!(
        reopened.pinned_snapshot("packed", Current).await?.root(),
        &first
    );
    reopened.unpin_snapshot("packed").await?;
    let old_runs = log.plan_gc(i64::MAX, 0).await?;
    assert_eq!(
        old_runs
            .candidates()
            .filter(|k| k.starts_with("runs/"))
            .count(),
        first.run_count()
    );
    log.quarantine(&old_runs).await?;
    assert_eq!(log.sweep().await?, old_runs.candidates().count());
    assert!(!store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .iter()
        .any(|p| p.as_ref().contains("/streams/")));
    let final_reader = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(final_reader.replay().await?.1, expected);
    Ok(())
}

#[tokio::test]
async fn compaction_races_a_write_and_recovers_the_exact_published_bytes() -> TestResult {
    for compact_wins in [false, true] {
        let objects = Arc::new(InMemory::new());
        let writer = start(&client(&objects)).await?;
        writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
        let store = client(&objects);
        let log = RootLog::bind(store.clone(), NS).await?;
        let compact = log.prepare_compaction(1, MAX_BYTES).await?;
        let edits = [put(RIGHT, left_at(10))];
        let staged = writer.prepare(&edits, 20).await?;
        if compact_wins {
            let point = FailpointKind::ManifestCasResponse;
            store.fault_injector().add_rule(FaultRule::once(
                point,
                FaultAction::StorageError("lost run publication response".into()),
            ));
            // Also lose the first read-back of slot 3. Only durable proposal
            // bytes, never a new upload, should be needed to resolve it.
            store.fault_injector().add_rule(
                FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
                    .with_key_contains("manifests/000000000003.json"),
            );
            assert!(matches!(
                log.commit(&compact).await,
                Err(KallimaError::CommitUnknown(_))
            ));
            assert_eq!(store.fault_injector().fired_count(point), 1);
            let fresh = client(&objects);
            let cold = RootLog::bind(fresh.clone(), NS).await?;
            let puts = fresh.metrics().puts;
            let winner = cold.recover(compact.bytes()).await?;
            assert_eq!(
                (winner.epoch(), winner.compacted_seq(), winner.wal_seq()),
                (3, 1, 1)
            );
            assert_eq!(cold.commit(&compact).await?, winner);
            assert_eq!(fresh.metrics().puts, puts);
            assert!(matches!(
                writer.commit(&staged).await,
                Err(KallimaError::PreconditionFailed(_))
            ));
            assert_eq!(writer.write(&edits, 20).await?.wal_seq, 2);
        } else {
            assert_eq!(writer.commit(&staged).await?.wal_seq, 2);
            assert!(matches!(
                log.commit(&compact).await,
                Err(KallimaError::PreconditionFailed(_))
            ));
            let (root, _) = writer.replay().await?;
            assert_eq!(
                (root.compacted_seq(), root.wal_seq(), root.run_count()),
                (0, 2, 0)
            );
            let gc = log.plan_gc(i64::MAX, 0).await?;
            assert!(gc.candidates().any(|k| k.starts_with("runs/")));
            assert!(!gc.candidates().any(|k| k.starts_with("streams/")));
        }
        let reader = RoutedWriter::open(client(&objects), NS).await?;
        let (root, docs) = reader.replay().await?;
        assert_eq!(root.wal_seq(), 2);
        assert_eq!(
            (
                docs.len(),
                docs[LEFT].updated_at_ms,
                docs[RIGHT].updated_at_ms
            ),
            (2, 10, 20)
        );
        let retry = log.prepare_compaction(1, MAX_BYTES).await?;
        let tip = log.commit(&retry).await?;
        assert_eq!((tip.compacted_seq(), tip.wal_seq()), (2, 2));
        assert_eq!(reader.replay().await?, (tip, docs));
    }
    Ok(())
}

#[tokio::test]
async fn repeated_compaction_does_not_resurrect_a_sealed_v3_row() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    store.ensure_generation(NS).await?;
    let legacy = WalBatch {
        seq: 1,
        written_at_ms: 10,
        ops: [LEFT, RIGHT, "untouched"]
            .map(|id| put(id, WriteCondition::None).op)
            .to_vec(),
    };
    append_wal_conditional(&store, NS, &legacy).await?;
    let plan = Upgrade::begin(
        store.clone(),
        NS,
        Isolation {
            legacy_clients_fenced: true,
            maintenance_drained: true,
        },
    )
    .await?;
    assert_eq!(plan.seal().await?, 2);
    let base = plan.finish().await?;
    assert_eq!(
        (base.compacted_seq(), base.wal_seq(), base.run_count()),
        (1, 1, 0)
    );
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let original = writer.replay().await?.1;
    let edits = [delete(RIGHT), replace("changed", WriteCondition::None)];
    assert_eq!(writer.write(&edits, 20).await?.wal_seq, 2);
    for seq in 2..=3 {
        if seq == 3 {
            writer
                .write(&[put("another", WriteCondition::None)], 30)
                .await?;
        }
        let expected = writer.replay().await?.1;
        assert!(!expected.contains_key(RIGHT));
        assert_eq!(expected["untouched"], original["untouched"]);
        assert_eq!(expected[LEFT].text.as_deref(), Some("changed"));
        let proposal = writer.log.prepare_compaction(1, MAX_BYTES).await?;
        let root = writer.log.commit(&proposal).await?;
        assert_eq!((root.compacted_seq(), root.wal_seq()), (seq, seq));
        checkpoint(&writer).await?;
        let gc = writer.log.plan_gc(i64::MAX, 0).await?;
        assert!(!gc.candidates().any(|k| k.starts_with("wal/")));
        writer.log.quarantine(&gc).await?;
        assert_eq!(writer.log.sweep().await?, gc.candidates().count());
        let reader = RoutedWriter::open(client(&objects), NS).await?;
        assert_eq!(reader.replay().await?.1, expected);
    }
    Ok(())
}

#[tokio::test]
async fn byte_limit_rotates_runs_and_a_missing_upload_prevents_publication() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = start(&store).await?;
    // Equal-size IDs and materialized ops make the exact two-row byte boundary deterministic.
    // Nine initial spill files also exercise an intermediate eight-way merge.
    let changes: Vec<_> = (0..18)
        .rev()
        .map(|i| put(&format!("row-{i:02}"), WriteCondition::None))
        .collect();
    writer.write(&changes, 10).await?;
    let before = writer.replay().await?;
    let bytes = serde_json::to_vec(&WalOp::Upsert {
        document: before.1["row-00"].clone(),
    })?
    .len() as u64;
    let log = &writer.log;
    for (rows, limit) in [(0, bytes), (64, 0), (64, bytes - 1), (64, u64::MAX)] {
        assert!(log.prepare_compaction(rows, limit).await.is_err());
    }
    assert_eq!(writer.replay().await?, before);
    let proposal = log.prepare_compaction(64, 2 * bytes).await?;
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains("/runs/")
            .with_skip_hits(1),
    );
    assert!(log.commit(&proposal).await.is_err());
    assert_eq!(
        store.fault_injector().fired_count(FailpointKind::ReadGet),
        1
    );
    assert_eq!(writer.replay().await?, before);
    let tip = log.commit(&proposal).await?;
    assert_eq!((tip.compacted_seq(), tip.run_count()), (1, 9));
    assert_eq!(writer.replay().await?, (tip.clone(), before.1));
    assert!(matches!(
        log.prepare_compaction(64, 2 * bytes).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    store.fault_injector().add_rule(
        FaultRule::once(
            FailpointKind::ReadGet,
            FaultAction::FlipBitRead {
                byte_offset: 9,
                bit_mask: 1,
            },
        )
        .with_key_contains("/runs/"),
    );
    assert!(writer.replay().await.is_err());
    assert_eq!(writer.replay().await?.0, tip);
    Ok(())
}
