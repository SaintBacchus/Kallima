//! Compare the touched-key path with full replay at the same WAL cut.
use super::*;
use crate::{PatchDoc, PatchTtl, ValidityScope};

async fn limited(objects: &Arc<InMemory>, limit: u64) -> Result<RoutedWriter> {
    let store = client(objects);
    start(&store).await?;
    let quota = NamespaceQuota {
        max_docs: Some(limit),
        ..Default::default()
    };
    RoutedWriter::open_with(store, NS, quota, None).await
}

async fn compact(writer: &RoutedWriter) -> Result<()> {
    let log = &writer.log;
    log.commit(&log.prepare_compaction(1, 1 << 20).await?)
        .await?;
    log.commit(&writer.prepare_primary_index().await?).await?;
    Ok(())
}

fn expires(id: &str, at: i64) -> Change {
    Change {
        op: WalOp::Upsert {
            document: Document {
                id: id.into(),
                expires_at_ms: Some(at),
                ..Default::default()
            },
        },
        condition: WriteCondition::None,
    }
}

fn patch(id: &str, ttl: PatchTtl, condition: WriteCondition) -> Change {
    Change {
        op: WalOp::Patch {
            patch: PatchDoc {
                id: id.into(),
                text: Some(format!("edited {id}")),
                ttl,
                ..Default::default()
            },
        },
        condition,
    }
}

fn delete(id: &str) -> Change {
    Change {
        op: WalOp::Delete { id: id.into() },
        condition: WriteCondition::None,
    }
}

// The probe touches no existing document. Its count depends entirely on
// untouched rows, including versions that can reappear on clock rollback.
async fn full(writer: &RoutedWriter, now: i64, limit: u64) -> TestResult {
    let before = writer.replay().await?;
    let live = before.1.values().filter(|d| d.is_alive(now)).count() as u64;
    assert!(live >= limit);
    let puts = writer.store.metrics().puts;
    assert!(matches!(
        writer.write(&[put("probe", WriteCondition::None)], now).await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs", current, limit: actual, ..
        }) if current == live + 1 && actual == limit
    ));
    assert_eq!(writer.store.metrics().puts, puts);
    assert_eq!(writer.replay().await?, before);
    Ok(())
}

#[tokio::test]
async fn equal_expiries_survive_rollback_compaction_and_restart() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited(&objects, 2).await?;
    writer
        .write(&[expires(LEFT, 30), expires(RIGHT, 30)], 10)
        .await?;
    full(&writer, 29, 2).await?;
    let seq = writer
        .write(&[expires("a", 60), expires("b", 60)], 30)
        .await?;
    assert_eq!(seq.wal_seq, 2);
    compact(&writer).await?;

    // Reopen with default policy. The persisted quota and both members
    // of the old expiration bucket must survive a write at a later time.
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    full(&cold, 29, 2).await?;
    full(&cold, 30, 2).await?;
    let edit = [
        delete(LEFT),
        patch(RIGHT, PatchTtl::Clear, WriteCondition::None),
        patch("a", PatchTtl::Clear, WriteCondition::None),
        patch("b", PatchTtl::SetSecs(0), WriteCondition::None),
        put("replacement", WriteCondition::None),
    ];
    assert_eq!(cold.write(&edit, 40).await?.wal_seq, 3);
    let (_, docs) = cold.replay().await?;
    assert!(!docs.contains_key(LEFT));
    assert_eq!(docs[RIGHT].expires_at_ms, Some(30));
    assert_eq!(docs["a"].expires_at_ms, None);
    assert_eq!(docs["b"].expires_at_ms, Some(40));
    compact(&cold).await?;
    for now in [29, 30, 39, 40, 60, 1_000, 29] {
        full(&writer, now, 2).await?;
    }
    Ok(())
}

#[tokio::test]
async fn crossing_the_first_untracked_expiry_recounts_exactly_once_per_row() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited(&objects, 258).await?;
    // The summary tracks the earliest 256 distinct deadlines. Refill
    // every freed slot before crossing the first omitted one.
    let seed = (1..=258)
        .map(|t| expires(&format!("seed-{t}"), t))
        .collect::<Vec<_>>();
    writer.write(&seed, 0).await?;
    let refill = (1..=256)
        .map(|i| expires(&format!("new-{i}"), 500))
        .collect::<Vec<_>>();
    writer.write(&refill, 256).await?;
    full(&writer, 256, 258).await?;
    let log = &writer.log;
    log.commit(&log.prepare_compaction(512, 1 << 20).await?)
        .await?;
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    for (now, seq) in [(257, 3), (258, 4)] {
        let receipt = cold
            .write(&[expires(&format!("extra-{now}"), 500)], now)
            .await?;
        assert_eq!(receipt.wal_seq, seq);
        full(&cold, now, 258).await?;
    }
    full(&cold, 256, 258).await?;
    Ok(())
}

#[tokio::test]
async fn cross_partition_revision_observes_batch_order_and_unrelated_condition() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited(&objects, 3).await?;
    let initial = [LEFT, RIGHT, "guard"].map(|id| put(id, WriteCondition::None));
    writer.write(&initial, 10).await?;
    compact(&writer).await?;
    let at = |id: &str, time| WriteCondition::IfDocUpdatedAtEq {
        id: id.into(),
        expected_updated_at_ms: Some(time),
    };
    let revise = Change {
        op: WalOp::Supersede {
            old_id: LEFT.into(),
            new_document: Document {
                id: RIGHT.into(),
                expires_at_ms: Some(50),
                ..Default::default()
            },
            effective_at_ms: 20,
            idempotency_key: Some("replace-right".into()),
        },
        condition: left_at(11),
    };
    let changes = [
        patch(LEFT, PatchTtl::SetSecs(1), at("guard", 10)),
        revise.clone(),
        patch(RIGHT, PatchTtl::Clear, at(RIGHT, 12)),
    ];
    let before = writer.replay().await?;
    let puts = writer.store.metrics().puts;
    let mut rejected = changes.to_vec();
    rejected.push(put("extra", at("guard", 11)));
    assert!(matches!(
        writer.write(&rejected, 9).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(writer.store.metrics().puts, puts);
    assert_eq!(writer.replay().await?, before);

    let receipt = writer.write(&changes, 9).await?;
    assert_eq!((receipt.wal_seq, receipt.revisions.len()), (2, 1));
    assert!(!receipt.revisions[0].deduplicated);
    let (root, rows) = writer.replay().await?;
    assert_eq!(root.wal_seq(), 2);
    assert_eq!(rows["guard"], before.1["guard"]);
    assert_eq!(rows[LEFT].expires_at_ms, Some(1_011));
    assert_eq!(rows[LEFT].updated_at_ms, 12);
    assert_eq!(rows[LEFT].superseded_by.as_deref(), Some(RIGHT));
    assert_eq!(rows[LEFT].named_vectors, before.1[LEFT].named_vectors);
    assert_eq!(rows[RIGHT].updated_at_ms, 13);
    assert_eq!(rows[RIGHT].expires_at_ms, None);
    assert_eq!(rows[RIGHT].valid_from_ms, Some(20));
    assert_eq!(rows[RIGHT].text, Some(format!("edited {RIGHT}")));
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let retry = cold.write(&[revise], 100).await?;
    assert!(retry.revisions[0].deduplicated);
    assert_eq!(retry.wal_seq, 2);
    assert_eq!(cold.replay().await?, (root, rows));
    // Valid-until affects visibility but never frees a TTL quota slot.
    assert_eq!(cold.snapshot(100, ValidityScope::Current).await?.count(), 2);
    full(&cold, 1_010, 3).await?;
    assert_eq!(
        cold.write(&[put("extra", WriteCondition::None)], 1_011)
            .await?
            .wal_seq,
        3
    );
    Ok(())
}

#[tokio::test]
async fn losing_writer_rechecks_untouched_usage_and_condition_before_retry() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let first = limited(&objects, 2).await?;
    first.write(&[put(LEFT, WriteCondition::None)], 10).await?;
    compact(&first).await?;
    let second = RoutedWriter::open(client(&objects), NS).await?;
    let changes = [put("other", left_at(10))];
    let pending = second.prepare(&changes, 15).await?;
    first.write(&[put(RIGHT, left_at(10))], 15).await?;
    assert!(matches!(
        second.commit(&pending).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let winner = first.replay().await?;
    let puts = second.store.metrics().puts;
    assert!(matches!(
        second.write(&changes, 15).await,
        Err(KallimaError::QuotaExceeded {
            current: 3,
            limit: 2,
            ..
        })
    ));
    assert_eq!(second.store.metrics().puts, puts);
    assert_eq!(second.replay().await?, winner);

    let retry = [delete(RIGHT), put("other", left_at(10))];
    let stale = second.prepare(&retry, 16).await?;
    first.write(&[put(LEFT, left_at(10))], 16).await?;
    assert!(matches!(
        second.commit(&stale).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let winner = first.replay().await?;
    assert!(matches!(
        second.write(&retry, 16).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(second.replay().await?, winner);
    let final_batch = [delete(RIGHT), put("other", left_at(16))];
    assert_eq!(second.write(&final_batch, 17).await?.wal_seq, 4);
    let (head, rows) = first.replay().await?;
    assert_eq!((head.wal_seq(), rows.len()), (4, 2));
    assert!(!rows.contains_key(RIGHT));
    assert_eq!(rows["other"].updated_at_ms, 17);
    Ok(())
}
