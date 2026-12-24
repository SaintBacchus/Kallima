use super::*;
use crate::{PatchDoc, PatchTtl, ValidityScope::*};

async fn seeded(store: &Arc<StorageClient>) -> Result<RoutedWriter> {
    let writer = start(store).await?;
    writer
        .write(
            &[
                put(LEFT, WriteCondition::None),
                put(RIGHT, WriteCondition::None),
            ],
            100,
        )
        .await?;
    Ok(writer)
}

fn expire(id: &str, secs: u64) -> Change {
    Change {
        condition: WriteCondition::None,
        op: WalOp::Patch {
            patch: PatchDoc {
                id: id.into(),
                ttl: PatchTtl::SetSecs(secs),
                ..Default::default()
            },
        },
    }
}

#[tokio::test]
async fn pinned_prefix_survives_new_appends_but_not_retirement() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = seeded(&store).await?;
    let view = writer.snapshot(100, Current).await?;
    assert_eq!(
        view.root().stream_heads(),
        &BTreeMap::from([(2, 1), (3, 1)])
    );
    assert_eq!(view.count(), 2);
    assert_eq!(view.eval_ts_ms(), 100);
    let reads = store.metrics().gets;
    assert!(view.page(0)?.documents.is_empty());
    assert!(view.page(2)?.next.is_none());
    let first = view.page(1)?;
    let token = first.next.ok_or("expected another page")?;
    assert_eq!(first.documents[0].id, LEFT);
    assert_eq!(store.metrics().gets, reads);
    writer.write(&[expire(RIGHT, 0)], 101).await?;
    let fresh = writer.snapshot(101, Current).await?;
    assert_eq!(
        fresh.root().stream_heads(),
        &BTreeMap::from([(2, 1), (3, 2)])
    );
    assert_eq!(fresh.count(), 1);
    assert!(fresh.get(RIGHT).is_none());
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let last = cold.resume(&token, usize::MAX).await?;
    assert_eq!(
        last.documents,
        vec![view.get(RIGHT).ok_or("lost pinned row")?.clone()]
    );
    assert!(last.next.is_none());
    let dir = Directory::open(
        store.clone(),
        NS,
        writer.log.generation(),
        fresh.root().directory().clone(),
    )
    .await?;
    let p = writer.log.prepare(Some(fresh.root()), &dir, true)?;
    writer.log.commit(&p).await?;
    // The old object still physically exists, but it is no longer evidence.
    assert!(matches!(
        cold.resume(&token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert_eq!(view.count(), 2);
    Ok(())
}

#[tokio::test]
async fn ttl_does_not_follow_local_version_bumps_or_resurrect_replaced_ids() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store).await?;
    writer
        .write(&[expire(LEFT, 0), expire(RIGHT, 1)], 100)
        .await?;
    let view = writer.snapshot(100, All).await?;
    assert!(view.get(LEFT).is_none());
    assert_eq!(
        view.get(RIGHT).ok_or("premature expiry")?.expires_at_ms,
        Some(1100)
    );
    assert_eq!(writer.snapshot(1100, AtMs(10)).await?.count(), 0);
    writer.write(&[expire(RIGHT, 1)], 95).await?;
    let (root, rows) = writer.replay().await?;
    assert_eq!(root.wal_seq(), 3);
    assert_eq!(rows[RIGHT].expires_at_ms, Some(1095));
    assert_eq!(rows[RIGHT].updated_at_ms, 102);
    assert_eq!(writer.snapshot(1095, All).await?.count(), 0);
    Ok(())
}

#[tokio::test]
async fn missing_active_parts_are_not_cursor_expiry_or_partial_results() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store).await?;
    let token = writer
        .snapshot(100, Current)
        .await?
        .page(1)?
        .next
        .ok_or("no token")?;
    store.fault_injector().add_rule(
        FaultRule::repeat(FailpointKind::ReadGet, 2, FaultAction::NotFound)
            .with_key_contains("/streams/3/"),
    );
    assert!(matches!(
        writer.resume(&token, 1).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert!(matches!(
        writer.snapshot(100, Current).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(writer.resume(&token, 1).await?.documents.len(), 1);
    Ok(())
}

#[tokio::test]
async fn cursor_rejects_corruption_and_same_name_in_a_new_generation() -> TestResult {
    let first = seeded(&client(&Arc::new(InMemory::new()))).await?;
    let token = first
        .snapshot(100, Current)
        .await?
        .page(1)?
        .next
        .ok_or("no token")?;
    assert!(matches!(
        first.resume(&format!("{token} "), 1).await,
        Err(KallimaError::InvalidArgument(_))
    ));
    let empty = client(&Arc::new(InMemory::new()));
    assert!(matches!(
        RoutedWriter::resume_in(empty.clone(), NS, &token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert_eq!(empty.metrics().puts, 0);
    // The new owner can legitimately use a different layout.
    empty.ensure_generation(NS).await?;
    empty
        .put_create(&empty.wal_key(NS, 1), Bytes::from_static(b"v3"))
        .await?;
    assert!(matches!(
        RoutedWriter::resume_in(empty, NS, &token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    let other_store = client(&Arc::new(InMemory::new()));
    let second = seeded(&other_store).await?;
    let before = other_store.metrics();
    assert!(matches!(
        second.resume(&token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert_eq!(other_store.metrics().gets, before.gets);
    Ok(())
}
