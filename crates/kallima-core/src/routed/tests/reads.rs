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

#[tokio::test]
async fn named_cursor_keeps_its_clock_after_checkpoint_until_the_pin_is_released() -> TestResult {
    use crate::storage::root_chain::Protection;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = seeded(&store).await?;
    writer.write(&[expire(RIGHT, 1)], 110).await?;
    let old = writer.snapshot(1109, Current).await?;
    let expected = old.get(RIGHT).ok_or("missing second row")?.clone();
    assert_eq!(expected.expires_at_ms, Some(1110));
    let ordinary = old.page(1)?.next.ok_or("missing ordinary cursor")?;
    writer.pin_snapshot("saved", &old).await?;
    let pinned = writer.pinned_snapshot("saved", Current).await?;
    let token = pinned.page(1)?.next.ok_or("missing named cursor")?;
    assert_ne!(ordinary, token);

    writer
        .write(&[put("new", WriteCondition::None)], 1110)
        .await?;
    let current = writer.snapshot(1110, Current).await?;
    assert!(current.get(RIGHT).is_none() && current.get("new").is_some());
    let dir = Directory::open(
        store.clone(),
        NS,
        writer.log.generation(),
        current.root().directory().clone(),
    )
    .await?;
    let checkpoint = writer.log.prepare(Some(current.root()), &dir, true)?;
    let tip = writer.log.commit(&checkpoint).await?;
    assert!(tip.checkpoint_epoch() > old.root().epoch());

    let key = format!("manifests/{:012}.json", old.root().epoch());
    let plan = writer.log.plan_gc(i64::MAX, 0).await?;
    assert!(plan.candidates().count() > 0);
    assert!(!plan.candidates().any(|path| path == key));
    writer.log.quarantine(&plan).await?;
    assert_eq!(writer.log.sweep().await?, plan.candidates().count());

    // Identical root and clock, but an ordinary continuation does not acquire
    // authority just because someone else retained its physical dependencies.
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert!(matches!(
        cold.resume(&ordinary, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    let restored = cold.pinned_snapshot("saved", Current).await?;
    assert_eq!(restored.eval_ts_ms(), 1109);
    assert_eq!(restored.root(), old.root());
    assert_eq!(restored.page(10)?.documents, old.page(10)?.documents);
    let end = RoutedWriter::resume_in(client(&objects), NS, &token, 1).await?;
    assert_eq!(end.documents, [expected]);
    assert!(end.next.is_none());

    cold.unpin_snapshot("saved").await?;
    let path = store.manifest_epoch_key(NS, old.root().epoch());
    assert!(store.exists(&path).await?);
    assert!(matches!(
        cold.resume(&token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        cold.log
            .protect("late", old.root().epoch(), Protection::Restore)
            .await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    let free = cold.log.plan_gc(i64::MAX, 0).await?;
    assert!(free.candidates().any(|path| path == key));
    cold.log.quarantine(&free).await?;
    assert_eq!(cold.log.sweep().await?, free.candidates().count());
    assert!(!store.exists(&path).await?);
    assert!(matches!(
        cold.pin_snapshot("again", &old).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        RoutedWriter::resume_in(client(&objects), NS, &token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    Ok(())
}

#[tokio::test]
async fn old_gc_plans_and_pending_deletes_are_fenced_by_namespace_recreation() -> TestResult {
    for quarantined in [false, true] {
        let objects = Arc::new(InMemory::new());
        let store = client(&objects);
        let old = seeded(&store).await?;
        let view = old.snapshot(100, Current).await?;
        let dir = Directory::open(
            store.clone(),
            NS,
            old.log.generation(),
            view.root().directory().clone(),
        )
        .await?;
        let proposal = old.log.prepare(Some(view.root()), &dir, true)?;
        old.log.commit(&proposal).await?;
        let plan = old.log.plan_gc(i64::MAX, 0).await?;
        assert!(plan
            .candidates()
            .any(|p| p == "manifests/000000000001.json"));
        if quarantined {
            old.log.quarantine(&plan).await?;
        }

        // The v3 entry point must still reject an unknown v4 layout. Exercise
        // its generation-fenced retirement primitive after v4 verification.
        assert!(matches!(
            store.purge_namespace_objects(NS).await,
            Err(KallimaError::UnsupportedManifest(_))
        ));
        assert!(store.retire_namespace(NS, old.log.generation()).await? > 0);
        let fresh_store = client(&objects);
        let fresh = seeded(&fresh_store).await?;
        assert_ne!(fresh.log.generation(), old.log.generation());
        fresh
            .write(&[put("fresh", WriteCondition::None)], 200)
            .await?;
        let before = fresh.replay().await?;
        let metrics = store.metrics();
        let new_metrics = fresh_store.metrics();
        assert!(old.log.plan_gc(i64::MAX, 0).await.is_err());
        assert!(old.log.quarantine(&plan).await.is_err());
        assert!(fresh.log.quarantine(&plan).await.is_err());
        assert!(old.log.sweep().await.is_err());
        for (a, b) in [
            (metrics, store.metrics()),
            (new_metrics, fresh_store.metrics()),
        ] {
            assert_eq!((a.puts, a.deletes), (b.puts, b.deletes));
        }
        let cold = RoutedWriter::open(client(&objects), NS).await?;
        assert_eq!(cold.replay().await?, before);
    }
    Ok(())
}
