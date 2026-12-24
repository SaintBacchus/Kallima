//! Compare the streamed order and visible document contents with full replay.
use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::ValidityScope::{All, AtMs, Current};

pub(super) async fn compare(view: &LazySnapshot, oracle: &RoutedSnapshot) -> Result<()> {
    assert_eq!(view.count().await?, oracle.count());
    let mut expected = oracle.iter();
    view.scan(|row| {
        assert_eq!(expected.next(), Some(row));
        Ok(())
    })
    .await?;
    assert!(expected.next().is_none());
    Ok(())
}

fn upsert(id: &str) -> Change {
    put(id, WriteCondition::None)
}

fn delete(id: &str) -> Change {
    Change {
        op: WalOp::Delete { id: id.into() },
        condition: WriteCondition::None,
    }
}

#[tokio::test]
async fn resolve_run_and_tail_versions_before_testing_both_clocks() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    writer
        .write(&[LEFT, RIGHT, "b", "until", "gone"].map(upsert), 10)
        .await?;
    let log = &writer.log;
    let root = log
        .commit(&log.prepare_compaction(2, 1 << 20).await?)
        .await?;
    assert_eq!(root.run_count(), 3);
    log.commit(&writer.prepare_primary_index().await?).await?;
    let mut expires = upsert(LEFT);
    if let WalOp::Upsert { document } = &mut expires.op {
        document.expires_at_ms = Some(30);
    }
    let mut past = upsert("until");
    if let WalOp::Upsert { document } = &mut past.op {
        document.valid_until_ms = Some(30);
    }
    let mut future = upsert("future");
    if let WalOp::Upsert { document } = &mut future.op {
        document.valid_from_ms = Some(30);
    }
    let tail = [
        expires,
        past,
        future,
        delete("gone"),
        upsert("a"),
        delete(RIGHT),
        upsert(RIGHT),
    ];
    writer.write(&tail, 20).await?;
    for (now, scope, count) in [
        (29, Current, 5),
        (30, Current, 4),
        (29, AtMs(30), 5),
        (30, AtMs(29), 4),
        (30, All, 5),
        (29, AtMs(4), 0),
    ] {
        let reference = writer.snapshot(now, scope).await?;
        assert_eq!(reference.count(), count);
        let view = LazySnapshot::open(client(&objects), NS, now, scope).await?;
        compare(&view, &reference).await?;
        let page = view.page(count.max(1)).await?;
        assert!(page.next.is_none());
        assert_eq!(page.documents, reference.page(count)?.documents);
    }
    Ok(())
}

#[tokio::test]
async fn cold_pages_reuse_the_original_cut_and_lose_it_at_checkpoint() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    writer
        .write(&[LEFT, RIGHT, "a", "b", "c"].map(upsert), 10)
        .await?;
    let reference = writer.snapshot(10, Current).await?;
    let view = writer.lazy_snapshot(10, Current).await?;
    let first = view.page(1).await?;
    assert_eq!(first.next, reference.page(1)?.next);
    let token = first.next.ok_or("missing cursor")?;
    let log = &writer.log;
    log.switch(TopologyChange::Merge { left: 2, right: 3 })
        .await?;
    writer.write(&[delete(RIGHT), upsert("aa")], 20).await?;

    let second = LazySnapshot::resume_in(client(&objects), NS, &token, 2).await?;
    let third = LazySnapshot::resume_in(
        client(&objects),
        NS,
        &second.next.ok_or("missing second cursor")?,
        2,
    )
    .await?;
    assert!(third.next.is_none());
    let mut rows = first.documents;
    rows.extend(second.documents);
    rows.extend(third.documents);
    assert!(rows.iter().eq(reference.iter()));
    compare(&view, &reference).await?;

    // Even a recomputed CRC cannot make a missing anchor part of this cut.
    let json = token.splitn(3, '-').nth(2).ok_or("unexpected cursor")?;
    let changed = json.replace(LEFT, "aa");
    assert_ne!(changed, json);
    let forged = format!("ks1-{:08x}-{changed}", crc32fast::hash(changed.as_bytes()));
    for bad in [format!("{token} "), forged] {
        assert!(matches!(
            LazySnapshot::resume_in(client(&objects), NS, &bad, 1).await,
            Err(KallimaError::InvalidArgument(_))
        ));
    }
    let current = writer.snapshot(20, Current).await?;
    let checkpoint = log.prepare(Some(current.root()), &current.directory, true)?;
    log.commit(&checkpoint).await?;
    assert!(matches!(
        LazySnapshot::resume_in(client(&objects), NS, &token, 1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        view.count().await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    assert!(matches!(
        view.page(1).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    Ok(())
}

#[tokio::test]
async fn missing_sibling_cancellation_and_callback_errors_do_not_poison_next_scan() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    writer.write(&[LEFT, RIGHT].map(upsert), 10).await?;
    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, 10, Current).await?;
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains("/streams/3/"),
    );
    assert!(matches!(
        view.page(1).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    let mut seen = 0;
    let stop = view
        .scan(|_| {
            seen += 1;
            Err(KallimaError::Cancelled("stop here".into()))
        })
        .await;
    assert!(matches!(stop, Err(KallimaError::Cancelled(reason)) if reason == "stop here"));
    assert_eq!(seen, 1);
    let ctx = crate::ExecutionContext::default_system();
    ctx.cancel_token.cancel();
    let stopped = crate::runtime::with_exec_context(
        ctx,
        view.scan(|_| {
            seen += 1;
            Ok(())
        }),
    )
    .await;
    assert!(matches!(stopped, Err(KallimaError::Cancelled(_))));
    assert_eq!(seen, 1);
    compare(&view, &writer.snapshot(10, Current).await?).await?;
    assert_eq!((store.metrics().puts, store.metrics().deletes), (0, 0));
    Ok(())
}
