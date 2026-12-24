//! Exercise independent workers using only serializable tickets and receipts.
mod bulk;
mod stream;
use super::*;
use crate::storage::root_chain::TopologyChange;
use crate::{PatchDoc, ValidityScope::Current};
use std::collections::BTreeSet;

const BYTES: u64 = 1 << 20;

fn cuts() -> Vec<String> {
    vec!["m".into()]
}

fn rows() -> [Change; 4] {
    // Two IDs per range, including the exact cut, in non-key order.
    [RIGHT, "a", "m", LEFT].map(|id| put(id, WriteCondition::None))
}

fn transfer<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> serde_json::Result<T> {
    serde_json::from_slice(&serde_json::to_vec(value)?)
}

async fn runs(store: &StorageClient) -> Result<BTreeSet<String>> {
    let prefix = format!("ns/{NS}/");
    Ok(store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .iter()
        .filter_map(|path| path.as_ref().strip_prefix(&prefix))
        .filter(|key| key.starts_with("runs/") && key.ends_with(".krun"))
        .map(str::to_owned)
        .collect())
}

async fn checkpoint(writer: &RoutedWriter) -> Result<()> {
    let view = writer.snapshot(100, Current).await?;
    let proposal = writer
        .log
        .prepare(Some(view.root()), &view.directory, true)?;
    writer.log.commit(&proposal).await?;
    Ok(())
}

const STORAGE_LIMIT: u64 = 4096;

async fn limited_writer(objects: &Arc<InMemory>) -> Result<RoutedWriter> {
    let store = client(objects);
    start(&store).await?;
    let quota = NamespaceQuota {
        max_storage_bytes: Some(STORAGE_LIMIT),
        ..Default::default()
    };
    RoutedWriter::open_with(store, NS, quota, None).await
}

fn packed_rows(n: usize) -> Vec<Change> {
    // Repeated fields compress well in a batch but not across one-row runs.
    (0..n)
        .map(|i| put(&format!("{}-{i}", ["a", "z"][i % 2]), WriteCondition::None))
        .collect()
}

async fn stored_bytes(store: &StorageClient, suffix: &str) -> Result<u64> {
    let mut total = 0;
    for key in store.list_prefix(&store.ns_prefix(NS)).await? {
        if key.as_ref().ends_with(suffix) {
            total += store
                .head_size(&key)
                .await?
                .ok_or_else(|| KallimaError::Storage(format!("missing test object {key}")))?;
        }
    }
    Ok(total)
}

fn assert_storage_limit<T>(result: Result<T>, expected: u64) {
    assert!(expected > STORAGE_LIMIT);
    assert!(matches!(
        result,
        Err(KallimaError::QuotaExceeded {
            resource: "max_storage_bytes",
            current,
            limit: STORAGE_LIMIT,
            ..
        }) if current == expected
    ));
}

#[tokio::test]
async fn import_checks_the_private_quota_before_publishing_expanded_runs() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited_writer(&objects).await?;
    let ticket = writer
        .begin_import(&packed_rows(32), 10, cuts(), 1, BYTES)
        .await?;
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    for i in 0..2 {
        let out = cold.log.build_part(&ticket, i).await?;
        cold.log.accept_part(&ticket, out).await?;
    }
    let before = cold.replay().await?;
    assert!(before.1.is_empty());
    let bytes = stored_bytes(&cold.store, ".krun").await?;
    assert_storage_limit(cold.log.publish_build(&ticket).await, bytes);
    assert_eq!(writer.replay().await?, before);
    cold.log.cancel_build(&ticket).await?;
    checkpoint(&cold).await?;
    let gc = cold.log.plan_gc(i64::MAX, 0).await?;
    cold.log.quarantine(&gc).await?;
    cold.log.sweep().await?;
    assert!(runs(&cold.store).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn online_build_charges_only_new_runs_and_post_cut_wal() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited_writer(&objects).await?;
    writer.write(&packed_rows(8), 10).await?;
    let input = stored_bytes(&writer.store, ".wal").await?;
    let log = &writer.log;
    let ticket = log.begin_build(cuts(), 1, BYTES).await?;
    for i in 0..2 {
        let out = log.build_part(&ticket, i).await?;
        log.accept_part(&ticket, out).await?;
    }
    let runs = stored_bytes(&writer.store, ".krun").await?;
    assert!(input < runs && runs < STORAGE_LIMIT);
    // Stop as soon as the measured replacement plus tail exceeds the cap.
    let mut candidate = runs;
    let mut now = 10;
    while candidate <= STORAGE_LIMIT {
        now += 1;
        writer
            .write(&[put("tail", WriteCondition::None)], now)
            .await?;
        let next = runs + stored_bytes(&writer.store, ".wal").await? - input;
        assert!(next > candidate);
        candidate = next;
    }
    let before = writer.replay().await?;
    assert_eq!(before.1["tail"].updated_at_ms, now);
    assert_storage_limit(log.publish_build(&ticket).await, candidate);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?, before);
    cold.log.cancel_build(&ticket).await?;
    assert_eq!(cold.replay().await?.1, before.1);
    Ok(())
}

#[tokio::test]
async fn local_compaction_rejects_expansion_but_can_retry_with_larger_runs() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited_writer(&objects).await?;
    writer.write(&packed_rows(32), 10).await?;
    let before = writer.replay().await?;
    let proposal = writer.log.prepare_compaction(1, BYTES).await;
    assert_storage_limit(proposal, stored_bytes(&writer.store, ".krun").await?);
    assert_eq!(writer.replay().await?, before);
    let retry = writer.log.prepare_compaction(32, BYTES).await?;
    let published = writer.log.commit(&retry).await?;
    assert_eq!(published.run_count(), 1);
    assert_eq!(writer.replay().await?.1, before.1);
    Ok(())
}

#[tokio::test]
async fn import_survives_worker_exit_and_reuses_only_accepted_parts() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    let ticket = writer.begin_import(&rows(), 10, cuts(), 1, BYTES).await?;
    let worker = RootLog::bind(client(&objects), NS).await?;
    let part = worker.build_part(&transfer(&ticket)?, 0).await?;
    let accepted = writer.log.accept_part(&ticket, transfer(&part)?).await?;
    let protected = runs(&writer.store).await?;
    assert_eq!(protected.len(), 2);
    assert_eq!(worker.accept_part(&ticket, part).await?, accepted);
    assert!(writer.log.publish_build(&ticket).await.is_err());
    let pending = worker.build_part(&ticket, 1).await?;
    let reader = RoutedWriter::open(client(&objects), NS).await?;
    let (head, partial) = reader.replay().await?;
    assert_eq!((head.wal_seq(), partial.len()), (0, 0));

    // The replacement coordinator receives no process-local state.
    let store = client(&objects);
    let coordinator = RootLog::bind(store.clone(), NS).await?;
    let next = coordinator.take_over(&transfer(&ticket)?).await?;
    assert_eq!(next.id, ticket.id);
    assert_eq!(next.token, ticket.token + 1);
    let before = coordinator.latest().await?;
    assert!(worker.accept_part(&ticket, pending.clone()).await.is_err());
    assert!(worker.take_over(&ticket).await.is_err());
    assert!(worker.cancel_build(&ticket).await.is_err());
    assert!(worker.publish_build(&ticket).await.is_err());
    assert!(coordinator.accept_part(&next, pending).await.is_err());
    assert_eq!(coordinator.latest().await?, before);

    // Force a real sweep while only the first range is registered.
    let _orphan = Directory::single(store.clone(), NS, coordinator.generation()).await?;
    let gc = coordinator.plan_gc(i64::MAX, 0).await?;
    assert!(!gc.candidates().any(|key| protected.contains(key)));
    coordinator.quarantine(&gc).await?;
    assert_eq!(coordinator.sweep().await?, gc.candidates().count());
    assert!(protected.is_subset(&runs(&store).await?));
    let fresh = RootLog::bind(client(&objects), NS).await?;
    let right = fresh.build_part(&transfer(&next)?, 1).await?;
    coordinator.accept_part(&next, transfer(&right)?).await?;
    assert!(reader.replay().await?.1.is_empty());

    let point = FailpointKind::ManifestCasResponse;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost publish reply".into()),
    ));
    let visible = coordinator.publish_build(&next).await?;
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert_eq!(
        (
            visible.wal_seq(),
            visible.compacted_seq(),
            visible.run_count()
        ),
        (1, 1, 4)
    );
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let (root, docs) = cold.replay().await?;
    assert_eq!(root, visible);
    assert_eq!(docs.len(), 4);
    for id in [LEFT, "a", "m", RIGHT] {
        assert_eq!(docs[id].updated_at_ms, 10);
        assert_eq!(docs[id].named_vectors["alt"], [0.5, 0.5]);
    }
    assert_eq!(
        cold.write(&[put("next", left_at(10))], 20).await?.wal_seq,
        2
    );
    Ok(())
}

#[tokio::test]
async fn foreground_tail_overrides_both_ranges_after_a_frozen_build() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    writer.write(&rows(), 10).await?;
    assert!(writer
        .begin_import(&rows(), 20, cuts(), 1, BYTES)
        .await
        .is_err());
    let log = RootLog::bind(client(&objects), NS).await?;
    let ticket = log.begin_build(cuts(), 1, BYTES).await?;
    assert!(log.begin_build(cuts(), 1, BYTES).await.is_err());
    assert!(log.prepare_compaction(1, BYTES).await.is_err());
    assert!(log
        .switch(TopologyChange::Merge { left: 2, right: 3 })
        .await
        .is_err());
    let first = log.build_part(&ticket, 0).await?;
    log.accept_part(&ticket, first).await?;
    let edits = [
        Change {
            condition: left_at(10),
            op: WalOp::Patch {
                patch: PatchDoc {
                    id: LEFT.into(),
                    text: Some("after cut".into()),
                    ..Default::default()
                },
            },
        },
        Change {
            condition: WriteCondition::None,
            op: WalOp::Delete { id: RIGHT.into() },
        },
        put("tail", WriteCondition::None),
    ];
    assert_eq!(writer.write(&edits, 20).await?.wal_seq, 2);
    let (tail, expected) = writer.replay().await?;
    assert_eq!(expected[LEFT].text.as_deref(), Some("after cut"));
    assert!(expected.contains_key("tail") && !expected.contains_key(RIGHT));

    let late = RootLog::bind(client(&objects), NS).await?;
    let second = late.build_part(&transfer(&ticket)?, 1).await?;
    late.accept_part(&ticket, second).await?;
    let published = log.publish_build(&ticket).await?;
    assert_eq!((published.compacted_seq(), published.wal_seq()), (1, 2));
    assert_eq!(published.stream_heads(), tail.stream_heads());
    assert_eq!(published.run_count(), 4);
    checkpoint(&writer).await?;
    let gc = log.plan_gc(i64::MAX, 0).await?;
    log.quarantine(&gc).await?;
    log.sweep().await?;
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?.1, expected);
    log.switch(TopologyChange::Merge { left: 2, right: 3 })
        .await?;
    assert_eq!(
        cold.write(&[put("more", left_at(20))], 30).await?.wal_seq,
        3
    );
    Ok(())
}

#[tokio::test]
async fn cancellation_releases_partial_uploads_without_retiring_input_wals() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    writer.write(&rows(), 10).await?;
    let expected = writer.replay().await?.1;
    let ticket = writer.log.begin_build(cuts(), 1, BYTES).await?;
    let fault = FailpointKind::RunPut;
    store.fault_injector().add_rule(
        FaultRule::once(fault, FaultAction::StorageError("worker exited".into())).with_skip_hits(1),
    );
    assert!(writer.log.build_part(&ticket, 0).await.is_err());
    assert_eq!(store.fault_injector().fired_count(fault), 1);
    assert_eq!(runs(&store).await?.len(), 1);
    let retry = RootLog::bind(client(&objects), NS).await?;
    let accepted = retry.build_part(&ticket, 0).await?;
    retry.accept_part(&ticket, accepted.clone()).await?;
    let uploaded = runs(&store).await?;
    assert!(uploaded.len() >= 2);
    retry.cancel_build(&ticket).await?;
    assert!(writer.log.accept_part(&ticket, accepted).await.is_err());
    assert!(writer.log.publish_build(&ticket).await.is_err());
    checkpoint(&writer).await?;
    let gc = retry.plan_gc(i64::MAX, 0).await?;
    assert!(uploaded
        .iter()
        .all(|key| gc.candidates().any(|path| path == key)));
    assert!(!gc.candidates().any(|key| key.starts_with("streams/")));
    retry.quarantine(&gc).await?;
    assert_eq!(retry.sweep().await?, gc.candidates().count());
    assert!(runs(&store).await?.is_empty());
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?.1, expected);
    Ok(())
}

#[tokio::test]
async fn a_recreated_namespace_cannot_accept_an_old_ticket_or_output() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let old = start(&store).await?;
    let ticket = old.begin_import(&rows(), 10, cuts(), 1, BYTES).await?;
    let part = old.log.build_part(&ticket, 0).await?;
    store.retire_namespace(NS, old.log.generation()).await?;
    let new = start(&client(&objects)).await?;
    new.write(&[put("replacement", WriteCondition::None)], 20)
        .await?;
    let before = new.replay().await?;
    assert_ne!(new.log.generation(), old.log.generation());
    for log in [&old.log, &new.log] {
        assert!(log.take_over(&ticket).await.is_err());
        assert!(log.accept_part(&ticket, part.clone()).await.is_err());
        assert!(log.publish_build(&ticket).await.is_err());
        assert!(log.cancel_build(&ticket).await.is_err());
    }
    assert_eq!(new.replay().await?, before);
    Ok(())
}

#[tokio::test]
async fn an_unreadable_worker_run_blocks_publication_without_advancing_the_cut() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    writer.write(&rows(), 10).await?;
    let ticket = writer.log.begin_build(cuts(), 1, BYTES).await?;
    let left = RootLog::bind(client(&objects), NS).await?;
    let right = RootLog::bind(client(&objects), NS).await?;
    let (a, b) = tokio::try_join!(left.build_part(&ticket, 0), right.build_part(&ticket, 1))?;
    // Complete in reverse order. The published run sequence must follow ID ranges.
    right.accept_part(&ticket, b).await?;
    left.accept_part(&ticket, a).await?;
    let before = writer.replay().await?;
    let fault = FailpointKind::ReadGet;
    store
        .fault_injector()
        .add_rule(FaultRule::once(fault, FaultAction::NotFound).with_key_contains("/runs/"));
    assert!(writer.log.publish_build(&ticket).await.is_err());
    assert_eq!(store.fault_injector().fired_count(fault), 1);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?, before);
    let published = cold.log.publish_build(&transfer(&ticket)?).await?;
    assert_eq!(published.compacted_seq(), before.0.wal_seq());
    assert_eq!(writer.replay().await?, (published, before.1));
    Ok(())
}

#[tokio::test]
async fn invalid_import_is_side_effect_free_and_cold_rescheduling_skips_accepted_ranges(
) -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let n = store.metrics().puts;
    for cuts in [
        vec![String::new()],
        vec!["m".into(), "m".into()],
        vec!["x".into(), "a".into()],
    ] {
        assert!(writer
            .begin_import(&rows(), 10, cuts, 1, BYTES)
            .await
            .is_err());
    }
    assert_eq!(store.metrics().puts, n);
    let t = writer
        .begin_import(
            &rows(),
            10,
            vec!["m".into(), "zz".into(), "zzzz".into()],
            1,
            BYTES,
        )
        .await?;
    let part = writer.log.build_part(&t, 2).await?;
    writer.log.accept_part(&t, part).await?;
    let cold = RootLog::bind(client(&objects), NS).await?;
    assert_eq!(cold.active_build().await?, Some(t.clone()));
    let t = cold.take_over(&t).await?;
    assert_eq!(cold.pending_parts(&t).await?, vec![0, 1, 3]);
    for i in cold.pending_parts(&t).await? {
        let out = cold.build_part(&t, i).await?;
        cold.accept_part(&t, out).await?;
    }
    let root = cold.publish_build(&t).await?;
    assert_eq!(root, cold.publish_build(&t).await?);
    assert_eq!(cold.active_build().await?, None);
    let before = store.metrics().puts;
    assert!(writer
        .begin_import(&rows(), 20, cuts(), 1, BYTES)
        .await
        .is_err());
    assert_eq!(store.metrics().puts, before);
    assert_eq!(writer.replay().await?.1.len(), 4);
    Ok(())
}

#[tokio::test]
async fn missing_staged_outputs_do_not_trap_the_coordinator_or_block_live_writes() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    writer.write(&rows(), 10).await?;
    let t = writer.log.begin_build(cuts(), 1, BYTES).await?;
    let a = writer.log.build_part(&t, 0).await?;
    let first = runs(&store).await?.into_iter().next().ok_or("run")?;
    writer.log.accept_part(&t, a.clone()).await?;
    let b = writer.log.build_part(&t, 1).await?;
    writer.log.accept_part(&t, b).await?;
    store
        .delete_key(&store.key(&format!("ns/{NS}/{first}")))
        .await?;
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert!(cold.log.accept_part(&t, a).await.is_err());
    assert!(cold.log.publish_build(&t).await.is_err());
    assert!(cold.log.plan_gc(i64::MAX, 0).await.is_err());
    cold.write(&[put("new", WriteCondition::None)], 20).await?;
    let next = cold.log.take_over_rebuilding(&t, &[0]).await?;
    assert_eq!(cold.log.pending_parts(&next).await?, vec![0]);
    let replacement = cold.log.build_part(&next, 0).await?;
    cold.log.accept_part(&next, replacement).await?;
    let head = cold.log.publish_build(&next).await?;
    assert_eq!((head.compacted_seq(), head.wal_seq()), (1, 2));
    assert_eq!(cold.replay().await?.1.len(), 5);
    Ok(())
}
