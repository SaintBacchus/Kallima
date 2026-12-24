//! Every transition is explicit. No sleeps or scheduling assumptions.
use super::*;
use crate::storage::root_chain::{BulkImportOptions, MaintenanceBudget, MaintenancePool};
use crate::types::{AttrValue, Filter};

fn options() -> Result<BulkImportOptions> {
    let cfg = crate::config::RuntimeConfig {
        query_cpu_threads: 1,
        bg_cpu_threads: 2,
        ..Default::default()
    };
    Ok(BulkImportOptions {
        executor: Arc::new(crate::runtime::RuntimeExecutor::new(&cfg, None)?),
        // "m" belongs to range one. Include an intentionally empty range.
        cuts: vec!["m".into(), "n".into(), "p".into()],
        max_rows: 1,
        max_bytes: BYTES,
        parallelism: 2,
    })
}

fn pool(scratch_bytes: u64) -> Result<MaintenancePool> {
    MaintenancePool::new(MaintenanceBudget {
        jobs: 1,
        scratch_bytes,
        read_bytes_per_sec: 1 << 30,
        write_bytes_per_sec: 1 << 30,
    })
}

#[tokio::test]
async fn cold_replay_and_queries_match_one_online_group_and_compaction() -> TestResult {
    let offline = Arc::new(InMemory::new());
    let online = Arc::new(InMemory::new());
    let import = start(&client(&offline)).await?;
    let writer = start(&client(&online)).await?;
    let mut batch = rows().to_vec();
    // A conditional replacement sees the first version despite a fixed clock.
    let mut edit = put(LEFT, left_at(10));
    if let WalOp::Upsert { document } = &mut edit.op {
        document.text = Some("imported butterfly".into());
        document
            .attributes
            .insert("ok".into(), AttrValue::Bool(true));
    }
    batch.push(edit);
    batch.push(Change {
        op: WalOp::Delete { id: "a".into() },
        condition: WriteCondition::None,
    });
    writer.write(&batch, 10).await?;
    let compact = writer.log.prepare_compaction(1, BYTES).await?;
    let baseline = writer.log.commit(&compact).await?;

    let pending = import
        .prepare_bulk_import(&batch, 10, options()?, &pool(BYTES)?)
        .await?;
    let ticket = transfer(pending.ticket())?;
    assert_eq!(stored_bytes(&import.store, ".wal").await?, 0);
    let log = &import.log;
    assert!(log.active_build().await?.is_none());
    let staged = log.register_bulk_import(&pending).await?;
    assert_eq!(log.register_bulk_import(&pending).await?, staged);
    let old = import.lazy_snapshot(20, Current).await?;
    assert!(old.get(LEFT).await?.is_none());
    assert!(log.pending_parts(&ticket).await?.is_empty());
    assert!(import.write(&rows(), 11).await.is_err());
    let point = FailpointKind::ManifestCasResponse;
    import.store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost response".into()),
    ));
    let published = log.publish_build(&ticket).await?;
    assert_eq!(import.store.fault_injector().fired_count(point), 1);
    assert_eq!(published.epoch(), staged.epoch() + 1);
    assert_eq!(published.stream_heads(), baseline.stream_heads());
    assert_eq!(published.compacted_seq(), 1);
    assert_eq!(published.pending_bytes(), 0);
    assert_eq!(published.run_count(), 4);
    assert_eq!(stored_bytes(&import.store, ".wal").await?, 0);
    assert!(old.get(LEFT).await?.is_none());
    let a = RoutedWriter::open(client(&online), NS).await?;
    let b = RoutedWriter::open(client(&offline), NS).await?;
    assert_eq!(published, b.log.publish_build(&ticket).await?);
    assert_eq!(a.replay().await?.1, b.replay().await?.1);
    let a = a.lazy_snapshot(20, Current).await?;
    let actual = b.lazy_snapshot(20, Current).await?;
    let ids = [RIGHT, LEFT, "m", "a", "missing"];
    let got = actual.get_many(&ids).await?;
    assert_eq!(a.get_many(&ids).await?, got);
    assert_eq!(got[1].as_ref().map(|d| d.updated_at_ms), Some(11));
    assert!(got[3].is_none());
    for filter in [
        None,
        Some(Filter::Eq {
            field: "ok".into(),
            value: AttrValue::Bool(true),
        }),
    ] {
        let mut q = RoutedQuery {
            text: Some("butterfly".into()),
            top_k: 5,
            filter,
            ..Default::default()
        };
        let text = actual.search_text(&q).await?.text;
        assert_eq!(text, a.search_text(&q).await?.text);
        assert_eq!(text.len(), 1);
        q.text = None;
        q.vector = Some(vec![1., 0.]);
        let hits = actual.search_vector(&q, None, 5).await?.vector;
        assert_eq!(hits, a.search_vector(&q, None, 5).await?.vector);
        assert_eq!(hits.len(), if q.filter.is_some() { 1 } else { 3 });
    }
    assert_eq!(b.write(&[put("tail", left_at(11))], 30).await?.wal_seq, 2);
    assert!(b
        .prepare_bulk_import(&rows(), 30, options()?, &pool(BYTES)?)
        .await
        .is_err());
    Ok(())
}

#[tokio::test]
async fn first_writer_and_gc_compete_for_the_same_registration_slot() -> TestResult {
    for gc_wins in [false, true] {
        let objects = Arc::new(InMemory::new());
        let writer = start(&client(&objects)).await?;
        let log = &writer.log;
        let pending = writer
            .prepare_bulk_import(&rows(), 10, options()?, &pool(BYTES)?)
            .await?;
        let unclaimed = runs(&writer.store).await?;
        let gc = log.plan_gc(i64::MAX, 0).await?;
        assert!(unclaimed.iter().all(|k| gc.candidates().any(|c| c == k)));
        if gc_wins {
            log.quarantine(&gc).await?;
            assert!(log.register_bulk_import(&pending).await.is_err());
            log.sweep().await?;
            assert!(runs(&writer.store).await?.is_empty());
            assert!(log.register_bulk_import(&pending).await.is_err());
            assert!(writer.replay().await?.1.is_empty());
        } else {
            log.register_bulk_import(&pending).await?;
            assert!(log.quarantine(&gc).await.is_err());
            let protected = log.plan_gc(i64::MAX, 0).await?;
            assert!(!protected.candidates().any(|k| unclaimed.contains(k)));
            let next = log.take_over(pending.ticket()).await?;
            assert!(log.publish_build(pending.ticket()).await.is_err());
            let cold = RoutedWriter::open(client(&objects), NS).await?;
            cold.log.publish_build(&next).await?;
            assert_eq!(cold.replay().await?.1.len(), 4);
        }
    }
    // An admitted online writer can win before registration. Never rebase
    // offline data over this acknowledged write.
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    let pending = writer
        .prepare_bulk_import(&rows(), 10, options()?, &pool(BYTES)?)
        .await?;
    writer
        .write(&[put("winner", WriteCondition::None)], 12)
        .await?;
    assert!(matches!(
        writer.log.register_bulk_import(&pending).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert!(writer.log.publish_build(pending.ticket()).await.is_err());
    let visible = writer.replay().await?.1;
    assert_eq!(visible.len(), 1);
    assert!(visible.contains_key("winner"));
    Ok(())
}

#[tokio::test]
async fn lost_coordinator_can_resume_after_private_registration() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let importer = start(&client(&objects)).await?;
    let prepared = importer
        .prepare_bulk_import(&rows(), 10, options()?, &pool(BYTES)?)
        .await?;
    let saved = transfer(prepared.ticket())?;
    // Interrupt the second private CAS, after input protection is durable.
    let point = FailpointKind::ManifestCas;
    importer.store.fault_injector().add_rule(
        FaultRule::once(
            point,
            FaultAction::StorageError("registration interrupted".into()),
        )
        .with_skip_hits(1),
    );
    assert!(importer.log.register_bulk_import(&prepared).await.is_err());
    assert_eq!(importer.store.fault_injector().fired_count(point), 1);
    drop(prepared);
    drop(importer);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.log.active_build().await?.as_ref(), Some(&saved));
    assert!(cold.replay().await?.1.is_empty());
    assert!(cold.log.publish_build(&saved).await.is_err());
    let next = cold.log.take_over(&saved).await?;
    for i in cold.log.pending_parts(&next).await? {
        let output = cold.log.build_part(&next, i).await?;
        cold.log.accept_part(&next, output).await?;
        assert!(cold.replay().await?.1.is_empty());
    }
    cold.log.publish_build(&next).await?;
    assert_eq!(cold.replay().await?.1.len(), 4);
    Ok(())
}

#[tokio::test]
async fn incomplete_runs_late_generations_and_resource_limits_fail_closed() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let shared = pool(BYTES)?;
    let run_put = FailpointKind::RunPut;
    store.fault_injector().add_rule(
        FaultRule::once(run_put, FaultAction::StorageError("partial upload".into()))
            .with_skip_hits(1),
    );
    assert!(writer
        .prepare_bulk_import(&rows(), 10, options()?, &shared)
        .await
        .is_err());
    assert_eq!(store.fault_injector().fired_count(run_put), 1);
    assert!(!runs(&store).await?.is_empty());
    assert_eq!(shared.usage(), (0, 0));
    assert!(writer.replay().await?.1.is_empty());
    assert!(writer.log.active_build().await?.is_none());
    let gc = writer.log.plan_gc(i64::MAX, 0).await?;
    writer.log.quarantine(&gc).await?;
    writer.log.sweep().await?;
    let tiny = pool(0)?;
    let mut one = options()?;
    one.parallelism = 1;
    one.cuts.clear();
    assert!(writer
        .prepare_bulk_import(&rows(), 10, one, &tiny)
        .await
        .is_err());
    assert_eq!(tiny.usage(), (0, 0));
    assert!(runs(&store).await?.is_empty());
    let prepared = writer
        .prepare_bulk_import(&rows(), 10, options()?, &shared)
        .await?;
    let key = runs(&store).await?.pop_first().ok_or("no partial run")?;
    store
        .delete_key(&store.key(&format!("ns/{NS}/{key}")))
        .await?;
    assert!(writer.log.register_bulk_import(&prepared).await.is_err());
    assert!(writer.log.active_build().await?.is_none());
    let valid = writer
        .prepare_bulk_import(&rows(), 10, options()?, &shared)
        .await?;
    writer.log.register_bulk_import(&valid).await?;
    store.retire_namespace(NS, writer.log.generation()).await?;
    let fresh = start(&client(&objects)).await?;
    for log in [&writer.log, &fresh.log] {
        assert!(log.register_bulk_import(&valid).await.is_err());
        assert!(log.publish_build(valid.ticket()).await.is_err());
    }
    assert!(fresh.replay().await?.1.is_empty());
    Ok(())
}

#[tokio::test]
async fn missed_patches_are_empty_imports_but_online_noops() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = start(&store).await?;
    let shared = pool(BYTES)?;
    let misses = [LEFT, RIGHT].map(|id| Change {
        op: WalOp::Patch {
            patch: PatchDoc {
                id: id.into(),
                text: Some("unmatched".into()),
                ..Default::default()
            },
        },
        condition: WriteCondition::None,
    });
    let before = store.metrics().puts;
    assert!(matches!(
        writer.begin_import(&misses, 10, cuts(), 1, BYTES).await,
        Err(KallimaError::InvalidArgument(_))
    ));
    assert!(matches!(
        writer
            .prepare_bulk_import(&misses, 10, options()?, &shared)
            .await,
        Err(KallimaError::InvalidArgument(_))
    ));
    assert_eq!(writer.write(&misses, 10).await?.wal_seq, 0);
    assert_eq!(store.metrics().puts, before);
    assert_eq!(shared.usage(), (0, 0));
    assert!(writer.log.active_build().await?.is_none());

    let mut mixed = misses.to_vec();
    mixed.push(put(LEFT, WriteCondition::None));
    let prepared = writer
        .prepare_bulk_import(&mixed, 10, options()?, &shared)
        .await?;
    writer.log.register_bulk_import(&prepared).await?;
    writer.log.publish_build(prepared.ticket()).await?;
    let visible = writer.replay().await?.1;
    assert_eq!(visible.len(), 1);
    assert!(visible.contains_key(LEFT));
    Ok(())
}

#[tokio::test]
async fn invalid_inputs_never_register_and_pending_wal_quota_is_not_storage_quota() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let shared = pool(BYTES)?;
    let writer = start(&store).await?;
    let before = store.metrics().puts;
    let mut broken = options()?;
    broken.cuts.reverse();
    assert!(writer
        .prepare_bulk_import(&rows(), 10, broken, &shared)
        .await
        .is_err());
    let mut broken = options()?;
    broken.parallelism = 0;
    assert!(writer
        .prepare_bulk_import(&rows(), 10, broken, &shared)
        .await
        .is_err());
    assert!(writer
        .prepare_bulk_import(&[put(LEFT, left_at(9))], 10, options()?, &shared)
        .await
        .is_err());
    assert_eq!(store.metrics().puts, before);
    let quota = NamespaceQuota {
        max_docs: Some(3),
        max_storage_bytes: Some(1),
        ..Default::default()
    };
    let limited = RoutedWriter::open_with(store.clone(), NS, quota, None).await?;
    assert!(matches!(
        limited
            .prepare_bulk_import(&rows(), 10, options()?, &shared)
            .await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs",
            ..
        })
    ));
    assert_eq!(store.metrics().puts, before);
    assert!(matches!(
        limited
            .prepare_bulk_import(&rows()[..1], 10, options()?, &shared)
            .await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_storage_bytes",
            ..
        })
    ));
    assert_eq!(store.metrics().puts, before);
    assert!(runs(&store).await?.is_empty());
    assert!(writer.log.active_build().await?.is_none());
    assert!(writer.replay().await?.1.is_empty());
    let quota = NamespaceQuota {
        max_wal_pending_bytes: Some(1),
        ..Default::default()
    };
    let limited = RoutedWriter::open_with(store.clone(), NS, quota, None).await?;
    let staged = limited
        .prepare_bulk_import(&rows(), 10, options()?, &shared)
        .await?;
    limited.log.register_bulk_import(&staged).await?;
    limited.log.publish_build(staged.ticket()).await?;
    // An ordinary subsequent append must still apply the persisted policy.
    assert!(matches!(
        writer.write(&[put("next", WriteCondition::None)], 12).await,
        Err(KallimaError::QuotaExceeded {
            resource: "partition_wal_bytes",
            ..
        })
    ));
    Ok(())
}

#[tokio::test]
async fn failed_first_worker_never_starts_another_range() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let shared = pool(BYTES)?;
    let before = store.metrics().puts;
    let mut opts = options()?;
    opts.parallelism = 1;
    let point = FailpointKind::RunPut;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("first range".into()),
    ));
    assert!(writer
        .prepare_bulk_import(&rows(), 10, opts, &shared)
        .await
        .is_err());
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert_eq!(store.metrics().puts - before, 1);
    assert!(runs(&store).await?.is_empty());
    assert_eq!(shared.usage(), (0, 0));
    assert!(writer.log.active_build().await?.is_none());
    Ok(())
}

#[tokio::test]
async fn parallel_ranges_share_one_encoded_storage_limit() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let writer = limited_writer(&objects).await?;
    let mut opts = options()?;
    let ids: Vec<_> = (0..64).map(|i| format!("part-{i:02}")).collect();
    opts.cuts = ids[1..].to_vec();
    let changes: Vec<_> = ids.iter().map(|id| put(id, WriteCondition::None)).collect();
    let shared = pool(BYTES)?;
    let result = writer
        .prepare_bulk_import(&changes, 10, opts, &shared)
        .await;
    assert!(matches!(result, Err(KallimaError::QuotaExceeded {
        resource: "max_storage_bytes", current, limit: STORAGE_LIMIT, ..
    }) if current > STORAGE_LIMIT));
    let stored = stored_bytes(&writer.store, ".krun").await?;
    assert!((1..=STORAGE_LIMIT).contains(&stored));
    assert_eq!(shared.usage(), (0, 0));
    assert!(writer.log.active_build().await?.is_none());
    assert!(writer.replay().await?.1.is_empty());
    Ok(())
}

#[tokio::test]
async fn private_registration_survives_metadata_and_rejects_displaced_tickets() -> TestResult {
    use crate::storage::root_chain::Protection;
    for takeover in [false, true] {
        let objects = Arc::new(InMemory::new());
        let store = client(&objects);
        let writer = start(&store).await?;
        let prepared = writer
            .prepare_bulk_import(&rows(), 10, options()?, &pool(BYTES)?)
            .await?;
        let saved = transfer(prepared.ticket())?;
        // Stop the second CAS. A competing hold consumes exactly the saved
        // acceptance slot, then a checkpoint retires the original proposal.
        store.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::ManifestCas,
                FaultAction::StorageError("second private CAS".into()),
            )
            .with_skip_hits(1),
        );
        assert!(writer.log.register_bulk_import(&prepared).await.is_err());
        let cold = RoutedWriter::open(client(&objects), NS).await?;
        let log = &cold.log;
        assert_eq!(log.active_build().await?.as_ref(), Some(&saved));
        let private = cold.replay().await?.0;
        let hold = log
            .protect("import-pin", private.epoch(), Protection::Restore)
            .await?;
        assert_eq!(hold.epoch(), private.epoch() + 1);
        checkpoint(&cold).await?;
        let before = cold.replay().await?.0;
        assert_eq!(before.epoch(), hold.epoch() + 1);
        assert!(cold.write(&rows(), 12).await.is_err());
        if takeover {
            let owner = log.take_over(&saved).await?;
            assert_ne!(owner, saved);
            assert!(log.register_bulk_import(&prepared).await.is_err());
            assert!(log.cancel_build(&saved).await.is_err());
            assert_eq!(log.active_build().await?, Some(owner.clone()));
            log.cancel_build(&owner).await?;
            assert!(log.register_bulk_import(&prepared).await.is_err());
            assert!(log.active_build().await?.is_none());
            assert_eq!(cold.write(&rows(), 15).await?.wal_seq, 1);
        } else {
            let accepted = log.register_bulk_import(&prepared).await?;
            assert_eq!(accepted.epoch(), before.epoch() + 1);
            assert_eq!(log.register_bulk_import(&prepared).await?, accepted);
            assert!(log.pending_parts(&saved).await?.is_empty());
            assert!(cold.replay().await?.1.is_empty());
            let published = log.publish_build(&saved).await?;
            assert_eq!(published.epoch(), accepted.epoch() + 1);
            assert_eq!(log.publish_build(&saved).await?, published);
            assert_eq!(cold.replay().await?.1.len(), 4);
        }
        assert_eq!(log.protected("import-pin").await?, private);
    }
    Ok(())
}

#[tokio::test]
async fn shared_run_lost_after_registration_aborts_publish_and_gc() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let staged = writer
        .prepare_bulk_import(&rows(), 10, options()?, &pool(BYTES)?)
        .await?;
    writer.log.register_bulk_import(&staged).await?;
    let key = runs(&store).await?.pop_first().ok_or("no registered run")?;
    store
        .delete_key(&store.key(&format!("ns/{NS}/{key}")))
        .await?;
    assert!(writer.log.publish_build(staged.ticket()).await.is_err());
    assert!(writer.log.plan_gc(i64::MAX, 0).await.is_err());
    assert!(writer.replay().await?.1.is_empty());
    assert_eq!(
        writer.log.active_build().await?.as_ref(),
        Some(staged.ticket())
    );
    Ok(())
}
