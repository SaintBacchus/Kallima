use super::*;
use crate::storage::wal::{WalBatch, WalOp};

async fn append(log: &RootLog, dir: &Directory, base: &Root) -> Result<Root> {
    let batch = WalBatch {
        seq: base.wal_seq() + 1,
        written_at_ms: 1,
        ops: vec![WalOp::Delete { id: "key".into() }],
    };
    let proposal = log
        .stage_batch(base, dir, batch, r#"{"quota":{}}"#.into(), None)
        .await?;
    log.commit(&proposal).await
}

async fn seed(store: &Arc<StorageClient>) -> Result<(RootLog, Directory, Root)> {
    let (log, dir) = start(store).await?;
    let root = log.commit(&log.prepare(None, &dir, false)?).await?;
    append(&log, &dir, &root).await?;
    let compacted = log.commit(&log.prepare_compaction(8, 4096).await?).await?;
    Ok((log, dir, compacted))
}

#[tokio::test]
async fn primary_index_competes_for_the_same_slot_as_gc() -> TestResult {
    for gc_wins in [false, true] {
        let store = client(&Arc::new(InMemory::new()));
        let (log, _, base) = seed(&store).await?;
        let proposal = log.prepare_indexes(&base, None, None).await?;
        let index = proposal.root.view.run_index.as_ref().ok_or("no index")?;
        let key = index.key();
        let plan = log.plan_gc(i64::MAX, 0).await?;
        assert!(plan.candidates().any(|k| k == key));
        if gc_wins {
            let barrier = log.quarantine(&plan).await?;
            assert!(matches!(
                log.commit(&proposal).await,
                Err(KallimaError::PreconditionFailed(_))
            ));
            let mut view = log.edit(&barrier)?;
            view.run_index = Some(index.clone());
            assert!(log.proposal(view).is_err());
            log.sweep().await?;
            let mut view = log.edit(&log.current_root().await?)?;
            view.run_index = Some(index.clone());
            assert!(log.proposal(view).is_err());
        } else {
            let point = FailpointKind::ManifestCasResponse;
            store.fault_injector().add_rule(FaultRule::once(
                point,
                FaultAction::StorageError("lost acknowledgement".into()),
            ));
            let winner = log.commit(&proposal).await?;
            assert_eq!(store.fault_injector().fired_count(point), 1);
            assert_eq!(log.recover(proposal.bytes()).await?, winner);
            assert_eq!(winner.primary_index_bytes(), index.size());
            assert!(log.quarantine(&plan).await.is_err());
            assert!(!log
                .plan_gc(i64::MAX, 0)
                .await?
                .candidates()
                .any(|k| k == key));
        }
    }
    Ok(())
}

#[tokio::test]
async fn run_replacement_invalidates_index_and_honors_pins() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir, base) = seed(&store).await?;
    let head = log
        .commit(&log.prepare_indexes(&base, None, None).await?)
        .await?;
    let index = head.view.run_index.as_ref().ok_or("no index")?;
    let key = index.key();
    let held = log
        .protect("kept", head.epoch(), Protection::Snapshot)
        .await?;
    let tail = append(&log, &dir, &held).await?;
    assert_eq!(tail.view.run_index.as_ref(), Some(index));
    let next = log.commit(&log.prepare_compaction(8, 4096).await?).await?;
    assert_eq!(next.primary_index_bytes(), 0);
    let mut view = log.edit(&next)?;
    view.run_index = Some(index.clone());
    assert!(log.proposal(view).is_err());
    log.commit(&log.prepare(Some(&next), &dir, true)?).await?;
    assert!(!log
        .plan_gc(i64::MAX, 0)
        .await?
        .candidates()
        .any(|k| k == key));
    log.release("kept").await?;
    assert!(log
        .plan_gc(i64::MAX, 0)
        .await?
        .candidates()
        .any(|k| k == key));
    Ok(())
}

#[tokio::test]
async fn quota_and_missing_staging_file_block_publication() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, _, base) = seed(&store).await?;
    assert!(matches!(
        log.prepare_indexes(&base, None, Some(base.run_bytes()))
            .await,
        Err(KallimaError::QuotaExceeded { .. })
    ));
    let proposal = log.prepare_indexes(&base, None, None).await?;
    let key = proposal
        .root
        .view
        .run_index
        .as_ref()
        .ok_or("no index")?
        .key();
    store
        .delete_key(&store.key(&format!("ns/{NS}/{key}")))
        .await?;
    assert!(log.commit(&proposal).await.is_err());
    assert_eq!(log.current_root().await?, base);
    Ok(())
}
