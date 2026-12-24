use super::*;
use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use object_store::memory::InMemory;

const NS: &str = "cutover";
const OK: Isolation = Isolation {
    legacy_clients_fenced: true,
    maintenance_drained: true,
};

fn client(objects: &Arc<InMemory>) -> Arc<StorageClient> {
    Arc::new(StorageClient::new(objects.clone(), None))
}
fn batch(seq: u64) -> WalBatch {
    WalBatch {
        seq,
        written_at_ms: 100,
        ops: vec![WalOp::Delete {
            id: seq.to_string(),
        }],
    }
}

async fn seeded(store: &Arc<StorageClient>) -> Result<()> {
    store.ensure_generation(NS).await?;
    for seq in 1..=2 {
        Upgrade::admit_append(store.clone(), NS, &batch(seq))
            .await?
            .send()
            .await?;
    }
    Ok(())
}

#[tokio::test]
async fn migrated_cut_reuses_only_the_current_tip_between_live_listings() -> Result<()> {
    let store = client(&Arc::new(InMemory::new()));
    seeded(&store).await?;
    let root = Upgrade::begin(store.clone(), NS, OK)
        .await?
        .finish()
        .await?;
    let log = RootLog::bind(store.clone(), NS).await?;
    let before = store.metrics();
    assert_eq!(log.recheck_read_root(&root).await?, root);
    let after = store.metrics();
    assert_eq!(
        (after.lists - before.lists, after.gets - before.gets),
        (2, 2)
    );

    // Neither observation may come from the previous proof. Losing
    // the tip on either GET invalidates this attempt, but not the next.
    for skip in [0, 1] {
        store.fault_injector().add_rule(
            FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
                .with_key_contains("/manifests/")
                .with_skip_hits(skip),
        );
        assert!(log.recheck_read_root(&root).await.is_err());
        assert_eq!(log.recheck_read_root(&root).await?, root);
    }
    Ok(())
}

#[tokio::test]
async fn prepare_requires_both_fences_and_a_contiguous_history() -> Result<()> {
    let store = client(&Arc::new(InMemory::new()));
    seeded(&store).await?;
    for fence in [
        Isolation {
            legacy_clients_fenced: false,
            ..OK
        },
        Isolation {
            maintenance_drained: false,
            ..OK
        },
    ] {
        assert!(matches!(
            Upgrade::begin(store.clone(), NS, fence).await,
            Err(KallimaError::PreconditionFailed(_))
        ));
    }
    store.delete_key(&store.wal_key(NS, 1)).await?;
    assert!(matches!(
        Upgrade::begin(store.clone(), NS, OK).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert!(store
        .inspect_namespace(NS)
        .await?
        .latest_manifest_epoch
        .is_none());
    Ok(())
}

#[tokio::test]
async fn append_wins_after_scan_and_two_takeovers_converge() -> Result<()> {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    seeded(&store).await?;
    let flight = Upgrade::admit_append(store.clone(), NS, &batch(3)).await?;
    let plan = Upgrade::begin(store.clone(), NS, OK).await?;
    let source = plan.log.checked_prepare(&plan.prepare).await?;
    let (prefix, _, _) = plan
        .log
        .scan(&plan.prepare, source, &plan.log.inventory().await?)
        .await?;
    assert_eq!(prefix.next()?, 3);
    flight.send().await?;
    assert!(!plan.try_seal(&prefix).await?);
    let a = Upgrade::resume(client(&objects), NS, OK).await?;
    assert_eq!(a.operation_id(), plan.operation_id());
    assert_eq!(a.seal().await?, 4);
    let b = Upgrade::resume(client(&objects), NS, OK).await?;
    let (one, two) = tokio::join!(a.finish(), b.finish());
    let root = one?;
    assert_eq!(root, two?);
    assert_eq!(root.wal_seq(), 3);
    assert_eq!(root.epoch(), 2);
    let (_, batches) = plan
        .log
        .legacy_input(&root)
        .await?
        .ok_or_else(unsupported)?;
    assert_eq!(
        batches.iter().map(|b| b.0.seq).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    Ok(())
}

#[tokio::test]
async fn lost_seal_reply_fences_the_cached_writer_and_allows_cold_takeover() -> Result<()> {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    seeded(&store).await?;
    let flight = Upgrade::admit_append(store.clone(), NS, &batch(3)).await?;
    let plan = Upgrade::begin(store.clone(), NS, OK).await?;
    assert!(Upgrade::admit_append(store.clone(), NS, &batch(3))
        .await
        .is_err());
    let point = FailpointKind::WalPutResponse;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost seal".into()),
    ));
    assert_eq!(plan.seal().await?, 3);
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert!(matches!(
        flight.send().await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    let root = Upgrade::resume(client(&objects), NS, OK)
        .await?
        .finish()
        .await?;
    assert_eq!(root.wal_seq(), 2);
    assert_eq!(store.inspect_namespace(NS).await?.wal_seqs, vec![1, 2, 3]);
    store.delete_key(&store.wal_key(NS, 3)).await?;
    assert!(plan.log.latest().await.is_err());
    Ok(())
}

#[tokio::test]
async fn truncated_prepared_tail_cannot_be_sealed_or_reused_after_recreation() -> Result<()> {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    seeded(&store).await?;
    let plan = Upgrade::begin(store.clone(), NS, OK).await?;
    store.delete_key(&store.wal_key(NS, 2)).await?;
    assert!(matches!(
        plan.seal().await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert_eq!(store.inspect_namespace(NS).await?.wal_seqs, vec![1]);
    store.retire_namespace(NS, plan.log.generation()).await?;
    let new = RootLog::bind(client(&objects), NS).await?;
    assert_ne!(new.generation(), plan.log.generation());
    assert!(matches!(
        plan.finish().await,
        Err(KallimaError::NamespaceDeleted(_))
    ));
    assert!(new.latest().await?.is_none());
    Ok(())
}

#[tokio::test]
async fn missing_seal_readback_is_unknown_until_takeover() -> Result<()> {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    seeded(&store).await?;
    let plan = Upgrade::begin(store.clone(), NS, OK).await?;
    let faults = store.fault_injector();
    faults.add_rule(FaultRule::once(
        FailpointKind::WalPutResponse,
        FaultAction::StorageError("timeout".into()),
    ));
    faults.add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains("wal/000000000003.wal"),
    );
    assert!(matches!(
        plan.seal().await,
        Err(KallimaError::CommitUnknown(_))
    ));
    let next = Upgrade::resume(client(&objects), NS, OK).await?;
    assert_eq!(next.seal().await?, 3);
    assert_eq!(next.finish().await?.wal_seq(), 2);
    Ok(())
}
