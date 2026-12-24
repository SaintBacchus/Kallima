use super::*;
use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use crate::storage::routing::Directory;
use object_store::memory::InMemory;
use std::sync::Arc;

const NS: &str = "root-tests";
type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn client(objects: &Arc<InMemory>) -> Arc<StorageClient> {
    Arc::new(StorageClient::new(objects.clone(), None))
}

async fn start(store: &Arc<StorageClient>) -> Result<(RootLog, Directory)> {
    let log = RootLog::bind(store.clone(), NS).await?;
    assert!(log.generation().is_some());
    let dir = Directory::single(store.clone(), NS, log.generation()).await?;
    assert!(log.latest().await?.is_none());
    Ok((log, dir))
}

#[tokio::test]
async fn competing_writers_publish_one_complete_directory() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let (a, dir) = start(&client(&objects)).await?;
    let base = a.commit(&a.prepare(None, &dir, false)?).await?;
    assert_eq!((base.epoch(), base.checkpoint_epoch()), (1, 0));
    let b = RootLog::bind(client(&objects), NS).await?;
    let left = dir.split(1, 10).await?;
    let right = dir.split(1, 20).await?;
    let p = a.prepare(Some(&base), &left, false)?;
    let q = b.prepare(Some(&base), &right, false)?;
    assert_eq!(b.latest().await?, Some(base));

    let results = tokio::join!(a.commit(&p), b.commit(&q));
    let (winner, expected, won, lost) = match results {
        (Ok(root), Err(KallimaError::PreconditionFailed(_))) => (root, &left, &p, &q),
        (Err(KallimaError::PreconditionFailed(_)), Ok(root)) => (root, &right, &q, &p),
        other => return Err(format!("expected exactly one winner, got {other:?}").into()),
    };
    assert_eq!(winner.epoch(), 2);
    assert_eq!(winner.directory(), expected.root());
    let store = client(&objects);
    let cold = RootLog::bind(store.clone(), NS).await?;
    assert_eq!(cold.resolve(won).await?, winner);
    assert!(matches!(
        cold.resolve(lost).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let head = cold.latest().await?.ok_or("missing winner")?;
    assert_eq!(head, winner);
    let view = Directory::open(store, NS, cold.generation(), head.directory().clone()).await?;
    assert!(view.ranges().eq(expected.ranges()));
    Ok(())
}

#[tokio::test]
async fn lost_response_is_reconciled_using_the_published_proposal() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let (log, dir) = start(&store).await?;
    let proposal = log.prepare(None, &dir, false)?;
    let point = FailpointKind::ManifestCasResponse;
    let faults = store.fault_injector();
    faults.add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost ack".into()),
    ));
    let root = log.commit(&proposal).await?;
    assert_eq!(faults.fired_count(point), 1);
    let slot = store.manifest_epoch_key(NS, 1);
    assert_eq!(store.get_bytes(&slot).await?, Some(proposal.bytes()));
    let cold = RootLog::bind(client(&objects), NS).await?;
    assert_eq!(cold.resolve(&proposal).await?, root);
    assert_eq!(cold.latest().await?, Some(root));
    Ok(())
}

#[tokio::test]
async fn missing_acknowledgement_read_keeps_objects_for_later_resolution() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let proposal = log.prepare(None, &dir, false)?;
    let point = FailpointKind::ReadGet;
    store.fault_injector().add_rule(
        FaultRule::once(point, FaultAction::NotFound)
            .with_key_contains("manifests/000000000001.json"),
    );
    assert!(matches!(
        log.commit(&proposal).await,
        Err(KallimaError::CommitUnknown(_))
    ));
    assert_eq!(store.fault_injector().fired_count(point), 1);
    let root = log.resolve(&proposal).await?;
    assert_eq!(root.directory(), dir.root());
    assert_eq!(log.latest().await?, Some(root));
    assert_eq!(store.metrics().deletes, 0);
    Ok(())
}

#[tokio::test]
async fn a_missing_live_parent_invalidates_the_tip() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let (log, dir) = start(&store).await?;
    let first = log.commit(&log.prepare(None, &dir, false)?).await?;
    let second = log.commit(&log.prepare(Some(&first), &dir, false)?).await?;
    let proposal = log.prepare(Some(&second), &dir, false)?;
    let tip = log.commit(&proposal).await?;
    assert_eq!(tip.checkpoint_epoch(), 0);
    store.delete_key(&store.manifest_epoch_key(NS, 2)).await?;
    assert!(RootLog::bind(client(&objects), NS).await.is_err());
    assert!(log.latest().await.is_err());
    assert!(matches!(
        log.resolve(&proposal).await,
        Err(KallimaError::CommitUnknown(_))
    ));
    assert_eq!(
        store.get_bytes(&store.manifest_epoch_key(NS, 3)).await?,
        Some(proposal.bytes())
    );
    Ok(())
}

#[tokio::test]
async fn delayed_creates_cannot_reclaim_retired_slots() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let (log, dir) = start(&store).await?;
    let late_first = log.prepare(None, &dir, false)?;
    let first = log.commit(&log.prepare(None, &dir, false)?).await?;
    let fork = dir.split(1, 20).await?;
    let late_second = log.prepare(Some(&first), &fork, false)?;
    let next = dir.split(1, 10).await?;
    let second = log
        .commit(&log.prepare(Some(&first), &next, false)?)
        .await?;
    let checkpoint = log
        .commit(&log.prepare(Some(&second), &next, true)?)
        .await?;
    assert_eq!((checkpoint.epoch(), checkpoint.checkpoint_epoch()), (3, 2));
    for epoch in 1..=2 {
        store
            .delete_key(&store.manifest_epoch_key(NS, epoch))
            .await?;
    }
    let cold = RootLog::bind(client(&objects), NS).await?;
    assert_eq!(cold.latest().await?, Some(checkpoint.clone()));

    // A delayed conditional PUT can now succeed, including at the anchor itself.
    for (epoch, late) in [(1, late_first), (2, late_second)] {
        let slot = store.manifest_epoch_key(NS, epoch);
        store.put_create(&slot, late.bytes()).await?;
        let reader = RootLog::bind(client(&objects), NS).await?;
        // Resume a verifier that listed this slot before the checkpoint won.
        let (tip, proof) = reader.verify_from(epoch, Some(epoch), true).await?;
        assert_eq!(tip, checkpoint);
        assert!(proof.is_none());
        assert!(matches!(
            reader.resolve(&late).await,
            Err(KallimaError::CommitUnknown(_))
        ));
        assert_eq!(reader.latest().await?, Some(checkpoint.clone()));
    }
    Ok(())
}

#[tokio::test]
async fn legacy_clients_reject_v4_and_experimental_commits_never_upgrade_v3() -> TestResult {
    use crate::storage::manifest::{create_initial_manifest, load_latest_manifest, Manifest};
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let proposal = log.prepare(None, &dir, false)?;
    let first = log.commit(&proposal).await?;
    assert!(matches!(
        load_latest_manifest(&store, NS).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert_eq!(log.recover(proposal.bytes()).await?, first);
    let mut damaged = proposal.bytes().to_vec();
    damaged[0] ^= 1;
    assert!(log.recover(damaged.into()).await.is_err());

    create_initial_manifest(&store, "legacy", &Manifest::new_empty("legacy", 0)).await?;
    let before = store.metrics();
    assert!(RootLog::bind(store.clone(), "legacy").await.is_err());
    assert_eq!(store.metrics().puts, before.puts);
    assert_eq!(store.metrics().deletes, before.deletes);
    Ok(())
}
mod adaptive;
mod gc;
mod point_commit;
mod topology;
