use super::*;

const NOW: i64 = i64::MAX;
const FIRST: &str = "manifests/000000000001.json";

async fn first_page(
    store: &StorageClient,
) -> std::result::Result<String, Box<dyn std::error::Error>> {
    let prefix = format!("ns/{NS}/");
    let pages = store
        .list_prefix(&store.key(&format!("{prefix}routing")))
        .await?;
    assert_eq!(pages.len(), 1);
    Ok(pages[0]
        .as_ref()
        .strip_prefix(&prefix)
        .ok_or("wrong prefix")?
        .to_owned())
}

#[tokio::test]
async fn publication_and_quarantine_compete_for_the_same_slot() -> TestResult {
    for gc_first in [false, true] {
        let objects = Arc::new(InMemory::new());
        let store = client(&objects);
        let (writer, dir) = start(&store).await?;
        let base = writer.commit(&writer.prepare(None, &dir, false)?).await?;
        let gc = RootLog::bind(client(&objects), NS).await?;
        let empty = gc.plan_gc(NOW, 0).await?;
        assert_eq!(empty.candidates().count(), 0);
        assert!(gc.quarantine(&empty).await.is_err());

        let split = dir.split(1, 50).await?;
        let publish = writer.prepare(Some(&base), &split, false)?;
        let plan = gc.plan_gc(NOW, 0).await?;
        let paths = plan.candidates().collect::<Vec<_>>();
        assert_eq!(paths.len(), 1);
        assert!(paths[0].starts_with("routing/"));
        let staged = store.key(&format!("ns/{NS}/{}", paths[0]));
        assert_eq!(gc.latest().await?, Some(base));
        if gc_first {
            let barrier = gc.quarantine(&plan).await?;
            assert!(writer.commit(&publish).await.is_err());
            // Re-preparing the same staged page must not bypass the barrier.
            if let Ok(rebased) = writer.prepare(Some(&barrier), &split, false) {
                assert!(writer.commit(&rebased).await.is_err());
            }
            assert!(store.exists(&staged).await?);
            assert_eq!(gc.sweep().await?, 1);
            assert!(!store.exists(&staged).await?);
            assert_eq!(
                gc.latest().await?.ok_or("missing head")?.directory(),
                dir.root()
            );
        } else {
            let winner = writer.commit(&publish).await?;
            assert!(gc.quarantine(&plan).await.is_err());
            assert!(store.exists(&staged).await?);
            assert_eq!(gc.latest().await?, Some(winner));
            assert_eq!(gc.plan_gc(NOW, 0).await?.candidates().count(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn each_protection_preserves_the_exact_retired_root_and_its_old_leaf() -> TestResult {
    for kind in [Protection::Snapshot, Protection::Restore, Protection::Task] {
        let objects = Arc::new(InMemory::new());
        let store = client(&objects);
        let (log, dir) = start(&store).await?;
        let page = first_page(&store).await?;
        let first = log.commit(&log.prepare(None, &dir, false)?).await?;
        let pin = log.protect("hold", first.epoch(), kind).await?;
        let split = dir.split(1, 50).await?;
        let checkpoint = log.commit(&log.prepare(Some(&pin), &split, true)?).await?;
        assert!(checkpoint.checkpoint_epoch() >= first.epoch());
        let cold = RootLog::bind(client(&objects), NS).await?;
        let held = cold.plan_gc(NOW, 0).await?;
        assert!(!held.candidates().any(|key| key == FIRST || key == page));
        assert_eq!(cold.protected("hold").await?, first);

        let released = cold.release("hold").await?;
        cold.commit(&cold.prepare(Some(&released), &split, true)?)
            .await?;
        assert!(cold.protected("hold").await.is_err());
        let free = cold.plan_gc(NOW, 0).await?;
        assert!(free.candidates().any(|key| key == FIRST));
        assert!(free.candidates().any(|key| key == page));
        cold.quarantine(&free).await?;
        assert_eq!(cold.sweep().await?, free.candidates().count());
        assert!(!store.exists(&store.manifest_epoch_key(NS, 1)).await?);
        assert!(!store.exists(&store.key(&format!("ns/{NS}/{page}"))).await?);
        assert_eq!(
            log.latest().await?.ok_or("missing head")?.directory(),
            split.root()
        );
    }
    Ok(())
}

#[tokio::test]
async fn retention_follows_the_parent_even_across_a_checkpoint() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    log.commit(&log.prepare(None, &dir, false)?).await?;
    let page = first_page(&store).await?;
    let kept = log.retain(1).await?;
    let key = format!("manifests/{:012}.json", kept.epoch());
    let split = dir.split(1, 50).await?;
    let head = log.commit(&log.prepare(Some(&kept), &split, true)?).await?;
    let held = log.plan_gc(NOW, 0).await?;
    assert!(!held.candidates().any(|p| p == page || p == key));
    log.commit(&log.prepare(Some(&head), &split, true)?).await?;
    let free = log.plan_gc(NOW, 0).await?;
    assert!(free.candidates().any(|p| p == page));
    assert!(free.candidates().any(|p| p == key));
    Ok(())
}

#[tokio::test]
async fn damaged_pinned_dependency_stops_sweep_before_any_delete() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let page = first_page(&store).await?;
    log.commit(&log.prepare(None, &dir, false)?).await?;
    let pin = log.protect("hold", 1, Protection::Snapshot).await?;
    let split = dir.split(1, 50).await?;
    log.commit(&log.prepare(Some(&pin), &split, true)?).await?;
    let _orphan = dir.split(1, 70).await?;
    let plan = log.plan_gc(NOW, 0).await?;
    assert!(plan.candidates().any(|p| p.starts_with("routing/")));
    log.quarantine(&plan).await?;
    let point = FailpointKind::ReadGet;
    let damage = FaultAction::FlipBitRead {
        byte_offset: 0,
        bit_mask: 1,
    };
    store
        .fault_injector()
        .add_rule(FaultRule::once(point, damage).with_key_contains(page));
    assert!(log.sweep().await.is_err());
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert_eq!(store.metrics().deletes, 0);
    assert_eq!(log.sweep().await?, plan.candidates().count());
    assert_eq!(log.protected("hold").await?.epoch(), 1);
    Ok(())
}

#[tokio::test]
async fn uncertain_barrier_and_failed_delete_can_be_recovered_cold() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let (log, dir) = start(&store).await?;
    log.commit(&log.prepare(None, &dir, false)?).await?;
    let _orphan = dir.split(1, 50).await?;
    let before = store.metrics();
    let young = log.plan_gc(NOW, i64::MAX as u64).await?;
    assert_eq!(young.candidates().count(), 0);
    let plan = log.plan_gc(NOW, 0).await?;
    assert_eq!(plan.candidates().count(), 1);
    assert_eq!(store.metrics().puts, before.puts);
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains("manifests/000000000002.json"),
    );
    assert!(matches!(
        log.quarantine(&plan).await,
        Err(KallimaError::CommitUnknown(_))
    ));
    assert_eq!(store.metrics().deletes, 0);

    let retry = client(&objects);
    let gc = RootLog::bind(retry.clone(), NS).await?;
    retry.fault_injector().add_rule(FaultRule::once(
        FailpointKind::GcDelete,
        FaultAction::StorageError("delete interrupted".into()),
    ));
    assert!(gc.sweep().await.is_err());
    assert_eq!(
        retry.fault_injector().fired_count(FailpointKind::GcDelete),
        1
    );
    let recovered = RootLog::bind(client(&objects), NS).await?;
    assert_eq!(recovered.sweep().await?, 1);
    assert_eq!(recovered.plan_gc(NOW, 0).await?.candidates().count(), 0);
    Ok(())
}

#[tokio::test]
async fn neither_revoked_attempts_nor_defeated_edits_can_be_reintroduced() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let first = log.commit(&log.prepare(None, &dir, false)?).await?;
    let edit = dir.split(1, 50).await?;
    let stale = log.prepare(Some(&first), &edit, false)?;
    let held = log.protect("attempt-1", 1, Protection::Task).await?;
    assert!(log.commit(&stale).await.is_err());
    assert!(log.prepare(Some(&held), &edit, false).is_err());
    let output = dir.split(1, 60).await?;
    let protected = log.protect_output("attempt-1", &output).await?;
    let pending = log.prepare(Some(&protected), &output, false)?;
    let released = log.release("attempt-1").await?;
    assert!(log.commit(&pending).await.is_err());
    assert!(log.protect("attempt-1", 1, Protection::Task).await.is_err());
    assert!(log.prepare(Some(&released), &output, false).is_err());
    let reopened =
        Directory::open(store.clone(), NS, log.generation(), output.root().clone()).await?;
    assert!(log.prepare(Some(&released), &reopened, false).is_err());
    let plan = log.plan_gc(NOW, 0).await?;
    assert_eq!(plan.candidates().count(), 2);
    log.quarantine(&plan).await?;
    assert_eq!(log.sweep().await?, 2);
    Ok(())
}

#[tokio::test]
async fn a_recreated_retired_slot_requires_a_new_plan_before_deletion() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let loser = log.prepare(None, &dir, false)?;
    let winner = log.commit(&log.prepare(None, &dir, false)?).await?;
    log.commit(&log.prepare(Some(&winner), &dir, true)?).await?;
    let plan = log.plan_gc(NOW, 0).await?;
    let barrier = log.quarantine(&plan).await?;
    // A partial attempt deleted this slot. A delayed writer recreated it.
    let slot = store.manifest_epoch_key(NS, 1);
    store.delete_key(&slot).await?;
    store.put_create(&slot, loser.bytes()).await?;
    let before = store.metrics().deletes;
    assert!(log.sweep().await.is_err());
    assert!(log.cancel_gc(&winner).await.is_err());
    log.cancel_gc(&barrier).await?;
    assert_eq!(store.metrics().deletes, before);
    assert!(matches!(
        log.resolve(&loser).await,
        Err(KallimaError::CommitUnknown(_))
    ));
    let renewed = log.plan_gc(NOW, 0).await?;
    assert_eq!(renewed.candidates().collect::<Vec<_>>(), vec![FIRST]);
    log.quarantine(&renewed).await?;
    assert!(log.cancel_gc(&barrier).await.is_err());
    assert_eq!(log.sweep().await?, 1);
    assert!(!store.exists(&slot).await?);
    Ok(())
}
