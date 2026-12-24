use super::*;
use crate::storage::wal::{WalBatch, WalOp};

const SPLIT: TopologyChange = TopologyChange::Split {
    parent: 1,
    at: 1 << 63,
};
const MERGE: TopologyChange = TopologyChange::Merge { left: 2, right: 3 };

async fn seed(log: &RootLog, dir: &Directory) -> Result<Root> {
    let first = log.commit(&log.prepare(None, dir, false)?).await?;
    let batch = WalBatch {
        seq: 1,
        written_at_ms: 1,
        ops: vec![WalOp::Delete { id: "doc".into() }],
    };
    log.commit(
        &log.stage_batch(&first, dir, batch, "{}".into(), None)
            .await?,
    )
    .await
}

#[tokio::test]
async fn one_split_wins_and_recovery_does_not_allocate_new_partitions() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    let base = seed(&log, &dir).await?;
    let a = log.prepare_switch(SPLIT).await?;
    let b = log
        .prepare_switch(TopologyChange::Split { parent: 1, at: 10 })
        .await?;
    let point = FailpointKind::ManifestCasResponse;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost".into()),
    ));
    let new = log.commit(&a).await?;
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert_eq!(new.wal_seq(), base.wal_seq());
    assert_eq!(new.stream_heads(), base.stream_heads());
    assert_eq!(new, log.recover(a.bytes()).await?);
    assert!(matches!(
        log.commit(&b).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let before = store.metrics();
    assert!(log.switch(SPLIT).await.is_err());
    assert!(log
        .switch(TopologyChange::Merge { left: 3, right: 2 })
        .await
        .is_err());
    assert_eq!(store.metrics().puts, before.puts);
    let merged = log.switch(MERGE).await?;
    let routes = Directory::open(store, NS, log.generation(), merged.directory().clone()).await?;
    assert_eq!(routes.epoch(), 2);
    assert_eq!(routes.partition(0), 4);
    assert_eq!(routes.partition(u64::MAX), 4);
    Ok(())
}

#[tokio::test]
async fn empty_intermediate_routes_are_collectible_but_closed_wal_routes_are_not() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let (log, dir) = start(&store).await?;
    seed(&log, &dir).await?;
    let split = log.switch(SPLIT).await?;
    let merged = log.switch(MERGE).await?;
    let active = Directory::open(
        store.clone(),
        NS,
        log.generation(),
        merged.directory().clone(),
    )
    .await?;
    log.commit(&log.prepare(Some(&merged), &active, true)?)
        .await?;
    let plan = log.plan_gc(i64::MAX, 0).await?;
    let protected = dir.root().objects().next().ok_or("missing page")?;
    let unused = split.directory().objects().next().ok_or("missing page")?;
    assert!(plan.candidates().any(|k| k == unused));
    assert!(!plan
        .candidates()
        .any(|k| k == protected || k.starts_with("streams/")));
    log.quarantine(&plan).await?;
    log.sweep().await?;
    let cold = RootLog::bind(client(&objects), NS).await?;
    let latest = cold.latest().await?.ok_or("missing checkpoint")?;
    assert_eq!(latest.wal_seq(), 1);
    assert_eq!(latest.stream_heads(), &BTreeMap::from([(1, 1)]));
    let path = store.key(&format!("ns/{NS}/{protected}"));
    store.delete_key(&path).await?;
    let n = store.metrics().deletes;
    assert!(cold.latest().await.is_err());
    assert!(cold.plan_gc(i64::MAX, 0).await.is_err());
    assert_eq!(store.metrics().deletes, n);
    Ok(())
}
