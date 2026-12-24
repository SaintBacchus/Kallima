use super::*;
use crate::storage::routing::hash_id;
use crate::storage::wal::{WalBatch, WalOp};
use RoutingDecision::*;
use RoutingHold::*;
use TopologyChange::*;

const LEFT: &str = "Kallima";
const RIGHT: &str = "雪🦋";

fn policy() -> RoutingPolicy {
    RoutingPolicy {
        high: WindowLoad {
            writes: 4,
            bytes: 100,
        },
        low: WindowLoad {
            writes: 1,
            bytes: 10,
        },
        split_windows: 2,
        merge_windows: 2,
        cooldown_windows: 1,
        max_partitions: 4,
        max_pending_bytes: 1 << 20,
        max_pending_batches: 4,
        max_history: 4,
    }
}

fn pool(jobs: usize) -> Result<MaintenancePool> {
    MaintenancePool::new(MaintenanceBudget {
        jobs,
        scratch_bytes: 1 << 20,
        read_bytes_per_sec: 1 << 30,
        write_bytes_per_sec: 1 << 30,
    })
}

async fn fixture() -> Result<(Arc<StorageClient>, RootLog, Directory)> {
    let store = client(&Arc::new(InMemory::new()));
    let (log, dir) = start(&store).await?;
    log.commit(&log.prepare(None, &dir, false)?).await?;
    Ok((store, log, dir))
}

fn traffic(auto: &mut AdaptiveRouting) -> Result<()> {
    for id in [LEFT, RIGHT, LEFT, RIGHT] {
        auto.record(id, 1)?;
    }
    Ok(())
}

fn calls(s: &StorageClient) -> u64 {
    let m = s.metrics();
    m.lists + m.puts + m.gets + m.range_gets + m.deletes
}

#[tokio::test]
async fn sustained_load_cooldown_and_cold_neighbors_drive_one_change_at_a_time() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let mut a = AdaptiveRouting::new(policy(), &dir)?;
    let p = pool(1)?;
    let normal = RoutingPressure::default();
    let before = calls(&store);
    for w in [0, 2] {
        traffic(&mut a)?;
        assert_eq!(a.finish(&log, &p, w, normal).await?, Held(Warming));
    }
    assert!(a.finish(&log, &p, 2, normal).await.is_err());
    assert!(a.finish(&log, &p, 1, normal).await.is_err());
    assert_eq!(calls(&store), before);
    traffic(&mut a)?;
    let at = ((hash_id(LEFT) >> 58) + 1) << 58;
    let point = FailpointKind::ManifestCasResponse;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("lost".into()),
    ));
    assert_eq!(
        a.finish(&log, &p, 3, normal).await?,
        Changed(Split { parent: 1, at })
    );
    assert_eq!(store.fault_injector().fired_count(point), 1);
    assert!(store.metrics().bg_io_ops > 0);
    let current = log.latest().await?.ok_or("root")?;
    let next = Directory::open(
        store.clone(),
        NS,
        log.generation(),
        current.directory().clone(),
    )
    .await?;
    assert_eq!((next.route(LEFT), next.route(RIGHT)), (2, 3));
    let mut cold = AdaptiveRouting::new(policy(), &next)?;
    let before = calls(&store);
    assert_eq!(cold.finish(&log, &p, 4, normal).await?, Held(Cooldown));
    assert_eq!(a.finish(&log, &p, 4, normal).await?, Held(Cooldown));
    assert_eq!(a.finish(&log, &p, 5, normal).await?, Held(Warming));
    // Each child individually fits the low watermark, their sum does not.
    a.record(LEFT, 5)?;
    a.record(RIGHT, 5)?;
    assert_eq!(a.finish(&log, &p, 6, normal).await?, Held(Stable));
    a.record(RIGHT, 10)?;
    assert_eq!(a.finish(&log, &p, 7, normal).await?, Held(Warming));
    assert_eq!(calls(&store), before);
    assert_eq!(
        a.finish(&log, &p, 8, normal).await?,
        Changed(Merge { left: 2, right: 3 })
    );
    assert_eq!(p.usage(), (0, 0));
    let end = log.latest().await?.ok_or("root")?;
    assert_eq!((end.epoch(), end.wal_seq()), (3, 0));
    Ok(())
}

#[tokio::test]
async fn pressure_skew_and_partition_limit_do_no_remote_work() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let mut policy = policy();
    policy.max_partitions = 1;
    let mut a = AdaptiveRouting::new(policy, &dir)?;
    let p = pool(1)?;
    let before = calls(&store);
    let normal = RoutingPressure::default();
    assert!(a.record("", 1).is_err());
    for (w, pressure, expected) in [
        (0, normal, Warming),
        (
            1,
            RoutingPressure {
                root_saturated: true,
                ..normal
            },
            RootSaturated,
        ),
        (2, normal, Warming),
        (
            3,
            RoutingPressure {
                maintenance_backlog: true,
                ..normal
            },
            Backlog,
        ),
        (
            4,
            RoutingPressure {
                io_limited: true,
                ..normal
            },
            IoLimited,
        ),
        (5, normal, Warming),
        (6, normal, PartitionLimit),
    ] {
        traffic(&mut a)?;
        assert_eq!(a.finish(&log, &p, w, pressure).await?, Held(expected));
    }
    for w in 7..11 {
        for _ in 0..10 {
            a.record(LEFT, u64::MAX)?;
        }
        assert_eq!(a.finish(&log, &p, w, normal).await?, Held(Skewed));
    }
    for id in [LEFT, LEFT, RIGHT, RIGHT] {
        a.record(id, if id == LEFT { 500 } else { 1 })?;
    }
    assert_eq!(a.finish(&log, &p, 11, normal).await?, Held(Skewed));
    assert_eq!(calls(&store), before);
    Ok(())
}

#[tokio::test]
async fn byte_pressure_and_background_permits_gate_publication() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let mut cfg = policy();
    cfg.split_windows = 1;
    let mut a = AdaptiveRouting::new(cfg, &dir)?;
    let before = calls(&store);
    let normal = RoutingPressure::default();
    for w in 0..2 {
        a.record(LEFT, 20)?;
        a.record(RIGHT, 80)?;
        let d = a.finish(&log, &pool(w as usize)?, w, normal).await?;
        if w == 0 {
            assert_eq!(d, Held(Busy));
            assert_eq!(calls(&store), before);
        } else {
            assert!(matches!(d, Changed(Split { parent: 1, .. })));
        }
    }
    let mut stale = AdaptiveRouting::new(cfg, &dir)?;
    traffic(&mut stale)?;
    let puts = store.metrics().puts;
    assert!(matches!(
        stale.finish(&log, &pool(1)?, 0, normal).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(store.metrics().puts, puts);
    Ok(())
}

#[tokio::test]
async fn real_backlog_build_and_retired_directories_fence_splits_until_compaction() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let base = log.latest().await?.ok_or("root")?;
    let batch = WalBatch {
        seq: 1,
        written_at_ms: 5,
        ops: vec![WalOp::Delete { id: LEFT.into() }],
    };
    let next = log
        .stage_batch(&base, &dir, batch, r#"{"quota":{}}"#.into(), None)
        .await?;
    let head = log.commit(&next).await?;
    let cfg = RoutingPolicy {
        split_windows: 1,
        cooldown_windows: 0,
        ..policy()
    };
    let p = pool(1)?;
    let normal = RoutingPressure::default();
    let puts = store.metrics().puts;
    for settings in [
        RoutingPolicy {
            max_pending_bytes: head.pending_bytes(),
            ..cfg
        },
        RoutingPolicy {
            max_pending_batches: 1,
            ..cfg
        },
    ] {
        let mut a = AdaptiveRouting::new(settings, &dir)?;
        traffic(&mut a)?;
        assert_eq!(a.finish(&log, &p, 1, normal).await?, Held(Backlog));
    }
    assert_eq!(store.metrics().puts, puts);
    let task = log.begin_build(vec![], 10, 1024).await?;
    let mut a = AdaptiveRouting::new(cfg, &dir)?;
    traffic(&mut a)?;
    assert_eq!(a.finish(&log, &p, 2, normal).await?, Held(Busy));
    log.cancel_build(&task).await?;
    traffic(&mut a)?;
    assert!(matches!(
        a.finish(&log, &p, 3, normal).await?,
        Changed(Split { .. })
    ));
    let split = log.latest().await?.ok_or("root")?;
    assert_eq!((split.routing_history(), split.wal_seq()), (1, 1));
    let changed = Directory::open(
        store.clone(),
        NS,
        log.generation(),
        split.directory().clone(),
    )
    .await?;
    let mut a = AdaptiveRouting::new(
        RoutingPolicy {
            merge_windows: 1,
            max_history: 1,
            ..cfg
        },
        &changed,
    )?;
    assert_eq!(a.finish(&log, &p, 4, normal).await?, Held(Backlog));
    assert_eq!(
        log.maintain(&p, 10, 1024).await?.outcome,
        MaintenanceOutcome::Published
    );
    assert!(matches!(
        a.finish(&log, &p, 5, normal).await?,
        Changed(Merge { .. })
    ));
    let end = log.latest().await?.ok_or("root")?;
    assert_eq!(
        (end.routing_history(), end.pending_bytes(), end.wal_seq()),
        (0, 0, 1)
    );
    Ok(())
}

#[tokio::test]
async fn reject_bad_policies_and_foreign_generations_before_io() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let mut bad = policy();
    bad.low.writes = bad.high.writes;
    assert!(AdaptiveRouting::new(bad, &dir).is_err());
    assert!(AdaptiveRouting::new(
        RoutingPolicy {
            merge_windows: 0,
            ..policy()
        },
        &dir
    )
    .is_err());
    let mut a = AdaptiveRouting::new(policy(), &dir)?;
    store.retire_namespace(NS, log.generation()).await?;
    let replacement = RootLog::bind(store.clone(), NS).await?;
    let before = calls(&store);
    traffic(&mut a)?;
    assert!(matches!(
        a.finish(&replacement, &pool(1)?, 1, RoutingPressure::default())
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(calls(&store), before);
    Ok(())
}

#[tokio::test]
async fn duplicate_windows_cannot_supply_traffic_for_a_later_empty_window() -> TestResult {
    let (store, log, dir) = fixture().await?;
    let before = calls(&store);
    let p = pool(1)?;
    let mut a = AdaptiveRouting::new(policy(), &dir)?;
    let normal = RoutingPressure::default();
    traffic(&mut a)?;
    assert_eq!(a.finish(&log, &p, 1, normal).await?, Held(Warming));
    traffic(&mut a)?;
    assert!(a.finish(&log, &p, 1, normal).await.is_err());
    assert_eq!(a.finish(&log, &p, 2, normal).await?, Held(Stable));
    assert_eq!(calls(&store), before);
    Ok(())
}

#[tokio::test]
async fn merging_an_unrelated_cold_pair_frees_a_slot_for_a_hot_range() -> TestResult {
    let (store, log, _) = fixture().await?;
    log.switch(Split {
        parent: 1,
        at: 1 << 63,
    })
    .await?;
    let root = log
        .switch(Split {
            parent: 3,
            at: 3 << 62,
        })
        .await?;
    let dir = Directory::open(store, NS, log.generation(), root.directory().clone()).await?;
    let mut a = AdaptiveRouting::new(
        RoutingPolicy {
            max_partitions: 3,
            cooldown_windows: 0,
            ..policy()
        },
        &dir,
    )?;
    let p = pool(1)?;
    // Both keys are in the low half but far enough apart to split it.
    let key = |quarter| {
        (0..500)
            .map(|i| i.to_string())
            .find(|s| hash_id(s) >> 62 == quarter)
            .ok_or("no key")
    };
    let keys = [key(0)?, key(1)?];
    for w in 0..4 {
        for id in keys.iter().cycle().take(4) {
            a.record(id, 1)?;
        }
        let d = a.finish(&log, &p, w, RoutingPressure::default()).await?;
        match w {
            1 => assert_eq!(d, Changed(Merge { left: 4, right: 5 })),
            3 => assert!(matches!(d, Changed(Split { parent: 2, .. }))),
            _ => assert_eq!(d, Held(Warming)),
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_moving_hotspot_needs_a_common_cut_across_the_entire_streak() -> TestResult {
    let (_, log, dir) = fixture().await?;
    let mut a = AdaptiveRouting::new(policy(), &dir)?;
    let p = pool(1)?;
    let normal = RoutingPressure::default();
    for (w, half) in [0u64, 1, 0, 1, 1].into_iter().enumerate() {
        for quarter in [2 * half, 2 * half + 1] {
            let id = (0..500)
                .map(|i| i.to_string())
                .find(|s| hash_id(s) >> 62 == quarter)
                .ok_or("key")?;
            a.record(&id, 50)?;
        }
        let d = a.finish(&log, &p, w as u64, normal).await?;
        if w < 4 {
            assert_eq!(d, Held(Warming));
        } else {
            assert!(matches!(d,Changed(Split{parent:1,at}) if at>1<<63));
        }
    }
    Ok(())
}
