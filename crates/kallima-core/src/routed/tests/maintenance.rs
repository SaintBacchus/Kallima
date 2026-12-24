use super::*;
use crate::storage::root_chain::{MaintenanceBudget, MaintenanceOutcome::*, MaintenancePool};
use std::future::{poll_fn, Future};
use std::task::Poll;

fn limits(scratch_bytes: u64) -> MaintenanceBudget {
    MaintenanceBudget {
        jobs: 1,
        scratch_bytes,
        read_bytes_per_sec: 1 << 24,
        write_bytes_per_sec: 1 << 23,
    }
}

#[tokio::test]
async fn disk_backpressure_preserves_backlog_and_one_event_drains_it() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    for i in 0..3 {
        writer
            .write(
                &[
                    put(LEFT, WriteCondition::None),
                    put(RIGHT, WriteCondition::None),
                ],
                i + 10,
            )
            .await?;
    }
    let (input, expected) = writer.replay().await?;
    let pool = MaintenancePool::new(limits(1))?;
    let first = writer.log.maintain(&pool, 1, 4096).await?;
    assert_eq!(
        (first.outcome, first.pending_before, first.pending_after),
        (Backpressure, 3, 3)
    );
    assert_eq!(first.written_bytes, 0);
    assert_eq!(pool.usage(), (0, 0));
    assert_eq!(writer.replay().await?.0, input);

    pool.configure(limits(1 << 20))?;
    let point = FailpointKind::RunPut;
    store.fault_injector().add_rule(FaultRule::once(
        point,
        FaultAction::StorageError("failed upload".into()),
    ));
    assert!(writer.log.maintain(&pool, 1, 4096).await.is_err());
    assert_eq!(pool.usage(), (0, 0));
    assert_eq!(writer.replay().await?.0, input);

    let done = writer.log.maintain(&pool, 1, 4096).await?;
    assert_eq!(
        (done.outcome, done.pending_before, done.pending_after),
        (Published, 3, 0)
    );
    assert!(done.scratch_peak_bytes > 0 && done.scratch_peak_bytes <= 1 << 20);
    assert!(done.read_bytes > 0 && done.written_bytes > 0 && done.throttle_us > 0);
    let before = store.metrics();
    let idle = writer.log.maintain(&pool, 1, 4096).await?;
    assert_eq!(
        (idle.outcome, idle.scratch_peak_bytes, idle.written_bytes),
        (Idle, 0, 0)
    );
    assert_eq!(store.metrics().puts, before.puts);
    assert!(store.metrics().bg_io_ops > 0);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.replay().await?.1, expected);
    Ok(())
}

#[tokio::test]
async fn cancellation_releases_work_and_concurrent_writes_win_without_waiting_for_a_job(
) -> TestResult {
    let objects = Arc::new(InMemory::new());
    let main = client(&objects);
    let writer = start(&main).await?;
    writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
    let bg = client(&objects);
    let log = RootLog::bind(bg.clone(), NS).await?;
    let pool = MaintenancePool::new(limits(1 << 20))?;
    let point = FailpointKind::RunPut;
    for turn in 1..=2 {
        bg.fault_injector()
            .add_rule(FaultRule::once(point, FaultAction::SlowTailMs(10)));
        let mut run = Box::pin(log.maintain(&pool, 1, 4096));
        poll_fn(|cx| {
            assert!(run.as_mut().poll(cx).is_pending());
            if bg.fault_injector().fired_count(point) == turn {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        assert_eq!(pool.usage().0, 1);
        assert!(log.maintain(&pool, 1, 4096).await.is_err());
        if turn == 1 {
            drop(run);
        } else {
            writer
                .write(&[put(RIGHT, WriteCondition::None)], 20)
                .await?;
            let report = run.await?;
            assert_eq!((report.outcome, report.pending_after), (Conflict, 2));
        }
        assert_eq!(pool.usage(), (0, 0));
    }
    assert_eq!(main.metrics().bg_io_ops, 0);
    let done = log.maintain(&pool, 1, 4096).await?;
    assert_eq!((done.outcome, done.pending_after), (Published, 0));
    assert_eq!(writer.replay().await?.1.len(), 2);
    Ok(())
}
