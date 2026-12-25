use super::*;
use crate::clock::{ManualClock, SystemClock};
use crate::runtime::with_exec_context;
use crate::storage::StorageClient;

const FG: IoPriority = IoPriority::Foreground;

fn config(limit: usize) -> IoConfig {
    IoConfig {
        adaptive_ranges: true,
        max_parallel_ranges: limit,
        max_prewarm_concurrency: 16,
        range_coalesce_gap_bytes: 0,
        max_bg_bytes_per_sec: 0,
        ..IoConfig::default()
    }
}

fn attach(io: &IoScheduler, limit: u64) -> Arc<MemoryManager> {
    let mem = MemoryManager::new(limit);
    io.attach_runtime(
        mem.clone(),
        ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    mem
}

#[tokio::test]
async fn delayed_ranges_share_one_window_across_segments_and_prefetch() -> Result<()> {
    for (adaptive, cap) in [(false, 8), (true, 8), (true, 16)] {
        let mut cfg = config(cap);
        cfg.adaptive_ranges = adaptive;
        let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?
            .with_simulated_get_delay(Duration::from_millis(20));
        let (a, b) = (client.key("a"), client.key("b"));
        let bytes = Bytes::from_static(b"0123456789abcdef");
        client.put_overwrite(&a, bytes.clone()).await?;
        client.put_overwrite(&b, bytes.clone()).await?;
        // This ordinary, complete read stands in for the segment footer.
        assert!(client.get_range(&a, 0..1).await?.is_some());
        let io = client.io_scheduler();
        if adaptive {
            assert_eq!(io.range_width(FG, 1), cap);
        } else {
            assert_eq!(io.shared.range_cost.window(16), 4);
        }
        let ranges = (0..8).map(|n| 2 * n..2 * n + 1).collect::<Vec<_>>();
        let ctx = ExecutionContext::default_system();
        let (first, second) = with_exec_context(ctx.clone(), async {
            tokio::try_join!(
                client.get_ranges_coalesced(&a, &ranges, FG),
                client.get_ranges_coalesced(&b, &ranges, IoPriority::Prewarm),
            )
        })
        .await?;
        for group in [first, second] {
            assert_eq!(group.len(), ranges.len());
            for (row, expected) in group.into_iter().zip(&ranges) {
                assert_eq!(&row.span, expected);
                assert_eq!(
                    row.data,
                    Some(bytes.slice(row.span.start as usize..row.span.end as usize))
                );
            }
        }
        let metrics = client.metrics();
        assert_eq!(metrics.range_gets, 17);
        assert_eq!(metrics.bytes_downloaded, 17);
        assert_eq!(metrics.peak_parallel_ranges, cap as u64);
        assert_eq!(ctx.range_slots(cap).available_permits(), cap);
    }
    Ok(())
}

#[tokio::test]
async fn cancellation_releases_active_and_waiting_ranges_in_both_modes(
) -> std::result::Result<(), tokio::time::error::Elapsed> {
    for (adaptive, cap, active) in [(false, 16, 16), (true, 16, 4), (true, 1, 1)] {
        let mut cfg = config(cap);
        cfg.adaptive_ranges = adaptive;
        let io = IoScheduler::new(cfg);
        let ctx = ExecutionContext::default_system();
        let mem = attach(&io, 1 << 20);
        let reads = (0..20)
            .map(|n| io.execute_range_dedup(n.to_string(), 0..1024, FG, futures::future::pending));
        let mut batch = Box::pin(with_exec_context(
            ctx.clone(),
            futures::future::join_all(reads),
        ));
        assert!(futures::poll!(&mut batch).is_pending());
        assert_eq!(io.inflight(FG), active);
        assert_eq!(mem.used_bytes(), active * 1024);
        ctx.cancel_token.cancel();
        let results = tokio::time::timeout(Duration::from_secs(1), batch).await?;
        assert!(results
            .iter()
            .all(|r| matches!(r, Err(KallimaError::Cancelled(_)))));
        assert_eq!(ctx.range_slots(cap).available_permits(), cap);
        assert_eq!(io.inflight(FG), 0);
        assert_eq!(mem.used_bytes(), 0);
        assert!(io.range_dedup.lock().is_ok_and(|g| g.is_empty()));
        assert_eq!(
            io.shared.inflight_byte_sem.available_permits(),
            io.shared.inflight_byte_max_permits as usize
        );
        assert!(ctx.range_window.try_enter(1).is_some());
    }
    Ok(())
}

#[tokio::test]
async fn an_active_deadline_releases_query_and_byte_permits(
) -> std::result::Result<(), tokio::time::error::Elapsed> {
    let clock = Arc::new(ManualClock::new(0));
    let ctx = ExecutionContext::builder(clock.clone())
        .timeout_ms(Some(1))
        .build();
    let io = IoScheduler::new(config(1));
    let read = io.execute_range_dedup("blocked".into(), 0..10, FG, futures::future::pending);
    let mut pending = Box::pin(with_exec_context(ctx.clone(), read));
    assert!(futures::poll!(&mut pending).is_pending());
    clock.advance_ms(1);
    let result = tokio::time::timeout(Duration::from_secs(1), pending).await?;
    assert!(matches!(result, Err(KallimaError::DeadlineExceeded { .. })));
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(ctx.range_slots(1).available_permits(), 1);
    assert!(ctx.range_window.try_enter(1).is_some());
    Ok(())
}

#[tokio::test]
async fn retry_and_hedge_cannot_bypass_limits_or_leak_after_throttling() -> Result<()> {
    let mut cfg = config(1);
    cfg.max_retries = 1;
    cfg.retry_base_ms = 1;
    cfg.hedged_read_delay_ms = 1;
    let io = IoScheduler::new(cfg);
    let calls = AtomicU64::new(0);
    let ctx = ExecutionContext::default_system();
    let result = with_exec_context(
        ctx.clone(),
        io.execute_range_dedup("retry".into(), 0..1, FG, || async {
            assert_eq!(io.inflight(FG), 1);
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                return Err(KallimaError::Storage("HTTP 429".into()));
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            Ok(Some(Bytes::from_static(b"x")))
        }),
    )
    .await?;
    assert_eq!(result, Some(Bytes::from_static(b"x")));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(io.retries(), 1);
    assert_eq!(io.hedged_reads(), 0);
    assert_eq!(ctx.range_slots(1).available_permits(), 1);

    let mut cfg = config(8);
    cfg.max_retries = 0;
    let io = IoScheduler::new(cfg);
    let fail = io.execute_range_dedup("503".into(), 0..1, FG, || async {
        Err(KallimaError::Storage("HTTP 503".into()))
    });
    assert!(fail.await.is_err());
    assert_eq!(io.range_width(FG, 1), 1);
    for _ in 0..16 {
        io.execute_range_dedup("retry".into(), 0..1, FG, || async {
            Ok(Some(Bytes::from_static(b"x")))
        })
        .await?;
    }
    assert_eq!(io.range_width(FG, 1), 4);
    Ok(())
}

#[tokio::test]
async fn remaining_bytes_and_memory_bound_admission_and_oversize_reads() -> Result<()> {
    let mut cfg = config(16);
    cfg.max_inflight_bytes = 9;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?;
    let io = client.io_scheduler();
    let ctx = ExecutionContext::default_system();
    let read = |n: u64| io.execute_range_dedup(n.to_string(), 0..n, FG, futures::future::pending);
    let mut batch = Box::pin(with_exec_context(ctx.clone(), async {
        tokio::join!(read(5), read(4), read(1))
    }));
    assert!(futures::poll!(&mut batch).is_pending());
    assert_eq!(io.inflight(FG), 2);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 0);
    drop(batch);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 9);
    assert_eq!(ctx.range_slots(16).available_permits(), 16);
    let key = client.key("bytes");
    let data = Bytes::from_static(b"abcdefghijklmnopqrstuvwxyz");
    client.put_overwrite(&key, data.clone()).await?;
    let got = with_exec_context(ctx, client.get_range(&key, 2..25)).await?;
    assert_eq!(got, Some(data.slice(2..25)));
    assert_eq!(client.metrics().range_gets, 3);
    assert_eq!(client.metrics().bytes_downloaded, 23);
    assert_eq!(client.metrics().peak_parallel_ranges, 1);

    let io = IoScheduler::new(config(8));
    let mem = attach(&io, 1024);
    let ctx = ExecutionContext::default_system();
    let failed = io.execute_range_dedup("oversize".into(), 0..2048, FG, || async {
        panic!("an unreservable read must not start")
    });
    let err = with_exec_context(ctx.clone(), failed).await;
    assert!(matches!(err, Err(KallimaError::ResourceExhausted { .. })));
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(
        io.shared.inflight_byte_sem.available_permits(),
        io.shared.inflight_byte_max_permits as usize
    );
    assert_eq!(ctx.range_slots(8).available_permits(), 8);
    Ok(())
}

#[tokio::test]
async fn cancelling_a_live_hedge_returns_both_slots_and_byte_charges() {
    let mut cfg = config(2);
    cfg.hedged_read_delay_ms = 1;
    cfg.max_inflight_bytes = 8;
    let io = IoScheduler::new(cfg);
    let mem = attach(&io, 1024);
    let ctx = ExecutionContext::default_system();
    let both = tokio::sync::Notify::new();
    let read = io.execute_range_dedup("hedge".into(), 0..4, FG, || async {
        if io.inflight(FG) == 2 {
            both.notify_one();
        }
        futures::future::pending().await
    });
    let mut request = Box::pin(with_exec_context(ctx.clone(), read));
    tokio::select! {
        _ = &mut request => panic!("both replicas should be blocked"),
        r = tokio::time::timeout(Duration::from_secs(1), both.notified()) => assert!(r.is_ok(), "hedge did not start"),
    }
    assert_eq!(io.hedged_reads(), 1);
    assert_eq!(ctx.range_slots(2).available_permits(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 0);
    assert_eq!(mem.used_bytes(), 8);
    ctx.cancel_token.cancel();
    assert!(matches!(request.await, Err(KallimaError::Cancelled(_))));
    assert_eq!(ctx.range_slots(2).available_permits(), 2);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 8);
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(mem.used_bytes(), 0);
}

#[tokio::test]
async fn split_range_clamps_at_real_eof_but_never_masks_invalid_starts() -> Result<()> {
    for (limit, start, calls) in [(1, 4, 4), (3, 2, 2), (3, 1, 3), (4, 4, 1)] {
        let mut cfg = config(2);
        cfg.max_inflight_bytes = limit;
        let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?;
        let key = client.key("aligned");
        let data = Bytes::from_static(b"abcdefgh");
        client.put_overwrite(&key, data.clone()).await?;
        let got = client.get_range(&key, start..u64::MAX).await?;
        assert_eq!(got, Some(data.slice(start as usize..)));
        assert_eq!(client.metrics().range_gets, calls);
        assert_eq!(client.metrics().bytes_downloaded, 8 - start);
        assert!(client.get_range(&key, 8..256).await.is_err());
        assert!(client
            .get_range(&client.key("absent"), 0..256)
            .await?
            .is_none());
    }
    Ok(())
}

#[tokio::test]
async fn aligned_eof_on_plaintext_kenc_probe_needs_no_extra_request() -> Result<()> {
    let mut cfg = config(1);
    cfg.max_inflight_bytes = 64;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?;
    let key = client.key("plaintext");
    let data = Bytes::from(vec![b'x'; 128]);
    client.put_overwrite(&key, data.clone()).await?;
    let client = client.with_key_provider(Arc::new(crate::storage::InMemoryKeyProvider::empty()));
    assert_eq!(client.get_range(&key, 4..7).await?, Some(data.slice(4..7)));
    assert_eq!(client.metrics().range_gets, 3);
    assert_eq!(client.metrics().bytes_downloaded, 128 + 3);
    Ok(())
}

#[tokio::test]
async fn split_buffer_reserves_exactly_the_returned_length_and_one_chunk() -> Result<()> {
    use crate::storage::range_cost::assembly_buffer;
    const LIMIT: u64 = 64 * 1024;
    const LEN: u64 = 2 * LIMIT + 1;
    let mut buffer = assembly_buffer(LEN)?;
    let cap = buffer.capacity();
    buffer.resize(LEN as usize, 0);
    assert_eq!(cap as u64, LEN);
    assert_eq!(buffer.capacity(), cap);
    assert!(matches!(
        assembly_buffer(u64::MAX),
        Err(KallimaError::ResourceExhausted { .. })
    ));

    for budget in [LEN + LIMIT - 1, LEN + LIMIT] {
        let mut cfg = config(1);
        cfg.max_inflight_bytes = LIMIT;
        let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?;
        let key = client.key("limited");
        let data = Bytes::from(vec![0u8; LEN as usize]);
        client.put_overwrite(&key, data.clone()).await?;
        let io = client.io_scheduler();
        let mem = attach(io, budget);
        let result = client.get_range(&key, 0..(LEN + LIMIT)).await;
        if budget == LEN + LIMIT {
            assert_eq!(result?, Some(data));
            assert_eq!(client.metrics().range_gets, 3);
        } else {
            assert!(matches!(
                result,
                Err(KallimaError::ResourceExhausted { .. })
            ));
            assert_eq!(client.metrics().range_gets, 1);
        }
        assert_eq!(mem.used_bytes(), 0);
        assert_eq!(io.inflight(FG), 0);
        assert_eq!(
            io.shared.inflight_byte_sem.available_permits() as u64,
            LIMIT
        );
    }
    Ok(())
}

#[tokio::test]
async fn fixed_standalone_batches_and_hedges_respect_the_same_cap() -> Result<()> {
    for hedge_ms in [0, 1] {
        let mut cfg = config(2);
        cfg.adaptive_ranges = false;
        cfg.max_foreground_concurrency = 8;
        cfg.hedged_read_delay_ms = hedge_ms;
        let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?
            .with_simulated_get_delay(Duration::from_millis(20));
        let a = client.key("standalone-a");
        let b = client.key("standalone-b");
        client
            .put_overwrite(&a, Bytes::from_static(b"abcd"))
            .await?;
        client
            .put_overwrite(&b, Bytes::from_static(b"efgh"))
            .await?;
        let spans = [0..1, 2..3];
        let (left, right) = tokio::try_join!(
            client.get_ranges_coalesced(&a, &spans, FG),
            client.get_ranges_coalesced(&b, &spans, FG),
        )?;
        assert_eq!(left[1].data, Some(Bytes::from_static(b"c")));
        assert_eq!(right[1].data, Some(Bytes::from_static(b"g")));
        assert_eq!(client.metrics().peak_parallel_ranges, 2);
        assert_eq!(client.io_scheduler().inflight(FG), 0);
    }
    Ok(())
}

#[tokio::test]
async fn dropping_standalone_hedge_and_waiter_releases_fixed_window() -> Result<()> {
    let mut cfg = config(2);
    cfg.adaptive_ranges = false;
    cfg.max_foreground_concurrency = 8;
    cfg.hedged_read_delay_ms = 1;
    let io = IoScheduler::new(cfg);
    let mem = attach(&io, 1024);
    let both = tokio::sync::Notify::new();
    let mut primary = Box::pin(
        io.execute_range_dedup("standalone".into(), 0..4, FG, || async {
            if io.inflight(FG) == 2 {
                both.notify_one();
            }
            futures::future::pending().await
        }),
    );
    tokio::select! {
        _ = &mut primary => panic!("both replicas should be blocked"),
        r = tokio::time::timeout(Duration::from_secs(1), both.notified()) => assert!(r.is_ok()),
    }
    let mut waiting = Box::pin(io.execute_range_dedup("queued".into(), 0..4, FG, || async {
        panic!("standalone cap must include the live hedge")
    }));
    assert!(futures::poll!(&mut waiting).is_pending());
    assert_eq!(io.inflight(FG), 2);
    drop(waiting);
    drop(primary);
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(mem.used_bytes(), 0);
    assert!(io.shared.standalone_window.try_enter(1).is_some());
    assert_eq!(
        io.shared.inflight_byte_sem.available_permits(),
        io.shared.inflight_byte_max_permits as usize
    );
    Ok(())
}

#[test]
fn latency_jump_shrinks_only_new_work_then_recovers() {
    let io = IoScheduler::new(config(4));
    let sample = |ms| {
        io.shared
            .range_cost
            .record(Duration::from_millis(ms), Duration::ZERO, 1)
    };
    sample(20);
    sample(100);
    assert_eq!(io.range_width(FG, 1), 4);
    sample(100);
    assert_eq!(io.range_width(FG, 1), 2);
    for _ in 0..7 {
        sample(100);
    }
    assert_eq!(io.range_width(FG, 1), 2);
    sample(100);
    assert_eq!(io.range_width(FG, 1), 4);
}

#[tokio::test]
async fn old_inflight_reads_cannot_shortcut_throttle_recovery() -> Result<()> {
    let mut cfg = config(4);
    cfg.max_retries = 0;
    let io = IoScheduler::new(cfg);
    let released = tokio::sync::Notify::new();
    let success = || async { Ok(Some(Bytes::from_static(b"x"))) };
    let mut old = Box::pin(io.execute_range_dedup("old".into(), 0..1, FG, || async {
        released.notified().await;
        success().await
    }));
    assert!(futures::poll!(&mut old).is_pending());
    let failure = io
        .execute_range_dedup("busy".into(), 0..1, FG, || async {
            Err(KallimaError::Storage("HTTP 429".into()))
        })
        .await;
    assert!(failure.is_err());
    released.notify_one();
    old.await?;
    for _ in 0..8 {
        assert_eq!(io.range_width(FG, 1), 1);
        io.execute_range_dedup("new".into(), 0..1, FG, success)
            .await?;
    }
    assert_eq!(io.range_width(FG, 1), 4);
    Ok(())
}

#[tokio::test]
async fn saturated_foreground_keeps_a_single_queued_leader_ahead_of_a_write() -> Result<()> {
    use crate::observability::QueryProfileCollector;
    for adaptive in [false, true] {
        let mut cfg = config(4);
        cfg.max_foreground_concurrency = 2;
        cfg.adaptive_ranges = adaptive;
        let io = IoScheduler::new(cfg);
        let mem = attach(&io, 8192);
        let first = io.acquire(FG).await?;
        let second = io.acquire(FG).await?;
        let profile = Arc::new(QueryProfileCollector::new("r".into(), "ns".into(), 0));
        let ctx = ExecutionContext::builder(Arc::new(SystemClock))
            .profile(Some(profile.clone()))
            .build();
        let readers = (0..4)
            .map(|n| io.execute_range_dedup(n.to_string(), 0..1024, FG, futures::future::pending));
        let mut reads = Box::pin(with_exec_context(
            ctx.clone(),
            futures::future::join_all(readers),
        ));
        assert!(futures::poll!(&mut reads).is_pending());
        let mut write = Box::pin(io.execute_with_bytes(FG, 1024, || async { Ok(()) }));
        assert!(futures::poll!(&mut write).is_pending());
        drop((first, second));
        assert!(futures::poll!(&mut reads).is_pending());
        if adaptive {
            assert!(matches!(
                futures::poll!(&mut write),
                std::task::Poll::Ready(Ok(()))
            ));
        } else {
            assert!(futures::poll!(&mut write).is_pending());
        }
        drop(reads);
        if !adaptive {
            write.await?;
        }
        assert_eq!(mem.used_bytes(), 0);
        // A fresh attempt after dropping the active wave must not add to its peak.
        with_exec_context(
            ctx,
            io.execute_range_dedup("next".into(), 0..1, FG, || async {
                Ok(Some(Bytes::from_static(b"x")))
            }),
        )
        .await?;
        let report = profile.finalize(crate::cache::CacheStatus::Cold, 0, 0, 0, 0);
        let peak = if adaptive { 1 } else { 2 };
        assert_eq!(report.range_peak_inflight, peak);
        assert_eq!(report.range_peak_bytes, peak * 1024);
        assert_eq!(report.range_width_reductions, u64::from(adaptive));
    }
    Ok(())
}
