use super::*;
use crate::clock::SystemClock;
use crate::runtime::{with_exec_context, QueryGuardrailTracker};
use crate::storage::{InMemoryKeyProvider, StorageClient};

const FG: IoPriority = IoPriority::Foreground;

fn config(limit: u64) -> IoConfig {
    IoConfig {
        adaptive_ranges: true,
        max_inflight_bytes: limit,
        max_parallel_ranges: 2,
        range_coalesce_gap_bytes: 0,
        hedged_read_delay_ms: 0,
        ..IoConfig::default()
    }
}

fn attach(io: &IoScheduler, budget: u64) -> Arc<MemoryManager> {
    let mem = MemoryManager::new(budget);
    io.attach_runtime(
        mem.clone(),
        ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    mem
}

#[tokio::test]
async fn full_get_releases_only_the_transfer_permit_until_last_slice_drops() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(128))?;
    let key = client.key("whole");
    client
        .put_overwrite(&key, Bytes::from(vec![42; 768]))
        .await?;
    let io = client.io_scheduler();
    let mem = attach(io, 1024);
    let body = client.get_bytes(&key).await?.unwrap();
    let tail = body.slice(767..);
    drop(body);
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 128);
    assert_eq!(mem.pool_bytes(MemoryPoolKind::InflightIo), 768);
    assert!(matches!(
        client.get_bytes(&key).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            requested: 768,
            available: 256,
        })
    ));
    assert_eq!(client.metrics().bytes_downloaded, 768);
    assert_eq!(&tail[..], &[42]);
    drop(tail);
    assert_eq!(mem.used_bytes(), 0);
    assert!(client.get_bytes(&key).await?.is_some());
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn split_output_and_one_chunk_fit_exactly_and_the_last_slice_keeps_both_budgets() -> Result<()>
{
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(256))?;
    let key = client.key("parts");
    client
        .put_overwrite(&key, Bytes::from(vec![1; 768]))
        .await?;
    let mem = attach(client.io_scheduler(), 1024);
    let tracker = QueryGuardrailTracker::new(Default::default(), None);
    let ctx = ExecutionContext::builder(Arc::new(SystemClock))
        .guardrails(Some(tracker.clone()))
        .build();
    let tail = with_exec_context(ctx, client.get_range(&key, 0..u64::MAX))
        .await?
        .unwrap()
        .slice(767..);
    assert_eq!(client.metrics().range_gets, 3);
    assert_eq!(mem.stats().peak_bytes, 1024);
    assert_eq!(mem.used_bytes(), 768);
    assert_eq!(tracker.usage().memory_bytes, 768);
    let partial = client.get_range(&key, 767..1023).await?.unwrap();
    assert_eq!(partial, tail);
    assert_eq!(mem.used_bytes(), 769);
    drop((tail, partial));
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(tracker.usage().memory_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn prepaid_exact_spans_reuse_the_batch_charge_through_the_last_slice() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(128))?;
    let key = client.key("prepaid");
    client
        .put_overwrite(&key, Bytes::from(vec![8; 768]))
        .await?;
    let mem = attach(client.io_scheduler(), 1024);
    let tracker = QueryGuardrailTracker::new(
        crate::config::QueryGuardrailsConfig {
            max_memory_per_query: 704,
            ..Default::default()
        },
        None,
    );
    let ctx = ExecutionContext::builder(Arc::new(SystemClock))
        .guardrails(Some(tracker.clone()))
        .build();
    let tail = with_exec_context(ctx, async {
        let prepaid = Arc::new(crate::runtime::reserve_current_query_memory(704)?);
        let reads = client
            .get_reserved_ranges_exact(&key, &[0..320, 384..768], FG, &prepaid)
            .await?;
        assert_eq!(reads.len(), 2);
        assert_eq!(mem.used_bytes(), 704);
        Ok::<_, KallimaError>(reads[1].data.as_ref().unwrap().slice(383..))
    })
    .await?;
    assert_eq!(client.metrics().range_gets, 6);
    assert_eq!(tracker.usage().peak_memory_bytes, 704);
    assert_eq!(tracker.usage().memory_bytes, 704);
    assert_eq!(mem.used_bytes(), 384);
    drop(tail);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(tracker.usage().memory_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn prepaying_plaintext_does_not_exempt_a_separate_ciphertext_assembly() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(256))?
        .with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
            "test", [42; 32],
        )));
    let key = client.key("ns/test/prepaid");
    client
        .put_overwrite(&key, Bytes::from(vec![1; 512]))
        .await?;
    let mem = attach(client.io_scheduler(), 4096);
    let tracker = QueryGuardrailTracker::new(
        crate::config::QueryGuardrailsConfig {
            max_memory_per_query: 512,
            ..Default::default()
        },
        None,
    );
    let ctx = ExecutionContext::builder(Arc::new(SystemClock))
        .guardrails(Some(tracker.clone()))
        .build();
    let result = with_exec_context(ctx, async {
        let prepaid = Arc::new(crate::runtime::reserve_current_query_memory(512)?);
        client
            .get_range_in_batch(&key, 0..512, FG, Some(&prepaid))
            .await
    })
    .await;
    assert!(matches!(
        result,
        Err(KallimaError::CircuitBreakerTripped { .. })
    ));
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(tracker.usage().memory_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn a_later_wave_cannot_reuse_bytes_retained_by_earlier_ranges() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(800))?;
    let key = client.key("wave");
    client
        .put_overwrite(&key, Bytes::from(vec![2; 1500]))
        .await?;
    let io = client.io_scheduler();
    let mem = attach(io, 1024);
    let reads = [0..400, 500..900, 1000..1400];
    assert!(matches!(
        client.get_ranges_coalesced(&key, &reads, FG).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert_eq!(client.metrics().range_gets, 2);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 800);
    let ok = client.get_ranges_coalesced(&key, &reads[..2], FG).await?;
    assert_eq!(mem.used_bytes(), 800);
    drop(ok);
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn identical_waiters_share_one_allocation_and_one_charge() -> Result<()> {
    let io = IoScheduler::new(config(1024));
    let mem = attach(&io, 1024);
    let ready = tokio::sync::Notify::new();
    let mut leader = Box::pin(io.execute_range_dedup("one".into(), 0..1024, FG, || async {
        ready.notified().await;
        Ok(Some(Bytes::from(vec![3; 1024])))
    }));
    let mut follower = Box::pin(io.execute_range_dedup("one".into(), 0..1024, FG, || async {
        panic!("a follower may not submit another GET")
    }));
    assert!(futures::poll!(&mut leader).is_pending());
    assert!(futures::poll!(&mut follower).is_pending());
    assert_eq!(mem.used_bytes(), 1024);
    ready.notify_one();
    let first = leader.await?.unwrap();
    let second = follower.await?.unwrap();
    assert_eq!(first.as_ptr(), second.as_ptr());
    assert_eq!(io.range_dedup_hits(), 1);
    let tail = second.slice(1000..);
    drop((first, second));
    assert_eq!(mem.used_bytes(), 1024);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 1024);
    drop(tail);
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn single_flight_followers_keep_typed_admission_errors() -> Result<()> {
    let io = IoScheduler::new(config(1024));
    let mem = attach(&io, 1024);
    let pinned = mem.try_reserve(MemoryPoolKind::HotReaders, 1)?;
    let gate = io.shared.inflight_byte_sem.acquire().await.unwrap();
    let read = || {
        io.execute_range_dedup("blocked".into(), 0..1024, FG, || async {
            panic!("admission must fail before transport")
        })
    };
    let mut first = Box::pin(read());
    let mut second = Box::pin(read());
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut second).is_pending());
    drop(gate);
    for result in [first.await, second.await] {
        assert!(matches!(
            result,
            Err(KallimaError::ResourceExhausted {
                pool: "inflight_io",
                requested: 1024,
                available: 1023,
            })
        ));
    }
    assert_eq!(mem.stats().total_rejections, 1);
    assert_eq!(io.range_dedup_hits(), 1);
    drop(pinned);
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn cancellation_during_a_whole_body_permit_wait_drops_the_read() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(128))?;
    let key = client.key("wait");
    client
        .put_overwrite(&key, Bytes::from(vec![4; 256]))
        .await?;
    let io = client.io_scheduler();
    let mem = attach(io, 1024);
    let gate = io.shared.inflight_byte_sem.acquire().await.unwrap();
    let ctx = ExecutionContext::default_system();
    let mut read = Box::pin(with_exec_context(ctx.clone(), client.get_bytes(&key)));
    assert!(futures::poll!(&mut read).is_pending());
    assert_eq!(io.inflight(FG), 1);
    ctx.cancel_token.cancel();
    assert!(matches!(read.await, Err(KallimaError::Cancelled(_))));
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(mem.used_bytes(), 0);
    drop(gate);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 128);
    Ok(())
}

#[tokio::test]
async fn failed_attempts_release_their_memory_before_retry_backoff() {
    let io = IoScheduler::new(IoConfig {
        max_retries: 1,
        retry_base_ms: 10_000,
        ..config(1024)
    });
    let mem = attach(&io, 1024);
    io.inject_transient_failures(1);
    let mut read =
        Box::pin(io.execute_range_dedup("retry".into(), 0..512, FG, futures::future::pending));
    assert!(futures::poll!(&mut read).is_pending());
    assert_eq!(io.retries(), 1);
    assert_eq!(mem.stats().peak_bytes, 512);
    assert_eq!(mem.used_bytes(), 0);
    drop(read);
    assert_eq!(io.inflight(FG), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 1024);
}

#[tokio::test]
async fn hedge_winner_keeps_only_its_own_charge() -> Result<()> {
    let io = IoScheduler::new(IoConfig {
        hedged_read_delay_ms: 1,
        ..config(1024)
    });
    let mem = attach(&io, 1024);
    let calls = AtomicU64::new(0);
    let read = io.execute_range_dedup("hedge".into(), 0..512, FG, || async {
        if calls.fetch_add(1, Ordering::Relaxed) == 0 {
            futures::future::pending::<()>().await;
        }
        Ok(Some(Bytes::from(vec![5; 512])))
    });
    let winner = tokio::time::timeout(Duration::from_secs(2), read)
        .await
        .unwrap()?
        .unwrap();
    assert_eq!(io.hedged_reads(), 1);
    assert_eq!(mem.stats().peak_bytes, 1024);
    assert_eq!(mem.used_bytes(), 512);
    assert_eq!(io.inflight(FG), 0);
    drop(winner);
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn encrypted_output_replaces_ciphertext_and_scratch_charges() -> Result<()> {
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(4096))?
        .with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
            "test", [42; 32],
        )));
    let key = client.key("ns/test/encrypted");
    let data = Bytes::from(vec![6; 512]);
    client.put_overwrite(&key, data.clone()).await?;
    let mem = attach(client.io_scheduler(), 4096);
    let full = client.get_bytes(&key).await?.unwrap();
    assert_eq!(full, data);
    assert_eq!(mem.used_bytes(), 512);
    let part = client.get_range(&key, 5..9).await?.unwrap();
    assert_eq!(part, data.slice(5..9));
    assert_eq!(mem.used_bytes(), 516);
    drop((full, part));
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn body_collection_rejects_excess_and_truncated_streams() -> Result<()> {
    use crate::storage::range_cost::bounded_body;
    use object_store::GetResultPayload;
    let client = StorageClient::from_config(&crate::StorageConfig::Memory)?;
    let key = client.key("bound");
    client
        .put_overwrite(&key, Bytes::from_static(b"abcd"))
        .await?;
    for n in [1, 2, 3] {
        let mut response = client.store.get(&key).await.unwrap();
        response.payload = GetResultPayload::Stream(Box::pin(futures::stream::iter(
            (0..n).map(|_| Ok(Bytes::from_static(b"ab"))),
        )));
        assert_eq!(bounded_body(response, 4, None).await.is_ok(), n == 2);
    }
    Ok(())
}

#[tokio::test]
async fn multipart_admits_only_one_local_part_and_releases_before_next() -> Result<()> {
    let root = tempfile::tempdir()?;
    let local_root = root.path().join("objects");
    let client = StorageClient::from_config_with_io(
        &crate::StorageConfig::Local {
            local_root: local_root.clone(),
        },
        config(1024),
    )?;
    let key = client.key("multipart");
    let input = root.path().join("part.bin");
    let data = vec![3u8; 8193];
    std::fs::write(&input, &data)?;
    let io = client.io_scheduler();
    let mem = attach(io, 4096);
    let written = client
        .put_create_file_with_threshold(&key, &input, 0, 4096)
        .await?;
    assert_eq!(written, data.len() as u64);
    assert_eq!(std::fs::read(local_root.join("multipart"))?, data);
    assert_eq!(mem.stats().peak_bytes, 4096);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 1024);
    assert_eq!(io.inflight(FG), 0);
    Ok(())
}

#[tokio::test]
async fn backend_retained_parts_stay_charged_and_late_rejection_aborts() -> Result<()> {
    let root = tempfile::tempdir()?;
    let input = root.path().join("parts");
    std::fs::write(&input, vec![5u8; 8193])?;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(4096))?;
    let key = client.key("pending");
    let io = client.io_scheduler();
    // InMemory retains every PutPayload until complete(). The last byte
    // does not fit while the two full 4 KiB parts are still outstanding.
    let mem = attach(io, 8192);
    assert!(matches!(
        client
            .put_create_file_with_threshold(&key, &input, 0, 4096)
            .await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            requested: 1,
            available: 0
        })
    ));
    assert_eq!(mem.stats().peak_bytes, 8192);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 4096);
    assert_eq!(io.inflight(FG), 0);
    assert!(!client.exists(&key).await?);
    assert_eq!(client.metrics().multipart_uploads, 0);
    // All parts fit but a one-byte shortfall for the completion copy
    // must still abort without making the object visible.
    let mem = attach(io, 2 * 8193 - 1);
    assert!(matches!(
        client
            .put_create_file_with_threshold(&key, &input, 0, 4096)
            .await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            requested: 8193,
            available: 8192
        })
    ));
    assert_eq!(mem.stats().peak_bytes, 8193);
    assert_eq!(mem.used_bytes(), 0);
    assert!(!client.exists(&key).await?);
    assert_eq!(client.metrics().multipart_uploads, 0);

    let mem = attach(io, 2 * 8193);
    assert_eq!(
        client
            .put_create_file_with_threshold(&key, &input, 0, 4096)
            .await?,
        8193
    );
    assert_eq!(mem.stats().peak_bytes, 2 * 8193);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(client.metrics().multipart_uploads, 1);
    let span = client.get_range(&key, 4095..4098).await?.unwrap();
    assert_eq!(span.as_ref(), &[5; 3]);
    assert_eq!(mem.used_bytes(), 3);
    drop(span);
    let full = client.get_bytes(&key).await?.unwrap();
    assert_eq!(full.as_ref(), vec![5; 8193]);
    assert_eq!(mem.used_bytes(), 8193);
    drop(full);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 4096);
    Ok(())
}

#[tokio::test]
async fn encrypted_multipart_accounts_for_wire_and_both_scratch_blocks() -> Result<()> {
    const B: usize = crate::storage::KENC_BLOCK_SIZE;
    let root = tempfile::tempdir()?;
    let input = root.path().join("encrypted");
    let data = vec![7u8; 2 * B + 17];
    std::fs::write(&input, &data)?;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(4096))?
        .with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
            "test", [42; 32],
        )));
    let key = client.key("ns/test/encrypted");
    let io = client.io_scheduler();
    let mem = attach(io, 2 * B as u64);
    assert!(matches!(
        client
            .put_create_file_with_threshold(&key, &input, 0, B)
            .await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 4096);
    assert!(!client.exists(&key).await?);
    let mem = attach(io, 6 * B as u64);
    let written = client
        .put_create_file_with_threshold(&key, &input, 0, B)
        .await?;
    assert!(written > data.len() as u64);
    assert!(mem.stats().peak_bytes >= 3 * B as u64);
    assert_eq!(mem.used_bytes(), 0);
    assert_eq!(client.get_bytes(&key).await?.unwrap().as_ref(), data);
    assert_eq!(mem.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn staged_create_admits_once_and_preserves_faults_retries_and_conflicts() -> Result<()> {
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    let root = tempfile::tempdir()?;
    let input = root.path().join("staged");
    let data = vec![9; 4096];
    std::fs::write(&input, &data)?;
    let client = StorageClient::from_config_with_io(
        &crate::StorageConfig::Local {
            local_root: root.path().join("objects"),
        },
        config(256),
    )?;
    let io = client.io_scheduler();
    let memory = attach(io, 4096);
    let key = client.segment_key("single", "one");
    let put = || client.put_create_file_with_threshold(&key, &input, 4096, 4096);
    client.fault_injector().add_rule(FaultRule::once(
        FailpointKind::SegmentMultipartUpload,
        FaultAction::StorageError("single-shot gate".into()),
    ));
    let hold = memory.try_reserve(MemoryPoolKind::HotReaders, 1)?;
    assert!(matches!(
        put().await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            requested: 4096,
            available: 4095,
        })
    ));
    assert_eq!(memory.used_bytes(), 1);
    drop(hold);
    assert!(matches!(put().await, Err(KallimaError::Storage(e)) if e.contains("single-shot gate")));
    assert!(!client.exists(&key).await?);
    assert_eq!(memory.used_bytes(), 0);

    client.fault_injector().add_rule(FaultRule::once(
        FailpointKind::SegmentMultipartUpload,
        FaultAction::Http503,
    ));
    let retries = io.retries();
    assert_eq!(put().await?, 4096);
    assert_eq!(io.retries(), retries + 1);
    assert_eq!(memory.stats().peak_bytes, 4096);
    assert_eq!(memory.used_bytes(), 0);
    assert!(matches!(put().await, Err(KallimaError::AlreadyExists(_))));
    assert_eq!(client.metrics().multipart_uploads, 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 256);
    assert_eq!(io.inflight(FG), 0);
    let received = client.get_bytes(&key).await?.unwrap();
    assert_eq!(received.as_ref(), data);
    assert_eq!(memory.used_bytes(), 4096);
    drop(received);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn in_memory_staged_body_transfers_to_storage_and_readers_pay_for_their_own_slices(
) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("staged");
    std::fs::write(&input, [8; 1024])?;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(256))?;
    let key = client.key("pending");
    let io = client.io_scheduler();
    let memory = attach(io, 1024);
    assert_eq!(client.put_create_file(&key, &input).await?, 1024);
    assert_eq!(memory.stats().peak_bytes, 1024);
    assert_eq!(memory.used_bytes(), 0);
    assert_eq!(io.shared.inflight_byte_sem.available_permits(), 256);

    let part = client.get_range(&key, 768..1024).await?.unwrap();
    assert_eq!(part.as_ref(), &[8; 256]);
    assert_eq!(memory.used_bytes(), 256);
    drop(part);
    let body = client.get_bytes(&key).await?.unwrap();
    assert_eq!(body.as_ref(), &[8; 1024]);
    let tail = body.slice(1023..);
    drop(body);
    client.delete_key(&key).await?;
    assert_eq!(memory.used_bytes(), 1024);
    assert_eq!(&tail[..], &[8]);
    drop(tail);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn lost_staged_put_response_does_not_leave_a_committed_value_charged() -> Result<()> {
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("staged");
    std::fs::write(&input, [9; 1024])?;
    let client = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(256))?;
    let memory = attach(client.io_scheduler(), 1024);
    let key = client.wal_key("test", 1);
    client.fault_injector().add_rule(FaultRule::once(
        FailpointKind::WalPutResponse,
        FaultAction::StorageError("response lost".into()),
    ));
    assert!(matches!(client.put_create_file(&key, &input).await,
        Err(KallimaError::Storage(e)) if e.contains("response lost")));
    assert_eq!(memory.used_bytes(), 0);
    assert!(matches!(
        client.put_create_file(&key, &input).await,
        Err(KallimaError::AlreadyExists(_))
    ));
    assert_eq!(memory.used_bytes(), 0);
    let body = client.get_bytes(&key).await?.unwrap();
    assert_eq!(body.as_ref(), &[9; 1024]);
    drop(body);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn staged_encrypted_single_shot_includes_scratch_and_returns_plain_length() -> Result<()> {
    const B: usize = crate::storage::KENC_BLOCK_SIZE;
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("staged");
    let client = StorageClient::from_config_with_io(
        &crate::StorageConfig::Local {
            local_root: tmp.path().join("objects"),
        },
        config(1024),
    )?
    .with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
        "test", [42; 32],
    )));
    let key = client.key("ns/test/one");
    let io = client.io_scheduler();
    let data = vec![2; B + 7];
    std::fs::write(&input, &data)?;
    let memory = attach(io, 2 * B as u64);
    assert!(matches!(
        client.put_create_file(&key, &input).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert_eq!(memory.used_bytes(), 0);
    assert!(!client.exists(&key).await?);
    let memory = attach(io, 5 * B as u64);
    assert_eq!(
        client.put_create_file(&key, &input).await?,
        data.len() as u64
    );
    assert!(memory.stats().peak_bytes > 3 * B as u64);
    assert_eq!(memory.used_bytes(), 0);
    assert_eq!(client.get_bytes(&key).await?.unwrap().as_ref(), data);
    let empty = client.key("ns/test/empty");
    std::fs::write(&input, [])?;
    assert_eq!(client.put_create_file(&empty, &input).await?, 0);
    assert!(client.get_bytes(&empty).await?.unwrap().is_empty());
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[test]
fn detached_file_readers_pin_admission_until_the_blocking_worker_finishes() -> Result<()> {
    use crate::storage::{multipart::Input, range_cost::bounded_body};
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()?;
    runtime.block_on(async {
        let tmp = tempfile::tempdir()?;
        let input = tmp.path().join("staged");
        std::fs::write(&input, [4; 1024])?;
        let client = StorageClient::from_config_with_io(
            &crate::StorageConfig::Local {
                local_root: tmp.path().to_owned(),
            },
            config(1024),
        )?;
        let key = client.key("staged");
        let response = client.store.get(&key).await.unwrap();
        let owner = Arc::new(());
        let staged = Input::open(&client, &key, &input, 1024, Some(owner.clone())).await?;
        let layout = staged.single_layout()?;
        let io = client.io_scheduler();
        let memory = attach(io, 2048);
        // Queue both readers behind a deterministic gate. Dropping the
        // waiters detaches their blocking jobs without cancelling those jobs.
        let (started, ready) = tokio::sync::oneshot::channel();
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || {
            let _ = started.send(());
            let _ = gate.recv();
        });
        ready.await.unwrap();
        let mut get = Box::pin(bounded_body(
            response,
            1024,
            io.reserve_range_assembly(1024)?,
        ));
        let mut upload = Box::pin(staged.read(layout, io.reserve_range_assembly(1024)?));
        assert!(futures::poll!(get.as_mut()).is_pending());
        assert!(futures::poll!(upload.as_mut()).is_pending());
        drop((get, upload));
        assert_eq!(
            Arc::strong_count(&owner),
            2,
            "detached reader lost disk lease"
        );
        assert_eq!(memory.used_bytes(), 2048);
        assert!(io.reserve_range_assembly(1).is_err());
        drop(release);
        blocker.await.unwrap();
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        assert_eq!(Arc::strong_count(&owner), 1);
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    })
}

#[tokio::test]
async fn engines_sharing_transport_cannot_spend_each_others_budget() -> Result<()> {
    let store = StorageClient::from_config_with_io(&crate::StorageConfig::Memory, config(4096))?;
    let path = store.key("shared");
    store
        .put_overwrite(&path, Bytes::from(vec![b'r'; 1025]))
        .await?;
    let a = MemoryManager::new(1024);
    let b = MemoryManager::new(1025);
    let open = |m: Arc<MemoryManager>| {
        store.for_engine(
            m,
            ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
        )
    };
    let small = open(a.clone());
    let large = open(b.clone());
    assert!(matches!(
        small.get_bytes(&path).await,
        Err(KallimaError::ResourceExhausted { .. })
    ));
    let range = large.get_range(&path, 0..1025).await?.unwrap();
    assert_eq!((a.used_bytes(), b.used_bytes()), (0, 1025));
    let left = small.get_range(&path, 0..1024).await?.unwrap();
    assert_eq!((a.used_bytes(), b.used_bytes()), (1024, 1025));
    drop(large);
    drop(range);
    assert_eq!((a.used_bytes(), b.used_bytes()), (1024, 0));
    assert!(small.get_range(&path, 0..1).await.is_err());
    drop(left);
    assert_eq!(small.get_range(&path, 0..1).await?.unwrap().as_ref(), b"r");
    assert_eq!(store.metrics().range_gets, small.metrics().range_gets);
    assert_eq!((a.used_bytes(), b.used_bytes()), (0, 0));
    Ok(())
}
