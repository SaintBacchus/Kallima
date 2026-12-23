//! Interleave operations from independent engines at the object store boundary.
//! Each final read uses an empty cache so missing remote artifacts cannot be masked.
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use kallima_core::clock::{Clock, ManualClock, SystemClock};
use kallima_core::index::default_registry;
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::StorageClient;
use kallima_core::{
    CacheConfig, CompactionConfig, EngineConfig, KallimaEngine, KallimaError, NamespaceQuota,
    Result, ScanRequest, SnapshotRef, StorageConfig, UpsertDoc,
};

const NS: &str = "shared";

struct Store {
    root: tempfile::TempDir,
    clock: Arc<ManualClock>,
    grace_secs: u64,
}

impl Store {
    fn new(grace_secs: u64) -> Self {
        Self {
            root: tempfile::tempdir().unwrap(),
            clock: Arc::new(ManualClock::new(SystemClock.now_ms())),
            grace_secs,
        }
    }

    fn storage(&self) -> StorageConfig {
        StorageConfig::Local {
            local_root: self.root.path().join("objects"),
        }
    }

    fn open(&self, cache: &str) -> Result<KallimaEngine> {
        let cfg = EngineConfig {
            storage: self.storage(),
            cache: CacheConfig {
                dir: self.root.path().join(cache),
                idle_unload_secs: 0,
                ..Default::default()
            },
            compaction: CompactionConfig {
                gc_grace_period_secs: self.grace_secs,
                ..Default::default()
            },
            ..Default::default()
        };
        let storage = Arc::new(StorageClient::from_config(&cfg.storage)?);
        KallimaEngine::open_with(cfg, default_registry(), self.clock.clone(), storage)
    }

    fn advance_past_grace(&self) {
        self.clock.advance_ms(self.grace_secs as i64 * 1000 + 1);
    }
}

async fn put(db: &KallimaEngine, text: &str) -> Result<u64> {
    let doc = UpsertDoc {
        id: "id".into(),
        text: Some(text.into()),
        ..Default::default()
    };
    Ok(db.upsert(NS, vec![doc]).await?.wal_seq)
}

async fn assert_view(db: &KallimaEngine, as_of: Option<SnapshotRef>, expected: &str) -> Result<()> {
    let request = ScanRequest {
        as_of,
        ..Default::default()
    };
    let docs = db.scan(NS, request).await?.documents;
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].id, "id");
    assert_eq!(docs[0].text.as_deref(), Some(expected));
    Ok(())
}

async fn assert_healthy(db: &KallimaEngine, expected: &str) -> Result<()> {
    let check = db.verify_namespace(NS, Default::default()).await?;
    assert!(check.healthy, "{:?}", check.issues);
    assert_view(db, None, expected).await
}

async fn assert_pinned_and_current(db: &KallimaEngine) -> Result<()> {
    assert_healthy(db, "new").await?;
    assert_view(db, Some(SnapshotRef::Tag("stable".into())), "pinned").await
}

// SlowTailMs provides a yield point. Once reached, stop polling the operation
// entirely until the competitor finishes, even if the injected delay expires.
async fn pause_at<F: Future>(db: &KallimaEngine, point: FailpointKind, mut op: Pin<&mut F>) {
    let faults = db.fault_injector();
    faults.add_rule(FaultRule::once(point, FaultAction::SlowTailMs(20)));
    let paused = poll_fn(|cx| {
        assert!(
            op.as_mut().poll(cx).is_pending(),
            "completed before {point:?}"
        );
        if faults.fired_count(point) == 1 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    });
    tokio::time::timeout(Duration::from_secs(10), paused)
        .await
        .expect("operation did not reach its failpoint");
}

#[tokio::test]
async fn orphan_sweep_during_upload_preserves_acknowledged_writes() -> Result<()> {
    for (grace, min_age) in [
        (0, 0),
        (CompactionConfig::default().gc_grace_period_secs, 3600),
    ] {
        let store = Store::new(grace);
        let writer = store.open("writer")?;
        let sweeper = store.open("sweeper")?;
        let seq = put(&writer, "durable").await?;
        let compact = writer.compact(NS);
        tokio::pin!(compact);
        pause_at(&writer, FailpointKind::ManifestCas, compact.as_mut()).await;

        // Local objects use filesystem timestamps. Age the uploaded segment
        // past the sweep threshold without letting the writer publish it.
        let remote = StorageClient::from_config(&store.storage())?;
        let segment = remote
            .list_ns_object_metas(NS)
            .await?
            .into_iter()
            .find(|m| m.rel_key.ends_with(".kseg"))
            .expect("segment uploaded before manifest CAS");
        store
            .clock
            .set_ms(segment.last_modified_ms + min_age as i64 * 1000 + 1);
        sweeper.sweep_orphans(NS, min_age).await?;

        let result = compact.await;
        let cold = store.open("cold")?;
        match result {
            Ok(report) => {
                assert_eq!(report.compacted_wal_seq, seq);
                assert_healthy(&cold, "durable").await?;
            }
            Err(_) => {
                // If the sweep won, the uncommitted write must still be
                // replayable from WAL, including by a fresh compactor.
                assert!(remote.inspect_namespace(NS).await?.wal_seqs.contains(&seq));
                assert_view(&cold, None, "durable").await?;
                assert_eq!(cold.compact(NS).await?.compacted_wal_seq, seq);
            }
        }
        store.advance_past_grace();
        cold.compact(NS).await?;
        assert_healthy(&store.open("after_gc")?, "durable").await?;
    }
    Ok(())
}

#[tokio::test]
async fn restore_cannot_publish_segments_already_selected_for_gc() -> Result<()> {
    let store = Store::new(CompactionConfig::default().gc_grace_period_secs);
    let collector = store.open("collector")?;
    let restorer = store.open("restorer")?;
    put(&collector, "old").await?;
    let epoch = collector.compact(NS).await?.new_epoch;
    put(&collector, "new").await?;
    collector.compact_full(NS).await?;
    store.advance_past_grace();

    let gc = collector.compact(NS);
    tokio::pin!(gc);
    pause_at(&collector, FailpointKind::GcDelete, gc.as_mut()).await;
    let expected = match restorer
        .restore_namespace(NS, SnapshotRef::Epoch(epoch))
        .await
    {
        Ok(_) => "old",
        Err(
            KallimaError::SnapshotExpired(_)
            | KallimaError::PreconditionFailed(_)
            | KallimaError::InvalidArgument(_)
            | KallimaError::CorruptArtifact(_),
        ) => "new",
        Err(e) => return Err(e),
    };
    gc.await?;
    assert_healthy(&store.open("cold")?, expected).await
}

#[tokio::test]
async fn transient_missing_pinned_manifest_aborts_gc_before_any_deletion() -> Result<()> {
    for grace in [0, CompactionConfig::default().gc_grace_period_secs] {
        let store = Store::new(grace);
        let db = store.open("writer")?;
        put(&db, "pinned").await?;
        let epoch = db.compact(NS).await?.new_epoch;
        assert_eq!(db.pin_snapshot(NS, "stable", None).await?.epoch, epoch);
        put(&db, "new").await?;
        let before_gc = db.compact_full(NS).await?.new_epoch;
        assert_pinned_and_current(&store.open("before_fault")?).await?;
        store.advance_past_grace();

        let faults = db.fault_injector();
        faults.add_rule(
            FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
                .with_key_contains(format!("manifests/{epoch:012}.json")),
        );
        faults.add_rule(FaultRule::once(
            FailpointKind::GcDelete,
            FaultAction::SlowTailMs(1),
        ));
        let result = db.compact(NS).await;
        assert_eq!(faults.fired_count(FailpointKind::ReadGet), 1);
        assert_eq!(faults.fired_count(FailpointKind::GcDelete), 0);
        if let Ok(report) = result {
            assert!(
                !report.performed,
                "GC must stop when reachability is unknown"
            );
        }
        faults.clear();

        let remote = StorageClient::from_config(&store.storage())?;
        assert_eq!(
            remote.inspect_namespace(NS).await?.latest_manifest_epoch,
            Some(before_gc)
        );
        assert_pinned_and_current(&store.open("after_fault")?).await?;
        db.compact(NS).await?;
        assert_pinned_and_current(&store.open("after_retry")?).await?;
    }
    Ok(())
}

#[tokio::test]
async fn stale_restore_rejects_a_reused_epoch_before_mutating_the_replacement() -> Result<()> {
    let store = Store::new(CompactionConfig::default().gc_grace_period_secs);
    let stale = store.open("stale")?;
    let writer = store.open("writer")?;
    put(&stale, "old").await?;
    let epoch = stale.compact(NS).await?.new_epoch;
    writer.delete_namespace(NS).await?;
    put(&writer, "first").await?;
    assert_eq!(writer.compact(NS).await?.new_epoch, epoch);
    put(&writer, "latest").await?;
    let head = writer.compact_full(NS).await?.new_epoch;

    assert!(matches!(
        stale.restore_namespace(NS, SnapshotRef::Epoch(epoch)).await,
        Err(KallimaError::NamespaceDeleted(_) | KallimaError::SnapshotExpired(_))
    ));
    // A failure reported only during local refresh is too late.
    let remote = StorageClient::from_config(&store.storage())?;
    assert_eq!(
        remote.inspect_namespace(NS).await?.latest_manifest_epoch,
        Some(head)
    );
    assert_healthy(&store.open("cold")?, "latest").await
}

#[tokio::test]
async fn branched_bitmap_is_not_reused_after_two_more_deletes() -> Result<()> {
    let store = Store::new(0);
    let writer = store.open("writer")?;
    let docs = (0..32)
        .map(|i| UpsertDoc {
            id: format!("id{i:02}"),
            text: Some("document".into()),
            ..Default::default()
        })
        .collect();
    writer.upsert("source", docs).await?;
    writer.compact("source").await?;
    for i in 0..2 {
        writer.delete("source", vec![format!("id{i:02}")]).await?;
        assert_eq!(writer.compact("source").await?.updated_del_bitmaps, 1);
    }
    writer.branch_namespace("source", NS).await?;
    let hot = store.open("hot")?;
    let warm = store.open("warm")?;
    for reader in [&hot, &warm] {
        assert_eq!(
            reader
                .scan(NS, ScanRequest::default())
                .await?
                .documents
                .len(),
            30
        );
    }
    warm.unload_all_hot_namespaces();

    // Both readers miss the intermediate bitmap and its physical deletion.
    for i in 2..4 {
        writer.delete(NS, vec![format!("id{i:02}")]).await?;
        assert_eq!(writer.compact(NS).await?.updated_del_bitmaps, 1);
    }
    let expected: Vec<_> = (4..32).map(|i| format!("id{i:02}")).collect();
    let cold = store.open("cold")?;
    for reader in [&cold, &hot, &warm] {
        let docs = reader.scan(NS, ScanRequest::default()).await?.documents;
        assert_eq!(docs.into_iter().map(|d| d.id).collect::<Vec<_>>(), expected);
    }
    Ok(())
}

#[tokio::test]
async fn first_compaction_cannot_overwrite_an_acknowledged_quota() -> Result<()> {
    let store = Store::new(0);
    let writer = store.open("writer")?;
    let admin = store.open("admin")?;
    let seq = put(&writer, "durable").await?;
    let compact = writer.compact(NS);
    tokio::pin!(compact);
    pause_at(&writer, FailpointKind::ManifestCas, compact.as_mut()).await;
    let quota = NamespaceQuota {
        max_docs: Some(1),
        ..Default::default()
    };
    admin.set_namespace_quota(NS, Some(quota.clone())).await?;

    let report = match compact.await {
        Ok(report) => report,
        Err(KallimaError::PreconditionFailed(_) | KallimaError::SnapshotExpired(_)) => {
            store.open("retry")?.compact(NS).await?
        }
        Err(e) => return Err(e),
    };
    assert_eq!(report.compacted_wal_seq, seq);
    let cold = store.open("cold")?;
    assert_eq!(cold.get_namespace_quota(NS).await?, Some(quota));
    assert_healthy(&cold, "durable").await
}
