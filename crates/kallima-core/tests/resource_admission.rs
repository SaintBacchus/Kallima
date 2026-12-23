//! Admission must fail before a write becomes visible, even on an empty overlay.
use kallima_core::{
    EngineConfig, KallimaEngine, KallimaError, MemoryPoolKind, ScanRequest, StorageConfig,
    UpsertDoc,
};

fn doc(n: usize) -> UpsertDoc {
    UpsertDoc {
        id: "key".into(),
        text: Some("x".repeat(n)),
        ..Default::default()
    }
}

fn open(root: &tempfile::TempDir, per_ns: usize, total: usize) -> KallimaEngine {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: root.path().join("objects"),
        },
        ..Default::default()
    };
    cfg.cache.dir = root.path().join("cache");
    cfg.write.max_delta_bytes_per_ns = per_ns;
    cfg.write.max_total_delta_bytes = total;
    KallimaEngine::open(cfg).unwrap()
}

#[tokio::test]
async fn oversized_first_batch_is_rejected_before_wal_creation() {
    for (local, total) in [(1024, 0), (0, 2048), (1024, 2048)] {
        let root = tempfile::tempdir().unwrap();
        let db = open(&root, local, total);
        let large = db.upsert("tenant", vec![doc(65536)]).await;
        assert!(matches!(
            large,
            Err(KallimaError::ResourceExhausted {
                pool: "delta_overlay",
                ..
            })
        ));
        assert_eq!(
            db.memory_manager().pool_bytes(MemoryPoolKind::DeltaOverlay),
            0
        );
        assert!(db.list_namespaces(None).await.unwrap().is_empty());
        let seq = db.upsert("tenant", vec![doc(128)]).await.unwrap().wal_seq;
        assert_eq!(seq, 1);
        db.shutdown().await;
        drop(db);
        let db = open(&root, local, total);
        let rows = db
            .scan("tenant", ScanRequest::default())
            .await
            .unwrap()
            .documents;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, doc(128).text);
    }
}

#[tokio::test]
async fn delta_is_charged_on_replay_and_released_on_eviction() {
    let root = tempfile::tempdir().unwrap();
    let db = open(&root, 0, 0);
    let memory = db.memory_manager().clone();
    let usage = || memory.pool_bytes(MemoryPoolKind::DeltaOverlay);
    db.upsert("a", vec![doc(4096)]).await.unwrap();
    let peak = usage();
    assert!(peak > 4096);
    db.upsert("a", vec![doc(128)]).await.unwrap();
    let small = usage();
    assert_eq!(peak - small, 4096 - 128);
    db.unload_all_hot_namespaces();
    assert_eq!(usage(), 0);
    db.scan("a", ScanRequest::default()).await.unwrap();
    assert_eq!(usage(), small);
    db.compact("a").await.unwrap();
    assert_eq!(usage(), 0);
    db.shutdown().await;
    drop(db);
    assert_eq!(memory.used_bytes(), 0);
}

#[tokio::test]
async fn pending_bytes_cannot_be_spent_by_another_namespace() {
    let root = tempfile::tempdir().unwrap();
    let db = open(&root, 0, 2048);
    let pending = db
        .memory_manager()
        .try_reserve(MemoryPoolKind::DeltaOverlay, 1600)
        .unwrap();
    assert!(matches!(
        db.upsert("b", vec![doc(1024)]).await,
        Err(KallimaError::ResourceExhausted {
            pool: "delta_overlay",
            ..
        })
    ));
    assert_eq!(
        db.memory_manager().pool_bytes(MemoryPoolKind::DeltaOverlay),
        1600
    );
    drop(pending);
    assert_eq!(db.upsert("b", vec![doc(1024)]).await.unwrap().wal_seq, 1);
}

#[tokio::test]
async fn rejected_inflight_put_does_not_leak_delta_or_append() {
    let root = tempfile::tempdir().unwrap();
    let db = open(&root, 0, 0);
    db.upsert("a", vec![doc(100)]).await.unwrap();
    let memory = db.memory_manager();
    let before = memory.used_bytes();
    // Admit the overlay growth, then fail the WAL PUT reservation.
    memory.inject_oom_after(1);
    assert!(matches!(
        db.upsert("a", vec![doc(1024)]).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert_eq!(memory.used_bytes(), before);
    assert_eq!(db.upsert("a", vec![doc(1024)]).await.unwrap().wal_seq, 2);
}

#[tokio::test]
async fn gc_between_preflight_and_conditional_create_does_not_ack_a_lost_write() {
    use kallima_core::storage::{IoPriority, StorageClient};
    use std::sync::Arc;
    use std::time::Duration;
    let root = tempfile::tempdir().unwrap();
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: root.path().join("objects"),
        },
        ..Default::default()
    };
    cfg.cache.dir = root.path().join("cache_a");
    cfg.compaction.gc_grace_period_secs = 0;
    let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
    let a = KallimaEngine::open_with(
        cfg.clone(),
        kallima_core::index::default_registry(),
        Arc::new(kallima_core::clock::SystemClock),
        store.clone(),
    )
    .unwrap();
    cfg.cache.dir = root.path().join("cache_b");
    let b = KallimaEngine::open(cfg).unwrap();
    a.upsert("race", vec![doc(50)]).await.unwrap();
    // Saturate only A's critical IO permits. PUT accounting happens after preflight
    // and before permit acquisition, giving a deterministic barrier without sleeping.
    let mut permits = Vec::new();
    for _ in 0..32 {
        permits.push(store.acquire_io_permit(IoPriority::Critical).await.unwrap());
    }
    let puts = store.metrics().puts;
    let stale = tokio::spawn(async move { a.upsert("race", vec![doc(100)]).await });
    tokio::time::timeout(Duration::from_secs(5), async {
        while store.metrics().puts == puts {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(b.upsert("race", vec![doc(200)]).await.unwrap().wal_seq, 2);
    b.compact("race").await.unwrap();
    assert!(store
        .inspect_namespace("race")
        .await
        .unwrap()
        .wal_seqs
        .is_empty());
    drop(permits);
    assert!(matches!(
        stale.await.unwrap(),
        Err(KallimaError::PreconditionFailed(_))
    ));
    let cold = open(&root, 0, 0);
    let rows = cold
        .scan("race", ScanRequest::default())
        .await
        .unwrap()
        .documents;
    assert_eq!(rows[0].text, doc(200).text);
}

#[tokio::test]
async fn undersized_compaction_budget_keeps_wal_replayable() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: root.path().join("objects"),
        },
        ..Default::default()
    };
    cfg.cache.dir = root.path().join("tiny");
    cfg.runtime.memory_budget_bytes = 4 * 1024 * 1024;
    let db = KallimaEngine::open(cfg).unwrap();
    db.upsert("small", vec![doc(500)]).await.unwrap();
    assert!(matches!(
        db.compact_full("small").await,
        Err(KallimaError::ResourceExhausted {
            pool: "compaction_spill",
            ..
        })
    ));
    assert_eq!(
        db.memory_manager()
            .pool_bytes(MemoryPoolKind::CompactionSpill),
        0
    );
    let fsck = db
        .verify_namespace("small", Default::default())
        .await
        .unwrap();
    assert!(fsck.healthy);
    assert_eq!(fsck.manifest_epoch, None);
    assert_eq!(fsck.checked_wals, 1);
    let reopened = open(&root, 0, 0);
    assert_eq!(
        reopened
            .scan("small", ScanRequest::default())
            .await
            .unwrap()
            .documents
            .len(),
        1
    );
    assert!(reopened.compact("small").await.unwrap().performed);
}

#[tokio::test]
async fn delayed_previous_generation_wal_cannot_be_replayed_or_compacted() {
    let root = tempfile::tempdir().unwrap();
    let db = open(&root, 0, 0);
    db.upsert("a", vec![doc(50)]).await.unwrap();
    db.upsert("a", vec![doc(200)]).await.unwrap();
    let path = root.path().join("objects/ns/a/wal/000000000002.wal");
    let old = std::fs::read(&path).unwrap();
    db.delete_namespace("a").await.unwrap();
    db.upsert("a", vec![doc(100)]).await.unwrap();
    std::fs::write(&path, old).unwrap();
    let reopened = open(&root, 0, 0);
    let rows = reopened
        .scan("a", ScanRequest::default())
        .await
        .unwrap()
        .documents;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].text, doc(100).text);
    assert_eq!(db.compact("a").await.unwrap().compacted_wal_seq, 1);
    assert_eq!(
        reopened.upsert("a", vec![doc(300)]).await.unwrap().wal_seq,
        2
    );
    let rows = open(&root, 0, 0)
        .scan("a", ScanRequest::default())
        .await
        .unwrap()
        .documents;
    assert_eq!(rows[0].text, doc(300).text);
}
