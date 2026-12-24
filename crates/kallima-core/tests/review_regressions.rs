//! Reproduce cross-instance races with deterministic ordering and independent caches.
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, KallimaEngine, KallimaError,
    NamespaceQuota, Result, ScanRequest, SnapshotRef, StorageConfig, UpsertDoc,
};

const NS: &str = "shared";

struct Store {
    root: tempfile::TempDir,
    clock: Arc<ManualClock>,
}

impl Store {
    fn new() -> Self {
        Self {
            root: tempfile::tempdir().unwrap(),
            clock: Arc::new(ManualClock::new(1_700_000_000_000)),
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
                gc_grace_period_secs: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let storage = Arc::new(StorageClient::from_config(&cfg.storage)?);
        KallimaEngine::open_with(cfg, default_registry(), self.clock.clone(), storage)
    }
}

fn doc(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some(format!("document {id}")),
        ..Default::default()
    }
}

async fn ids(engine: &KallimaEngine) -> Result<Vec<String>> {
    let page = engine.scan(NS, ScanRequest::default()).await?;
    Ok(page.documents.into_iter().map(|doc| doc.id).collect())
}

#[tokio::test]
async fn stale_writer_cannot_reuse_a_garbage_collected_wal_sequence() -> Result<()> {
    let store = Store::new();
    let a = store.open("a")?;
    let b = store.open("b")?;
    assert_eq!(a.upsert(NS, vec![doc("a")]).await?.wal_seq, 1);
    assert_eq!(b.upsert(NS, vec![doc("b")]).await?.wal_seq, 2);
    assert_eq!(b.compact(NS).await?.compacted_wal_seq, 2);
    let remote = StorageClient::from_config(&store.storage())?;
    assert!(remote.inspect_namespace(NS).await?.wal_seqs.is_empty());

    assert_eq!(a.upsert(NS, vec![doc("c")]).await?.wal_seq, 3);
    assert_eq!(ids(&store.open("cold")?).await?, ["a", "b", "c"]);
    Ok(())
}

#[tokio::test]
async fn strong_reads_and_page_tokens_cannot_cross_namespace_generations() -> Result<()> {
    let store = Store::new();
    let a = store.open("a")?;
    let b = store.open("b")?;
    a.upsert(NS, vec![doc("a"), doc("z")]).await?;
    let first = a
        .scan(
            NS,
            ScanRequest {
                limit: 1,
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(first.next_cursor.as_deref(), Some("a"));
    let old = first.snapshot.unwrap();
    // These engines miss the entire deletion window, retaining their hot handles.
    let warm = store.open("warm")?;
    let writer = store.open("writer")?;
    assert_eq!(ids(&warm).await?, ["a", "z"]);
    assert_eq!(ids(&writer).await?, ["a", "z"]);

    b.delete_namespace(NS).await?;
    match a
        .get(NS, &["a".into()], false, ConsistencyLevel::Strong)
        .await
    {
        Ok(docs) => assert!(docs.is_empty()),
        Err(KallimaError::NamespaceNotFound(_) | KallimaError::NamespaceDeleted(_)) => {}
        Err(err) => return Err(err),
    }
    b.upsert(NS, vec![doc("b")]).await?;
    let new = b.scan(NS, ScanRequest::default()).await?.snapshot.unwrap();
    assert_eq!((old.epoch, old.wal_seq), (new.epoch, new.wal_seq));
    assert_ne!(old.generation, new.generation);
    assert!(matches!(
        writer.upsert(NS, vec![doc("stale")]).await,
        Err(KallimaError::NamespaceDeleted(_))
    ));

    let next = ScanRequest {
        after_id: first.next_cursor,
        snapshot: Some(old),
        ..Default::default()
    };
    for reader in [&warm, &a] {
        assert!(matches!(
            reader.scan(NS, next.clone()).await,
            Err(KallimaError::SnapshotExpired(_))
        ));
        assert_eq!(ids(reader).await?, ["b"]);
    }
    // A pre-generation cursor cannot prove it belongs to the recreated namespace.
    let mut legacy = next;
    legacy.snapshot.as_mut().unwrap().generation = None;
    assert!(matches!(
        a.scan(NS, legacy).await,
        Err(KallimaError::SnapshotExpired(_))
    ));
    Ok(())
}

#[tokio::test]
async fn metadata_update_does_not_mask_a_remote_compaction() -> Result<()> {
    let store = Store::new();
    let a = store.open("a")?;
    let b = store.open("b")?;
    a.upsert(NS, vec![doc("a")]).await?;
    b.upsert(NS, vec![doc("b")]).await?;
    assert!(b.compact(NS).await?.performed);

    let quota = NamespaceQuota {
        max_docs: Some(5),
        ..Default::default()
    };
    a.set_namespace_quota(NS, Some(quota.clone())).await?;
    assert_eq!(ids(&a).await?, ["a", "b"]);
    let cold = store.open("cold")?;
    assert_eq!(ids(&cold).await?, ["a", "b"]);
    assert_eq!(cold.get_namespace_quota(NS).await?, Some(quota));
    Ok(())
}

#[tokio::test]
async fn stale_text_only_writer_checks_remote_primary_vector_dimension() -> Result<()> {
    let store = Store::new();
    let a = store.open("a")?;
    let b = store.open("b")?;
    a.upsert(NS, vec![doc("a")]).await?;
    b.upsert(
        NS,
        vec![UpsertDoc {
            vector: Some(vec![1., 0.]),
            ..doc("b")
        }],
    )
    .await?;
    let mismatch = UpsertDoc {
        vector: Some(vec![1., 0., 0.]),
        ..doc("c")
    };
    assert!(matches!(
        a.upsert(NS, vec![mismatch]).await,
        Err(KallimaError::DimensionMismatch {
            expected: 2,
            actual: 3
        })
    ));
    assert_eq!(a.compact(NS).await?.compacted_wal_seq, 2);
    assert_eq!(ids(&store.open("cold")?).await?, ["a", "b"]);
    Ok(())
}

#[tokio::test]
async fn stale_writer_obeys_new_doc_limit_without_a_wal_conflict() -> Result<()> {
    let store = Store::new();
    let a = store.open("a")?;
    let b = store.open("b")?;
    a.upsert(NS, vec![doc("a")]).await?;
    let quota = NamespaceQuota {
        max_docs: Some(1),
        ..Default::default()
    };
    b.set_namespace_quota(NS, Some(quota.clone())).await?;
    assert!(matches!(
        a.upsert(NS, vec![doc("b")]).await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs",
            limit: 1,
            ..
        })
    ));
    let cold = store.open("cold")?;
    assert_eq!(cold.get_namespace_quota(NS).await?, Some(quota));
    assert_eq!(ids(&cold).await?, ["a"]);
    Ok(())
}

#[tokio::test]
async fn historical_and_live_reads_share_the_current_qps_window() -> Result<()> {
    let store = Store::new();
    let db = store.open("reader")?;
    db.upsert(NS, vec![doc("a")]).await?;
    db.pin_snapshot(NS, "before_limits", None).await?;
    let quota = NamespaceQuota {
        max_qps: Some(1),
        ..Default::default()
    };
    db.set_namespace_quota(NS, Some(quota)).await?;
    let keys = ["a".into()];
    let historical = || {
        db.get_at(
            NS,
            &keys,
            Some(SnapshotRef::Tag("before_limits".into())),
            false,
            ConsistencyLevel::Strong,
        )
    };
    let live = || db.get(NS, &keys, false, ConsistencyLevel::Strong);

    assert_eq!(live().await?.len(), 1);
    assert!(matches!(
        historical().await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_qps",
            ..
        })
    ));
    store.clock.advance_ms(1_001);
    assert_eq!(historical().await?.len(), 1);
    assert!(matches!(
        live().await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_qps",
            ..
        })
    ));
    Ok(())
}

#[tokio::test]
async fn invalid_scores_fail_before_namespace_or_snapshot_io() -> Result<()> {
    use kallima_core::{MultiQueryRequest, MultiQueryTarget, QueryRequest};
    let store = Store::new();
    let db = store.open("validation")?;
    let before = db.metrics().storage;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let req = QueryRequest {
            vector: Some(vec![bad, 1.]),
            as_of: Some(SnapshotRef::Tag("missing".into())),
            ..Default::default()
        };
        assert!(matches!(
            db.query(NS, req.clone()).await,
            Err(KallimaError::InvalidArgument(_))
        ));
        assert!(matches!(
            db.explain(NS, req.clone(), false).await,
            Err(KallimaError::InvalidArgument(_))
        ));
        assert!(matches!(
            KallimaEngine::compile_query_plan(NS, &req),
            Err(KallimaError::InvalidArgument(_))
        ));
        let multi = MultiQueryRequest {
            targets: vec![MultiQueryTarget::new(NS)],
            vector: req.vector,
            ..Default::default()
        };
        assert!(matches!(
            db.multi_query(multi).await,
            Err(KallimaError::InvalidArgument(_))
        ));
    }
    for bad in [-1., f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        for branch in 0..3 {
            let mut req = QueryRequest::default();
            match branch {
                0 => req.rrf.k = bad,
                1 => req.rrf.vector_weight = bad,
                _ => req.rrf.bm25_weight = bad,
            }
            assert!(matches!(
                db.query(NS, req).await,
                Err(KallimaError::InvalidArgument(_))
            ));
        }
    }
    let mut req = QueryRequest::default();
    req.rrf.k = 0.;
    req.rrf.vector_weight = f32::MAX;
    req.rrf.bm25_weight = f32::MAX;
    assert!(matches!(
        db.query(NS, req).await,
        Err(KallimaError::InvalidArgument(_))
    ));
    let after = db.metrics().storage;
    assert_eq!((before.gets, before.lists), (after.gets, after.lists));
    Ok(())
}
