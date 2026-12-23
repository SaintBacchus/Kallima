//! A previously admitted operation resumes after another engine deletes and
//! recreates the namespace. Each engine has its own client, injector and cache.
use std::future::{poll_fn, Future};
use std::sync::Arc;
use std::task::Poll;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::StorageClient;
use kallima_core::{
    CompactionConfig, EngineConfig, KallimaEngine, KallimaError, NamespaceQuota, Result,
    ScanRequest, UpsertDoc,
};
use object_store::memory::InMemory;

const NS: &str = "tenant";

struct Fixture {
    store: Arc<InMemory>,
    clock: Arc<ManualClock>,
    caches: tempfile::TempDir,
    compaction: CompactionConfig,
}

impl Fixture {
    fn new() -> Self {
        Self {
            store: Arc::new(InMemory::new()),
            clock: Arc::new(ManualClock::new(1_700_000_000_000)),
            caches: tempfile::tempdir().unwrap(),
            compaction: CompactionConfig::default(),
        }
    }

    fn open(&self, cache: &str) -> Result<KallimaEngine> {
        let mut cfg = EngineConfig {
            compaction: self.compaction.clone(),
            ..Default::default()
        };
        cfg.cache.dir = self.caches.path().join(cache);
        cfg.cache.idle_unload_secs = 0;
        let client = StorageClient::new_with_io(self.store.clone(), None, cfg.io.clone());
        KallimaEngine::open_with(
            cfg,
            default_registry(),
            self.clock.clone(),
            Arc::new(client),
        )
    }

    async fn original_writer(&self) -> Result<KallimaEngine> {
        let old = self.open("old")?;
        old.upsert(NS, vec![doc("old")]).await?;
        Ok(old)
    }

    async fn recreate_during<T: std::fmt::Debug>(
        &self,
        old: &KallimaEngine,
        point: FailpointKind,
        operation: impl Future<Output = Result<T>>,
    ) -> Result<()> {
        let live = self.open("live")?;
        let injector = old.fault_injector();
        let mut rule = FaultRule::once(point, FaultAction::SlowTailMs(50));
        if point == FailpointKind::GcDelete {
            rule = rule.with_key_contains("/wal/");
        }
        injector.add_rule(rule);
        tokio::pin!(operation);
        // The injected delay gives the future a yield point. Stop polling it
        // there, so the order holds even if recreation takes longer than 50 ms.
        poll_fn(|cx| {
            if let Poll::Ready(result) = operation.as_mut().poll(cx) {
                panic!("operation completed before pausing at {point:?}: {result:?}");
            }
            if injector.fired_count(point) == 1 {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;

        live.delete_namespace(NS).await?;
        live.upsert(NS, vec![doc("new")]).await?;
        assert_eq!(ids(&live).await?, ["new"]);
        let retired = operation.await;

        // Check the acknowledged write before doing any further mutations that
        // could hide a missing WAL or replace a stale manifest.
        let cold = self.open("cold")?;
        assert_eq!(ids(&live).await?, ["new"], "retired operation: {retired:?}");
        assert_eq!(ids(&cold).await?, ["new"]);
        assert_eq!(cold.get_namespace_quota(NS).await?, None);
        live.upsert(NS, vec![doc("next")]).await?;
        assert_eq!(ids(&live).await?, ["new", "next"]);
        assert_eq!(ids(&cold).await?, ["new", "next"]);
        let check = cold.verify_namespace(NS, Default::default()).await?;
        assert!(check.healthy, "{:?}", check.issues);

        // Maintenance may complete in an isolated, retired generation. A
        // delayed WAL append must not acknowledge an unreachable document.
        match retired {
            Ok(_) if point != FailpointKind::WalPut => {}
            Err(
                KallimaError::NamespaceDeleted(_)
                | KallimaError::NamespaceNotFound(_)
                | KallimaError::PreconditionFailed(_),
            ) => {}
            other => panic!("unexpected outcome at {point:?}: {other:?}"),
        }
        Ok(())
    }
}

fn doc(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some(id.into()),
        ..Default::default()
    }
}

async fn ids(engine: &KallimaEngine) -> Result<Vec<String>> {
    let page = engine.scan(NS, ScanRequest::default()).await?;
    Ok(page.documents.into_iter().map(|d| d.id).collect())
}

#[tokio::test]
async fn late_segment_upload_cannot_resurrect_old_documents() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    fixture
        .recreate_during(&old, FailpointKind::SegmentMultipartUpload, old.compact(NS))
        .await
}

#[tokio::test]
async fn late_manifest_cannot_reference_a_purged_segment() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    fixture
        .recreate_during(&old, FailpointKind::ManifestCas, old.compact(NS))
        .await
}

#[tokio::test]
async fn immediate_gc_cannot_delete_the_recreated_wal() -> Result<()> {
    let mut fixture = Fixture::new();
    fixture.compaction.gc_grace_period_secs = 0;
    let old = fixture.original_writer().await?;
    fixture
        .recreate_during(&old, FailpointKind::GcDelete, old.compact(NS))
        .await
}

#[tokio::test]
async fn deferred_gc_cannot_delete_the_recreated_wal_after_default_grace() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    let first = old.compact(NS).await?;
    assert!(first.performed);
    assert_eq!(first.gc_deleted_objects, 0);
    let grace_ms = fixture.compaction.gc_grace_period_secs as i64 * 1000;
    fixture.clock.advance_ms(grace_ms + 1);
    // With no additional writes, the second compaction only sweeps due objects.
    fixture
        .recreate_during(&old, FailpointKind::GcDelete, old.compact(NS))
        .await
}

#[tokio::test]
async fn late_wal_cannot_block_the_recreated_namespace() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    fixture
        .recreate_during(
            &old,
            FailpointKind::WalPut,
            old.upsert(NS, vec![doc("late")]),
        )
        .await
}

#[tokio::test]
async fn late_initial_quota_cannot_constrain_the_recreated_namespace() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    let quota = NamespaceQuota {
        max_docs: Some(1),
        ..Default::default()
    };
    fixture
        .recreate_during(
            &old,
            FailpointKind::ManifestCas,
            old.set_namespace_quota(NS, Some(quota)),
        )
        .await
}

#[tokio::test]
async fn repeated_recreation_and_sweep_keep_only_the_current_wal() -> Result<()> {
    let fixture = Fixture::new();
    let old = fixture.original_writer().await?;
    let store = StorageClient::new(fixture.store.clone(), None);
    for index in 1..=3 {
        let previous = store
            .list_ns_object_metas(NS)
            .await?
            .into_iter()
            .find(|meta| meta.rel_key.ends_with(".wal"))
            .unwrap()
            .location;
        let wal = store.get_bytes(&previous).await?.unwrap();
        old.delete_namespace(NS).await?;
        assert!(old.list_namespaces(None).await?.is_empty());
        // A request already on the wire can arrive even after purge returned.
        store.put_create(&previous, wal).await?;
        assert!(old.list_namespaces(None).await?.is_empty());
        let id = format!("live_{index}");
        assert_eq!(old.upsert(NS, vec![doc(&id)]).await?.wal_seq, 1);
        let before = store.inspect_namespace(NS).await?;
        assert_eq!(before.wal_seqs, [1]);
        assert_eq!(old.plan_sweep_orphans(NS, 0).await?.orphan_objects.len(), 1);
        assert!(store.exists(&previous).await?);
        assert_eq!(old.sweep_orphans(NS, 0).await?.orphan_objects_deleted, 1);
        assert!(!store.exists(&previous).await?);
        assert_eq!(
            store.inspect_namespace(NS).await?.latest_manifest_epoch,
            None
        );
        assert_eq!(ids(&fixture.open(&format!("cold_{index}"))?).await?, [id]);
        // Retiring successive incarnations must not accumulate markers.
        assert_eq!(store.list_prefix(&store.ns_prefix(NS)).await?.len(), 2);
    }
    Ok(())
}
