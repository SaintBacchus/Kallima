//! Compatibility must hold through engine entry points, including an already hot writer.
use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::manifest::{
    commit_next_manifest, load_latest_manifest, write_tombstone, Manifest,
};
use kallima_core::storage::wal::{append_wal_conditional, decode_wal_batch, Setsum, WalBatch};
use kallima_core::storage::StorageClient;
use kallima_core::{
    ConsistencyLevel::Strong, EngineConfig, KallimaEngine, KallimaError, QueryRequest, Result,
    SnapshotRef, UpsertDoc,
};
use object_store::memory::InMemory;
use serde_json::{json, Value};

const NS: &str = "compat";

fn doc(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some(id.into()),
        ..Default::default()
    }
}

struct Fixture {
    remote: Arc<InMemory>,
    caches: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Result<Self> {
        Ok(Self {
            remote: Arc::new(InMemory::new()),
            caches: tempfile::tempdir()?,
        })
    }

    fn open(&self, cache: &str) -> Result<(KallimaEngine, Arc<StorageClient>)> {
        let mut cfg = EngineConfig::default();
        cfg.cache.dir = self.caches.path().join(cache);
        cfg.cache.idle_unload_secs = 0;
        let store = Arc::new(StorageClient::new(self.remote.clone(), None));
        let engine = KallimaEngine::open_with(
            cfg,
            default_registry(),
            Arc::new(ManualClock::new(2_000_000_000_000)),
            store.clone(),
        )?;
        Ok((engine, store))
    }

    // Keep the real segment, generation, WAL checksum and compacted watermark.
    async fn seed(&self) -> Result<(Arc<StorageClient>, Value)> {
        let (engine, store) = self.open("writer")?;
        engine.upsert(NS, vec![doc("baseline")]).await?;
        let epoch = engine.compact_full(NS).await?.new_epoch;
        engine.shutdown().await;
        let key = store.manifest_epoch_key(NS, epoch);
        let raw = store.get_bytes(&key).await?.unwrap();
        Ok((store, serde_json::from_slice(&raw).unwrap()))
    }
}

async fn objects(store: &StorageClient) -> Result<BTreeMap<String, Bytes>> {
    let mut all = BTreeMap::new();
    for key in store.list_prefix(&store.key("ns")).await? {
        all.insert(key.to_string(), store.get_bytes(&key).await?.unwrap());
    }
    Ok(all)
}

async fn check_reads(engine: &KallimaEngine, base_epoch: u64) -> Result<()> {
    let snap = engine.open_read_snapshot(NS, Strong).await?;
    assert_eq!((snap.epoch, snap.wal_seq), (base_epoch, 2));
    let ids = ["baseline".to_owned(), "tail".to_owned()];
    let rows = engine.get(NS, &ids, false, Strong).await?;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].id, ids[0]);
    assert_eq!(rows[1].id, ids[1]);
    let historical = engine
        .get_at(
            NS,
            &ids,
            Some(SnapshotRef::Epoch(base_epoch)),
            false,
            Strong,
        )
        .await?;
    assert_eq!(historical.len(), 1);
    assert_eq!(historical[0].id, ids[0]);
    let hits = engine
        .query(
            NS,
            QueryRequest {
                text: Some("baseline".into()),
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(hits.results.len(), 1);
    assert_eq!(hits.results[0].id, ids[0]);
    Ok(())
}

#[tokio::test]
async fn legacy_single_stream_survives_wal_replay_and_recompaction() -> Result<()> {
    for version in 1..=3 {
        let fixture = Fixture::new()?;
        let (store, mut m) = fixture.seed().await?;
        let epoch = m["epoch"].as_u64().unwrap();
        m["schema_version"] = json!(version);
        m["optional_future_hint"] = json!({"unrecognized": true});
        if version == 1 {
            let segments = m.as_object_mut().unwrap().remove("segments").unwrap();
            m["active_segment"] = segments[0].clone();
        }
        if version == 3 {
            m["required_features"] = json!([]);
        }
        // Replace only the fixture bytes before opening a fresh reader.
        store
            .put_overwrite(&store.manifest_epoch_key(NS, epoch), m.to_string().into())
            .await?;
        let (hot, client) = fixture.open("hot")?;
        assert_eq!(hot.count(NS, None, Strong).await?, 1);
        // The single-stream hot path needs only its usual head check.
        let warm = client.metrics();
        assert_eq!(hot.open_read_snapshot(NS, Strong).await?.epoch, epoch);
        let before = client.metrics();
        assert_eq!(before.lists - warm.lists, 1);
        assert_eq!(before.gets, warm.gets);
        assert_eq!(before.range_gets, warm.range_gets);
        assert_eq!(hot.upsert(NS, vec![doc("tail")]).await?.wal_seq, 2);
        let after = client.metrics();
        assert_eq!(after.puts - before.puts, 1);
        assert_eq!(after.gets, before.gets, "unexpected metadata GET");
        assert_eq!(after.range_gets, before.range_gets);
        check_reads(&hot, epoch).await?;
        let mut expected: Setsum = serde_json::from_value(m["compacted_setsum"].clone()).unwrap();
        let tail = store.get_bytes(&store.wal_key(NS, 2)).await?.unwrap();
        let (batch, crc) = decode_wal_batch(&tail)?;
        expected.insert(Setsum::from_wal(2, batch.ops.len(), crc));
        hot.shutdown().await;

        let (cold, _) = fixture.open("cold")?;
        check_reads(&cold, epoch).await?;
        cold.compact_full(NS).await?;
        cold.shutdown().await;
        let latest = load_latest_manifest(&store, NS).await?.unwrap();
        assert_eq!((latest.schema_version, latest.compacted_wal_seq), (3, 2));
        assert_eq!(latest.compacted_setsum, expected);
        let (reopened, _) = fixture.open("reopened")?;
        assert_eq!(reopened.count(NS, None, Strong).await?, 2);
        for key in objects(&store).await?.keys() {
            let rel = key.strip_prefix("ns/compat/").unwrap();
            assert!(
                rel == "generation"
                    || rel.starts_with("manifests/")
                    || rel.starts_with("segments/")
                    || rel.starts_with("wal/"),
                "unexpected single-stream object {key}"
            );
        }
    }
    Ok(())
}

#[track_caller]
fn unsupported<T>(result: Result<T>) {
    match result {
        Err(err @ KallimaError::UnsupportedManifest(_)) => {
            assert_eq!(err.code(), "KLM-1007");
            assert!(!err.is_retriable());
        }
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("unsupported manifest accepted"),
    }
}

#[tokio::test]
async fn unsupported_new_head_blocks_hot_and_cold_access_without_side_effects() -> Result<()> {
    for change in [
        json!({"required_features": ["future_feature"]}),
        json!({"schema_version": 4}),
    ] {
        let fixture = Fixture::new()?;
        let (store, mut m) = fixture.seed().await?;
        let epoch = m["epoch"].as_u64().unwrap();
        let (hot, hot_store) = fixture.open("hot")?;
        assert_eq!(hot.count(NS, None, Strong).await?, 1);
        // A different client publishes new metadata while the WAL stays unchanged.
        m.as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        m["epoch"] = json!(epoch + 1);
        m["commit_id"] = json!("external-writer");
        let head = store.manifest_epoch_key(NS, epoch + 1);
        store.put_create(&head, m.to_string().into()).await?;
        store
            .put_create(
                &store.segment_key(NS, "orphan"),
                Bytes::from_static(b"orphan"),
            )
            .await?;
        let before = objects(&store).await?;

        hot.fault_injector().add_rule(
            FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
                .with_key_contains(head.to_string()),
        );
        assert!(hot.upsert(NS, vec![doc("miss")]).await.is_err());
        assert_eq!(hot.fault_injector().fired_count(FailpointKind::ReadGet), 1);
        unsupported(hot.upsert(NS, vec![doc("hot")]).await);
        unsupported(hot.count(NS, None, Strong).await);
        let (cold, cold_store) = fixture.open("cold")?;
        unsupported(cold.open_read_snapshot(NS, Strong).await);
        unsupported(cold.upsert(NS, vec![doc("cold")]).await);
        unsupported(cold.compact_full(NS).await);
        unsupported(cold.branch_namespace(NS, "copy").await);
        unsupported(cold.plan_restore(NS, SnapshotRef::Epoch(epoch)).await);
        unsupported(cold.restore_namespace(NS, SnapshotRef::Epoch(epoch)).await);
        unsupported(cold.plan_sweep_orphans(NS, 0).await);
        unsupported(cold.sweep_orphans(NS, 0).await);
        unsupported(cold.verify_namespace(NS, Default::default()).await);
        unsupported(cold.delete_namespace(NS).await);
        let mut next = Manifest::new_empty(NS, 0);
        next.epoch = epoch + 2;
        unsupported(commit_next_manifest(&cold_store, NS, &next, epoch + 1).await);
        let batch = WalBatch {
            seq: 2,
            written_at_ms: 0,
            ops: vec![],
        };
        unsupported(append_wal_conditional(&cold_store, NS, &batch).await);
        unsupported(write_tombstone(&cold_store, NS, 0).await);
        unsupported(cold_store.purge_namespace_objects(NS).await);
        for client in [hot_store, cold_store] {
            let metrics = client.metrics();
            assert_eq!((metrics.puts, metrics.deletes), (0, 0));
        }
        assert!(
            objects(&store).await? == before,
            "store changed for {change}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn unsupported_pin_blocks_restore_and_reachability_proofs() -> Result<()> {
    let fixture = Fixture::new()?;
    let (store, mut head) = fixture.seed().await?;
    let epoch = head["epoch"].as_u64().unwrap();
    let mut pinned = head.clone();
    pinned["required_features"] = json!(["different_reachability"]);
    store
        .put_overwrite(
            &store.manifest_epoch_key(NS, epoch),
            pinned.to_string().into(),
        )
        .await?;
    head["epoch"] = json!(epoch + 1);
    head["pinned_snapshots"] = json!({"kept":{"name":"kept","epoch":epoch,"created_at_ms":1}});
    store
        .put_create(
            &store.manifest_epoch_key(NS, epoch + 1),
            head.to_string().into(),
        )
        .await?;

    let (cold, client) = fixture.open("cold")?;
    assert_eq!(cold.count(NS, None, Strong).await?, 1);
    unsupported(cold.plan_restore(NS, SnapshotRef::Epoch(epoch)).await);
    unsupported(cold.restore_namespace(NS, SnapshotRef::Epoch(epoch)).await);
    unsupported(cold.verify_namespace(NS, Default::default()).await);
    unsupported(cold.sweep_orphans(NS, 0).await);
    let metrics = client.metrics();
    assert_eq!((metrics.puts, metrics.deletes), (0, 0));
    Ok(())
}

#[tokio::test]
async fn expired_unknown_grace_root_stops_gc_before_publication() -> Result<()> {
    let fixture = Fixture::new()?;
    let (store, mut head) = fixture.seed().await?;
    let epoch = head["epoch"].as_u64().unwrap();
    let mut next = load_latest_manifest(&store, NS).await?.unwrap();
    next.epoch = epoch + 2;
    assert!(matches!(
        commit_next_manifest(&store, NS, &next, epoch + 1).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let mut grace = head.clone();
    grace["required_features"] = json!(["different_reachability"]);
    store
        .put_overwrite(
            &store.manifest_epoch_key(NS, epoch),
            grace.to_string().into(),
        )
        .await?;
    head["epoch"] = json!(epoch + 1);
    head["pending_gc"] =
        json!([{"rel_key":StorageClient::manifest_epoch_rel_key(NS, epoch),"delete_after_ms":1}]);
    store
        .put_create(
            &store.manifest_epoch_key(NS, epoch + 1),
            head.to_string().into(),
        )
        .await?;
    let before = objects(&store).await?;
    let (cold, client) = fixture.open("cold")?;
    unsupported(cold.compact_full(NS).await);
    unsupported(cold.sweep_orphans(NS, 0).await);
    unsupported(cold.verify_namespace(NS, Default::default()).await);
    let metrics = client.metrics();
    assert_eq!((metrics.puts, metrics.deletes), (0, 0));
    assert!(objects(&store).await? == before);
    Ok(())
}

#[tokio::test]
async fn check_format_before_projecting_the_single_stream_body() -> Result<()> {
    let store = StorageClient::new(Arc::new(InMemory::new()), None);
    let key = store.manifest_epoch_key(NS, 1);
    for raw in [
        r#"{"schema_version":0}"#,
        r#"{"schema_version":4,"roots":[]}"#,
        r#"{"schema_version":3,"required_features":["new_layout"]}"#,
    ] {
        store
            .put_overwrite(&key, Bytes::from_static(raw.as_bytes()))
            .await?;
        unsupported(load_latest_manifest(&store, NS).await);
    }
    for fields in [
        r#""required_features":null"#,
        r#""required_features":[1]"#,
        r#""required_features":[],"required_features":[]"#,
    ] {
        let mut m = Manifest::new_empty(NS, 0);
        m.epoch = 1;
        let valid = serde_json::to_string(&m).unwrap();
        let malformed = valid.replacen('{', &format!("{{{fields},"), 1);
        store.put_overwrite(&key, malformed.into()).await?;
        assert!(matches!(
            load_latest_manifest(&store, NS).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    Ok(())
}
