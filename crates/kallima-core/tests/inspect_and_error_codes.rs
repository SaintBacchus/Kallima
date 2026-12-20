//! `inspect_namespace` (layout snapshot with no body reads) and the stable `KallimaError`
//! code / kind / retryability contract (docs/STABILITY.md §2).

use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    CacheConfig, EngineConfig, ErrorKind, KallimaEngine, KallimaError, StorageConfig, UpsertDoc,
};

fn doc(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some(format!("inspectable document {id}")),
        vector: Some(vec![0.1, 0.2, 0.3, 0.4]),
        attributes: BTreeMap::new(),
        ttl_secs: None,
        created_at_ms: None,
    }
}

#[tokio::test]
async fn inspect_reports_layout_without_reading_segment_bodies() {
    let tmp = tempfile::tempdir().unwrap();
    let storage_cfg = StorageConfig::Local {
        local_root: tmp.path().join("objects"),
    };
    let storage = Arc::new(StorageClient::from_config(&storage_cfg).unwrap());
    let cfg = EngineConfig {
        storage: storage_cfg,
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        Arc::new(ManualClock::new(1_700_000_000_000)),
        storage.clone(),
    )
    .unwrap();

    // Unknown namespace: no Manifest -> None (not an error).
    assert!(engine.inspect_namespace("ghost").await.unwrap().is_none());

    // WAL only: pending WAL, no segments.
    engine
        .upsert("ns", (0..5).map(|i| doc(&format!("d{i}"))).collect())
        .await
        .unwrap();
    let before = engine.inspect_namespace("ns").await.unwrap().unwrap();
    assert_eq!(before.namespace, "ns");
    assert!(before.segments.is_empty());
    assert_eq!(before.pending_wal_count, 1);
    assert!(before.pending_wal_bytes > 0);

    // After compaction: one segment holding all docs, nothing pending.
    engine.compact_full("ns").await.unwrap();
    let after = engine.inspect_namespace("ns").await.unwrap().unwrap();
    assert_eq!(after.segments.len(), 1);
    assert_eq!(after.live_docs, 5);
    assert_eq!(after.pending_wal_count, 0);
    assert_eq!(after.total_segment_bytes, after.segments[0].size_bytes);
    assert_eq!(after.vector_dim, Some(4));
    assert_eq!(before.manifest_epoch, None);
    assert!(after.manifest_epoch.is_some());

    // A delete is a new pending WAL; the segment itself is untouched until compaction.
    engine.delete("ns", vec!["d0".into()]).await.unwrap();
    let del = engine.inspect_namespace("ns").await.unwrap().unwrap();
    assert_eq!(del.pending_wal_count, 1);
    assert_eq!(del.segments[0].deleted_count, 0);

    // Contract: inspecting must not download the segment body.
    let seg_bytes = after.segments[0].size_bytes;
    let dl0 = storage.metrics().bytes_downloaded;
    let _ = engine.inspect_namespace("ns").await.unwrap().unwrap();
    let delta = storage.metrics().bytes_downloaded - dl0;
    assert!(
        delta < seg_bytes,
        "inspect downloaded {delta} B but the segment is {seg_bytes} B: it must read only the Manifest"
    );

    // Bad namespace ids are rejected like every other API.
    assert!(matches!(
        engine.inspect_namespace("../escape").await,
        Err(KallimaError::InvalidArgument(_))
    ));
}

#[test]
fn error_contract_is_stable_for_bindings() {
    let e = KallimaError::InvalidArgument("x".into());
    assert_eq!(e.code(), "KLM-E1001");
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert_eq!(e.kind().as_str(), "invalid_input");
    assert!(!e.is_retryable());

    let q = KallimaError::QuotaExceeded {
        namespace: "n".into(),
        resource: "docs",
        current: 2,
        limit: 1,
    };
    assert_eq!(q.code(), "KLM-E4001");
    assert_eq!(q.kind(), ErrorKind::QuotaExceeded);

    assert_eq!(KallimaError::EngineClosed.code(), "KLM-E5001");
    assert_eq!(
        KallimaError::CorruptArtifact("c".into()).code(),
        "KLM-E6001"
    );
    assert!(KallimaError::PreconditionFailed("p".into()).is_retryable());
}
