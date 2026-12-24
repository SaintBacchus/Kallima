//! Exercise the v3 cutover through independent cold clients on the same objects.
#![cfg(any(feature = "ft-tantivy", feature = "ft-sqlite"))]

use super::*;
use crate::clock::ManualClock;
use crate::index::default_registry;
use crate::storage::manifest::load_latest_manifest;
use crate::storage::root_chain::{Isolation, Upgrade};
use crate::{
    CacheConfig, ConsistencyLevel::Strong, EngineConfig, KallimaEngine, PatchDoc, PatchTtl,
    ScanRequest, StorageConfig, UpsertDoc, ValidityScope,
};

const ISOLATED: Isolation = Isolation {
    legacy_clients_fenced: true,
    maintenance_drained: true,
};

fn legacy(
    store: Arc<StorageClient>,
    clock: Arc<ManualClock>,
    dir: std::path::PathBuf,
) -> Result<KallimaEngine> {
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir,
            ..Default::default()
        },
        default_vector_engine: "flat-f32-v1".into(),
        #[cfg(not(feature = "ft-tantivy"))]
        default_fulltext_engine: "sqlite-fts5-v1".into(),
        ..Default::default()
    };
    KallimaEngine::open_with(cfg, default_registry(), clock, store)
}

fn seed(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some("original".into()),
        vector: Some(vec![0.25, 0.75]),
        ..Default::default()
    }
}

#[tokio::test]
async fn cold_cutover_preserves_compacted_rows_tail_and_next_user_sequence() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock.clone(), temp.path().join("source"))?;
    engine
        .upsert(NS, vec![seed(LEFT), seed(RIGHT), seed("anchor")])
        .await?;
    engine.compact(NS).await?;
    clock.set_ms(1_500);
    let patch = PatchDoc {
        id: LEFT.into(),
        text: Some("patched".into()),
        ttl: PatchTtl::SetSecs(1),
        ..Default::default()
    };
    engine.patch(NS, vec![patch]).await?;
    let tail = engine.delete(NS, vec![RIGHT.into()]).await?.wal_seq;
    assert_eq!(tail, 3);
    clock.set_ms(2_499);
    let rows = engine
        .scan(
            NS,
            ScanRequest {
                limit: 10,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await?
        .documents;
    engine.shutdown().await;
    let source = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing v3 manifest")?;
    assert_eq!((source.schema_version, source.compacted_wal_seq), (3, 1));
    assert_eq!(source.segments.len(), 1);
    let mut originals = Vec::new();
    for key in store.list_prefix(&store.ns_prefix(NS)).await? {
        let bytes = store.get_bytes(&key).await?.ok_or("missing v3 object")?;
        originals.push((key, bytes));
    }

    let plan = Upgrade::begin(store.clone(), NS, ISOLATED).await?;
    let pending = plan.replay_pending().await?;
    assert!(pending.contains_key(LEFT) && !pending.contains_key(RIGHT));
    let seal = plan.seal().await?;
    assert_eq!(seal, tail + 1);
    let key = store.wal_key(NS, seal);
    let bytes = store.get_bytes(&key).await?.ok_or("missing seal")?;
    originals.push((key, bytes));
    let takeover = Upgrade::resume(client(&objects), NS, ISOLATED).await?;
    let root = takeover.finish().await?;
    assert_eq!(root.wal_seq(), tail);
    assert!(plan.replay_pending().await.is_err());
    let resumed = Upgrade::resume(client(&objects), NS, ISOLATED).await?;
    assert_eq!(resumed.finish().await?, root);

    let old_store = client(&objects);
    let old = legacy(old_store.clone(), clock, temp.path().join("old"))?;
    assert!(matches!(
        old.count(NS, None, Strong).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert!(matches!(
        old.upsert(NS, vec![seed("late")]).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert!(matches!(
        old.sweep_orphans(NS, 0).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    old.shutdown().await;
    assert_eq!(
        (old_store.metrics().puts, old_store.metrics().deletes),
        (0, 0)
    );

    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let view = writer.snapshot(2_499, ValidityScope::Current).await?;
    assert_eq!(view.root(), &root);
    assert_eq!(view.page(10)?.documents, rows);
    assert!(view.get(RIGHT).is_none());
    let edited = view.get(LEFT).ok_or("missing patched row")?;
    assert_eq!(edited.text.as_deref(), Some("patched"));
    assert_eq!(edited.vector.as_deref(), Some(&[0.25, 0.75][..]));
    assert!(writer
        .snapshot(2_500, ValidityScope::Current)
        .await?
        .get(LEFT)
        .is_none());
    let next = writer
        .write(&[put("next", WriteCondition::None)], 2_501)
        .await?;
    assert_eq!(next.wal_seq, seal);

    // Retire the first routed root and collect a staged, unpublished batch.
    let _staged = writer
        .prepare(&[put("orphan", WriteCondition::None)], 2_502)
        .await?;
    let log = RootLog::bind(client(&objects), NS).await?;
    let base = log.latest().await?.ok_or("missing routed root")?;
    log.commit(&log.prepare(Some(&base), &view.directory, true)?)
        .await?;
    let gc = log.plan_gc(i64::MAX, 0).await?;
    assert!(gc.candidates().any(|p| p.starts_with("streams/")));
    log.quarantine(&gc).await?;
    assert_eq!(log.sweep().await?, gc.candidates().count());
    for (key, expected) in originals {
        assert!(
            store.get_bytes(&key).await? == Some(expected),
            "changed {key}"
        );
    }
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let after = cold.snapshot(2_502, ValidityScope::Current).await?;
    assert_eq!((after.root().wal_seq(), after.count()), (seal, 2));
    assert!(after.get("anchor").is_some() && after.get("next").is_some());
    Ok(())
}

#[tokio::test]
async fn named_v3_snapshot_prevents_preparation_and_leaves_v3_writable() -> TestResult {
    let temp = tempfile::tempdir()?;
    let store = client(&Arc::new(InMemory::new()));
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(store.clone(), clock, temp.path().to_owned())?;
    engine.upsert(NS, vec![seed(LEFT)]).await?;
    engine.pin_snapshot(NS, "preserve", None).await?;
    let before = store.metrics();
    assert!(Upgrade::begin(store.clone(), NS, ISOLATED).await.is_err());
    let after = store.metrics();
    assert_eq!((after.puts, after.deletes), (before.puts, before.deletes));
    assert_eq!(engine.upsert(NS, vec![seed(RIGHT)]).await?.wal_seq, 2);
    engine.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn damaged_docs_with_intact_footer_block_prepare() -> TestResult {
    use crate::storage::kseg::{
        parse_kseg_v2_footer, parse_kseg_v2_trailer, EntryEncoding, DOCS_KCOL_FILE,
    };
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock, temp.path().to_owned())?;
    // Repeated rows keep the KCOL entry on the compressed path.
    let rows = (0..32).map(|n| seed(&format!("row-{n:03}"))).collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    engine.shutdown().await;

    let source = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing v3 manifest")?;
    let segment = source.segments.first().ok_or("missing segment")?;
    let key = store.segment_key(NS, &segment.seg_id);
    let mut data = store.get_bytes(&key).await?.ok_or("missing kseg")?.to_vec();
    let (offset, len, crc) = parse_kseg_v2_trailer(&data).ok_or("missing trailer")?;
    let start = offset as usize;
    let footer = parse_kseg_v2_footer(&data[start..start + len as usize], crc)?;
    let docs = footer.entry(DOCS_KCOL_FILE).ok_or("missing docs.kcol")?;
    assert_eq!(docs.encoding, EntryEncoding::Zstd);
    data[docs.offset as usize] ^= 1;
    store.put_overwrite(&key, data.into()).await?;

    let before = store.metrics().puts;
    assert!(Upgrade::begin(store.clone(), NS, ISOLATED).await.is_err());
    assert_eq!(store.metrics().puts, before);
    assert_eq!(
        store.inspect_namespace(NS).await?.latest_manifest_epoch,
        Some(source.epoch)
    );
    Ok(())
}

#[tokio::test]
async fn late_append_cannot_claim_a_collected_v3_slot_after_sealing() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock.clone(), temp.path().to_owned())?;
    engine.upsert(NS, vec![seed(LEFT)]).await?;
    let stale = WalBatch {
        seq: 2,
        written_at_ms: 1_000,
        ops: vec![WalOp::Delete { id: LEFT.into() }],
    };
    let delayed = Upgrade::admit_append(client(&objects), NS, &stale).await?;
    assert_eq!(
        engine.upsert(NS, vec![seed(RIGHT)]).await?.wal_seq,
        stale.seq
    );
    assert_eq!(engine.compact(NS).await?.compacted_wal_seq, stale.seq);
    clock.advance_ms(EngineConfig::default().compaction.gc_grace_period_secs as i64 * 1_000 + 1);
    engine.compact(NS).await?;
    engine.shutdown().await;
    assert!(!store.exists(&store.wal_key(NS, stale.seq)).await?);

    let plan = Upgrade::begin(store, NS, ISOLATED).await?;
    assert_eq!(plan.seal().await?, 3);
    assert!(delayed.send().await.is_err());
    assert_eq!(plan.finish().await?.wal_seq(), stale.seq);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let (_, docs) = cold.replay().await?;
    assert_eq!(docs.len(), 2);
    assert!(docs.contains_key(LEFT) && docs.contains_key(RIGHT));
    Ok(())
}

#[tokio::test]
async fn replay_physical_pages_preserves_optional_text_vectors_attributes_and_masks() -> TestResult
{
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock, temp.path().join("pages"))?;
    let n = crate::storage::kcol::KCOL_BLOCK_SIZE * 2 + 3;
    let rows = (0..n)
        .rev()
        .map(|i| {
            let mut row = seed(&format!("doc-{i:04}"));
            row.text = match i % 3 {
                0 => None,
                1 => Some(String::new()),
                _ => Some(format!("第 {i} 行 🦋")),
            };
            row.attributes
                .insert("rank".into(), crate::AttrValue::I64(i as i64));
            row
        })
        .collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    let deleted = vec!["doc-0001".to_owned(), "doc-0256".to_owned()];
    engine.delete(NS, deleted.clone()).await?;
    engine.compact(NS).await?;
    let rows = engine
        .scan(
            NS,
            ScanRequest {
                limit: n,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await?
        .documents;
    assert_eq!(rows.len(), n - deleted.len());
    engine.shutdown().await;
    Upgrade::begin(client(&objects), NS, ISOLATED)
        .await?
        .finish()
        .await?;
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let (_, docs) = cold.replay().await?;
    assert_eq!(docs.len(), rows.len());
    for row in rows {
        assert_eq!(docs.get(&row.id), Some(&row));
    }
    Ok(())
}
