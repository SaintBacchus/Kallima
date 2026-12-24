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
    // A smaller tier interleaves the first segment on both sides of a page boundary.
    let extra = ["doc-0000-a", "doc-0255-a", "doc-0512-a"].map(seed);
    let n = n + extra.len();
    engine.upsert(NS, extra.into()).await?;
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
    let source = load_latest_manifest(&client(&objects), NS)
        .await?
        .ok_or("no source")?;
    assert_eq!(source.segments.len(), 2);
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
    cold.log
        .commit(&cold.prepare_primary_index().await?)
        .await?;
    let oracle = cold.snapshot(1100, ValidityScope::All).await?;
    let view = cold.lazy_snapshot(1100, ValidityScope::All).await?;
    super::scan::compare(&view, &oracle).await?;
    let head = view.page(512).await?;
    let token = head.next.ok_or("missing cross-leaf cursor")?;
    let tail = LazySnapshot::resume_in(client(&objects), NS, &token, 512).await?;
    assert!(tail.next.is_none());
    assert!(head
        .documents
        .iter()
        .chain(&tail.documents)
        .eq(oracle.iter()));
    Ok(())
}

#[tokio::test]
async fn lazy_v3_points_match_full_replay_across_text_pages_and_ordered_tail() -> TestResult {
    use crate::storage::kseg::{parse_kseg_v2_footer, parse_kseg_v2_trailer, DOCS_KCOL_FILE};
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock, temp.path().to_owned())?;
    // As in the KSG2 range tests, keep four text frames above the compression threshold.
    let mut state = 13u32;
    let rows = (0..4 * crate::storage::kcol::KCOL_BLOCK_SIZE)
        .map(|i| {
            let mut row = seed(&format!("d{i:04}"));
            row.text = Some(
                (0..512)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        char::from(b' ' + (state >> 26) as u8)
                    })
                    .collect(),
            );
            row.named_vectors.insert("alt".into(), vec![i as f32, 1.0]);
            row
        })
        .collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    engine.delete(NS, vec!["d0255".into()]).await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    let source = load_latest_manifest(&store, NS).await?.ok_or("no source")?;
    let seg = &source.segments[0];
    assert_eq!(seg.deleted_count, 1);
    let key = store.segment_key(NS, &seg.seg_id);
    let raw = store.get_bytes(&key).await?.ok_or("no KSEG")?;
    let (pos, len, crc) = parse_kseg_v2_trailer(&raw).ok_or("no trailer")?;
    let footer = parse_kseg_v2_footer(&raw[pos as usize..][..len as usize], crc)?;
    assert!(footer.docs_ranges.is_some());
    let whole = footer
        .entry(DOCS_KCOL_FILE)
        .ok_or("no docs")?
        .compressed_len;
    let batch = WalBatch {
        seq: source.compacted_wal_seq + 1,
        written_at_ms: 1_500,
        ops: vec![
            WalOp::RecordAccess {
                entries: vec![("d0256".into(), 2, 1_300), ("d0512".into(), 1, 1_350)],
            },
            WalOp::Patch {
                patch: PatchDoc {
                    id: "d0256".into(),
                    text: Some("changed".into()),
                    ttl: PatchTtl::SetSecs(1),
                    ..Default::default()
                },
            },
            WalOp::RecordAccess {
                entries: vec![("d0256".into(), 3, 1_450)],
            },
            WalOp::Supersede {
                old_id: "d0512".into(),
                new_document: Document {
                    id: RIGHT.into(),
                    created_at_ms: 1_500,
                    updated_at_ms: 1_500,
                    valid_from_ms: Some(1_600),
                    ..Default::default()
                },
                effective_at_ms: 1_600,
                idempotency_key: Some("revision".into()),
            },
            WalOp::Delete { id: "d0768".into() },
        ],
    };
    crate::storage::wal::append_wal_conditional(&store, NS, &batch).await?;
    let root = Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let eager = writer.snapshot(2_499, ValidityScope::All).await?;
    let cold = client(&objects);
    let view = LazySnapshot::open(cold.clone(), NS, 2_499, ValidityScope::All).await?;
    assert_eq!(view.root(), &root);
    let before = cold.metrics().bytes_downloaded;
    assert_eq!(view.get("d0000").await?.as_ref(), eager.get("d0000"));
    assert!(cold.metrics().bytes_downloaded - before < whole);
    for id in [
        "d0255", "d0256", "d0512", "d0768", "d1023", RIGHT, "missing",
    ] {
        assert_eq!(view.get(id).await?.as_ref(), eager.get(id), "{id}");
    }
    assert!(cold.metrics().range_gets > 0);
    assert!(eager.get("d0255").is_none() && eager.get("d0768").is_none());
    let patched = eager.get("d0256").ok_or("patch lost")?;
    assert_eq!(patched.access_count, 5);
    assert_eq!(patched.last_accessed_at_ms, Some(1_450));
    assert_eq!(patched.text.as_deref(), Some("changed"));
    assert_eq!(patched.vector.as_deref(), Some(&[0.25, 0.75][..]));
    assert_eq!(patched.named_vectors["alt"], [256.0, 1.0]);
    let old = eager.get("d0512").ok_or("missing superseded row")?;
    assert_eq!(old.superseded_by.as_deref(), Some(RIGHT));
    assert!(eager.get(RIGHT).is_some());
    assert_eq!(view.materialize().await?.documents, eager.documents);
    let expired = LazySnapshot::open(client(&objects), NS, 2_500, ValidityScope::All).await?;
    assert!(expired.get("d0256").await?.is_none());
    writer
        .log
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let indexed = writer.lazy_snapshot(2_499, ValidityScope::All).await?;
    let ids = [
        "d1023", "d0255", "d0256", "d0512", "d0768", RIGHT, "missing", "d0000", "d0256",
    ];
    assert_eq!(
        indexed.get_many(&ids).await?,
        ids.map(|id| eager.get(id).cloned())
    );
    super::scan::compare(&indexed, &eager).await?;
    let indexed_expired = writer.lazy_snapshot(2_500, ValidityScope::All).await?;
    assert!(indexed_expired.get("d0256").await?.is_none());
    Ok(())
}

#[tokio::test]
async fn lazy_v3_validates_seal_and_propagates_deferred_io_errors() -> TestResult {
    use FailpointKind::{ReadGet, ReadRange};
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock, temp.path().to_owned())?;
    let rows = (0..16).map(|i| seed(&format!("d{i}"))).collect();
    engine.upsert(NS, rows).await?;
    engine.compact(NS).await?;
    engine.delete(NS, vec!["d0".into()]).await?;
    engine.compact(NS).await?;
    let patch = PatchDoc {
        id: "d1".into(),
        text: Some("delta".into()),
        ..Default::default()
    };
    let tail = engine.patch(NS, vec![patch]).await?.wal_seq;
    engine.shutdown().await;
    let plan = Upgrade::begin(client(&objects), NS, ISOLATED).await?;
    let seal = plan.seal().await?;
    let root = plan.finish().await?;
    assert_eq!(root.wal_seq(), tail);

    let user_wal = format!("/wal/{tail:012}.wal");
    for dependency in [".kseg", ".del", user_wal.as_str()] {
        let cold = client(&objects);
        let faults = cold.fault_injector();
        for point in [ReadGet, ReadRange] {
            faults.add_rule(
                FaultRule::repeat(point, u64::MAX, FaultAction::StorageError("read".into()))
                    .with_key_contains(dependency),
            );
        }
        let view = LazySnapshot::open(cold.clone(), NS, 2_000, ValidityScope::All).await?;
        assert_eq!(faults.total_fired(), 0, "eager read of {dependency}");
        assert!(view.get("d1").await.is_err(), "swallowed {dependency}");
        assert!(faults.total_fired() > 0, "unused {dependency}");
        assert_eq!((cold.metrics().puts, cold.metrics().deletes), (0, 0));
    }
    let cold = client(&objects);
    let damage = FaultAction::FlipBitRead {
        byte_offset: 4,
        bit_mask: 1,
    };
    let rule = FaultRule::once(ReadGet, damage).with_key_contains(format!("/wal/{seal:012}.wal"));
    cold.fault_injector().add_rule(rule);
    let rejected = LazySnapshot::open(cold.clone(), NS, 2_000, ValidityScope::All).await;
    assert!(matches!(rejected, Err(KallimaError::CorruptArtifact(_))));
    assert_eq!(cold.fault_injector().fired_count(ReadGet), 1);
    Ok(())
}

#[tokio::test]
async fn lazy_routed_tombstone_and_expired_replacement_mask_unread_legacy_rows() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let engine = legacy(
        client(&objects),
        Arc::new(ManualClock::new(1_000)),
        temp.path().to_owned(),
    )?;
    engine.upsert(NS, vec![seed(LEFT), seed(RIGHT)]).await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    Upgrade::begin(client(&objects), NS, ISOLATED)
        .await?
        .finish()
        .await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let before = writer.lazy_snapshot(4_000, ValidityScope::All).await?;
    let changes = [
        Change {
            condition: WriteCondition::None,
            op: WalOp::Delete { id: LEFT.into() },
        },
        Change {
            condition: WriteCondition::None,
            op: WalOp::Patch {
                patch: PatchDoc {
                    id: RIGHT.into(),
                    text: Some("replacement".into()),
                    ttl: PatchTtl::SetSecs(1),
                    ..Default::default()
                },
            },
        },
    ];
    writer.write(&changes, 3_000).await?;
    assert_eq!(writer.snapshot(4_000, ValidityScope::All).await?.count(), 0);
    let store = client(&objects);
    for point in [FailpointKind::ReadGet, FailpointKind::ReadRange] {
        store.fault_injector().add_rule(
            FaultRule::repeat(point, u64::MAX, FaultAction::NotFound).with_key_contains(".kseg"),
        );
    }
    let after = LazySnapshot::open(store.clone(), NS, 4_000, ValidityScope::All).await?;
    assert!(after.get(LEFT).await?.is_none());
    assert!(after.get(RIGHT).await?.is_none());
    let earlier = LazySnapshot::open(store.clone(), NS, 3_999, ValidityScope::All).await?;
    let row = earlier.get(RIGHT).await?.ok_or("missing replacement")?;
    assert_eq!(row.text.as_deref(), Some("replacement"));
    assert_eq!(store.fault_injector().total_fired(), 0);
    assert_eq!(
        before.get(RIGHT).await?.ok_or("old cut")?.text.as_deref(),
        Some("original")
    );
    Ok(())
}

fn seekable_rows(keys: impl Iterator<Item = i64>, mut state: u32) -> Vec<UpsertDoc> {
    keys.map(|i| {
        let mut row = seed(&format!("key-{i:04}"));
        row.vector = None;
        row.attributes
            .insert("rank".into(), crate::AttrValue::I64(i));
        row.text = Some(
            (0..600)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    char::from(b' ' + (state >> 26) as u8)
                })
                .collect(),
        );
        row
    })
    .collect()
}

#[tokio::test]
async fn batched_points_keep_interleaved_segment_frames_separate() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock.clone(), temp.path().to_owned())?;
    for second in [false, true] {
        // Interleave the two sources but keep the 4:1 size ratio so the
        // second compaction retains the first segment.
        let rows = seekable_rows(
            (0..5120).filter(|i| (i % 5 == 0) == second),
            u32::from(second),
        );
        engine.upsert(NS, rows).await?;
        engine.compact(NS).await?;
        clock.set_ms(1_100);
    }
    engine.shutdown().await;
    let store = client(&objects);
    let source = load_latest_manifest(&store, NS)
        .await?
        .ok_or("missing segments")?;
    assert_eq!(source.segments.len(), 2);
    Upgrade::begin(store, NS, ISOLATED).await?.finish().await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    writer
        .log
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let oracle = writer.snapshot(1_200, ValidityScope::All).await?;
    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, 1_200, ValidityScope::All).await?;
    let keys = (0..5120).map(|i| format!("key-{i:04}")).collect::<Vec<_>>();
    let mut ids = keys.iter().rev().map(String::as_str).collect::<Vec<_>>();
    ids.extend(["key-0512", "absent", "key-0511", "key-2047"]);
    let before = store.metrics().range_gets;
    let actual = view.get_many(&ids).await?;
    // One directory, one branch, one leaf group, then one projection
    // group and one text group per physical object, regardless of ID order.
    assert_eq!(store.metrics().range_gets - before, 7);
    assert_eq!(actual.len(), ids.len());
    for (id, row) in ids.iter().zip(actual) {
        assert_eq!(row.as_ref(), oracle.get(id), "{id}");
    }
    Ok(())
}

#[tokio::test]
async fn primary_covers_seekable_pages_after_restart_and_checks_text_and_projection() -> TestResult
{
    use FailpointKind::ReadRange;
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(1_000));
    let engine = legacy(client(&objects), clock, temp.path().to_owned())?;
    engine.upsert(NS, seekable_rows(0..1027, 7)).await?;
    engine.compact(NS).await?;
    engine.delete(NS, vec!["key-0002".into()]).await?;
    engine.compact(NS).await?;
    engine.shutdown().await;
    Upgrade::begin(client(&objects), NS, ISOLATED)
        .await?
        .finish()
        .await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    let oracle = writer.snapshot(1100, ValidityScope::All).await?;
    writer
        .log
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let store = client(&objects);
    let view = LazySnapshot::open(store.clone(), NS, 1100, ValidityScope::All).await?;
    let ids = ["key-0000", "key-0002", "key-0001", "key-0000"];
    let before = store.metrics().range_gets;
    assert_eq!(
        view.get_many(&ids).await?,
        ids.map(|id| oracle.get(id).cloned())
    );
    // Directory, one branch, one exact leaf, scalar projection and one KCOL page.
    assert_eq!(store.metrics().range_gets - before, 5);

    // Three adjacent leaves and five adjacent projection/text frames. Record
    // each physical response size so fault offsets do not depend on Zstd.
    let keys = (0..1028).map(|i| format!("key-{i:04}")).collect::<Vec<_>>();
    let mut all = keys.iter().rev().map(String::as_str).collect::<Vec<_>>();
    all.extend(["key-0513", "key-0002", "absent", "key-1026", "key-0000"]);
    let before = store.metrics().range_gets;
    let sizes = Arc::new(std::sync::Mutex::new(Vec::new()));
    let observer: Arc<crate::storage::EgressObserver> = {
        let sizes = sizes.clone();
        let store = store.clone();
        Arc::new(move |_, bytes| {
            // Each step here depends on the previous Range. Ignore whole
            // object GETs used to prove the snapshot before and after it.
            let mut sizes = sizes.lock().unwrap_or_else(|e| e.into_inner());
            if store.metrics().range_gets - before > sizes.len() as u64 {
                sizes.push(bytes as usize);
            }
        })
    };
    store.add_egress_observer(Arc::downgrade(&observer));
    let expected: Vec<_> = all.iter().map(|id| oracle.get(id).cloned()).collect();
    assert_eq!(view.get_many(&all).await?, expected);
    drop(observer);
    assert_eq!(store.metrics().range_gets - before, 5);
    let sizes = sizes.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(sizes.len(), 5);
    // Damage only the final subpage of each merged response. A partial
    // result or a cached success from the previous call is never valid.
    for (i, size) in sizes.into_iter().enumerate().skip(2) {
        store.fault_injector().add_rule(
            FaultRule::once(
                ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: size - 1,
                    bit_mask: 4,
                },
            )
            .with_skip_hits(i as u64),
        );
        assert!(matches!(
            view.get_many(&all).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    assert_eq!(view.get_many(&all).await?, expected);
    super::scan::compare(&view, &oracle).await?;
    let head = view.page(511).await?;
    let token = head.next.ok_or("missing projection cursor")?;
    let next = LazySnapshot::resume_in(client(&objects), NS, &token, 2).await?;
    assert!(next.documents.iter().eq(oracle.iter().skip(511).take(2)));
    for (pattern, skip) in [("/points/", 3), ("/segments/", 0)] {
        store.fault_injector().add_rule(
            FaultRule::once(
                ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: 0,
                    bit_mask: 4,
                },
            )
            .with_key_contains(pattern)
            .with_skip_hits(skip),
        );
        assert!(matches!(
            view.get("key-1026").await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    Ok(())
}

#[tokio::test]
async fn first_capped_write_bootstraps_metadata_then_updates_only_touched_ids() -> TestResult {
    let temp = tempfile::tempdir()?;
    let objects = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(1000));
    let engine = legacy(client(&objects), clock.clone(), temp.path().join("quota"))?;
    engine
        .upsert(NS, vec![seed(LEFT), seed(RIGHT), seed("anchor")])
        .await?;
    engine.compact(NS).await?;
    engine
        .set_namespace_quota(
            NS,
            Some(NamespaceQuota {
                max_docs: Some(3),
                ..Default::default()
            }),
        )
        .await?;
    clock.set_ms(1500);
    engine
        .patch(
            NS,
            vec![PatchDoc {
                id: LEFT.into(),
                ttl: PatchTtl::SetSecs(1),
                ..Default::default()
            }],
        )
        .await?;
    engine.delete(NS, vec![RIGHT.into()]).await?;
    engine.shutdown().await;
    Upgrade::begin(client(&objects), NS, ISOLATED)
        .await?
        .finish()
        .await?;
    let writer = RoutedWriter::open(client(&objects), NS).await?;
    writer
        .log
        .commit(&writer.prepare_primary_index().await?)
        .await?;
    let change = |id: &str| put(id, WriteCondition::None);
    let tail = writer.snapshot(2499, ValidityScope::All).await?;
    assert_eq!(tail.count(), 2);
    let first = writer.write(&[change("new")], 2499).await?;
    assert_eq!(first.wal_seq, tail.root().wal_seq() + 1);
    let store = client(&objects);
    let cold = RoutedWriter::open(store.clone(), NS).await?;
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadRange, FaultAction::NotFound)
            .with_key_contains("/segments/"),
    );
    let before = store.metrics().puts;
    assert!(matches!(
        cold.write(&[change("another")], 2499).await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs",
            current: 4,
            ..
        })
    ));
    assert_eq!(store.metrics().puts, before);
    let next = cold.write(&[change("another")], 2500).await?;
    assert_eq!(next.wal_seq, first.wal_seq + 1);
    assert_eq!(
        store.fault_injector().fired_count(FailpointKind::ReadRange),
        0
    );
    store.fault_injector().clear();
    let visible = cold.snapshot(2500, ValidityScope::All).await?;
    assert_eq!(visible.count(), 3);
    assert!(visible.get(LEFT).is_none() && visible.get("anchor").is_some());
    // Clock reversal requires a metadata rebuild including the old tail and both new rows.
    assert!(matches!(
        cold.write(&[change("third")], 2499).await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs",
            current: 5,
            ..
        })
    ));
    Ok(())
}

#[cfg(feature = "ft-tantivy")]
mod text;
mod vector;
