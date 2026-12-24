//! Multiple immutable outputs become visible through one v3 manifest publication.
#![cfg(any(feature = "ft-tantivy", feature = "ft-sqlite"))]

use std::future::{poll_fn, Future};
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::manifest::{load_latest_manifest, Manifest};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, Document, EngineConfig, KallimaEngine, KallimaError, NamedVectorQuery, PatchDoc,
    QueryRequest, Result, ScanRequest, StorageConfig, UpsertDoc, WriteCondition,
};

const NS: &str = "bounded";
const T: i64 = 1_700_000_000_000;
const BYTES: u64 = 64 * 1024;

struct Fixture {
    dir: tempfile::TempDir,
    clock: Arc<ManualClock>,
    storage: StorageConfig,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let storage = StorageConfig::Local {
            local_root: dir.path().join("objects"),
        };
        Ok(Self {
            dir,
            clock: Arc::new(ManualClock::new(T)),
            storage,
        })
    }

    fn open(&self, cache: &str) -> Result<KallimaEngine> {
        let mut cfg = EngineConfig {
            storage: self.storage.clone(),
            default_vector_engine: "flat-f32-v1".into(),
            #[cfg(not(feature = "ft-tantivy"))]
            default_fulltext_engine: "sqlite-fts5-v1".into(),
            ..Default::default()
        };
        cfg.cache.dir = self.dir.path().join(cache);
        cfg.cache.idle_unload_secs = 0;
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        cfg.compaction.max_segments = 8;
        cfg.compaction.tier_size_ratio = 2;
        cfg.compaction.gc_grace_period_secs = 3600;
        cfg.write.group_commit_ms = 0;
        let store = Arc::new(StorageClient::from_config(&self.storage)?);
        KallimaEngine::open_with(cfg, default_registry(), self.clock.clone(), store)
    }

    async fn head(&self) -> Result<Manifest> {
        let store = StorageClient::from_config(&self.storage)?;
        Ok(load_latest_manifest(&store, NS)
            .await?
            .expect("missing manifest"))
    }
}

fn row(i: u8) -> UpsertDoc {
    UpsertDoc {
        id: format!("r{i:02}"),
        text: Some(format!("original document {i}")),
        vector: Some(vec![1.0, i as f32]),
        named_vectors: [("title".into(), vec![2.0, i as f32, 1.0])].into(),
        attributes: [("index".into(), AttrValue::I64(i.into()))].into(),
        ..Default::default()
    }
}

async fn scan(db: &KallimaEngine) -> Result<Vec<Document>> {
    let page = db
        .scan(
            NS,
            ScanRequest {
                include_vectors: true,
                ..Default::default()
            },
        )
        .await?;
    assert!(page.next_cursor.is_none());
    Ok(page.documents)
}

#[tokio::test]
async fn one_publication_preserves_masked_rows_wal_and_both_vector_spaces() -> Result<()> {
    let f = Fixture::new()?;
    let db = f.open("writer")?;
    let mut seed: Vec<_> = (0..8).map(row).collect();
    seed[7].ttl_secs = Some(1);
    db.upsert(NS, seed).await?;
    db.compact(NS).await?;
    f.clock.advance_ms(500);
    let condition = WriteCondition::IfDocUpdatedAtEq {
        id: "r04".into(),
        expected_updated_at_ms: Some(T),
    };
    let patch = PatchDoc {
        id: "r04".into(),
        text: Some("replacement".into()),
        ..Default::default()
    };
    db.patch_if(NS, vec![patch], condition.clone()).await?;
    db.compact(NS).await?;
    let base = f.head().await?;
    assert_eq!(base.segments.len(), 2);
    assert!(base
        .segments
        .iter()
        .any(|s| s.del_gen > 0 && s.deleted_count == 1));
    assert!(matches!(
        db.upsert_if(NS, vec![row(4)], condition).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    db.delete(NS, vec!["r06".into()]).await?;
    let tail = db
        .upsert_if(
            NS,
            (8..12).map(row).collect(),
            WriteCondition::IfManifestEpochEq { epoch: base.epoch },
        )
        .await?;
    assert_eq!(tail.wal_seq, 4);
    f.clock.set_ms(T + 1000);
    let expected = scan(&db).await?;
    assert_eq!(expected.len(), 10);
    assert_eq!(expected[4].text.as_deref(), Some("replacement"));
    assert!(expected.iter().all(|d| d.id != "r06" && d.id != "r07"));
    let report = db.compact_bounded(NS, 3, BYTES).await?;
    let published = f.head().await?;
    assert!(report.performed);
    assert_eq!(report.new_epoch, base.epoch + 1);
    assert_eq!(published.epoch, report.new_epoch);
    assert_eq!(published.compacted_wal_seq, tail.wal_seq);
    assert_eq!(
        (
            report.live_docs,
            report.segments_before,
            report.segments_after
        ),
        (10, 2, 4)
    );
    assert_eq!(published.segments.len(), 4);
    assert_eq!(published.total_live_docs(), 10);
    assert!(published
        .segments
        .iter()
        .all(|s| (1..=3).contains(&s.doc_count) && s.del_gen == 0 && s.deleted_count == 0));
    assert_eq!(report.written_bytes, published.total_segment_bytes());
    assert_eq!(published.named_vector_dims["title"], 3);
    assert_eq!(published.vector_dim, Some(2));
    assert_eq!(scan(&db).await?, expected);
    db.shutdown().await;

    let cold = f.open("cold")?;
    assert_eq!(scan(&cold).await?, expected);
    let query = QueryRequest {
        multi_vectors: vec![NamedVectorQuery::new("title", vec![2.0, 11.0, 1.0])],
        top_k: 1,
        include_vectors: true,
        ..Default::default()
    };
    let hits = cold.query(NS, query).await?.results;
    assert_eq!(hits[0].id, "r11");
    assert_eq!(hits[0].named_vectors["title"], vec![2.0, 11.0, 1.0]);
    let text = QueryRequest {
        text: Some("replacement".into()),
        top_k: 10,
        ..Default::default()
    };
    let hits = cold.query(NS, text).await?.results;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "r04");
    let verify = cold.verify_namespace(NS, Default::default()).await?;
    assert!(verify.healthy, "{:?}", verify.issues);
    Ok(())
}

#[tokio::test]
async fn byte_budget_seals_before_row_limit_and_rejects_oversized_rows() -> Result<()> {
    let f = Fixture::new()?;
    let db = f.open("writer")?;
    let rows = (0..3)
        .map(|i| UpsertDoc {
            text: Some("word ".repeat(800)),
            ..row(i)
        })
        .collect();
    db.upsert(NS, rows).await?;
    let expected = scan(&db).await?;
    let store = StorageClient::from_config(&f.storage)?;
    let before = store.inspect_namespace(NS).await?;
    for (max_rows, max_bytes) in [(0, BYTES), (10, 0), (10, 1024)] {
        assert!(db.compact_bounded(NS, max_rows, max_bytes).await.is_err());
        let after = store.inspect_namespace(NS).await?;
        assert_eq!(after.latest_manifest_epoch, before.latest_manifest_epoch);
        assert_eq!(after.wal_seqs, before.wal_seqs);
    }
    // Each uncompressed text alone consumes 4000 bytes, regardless of zstd ratio.
    let report = db.compact_bounded(NS, 10, 6144).await?;
    assert_eq!(report.compacted_wal_seq, 1);
    let head = f.head().await?;
    assert_eq!(head.segments.len(), 3);
    assert!(head.segments.iter().all(|s| s.doc_count == 1));
    assert_eq!(scan(&f.open("cold")?).await?, expected);
    Ok(())
}

#[tokio::test]
async fn failed_second_upload_leaves_original_manifest_and_full_tail_replayable() -> Result<()> {
    let f = Fixture::new()?;
    let writer = f.open("writer")?;
    writer.upsert(NS, vec![row(0), row(1)]).await?;
    writer.compact(NS).await?;
    let base = f.head().await?;
    let seq = writer.upsert(NS, (2..5).map(row).collect()).await?.wal_seq;
    let expected = scan(&writer).await?;
    let faults = writer.fault_injector();
    let upload = FailpointKind::SegmentMultipartUpload;
    faults.add_rule(
        FaultRule::once(upload, FaultAction::StorageError("second output".into()))
            .with_skip_hits(1),
    );
    assert!(writer.compact_bounded(NS, 2, BYTES).await.is_err());
    assert_eq!(faults.fired_count(upload), 1);
    let unchanged = f.head().await?;
    assert_eq!(unchanged.epoch, base.epoch);
    assert_eq!(unchanged.segments, base.segments);
    assert_eq!(unchanged.compacted_wal_seq, base.compacted_wal_seq);
    assert_eq!(unchanged.compacted_setsum, base.compacted_setsum);
    writer.shutdown().await;

    let retry = f.open("retry")?;
    assert_eq!(scan(&retry).await?, expected);
    let report = retry.compact_bounded(NS, 2, BYTES).await?;
    assert_eq!(
        (
            report.new_epoch,
            report.compacted_wal_seq,
            report.segments_after
        ),
        (base.epoch + 1, seq, 3)
    );
    assert_eq!(scan(&f.open("cold")?).await?, expected);
    Ok(())
}

#[tokio::test]
async fn stale_multi_output_job_cannot_replace_the_winner_or_delete_its_segments() -> Result<()> {
    let f = Fixture::new()?;
    let slow = f.open("slow")?;
    slow.upsert(NS, (0..5).map(row).collect()).await?;
    let faults = slow.fault_injector();
    let cas = FailpointKind::ManifestCas;
    faults.add_rule(FaultRule::once(cas, FaultAction::SlowTailMs(20)));
    let pending = slow.compact_bounded(NS, 2, BYTES);
    tokio::pin!(pending);
    // Stop polling as soon as the job reaches CAS. The winner runs alone,
    // independently of how much wall time the local storage backend takes.
    let paused = poll_fn(|cx| {
        assert!(pending.as_mut().poll(cx).is_pending());
        if faults.fired_count(cas) == 1 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    });
    tokio::time::timeout(Duration::from_secs(30), paused)
        .await
        .expect("no publication attempted");
    let winner = f.open("winner")?;
    let seq = winner
        .upsert_if(
            NS,
            vec![row(5)],
            WriteCondition::IfManifestEpochEq { epoch: 0 },
        )
        .await?
        .wal_seq;
    let expected = scan(&winner).await?;
    let committed = winner.compact_bounded(NS, 3, BYTES).await?;
    assert_eq!(
        (committed.compacted_wal_seq, committed.segments_after),
        (seq, 2)
    );
    let head = f.head().await?;
    assert!(matches!(
        pending.await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let after = f.head().await?;
    assert_eq!(after.epoch, head.epoch);
    assert_eq!(after.segments, head.segments);
    assert_eq!(after.compacted_wal_seq, seq);
    assert_eq!(scan(&f.open("cold")?).await?, expected);
    Ok(())
}

#[tokio::test]
async fn corrupt_cached_tail_aborts_merge_without_publishing_partial_output() -> Result<()> {
    let f = Fixture::new()?;
    let writer = f.open("writer")?;
    let rows = (0..257)
        .map(|i| UpsertDoc {
            id: format!("doc{i:03}"),
            text: Some(format!("original text {i}")),
            ..Default::default()
        })
        .collect();
    writer.upsert(NS, rows).await?;
    writer.compact(NS).await?;
    let base = f.head().await?;
    let expected = scan(&writer).await?;
    writer.shutdown().await;

    // A no-op full compaction materializes the input KCOL in a private cache.
    let warm = f.open("merge")?;
    assert!(!warm.compact_full(NS).await?.performed);
    warm.shutdown().await;
    drop(warm);
    let path = f
        .dir
        .path()
        .join("merge/ns")
        .join(NS)
        .join(format!("seg_{}", base.segments[0].seg_id))
        .join("docs.kcol");
    let mut bytes = std::fs::read(&path)?;
    let offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let footer: serde_json::Value = serde_json::from_slice(&bytes[offset..]).unwrap();
    let page = &footer["text_chunks"][1];
    let start = page["offset"].as_u64().unwrap() as usize;
    let size = page["len"].as_u64().unwrap() as usize;
    bytes[start..start + size].fill(0xff);
    std::fs::write(path, bytes)?;

    // The first output may already be uploaded when the last page is decoded.
    let merger = f.open("merge")?;
    let result = merger.compact_bounded(NS, 128, BYTES).await;
    assert!(
        matches!(result, Err(KallimaError::CorruptArtifact(_))),
        "{result:?}"
    );
    let current = f.head().await?;
    assert_eq!(current.epoch, base.epoch);
    assert_eq!(current.segments, base.segments);
    assert_eq!(current.compacted_setsum, base.compacted_setsum);
    assert_eq!(scan(&f.open("independent")?).await?, expected);
    Ok(())
}
