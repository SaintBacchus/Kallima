mod aggregation;
mod compaction;
mod incremental;
mod lazy;
mod primary;
mod scan;
mod validation;
use super::*;
use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use object_store::memory::InMemory;

const NS: &str = "routed";
const LEFT: &str = "Kallima";
const RIGHT: &str = "雪🦋";
type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn client(objects: &Arc<InMemory>) -> Arc<StorageClient> {
    Arc::new(StorageClient::new(objects.clone(), None))
}

async fn start(store: &Arc<StorageClient>) -> Result<RoutedWriter> {
    let log = RootLog::bind(store.clone(), NS).await?;
    let dir = Directory::single(store.clone(), NS, log.generation()).await?;
    let dir = dir.split(1, 1 << 63).await?;
    assert_eq!((dir.route(LEFT), dir.route(RIGHT)), (2, 3));
    let base = log.commit(&log.prepare(None, &dir, false)?).await?;
    assert_eq!(base.wal_seq(), 0);
    RoutedWriter::open(store.clone(), NS).await
}

fn put(id: &str, condition: WriteCondition) -> Change {
    let document = Document {
        id: id.into(),
        vector: Some(vec![1.0, 0.0]),
        named_vectors: BTreeMap::from([("alt".into(), vec![0.5, 0.5])]),
        valid_from_ms: Some(5),
        ..Default::default()
    };
    Change {
        op: WalOp::Upsert { document },
        condition,
    }
}

fn left_at(ts: i64) -> WriteCondition {
    WriteCondition::IfDocUpdatedAtEq {
        id: LEFT.into(),
        expected_updated_at_ms: Some(ts),
    }
}

#[tokio::test]
async fn a_staged_stream_is_invisible_until_the_whole_batch_commits() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let batch = [
        put(LEFT, WriteCondition::None),
        put(RIGHT, WriteCondition::None),
    ];
    let initial = writer.replay().await?;
    let fault = FaultRule::once(
        FailpointKind::WalPut,
        FaultAction::StorageError("stream 3".into()),
    );
    store
        .fault_injector()
        .add_rule(fault.with_key_contains("/streams/3/"));
    assert!(writer.write(&batch, 10).await.is_err());
    assert_eq!(store.fault_injector().fired_count(FailpointKind::WalPut), 1);
    let keys = store.list_prefix(&store.ns_prefix(NS)).await?;
    assert!(keys.iter().any(|key| key.as_ref().contains("/streams/2/")));
    assert_eq!(writer.replay().await?, initial);

    let fresh = client(&objects);
    let retry = RoutedWriter::open(fresh.clone(), NS).await?;
    assert_eq!(retry.replay().await?, initial);
    let before = fresh.metrics().puts;
    assert_eq!(retry.write(&batch, 20).await?.wal_seq, 1);
    assert_eq!(fresh.metrics().puts - before, 3);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let (head, docs) = cold.replay().await?;
    assert_eq!((head.epoch(), head.wal_seq(), docs.len()), (2, 1, 2));
    for id in [LEFT, RIGHT] {
        assert_eq!(docs[id].updated_at_ms, 20);
    }
    Ok(())
}

#[tokio::test]
async fn conditions_see_prior_changes_but_failure_publishes_nothing() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
    let original = writer.replay().await?;
    let puts = store.metrics().puts;
    let batch = [put(LEFT, left_at(10)), put(RIGHT, left_at(10))];
    assert!(matches!(
        writer.write(&batch, 20).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(store.metrics().puts, puts);
    assert_eq!(writer.replay().await?, original);

    let check = WriteCondition::IfManifestEpochEq {
        epoch: original.0.epoch(),
    };
    let batch = [put(LEFT, check), put(RIGHT, left_at(20))];
    assert_eq!(writer.write(&batch, 20).await?.wal_seq, 2);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let (head, docs) = cold.replay().await?;
    assert_eq!((head.epoch(), head.wal_seq()), (3, 2));
    assert_eq!(
        (docs[LEFT].updated_at_ms, docs[RIGHT].updated_at_ms),
        (20, 21) // A matched version at 20 advances the batch clock by 1 ms.
    );
    Ok(())
}

#[tokio::test]
async fn supersede_retry_precedes_stale_condition_even_after_lost_ack() -> TestResult {
    for lose_ack in [false, true] {
        let objects = Arc::new(InMemory::new());
        let store = client(&objects);
        let writer = start(&store).await?;
        writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
        let batch = [Change {
            op: WalOp::Supersede {
                old_id: LEFT.into(),
                new_document: Document {
                    id: RIGHT.into(),
                    vector: Some(vec![0.0, 1.0]),
                    ..Default::default()
                },
                effective_at_ms: 15,
                idempotency_key: Some("move-1".into()),
            },
            condition: left_at(10),
        }];
        let point = FailpointKind::ManifestCasResponse;
        if lose_ack {
            store.fault_injector().add_rule(FaultRule::once(
                point,
                FaultAction::StorageError("lost ack".into()),
            ));
        }
        let receipt = writer.write(&batch, 20).await?;
        assert_eq!(
            store.fault_injector().fired_count(point),
            u64::from(lose_ack)
        );
        assert_eq!((receipt.wal_seq, receipt.revisions.len()), (2, 1));
        let mut expected = receipt.revisions[0].clone();
        assert!(!expected.deduplicated);
        assert_eq!((expected.wal_seq, expected.effective_at_ms), (2, 15));

        let fresh = client(&objects);
        let cold = RoutedWriter::open(fresh.clone(), NS).await?;
        let (root, docs) = cold.replay().await?;
        assert_eq!((root.epoch(), root.wal_seq(), docs.len()), (3, 2, 2));
        let old = &docs[LEFT];
        assert_eq!(old.vector, Some(vec![1.0, 0.0]));
        assert_eq!(old.named_vectors["alt"], [0.5, 0.5]);
        assert_eq!(old.valid_from_ms, Some(5));
        assert_eq!(old.valid_until_ms, Some(15));
        assert_eq!(old.updated_at_ms, 20);
        assert_eq!(old.superseded_by.as_deref(), Some(RIGHT));
        assert_eq!(docs[RIGHT].valid_from_ms, Some(15));
        assert_eq!(docs[RIGHT].vector, Some(vec![0.0, 1.0]));

        let puts = fresh.metrics().puts;
        let retry = cold.write(&batch, 30).await?;
        expected.deduplicated = true;
        assert_eq!(retry.revisions, [expected]);
        assert_eq!(retry.wal_seq, 2);
        assert_eq!(fresh.metrics().puts, puts);
        assert_eq!(cold.replay().await?, (root, docs));
    }
    Ok(())
}

#[tokio::test]
async fn conflict_rechecks_the_root_and_unknown_response_uses_the_same_bytes() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let loser = writer
        .prepare(
            &[put(RIGHT, WriteCondition::IfManifestEpochEq { epoch: 1 })],
            10,
        )
        .await?;
    let winner = writer
        .prepare(&[put(LEFT, WriteCondition::None)], 10)
        .await?;
    let bytes = winner.proposal_bytes().ok_or("missing bytes")?;
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::ReadGet, FaultAction::NotFound)
            .with_key_contains("manifests/000000000002.json"),
    );
    assert!(matches!(
        writer.commit(&winner).await,
        Err(KallimaError::CommitUnknown(_))
    ));
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    assert_eq!(cold.recover(bytes).await?.wal_seq(), 1);
    assert!(matches!(
        writer.commit(&loser).await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let (root, docs) = cold.replay().await?;
    assert_eq!(root.wal_seq(), 1);
    assert!(docs.contains_key(LEFT) && !docs.contains_key(RIGHT));
    assert_eq!(store.metrics().deletes, 0);
    Ok(())
}

#[tokio::test]
async fn damaged_member_blocks_replay_and_further_writes() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = start(&store).await?;
    writer
        .write(
            &[
                put(LEFT, WriteCondition::None),
                put(RIGHT, WriteCondition::None),
            ],
            10,
        )
        .await?;
    let before = store.metrics().puts;
    for fault in [
        FaultAction::NotFound,
        FaultAction::FlipBitRead {
            byte_offset: 9,
            bit_mask: 1,
        },
    ] {
        store.fault_injector().add_rule(
            FaultRule::repeat(FailpointKind::ReadGet, 2, fault).with_key_contains("/streams/3/"),
        );
        assert!(writer.replay().await.is_err());
        assert!(writer
            .write(&[put(LEFT, WriteCondition::None)], 20)
            .await
            .is_err());
    }
    assert_eq!(store.metrics().puts, before);
    assert_eq!(writer.replay().await?.1.len(), 2);
    Ok(())
}

#[tokio::test]
async fn missing_staged_object_prevents_root_creation() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = start(&store).await?;
    let batch = writer
        .prepare(
            &[
                put(LEFT, WriteCondition::None),
                put(RIGHT, WriteCondition::None),
            ],
            10,
        )
        .await?;
    let key = store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .into_iter()
        .find(|k| k.as_ref().contains("/streams/3/"))
        .ok_or("missing member")?;
    store.delete_key(&key).await?;
    let before = store.metrics();
    assert!(writer.commit(&batch).await.is_err());
    assert_eq!(writer.replay().await?.0.wal_seq(), 0);
    assert_eq!(store.metrics().puts, before.puts);
    assert_eq!(store.metrics().deletes, before.deletes);
    Ok(())
}

#[tokio::test]
async fn clock_regression_and_revision_key_reuse_cannot_bypass_conditions() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = start(&store).await?;
    writer.write(&[put(LEFT, WriteCondition::None)], 10).await?;
    writer.write(&[put(LEFT, left_at(10))], 10).await?;
    writer.write(&[put(LEFT, WriteCondition::None)], 9).await?;
    assert_eq!(writer.replay().await?.1[LEFT].updated_at_ms, 12);
    assert!(writer.write(&[put(LEFT, left_at(10))], 11).await.is_err());
    let revise = |id: &str| Change {
        op: WalOp::Supersede {
            old_id: LEFT.into(),
            new_document: Document {
                id: id.into(),
                ..Default::default()
            },
            idempotency_key: Some("rev".into()),
            effective_at_ms: 20,
        },
        condition: left_at(12),
    };
    writer.write(&[revise(RIGHT)], 20).await?;
    let before = writer.replay().await?;
    assert!(matches!(
        writer
            .write(
                &[revise("different"), put("unrelated", WriteCondition::None)],
                30
            )
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert_eq!(writer.replay().await?, before);
    Ok(())
}

mod oracle;
mod reads;
mod search;

mod maintenance;
mod topology;
mod upgrade;
mod workers;

#[tokio::test]
async fn text_search_over_compacted_edits_and_new_tombstones() -> TestResult {
    let writer = start(&client(&Arc::new(InMemory::new()))).await?;
    let set = |id: &str, body: &str| {
        let mut op = put(id, WriteCondition::None);
        if let WalOp::Upsert { document } = &mut op.op {
            document.text = Some(body.into());
        }
        op
    };
    writer
        .write(&[set(LEFT, "alpha beta"), set(RIGHT, "alpha")], 10)
        .await?;
    writer
        .log
        .commit(&writer.log.prepare_compaction(1, 1 << 20).await?)
        .await?;
    writer
        .write(
            &[
                Change {
                    op: WalOp::Delete { id: LEFT.into() },
                    condition: WriteCondition::None,
                },
                set("x", "beta alpha"),
            ],
            20,
        )
        .await?;
    let view = writer.lazy_snapshot(30, crate::ValidityScope::All).await?;
    let oracle = writer.snapshot(30, crate::ValidityScope::All).await?;
    let mut q = RoutedQuery {
        text: Some("alpha beta".into()),
        top_k: 10,
        ..Default::default()
    };
    for mode in [
        crate::TextMatchMode::Standard,
        crate::TextMatchMode::Phrase { slop: 2 },
    ] {
        q.options.mode = mode;
        let got = view.search_text(&q).await?;
        assert_eq!(got.exact_rows, 2);
        assert_eq!(got.segment_searches, 0);
        assert_eq!(got.text, oracle.search_plan(&[])?.search(&q)?.text);
    }
    q.options.mode = crate::TextMatchMode::Prefix;
    assert!(matches!(
        view.search_text(&q).await,
        Err(KallimaError::InvalidArgument(_))
    ));
    Ok(())
}
