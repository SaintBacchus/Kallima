//! Compare independent single-stream and routed stores at identical clock ticks.
#![cfg(any(feature = "ft-tantivy", feature = "ft-sqlite"))]

use super::*;
use crate::clock::{Clock, ManualClock};
use crate::index::default_registry;
use crate::{
    AttrValue, CacheConfig, ConsistencyLevel::Strong, EngineConfig, KallimaEngine, PatchDoc,
    PatchTtl, ScanRequest, StorageConfig, UpsertDoc, ValidityScope,
};

const IDS: [&str; 4] = [RIGHT, "future", LEFT, "retire"];

async fn compare(
    single: &KallimaEngine,
    writer: &RoutedWriter,
    now: i64,
    expected_current: usize,
) -> TestResult {
    // v3 get gates only on TTL, whereas count also checks current valid time.
    let ids = IDS.map(String::from);
    let points = single.get(NS, &ids, true, Strong).await?;
    let count = single.count(NS, None, Strong).await?;
    assert_eq!(count, expected_current);
    for scope in [
        ValidityScope::Current,
        ValidityScope::All,
        ValidityScope::AtMs(1_999),
    ] {
        let view = writer.snapshot(now, scope).await?;
        if scope == ValidityScope::Current {
            assert_eq!(view.count(), count);
        }
        if scope == ValidityScope::All {
            for id in IDS {
                assert_eq!(view.get(id), points.iter().find(|d| d.id == id));
            }
        }
        assert!(view.get("missing").is_none());
        let mut request = ScanRequest {
            limit: 2,
            include_vectors: true,
            validity: scope,
            ..Default::default()
        };
        let mut page = view.page(request.limit)?;
        let mut seen = 0;
        loop {
            let reference = single.scan(NS, request.clone()).await?;
            assert_eq!(page.documents, reference.documents, "{scope:?} at {now}");
            for doc in &reference.documents {
                assert_eq!(view.get(&doc.id), Some(doc));
            }
            seen += reference.documents.len();
            assert!(seen <= IDS.len());
            assert_eq!(page.next.is_some(), reference.next_cursor.is_some());
            let Some(cursor) = page.next else { break };
            request.after_id = reference.next_cursor;
            request.snapshot = reference.snapshot;
            page = writer.resume(&cursor, request.limit).await?;
        }
        assert_eq!(seen, view.count());
    }
    Ok(())
}

#[tokio::test]
async fn single_stream_and_partitioned_reads_agree_across_edits_and_expiry() -> TestResult {
    let cache = tempfile::tempdir()?;
    let clock = Arc::new(ManualClock::new(1_000));
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: cache.path().to_owned(),
            ..Default::default()
        },
        #[cfg(not(feature = "ft-tantivy"))]
        default_fulltext_engine: "sqlite-fts5-v1".into(),
        ..Default::default()
    };
    let single = KallimaEngine::open_with(
        cfg,
        default_registry(),
        clock.clone(),
        client(&Arc::new(InMemory::new())),
    )?;
    let objects = Arc::new(InMemory::new());
    let writer = start(&client(&objects)).await?;
    let mut changes = IDS.map(|id| put(id, WriteCondition::None));
    let mut seed = Vec::new();
    for change in &mut changes {
        let WalOp::Upsert { document } = &mut change.op else {
            return Err("expected seed upsert".into());
        };
        if document.id == "future" {
            document.valid_from_ms = Some(2_000);
        }
        seed.push(UpsertDoc {
            id: document.id.clone(),
            vector: document.vector.clone(),
            named_vectors: document.named_vectors.clone(),
            valid_from_ms: document.valid_from_ms,
            ..Default::default()
        });
    }
    single.upsert(NS, seed).await?;
    writer.write(&changes, clock.now_ms()).await?;
    compare(&single, &writer, clock.now_ms(), 3).await?;

    clock.set_ms(1_500);
    let patch = PatchDoc {
        id: RIGHT.into(),
        text: Some("updated".into()),
        set_attributes: BTreeMap::from([("rank".into(), AttrValue::I64(7))]),
        ttl: PatchTtl::SetSecs(1),
        ..Default::default()
    };
    single.patch(NS, vec![patch.clone()]).await?;
    let edit = Change {
        op: WalOp::Patch { patch },
        condition: WriteCondition::None,
    };
    writer.write(&[edit], clock.now_ms()).await?;
    for (now, count) in [(1_999, 3), (2_000, 4), (2_499, 4)] {
        clock.set_ms(now);
        compare(&single, &writer, now, count).await?;
    }

    // Both cursors pin the evaluation time one millisecond before RIGHT expires.
    let mut scan = ScanRequest {
        limit: 2,
        include_vectors: true,
        ..Default::default()
    };
    let first = single.scan(NS, scan.clone()).await?;
    let pinned = writer
        .snapshot(clock.now_ms(), ValidityScope::Current)
        .await?;
    let page = pinned.page(scan.limit)?;
    assert_eq!(page.documents, first.documents);
    scan.after_id = first.next_cursor;
    scan.snapshot = first.snapshot;
    let token = page.next.ok_or("missing continuation")?;

    clock.set_ms(2_500);
    let cold = RoutedWriter::open(client(&objects), NS).await?;
    compare(&single, &cold, clock.now_ms(), 3).await?;
    let tail = cold.resume(&token, scan.limit).await?;
    assert_eq!(tail.documents, single.scan(NS, scan).await?.documents);
    assert_eq!(tail.documents.last(), pinned.get(RIGHT));
    assert!(tail.next.is_none());

    clock.set_ms(2_501);
    single.delete(NS, vec!["retire".into()]).await?;
    let delete = Change {
        op: WalOp::Delete {
            id: "retire".into(),
        },
        condition: WriteCondition::None,
    };
    cold.write(&[delete], clock.now_ms()).await?;
    compare(&single, &writer, clock.now_ms(), 2).await?;
    assert_eq!(pinned.count(), 4);
    Ok(())
}
