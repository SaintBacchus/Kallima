use super::*;
use crate::plan::{lookup_doc_field, AggAccumulator};
use crate::runtime::{with_exec_context, ExecutionContext};
use crate::{AggOp, AggregateGroup, AttrValue, ScalarValue, ValidityScope::Current};

fn row(id: &str, key: Option<AttrValue>, amount: Option<AttrValue>) -> Change {
    let mut change = put(id, WriteCondition::None);
    if let WalOp::Upsert { document } = &mut change.op {
        if let Some(k) = key {
            document.attributes.insert("g".into(), k);
        }
        if let Some(v) = amount {
            document.attributes.insert("v".into(), v);
        }
    }
    change
}

async fn view() -> Result<LazySnapshot> {
    let writer = start(&client(&Arc::new(InMemory::new()))).await?;
    let mut changes: Vec<_> = (1..=23)
        .map(|n| {
            row(
                &format!("d{n:02}"),
                Some(AttrValue::I64(n)),
                Some(AttrValue::I64(n)),
            )
        })
        .collect();
    changes.extend([
        row("missing", None, None),
        row("null", None, None),
        row(
            "float",
            Some(AttrValue::F64(1.0)),
            Some(AttrValue::F64(0.125)),
        ),
        row(
            "overflow",
            Some(AttrValue::I64(10)),
            Some(AttrValue::I64(i64::MAX)),
        ),
    ]);
    writer.write(&changes, 10).await?;
    let proposal = writer.log.prepare_compaction(8, 1 << 20).await?;
    writer.log.commit(&proposal).await?;
    let mut tail: Vec<_> = [1e20, -1e20, 0.5]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            row(
                &format!("tail{i}"),
                Some(AttrValue::String("雪\0}".into())),
                Some(AttrValue::F64(n)),
            )
        })
        .collect();
    let mut expired = row("d05", None, Some(AttrValue::I64(9)));
    if let WalOp::Upsert { document } = &mut expired.op {
        document.expires_at_ms = Some(40);
    }
    tail.push(expired);
    writer.write(&tail, 20).await?;
    writer.lazy_snapshot(40, Current).await
}

#[tokio::test]
async fn grouped_spills_match_materialized_count_order_and_sum() -> TestResult {
    let snapshot = view().await?;
    let full = snapshot.materialize().await?;
    let mut model = BTreeMap::new();
    for doc in full.iter() {
        let key = BTreeMap::from([("g".to_owned(), doc.attributes.get("g").cloned())]);
        let entry = model
            .entry(serde_json::to_string(&key)?)
            .or_insert_with(|| (key, 0, AggAccumulator::new(AggOp::Sum)));
        entry.1 += 1;
        entry.2.observe(&lookup_doc_field(doc, "v"));
    }
    let mut expected: Vec<_> = model
        .into_values()
        .map(|(key, count, sum)| AggregateGroup {
            key,
            count,
            metrics: BTreeMap::from([("sum_v".to_owned(), sum.finalize())]),
        })
        .collect();
    expected.sort_by_key(|g| std::cmp::Reverse(g.count));
    assert_eq!(expected[0].metrics["sum_v"], ScalarValue::F64(0.5));
    assert!(expected
        .iter()
        .any(|g| g.key["g"].is_none() && g.count == 2 && g.metrics["sum_v"] == ScalarValue::Null));
    for (rows, scratch) in [(2, 1 << 20), (64, 0)] {
        let mut actual = Vec::new();
        snapshot
            .aggregate_by("g", Some("v"), rows, 1 << 16, scratch, |group| {
                actual.push(group);
                Ok(true)
            })
            .await?;
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[tokio::test]
async fn aggregation_rejects_insufficient_limits_and_honors_callback_cancellation() -> TestResult {
    let snapshot = view().await?;
    for (payload, disk) in [(1, 1 << 20), (1 << 16, 1)] {
        let result = snapshot
            .aggregate_by("g", None, 2, payload, disk, |_| {
                panic!("no partial groups on budget failure")
            })
            .await;
        assert!(matches!(
            result,
            Err(KallimaError::ResourceExhausted { .. })
        ));
    }
    let ctx = ExecutionContext::default_system();
    let mut calls = 0;
    let result = with_exec_context(
        ctx.clone(),
        snapshot.aggregate_by("g", None, 2, 4096, 1 << 20, |group| {
            calls += 1;
            assert_eq!(group.count, 3);
            assert!(group.metrics.is_empty());
            ctx.cancel_token.cancel();
            Ok(true)
        }),
    )
    .await;
    assert!(matches!(result, Err(KallimaError::Cancelled(_))));
    assert_eq!(calls, 1);
    snapshot
        .aggregate_by("g", None, 2, 4096, 1 << 20, |_| {
            calls += 1;
            Ok(false)
        })
        .await?;
    assert_eq!(calls, 2);
    Ok(())
}
