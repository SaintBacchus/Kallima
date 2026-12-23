use kallima_core::{
    AggMetric, AttrValue, ConsistencyLevel, Filter, GraphQueryOptions, KallimaEngine, LogicalPlan,
    NamedVectorQuery, QueryRequest, ScalarValue, ScanRequest, TableId, UpsertDoc,
};
use std::collections::BTreeMap;

fn doc(id: &str) -> UpsertDoc {
    UpsertDoc {
        id: id.into(),
        text: Some("coffee".into()),
        vector: Some(vec![0., 1.]),
        named_vectors: BTreeMap::from([("title".into(), vec![1., 0.])]),
        attributes: BTreeMap::from([
            ("city".into(), AttrValue::String("Paris".into())),
            (
                "tags".into(),
                AttrValue::StringList(vec!["one".into(), "two".into()]),
            ),
        ]),
        ..Default::default()
    }
}

#[tokio::test]
async fn projection_and_text_range_survive_compaction() -> kallima_core::Result<()> {
    let db = KallimaEngine::open_in_memory()?;
    db.upsert("ns", vec![doc("a")]).await?;
    let range = Filter::Gt {
        field: "city".into(),
        value: AttrValue::String("London".into()),
    };
    for compacted in [false, true] {
        if compacted {
            db.compact("ns").await?;
        }
        for include in [false, true] {
            let got = db
                .get("ns", &["a".into()], include, ConsistencyLevel::Strong)
                .await?;
            let scanned = db
                .scan(
                    "ns",
                    ScanRequest {
                        include_vectors: include,
                        ..Default::default()
                    },
                )
                .await?;
            for row in [&got[0], &scanned.documents[0]] {
                assert_eq!(row.vector.is_some(), include);
                assert_eq!(row.named_vectors.contains_key("title"), include);
            }
        }
        for (predicate, expected) in [
            (range.clone(), 1),
            (Filter::Not(Box::new(range.clone())), 0),
        ] {
            let response = db
                .query(
                    "ns",
                    QueryRequest {
                        text: Some("coffee".into()),
                        filter: Some(predicate.clone()),
                        ..Default::default()
                    },
                )
                .await?;
            assert_eq!(response.results.len(), expected);
            assert_eq!(
                db.count("ns", Some(predicate), ConsistencyLevel::Strong)
                    .await?,
                expected
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn count_respects_scan_snapshot_limit_and_projection() -> kallima_core::Result<()> {
    let db = KallimaEngine::open_in_memory()?;
    db.upsert("ns", vec![doc("a")]).await?;
    let snap = db
        .open_read_snapshot("ns", ConsistencyLevel::Strong)
        .await?;
    db.upsert("ns", vec![doc("b")]).await?;
    for (snapshot, limit) in [(Some(snap), None), (None, Some(1)), (None, Some(0))] {
        let scan = LogicalPlan::Scan {
            table: TableId::parse("ns")?,
            snapshot,
            projection: None,
            filter: None,
            limit,
        };
        let rows = db.execute_plan(scan.clone()).await?.num_rows();
        let agg = db
            .execute_plan(LogicalPlan::Aggregate {
                input: Box::new(scan),
                group_by: vec![],
                metrics: vec![AggMetric::count()],
                unwind_list: false,
            })
            .await?;
        assert_eq!(agg.value_at(0, "count"), ScalarValue::I64(rows as i64));
    }
    let scan = LogicalPlan::Scan {
        table: TableId::parse("ns")?,
        snapshot: None,
        projection: Some(vec!["tags".into()]),
        filter: None,
        limit: Some(1),
    };
    let grouped = db
        .execute_plan(LogicalPlan::Aggregate {
            input: Box::new(scan),
            group_by: vec!["tags".into()],
            metrics: vec![AggMetric::count()],
            unwind_list: true,
        })
        .await?;
    assert_eq!(grouped.num_rows(), 2);
    assert_eq!(grouped.value_at(0, "count"), ScalarValue::I64(1));
    Ok(())
}

#[tokio::test]
async fn explain_distinguishes_named_graph_and_unmeasured_branches() -> kallima_core::Result<()> {
    let db = KallimaEngine::open_in_memory()?;
    db.upsert("ns", vec![doc("a")]).await?;
    let mut req = QueryRequest {
        multi_vectors: vec![NamedVectorQuery::new("title", vec![1., 0.])],
        ..Default::default()
    };
    let named = db.explain("ns", req.clone(), true).await?;
    assert!(named.logical_plan.contains("title"));
    assert!(named.physical_plan_text.contains("space=title"));
    assert!(named.chosen_vector_strategy.is_some());
    assert!(!named.physical_plan_text.contains("ColumnarScan"));
    req.graph = Some(GraphQueryOptions {
        seed_entities: vec!["root".into()],
        ..Default::default()
    });
    req.text = Some("absent".into());
    let report = db.explain("ns", req, true).await?;
    assert_eq!(report.actual_rows, Some(1));
    assert!(report.physical_plan_text.contains("GraphExpand"));
    assert_eq!(report.physical_plan.children.len(), 3);
    for branch in report.physical_plan.children {
        assert!(branch.actual_rows.is_none());
    }
    Ok(())
}
