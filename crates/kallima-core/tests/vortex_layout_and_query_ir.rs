use std::collections::{BTreeMap, HashSet};
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

use bytes::Bytes;
use kallima_core::clock::ManualClock;
use kallima_core::config::{CacheConfig, CompactionConfig, EngineConfig, StorageConfig};
use kallima_core::dtype::{
    DType, FloatWidth, IntWidth, KleeneBool, ScalarValue, StructField, TableId, TimeUnit, UIntWidth,
};
use kallima_core::error::{ErrorCode, KallimaError};
use kallima_core::index::default_registry;
use kallima_core::plan::{
    eval_predicate_kleene, AggMetric, BinaryOp, ColumnBatch, Expr, InlineStringView, LogicalPlan,
    SortKey,
};
use kallima_core::schema::{FieldSpec, FieldType, NamespaceSchema, SchemaMode, SnapshotRef};
use kallima_core::storage::kcol::write_kcol;
use kallima_core::storage::layout::encodings::{
    EncodingRegistry, ENCODING_BITPACKED_V1, ENCODING_DELTA_BITPACKED_V1,
};
use kallima_core::storage::layout::tree::{
    KcolV2Footer, LayoutRegistry, ZoneCmpOp, KCOL2_TRAILER_LEN, LAYOUT_DICT_V1,
    LAYOUT_INVERTED_BITMAP_V1, LAYOUT_ZONEMAP_V1,
};
use kallima_core::storage::layout::{
    KcolV2Column, KcolV2RangeReader, KcolV2Reader, KcolV2WriteOptions, KcolV2Writer,
    KcolVersionedReader, RangeFilterSpec,
};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateRequest, AttrValue, Document, KallimaEngine, QueryRequest, ScanRequest, UpsertDoc,
};

#[test]
fn test_extended_dtype_roundtrip_and_kcol_v1_to_v2_backward_compat() {
    let tmp = tempfile::tempdir().unwrap();
    let v2_path = tmp.path().join("extended.kcol2");
    let n = 600usize;

    let mut decimals = Vec::with_capacity(n);
    let mut dates = Vec::with_capacity(n);
    let mut timestamps = Vec::with_capacity(n);
    let mut binaries = Vec::with_capacity(n);
    let mut structs = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    let mut categories = Vec::with_capacity(n);
    let mut small_ints = Vec::with_capacity(n);
    let mut flags = Vec::with_capacity(n);
    let mut u16s = Vec::with_capacity(n);
    let mut f16s = Vec::with_capacity(n);

    for i in 0..n {
        if i % 17 == 0 {
            decimals.push(ScalarValue::Null);
            dates.push(ScalarValue::Null);
            binaries.push(ScalarValue::Null);
            structs.push(ScalarValue::Null);
            vectors.push(ScalarValue::Null);
            categories.push(ScalarValue::Null);
        } else {
            decimals.push(ScalarValue::Decimal {
                value: (i as i128) * 10_005 - 500_000,
                precision: 18,
                scale: 4,
            });
            dates.push(ScalarValue::Date32(19_000 + i as i32));
            binaries.push(ScalarValue::Binary(vec![
                (i & 0xFF) as u8,
                0xDE,
                0xAD,
                0xBE,
            ]));
            let mut m = BTreeMap::new();
            m.insert("k".into(), ScalarValue::Utf8(format!("v_{}", i % 5)));
            m.insert("n".into(), ScalarValue::I64(i as i64));
            structs.push(ScalarValue::Struct(m));
            vectors.push(ScalarValue::FixedSizeList(vec![
                ScalarValue::F32(i as f32 * 0.25),
                ScalarValue::F32(-(i as f32)),
                ScalarValue::F32(1.5),
                ScalarValue::F32(0.0),
            ]));
            categories.push(ScalarValue::Utf8(format!("cat_{}", i % 6)));
        }
        timestamps.push(ScalarValue::Timestamp {
            value: 1_700_000_000_000 + (i as i64) * 1000,
            unit: TimeUnit::Millisecond,
            tz: Some("UTC".into()),
        });
        small_ints.push(ScalarValue::I32((i % 9) as i32));
        flags.push(ScalarValue::Bool(i % 2 == 0));
        u16s.push(ScalarValue::U16((i % 250) as u16));
        f16s.push(ScalarValue::F16(kallima_core::dtype::f32_to_f16_bits(
            (i % 16) as f32 * 0.5,
        )));
    }

    let struct_dt = DType::Struct {
        fields: vec![
            StructField {
                name: "k".into(),
                dtype: DType::Utf8,
                nullable: true,
            },
            StructField {
                name: "n".into(),
                dtype: DType::I64,
                nullable: true,
            },
        ],
    };

    let cols = vec![
        KcolV2Column::new(
            "price",
            DType::Decimal {
                precision: 18,
                scale: 4,
            },
            decimals.clone(),
        ),
        KcolV2Column::new("day", DType::Date32, dates.clone()),
        KcolV2Column::new("ts", DType::timestamp_ms_utc(), timestamps.clone()),
        KcolV2Column::new("blob", DType::Binary, binaries.clone()),
        KcolV2Column::new("meta", struct_dt, structs.clone()),
        KcolV2Column::new("emb", DType::vector_f32(4), vectors.clone()),
        KcolV2Column::new("cat", DType::Utf8, categories.clone()),
        KcolV2Column::new(
            "small_i32",
            DType::Int {
                width: IntWidth::I32,
            },
            small_ints.clone(),
        ),
        KcolV2Column::new("flag", DType::Bool, flags.clone()),
        KcolV2Column::new(
            "u16_col",
            DType::UInt {
                width: UIntWidth::U16,
            },
            u16s.clone(),
        ),
        KcolV2Column::new(
            "f16_col",
            DType::Float {
                width: FloatWidth::F16,
            },
            f16s.clone(),
        ),
    ];

    let writer = KcolV2Writer::new(KcolV2WriteOptions {
        chunk_size: 128,
        bitmap_max_cardinality: 64,
    });
    let footer = writer.write_columns(&v2_path, &cols).unwrap();
    assert_eq!(footer.min_reader_edition, 1);
    assert!(footer
        .required_layouts
        .iter()
        .any(|l| l == LAYOUT_ZONEMAP_V1));
    assert!(footer.required_layouts.iter().any(|l| l == LAYOUT_DICT_V1));
    assert!(footer
        .required_layouts
        .iter()
        .any(|l| l == LAYOUT_INVERTED_BITMAP_V1));
    assert!(footer
        .required_encodings
        .iter()
        .any(|e| e == ENCODING_DELTA_BITPACKED_V1));
    assert!(footer
        .required_encodings
        .iter()
        .any(|e| e == ENCODING_BITPACKED_V1));

    let reader = KcolV2Reader::open(&v2_path).unwrap();
    assert_eq!(reader.num_rows(), n);
    assert_eq!(reader.read_column("price").unwrap(), decimals);
    assert_eq!(reader.read_column("day").unwrap(), dates);
    assert_eq!(reader.read_column("ts").unwrap(), timestamps);
    assert_eq!(reader.read_column("blob").unwrap(), binaries);
    assert_eq!(reader.read_column("meta").unwrap(), structs);
    assert_eq!(reader.read_column("emb").unwrap(), vectors);
    assert_eq!(reader.read_column("cat").unwrap(), categories);
    assert_eq!(reader.read_column("small_i32").unwrap(), small_ints);
    assert_eq!(reader.read_column("flag").unwrap(), flags);
    assert_eq!(reader.read_column("u16_col").unwrap(), u16s);
    assert_eq!(reader.read_column("f16_col").unwrap(), f16s);

    // InvertedBitmap equality lookup on low-cardinality `cat` column
    let (cat_rows, _) = reader
        .filter_column("cat", ZoneCmpOp::Eq, &ScalarValue::Utf8("cat_3".into()))
        .unwrap();
    let expected_cat3: Vec<u32> = (0..n)
        .filter(|&i| i % 17 != 0 && i % 6 == 3)
        .map(|i| i as u32)
        .collect();
    assert_eq!(cat_rows, expected_cat3);

    // Future `min_reader_edition` fails fast with KLM-1003 instead of silent corruption!
    let mut future_footer: KcolV2Footer = footer.clone();
    future_footer.min_reader_edition = 99;
    let err = future_footer
        .validate_compatibility(
            &LayoutRegistry::with_defaults(),
            &EncodingRegistry::with_defaults(),
        )
        .unwrap_err();
    assert_eq!(err.error_code(), ErrorCode::UNSUPPORTED_ENGINE);

    // KCOL v1 -> KCOL v2 seamless backward compatibility via `KcolVersionedReader`!
    let sample_docs: Vec<Document> = (0..32)
        .map(|i| {
            let mut attrs = BTreeMap::new();
            attrs.insert("tier".into(), AttrValue::String(format!("t{}", i % 3)));
            attrs.insert("score".into(), AttrValue::I64(i as i64 * 10));
            attrs.insert("active".into(), AttrValue::Bool(i % 2 == 0));
            attrs.insert(
                "tags".into(),
                AttrValue::StringList(vec!["rust".into(), format!("g{}", i % 4)]),
            );
            Document {
                id: format!("doc_{i:03}"),
                text: Some(format!("backward compat doc {i}")),
                vector: None,
                attributes: attrs,
                created_at_ms: 1_000 + i as i64,
                updated_at_ms: 2_000 + i as i64,
                expires_at_ms: if i % 5 == 0 { Some(9_999) } else { None },
                ..Default::default()
            }
        })
        .collect();

    let v1_path = tmp.path().join("legacy_v1.kcol");
    let v2_docs_path = tmp.path().join("modern_v2.kcol");
    write_kcol(&sample_docs, &v1_path).unwrap();
    writer.write_documents(&v2_docs_path, &sample_docs).unwrap();

    let r_v1 = KcolVersionedReader::open(&v1_path).unwrap();
    let r_v2 = KcolVersionedReader::open(&v2_docs_path).unwrap();
    assert_eq!(r_v1.format_version(), 1);
    assert_eq!(r_v2.format_version(), 2);
    assert_eq!(r_v1.read_all_documents().unwrap(), sample_docs);
    assert_eq!(r_v2.read_all_documents().unwrap(), sample_docs);
}

#[tokio::test]
async fn test_kcol_v2_zonemap_chunk_pruning_late_materialization_and_crc_tamper() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("late_mat.kcol2");

    // 16 chunks * 256 rows = 4,096 rows; each row has a 256-byte incompressible-ish payload (~1 MiB total)
    let n = 4096usize;
    let mut ts_vals = Vec::with_capacity(n);
    let mut score_vals = Vec::with_capacity(n);
    let mut payload_vals = Vec::with_capacity(n);

    let mut rng = 0x5EED_1234_5678_9ABCu64;
    for i in 0..n {
        ts_vals.push(ScalarValue::I64(10_000 + (i as i64) * 10));
        score_vals.push(ScalarValue::F64((i as f64) * 0.5));
        let mut blob = Vec::with_capacity(256);
        for _ in 0..32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            blob.extend_from_slice(&rng.to_le_bytes());
        }
        payload_vals.push(ScalarValue::Binary(blob));
    }

    let writer = KcolV2Writer::new(KcolV2WriteOptions {
        chunk_size: 256,
        bitmap_max_cardinality: 128,
    });
    writer
        .write_columns(
            &path,
            &[
                KcolV2Column::new("ts", DType::I64, ts_vals.clone()),
                KcolV2Column::new("score", DType::F64, score_vals.clone()),
                KcolV2Column::new("payload", DType::Binary, payload_vals.clone()),
            ],
        )
        .unwrap();

    let raw_bytes = std::fs::read(&path).unwrap();
    let file_size = raw_bytes.len() as u64;
    assert!(file_size > 900_000);

    let storage = StorageClient::from_config(&StorageConfig::Memory).unwrap();
    let obj_key = storage.key("ns/v2/late_mat.kcol2");
    storage
        .put_overwrite(&obj_key, Bytes::from(raw_bytes.clone()))
        .await
        .unwrap();

    // Open remotely (fetches ONLY footer) and query ONLY the last 5 rows (chunk 15 of 16)!
    let range_reader = KcolV2RangeReader::open(&storage, obj_key.clone(), file_size)
        .await
        .unwrap();
    let threshold = 10_000 + 4091 * 10; // matches rows 4091..4096 (5 rows, strictly in chunk 15)
    let res = range_reader
        .query_late_materialized(
            Some(&RangeFilterSpec {
                column: "ts".into(),
                op: ZoneCmpOp::Gte,
                target: ScalarValue::I64(threshold),
            }),
            &["score", "payload"],
            None,
        )
        .await
        .unwrap();

    assert_eq!(res.row_ids, vec![4091, 4092, 4093, 4094, 4095]);
    assert_eq!(res.total_chunks, 16);
    assert_eq!(
        res.chunks_pruned, 15,
        "ZoneMap must prune 15 of 16 chunks with 0 IO"
    );
    assert_eq!(res.filter_chunks_fetched, 1);
    assert_eq!(res.payload_chunks_fetched, 2); // 1 chunk of `score` + 1 chunk of `payload`
    assert!(
        res.bytes_downloaded < file_size / 5,
        "Late Materialization downloaded {} / {} bytes (expected < 20%)",
        res.bytes_downloaded,
        file_size
    );
    assert_eq!(res.columns["score"], score_vals[4091..4096].to_vec());
    assert_eq!(res.columns["payload"], payload_vals[4091..4096].to_vec());

    // Block Verify-on-Read CRC32 tamper detection (flip 1 bit in a chunk payload)!
    let tamper_path = tmp.path().join("tampered.kcol2");
    std::fs::write(&tamper_path, &raw_bytes).unwrap();
    // Corrupt byte 12 (strictly inside first chunk body, before footer/trailer).
    let mut f = OpenOptions::new().write(true).open(&tamper_path).unwrap();
    f.seek(SeekFrom::Start(12)).unwrap();
    f.write_all(&[raw_bytes[12] ^ 0x01]).unwrap();
    drop(f);

    let local_bad = KcolV2Reader::open(&tamper_path).unwrap();
    let corrupt_err = local_bad.read_column("ts").unwrap_err();
    assert_eq!(corrupt_err.error_code(), ErrorCode::CORRUPT_ARTIFACT);
    assert!(!corrupt_err.is_retriable());

    // Also verify remote Range reader rejects tampered payload chunk with KLM-5001!
    let mut tampered_remote = raw_bytes;
    let footer_start = tampered_remote.len() - KCOL2_TRAILER_LEN - 400;
    let mid = footer_start / 2;
    tampered_remote[mid] ^= 0x80;
    let bad_key = storage.key("ns/v2/tampered.kcol2");
    storage
        .put_overwrite(&bad_key, Bytes::from(tampered_remote))
        .await
        .unwrap();
    let rr_bad = KcolV2RangeReader::open(&storage, bad_key, file_size)
        .await
        .unwrap();
    let rr_err = rr_bad
        .query_late_materialized(None, &["payload"], None)
        .await
        .unwrap_err();
    assert_eq!(rr_err.error_code(), ErrorCode::CORRUPT_ARTIFACT);
}

#[tokio::test]
async fn test_kleene_three_valued_null_truth_table_checked_arith_and_inline_batch() {
    assert_eq!(std::mem::size_of::<InlineStringView>(), 16);

    let engine = KallimaEngine::open_in_memory().unwrap();
    engine
        .upsert(
            "kleene_ns",
            vec![
                UpsertDoc {
                    id: "d_null".into(),
                    text: Some("missing score".into()),
                    vector: None,
                    attributes: BTreeMap::from([("tag".into(), AttrValue::String("a".into()))]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "d_one".into(),
                    text: Some("score one".into()),
                    vector: None,
                    attributes: BTreeMap::from([
                        ("score".into(), AttrValue::I64(1)),
                        ("tag".into(), AttrValue::String("a".into())),
                    ]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "d_two".into(),
                    text: Some("score two".into()),
                    vector: None,
                    attributes: BTreeMap::from([
                        ("score".into(), AttrValue::I64(2)),
                        ("tag".into(), AttrValue::String("b".into())),
                    ]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
            ],
        )
        .await
        .unwrap();

    // SQL Kleene 3-valued logic: `NOT (score == 1)` MUST exclude `d_null` (Unknown != True)!
    let not_eq_one = Expr::not(Expr::eq(Expr::col("score"), Expr::lit(ScalarValue::I64(1))));
    let scan_res = engine
        .scan(
            "kleene_ns",
            ScanRequest {
                expr: Some(not_eq_one.clone()),
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    let ids: Vec<&str> = scan_res.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, vec!["d_two"]);

    // Verify `ColumnBatch::filter_expr` matches identical Kleene semantics + `Did you mean?` on typo!
    let all_docs = engine
        .scan("kleene_ns", ScanRequest::default())
        .await
        .unwrap()
        .documents;
    let batch = ColumnBatch::from_documents(&all_docs, None).unwrap();
    let filtered = batch.filter_expr(&not_eq_one).unwrap();
    assert_eq!(filtered.num_rows(), 1);
    assert_eq!(
        filtered.value_at(0, "_id"),
        ScalarValue::Utf8("d_two".into())
    );

    let proj_err = batch.project(&["scroe".into()]).unwrap_err();
    assert_eq!(proj_err.error_code(), ErrorCode::INVALID_ARGUMENT);
    assert!(proj_err.to_string().contains("Did you mean 'score'?"));

    // Checked arithmetic rejects overflow & division by zero (never wraps silently).
    let overflow_expr = Expr::binary(
        Expr::lit(ScalarValue::I64(i64::MAX)),
        BinaryOp::Add,
        Expr::lit(ScalarValue::I64(1)),
    );
    let ov_err =
        kallima_core::plan::eval_expr_scalar(&overflow_expr, &|_| ScalarValue::Null).unwrap_err();
    assert_eq!(ov_err.error_code(), ErrorCode::INVALID_ARGUMENT);

    // Direct truth-table verification for `NULL OR TRUE` vs `NULL AND FALSE`
    let lookup_null = |_: &str| ScalarValue::Null;
    assert_eq!(
        eval_predicate_kleene(
            &Expr::or(
                Expr::eq(Expr::col("x"), Expr::lit(ScalarValue::I64(1))),
                Expr::lit(ScalarValue::Bool(true))
            ),
            &lookup_null
        )
        .unwrap(),
        KleeneBool::True
    );
    assert_eq!(
        eval_predicate_kleene(
            &Expr::and(
                Expr::eq(Expr::col("x"), Expr::lit(ScalarValue::I64(1))),
                Expr::lit(ScalarValue::Bool(false))
            ),
            &lookup_null
        )
        .unwrap(),
        KleeneBool::False
    );
}

#[tokio::test]
async fn test_read_snapshot_consistent_pagination_under_concurrent_writes_and_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::new(100_000));
    let cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            gc_grace_period_secs: 3600, // Keep historical epoch reachable during active cursor pagination
            ..CompactionConfig::default()
        },
        ..EngineConfig::default()
    };
    let engine = KallimaEngine::open_with(
        cfg,
        default_registry(),
        clock.clone(),
        Arc::new(StorageClient::from_config(&StorageConfig::Memory).unwrap()),
    )
    .unwrap();

    // Write 25 docs -> compact -> write 5 more WAL docs (total 30 docs in initial snapshot).
    let base_docs: Vec<UpsertDoc> = (0..25)
        .map(|i| UpsertDoc {
            id: format!("doc_{i:03}"),
            text: Some(format!("base {i}")),
            vector: None,
            attributes: BTreeMap::from([("v".into(), AttrValue::I64(i as i64))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        })
        .collect();
    engine.upsert("snap_ns", base_docs).await.unwrap();
    engine.compact("snap_ns").await.unwrap();

    let wal_docs: Vec<UpsertDoc> = (25..30)
        .map(|i| UpsertDoc {
            id: format!("doc_{i:03}"),
            text: Some(format!("wal {i}")),
            vector: None,
            attributes: BTreeMap::from([("v".into(), AttrValue::I64(i as i64))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        })
        .collect();
    engine.upsert("snap_ns", wal_docs).await.unwrap();

    // Page 1 binds an immutable `ReadSnapshot(epoch=1, wal_seq=2)`.
    let p1 = engine
        .scan(
            "snap_ns",
            ScanRequest {
                limit: 10,
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(p1.documents.len(), 10);
    let snap = p1.snapshot.clone().expect("live scan returns ReadSnapshot");
    assert!(p1.next_cursor.is_some());

    // CONCURRENT MUTATIONS between Page 1 and Page 2:
    // insert 10 new docs, delete 3 docs from Page 2/3, AND compact (advancing manifest epoch!).
    clock.advance_ms(5_000);
    let new_docs: Vec<UpsertDoc> = (30..40)
        .map(|i| UpsertDoc {
            id: format!("doc_{i:03}"),
            text: Some(format!("concurrent new {i}")),
            vector: None,
            attributes: BTreeMap::from([("v".into(), AttrValue::I64(i as i64))]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        })
        .collect();
    engine.upsert("snap_ns", new_docs).await.unwrap();
    engine
        .delete(
            "snap_ns",
            vec!["doc_012".into(), "doc_018".into(), "doc_027".into()],
        )
        .await
        .unwrap();
    engine.compact("snap_ns").await.unwrap();

    // Resume Page 2 and Page 3 pinned to `snap` -> MUST see exact original 30 docs!
    let mut collected: Vec<String> = p1.documents.iter().map(|d| d.id.clone()).collect();
    let mut cursor = p1.next_cursor;
    while let Some(c) = cursor {
        let page = engine
            .scan(
                "snap_ns",
                ScanRequest {
                    after_id: Some(c),
                    limit: 10,
                    snapshot: Some(snap.clone()),
                    ..ScanRequest::default()
                },
            )
            .await
            .unwrap();
        collected.extend(page.documents.iter().map(|d| d.id.clone()));
        cursor = page.next_cursor;
    }

    let expected: Vec<String> = (0..30).map(|i| format!("doc_{i:03}")).collect();
    assert_eq!(collected, expected);
    let uniq: HashSet<&str> = collected.iter().map(String::as_str).collect();
    assert_eq!(uniq.len(), 30);
}

#[tokio::test]
async fn test_order_by_canonical_nan_nulls_last_and_sum_avg_min_max_oracle_parity() {
    let engine = KallimaEngine::open_in_memory().unwrap();

    let batch1 = vec![
        UpsertDoc {
            id: "d1".into(),
            text: Some("alpha".into()),
            vector: None,
            attributes: BTreeMap::from([
                ("grp".into(), AttrValue::String("eng".into())),
                ("amount".into(), AttrValue::I64(10)),
                ("score".into(), AttrValue::F64(5.0)),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        },
        UpsertDoc {
            id: "d2".into(),
            text: Some("beta".into()),
            vector: None,
            attributes: BTreeMap::from([
                ("grp".into(), AttrValue::String("eng".into())),
                ("amount".into(), AttrValue::I64(30)),
                ("score".into(), AttrValue::F64(5.0)), // tie with d1 -> broken deterministically by doc_id!
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        },
        UpsertDoc {
            id: "d3".into(),
            text: Some("gamma".into()),
            vector: None,
            attributes: BTreeMap::from([
                ("grp".into(), AttrValue::String("eng".into())),
                // missing `amount` and `score` -> NULL!
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        },
        UpsertDoc {
            id: "d4".into(),
            text: Some("delta".into()),
            vector: None,
            attributes: BTreeMap::from([
                ("grp".into(), AttrValue::String("ops".into())),
                ("amount".into(), AttrValue::F64(12.5)),
                ("score".into(), AttrValue::F64(100.0)),
            ]),
            ttl_secs: None,
            created_at_ms: None,
            ..Default::default()
        },
    ];
    engine.upsert("agg_ns", batch1).await.unwrap();
    engine.compact("agg_ns").await.unwrap();

    // Add live WAL doc to test Segment + Delta parity!
    engine
        .upsert(
            "agg_ns",
            vec![UpsertDoc {
                id: "d5".into(),
                text: Some("epsilon".into()),
                vector: None,
                attributes: BTreeMap::from([
                    ("grp".into(), AttrValue::String("ops".into())),
                    ("amount".into(), AttrValue::F64(7.5)),
                    ("score".into(), AttrValue::F64(f64::NAN)), // canonical NaN sorts AFTER finite numbers (first in DESC, before NULLS LAST)!
                ]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();

    // 1. ORDER BY score DESC NULLS LAST (+ deterministic doc_id tie-break: d1 before d2!)
    let sorted = engine
        .scan(
            "agg_ns",
            ScanRequest {
                order_by: vec![SortKey::desc("score")],
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    let order: Vec<&str> = sorted.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(order, vec!["d5", "d4", "d1", "d2", "d3"]);

    // 2. ORDER BY score ASC NULLS FIRST -> NULL first, then finite ASC, then NaN last!
    let asc_nf = engine
        .scan(
            "agg_ns",
            ScanRequest {
                order_by: vec![SortKey::asc("score").with_nulls_first(true)],
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    let order_nf: Vec<&str> = asc_nf.documents.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(order_nf, vec!["d3", "d1", "d2", "d4", "d5"]);

    // 3. Grouped SUM / AVG / MIN / MAX / COUNT ignoring NULLs
    let agg = engine
        .aggregate(
            "agg_ns",
            AggregateRequest {
                group_by: vec!["grp".into()],
                metrics: vec![
                    AggMetric::count(),
                    AggMetric::count_field("amount").with_alias("non_null_amt"),
                    AggMetric::sum("amount"),
                    AggMetric::avg("amount"),
                    AggMetric::min("amount"),
                    AggMetric::max("amount"),
                ],
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(agg.total_matched, 5);
    assert_eq!(agg.groups.len(), 2);

    let eng_g = agg
        .groups
        .iter()
        .find(|g| g.key.get("grp") == Some(&Some(AttrValue::String("eng".into()))))
        .unwrap();
    assert_eq!(eng_g.count, 3);
    assert_eq!(eng_g.metrics["non_null_amt"], ScalarValue::I64(2));
    assert_eq!(eng_g.metrics["sum_amount"], ScalarValue::I64(40));
    assert_eq!(eng_g.metrics["avg_amount"], ScalarValue::F64(20.0));
    assert_eq!(eng_g.metrics["min_amount"], ScalarValue::I64(10));
    assert_eq!(eng_g.metrics["max_amount"], ScalarValue::I64(30));

    let ops_g = agg
        .groups
        .iter()
        .find(|g| g.key.get("grp") == Some(&Some(AttrValue::String("ops".into()))))
        .unwrap();
    assert_eq!(ops_g.count, 2);
    assert_eq!(ops_g.metrics["sum_amount"], ScalarValue::F64(20.0));
    assert_eq!(ops_g.metrics["avg_amount"], ScalarValue::F64(10.0));
    assert_eq!(ops_g.metrics["min_amount"], ScalarValue::F64(7.5));
    assert_eq!(ops_g.metrics["max_amount"], ScalarValue::F64(12.5));

    // 4. Global ungrouped metrics (group_by = [])
    let global = engine
        .aggregate(
            "agg_ns",
            AggregateRequest {
                metrics: vec![AggMetric::sum("amount"), AggMetric::avg("amount")],
                ..AggregateRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(global.groups.len(), 1);
    assert_eq!(
        global.groups[0].metrics["sum_amount"],
        ScalarValue::F64(60.0)
    );
    assert_eq!(
        global.groups[0].metrics["avg_amount"],
        ScalarValue::F64(15.0)
    );

    // 5. Frontend-agnostic LogicalPlan compile + direct execute_plan!
    let q_plan = KallimaEngine::compile_query_plan(
        "prod.agg_ns",
        &QueryRequest {
            text: Some("alpha".into()),
            vector: Some(vec![1.0, 0.0]),
            top_k: 5,
            ..QueryRequest::default()
        },
    )
    .unwrap();
    let tree = q_plan.format_tree();
    assert!(
        tree.contains("HybridFuse")
            && tree.contains("FullTextSearch")
            && tree.contains("VectorSearch")
    );

    let ir_plan = LogicalPlan::Limit {
        offset: 0,
        limit: 2,
        input: Box::new(LogicalPlan::Project {
            columns: vec!["_id".into(), "amount".into()],
            input: Box::new(LogicalPlan::Sort {
                keys: vec![SortKey::desc("amount")],
                input: Box::new(LogicalPlan::Scan {
                    table: TableId::from_namespace("agg_ns"),
                    snapshot: None,
                    projection: None,
                    filter: Some(Expr::is_not_null(Expr::col("amount"))),
                    limit: None,
                }),
            }),
        }),
    };
    let batch = engine.execute_plan(ir_plan).await.unwrap();
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(batch.value_at(0, "_id"), ScalarValue::Utf8("d2".into()));
    assert_eq!(batch.value_at(1, "_id"), ScalarValue::Utf8("d4".into()));
}

#[tokio::test]
async fn test_open_in_memory_error_codes_retriability_and_did_you_mean() {
    let engine = KallimaEngine::open_in_memory().unwrap();
    engine
        .upsert(
            "dx_ns",
            vec![UpsertDoc {
                id: "m1".into(),
                text: Some("hello zero config".into()),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                attributes: BTreeMap::from([("category".into(), AttrValue::String("note".into()))]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    engine.compact("dx_ns").await.unwrap();
    engine
        .pin_snapshot("dx_ns", "release_v1", None)
        .await
        .unwrap();

    // 1. Typo in pinned snapshot tag -> KLM-1001 + Did you mean 'release_v1'?
    let snap_err = engine
        .query(
            "dx_ns",
            QueryRequest {
                text: Some("hello".into()),
                as_of: Some(SnapshotRef::Tag("relesae_v1".into())),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(snap_err.code(), "KLM-1001");
    assert!(!snap_err.is_retriable());
    assert!(snap_err.to_string().contains("Did you mean 'release_v1'?"));
    let env = snap_err.to_envelope(Some("req-42"));
    assert_eq!(env.code, "KLM-1001");
    assert_eq!(env.trace_id.as_deref(), Some("req-42"));
    assert_eq!(
        env.suggestion.as_deref(),
        Some("Did you mean 'release_v1'?")
    );

    // 2. Typo in strict schema field -> KLM-1001 + Did you mean 'category'?
    let schema = NamespaceSchema {
        mode: SchemaMode::Strict,
        fields: BTreeMap::from([(
            "category".into(),
            FieldSpec {
                field_type: FieldType::String,
                nullable: true,
                default_value: None,
            },
        )]),
    };
    engine
        .set_namespace_schema("dx_ns", Some(schema))
        .await
        .unwrap();
    let col_err = engine
        .upsert(
            "dx_ns",
            vec![UpsertDoc {
                id: "m2".into(),
                text: Some("bad col".into()),
                vector: None,
                attributes: BTreeMap::from([("catgeory".into(), AttrValue::String("x".into()))]),
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            }],
        )
        .await
        .unwrap_err();
    assert_eq!(col_err.code(), "KLM-1001");
    assert!(col_err.to_string().contains("Did you mean 'category'?"));

    // 3. Typo in registered engine ID -> KLM-1003 + Did you mean 'ivf-rabitq-v1'?
    let reg = default_registry();
    let eng_err = reg.get_vector("ivf-rabtiq-v1").err().unwrap();
    assert!(matches!(eng_err, KallimaError::UnsupportedEngine(_)));
    assert_eq!(eng_err.code(), "KLM-1003");
    assert!(eng_err
        .to_string()
        .contains("Did you mean 'ivf-rabitq-v1'?"));
}
