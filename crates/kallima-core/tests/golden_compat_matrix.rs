//! Permanent Golden Binary Compatibility Matrix (`tests/fixtures/golden/`).
//!
//! Verifies that EVERY historical Kallima on-disk format (`manifest_v1..v3`, `kseg_v1`,
//! `kseg_v2_kcol_v1`, `kseg_v2_kcol_v2`, `krbq_v1`, `krbq_v2`, `kspl_v1`, `kspl_v2`, `kenc_v1`)
//! committed under `tests/fixtures/golden/` can be:
//! 1. Verified byte-level for authentic magic/header versions;
//! 2. Opened cold & queried losslessly (get, BM25, vector, filter, graph, named vectors, fsck);
//! 3. Upgraded zero-downtime via new writes + `compact_full` + cold restart without mutating fixtures.
//!
//! To regenerate frozen golden fixtures intentionally (only when adding a new format version):
//!   KALLIMA_REGENERATE_GOLDEN_FIXTURES=1 cargo test -p kallima-core --test golden_compat_matrix

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::config::{
    CacheConfig, CompactionConfig, EncryptionConfig, EngineConfig, StorageConfig,
};
use kallima_core::dtype::{DType, ScalarValue};
use kallima_core::governance::VerifyOptions;
use kallima_core::index::default_registry;
use kallima_core::index::fulltext::tantivy_hotcache::{parse_ksp2_trailer, KSP2_MAGIC};
use kallima_core::index::spi::{BuildBudget, EngineRegistry};
use kallima_core::index::vector::ivf_rabitq::{
    IvfRabitqVectorBackend, KrbqHeader, RabitqBits, KRBQ_FLAG_HAS_FILTER_SUMMARIES,
    KRBQ_FLAG_HIERARCHICAL_L1, KRBQ_MAGIC, KRBQ_VERSION, KRBQ_VERSION_2,
};
use kallima_core::storage::crypto::{parse_hex_key_32, InMemoryKeyProvider, KENC_MAGIC};
use kallima_core::storage::edges::KEDG_MAGIC;
use kallima_core::storage::kcol::KCOL_MAGIC;
use kallima_core::storage::kseg::{
    extract_kseg_v2_entry_atomic, pack_kseg_v1_legacy, parse_kseg_v2_footer, parse_kseg_v2_trailer,
    SegmentMeta, DOCS_KCOL_FILE, EDGES_KCOL_FILE, FT_ARTIFACT_FILE, KSEG_V2_MAGIC,
    KSEG_V2_TRAILER_LEN, VEC_ARTIFACT_FILE,
};
use kallima_core::storage::layout::tree::KCOL2_MAGIC;
use kallima_core::storage::layout::{
    KcolV2Column, KcolV2WriteOptions, KcolV2Writer, KcolVersionedReader,
};
use kallima_core::storage::manifest::{load_latest_manifest, Manifest, SegmentRef};
use kallima_core::storage::StorageClient;
use kallima_core::types::{
    AttrValue, DistanceMetric, Document, Filter, GraphDirection, GraphQueryOptions,
    NamedVectorQuery, VectorRecord,
};
use kallima_core::{
    ConsistencyLevel, GraphExpandRequest, KallimaEngine, KallimaError, QueryRequest, UpsertDoc,
    UpsertEdge,
};
use tempfile::TempDir;

const GOLDEN_BASE_MS: i64 = 1_760_000_000_000;
const GOLDEN_KENC_KEY_HEX: &str =
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/golden")
}

fn should_regenerate() -> bool {
    std::env::var("KALLIMA_REGENERATE_GOLDEN_FIXTURES")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path);
        } else {
            fs::copy(&src_path, &dst_path).unwrap();
        }
    }
}

fn deterministic_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let cluster = seed % 4;
    for d in 0..dim {
        let base = if d % 4 == cluster { 1.0_f32 } else { 0.1_f32 };
        let jitter = (((seed * 31 + d * 17) % 100) as f32) * 0.004;
        v.push(base + jitter);
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn make_golden_docs(count: usize, dim: usize, with_named: bool) -> Vec<UpsertDoc> {
    (0..count)
        .map(|i| {
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "category".to_string(),
                AttrValue::String(if i % 2 == 0 { "memory" } else { "storage" }.into()),
            );
            attrs.insert("score".to_string(), AttrValue::I64((i as i64) * 10));
            let mut named_vectors = BTreeMap::new();
            if with_named {
                named_vectors.insert("title".to_string(), deterministic_vec(i + 100, 8));
                named_vectors.insert("body".to_string(), deterministic_vec(i + 200, 16));
            }
            UpsertDoc {
                id: format!("gdoc_{i:03}"),
                text: Some(format!(
                    "kallima golden fixture document {i} rust 分布式对象存储索引"
                )),
                vector: Some(deterministic_vec(i, dim)),
                named_vectors,
                attributes: attrs,
                created_at_ms: None,
                ttl_secs: None,
                valid_from_ms: None,
                valid_until_ms: None,
                importance: None,
            }
        })
        .collect()
}

fn find_single_kseg(store_root: &Path, ns: &str) -> PathBuf {
    let seg_dir = store_root.join("ns").join(ns).join("segments");
    let mut ksegs: Vec<PathBuf> = fs::read_dir(&seg_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("kseg"))
        .collect();
    ksegs.sort();
    assert!(
        !ksegs.is_empty(),
        "expected at least one .kseg under {}",
        seg_dir.display()
    );
    ksegs.pop().unwrap()
}

fn read_kseg_v2_entry_bytes(kseg_path: &Path, entry_name: &str) -> Vec<u8> {
    let raw = fs::read(kseg_path).unwrap();
    let (footer_off, footer_len, footer_crc) =
        parse_kseg_v2_trailer(&raw).expect("valid KSG2 trailer");
    let f_start = footer_off as usize;
    let f_end = f_start + footer_len as usize;
    let footer = parse_kseg_v2_footer(&raw[f_start..f_end], footer_crc).expect("valid KSG2 footer");
    let spec = footer
        .entry(entry_name)
        .unwrap_or_else(|| panic!("missing entry '{entry_name}' in {}", kseg_path.display()));
    let tmp = TempDir::new().unwrap();
    let start = spec.offset as usize;
    let end = spec.end() as usize;
    extract_kseg_v2_entry_atomic(spec, &raw[start..end], tmp.path()).unwrap();
    fs::read(tmp.path().join(entry_name)).unwrap()
}

fn build_local_engine(
    store_dir: &Path,
    cache_dir: &Path,
    ft_engine: &str,
    vec_engine: &str,
    encryption: EncryptionConfig,
    registry: Option<EngineRegistry>,
) -> KallimaEngine {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: store_dir.to_path_buf(),
        },
        cache: CacheConfig {
            dir: cache_dir.to_path_buf(),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: ft_engine.to_string(),
        default_vector_engine: vec_engine.to_string(),
        encryption: encryption.clone(),
        ..EngineConfig::default()
    };
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;

    let clock = Arc::new(ManualClock::new(GOLDEN_BASE_MS));
    let mut storage = StorageClient::from_config_with_io(&cfg.storage, cfg.io.clone()).unwrap();
    if let Some(ref hex) = encryption.master_key_hex {
        let key = parse_hex_key_32(hex).unwrap();
        let kid = encryption
            .key_id
            .clone()
            .unwrap_or_else(|| "default-kek".to_string());
        storage =
            storage.with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(kid, key)));
    }
    KallimaEngine::open_with(
        cfg,
        registry.unwrap_or_else(default_registry),
        clock,
        Arc::new(storage),
    )
    .unwrap()
}

async fn regenerate_all_golden_fixtures() {
    let root = golden_root();
    if root.exists() {
        fs::remove_dir_all(&root).unwrap();
    }
    fs::create_dir_all(&root).unwrap();

    // 1. manifest_v1..v4 JSON fixtures
    let manifest_v1 = r#"{
  "schema_version": 1,
  "namespace_id": "golden_manifest_v1",
  "epoch": 1,
  "compacted_wal_seq": 1,
  "active_segment": {
    "seg_id": "seg_000001",
    "fulltext_engine": "tantivy-split-v1",
    "vector_engine": "flat-sq8-v1",
    "size_bytes": 4096,
    "doc_count": 6
  },
  "vector_dim": 8,
  "distance_metric": "cosine",
  "created_at_ms": 1760000000000,
  "updated_at_ms": 1760000001000
}"#;
    fs::write(root.join("manifest_v1.json"), manifest_v1).unwrap();

    let manifest_v2 = r#"{
  "schema_version": 2,
  "namespace_id": "golden_manifest_v2",
  "epoch": 4,
  "compacted_wal_seq": 12,
  "segments": [
    {
      "seg_id": "seg_base_l1",
      "fulltext_engine": "tantivy-split-v1",
      "vector_engine": "ivf-sq8-v1",
      "tokenizer_id": "bilingual-bigram-v1",
      "size_bytes": 16384,
      "doc_count": 100,
      "level": 1,
      "del_gen": 2,
      "deleted_count": 5
    }
  ],
  "vector_dim": 16,
  "distance_metric": "cosine",
  "compacted_setsum": [123456789, 987654321],
  "pending_gc": [
    { "rel_key": "ns/golden_manifest_v2/wal/000000000001.wal", "delete_after_ms": 1760000060000 }
  ],
  "quota": {
    "max_docs": 10000,
    "max_storage_bytes": 104857600
  },
  "created_at_ms": 1760000000000,
  "updated_at_ms": 1760000005000
}"#;
    fs::write(root.join("manifest_v2.json"), manifest_v2).unwrap();

    let default_str_val = serde_json::to_value(AttrValue::String("general".into())).unwrap();
    let manifest_v3 = serde_json::json!({
        "schema_version": 3,
        "namespace_id": "golden_manifest_v3",
        "epoch": 7,
        "compacted_wal_seq": 21,
        "segments": [
            {
                "seg_id": "seg_v3_l1",
                "fulltext_engine": "tantivy-split-v1",
                "vector_engine": "ivf-rabitq-v1",
                "tokenizer_id": "bilingual-bigram-v1",
                "size_bytes": 32768,
                "doc_count": 500,
                "level": 1,
                "del_gen": 0,
                "deleted_count": 0
            }
        ],
        "vector_dim": 16,
        "distance_metric": "cosine",
        "retention_ms": 86_400_000_i64,
        "pinned_snapshots": {
            "release_v1": {
                "name": "release_v1",
                "epoch": 5,
                "created_at_ms": 1_760_000_004_000_i64
            }
        },
        "schema": {
            "mode": "strict",
            "fields": {
                "category": { "field_type": "string", "nullable": false, "default_value": default_str_val },
                "score": { "field_type": "i64", "nullable": true }
            }
        },
        "created_at_ms": 1_760_000_000_000_i64,
        "updated_at_ms": 1_760_000_007_000_i64
    });
    fs::write(
        root.join("manifest_v3.json"),
        serde_json::to_vec_pretty(&manifest_v3).unwrap(),
    )
    .unwrap();

    let dtype_utf8 = serde_json::to_value(DType::Utf8).unwrap();
    let dtype_i64 = serde_json::to_value(DType::I64).unwrap();
    let manifest_v4_future = serde_json::json!({
        "schema_version": 4,
        "namespace_id": "golden_manifest_v4",
        "epoch": 9,
        "compacted_wal_seq": 30,
        "segments": [
            {
                "seg_id": "seg_v4_l2",
                "fulltext_engine": "tantivy-split-v2",
                "vector_engine": "ivf-rabitq-v1",
                "tokenizer_id": "bilingual-bigram-v1",
                "size_bytes": 65536,
                "doc_count": 1000,
                "level": 2,
                "del_gen": 1,
                "deleted_count": 3
            }
        ],
        "vector_dim": 16,
        "named_vector_dims": { "title": 8, "body": 16 },
        "distance_metric": "cosine",
        "column_catalog": {
            "next_column_id": 4,
            "max_promoted_columns": 256,
            "columns": {
                "category": { "id": 1, "dtype": dtype_utf8, "created_epoch": 1 },
                "rank_v2": { "id": 2, "dtype": dtype_i64, "created_epoch": 2 }
            },
            "dropped_columns": {
                "3": {
                    "id": 3,
                    "last_name": "legacy_col",
                    "dtype": dtype_i64,
                    "created_epoch": 1,
                    "dropped_epoch": 5
                }
            }
        },
        "recent_idempotency_keys": [["idem_001", "doc_new_1"]],
        "future_v4_extension": { "unknown_hint": "must_ignore_losslessly", "version": 99 },
        "created_at_ms": 1_760_000_000_000_i64,
        "updated_at_ms": 1_760_000_009_000_i64
    });
    fs::write(
        root.join("manifest_v4_future.json"),
        serde_json::to_vec_pretty(&manifest_v4_future).unwrap(),
    )
    .unwrap();

    // 2. Authentic legacy `.kseg v1` (monolithic tar.zst + docs.jsonl + v1 active_segment manifest)
    {
        let dir = root.join("kseg_v1");
        let ns = "golden_kseg_v1";
        let reg = default_registry();
        let docs: Vec<Document> = make_golden_docs(8, 8, false)
            .into_iter()
            .map(|u| Document {
                id: u.id,
                text: u.text,
                vector: u.vector,
                named_vectors: BTreeMap::new(),
                attributes: u.attributes,
                created_at_ms: GOLDEN_BASE_MS,
                updated_at_ms: GOLDEN_BASE_MS,
                expires_at_ms: None,
                valid_from_ms: None,
                valid_until_ms: None,
                superseded_by: None,
                access_count: 0,
                last_accessed_at_ms: None,
                importance: None,
            })
            .collect();
        let work = TempDir::new().unwrap();
        let ft_path = work.path().join("ft.idx");
        let vec_path = work.path().join("vec.idx");
        let ft_backend = reg.get_fulltext("tantivy-split-v1").unwrap();
        ft_backend
            .build(&docs, &ft_path, &BuildBudget::default())
            .unwrap();
        let vec_records: Vec<VectorRecord> = docs
            .iter()
            .filter_map(|d| {
                d.vector.as_ref().map(|v| VectorRecord {
                    doc_id: d.id.clone(),
                    vector: v.clone(),
                })
            })
            .collect();
        let vec_backend = reg.get_vector("flat-sq8-v1").unwrap();
        vec_backend
            .build(
                &vec_records,
                8,
                DistanceMetric::Cosine,
                &vec_path,
                &BuildBudget::default(),
            )
            .unwrap();

        let seg_id = "seg_legacy_v1_0001".to_string();
        let meta = SegmentMeta {
            schema_version: 1,
            seg_id: seg_id.clone(),
            fulltext_engine: "tantivy-split-v1".to_string(),
            vector_engine: "flat-sq8-v1".to_string(),
            tokenizer_id: "bilingual-bigram-v1".to_string(),
            doc_count: docs.len(),
            vector_count: docs.len(),
            vector_dim: Some(8),
            named_vector_spaces: BTreeMap::new(),
            edge_count: 0,
            distance_metric: DistanceMetric::Cosine,
            wal_seq: 1,
            built_at_ms: GOLDEN_BASE_MS,
        };
        let seg_out = dir
            .join("ns")
            .join(ns)
            .join("segments")
            .join(format!("{seg_id}.kseg"));
        let kseg_size =
            pack_kseg_v1_legacy(&meta, &docs, Some(&ft_path), Some(&vec_path), &seg_out).unwrap();

        let man_dir = dir.join("ns").join(ns).join("manifests");
        fs::create_dir_all(&man_dir).unwrap();
        let v1_manifest_json = serde_json::json!({
            "schema_version": 1,
            "namespace_id": ns,
            "epoch": 1,
            "compacted_wal_seq": 1,
            "active_segment": {
                "seg_id": seg_id,
                "fulltext_engine": "tantivy-split-v1",
                "vector_engine": "flat-sq8-v1",
                "size_bytes": kseg_size,
                "doc_count": docs.len()
            },
            "vector_dim": 8,
            "distance_metric": "cosine",
            "created_at_ms": GOLDEN_BASE_MS,
            "updated_at_ms": GOLDEN_BASE_MS
        });
        fs::write(
            man_dir.join("000000000001.json"),
            serde_json::to_vec_pretty(&v1_manifest_json).unwrap(),
        )
        .unwrap();
    }

    // 3. `kseg_v2_kcol_v1` (KSG2 + docs.kcol KCOL v1 + flat-sq8-v1 + tantivy-split-v1)
    {
        let dir = root.join("kseg_v2_kcol_v1");
        let cache = TempDir::new().unwrap();
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v1",
            "flat-sq8-v1",
            EncryptionConfig::default(),
            None,
        );
        eng.upsert("golden_kseg_v2_kcol_v1", make_golden_docs(12, 8, false))
            .await
            .unwrap();
        eng.compact_full("golden_kseg_v2_kcol_v1").await.unwrap();
        eng.shutdown().await;
    }

    // 4. `kseg_v2_kcol_v2` (standalone KCOL v2 KCL2 + full .kseg v2 store with edges.kcol KEDG v1 & named vectors)
    {
        let dir = root.join("kseg_v2_kcol_v2");
        let cache = TempDir::new().unwrap();
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v1",
            "flat-sq8-v1",
            EncryptionConfig::default(),
            None,
        );
        let ns = "golden_kseg_v2_kcol_v2";
        eng.upsert(ns, make_golden_docs(12, 8, true)).await.unwrap();
        eng.upsert_edges(
            ns,
            vec![
                UpsertEdge {
                    id: "edge_001".to_string(),
                    src: "gdoc_000".to_string(),
                    rel: "references".to_string(),
                    dst: "gdoc_001".to_string(),
                    doc_id: Some("gdoc_001".to_string()),
                    weight: 1.0,
                    valid_from_ms: None,
                    valid_until_ms: None,
                },
                UpsertEdge {
                    id: "edge_002".to_string(),
                    src: "gdoc_001".to_string(),
                    rel: "depends_on".to_string(),
                    dst: "gdoc_002".to_string(),
                    doc_id: Some("gdoc_002".to_string()),
                    weight: 0.9,
                    valid_from_ms: None,
                    valid_until_ms: None,
                },
            ],
        )
        .await
        .unwrap();
        eng.compact_full(ns).await.unwrap();
        eng.shutdown().await;

        let writer = KcolV2Writer::new(KcolV2WriteOptions {
            chunk_size: 4,
            bitmap_max_cardinality: 64,
        });
        let cols = vec![
            KcolV2Column::new(
                "doc_id",
                DType::Utf8,
                (0..8)
                    .map(|i| ScalarValue::Utf8(format!("gdoc_{i:03}")))
                    .collect(),
            )
            .with_column_id(1),
            KcolV2Column::new(
                "category",
                DType::Utf8,
                (0..8)
                    .map(|i| {
                        ScalarValue::Utf8(if i % 2 == 0 { "memory" } else { "storage" }.into())
                    })
                    .collect(),
            )
            .with_column_id(2),
            KcolV2Column::new(
                "score",
                DType::I64,
                (0..8).map(|i| ScalarValue::I64((i as i64) * 10)).collect(),
            )
            .with_column_id(3),
        ];
        writer
            .write_columns(&dir.join("sample_docs.kcol2"), &cols)
            .unwrap();
    }

    // 5. `krbq_v1` (single-level KRBQ v1 `ivf-rabitq-v1`)
    {
        let dir = root.join("krbq_v1");
        let cache = TempDir::new().unwrap();
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v1",
            "ivf-rabitq-v1",
            EncryptionConfig::default(),
            None,
        );
        eng.upsert("golden_krbq_v1", make_golden_docs(24, 16, false))
            .await
            .unwrap();
        eng.compact_full("golden_krbq_v1").await.unwrap();
        eng.shutdown().await;
    }

    // 6. `krbq_v2` (2-level hierarchical KRBQ v2 `KRBQ_FLAG_HIERARCHICAL_L1` + Bloom `1 << 3`)
    {
        let dir = root.join("krbq_v2");
        let cache = TempDir::new().unwrap();
        let mut reg = default_registry();
        reg.register_vector(Arc::new(
            IvfRabitqVectorBackend::new(RabitqBits::Bits4, 0.25).with_hierarchical_threshold(64),
        ));
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v1",
            "ivf-rabitq-v1",
            EncryptionConfig::default(),
            Some(reg),
        );
        eng.upsert("golden_krbq_v2", make_golden_docs(72, 16, false))
            .await
            .unwrap();
        eng.compact_full("golden_krbq_v2").await.unwrap();
        eng.shutdown().await;
    }

    // 7. `kspl_v1` (`tantivy-split-v1`)
    {
        let dir = root.join("kspl_v1");
        let cache = TempDir::new().unwrap();
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v1",
            "flat-sq8-v1",
            EncryptionConfig::default(),
            None,
        );
        eng.upsert("golden_kspl_v1", make_golden_docs(16, 8, false))
            .await
            .unwrap();
        eng.compact_full("golden_kspl_v1").await.unwrap();
        eng.shutdown().await;
    }

    // 8. `kspl_v2` (`tantivy-split-v2` with `KSP2` Hotcache trailer)
    {
        let dir = root.join("kspl_v2");
        let cache = TempDir::new().unwrap();
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v2",
            "flat-sq8-v1",
            EncryptionConfig::default(),
            None,
        );
        eng.upsert("golden_kspl_v2", make_golden_docs(16, 8, false))
            .await
            .unwrap();
        eng.compact_full("golden_kspl_v2").await.unwrap();
        eng.shutdown().await;
    }

    // 9. `kenc_v1` (AES-256-GCM encrypted store with deterministic master key)
    {
        let dir = root.join("kenc_v1");
        let cache = TempDir::new().unwrap();
        let enc = EncryptionConfig {
            master_key_hex: Some(GOLDEN_KENC_KEY_HEX.to_string()),
            key_id: Some("golden-v1".to_string()),
        };
        let eng = build_local_engine(
            &dir,
            cache.path(),
            "tantivy-split-v2",
            "flat-sq8-v1",
            enc,
            None,
        );
        eng.upsert("golden_kenc_v1", make_golden_docs(12, 8, false))
            .await
            .unwrap();
        eng.compact_full("golden_kenc_v1").await.unwrap();
        eng.shutdown().await;
    }
}

async fn verify_lossless_read_and_upgrade(
    fixture_dir: &Path,
    ns: &str,
    expected_docs: usize,
    dim: usize,
    encryption: EncryptionConfig,
) {
    assert!(
        fixture_dir.exists(),
        "missing committed golden fixture directory: {}",
        fixture_dir.display()
    );
    let work = TempDir::new().unwrap();
    let store_copy = work.path().join("store");
    copy_dir_recursive(fixture_dir, &store_copy);

    // Phase 1: Pure cold open & lossless read + fsck
    let cache1 = work.path().join("cache1");
    let eng1 = build_local_engine(
        &store_copy,
        &cache1,
        "tantivy-split-v2",
        "flat-sq8-v1",
        encryption.clone(),
        None,
    );
    assert_eq!(
        eng1.count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        expected_docs
    );
    let got = eng1
        .get(
            ns,
            &["gdoc_000".to_string()],
            false,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got.len(), 1, "gdoc_000 must exist in {ns}");
    assert_eq!(
        got[0].attributes.get("category"),
        Some(&AttrValue::String("memory".into()))
    );

    // Full-text + vector + filter query
    let mut q = QueryRequest {
        top_k: 5,
        text: Some("分布式对象存储索引".to_string()),
        vector: Some(deterministic_vec(0, dim)),
        filter: Some(Filter::Eq {
            field: "category".to_string(),
            value: AttrValue::String("memory".into()),
        }),
        ..QueryRequest::default()
    };
    q.consistency = ConsistencyLevel::Strong;
    let resp = eng1.query(ns, q).await.unwrap();
    assert!(
        !resp.results.is_empty(),
        "golden query on {ns} must return hits"
    );
    assert!(
        resp.results.iter().any(|h| h.id == "gdoc_000"),
        "expected gdoc_000 in top hits for {ns}, got {:?}",
        resp.results.iter().map(|h| &h.id).collect::<Vec<_>>()
    );

    let fsck1 = eng1
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        fsck1.healthy,
        "golden fixture {ns} failed deep fsck: {:?}",
        fsck1.issues
    );

    // Phase 2: Zero-downtime upgrade (append new doc + compact_full)
    let mut attrs = BTreeMap::new();
    attrs.insert("category".to_string(), AttrValue::String("upgraded".into()));
    attrs.insert("score".to_string(), AttrValue::I64(9999));
    eng1.upsert(
        ns,
        vec![UpsertDoc {
            id: "gdoc_upgraded".to_string(),
            text: Some("upgraded zero downtime migration record".to_string()),
            vector: Some(deterministic_vec(expected_docs + 1, dim)),
            named_vectors: BTreeMap::new(),
            attributes: attrs,
            created_at_ms: None,
            ttl_secs: None,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        }],
    )
    .await
    .unwrap();
    eng1.compact_full(ns).await.unwrap();
    eng1.shutdown().await;

    // Phase 3: Fresh cold restart after upgrade
    let cache2 = work.path().join("cache2");
    let eng2 = build_local_engine(
        &store_copy,
        &cache2,
        "tantivy-split-v2",
        "flat-sq8-v1",
        encryption,
        None,
    );
    assert_eq!(
        eng2.count(ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap(),
        expected_docs + 1
    );
    let check_ids = vec!["gdoc_000".to_string(), "gdoc_upgraded".to_string()];
    let got2 = eng2
        .get(ns, &check_ids, false, ConsistencyLevel::Strong)
        .await
        .unwrap();
    assert_eq!(got2.len(), 2);
    let fsck2 = eng2
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        fsck2.healthy,
        "post-upgrade {ns} failed deep fsck: {:?}",
        fsck2.issues
    );
    eng2.shutdown().await;
}

#[tokio::test]
async fn test_golden_manifests_v1_to_v4_compat() {
    if should_regenerate() {
        regenerate_all_golden_fixtures().await;
    }
    let root = golden_root();

    // v1: active_segment migrated transparently via normalize
    let raw_v1 = fs::read_to_string(root.join("manifest_v1.json")).unwrap();
    let mut m1: Manifest = serde_json::from_str(&raw_v1).unwrap();
    assert_eq!(m1.schema_version, 1);
    assert!(m1.active_segment.is_some());
    m1.normalize();
    assert_eq!(m1.segments.len(), 1);
    assert_eq!(m1.segments[0].seg_id, "seg_000001");
    assert_eq!(m1.segments[0].tokenizer_id, "bilingual-bigram-v1");

    // v2: multi-segment + del_gen + quota + pending_gc
    let raw_v2 = fs::read_to_string(root.join("manifest_v2.json")).unwrap();
    let m2: Manifest = serde_json::from_str(&raw_v2).unwrap();
    assert_eq!(m2.schema_version, 2);
    assert_eq!(m2.segments[0].del_gen, 2);
    assert_eq!(m2.segments[0].live_docs(), 95);
    assert_eq!(m2.quota.as_ref().unwrap().max_docs, Some(10_000));
    assert_eq!(m2.pending_gc.len(), 1);

    // v3: retention_ms + pinned_snapshots + strict NamespaceSchema
    let raw_v3 = fs::read_to_string(root.join("manifest_v3.json")).unwrap();
    let m3: Manifest = serde_json::from_str(&raw_v3).unwrap();
    assert_eq!(m3.schema_version, 3);
    assert_eq!(m3.retention_ms, Some(86_400_000));
    assert!(m3.pinned_snapshots.contains_key("release_v1"));
    assert!(m3.schema.is_some());

    // Raw serde can project known fields from v4. Storage admission rejects it (manifest_compatibility.rs).
    let raw_v4 = fs::read_to_string(root.join("manifest_v4_future.json")).unwrap();
    let m4: Manifest = serde_json::from_str(&raw_v4).unwrap();
    assert_eq!(m4.schema_version, 4);
    assert_eq!(m4.named_vector_dims.get("title"), Some(&8));
    assert_eq!(m4.named_vector_dims.get("body"), Some(&16));
    assert_eq!(m4.column_catalog.next_column_id, 4);
    assert!(m4.column_catalog.dropped_columns.contains_key(&3));
    assert_eq!(m4.recent_idempotency_keys.len(), 1);

    let store = StorageClient::new(Arc::new(object_store::memory::InMemory::new()), None);
    for (raw, parsed) in [(raw_v1, m1), (raw_v2, m2), (raw_v3, m3), (raw_v4, m4)] {
        let ns = &parsed.namespace_id;
        let key = store.manifest_epoch_key(ns, parsed.epoch);
        store.put_create(&key, raw.into()).await.unwrap();
        let loaded = load_latest_manifest(&store, ns).await;
        if parsed.schema_version == 4 {
            assert!(matches!(loaded, Err(KallimaError::UnsupportedManifest(_))));
        } else {
            let actual = loaded.unwrap().unwrap();
            assert_eq!(actual.schema_version, parsed.schema_version);
            assert_eq!(actual.segments, parsed.segments);
        }
    }
}

#[tokio::test]
async fn test_golden_kseg_and_kcol_v1_v2_compat_and_upgrade() {
    if should_regenerate() {
        regenerate_all_golden_fixtures().await;
    }
    let root = golden_root();

    // 1. Verify kseg_v1 is genuinely legacy tar.zst (NOT KSG2!)
    let v1_dir = root.join("kseg_v1");
    let v1_kseg = find_single_kseg(&v1_dir, "golden_kseg_v1");
    let v1_raw = fs::read(&v1_kseg).unwrap();
    assert!(
        parse_kseg_v2_trailer(&v1_raw).is_none(),
        "kseg_v1 must NOT contain KSG2 trailer"
    );
    assert_eq!(&v1_raw[0..4], &[0x28, 0xB5, 0x2F, 0xFD]);
    verify_lossless_read_and_upgrade(&v1_dir, "golden_kseg_v1", 8, 8, EncryptionConfig::default())
        .await;

    // 2. Verify kseg_v2_kcol_v1 has KSG2 trailer & KCOL v1 docs.kcol
    let v2_k1_dir = root.join("kseg_v2_kcol_v1");
    let v2_k1_kseg = find_single_kseg(&v2_k1_dir, "golden_kseg_v2_kcol_v1");
    let v2_k1_raw = fs::read(&v2_k1_kseg).unwrap();
    assert!(parse_kseg_v2_trailer(&v2_k1_raw).is_some());
    assert_eq!(
        &v2_k1_raw
            [v2_k1_raw.len() - KSEG_V2_TRAILER_LEN..v2_k1_raw.len() - KSEG_V2_TRAILER_LEN + 4],
        KSEG_V2_MAGIC
    );
    let docs_kcol_bytes = read_kseg_v2_entry_bytes(&v2_k1_kseg, DOCS_KCOL_FILE);
    assert_eq!(&docs_kcol_bytes[0..4], KCOL_MAGIC);
    verify_lossless_read_and_upgrade(
        &v2_k1_dir,
        "golden_kseg_v2_kcol_v1",
        12,
        8,
        EncryptionConfig::default(),
    )
    .await;

    // 3. Verify kseg_v2_kcol_v2: standalone KCL2 file + KEDG v1 edges.kcol + named vectors
    let v2_k2_dir = root.join("kseg_v2_kcol_v2");
    let kcol2_path = v2_k2_dir.join("sample_docs.kcol2");
    let kcol2_raw = fs::read(&kcol2_path).unwrap();
    assert_eq!(&kcol2_raw[0..4], KCOL2_MAGIC);
    let versioned = KcolVersionedReader::open(&kcol2_path).unwrap();
    assert_eq!(versioned.format_version(), 2);
    assert_eq!(versioned.num_rows(), 8);

    let v2_k2_kseg = find_single_kseg(&v2_k2_dir, "golden_kseg_v2_kcol_v2");
    let edges_bytes = read_kseg_v2_entry_bytes(&v2_k2_kseg, EDGES_KCOL_FILE);
    assert_eq!(&edges_bytes[0..4], KEDG_MAGIC);

    // Check graph expand & named multi-vector query directly on frozen copy
    let work = TempDir::new().unwrap();
    let copy_dir = work.path().join("store");
    copy_dir_recursive(&v2_k2_dir, &copy_dir);
    let eng = build_local_engine(
        &copy_dir,
        &work.path().join("cache"),
        "tantivy-split-v2",
        "flat-sq8-v1",
        EncryptionConfig::default(),
        None,
    );
    let graph = eng
        .expand_graph(
            "golden_kseg_v2_kcol_v2",
            GraphExpandRequest {
                options: GraphQueryOptions {
                    seed_entities: vec!["gdoc_000".to_string()],
                    direction: GraphDirection::Outgoing,
                    hops: 2,
                    ..GraphQueryOptions::default()
                },
                consistency: ConsistencyLevel::Strong,
                as_of: None,
                validity: Default::default(),
            },
        )
        .await
        .unwrap();
    assert!(
        graph.entities.iter().any(|n| n.entity == "gdoc_002"),
        "expected 2-hop graph node gdoc_002, got {:?}",
        graph.entities
    );
    let mv_q = QueryRequest {
        top_k: 5,
        multi_vectors: vec![NamedVectorQuery {
            name: "title".to_string(),
            vector: deterministic_vec(100, 8),
            weight: 1.0,
        }],
        ..QueryRequest::default()
    };
    let mv_resp = eng.query("golden_kseg_v2_kcol_v2", mv_q).await.unwrap();
    assert_eq!(mv_resp.results[0].id, "gdoc_000");
    eng.shutdown().await;

    verify_lossless_read_and_upgrade(
        &v2_k2_dir,
        "golden_kseg_v2_kcol_v2",
        12,
        8,
        EncryptionConfig::default(),
    )
    .await;
}

#[tokio::test]
async fn test_golden_krbq_v1_v2_and_kspl_v1_v2_compat_and_upgrade() {
    if should_regenerate() {
        regenerate_all_golden_fixtures().await;
    }
    let root = golden_root();

    // 1. KRBQ v1 (flat)
    let krbq1_dir = root.join("krbq_v1");
    let krbq1_kseg = find_single_kseg(&krbq1_dir, "golden_krbq_v1");
    let krbq1_vec = read_kseg_v2_entry_bytes(&krbq1_kseg, VEC_ARTIFACT_FILE);
    assert_eq!(&krbq1_vec[0..4], KRBQ_MAGIC);
    let h1 = KrbqHeader::parse(&krbq1_vec).unwrap();
    assert_eq!(h1.version, KRBQ_VERSION);
    assert_eq!(h1.flags & KRBQ_FLAG_HIERARCHICAL_L1, 0);
    verify_lossless_read_and_upgrade(
        &krbq1_dir,
        "golden_krbq_v1",
        24,
        16,
        EncryptionConfig::default(),
    )
    .await;

    // 2. KRBQ v2 (2-level hierarchical L1 + Bloom summaries)
    let krbq2_dir = root.join("krbq_v2");
    let krbq2_kseg = find_single_kseg(&krbq2_dir, "golden_krbq_v2");
    let krbq2_vec = read_kseg_v2_entry_bytes(&krbq2_kseg, VEC_ARTIFACT_FILE);
    assert_eq!(&krbq2_vec[0..4], KRBQ_MAGIC);
    let h2 = KrbqHeader::parse(&krbq2_vec).unwrap();
    assert_eq!(h2.version, KRBQ_VERSION_2);
    assert_ne!(h2.flags & KRBQ_FLAG_HIERARCHICAL_L1, 0);
    assert_ne!(h2.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES, 0);
    verify_lossless_read_and_upgrade(
        &krbq2_dir,
        "golden_krbq_v2",
        72,
        16,
        EncryptionConfig::default(),
    )
    .await;

    // 3. KSPL v1 (`tantivy-split-v1`, NOT KSP2 trailer)
    let kspl1_dir = root.join("kspl_v1");
    let kspl1_kseg = find_single_kseg(&kspl1_dir, "golden_kspl_v1");
    let kspl1_ft = read_kseg_v2_entry_bytes(&kspl1_kseg, FT_ARTIFACT_FILE);
    assert!(parse_ksp2_trailer(&kspl1_ft).is_none());
    verify_lossless_read_and_upgrade(
        &kspl1_dir,
        "golden_kspl_v1",
        16,
        8,
        EncryptionConfig::default(),
    )
    .await;

    // 4. KSPL v2 (`tantivy-split-v2`, ends with valid KSP2 trailer)
    let kspl2_dir = root.join("kspl_v2");
    let kspl2_kseg = find_single_kseg(&kspl2_dir, "golden_kspl_v2");
    let kspl2_ft = read_kseg_v2_entry_bytes(&kspl2_kseg, FT_ARTIFACT_FILE);
    assert_eq!(&kspl2_ft[kspl2_ft.len() - 4..], KSP2_MAGIC);
    assert!(parse_ksp2_trailer(&kspl2_ft).is_some());
    verify_lossless_read_and_upgrade(
        &kspl2_dir,
        "golden_kspl_v2",
        16,
        8,
        EncryptionConfig::default(),
    )
    .await;
}

#[tokio::test]
async fn test_golden_kenc_v1_encrypted_compat_and_upgrade() {
    if should_regenerate() {
        regenerate_all_golden_fixtures().await;
    }
    let root = golden_root();
    let kenc_dir = root.join("kenc_v1");

    // Verify every object on disk starts with KENC magic (0 plaintext leakage)
    let man_bytes =
        fs::read(kenc_dir.join("ns/golden_kenc_v1/manifests/000000000001.json")).unwrap();
    assert_eq!(&man_bytes[0..4], KENC_MAGIC);
    let kseg_path = find_single_kseg(&kenc_dir, "golden_kenc_v1");
    let kseg_bytes = fs::read(&kseg_path).unwrap();
    assert_eq!(&kseg_bytes[0..4], KENC_MAGIC);

    // Without key -> must fail cleanly with CorruptArtifact
    let no_key_cache = TempDir::new().unwrap();
    let eng_no_key = build_local_engine(
        &kenc_dir,
        no_key_cache.path(),
        "tantivy-split-v2",
        "flat-sq8-v1",
        EncryptionConfig::default(),
        None,
    );
    let err = eng_no_key
        .count("golden_kenc_v1", None, ConsistencyLevel::Strong)
        .await
        .unwrap_err();
    assert!(
        matches!(err, KallimaError::CorruptArtifact(_)),
        "expected CorruptArtifact without key, got {err:?}"
    );
    eng_no_key.shutdown().await;

    // With committed test master key -> lossless read + zero-downtime upgrade
    let enc = EncryptionConfig {
        master_key_hex: Some(GOLDEN_KENC_KEY_HEX.to_string()),
        key_id: Some("golden-v1".to_string()),
    };
    verify_lossless_read_and_upgrade(&kenc_dir, "golden_kenc_v1", 12, 8, enc).await;
}

#[test]
fn test_golden_segment_ref_serde_defaults() {
    let minimal = r#"{
        "seg_id": "s1",
        "fulltext_engine": "tantivy-split-v1",
        "vector_engine": "flat-sq8-v1",
        "size_bytes": 100,
        "doc_count": 1
    }"#;
    let r: SegmentRef = serde_json::from_str(minimal).unwrap();
    assert_eq!(r.docs_tail_bytes, None);
    assert!(serde_json::to_value(&r)
        .unwrap()
        .get("docs_tail_bytes")
        .is_none());
    assert_eq!(r.tokenizer_id, "bilingual-bigram-v1");
    assert_eq!(r.level, 0);
    assert_eq!(r.del_gen, 0);
    assert_eq!(r.deleted_count, 0);
}
