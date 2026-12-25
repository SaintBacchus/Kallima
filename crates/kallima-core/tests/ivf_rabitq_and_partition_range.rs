use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use kallima_core::cache::lazy_rabitq::{PARTITIONS_CACHE_DIR, VEC_HEADER_CACHE_FILE};
use kallima_core::clock::ManualClock;
use kallima_core::config::{EngineConfig, StorageConfig};
use kallima_core::engine::{ConsistencyLevel, KallimaEngine, QueryRequest, UpsertDoc};
use kallima_core::index::default_registry;
use kallima_core::index::spi::{BuildBudget, DocFilterSet, VectorBackend};
use kallima_core::index::vector::ivf_rabitq::{IvfRabitqVectorBackend, IvfRabitqVectorReader};
use kallima_core::simd::{dot_f32, l2_sq_f32, norm_sq_f32};
use kallima_core::storage::kseg::{DOCS_KCOL_FILE, DOCS_VEC_FILE, VEC_ARTIFACT_FILE};
use kallima_core::storage::manifest::load_latest_manifest;
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, DistanceMetric, Filter, PatchDoc, VectorRecord};
use serde::Deserialize;
use tempfile::tempdir;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn normalize(v: &mut [f32]) {
    let n = norm_sq_f32(v).sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn generate_clustered(
    count: usize,
    dim: usize,
    num_clusters: usize,
    num_queries: usize,
    seed: u64,
) -> (Vec<VectorRecord>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64::new(seed);
    let mut centers = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        let mut c = vec![0.0f32; dim];
        for x in &mut c {
            *x = rng.next_normal();
        }
        normalize(&mut c);
        centers.push(c);
    }

    let inv_sqrt = 1.0 / (dim as f32).sqrt();
    let doc_sigma = 0.65 * inv_sqrt;
    let q_sigma = 0.75 * inv_sqrt;

    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let c = &centers[rng.gen_range(num_clusters)];
        let mut v = vec![0.0f32; dim];
        for d in 0..dim {
            v[d] = c[d] + doc_sigma * rng.next_normal();
        }
        normalize(&mut v);
        records.push(VectorRecord {
            doc_id: format!("doc_{i:05}"),
            vector: v,
        });
    }

    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let c = &centers[rng.gen_range(num_clusters)];
        let mut q = vec![0.0f32; dim];
        for d in 0..dim {
            q[d] = c[d] + q_sigma * rng.next_normal();
        }
        normalize(&mut q);
        queries.push(q);
    }
    (records, queries)
}

fn exact_score(q: &[f32], v: &[f32], metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::Cosine => {
            let nq = norm_sq_f32(q).sqrt();
            let nv = norm_sq_f32(v).sqrt();
            if nq > 0.0 && nv > 0.0 {
                dot_f32(q, v) / (nq * nv)
            } else {
                0.0
            }
        }
        DistanceMetric::Dot => dot_f32(q, v),
        DistanceMetric::L2 => -l2_sq_f32(q, v),
    }
}

fn oracle_top_k(
    records: &[VectorRecord],
    q: &[f32],
    metric: DistanceMetric,
    allow: Option<&HashSet<String>>,
    top_k: usize,
) -> Vec<(String, f32)> {
    let mut scored: Vec<(String, f32)> = records
        .iter()
        .filter(|r| allow.is_none_or(|s| s.contains(&r.doc_id)))
        .map(|r| (r.doc_id.clone(), exact_score(q, &r.vector, metric)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

fn recall_at_k(truth: &[(String, f32)], pred: &[String], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let gt: HashSet<&str> = truth.iter().take(k).map(|(id, _)| id.as_str()).collect();
    let hits = pred
        .iter()
        .take(k)
        .filter(|id| gt.contains(id.as_str()))
        .count();
    hits as f64 / gt.len() as f64
}

#[derive(Debug, Deserialize)]
struct CachedEmbeddingFixture {
    doc_ids: Vec<String>,
    doc_vectors: Vec<Vec<f32>>,
    query_vectors: Vec<Vec<f32>>,
}

#[tokio::test]
async fn test_ivf_rabitq_recall_and_error_bound_rerank_against_exact_oracle() {
    let (records, queries) = generate_clustered(4_000, 512, 48, 24, 2026_1001);
    let vec_by_id: HashMap<&str, &[f32]> = records
        .iter()
        .map(|r| (r.doc_id.as_str(), r.vector.as_slice()))
        .collect();
    let sel10: HashSet<String> = records
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 10 == 0)
        .map(|(_, r)| r.doc_id.clone())
        .collect();
    let sel1: HashSet<String> = records
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 100 == 0)
        .map(|(_, r)| r.doc_id.clone())
        .collect();
    let pred10 = DocFilterSet::Allow(sel10.clone());
    let pred1 = DocFilterSet::Allow(sel1.clone());

    let budget = BuildBudget::default();
    let backend4 = IvfRabitqVectorBackend::new_4bit();

    // 1. Verify all 3 metrics (Cosine, Dot, L2) + pre-filtering + error-bound rerank pruning!
    for metric in [
        DistanceMetric::Cosine,
        DistanceMetric::Dot,
        DistanceMetric::L2,
    ] {
        let dir = tempdir().unwrap();
        let path = dir.path().join("vec.krbq");
        let t0 = Instant::now();
        let art = backend4
            .build(&records, 512, metric, &path, &budget)
            .unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let reader = IvfRabitqVectorReader::open(&art.path, 0.16).unwrap();

        let mut rec_raw = 0.0;
        let mut rec_rerank = 0.0;
        let mut rec_sel10 = 0.0;
        let mut rec_sel1 = 0.0;
        let mut total_cands = 0usize;
        let mut pruned_cands = 0usize;

        for q in &queries {
            let gt = oracle_top_k(&records, q, metric, None, 10);
            let bounded = reader.search_with_bounds(q, 10, None).unwrap();
            let raw_ids: Vec<String> = bounded.iter().take(10).map(|(id, _)| id.clone()).collect();
            rec_raw += recall_at_k(&gt, &raw_ids, 10);

            // Simulate online error-bound pruning rerank: skip exact f32 read when upper_bound < kth_exact!
            let mut exact_top: Vec<(String, f32)> = Vec::new();
            for (id, cand) in &bounded {
                total_cands += 1;
                if exact_top.len() >= 10 && cand.upper_bound < exact_top[9].1 {
                    pruned_cands += 1;
                    continue;
                }
                let exact = exact_score(q, vec_by_id[id.as_str()], metric);
                exact_top.push((id.clone(), exact));
                exact_top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                exact_top.truncate(10);
            }
            let rerank_ids: Vec<String> = exact_top.into_iter().map(|(id, _)| id).collect();
            rec_rerank += recall_at_k(&gt, &rerank_ids, 10);

            let gt10 = oracle_top_k(&records, q, metric, Some(&sel10), 10);
            let h10: Vec<String> = reader
                .search_with_bounds(q, 10, Some(&pred10))
                .unwrap()
                .into_iter()
                .take(10)
                .map(|(id, _)| id)
                .collect();
            rec_sel10 += recall_at_k(&gt10, &h10, 10);

            let gt1 = oracle_top_k(&records, q, metric, Some(&sel1), 10);
            let h1: Vec<String> = reader
                .search_with_bounds(q, 10, Some(&pred1))
                .unwrap()
                .into_iter()
                .take(10)
                .map(|(id, _)| id)
                .collect();
            rec_sel1 += recall_at_k(&gt1, &h1, 10);
        }

        let nq = queries.len() as f64;
        rec_raw /= nq;
        rec_rerank /= nq;
        rec_sel10 /= nq;
        rec_sel1 /= nq;
        let prune_ratio = pruned_cands as f64 / total_cands.max(1) as f64;
        eprintln!(
            "[IVF-RaBitQ-4b {metric:?}] build={build_ms:.1}ms size={:.2}MiB raw_R@10={rec_raw:.4} rerank_R@10={rec_rerank:.4} pruned={:.1}% sel10={rec_sel10:.3} sel1={rec_sel1:.3}",
            art.size_bytes as f64 / (1024.0 * 1024.0),
            prune_ratio * 100.0
        );

        assert!(
            rec_raw >= 0.91,
            "{metric:?} raw 4-bit RaBitQ R@10={rec_raw:.4} < 0.91"
        );
        assert!(
            rec_rerank >= 0.99,
            "{metric:?} error-bound rerank R@10={rec_rerank:.4} < 0.99"
        );
        assert!(
            prune_ratio >= 0.50,
            "{metric:?} expected error-bound pruning >= 50%, got {:.1}%",
            prune_ratio * 100.0
        );
        assert!(
            rec_sel10 >= 0.92,
            "{metric:?} 10%-filtered R@10={rec_sel10:.4} < 0.92"
        );
        assert!(
            rec_sel1 >= 0.92,
            "{metric:?} 1%-filtered R@10={rec_sel1:.4} < 0.92"
        );
    }

    // 2. Verify 1-bit ultra-compact mode (`ivf-rabitq-1bit-v1`, 32x compression) + rerank recall!
    {
        let backend1 = IvfRabitqVectorBackend::new_1bit();
        let dir = tempdir().unwrap();
        let path = dir.path().join("vec1.krbq");
        let art = backend1
            .build(&records, 512, DistanceMetric::Cosine, &path, &budget)
            .unwrap();
        let raw_f32_bytes = (records.len() * 512 * 4) as u64;
        assert!(
            art.size_bytes * 10 < raw_f32_bytes,
            "1-bit KRBQ should be > 10x smaller than raw f32 ({} vs {})",
            art.size_bytes,
            raw_f32_bytes
        );
        let reader = IvfRabitqVectorReader::open(&art.path, 0.18).unwrap();
        let mut rec_rerank = 0.0;
        for q in &queries {
            let gt = oracle_top_k(&records, q, DistanceMetric::Cosine, None, 10);
            let bounded = reader.search_with_bounds(q, 10, None).unwrap();
            let mut exact_top: Vec<(String, f32)> = bounded
                .iter()
                .take(80)
                .map(|(id, _)| {
                    (
                        id.clone(),
                        exact_score(q, vec_by_id[id.as_str()], DistanceMetric::Cosine),
                    )
                })
                .collect();
            exact_top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let ids: Vec<String> = exact_top.into_iter().take(10).map(|(id, _)| id).collect();
            rec_rerank += recall_at_k(&gt, &ids, 10);
        }
        rec_rerank /= queries.len() as f64;
        eprintln!(
            "[IVF-RaBitQ-1b Cosine] size={:.2}MiB ({:.1}x vs f32) top80_rerank_R@10={rec_rerank:.4}",
            art.size_bytes as f64 / (1024.0 * 1024.0),
            raw_f32_bytes as f64 / art.size_bytes as f64
        );
        assert!(
            rec_rerank >= 0.96,
            "1-bit RaBitQ rerank R@10={rec_rerank:.4} < 0.96"
        );
    }

    // 3. Real Bailian 1,000 x 1024d cached fixture verification (if present locally)!
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../data/embeddings_cache/bilingual_agent_1000_text-embedding-v4_1024d_v1.json.zst",
    );
    if fixture_path.exists() {
        let compressed = fs::read(&fixture_path).unwrap();
        let json_bytes = zstd::stream::decode_all(&compressed[..]).unwrap();
        let fixture: CachedEmbeddingFixture = serde_json::from_slice(&json_bytes).unwrap();
        let oracle_recs: Vec<VectorRecord> = fixture
            .doc_ids
            .iter()
            .zip(fixture.doc_vectors.iter())
            .map(|(id, v)| VectorRecord {
                doc_id: id.clone(),
                vector: v.clone(),
            })
            .collect();
        let b_map: HashMap<&str, &[f32]> = fixture
            .doc_ids
            .iter()
            .zip(fixture.doc_vectors.iter())
            .map(|(id, v)| (id.as_str(), v.as_slice()))
            .collect();

        let root = tempdir().unwrap();
        let store_dir = root.path().join("bailian_store");
        let open_eng = |cache_sub: &str| {
            let mut cfg = EngineConfig {
                storage: StorageConfig::Local {
                    local_root: store_dir.clone(),
                },
                default_vector_engine: "ivf-rabitq-v1".to_string(),
                ..Default::default()
            };
            cfg.cache.dir = root.path().join(cache_sub);
            cfg.compaction.gc_grace_period_secs = 0;
            KallimaEngine::open(cfg).unwrap()
        };

        let writer = open_eng("w");
        let docs: Vec<UpsertDoc> = fixture
            .doc_ids
            .iter()
            .zip(fixture.doc_vectors.iter())
            .map(|(id, v)| UpsertDoc {
                id: id.clone(),
                text: Some(format!("bailian doc {id}")),
                vector: Some(v.clone()),
                attributes: BTreeMap::new(),
                created_at_ms: None,
                ttl_secs: None,
                ..Default::default()
            })
            .collect();
        writer.upsert("bailian_rabitq", docs).await.unwrap();
        let rep = writer.compact("bailian_rabitq").await.unwrap();
        drop(writer);

        // Fresh cold engine using lazy partition Range + random-row docs_vec.bin Range rerank!
        let cold = open_eng("cold");
        let mut rec_on = 0.0;
        let mut max_err = 0.0f32;
        for q in &fixture.query_vectors {
            let gt = oracle_top_k(&oracle_recs, q, DistanceMetric::Cosine, None, 10);
            let resp = cold
                .query(
                    "bailian_rabitq",
                    QueryRequest {
                        vector: Some(q.clone()),
                        top_k: 10,
                        rerank_exact: true,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            for h in &resp.results {
                let exact = exact_score(q, b_map[h.id.as_str()], DistanceMetric::Cosine);
                let err = (h.vector_score.unwrap() - exact).abs();
                max_err = max_err.max(err);
                assert!(err < 1e-5, "Bailian exact row-range rerank err={err}");
            }
            let pred_ids: Vec<String> = resp.results.into_iter().map(|r| r.id).collect();
            rec_on += recall_at_k(&gt, &pred_ids, 10);
        }
        rec_on /= fixture.query_vectors.len() as f64;
        let dl = cold.metrics().storage.bytes_downloaded;
        eprintln!(
            "[RealBailian1024d ivf-rabitq-v1 ColdRange] seg={}KiB dl_50q={}KiB R@10={rec_on:.4} max_err={max_err:.2e}",
            rep.segment_size_bytes / 1024,
            dl / 1024
        );
        assert!(
            rec_on >= 0.99,
            "Real Bailian 1024d ivf-rabitq-v1 Recall@10={rec_on:.4} < 0.99"
        );
    }
}

#[tokio::test]
async fn test_ivf_rabitq_partition_range_cold_query_downloads_under_15_percent() {
    let root = tempdir().unwrap();
    let store_dir = root.path().join("store");
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let dim = 512usize;
    let total_docs = 10_000usize;

    let open_engine = |cache_sub: &str| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: store_dir.clone(),
            },
            default_vector_engine: "ivf-rabitq-v1".to_string(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        cfg.write.max_delta_bytes_per_ns = 128 * 1024 * 1024;
        cfg.write.max_total_delta_bytes = 256 * 1024 * 1024;
        cfg.compaction.gc_grace_period_secs = 0;
        let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
    };

    // 1. Build a 10k x 512d (> 20 MiB docs_vec.bin + ~2.7 MiB KRBQ vec.idx) `.kseg v2` segment!
    let (records, queries) = generate_clustered(total_docs, dim, 64, 8, 2026_1002);
    let vec_by_id: HashMap<String, Vec<f32>> = records
        .iter()
        .map(|r| (r.doc_id.clone(), r.vector.clone()))
        .collect();

    let writer = open_engine("writer");
    for chunk in records.chunks(2_000) {
        let batch: Vec<UpsertDoc> = chunk
            .iter()
            .enumerate()
            .map(|(off, r)| {
                let id_num: usize = r.doc_id[4..].parse().unwrap_or(off);
                let mut attrs = BTreeMap::new();
                attrs.insert("bucket".into(), AttrValue::I64((id_num % 100) as i64));
                attrs.insert(
                    "group".into(),
                    AttrValue::String(
                        if id_num.is_multiple_of(2) {
                            "even"
                        } else {
                            "odd"
                        }
                        .into(),
                    ),
                );
                UpsertDoc {
                    id: r.doc_id.clone(),
                    text: Some(format!("cluster document #{id_num} rabitq partition range")),
                    vector: Some(r.vector.clone()),
                    attributes: attrs,
                    created_at_ms: None,
                    ttl_secs: None,
                    ..Default::default()
                }
            })
            .collect();
        writer.upsert("big_rabitq", batch).await.unwrap();
    }
    let rep = writer.compact_full("big_rabitq").await.unwrap();
    assert!(rep.performed);
    let seg_size_bytes = rep.segment_size_bytes;
    assert!(
        seg_size_bytes > 20 * 1024 * 1024,
        "expected > 20 MiB .kseg v2 for 10k x 512d, got {seg_size_bytes} bytes"
    );

    let raw_storage = StorageClient::from_config(&StorageConfig::Local {
        local_root: store_dir.clone(),
    })
    .unwrap();
    let manifest = load_latest_manifest(&raw_storage, "big_rabitq")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let seg_id = manifest.segments[0].seg_id.clone();
    drop(writer);

    // 2. Cold Engine A: pure vector query with `rerank_exact = true`!
    let cold_a = open_engine("cold_a");
    let q0 = &queries[0];
    let gt0 = oracle_top_k(&records, q0, DistanceMetric::Cosine, None, 10);

    let resp = cold_a
        .query(
            "big_rabitq",
            QueryRequest {
                vector: Some(q0.clone()),
                top_k: 10,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(resp.results.len(), 10);

    let dl_a = cold_a.metrics().storage.bytes_downloaded;
    let ratio_a = (dl_a as f64) / (seg_size_bytes as f64);
    eprintln!(
        "[Cold PartitionRange 10k x 512d] seg={:.2}MiB downloaded={:.2}MiB ({:.2}%), range_gets={}",
        seg_size_bytes as f64 / (1024.0 * 1024.0),
        dl_a as f64 / (1024.0 * 1024.0),
        ratio_a * 100.0,
        cold_a.metrics().storage.range_gets
    );
    assert!(
        ratio_a < 0.15,
        "expected cold partition-range query to download < 15% of segment, got {:.2}% ({dl_a} / {seg_size_bytes})",
        ratio_a * 100.0
    );

    // Verify local cache materialized ONLY docs.kcol + vec_header.bin + probed partitions (NOT full vec.idx or docs_vec.bin!)
    let seg_dir_a = root
        .path()
        .join("cold_a")
        .join("ns")
        .join("big_rabitq")
        .join(format!("seg_{seg_id}"));
    assert!(seg_dir_a.join(DOCS_KCOL_FILE).exists());
    assert!(seg_dir_a.join(VEC_HEADER_CACHE_FILE).exists());
    assert!(seg_dir_a.join(PARTITIONS_CACHE_DIR).exists());
    assert!(
        !seg_dir_a.join(VEC_ARTIFACT_FILE).exists(),
        "full vec.idx must NOT be downloaded on cold partition range query"
    );
    assert!(
        !seg_dir_a.join(DOCS_VEC_FILE).exists(),
        "full docs_vec.bin must NOT be downloaded on cold partition range query"
    );

    // Verify bit-exact f32 scores and >= 0.99 Recall@10!
    let mut pred_ids = Vec::with_capacity(10);
    for h in &resp.results {
        let exact = exact_score(q0, &vec_by_id[&h.id], DistanceMetric::Cosine);
        let got = h.vector_score.unwrap();
        assert!(
            (got - exact).abs() < 1e-5,
            "doc={} exact={exact}, got={got}",
            h.id
        );
        pred_ids.push(h.id.clone());
    }
    let rec0 = recall_at_k(&gt0, &pred_ids, 10);
    assert!(
        rec0 >= 0.90,
        "single-query cold Recall@10={rec0:.3} too low"
    );

    // Verify average Recall@10 across all 8 queries >= 0.99 AND verify Warm cache hits reuse partitions!
    let mut rec_sum = rec0;
    for q in &queries[1..] {
        let gt = oracle_top_k(&records, q, DistanceMetric::Cosine, None, 10);
        let r = cold_a
            .query(
                "big_rabitq",
                QueryRequest {
                    vector: Some(q.clone()),
                    top_k: 10,
                    rerank_exact: true,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
        let ids: Vec<String> = r.results.into_iter().map(|d| d.id).collect();
        rec_sum += recall_at_k(&gt, &ids, 10);
    }
    let avg_rec = rec_sum / (queries.len() as f64);
    eprintln!("[Cold PartitionRange 10k x 512d] 8-query avg Recall@10 = {avg_rec:.4}");
    assert!(
        avg_rec >= 0.99,
        "10k x 512d cold partition-range avg Recall@10={avg_rec:.4} < 0.99"
    );

    // 3. Cold Engine B: ultra-selective filter (`bucket == 7` -> 100 docs <= 256) skips ALL partitions!
    let cold_b = open_engine("cold_b");
    let bucket7_set: HashSet<String> = (0..total_docs)
        .filter(|i| i % 100 == 7)
        .map(|i| format!("doc_{i:05}"))
        .collect();
    let gt_b7 = oracle_top_k(&records, q0, DistanceMetric::Cosine, Some(&bucket7_set), 10);
    let resp_b = cold_b
        .query(
            "big_rabitq",
            QueryRequest {
                vector: Some(q0.clone()),
                filter: Some(Filter::Eq {
                    field: "bucket".into(),
                    value: AttrValue::I64(7),
                }),
                top_k: 10,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let b_ids: Vec<String> = resp_b.results.iter().map(|d| d.id.clone()).collect();
    assert_eq!(recall_at_k(&gt_b7, &b_ids, 10), 1.0);
    let seg_dir_b = root
        .path()
        .join("cold_b")
        .join("ns")
        .join("big_rabitq")
        .join(format!("seg_{seg_id}"));
    assert!(
        !seg_dir_b.join(PARTITIONS_CACHE_DIR).exists(),
        "ultra-selective <= 256 filter must bypass ALL partition downloads"
    );
    let dl_b = cold_b.metrics().storage.bytes_downloaded;
    assert!(
        (dl_b as f64) / (seg_size_bytes as f64) < 0.08,
        "ultra-selective cold query downloaded too much: {dl_b} / {seg_size_bytes}"
    );

    // 4. Cold Engine C: hybrid query (`text + vector + rerank_exact = true`) ALSO uses lazy partition Range
    //    AND upgrades smoothly when `get(include_vectors=true)` or `patch` runs afterward!
    let cold_c = open_engine("cold_c");
    let resp_c = cold_c
        .query(
            "big_rabitq",
            QueryRequest {
                text: Some("rabitq partition range".into()),
                vector: Some(q0.clone()),
                top_k: 5,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(resp_c.results.len(), 5);
    let dl_c = cold_c.metrics().storage.bytes_downloaded;
    assert!(
        (dl_c as f64) / (seg_size_bytes as f64) < 0.15,
        "cold hybrid query must NOT fall back to full .kseg GET ({dl_c} / {seg_size_bytes})"
    );

    // Progressive upgrade on the same Hot instance: `patch` preserves lossless vector cleanly!
    cold_c
        .patch(
            "big_rabitq",
            vec![PatchDoc {
                id: "doc_00007".into(),
                text: None,
                set_attributes: BTreeMap::from([("patched".into(), AttrValue::Bool(true))]),
                unset_attributes: Vec::new(),
                ttl: kallima_core::types::PatchTtl::Keep,
                ..Default::default()
            }],
        )
        .await
        .unwrap();
    let got = cold_c
        .get(
            "big_rabitq",
            &["doc_00007".into()],
            true,
            ConsistencyLevel::Strong,
        )
        .await
        .unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(
        got[0].attributes.get("patched"),
        Some(&AttrValue::Bool(true))
    );
    assert_eq!(got[0].vector.as_ref().map(Vec::len), Some(dim));

    // 5. Sparse-vector namespace (50% docs lack vectors) verifies `docs_vec_slots.bin` mapping!
    let writer_sparse = open_engine("writer_sparse");
    let mut sparse_docs = Vec::with_capacity(400);
    for (i, rec) in records.iter().enumerate().take(400) {
        sparse_docs.push(UpsertDoc {
            id: format!("sp_{i:04}"),
            text: Some(format!("sparse doc {i}")),
            vector: if i.is_multiple_of(2) {
                Some(rec.vector.clone())
            } else {
                None
            },
            attributes: BTreeMap::new(),
            created_at_ms: None,
            ttl_secs: None,
            ..Default::default()
        });
    }
    writer_sparse
        .upsert("sparse_rabitq", sparse_docs)
        .await
        .unwrap();
    writer_sparse.compact("sparse_rabitq").await.unwrap();
    drop(writer_sparse);

    let cold_sparse = open_engine("cold_sparse");
    let sp_res = cold_sparse
        .query(
            "sparse_rabitq",
            QueryRequest {
                vector: Some(records[42].vector.clone()),
                top_k: 5,
                rerank_exact: true,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(sp_res.results[0].id, "sp_0042");
    assert!((sp_res.results[0].vector_score.unwrap() - 1.0).abs() < 1e-5);
}

#[test]
fn test_ivf_rabitq_streaming_out_of_core_build_bounded_memory() {
    let (records, _) = generate_clustered(5_000, 512, 48, 4, 2026_1003);

    for backend in [
        IvfRabitqVectorBackend::new_4bit(),
        IvfRabitqVectorBackend::new_1bit(),
    ] {
        let dir = tempdir().unwrap();
        let mem_path = dir.path().join("mem.krbq");
        let stream_path = dir.path().join("stream.krbq");

        let large_budget = BuildBudget {
            writer_memory_bytes: 256 * 1024 * 1024,
            num_threads: 1,
        };
        let tight_budget = BuildBudget {
            writer_memory_bytes: 512 * 1024, // 512 KiB forces multiple external disk spill flushes!
            num_threads: 1,
        };

        let art_mem = backend
            .build(
                &records,
                512,
                DistanceMetric::Cosine,
                &mem_path,
                &large_budget,
            )
            .unwrap();

        let factory = || -> kallima_core::error::Result<
            Box<dyn Iterator<Item = kallima_core::error::Result<VectorRecord>> + '_>,
        > { Ok(Box::new(records.iter().cloned().map(Ok))) };
        let art_stream = backend
            .build_streaming(
                records.len(),
                512,
                DistanceMetric::Cosine,
                &stream_path,
                &tight_budget,
                &factory,
            )
            .unwrap();

        assert_eq!(art_mem.doc_count, records.len());
        assert_eq!(art_stream.doc_count, records.len());
        assert_eq!(art_mem.size_bytes, art_stream.size_bytes);

        let bytes_mem = fs::read(&mem_path).unwrap();
        let bytes_stream = fs::read(&stream_path).unwrap();
        assert_eq!(
            bytes_mem,
            bytes_stream,
            "streaming out-of-core build ({}) must be bit-identical to in-memory build!",
            backend.engine_id()
        );

        // Verify zero leftover spill directories!
        let leftover_spills: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains("spill"))
            .collect();
        assert!(
            leftover_spills.is_empty(),
            "found leaked spill dirs: {leftover_spills:?}"
        );
    }
}

#[tokio::test]
async fn test_live_aliyun_oss_ivf_rabitq_partition_range_if_env_present() {
    let Some(storage_cfg) = StorageConfig::oss_from_env() else {
        eprintln!("Skipping live Aliyun OSS ivf-rabitq test (KALLIMA_OSS_BUCKET not set)");
        return;
    };

    let root = tempdir().unwrap();
    let ns = format!(
        "test_slice10_rabitq_{}",
        ulid::Ulid::new().to_string().to_lowercase()
    );

    let open_eng = |cache_sub: &str| {
        let mut cfg = EngineConfig {
            storage: storage_cfg.clone(),
            default_vector_engine: "ivf-rabitq-v1".to_string(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache_sub);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        cfg.write.max_delta_bytes_per_ns = 128 * 1024 * 1024;
        cfg.write.max_total_delta_bytes = 256 * 1024 * 1024;
        cfg.compaction.gc_grace_period_secs = 0;
        KallimaEngine::open(cfg).unwrap()
    };

    // Build a 1,500 x 1024d (~6.7 MiB) segment on real Aliyun OSS
    let (records, queries) = generate_clustered(1_500, 1024, 32, 4, 2026_1004);
    let vec_by_id: HashMap<&str, &[f32]> = records
        .iter()
        .map(|r| (r.doc_id.as_str(), r.vector.as_slice()))
        .collect();

    let writer = open_eng("oss_writer");
    let test_res = async {
        for chunk in records.chunks(500) {
            let docs: Vec<UpsertDoc> = chunk
                .iter()
                .map(|r| UpsertDoc {
                    id: r.doc_id.clone(),
                    text: Some(format!("aliyun oss rabitq doc {}", r.doc_id)),
                    vector: Some(r.vector.clone()),
                    attributes: BTreeMap::new(),
                    created_at_ms: None,
                    ttl_secs: None,
                 ..Default::default() })
                .collect();
            writer.upsert(&ns, docs).await?;
        }
        let rep = writer.compact_full(&ns).await?;
        let seg_size = rep.segment_size_bytes;

        // Fresh cold engine against live Aliyun OSS!
        let cold = open_eng("oss_cold");
        let q0 = &queries[0];
        let gt0 = oracle_top_k(&records, q0, DistanceMetric::Cosine, None, 10);
        let t0 = Instant::now();
        let resp = cold
            .query(
                &ns,
                QueryRequest {
                    vector: Some(q0.clone()),
                    top_k: 10,
                    rerank_exact: true,
                    ..QueryRequest::default()
                },
            )
            .await?;
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let dl = cold.metrics().storage.bytes_downloaded;
        let ratio = (dl as f64) / (seg_size as f64);

        let pred_ids: Vec<String> = resp.results.iter().map(|r| r.id.clone()).collect();
        let rec0 = recall_at_k(&gt0, &pred_ids, 10);
        for h in &resp.results {
            let exact = exact_score(q0, vec_by_id[h.id.as_str()], DistanceMetric::Cosine);
            let err = (h.vector_score.unwrap() - exact).abs();
            assert!(err < 1e-5, "live OSS exact f32 rerank err={err}");
        }
        eprintln!(
            "[LiveOSS ivf-rabitq-v1 1.5k x 1024d] seg={:.2}MiB downloaded={:.2}MiB ({:.2}%), range_gets={}, cold_ms={cold_ms:.1}ms, R@10={rec0:.3}",
            seg_size as f64 / (1024.0 * 1024.0),
            dl as f64 / (1024.0 * 1024.0),
            ratio * 100.0,
            cold.metrics().storage.range_gets
        );
        assert!(
            ratio < 0.25,
            "live OSS cold partition Range downloaded too much: {:.2}% ({dl} / {seg_size})",
            ratio * 100.0
        );
        assert!(rec0 >= 0.90, "live OSS cold Recall@10={rec0:.3}");

        // Verify fsck passes cleanly on Raw KRBQ + Raw docs_vec.bin .kseg v2!
        let fsck = cold
            .verify_namespace(&ns, kallima_core::governance::VerifyOptions::default())
            .await?;
        assert!(fsck.healthy, "fsck reported issues: {:?}", fsck.issues);
        Ok::<(), kallima_core::error::KallimaError>(())
    }
    .await;

    // Always delete temporary live OSS namespace regardless of assertion outcome!
    let _ = writer.delete_namespace(&ns).await;
    test_res.unwrap();
}

/// Exercise the real Range reader. The high-dimensional, single-branch
/// two-bit path has a fixed prefix even if estimates overlap heavily.
#[tokio::test]
async fn two_bit_primary_limits_row_fetches_and_keeps_exact_scores() -> kallima_core::Result<()> {
    let root = tempdir()?;
    let open = |cache: &str, engine: &str| -> kallima_core::Result<_> {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: root.path().join("store"),
            },
            default_vector_engine: engine.into(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        let storage = Arc::new(StorageClient::from_config(&cfg.storage)?);
        KallimaEngine::open_with(
            cfg,
            default_registry(),
            Arc::new(ManualClock::new(42)),
            storage,
        )
    };
    let (records, _) = generate_clustered(512, 1024, 16, 1, 80);
    let ns = "two-bit";
    let writer = open("writer", "ivf-rabitq-2bit-v1")?;
    writer
        .upsert(
            ns,
            records
                .iter()
                .map(|row| UpsertDoc {
                    id: row.doc_id.clone(),
                    vector: Some(row.vector.clone()),
                    ..Default::default()
                })
                .collect(),
        )
        .await?;
    assert!(writer.compact_full(ns).await?.performed);
    drop(writer);

    // Reader defaults must not override the persisted codec.
    let reader = open("reader", "ivf-rabitq-v1")?;
    let request = QueryRequest {
        vector: Some(records[0].vector.clone()),
        top_k: 10,
        rerank_exact: true,
        profile: true,
        ..Default::default()
    };
    let cold = reader.query(ns, request.clone()).await?;
    let profile = cold.profile.as_ref().unwrap();
    assert!(profile.partitions_fetched > 0 && profile.candidates_stage1 > 30);
    assert_eq!(profile.reranked_exact, 30);
    assert_eq!(cold.results.len(), 10);
    assert_eq!(cold.results[0].id, records[0].doc_id);
    assert!((cold.results[0].vector_score.unwrap() - 1.).abs() < 1e-5);
    let hot = reader.query(ns, request).await?;
    assert_eq!(hot.profile.as_ref().unwrap().partitions_fetched, 0);
    assert!(cold
        .results
        .iter()
        .zip(&hot.results)
        .all(|(a, b)| a.id == b.id && a.vector_score == b.vector_score));
    Ok(())
}

/// Reproduce the cache transition from the public SDK. The reference uses
/// pure ANN with exact reranking off, then independently rescores the first
/// 128 rows. RRF must see vector ranks 45 and 64 but not rank 65 for K=10.
#[tokio::test]
async fn hybrid_rrf_keeps_branch_tail_across_lossless_scan() -> kallima_core::Result<()> {
    use kallima_core::index::vector::ivf_rabitq::RabitqBits;
    use kallima_core::simd::cosine_unit_q_f32_bytes;
    use kallima_core::types::NamedVectorQuery;
    use kallima_core::{QueryResponse, ScanRequest};

    const NS: &str = "fusion";
    let (records, queries) = generate_clustered(1024, 64, 32, 2, 642_345);
    let q = &queries[0];
    let inv = norm_sq_f32(q).sqrt().recip();
    let unit: Vec<_> = q.iter().map(|v| v * inv).collect();

    for (id, backend) in [
        ("ivf-rabitq-v1", IvfRabitqVectorBackend::new_4bit()),
        (
            "ivf-rabitq-2bit-v1",
            IvfRabitqVectorBackend::new_2bit().with_hierarchical_threshold(0),
        ),
        (
            "ivf-rabitq-1bit-v1",
            IvfRabitqVectorBackend::new_1bit().with_hierarchical_threshold(0),
        ),
    ] {
        let root = tempdir()?;
        let backend = Arc::new(backend);
        let with_backend = |cache: &str,
                            backend: Arc<IvfRabitqVectorBackend>|
         -> kallima_core::Result<KallimaEngine> {
            let mut cfg = EngineConfig {
                storage: StorageConfig::Local {
                    local_root: root.path().join("store"),
                },
                default_vector_engine: id.into(),
                ..Default::default()
            };
            cfg.cache.dir = root.path().join(cache);
            cfg.compaction.wal_count_threshold = 0;
            cfg.compaction.wal_bytes_threshold = 0;
            let storage = Arc::new(StorageClient::from_config(&cfg.storage)?);
            let mut registry = default_registry();
            registry.register_vector(backend);
            KallimaEngine::open_with(
                cfg,
                registry,
                Arc::new(ManualClock::new(1_700_000_000_000)),
                storage,
            )
        };
        let open = |cache: &str| with_backend(cache, backend.clone());
        let writer = open("writer")?;
        writer
            .upsert(
                NS,
                records
                    .iter()
                    .enumerate()
                    .map(|(i, r)| UpsertDoc {
                        id: r.doc_id.clone(),
                        text: Some(r.doc_id.clone()),
                        vector: Some(r.vector.clone()),
                        named_vectors: BTreeMap::from([(
                            "title".into(),
                            records[records.len() - 1 - i].vector.clone(),
                        )]),
                        attributes: BTreeMap::from([(
                            "bucket".into(),
                            AttrValue::I64((i % 32) as i64),
                        )]),
                        ..Default::default()
                    })
                    .collect(),
            )
            .await?;
        assert!(writer.compact_full(NS).await?.performed);
        drop(writer);

        let single = QueryRequest {
            vector: Some(q.clone()),
            profile: true,
            ..Default::default()
        };
        let oracle = open("oracle")?;
        let approx = oracle
            .query(
                NS,
                QueryRequest {
                    top_k: 128,
                    rerank_exact: false,
                    ..single.clone()
                },
            )
            .await?;
        let reference = approx.profile.as_ref().unwrap();
        assert!(reference.partitions_probed > 0);
        assert_eq!(reference.reranked_exact, 0);
        assert_eq!(approx.results.len(), 128);
        let mut exact: Vec<_> = approx
            .results
            .iter()
            .map(|h| {
                let i: usize = h.id[4..].parse().unwrap();
                let raw: Vec<u8> = records[i]
                    .vector
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                (h.id.clone(), cosine_unit_q_f32_bytes(&unit, &raw))
            })
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let single_query = oracle.query(NS, single.clone()).await?;
        let profile = single_query.profile.unwrap();
        assert_eq!(profile.partitions_probed, reference.partitions_probed);
        assert!((1..=64).contains(&profile.reranked_exact));
        let assert_serial_fetch = |p: &kallima_core::observability::QueryProfile| {
            // A single segment's exact I/O, scoring and hydration are disjoint.
            assert!(p.fetch_phase_us >= p.rerank_io_us + p.rerank_cpu_us + p.doc_hydrate_us);
            assert!(p.total_us >= p.query_phase_us + p.fetch_phase_us);
        };
        assert_serial_fetch(&profile);

        let reader = open("reader")?;
        let mut cases = Vec::new();
        for rank in [45, 64, 65] {
            let (target, score) = &exact[rank - 1];
            let mut hybrid = QueryRequest {
                text: Some(target.clone()),
                ..single.clone()
            };
            hybrid.rrf.bm25_weight = 4.;
            let result = reader.query(NS, hybrid.clone()).await?;
            let profile = result.profile.as_ref().unwrap();
            assert_eq!(profile.partitions_probed, reference.partitions_probed);
            assert_eq!(
                (profile.candidates_stage1, profile.reranked_exact),
                (128, 128)
            );
            let anchor = result.results.iter().find(|h| h.id == *target).unwrap();
            assert!(anchor.bm25_score.is_some());
            assert_eq!(anchor.vector_score, (rank <= 64).then_some(*score));
            cases.push((hybrid, result));
        }
        let named = NamedVectorQuery::new("title", queries[1].clone());
        let selective = Filter::Eq {
            field: "bucket".into(),
            value: AttrValue::I64(0),
        };
        for request in [
            QueryRequest {
                vector: None,
                multi_vectors: vec![named.clone()],
                text: Some("doc_00015".into()),
                ..single.clone()
            },
            QueryRequest {
                multi_vectors: vec![named.clone()],
                ..single.clone()
            },
            QueryRequest {
                multi_vectors: vec![named.clone()],
                filter: Some(selective.clone()),
                ..single.clone()
            },
            QueryRequest {
                multi_vectors: vec![named.clone()],
                filter: Some(selective),
                rerank_exact: false,
                ..single.clone()
            },
            QueryRequest {
                multi_vectors: vec![named],
                filter: Some(Filter::Lt {
                    field: "bucket".into(),
                    value: AttrValue::I64(10),
                }),
                ..single.clone()
            },
        ] {
            let result = reader.query(NS, request.clone()).await?;
            let profile = result.profile.as_ref().unwrap();
            assert_eq!(result.results.len(), 10);
            if matches!(request.filter, Some(Filter::Eq { .. })) {
                assert!(result
                    .results
                    .iter()
                    .all(|h| h.attributes.get("bucket") == Some(&AttrValue::I64(0))));
                if request.rerank_exact {
                    assert_eq!(profile.partitions_probed, 0);
                    assert_eq!(profile.reranked_exact, 64);
                }
            }
            if !request.rerank_exact {
                assert_eq!(profile.reranked_exact, 0);
            }
            cases.push((request, result));
        }
        let signature = |resp: &QueryResponse| {
            resp.results
                .iter()
                .map(|h| {
                    (
                        h.id.clone(),
                        h.score.to_bits(),
                        h.vector_score.map(f32::to_bits),
                        h.bm25_score.map(f32::to_bits),
                    )
                })
                .collect::<Vec<_>>()
        };
        for (request, cold) in &cases {
            let repeat = reader.query(NS, request.clone()).await?;
            assert_eq!(signature(&repeat), signature(cold));
            assert_serial_fetch(cold.profile.as_ref().unwrap());
            assert_serial_fetch(repeat.profile.as_ref().unwrap());
        }
        let mut overlay_query = cases[0].0.clone();
        if id == "ivf-rabitq-v1" {
            let all = with_backend(
                "all-probes",
                Arc::new(IvfRabitqVectorBackend::new(RabitqBits::Bits4, 1.)),
            )?;
            let all_result = all.query(NS, overlay_query.clone()).await?;
            let p = all_result.profile.as_ref().unwrap();
            assert!(p.partitions_probed > reference.partitions_probed);
            assert_eq!(p.partitions_pruned, 0);
            assert_eq!(p.reranked_exact, 128);
            all.warm_namespace(NS, kallima_core::WarmMode::Full).await?;
            assert_eq!(
                signature(&all.query(NS, overlay_query.clone()).await?),
                signature(&all_result)
            );
        }
        let scan = reader
            .scan(
                NS,
                ScanRequest {
                    include_vectors: true,
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(scan.documents.len(), records.len());
        drop(scan);
        // Reading every lossless row must not promote a lazy ANN index.
        // Compare the same probe plan, scores and exact window after the scan.
        for (request, cold) in &cases {
            let after = reader.query(NS, request.clone()).await?;
            assert_eq!(signature(&after), signature(cold), "{id}");
            let p = after.profile.unwrap();
            let cp = cold.profile.as_ref().unwrap();
            assert_eq!(p.partitions_probed, cp.partitions_probed, "{id}");
            assert_eq!(
                (p.candidates_stage1, p.reranked_exact),
                (cp.candidates_stage1, cp.reranked_exact),
                "{id}"
            );
        }
        // Retain the independent full mmap comparison.
        reader
            .warm_namespace(NS, kallima_core::WarmMode::Full)
            .await?;
        for (request, cold) in cases {
            let full = reader.query(NS, request).await?;
            assert_eq!(signature(&full), signature(&cold), "{id}");
            let p = full.profile.unwrap();
            let cp = cold.profile.unwrap();
            assert_eq!(p.partitions_probed, 0);
            assert_eq!(
                (p.candidates_stage1, p.reranked_exact),
                (cp.candidates_stage1, cp.reranked_exact)
            );
        }

        // A WAL mask must still suppress the deleted hit without turning an
        // unrestricted query into a filtered ANN expansion on one path.
        let victim = exact[0].0.clone();
        overlay_query.text = Some(victim.clone());
        reader.delete(NS, vec![victim.clone()]).await?;
        let masked = open("masked")?.query(NS, overlay_query.clone()).await?;
        assert_eq!(
            masked.profile.as_ref().unwrap().partitions_probed,
            reference.partitions_probed
        );
        assert!(masked.results.iter().all(|h| h.id != victim));
        assert_eq!(
            signature(&reader.query(NS, overlay_query).await?),
            signature(&masked)
        );
    }
    Ok(())
}
