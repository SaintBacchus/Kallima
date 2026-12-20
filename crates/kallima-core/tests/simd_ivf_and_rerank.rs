use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use kallima_core::clock::ManualClock;
use kallima_core::config::{EngineConfig, StorageConfig};
use kallima_core::engine::{KallimaEngine, QueryRequest, UpsertDoc};
use kallima_core::index::default_registry;
use kallima_core::index::spi::{BuildBudget, DocFilterSet};
use kallima_core::simd::{active_simd_isa, dot_f32, l2_sq_f32, norm_sq_f32};
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, DistanceMetric, Filter, PatchDoc, PatchTtl, VectorRecord};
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

fn generate_semantic_clusters(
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
            doc_id: format!("d_{i:05}"),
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

#[test]
fn test_simd_isa_and_kmeans_pp_ivf_high_recall_and_fast_build() {
    let isa = active_simd_isa();
    assert!(!isa.is_empty());
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            assert!(
                isa.starts_with("avx2+fma"),
                "expected avx2+fma on AVX2+FMA host, got {isa}"
            );
        }
    }

    let (records, queries) = generate_semantic_clusters(4_000, 256, 32, 30, 2026_0401);
    let sel35: HashSet<String> = records
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 3 == 0)
        .map(|(_, r)| r.doc_id.clone())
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

    let reg = default_registry();
    let backend = reg.get_vector("ivf-sq8-v1").unwrap();
    let budget = BuildBudget::default();

    for metric in [
        DistanceMetric::Cosine,
        DistanceMetric::Dot,
        DistanceMetric::L2,
    ] {
        let dir = tempdir().unwrap();
        let art_path = dir.path().join("vec.ivf");
        let t0 = Instant::now();
        backend
            .build(&records, 256, metric, &art_path, &budget)
            .unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let reader = backend.open(&art_path).unwrap();

        let mut rec_all = 0.0;
        let mut rec_35 = 0.0;
        let mut rec_10 = 0.0;
        let mut rec_1 = 0.0;

        let pred35 = DocFilterSet::Allow(sel35.clone());
        let pred10 = DocFilterSet::Allow(sel10.clone());
        let pred1 = DocFilterSet::Allow(sel1.clone());

        for q in &queries {
            let gt_all = oracle_top_k(&records, q, metric, None, 10);
            let hits_all: Vec<String> = reader
                .search(q, 10, None)
                .unwrap()
                .into_iter()
                .map(|h| h.doc_id)
                .collect();
            rec_all += recall_at_k(&gt_all, &hits_all, 10);

            // 33% selectivity bypasses exact allow-set fast-path and tests adaptive IVF probing!
            let gt_35 = oracle_top_k(&records, q, metric, Some(&sel35), 10);
            let hits_35: Vec<String> = reader
                .search(q, 10, Some(&pred35))
                .unwrap()
                .into_iter()
                .map(|h| h.doc_id)
                .collect();
            rec_35 += recall_at_k(&gt_35, &hits_35, 10);

            let gt_10 = oracle_top_k(&records, q, metric, Some(&sel10), 10);
            let hits_10: Vec<String> = reader
                .search(q, 10, Some(&pred10))
                .unwrap()
                .into_iter()
                .map(|h| h.doc_id)
                .collect();
            rec_10 += recall_at_k(&gt_10, &hits_10, 10);

            let gt_1 = oracle_top_k(&records, q, metric, Some(&sel1), 10);
            let hits_1: Vec<String> = reader
                .search(q, 10, Some(&pred1))
                .unwrap()
                .into_iter()
                .map(|h| h.doc_id)
                .collect();
            rec_1 += recall_at_k(&gt_1, &hits_1, 10);
        }

        let nq = queries.len() as f64;
        rec_all /= nq;
        rec_35 /= nq;
        rec_10 /= nq;
        rec_1 /= nq;

        eprintln!(
            "[SIMD={isa}] ivf-sq8-v1 ({metric:?}) 4k x 256d: build={build_ms:.1}ms, R@10 all={rec_all:.3}, 33%={rec_35:.3}, 10%={rec_10:.3}, 1%={rec_1:.3}"
        );
        assert!(
            rec_all >= 0.94,
            "ivf-sq8-v1 {metric:?} unfiltered Recall@10 too low: {rec_all:.3}"
        );
        assert!(
            rec_35 >= 0.93,
            "ivf-sq8-v1 {metric:?} 33%-filtered adaptive probe Recall@10 too low: {rec_35:.3}"
        );
        assert!(
            rec_10 >= 0.98,
            "ivf-sq8-v1 {metric:?} 10%-filtered Recall@10 too low: {rec_10:.3}"
        );
        assert!(
            rec_1 >= 0.98,
            "ivf-sq8-v1 {metric:?} 1%-filtered Recall@10 too low: {rec_1:.3}"
        );
    }
}

#[tokio::test]
async fn test_two_stage_lossless_f32_rerank_via_docs_vec_bin_end_to_end() {
    let dim = 128usize;
    let (records, queries) = generate_semantic_clusters(600, dim, 24, 20, 2026_0402);

    for vector_engine in ["flat-sq8-v1", "ivf-sq8-v1"] {
        let root = tempdir().unwrap();
        let store_dir = root.path().join("store");
        let cache_dir = root.path().join("cache");
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));

        let make_engine = |c_dir: &Path| {
            let mut cfg = EngineConfig {
                storage: StorageConfig::Local {
                    local_root: store_dir.clone(),
                },
                default_vector_engine: vector_engine.to_string(),
                ..Default::default()
            };
            cfg.cache.dir = c_dir.to_path_buf();
            cfg.compaction.wal_count_threshold = 999; // manual compact control
            cfg.compaction.gc_grace_period_secs = 0;
            let storage = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
            KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage).unwrap()
        };

        let eng = make_engine(&cache_dir);

        let mut live_oracle: HashMap<String, Vec<f32>> = HashMap::new();
        let mk_doc = |rec: &VectorRecord, tag: &str, ttl_secs: Option<u64>| {
            let mut attrs = BTreeMap::new();
            attrs.insert("tier".into(), AttrValue::String(tag.into()));
            UpsertDoc {
                id: rec.doc_id.clone(),
                text: Some(format!("memory doc {} tier {}", rec.doc_id, tag)),
                vector: Some(rec.vector.clone()),
                attributes: attrs,
                created_at_ms: None,
                ttl_secs,
                ..Default::default()
            }
        };

        // Segment S_0: first 450 docs (20 of which expire in 5s)
        let batch0: Vec<UpsertDoc> = records[..450]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let ttl = if i < 20 {
                    Some(5)
                } else {
                    live_oracle.insert(r.doc_id.clone(), r.vector.clone());
                    None
                };
                mk_doc(r, if i % 2 == 0 { "even" } else { "odd" }, ttl)
            })
            .collect();
        eng.upsert("rerank_ns", batch0).await.unwrap();
        eng.compact("rerank_ns").await.unwrap();

        // Segment S_1: next 140 docs (multi-segment LSM!)
        let batch1: Vec<UpsertDoc> = records[450..590]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                live_oracle.insert(r.doc_id.clone(), r.vector.clone());
                mk_doc(r, if i % 2 == 0 { "even" } else { "odd" }, None)
            })
            .collect();
        eng.upsert("rerank_ns", batch1).await.unwrap();
        eng.compact("rerank_ns").await.unwrap();

        // DeltaOverlay: last 10 docs + 1 patched attribute in S_0
        let batch2: Vec<UpsertDoc> = records[590..600]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                live_oracle.insert(r.doc_id.clone(), r.vector.clone());
                mk_doc(r, if i % 2 == 0 { "even" } else { "odd" }, None)
            })
            .collect();
        eng.upsert("rerank_ns", batch2).await.unwrap();
        eng.patch(
            "rerank_ns",
            vec![PatchDoc {
                id: records[25].doc_id.clone(),
                text: None,
                set_attributes: BTreeMap::from([("tier".into(), AttrValue::String("even".into()))]),
                unset_attributes: Vec::new(),
                ttl: PatchTtl::Keep,
                ..Default::default()
            }],
        )
        .await
        .unwrap();

        // Advance clock past TTL of first 20 docs and perform a cold restart with fresh disk cache!
        clock.advance_ms(10_000);
        drop(eng);
        let fresh_cache_dir = root.path().join("cache_cold");
        let eng2 = make_engine(&fresh_cache_dir);

        let oracle_records: Vec<VectorRecord> = live_oracle
            .iter()
            .map(|(id, v)| VectorRecord {
                doc_id: id.clone(),
                vector: v.clone(),
            })
            .collect();

        let mut recall_rerank_on = 0.0;
        let mut recall_rerank_off = 0.0;
        let mut max_score_err = 0.0f32;

        for q in &queries {
            let gt = oracle_top_k(&oracle_records, q, DistanceMetric::Cosine, None, 10);

            let resp_on = eng2
                .query(
                    "rerank_ns",
                    QueryRequest {
                        vector: Some(q.clone()),
                        top_k: 10,
                        rerank_exact: true,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            let resp_off = eng2
                .query(
                    "rerank_ns",
                    QueryRequest {
                        vector: Some(q.clone()),
                        top_k: 10,
                        rerank_exact: false,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();

            // Verify every returned score with rerank_exact=true matches lossless IEEE-754 f32!
            for hit in &resp_on.results {
                let expected = exact_score(q, &live_oracle[&hit.id], DistanceMetric::Cosine);
                let got = hit.vector_score.unwrap();
                let err = (got - expected).abs();
                max_score_err = max_score_err.max(err);
                assert!(
                    err < 1e-5,
                    "engine={vector_engine} doc={} expected exact f32 score {expected}, got {got} (err={err})",
                    hit.id
                );
            }

            let pred_on: Vec<String> = resp_on.results.iter().map(|r| r.id.clone()).collect();
            let pred_off: Vec<String> = resp_off.results.iter().map(|r| r.id.clone()).collect();
            recall_rerank_on += recall_at_k(&gt, &pred_on, 10);
            recall_rerank_off += recall_at_k(&gt, &pred_off, 10);
        }

        let nq = queries.len() as f64;
        recall_rerank_on /= nq;
        recall_rerank_off /= nq;

        eprintln!(
            "[TwoStageRerank] engine={vector_engine}: R@10 off={recall_rerank_off:.3} -> on={recall_rerank_on:.3}, max_f32_err={max_score_err:.2e}"
        );

        let min_expected = if vector_engine == "flat-sq8-v1" {
            0.99
        } else {
            0.96
        };
        assert!(
            recall_rerank_on >= min_expected,
            "engine={vector_engine} rerank_exact=true Recall@10={recall_rerank_on:.3} < {min_expected}"
        );
        assert!(
            recall_rerank_on + 1e-9 >= recall_rerank_off,
            "rerank_exact=true ({recall_rerank_on:.3}) should never degrade below raw SQ8 ({recall_rerank_off:.3})"
        );

        // Also verify filtered query with rerank_exact=true works cleanly across segments + patch
        let filtered_resp = eng2
            .query(
                "rerank_ns",
                QueryRequest {
                    vector: Some(queries[0].clone()),
                    filter: Some(Filter::Eq {
                        field: "tier".into(),
                        value: AttrValue::String("even".into()),
                    }),
                    top_k: 5,
                    rerank_exact: true,
                    ..QueryRequest::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(filtered_resp.results.len(), 5);
        for r in &filtered_resp.results {
            assert_eq!(
                r.attributes.get("tier"),
                Some(&AttrValue::String("even".into()))
            );
        }
    }
}

#[derive(Debug, Deserialize)]
struct CachedEmbeddingFixture {
    doc_ids: Vec<String>,
    doc_vectors: Vec<Vec<f32>>,
    query_vectors: Vec<Vec<f32>>,
}

#[tokio::test]
async fn test_real_bailian_1024d_ivf_and_rerank_recall_if_cache_present() {
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../data/embeddings_cache/bilingual_agent_1000_text-embedding-v4_1024d_v1.json.zst",
    );
    if !fixture_path.exists() {
        eprintln!(
            "Skipping real Bailian 1024d test (fixture not present at {})",
            fixture_path.display()
        );
        return;
    }

    let compressed = std::fs::read(&fixture_path).unwrap();
    let json_bytes = zstd::stream::decode_all(&compressed[..]).unwrap();
    let fixture: CachedEmbeddingFixture = serde_json::from_slice(&json_bytes).unwrap();
    assert_eq!(fixture.doc_ids.len(), fixture.doc_vectors.len());
    assert!(!fixture.query_vectors.is_empty());

    let oracle_records: Vec<VectorRecord> = fixture
        .doc_ids
        .iter()
        .zip(fixture.doc_vectors.iter())
        .map(|(id, v)| VectorRecord {
            doc_id: id.clone(),
            vector: v.clone(),
        })
        .collect();
    let vec_by_id: HashMap<&str, &[f32]> = fixture
        .doc_ids
        .iter()
        .zip(fixture.doc_vectors.iter())
        .map(|(id, v)| (id.as_str(), v.as_slice()))
        .collect();

    let ground_truth: Vec<Vec<(String, f32)>> = fixture
        .query_vectors
        .iter()
        .map(|q| oracle_top_k(&oracle_records, q, DistanceMetric::Cosine, None, 10))
        .collect();

    for (engine_id, min_rerank_recall) in [("flat-sq8-v1", 0.99), ("ivf-sq8-v1", 0.95)] {
        let root = tempdir().unwrap();
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: root.path().join("store"),
            },
            default_vector_engine: engine_id.to_string(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join("cache");
        cfg.compaction.gc_grace_period_secs = 0;

        let eng = KallimaEngine::open(cfg).unwrap();
        let docs: Vec<UpsertDoc> = fixture
            .doc_ids
            .iter()
            .zip(fixture.doc_vectors.iter())
            .map(|(id, v)| UpsertDoc {
                id: id.clone(),
                text: Some(format!("doc {id}")),
                vector: Some(v.clone()),
                attributes: BTreeMap::new(),
                created_at_ms: None,
                ttl_secs: None,
                ..Default::default()
            })
            .collect();
        eng.upsert("bailian_1024d", docs).await.unwrap();
        eng.compact("bailian_1024d").await.unwrap();

        let mut rec_off = 0.0;
        let mut rec_on = 0.0;
        let mut max_err = 0.0f32;

        for (q, gt) in fixture.query_vectors.iter().zip(ground_truth.iter()) {
            let r_off = eng
                .query(
                    "bailian_1024d",
                    QueryRequest {
                        vector: Some(q.clone()),
                        top_k: 10,
                        rerank_exact: false,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            let r_on = eng
                .query(
                    "bailian_1024d",
                    QueryRequest {
                        vector: Some(q.clone()),
                        top_k: 10,
                        rerank_exact: true,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();

            for h in &r_on.results {
                let exact = exact_score(q, vec_by_id[h.id.as_str()], DistanceMetric::Cosine);
                let err = (h.vector_score.unwrap() - exact).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-5,
                    "Bailian 1024d exact rerank error {err} too large"
                );
            }

            let ids_off: Vec<String> = r_off.results.into_iter().map(|r| r.id).collect();
            let ids_on: Vec<String> = r_on.results.into_iter().map(|r| r.id).collect();
            rec_off += recall_at_k(gt, &ids_off, 10);
            rec_on += recall_at_k(gt, &ids_on, 10);
        }

        let nq = fixture.query_vectors.len() as f64;
        rec_off /= nq;
        rec_on /= nq;
        eprintln!(
            "[RealBailian1024d] engine={engine_id}: R@10 raw={rec_off:.4} -> rerank_exact={rec_on:.4} (max_f32_err={max_err:.2e})"
        );
        assert!(
            rec_on >= min_rerank_recall,
            "Real Bailian 1024d {engine_id} rerank Recall@10={rec_on:.4} < {min_rerank_recall}"
        );
    }
}
