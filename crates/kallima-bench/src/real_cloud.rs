use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use kallima_core::cache::CacheStatus;
use kallima_core::clock::SystemClock;
use kallima_core::index::default_registry;
use kallima_core::index::spi::{BuildBudget, VectorBackend};
use kallima_core::query::RrfConfig;
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, DistanceMetric, Filter, VectorRecord};
use kallima_core::{
    CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, KallimaEngine, KallimaError,
    QueryRequest, StorageConfig, UpsertDoc,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Barrier;
use ulid::Ulid;

use crate::dataset::Rng;
use crate::{exact_ground_truth, percentile, read_hwm_mib, recall_at_k, SEED};

const FIXTURE_VERSION: &str = "v1";
const EMBED_BATCH_SIZE: usize = 10; // Official Aliyun Bailian `text-embedding-v4` batch limit
const PRICE_RMB_PER_MILLION_TOKENS: f64 = 0.52; // Conservative Singapore rate ($0.07/1M ~ ¥0.51/1M)
const HARD_MAX_BUDGET_RMB: f64 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryGroup {
    CrossLingualSemantic,
    ExactIdentifier,
    BilingualHybrid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CorpusDocSpec {
    id: String,
    text: String,
    category: String,
    user_bucket: i64,
    importance: i64,
    verified: bool,
    ttl_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EvalQuerySpec {
    id: String,
    group: QueryGroup,
    query_text: String,
    relevant_ids: Vec<String>,
    filter_category: Option<String>,
    filter_min_importance: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedEmbeddingFixture {
    version: String,
    model: String,
    dim: usize,
    corpus_crc32: u32,
    total_api_tokens: u64,
    doc_ids: Vec<String>,
    doc_vectors: Vec<Vec<f32>>,
    query_ids: Vec<String>,
    query_vectors: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RealVectorQuantRow {
    pub engine_id: String,
    pub artifact_mib: f64,
    pub build_ms: f64,
    pub open_ms: f64,
    pub unfiltered_p99_ms: f64,
    pub recall10_unfiltered: f64,
    pub sel10_p99_ms: f64,
    pub recall10_sel10: f64,
    pub sel1_p99_ms: f64,
    pub recall10_sel1: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RelevanceRow {
    pub group_label: String,
    pub mode: String,
    pub queries: usize,
    pub hit_at_1: f64,
    pub mrr_at_10: f64,
    pub recall_at_10: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveOssBenchSection {
    pub storage_target: String,
    pub fixture_oss_key: String,
    pub ns1k_kseg_kib: f64,
    pub ns1k_compact_ms: f64,
    pub ns1k_sf64_lists: u64,
    pub ns1k_sf64_gets: u64,
    pub ns1k_sf64_p50_ms: f64,
    pub ns1k_sf64_p99_ms: f64,
    pub ns1k_warm_ms: f64,
    pub ns1k_hot_p50_ms: f64,
    pub ns1k_hot_p99_ms: f64,
    pub ns10k_kseg_mib: f64,
    pub ns10k_compact_ms: f64,
    pub ns10k_cold_wake_ms: f64,
    pub ns10k_warm_reopen_ms: f64,
    pub ns10k_hot_all_p50_ms: f64,
    pub ns10k_hot_all_p99_ms: f64,
    pub ns10k_hot_1pct_p50_ms: f64,
    pub ns10k_hot_1pct_p99_ms: f64,
    pub occ4_total_writes: usize,
    pub occ4_elapsed_ms: f64,
    pub occ4_http409_conflicts: u64,
    pub cleanup_verified_zero_leftovers: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RealCloudBenchReport {
    pub embedding_model: String,
    pub embedding_dim: usize,
    pub fixture_source: String,
    pub api_tokens_used_this_run: u64,
    pub estimated_cost_rmb_this_run: f64,
    pub quantization: Vec<RealVectorQuantRow>,
    pub relevance: Vec<RelevanceRow>,
    pub live_oss: Option<LiveOssBenchSection>,
    pub peak_rss_hwm_mib: f64,
}

#[derive(Serialize)]
struct OpenAiEmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
    encoding_format: &'a str,
}

#[derive(Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedData>,
    usage: Option<OpenAiEmbedUsage>,
}

#[derive(Deserialize)]
struct OpenAiEmbedData {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OpenAiEmbedUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
}

pub struct RealCloudOptions {
    pub config_path: Option<String>,
    pub embed_base_url: String,
    pub embed_model: String,
    pub embed_dim: usize,
    pub max_budget_rmb: f64,
    pub skip_live_oss: bool,
}

pub async fn run_real_cloud_suite(
    opts: RealCloudOptions,
) -> Result<RealCloudBenchReport, Box<dyn std::error::Error>> {
    let budget_cap_rmb = opts.max_budget_rmb.clamp(0.01, HARD_MAX_BUDGET_RMB);
    let (docs, queries) = build_bilingual_agent_corpus();
    let corpus_crc32 = compute_corpus_crc32(&docs, &queries);

    println!(
        "=== Kallima Suite 4: Real Embedding ({} {}d) + Live Cloud OSS Benchmark ===",
        opts.embed_model, opts.embed_dim
    );
    println!(
        "Corpus: {} bilingual Agent memories + {} ground-truth queries (CRC32: {:08x}) | Budget Cap: ¥{:.2}",
        docs.len(),
        queries.len(),
        corpus_crc32,
        budget_cap_rmb
    );

    // Resolve optional live OSS/S3 StorageConfig (from --config or KALLIMA_OSS_* env)
    let live_storage_cfg: Option<(StorageConfig, String)> = if opts.skip_live_oss {
        None
    } else if let Some(ref p) = opts.config_path {
        let cfg = EngineConfig::from_toml_file(Path::new(p))?;
        Some((cfg.storage, format!("config '{p}'")))
    } else if let Some(oss) = StorageConfig::oss_from_env() {
        let desc = match &oss {
            StorageConfig::Oss {
                bucket, endpoint, ..
            } => format!("oss://{bucket} @ {endpoint}"),
            _ => "oss".into(),
        };
        Some((oss, desc))
    } else {
        None
    };

    let live_storage_client = match &live_storage_cfg {
        Some((scfg, _)) => Some(Arc::new(StorageClient::from_config(scfg)?)),
        None => None,
    };

    // Two-tier fixture cache: Local disk -> Aliyun OSS `bench-fixtures/` -> Bailian API
    let safe_model = opts.embed_model.replace(['/', ':', ' '], "_");
    let fixture_name = format!(
        "bilingual_agent_{}_{}_{}d_{}.json.zst",
        docs.len(),
        safe_model,
        opts.embed_dim,
        FIXTURE_VERSION
    );
    let local_cache_path = PathBuf::from("data/embeddings_cache").join(&fixture_name);
    let oss_fixture_rel = format!("bench-fixtures/{fixture_name}");

    let (fixture, fixture_source, api_tokens_this_run) = load_or_generate_embeddings(
        &docs,
        &queries,
        corpus_crc32,
        &opts,
        budget_cap_rmb,
        &local_cache_path,
        live_storage_client.as_deref(),
        &oss_fixture_rel,
    )
    .await?;

    let cost_rmb_this_run =
        (api_tokens_this_run as f64) * PRICE_RMB_PER_MILLION_TOKENS / 1_000_000.0;
    println!(
        "Embedding Fixture Ready: source={} | dim={} | api_tokens_this_run={} (est. ¥{:.5})\n",
        fixture_source, fixture.dim, api_tokens_this_run, cost_rmb_this_run
    );

    // Suite 4A-1: Real Semantic Vector Quantization & Pre-Filter Accuracy (1,000 × 1024d vs exact f32 Oracle)
    let quant_rows = run_real_vector_quant_bench(&fixture)?;
    print_quant_table(&quant_rows, opts.embed_model.as_str(), fixture.dim);

    // Suite 4A-2: End-to-End Bilingual Retrieval Quality (BM25 vs Vector vs Hybrid RRF on 50 labeled queries)
    let rel_rows = run_retrieval_relevance_bench(&docs, &queries, &fixture).await?;
    println!();
    print_relevance_table(&rel_rows);

    // Suite 4B: Live Aliyun OSS (`oss://kallima-sg`) Scale, 64-Way Single-Flight, 10k Cold-Wake & OCC
    let live_oss = if let Some((scfg, desc)) = live_storage_cfg {
        println!();
        let section =
            run_live_oss_scale_bench(scfg, &desc, &oss_fixture_rel, &docs, &queries, &fixture)
                .await?;
        print_live_oss_table(&section);
        Some(section)
    } else {
        println!("\n[info] Live OSS storage not configured (set KALLIMA_OSS_* or --config to run Suite 4B).");
        None
    };

    let peak_rss_hwm_mib = read_hwm_mib();
    println!(
        "\nSuite 4 Peak Process RSS (VmHWM): {:.1} MiB",
        peak_rss_hwm_mib
    );

    Ok(RealCloudBenchReport {
        embedding_model: opts.embed_model,
        embedding_dim: fixture.dim,
        fixture_source,
        api_tokens_used_this_run: api_tokens_this_run,
        estimated_cost_rmb_this_run: cost_rmb_this_run,
        quantization: quant_rows,
        relevance: rel_rows,
        live_oss,
        peak_rss_hwm_mib,
    })
}

#[allow(clippy::too_many_arguments)]
async fn load_or_generate_embeddings(
    docs: &[CorpusDocSpec],
    queries: &[EvalQuerySpec],
    corpus_crc32: u32,
    opts: &RealCloudOptions,
    budget_cap_rmb: f64,
    local_cache_path: &Path,
    oss_store: Option<&StorageClient>,
    oss_fixture_rel: &str,
) -> Result<(CachedEmbeddingFixture, String, u64), Box<dyn std::error::Error>> {
    // 1. Local disk cache hit (0 network, 0 API cost)
    if local_cache_path.exists() {
        let compressed = fs::read(local_cache_path)?;
        if let Ok(raw) = zstd::decode_all(compressed.as_slice()) {
            if let Ok(fix) = serde_json::from_slice::<CachedEmbeddingFixture>(&raw) {
                if fix.corpus_crc32 == corpus_crc32
                    && fix.dim == opts.embed_dim
                    && fix.model == opts.embed_model
                    && fix.doc_vectors.len() == docs.len()
                    && fix.query_vectors.len() == queries.len()
                {
                    // Ensure OSS also has a copy if connected so home 2C2G machine can reuse it!
                    if let Some(store) = oss_store {
                        let key = store.key(oss_fixture_rel);
                        if !store.exists(&key).await.unwrap_or(true) {
                            let _ = store.put_overwrite(&key, Bytes::from(compressed)).await;
                        }
                    }
                    return Ok((
                        fix,
                        format!("local_cache ({})", local_cache_path.display()),
                        0,
                    ));
                }
            }
        }
    }

    // 2. Remote Aliyun OSS fixture cache hit (0 Bailian API cost, reusable across all machines!)
    if let Some(store) = oss_store {
        let key = store.key(oss_fixture_rel);
        if let Some(compressed) = store.get_bytes(&key).await? {
            if let Ok(raw) = zstd::decode_all(compressed.as_ref()) {
                if let Ok(fix) = serde_json::from_slice::<CachedEmbeddingFixture>(&raw) {
                    if fix.corpus_crc32 == corpus_crc32
                        && fix.dim == opts.embed_dim
                        && fix.model == opts.embed_model
                        && fix.doc_vectors.len() == docs.len()
                        && fix.query_vectors.len() == queries.len()
                    {
                        if let Some(parent) = local_cache_path.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        let _ = fs::write(local_cache_path, &compressed);
                        return Ok((fix, format!("oss_fixture_cache ({oss_fixture_rel})"), 0));
                    }
                }
            }
        }
    }

    // 3. Cache miss -> Strictly estimate cost & enforce budget cap before calling Bailian API!
    let api_key = std::env::var("DASHSCOPE_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
        .map_err(|_| "DASHSCOPE_API_KEY (or OPENAI_API_KEY) not set and no cached fixture found")?;

    let all_texts: Vec<String> = docs
        .iter()
        .map(|d| d.text.clone())
        .chain(queries.iter().map(|q| q.query_text.clone()))
        .collect();

    let est_tokens = estimate_tokens_conservative(&all_texts);
    let est_rmb = (est_tokens as f64) * PRICE_RMB_PER_MILLION_TOKENS / 1_000_000.0;
    println!(
        "[Cost Estimate] Calling {} ({}d) for {} texts (~{} est. tokens) -> est. ¥{:.4} (cap: ¥{:.2})",
        opts.embed_model,
        opts.embed_dim,
        all_texts.len(),
        est_tokens,
        est_rmb,
        budget_cap_rmb
    );
    if est_rmb > budget_cap_rmb {
        return Err(format!(
            "ABORTED: estimated embedding cost ¥{:.4} exceeds budget cap ¥{:.2}",
            est_rmb, budget_cap_rmb
        )
        .into());
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let url = format!("{}/embeddings", opts.embed_base_url.trim_end_matches('/'));

    let t_api = Instant::now();
    let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(all_texts.len());
    let mut actual_tokens: u64 = 0;

    for (batch_idx, chunk) in all_texts.chunks(EMBED_BATCH_SIZE).enumerate() {
        let req_body = OpenAiEmbedRequest {
            model: &opts.embed_model,
            input: chunk,
            dimensions: opts.embed_dim,
            encoding_format: "float",
        };

        let mut last_err = None;
        let mut resp_parsed = None;
        for attempt in 0..4u32 {
            let res = client
                .post(&url)
                .bearer_auth(&api_key)
                .json(&req_body)
                .send()
                .await;
            match res {
                Ok(r) if r.status().is_success() => {
                    let parsed: OpenAiEmbedResponse = r.json().await?;
                    resp_parsed = Some(parsed);
                    break;
                }
                Ok(r) => {
                    let status = r.status();
                    let body = r.text().await.unwrap_or_default();
                    last_err = Some(format!("HTTP {status}: {body}"));
                    if status.as_u16() == 429 || status.is_server_error() {
                        tokio::time::sleep(std::time::Duration::from_millis(
                            300 * (1u64 << attempt),
                        ))
                        .await;
                        continue;
                    }
                    break;
                }
                Err(e) => {
                    last_err = Some(e.to_string());
                    tokio::time::sleep(std::time::Duration::from_millis(250 * (1u64 << attempt)))
                        .await;
                }
            }
        }

        let mut parsed = resp_parsed.ok_or_else(|| {
            format!(
                "embedding API batch {} failed: {}",
                batch_idx,
                last_err.unwrap_or_default()
            )
        })?;
        if let Some(u) = parsed.usage {
            actual_tokens += u.total_tokens.max(u.prompt_tokens);
        }
        let spent_rmb = (actual_tokens as f64) * PRICE_RMB_PER_MILLION_TOKENS / 1_000_000.0;
        if spent_rmb > budget_cap_rmb {
            return Err(format!(
                "ABORTED mid-batch: actual cumulative cost ¥{:.4} exceeded cap ¥{:.2}",
                spent_rmb, budget_cap_rmb
            )
            .into());
        }

        parsed.data.sort_by_key(|d| d.index);
        for item in parsed.data {
            let mut v = item.embedding;
            normalize(&mut v);
            all_vectors.push(v);
        }
        if (batch_idx + 1) % 25 == 0 || (batch_idx + 1) * EMBED_BATCH_SIZE >= all_texts.len() {
            println!(
                "  Embedded {}/{} texts ({:.1}s, {} tokens, ~¥{:.4})",
                all_vectors.len(),
                all_texts.len(),
                t_api.elapsed().as_secs_f64(),
                actual_tokens,
                spent_rmb
            );
        }
    }

    let query_vectors = all_vectors.split_off(docs.len());
    let doc_vectors = all_vectors;

    let fixture = CachedEmbeddingFixture {
        version: FIXTURE_VERSION.into(),
        model: opts.embed_model.clone(),
        dim: opts.embed_dim,
        corpus_crc32,
        total_api_tokens: actual_tokens,
        doc_ids: docs.iter().map(|d| d.id.clone()).collect(),
        doc_vectors,
        query_ids: queries.iter().map(|q| q.id.clone()).collect(),
        query_vectors,
    };

    let json_bytes = serde_json::to_vec(&fixture)?;
    let compressed = zstd::encode_all(json_bytes.as_slice(), 3)?;

    // Persist locally
    if let Some(parent) = local_cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(local_cache_path, &compressed)?;

    // Upload reusable fixture to Aliyun OSS (`bench-fixtures/...`) so all future runs & home 2C2G reuse it!
    let mut source_desc = format!(
        "bailian_api_live (saved local {:.2} MiB)",
        compressed.len() as f64 / (1024.0 * 1024.0)
    );
    if let Some(store) = oss_store {
        let key = store.key(oss_fixture_rel);
        store
            .put_overwrite(&key, Bytes::from(compressed.clone()))
            .await?;
        source_desc = format!(
            "bailian_api_live -> cached local + OSS '{oss_fixture_rel}' ({:.2} MiB zstd)",
            compressed.len() as f64 / (1024.0 * 1024.0)
        );
    }

    Ok((fixture, source_desc, actual_tokens))
}

fn estimate_tokens_conservative(texts: &[String]) -> u64 {
    let mut tokens = 0.0f64;
    for t in texts {
        for ch in t.chars() {
            if ch.is_ascii() {
                tokens += 0.35;
            } else {
                // CJK characters average ~1.1–1.5 tokens in Qwen tokenizer
                tokens += 1.5;
            }
        }
    }
    tokens.ceil() as u64
}

fn run_real_vector_quant_bench(
    fixture: &CachedEmbeddingFixture,
) -> Result<Vec<RealVectorQuantRow>, Box<dyn std::error::Error>> {
    let registry = default_registry();
    let budget = BuildBudget::default();
    let records: Vec<VectorRecord> = fixture
        .doc_ids
        .iter()
        .zip(fixture.doc_vectors.iter())
        .map(|(id, v)| VectorRecord {
            doc_id: id.clone(),
            vector: v.clone(),
        })
        .collect();

    let sel10: HashSet<String> = fixture
        .doc_ids
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 10 == 0)
        .map(|(_, id)| id.clone())
        .collect();
    let sel1: HashSet<String> = fixture
        .doc_ids
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 100 == 0)
        .map(|(_, id)| id.clone())
        .collect();

    let gt_all = exact_ground_truth(&records, &fixture.query_vectors, None, 10);
    let gt_sel10 = exact_ground_truth(&records, &fixture.query_vectors, Some(&sel10), 10);
    let gt_sel1 = exact_ground_truth(&records, &fixture.query_vectors, Some(&sel1), 10);

    let mut rows = Vec::new();
    for engine_id in registry.vector_ids() {
        let backend = registry.get_vector(engine_id)?;
        rows.push(bench_one_vector_backend(
            backend.as_ref(),
            &records,
            fixture.dim,
            &fixture.query_vectors,
            &sel10,
            &sel1,
            &gt_all,
            &gt_sel10,
            &gt_sel1,
            &budget,
        )?);
    }
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn bench_one_vector_backend(
    backend: &dyn VectorBackend,
    records: &[VectorRecord],
    dim: usize,
    queries: &[Vec<f32>],
    sel10: &HashSet<String>,
    sel1: &HashSet<String>,
    gt_all: &[HashSet<String>],
    gt_sel10: &[HashSet<String>],
    gt_sel1: &[HashSet<String>],
    budget: &BuildBudget,
) -> Result<RealVectorQuantRow, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let art_path = dir.path().join("vec.bin");
    let t0 = Instant::now();
    let art = backend.build(records, dim, DistanceMetric::Cosine, &art_path, budget)?;
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_open = Instant::now();
    let reader = backend.open(&art.path)?;
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let _ = reader.search(&queries[0], 10, None)?;

    let mut lat_all = Vec::with_capacity(queries.len());
    let mut rec_all = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let hits = reader.search(q, 10, None)?;
        lat_all.push(t.elapsed().as_secs_f64() * 1000.0);
        rec_all += recall_at_k(&hits, &gt_all[qi], 10);
    }

    let mut lat_10 = Vec::with_capacity(queries.len());
    let mut rec_10 = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let hits = reader.search(q, 10, Some(sel10))?;
        lat_10.push(t.elapsed().as_secs_f64() * 1000.0);
        rec_10 += recall_at_k(&hits, &gt_sel10[qi], 10);
    }

    let mut lat_1 = Vec::with_capacity(queries.len());
    let mut rec_1 = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let hits = reader.search(q, 10, Some(sel1))?;
        lat_1.push(t.elapsed().as_secs_f64() * 1000.0);
        rec_1 += recall_at_k(&hits, &gt_sel1[qi], 10);
    }

    let qn = queries.len() as f64;
    Ok(RealVectorQuantRow {
        engine_id: backend.engine_id().to_string(),
        artifact_mib: art.size_bytes as f64 / (1024.0 * 1024.0),
        build_ms,
        open_ms,
        unfiltered_p99_ms: percentile(&mut lat_all, 99.0),
        recall10_unfiltered: rec_all / qn,
        sel10_p99_ms: percentile(&mut lat_10, 99.0),
        recall10_sel10: rec_10 / qn,
        sel1_p99_ms: percentile(&mut lat_1, 99.0),
        recall10_sel1: rec_1 / qn,
    })
}

async fn run_retrieval_relevance_bench(
    docs: &[CorpusDocSpec],
    queries: &[EvalQuerySpec],
    fixture: &CachedEmbeddingFixture,
) -> Result<Vec<RelevanceRow>, Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: tmp.path().join("obj"),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache"),
            max_disk_bytes: 256 * 1024 * 1024,
            max_hot_namespaces: 16,
            idle_unload_secs: 60,
            eventual_window_ms: 60_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        ..EngineConfig::default()
    };
    let engine = KallimaEngine::open(cfg)?;
    let upserts = to_upsert_docs(docs, &fixture.doc_vectors);
    engine.upsert("eval_ns", upserts).await?;
    engine.compact("eval_ns").await?;

    let groups: &[(&str, Option<QueryGroup>)] = &[
        (
            "A. Cross-Lingual / Paraphrase (15q)",
            Some(QueryGroup::CrossLingualSemantic),
        ),
        (
            "B. Exact Code / Ticket IDs (15q)",
            Some(QueryGroup::ExactIdentifier),
        ),
        (
            "C. Bilingual Hybrid + Filter (20q)",
            Some(QueryGroup::BilingualHybrid),
        ),
        ("ALL 50 Ground-Truth Queries", None),
    ];

    let modes: &[(&str, bool, bool)] = &[
        ("BM25 Only (tantivy-split-v1)", true, false),
        ("Vector Only (flat-sq8-v1 1024d)", false, true),
        ("Hybrid RRF (BM25 + Vector)", true, true),
    ];

    let mut rows = Vec::new();
    for &(g_label, g_filter) in groups {
        for &(m_label, use_text, use_vec) in modes {
            let mut count = 0usize;
            let mut hit1_sum = 0.0f64;
            let mut mrr_sum = 0.0f64;
            let mut rec_sum = 0.0f64;

            for (qi, qspec) in queries.iter().enumerate() {
                if g_filter.is_some_and(|g| g != qspec.group) {
                    continue;
                }
                count += 1;
                let filter = build_query_filter(qspec);
                let resp = engine
                    .query(
                        "eval_ns",
                        QueryRequest {
                            text: if use_text {
                                Some(qspec.query_text.clone())
                            } else {
                                None
                            },
                            vector: if use_vec {
                                Some(fixture.query_vectors[qi].clone())
                            } else {
                                None
                            },
                            top_k: 10,
                            filter,
                            rrf: RrfConfig::default(),
                            time_decay: None,
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                            rerank_exact: true,
                            fulltext_options: Default::default(),
                            as_of: None,
                            ..QueryRequest::default()
                        },
                    )
                    .await?;

                let rel_set: HashSet<&str> =
                    qspec.relevant_ids.iter().map(String::as_str).collect();
                if let Some(first) = resp.results.first() {
                    if rel_set.contains(first.id.as_str()) {
                        hit1_sum += 1.0;
                    }
                }
                if let Some(pos) = resp
                    .results
                    .iter()
                    .position(|r| rel_set.contains(r.id.as_str()))
                {
                    mrr_sum += 1.0 / ((pos + 1) as f64);
                }
                let matched = resp
                    .results
                    .iter()
                    .filter(|r| rel_set.contains(r.id.as_str()))
                    .count();
                rec_sum += matched as f64 / rel_set.len().max(1) as f64;
            }

            let denom = count.max(1) as f64;
            rows.push(RelevanceRow {
                group_label: g_label.into(),
                mode: m_label.into(),
                queries: count,
                hit_at_1: hit1_sum / denom,
                mrr_at_10: mrr_sum / denom,
                recall_at_10: rec_sum / denom,
            });
        }
    }
    Ok(rows)
}

async fn run_live_oss_scale_bench(
    storage_cfg: StorageConfig,
    storage_desc: &str,
    oss_fixture_rel: &str,
    docs: &[CorpusDocSpec],
    queries: &[EvalQuerySpec],
    fixture: &CachedEmbeddingFixture,
) -> Result<LiveOssBenchSection, Box<dyn std::error::Error>> {
    println!("=== Suite 4B: Live Aliyun OSS Scale, Cold-Wake & Single-Flight ({storage_desc}) ===");
    let tmp = tempfile::tempdir()?;
    let run_tag = Ulid::new().to_string().to_ascii_lowercase();
    let ns_1k = format!("bench_cloud_1k_{run_tag}");
    let ns_10k = format!("bench_cloud_10k_{run_tag}");
    let ns_occ = format!("bench_cloud_occ_{run_tag}");

    let make_cfg = |sub: &str| EngineConfig {
        storage: storage_cfg.clone(),
        cache: CacheConfig {
            dir: tmp.path().join(sub),
            max_disk_bytes: 512 * 1024 * 1024,
            max_hot_namespaces: 32,
            idle_unload_secs: 60,
            eventual_window_ms: 10_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        ..EngineConfig::default()
    };

    // 1. 1,000-doc × 1024d real namespace -> Compact -> 64-Way Single-Flight Cold Wake on live OSS
    let writer_1k = KallimaEngine::open(make_cfg("w_1k"))?;
    let upserts_1k = to_upsert_docs(docs, &fixture.doc_vectors);
    writer_1k.upsert(&ns_1k, upserts_1k).await?;
    let t_c1k = Instant::now();
    let rep_1k = writer_1k.compact(&ns_1k).await?;
    let ns1k_compact_ms = t_c1k.elapsed().as_secs_f64() * 1000.0;
    let ns1k_kseg_kib = rep_1k.segment_size_bytes as f64 / 1024.0;
    drop(writer_1k);

    let sf_cfg = make_cfg("sf_1k");
    let sf_store = Arc::new(StorageClient::from_config(&sf_cfg.storage)?);
    let sf_eng = KallimaEngine::open_with(
        sf_cfg,
        default_registry(),
        Arc::new(SystemClock),
        sf_store.clone(),
    )?;

    let q0_text = queries[0].query_text.clone();
    let q0_vec = fixture.query_vectors[0].clone();
    let barrier = Arc::new(Barrier::new(64));
    let mut sf_handles = Vec::with_capacity(64);
    for _ in 0..64 {
        let b = barrier.clone();
        let eng = sf_eng.clone();
        let ns_c = ns_1k.clone();
        let qt = q0_text.clone();
        let qv = q0_vec.clone();
        sf_handles.push(tokio::spawn(async move {
            b.wait().await;
            let t0 = Instant::now();
            let r = eng
                .query(
                    &ns_c,
                    QueryRequest {
                        text: Some(qt),
                        vector: Some(qv),
                        top_k: 10,
                        consistency: ConsistencyLevel::Eventual,
                        ..QueryRequest::default()
                    },
                )
                .await?;
            Ok::<(f64, usize), KallimaError>((t0.elapsed().as_secs_f64() * 1000.0, r.results.len()))
        }));
    }
    let mut sf_lat = Vec::with_capacity(64);
    for h in sf_handles {
        let (ms, hits) = h.await??;
        assert!(hits > 0);
        sf_lat.push(ms);
    }
    let sf_m = sf_store.metrics();

    // Warm reopen on 1k namespace
    sf_eng.unload_all_hot_namespaces();
    let t_w1k = Instant::now();
    let warm_1k = sf_eng
        .query(
            &ns_1k,
            QueryRequest {
                text: Some(q0_text.clone()),
                vector: Some(q0_vec.clone()),
                top_k: 10,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await?;
    let ns1k_warm_ms = t_w1k.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm_1k.cache_status, CacheStatus::Warm);

    // Hot 1k hybrid queries (20 runs)
    let mut hot1k_lat = Vec::with_capacity(20);
    for i in 0..20 {
        let q = &queries[i % queries.len()];
        let qv = fixture.query_vectors[i % queries.len()].clone();
        let th = Instant::now();
        let hr = sf_eng
            .query(
                &ns_1k,
                QueryRequest {
                    text: Some(q.query_text.clone()),
                    vector: Some(qv),
                    top_k: 10,
                    consistency: ConsistencyLevel::Eventual,
                    ..QueryRequest::default()
                },
            )
            .await?;
        hot1k_lat.push(th.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(hr.cache_status, CacheStatus::Hot);
    }

    // 2. 10,000-doc × 1024d real namespace on live OSS (tiled from cached real embeddings -> 0 extra API calls!)
    let writer_10k = KallimaEngine::open(make_cfg("w_10k"))?;
    let mut rng = Rng::new(SEED ^ 0x55AA_1024);
    for shard in 0..10usize {
        let mut batch = Vec::with_capacity(docs.len());
        for (i, d) in docs.iter().enumerate() {
            let mut v = fixture.doc_vectors[i].clone();
            if shard > 0 {
                for x in &mut v {
                    *x += 0.005 * (rng.next_f32() * 2.0 - 1.0);
                }
                normalize(&mut v);
            }
            let global_idx = shard * docs.len() + i;
            batch.push(UpsertDoc {
                id: format!("s{shard}_{}", d.id),
                text: Some(d.text.clone()),
                vector: Some(v),
                attributes: BTreeMap::from([
                    ("category".into(), AttrValue::String(d.category.clone())),
                    (
                        "user_bucket".into(),
                        AttrValue::I64((global_idx % 100) as i64),
                    ),
                    ("importance".into(), AttrValue::I64(d.importance)),
                    ("verified".into(), AttrValue::Bool(d.verified)),
                ]),
                ttl_secs: d.ttl_secs,
                created_at_ms: None,
                ..Default::default()
            });
        }
        writer_10k.upsert(&ns_10k, batch).await?;
    }
    let t_c10k = Instant::now();
    let rep_10k = writer_10k.compact(&ns_10k).await?;
    let ns10k_compact_ms = t_c10k.elapsed().as_secs_f64() * 1000.0;
    let ns10k_kseg_mib = rep_10k.segment_size_bytes as f64 / (1024.0 * 1024.0);
    assert_eq!(rep_10k.live_docs, 10_000);
    drop(writer_10k);

    // Cold wake 10k×1024d from real Singapore OSS
    let reader_10k = KallimaEngine::open(make_cfg("r_10k"))?;
    let t_cold10k = Instant::now();
    let cold_10k = reader_10k
        .query(
            &ns_10k,
            QueryRequest {
                text: Some(q0_text.clone()),
                vector: Some(q0_vec.clone()),
                top_k: 10,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await?;
    let ns10k_cold_wake_ms = t_cold10k.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold_10k.cache_status, CacheStatus::Cold);
    assert_eq!(cold_10k.results.len(), 10);

    // Warm reopen 10k×1024d
    reader_10k.unload_all_hot_namespaces();
    let t_warm10k = Instant::now();
    let warm_10k = reader_10k
        .query(
            &ns_10k,
            QueryRequest {
                text: Some(q0_text.clone()),
                vector: Some(q0_vec.clone()),
                top_k: 10,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await?;
    let ns10k_warm_reopen_ms = t_warm10k.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm_10k.cache_status, CacheStatus::Warm);

    // Hot 10k×1024d Unfiltered & 1% Pre-Filtered hybrid queries
    let mut hot10k_all = Vec::with_capacity(20);
    let mut hot10k_1pct = Vec::with_capacity(20);
    let filter_1pct = Filter::Eq {
        field: "user_bucket".into(),
        value: AttrValue::I64(7),
    };
    for i in 0..20 {
        let q = &queries[i % queries.len()];
        let qv = fixture.query_vectors[i % queries.len()].clone();

        let t_a = Instant::now();
        let _ = reader_10k
            .query(
                &ns_10k,
                QueryRequest {
                    text: Some(q.query_text.clone()),
                    vector: Some(qv.clone()),
                    top_k: 10,
                    consistency: ConsistencyLevel::Eventual,
                    ..QueryRequest::default()
                },
            )
            .await?;
        hot10k_all.push(t_a.elapsed().as_secs_f64() * 1000.0);

        let t_f = Instant::now();
        let _ = reader_10k
            .query(
                &ns_10k,
                QueryRequest {
                    text: Some(q.query_text.clone()),
                    vector: Some(qv),
                    top_k: 10,
                    filter: Some(filter_1pct.clone()),
                    consistency: ConsistencyLevel::Eventual,
                    ..QueryRequest::default()
                },
            )
            .await?;
        hot10k_1pct.push(t_f.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. 4-Instance Concurrent Multi-Writer OCC Contention (40 WAL commits) on live OSS
    let t_occ = Instant::now();
    let mut occ_tasks = Vec::new();
    for (w, v_src) in fixture.doc_vectors.iter().enumerate().take(4) {
        let eng = KallimaEngine::open(make_cfg(&format!("occ_w{w}")))?;
        let ns_c = ns_occ.clone();
        let v_ref = v_src.clone();
        occ_tasks.push(tokio::spawn(async move {
            for i in 0..10usize {
                eng.upsert(
                    &ns_c,
                    vec![UpsertDoc {
                        id: format!("occ_{w}_{i}"),
                        text: Some(format!("live oss occ stress worker {w} item {i}")),
                        vector: Some(v_ref.clone()),
                        attributes: BTreeMap::new(),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await?;
            }
            Ok::<u64, KallimaError>(eng.metrics().storage.conditional_conflicts)
        }));
    }
    let mut occ4_http409_conflicts = 0u64;
    for t in occ_tasks {
        occ4_http409_conflicts += t.await??;
    }
    let occ4_elapsed_ms = t_occ.elapsed().as_secs_f64() * 1000.0;

    let occ_check = KallimaEngine::open(make_cfg("occ_verify"))?;
    let occ_q = occ_check
        .query(
            &ns_occ,
            QueryRequest {
                top_k: 100,
                ..QueryRequest::default()
            },
        )
        .await?;
    assert_eq!(occ_q.results.len(), 40, "OCC lost writes on live OSS!");

    // 4. Clean up all 3 ephemeral namespaces (preserving reusable `bench-fixtures/...`!)
    sf_eng.delete_namespace(&ns_1k).await?;
    reader_10k.delete_namespace(&ns_10k).await?;
    occ_check.delete_namespace(&ns_occ).await?;

    let raw_store = StorageClient::from_config(&storage_cfg)?;
    let mut zero_leftovers = true;
    for ns in [&ns_1k, &ns_10k, &ns_occ] {
        let keys = raw_store.list_prefix(&raw_store.ns_prefix(ns)).await?;
        if keys.len() != 1
            || !keys[0]
                .as_ref()
                .starts_with(&format!("{}/incarnations/", raw_store.ns_prefix(ns)))
        {
            zero_leftovers = false;
        }
    }

    Ok(LiveOssBenchSection {
        storage_target: storage_desc.to_string(),
        fixture_oss_key: oss_fixture_rel.to_string(),
        ns1k_kseg_kib,
        ns1k_compact_ms,
        ns1k_sf64_lists: sf_m.lists,
        ns1k_sf64_gets: sf_m.gets,
        ns1k_sf64_p50_ms: percentile(&mut sf_lat, 50.0),
        ns1k_sf64_p99_ms: percentile(&mut sf_lat, 99.0),
        ns1k_warm_ms,
        ns1k_hot_p50_ms: percentile(&mut hot1k_lat, 50.0),
        ns1k_hot_p99_ms: percentile(&mut hot1k_lat, 99.0),
        ns10k_kseg_mib,
        ns10k_compact_ms,
        ns10k_cold_wake_ms,
        ns10k_warm_reopen_ms,
        ns10k_hot_all_p50_ms: percentile(&mut hot10k_all, 50.0),
        ns10k_hot_all_p99_ms: percentile(&mut hot10k_all, 99.0),
        ns10k_hot_1pct_p50_ms: percentile(&mut hot10k_1pct, 50.0),
        ns10k_hot_1pct_p99_ms: percentile(&mut hot10k_1pct, 99.0),
        occ4_total_writes: 40,
        occ4_elapsed_ms,
        occ4_http409_conflicts,
        cleanup_verified_zero_leftovers: zero_leftovers,
    })
}

fn to_upsert_docs(docs: &[CorpusDocSpec], vectors: &[Vec<f32>]) -> Vec<UpsertDoc> {
    docs.iter()
        .zip(vectors.iter())
        .map(|(d, v)| UpsertDoc {
            id: d.id.clone(),
            text: Some(d.text.clone()),
            vector: Some(v.clone()),
            attributes: BTreeMap::from([
                ("category".into(), AttrValue::String(d.category.clone())),
                ("user_bucket".into(), AttrValue::I64(d.user_bucket)),
                ("importance".into(), AttrValue::I64(d.importance)),
                ("verified".into(), AttrValue::Bool(d.verified)),
            ]),
            ttl_secs: d.ttl_secs,
            created_at_ms: None,
            ..Default::default()
        })
        .collect()
}

fn build_query_filter(q: &EvalQuerySpec) -> Option<Filter> {
    let mut clauses = Vec::new();
    if let Some(ref cat) = q.filter_category {
        clauses.push(Filter::Eq {
            field: "category".into(),
            value: AttrValue::String(cat.clone()),
        });
    }
    if let Some(min_imp) = q.filter_min_importance {
        clauses.push(Filter::Gte {
            field: "importance".into(),
            value: AttrValue::I64(min_imp),
        });
    }
    match clauses.len() {
        0 => None,
        1 => clauses.pop(),
        _ => Some(Filter::And(clauses)),
    }
}

fn compute_corpus_crc32(docs: &[CorpusDocSpec], queries: &[EvalQuerySpec]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    for d in docs {
        h.update(d.id.as_bytes());
        h.update(b":");
        h.update(d.text.as_bytes());
        h.update(b"\n");
    }
    for q in queries {
        h.update(q.id.as_bytes());
        h.update(b":");
        h.update(q.query_text.as_bytes());
        h.update(b"\n");
    }
    h.finalize()
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn print_quant_table(rows: &[RealVectorQuantRow], model: &str, dim: usize) {
    println!("### Suite 4A-1: Real Semantic Vector Quantization ({model}, 1,000 × {dim}d vs exact f32 Oracle)");
    println!(
        "| {:<14} | {:>8} | {:>8} | {:>7} | {:>9} | {:>7} | {:>11} | {:>11} |",
        "Engine",
        "Size MiB",
        "Build ms",
        "Open ms",
        "All P99",
        "Rec@10",
        "10% P99 / R",
        "1% P99 / R"
    );
    println!(
        "|{:-<16}|{:-<10}|{:-<10}|{:-<9}|{:-<11}|{:-<9}|{:-<13}|{:-<13}|",
        "", "", "", "", "", "", "", ""
    );
    for r in rows {
        println!(
            "| {:<14} | {:>8.2} | {:>8.1} | {:>7.2} | {:>7.2}ms | {:>7.3} | {:>5.2} / {:.2} | {:>5.2} / {:.2} |",
            r.engine_id,
            r.artifact_mib,
            r.build_ms,
            r.open_ms,
            r.unfiltered_p99_ms,
            r.recall10_unfiltered,
            r.sel10_p99_ms,
            r.recall10_sel10,
            r.sel1_p99_ms,
            r.recall10_sel1,
        );
    }
}

fn print_relevance_table(rows: &[RelevanceRow]) {
    println!(
        "### Suite 4A-2: End-to-End Bilingual Retrieval Quality (50 Labeled Agent Memory Queries)"
    );
    println!(
        "| {:<36} | {:<32} | {:>6} | {:>7} | {:>9} |",
        "Query Group", "Retrieval Mode", "Hit@1", "MRR@10", "Recall@10"
    );
    println!(
        "|{:-<38}|{:-<34}|{:-<8}|{:-<9}|{:-<11}|",
        "", "", "", "", ""
    );
    for r in rows {
        println!(
            "| {:<36} | {:<32} | {:>5.1}% | {:>7.3} | {:>8.1}% |",
            r.group_label,
            r.mode,
            r.hit_at_1 * 100.0,
            r.mrr_at_10,
            r.recall_at_10 * 100.0,
        );
    }
}

fn print_live_oss_table(s: &LiveOssBenchSection) {
    println!(
        "### Suite 4B: Live Aliyun OSS Scale, Cold-Wake & Single-Flight ({})",
        s.storage_target
    );
    println!("| Benchmark Metric | Measured Value | Details |\n| :--- | ---: | :--- |");
    println!(
        "| Reusable Embedding Fixture on OSS | **Cached** | `{}` |",
        s.fixture_oss_key
    );
    println!(
        "| 1k × 1024d Remote `.kseg` Compaction | **{:.1} ms** | `{:.1} KiB` compressed `.kseg` uploaded |",
        s.ns1k_compact_ms, s.ns1k_kseg_kib
    );
    println!(
        "| 1k × 1024d 64-Way Single-Flight Cold Wake | **P50 {:.1} ms / P99 {:.1} ms** | **{} LIST + {} GETs** over real Singapore OSS |",
        s.ns1k_sf64_p50_ms, s.ns1k_sf64_p99_ms, s.ns1k_sf64_lists, s.ns1k_sf64_gets
    );
    println!(
        "| 1k × 1024d Warm Reopen / Hot Hybrid P99 | **{:.1} ms / {:.2} ms** | Hot P50 `{:.2} ms` |",
        s.ns1k_warm_ms, s.ns1k_hot_p99_ms, s.ns1k_hot_p50_ms
    );
    println!(
        "| 10k × 1024d Remote `.kseg` Compaction | **{:.1} ms** | `{:.2} MiB` compressed `.kseg` uploaded |",
        s.ns10k_compact_ms, s.ns10k_kseg_mib
    );
    println!(
        "| 10k × 1024d Real OSS Cold Wake / Warm Reopen | **{:.1} ms / {:.1} ms** | Cold pulls full 10k `.kseg`; Warm zero download |",
        s.ns10k_cold_wake_ms, s.ns10k_warm_reopen_ms
    );
    println!(
        "| 10k × 1024d Hot Hybrid (All / 1% Filter) P99 | **{:.2} ms / {:.2} ms** | P50 `{:.2} ms` / `{:.2} ms` |",
        s.ns10k_hot_all_p99_ms, s.ns10k_hot_1pct_p99_ms, s.ns10k_hot_all_p50_ms, s.ns10k_hot_1pct_p50_ms
    );
    println!(
        "| 4-Instance Concurrent OCC ({} WAL writes) | **{:.1} ms** | **{} HTTP 409 conflicts** auto-resolved, 0 lost |",
        s.occ4_total_writes, s.occ4_elapsed_ms, s.occ4_http409_conflicts
    );
    println!(
        "| Post-Test Namespace Cleanup | **{}** | Ephemeral data purged, generation fences and fixture kept |",
        if s.cleanup_verified_zero_leftovers { "0 Leftovers" } else { "CHECK!" }
    );
}

/// Builds a realistic 1,000-document bilingual Agent memory corpus + 50 ground-truth labeled queries
/// covering cross-lingual semantic paraphrase, exact error-code/ID disambiguation, and hybrid filter queries.
fn build_bilingual_agent_corpus() -> (Vec<CorpusDocSpec>, Vec<EvalQuerySpec>) {
    let mut docs: Vec<CorpusDocSpec> = Vec::with_capacity(1_000);
    let mut queries: Vec<EvalQuerySpec> = Vec::with_capacity(50);

    // -------------------------------------------------------------------------
    // Group A (15 queries): Cross-Lingual & Semantic Paraphrase (zero/minimal lexical overlap)
    // -------------------------------------------------------------------------
    let group_a: &[(&str, &str, &str, i64)] = &[
        (
            "Alice's morning dietary rule: strictly avoids dairy milk and shellfish allergens; always orders an oat milk cortado before the 9am standup.",
            "爱丽丝早上喝什么咖啡，有哪些食物过敏忌口？",
            "preference",
            5,
        ),
        (
            "生产环境阿里云新加坡桶开启版本控制后，防覆盖条件写入头会静默失效，因此必须保持对象存储版本控制关闭。",
            "Why does atomic create-if-not-exists stop working when Aliyun OSS bucket versioning is turned on?",
            "infra",
            5,
        ),
        (
            "Migrated PostgreSQL primary replicas onto local NVMe volumes and lowered autovacuum freeze age to 200M transactions to eliminate XID wraparound outages.",
            "数据库如何防止事务编号回卷引发的停机故障？",
            "database",
            5,
        ),
        (
            "每周五下午三点半和产品负责人林悦复盘增长漏斗，重点排查新用户在第三天留存骤降的根本原因。",
            "When is the Friday afternoon meeting with the product manager to investigate the day-3 retention drop?",
            "meeting",
            4,
        ),
        (
            "Flight booking preference: window seat near the wing on overnight long-haul flights, never red-eye connections shorter than 90 minutes in Frankfurt.",
            "长途红眼航班选座和法兰克福转机时间有什么偏好要求？",
            "travel",
            4,
        ),
        (
            "Rust 低配双核两G编译主机必须把并行编译任务数压到两个，并关闭全程序链接优化，否则链接阶段直接触发内存溢出被杀。",
            "How to stop Cargo release linking from getting OOM-killed on a 2 vCPU 2 GiB machine?",
            "engineering",
            5,
        ),
        (
            "Security compliance policy requires rotating all external webhook HMAC signing keys every 90 days and revoking unused IAM tokens after 14 days idle.",
            "外部回调签名密钥和闲置访问令牌的安全轮换周期分别是多久？",
            "security",
            5,
        ),
        (
            "用户家里养了一只三岁的柴犬叫年糕，每周二晚上七点需要定时提醒喂驱虫药并预约周末宠物洗澡。",
            "What is the name of the user's Shiba Inu and what recurring Tuesday evening reminder is needed?",
            "personal",
            4,
        ),
        (
            "Quarterly cloud bill audit revealed NAT Gateway data processing charges accounted for 38% of AWS spend; switching S3 traffic to a VPC Gateway Endpoint cut it immediately.",
            "季度云账单里哪项网络组件占比最高，用了什么办法把费用降下来？",
            "finance",
            5,
        ),
        (
            "大模型长对话记忆压缩策略：超过七天未被召回的临时寒暄自动衰减降权，带过期时间戳的验证码记录在合并段时物理清除。",
            "How does the agent memory engine handle stale small talk versus temporary verification codes with expiration?",
            "architecture",
            5,
        ),
        (
            "On-call runbook for sudden p99 latency spikes: first inspect Linux page cache eviction rate and dirty writeback stalls before scaling compute pods.",
            "线上长尾延迟突然飙升时，扩容节点之前应该先排查哪两项操作系统磁盘指标？",
            "ops",
            5,
        ),
        (
            "医生叮嘱最近三个月晚饭后避免摄入咖啡因和高糖甜点，每天坚持三十分钟低强度快走以改善深睡比例。",
            "What evening diet restrictions and daily exercise routine did the doctor recommend for better deep sleep?",
            "health",
            4,
        ),
        (
            "Frontend hydration mismatch occurred because Server Components rendered UTC timestamps while browser tooltips formatted local timezones before mount.",
            "为什么服务端渲染页面在浏览器端激活时会出现时间显示不一致的水合警告？",
            "frontend",
            4,
        ),
        (
            "团队开源协议选型结论：核心存储内核坚持 Apache 2.0 宽松许可并保持厂商中立，拒绝绑定任何闭源专有云 SDK。",
            "Which open-source license did the team choose for the core storage engine to stay vendor-neutral?",
            "decision",
            5,
        ),
        (
            "Winter marathon training block: easy aerobic base runs at 142 bpm heart rate on Mondays and Wednesdays, threshold intervals on Fridays, long run Sunday morning.",
            "冬季马拉松训练计划中，有氧慢跑心率目标和间歇跑分别安排在星期几？",
            "personal",
            3,
        ),
    ];

    for (idx, &(doc_text, q_text, cat, imp)) in group_a.iter().enumerate() {
        let doc_id = format!("mem_a_{idx:02}");
        docs.push(CorpusDocSpec {
            id: doc_id.clone(),
            text: doc_text.into(),
            category: cat.into(),
            user_bucket: (idx % 100) as i64,
            importance: imp,
            verified: true,
            ttl_secs: None,
        });
        queries.push(EvalQuerySpec {
            id: format!("q_a_{idx:02}"),
            group: QueryGroup::CrossLingualSemantic,
            query_text: q_text.into(),
            relevant_ids: vec![doc_id],
            filter_category: None,
            filter_min_importance: None,
        });
    }

    // -------------------------------------------------------------------------
    // Group B (15 queries): Exact Code / Ticket / Error Identifiers with near-duplicate distractors!
    // (Pure vector struggles to separate identical-template tickets; BM25 + RRF nails Rank 1!)
    // -------------------------------------------------------------------------
    let group_b: &[(&str, &str, &str, &str)] = &[
        (
            "INC-8472",
            "0017-00000245",
            "Aliyun OSS PutObject rejected S3 If-None-Match header",
            "ops",
        ),
        (
            "KLM-3914",
            "acme_eu_west_2",
            "Billing webhook HMAC secret rotation completed",
            "security",
        ),
        (
            "ERR_WAL_7731",
            "crc32_mismatch",
            "Truncated WAL segment detected during cold replay",
            "database",
        ),
        (
            "PR-10948",
            "tantivy_split_mmap",
            "Fixed read-only lock acquisition panic on split directory",
            "engineering",
        ),
        (
            "CVE-2026-41892",
            "libzstd_1.5.6",
            "Patched heap over-read vulnerability in frame decoder",
            "security",
        ),
        (
            "INV-2026-08841",
            "sg_oss_egress",
            "Approved Singapore object storage invoice reimbursement",
            "finance",
        ),
        (
            "NODE-SG-0419",
            "nvme0n1p2_ioerr",
            "Replaced degraded NVMe cache disk on edge worker",
            "infra",
        ),
        (
            "FLAG_SQ8_BETA9",
            "quant_clip_995",
            "Enabled percentile clipping feature flag for scalar quantizer",
            "engineering",
        ),
        (
            "TKT-55209",
            "tenant_nova_982",
            "Upgraded hot namespace LRU quota from 64 to 256 slots",
            "ops",
        ),
        (
            "SQLSTATE_53300",
            "pgbouncer_pool_9",
            "Exhausted connection pool slots during morning batch burst",
            "database",
        ),
        (
            "BUILD-20261214-R7",
            "rustc_1.100_musl",
            "Published static stripped release artifact checksum verified",
            "engineering",
        ),
        (
            "CERT-APSE1-903",
            "wildcard_maas",
            "Renewed TLS leaf certificate ahead of 15-day expiry alarm",
            "security",
        ),
        (
            "EXP-RRF-K42",
            "half_life_168h",
            "A/B experiment improved agent memory click-through by 11.4%",
            "architecture",
        ),
        (
            "ORDER-JP-73920",
            "tokyo_haneda_t3",
            "Confirmed portable Wi-Fi router pickup counter reservation",
            "travel",
        ),
        (
            "ALERT-FD-65536",
            "ulimit_nofile",
            "Triggered file descriptor leak audit across dormant tenants",
            "ops",
        ),
    ];

    for (idx, &(code1, code2, desc, cat)) in group_b.iter().enumerate() {
        let target_id = format!("mem_b_{idx:02}_target");
        docs.push(CorpusDocSpec {
            id: target_id.clone(),
            text: format!(
                "Record {code1} [{code2}]: {desc}. Status verified and archived in production audit log."
            ),
            category: cat.into(),
            user_bucket: ((15 + idx) % 100) as i64,
            importance: 5,
            verified: true,
            ttl_secs: None,
        });
        // Add 3 closely worded distractor records with adjacent codes to truly challenge pure vector!
        for d_i in 1..=3usize {
            docs.push(CorpusDocSpec {
                id: format!("mem_b_{idx:02}_dist_{d_i}"),
                text: format!(
                    "Record {code1}_ALT{d_i} [{code2}_v{d_i}]: {desc}. Status verified and archived in staging audit log."
                ),
                category: cat.into(),
                user_bucket: ((50 + idx * 3 + d_i) % 100) as i64,
                importance: 3,
                verified: false,
                ttl_secs: None,
            });
        }
        queries.push(EvalQuerySpec {
            id: format!("q_b_{idx:02}"),
            group: QueryGroup::ExactIdentifier,
            query_text: format!("{code1} {code2}"),
            relevant_ids: vec![target_id],
            filter_category: None,
            filter_min_importance: None,
        });
    }

    // -------------------------------------------------------------------------
    // Group C (20 queries): Realistic Bilingual Hybrid + Scalar Attribute Filters
    // -------------------------------------------------------------------------
    let group_c: &[(&str, &str, &str, i64)] = &[
        (
            "Kallima Layer 1 采用 SlateDB 风格编号不可变 Manifest CAS，通过 manifests/{epoch}.json 避免 ETag 不兼容问题。",
            "SlateDB 编号不可变 Manifest CAS 如何解决 ETag 兼容",
            "architecture",
            5,
        ),
        (
            "Single-Flight 防惊群机制将 64 个并发冷唤醒请求合并为 1 次对象存储 LIST 和 2 次 GET，显著降低云存储费用。",
            "Single-Flight 并发冷唤醒合并对象存储请求次数",
            "architecture",
            5,
        ),
        (
            "flat-sq8-v1 纯 Rust 8-bit 标量量化向量索引在 1% 标量前置过滤下 P99 延迟低于 1 毫秒，且召回率超过 98%。",
            "flat-sq8-v1 标量量化前置过滤延迟与召回率",
            "engineering",
            5,
        ),
        (
            "Chroma wal3 风格的可交换校验和 Setsum 允许乱序校验已合并 WAL 集合，防止后台 GC 误删可达数据段。",
            "Setsum 可交换校验和防止后台 GC 误删 WAL",
            "architecture",
            5,
        ),
        (
            "tantivy-split-v1 单文件零解包 mmap 打开 5 万文档索引仅需 0.27 毫秒，体积比 SQLite FTS5 小 7.6 倍。",
            "tantivy-split-v1 单文件 mmap 冷启动速度对比 SQLite FTS5",
            "engineering",
            5,
        ),
        (
            "Qwen3-Embedding 家族的 text-embedding-v4 模型支持 64 到 2048 维自定义输出，新加坡地域单价为每百万 token 0.07 美元。",
            "text-embedding-v4 新加坡地域支持维度与价格",
            "finance",
            4,
        ),
        (
            "Kubernetes HPA 扩缩容配置：当 API 网关 CPU 利用率连续三分钟超过 65% 时触发水平扩容，冷却窗口设为 180 秒。",
            "Kubernetes HPA CPU 扩容阈值和冷却窗口配置",
            "infra",
            4,
        ),
        (
            "Docker 多阶段构建镜像优化：使用 rust:1.85-alpine 作为 builder，最终运行镜像基于 distroless 仅 24 MiB。",
            "Docker 多阶段构建 Rust distroless 镜像大小",
            "infra",
            4,
        ),
        (
            "Prometheus 告警规则配置：当磁盘 LRU 缓存命中率持续十分钟低于 75% 时向飞书值班群发送二级告警。",
            "Prometheus 磁盘 LRU 缓存命中率告警阈值",
            "ops",
            4,
        ),
        (
            "MCP stdio 本地协议集成方案：Agent IDE 通过标准输入输出直接调用嵌入式 KallimaEngine，无需暴露 HTTP 端口。",
            "MCP stdio 协议零端口嵌入式接入 KallimaEngine",
            "architecture",
            5,
        ),
        (
            "Python PyO3 绑定设计：使用 pyo3-async-runtimes 桥接 Tokio，释放 GIL 执行并行向量检索避免阻塞事件循环。",
            "PyO3 绑定释放 GIL 桥接 Tokio 并行检索",
            "engineering",
            4,
        ),
        (
            "TypeScript napi-rs 绑定规划：预编译 Linux x64 与 macOS arm64 原生 addon，支持 Next.js 与 Node 22 零拷贝调用。",
            "napi-rs 原生绑定支持 Node 22 跨平台调用",
            "engineering",
            4,
        ),
        (
            "Cloudflare R2 零出口流量费特性非常适合多区域读多写少的 Agent 长期记忆归档，兼容标准 S3 If-None-Match 原子写。",
            "Cloudflare R2 零出口费与 S3 If-None-Match 条件写",
            "infra",
            5,
        ),
        (
            "OpenTelemetry 分布式追踪采样策略：对所有超过 50 毫秒的慢查询与 HTTP 409 冲突重试执行 100% 尾部采样。",
            "OpenTelemetry 慢查询和 HTTP 409 冲突尾部采样策略",
            "ops",
            4,
        ),
        (
            "React 19 Playground 仪表盘：实时可视化十万级休眠 Namespace 内存曲线与传统常驻向量集群的月度成本对比。",
            "React Playground 休眠租户内存曲线与成本对比看板",
            "frontend",
            4,
        ),
        (
            "GitHub Actions CI 流水线：每个 PR 自动运行 CARGO_BUILD_JOBS=2 cargo test --workspace 与 Clippy 零警告门禁。",
            "GitHub Actions CI 2C2G 测试与 Clippy 门禁",
            "ops",
            4,
        ),
        (
            "Agent 记忆抽取管线：对话结束后由轻量小模型异步提炼用户偏好、事实与待办事项，并附带重要度评分写入 Kallima。",
            "Agent 对话记忆异步提炼偏好与重要度评分",
            "architecture",
            5,
        ),
        (
            "本地 NVMe 磁盘缓存原子解包规范：先解包到 .tmp 随机目录并校验 seg_meta.json，再通过 POSIX rename 原子切换防止崩溃半成品。",
            "NVMe 本地缓存原子解包 rename 防崩溃半成品",
            "database",
            5,
        ),
        (
            "Time-Decay 指数半衰期打分公式：按 7 天半衰期对陈旧记忆平滑衰减，同时保留 35% 权重防止经典长期事实被完全淹没。",
            "Time-Decay 7天半衰期衰减权重保留长期事实",
            "architecture",
            5,
        ),
        (
            "多租户目录穿越防护规则：namespace_id 仅允许字母数字下划线连字符和点号，严格禁止前导点与双点路径穿越。",
            "namespace_id 合法字符校验防目录路径穿越",
            "security",
            5,
        ),
    ];

    for (idx, &(doc_text, q_text, cat, imp)) in group_c.iter().enumerate() {
        let doc_id = format!("mem_c_{idx:02}");
        docs.push(CorpusDocSpec {
            id: doc_id.clone(),
            text: doc_text.into(),
            category: cat.into(),
            user_bucket: ((30 + idx) % 100) as i64,
            importance: imp,
            verified: true,
            ttl_secs: None,
        });
        queries.push(EvalQuerySpec {
            id: format!("q_c_{idx:02}"),
            group: QueryGroup::BilingualHybrid,
            query_text: q_text.into(),
            relevant_ids: vec![doc_id],
            filter_category: Some(cat.into()),
            filter_min_importance: Some(imp),
        });
    }

    // -------------------------------------------------------------------------
    // Background Diverse Agent Memories to reach exactly 1,000 total documents
    // -------------------------------------------------------------------------
    let bg_templates: &[(&str, &str, &str)] = &[
        ("engineering", "Refactored async worker queue in service_{k} to bound in-flight futures at {n} slots and avoid allocator fragmentation.", "重构异步工作队列并限制并发槽位以降低内存碎片。"),
        ("infra", "Configured object lifecycle rule on bucket_archive_{k} to transition cold logs older than {n} days to infrequent access storage.", "配置对象存储生命周期规则自动沉降冷归档日志。"),
        ("database", "Analyzed slow SQL digest #{k}: composite index on (tenant_id, created_at) reduced p95 scan rows from {n}000 to 42.", "慢查询分析显示联合索引将扫描行数大幅降低。"),
        ("ops", "Completed canary rollout v2.{k}.{n} in ap-southeast-1 with zero 5xx errors and stable container RSS below 180 MiB.", "新加坡区域灰度发布完成且容器内存运行平稳。"),
        ("security", "Audited IAM role policy_ro_{k} to enforce least-privilege prefix scoping and disable public ACL inheritance.", "完成只读角色最小权限审计并禁用公共读写权限。"),
        ("frontend", "Improved table virtualization scroll frame pacing in workspace view_{k} using memoized row heights and CSS containment.", "通过虚拟滚动和行高缓存优化工作台列表帧率。"),
        ("meeting", "Weekly engineering sync #{k} notes: agreed to freeze schema changes by Thursday and allocate {n} days for load testing.", "技术周会同步：周四冻结数据结构并预留压测窗口。"),
        ("finance", "Monthly infrastructure cost review batch {k}: reserved instance coverage reached {n}% saving 22% versus on-demand billing.", "月度云成本复盘显示预留实例覆盖率进一步提升。"),
        ("travel", "Itinerary note #{k}: high-speed rail departs 08:{n} from Hongqiao station; hotel check-in confirmed near conference venue.", "差旅行程备忘：早班高铁出发并已确认会场附近酒店。"),
        ("personal", "Reading highlight #{k}: designing data-intensive systems emphasizes idempotent log appends and immutable snapshots.", "读书笔记摘录：幂等日志追加与不可变快照是系统基石。"),
        ("architecture", "Evaluated pluggable SPI design pattern #{k} separating storage format metadata from query execution traits.", "评估可插拔接口分层设计以隔离底层存储格式演进。"),
        ("preference", "Workspace preference note #{k}: prefers concise Markdown tables, monospace metrics, and dark solarized terminal theme.", "个人工作区偏好简洁表格展示与深色终端主题。"),
        ("decision", "ADR-{k}: standardized structured JSON logging with trace_id correlation across CLI tools and background workers.", "架构决策记录：统一结构化日志与链路追踪字段规范。"),
        ("health", "Fitness log #{k}: completed {n} minutes of mobility stretching and core stability drills after desk work.", "日常健康打卡：久坐办公后完成核心稳定与拉伸训练。"),
    ];

    let mut rng = Rng::new(SEED ^ 0xBEEF_CAFE);
    let mut bg_idx = 0usize;
    while docs.len() < 1_000 {
        let (cat, en_tpl, zh_suffix) = bg_templates[bg_idx % bg_templates.len()];
        let k = 100 + bg_idx;
        let n = 10 + (rng.gen_range(45));
        let text = format!(
            "{} {}",
            en_tpl
                .replace("{k}", &k.to_string())
                .replace("{n}", &n.to_string()),
            zh_suffix
        );
        docs.push(CorpusDocSpec {
            id: format!("mem_bg_{bg_idx:04}"),
            text,
            category: cat.into(),
            user_bucket: (bg_idx % 100) as i64,
            importance: ((bg_idx % 5) + 1) as i64,
            verified: !bg_idx.is_multiple_of(3),
            ttl_secs: if bg_idx.is_multiple_of(15) {
                Some(30 * 86_400)
            } else {
                None
            },
        });
        bg_idx += 1;
    }

    (docs, queries)
}
