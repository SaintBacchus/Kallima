mod bench_1m;
mod dataset;
mod real_cloud;
mod scale_and_oss;

use std::collections::HashSet;
use std::fs;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use kallima_core::index::default_registry;
use kallima_core::index::spi::{BuildBudget, DocFilterSet, FullTextBackend, VectorBackend};
use kallima_core::types::{AttrValue, DistanceMetric, Filter};
use serde::Serialize;

use bench_1m::{run_1m_streaming_bench, run_compact_100k_bench};
use dataset::{generate_clustered_vectors, generate_documents, BASE_NOW_MS};
use real_cloud::{run_real_cloud_suite, RealCloudOptions};
use scale_and_oss::{run_oss_smoke_suite, run_scale_suite, ScaleBenchReport};

pub(crate) const SEED: u64 = 2026_1219;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Profile {
    /// 2C2G dev-safe profile (peak RSS < 512 MiB)
    Lite,
    /// Larger workstation / CI profile
    Full,
    /// Single-namespace large 100k x 768d vector profile (streaming IVF-RaBitQ / IVF-SQ8)
    #[value(name = "large-100k")]
    Large100k,
    /// Single-namespace 1,000,000 x 768d 2C2G streaming out-of-core + Partition-Range profile
    #[value(name = "1m")]
    OneMillion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Suite {
    /// Suite 1: Full-text & Vector SPI component micro-benchmarks (default)
    Component,
    /// Suite 3: Multi-tenant Scale-to-Zero (10k/50k dormant namespaces, Single-Flight, Zipf)
    Scale,
    /// Live Aliyun OSS / S3 / COS end-to-end verification & latency report
    OssSmoke,
    /// Suite 4: Real Embedding (Bailian text-embedding-v4) + Live Cloud OSS benchmark (cached on OSS)
    RealCloud,
    /// Slice 16 exit gate: End-to-end KallimaEngine 100k x 768d streaming compact_full VmHWM check
    #[value(name = "compact-100k")]
    Compact100k,
    /// Run both Suite 1 (component) and Suite 3 (scale)
    All,
}

#[derive(Parser, Debug)]
#[command(
    name = "kallima-bench",
    about = "Kallima Benchmark & Cloud Object-Storage Verification Harness (2C2G Safe)"
)]
struct Args {
    #[arg(long, value_enum, default_value_t = Suite::Component)]
    suite: Suite,

    #[arg(long, value_enum, default_value_t = Profile::Lite)]
    profile: Profile,

    /// Optional namespace count override for `--suite scale` (defaults: 10,000 in lite, 50,000 in full)
    #[arg(long)]
    namespaces: Option<usize>,

    /// Simulated cloud object-store GET TTFB in milliseconds for Single-Flight benchmark
    #[arg(long, default_value_t = 48)]
    sim_s3_ttfb_ms: u64,

    /// Optional TOML configuration file path for `--suite oss-smoke` / `real-cloud`
    #[arg(long)]
    config: Option<String>,

    /// OpenAI-compatible Embedding API base URL for `--suite real-cloud`
    #[arg(
        long,
        default_value = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )]
    embed_base_url: String,

    /// Embedding model name for `--suite real-cloud`
    #[arg(long, default_value = "text-embedding-v4")]
    embed_model: String,

    /// Embedding vector dimension for `--suite real-cloud`
    #[arg(long, default_value_t = 1024)]
    embed_dim: usize,

    /// Hard safety budget cap in RMB for embedding API calls (hard clamped <= ¥10.0)
    #[arg(long, default_value_t = 1.0)]
    max_budget_rmb: f64,

    /// Skip live OSS scale tests inside `--suite real-cloud` (run local semantic eval only)
    #[arg(long, default_value_t = false)]
    skip_live_oss: bool,

    /// Optional path to write JSON report
    #[arg(long)]
    json_out: Option<String>,
}

#[derive(Debug, Serialize)]
struct FullTextBenchRow {
    engine_id: String,
    docs: usize,
    build_ms: f64,
    artifact_kib: f64,
    cold_open_ms: f64,
    bm25_en_p50_ms: f64,
    bm25_en_p99_ms: f64,
    bm25_zh_p50_ms: f64,
    bm25_zh_p99_ms: f64,
    filter_1pct_p50_ms: f64,
    filter_1pct_p99_ms: f64,
    rss_after_open_mib: f64,
}

#[derive(Debug, Serialize)]
struct VectorBenchRow {
    engine_id: String,
    docs: usize,
    dim: usize,
    build_ms: f64,
    artifact_mib: f64,
    cold_open_ms: f64,
    unfiltered_p50_ms: f64,
    unfiltered_p99_ms: f64,
    recall10_unfiltered: f64,
    sel10_p99_ms: f64,
    recall10_sel10: f64,
    sel1_p99_ms: f64,
    recall10_sel1: f64,
    rss_after_open_mib: f64,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    profile: String,
    active_simd_isa: String,
    peak_rss_hwm_mib: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    fulltext: Vec<FullTextBenchRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    vector: Vec<VectorBenchRow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale: Option<ScaleBenchReport>,
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.suite == Suite::OssSmoke {
        let rep = run_oss_smoke_suite(args.config.as_deref()).await?;
        if let Some(ref path) = args.json_out {
            fs::write(path, serde_json::to_string_pretty(&rep)?)?;
            println!("Saved JSON report to {path}");
        }
        return Ok(());
    }

    if args.suite == Suite::RealCloud {
        let rep = run_real_cloud_suite(RealCloudOptions {
            config_path: args.config,
            embed_base_url: args.embed_base_url,
            embed_model: args.embed_model,
            embed_dim: args.embed_dim,
            max_budget_rmb: args.max_budget_rmb,
            skip_live_oss: args.skip_live_oss,
        })
        .await?;
        if let Some(ref path) = args.json_out {
            fs::write(path, serde_json::to_string_pretty(&rep)?)?;
            println!("Saved JSON report to {path}");
        }
        return Ok(());
    }

    if args.suite == Suite::Compact100k {
        let rep = run_compact_100k_bench().await?;
        if let Some(ref path) = args.json_out {
            fs::write(path, serde_json::to_string_pretty(&rep)?)?;
            println!("Saved JSON report to {path}");
        }
        return Ok(());
    }

    if args.profile == Profile::OneMillion && args.suite == Suite::Component {
        let rep = run_1m_streaming_bench().await?;
        if let Some(ref path) = args.json_out {
            fs::write(path, serde_json::to_string_pretty(&rep)?)?;
            println!("Saved JSON report to {path}");
        }
        return Ok(());
    }

    let mut ft_rows = Vec::new();
    let mut vec_rows = Vec::new();
    if matches!(args.suite, Suite::Component | Suite::All) {
        let (ft, vc) = run_component_suite(args.profile)?;
        ft_rows = ft;
        vec_rows = vc;
    }

    let mut scale_rep = None;
    if matches!(args.suite, Suite::Scale | Suite::All) {
        if args.suite == Suite::All {
            println!();
        }
        scale_rep =
            Some(run_scale_suite(args.profile, args.namespaces, args.sim_s3_ttfb_ms).await?);
    }

    if let Some(ref path) = args.json_out {
        let report = BenchReport {
            profile: format!("{:?}", args.profile),
            active_simd_isa: kallima_core::simd::active_simd_isa().to_string(),
            peak_rss_hwm_mib: read_hwm_mib(),
            fulltext: ft_rows,
            vector: vec_rows,
            scale: scale_rep,
        };
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("Saved JSON report to {path}");
    }

    Ok(())
}

fn run_component_suite(
    profile: Profile,
) -> Result<(Vec<FullTextBenchRow>, Vec<VectorBenchRow>), Box<dyn std::error::Error>> {
    let registry = default_registry();
    let budget = BuildBudget::default(); // 15 MiB writer, 1 thread (2C2G safe)

    println!("=== Kallima Suite 1 Component Micro-Benchmark ===");
    println!("Profile: {:?}", profile);
    println!(
        "Active SIMD ISA:              {}",
        kallima_core::simd::active_simd_isa()
    );
    println!(
        "Registered FullText backends: {:?}",
        registry.fulltext_ids()
    );
    println!("Registered Vector backends:   {:?}", registry.vector_ids());
    println!("Initial RSS: {:.1} MiB\n", read_rss_mib());

    let ft_scales: &[usize] = match profile {
        Profile::Lite => &[1_000, 10_000, 50_000],
        Profile::Full => &[1_000, 10_000, 50_000, 100_000],
        Profile::Large100k | Profile::OneMillion => &[],
    };

    let vec_scales: &[(usize, usize)] = match profile {
        Profile::Lite => &[(1_000, 768), (10_000, 768), (50_000, 768), (10_000, 1536)],
        Profile::Full => &[
            (1_000, 768),
            (10_000, 768),
            (50_000, 768),
            (100_000, 768),
            (10_000, 1536),
        ],
        Profile::Large100k | Profile::OneMillion => &[(100_000, 768)],
    };

    let mut ft_rows = Vec::new();
    for &n in ft_scales {
        let docs = generate_documents(n, SEED);
        for engine_id in registry.fulltext_ids() {
            let backend = registry.get_fulltext(engine_id)?;
            let row = bench_fulltext(backend.as_ref(), &docs, &budget)?;
            ft_rows.push(row);
        }
        drop(docs);
    }

    let mut vec_rows = Vec::new();
    for &(n, dim) in vec_scales {
        let (records, queries) = generate_clustered_vectors(n, dim, SEED);
        let sel10: HashSet<String> = (0..n)
            .filter(|i| i % 10 == 0)
            .map(|i| format!("doc_{i:06}"))
            .collect();
        let sel1: HashSet<String> = (0..n)
            .filter(|i| i % 100 == 0)
            .map(|i| format!("doc_{i:06}"))
            .collect();

        let gt_all = exact_ground_truth(&records, &queries, None, 10);
        let gt_sel10 = exact_ground_truth(&records, &queries, Some(&sel10), 10);
        let gt_sel1 = exact_ground_truth(&records, &queries, Some(&sel1), 10);

        for engine_id in registry.vector_ids() {
            if matches!(profile, Profile::Large100k)
                && matches!(engine_id, "flat-f32-v1" | "flat-f16-v1")
            {
                continue;
            }
            let backend = registry.get_vector(engine_id)?;
            let row = bench_vector(
                backend.as_ref(),
                &records,
                dim,
                &queries,
                &sel10,
                &sel1,
                &gt_all,
                &gt_sel10,
                &gt_sel1,
                &budget,
            )?;
            vec_rows.push(row);
        }
        drop(records);
        drop(queries);
    }

    if !ft_rows.is_empty() {
        print_fulltext_table(&ft_rows);
        println!();
    }
    print_vector_table(&vec_rows);

    let peak_hwm = read_hwm_mib();
    println!("\nPeak Process RSS (VmHWM): {:.1} MiB", peak_hwm);

    Ok((ft_rows, vec_rows))
}

fn bench_fulltext(
    backend: &dyn FullTextBackend,
    docs: &[kallima_core::types::Document],
    budget: &BuildBudget,
) -> Result<FullTextBenchRow, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let artifact_path = dir.path().join("ft_index.bin");

    let t0 = Instant::now();
    let art = backend.build(docs, &artifact_path, budget)?;
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_open = Instant::now();
    let reader = backend.open(&art.path)?;
    let cold_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let rss_after_open_mib = read_rss_mib();

    let en_queries = [
        "rust systems programming memory safety",
        "cloudflare r2 conditional put serverless",
        "hybrid search bm25 reciprocal rank fusion",
        "agent long term memory time decay",
        "postgresql compaction write ahead log",
    ];
    let zh_queries = [
        "多租户智能体长期记忆冷热分离",
        "条件写入无锁日志零常驻内存",
        "混合检索全文向量时间衰减",
        "本地磁盘LRU缓存双核两G",
        "标量属性过滤自动遗忘过期对话",
    ];
    let filter_10pct = Filter::Eq {
        field: "category".into(),
        value: AttrValue::String("preference".into()),
    };
    let filter_1pct = Filter::And(vec![
        Filter::Eq {
            field: "user_bucket".into(),
            value: AttrValue::I64(7),
        },
        Filter::Gte {
            field: "importance".into(),
            value: AttrValue::I64(2),
        },
    ]);

    // Warmup
    let _ = reader.search_bm25(en_queries[0], Some(&filter_10pct), BASE_NOW_MS, 10)?;
    let _ = reader.search_bm25(zh_queries[0], None, BASE_NOW_MS, 10)?;

    let mut en_lat = Vec::with_capacity(40);
    for i in 0..40 {
        let q = en_queries[i % en_queries.len()];
        let t = Instant::now();
        let hits = reader.search_bm25(q, Some(&filter_10pct), BASE_NOW_MS, 10)?;
        en_lat.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(
            !hits.is_empty(),
            "en bm25 returned empty for {}",
            backend.engine_id()
        );
    }

    let mut zh_lat = Vec::with_capacity(40);
    for i in 0..40 {
        let q = zh_queries[i % zh_queries.len()];
        let t = Instant::now();
        let hits = reader.search_bm25(q, None, BASE_NOW_MS, 10)?;
        zh_lat.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(
            !hits.is_empty(),
            "zh bm25 returned empty for {}",
            backend.engine_id()
        );
    }

    let mut f1_lat = Vec::with_capacity(30);
    for _ in 0..30 {
        let t = Instant::now();
        let set = reader.evaluate_filter(Some(&filter_1pct), BASE_NOW_MS)?;
        f1_lat.push(t.elapsed().as_secs_f64() * 1000.0);
        if let DocFilterSet::Allow(s) = set {
            assert!(!s.is_empty());
        }
    }

    drop(reader);

    Ok(FullTextBenchRow {
        engine_id: backend.engine_id().to_string(),
        docs: docs.len(),
        build_ms,
        artifact_kib: art.size_bytes as f64 / 1024.0,
        cold_open_ms,
        bm25_en_p50_ms: percentile(&mut en_lat, 50.0),
        bm25_en_p99_ms: percentile(&mut en_lat, 99.0),
        bm25_zh_p50_ms: percentile(&mut zh_lat, 50.0),
        bm25_zh_p99_ms: percentile(&mut zh_lat, 99.0),
        filter_1pct_p50_ms: percentile(&mut f1_lat, 50.0),
        filter_1pct_p99_ms: percentile(&mut f1_lat, 99.0),
        rss_after_open_mib,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_vector(
    backend: &dyn VectorBackend,
    records: &[kallima_core::types::VectorRecord],
    dim: usize,
    queries: &[Vec<f32>],
    sel10: &HashSet<String>,
    sel1: &HashSet<String>,
    gt_all: &[HashSet<String>],
    gt_sel10: &[HashSet<String>],
    gt_sel1: &[HashSet<String>],
    budget: &BuildBudget,
) -> Result<VectorBenchRow, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let artifact_path = dir.path().join("vec_index.bin");

    let t0 = Instant::now();
    let art = backend.build(records, dim, DistanceMetric::Cosine, &artifact_path, budget)?;
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_open = Instant::now();
    let reader = backend.open(&art.path)?;
    let cold_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let rss_after_open_mib = read_rss_mib();

    // Warmup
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

    drop(reader);

    let qn = queries.len() as f64;
    Ok(VectorBenchRow {
        engine_id: backend.engine_id().to_string(),
        docs: records.len(),
        dim,
        build_ms,
        artifact_mib: art.size_bytes as f64 / (1024.0 * 1024.0),
        cold_open_ms,
        unfiltered_p50_ms: percentile(&mut lat_all, 50.0),
        unfiltered_p99_ms: percentile(&mut lat_all, 99.0),
        recall10_unfiltered: rec_all / qn,
        sel10_p99_ms: percentile(&mut lat_10, 99.0),
        recall10_sel10: rec_10 / qn,
        sel1_p99_ms: percentile(&mut lat_1, 99.0),
        recall10_sel1: rec_1 / qn,
        rss_after_open_mib,
    })
}

pub(crate) fn exact_ground_truth(
    records: &[kallima_core::types::VectorRecord],
    queries: &[Vec<f32>],
    allow: Option<&HashSet<String>>,
    top_k: usize,
) -> Vec<HashSet<String>> {
    queries
        .iter()
        .map(|q| {
            let mut scored: Vec<(f32, &str)> = records
                .iter()
                .filter(|r| allow.is_none_or(|set| set.contains(&r.doc_id)))
                .map(|r| {
                    let dot: f32 = q.iter().zip(r.vector.iter()).map(|(a, b)| a * b).sum();
                    (dot, r.doc_id.as_str())
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored
                .into_iter()
                .take(top_k)
                .map(|(_, id)| id.to_string())
                .collect()
        })
        .collect()
}

pub(crate) fn recall_at_k(
    hits: &[kallima_core::types::VectorHit],
    gt: &HashSet<String>,
    k: usize,
) -> f64 {
    if gt.is_empty() {
        return 1.0;
    }
    let matched = hits
        .iter()
        .take(k)
        .filter(|h| gt.contains(&h.doc_id))
        .count();
    matched as f64 / gt.len().min(k) as f64
}

pub(crate) fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (vals.len() - 1) as f64).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

pub(crate) fn read_rss_mib() -> f64 {
    parse_proc_status_kib("VmRSS:").unwrap_or(0.0) / 1024.0
}

pub(crate) fn read_hwm_mib() -> f64 {
    parse_proc_status_kib("VmHWM:").unwrap_or(0.0) / 1024.0
}

fn parse_proc_status_kib(prefix: &str) -> Option<f64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let num_str = rest.split_whitespace().next()?;
            return num_str.parse::<f64>().ok();
        }
    }
    None
}

fn print_fulltext_table(rows: &[FullTextBenchRow]) {
    println!("### Suite 1A: Full-Text + Scalar Filter Backends");
    println!(
        "| {:<18} | {:>6} | {:>8} | {:>9} | {:>9} | {:>10} | {:>10} | {:>10} | {:>8} |",
        "Engine",
        "Docs",
        "Build ms",
        "Size KiB",
        "Open ms",
        "EN P50/99",
        "ZH P50/99",
        "1% Flt P99",
        "RSS MiB"
    );
    println!(
        "|{:-<20}|{:-<8}|{:-<10}|{:-<11}|{:-<11}|{:-<12}|{:-<12}|{:-<12}|{:-<10}|",
        "", "", "", "", "", "", "", "", ""
    );
    for r in rows {
        println!(
            "| {:<18} | {:>6} | {:>8.1} | {:>9.1} | {:>9.2} | {:>4.2}/{:>5.2} | {:>4.2}/{:>5.2} | {:>10.2} | {:>8.1} |",
            r.engine_id,
            r.docs,
            r.build_ms,
            r.artifact_kib,
            r.cold_open_ms,
            r.bm25_en_p50_ms,
            r.bm25_en_p99_ms,
            r.bm25_zh_p50_ms,
            r.bm25_zh_p99_ms,
            r.filter_1pct_p99_ms,
            r.rss_after_open_mib,
        );
    }
}

fn print_vector_table(rows: &[VectorBenchRow]) {
    println!("### Suite 1B: Vector Backends (Cosine, Top-10)");
    println!(
        "| {:<18} | {:>10} | {:>8} | {:>8} | {:>8} | {:>9} | {:>8} | {:>10} | {:>10} | {:>8} |",
        "Engine",
        "Scale",
        "Build ms",
        "Size MiB",
        "Open ms",
        "All P99",
        "Rec@10",
        "10% P99/R",
        "1% P99/R",
        "RSS MiB"
    );
    println!(
        "|{:-<20}|{:-<12}|{:-<10}|{:-<10}|{:-<10}|{:-<11}|{:-<10}|{:-<12}|{:-<12}|{:-<10}|",
        "", "", "", "", "", "", "", "", "", ""
    );
    for r in rows {
        let scale = format!("{}x{}", r.docs, r.dim);
        println!(
            "| {:<18} | {:>10} | {:>8.1} | {:>8.2} | {:>8.2} | {:>7.2}ms | {:>8.3} | {:>5.2}/{:.2} | {:>5.2}/{:.2} | {:>8.1} |",
            r.engine_id,
            scale,
            r.build_ms,
            r.artifact_mib,
            r.cold_open_ms,
            r.unfiltered_p99_ms,
            r.recall10_unfiltered,
            r.sel10_p99_ms,
            r.recall10_sel10,
            r.sel1_p99_ms,
            r.recall10_sel1,
            r.rss_after_open_mib,
        );
    }
}
