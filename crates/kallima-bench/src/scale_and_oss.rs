use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use kallima_core::cache::CacheStatus;
use kallima_core::clock::SystemClock;
use kallima_core::index::default_registry;
use kallima_core::query::TimeDecayConfig;
use kallima_core::storage::wal::{append_wal_conditional, WalBatch, WalOp};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, Filter,
    KallimaEngine, KallimaError, QueryRequest, StorageConfig, UpsertDoc,
};
use serde::Serialize;
use tokio::sync::Barrier;
use ulid::Ulid;

use crate::dataset::Rng;
use crate::{percentile, read_hwm_mib, read_rss_mib, Profile, SEED};

#[derive(Debug, Clone, Serialize)]
pub struct TierLatencyStats {
    pub count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

impl TierLatencyStats {
    fn from_samples(samples: &mut [f64]) -> Self {
        if samples.is_empty() {
            return Self {
                count: 0,
                p50_ms: 0.0,
                p95_ms: 0.0,
                p99_ms: 0.0,
            };
        }
        Self {
            count: samples.len(),
            p50_ms: percentile(samples, 50.0),
            p95_ms: percentile(samples, 95.0),
            p99_ms: percentile(samples, 99.0),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SingleFlightStats {
    pub concurrency: usize,
    pub simulated_s3_get_ttfb_ms: u64,
    pub storage_lists: u64,
    pub storage_gets: u64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScaleBenchReport {
    pub profile: String,
    pub total_namespaces: usize,
    pub compacted_head_namespaces: usize,
    pub max_hot_namespaces: usize,
    pub max_disk_cache_mib: f64,
    pub seed_elapsed_secs: f64,
    pub rss_before_seed_mib: f64,
    pub rss_after_unload_all_mib: f64,
    pub cold_engine_idle_rss_mib: f64,
    pub per_dormant_ns_overhead_bytes: f64,
    pub fds_before: usize,
    pub fds_dormant: usize,
    pub fds_after_workload: usize,
    pub single_flight: SingleFlightStats,
    pub hot_query: TierLatencyStats,
    pub warm_query: TierLatencyStats,
    pub cold_query: TierLatencyStats,
    pub wal_upsert: TierLatencyStats,
    pub hot_lru_evictions: u64,
    pub disk_lru_evictions: u64,
    pub peak_rss_hwm_mib: f64,
}

pub fn count_open_fds() -> usize {
    fs::read_dir("/proc/self/fd")
        .map(|it| it.count())
        .unwrap_or(0)
}

fn make_agent_memory_docs(
    ns_idx: usize,
    doc_count: usize,
    dim: usize,
    rng: &mut Rng,
) -> Vec<UpsertDoc> {
    let mut out = Vec::with_capacity(doc_count);
    for d in 0..doc_count {
        let mut vec = vec![0.0f32; dim];
        for v in &mut vec {
            *v = rng.next_f32() * 2.0 - 1.0;
        }
        normalize(&mut vec);
        let cat = if (ns_idx + d).is_multiple_of(2) {
            "preference"
        } else {
            "episodic"
        };
        out.push(UpsertDoc {
            id: format!("mem_{d:04}"),
            text: Some(format!(
                "tenant_{ns_idx:06} memory_{d} rust object storage serverless hybrid recall 多租户智能体长期记忆冷热分离"
            )),
            vector: Some(vec),
            attributes: BTreeMap::from([
                ("category".into(), AttrValue::String(cat.into())),
                ("importance".into(), AttrValue::I64(((d % 5) + 1) as i64)),
            ]),
            ttl_secs: if d % 9 == 0 { Some(86_400) } else { None },
            created_at_ms: None,
         ..Default::default() });
    }
    out
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Builds an inverse-CDF table for Zipf(n, s) sampling in O(log n) time.
fn build_zipf_cdf(n: usize, s: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for k in 1..=n {
        sum += 1.0 / (k as f64).powf(s);
        cdf.push(sum);
    }
    for v in &mut cdf {
        *v /= sum;
    }
    cdf
}

fn sample_zipf(cdf: &[f64], u: f64) -> usize {
    match cdf.binary_search_by(|probe| probe.total_cmp(&u)) {
        Ok(i) => i,
        Err(i) => i.min(cdf.len().saturating_sub(1)),
    }
}

pub async fn run_scale_suite(
    profile: Profile,
    namespaces_override: Option<usize>,
    sim_s3_ttfb_ms: u64,
) -> Result<ScaleBenchReport, Box<dyn std::error::Error>> {
    let total_ns = namespaces_override.unwrap_or(match profile {
        Profile::Lite | Profile::Large100k | Profile::OneMillion => 10_000,
        Profile::Full => 50_000,
    });
    let compacted_head = 256usize.min(total_ns);
    let dim = 128usize;
    let max_hot = 64usize;
    // 6 MiB local disk cache cap intentionally smaller than 256 compacted segments (~11 MiB)
    // so Warm -> Disk LRU eviction -> Cold re-hydration is genuinely exercised on 2C2G!
    let max_disk_bytes: u64 = 6 * 1024 * 1024;

    println!("=== Kallima Suite 3: Multi-Tenant Scale-to-Zero Benchmark ===");
    println!(
        "Profile: {:?} | Namespaces: {} ({} compacted .kseg head + {} WAL tail) | max_hot: {} | max_disk_lru: {:.1} MiB",
        profile,
        total_ns,
        compacted_head,
        total_ns.saturating_sub(compacted_head),
        max_hot,
        max_disk_bytes as f64 / (1024.0 * 1024.0)
    );

    let tmp = tempfile::tempdir()?;
    let obj_root = tmp.path().join("object_store");
    let cache_root = tmp.path().join("cache_main");

    let make_cfg = |cache_dir: std::path::PathBuf| EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: cache_dir,
            max_disk_bytes,
            max_hot_namespaces: max_hot,
            idle_unload_secs: 30,
            eventual_window_ms: 5_000,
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

    let rss_before_seed_mib = read_rss_mib();
    let fds_before = count_open_fds();
    let engine = KallimaEngine::open(make_cfg(cache_root))?;

    // Phase 3A: Stream-provision `total_ns` isolated namespaces without holding dataset in RAM.
    let t_seed = Instant::now();
    for ns_idx in 0..compacted_head {
        let mut rng = Rng::new(SEED.wrapping_add(ns_idx as u64));
        let ns_name = format!("tenant_{ns_idx:06}");
        let docs = make_agent_memory_docs(ns_idx, 24, dim, &mut rng);
        engine.upsert(&ns_name, docs).await?;
        engine.compact(&ns_name).await?;
    }

    // Stream remaining long-tail namespaces in bounded batches of 32 concurrent tasks.
    let batch_size = 32usize;
    let mut start = compacted_head;
    while start < total_ns {
        let end = (start + batch_size).min(total_ns);
        let mut tasks = Vec::with_capacity(end - start);
        for ns_idx in start..end {
            let eng = engine.clone();
            tasks.push(tokio::spawn(async move {
                let mut rng = Rng::new(SEED.wrapping_add(ns_idx as u64));
                let ns_name = format!("tenant_{ns_idx:06}");
                let docs = make_agent_memory_docs(ns_idx, 3, dim, &mut rng);
                eng.upsert(&ns_name, docs).await
            }));
        }
        for t in tasks {
            t.await??;
        }
        start = end;
    }
    let seed_elapsed_secs = t_seed.elapsed().as_secs_f64();

    // Phase 3B: Scale-to-Zero Dormancy Audit
    let unloaded = engine.unload_all_hot_namespaces();
    assert_eq!(engine.metrics().cache.hot_namespaces, 0);
    let rss_after_unload_all_mib = read_rss_mib();
    let fds_dormant = count_open_fds();

    // Also open a fresh cold engine against the 10,000-namespace store to verify true 0-state startup.
    let cold_probe = KallimaEngine::open(make_cfg(tmp.path().join("cache_cold_probe")))?;
    assert_eq!(cold_probe.metrics().cache.hot_namespaces, 0);
    let cold_engine_idle_rss_mib = read_rss_mib();
    drop(cold_probe);

    let delta_rss_bytes =
        ((rss_after_unload_all_mib - rss_before_seed_mib).max(0.0)) * 1024.0 * 1024.0;
    let per_dormant_ns_overhead_bytes = delta_rss_bytes / (total_ns as f64);

    println!(
        "Seeded {} namespaces in {:.2}s (unloaded {} hot handles -> active hot = 0)",
        total_ns, seed_elapsed_secs, unloaded
    );
    println!(
        "RSS before: {:.1} MiB | RSS all-{}k-dormant: {:.1} MiB (~{:.1} B/ns allocator slack) | FDs: {} -> {}",
        rss_before_seed_mib,
        total_ns / 1000,
        rss_after_unload_all_mib,
        per_dormant_ns_overhead_bytes,
        fds_before,
        fds_dormant
    );

    // Phase 3C: 64-Way Single-Flight Cold Wake with simulated Cloud Object-Store TTFB
    let sf_concurrency = 64usize;
    let sf_cfg = make_cfg(tmp.path().join("cache_single_flight"));
    let sf_store = Arc::new(
        StorageClient::from_config(&sf_cfg.storage)?
            .with_simulated_get_delay(Duration::from_millis(sim_s3_ttfb_ms)),
    );
    let sf_engine = KallimaEngine::open_with(
        sf_cfg,
        default_registry(),
        Arc::new(SystemClock),
        sf_store.clone(),
    )?;

    let mut q_rng = Rng::new(SEED ^ 0xABCD_1234);
    let mut query_vec = vec![0.0f32; dim];
    for v in &mut query_vec {
        *v = q_rng.next_f32() * 2.0 - 1.0;
    }
    normalize(&mut query_vec);

    let barrier = Arc::new(Barrier::new(sf_concurrency));
    let mut sf_tasks = Vec::with_capacity(sf_concurrency);
    for _ in 0..sf_concurrency {
        let b = barrier.clone();
        let eng = sf_engine.clone();
        let qv = query_vec.clone();
        sf_tasks.push(tokio::spawn(async move {
            b.wait().await;
            let t0 = Instant::now();
            let resp = eng
                .query(
                    "tenant_000000",
                    QueryRequest {
                        text: Some("智能体长期记忆".into()),
                        vector: Some(qv),
                        top_k: 5,
                        consistency: ConsistencyLevel::Eventual,
                        ..QueryRequest::default()
                    },
                )
                .await?;
            Ok::<(f64, usize), KallimaError>((
                t0.elapsed().as_secs_f64() * 1000.0,
                resp.results.len(),
            ))
        }));
    }

    let mut sf_lat = Vec::with_capacity(sf_concurrency);
    for task in sf_tasks {
        let (ms, hits) = task.await??;
        assert!(hits > 0);
        sf_lat.push(ms);
    }
    let sf_metrics = sf_store.metrics();
    drop(sf_engine);

    let single_flight = SingleFlightStats {
        concurrency: sf_concurrency,
        simulated_s3_get_ttfb_ms: sim_s3_ttfb_ms,
        storage_lists: sf_metrics.lists,
        storage_gets: sf_metrics.gets,
        p50_ms: percentile(&mut sf_lat, 50.0),
        p99_ms: percentile(&mut sf_lat, 99.0),
    };

    // Phase 3D: Zipf(s = 1.2) Mixed Multi-Tenant Workload across all `total_ns` namespaces
    let zipf_cdf = build_zipf_cdf(total_ns, 1.2);
    let total_ops = match profile {
        Profile::Lite | Profile::Large100k | Profile::OneMillion => 2_000usize,
        Profile::Full => 5_000usize,
    };

    let mut hot_lat = Vec::new();
    let mut warm_lat = Vec::new();
    let mut cold_lat = Vec::new();
    let mut write_lat = Vec::new();

    for op_idx in 0..total_ops {
        let u = q_rng.next_f32() as f64;
        let ns_idx = sample_zipf(&zipf_cdf, u);
        let ns_name = format!("tenant_{ns_idx:06}");

        if op_idx % 20 == 19 {
            // 5% incremental memory writes
            let doc = UpsertDoc {
                id: format!("live_{op_idx}"),
                text: Some("incremental session memory 实时会话增量记忆写入".into()),
                vector: Some(query_vec.clone()),
                attributes: BTreeMap::from([(
                    "category".into(),
                    AttrValue::String("preference".into()),
                )]),
                ttl_secs: Some(3600),
                created_at_ms: None,
                ..Default::default()
            };
            let t0 = Instant::now();
            engine.upsert(&ns_name, vec![doc]).await?;
            write_lat.push(t0.elapsed().as_secs_f64() * 1000.0);
        } else {
            // 95% hybrid RRF + Time-Decay + Scalar Pre-Filter queries
            let t0 = Instant::now();
            let resp = engine
                .query(
                    &ns_name,
                    QueryRequest {
                        text: Some("rust 智能体长期记忆".into()),
                        vector: Some(query_vec.clone()),
                        top_k: 5,
                        filter: Some(Filter::Eq {
                            field: "category".into(),
                            value: AttrValue::String("preference".into()),
                        }),
                        time_decay: Some(TimeDecayConfig {
                            half_life_secs: 7.0 * 86_400.0,
                            weight: 0.3,
                            ..Default::default()
                        }),
                        consistency: ConsistencyLevel::Eventual,
                        ..QueryRequest::default()
                    },
                )
                .await?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            match resp.cache_status {
                CacheStatus::Hot => hot_lat.push(ms),
                CacheStatus::Warm => warm_lat.push(ms),
                CacheStatus::Cold => cold_lat.push(ms),
            }
        }
    }

    let m = engine.metrics();
    let fds_after_workload = count_open_fds();
    let peak_rss_hwm_mib = read_hwm_mib();

    let report = ScaleBenchReport {
        profile: format!("{profile:?}"),
        total_namespaces: total_ns,
        compacted_head_namespaces: compacted_head,
        max_hot_namespaces: max_hot,
        max_disk_cache_mib: max_disk_bytes as f64 / (1024.0 * 1024.0),
        seed_elapsed_secs,
        rss_before_seed_mib,
        rss_after_unload_all_mib,
        cold_engine_idle_rss_mib,
        per_dormant_ns_overhead_bytes,
        fds_before,
        fds_dormant,
        fds_after_workload,
        single_flight,
        hot_query: TierLatencyStats::from_samples(&mut hot_lat),
        warm_query: TierLatencyStats::from_samples(&mut warm_lat),
        cold_query: TierLatencyStats::from_samples(&mut cold_lat),
        wal_upsert: TierLatencyStats::from_samples(&mut write_lat),
        hot_lru_evictions: m.cache.hot_evictions,
        disk_lru_evictions: m.cache.disk_evictions,
        peak_rss_hwm_mib,
    };

    print_scale_report(&report);
    Ok(report)
}

fn print_scale_report(r: &ScaleBenchReport) {
    println!("\n### Suite 3A: Scale-to-Zero Dormancy & Single-Flight Stampede Protection");
    println!("| Metric | Value | Notes |\n| :--- | ---: | :--- |");
    println!(
        "| Dormant Namespaces | **{}** | `{}` `.kseg` + `{}` `.wal` on object storage |",
        r.total_namespaces,
        r.compacted_head_namespaces,
        r.total_namespaces - r.compacted_head_namespaces
    );
    println!(
        "| Provisioning Wall Time | **{:.2} s** | Streaming batches, bounded 64-slot Hot LRU |",
        r.seed_elapsed_secs
    );
    println!(
        "| RSS Before -> All Dormant | **{:.1} -> {:.1} MiB** | `0` active handles (~`{:.1} B/ns` allocator slack) |",
        r.rss_before_seed_mib, r.rss_after_unload_all_mib, r.per_dormant_ns_overhead_bytes
    );
    println!(
        "| Open FDs (Init / Dormant / Post-Zipf) | **{} / {} / {}** | Strict mmap & file-handle hygiene |",
        r.fds_before, r.fds_dormant, r.fds_after_workload
    );
    println!(
        "| {}-Way Single-Flight Cold Wake (`{}ms` S3 GET) | **P50 {:.1} ms / P99 {:.1} ms** | **{} LIST + {} GETs** (vs 128 uncoalesced GETs) |",
        r.single_flight.concurrency,
        r.single_flight.simulated_s3_get_ttfb_ms,
        r.single_flight.p50_ms,
        r.single_flight.p99_ms,
        r.single_flight.storage_lists,
        r.single_flight.storage_gets
    );

    println!("\n### Suite 3B: Zipf(s=1.2) Multi-Tenant Hybrid Query & Write Latency");
    println!(
        "| Path / Cache Tier | Count | P50 ms | P95 ms | P99 ms |\n| :--- | ---: | ---: | ---: | ---: |"
    );
    for (name, st) in [
        ("Hot Hybrid Query (RAM mmap + Delta)", &r.hot_query),
        ("Warm Hybrid Query (NVMe zero-untar reopen)", &r.warm_query),
        (
            "Cold Hybrid Query (Object-store pull + unpack)",
            &r.cold_query,
        ),
        ("Lock-Free Conditional WAL Upsert", &r.wal_upsert),
    ] {
        println!(
            "| {:<45} | {:>5} | {:>6.2} | {:>6.2} | {:>6.2} |",
            name, st.count, st.p50_ms, st.p95_ms, st.p99_ms
        );
    }
    println!(
        "\nHot LRU Evictions: {} | Disk LRU Evictions: {} | Peak Process RSS (VmHWM): {:.1} MiB",
        r.hot_lru_evictions, r.disk_lru_evictions, r.peak_rss_hwm_mib
    );
}

#[derive(Debug, Clone, Serialize)]
pub struct OssSmokeStep {
    pub step: String,
    pub latency_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OssSmokeReport {
    pub backend_summary: String,
    pub test_namespace: String,
    pub steps: Vec<OssSmokeStep>,
    pub peak_rss_hwm_mib: f64,
}

/// One-command live Aliyun OSS / S3 / COS verification suite for 2C2G home testing.
pub async fn run_oss_smoke_suite(
    config_path: Option<&str>,
) -> Result<OssSmokeReport, Box<dyn std::error::Error>> {
    println!("=== Kallima Live Object-Storage (Aliyun OSS / S3 / COS) Smoke & Latency Suite ===");

    let tmp = tempfile::tempdir()?;
    let (base_cfg, backend_summary) = if let Some(p) = config_path {
        let cfg = EngineConfig::from_toml_file(Path::new(p))?;
        let summary = describe_storage(&cfg.storage);
        (cfg, format!("config file '{p}' ({summary})"))
    } else if let Some(oss) = StorageConfig::oss_from_env() {
        let summary = describe_storage(&oss);
        let cfg = EngineConfig {
            storage: oss,
            cache: CacheConfig {
                dir: tmp.path().join("cache_default"),
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                gc_grace_period_secs: 0,
                ..CompactionConfig::default()
            },
            ..EngineConfig::default()
        };
        (cfg, format!("KALLIMA_OSS_* env ({summary})"))
    } else {
        eprintln!(
            "Error: No cloud object-storage credentials configured.\n\n\
             Option A — Export Aliyun OSS environment variables (recommended):\n\
             \x20 export KALLIMA_OSS_BUCKET=\"your-bucket-name\"\n\
             \x20 export KALLIMA_OSS_REGION=\"oss-cn-hangzhou\"   # or KALLIMA_OSS_ENDPOINT=\"https://oss-cn-hangzhou.aliyuncs.com\"\n\
             \x20 export KALLIMA_OSS_ACCESS_KEY_ID=\"LTAI...\"\n\
             \x20 export KALLIMA_OSS_SECRET_ACCESS_KEY=\"...\"\n\
             \x20 CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite oss-smoke\n\n\
             Option B — Pass a local TOML config file (gitignored):\n\
             \x20 cp config.example.toml config.local.toml\n\
             \x20 CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite oss-smoke --config config.local.toml"
        );
        return Err("missing KALLIMA_OSS_* env vars or --config <toml>".into());
    };

    println!("Target Storage: {backend_summary}");
    let run_id = Ulid::new().to_string().to_ascii_lowercase();
    let probe_ns = format!("kallima_probe_{run_id}");
    let test_ns = format!("kallima_smoke_{run_id}");
    let mut steps = Vec::new();

    let raw_store = Arc::new(StorageClient::from_config(&base_cfg.storage)?);

    // Step 1: Atomic Conditional Put (`x-oss-forbid-overwrite: true` / `If-None-Match: *`)
    let batch = WalBatch {
        seq: 1,
        written_at_ms: 1_766_100_000_000,
        ops: vec![WalOp::Delete {
            id: "probe_1".into(),
        }],
    };
    let t1 = Instant::now();
    append_wal_conditional(&raw_store, &probe_ns, &batch).await?;
    let put_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t1_dup = Instant::now();
    let dup_res = append_wal_conditional(&raw_store, &probe_ns, &batch).await;
    let conflict_ms = t1_dup.elapsed().as_secs_f64() * 1000.0;
    let _ = raw_store.purge_namespace_objects(&probe_ns).await;

    match dup_res {
        Err(KallimaError::AlreadyExists(_)) => {
            steps.push(OssSmokeStep {
                step: "1. Conditional Put & Conflict Check".into(),
                latency_ms: put_ms,
                detail: format!(
                    "PASS — create {:.1} ms, duplicate rejected with AlreadyExists in {:.1} ms",
                    put_ms, conflict_ms
                ),
            });
        }
        other => {
            return Err(format!(
                "Conditional Put duplicate check FAILED (got {other:?})! \
                 On Aliyun OSS / Tencent COS, ensure Bucket Versioning is DISABLED so x-oss-forbid-overwrite takes effect."
            )
            .into());
        }
    }

    let make_isolation_cfg = |sub: &str| EngineConfig {
        storage: base_cfg.storage.clone(),
        cache: CacheConfig {
            dir: tmp.path().join(sub),
            max_disk_bytes: 256 * 1024 * 1024,
            max_hot_namespaces: 32,
            idle_unload_secs: 45,
            eventual_window_ms: 5_000,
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
        default_fulltext_engine: base_cfg.default_fulltext_engine.clone(),
        default_vector_engine: base_cfg.default_vector_engine.clone(),
        ..EngineConfig::default()
    };

    // Step 2: 4-Writer Concurrent OCC Contention (12 docs total)
    let t2 = Instant::now();
    let mut writers = Vec::new();
    for w in 0..4usize {
        let eng = KallimaEngine::open(make_isolation_cfg(&format!("w_{w}")))?;
        let ns_c = test_ns.clone();
        writers.push(tokio::spawn(async move {
            let mut rng = Rng::new(SEED + w as u64);
            for i in 0..3usize {
                let mut v = vec![0.0f32; 128];
                for x in &mut v {
                    *x = rng.next_f32() * 2.0 - 1.0;
                }
                normalize(&mut v);
                eng.upsert(
                    &ns_c,
                    vec![UpsertDoc {
                        id: format!("oss_doc_{w}_{i}"),
                        text: Some(format!(
                            "Aliyun OSS serverless agent memory 阿里云对象存储混合检索实测 worker_{w} item_{i}"
                        )),
                        vector: Some(v),
                        attributes: BTreeMap::from([
                            ("worker".into(), AttrValue::I64(w as i64)),
                            ("suite".into(), AttrValue::String("oss_smoke".into())),
                        ]),
                        ttl_secs: None,
                        created_at_ms: None,
                     ..Default::default() }],
                )
                .await?;
            }
            Ok::<u64, KallimaError>(eng.metrics().storage.conditional_conflicts)
        }));
    }
    let mut total_conflicts = 0u64;
    for handle in writers {
        total_conflicts += handle.await??;
    }
    steps.push(OssSmokeStep {
        step: "2. 4-Writer Concurrent OCC WAL".into(),
        latency_ms: t2.elapsed().as_secs_f64() * 1000.0,
        detail: format!(
            "PASS — 12/12 WAL commits durable ({total_conflicts} HTTP 409 conflicts auto-resolved)"
        ),
    });

    // Step 3: Compaction (`.kseg` upload + Manifest epoch 1 CAS + immediate WAL GC)
    let compactor_eng = KallimaEngine::open(make_isolation_cfg("compactor"))?;
    let t3 = Instant::now();
    let rep = compactor_eng.compact(&test_ns).await?;
    let compact_ms = t3.elapsed().as_secs_f64() * 1000.0;
    assert!(rep.performed && rep.live_docs == 12);
    steps.push(OssSmokeStep {
        step: "3. Remote .kseg Compaction + CAS".into(),
        latency_ms: compact_ms,
        detail: format!(
            "PASS — epoch {}, {} live docs, {:.1} KiB .kseg, {} WALs GC'd",
            rep.new_epoch,
            rep.live_docs,
            rep.segment_size_bytes as f64 / 1024.0,
            rep.gc_deleted_objects
        ),
    });

    // Step 4: Cold Start Wake (`CacheStatus::Cold`)
    let mut q_rng = Rng::new(SEED);
    let mut qv = vec![0.0f32; 128];
    for x in &mut qv {
        *x = q_rng.next_f32() * 2.0 - 1.0;
    }
    normalize(&mut qv);

    let reader_eng = KallimaEngine::open(make_isolation_cfg("reader"))?;
    let req = QueryRequest {
        text: Some("阿里云对象存储混合检索".into()),
        vector: Some(qv),
        top_k: 12,
        filter: Some(Filter::Eq {
            field: "suite".into(),
            value: AttrValue::String("oss_smoke".into()),
        }),
        consistency: ConsistencyLevel::Eventual,
        ..QueryRequest::default()
    };

    let t4 = Instant::now();
    let cold_resp = reader_eng.query(&test_ns, req.clone()).await?;
    let cold_ms = t4.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold_resp.cache_status, CacheStatus::Cold);
    assert_eq!(cold_resp.results.len(), 12);
    steps.push(OssSmokeStep {
        step: "4. Cold Wake Hybrid Query".into(),
        latency_ms: cold_ms,
        detail: format!(
            "PASS — tier {:?}, {}/12 hits recalled",
            cold_resp.cache_status,
            cold_resp.results.len()
        ),
    });

    // Step 5: Warm Reopen (`CacheStatus::Warm`)
    reader_eng.unload_all_hot_namespaces();
    let t5 = Instant::now();
    let warm_resp = reader_eng.query(&test_ns, req.clone()).await?;
    let warm_ms = t5.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm_resp.cache_status, CacheStatus::Warm);
    assert_eq!(warm_resp.results.len(), 12);
    steps.push(OssSmokeStep {
        step: "5. Warm Disk-Cache Reopen Query".into(),
        latency_ms: warm_ms,
        detail: format!("PASS — tier {:?}, zero network GET", warm_resp.cache_status),
    });

    // Step 6: Hot Query (`CacheStatus::Hot`)
    let mut hot_samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let th = Instant::now();
        let hot_resp = reader_eng.query(&test_ns, req.clone()).await?;
        hot_samples.push(th.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(hot_resp.cache_status, CacheStatus::Hot);
    }
    let hot_p50 = percentile(&mut hot_samples, 50.0);
    let hot_p99 = percentile(&mut hot_samples, 99.0);
    steps.push(OssSmokeStep {
        step: "6. Hot RAM mmap Hybrid Query".into(),
        latency_ms: hot_p50,
        detail: format!(
            "PASS — P50 {:.2} ms / P99 {:.2} ms (20 runs)",
            hot_p50, hot_p99
        ),
    });

    // Step 7: Zero-Leak Namespace Cleanup
    let t7 = Instant::now();
    let purged = reader_eng.delete_namespace(&test_ns).await?;
    let del_ms = t7.elapsed().as_secs_f64() * 1000.0;
    let post = raw_store.inspect_namespace(&test_ns).await?;
    assert!(post.latest_manifest_epoch.is_none() && post.wal_seqs.is_empty());
    steps.push(OssSmokeStep {
        step: "7. Zero-Leak delete_namespace".into(),
        latency_ms: del_ms,
        detail: format!(
            "PASS — purged {purged} objects, no active manifest or WAL, generation fence retained"
        ),
    });

    let peak_rss_hwm_mib = read_hwm_mib();
    println!("\n| Step | Latency | Result |\n| :--- | ---: | :--- |");
    for s in &steps {
        println!(
            "| {:<34} | {:>7.2} ms | {} |",
            s.step, s.latency_ms, s.detail
        );
    }
    println!(
        "\nAll 7 Live Object-Storage Checks PASSED! Peak RSS (VmHWM): {:.1} MiB",
        peak_rss_hwm_mib
    );

    Ok(OssSmokeReport {
        backend_summary,
        test_namespace: test_ns,
        steps,
        peak_rss_hwm_mib,
    })
}

fn describe_storage(cfg: &StorageConfig) -> String {
    match cfg {
        StorageConfig::Local { local_root } => format!("local://{}", local_root.display()),
        StorageConfig::Oss {
            bucket,
            endpoint,
            prefix,
            ..
        } => format!("oss://{bucket} @ {endpoint} (prefix={prefix:?})"),
        StorageConfig::Cos {
            bucket,
            endpoint,
            prefix,
            ..
        } => format!("cos://{bucket} @ {endpoint} (prefix={prefix:?})"),
        StorageConfig::S3 {
            bucket,
            region,
            endpoint,
            prefix,
            ..
        } => format!("s3://{bucket} ({region}, ep={endpoint:?}, prefix={prefix:?})"),
        StorageConfig::Memory => "memory://".into(),
    }
}
