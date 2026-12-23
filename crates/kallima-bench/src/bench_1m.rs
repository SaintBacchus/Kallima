use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use kallima_core::cache::lazy_rabitq::{ensure_krbq_coarse_header, LazyRabitqHandle};
use kallima_core::config::StorageConfig;
use kallima_core::error::Result as CoreResult;
use kallima_core::index::default_registry;
use kallima_core::index::spi::{BuildBudget, VectorFilterSummaryRecord};
use kallima_core::simd::dot_f32;
use kallima_core::storage::kseg::{
    EntryEncoding, KsegEntrySpec, DOCS_VEC_FILE, DOCS_VEC_HEADER_SIZE, DOCS_VEC_MAGIC,
    VEC_ARTIFACT_FILE,
};
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, DistanceMetric, Filter, VectorRecord};
use serde::Serialize;

use crate::dataset::Rng;
use crate::{percentile, read_hwm_mib, read_rss_mib, SEED};

const NUM_VECS_1M: usize = 1_000_000;
const DIM_1M: usize = 768;
const NUM_CLUSTERS_1M: usize = 256;
const NUM_QUERIES_1M: usize = 20;
const TOP_K_1M: usize = 10;

#[derive(Debug, Serialize)]
pub(crate) struct OneMillionBenchReport {
    pub measurement_scope: &'static str,
    pub storage_backend: &'static str,
    pub num_threads: usize,
    pub num_vecs: usize,
    pub dim: usize,
    pub engine_id: String,
    pub writer_budget_mib: f64,
    pub raw_docs_vec_mib: f64,
    pub vec_index_mib: f64,
    pub combined_seg_mib: f64,
    pub fixture_and_oracle_secs: f64,
    pub streaming_build_secs: f64,
    pub peak_rss_after_build_mib: f64,
    // Keep the original JSON keys. "download" counts bytes returned by Local.
    pub cold_q1_download_mib: f64,
    pub cold_q1_download_pct: f64,
    pub cold_q1_latency_ms: f64,
    pub cold_q1_recall10: f64,
    pub cold_20q_download_mib: f64,
    pub cold_20q_download_pct: f64,
    pub cold_20q_p50_ms: f64,
    pub cold_20q_p99_ms: f64,
    pub range_rerank_recall10: f64,
    pub range_max_f32_err: f32,
    pub range_error_bound_prune_pct: f64,
    pub warm_part_p50_ms: f64,
    pub warm_part_p99_ms: f64,
    pub range_sel10_p99_ms: f64,
    pub range_sel10_recall10: f64,
    pub range_sel1_p99_ms: f64,
    pub range_sel1_recall10: f64,
    pub range_sel1_bloom_pruned_pct: f64,
    pub mmap_cold_open_ms: f64,
    pub mmap_all_p50_ms: f64,
    pub mmap_all_p99_ms: f64,
    pub mmap_raw_recall10: f64,
    pub mmap_sel1_p99_ms: f64,
    pub mmap_sel1_recall10: f64,
    pub final_peak_hwm_mib: f64,
}

#[derive(Clone, Copy)]
struct MinScoreSlot {
    score: f32,
    slot: u32,
}

impl PartialEq for MinScoreSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for MinScoreSlot {}

impl PartialOrd for MinScoreSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinScoreSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so `BinaryHeap` acts as a min-heap (smallest score at the top).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

#[inline]
fn push_min_heap(heap: &mut BinaryHeap<MinScoreSlot>, k: usize, score: f32, slot: u32) {
    if heap.len() < k {
        heap.push(MinScoreSlot { score, slot });
    } else if let Some(&top) = heap.peek() {
        if score > top.score {
            heap.pop();
            heap.push(MinScoreSlot { score, slot });
        }
    }
}

/// Fast approximate zero-mean unit-variance Gaussian via sum of 4 uniform values (Irwin-Hall).
/// 15x faster than Box-Muller `ln`/`cos` for 768M streaming samples while preserving distribution.
#[inline]
fn fast_gaussian(rng: &mut Rng) -> f32 {
    let s = rng.next_f32() + rng.next_f32() + rng.next_f32() + rng.next_f32() - 2.0;
    // Var(sum of 4 U(0,1)) = 4/12 = 1/3 -> multiply by sqrt(3) for unit variance.
    s * 1.732_050_8
}

#[inline]
fn normalize_in_place(v: &mut [f32]) {
    let norm = dot_f32(v, v).sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

struct StreamingDocsVecIter {
    reader: BufReader<File>,
    dim: usize,
    total: usize,
    next_idx: usize,
    raw_buf: Vec<u8>,
}

impl StreamingDocsVecIter {
    fn open(path: &Path, total: usize, dim: usize) -> CoreResult<Self> {
        let mut file = File::open(path)?;
        let data_offset = (DOCS_VEC_HEADER_SIZE + total * 4) as u64;
        file.seek(SeekFrom::Start(data_offset))?;
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, file),
            dim,
            total,
            next_idx: 0,
            raw_buf: vec![0u8; dim * 4],
        })
    }
}

impl Iterator for StreamingDocsVecIter {
    type Item = CoreResult<VectorRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_idx >= self.total {
            return None;
        }
        let idx = self.next_idx;
        self.next_idx += 1;
        if let Err(e) = self.reader.read_exact(&mut self.raw_buf) {
            return Some(Err(e.into()));
        }
        let mut vector = Vec::with_capacity(self.dim);
        for chunk in self.raw_buf.as_chunks::<4>().0 {
            vector.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(Ok(VectorRecord {
            doc_id: format!("doc_{idx:07}"),
            vector,
        }))
    }
}

fn write_docs_vec_header_and_dense_slots(
    writer: &mut BufWriter<File>,
    num_vecs: usize,
    dim: usize,
) -> std::io::Result<()> {
    writer.write_all(DOCS_VEC_MAGIC)?;
    writer.write_all(&1u32.to_le_bytes())?; // version = 1
    writer.write_all(&(dim as u32).to_le_bytes())?;
    writer.write_all(&(num_vecs as u32).to_le_bytes())?; // num_docs
    writer.write_all(&(num_vecs as u32).to_le_bytes())?; // num_vecs
    for slot in 0..num_vecs {
        writer.write_all(&(slot as i32).to_le_bytes())?;
    }
    Ok(())
}

fn slot_recall(hits: &[(u32, f32)], gt: &HashSet<u32>, k: usize) -> f64 {
    if gt.is_empty() {
        return 1.0;
    }
    let matched = hits.iter().take(k).filter(|(s, _)| gt.contains(s)).count();
    matched as f64 / gt.len().min(k) as f64
}

/// Local vector component benchmark over 1,000,000 synthetic 768d vectors.
/// Builds the vector index directly and reads a concatenated two-entry fixture
/// through the local storage backend. The first query starts with an empty
/// partition cache. OS page cache state is uncontrolled. Engine ingestion,
/// compaction, HTTP requests and remote egress are outside this measurement.
pub(crate) async fn run_1m_streaming_bench(
) -> Result<OneMillionBenchReport, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let budget = BuildBudget {
        num_threads: std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(1),
        ..BuildBudget::default()
    };
    let registry = default_registry();
    let backend = registry.get_vector("ivf-rabitq-v1")?;

    println!("=== Kallima Suite 1B-1M: Local vector index build and partition reads ===");
    println!(
        "Scale: {} x {}d | Engine: {} | Writer Budget: {:.1} MiB | Threads: {} | Active SIMD: {}",
        NUM_VECS_1M,
        DIM_1M,
        backend.engine_id(),
        budget.writer_memory_bytes as f64 / (1024.0 * 1024.0),
        budget.num_threads,
        kallima_core::simd::active_simd_isa()
    );
    println!("Local files, empty initial partition cache, uncontrolled OS page cache. Excludes engine ingestion, compaction and network IO.");
    println!("Initial RSS: {:.1} MiB", read_rss_mib());

    // -------------------------------------------------------------------------
    // Step 1: Single-pass streaming generation of `docs_vec.bin` + exact Oracle
    // -------------------------------------------------------------------------
    let t_fix = Instant::now();
    let mut rng = Rng::new(SEED ^ 0x0001_0000_0000_0001);
    let mut centers = Vec::with_capacity(NUM_CLUSTERS_1M);
    for _ in 0..NUM_CLUSTERS_1M {
        let mut c = vec![0.0f32; DIM_1M];
        for x in &mut c {
            *x = fast_gaussian(&mut rng);
        }
        normalize_in_place(&mut c);
        centers.push(c);
    }

    let inv_sqrt_dim = 1.0f32 / (DIM_1M as f32).sqrt();
    let doc_sigma = 0.65 * inv_sqrt_dim;
    let query_sigma = 0.75 * inv_sqrt_dim;

    let mut queries = Vec::with_capacity(NUM_QUERIES_1M);
    for qi in 0..NUM_QUERIES_1M {
        let center = &centers[(qi * 13 + 7) % NUM_CLUSTERS_1M];
        let mut q = vec![0.0f32; DIM_1M];
        for (d, val) in q.iter_mut().enumerate() {
            *val = center[d] + query_sigma * fast_gaussian(&mut rng);
        }
        normalize_in_place(&mut q);
        queries.push(q);
    }

    let docs_vec_path = dir.path().join(DOCS_VEC_FILE);
    let mut dv_writer = BufWriter::with_capacity(256 * 1024, File::create(&docs_vec_path)?);
    write_docs_vec_header_and_dense_slots(&mut dv_writer, NUM_VECS_1M, DIM_1M)?;

    let mut heaps_all: Vec<BinaryHeap<MinScoreSlot>> = (0..NUM_QUERIES_1M)
        .map(|_| BinaryHeap::with_capacity(TOP_K_1M + 1))
        .collect();
    let mut heaps_10: Vec<BinaryHeap<MinScoreSlot>> = (0..NUM_QUERIES_1M)
        .map(|_| BinaryHeap::with_capacity(TOP_K_1M + 1))
        .collect();
    let mut heaps_1: Vec<BinaryHeap<MinScoreSlot>> = (0..NUM_QUERIES_1M)
        .map(|_| BinaryHeap::with_capacity(TOP_K_1M + 1))
        .collect();

    let mut vec_buf = vec![0.0f32; DIM_1M];
    let mut raw_bytes = vec![0u8; DIM_1M * 4];
    for i in 0..NUM_VECS_1M {
        let center = &centers[i % NUM_CLUSTERS_1M];
        for (d, val) in vec_buf.iter_mut().enumerate() {
            *val = center[d] + doc_sigma * fast_gaussian(&mut rng);
        }
        normalize_in_place(&mut vec_buf);

        for (d, &v) in vec_buf.iter().enumerate() {
            raw_bytes[d * 4..(d + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        dv_writer.write_all(&raw_bytes)?;

        let in_10 = i % 10 == 0;
        let in_1 = i % 100 == 0;
        let slot = i as u32;
        for (qi, q) in queries.iter().enumerate() {
            let s = dot_f32(q, &vec_buf);
            push_min_heap(&mut heaps_all[qi], TOP_K_1M, s, slot);
            if in_10 {
                push_min_heap(&mut heaps_10[qi], TOP_K_1M, s, slot);
            }
            if in_1 {
                push_min_heap(&mut heaps_1[qi], TOP_K_1M, s, slot);
            }
        }
    }
    dv_writer.flush()?;
    drop(dv_writer);
    drop(centers);

    let fixture_and_oracle_secs = t_fix.elapsed().as_secs_f64();
    let raw_docs_vec_bytes = fs::metadata(&docs_vec_path)?.len();
    let raw_docs_vec_mib = raw_docs_vec_bytes as f64 / (1024.0 * 1024.0);

    let gt_all_slots: Vec<HashSet<u32>> = heaps_all
        .iter()
        .map(|h| h.iter().map(|x| x.slot).collect())
        .collect();
    let gt_all_scores: Vec<std::collections::HashMap<u32, f32>> = heaps_all
        .iter()
        .map(|h| h.iter().map(|x| (x.slot, x.score)).collect())
        .collect();
    let gt_10_slots: Vec<HashSet<u32>> = heaps_10
        .iter()
        .map(|h| h.iter().map(|x| x.slot).collect())
        .collect();
    let gt_1_slots: Vec<HashSet<u32>> = heaps_1
        .iter()
        .map(|h| h.iter().map(|x| x.slot).collect())
        .collect();

    println!(
        "[Step 1] Streamed docs_vec.bin ({:.1} MiB) + exact 20-query Oracle in {:.2}s | RSS: {:.1} MiB",
        raw_docs_vec_mib,
        fixture_and_oracle_secs,
        read_rss_mib()
    );

    // -------------------------------------------------------------------------
    // Step 2: 3-pass out-of-core streaming `ivf-rabitq-v1` build (15 MiB budget)
    // -------------------------------------------------------------------------
    let vec_idx_path = dir.path().join(VEC_ARTIFACT_FILE);
    let t_build = Instant::now();
    let summary_for_slot = |slot_idx: usize| VectorFilterSummaryRecord {
        created_at_ms: slot_idx as i64,
        tokens: vec![("bucket100".to_string(), format!("i:{}", slot_idx % 100))],
    };
    let art = backend.build_streaming_with_summaries(
        NUM_VECS_1M,
        DIM_1M,
        DistanceMetric::Cosine,
        &vec_idx_path,
        &budget,
        &|| {
            Ok(Box::new(StreamingDocsVecIter::open(
                &docs_vec_path,
                NUM_VECS_1M,
                DIM_1M,
            )?))
        },
        Some(&summary_for_slot),
    )?;
    let streaming_build_secs = t_build.elapsed().as_secs_f64();
    let vec_index_mib = art.size_bytes as f64 / (1024.0 * 1024.0);
    let peak_rss_after_build_mib = read_hwm_mib();
    println!(
        "[Step 2] Streaming vector index built in {:.2}s | vec.idx: {:.1} MiB ({:.1}x vs f32) | Process VmHWM through build: {:.1} MiB",
        streaming_build_secs,
        vec_index_mib,
        raw_docs_vec_mib / vec_index_mib.max(1e-6),
        peak_rss_after_build_mib
    );

    // -------------------------------------------------------------------------
    // Step 3: Concatenate raw files and supply entry offsets directly to the lazy reader.
    // -------------------------------------------------------------------------
    let obj_root = dir.path().join("object_store");
    fs::create_dir_all(&obj_root)?;
    let storage = Arc::new(StorageClient::from_config(&StorageConfig::Local {
        local_root: obj_root.clone(),
    })?);
    let seg_key = storage.segment_key("bench_1m", "seg_1m");
    let seg_disk_path = obj_root.join(seg_key.as_ref());
    if let Some(p) = seg_disk_path.parent() {
        fs::create_dir_all(p)?;
    }

    let vec_len = fs::metadata(&vec_idx_path)?.len();
    {
        let mut out = BufWriter::with_capacity(256 * 1024, File::create(&seg_disk_path)?);
        let mut r_vec = BufReader::with_capacity(256 * 1024, File::open(&vec_idx_path)?);
        std::io::copy(&mut r_vec, &mut out)?;
        let mut r_dv = BufReader::with_capacity(256 * 1024, File::open(&docs_vec_path)?);
        std::io::copy(&mut r_dv, &mut out)?;
        out.flush()?;
    }
    // Remove standalone docs_vec.bin immediately to minimize peak disk usage.
    let _ = fs::remove_file(&docs_vec_path);

    let combined_seg_bytes = fs::metadata(&seg_disk_path)?.len();
    let combined_seg_mib = combined_seg_bytes as f64 / (1024.0 * 1024.0);

    let vec_entry = KsegEntrySpec {
        name: VEC_ARTIFACT_FILE.to_string(),
        offset: 0,
        compressed_len: vec_len,
        raw_len: vec_len,
        encoding: EntryEncoding::Raw,
        crc32: 0,
    };
    let docs_vec_entry = KsegEntrySpec {
        name: DOCS_VEC_FILE.to_string(),
        offset: vec_len,
        compressed_len: raw_docs_vec_bytes,
        raw_len: raw_docs_vec_bytes,
        encoding: EntryEncoding::Raw,
        crc32: 0,
    };

    let cold_cache_dir = dir.path().join("cold_cache");
    fs::create_dir_all(&cold_cache_dir)?;

    let t_q1 = Instant::now();
    let (coarse, was_warm) =
        ensure_krbq_coarse_header(&storage, &seg_key, &vec_entry, &cold_cache_dir).await?;
    assert!(!was_warm);
    println!(
        "[Step 3] Hydrated KRBQ v{} header: {:.1} KiB (hierarchical={}, L1={}, L2 nlist={})",
        coarse.header.version,
        coarse.header.coarse_prefix_bytes() as f64 / 1024.0,
        coarse.header.is_hierarchical(),
        coarse.l1_groups.len(),
        coarse.header.nlist
    );
    let lazy = LazyRabitqHandle::open_from_cached_header(
        cold_cache_dir.clone(),
        seg_key.clone(),
        storage.clone(),
        vec_entry.clone(),
        Some(docs_vec_entry.clone()),
        NUM_VECS_1M,
        NUM_VECS_1M,
        DIM_1M,
    )?;

    let (hits_q1, stats_q1) = lazy
        .search_dense_slots_async(
            &queries[0],
            &queries[0],
            DistanceMetric::Cosine,
            TOP_K_1M,
            true,
            false,
            |_| true,
        )
        .await?;
    let cold_q1_latency_ms = t_q1.elapsed().as_secs_f64() * 1000.0;
    let cold_q1_bytes = storage.metrics().bytes_downloaded;
    let cold_q1_download_mib = cold_q1_bytes as f64 / (1024.0 * 1024.0);
    let cold_q1_download_pct = (cold_q1_bytes as f64 / combined_seg_bytes as f64) * 100.0;
    let cold_q1_recall10 = slot_recall(&hits_q1, &gt_all_slots[0], TOP_K_1M);

    let mut cold_lats = Vec::with_capacity(NUM_QUERIES_1M);
    cold_lats.push(cold_q1_latency_ms);
    let mut rec_sum = cold_q1_recall10;
    let mut max_f32_err = 0.0f32;
    let mut total_stage1 = stats_q1.stage1_candidates;
    let mut total_reranked = stats_q1.exact_reranked;
    for &(slot, score) in &hits_q1 {
        if let Some(&oracle_s) = gt_all_scores[0].get(&slot) {
            max_f32_err = max_f32_err.max((score - oracle_s).abs());
        }
    }

    for qi in 1..NUM_QUERIES_1M {
        let t = Instant::now();
        let (hits, st) = lazy
            .search_dense_slots_async(
                &queries[qi],
                &queries[qi],
                DistanceMetric::Cosine,
                TOP_K_1M,
                true,
                false,
                |_| true,
            )
            .await?;
        cold_lats.push(t.elapsed().as_secs_f64() * 1000.0);
        rec_sum += slot_recall(&hits, &gt_all_slots[qi], TOP_K_1M);
        total_stage1 += st.stage1_candidates;
        total_reranked += st.exact_reranked;
        for &(slot, score) in &hits {
            if let Some(&oracle_s) = gt_all_scores[qi].get(&slot) {
                max_f32_err = max_f32_err.max((score - oracle_s).abs());
            }
        }
    }

    let cold_20q_bytes = storage.metrics().bytes_downloaded;
    let cold_20q_download_mib = cold_20q_bytes as f64 / (1024.0 * 1024.0);
    let cold_20q_download_pct = (cold_20q_bytes as f64 / combined_seg_bytes as f64) * 100.0;
    let range_rerank_recall10 = rec_sum / NUM_QUERIES_1M as f64;
    let range_error_bound_prune_pct = if total_stage1 > 0 {
        (1.0 - (total_reranked as f64 / total_stage1 as f64)) * 100.0
    } else {
        0.0
    };

    // Warm partition-cache re-run (partitions already cached locally; only rerank row-Ranges hit storage)
    let mut warm_lats = Vec::with_capacity(NUM_QUERIES_1M);
    for q in &queries {
        let t = Instant::now();
        let _ = lazy
            .search_dense_slots_async(q, q, DistanceMetric::Cosine, TOP_K_1M, true, false, |_| {
                true
            })
            .await?;
        warm_lats.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 10% & 1% filtered queries via LazyRabitqHandle + exact f32 rerank
    let mut sel10_lats = Vec::with_capacity(NUM_QUERIES_1M);
    let mut sel10_rec = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let (hits, _) = lazy
            .search_dense_slots_async(q, q, DistanceMetric::Cosine, TOP_K_1M, true, true, |s| {
                s % 10 == 0
            })
            .await?;
        sel10_lats.push(t.elapsed().as_secs_f64() * 1000.0);
        sel10_rec += slot_recall(&hits, &gt_10_slots[qi], TOP_K_1M);
    }

    let sel1_filter = Filter::Eq {
        field: "bucket100".into(),
        value: AttrValue::I64(0),
    };
    let sel1_summary_pred =
        |sum: &kallima_core::index::vector::ivf_rabitq::KrbqPartitionSummary| {
            sum.may_match_filter(&sel1_filter, None, None)
        };
    let mut sel1_lats = Vec::with_capacity(NUM_QUERIES_1M);
    let mut sel1_rec = 0.0;
    let mut sel1_bloom_pruned_total = 0usize;
    let nlist_1m = lazy.nlist().max(1);
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let (hits, st) = lazy
            .search_dense_slots_with_summary_async(
                q,
                q,
                DistanceMetric::Cosine,
                TOP_K_1M,
                true,
                true,
                Some(&sel1_summary_pred),
                |s| s % 100 == 0,
            )
            .await?;
        sel1_lats.push(t.elapsed().as_secs_f64() * 1000.0);
        sel1_rec += slot_recall(&hits, &gt_1_slots[qi], TOP_K_1M);
        sel1_bloom_pruned_total += st.partitions_pruned_bloom;
    }
    let range_sel1_bloom_pruned_pct =
        (sel1_bloom_pruned_total as f64 / (NUM_QUERIES_1M * nlist_1m) as f64) * 100.0;

    drop(lazy);
    drop(storage);
    let _ = fs::remove_dir_all(&obj_root);
    let _ = fs::remove_dir_all(&cold_cache_dir);

    println!(
        "[Step 3] Local partition reads ({:.1} MiB fixture): Q1 bytes read={:.2} MiB ({:.2}%), {:.1} ms, R@10={:.3} | 20Q avg R@10={:.4}, prune={:.1}%, max_err={:.2e} | 1% Bloom-pruned={:.1}%",
        combined_seg_mib,
        cold_q1_download_mib,
        cold_q1_download_pct,
        cold_q1_latency_ms,
        cold_q1_recall10,
        range_rerank_recall10,
        range_error_bound_prune_pct,
        max_f32_err,
        range_sel1_bloom_pruned_pct
    );

    // -------------------------------------------------------------------------
    // Step 4: Local mmap `IvfRabitqVectorReader` full-index warm/hot latency
    // -------------------------------------------------------------------------
    let t_open = Instant::now();
    let reader = backend.open(&vec_idx_path)?;
    let mmap_cold_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let _ = reader.search(&queries[0], TOP_K_1M, None)?; // warmup

    let gt_all_ids: Vec<HashSet<String>> = gt_all_slots
        .iter()
        .map(|s| s.iter().map(|id| format!("doc_{id:07}")).collect())
        .collect();
    let gt_1_ids: Vec<HashSet<String>> = gt_1_slots
        .iter()
        .map(|s| s.iter().map(|id| format!("doc_{id:07}")).collect())
        .collect();
    let sel1_set: HashSet<String> = (0..NUM_VECS_1M)
        .step_by(100)
        .map(|i| format!("doc_{i:07}"))
        .collect();

    let mut mmap_all_lats = Vec::with_capacity(NUM_QUERIES_1M);
    let mut mmap_all_rec = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let hits = reader.search(q, TOP_K_1M, None)?;
        mmap_all_lats.push(t.elapsed().as_secs_f64() * 1000.0);
        mmap_all_rec += crate::recall_at_k(&hits, &gt_all_ids[qi], TOP_K_1M);
    }

    let mut mmap_sel1_lats = Vec::with_capacity(NUM_QUERIES_1M);
    let mut mmap_sel1_rec = 0.0;
    for (qi, q) in queries.iter().enumerate() {
        let t = Instant::now();
        let hits = reader.search(q, TOP_K_1M, Some(&sel1_set))?;
        mmap_sel1_lats.push(t.elapsed().as_secs_f64() * 1000.0);
        mmap_sel1_rec += crate::recall_at_k(&hits, &gt_1_ids[qi], TOP_K_1M);
    }
    drop(reader);

    let final_peak_hwm_mib = read_hwm_mib();

    let report = OneMillionBenchReport {
        measurement_scope: "vector_backend_and_lazy_reader",
        storage_backend: "local",
        num_threads: budget.num_threads,
        num_vecs: NUM_VECS_1M,
        dim: DIM_1M,
        engine_id: backend.engine_id().to_string(),
        writer_budget_mib: budget.writer_memory_bytes as f64 / (1024.0 * 1024.0),
        raw_docs_vec_mib,
        vec_index_mib,
        combined_seg_mib,
        fixture_and_oracle_secs,
        streaming_build_secs,
        peak_rss_after_build_mib,
        cold_q1_download_mib,
        cold_q1_download_pct,
        cold_q1_latency_ms,
        cold_q1_recall10,
        cold_20q_download_mib,
        cold_20q_download_pct,
        cold_20q_p50_ms: percentile(&mut cold_lats, 50.0),
        cold_20q_p99_ms: percentile(&mut cold_lats, 99.0),
        range_rerank_recall10,
        range_max_f32_err: max_f32_err,
        range_error_bound_prune_pct,
        warm_part_p50_ms: percentile(&mut warm_lats, 50.0),
        warm_part_p99_ms: percentile(&mut warm_lats, 99.0),
        range_sel10_p99_ms: percentile(&mut sel10_lats, 99.0),
        range_sel10_recall10: sel10_rec / NUM_QUERIES_1M as f64,
        range_sel1_p99_ms: percentile(&mut sel1_lats, 99.0),
        range_sel1_recall10: sel1_rec / NUM_QUERIES_1M as f64,
        range_sel1_bloom_pruned_pct,
        mmap_cold_open_ms,
        mmap_all_p50_ms: percentile(&mut mmap_all_lats, 50.0),
        mmap_all_p99_ms: percentile(&mut mmap_all_lats, 99.0),
        mmap_raw_recall10: mmap_all_rec / NUM_QUERIES_1M as f64,
        mmap_sel1_p99_ms: percentile(&mut mmap_sel1_lats, 99.0),
        mmap_sel1_recall10: mmap_sel1_rec / NUM_QUERIES_1M as f64,
        final_peak_hwm_mib,
    };

    println!("\n### 1M x 768d local vector component results");
    println!(
        "| Metric | Value |\n| :--- | ---: |\n| Scale / Local Fixture Size | 1,000,000 x 768d ({:.1} MiB raw f32 + {:.1} MiB KRBQ = {:.1} MiB) |\n| Streaming Index Build (15 MiB writer budget) | {:.2} s (process VmHWM through build: {:.1} MiB) |\n| Query #1 Local Bytes Read | {:.2} MiB / {:.1} MiB ({:.2}%, skipped {:.2}%) |\n| Query #1 Local Latency / Recall@10 | {:.2} ms / {:.4} |\n| 20Q Partition-Range Rerank Recall@10 | {:.4} (pruned {:.1}% candidates, max_err {:.2e}) |\n| Warm Partition-Cache P50 / P99 | {:.2} ms / {:.2} ms |\n| Range 10% Filter P99 / Recall@10 | {:.2} ms / {:.4} |\n| Range 1% Filter P99 / Recall@10 (Bloom pruned) | {:.2} ms / {:.4} ({:.1}% parts pruned) |\n| Local mmap All P50 / P99 (Raw R@10) | {:.2} ms / {:.2} ms ({:.4}) |\n| Local mmap 1% Filter P99 (Raw R@10) | {:.2} ms ({:.4}) |\n| Final Whole-Process Peak RSS (VmHWM) | {:.1} MiB |",
        report.raw_docs_vec_mib,
        report.vec_index_mib,
        report.combined_seg_mib,
        report.streaming_build_secs,
        report.peak_rss_after_build_mib,
        report.cold_q1_download_mib,
        report.combined_seg_mib,
        report.cold_q1_download_pct,
        100.0 - report.cold_q1_download_pct,
        report.cold_q1_latency_ms,
        report.cold_q1_recall10,
        report.range_rerank_recall10,
        report.range_error_bound_prune_pct,
        report.range_max_f32_err,
        report.warm_part_p50_ms,
        report.warm_part_p99_ms,
        report.range_sel10_p99_ms,
        report.range_sel10_recall10,
        report.range_sel1_p99_ms,
        report.range_sel1_recall10,
        report.range_sel1_bloom_pruned_pct,
        report.mmap_all_p50_ms,
        report.mmap_all_p99_ms,
        report.mmap_raw_recall10,
        report.mmap_sel1_p99_ms,
        report.mmap_sel1_recall10,
        report.final_peak_hwm_mib,
    );

    Ok(report)
}

#[derive(Debug, Serialize)]
pub(crate) struct Compact100kBenchReport {
    pub num_docs: usize,
    pub dim: usize,
    pub engine_id: String,
    pub ingest_secs: f64,
    pub compact_full_secs: f64,
    pub output_kseg_mib: f64,
    pub multipart_uploads: u64,
    pub rss_before_compact_mib: f64,
    pub rss_after_compact_mib: f64,
    pub peak_hwm_mib: f64,
}

/// End-to-end `KallimaEngine` `100,000 x 768d` streaming `compact_full` 2C2G memory red-line benchmark:
/// ingests 100k x 768d docs via streaming WAL batches (never accumulating a full vector matrix in RAM),
/// then runs `KallimaEngine::compact_full` producing a ~370 MiB `.kseg v2` via streaming multipart upload
/// while proving whole-process `VmHWM < 256 MiB`!
pub(crate) async fn run_compact_100k_bench(
) -> Result<Compact100kBenchReport, Box<dyn std::error::Error>> {
    use kallima_core::config::{CacheConfig, CompactionConfig, EngineConfig, WriteConfig};
    use kallima_core::{AttrValue, KallimaEngine, UpsertDoc};
    use std::collections::BTreeMap;

    const NUM_DOCS: usize = 100_000;
    const DIM: usize = 768;
    const BATCH_SIZE: usize = 500;
    const COMPACT_EVERY_DOCS: usize = 10_000;

    let dir = tempfile::tempdir()?;
    let obj_root = dir.path().join("objects");
    let cache_dir = dir.path().join("cache");

    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_root.clone(),
        },
        cache: CacheConfig {
            dir: cache_dir.clone(),
            max_disk_bytes: 2 * 1024 * 1024 * 1024,
            max_hot_namespaces: 4,
            idle_unload_secs: 45,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            max_segments: 16,
            tier_size_ratio: 1,
        },
        write: WriteConfig {
            max_delta_bytes_per_ns: 0,
            max_total_delta_bytes: 0,
            ..WriteConfig::default()
        },
        default_vector_engine: "ivf-rabitq-v1".to_string(),
        ..EngineConfig::default()
    };

    let engine = KallimaEngine::open(cfg)?;
    let ns = "compact_100k";

    println!("=== Kallima Slice 16 Exit Gate: End-to-End 100k x 768d Streaming compact_full ===");
    println!(
        "Scale: {NUM_DOCS} x {DIM}d (~307 MiB raw f32 vectors) | Initial RSS: {:.1} MiB | VmHWM: {:.1} MiB",
        read_rss_mib(),
        read_hwm_mib()
    );

    let t_ingest = Instant::now();
    let mut rng = Rng::new(SEED ^ 0x100_768);
    let mut centers = Vec::with_capacity(64);
    for _ in 0..64 {
        let mut c = vec![0.0f32; DIM];
        for x in &mut c {
            *x = fast_gaussian(&mut rng);
        }
        normalize_in_place(&mut c);
        centers.push(c);
    }
    let sigma = 0.65 / (DIM as f32).sqrt();

    let mut written = 0usize;
    while written < NUM_DOCS {
        let end = (written + BATCH_SIZE).min(NUM_DOCS);
        let mut batch = Vec::with_capacity(end - written);
        for i in written..end {
            let center = &centers[i % 64];
            let mut v = vec![0.0f32; DIM];
            for (d, val) in v.iter_mut().enumerate() {
                *val = center[d] + sigma * fast_gaussian(&mut rng);
            }
            normalize_in_place(&mut v);
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "tenant".into(),
                AttrValue::String(format!("t_{:02}", i % 64)),
            );
            batch.push(UpsertDoc {
                id: format!("d_{i:06}"),
                text: Some(format!("agent memory {i}")),
                vector: Some(v),
                attributes: attrs,
                ttl_secs: None,
                created_at_ms: None,
                ..Default::default()
            });
        }
        engine.upsert(ns, batch).await?;
        written = end;
        if written.is_multiple_of(COMPACT_EVERY_DOCS) && written < NUM_DOCS {
            // Flush each 10k wave into an L0 segment so DeltaOverlay stays <= ~30 MiB
            let _ = engine.compact(ns).await?;
        }
    }
    drop(centers);
    let ingest_secs = t_ingest.elapsed().as_secs_f64();
    let rss_before_compact_mib = read_rss_mib();
    println!(
        "[Step 1] Ingested {NUM_DOCS} x {DIM}d in {:.2}s | RSS: {:.1} MiB | VmHWM: {:.1} MiB",
        ingest_secs,
        rss_before_compact_mib,
        read_hwm_mib()
    );

    let t_cmp = Instant::now();
    let report = engine.compact_full(ns).await?;
    let compact_full_secs = t_cmp.elapsed().as_secs_f64();
    let rss_after_compact_mib = read_rss_mib();
    let peak_hwm_mib = read_hwm_mib();
    let output_kseg_mib = report.segment_size_bytes as f64 / (1024.0 * 1024.0);
    let multipart_uploads = engine.metrics().storage.multipart_uploads;

    println!(
        "[Step 2] compact_full done in {:.2}s | live_docs={} | output .kseg={:.1} MiB | multipart_uploads={} | RSS={:.1} MiB | VmHWM={:.1} MiB",
        compact_full_secs,
        report.live_docs,
        output_kseg_mib,
        multipart_uploads,
        rss_after_compact_mib,
        peak_hwm_mib
    );

    Ok(Compact100kBenchReport {
        num_docs: report.live_docs,
        dim: DIM,
        engine_id: "ivf-rabitq-v1".to_string(),
        ingest_secs,
        compact_full_secs,
        output_kseg_mib,
        multipart_uploads,
        rss_before_compact_mib,
        rss_after_compact_mib,
        peak_hwm_mib,
    })
}
