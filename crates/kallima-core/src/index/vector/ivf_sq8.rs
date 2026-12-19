use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;

use crate::error::{KallimaError, Result};
use crate::index::spi::{BuildBudget, DocIdPredicate, IndexArtifact, VectorBackend, VectorReader};
use crate::index::vector::flat::{
    dot_sq8, finalize_heap, l2_sq_sq8, prepare_vec, push_top_k, quantize_sq8, HeapItem,
};
use crate::types::{DistanceMetric, VectorHit, VectorRecord};

const MAGIC: &[u8; 4] = b"KIVF";
const VERSION: u16 = 1;
const HEADER_SIZE: usize = 48;

/// Pure-Rust Turbopuffer-style IVF + SQ8 vector backend:
/// - Centroids table (`k * dim * 4` bytes) + contiguous SQ8 posting lists
/// - Single immutable file opened via zero-copy `mmap`
/// - Adaptive pre-filter fast-path: if `exact_allow_set` is small, directly jumps to allowed
///   records via `slot -> posting_offset` table to avoid 1%-selectivity ANN recall collapse.
pub struct IvfSq8VectorBackend {
    nprobe_ratio: f32,
}

impl Default for IvfSq8VectorBackend {
    fn default() -> Self {
        Self { nprobe_ratio: 0.25 }
    }
}

impl IvfSq8VectorBackend {
    pub fn new(nprobe_ratio: f32) -> Self {
        Self {
            nprobe_ratio: nprobe_ratio.clamp(0.05, 1.0),
        }
    }
}

impl VectorBackend for IvfSq8VectorBackend {
    fn engine_id(&self) -> &'static str {
        "ivf-sq8-v1"
    }

    fn build(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        _budget: &BuildBudget,
    ) -> Result<IndexArtifact> {
        if dim == 0 {
            return Err(KallimaError::InvalidArgument(
                "vector dim must be > 0".into(),
            ));
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let n = records.len();
        for rec in records {
            if rec.vector.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }
        }

        let k = if n < 64 {
            1
        } else {
            ((n as f64).sqrt().round() as usize).clamp(16, 128)
        };

        // 1. Train centroids on a deterministic subsample (<= 8192 points for fast 2C2G build).
        let mut centroids = train_kmeans(records, dim, metric, k, 8192, 6);

        // 2. Assign every record to nearest centroid.
        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut scratch = vec![0.0f32; dim];
        for (slot, rec) in records.iter().enumerate() {
            let v = prepare_vec(&rec.vector, metric, &mut scratch);
            let best_c = nearest_centroid(v, &centroids, dim, metric);
            lists[best_c].push(slot);
        }

        // Normalize centroids for Cosine similarity.
        if metric == DistanceMetric::Cosine {
            for c in 0..k {
                let slice = &mut centroids[c * dim..(c + 1) * dim];
                let norm: f32 = slice.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for x in slice.iter_mut() {
                        *x /= norm;
                    }
                }
            }
        }

        // 3. Build doc_id table.
        let mut id_bytes = Vec::with_capacity(n * 12);
        let mut id_offsets = Vec::with_capacity(n + 1);
        id_offsets.push(0u32);
        for rec in records {
            id_bytes.extend_from_slice(rec.doc_id.as_bytes());
            id_offsets.push(id_bytes.len() as u32);
        }

        // Layout:
        // [Header 48B]
        // [id_offsets: (n+1)*4] [id_bytes]
        // [centroids: k*dim*4]
        // [cluster_offsets: (k+1)*8] (entry indices, NOT byte offsets)
        // [slot_to_posting_idx: n*4] (for direct O(1) lookup under tight pre-filters)
        // [posting_entries: n * (4 + 8 + dim)] -> (slot: u32, min: f32, scale: f32, codes: [u8; dim])
        let entry_stride = 12 + dim;
        let id_table_len = (n + 1) * 4 + id_bytes.len();
        let centroids_offset = (HEADER_SIZE + id_table_len + 7) & !7;
        let pad1 = centroids_offset - (HEADER_SIZE + id_table_len);
        let cluster_offsets_pos = centroids_offset + k * dim * 4;
        let slot_index_pos = cluster_offsets_pos + (k + 1) * 8;
        let postings_pos = slot_index_pos + n * 4;

        let mut cluster_offsets = Vec::with_capacity(k + 1);
        let mut slot_to_posting_idx = vec![0u32; n];
        let mut cursor = 0usize;
        cluster_offsets.push(0u64);
        for list in &lists {
            for &slot in list {
                slot_to_posting_idx[slot] = cursor as u32;
                cursor += 1;
            }
            cluster_offsets.push(cursor as u64);
        }

        let file = File::create(output_path)?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);

        // Header (48 bytes)
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&[metric_tag(metric), 0])?;
        w.write_all(&(dim as u32).to_le_bytes())?;
        w.write_all(&(n as u32).to_le_bytes())?;
        w.write_all(&(k as u32).to_le_bytes())?;
        w.write_all(&(entry_stride as u32).to_le_bytes())?;
        w.write_all(&(centroids_offset as u64).to_le_bytes())?;
        w.write_all(&(cluster_offsets_pos as u64).to_le_bytes())?;
        w.write_all(&(postings_pos as u64).to_le_bytes())?;

        for off in &id_offsets {
            w.write_all(&off.to_le_bytes())?;
        }
        w.write_all(&id_bytes)?;
        if pad1 > 0 {
            w.write_all(&vec![0u8; pad1])?;
        }
        for &cv in &centroids {
            w.write_all(&cv.to_le_bytes())?;
        }
        for &co in &cluster_offsets {
            w.write_all(&co.to_le_bytes())?;
        }
        for &pidx in &slot_to_posting_idx {
            w.write_all(&pidx.to_le_bytes())?;
        }

        let mut codes = vec![0u8; dim];
        for list in &lists {
            for &slot in list {
                let v = prepare_vec(&records[slot].vector, metric, &mut scratch);
                let (min_v, scale) = quantize_sq8(v, &mut codes);
                w.write_all(&(slot as u32).to_le_bytes())?;
                w.write_all(&min_v.to_le_bytes())?;
                w.write_all(&scale.to_le_bytes())?;
                w.write_all(&codes)?;
            }
        }

        w.flush()?;
        drop(w);
        let size_bytes = fs::metadata(output_path)?.len();

        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: n,
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>> {
        let reader = IvfSq8VectorReader::open(artifact_path, self.nprobe_ratio)?;
        Ok(Box::new(reader))
    }
}

pub struct IvfSq8VectorReader {
    mmap: Mmap,
    metric: DistanceMetric,
    dim: usize,
    count: usize,
    k: usize,
    entry_stride: usize,
    id_offsets_start: usize,
    id_bytes_start: usize,
    centroids_offset: usize,
    cluster_offsets_pos: usize,
    slot_index_pos: usize,
    postings_pos: usize,
    nprobe: usize,
    id_to_slot: HashMap<String, usize>,
}

impl IvfSq8VectorReader {
    pub fn open(path: &Path, nprobe_ratio: f32) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Segment files are immutable.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_SIZE || &mmap[0..4] != MAGIC {
            return Err(KallimaError::CorruptArtifact("invalid KIVF header".into()));
        }
        use crate::index::vector::flat::{le_u32, le_u64};

        let metric = metric_from_tag(mmap[6])?;
        let dim = le_u32(&mmap, 8) as usize;
        let count = le_u32(&mmap, 12) as usize;
        let k = le_u32(&mmap, 16) as usize;
        let entry_stride = le_u32(&mmap, 20) as usize;
        let centroids_offset = le_u64(&mmap, 24) as usize;
        let cluster_offsets_pos = le_u64(&mmap, 32) as usize;
        let postings_pos = le_u64(&mmap, 40) as usize;

        if dim == 0 || entry_stride < 12 + dim {
            return Err(KallimaError::CorruptArtifact(
                "invalid KIVF dim or entry_stride".into(),
            ));
        }

        let id_offsets_start = HEADER_SIZE;
        let id_bytes_start = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .and_then(|sz| id_offsets_start.checked_add(sz))
            .ok_or_else(|| KallimaError::CorruptArtifact("KIVF id_offsets overflow".into()))?;
        let centroids_end = k
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .and_then(|sz| centroids_offset.checked_add(sz))
            .ok_or_else(|| KallimaError::CorruptArtifact("KIVF centroids overflow".into()))?;
        let slot_index_pos = k
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .and_then(|sz| cluster_offsets_pos.checked_add(sz))
            .ok_or_else(|| KallimaError::CorruptArtifact("KIVF cluster_offsets overflow".into()))?;
        let slot_index_end = count
            .checked_mul(4)
            .and_then(|sz| slot_index_pos.checked_add(sz))
            .ok_or_else(|| KallimaError::CorruptArtifact("KIVF slot_index overflow".into()))?;
        let postings_end = count
            .checked_mul(entry_stride)
            .and_then(|sz| postings_pos.checked_add(sz))
            .ok_or_else(|| KallimaError::CorruptArtifact("KIVF postings overflow".into()))?;

        if id_bytes_start > centroids_offset
            || centroids_end > cluster_offsets_pos
            || slot_index_end > postings_pos
            || postings_end > mmap.len()
        {
            return Err(KallimaError::CorruptArtifact(
                "corrupt or truncated KIVF layout offsets".into(),
            ));
        }

        let max_id_bytes = centroids_offset - id_bytes_start;
        let mut id_to_slot = HashMap::with_capacity(count);
        for i in 0..count {
            let o0 = id_offsets_start + i * 4;
            let start = le_u32(&mmap, o0) as usize;
            let end = le_u32(&mmap, o0 + 4) as usize;
            if start > end || end > max_id_bytes {
                return Err(KallimaError::CorruptArtifact(format!(
                    "corrupt KIVF id_offsets at slot {i}"
                )));
            }
            let s = std::str::from_utf8(&mmap[id_bytes_start + start..id_bytes_start + end])
                .map_err(|e| {
                    KallimaError::CorruptArtifact(format!("invalid KIVF UTF-8 doc_id: {e}"))
                })?;
            id_to_slot.insert(s.to_string(), i);
        }

        for c in 0..k {
            let o0 = cluster_offsets_pos + c * 8;
            let start = le_u64(&mmap, o0) as usize;
            let end = le_u64(&mmap, o0 + 8) as usize;
            if start > end || end > count {
                return Err(KallimaError::CorruptArtifact(format!(
                    "corrupt KIVF cluster_offsets at cluster {c}"
                )));
            }
        }
        for i in 0..count {
            let pidx = le_u32(&mmap, slot_index_pos + i * 4) as usize;
            let p_slot = le_u32(&mmap, postings_pos + i * entry_stride) as usize;
            if pidx >= count || p_slot >= count {
                return Err(KallimaError::CorruptArtifact(
                    "corrupt KIVF slot_index or posting slot".into(),
                ));
            }
        }

        let nprobe = ((k as f32 * nprobe_ratio).ceil() as usize).clamp(1, k.max(1));

        Ok(Self {
            mmap,
            metric,
            dim,
            count,
            k,
            entry_stride,
            id_offsets_start,
            id_bytes_start,
            centroids_offset,
            cluster_offsets_pos,
            slot_index_pos,
            postings_pos,
            nprobe,
            id_to_slot,
        })
    }

    #[inline]
    fn doc_id(&self, slot: usize) -> &str {
        read_id(&self.mmap, self.id_offsets_start, self.id_bytes_start, slot)
    }

    #[inline]
    fn score_posting_entry(&self, posting_idx: usize, q: &[f32], q_sum: f32) -> (usize, f32) {
        use crate::index::vector::flat::{le_f32, le_u32};
        let base = self.postings_pos + posting_idx * self.entry_stride;
        let slot = le_u32(&self.mmap, base) as usize;
        let min_v = le_f32(&self.mmap, base + 4);
        let scale = le_f32(&self.mmap, base + 8);
        let codes = &self.mmap[base + 12..base + 12 + self.dim];
        let score = match self.metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => dot_sq8(q, q_sum, min_v, scale, codes),
            DistanceMetric::L2 => -l2_sq_sq8(q, min_v, scale, codes),
        };
        (slot, score)
    }
}

impl VectorReader for IvfSq8VectorReader {
    fn engine_id(&self) -> &'static str {
        "ivf-sq8-v1"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> DistanceMetric {
        self.metric
    }

    fn len(&self) -> usize {
        self.count
    }

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<VectorHit>> {
        use crate::index::vector::flat::{le_f32, le_u32, le_u64};

        if query.len() != self.dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        if top_k == 0 || self.count == 0 {
            return Ok(Vec::new());
        }

        let mut q_buf = Vec::new();
        let q: &[f32] = if self.metric == DistanceMetric::Cosine {
            q_buf.resize(self.dim, 0.0);
            prepare_vec(query, DistanceMetric::Cosine, &mut q_buf)
        } else {
            query
        };
        let q_sum: f32 = q.iter().copied().sum();

        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);

        // Adaptive pre-filter fast-path: if exact_allow_set is selective (<= 15% of corpus or <= 2048),
        // directly score only allowed vectors via `slot_to_posting_idx` -> 100% filtered recall!
        if let Some(allow_set) = filter.and_then(|f| f.exact_allow_set()) {
            if allow_set.len() <= 2048 || allow_set.len() * 6 <= self.count {
                for id in allow_set {
                    if let Some(&slot) = self.id_to_slot.get(id) {
                        let p_off = self.slot_index_pos + slot * 4;
                        let pidx = le_u32(&self.mmap, p_off) as usize;
                        let (s, score) = self.score_posting_entry(pidx, q, q_sum);
                        push_top_k(&mut heap, top_k, score, s);
                    }
                }
                return Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()));
            }
        }

        // Rank centroids and probe top `nprobe`.
        let mut c_scores: Vec<(usize, f32)> = Vec::with_capacity(self.k);
        for c in 0..self.k {
            let base = self.centroids_offset + c * self.dim * 4;
            let bytes = &self.mmap[base..base + self.dim * 4];
            let s = match self.metric {
                DistanceMetric::Cosine | DistanceMetric::Dot => {
                    crate::index::vector::flat::dot_f32_bytes(q, bytes)
                }
                DistanceMetric::L2 => {
                    let mut sum = 0.0f32;
                    for (i, &qv) in q.iter().enumerate() {
                        let d = qv - le_f32(bytes, i * 4);
                        sum += d * d;
                    }
                    -sum
                }
            };
            c_scores.push((c, s));
        }
        c_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        for &(c, _) in c_scores.iter().take(self.nprobe) {
            let o0 = self.cluster_offsets_pos + c * 8;
            let start = le_u64(&self.mmap, o0) as usize;
            let end = le_u64(&self.mmap, o0 + 8) as usize;
            for pidx in start..end {
                let base = self.postings_pos + pidx * self.entry_stride;
                let slot = le_u32(&self.mmap, base) as usize;
                if let Some(pred) = filter {
                    if !pred.allows(self.doc_id(slot)) {
                        continue;
                    }
                }
                let (_, score) = self.score_posting_entry(pidx, q, q_sum);
                push_top_k(&mut heap, top_k, score, slot);
            }
        }

        Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()))
    }
}

fn read_id(mmap: &[u8], offsets_start: usize, bytes_start: usize, slot: usize) -> &str {
    use crate::index::vector::flat::le_u32;
    let o0 = offsets_start + slot * 4;
    let start = le_u32(mmap, o0) as usize;
    let end = le_u32(mmap, o0 + 4) as usize;
    std::str::from_utf8(&mmap[bytes_start + start..bytes_start + end]).unwrap_or("")
}

fn metric_tag(m: DistanceMetric) -> u8 {
    match m {
        DistanceMetric::Cosine => 1,
        DistanceMetric::Dot => 2,
        DistanceMetric::L2 => 3,
    }
}

fn metric_from_tag(tag: u8) -> Result<DistanceMetric> {
    match tag {
        1 => Ok(DistanceMetric::Cosine),
        2 => Ok(DistanceMetric::Dot),
        3 => Ok(DistanceMetric::L2),
        _ => Err(KallimaError::CorruptArtifact(format!(
            "unknown metric tag: {tag}"
        ))),
    }
}

fn train_kmeans(
    records: &[VectorRecord],
    dim: usize,
    metric: DistanceMetric,
    k: usize,
    max_samples: usize,
    iters: usize,
) -> Vec<f32> {
    let n = records.len();
    if n == 0 {
        return vec![0.0; k * dim];
    }
    let step = (n / max_samples.max(1)).max(1);
    let sample_indices: Vec<usize> = (0..n).step_by(step).take(max_samples).collect();
    let m = sample_indices.len();

    // Pre-normalize sample vectors once.
    let mut samples = vec![0.0f32; m * dim];
    let mut scratch = vec![0.0f32; dim];
    for (si, &rec_idx) in sample_indices.iter().enumerate() {
        let v = prepare_vec(&records[rec_idx].vector, metric, &mut scratch);
        samples[si * dim..(si + 1) * dim].copy_from_slice(v);
    }

    // Deterministic strided initial centroids.
    let mut centroids = vec![0.0f32; k * dim];
    for c in 0..k {
        let si = (c * m) / k;
        centroids[c * dim..(c + 1) * dim].copy_from_slice(&samples[si * dim..(si + 1) * dim]);
    }

    if k == 1 {
        return centroids;
    }

    let mut sums = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];

    for _ in 0..iters {
        sums.fill(0.0);
        counts.fill(0);
        for si in 0..m {
            let v = &samples[si * dim..(si + 1) * dim];
            let best = nearest_centroid(v, &centroids, dim, metric);
            counts[best] += 1;
            let dst = &mut sums[best * dim..(best + 1) * dim];
            for d in 0..dim {
                dst[d] += v[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                let src = &sums[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    dst[d] = src[d] * inv;
                }
                if metric == DistanceMetric::Cosine {
                    let norm = dst.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for x in dst.iter_mut() {
                            *x /= norm;
                        }
                    }
                }
            }
        }
    }

    centroids
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], dim: usize, metric: DistanceMetric) -> usize {
    let k = centroids.len() / dim;
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for c in 0..k {
        let cent = &centroids[c * dim..(c + 1) * dim];
        let score = match metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => {
                let mut s = 0.0f32;
                for i in 0..dim {
                    s += v[i] * cent[i];
                }
                s
            }
            DistanceMetric::L2 => {
                let mut s = 0.0f32;
                for i in 0..dim {
                    let d = v[i] - cent[i];
                    s += d * d;
                }
                -s
            }
        };
        if score > best_score {
            best_score = score;
            best_idx = c;
        }
    }
    best_idx
}
