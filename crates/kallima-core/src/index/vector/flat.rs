use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use half::f16;
use memmap2::Mmap;

use crate::error::{KallimaError, Result};
use crate::index::spi::{BuildBudget, DocIdPredicate, IndexArtifact, VectorBackend, VectorReader};
use crate::types::{DistanceMetric, VectorHit, VectorRecord};

const MAGIC: &[u8; 4] = b"KVEC";
const VERSION: u16 = 1;
const HEADER_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatQuant {
    F32,
    F16,
    Sq8,
}

impl FlatQuant {
    fn tag(self) -> u8 {
        match self {
            FlatQuant::F32 => 1,
            FlatQuant::F16 => 2,
            FlatQuant::Sq8 => 3,
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            1 => Ok(FlatQuant::F32),
            2 => Ok(FlatQuant::F16),
            3 => Ok(FlatQuant::Sq8),
            _ => Err(KallimaError::CorruptArtifact(format!(
                "unknown flat quant tag: {tag}"
            ))),
        }
    }

    pub fn engine_id(self) -> &'static str {
        match self {
            FlatQuant::F32 => "flat-f32-v1",
            FlatQuant::F16 => "flat-f16-v1",
            FlatQuant::Sq8 => "flat-sq8-v1",
        }
    }
}

fn metric_to_tag(m: DistanceMetric) -> u8 {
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

/// Pure-Rust contiguous mmap Flat vector backend supporting F32, F16, and SQ8 quantization.
pub struct FlatVectorBackend {
    quant: FlatQuant,
}

impl FlatVectorBackend {
    pub fn new(quant: FlatQuant) -> Self {
        Self { quant }
    }
}

impl VectorBackend for FlatVectorBackend {
    fn engine_id(&self) -> &'static str {
        self.quant.engine_id()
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

        // Build contiguous doc_id blob + offsets.
        let mut id_bytes = Vec::with_capacity(records.len() * 12);
        let mut id_offsets = Vec::with_capacity(records.len() + 1);
        id_offsets.push(0u32);
        for rec in records {
            if rec.vector.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }
            id_bytes.extend_from_slice(rec.doc_id.as_bytes());
            id_offsets.push(id_bytes.len() as u32);
        }

        let id_table_bytes = (id_offsets.len() * 4) + id_bytes.len();
        let unaligned_vec_offset = HEADER_SIZE + id_table_bytes;
        let vec_offset = (unaligned_vec_offset + 7) & !7; // 8-byte align
        let pad_len = vec_offset - unaligned_vec_offset;

        let file = File::create(output_path)?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);

        // Header (32 bytes)
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&[self.quant.tag(), metric_to_tag(metric)])?;
        w.write_all(&(dim as u32).to_le_bytes())?;
        w.write_all(&(records.len() as u32).to_le_bytes())?;
        w.write_all(&(id_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&(vec_offset as u64).to_le_bytes())?;

        // Doc ID offsets + bytes
        for off in &id_offsets {
            w.write_all(&off.to_le_bytes())?;
        }
        w.write_all(&id_bytes)?;
        if pad_len > 0 {
            w.write_all(&vec![0u8; pad_len])?;
        }

        // Vector payload
        let mut scratch = vec![0.0f32; dim];
        match self.quant {
            FlatQuant::F32 => {
                for rec in records {
                    let src = prepare_vec(&rec.vector, metric, &mut scratch);
                    for &v in src {
                        w.write_all(&v.to_le_bytes())?;
                    }
                }
            }
            FlatQuant::F16 => {
                for rec in records {
                    let src = prepare_vec(&rec.vector, metric, &mut scratch);
                    for &v in src {
                        w.write_all(&f16::from_f32(v).to_le_bytes())?;
                    }
                }
            }
            FlatQuant::Sq8 => {
                let mut codes = vec![0u8; dim];
                for rec in records {
                    let src = prepare_vec(&rec.vector, metric, &mut scratch);
                    let (min_v, scale) = quantize_sq8(src, &mut codes);
                    w.write_all(&min_v.to_le_bytes())?;
                    w.write_all(&scale.to_le_bytes())?;
                    w.write_all(&codes)?;
                }
            }
        }

        w.flush()?;
        drop(w);
        let size_bytes = fs::metadata(output_path)?.len();

        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: records.len(),
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>> {
        let reader = FlatVectorReader::open(artifact_path)?;
        if reader.quant != self.quant {
            return Err(KallimaError::CorruptArtifact(format!(
                "quant mismatch: backend={}, file={}",
                self.engine_id(),
                reader.quant.engine_id()
            )));
        }
        Ok(Box::new(reader))
    }
}

pub struct FlatVectorReader {
    mmap: Mmap,
    quant: FlatQuant,
    metric: DistanceMetric,
    dim: usize,
    count: usize,
    id_offsets_start: usize,
    id_bytes_start: usize,
    vec_offset: usize,
    /// Optional lookup map for ultra-selective pre-filters (built cheaply on open).
    id_to_slot: HashMap<String, usize>,
}

impl FlatVectorReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Index segment files are immutable once built and renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_SIZE {
            return Err(KallimaError::CorruptArtifact("flat vector file too small".into()));
        }
        if &mmap[0..4] != MAGIC {
            return Err(KallimaError::CorruptArtifact("invalid KVEC magic".into()));
        }
        let version = u16::from_le_bytes([mmap[4], mmap[5]]);
        if version != VERSION {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported KVEC version {version}"
            )));
        }
        let quant = FlatQuant::from_tag(mmap[6])?;
        let metric = metric_from_tag(mmap[7])?;
        let dim = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let id_bytes_len = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        let vec_offset = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;

        let id_offsets_start = HEADER_SIZE;
        let id_bytes_start = id_offsets_start + (count + 1) * 4;
        let stride = match quant {
            FlatQuant::F32 => dim * 4,
            FlatQuant::F16 => dim * 2,
            FlatQuant::Sq8 => 8 + dim,
        };
        let expected_vec_end = vec_offset.saturating_add(count.saturating_mul(stride));
        if id_bytes_start + id_bytes_len > vec_offset || expected_vec_end > mmap.len() {
            return Err(KallimaError::CorruptArtifact("invalid or truncated KVEC payload".into()));
        }

        let mut id_to_slot = HashMap::with_capacity(count);
        for i in 0..count {
            let s = read_doc_id(&mmap, id_offsets_start, id_bytes_start, i);
            id_to_slot.insert(s.to_string(), i);
        }

        Ok(Self {
            mmap,
            quant,
            metric,
            dim,
            count,
            id_offsets_start,
            id_bytes_start,
            vec_offset,
            id_to_slot,
        })
    }

    #[inline]
    fn doc_id(&self, slot: usize) -> &str {
        read_doc_id(&self.mmap, self.id_offsets_start, self.id_bytes_start, slot)
    }

    #[inline]
    fn score_slot(&self, slot: usize, q: &[f32], q_sum: f32) -> f32 {
        match self.quant {
            FlatQuant::F32 => {
                let stride = self.dim * 4;
                let base = self.vec_offset + slot * stride;
                let bytes = &self.mmap[base..base + stride];
                match self.metric {
                    DistanceMetric::Cosine | DistanceMetric::Dot => dot_f32_bytes(q, bytes),
                    DistanceMetric::L2 => -l2_sq_f32_bytes(q, bytes),
                }
            }
            FlatQuant::F16 => {
                let stride = self.dim * 2;
                let base = self.vec_offset + slot * stride;
                let bytes = &self.mmap[base..base + stride];
                match self.metric {
                    DistanceMetric::Cosine | DistanceMetric::Dot => dot_f16_bytes(q, bytes),
                    DistanceMetric::L2 => -l2_sq_f16_bytes(q, bytes),
                }
            }
            FlatQuant::Sq8 => {
                let stride = 8 + self.dim;
                let base = self.vec_offset + slot * stride;
                let min_v = f32::from_le_bytes(self.mmap[base..base + 4].try_into().unwrap());
                let scale = f32::from_le_bytes(self.mmap[base + 4..base + 8].try_into().unwrap());
                let codes = &self.mmap[base + 8..base + stride];
                match self.metric {
                    DistanceMetric::Cosine | DistanceMetric::Dot => {
                        dot_sq8(q, q_sum, min_v, scale, codes)
                    }
                    DistanceMetric::L2 => -l2_sq_sq8(q, min_v, scale, codes),
                }
            }
        }
    }
}

impl VectorReader for FlatVectorReader {
    fn engine_id(&self) -> &'static str {
        self.quant.engine_id()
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
        let q_sum: f32 = if self.quant == FlatQuant::Sq8 {
            q.iter().copied().sum()
        } else {
            0.0
        };

        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);

        // Fast-path: if exact allow-set is much smaller than N, look up only allowed slots.
        if let Some(allow_set) = filter.and_then(|f| f.exact_allow_set()) {
            if allow_set.len() * 4 <= self.count {
                for id in allow_set {
                    if let Some(&slot) = self.id_to_slot.get(id) {
                        let score = self.score_slot(slot, q, q_sum);
                        push_top_k(&mut heap, top_k, score, slot);
                    }
                }
                return Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()));
            }
        }

        for slot in 0..self.count {
            if let Some(pred) = filter {
                if !pred.allows(self.doc_id(slot)) {
                    continue;
                }
            }
            let score = self.score_slot(slot, q, q_sum);
            push_top_k(&mut heap, top_k, score, slot);
        }

        Ok(finalize_heap(heap, |slot| self.doc_id(slot).to_string()))
    }
}

#[inline]
fn read_doc_id(mmap: &[u8], offsets_start: usize, bytes_start: usize, slot: usize) -> &str {
    let o0 = offsets_start + slot * 4;
    let start = u32::from_le_bytes(mmap[o0..o0 + 4].try_into().unwrap()) as usize;
    let end = u32::from_le_bytes(mmap[o0 + 4..o0 + 8].try_into().unwrap()) as usize;
    std::str::from_utf8(&mmap[bytes_start + start..bytes_start + end]).unwrap_or("")
}

pub(crate) fn prepare_vec<'a>(
    input: &'a [f32],
    metric: DistanceMetric,
    scratch: &'a mut [f32],
) -> &'a [f32] {
    if metric != DistanceMetric::Cosine {
        return input;
    }
    let norm_sq: f32 = input.iter().map(|&x| x * x).sum();
    if norm_sq > 0.0 {
        let inv = norm_sq.sqrt().recip();
        for (dst, &src) in scratch.iter_mut().zip(input.iter()) {
            *dst = src * inv;
        }
    } else {
        scratch.fill(0.0);
    }
    scratch
}

pub(crate) fn quantize_sq8(src: &[f32], codes: &mut [u8]) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in src {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let range = max_v - min_v;
    if range <= 1e-12 {
        codes.fill(0);
        return (min_v, 0.0);
    }
    let scale = range / 255.0;
    let inv_scale = 255.0 / range;
    for (dst, &x) in codes.iter_mut().zip(src.iter()) {
        *dst = ((x - min_v) * inv_scale).round().clamp(0.0, 255.0) as u8;
    }
    (min_v, scale)
}

#[inline]
pub(crate) fn dot_f32_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = q.len() / 4;
    for i in 0..chunks {
        let idx = i * 4;
        let b = idx * 4;
        let v0 = f32::from_le_bytes(bytes[b..b + 4].try_into().unwrap());
        let v1 = f32::from_le_bytes(bytes[b + 4..b + 8].try_into().unwrap());
        let v2 = f32::from_le_bytes(bytes[b + 8..b + 12].try_into().unwrap());
        let v3 = f32::from_le_bytes(bytes[b + 12..b + 16].try_into().unwrap());
        s0 += q[idx] * v0;
        s1 += q[idx + 1] * v1;
        s2 += q[idx + 2] * v2;
        s3 += q[idx + 3] * v3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for idx in (chunks * 4)..q.len() {
        let b = idx * 4;
        sum += q[idx] * f32::from_le_bytes(bytes[b..b + 4].try_into().unwrap());
    }
    sum
}

#[inline]
fn l2_sq_f32_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (idx, &qv) in q.iter().enumerate() {
        let b = idx * 4;
        let d = qv - f32::from_le_bytes(bytes[b..b + 4].try_into().unwrap());
        sum += d * d;
    }
    sum
}

#[inline]
fn dot_f16_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = q.len() / 4;
    for i in 0..chunks {
        let idx = i * 4;
        let b = idx * 2;
        s0 += q[idx] * f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
        s1 += q[idx + 1] * f16::from_le_bytes([bytes[b + 2], bytes[b + 3]]).to_f32();
        s2 += q[idx + 2] * f16::from_le_bytes([bytes[b + 4], bytes[b + 5]]).to_f32();
        s3 += q[idx + 3] * f16::from_le_bytes([bytes[b + 6], bytes[b + 7]]).to_f32();
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for idx in (chunks * 4)..q.len() {
        let b = idx * 2;
        sum += q[idx] * f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
    }
    sum
}

#[inline]
fn l2_sq_f16_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (idx, &qv) in q.iter().enumerate() {
        let b = idx * 2;
        let d = qv - f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
        sum += d * d;
    }
    sum
}

#[inline]
pub(crate) fn dot_sq8(q: &[f32], q_sum: f32, min_v: f32, scale: f32, codes: &[u8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = q.len() / 4;
    for i in 0..chunks {
        let idx = i * 4;
        s0 += q[idx] * (codes[idx] as f32);
        s1 += q[idx + 1] * (codes[idx + 1] as f32);
        s2 += q[idx + 2] * (codes[idx + 2] as f32);
        s3 += q[idx + 3] * (codes[idx + 3] as f32);
    }
    let mut dot_qc = (s0 + s1) + (s2 + s3);
    for idx in (chunks * 4)..q.len() {
        dot_qc += q[idx] * (codes[idx] as f32);
    }
    min_v * q_sum + scale * dot_qc
}

#[inline]
pub(crate) fn l2_sq_sq8(q: &[f32], min_v: f32, scale: f32, codes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (idx, &qv) in q.iter().enumerate() {
        let v = min_v + scale * (codes[idx] as f32);
        let d = qv - v;
        sum += d * d;
    }
    sum
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapItem {
    pub score: f32,
    pub slot: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.slot == other.slot
    }
}
impl Eq for HeapItem {}

/// Reverse ordering so BinaryHeap acts as a min-heap of size `top_k`.
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
pub(crate) fn push_top_k(heap: &mut BinaryHeap<HeapItem>, top_k: usize, score: f32, slot: usize) {
    if heap.len() < top_k {
        heap.push(HeapItem { score, slot });
    } else if let Some(min_top) = heap.peek() {
        if score > min_top.score {
            heap.pop();
            heap.push(HeapItem { score, slot });
        }
    }
}

pub(crate) fn finalize_heap<F: Fn(usize) -> String>(
    heap: BinaryHeap<HeapItem>,
    id_fn: F,
) -> Vec<VectorHit> {
    let mut items: Vec<HeapItem> = heap.into_vec();
    items.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.slot.cmp(&b.slot)));
    items
        .into_iter()
        .map(|it| VectorHit {
            doc_id: id_fn(it.slot),
            score: it.score,
        })
        .collect()
}
