use std::collections::BTreeMap;

use kallima_core::types::{AttrValue, Document, VectorRecord};

/// Minimal deterministic SplitMix64 PRNG (zero external crate churn, 100% reproducible).
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Approximate standard normal via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

const EN_TOPICS: &[&str] = &[
    "rust systems programming memory safety zero cost abstractions",
    "cloudflare r2 object storage conditional put serverless cache",
    "agent long term memory episodic recall time decay half life",
    "hybrid search bm25 reciprocal rank fusion scalar prefilter",
    "kubernetes container autoscaling nvme disk lru eviction policy",
    "postgresql btree index vacuum compaction write ahead log",
    "transformer embedding quantization cosine similarity latency",
    "distributed tracing metrics observability p99 tail latency",
];

const ZH_TOPICS: &[&str] = &[
    "用户偏好使用Rust开发高性能对象存储原生检索引擎",
    "多租户智能体长期记忆系统支持冷热分离与按需毫秒唤醒",
    "基于条件写入的无锁日志与后台压缩合并实现零常驻内存",
    "混合检索融合全文BM25与向量相似度并叠加时间衰减打分",
    "本地磁盘LRU缓存淘汰机制保障低配双核两G主机稳定运行",
    "结构化标量属性过滤结合TTL自动遗忘过期临时对话上下文",
    "云原生对象存储兼容S3协议与阿里云OSS和腾讯云COS无缝切换",
    "面向开源生态提供极简REST接口与原生MCP智能体协议接入",
];

const CATEGORIES: &[&str] = &[
    "preference",
    "fact",
    "episodic",
    "task",
    "code",
    "infra",
    "decision",
    "summary",
    "contact",
    "alert",
];

pub const BASE_NOW_MS: i64 = 1_766_000_000_000;

/// Generates deterministic bilingual Agent-memory documents with scalar attributes & TTL.
pub fn generate_documents(count: usize, seed: u64) -> Vec<Document> {
    let mut rng = Rng::new(seed);
    let mut docs = Vec::with_capacity(count);

    for i in 0..count {
        let en = EN_TOPICS[rng.gen_range(EN_TOPICS.len())];
        let zh = ZH_TOPICS[rng.gen_range(ZH_TOPICS.len())];
        let extra_en = EN_TOPICS[rng.gen_range(EN_TOPICS.len())];
        let text = if i % 2 == 0 {
            format!("doc_{i} v{} {en}. {zh}。", i % 100)
        } else {
            format!("{zh}；补充记录 {i}：{extra_en} err_{}", i % 50)
        };

        let mut attributes = BTreeMap::new();
        attributes.insert(
            "category".to_string(),
            AttrValue::String(CATEGORIES[i % CATEGORIES.len()].to_string()),
        );
        // 100 buckets -> `user_bucket == 0` gives exact 1% selectivity!
        attributes.insert("user_bucket".to_string(), AttrValue::I64((i % 100) as i64));
        attributes.insert(
            "importance".to_string(),
            AttrValue::I64(((i % 5) + 1) as i64),
        );
        attributes.insert("verified".to_string(), AttrValue::Bool(i % 3 != 0));

        let age_ms = (rng.gen_range(90 * 86_400) as i64) * 1000;
        let created_at_ms = BASE_NOW_MS - age_ms;
        // ~9% expired, ~18% future TTL, ~73% permanent (coprime with category % 10 and bucket % 100)
        let expires_at_ms = match i % 11 {
            0 => Some(BASE_NOW_MS - 10_000),
            1 | 2 => Some(BASE_NOW_MS + 86_400_000),
            _ => None,
        };

        docs.push(Document {
            id: format!("doc_{i:06}"),
            text: Some(text),
            vector: None,
            attributes,
            created_at_ms,
            updated_at_ms: created_at_ms,
            expires_at_ms,
            ..Default::default()
        });
    }
    docs
}

/// Generates clustered unit-normalized embeddings simulating semantic neighborhoods
/// (Gaussian Mixture with 64 topic centers + local jitter).
pub fn generate_clustered_vectors(
    count: usize,
    dim: usize,
    seed: u64,
) -> (Vec<VectorRecord>, Vec<Vec<f32>>) {
    let mut rng = Rng::new(seed);
    let num_centers = 64usize;
    let mut centers = Vec::with_capacity(num_centers);
    for _ in 0..num_centers {
        let mut c = vec![0.0f32; dim];
        for v in &mut c {
            *v = rng.next_normal();
        }
        normalize(&mut c);
        centers.push(c);
    }

    // Scale per-dimension Gaussian jitter by 1/sqrt(dim) so noise L2 norm is ~0.65 (independent of
    // dimensionality), yielding realistic semantic intra-cluster cosine ~0.70-0.85 across 256d..1536d.
    let inv_sqrt_dim = 1.0f32 / (dim.max(1) as f32).sqrt();
    let doc_sigma = 0.65 * inv_sqrt_dim;
    let query_sigma = 0.75 * inv_sqrt_dim;

    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let center = &centers[rng.gen_range(num_centers)];
        let mut vec = vec![0.0f32; dim];
        for d in 0..dim {
            vec[d] = center[d] + doc_sigma * rng.next_normal();
        }
        normalize(&mut vec);
        records.push(VectorRecord {
            doc_id: format!("doc_{i:06}"),
            vector: vec,
        });
    }

    // 50 query vectors sampled near random cluster centers.
    let mut queries = Vec::with_capacity(50);
    for _ in 0..50 {
        let center = &centers[rng.gen_range(num_centers)];
        let mut q = vec![0.0f32; dim];
        for d in 0..dim {
            q[d] = center[d] + query_sigma * rng.next_normal();
        }
        normalize(&mut q);
        queries.push(q);
    }

    (records, queries)
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}
