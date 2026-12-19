use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::types::{TextHit, VectorHit};

/// Configuration for Reciprocal Rank Fusion (RRF).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RrfConfig {
    pub k: f32,
    pub bm25_weight: f32,
    pub vector_weight: f32,
}

impl Default for RrfConfig {
    fn default() -> Self {
        Self {
            k: 60.0,
            bm25_weight: 1.0,
            vector_weight: 1.0,
        }
    }
}

/// Configuration for exponential half-life time-decay rescoring.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimeDecayConfig {
    /// Half-life in seconds (H).
    pub half_life_secs: f64,
    /// Decay influence alpha in [0.0, 1.0]. 0.0 disables decay.
    pub weight: f64,
}

impl Default for TimeDecayConfig {
    fn default() -> Self {
        Self {
            half_life_secs: 604_800.0, // 7 days
            weight: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedHit {
    pub doc_id: String,
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub vector_score: Option<f32>,
}

/// Fuses BM25 and vector hits via RRF, preserving single-branch scores when only one branch is present.
pub fn rrf_fuse(
    bm25_hits: &[TextHit],
    vec_hits: &[VectorHit],
    cfg: RrfConfig,
    top_k: usize,
) -> Vec<FusedHit> {
    if top_k == 0 {
        return Vec::new();
    }

    let mut acc: HashMap<&str, (f32, Option<f32>, Option<f32>)> = HashMap::new();

    for (idx, h) in bm25_hits.iter().enumerate() {
        let rank = (idx + 1) as f32;
        let contrib = cfg.bm25_weight / (cfg.k + rank);
        let entry = acc.entry(h.doc_id.as_str()).or_insert((0.0, None, None));
        entry.0 += contrib;
        entry.1 = Some(h.score);
    }

    for (idx, h) in vec_hits.iter().enumerate() {
        let rank = (idx + 1) as f32;
        let contrib = cfg.vector_weight / (cfg.k + rank);
        let entry = acc.entry(h.doc_id.as_str()).or_insert((0.0, None, None));
        entry.0 += contrib;
        entry.2 = Some(h.score);
    }

    let mut out: Vec<FusedHit> = acc
        .into_iter()
        .map(|(id, (score, bm25_score, vector_score))| FusedHit {
            doc_id: id.to_string(),
            score,
            bm25_score,
            vector_score,
        })
        .collect();

    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out.truncate(top_k);
    out
}

/// Applies smooth exponential half-life time decay:
/// `final = base * ((1 - alpha) + alpha * 2^(-dt / H))`
#[inline]
pub fn apply_time_decay(
    base_score: f32,
    ref_ts_ms: i64,
    now_ms: i64,
    cfg: TimeDecayConfig,
) -> f32 {
    let alpha = cfg.weight.clamp(0.0, 1.0);
    if alpha == 0.0 || cfg.half_life_secs <= 0.0 {
        return base_score;
    }
    let dt_secs = ((now_ms - ref_ts_ms).max(0) as f64) / 1000.0;
    let decay = 2.0_f64.powf(-dt_secs / cfg.half_life_secs);
    let factor = (1.0 - alpha) + alpha * decay;
    (base_score as f64 * factor) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_decay_half_life_monotonicity() {
        let cfg = TimeDecayConfig {
            half_life_secs: 100.0,
            weight: 0.5,
        };
        let now = 1_000_000;
        let s_now = apply_time_decay(1.0, now, now, cfg);
        let s_half = apply_time_decay(1.0, now - 100_000, now, cfg);
        let s_old = apply_time_decay(1.0, now - 10_000_000, now, cfg);

        assert!((s_now - 1.0).abs() < 1e-6);
        // At 1 half-life: (1 - 0.5) + 0.5 * 0.5 = 0.75
        assert!((s_half - 0.75).abs() < 1e-5);
        // Very old approaches floor (1 - alpha) = 0.5
        assert!(s_old >= 0.4999 && s_old < s_half);
    }

    #[test]
    fn test_rrf_fuse_prefers_both_branches() {
        let bm25 = vec![
            TextHit { doc_id: "a".into(), score: 5.0 },
            TextHit { doc_id: "b".into(), score: 4.0 },
        ];
        let vec = vec![
            TextHit { doc_id: "c".into(), score: 0.99 },
            TextHit { doc_id: "b".into(), score: 0.95 },
        ]
        .into_iter()
        .map(|h| VectorHit { doc_id: h.doc_id, score: h.score })
        .collect::<Vec<_>>();

        let fused = rrf_fuse(&bm25, &vec, RrfConfig::default(), 3);
        assert_eq!(fused[0].doc_id, "b");
        assert!(fused[0].bm25_score.is_some() && fused[0].vector_score.is_some());
    }
}
