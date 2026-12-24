pub mod snippet;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::types::{GraphHit, TextHit, VectorHit};

/// Configuration for Reciprocal Rank Fusion (RRF).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RrfConfig {
    pub k: f32,
    pub bm25_weight: f32,
    pub vector_weight: f32,
}

impl RrfConfig {
    pub(crate) fn validate(self) -> crate::error::Result<()> {
        if [self.k, self.vector_weight, self.bm25_weight]
            .iter()
            .any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(crate::error::KallimaError::InvalidArgument(
                "RRF k and weights must be finite and non-negative".into(),
            ));
        }
        // A first-place contribution is at most weight / (k + 1).
        // Check in f64 so a large, valid denominator can still scale it down.
        if f64::from(self.vector_weight) + f64::from(self.bm25_weight)
            > f64::from(f32::MAX) * (1.0 + f64::from(self.k))
        {
            return Err(crate::error::KallimaError::InvalidArgument(
                "RRF weights can overflow the fused score".into(),
            ));
        }
        Ok(())
    }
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

/// Configuration for exponential half-life & ACT-R access/importance-reinforced time-decay rescoring.
///
/// Effective half-life:
/// `H_eff = H * (1 + beta * ln(1 + access_count)) * (1 + gamma * max(0, importance))`
/// Setting `access_boost_beta = 0.0` and `importance_boost_gamma = 0.0` (defaults) reduces
/// identically to classic exponential decay `H_eff = H`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimeDecayConfig {
    /// Base half-life in seconds (`H`).
    pub half_life_secs: f64,
    /// Decay influence `alpha` in `[0.0, 1.0]`. `0.0` disables decay.
    pub weight: f64,
    /// ACT-R access-frequency reinforcement coefficient `beta` (`>= 0.0`, default `0.0`).
    #[serde(default)]
    pub access_boost_beta: f64,
    /// ACT-R importance reinforcement coefficient `gamma` (`>= 0.0`, default `0.0`).
    #[serde(default)]
    pub importance_boost_gamma: f64,
}

impl TimeDecayConfig {
    /// Returns true if either ACT-R reinforcement coefficient is enabled (`> 0.0`).
    #[inline]
    pub fn is_actr_enabled(&self) -> bool {
        self.access_boost_beta > 0.0 || self.importance_boost_gamma > 0.0
    }
}

impl Default for TimeDecayConfig {
    fn default() -> Self {
        Self {
            half_life_secs: 604_800.0, // 7 days
            weight: 0.0,
            access_boost_beta: 0.0,
            importance_boost_gamma: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedHit {
    pub doc_id: String,
    pub score: f32,
    pub bm25_score: Option<f32>,
    pub vector_score: Option<f32>,
    pub graph_score: Option<f32>,
}

/// Fuses BM25 and vector hits via Score-Calibrated RRF:
/// - Preserves RRF rank stability (`1 / (k + rank)`) while calibrating each branch by score confidence
///   and intra-branch relative strength so weak lexical stopword tail hits cannot outrank a sharp
///   cross-lingual semantic Rank-1 match, and exact rare-identifier BM25 hits outrank template distractors.
pub fn rrf_fuse(
    bm25_hits: &[TextHit],
    vec_hits: &[VectorHit],
    cfg: RrfConfig,
    top_k: usize,
) -> Vec<FusedHit> {
    if vec_hits.is_empty() {
        rrf_fuse_multi(bm25_hits, &[], &[], 0.0, cfg, top_k)
    } else {
        rrf_fuse_multi(
            bm25_hits,
            &[(vec_hits, cfg.vector_weight)],
            &[],
            0.0,
            cfg,
            top_k,
        )
    }
}

/// Tri-Branch Score-Calibrated RRF fusing BM25, one or more weighted Vector branches (primary +
/// heterogeneous named multi-vector spaces), and 1–2 hop embedded CSR Graph expansion hits.
pub fn rrf_fuse_multi(
    bm25_hits: &[TextHit],
    vec_branches: &[(&[VectorHit], f32)],
    graph_hits: &[GraphHit],
    graph_weight: f32,
    cfg: RrfConfig,
    top_k: usize,
) -> Vec<FusedHit> {
    if top_k == 0 {
        return Vec::new();
    }

    #[derive(Default)]
    struct RrfAcc {
        fused_score: f32,
        bm25_score: Option<f32>,
        vector_score: Option<f32>,
        graph_score: Option<f32>,
    }

    let mut acc: HashMap<&str, RrfAcc> = HashMap::new();

    if let Some(first_bm25) = bm25_hits.first() {
        let max_bm25 = first_bm25.score.max(1e-6);
        const BM25_SATURATION_PIVOT: f32 = 8.0;
        for (idx, h) in bm25_hits.iter().enumerate() {
            let rank = (idx + 1) as f32;
            let s = h.score.max(0.0);
            let sat_conf = s / (s + BM25_SATURATION_PIVOT);
            let rel = s / max_bm25;
            let rel_sq = rel * rel;
            let contrib = cfg.bm25_weight * sat_conf * rel_sq / (cfg.k + rank);
            let entry = acc.entry(h.doc_id.as_str()).or_default();
            entry.fused_score += contrib;
            entry.bm25_score = Some(h.score);
        }
    }

    for &(vec_hits, branch_weight) in vec_branches {
        if branch_weight <= 0.0 {
            continue;
        }
        let Some(first_vec) = vec_hits.first() else {
            continue;
        };
        let max_vec = first_vec.score;
        let min_vec = vec_hits.last().map_or(max_vec, |h| h.score);
        let is_cosine_range = max_vec > 0.0 && max_vec <= 1.05;
        let floor = if is_cosine_range {
            min_vec.min(0.30)
        } else {
            min_vec
        };
        let span = (max_vec - floor).max(1e-6);
        let branch_conf = if is_cosine_range {
            ((max_vec - 0.15) / 0.45).clamp(0.25, 1.0)
        } else {
            1.0
        };

        for (idx, h) in vec_hits.iter().enumerate() {
            let rank = (idx + 1) as f32;
            let rel = ((h.score - floor) / span).clamp(0.0, 1.0);
            let calibrated = branch_conf * (0.20 + 0.80 * rel * rel);
            let contrib = branch_weight * calibrated / (cfg.k + rank);
            let entry = acc.entry(h.doc_id.as_str()).or_default();
            entry.fused_score += contrib;
            entry.vector_score = Some(entry.vector_score.map_or(h.score, |prev| prev.max(h.score)));
        }
    }

    if graph_weight > 0.0 {
        if let Some(first_graph) = graph_hits.first() {
            let max_g = first_graph.score.max(1e-6);
            for (idx, h) in graph_hits.iter().enumerate() {
                let rank = (idx + 1) as f32;
                let rel = (h.score.max(0.0) / max_g).clamp(0.0, 1.0);
                let calibrated = 0.25 + 0.75 * rel;
                let contrib = graph_weight * calibrated / (cfg.k + rank);
                let entry = acc.entry(h.doc_id.as_str()).or_default();
                entry.fused_score += contrib;
                entry.graph_score = Some(h.score);
            }
        }
    }

    let mut out: Vec<FusedHit> = acc
        .into_iter()
        .map(|(id, a)| FusedHit {
            doc_id: id.to_string(),
            score: a.fused_score,
            bm25_score: a.bm25_score,
            vector_score: a.vector_score,
            graph_score: a.graph_score,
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

/// Computes the ACT-R reinforced effective half-life in seconds:
/// `H_eff = H * (1 + beta * ln(1 + access_count)) * (1 + gamma * max(0, importance))`.
#[inline]
pub fn effective_half_life_secs(cfg: TimeDecayConfig, access_count: u64, importance: f32) -> f64 {
    if cfg.half_life_secs <= 0.0 {
        return 0.0;
    }
    let beta = if cfg.access_boost_beta.is_finite() {
        cfg.access_boost_beta.max(0.0)
    } else {
        0.0
    };
    let gamma = if cfg.importance_boost_gamma.is_finite() {
        cfg.importance_boost_gamma.max(0.0)
    } else {
        0.0
    };
    let imp = if importance.is_finite() {
        (importance as f64).max(0.0)
    } else {
        0.0
    };
    cfg.half_life_secs * (1.0 + beta * (1.0 + access_count as f64).ln()) * (1.0 + gamma * imp)
}

/// Applies smooth exponential half-life time decay:
/// `final = base - |base| * alpha * (1 - 2^(-dt / H))`
#[inline]
pub fn apply_time_decay(base_score: f32, ref_ts_ms: i64, now_ms: i64, cfg: TimeDecayConfig) -> f32 {
    apply_actr_time_decay(base_score, ref_ts_ms, now_ms, cfg, 0, 0.0)
}

/// Applies ACT-R access- and importance-reinforced half-life decay:
/// `final = base - |base| * alpha * (1 - 2^(-dt / H_eff))`
#[inline]
pub fn apply_actr_time_decay(
    base_score: f32,
    ref_ts_ms: i64,
    now_ms: i64,
    cfg: TimeDecayConfig,
    access_count: u64,
    importance: f32,
) -> f32 {
    let alpha = cfg.weight.clamp(0.0, 1.0);
    let h_eff = effective_half_life_secs(cfg, access_count, importance);
    if alpha == 0.0 || h_eff <= 0.0 {
        return base_score;
    }
    let dt_secs = (now_ms.saturating_sub(ref_ts_ms).max(0) as f64) / 1000.0;
    let decay = 2.0_f64.powf(-dt_secs / h_eff);
    // Subtract an age penalty even for negative cosine scores and negated L2 distances.
    let factor = if base_score < 0.0 {
        1.0 + alpha * (1.0 - decay)
    } else {
        (1.0 - alpha) + alpha * decay
    };
    (base_score as f64 * factor).max(f32::MIN as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_decay_half_life_monotonicity() {
        let cfg = TimeDecayConfig {
            half_life_secs: 100.0,
            weight: 0.5,
            ..TimeDecayConfig::default()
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
    fn decay_never_promotes_negative_cosine_or_l2_scores() {
        let cfg = TimeDecayConfig {
            half_life_secs: 1.0,
            weight: 1.0,
            ..Default::default()
        };
        for base in [-1.0, -25.0] {
            assert_eq!(apply_time_decay(base, 1_000, 1_000, cfg), base);
            assert_eq!(apply_time_decay(base, 0, 1_000, cfg), base * 1.5);
            assert!(apply_time_decay(base, 0, 10_000, cfg) < base * 1.5);
        }
    }

    #[test]
    fn test_actr_access_and_importance_effective_half_life() {
        let cfg = TimeDecayConfig {
            half_life_secs: 100.0,
            weight: 0.8,
            access_boost_beta: 1.0,
            importance_boost_gamma: 2.0,
        };
        let h0 = effective_half_life_secs(cfg, 0, 0.0);
        let h_acc = effective_half_life_secs(cfg, 10, 0.0);
        let h_imp = effective_half_life_secs(cfg, 0, 1.0);
        let h_both = effective_half_life_secs(cfg, 10, 1.0);

        assert!((h0 - 100.0).abs() < 1e-9);
        assert!((h_acc - 100.0 * (1.0 + 11.0_f64.ln())).abs() < 1e-6);
        assert!((h_imp - 300.0).abs() < 1e-6);
        assert!((h_both - 300.0 * (1.0 + 11.0_f64.ln())).abs() < 1e-6);

        let now = 1_000_000;
        let ref_ts = now - 200_000; // 2 base half-lives ago
        let s0 = apply_actr_time_decay(1.0, ref_ts, now, cfg, 0, 0.0);
        let s_acc = apply_actr_time_decay(1.0, ref_ts, now, cfg, 10, 0.0);
        let s_both = apply_actr_time_decay(1.0, ref_ts, now, cfg, 10, 1.0);
        assert!(s0 < s_acc && s_acc < s_both);
    }

    #[test]
    fn test_rrf_fuse_prefers_both_branches() {
        let bm25 = vec![
            TextHit {
                doc_id: "a".into(),
                score: 5.0,
            },
            TextHit {
                doc_id: "b".into(),
                score: 4.0,
            },
        ];
        let vec = vec![
            VectorHit {
                doc_id: "c".into(),
                score: 0.99,
            },
            VectorHit {
                doc_id: "b".into(),
                score: 0.95,
            },
        ];

        let fused = rrf_fuse(&bm25, &vec, RrfConfig::default(), 3);
        assert_eq!(fused[0].doc_id, "b");
        assert!(fused[0].bm25_score.is_some() && fused[0].vector_score.is_some());
    }

    #[test]
    fn test_rrf_fuse_cross_lingual_and_exact_id_dominance() {
        // 1. Cross-lingual: sharp Rank-1 vector match (absent from BM25) beats weak BM25 + weak Vec noise
        let noise_bm25 = vec![
            TextHit {
                doc_id: "bg_noise".into(),
                score: 1.4,
            },
            TextHit {
                doc_id: "bg_noise_2".into(),
                score: 1.2,
            },
        ];
        let semantic_vec = vec![
            VectorHit {
                doc_id: "en_target".into(),
                score: 0.72,
            },
            VectorHit {
                doc_id: "bg_noise".into(),
                score: 0.28,
            },
        ];
        let fused_a = rrf_fuse(&noise_bm25, &semantic_vec, RrfConfig::default(), 3);
        assert_eq!(fused_a[0].doc_id, "en_target");

        // 2. Exact identifier: strong BM25 exact-code match beats near-identical template vector distractor
        let id_bm25 = vec![
            TextHit {
                doc_id: "inc_8472".into(),
                score: 18.0,
            },
            TextHit {
                doc_id: "inc_8472_alt1".into(),
                score: 2.0,
            },
        ];
        let template_vec = vec![
            VectorHit {
                doc_id: "inc_8472_alt1".into(),
                score: 0.75,
            },
            VectorHit {
                doc_id: "inc_8472".into(),
                score: 0.72,
            },
        ];
        let fused_b = rrf_fuse(&id_bm25, &template_vec, RrfConfig::default(), 3);
        assert_eq!(fused_b[0].doc_id, "inc_8472");
    }
}
