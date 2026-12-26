//! DuckDB/SQLancer-Style Logical-Tautology Fuzzer, Per-Allocation OOM Injection Sweep,
//! and Real Multipart `.kseg` Crash/Corruption Chaos Verification (Slice 21.2 & 21.3).
//!
//! Zero external RNG dependencies: uses a deterministic SplitMix64 PRNG reproducible on every CI
//! run (override seed via `KALLIMA_FUZZ_SEED=<u64>`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use kallima_core::clock::ManualClock;
use kallima_core::config::{
    CacheConfig, CompactionConfig, EncryptionConfig, EngineConfig, StorageConfig,
};
use kallima_core::dtype::{DType, KleeneBool, ScalarValue};
use kallima_core::governance::VerifyOptions;
use kallima_core::index::default_registry;
use kallima_core::plan::expr::{BinaryOp, Expr, UnaryOp};
use kallima_core::storage::crypto::{parse_hex_key_32, InMemoryKeyProvider};
use kallima_core::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
use kallima_core::storage::layout::{KcolV2Column, KcolV2Reader, KcolV2WriteOptions, KcolV2Writer};
use kallima_core::storage::StorageClient;
use kallima_core::types::{AttrValue, Filter};
use kallima_core::{
    ConsistencyLevel, KallimaEngine, KallimaError, QueryRequest, ScanRequest, UpsertDoc,
};
use object_store::memory::InMemory;
use tempfile::TempDir;

const BASE_MS: i64 = 1_760_000_000_000;
const TEST_KENC_HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[derive(Clone)]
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

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn gen_bool(&mut self, numerator: usize, denom: usize) -> bool {
        self.gen_range(denom) < numerator
    }
}

fn fuzz_seed() -> u64 {
    std::env::var("KALLIMA_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x51A1_CE20_2612_2021)
}

fn rand_unit_vec(rng: &mut SplitMix64, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0_f32;
    for _ in 0..dim {
        let raw = ((rng.next_u64() & 0xFFFF) as f32) / 32768.0 - 1.0;
        v.push(raw);
        norm_sq += raw * raw;
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for x in &mut v {
        *x *= inv;
    }
    v
}

#[derive(Clone)]
struct OracleRow {
    id: String,
    attrs: BTreeMap<String, AttrValue>,
}

#[inline]
fn kb(b: bool) -> KleeneBool {
    if b {
        KleeneBool::True
    } else {
        KleeneBool::False
    }
}

fn eval_expr_oracle(expr: &Expr, row: &OracleRow) -> KleeneBool {
    match expr {
        Expr::Literal { value } => match value {
            ScalarValue::Bool(b) => kb(*b),
            ScalarValue::Null => KleeneBool::Unknown,
            _ => KleeneBool::False,
        },
        Expr::Unary { op, expr: inner } => match op {
            UnaryOp::Not => eval_expr_oracle(inner, row).not(),
            UnaryOp::IsNull => {
                let is_null = match inner.as_ref() {
                    Expr::Column { name } => !row.attrs.contains_key(name),
                    Expr::Literal { value } => matches!(value, ScalarValue::Null),
                    other => eval_expr_oracle(other, row) == KleeneBool::Unknown,
                };
                kb(is_null)
            }
            UnaryOp::IsNotNull => {
                let is_null = match inner.as_ref() {
                    Expr::Column { name } => !row.attrs.contains_key(name),
                    Expr::Literal { value } => matches!(value, ScalarValue::Null),
                    other => eval_expr_oracle(other, row) == KleeneBool::Unknown,
                };
                kb(!is_null)
            }
            UnaryOp::Neg => KleeneBool::Unknown,
        },
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => eval_expr_oracle(left, row).and(eval_expr_oracle(right, row)),
            BinaryOp::Or => eval_expr_oracle(left, row).or(eval_expr_oracle(right, row)),
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Lte
            | BinaryOp::Gt
            | BinaryOp::Gte => {
                let lval = resolve_scalar(left, row);
                let rval = resolve_scalar(right, row);
                match (lval, rval) {
                    (ScalarValue::Null, _) | (_, ScalarValue::Null) => KleeneBool::Unknown,
                    (lv, rv) => {
                        let cmp = compare_scalars(&lv, &rv);
                        match cmp {
                            None => KleeneBool::Unknown,
                            Some(ord) => kb(match op {
                                BinaryOp::Eq => ord == std::cmp::Ordering::Equal,
                                BinaryOp::Ne => ord != std::cmp::Ordering::Equal,
                                BinaryOp::Lt => ord == std::cmp::Ordering::Less,
                                BinaryOp::Lte => ord != std::cmp::Ordering::Greater,
                                BinaryOp::Gt => ord == std::cmp::Ordering::Greater,
                                BinaryOp::Gte => ord != std::cmp::Ordering::Less,
                                _ => false,
                            }),
                        }
                    }
                }
            }
            _ => KleeneBool::Unknown,
        },
        Expr::InList {
            expr: inner,
            list,
            negated,
        } => {
            let val = resolve_scalar(inner, row);
            if matches!(val, ScalarValue::Null) {
                return if list.is_empty() {
                    kb(*negated)
                } else {
                    KleeneBool::Unknown
                };
            }
            let mut saw_null = false;
            for item_val in list {
                if matches!(item_val, ScalarValue::Null) {
                    saw_null = true;
                    continue;
                }
                if compare_scalars(&val, item_val) == Some(std::cmp::Ordering::Equal) {
                    return kb(!negated);
                }
            }
            if saw_null {
                KleeneBool::Unknown
            } else {
                kb(*negated)
            }
        }
        _ => KleeneBool::Unknown,
    }
}

fn resolve_scalar(expr: &Expr, row: &OracleRow) -> ScalarValue {
    match expr {
        Expr::Literal { value } => value.clone(),
        Expr::Column { name } => match row.attrs.get(name) {
            None => ScalarValue::Null,
            Some(AttrValue::Bool(b)) => ScalarValue::Bool(*b),
            Some(AttrValue::I64(i)) => ScalarValue::I64(*i),
            Some(AttrValue::F64(f)) => ScalarValue::F64(*f),
            Some(AttrValue::String(s)) => ScalarValue::Utf8(s.clone()),
            Some(AttrValue::StringList(_)) => ScalarValue::Null,
        },
        _ => ScalarValue::Null,
    }
}

fn compare_scalars(a: &ScalarValue, b: &ScalarValue) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => Some(x.cmp(y)),
        (ScalarValue::I64(x), ScalarValue::I64(y)) => Some(x.cmp(y)),
        (ScalarValue::F64(x), ScalarValue::F64(y)) => x.partial_cmp(y),
        (ScalarValue::I64(x), ScalarValue::F64(y)) => (*x as f64).partial_cmp(y),
        (ScalarValue::F64(x), ScalarValue::I64(y)) => x.partial_cmp(&(*y as f64)),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn gen_atomic_expr(rng: &mut SplitMix64) -> Expr {
    let cats = ["alpha", "beta", "gamma", "delta", "omega"];
    match rng.gen_range(6) {
        0 => {
            let op = match rng.gen_range(6) {
                0 => BinaryOp::Eq,
                1 => BinaryOp::Ne,
                2 => BinaryOp::Lt,
                3 => BinaryOp::Lte,
                4 => BinaryOp::Gt,
                _ => BinaryOp::Gte,
            };
            let v = (rng.gen_range(7) as i64) * 10 - 10;
            Expr::Binary {
                left: Box::new(Expr::Column {
                    name: "score".into(),
                }),
                op,
                right: Box::new(Expr::Literal {
                    value: ScalarValue::I64(v),
                }),
            }
        }
        1 => {
            let op = if rng.gen_bool(1, 2) {
                BinaryOp::Eq
            } else {
                BinaryOp::Ne
            };
            let c = cats[rng.gen_range(cats.len())];
            Expr::Binary {
                left: Box::new(Expr::Column { name: "cat".into() }),
                op,
                right: Box::new(Expr::Literal {
                    value: ScalarValue::Utf8(c.into()),
                }),
            }
        }
        2 => {
            let op = match rng.gen_range(4) {
                0 => BinaryOp::Lt,
                1 => BinaryOp::Lte,
                2 => BinaryOp::Gt,
                _ => BinaryOp::Gte,
            };
            let f = (rng.gen_range(5) as f64) * 0.5;
            Expr::Binary {
                left: Box::new(Expr::Column {
                    name: "ratio".into(),
                }),
                op,
                right: Box::new(Expr::Literal {
                    value: ScalarValue::F64(f),
                }),
            }
        }
        3 => Expr::Binary {
            left: Box::new(Expr::Column {
                name: "flag".into(),
            }),
            op: BinaryOp::Eq,
            right: Box::new(Expr::Literal {
                value: ScalarValue::Bool(rng.gen_bool(1, 2)),
            }),
        },
        4 => {
            let col = ["score", "cat", "ratio", "flag"][rng.gen_range(4)];
            let op = if rng.gen_bool(1, 2) {
                UnaryOp::IsNull
            } else {
                UnaryOp::IsNotNull
            };
            Expr::Unary {
                op,
                expr: Box::new(Expr::Column { name: col.into() }),
            }
        }
        _ => {
            let k = rng.gen_range(3) + 1;
            let mut list = Vec::with_capacity(k);
            for _ in 0..k {
                list.push(ScalarValue::Utf8(cats[rng.gen_range(cats.len())].into()));
            }
            Expr::InList {
                expr: Box::new(Expr::Column { name: "cat".into() }),
                list,
                negated: rng.gen_bool(1, 3),
            }
        }
    }
}

fn gen_nested_expr(rng: &mut SplitMix64, depth: usize) -> Expr {
    if depth == 0 || rng.gen_bool(1, 3) {
        return gen_atomic_expr(rng);
    }
    match rng.gen_range(3) {
        0 => Expr::Binary {
            left: Box::new(gen_nested_expr(rng, depth - 1)),
            op: BinaryOp::And,
            right: Box::new(gen_nested_expr(rng, depth - 1)),
        },
        1 => Expr::Binary {
            left: Box::new(gen_nested_expr(rng, depth - 1)),
            op: BinaryOp::Or,
            right: Box::new(gen_nested_expr(rng, depth - 1)),
        },
        _ => Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(gen_nested_expr(rng, depth - 1)),
        },
    }
}

fn gen_filter_for_pruning(rng: &mut SplitMix64) -> Filter {
    let cats = ["alpha", "beta", "gamma", "delta"];
    match rng.gen_range(6) {
        0 => Filter::Eq {
            field: "cat".into(),
            value: AttrValue::String(cats[rng.gen_range(cats.len())].into()),
        },
        1 => Filter::Gte {
            field: "score".into(),
            value: AttrValue::I64((rng.gen_range(6) as i64) * 10),
        },
        2 => Filter::In {
            field: "cat".into(),
            values: vec![
                AttrValue::String(cats[rng.gen_range(cats.len())].into()),
                AttrValue::String(cats[rng.gen_range(cats.len())].into()),
            ],
        },
        3 => Filter::Prefix {
            field: "cat".into(),
            prefix: ["al", "be", "ga", "de"][rng.gen_range(4)].into(),
        },
        4 => Filter::And(vec![
            Filter::Eq {
                field: "cat".into(),
                value: AttrValue::String(cats[rng.gen_range(cats.len())].into()),
            },
            Filter::Lte {
                field: "score".into(),
                value: AttrValue::I64((rng.gen_range(5) as i64) * 10 + 10),
            },
        ]),
        _ => Filter::Exists {
            field: ["score", "cat", "flag"][rng.gen_range(3)].into(),
        },
    }
}

fn eval_filter_oracle(filter: &Filter, row: &OracleRow) -> bool {
    match filter {
        Filter::Eq { field, value } => row.attrs.get(field) == Some(value),
        Filter::Gte { field, value } => match (row.attrs.get(field), value) {
            (Some(AttrValue::I64(a)), AttrValue::I64(b)) => a >= b,
            _ => false,
        },
        Filter::Lte { field, value } => match (row.attrs.get(field), value) {
            (Some(AttrValue::I64(a)), AttrValue::I64(b)) => a <= b,
            _ => false,
        },
        Filter::In { field, values } => row
            .attrs
            .get(field)
            .is_some_and(|v| values.iter().any(|x| x == v)),
        Filter::Prefix { field, prefix } => match row.attrs.get(field) {
            Some(AttrValue::String(s)) => s.starts_with(prefix.as_str()),
            _ => false,
        },
        Filter::Exists { field } => row.attrs.contains_key(field),
        Filter::And(xs) => xs.iter().all(|f| eval_filter_oracle(f, row)),
        _ => false,
    }
}

fn build_engine(
    store: Arc<InMemory>,
    clock: Arc<ManualClock>,
    cache_dir: &Path,
    vec_engine: &str,
    memory_budget_bytes: Option<u64>,
    encryption_hex: Option<&str>,
) -> (Arc<StorageClient>, KallimaEngine) {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: cache_dir.to_path_buf(),
            idle_unload_secs: 0,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v2".to_string(),
        default_vector_engine: vec_engine.to_string(),
        ..EngineConfig::default()
    };
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;
    cfg.io.retry_base_ms = 2;
    if let Some(budget) = memory_budget_bytes {
        cfg.runtime.memory_budget_bytes = budget;
    }

    let mut storage = StorageClient::new_with_io(store, None, cfg.io.clone());
    if let Some(hex) = encryption_hex {
        let key = parse_hex_key_32(hex).unwrap();
        storage = storage.with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
            "fuzz-key", key,
        )));
        cfg.encryption = EncryptionConfig {
            master_key_hex: Some(hex.to_string()),
            key_id: Some("fuzz-key".to_string()),
        };
    }
    let storage = Arc::new(storage);
    let eng = KallimaEngine::open_with(cfg, default_registry(), clock, storage.clone()).unwrap();
    (storage, eng)
}

async fn scan_ids_for_expr(eng: &KallimaEngine, ns: &str, expr: Expr) -> BTreeSet<String> {
    let req = ScanRequest {
        expr: Some(expr),
        limit: 1000,
        consistency: ConsistencyLevel::Strong,
        ..ScanRequest::default()
    };
    let resp = eng.scan(ns, req).await.unwrap();
    resp.documents.into_iter().map(|d| d.id).collect()
}

async fn verify_sqlancer_round(
    eng: &KallimaEngine,
    ns: &str,
    oracle: &BTreeMap<String, OracleRow>,
    rng: &mut SplitMix64,
    tier_label: &str,
    rounds: usize,
) {
    let total_live = oracle.len();
    let all_live_ids: BTreeSet<String> = oracle.keys().cloned().collect();

    for r in 0..rounds {
        let p = gen_nested_expr(rng, 2);
        let q = gen_nested_expr(rng, 1);

        let not_p = Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(p.clone()),
        };
        let p_is_null = Expr::Unary {
            op: UnaryOp::IsNull,
            expr: Box::new(p.clone()),
        };
        let p_and_q = Expr::Binary {
            left: Box::new(p.clone()),
            op: BinaryOp::And,
            right: Box::new(q.clone()),
        };
        let p_or_q = Expr::Binary {
            left: Box::new(p.clone()),
            op: BinaryOp::Or,
            right: Box::new(q.clone()),
        };

        let ids_p = scan_ids_for_expr(eng, ns, p.clone()).await;
        let ids_not_p = scan_ids_for_expr(eng, ns, not_p).await;
        let ids_null_p = scan_ids_for_expr(eng, ns, p_is_null).await;
        let ids_and = scan_ids_for_expr(eng, ns, p_and_q).await;
        let ids_or = scan_ids_for_expr(eng, ns, p_or_q).await;

        // 1. Exact oracle equivalence for P
        let oracle_p: BTreeSet<String> = oracle
            .values()
            .filter(|row| eval_expr_oracle(&p, row) == KleeneBool::True)
            .map(|row| row.id.clone())
            .collect();
        assert_eq!(
            ids_p, oracle_p,
            "[{tier_label} round {r}] engine P diverged from Kleene oracle for expr={p:?}"
        );

        // 2. SQLancer Kleene 3-valued tautology partition:
        //    count(P) + count(NOT P) + count(P IS NULL) == count(*)
        assert_eq!(
            ids_p.len() + ids_not_p.len() + ids_null_p.len(),
            total_live,
            "[{tier_label} round {r}] Kleene partition sum violated for P={p:?}: |P|={}, |!P|={}, |NULL|={}, total={total_live}",
            ids_p.len(),
            ids_not_p.len(),
            ids_null_p.len()
        );
        assert!(
            ids_p.is_disjoint(&ids_not_p)
                && ids_p.is_disjoint(&ids_null_p)
                && ids_not_p.is_disjoint(&ids_null_p),
            "[{tier_label} round {r}] Kleene partition overlap for P={p:?}"
        );
        let mut union = ids_p.clone();
        union.extend(ids_not_p.iter().cloned());
        union.extend(ids_null_p.iter().cloned());
        assert_eq!(union, all_live_ids);

        // 3. SQLancer monotonicity: query(P AND Q) ⊆ query(P) ⊆ query(P OR Q)
        assert!(
            ids_and.is_subset(&ids_p),
            "[{tier_label} round {r}] monotonicity violated: (P AND Q) not subset of P"
        );
        assert!(
            ids_p.is_subset(&ids_or),
            "[{tier_label} round {r}] monotonicity violated: P not subset of (P OR Q)"
        );

        // 4. Pruning vs unpruned brute-force oracle on vector + scalar Filter (0 false negatives!)
        let flt = gen_filter_for_pruning(rng);
        let expected_flt: BTreeSet<String> = oracle
            .values()
            .filter(|row| eval_filter_oracle(&flt, row))
            .map(|row| row.id.clone())
            .collect();
        let cnt = eng
            .count(ns, Some(flt.clone()), ConsistencyLevel::Strong)
            .await
            .unwrap();
        assert_eq!(
            cnt,
            expected_flt.len(),
            "[{tier_label} round {r}] count mismatch for filter={flt:?}"
        );

        let qvec = rand_unit_vec(rng, 16);
        let vq = QueryRequest {
            vector: Some(qvec),
            filter: Some(flt.clone()),
            top_k: total_live.max(1),
            rerank_exact: true,
            consistency: ConsistencyLevel::Strong,
            ..QueryRequest::default()
        };
        let vresp = eng.query(ns, vq).await.unwrap();
        let v_ids: BTreeSet<String> = vresp.results.into_iter().map(|h| h.id).collect();
        assert!(
            v_ids.is_subset(&expected_flt),
            "[{tier_label} round {r}] vector pre-filter returned false positive for filter={flt:?}"
        );
        // When expected_flt is non-empty, Bloom/ZoneMap pruning must never cause 0 hits (0 false negatives!)
        if !expected_flt.is_empty() {
            assert!(
                !v_ids.is_empty(),
                "[{tier_label} round {r}] ZERO-HIT FALSE NEGATIVE under ZoneMap/Bloom pruning for filter={flt:?} (expected {} matches)",
                expected_flt.len()
            );
        }
    }
}

#[tokio::test]
async fn test_sqlancer_kleene_tautology_and_pruning_differential_fuzz() {
    let seed = fuzz_seed();
    let mut rng = SplitMix64::new(seed);
    let store = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(BASE_MS));
    let cache1 = TempDir::new().unwrap();
    let (_, eng) = build_engine(
        store.clone(),
        clock.clone(),
        cache1.path(),
        "ivf-rabitq-v1",
        None,
        None,
    );

    let ns = "sqlancer_fuzz";
    let cats = ["alpha", "beta", "gamma", "delta"];
    let mut oracle: BTreeMap<String, OracleRow> = BTreeMap::new();
    let mut batch = Vec::new();
    for i in 0..96 {
        let id = format!("fdoc_{i:03}");
        let mut attrs = BTreeMap::new();
        if rng.gen_bool(4, 5) {
            attrs.insert(
                "cat".into(),
                AttrValue::String(cats[rng.gen_range(cats.len())].into()),
            );
        }
        if rng.gen_bool(4, 5) {
            attrs.insert(
                "score".into(),
                AttrValue::I64((rng.gen_range(7) as i64) * 10 - 10),
            );
        }
        if rng.gen_bool(3, 4) {
            attrs.insert(
                "ratio".into(),
                AttrValue::F64((rng.gen_range(6) as f64) * 0.5),
            );
        }
        if rng.gen_bool(3, 4) {
            attrs.insert("flag".into(), AttrValue::Bool(rng.gen_bool(1, 2)));
        }
        oracle.insert(
            id.clone(),
            OracleRow {
                id: id.clone(),
                attrs: attrs.clone(),
            },
        );
        batch.push(UpsertDoc {
            id,
            text: Some(format!("sqlancer row {i} fuzzing")),
            vector: Some(rand_unit_vec(&mut rng, 16)),
            named_vectors: BTreeMap::new(),
            attributes: attrs,
            created_at_ms: None,
            ttl_secs: None,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        });
    }
    eng.upsert(ns, batch).await.unwrap();

    // Tier A: Hot DeltaOverlay (40 randomized Kleene + pruning rounds)
    verify_sqlancer_round(&eng, ns, &oracle, &mut rng, "hot_delta", 40).await;

    // Tier B: Compacted base + minor L0 deletes/overwrites + hot delta shadow
    eng.compact_full(ns).await.unwrap();
    let mut dels = Vec::new();
    for i in (0..96).step_by(9) {
        let id = format!("fdoc_{i:03}");
        oracle.remove(&id);
        dels.push(id);
    }
    eng.delete(ns, dels).await.unwrap();
    eng.compact(ns).await.unwrap();

    // Hot delta shadow overwrite on 8 live docs
    let mut updates = Vec::new();
    for i in (1..40).step_by(5) {
        let id = format!("fdoc_{i:03}");
        if !oracle.contains_key(&id) {
            continue;
        }
        let mut attrs = BTreeMap::new();
        attrs.insert("cat".into(), AttrValue::String("gamma".into()));
        attrs.insert("score".into(), AttrValue::I64(50));
        oracle.insert(
            id.clone(),
            OracleRow {
                id: id.clone(),
                attrs: attrs.clone(),
            },
        );
        updates.push(UpsertDoc {
            id,
            text: Some(format!("shadow updated {i}")),
            vector: Some(rand_unit_vec(&mut rng, 16)),
            named_vectors: BTreeMap::new(),
            attributes: attrs,
            created_at_ms: None,
            ttl_secs: None,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        });
    }
    eng.upsert(ns, updates).await.unwrap();
    verify_sqlancer_round(&eng, ns, &oracle, &mut rng, "lsm_del_plus_delta", 40).await;

    // Tier C: Full compaction + fresh cold restart (ZoneMap + KCOL Bitmap + KRBQ Bloom ON)
    eng.compact_full(ns).await.unwrap();
    eng.shutdown().await;

    let cache2 = TempDir::new().unwrap();
    let (_, eng_cold) = build_engine(
        store.clone(),
        clock.clone(),
        cache2.path(),
        "ivf-rabitq-v1",
        None,
        None,
    );
    verify_sqlancer_round(&eng_cold, ns, &oracle, &mut rng, "compacted_cold_range", 40).await;

    let fsck = eng_cold
        .verify_namespace(ns, VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        fsck.healthy,
        "sqlancer fuzz store failed fsck: {:?}",
        fsck.issues
    );
    eng_cold.shutdown().await;

    // Bonus: KCOL v2 (`storage::layout`) ZoneMap differential check on the exact same randomized rows!
    let tmp = TempDir::new().unwrap();
    let kcol2_path = tmp.path().join("fuzz.kcol2");
    let rows_vec: Vec<&OracleRow> = oracle.values().collect();
    let cols = vec![
        KcolV2Column::new(
            "id",
            DType::Utf8,
            rows_vec
                .iter()
                .map(|r| ScalarValue::Utf8(r.id.clone()))
                .collect(),
        ),
        KcolV2Column::new(
            "score",
            DType::I64,
            rows_vec
                .iter()
                .map(|r| match r.attrs.get("score") {
                    Some(AttrValue::I64(v)) => ScalarValue::I64(*v),
                    _ => ScalarValue::Null,
                })
                .collect(),
        ),
    ];
    KcolV2Writer::new(KcolV2WriteOptions {
        chunk_size: 16,
        bitmap_max_cardinality: 64,
    })
    .write_columns(&kcol2_path, &cols)
    .unwrap();
    let reader = KcolV2Reader::open(&kcol2_path).unwrap();
    assert_eq!(reader.num_rows(), rows_vec.len());
    let decoded = reader.read_column("score").unwrap();
    for (idx, row) in rows_vec.iter().enumerate() {
        let expected = match row.attrs.get("score") {
            Some(AttrValue::I64(v)) => ScalarValue::I64(*v),
            _ => ScalarValue::Null,
        };
        assert_eq!(
            decoded[idx], expected,
            "KCOL v2 lossless decode mismatch at row {idx}"
        );
    }
}

fn count_open_fds() -> usize {
    fs::read_dir("/proc/self/fd")
        .map(|it| it.count())
        .unwrap_or(0)
}

#[tokio::test]
async fn test_per_allocation_oom_injection_sweep_write_query_compact() {
    // /proc/self/fd is process-wide. Neither concurrent runs of the
    // fuzzer nor the multipart test may affect this leak check.
    #[cfg(target_os = "linux")]
    {
        const ISOLATED: &str = "KALLIMA_FD_SWEEP_CHILD";
        if std::env::var_os(ISOLATED).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "test_per_allocation_oom_injection_sweep_write_query_compact",
                ])
                .env(ISOLATED, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "isolated FD sweep failed: {stdout} {}",
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
    }

    let fd_before = count_open_fds();
    let mut total_rejections_observed = 0u64;

    // Deterministically trigger MemoryManager rejection at the N-th reservation (n = 0..16)
    // across write, compaction, and cold query paths.
    for n in 0..16_u64 {
        let store = Arc::new(InMemory::new());
        let clock = Arc::new(ManualClock::new(BASE_MS));
        let cache_dir = TempDir::new().unwrap();
        let (_, eng) = build_engine(
            store.clone(),
            clock.clone(),
            cache_dir.path(),
            "ivf-rabitq-v1",
            Some(32 * 1024 * 1024),
            None,
        );
        let mem = eng.memory_manager().clone();
        let ns = format!("oom_sweep_{n}");

        let docs: Vec<UpsertDoc> = (0..16)
            .map(|i| {
                let mut attrs = BTreeMap::new();
                attrs.insert("g".into(), AttrValue::I64(i % 4));
                UpsertDoc {
                    id: format!("d_{i:02}"),
                    text: Some(format!("oom sweep doc {i} memory reservation safety")),
                    vector: Some(vec![if i % 2 == 0 { 1.0 } else { 0.0 }; 8]),
                    named_vectors: BTreeMap::new(),
                    attributes: attrs,
                    created_at_ms: None,
                    ttl_secs: None,
                    valid_from_ms: None,
                    valid_until_ms: None,
                    importance: None,
                }
            })
            .collect();

        // Arm OOM at reservation #n, then exercise write -> compact -> cold query
        mem.inject_oom_after(n);
        let _ = eng.upsert(&ns, docs.clone()).await;
        // Ensure namespace has data even if upsert rejected
        if eng
            .count(&ns, None, ConsistencyLevel::Strong)
            .await
            .unwrap_or(0)
            == 0
        {
            eng.upsert(&ns, docs).await.unwrap();
        }
        let _ = eng.compact_full(&ns).await;

        let q = QueryRequest {
            text: Some("memory reservation".into()),
            vector: Some(vec![1.0; 8]),
            top_k: 5,
            consistency: ConsistencyLevel::Strong,
            ..QueryRequest::default()
        };
        let _ = eng.query(&ns, q.clone()).await;

        total_rejections_observed += mem.stats().total_rejections;

        // Verify store integrity (0 corrupt files!)
        let fsck = eng
            .verify_namespace(&ns, VerifyOptions::default())
            .await
            .unwrap();
        assert!(
            fsck.healthy,
            "OOM sweep n={n} left unhealthy namespace: {:?}",
            fsck.issues
        );

        // Shut down & drop engine -> assert 0 leaked MemoryReservation bytes!
        eng.shutdown().await;
        drop(eng);
        assert_eq!(
            mem.used_bytes(),
            0,
            "OOM sweep n={n} leaked {} MemoryReservation bytes after engine drop!",
            mem.used_bytes()
        );
    }

    assert!(
        total_rejections_observed >= 4,
        "expected deterministic OOM sweep to fire across multiple reservations, got {total_rejections_observed}"
    );

    // Cold-path OOM sweep: compact first, then sweep inject_oom_after(0..8) on pure cold queries
    let store = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(BASE_MS));
    let init_cache = TempDir::new().unwrap();
    let (_, init_eng) = build_engine(
        store.clone(),
        clock.clone(),
        init_cache.path(),
        "ivf-rabitq-v1",
        None,
        None,
    );
    let seed_docs: Vec<UpsertDoc> = (0..32)
        .map(|i| UpsertDoc {
            id: format!("c_{i:02}"),
            text: Some(format!("cold oom safety document {i}")),
            vector: Some(vec![((i % 5) as f32 + 0.1) / 5.0; 16]),
            named_vectors: BTreeMap::new(),
            attributes: BTreeMap::new(),
            created_at_ms: None,
            ttl_secs: None,
            valid_from_ms: None,
            valid_until_ms: None,
            importance: None,
        })
        .collect();
    init_eng.upsert("cold_oom", seed_docs).await.unwrap();
    init_eng.compact_full("cold_oom").await.unwrap();
    init_eng.shutdown().await;

    let mut cold_rejections_observed = 0u64;
    for n in 0..8_u64 {
        let cold_cache = TempDir::new().unwrap();
        let (_, cold_eng) = build_engine(
            store.clone(),
            clock.clone(),
            cold_cache.path(),
            "ivf-rabitq-v1",
            None,
            None,
        );
        let mem = cold_eng.memory_manager().clone();
        mem.inject_oom_after(n);
        let q = QueryRequest {
            text: Some("cold oom safety".into()),
            vector: Some(vec![0.5; 16]),
            top_k: 5,
            consistency: ConsistencyLevel::Strong,
            ..QueryRequest::default()
        };
        let _ = cold_eng.query("cold_oom", q).await;
        cold_rejections_observed += mem.stats().total_rejections;
        let fsck = cold_eng
            .verify_namespace("cold_oom", VerifyOptions::default())
            .await
            .unwrap();
        assert!(fsck.healthy, "cold OOM n={n} corrupted store");
        cold_eng.shutdown().await;
        drop(cold_eng);
        assert_eq!(
            mem.used_bytes(),
            0,
            "cold OOM n={n} leaked MemoryReservation bytes"
        );
    }
    assert!(
        cold_rejections_observed >= 1,
        "expected cold-path OOM sweep to fire, got {cold_rejections_observed}"
    );

    let fd_after = count_open_fds();
    if fd_before > 0 && fd_after > 0 {
        let delta = fd_after.saturating_sub(fd_before);
        assert!(
            delta <= 4,
            "OOM injection sweep leaked file descriptors: before={fd_before}, after={fd_after} (delta={delta})"
        );
    }
}

#[tokio::test]
async fn test_multipart_kseg_crash_abort_and_1bit_corruption_matrix() {
    // 1. Real multipart upload crash mid-part & before complete -> abort() leaves 0 partial object!
    for encrypted in [false, true] {
        let store = Arc::new(InMemory::new());
        let mut storage = StorageClient::new(store.clone(), None);
        if encrypted {
            let key = parse_hex_key_32(TEST_KENC_HEX).unwrap();
            storage = storage.with_key_provider(Arc::new(InMemoryKeyProvider::from_master_key(
                "mp-key", key,
            )));
        }

        let tmp = TempDir::new().unwrap();
        let payload_path = tmp.path().join("big_seg.kseg");
        let payload: Vec<u8> = (0..160_000).map(|i| (i * 31 % 251) as u8).collect();
        fs::write(&payload_path, &payload).unwrap();

        let key_part_fail = storage.segment_key("mp_ns", "seg_part_fail");
        // Crash on part #2 (skip_hits = 1)
        storage.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::SegmentMultipartUpload,
                FaultAction::StorageError("simulated mid-multipart disconnect".into()),
            )
            .with_skip_hits(1),
        );
        let err = storage
            .put_create_file_with_threshold(&key_part_fail, &payload_path, 8 * 1024, 8 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, KallimaError::Storage(_)));
        assert_eq!(
            storage
                .fault_injector()
                .fired_count(FailpointKind::SegmentMultipartUpload),
            1
        );
        // Must have aborted cleanly -> object MUST NOT exist!
        assert!(
            !storage.exists(&key_part_fail).await.unwrap(),
            "aborted multipart upload (encrypted={encrypted}) leaked partial object!"
        );

        // Crash right before upload.complete()
        let key_complete_fail = storage.segment_key("mp_ns", "seg_complete_fail");
        storage.fault_injector().add_rule(FaultRule::once(
            FailpointKind::SegmentMultipartComplete,
            FaultAction::StorageError("simulated crash before complete".into()),
        ));
        let err2 = storage
            .put_create_file_with_threshold(&key_complete_fail, &payload_path, 8 * 1024, 8 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err2, KallimaError::Storage(_)));
        assert!(
            !storage.exists(&key_complete_fail).await.unwrap(),
            "failed complete() (encrypted={encrypted}) leaked partial object!"
        );

        // Clean retry succeeds losslessly!
        storage
            .put_create_file_with_threshold(&key_complete_fail, &payload_path, 8 * 1024, 8 * 1024)
            .await
            .unwrap();
        let read_back = storage
            .get_bytes(&key_complete_fail)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(read_back.as_ref(), payload.as_slice());
    }

    // 2. Deterministic 1-bit silent corruption on ReadRange (both plaintext KSG2 CRC32 & KENC v1 GCM AEAD)
    for encrypted in [false, true] {
        let store = Arc::new(InMemory::new());
        let clock = Arc::new(ManualClock::new(BASE_MS));
        let c1 = TempDir::new().unwrap();
        let (_, eng1) = build_engine(
            store.clone(),
            clock.clone(),
            c1.path(),
            "flat-sq8-v1",
            None,
            if encrypted { Some(TEST_KENC_HEX) } else { None },
        );
        // > 64 KiB incompressible segment so cold get takes the HTTP Range path!
        let mut vrng = SplitMix64::new(0xC022_0077);
        let docs: Vec<UpsertDoc> = (0..240)
            .map(|i| UpsertDoc {
                id: format!("r_{i:04}"),
                text: Some(format!(
                    "range corruption check payload {i} alpha beta gamma"
                )),
                vector: Some(rand_unit_vec(&mut vrng, 128)),
                named_vectors: BTreeMap::new(),
                attributes: BTreeMap::new(),
                created_at_ms: None,
                ttl_secs: None,
                valid_from_ms: None,
                valid_until_ms: None,
                importance: None,
            })
            .collect();
        eng1.upsert("corrupt_ns", docs).await.unwrap();
        eng1.compact_full("corrupt_ns").await.unwrap();
        eng1.shutdown().await;

        let c2 = TempDir::new().unwrap();
        let (storage2, eng2) = build_engine(
            store.clone(),
            clock.clone(),
            c2.path(),
            "flat-sq8-v1",
            None,
            if encrypted { Some(TEST_KENC_HEX) } else { None },
        );
        // Plaintext: skip_hits=1 hits the actual `docs.kcol` entry Range (verifying KSG2 entry CRC32).
        // Encrypted: skip_hits=0 hits the very first encrypted block Range (verifying KENC v1 GCM AEAD).
        let skip = if encrypted { 0 } else { 1 };
        storage2.fault_injector().add_rule(
            FaultRule::once(
                FailpointKind::ReadRange,
                FaultAction::FlipBitRead {
                    byte_offset: 8,
                    bit_mask: 0x04,
                },
            )
            .with_key_contains(".kseg")
            .with_skip_hits(skip),
        );
        let err = eng2
            .get(
                "corrupt_ns",
                &["r_0001".to_string()],
                false,
                ConsistencyLevel::Strong,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, KallimaError::CorruptArtifact(_)),
            "expected CorruptArtifact (KLM-5001) on 1-bit Range corruption (encrypted={encrypted}), got {err:?}"
        );
        assert_eq!(
            storage2
                .fault_injector()
                .fired_count(FailpointKind::ReadRange),
            1
        );

        // Retry with clean wire succeeds losslessly
        let ok = eng2
            .get(
                "corrupt_ns",
                &["r_0001".to_string()],
                false,
                ConsistencyLevel::Strong,
            )
            .await
            .unwrap();
        assert_eq!(ok.len(), 1);
        eng2.shutdown().await;
    }
}
