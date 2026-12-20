use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kallima_core::clock::{Clock, ManualClock};
use kallima_core::index::default_registry;
use kallima_core::storage::StorageClient;
use kallima_core::{
    AggregateGroup, AggregateRequest, AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel,
    Document, EngineConfig, Filter, KallimaEngine, PatchDoc, PatchTtl, QueryRequest, ScanRequest,
    StorageConfig, UpsertDoc,
};
struct Rng64(u64);

impl Rng64 {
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

    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + ((self.next_u64() as usize) % (hi_excl - lo))
    }

    fn range_i64(&mut self, lo: i64, hi_incl: i64) -> i64 {
        let span = (hi_incl - lo + 1) as u64;
        lo + ((self.next_u64() % span) as i64)
    }

    fn range_u64(&mut self, lo: u64, hi_incl: u64) -> u64 {
        let span = hi_incl - lo + 1;
        lo + (self.next_u64() % span)
    }

    fn chance(&mut self, pct: u64) -> bool {
        (self.next_u64() % 100) < pct
    }

    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Pure in-memory reference state machine (Oracle) with zero index or storage complexity.
/// Every operation on `KallimaEngine` must produce results 100% identical to this Oracle!
#[derive(Clone, Default)]
struct ReferenceOracle {
    docs: BTreeMap<String, Document>,
}

impl ReferenceOracle {
    fn upsert(&mut self, batch: &[UpsertDoc], now_ms: i64) {
        for ud in batch {
            let prev_created = ud
                .created_at_ms
                .or_else(|| {
                    self.docs
                        .get(&ud.id)
                        .filter(|d| d.is_alive(now_ms))
                        .map(|d| d.created_at_ms)
                })
                .unwrap_or(now_ms);
            let expires_at_ms = ud
                .ttl_secs
                .map(|s| now_ms.saturating_add((s as i64).saturating_mul(1000)));
            self.docs.insert(
                ud.id.clone(),
                Document {
                    id: ud.id.clone(),
                    text: ud.text.clone(),
                    vector: ud.vector.clone(),
                    attributes: ud.attributes.clone(),
                    created_at_ms: prev_created,
                    updated_at_ms: now_ms,
                    expires_at_ms,
                    ..Default::default()
                },
            );
        }
    }

    fn patch(&mut self, patches: &[PatchDoc], now_ms: i64) {
        for p in patches {
            if let Some(doc) = self.docs.get_mut(&p.id) {
                if doc.is_alive(now_ms) {
                    p.apply_to(doc, now_ms);
                }
            }
        }
    }

    fn delete(&mut self, ids: &[String]) {
        for id in ids {
            self.docs.remove(id);
        }
    }

    fn get(&self, ids: &[String], include_vectors: bool, now_ms: i64) -> Vec<Document> {
        let mut out = Vec::new();
        for id in ids {
            if let Some(d) = self.docs.get(id) {
                if d.is_alive(now_ms) {
                    let mut c = d.clone();
                    if !include_vectors {
                        c.vector = None;
                    }
                    out.push(c);
                }
            }
        }
        out
    }

    fn live_matching(&self, filter: Option<&Filter>, now_ms: i64) -> Vec<Document> {
        self.docs
            .values()
            .filter(|d| d.is_alive(now_ms) && filter.is_none_or(|f| f.matches_attrs(&d.attributes)))
            .cloned()
            .collect()
    }

    fn aggregate(
        &self,
        filter: Option<&Filter>,
        group_by: &[String],
        unwind_list: bool,
        limit: usize,
        now_ms: i64,
    ) -> (usize, Vec<AggregateGroup>) {
        let live = self.live_matching(filter, now_ms);
        let total = live.len();
        if group_by.is_empty() {
            return (total, Vec::new());
        }
        let mut buckets: HashMap<String, (BTreeMap<String, Option<AttrValue>>, usize)> =
            HashMap::new();
        for doc in &live {
            if unwind_list && group_by.len() == 1 {
                let gf = &group_by[0];
                if let Some(AttrValue::StringList(items)) = doc.attributes.get(gf) {
                    if items.is_empty() {
                        let mut km = BTreeMap::new();
                        km.insert(gf.clone(), None);
                        let ks = serde_json::to_string(&km).unwrap();
                        buckets.entry(ks).or_insert((km, 0)).1 += 1;
                    } else {
                        for item in items {
                            let mut km = BTreeMap::new();
                            km.insert(gf.clone(), Some(AttrValue::String(item.clone())));
                            let ks = serde_json::to_string(&km).unwrap();
                            buckets.entry(ks).or_insert((km, 0)).1 += 1;
                        }
                    }
                    continue;
                }
            }
            let mut km = BTreeMap::new();
            for gf in group_by {
                km.insert(gf.clone(), doc.attributes.get(gf).cloned());
            }
            let ks = serde_json::to_string(&km).unwrap();
            buckets.entry(ks).or_insert((km, 0)).1 += 1;
        }
        let mut ranked: Vec<(String, AggregateGroup)> = buckets
            .into_iter()
            .map(|(ks, (key, count))| {
                (
                    ks,
                    AggregateGroup {
                        key,
                        count,
                        metrics: BTreeMap::new(),
                    },
                )
            })
            .collect();
        ranked.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
        if limit > 0 && ranked.len() > limit {
            ranked.truncate(limit);
        }
        let groups = ranked
            .into_iter()
            .take(if limit == 0 { 0 } else { usize::MAX })
            .map(|(_, g)| g)
            .collect();
        (total, groups)
    }
}

fn random_vector(rng: &mut Rng64) -> Vec<f32> {
    let mut v: Vec<f32> = (0..8).map(|_| rng.next_f32_signed()).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-5 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        v[0] = 1.0;
    }
    v
}

fn random_attrs(rng: &mut Rng64) -> BTreeMap<String, AttrValue> {
    let cats = ["preference", "infra", "episodic", "fact"];
    let tag_pool = ["rust", "oss", "python", "arrow", "memory", "ttl"];
    let mut m = BTreeMap::new();
    m.insert(
        "category".into(),
        AttrValue::String(cats[rng.range_usize(0, cats.len())].into()),
    );
    m.insert("importance".into(), AttrValue::I64(rng.range_i64(1, 5)));
    m.insert("verified".into(), AttrValue::Bool(rng.chance(60)));
    if rng.chance(85) {
        let k = rng.range_usize(0, 4);
        let mut tags = Vec::new();
        for _ in 0..k {
            let t = tag_pool[rng.range_usize(0, tag_pool.len())].to_string();
            if !tags.contains(&t) {
                tags.push(t);
            }
        }
        m.insert("tags".into(), AttrValue::StringList(tags));
    }
    if rng.chance(50) {
        m.insert("note".into(), AttrValue::String("ephemeral".into()));
    }
    m
}

fn sample_filters() -> Vec<Option<Filter>> {
    vec![
        None,
        Some(Filter::Eq {
            field: "category".into(),
            value: AttrValue::String("preference".into()),
        }),
        Some(Filter::Contains {
            field: "tags".into(),
            value: "rust".into(),
        }),
        Some(Filter::ContainsAny {
            field: "tags".into(),
            values: vec!["arrow".into(), "oss".into()],
        }),
        Some(Filter::ContainsAll {
            field: "tags".into(),
            values: vec!["rust".into(), "memory".into()],
        }),
        Some(Filter::And(vec![
            Filter::Gte {
                field: "importance".into(),
                value: AttrValue::I64(3),
            },
            Filter::Eq {
                field: "verified".into(),
                value: AttrValue::Bool(true),
            },
            Filter::Not(Box::new(Filter::Contains {
                field: "tags".into(),
                value: "ttl".into(),
            })),
        ])),
        Some(Filter::Ne {
            field: "note".into(),
            value: AttrValue::String("ephemeral".into()),
        }),
        Some(Filter::Exists {
            field: "note".into(),
        }),
        Some(Filter::IsNull {
            field: "note".into(),
        }),
        Some(Filter::Prefix {
            field: "category".into(),
            prefix: "pref".into(),
        }),
        Some(Filter::Prefix {
            field: "tags".into(),
            prefix: "ru".into(),
        }),
        Some(Filter::Regex {
            field: "category".into(),
            pattern: "^(pref|fac)".into(),
        }),
        Some(Filter::Regex {
            field: "tags".into(),
            pattern: "^(arr|mem).*$".into(),
        }),
    ]
}

async fn verify_against_oracle(
    engine: &KallimaEngine,
    ns: &str,
    oracle: &ReferenceOracle,
    now_ms: i64,
    step_label: &str,
) {
    let all_ids: Vec<String> = (0..40).map(|i| format!("doc_{i:02}")).collect();

    // 1. Direct `get` parity (with and without lossless vectors!)
    let got_with_vec = engine
        .get(ns, &all_ids, true, ConsistencyLevel::Strong)
        .await
        .unwrap();
    let exp_with_vec = oracle.get(&all_ids, true, now_ms);
    assert_eq!(
        got_with_vec, exp_with_vec,
        "[{step_label}] get(include_vectors=true) mismatch"
    );

    let got_no_vec = engine
        .get(ns, &all_ids, false, ConsistencyLevel::Strong)
        .await
        .unwrap();
    let exp_no_vec = oracle.get(&all_ids, false, now_ms);
    assert_eq!(
        got_no_vec, exp_no_vec,
        "[{step_label}] get(include_vectors=false) mismatch"
    );

    // 2. Filter `count` + paginated `scan` parity across all filter expressions!
    for (f_idx, f_opt) in sample_filters().iter().enumerate() {
        let actual_cnt = engine
            .count(ns, f_opt.clone(), ConsistencyLevel::Strong)
            .await
            .unwrap();
        let expected_docs = oracle.live_matching(f_opt.as_ref(), now_ms);
        assert_eq!(
            actual_cnt,
            expected_docs.len(),
            "[{step_label}] count mismatch on filter #{f_idx}: {f_opt:?}"
        );

        // Keyset cursor scan in small pages of 5 docs to stress cursor boundaries!
        let mut collected = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = engine
                .scan(
                    ns,
                    ScanRequest {
                        filter: f_opt.clone(),
                        after_id: cursor.clone(),
                        limit: 5,
                        include_text: true,
                        include_vectors: true,
                        include_attributes: true,
                        attribute_projection: None,
                        consistency: ConsistencyLevel::Strong,
                        as_of: None,
                        ..ScanRequest::default()
                    },
                )
                .await
                .unwrap();
            collected.extend(page.documents);
            match page.next_cursor {
                Some(next) => {
                    assert!(
                        cursor.as_ref().is_none_or(|prev| &next > prev),
                        "[{step_label}] scan cursor did not strictly advance"
                    );
                    cursor = Some(next);
                }
                None => break,
            }
        }
        assert_eq!(
            collected, expected_docs,
            "[{step_label}] paginated scan mismatch on filter #{f_idx}"
        );
    }

    // 3. Column projection in `scan`
    let projected = engine
        .scan(
            ns,
            ScanRequest {
                filter: None,
                after_id: None,
                limit: 100,
                include_text: false,
                include_vectors: false,
                include_attributes: true,
                attribute_projection: Some(vec!["category".into()]),
                consistency: ConsistencyLevel::Strong,
                as_of: None,
                ..ScanRequest::default()
            },
        )
        .await
        .unwrap();
    for d in &projected.documents {
        assert!(d.text.is_none());
        assert!(d.vector.is_none());
        assert!(d.attributes.keys().all(|k| k == "category"));
    }

    // 4. Grouped count `aggregate` parity (scalar tuple & unwound tag list)
    for (group_by, unwind) in [
        (vec!["category".to_string(), "verified".to_string()], false),
        (vec!["tags".to_string()], true),
    ] {
        let agg = engine
            .aggregate(
                ns,
                AggregateRequest {
                    filter: None,
                    group_by: group_by.clone(),
                    unwind_list: unwind,
                    limit: 50,
                    consistency: ConsistencyLevel::Strong,
                    as_of: None,
                    ..AggregateRequest::default()
                },
            )
            .await
            .unwrap();
        let (exp_total, exp_groups) = oracle.aggregate(None, &group_by, unwind, 50, now_ms);
        assert_eq!(agg.total_matched, exp_total, "[{step_label}] agg total");
        assert_eq!(
            agg.groups, exp_groups,
            "[{step_label}] agg groups mismatch (unwind={unwind})"
        );
    }
}

#[tokio::test]
async fn test_stateful_random_walk_oracle_equivalence_across_backends_and_restarts() {
    for ft_engine in ["tantivy-split-v1", "sqlite-fts5-v1"] {
        let tmp = tempfile::tempdir().unwrap();
        let obj_root = tmp.path().join("objects");
        let cache_a = tmp.path().join("cache_a");
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));

        let make_cfg = |cache_dir: std::path::PathBuf| EngineConfig {
            default_fulltext_engine: ft_engine.to_string(),
            default_vector_engine: "flat-sq8-v1".to_string(),
            storage: StorageConfig::Local {
                local_root: obj_root.clone(),
            },
            cache: CacheConfig {
                dir: cache_dir,
                max_disk_bytes: 256 * 1024 * 1024,
                max_hot_namespaces: 16,
                idle_unload_secs: 0,
                eventual_window_ms: 0,
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                concurrency: 1,
                writer_memory_bytes: 15 * 1024 * 1024,
                // Disable auto-compaction so our deterministic random walk controls exact compaction points!
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                gc_grace_period_secs: 0,
                ..CompactionConfig::default()
            },
            ..EngineConfig::default()
        };

        let storage = Arc::new(
            StorageClient::from_config(&StorageConfig::Local {
                local_root: obj_root.clone(),
            })
            .unwrap(),
        );
        let mut engine = KallimaEngine::open_with(
            make_cfg(cache_a),
            default_registry(),
            clock.clone(),
            storage.clone(),
        )
        .unwrap();

        let ns = "oracle_main";
        let mut oracle = ReferenceOracle::default();
        let mut branch_snapshot: Option<(String, ReferenceOracle)> = None;
        let mut rng = Rng64::new(20261219);
        let mut cold_gen = 0usize;

        // Pre-seed a 60-doc base segment `S_0` so subsequent small compactions during the 160-step
        // random walk actively exercise multi-segment LSM tiering + per-segment `.del` bitmaps!
        {
            let seed_now = clock.now_ms();
            let mut seed_batch = Vec::with_capacity(60);
            for i in 0..60usize {
                let id = format!("doc_{i:02}");
                seed_batch.push(UpsertDoc {
                    id: id.clone(),
                    text: Some(format!("Base tier seed {id} 双语状态机基线记忆")),
                    vector: Some(random_vector(&mut rng)),
                    attributes: random_attrs(&mut rng),
                    ttl_secs: if i % 9 == 0 { Some(25) } else { None },
                    created_at_ms: None,
                    ..Default::default()
                });
            }
            oracle.upsert(&seed_batch, seed_now);
            engine.upsert(ns, seed_batch).await.unwrap();
            let seed_rep = engine.compact(ns).await.unwrap();
            assert_eq!(seed_rep.segments_after, 1);
        }

        for step in 0..160 {
            clock.advance_ms(rng.range_i64(50, 1999));
            let now_ms = clock.now_ms();
            let roll = rng.range_usize(0, 100);

            if roll < 35 || step == 0 {
                // Batch Upsert (1..=4 docs)
                let n = rng.range_usize(1, 5);
                let mut batch = Vec::with_capacity(n);
                for _ in 0..n {
                    let id = format!("doc_{:02}", rng.range_usize(0, 40));
                    let ttl_secs = match rng.range_usize(0, 4) {
                        0 => Some(rng.range_u64(3, 12)),
                        1 => Some(rng.range_u64(30, 120)),
                        _ => None,
                    };
                    batch.push(UpsertDoc {
                        id: id.clone(),
                        text: Some(format!("Memory {id} step {step} 双语状态机检索测试")),
                        vector: Some(random_vector(&mut rng)),
                        attributes: random_attrs(&mut rng),
                        ttl_secs,
                        created_at_ms: None,
                        ..Default::default()
                    });
                }
                // Deduplicate IDs within a single batch so order within batch is unambiguous.
                let mut dedup = BTreeMap::new();
                for d in batch {
                    dedup.insert(d.id.clone(), d);
                }
                let batch: Vec<UpsertDoc> = dedup.into_values().collect();
                oracle.upsert(&batch, now_ms);
                engine.upsert(ns, batch).await.unwrap();
            } else if roll < 68 {
                // Vector-preserving partial Patch (1..=3 docs, including non-existent/expired IDs!)
                let n = rng.range_usize(1, 4);
                let mut dedup = BTreeMap::new();
                for _ in 0..n {
                    let id = format!("doc_{:02}", rng.range_usize(0, 40));
                    let mut set_attributes = BTreeMap::new();
                    set_attributes.insert("importance".into(), AttrValue::I64(rng.range_i64(1, 5)));
                    if rng.chance(50) {
                        set_attributes.insert(
                            "tags".into(),
                            AttrValue::StringList(vec!["rust".into(), "patched".into()]),
                        );
                    }
                    let unset_attributes = if rng.chance(40) {
                        vec!["note".to_string()]
                    } else {
                        Vec::new()
                    };
                    let ttl = match rng.range_usize(0, 4) {
                        0 => PatchTtl::Keep,
                        1 => PatchTtl::Clear,
                        2 => PatchTtl::SetSecs(rng.range_u64(5, 40)),
                        _ => PatchTtl::Keep,
                    };
                    let text = if rng.chance(30) {
                        Some(format!("Patched text at step {step} 局部更新不丢向量"))
                    } else {
                        None
                    };
                    dedup.insert(
                        id.clone(),
                        PatchDoc {
                            id,
                            text,
                            set_attributes,
                            unset_attributes,
                            ttl,
                            ..Default::default()
                        },
                    );
                }
                let patches: Vec<PatchDoc> = dedup.into_values().collect();
                oracle.patch(&patches, now_ms);
                engine.patch(ns, patches).await.unwrap();
            } else if roll < 82 {
                // Delete (1..=3 IDs)
                let ids: Vec<String> = (0..rng.range_usize(1, 4))
                    .map(|_| format!("doc_{:02}", rng.range_usize(0, 40)))
                    .collect();
                oracle.delete(&ids);
                engine.delete(ns, ids).await.unwrap();
            } else if roll < 92 {
                // Compact into `.kseg` + `docs_vec.bin`
                let _ = engine.compact(ns).await.unwrap();
            } else {
                // Either Warm unload or full Cold engine restart on a fresh empty cache dir!
                if rng.chance(50) {
                    engine.unload_all_hot_namespaces();
                } else {
                    cold_gen += 1;
                    let fresh_cache = tmp.path().join(format!("cold_cache_{cold_gen}"));
                    engine = KallimaEngine::open_with(
                        make_cfg(fresh_cache),
                        default_registry(),
                        clock.clone(),
                        storage.clone(),
                    )
                    .unwrap();
                }
            }

            // Snapshot a zero-rebuild branch namespace mid-flight at step 75!
            if step == 75 {
                let branch_ns = "oracle_branch_75".to_string();
                let rep = engine.branch_namespace(ns, &branch_ns).await.unwrap();
                assert_eq!(rep.target_namespace, branch_ns);
                branch_snapshot = Some((branch_ns, oracle.clone()));
            }

            if step % 10 == 0 || step == 159 {
                let label = format!("ft={ft_engine} step={step}");
                verify_against_oracle(&engine, ns, &oracle, clock.now_ms(), &label).await;
            }
        }

        // Verify that every live document in `oracle_main` still retrieves via Vector Search
        // using its exact preserved vector (even after multiple Patch + Compact + Cold Restart cycles)!
        for doc in oracle.docs.values() {
            if doc.is_alive(clock.now_ms()) {
                if let Some(ref vec) = doc.vector {
                    let qres = engine
                        .query(
                            ns,
                            QueryRequest {
                                vector: Some(vec.clone()),
                                top_k: 5,
                                filter: Some(Filter::Eq {
                                    field: "importance".into(),
                                    value: doc.attributes.get("importance").cloned().unwrap(),
                                }),
                                ..QueryRequest::default()
                            },
                        )
                        .await
                        .unwrap();
                    assert!(
                        qres.results.iter().any(|h| h.id == doc.id),
                        "ft={ft_engine}: vector search failed to recall patched doc {}",
                        doc.id
                    );
                }
            }
        }

        // Delete the parent `oracle_main` namespace completely and prove `oracle_branch_75`
        // remains 100% isolated, intact, and identical to its step-75 Oracle snapshot!
        let (branch_ns, branch_oracle) = branch_snapshot.unwrap();
        engine.delete_namespace(ns).await.unwrap();
        verify_against_oracle(
            &engine,
            &branch_ns,
            &branch_oracle,
            clock.now_ms(),
            &format!("ft={ft_engine} isolated_branch_after_parent_delete"),
        )
        .await;
    }
}
