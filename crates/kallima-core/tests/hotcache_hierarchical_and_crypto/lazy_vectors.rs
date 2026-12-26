use super::*;
use kallima_core::error::KallimaError;
use kallima_core::runtime::current_exec_context;
use kallima_core::storage::kseg::{docs_vec_row_byte_range, named_docs_vec_file};
use kallima_core::types::NamedVectorQuery;
use tokio::sync::Barrier;

#[derive(Debug, Default)]
pub(super) struct Probe {
    rows: BTreeMap<String, Range<u64>>,
    gate: Option<Arc<Barrier>>,
    seen: usize,
    active: usize,
    peak: usize,
    cancel: bool,
}

impl RecordingObjectStore {
    // Only the selected raw rows rendezvous. Header and partition prefetch
    // cannot make a serial rerank look parallel.
    pub(super) async fn observe_vector(&self, key: &str, range: &Range<u64>) {
        let (gate, first, cancel) = {
            let mut probe = self.vectors.lock().unwrap();
            if probe.rows.get(key) != Some(range) {
                return;
            }
            probe.seen += 1;
            probe.active += 1;
            probe.peak = probe.peak.max(probe.active);
            (probe.gate.clone(), probe.seen == 1, probe.cancel)
        };
        struct Active<'a>(&'a Mutex<Probe>);
        impl Drop for Active<'_> {
            fn drop(&mut self) {
                self.0.lock().unwrap().active -= 1;
            }
        }
        let _active = Active(&self.vectors);
        if let Some(gate) = gate {
            gate.wait().await;
        }
        if cancel {
            current_exec_context().unwrap().cancel_token.cancel();
        }
        if first {
            tokio::task::yield_now().await;
        }
    }
}

#[tokio::test]
async fn low_dim_probes_match_range_and_mmap_and_keep_visibility() -> kallima_core::Result<()> {
    check_low_dim_probes(true).await?;
    check_low_dim_probes(false).await
}

async fn check_low_dim_probes(hierarchical: bool) -> kallima_core::Result<()> {
    use kallima_core::config::QueryGuardrailsOverride;
    const NS: &str = "low-dim";
    // v1 needs just over 160^2 rows per segment to exercise expansion.
    let (rows, segments) = if hierarchical { (8192, 1) } else { (26000, 2) };
    const DIM: usize = 8;
    let dir = tempdir()?;
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let storage = Arc::new(StorageClient::new(
        Arc::new(RecordingObjectStore::new()),
        None,
    ));
    let open = |name: &str, multiplier, global, width| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Memory,
            default_vector_engine: "ivf-rabitq-2bit-v1".into(),
            low_dim_ivf_probe_multiplier: multiplier,
            global_ivf_probes: global,
            lazy_vector_concurrency: width,
            ..Default::default()
        };
        cfg.cache.dir = dir.path().join(name);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        let mut registry = default_registry();
        // Exercise a real v2 directory without writing half a million rows.
        registry.register_vector(Arc::new(
            IvfRabitqVectorBackend::new_2bit().with_hierarchical_threshold(if hierarchical {
                0
            } else {
                usize::MAX
            }),
        ));
        KallimaEngine::open_with(cfg, registry, clock.clone(), storage.clone())
    };
    for invalid in [0, 9] {
        assert!(matches!(
            open("invalid", invalid, false, 2),
            Err(KallimaError::InvalidArgument(_))
        ));
    }
    let writer = open("writer", 1, false, 2)?;
    let end = rows * segments;
    for start in (0..end).step_by(1024) {
        let batch = (start..end.min(start + 1024))
            .map(|i| UpsertDoc {
                id: format!("id-{i:05}"),
                vector: Some(make_unit_vec(i, DIM)),
                attributes: BTreeMap::from([("row".into(), AttrValue::I64(i as i64))]),
                ..Default::default()
            })
            .collect();
        writer.upsert(NS, batch).await?;
    }
    writer.compact_bounded(NS, rows, 128 << 20).await?;
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), segments);
    let control = open("base", 1, false, 2)?;
    let reader = open("wider", 2, false, 2)?;
    let query = QueryRequest {
        vector: Some(make_unit_vec(17, DIM)),
        profile: true,
        ..Default::default()
    };
    let base = control.query(NS, query.clone()).await?.profile.unwrap();
    let cold = reader.query(NS, query.clone()).await?;
    let profile = cold.profile.as_ref().unwrap();
    assert!(base.partitions_probed > 0);
    assert_eq!(profile.partitions_probed, 2 * base.partitions_probed);
    assert_eq!(profile.reranked_exact, 128);
    assert_eq!(profile.candidates_stage1, 128);
    assert_eq!(cold.results.len(), 10);
    let tight = QueryRequest {
        guardrails: Some(QueryGuardrailsOverride {
            max_memory_per_query: Some(64 << 10),
            ..Default::default()
        }),
        ..query.clone()
    };
    let rejected = |err: KallimaError| match err {
        KallimaError::CircuitBreakerTripped {
            breaker: "max_memory_per_query",
            observed,
            ..
        } => observed,
        other => panic!("unexpected error: {other:?}"),
    };
    let needed = rejected(reader.query(NS, tight.clone()).await.unwrap_err());
    assert!(needed > 64 << 10);
    let signature = |r: &kallima_core::engine::QueryResponse| {
        r.results
            .iter()
            .map(|h| (h.id.clone(), h.score.to_bits()))
            .collect::<Vec<_>>()
    };
    let repeat = reader.query(NS, query.clone()).await?;
    assert_eq!(signature(&cold), signature(&repeat));
    assert_eq!(repeat.profile.unwrap().candidates_stage1, 128);
    for restricted in [
        QueryRequest {
            filter: Some(Filter::Eq {
                field: "row".into(),
                value: AttrValue::I64(17),
            }),
            ..query.clone()
        },
        QueryRequest {
            rerank_exact: false,
            ..query.clone()
        },
        QueryRequest {
            top_k: 33,
            ..query.clone()
        },
    ] {
        let expected = control.query(NS, restricted.clone()).await?;
        let actual = reader.query(NS, restricted).await?;
        assert_eq!(signature(&actual), signature(&expected));
        assert_eq!(
            actual.profile.unwrap().partitions_probed,
            expected.profile.unwrap().partitions_probed
        );
    }
    reader.warm_namespace(NS, WarmMode::Full).await?;
    assert_eq!(needed, rejected(reader.query(NS, tight).await.unwrap_err()));
    let full = reader.query(NS, query.clone()).await?;
    assert_eq!(signature(&cold), signature(&full));
    assert_eq!(full.profile.unwrap().candidates_stage1, 128);
    check_global_low_dim_probes(NS, hierarchical, &query, |name, global, width| {
        open(name, 4, global, width)
    })
    .await?;
    let removed = cold.results[0].id.clone();
    writer.delete(NS, vec![removed.clone()]).await?;
    if !hierarchical {
        // A pending WAL tombstone disqualifies even an unfiltered query.
        let global = open("global-overlay", 4, true, 2)?;
        let expected = control.query(NS, query.clone()).await?;
        let actual = global.query(NS, query.clone()).await?;
        assert!(actual.results.iter().all(|hit| hit.id != removed));
        assert_eq!(signature(&actual), signature(&expected));
        assert_eq!(
            actual.profile.unwrap().partitions_probed,
            expected.profile.unwrap().partitions_probed
        );
    }
    control.warm_namespace(NS, WarmMode::Full).await?;
    let visible = reader.query(NS, query.clone()).await?;
    assert!(visible.results.iter().all(|hit| hit.id != removed));
    assert_eq!(
        signature(&visible),
        signature(&control.query(NS, query).await?)
    );
    Ok(())
}

async fn check_global_low_dim_probes(
    ns: &str,
    hierarchical: bool,
    query: &QueryRequest,
    open: impl Fn(&str, bool, usize) -> kallima_core::Result<KallimaEngine>,
) -> kallima_core::Result<()> {
    let signature = |r: &kallima_core::engine::QueryResponse| {
        let p = r.profile.as_ref().unwrap();
        let hits = r
            .results
            .iter()
            .map(|h| (h.id.clone(), h.score.to_bits()))
            .collect::<Vec<_>>();
        (hits, p.candidates_stage1, p.reranked_exact)
    };
    let ordinary = open("four-waves", false, 2)?;
    let baseline = ordinary.query(ns, query.clone()).await?;
    let p = baseline.profile.as_ref().unwrap();
    let probes = if hierarchical {
        // The single v2 segment must retain its own L1 and rerank budgets.
        p.partitions_probed
    } else {
        // Each of the two 26k-row flat segments has 161 leaves. Four waves
        // of 21 are capped at 80, leaving only 17 per segment in the pool.
        assert_eq!(p.partitions_probed, 160);
        assert_eq!((p.candidates_stage1, p.reranked_exact), (128, 128));
        2 * 63 + 17
    };
    // Keep enough rows to exercise filtered ANN instead of the direct-ID path.
    let filtered = QueryRequest {
        filter: Some(Filter::Gte {
            field: "row".into(),
            value: AttrValue::I64(1000),
        }),
        ..query.clone()
    };
    let expected = ordinary.query(ns, filtered.clone()).await?;
    let mut serial = None;
    for width in [1, 2] {
        let reader = open(&format!("global-{width}"), true, width)?;
        let cold = reader.query(ns, query.clone()).await?;
        let cp = cold.profile.as_ref().unwrap();
        assert_eq!(cp.partitions_probed, probes);
        assert_eq!(
            (cp.partitions_fetched, cp.partitions_cache_hit),
            (probes, 0)
        );
        assert_eq!(cp.candidates_stage1, p.candidates_stage1);
        assert_eq!(cp.reranked_exact, p.reranked_exact);
        let actual = signature(&cold);
        assert_eq!(actual.0.len(), 10);
        if hierarchical {
            assert_eq!(actual, signature(&baseline));
        }
        assert_eq!(serial.get_or_insert_with(|| actual.clone()), &actual);

        let hot = reader.query(ns, query.clone()).await?;
        assert_eq!(signature(&hot), actual);
        let hp = hot.profile.unwrap();
        assert_eq!(hp.partitions_probed, probes);
        assert_eq!(
            (hp.partitions_fetched, hp.partitions_cache_hit),
            (0, probes)
        );

        let fallback = reader.query(ns, filtered.clone()).await?;
        assert_eq!(signature(&fallback), signature(&expected));
        assert_eq!(
            fallback.profile.unwrap().partitions_probed,
            expected.profile.as_ref().unwrap().partitions_probed
        );
        reader.warm_namespace(ns, WarmMode::Full).await?;
        let full = reader.query(ns, query.clone()).await?;
        assert_eq!(signature(&full), actual);
        let mp = full.profile.unwrap();
        assert_eq!((mp.partitions_fetched, mp.partitions_cache_hit), (0, 0));
    }
    Ok(())
}

#[tokio::test]
async fn lazy_vector_segments_share_range_slots_and_preserve_serial_results(
) -> kallima_core::Result<()> {
    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let dir = tempdir()?;
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        default_vector_engine: "ivf-rabitq-v1".into(),
        ..Default::default()
    };
    cfg.cache.dir = dir.path().join("writer");
    cfg.compaction.tier_size_ratio = 2;
    // Keep exact row reads observable even on a repeat request.
    cfg.runtime.block_cache_bytes = 0;
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    let writer = KallimaEngine::open_with(
        cfg.clone(),
        default_registry(),
        clock.clone(),
        storage.clone(),
    )?;
    const NS: &str = "vectors";
    const DIM: usize = 512;
    let doc = |tier: usize, i: usize| UpsertDoc {
        id: format!("{tier:03}-{i:03}"),
        text: Some("match".into()),
        vector: Some(make_unit_vec(i, DIM)),
        named_vectors: BTreeMap::from([("title".into(), make_unit_vec(i + 1, DIM))]),
        attributes: BTreeMap::from([("row".into(), AttrValue::I64(i as i64))]),
        ttl_secs: (tier == 128 && i == 1).then_some(1),
        ..Default::default()
    };
    for tier in [128, 64, 32, 16] {
        writer
            .upsert(NS, (0..tier).map(|i| doc(tier, i)).collect())
            .await?;
        writer.compact(NS).await?;
    }
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), 4);
    let mut rows = [BTreeMap::new(), BTreeMap::new()];
    for seg in &manifest.segments {
        assert!(
            seg.size_bytes > 64 * 1024,
            "tiny segments bypass lazy Range"
        );
        let key = storage.segment_key(NS, &seg.seg_id);
        let bytes = store.raw_get(&key).await;
        let (offset, len, crc) = parse_kseg_v2_trailer(&bytes).unwrap();
        let footer =
            parse_kseg_v2_footer(&bytes[offset as usize..offset as usize + len as usize], crc)?;
        for (map, file) in rows
            .iter_mut()
            .zip([DOCS_VEC_FILE.to_owned(), named_docs_vec_file("title")])
        {
            let offset = footer.entry(&file).unwrap().offset;
            map.insert(
                key.to_string(),
                docs_vec_row_byte_range(offset, seg.doc_count, DIM, 0),
            );
        }
    }
    // Exercise TTL, newer WAL coverage and deletion without shadowing the
    // selected row in the four-way rendezvous.
    writer.delete(NS, vec![doc(128, 2).id]).await?;
    let mut replacement = doc(64, 2);
    replacement.vector = Some(make_unit_vec(9, DIM));
    writer.upsert(NS, vec![replacement]).await?;
    clock.advance_ms(2_000);
    let query = QueryRequest {
        vector: Some(make_unit_vec(0, DIM)),
        filter: Some(Filter::Eq {
            field: "row".into(),
            value: AttrValue::I64(0),
        }),
        profile: true,
        ..Default::default()
    };
    let named = QueryRequest {
        vector: None,
        multi_vectors: vec![NamedVectorQuery::new("title", make_unit_vec(1, DIM))],
        ..query.clone()
    };
    let hybrid = QueryRequest {
        filter: None,
        text: Some("match".into()),
        multi_vectors: named.multi_vectors.clone(),
        ..query.clone()
    };
    let mut baseline = Vec::new();
    let budget = cfg.guardrails.max_memory_per_query;
    for (width, slots, memory, peak) in [
        (1, 4, budget, 1),
        (2, 4, budget, 2),
        (4, 4, budget, 4),
        (4, 2, budget, 2),
        (4, 4, 512 * 1024, 1),
    ] {
        cfg.cache.dir = dir.path().join(format!("read-{width}-{slots}-{memory}"));
        cfg.lazy_vector_concurrency = width;
        cfg.io.max_parallel_ranges = slots;
        cfg.guardrails.max_memory_per_query = memory;
        let client = StorageClient::new_with_io(store.clone(), None, cfg.io.clone());
        let reader = KallimaEngine::open_with(
            cfg.clone(),
            default_registry(),
            clock.clone(),
            Arc::new(client),
        )?;
        let mut signatures = Vec::new();
        for (i, req) in [&query, &named, &hybrid].into_iter().enumerate() {
            for cold in [true, false] {
                *store.vectors.lock().unwrap() = Probe {
                    rows: rows.get(i).cloned().unwrap_or_default(),
                    gate: (i < 2).then(|| Arc::new(Barrier::new(peak))),
                    ..Default::default()
                };
                // Watchdog only: the assertion is on simultaneous requests, not latency.
                let result = tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    reader.query(NS, req.clone()),
                )
                .await
                .unwrap()?;
                let p = result.profile.unwrap();
                if i < 2 {
                    let probe = store.vectors.lock().unwrap();
                    assert_eq!((probe.seen, probe.active, probe.peak), (4, 0, peak));
                    assert_eq!(p.reranked_exact, 4);
                    assert_eq!(result.results.len(), 4);
                } else {
                    assert!(p.partitions_probed > 0);
                    assert!(result
                        .results
                        .iter()
                        .all(|h| h.id != "128-001" && h.id != "128-002"));
                }
                signatures.push((
                    cold,
                    serde_json::to_string(&result.results).unwrap(),
                    p.partitions_probed,
                    p.reranked_exact,
                    p.candidates_stage1,
                    p.range_gets,
                    p.bytes_downloaded,
                ));
            }
        }
        if baseline.is_empty() {
            baseline = signatures;
        } else {
            assert_eq!(signatures, baseline);
        }

        if width == 2 {
            let tracker = QueryGuardrailTracker::new(cfg.guardrails.clone(), None);
            let context = || {
                ExecutionContext::builder(clock.clone())
                    .guardrails(Some(tracker.clone()))
                    .build()
            };
            *store.vectors.lock().unwrap() = Probe {
                rows: rows[0].clone(),
                gate: Some(Arc::new(Barrier::new(2))),
                cancel: true,
                ..Default::default()
            };
            let cancelled = reader
                .query_with_context(NS, query.clone(), context())
                .await;
            assert!(matches!(cancelled, Err(KallimaError::Cancelled(_))));
            assert_eq!(tracker.usage().memory_bytes, 0);
            assert_eq!(store.vectors.lock().unwrap().active, 0);
            *store.vectors.lock().unwrap() = Probe::default();
            let (path, row) = rows[0].first_key_value().unwrap();
            let key = ObjPath::from(path.as_str());
            let bytes = store.raw_get(&key).await;
            let mut corrupt = bytes.clone();
            corrupt[row.start as usize..row.start as usize + 4]
                .copy_from_slice(&f32::NAN.to_le_bytes());
            store.raw_put_overwrite(&key, corrupt).await;
            let failed = reader
                .query_with_context(NS, query.clone(), context())
                .await;
            assert!(matches!(failed, Err(KallimaError::CorruptArtifact(_))));
            assert_eq!(tracker.usage().memory_bytes, 0);
            store.raw_put_overwrite(&key, bytes).await;
            assert_eq!(reader.query(NS, query.clone()).await?.results.len(), 4);
        }
    }
    Ok(())
}

#[tokio::test]
async fn shared_ivf_rerank_bounds_physical_rows_across_lazy_segments() -> kallima_core::Result<()> {
    const NS: &str = "shared-rerank";
    const DIM: usize = 1024;
    let dir = tempdir()?;
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let store = Arc::new(RecordingObjectStore::new());
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        default_vector_engine: "ivf-rabitq-2bit-v1".into(),
        ..Default::default()
    };
    assert!(!cfg.shared_ivf_rerank);
    cfg.compaction.tier_size_ratio = 2;
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    // Evicting the raw rows between requests lets us inspect the actual slots
    // independently of profile counters, after the header has been cached.
    cfg.runtime.block_cache_bytes = 0;
    cfg.io.range_coalesce_gap_bytes = 0;
    let storage = Arc::new(StorageClient::new_with_io(
        store.clone(),
        None,
        cfg.io.clone(),
    ));
    let open = |name: &str, shared: bool, width: usize| {
        let mut config = cfg.clone();
        config.cache.dir = dir.path().join(name);
        config.lazy_vector_concurrency = width;
        config.shared_ivf_rerank = shared;
        KallimaEngine::open_with(config, default_registry(), clock.clone(), storage.clone())
    };
    let writer = open("writer", false, 1)?;
    let q = make_unit_vec(0, DIM);
    for tier in [256, 128, 64, 32] {
        // Include a clear winner in every segment and additional near hits
        // in the oldest one. Taking the first completed segment would fail.
        let docs = (0..tier)
            .map(|i| UpsertDoc {
                id: format!("{tier:03}-{i:03}"),
                text: Some("match".into()),
                attributes: BTreeMap::from([("row".into(), AttrValue::I64(i as i64))]),
                vector: Some(if i == 0 {
                    q.clone()
                } else if tier == 256 && i <= 8 {
                    make_clustered_unit_vec(i, &q, 0.005)
                } else {
                    make_unit_vec(tier + i, DIM)
                }),
                ..Default::default()
            })
            .collect();
        writer.upsert(NS, docs).await?;
        writer.compact(NS).await?;
    }
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), 4);
    let mut matrices = BTreeMap::new();
    for seg in &manifest.segments {
        let key = storage.segment_key(NS, &seg.seg_id);
        let bytes = store.raw_get(&key).await;
        let (offset, len, crc) = parse_kseg_v2_trailer(&bytes).unwrap();
        let footer =
            parse_kseg_v2_footer(&bytes[offset as usize..offset as usize + len as usize], crc)?;
        let offset = footer.entry(DOCS_VEC_FILE).unwrap().offset;
        let first = docs_vec_row_byte_range(offset, seg.doc_count, DIM, 0);
        let last = docs_vec_row_byte_range(offset, seg.doc_count, DIM, seg.doc_count - 1);
        matrices.insert(key.to_string(), first.start..last.end);
    }
    let query = QueryRequest {
        vector: Some(q),
        top_k: 10,
        profile: true,
        rerank_exact: true,
        ..Default::default()
    };
    let signature = |r: &kallima_core::engine::QueryResponse| {
        let p = r.profile.as_ref().unwrap();
        (
            serde_json::to_string(&r.results).unwrap(),
            p.partitions_probed,
            p.candidates_stage1,
        )
    };
    let control = open("control", false, 1)?;
    let expected = control.query(NS, query.clone()).await?;
    assert_eq!(expected.results.len(), 10);
    assert_eq!(expected.profile.as_ref().unwrap().reranked_exact, 120);
    for tier in [256, 128, 64, 32] {
        assert!(expected
            .results
            .iter()
            .any(|hit| hit.id == format!("{tier:03}-000")));
    }
    let mut shared_slots = None;
    for width in [1, 2, 4] {
        let reader = open(&format!("shared-{width}"), true, width)?;
        let cold = reader.query(NS, query.clone()).await?;
        assert_eq!(signature(&cold), signature(&expected));
        let count = cold.profile.as_ref().unwrap().reranked_exact;
        assert!((40..=50).contains(&count));
        store.clear_reads();
        let hot = reader.query(NS, query.clone()).await?;
        assert_eq!(signature(&hot), signature(&expected));
        assert_eq!(hot.profile.as_ref().unwrap().reranked_exact, count);
        let mut slots = Vec::new();
        for read in store.snapshot_reads() {
            if let Some(matrix) = matrices.get(&read.path) {
                if range_overlap(&read.range, matrix) > 0 {
                    assert!(matrix.start <= read.range.start && read.range.end <= matrix.end);
                    slots.push((read.path, read.range.start, read.range.end));
                }
            }
        }
        slots.sort_unstable();
        assert_eq!(
            slots.iter().map(|(_, start, end)| end - start).sum::<u64>(),
            count * DIM as u64 * 4
        );
        assert_eq!(shared_slots.get_or_insert_with(|| slots.clone()), &slots);
    }

    let enabled = open("fallback", true, 4)?;
    let check_fallback = |request: QueryRequest| async {
        let baseline = control.query(NS, request.clone()).await?;
        let actual = enabled.query(NS, request).await?;
        assert_eq!(signature(&actual), signature(&baseline));
        assert_eq!(
            actual.profile.unwrap().reranked_exact,
            baseline.profile.unwrap().reranked_exact
        );
        Ok::<_, KallimaError>(actual.results)
    };
    check_fallback(QueryRequest {
        filter: Some(Filter::Gte {
            field: "row".into(),
            value: AttrValue::I64(0),
        }),
        ..query.clone()
    })
    .await?;
    check_fallback(QueryRequest {
        text: Some("match".into()),
        ..query.clone()
    })
    .await?;
    check_fallback(QueryRequest {
        time_decay: Some(kallima_core::query::TimeDecayConfig {
            weight: 0.5,
            ..Default::default()
        }),
        ..query.clone()
    })
    .await?;
    check_fallback(QueryRequest {
        rerank_exact: false,
        ..query.clone()
    })
    .await?;
    // A WAL tombstone invalidates a previous winner before the next compaction.
    writer.delete(NS, vec!["032-000".into()]).await?;
    let hits = check_fallback(query).await?;
    assert_eq!(hits.len(), 10);
    assert!(hits.iter().all(|hit| hit.id != "032-000"));
    Ok(())
}

#[tokio::test]
async fn ivf_window_reuse_tracks_the_query_view_and_visibility() -> kallima_core::Result<()> {
    const NS: &str = "ivf-window";
    const DIM: usize = 1024;
    const NOW: i64 = 1_700_000_000_000;
    let dir = tempdir()?;
    let clock = Arc::new(ManualClock::new(NOW));
    let storage = Arc::new(StorageClient::new(
        Arc::new(RecordingObjectStore::new()),
        None,
    ));
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        default_vector_engine: "ivf-rabitq-2bit-v1".into(),
        lazy_vector_concurrency: 2,
        shared_ivf_rerank: true,
        ..Default::default()
    };
    assert!(!cfg.reuse_ivf_window);
    cfg.compaction.tier_size_ratio = 2;
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    let open = |name: &str, reuse: bool| {
        let mut config = cfg.clone();
        config.cache.dir = dir.path().join(name);
        config.reuse_ivf_window = reuse;
        KallimaEngine::open_with(config, default_registry(), clock.clone(), storage.clone())
    };
    let writer = open("writer", false)?;
    let docs = |tier: usize| {
        (0..tier)
            .map(|i| UpsertDoc {
                id: format!("{tier:03}-{i:03}"),
                text: Some("match".into()),
                attributes: BTreeMap::from([("row".into(), AttrValue::I64(i as i64))]),
                vector: Some(make_unit_vec(if i < 2 { 0 } else { tier + i }, DIM)),
                ttl_secs: (tier == 32 && i == 0).then_some(1),
                valid_until_ms: (tier == 32 && i == 1).then_some(NOW + 2_000),
                ..Default::default()
            })
            .collect()
    };
    for tier in [128, 64] {
        writer.upsert(NS, docs(tier)).await?;
        writer.compact(NS).await?;
    }
    let reader = open("cached", true)?;
    let control = open("uncached", false)?;
    let check = async |req: &QueryRequest, hits: u64| {
        let expected = control.query(NS, req.clone()).await?;
        let actual = reader.query(NS, req.clone()).await?;
        assert_eq!(
            serde_json::to_string(&actual.results).unwrap(),
            serde_json::to_string(&expected.results).unwrap()
        );
        let base = expected.profile.unwrap();
        let p = actual.profile.unwrap();
        assert_eq!(base.ivf_window_hits, 0);
        assert_eq!(p.ivf_window_hits, hits);
        assert_eq!(p.reranked_exact, base.reranked_exact);
        if hits == 1 {
            assert!(base.partitions_probed > 0 && base.candidates_stage1 > 0);
            assert!(p.reranked_exact > 0);
            assert_eq!((p.partitions_probed, p.candidates_stage1), (0, 0));
            assert_eq!((p.partitions_cache_hit, p.partitions_fetched), (0, 0));
        }
        Ok::<_, KallimaError>(actual.results)
    };
    let req = QueryRequest {
        vector: Some(make_unit_vec(0, DIM)),
        profile: true,
        ..Default::default()
    };
    check(&req, 0).await?;
    check(&req, 1).await?;
    let bypass = ExecutionContext::builder(clock.clone())
        .bypass_cache(true)
        .build();
    let result = reader.query_with_context(NS, req.clone(), bypass).await?;
    assert_eq!(result.profile.unwrap().ivf_window_hits, 0);
    // Even a one-bit change must replace the single entry. Returning to the
    // previous vector must miss even if the selected rows happen to coincide.
    let mut changed = req.clone();
    let first = &mut changed.vector.as_mut().unwrap()[0];
    *first = f32::from_bits(first.to_bits() ^ 1);
    check(&changed, 0).await?;
    check(&changed, 1).await?;
    check(&req, 0).await?;
    let smaller = QueryRequest {
        top_k: 5,
        ..req.clone()
    };
    check(&smaller, 0).await?;
    check(&smaller, 1).await?;
    let large = QueryRequest {
        top_k: 129,
        ..req.clone()
    };
    let filtered = QueryRequest {
        filter: Some(Filter::Eq {
            field: "row".into(),
            value: AttrValue::I64(0),
        }),
        ..req.clone()
    };
    for query in [&large, &filtered] {
        check(query, 0).await?;
        check(query, 0).await?;
    }

    // Keep the original window live across an external append. Both the
    // overlay and its eventual publication as a third segment change the view.
    check(&req, 0).await?;
    check(&req, 1).await?;
    writer.upsert(NS, docs(32)).await?;
    let pending = check(&req, 0).await?;
    assert!(pending.iter().any(|hit| hit.id == "032-000"));
    writer.compact(NS).await?;
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), 3);
    check(&req, 0).await?;
    let live = check(&req, 1).await?;
    for id in ["032-000", "032-001"] {
        assert!(live.iter().any(|hit| hit.id == id));
    }

    // With the same query and immutable segments, time alone invalidates a
    // winner. The event-time upper bound and TTL have independent clocks.
    let future = QueryRequest {
        validity: kallima_core::types::ValidityScope::AtMs(NOW + 2_000),
        ..req.clone()
    };
    let at = check(&future, 0).await?;
    assert!(at.iter().any(|hit| hit.id == "032-000"));
    assert!(at.iter().all(|hit| hit.id != "032-001"));
    clock.advance_ms(1_000);
    let expired = check(&req, 0).await?;
    assert!(expired.iter().all(|hit| hit.id != "032-000"));
    assert!(expired.iter().any(|hit| hit.id == "032-001"));
    clock.advance_ms(1_000);
    let ended = check(&req, 0).await?;
    assert!(ended
        .iter()
        .all(|hit| hit.id != "032-000" && hit.id != "032-001"));
    Ok(())
}

#[tokio::test]
async fn local_kdvc_preserves_mmap_windows_without_promoting_ann() -> kallima_core::Result<()> {
    use kallima_core::ScanRequest;
    const NS: &str = "kdvc-first";
    let root = tempdir()?;
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let store = Arc::new(RecordingObjectStore::new());
    let storage = Arc::new(StorageClient::new(store.clone(), None));
    let open = |cache: &str| {
        let mut cfg = EngineConfig {
            default_vector_engine: "ivf-rabitq-2bit-v1".into(),
            ..Default::default()
        };
        cfg.cache.dir = root.path().join(cache);
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), storage.clone())
    };
    let writer = open("writer")?;
    let docs = (0..4096)
        .map(|i| UpsertDoc {
            id: format!("doc-{i:04}"),
            vector: Some(make_unit_vec(i, 32)),
            named_vectors: if i % 3 == 0 {
                BTreeMap::from([("title".into(), make_unit_vec(i + 1, 16))])
            } else {
                BTreeMap::new()
            },
            text: Some("search".into()),
            attributes: BTreeMap::from([("band".into(), AttrValue::I64((i / 180) as i64))]),
            ..Default::default()
        })
        .collect();
    writer.upsert(NS, docs).await?;
    writer.compact(NS).await?;
    let manifest = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let key = storage.segment_key(NS, &manifest.segments[0].seg_id);
    let raw = store.raw_get(&key).await;
    let (pos, len, crc) = parse_kseg_v2_trailer(&raw).unwrap();
    let footer = parse_kseg_v2_footer(&raw[pos as usize..pos as usize + len as usize], crc)?;
    let control = open("mmap")?;
    control.warm_namespace(NS, WarmMode::Full).await?;
    let query = QueryRequest {
        vector: Some(make_unit_vec(17, 32)),
        profile: true,
        record_access: false,
        ..Default::default()
    };
    let primary = footer.entry(VEC_ARTIFACT_FILE).unwrap();
    let named = footer.entry("vec.title.idx").unwrap();
    let signature = |r: kallima_core::engine::QueryResponse| {
        let p = r.profile.unwrap();
        (
            r.results
                .into_iter()
                .map(|h| (h.id, h.score.to_bits()))
                .collect::<Vec<_>>(),
            p.candidates_stage1,
            p.reranked_exact,
        )
    };
    for first in ["point", "vector", "scan"] {
        let read = open(first)?;
        let point = &["doc-0017".to_string()];
        store.clear_reads();
        if first != "scan" {
            if first == "point" {
                read.get(NS, point, true, ConsistencyLevel::Strong).await?;
            }
            read.query(NS, query.clone()).await?;
            if first == "vector" {
                read.get(NS, point, true, ConsistencyLevel::Strong).await?;
            }
        }
        read.scan(
            NS,
            ScanRequest {
                limit: 1,
                include_vectors: true,
                ..Default::default()
            },
        )
        .await?;
        let filter = Some(Filter::Eq {
            field: "band".into(),
            value: AttrValue::I64(0),
        });
        // Without rescoring the projected order exposes the entire
        // allow-set. Compare its candidate IDs and estimated score bits,
        // including those below the ordinary top ten cutoff.
        let allow = QueryRequest {
            filter: filter.clone(),
            top_k: 180,
            rerank_exact: false,
            ..query.clone()
        };
        let expected = signature(control.query(NS, allow.clone()).await?);
        let actual = signature(read.query(NS, allow).await?);
        assert_eq!(actual.0.len(), 180);
        assert_eq!(actual.1, 180);
        assert_eq!(actual, expected);
        for req in [
            query.clone(),
            QueryRequest {
                filter: filter.clone(),
                ..query.clone()
            },
            QueryRequest {
                filter,
                rerank_exact: false,
                ..query.clone()
            },
            QueryRequest {
                vector: None,
                multi_vectors: vec![NamedVectorQuery::new("title", make_unit_vec(19, 16))],
                ..query.clone()
            },
            QueryRequest {
                text: Some("search".into()),
                ..query.clone()
            },
        ] {
            let expected = signature(control.query(NS, req.clone()).await?);
            let actual = signature(read.query(NS, req).await?);
            assert_eq!(actual, expected);
        }
        if first == "scan" {
            // Exhausting the leaves is legal. The slot and ID tails still
            // aren't needed for a local lossless column.
            let all = QueryRequest {
                top_k: 4096,
                ..query.clone()
            };
            let limited = QueryRequest {
                guardrails: Some(kallima_core::config::QueryGuardrailsOverride {
                    max_memory_per_query: Some(1),
                    ..Default::default()
                }),
                ..all.clone()
            };
            assert!(matches!(
                read.query(NS, limited).await,
                Err(KallimaError::CircuitBreakerTripped { .. })
            ));
            let response = read.query(NS, all.clone()).await?;
            let header = KrbqHeader::parse(&raw[primary.offset as usize..])?;
            assert_eq!(response.results.len(), 4096);
            assert_eq!(
                response.profile.as_ref().unwrap().partitions_probed,
                header.nlist as u64
            );
            assert_eq!(
                signature(response),
                signature(control.query(NS, all).await?)
            );
        }
        for entry in [primary, named] {
            let reads = store.snapshot_reads();
            let parts = reads.iter().filter(|r| {
                r.path == key.as_ref() && r.range.start < entry.end() && entry.offset < r.range.end
            });
            assert!(parts.clone().next().is_some());
            for part in parts {
                assert!(part.range.start > entry.offset || part.range.end < entry.end());
            }
        }
    }
    Ok(())
}
