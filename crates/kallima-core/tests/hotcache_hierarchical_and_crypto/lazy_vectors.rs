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
