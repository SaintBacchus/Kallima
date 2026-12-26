use super::*;
use kallima_core::engine::QueryResponse;
use kallima_core::schema::SnapshotRef;
use kallima_core::storage::kseg::named_vec_artifact_file;
use kallima_core::types::NamedVectorQuery;

fn hits(response: &QueryResponse) -> Vec<(String, u32)> {
    response
        .results
        .iter()
        .map(|hit| (hit.id.clone(), hit.score.to_bits()))
        .collect()
}

#[tokio::test]
async fn vector_navigation_is_optional_and_scoped_to_the_published_stack(
) -> kallima_core::Result<()> {
    const NS: &str = "navigation";
    const ROWS: usize = 1024;
    const DIM: usize = 64;
    let dir = tempdir()?;
    let store = Arc::new(RecordingObjectStore::new());
    let storage = StorageClient::new(store.clone(), None);
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let open = |name: &str| {
        let mut cfg = EngineConfig {
            storage: StorageConfig::Memory,
            default_vector_engine: "ivf-rabitq-2bit-v1".into(),
            shared_ivf_rerank: true,
            reuse_ivf_window: true,
            lazy_vector_concurrency: 2,
            ..Default::default()
        };
        cfg.cache.dir = dir.path().join(name);
        cfg.cache.idle_unload_secs = 0;
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
        cfg.compaction.gc_grace_period_secs = 3600;
        cfg.write.group_commit_ms = 0;
        cfg.runtime.block_cache_bytes = 32 << 20;
        KallimaEngine::open_with(
            cfg,
            default_registry(),
            clock.clone(),
            Arc::new(StorageClient::new(store.clone(), None)),
        )
    };
    let writer = open("writer")?;
    let rows = (0..2 * ROWS)
        .map(|i| UpsertDoc {
            id: format!("id-{i:05}"),
            vector: Some(make_unit_vec(i, DIM)),
            named_vectors: BTreeMap::from([("title".into(), make_unit_vec(i + 10000, DIM))]),
            ..Default::default()
        })
        .collect();
    writer.upsert(NS, rows).await?;
    let report = writer.compact_bounded(NS, ROWS, 16 << 20).await?;
    let root = load_latest_manifest(&storage, NS).await?.unwrap();
    assert_eq!(root.segments.len(), 2);
    assert_eq!(report.written_bytes, root.total_segment_bytes());
    assert_eq!(root.navigation.len(), 2);
    let host = storage.segment_key(NS, &root.segments[1].seg_id);
    let nav = |space: Option<&str>| {
        let hint = root
            .navigation
            .iter()
            .find(|h| h.space.as_deref() == space)
            .unwrap();
        assert_eq!((hint.host, hint.epoch), (1, root.epoch));
        hint.offset..hint.offset + hint.len
    };
    let primary = nav(None);
    let title = nav(Some("title"));
    let mut starts = BTreeMap::new();
    for segment in &root.segments {
        let key = storage.segment_key(NS, &segment.seg_id);
        let raw = store.raw_get(&key).await;
        let (offset, len, crc) = parse_kseg_v2_trailer(&raw).unwrap();
        let footer = parse_kseg_v2_footer(&raw[offset as usize..][..len as usize], crc)?;
        let offsets = [
            VEC_ARTIFACT_FILE.to_owned(),
            named_vec_artifact_file("title"),
        ]
        .map(|name| {
            let entry = footer.entry(&name).unwrap();
            assert!(entry.raw_len > 32 << 10);
            entry.offset
        });
        starts.insert(key.to_string(), offsets);
    }
    // A normal tail probe may overlap the end of a directory. Count
    // dedicated directory ranges and physical vec.idx starts separately.
    let check_reads = |expected: [usize; 4]| {
        let reads = store.snapshot_reads();
        let exact = |span: &Range<u64>| {
            reads
                .iter()
                .filter(|r| r.path == host.as_ref() && r.range == *span)
                .count()
        };
        let headers = |i: usize| {
            reads
                .iter()
                .filter(|r| starts.get(&r.path).is_some_and(|s| s[i] == r.range.start))
                .count()
        };
        assert_eq!(
            [exact(&primary), exact(&title), headers(0), headers(1)],
            expected
        );
    };
    let query = QueryRequest {
        vector: Some(make_unit_vec(17, DIM)),
        profile: true,
        ..Default::default()
    };
    let reader = open("upgrade")?;
    store.clear_reads();
    let point = reader
        .get(NS, &["id-00017".into()], false, ConsistencyLevel::Strong)
        .await?;
    assert_eq!(point.len(), 1);
    check_reads([0, 0, 0, 0]);
    store.clear_reads();
    let baseline = reader.query(NS, query.clone()).await?;
    check_reads([1, 0, 0, 0]);
    assert_eq!(baseline.results.len(), 10);
    let probes = baseline.profile.as_ref().unwrap().partitions_probed;
    assert!(probes > 0);
    let before = reader.metrics().storage;
    store.clear_reads();
    assert_eq!(
        hits(&reader.query(NS, query.clone()).await?),
        hits(&baseline)
    );
    let after = reader.metrics().storage;
    assert_eq!(after.lists - before.lists, 1);
    assert_eq!(
        (after.gets, after.range_gets),
        (before.gets, before.range_gets)
    );
    assert!(store.snapshot_reads().is_empty());

    let named = QueryRequest {
        vector: None,
        multi_vectors: vec![NamedVectorQuery::new("title", make_unit_vec(10017, DIM))],
        ..query.clone()
    };
    store.clear_reads();
    assert_eq!(reader.query(NS, named).await?.results.len(), 10);
    check_reads([0, 1, 0, 0]);

    // Mutate only the optional extent in this isolated test store.
    // Both concurrent readers of its KSEG entries must share one failure.
    let pristine = store.raw_get(&host).await;
    let mut broken = pristine.clone();
    broken[primary.start as usize] ^= 1;
    store.raw_put_overwrite(&host, broken).await;
    store.clear_reads();
    let damaged = open("damaged")?.query(NS, query.clone()).await?;
    check_reads([1, 0, 2, 0]);
    assert_eq!(hits(&damaged), hits(&baseline));
    assert_eq!(damaged.profile.unwrap().partitions_probed, probes);
    store.raw_put_overwrite(&host, pristine).await;

    // The same immutable stack without any hints still uses two ordinary probes.
    let manifest = storage.manifest_epoch_key(NS, root.epoch);
    let original = store.raw_get(&manifest).await;
    let mut legacy: serde_json::Value = serde_json::from_slice(&original).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("navigation")
        .unwrap();
    store
        .raw_put_overwrite(&manifest, serde_json::to_vec(&legacy).unwrap())
        .await;
    store.clear_reads();
    let old = open("legacy")?.query(NS, query.clone()).await?;
    check_reads([0, 0, 2, 0]);
    assert_eq!(hits(&old), hits(&baseline));
    assert_eq!(old.profile.unwrap().partitions_probed, probes);
    store.raw_put_overwrite(&manifest, original).await;

    // A pure deletion retains both physical segments but changes one mask.
    let removed = baseline.results[0].id.clone();
    writer.delete(NS, vec![removed.clone()]).await?;
    assert!(reader
        .query(NS, query.clone())
        .await?
        .results
        .iter()
        .all(|d| d.id != removed));
    writer.compact(NS).await?;
    let masked = load_latest_manifest(&storage, NS).await?.unwrap();
    assert!(masked.epoch > root.epoch && masked.navigation.is_empty());
    assert_eq!(masked.segments.len(), 2);
    assert!(masked
        .segments
        .iter()
        .any(|s| s.del_gen > 0 && s.deleted_count == 1));
    store.clear_reads();
    let current = open("masked")?.query(NS, query.clone()).await?;
    check_reads([0, 0, 2, 0]);
    assert!(current.results.iter().all(|d| d.id != removed));
    assert_eq!(
        hits(&reader.query(NS, query.clone()).await?),
        hits(&current)
    );

    let history = open("history")?;
    store.clear_reads();
    let historical = history
        .query(
            NS,
            QueryRequest {
                as_of: Some(SnapshotRef::Epoch(root.epoch)),
                ..query.clone()
            },
        )
        .await?;
    check_reads([1, 0, 0, 0]);
    assert_eq!(hits(&historical), hits(&baseline));
    writer.compact_bounded(NS, 2 * ROWS, 16 << 20).await?;
    let merged = load_latest_manifest(&storage, NS).await?.unwrap();
    assert!(merged.epoch > masked.epoch && merged.navigation.is_empty());
    assert_eq!(merged.segments.len(), 1);
    let key = storage.segment_key(NS, &merged.segments[0].seg_id);
    let raw = store.raw_get(&key).await;
    let (off, len, crc) = parse_kseg_v2_trailer(&raw).unwrap();
    let footer = parse_kseg_v2_footer(&raw[off as usize..][..len as usize], crc)?;
    assert_eq!(footer.entries.last().unwrap().end(), off);
    let start = footer.entry(VEC_ARTIFACT_FILE).unwrap().offset;
    store.clear_reads();
    let one = reader.query(NS, query).await?;
    check_reads([0, 0, 0, 0]);
    assert!(store
        .snapshot_reads()
        .iter()
        .any(|r| r.path == key.as_ref() && r.range.start == start));
    assert_eq!(one.results.len(), 10);
    assert!(one.results.iter().all(|d| d.id != removed));
    Ok(())
}
