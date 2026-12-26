use super::*;
use crate::cache::SegmentedBlockCache;
use crate::observability::ObservabilityHub;
use crate::storage::kcol::{write_kcol, KCOL_BLOCK_SIZE};
use crate::storage::kseg::{pack_kseg_from_staged_files, DOCS_KCOL_FILE};
use crate::types::DistanceMetric;

fn documents() -> Vec<Document> {
    let mut state = 31_u32;
    (0..6 * KCOL_BLOCK_SIZE)
        .map(|idx| Document {
            id: format!("d{idx:05}"),
            text: Some(
                (0..1024)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        char::from(b' ' + (state >> 26) as u8)
                    })
                    .collect(),
            ),
            ..Default::default()
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merge_reads_verified_windows_without_warming_query_caches() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let kcol = tmp.path().join(DOCS_KCOL_FILE);
    let bundle = tmp.path().join("input.kseg");
    let mut rows = documents();
    // A highly compressible page can be much bigger than the entire
    // coalesced wire window, like the outlier in the 100-segment merge.
    for row in &mut rows[..KCOL_BLOCK_SIZE] {
        row.text = row.text.as_ref().map(|text| text.repeat(3));
    }
    write_kcol(&rows, &kcol)?;
    let meta = SegmentMeta {
        schema_version: KSEG_SCHEMA_VERSION,
        seg_id: "input".into(),
        fulltext_engine: "none".into(),
        vector_engine: "none".into(),
        tokenizer_id: "default".into(),
        doc_count: rows.len(),
        vector_count: 0,
        vector_dim: None,
        named_vector_spaces: Default::default(),
        edge_count: 0,
        distance_metric: DistanceMetric::Cosine,
        wal_seq: 0,
        built_at_ms: 0,
    };
    pack_kseg_from_staged_files(&meta, &kcol, None, None, None, &bundle)?;
    let mut object = fs::read(&bundle)?;
    let seg = SegmentRef {
        seg_id: meta.seg_id.clone(),
        fulltext_engine: meta.fulltext_engine,
        vector_engine: meta.vector_engine,
        tokenizer_id: meta.tokenizer_id,
        size_bytes: object.len() as u64,
        docs_tail_bytes: None,
        vector_nlist: None,
        scalar_summary: None,
        doc_count: rows.len(),
        level: 0,
        del_gen: 0,
        deleted_count: 0,
    };
    let memory = MemoryManager::new(32 << 20);
    let storage = StorageClient::from_config(&crate::StorageConfig::Memory)?.for_engine(
        memory.clone(),
        ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    let cache = NamespaceCacheManager::new_with_runtime(
        crate::config::CacheConfig {
            dir: tmp.path().join("cache"),
            max_disk_bytes: 2 << 20,
            ..Default::default()
        },
        storage.clone(),
        Arc::new(crate::index::default_registry()),
        Arc::new(SystemClock),
        memory.clone(),
        SegmentedBlockCache::new(1 << 20, memory.clone()),
        0.15,
    )?;
    let key = storage.segment_key("docs", &seg.seg_id);
    storage
        .put_create(&key, Bytes::copy_from_slice(&object))
        .await?;
    let dir = cache.seg_cache_dir("docs", &seg.seg_id);
    let _lease = cache.lease_disk(&dir);
    cache
        .materialize_segment_components("docs", &seg, SegmentNeeds::point())
        .await?;
    let footer = read_cached_kseg_v2_footer(&dir)?.unwrap();
    let entry = footer.entry(DOCS_KCOL_FILE).unwrap();
    let frames = footer.docs_ranges.as_ref().unwrap().frames(entry)?;
    assert_eq!(frames.len(), 8);
    assert!(!dir.join(DOCS_KCOL_FILE).exists());
    // Compaction never attaches these columns. A foreground open would
    // reject both malformed sidecars, even for a text-only row.
    fs::write(dir.join(DOCS_VEC_FILE), [0])?;
    fs::write(dir.join(named_docs_vec_file("other")), [0])?;
    let baseline = memory.used_bytes();
    memory.inject_oom_after(1);
    assert!(matches!(
        MmapDocStore::merge_input(&cache, "docs", &seg.seg_id, &dir, Some(&footer), &memory),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(memory.used_bytes(), baseline);
    let docs =
        MmapDocStore::merge_input(&cache, "docs", &seg.seg_id, &dir, Some(&footer), &memory)?;
    assert!(docs.is_lazy());
    assert!(!docs.has_lossless_vectors());
    assert!(!docs.has_named_lossless_vectors("other"));
    assert_eq!(memory.pool_bytes(MemoryPoolKind::HotReaders), 0);
    assert!(memory.pool_bytes(MemoryPoolKind::CompactionSpill) > 0);
    let reader = docs.kcol().unwrap();
    assert!(reader.document_cursor().is_err());
    let catalog = ColumnCatalog::default();
    let opened = memory.used_bytes();
    let before = storage.metrics();
    std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<()> {
                let mut pages = MergePages::default();
                for (idx, original) in rows.iter().enumerate() {
                    let loaded = pages.load(&docs, reader, idx as u32, &catalog)?;
                    assert_eq!(loaded, *original);
                    if idx == KCOL_BLOCK_SIZE {
                        assert_eq!(storage.metrics().range_gets, before.range_gets + 1);
                        assert!(memory.used_bytes() >= opened + pages.bytes as u64);
                        pages.before_build(false);
                    }
                }
                let consumed = storage.metrics();
                assert!(consumed.range_gets - before.range_gets < 6);
                assert_eq!(
                    consumed.bytes_downloaded - before.bytes_downloaded,
                    frames[6].range.end - frames[1].range.start
                );
                pages.before_build(true);
                assert_eq!(memory.used_bytes(), opened);
                Ok(())
            })
            .join()
            .unwrap()
    })?;
    assert_eq!(memory.pool_bytes(MemoryPoolKind::BlockAndPartitionCache), 0);
    assert!(!dir.join("docs_blocks").exists());
    // Async inherited-row reads must return the actual text as well.
    assert_eq!(
        docs.load_merge_base(&rows[4].id, 4, &catalog)
            .await?
            .as_ref(),
        Some(&rows[4])
    );
    assert!(docs
        .load_merge_base(&rows[4].id, 5, &catalog)
        .await
        .is_err());

    // Interleaved winners used to evict the next reader after every
    // row when the sum of decoded pages alone exceeded the cursor cap.
    let other =
        MmapDocStore::merge_input(&cache, "docs", &seg.seg_id, &dir, Some(&footer), &memory)?;
    let used = memory.used_bytes();
    let requests = storage.metrics().range_gets;
    std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<()> {
                let mut pages = MergePages::default();
                for (idx, expected) in rows.iter().enumerate().take(12) {
                    for store in [&docs, &other] {
                        let loaded = pages.load_bounded(
                            store,
                            store.kcol().unwrap(),
                            idx as u32,
                            &catalog,
                            1 << 20,
                        )?;
                        assert_eq!(&loaded, expected);
                        assert!(pages.bytes <= 1 << 20);
                    }
                }
                assert_eq!(pages.readers.len(), 2);
                assert!(pages
                    .readers
                    .iter()
                    .all(|p| p.window_bytes() > 0 && p.cursor.retained_bytes() == 0));
                assert_eq!(storage.metrics().range_gets, requests + 2);
                Ok(())
            })
            .join()
            .unwrap()
    })?;
    assert_eq!(memory.used_bytes(), used);
    drop(other);
    // Corrupt the second frame of a single merged response. Page 0 must
    // still verify, but a page-1 hit in the private window must fail its CRC.
    object[frames[2].range.start as usize] ^= 1;
    storage.put_overwrite(&key, object.into()).await?;
    let used = memory.used_bytes();
    std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<()> {
                let mut pages = MergePages::default();
                pages.load(&docs, reader, 0, &catalog)?;
                let requests = storage.metrics().range_gets;
                assert!(matches!(
                    pages.load(&docs, reader, KCOL_BLOCK_SIZE as u32, &catalog),
                    Err(KallimaError::CorruptArtifact(_))
                ));
                assert_eq!(storage.metrics().range_gets, requests);
                Ok(())
            })
            .join()
            .unwrap()
    })?;
    assert_eq!(memory.used_bytes(), used);
    Ok(())
}

#[test]
fn interleaved_reader_slots_are_bounded_and_released_after_last_output() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let doc = Document {
        id: "same".into(),
        text: Some("hello".into()),
        ..Default::default()
    };
    write_kcol(std::slice::from_ref(&doc), &tmp.path().join(DOCS_KCOL_FILE))?;
    let memory = MemoryManager::new(32 << 20);
    let stores = (0..130)
        .map(|_| MmapDocStore::open_for_compaction(tmp.path(), &memory))
        .collect::<Result<Vec<_>>>()?;
    let original = memory.used_bytes();
    let mut pages = MergePages::default();
    let catalog = ColumnCatalog::default();
    for store in &stores {
        assert_eq!(pages.load(store, store.kcol().unwrap(), 0, &catalog)?, doc);
    }
    assert_eq!(pages.readers.len(), 128);
    assert!(memory.used_bytes() >= original + pages.bytes as u64);
    pages.before_build(true);
    assert_eq!(memory.used_bytes(), original);
    drop(pages);
    drop(stores);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}
