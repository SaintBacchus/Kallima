use super::*;
use crate::clock::SystemClock;
use crate::config::IoConfig;
use crate::index::default_registry;
use crate::runtime::{with_exec_context, ExecutionContext};
use std::time::Duration;

fn golden_primary() -> Result<(SegmentRef, Vec<u8>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/krbq_v1/ns/golden_krbq_v1");
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(root.join("manifests/000000000001.json"))?)
            .map_err(|e| KallimaError::CorruptArtifact(format!("golden manifest: {e}")))?;
    let seg = manifest.segments[0].clone();
    let raw = fs::read(root.join(format!("segments/{}.kseg", seg.seg_id)))?;
    Ok((seg, raw))
}

#[tokio::test]
async fn overlap_only_independent_krbq_and_metadata_reads_with_headroom() -> Result<()> {
    let (seg, raw) = golden_primary()?;
    let (start, len, crc) = parse_kseg_v2_trailer(&raw)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing KSEG trailer".into()))?;
    let mut footer =
        parse_kseg_v2_footer(&raw[start as usize..start as usize + len as usize], crc)?;
    let entry = footer
        .entries
        .iter_mut()
        .find(|e| e.name == VEC_ARTIFACT_FILE)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing golden vector index".into()))?;
    let source = tempfile::tempdir()?;
    extract_kseg_v2_entry_atomic(
        entry,
        &raw[entry.offset as usize..entry.end() as usize],
        source.path(),
    )?;
    let bytes = fs::read(source.path().join(VEC_ARTIFACT_FILE))?;
    entry.encoding = EntryEncoding::Raw;
    entry.offset = 0;
    entry.compressed_len = entry.raw_len;
    entry.crc32 = crc32fast::hash(&bytes);
    for (adaptive, limit, foreground, budget, peak) in [
        (false, 1, 8, 64 << 20, 1),
        (false, 2, 1, 64 << 20, 1),
        (false, 8, 8, 1 << 20, 1),
        (false, 8, 8, 1 << 30, 1),
        (false, 2, 2, 0, 1),
        (true, 2, 2, 0, 2),
        (false, 8, 8, 64 << 20, 2),
        (true, 1, 8, 64 << 20, 1),
        (true, 8, 8, 1 << 20, 1),
        (true, 8, 8, 64 << 20, 2),
    ] {
        let dir = tempfile::tempdir()?;
        let cfg = IoConfig {
            adaptive_ranges: adaptive,
            max_parallel_ranges: limit,
            max_foreground_concurrency: foreground,
            max_inflight_bytes: budget,
            ..Default::default()
        };
        let store = Arc::new(
            StorageClient::from_config_with_io(&crate::StorageConfig::Memory, cfg)?
                .with_simulated_get_delay(Duration::from_millis(5)),
        );
        let key = store.segment_key("test", "primary");
        let mut packed = bytes.clone();
        let offset = packed.len() as u64;
        packed.push(42);
        store.put_overwrite(&key, packed.into()).await?;
        let cache = NamespaceCacheManager::new(
            CacheConfig {
                dir: dir.path().to_owned(),
                ..Default::default()
            },
            store.clone(),
            Arc::new(default_registry()),
            Arc::new(SystemClock),
        )?;
        let segment_dir = cache.seg_cache_dir("ns", &seg.seg_id);
        let metadata = async {
            assert_eq!(
                store.get_range(&key, offset..offset + 1).await?.as_deref(),
                Some(&[42u8][..])
            );
            Ok(true)
        };
        let warm = with_exec_context(
            ExecutionContext::default_system(),
            cache.hydrate_with_vectors(
                &key,
                &segment_dir,
                &footer,
                Headers {
                    seg: &seg,
                    primary: true,
                    named: &BTreeSet::new(),
                    routes: None,
                },
                metadata,
            ),
        )
        .await?;
        assert!(!warm);
        assert_eq!(store.metrics().peak_parallel_ranges, peak);
        let before = store.metrics().range_gets;
        assert!(
            cache
                .hydrate_with_vectors(
                    &key,
                    &segment_dir,
                    &footer,
                    Headers {
                        seg: &seg,
                        primary: true,
                        named: &BTreeSet::new(),
                        routes: None
                    },
                    async { Ok(true) }
                )
                .await?
        );
        assert_eq!(store.metrics().range_gets, before);
    }
    Ok(())
}

#[tokio::test]
async fn split_footer_fetches_only_missing_prefix_and_checks_both_halves() -> Result<()> {
    let ns = "golden_krbq_v1";
    let (mut seg, raw) = golden_primary()?;
    let (start, _, crc) = parse_kseg_v2_trailer(&raw)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing golden trailer".into()))?;
    let footer = &raw[start as usize..raw.len() - KSEG_V2_TRAILER_LEN];
    let docs_size = parse_kseg_v2_footer(footer, crc)?
        .entry(DOCS_KCOL_FILE)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing golden column".into()))?
        .compressed_len;

    // Keep all entry offsets intact. Legal JSON whitespace grows the old
    // fixture past the small-object threshold and puts the split in the JSON.
    let mut packed = raw[..start as usize].to_vec();
    packed.resize(packed.len() + (64 << 10), b' ');
    packed.extend_from_slice(footer);
    packed.resize(packed.len() + 3700, b' ');
    let len = packed.len() - start as usize;
    let crc = crc32fast::hash(&packed[start as usize..]);
    packed.extend_from_slice(&raw[raw.len() - KSEG_V2_TRAILER_LEN..raw.len() - 8]);
    packed.extend_from_slice(&(len as u32).to_le_bytes());
    packed.extend_from_slice(&crc.to_le_bytes());
    seg.size_bytes = packed.len() as u64;
    assert!(seg.docs_tail_bytes.is_none());

    let dir = tempfile::tempdir()?;
    let store = Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?);
    let cache = NamespaceCacheManager::new(
        CacheConfig {
            dir: dir.path().to_owned(),
            ..Default::default()
        },
        store.clone(),
        Arc::new(default_registry()),
        Arc::new(SystemClock),
    )?;
    let key = store.segment_key(ns, &seg.seg_id);
    let segment_dir = cache.seg_cache_dir(ns, &seg.seg_id);
    let read = || cache.materialize_segment_components(ns, &seg, SegmentNeeds::DOCS_ONLY);
    for at in [start as usize, packed.len() - KSEG_V2_TRAILER_LEN - 1] {
        let mut bad = packed.clone();
        bad[at] = b'\t';
        store.put_overwrite(&key, bad.into()).await?;
        let before = store.metrics();
        assert!(
            matches!(read().await, Err(KallimaError::CorruptArtifact(msg)) if msg.contains("CRC32"))
        );
        assert!(read_cached_kseg_v2_footer(&segment_dir)?.is_none());
        assert_eq!(store.metrics().range_gets - before.range_gets, 2);
        assert_eq!(
            store.metrics().bytes_downloaded - before.bytes_downloaded,
            (len + KSEG_V2_TRAILER_LEN) as u64
        );
    }
    store.put_overwrite(&key, packed.into()).await?;
    let before = store.metrics();
    assert!(!read().await?);
    assert!(read().await?);
    assert_eq!(store.metrics().range_gets - before.range_gets, 3);
    assert_eq!(
        store.metrics().bytes_downloaded - before.bytes_downloaded,
        (len + KSEG_V2_TRAILER_LEN) as u64 + docs_size
    );
    Ok(())
}

#[tokio::test]
async fn corrupt_local_footer_reuses_valid_columns_and_validates_remote_replacement() -> Result<()>
{
    let ns = "golden_krbq_v1";
    let (seg, raw) = golden_primary()?;
    let root = tempfile::tempdir()?;
    let store = Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?);
    let cache = NamespaceCacheManager::new(
        CacheConfig {
            dir: root.path().to_owned(),
            ..Default::default()
        },
        store.clone(),
        Arc::new(default_registry()),
        Arc::new(SystemClock),
    )?;
    let key = store.segment_key(ns, &seg.seg_id);
    let dir = cache.seg_cache_dir(ns, &seg.seg_id);
    let footer = dir.join(KSEG_V2_FOOTER_CACHE_FILE);
    let read = || cache.materialize_segment_components(ns, &seg, SegmentNeeds::DOCS_ONLY);
    store.put_overwrite(&key, raw.clone().into()).await?;
    assert!(!read().await?);
    let total = cache.metrics().disk_cache_bytes;
    let data = fs::read(dir.join(DOCS_KCOL_FILE))?;
    fs::write(&footer, b"{")?;
    let lease = cache.lease_disk(&footer);
    assert!(read().await.is_err());
    assert_eq!(fs::read(&footer)?, b"{");
    drop(lease);
    let mut corrupt = raw.clone();
    let tail = corrupt.len() - 1;
    corrupt[tail] ^= 1;
    store.put_overwrite(&key, corrupt.into()).await?;
    assert!(matches!(
        read().await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    assert!(!footer.exists());
    assert_eq!(cache.metrics().disk_reserved_bytes, 0);
    store.put_overwrite(&key, raw.into()).await?;
    assert!(!read().await?);
    assert!(read().await?);
    assert_eq!(fs::read(dir.join(DOCS_KCOL_FILE))?, data);
    assert_eq!(cache.metrics().disk_cache_bytes, total);
    assert_eq!(cache.metrics().disk_reserved_bytes, 0);
    Ok(())
}

#[test]
fn detached_graph_reader_pins_the_mapping_after_manager_drop() -> Result<()> {
    let (seg, _) = golden_primary()?;
    let root = tempfile::tempdir()?;
    let dir = root
        .path()
        .join("ns/graph")
        .join(format!("seg_{}", seg.seg_id));
    let path = edges_kcol_path(&dir);
    let size = crate::storage::edges::write_edges_kcol(&[], &["gone".to_owned()], &path)?;
    let open = || {
        NamespaceCacheManager::new(
            CacheConfig {
                dir: root.path().to_owned(),
                max_disk_bytes: size,
                ..Default::default()
            },
            Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?),
            Arc::new(default_registry()),
            Arc::new(SystemClock),
        )
    };
    let old = open()?;
    let view =
        old.open_local_segment_dir_with(&seg.seg_id, &dir, &seg, SegmentNeeds::DOCS_AND_GRAPH)?;
    let graph = view.edges.clone().unwrap();
    drop(view);
    drop(old);
    let new = open()?;
    new.purge_local("graph");
    assert!(path.exists() && graph.is_tombstoned("gone"));
    assert_eq!(new.metrics().disk_cache_bytes, size);
    drop(graph);
    new.purge_local("graph");
    assert!(!path.exists());
    assert_eq!(new.metrics().disk_cache_bytes, 0);
    Ok(())
}

#[test]
fn flat_probe_only_predicts_the_standard_layout() {
    use crate::index::vector::ivf_rabitq::KrbqHeader;
    let hint = KrbqHeader::flat_prefix_hint;
    assert_eq!(hint(100_000, 32, 316), Some(51_904));
    assert_eq!(hint(99_000, 1536, 315), Some(1_321_820));
    assert_eq!(hint(99_000, 1024, 315), Some(676_700));
    assert_eq!(hint(99_000, 0, 315), None);
    assert_eq!(hint(99_000, usize::MAX, 315), None);
    assert_eq!(hint(99_000, 1536, usize::MAX), None);
    assert_eq!(hint(99_000, 1536, 630), None);
    assert_eq!(hint(1_000_000, 1536, 1000), None);
}

#[tokio::test]
async fn reserved_primary_probe_checks_request_count_and_obeys_actual_directory() -> Result<()> {
    // Only the coarse prefix is read. The directory describes 128 leaves
    // of 128 rows each, without materializing a 16 MiB vector index.
    let (mut seg, raw) = golden_primary()?;
    let (start, len, crc) = parse_kseg_v2_trailer(&raw)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing KSEG trailer".into()))?;
    let mut footer =
        parse_kseg_v2_footer(&raw[start as usize..start as usize + len as usize], crc)?;
    seg.doc_count = 16_384;
    footer.meta.doc_count = seg.doc_count;
    footer.meta.vector_count = seg.doc_count;
    footer.meta.vector_dim = Some(1536);
    let dir_off = 80u64 + 128 * (4096 + 4);
    let exact = dir_off + 128 * (16 + 80);
    let leaf = 128u32 * (16 + 1024);
    let normal = Some(128);
    let high = 64 << 20;
    let low = 512 << 10;
    for (nlist, io, memory, named, summaries, padding, requests) in [
        (normal, high, high, false, true, 0, 1),
        (None, high, high, false, true, 0, 2),
        (Some(127), high, high, false, true, 0, 2),
        (normal, low, high, false, true, 0, 2),
        (normal, 0, high, false, true, 0, 2),
        (normal, 512 << 20, high, false, true, 0, 2),
        (normal, high, low, false, true, 0, 2),
        (normal, high, high, true, true, 0, 2),
        // A padded prefix must fetch its suffix. A historical writer
        // without summaries must never cache extra bytes from a leaf.
        (normal, high, high, false, true, 4096, 2),
        (normal, high, high, false, false, 0, 1),
        (normal, high, high, false, false, 0, 2),
    ] {
        seg.vector_nlist = nlist;
        let prefix = dir_off + 128 * 16 + if summaries { 128 * 80 } else { 0 } + padding;
        let ids_off = prefix + 128 * u64::from(leaf);
        let mut bytes = b"KRBQ\x01\x00\x04\x01".to_vec();
        for value in [1536u32, 2048, 16384, 128] {
            bytes.extend(value.to_le_bytes());
        }
        for offset in [0, 0, 80, dir_off, prefix, ids_off] {
            bytes.extend(offset.to_le_bytes());
        }
        bytes.extend((if summaries { 15u32 } else { 7u32 }).to_le_bytes());
        bytes.resize(dir_off as usize, 0);
        for i in 0..128 {
            bytes.extend((prefix + i * u64::from(leaf)).to_le_bytes());
            bytes.extend(leaf.to_le_bytes());
            bytes.extend(128u32.to_le_bytes());
        }
        bytes.resize(prefix.max(exact) as usize, 0);
        let raw_len = ids_off + 4 + 16_384 * 12;
        let space = named.then_some("title");
        let names = space.into_iter().map(str::to_owned).collect();
        footer.entries = vec![KsegEntrySpec {
            name: space
                .map(named_vec_artifact_file)
                .unwrap_or_else(|| VEC_ARTIFACT_FILE.into()),
            offset: 0,
            raw_len,
            compressed_len: raw_len,
            encoding: EntryEncoding::Raw,
            crc32: 0,
        }];
        let root = tempfile::tempdir()?;
        let store = Arc::new(StorageClient::from_config_with_io(
            &crate::StorageConfig::Memory,
            IoConfig {
                max_inflight_bytes: io,
                ..Default::default()
            },
        )?);
        let key = store.segment_key("ns", &seg.seg_id);
        let corrupt = if requests == 1 && summaries {
            let mut bad = bytes.clone();
            bad[dir_off as usize] ^= 1;
            Some(bad)
        } else {
            None
        };
        store.put_overwrite(&key, bytes.into()).await?;
        let cache = NamespaceCacheManager::new(
            CacheConfig {
                dir: root.path().to_owned(),
                ..Default::default()
            },
            store.clone(),
            Arc::new(default_registry()),
            Arc::new(SystemClock),
        )?;
        // A tight read budget still admits the older, smaller prefix.
        let tight = !summaries && requests == 2;
        let tracker = crate::runtime::QueryGuardrailTracker::new(
            crate::config::QueryGuardrailsConfig {
                max_memory_per_query: memory,
                max_bytes_to_read: if tight { prefix } else { high },
                ..Default::default()
            },
            None,
        );
        let ctx = ExecutionContext::builder(Arc::new(SystemClock))
            .guardrails(Some(tracker.clone()))
            .build();
        let segment_dir = cache.seg_cache_dir("ns", &seg.seg_id);
        let read = || {
            cache.hydrate_with_vectors(
                &key,
                &segment_dir,
                &footer,
                Headers {
                    seg: &seg,
                    primary: !named,
                    named: &names,
                    routes: None,
                },
                async { Ok(true) },
            )
        };
        assert!(!with_exec_context(ctx.clone(), read()).await?);
        assert!(with_exec_context(ctx, read()).await?);
        assert_eq!(tracker.usage().memory_bytes, 0);
        assert_eq!(store.metrics().range_gets, requests);
        let expected = if tight { prefix } else { prefix.max(exact) };
        assert_eq!(store.metrics().bytes_downloaded, expected);
        assert_eq!(tracker.usage().bytes_read, expected);
        let path = segment_dir.join(vec_header_cache_file_for(space));
        assert_eq!(fs::metadata(&path)?.len(), prefix);
        if named && corrupt.is_none() {
            fs::write(&path, b"short")?;
            assert!(!read().await?);
            assert!(read().await?);
            assert_eq!(fs::metadata(&path)?.len(), prefix);
            assert_eq!(cache.metrics().disk_cache_bytes, prefix);
            assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        }
        if let Some(bad) = corrupt {
            fs::remove_file(&path)?;
            store.put_overwrite(&key, bad.into()).await?;
            assert!(matches!(
                read().await,
                Err(KallimaError::CorruptArtifact(_))
            ));
            assert_eq!(store.metrics().range_gets, requests + 1);
            assert!(!path.exists());
        }
    }
    Ok(())
}

#[test]
fn selective_and_partly_warm_plans_skip_the_full_vector_directory() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let cache = NamespaceCacheManager::new(
        CacheConfig {
            dir: tmp.path().to_owned(),
            ..Default::default()
        },
        Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?),
        Arc::new(default_registry()),
        Arc::new(SystemClock),
    )?;
    let mut root = Manifest::new_empty("ns", 0);
    let (seg, _) = golden_primary()?;
    for i in 0..5 {
        let mut next = seg.clone();
        next.seg_id = format!("s{i}");
        root.segments.push(next);
    }
    root.navigation
        .push(crate::storage::manifest::NavigationRef {
            epoch: root.epoch,
            host: 4,
            space: None,
            offset: 512,
            len: 4096,
            crc32: 0,
        });
    let needs = SegmentNeeds {
        vector: true,
        lazy_vec_ok: true,
        ..Default::default()
    };
    let planned =
        |n| Routes::plan(&cache, "ns", &root, &needs, root.segments.iter().take(n)).is_some();
    assert!(planned(5));
    assert!(!planned(2));
    for seg in &root.segments[..3] {
        let dir = cache.seg_cache_dir("ns", &seg.seg_id);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join(VEC_HEADER_CACHE_FILE), b"resident")?;
    }
    assert!(!planned(5));
    assert!(Routes::plan(&cache, "other", &root, &needs, root.segments.iter()).is_none());
    Ok(())
}
