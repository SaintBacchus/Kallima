use super::*;
use crate::clock::SystemClock;
use crate::config::IoConfig;
use crate::index::default_registry;
use crate::runtime::{with_exec_context, ExecutionContext};
use std::time::Duration;

#[tokio::test]
async fn overlap_only_independent_krbq_and_metadata_reads_with_headroom() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/krbq_v1/ns/golden_krbq_v1/segments");
    let raw = fs::read(
        fs::read_dir(root)?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "kseg"))
            .ok_or_else(|| KallimaError::CorruptArtifact("missing golden KSEG".into()))?,
    )?;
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
        let metadata = async {
            assert_eq!(
                store.get_range(&key, offset..offset + 1).await?.as_deref(),
                Some(&[42u8][..])
            );
            Ok(true)
        };
        let warm = with_exec_context(
            ExecutionContext::default_system(),
            cache.hydrate_with_vectors(&key, dir.path(), &footer, true, &BTreeSet::new(), metadata),
        )
        .await?;
        assert!(!warm);
        assert_eq!(store.metrics().peak_parallel_ranges, peak);
        let before = store.metrics().range_gets;
        assert!(
            cache
                .hydrate_with_vectors(&key, dir.path(), &footer, true, &BTreeSet::new(), async {
                    Ok(true)
                })
                .await?
        );
        assert_eq!(store.metrics().range_gets, before);
    }
    Ok(())
}

#[tokio::test]
async fn split_footer_fetches_only_missing_prefix_and_checks_both_halves() -> Result<()> {
    let ns = "golden_krbq_v1";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/krbq_v1/ns")
        .join(ns);
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(root.join("manifests/000000000001.json"))?)
            .map_err(|e| KallimaError::CorruptArtifact(format!("golden manifest: {e}")))?;
    let mut seg = manifest.segments[0].clone();
    let raw = fs::read(root.join(format!("segments/{}.kseg", seg.seg_id)))?;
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
