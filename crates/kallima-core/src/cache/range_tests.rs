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
    for (adaptive, limit, budget, peak) in [
        (false, 8, 64 << 20, 1),
        (true, 1, 64 << 20, 1),
        (true, 8, 1 << 20, 1),
        (true, 8, 64 << 20, 2),
    ] {
        let dir = tempfile::tempdir()?;
        let cfg = IoConfig {
            adaptive_ranges: adaptive,
            max_parallel_ranges: limit,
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
