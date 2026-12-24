use std::path::Path;
use std::sync::Arc;

use crate::cache::lazy_rabitq::VEC_HEADER_CACHE_FILE;
use crate::clock::ManualClock;
use crate::config::{CacheConfig, EngineConfig, StorageConfig};
use crate::index::default_registry;
use crate::index::vector::ivf_rabitq::{KrbqHeader, KRBQ_HEADER_SIZE};
use crate::storage::kseg::{
    parse_kseg_v2_footer, parse_kseg_v2_trailer, EntryEncoding, VEC_ARTIFACT_FILE,
};
use crate::storage::manifest::{commit_next_manifest, load_latest_manifest, Manifest};
use crate::storage::{generation_ns, StorageClient};
use crate::{KallimaEngine, KallimaError, Result, UpsertDoc, WarmMode};

const NS: &str = "stats";
const FOUR: &str = "ivf-rabitq-v1";
const ONE: &str = "ivf-rabitq-1bit-v1";

fn open(store: &Arc<StorageClient>, dir: &Path, backend: &str) -> Result<KallimaEngine> {
    let mut cfg = EngineConfig {
        storage: StorageConfig::Memory,
        cache: CacheConfig {
            dir: dir.to_owned(),
            ..Default::default()
        },
        default_vector_engine: backend.into(),
        ..Default::default()
    };
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    KallimaEngine::open_with(
        cfg,
        default_registry(),
        Arc::new(ManualClock::new(1_700_000_000_000)),
        store.clone(),
    )
}

async fn build(engine: &KallimaEngine, start: usize, count: usize, vectors: bool) -> Result<()> {
    let docs = (start..start + count)
        .map(|i| UpsertDoc {
            id: format!("d{i:04}"),
            text: Some("partition count".into()),
            vector: vectors.then(|| {
                let mut v = vec![0f32; 64];
                v[i % 64] = 1.;
                v[(i * 7 + 3) % 64] += 0.5;
                v
            }),
            ..Default::default()
        })
        .collect();
    engine.upsert(NS, docs).await?;
    engine.compact(NS).await?;
    Ok(())
}

// Independent check against the bytes inside each actual KSEG, outside all
// measured stats calls. No assumed sqrt formula or fixed number of probes.
async fn verify_headers(store: &StorageClient, manifest: &Manifest) -> Result<Vec<usize>> {
    let namespace = generation_ns(NS, manifest.generation.as_deref());
    let mut counts = Vec::new();
    for segment in &manifest.segments {
        let key = store.segment_key(&namespace, &segment.seg_id);
        let bytes = store
            .get_bytes(&key)
            .await?
            .ok_or_else(|| KallimaError::CorruptArtifact("missing KSEG".into()))?;
        let (start, len, crc) = parse_kseg_v2_trailer(&bytes)
            .ok_or_else(|| KallimaError::CorruptArtifact("missing KSEG trailer".into()))?;
        let footer =
            parse_kseg_v2_footer(&bytes[start as usize..start as usize + len as usize], crc)?;
        let entry = footer
            .entry(VEC_ARTIFACT_FILE)
            .ok_or_else(|| KallimaError::CorruptArtifact("missing primary index".into()))?;
        assert_eq!(entry.encoding, EntryEncoding::Raw);
        let start = entry.offset as usize;
        let h = KrbqHeader::parse(&bytes[start..start + KRBQ_HEADER_SIZE])?;
        assert_eq!(segment.vector_nlist, Some(h.nlist));
        assert_eq!(h.bits.engine_id(), segment.vector_engine);
        counts.push(h.nlist);
    }
    Ok(counts)
}

async fn check(engine: &KallimaEngine, ns: &str, expected: Option<usize>) -> Result<()> {
    let before = engine.metrics().storage;
    let stats = engine.table_stats(ns).await?;
    let after = engine.metrics().storage;
    assert_eq!(after.range_gets, before.range_gets);
    assert!(after.bytes_downloaded - before.bytes_downloaded < 16 * 1024);
    assert_eq!(stats.vector_nlist, expected.unwrap_or(0));
    assert_eq!(stats.vector_nlist_known, expected.is_some());
    Ok(())
}

#[tokio::test]
async fn trained_maximum_survives_branch_eviction_and_legacy_opens() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(StorageClient::from_config(&StorageConfig::Memory)?);
    let new = |cache: &str, backend| open(&store, &dir.path().join(cache), backend);
    let writer = new("four", FOUR)?;
    build(&writer, 0, 512, true).await?;
    let other = new("smaller", FOUR)?;
    build(&other, 512, 32, true).await?;
    let mut manifest = load_latest_manifest(&store, NS)
        .await?
        .ok_or_else(|| KallimaError::CorruptArtifact("missing manifest".into()))?;
    let counts = verify_headers(&store, &manifest).await?;
    assert_eq!(counts.len(), 2);
    assert!(counts[0] > counts[1]);
    let max = Some(counts[0]);
    check(&other, NS, max).await?;
    let cold = new("cold", FOUR)?;
    check(&cold, NS, max).await?;
    cold.branch_namespace(NS, "branch").await?;
    check(&new("branch", FOUR)?, "branch", max).await?;

    // A legacy segment mixed with a known one must not report a partial maximum.
    let previous = manifest.epoch;
    manifest.epoch += 1;
    manifest.segments[0].vector_nlist = None;
    let json = serde_json::to_value(&manifest.segments[0])
        .map_err(|e| KallimaError::CorruptArtifact(e.to_string()))?;
    assert!(json.get("vector_nlist").is_none());
    commit_next_manifest(&store, NS, &manifest, previous).await?;
    let legacy = new("legacy", FOUR)?;
    check(&legacy, NS, None).await?;
    legacy.warm_namespace(NS, WarmMode::VectorCoarse).await?;
    let seg_dir = {
        let hot = legacy
            .inner
            .cache
            .peek_hot(NS)
            .ok_or_else(|| KallimaError::CorruptArtifact("missing hot state".into()))?;
        let state = hot.state.read().unwrap_or_else(|e| e.into_inner());
        let seg = &state.segments[0].reader;
        assert!(seg.lazy_rabitq.is_some());
        seg.seg_dir.clone()
    };
    assert!(seg_dir.join(VEC_HEADER_CACHE_FILE).exists());
    check(&legacy, NS, max).await?;
    legacy.unload_all_hot_namespaces();
    check(&legacy, NS, max).await?;
    // The corrupted value is still positive and below the segment's row
    // count. A fixed-size header check must reject the mismatched layout.
    let path = seg_dir.join(VEC_HEADER_CACHE_FILE);
    let mut bytes = std::fs::read(&path)?;
    let original = bytes[20..24].to_vec();
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    std::fs::write(&path, &bytes)?;
    check(&legacy, NS, None).await?;
    bytes[20..24].copy_from_slice(&original);
    std::fs::write(&path, &bytes)?;
    check(&legacy, NS, max).await?;
    legacy.warm_namespace(NS, WarmMode::Full).await?;
    assert!(seg_dir.join(VEC_ARTIFACT_FILE).exists());
    check(&legacy, NS, max).await?;
    legacy.unload_all_hot_namespaces();
    let prefix = seg_dir.join(VEC_HEADER_CACHE_FILE);
    if prefix.exists() {
        std::fs::remove_file(prefix)?;
    }
    check(&legacy, NS, max).await?;
    check(&new("no_cache", FOUR)?, NS, None).await?;

    // A physically retained tier with every row masked is not visible.
    let mut stats = crate::storage::layout::TableStats {
        vector_dim: 64,
        vector_nlist_known: true,
        ..Default::default()
    };
    let first = &mut manifest.segments[0];
    first.deleted_count = first.doc_count;
    for reference in &manifest.segments {
        super::merge(&mut stats, reference, None, None);
    }
    assert!(stats.vector_nlist_known);
    assert_eq!(stats.vector_nlist, counts[1]);

    // A full rewrite computes the new count from its own trained index.
    new("rewrite", ONE)?.compact_full(NS).await?;
    let rebuilt = load_latest_manifest(&store, NS)
        .await?
        .ok_or_else(|| KallimaError::CorruptArtifact("missing rebuilt manifest".into()))?;
    let counts = verify_headers(&store, &rebuilt).await?;
    assert_eq!(rebuilt.segments[0].vector_engine, ONE);
    assert_eq!(counts.len(), 1);
    check(&new("rebuilt", FOUR)?, NS, Some(counts[0])).await?;
    Ok(())
}

#[tokio::test]
async fn unpartitioned_zero_is_known_and_sq8_is_not_estimated() -> Result<()> {
    for (backend, vectors, expected) in [
        (FOUR, false, 0),
        ("flat-sq8-v1", true, 0),
        ("ivf-sq8-v1", true, 1),
    ] {
        let dir = tempfile::tempdir()?;
        let store = Arc::new(StorageClient::from_config(&StorageConfig::Memory)?);
        let writer = open(&store, &dir.path().join("writer"), backend)?;
        check(&writer, NS, Some(0)).await?;
        build(&writer, 0, 32, vectors).await?;
        check(&writer, NS, Some(expected)).await?;
        let cold = open(&store, &dir.path().join("cold"), backend)?;
        check(&cold, NS, Some(expected)).await?;
        cold.warm_namespace(NS, WarmMode::Full).await?;
        check(&cold, NS, Some(expected)).await?;
        if backend == "ivf-sq8-v1" {
            let hot = cold
                .inner
                .cache
                .peek_hot(NS)
                .ok_or_else(|| KallimaError::CorruptArtifact("missing SQ8 reader".into()))?;
            let path = hot.state.read().unwrap_or_else(|e| e.into_inner()).segments[0]
                .reader
                .seg_dir
                .join(VEC_ARTIFACT_FILE);
            let mut bytes = std::fs::read(path)?;
            bytes[16..20].copy_from_slice(&2u32.to_le_bytes());
            let damaged = dir.path().join("unrelated.idx");
            std::fs::write(&damaged, bytes)?;
            assert!(crate::index::vector::artifact_nlist(backend, &damaged).is_err());
        }
    }
    Ok(())
}
