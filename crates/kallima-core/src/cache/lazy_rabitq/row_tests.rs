//! Exercise exact rows separately from the partition and consistency reads.
use super::*;
use crate::clock::SystemClock;
use crate::index::spi::{BuildBudget, VectorBackend};
use crate::index::vector::ivf_rabitq::IvfRabitqVectorBackend;
use crate::runtime::{with_exec_context, ExecutionContext, MemoryManager};
use crate::storage::generation_ns;
use crate::storage::kseg::{
    named_docs_vec_file, named_vec_artifact_file, write_docs_vec_bin_streaming, DOCS_VEC_FILE,
    VEC_ARTIFACT_FILE,
};
use crate::types::VectorRecord;
use std::borrow::Cow;
use tempfile::TempDir;

const N: usize = 3;

fn axis(dim: usize, axis: usize, value: f32) -> Vec<f32> {
    let mut v = vec![0.; dim];
    v[axis] = value;
    v
}

pub(super) struct Fixture {
    dir: TempDir,
    store: Arc<StorageClient>,
    dim: usize,
    cache: Arc<SegmentedBlockCache>,
    pub(super) bytes: Vec<u8>,
}

impl Fixture {
    pub(super) fn new(dim: usize) -> Result<Self> {
        Ok(Self {
            dir: tempfile::tempdir()?,
            store: Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?),
            dim,
            cache: SegmentedBlockCache::new(1 << 20, MemoryManager::new(8 << 20)),
            bytes: Vec::new(),
        })
    }

    // Pack real KRBQ and KDVC entries in a single object, including an unaligned row start.
    pub(super) fn add_space(&mut self, space: Option<&str>, sign: f32) -> Result<LazyRabitqHandle> {
        let records: Vec<_> = (0..N)
            .map(|i| VectorRecord {
                doc_id: i.to_string(),
                vector: axis(self.dim, i, sign),
            })
            .collect();
        let header = self.dir.path().join(vec_header_cache_file_for(space));
        IvfRabitqVectorBackend::new_4bit().build(
            &records,
            self.dim,
            DistanceMetric::Cosine,
            &header,
            &BuildBudget::default(),
        )?;
        let name = space
            .map(named_docs_vec_file)
            .unwrap_or_else(|| DOCS_VEC_FILE.into());
        let sidecar = self.dir.path().join(&name);
        write_docs_vec_bin_streaming(
            N,
            self.dim,
            &[0, 1, 2],
            records.iter().map(|r| {
                Ok(Cow::Owned(
                    r.vector.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))
            }),
            &sidecar,
        )?;
        let mut append = |name: String, bytes: Vec<u8>| {
            let entry = KsegEntrySpec {
                name,
                offset: self.bytes.len() as u64,
                raw_len: bytes.len() as u64,
                compressed_len: bytes.len() as u64,
                encoding: EntryEncoding::Raw,
                crc32: 0,
            };
            self.bytes.extend(bytes);
            entry
        };
        let index = append(
            space
                .map(named_vec_artifact_file)
                .unwrap_or_else(|| VEC_ARTIFACT_FILE.into()),
            fs::read(header)?,
        );
        let docs = append(name, fs::read(sidecar)?);
        LazyRabitqHandle::open_from_cached_header_with_cache_for_space(
            self.dir.path().to_owned(),
            self.store.segment_key("search", "segment"),
            space.map(str::to_owned),
            self.store.clone(),
            Some(self.cache.clone()),
            index,
            Some(docs),
            N,
            N,
            self.dim,
        )
    }

    pub(super) async fn put(&self, key: &ObjPath, bytes: &[u8]) -> Result<()> {
        self.store.put_overwrite(key, bytes.to_vec().into()).await?;
        Ok(())
    }
}

#[tokio::test]
async fn disk_prefix_fills_ram_before_a_wider_filter_needs_the_whole_leaf() -> Result<()> {
    let mut f = Fixture::new(1024)?;
    let mut h = f.add_space(None, 1.)?;
    f.put(&h.seg_key, &f.bytes).await?;
    let (leaf_id, &dir) = h
        .coarse
        .directory
        .iter()
        .enumerate()
        .find(|(_, d)| d.count > 0)
        .ok_or_else(|| KallimaError::CorruptArtifact("empty test directory".into()))?;
    let wave = [RankedLeafPartition {
        leaf_id,
        dir,
        c_base: 0.,
        q_res_norm: 0.,
    }];
    let start = (h.vec_entry.offset + dir.offset) as usize;
    let leaf = &f.bytes[start..start + dir.byte_len as usize];
    let short = [dir.count as usize * 16];
    let path = partition_cache_path(&h.seg_dir.join(PARTITIONS_CACHE_DIR), leaf_id);
    let prefix = path.with_extension("prefix");
    write_atomic_file(&f.store, &prefix, &leaf[..short[0]])?;

    // Reopen with a populated disk cache and an empty memory cache.
    let mut wrote = false;
    let before = f.store.metrics();
    with_exec_context(
        ExecutionContext::background(Arc::new(SystemClock)),
        h.fetch_partition_prefixes(&wave, Some(&short), &mut wrote),
    )
    .await?;
    assert_eq!(f.cache.stats().entries, 0);
    let first = h
        .fetch_partition_prefixes(&wave, Some(&short), &mut wrote)
        .await?;
    assert_eq!(first[0].as_ref(), &leaf[..short[0]]);
    assert_eq!(f.cache.stats().entries, 1);

    // Even if a full file appears on disk, a sufficient RAM prefix wins.
    fs::write(&path, leaf)?;
    let hot = h
        .fetch_partition_prefixes(&wave, Some(&short), &mut wrote)
        .await?;
    assert_eq!(first[0].as_ptr(), hot[0].as_ptr());
    assert!(!wrote);
    assert_eq!(f.store.metrics().range_gets, before.range_gets);
    fs::remove_file(&path)?;

    // A larger prefix request promotes to a full leaf. That full RAM hit
    // must now outrank the smaller prefix, even after losing the disk file.
    let wider = [short[0] + 1];
    let full = h
        .fetch_partition_prefixes(&wave, Some(&wider), &mut wrote)
        .await?;
    assert_eq!(full[0].as_ref(), leaf);
    assert!(wrote);
    fs::remove_file(&path)?;
    let hot = h
        .fetch_partition_prefixes(&wave, Some(&short), &mut wrote)
        .await?;
    assert_eq!(full[0].as_ptr(), hot[0].as_ptr());
    assert_eq!(f.store.metrics().range_gets, before.range_gets + 1);
    assert_eq!(
        f.store.metrics().bytes_downloaded - before.bytes_downloaded,
        leaf.len() as u64
    );

    // A new handle without RAM entries still prefers a valid full disk file.
    h.block_cache = None;
    fs::write(&path, leaf)?;
    let disk = h
        .fetch_partition_prefixes(&wave, Some(&short), &mut wrote)
        .await?;
    assert_eq!(disk[0].as_ref(), leaf);
    assert_eq!(f.store.metrics().range_gets, before.range_gets + 1);
    Ok(())
}

#[tokio::test]
async fn exact_rows_repeat_rescore_and_evict_without_page_overfetch() -> Result<()> {
    for dim in [1024, 1536] {
        let mut f = Fixture::new(dim)?;
        let mut h = f.add_space(None, 1.)?;
        f.put(&h.seg_key, &f.bytes).await?;
        let q = axis(dim, 0, 1.);
        let other = axis(dim, 1, 1.);
        let rows = [("1".into(), 1), ("0".into(), 0)];
        let bytes = (dim * 4) as u64;
        let metric = DistanceMetric::Cosine;

        h.block_cache = Some(SegmentedBlockCache::new(0, MemoryManager::new(8 << 20)));
        let before = f.store.metrics();
        let oracle = h.score_rows_via_range(&rows, &q, metric, false).await?;
        assert_eq!(
            h.score_rows_via_range(&rows, &q, metric, false).await?,
            oracle
        );
        assert_eq!(f.store.metrics().range_gets - before.range_gets, 2);
        h.block_cache = Some(f.cache.clone());
        let bypass = with_exec_context(
            ExecutionContext::background(Arc::new(SystemClock)),
            h.score_rows_via_range(&rows, &q, metric, false),
        )
        .await?;
        assert_eq!(bypass, oracle);
        assert_eq!(f.cache.stats().entries, 0);

        let before = f.store.metrics();
        assert_eq!(
            h.score_rows_via_range(&rows, &q, metric, false).await?,
            oracle
        );
        let cold = f.store.metrics();
        assert_eq!(cold.range_gets - before.range_gets, 1);
        assert_eq!(cold.bytes_downloaded - before.bytes_downloaded, 2 * bytes);
        assert_eq!(
            h.score_rows_via_range(&rows, &q, metric, false).await?,
            oracle
        );
        let changed = h.score_rows_via_range(&rows, &other, metric, false).await?;
        assert_eq!((changed[0].score, changed[1].score), (1., 0.));
        assert_eq!(
            h.score_rows_via_range(&rows, &q, DistanceMetric::Dot, false)
                .await?,
            oracle
        );
        let l2 = h
            .score_rows_via_range(&rows, &q, DistanceMetric::L2, false)
            .await?;
        assert_eq!((l2[0].score, l2[1].score), (-2., 0.));
        assert_eq!(f.store.metrics().range_gets, cold.range_gets);

        let mixed = [("2".into(), 2), ("0".into(), 0)];
        let hits = h.score_rows_via_range(&mixed, &q, metric, false).await?;
        assert_eq!(hits[1], oracle[1]);
        assert_eq!(
            f.store.metrics().bytes_downloaded - cold.bytes_downloaded,
            bytes
        );

        // One row fits the probation tier. A second cold row must evict the first.
        let small = SegmentedBlockCache::new(bytes, MemoryManager::new(8 << 20));
        h.block_cache = Some(small.clone());
        let before = f.store.metrics().range_gets;
        for i in [0, 1, 0] {
            let hit = h
                .score_rows_via_range(&rows[i..=i], &q, metric, false)
                .await?;
            assert_eq!(hit[0], oracle[i]);
        }
        assert_eq!(f.store.metrics().range_gets - before, 3);
        assert!(small.stats().evictions > 0);
    }
    Ok(())
}

#[tokio::test]
async fn absolute_ranges_separate_named_vectors_and_recreated_namespaces() -> Result<()> {
    let mut f = Fixture::new(1024)?;
    let primary = f.add_space(None, 1.)?;
    let named = f.add_space(Some("title"), -1.)?;
    f.put(&primary.seg_key, &f.bytes).await?;
    let rows = [("0".into(), 0)];
    let q = axis(f.dim, 0, 1.);
    let metric = DistanceMetric::Cosine;
    let before = f.store.metrics().range_gets;
    for (h, expected) in [(&primary, 1.), (&named, -1.), (&primary, 1.), (&named, -1.)] {
        let hits = h.score_rows_via_range(&rows, &q, metric, false).await?;
        assert_eq!(hits[0].score, expected);
    }
    assert_eq!(f.store.metrics().range_gets - before, 2);

    let key = f
        .store
        .segment_key(&generation_ns("search", Some("r-1")), "segment");
    let Some(entry) = primary.docs_vec_entry.clone() else {
        panic!("fixture missing sidecar")
    };
    let start = docs_vec_row_byte_range(entry.offset, N, f.dim, 0).start as usize;
    f.bytes[start..start + 4].copy_from_slice(&(-1f32).to_le_bytes());
    f.put(&key, &f.bytes).await?;
    let open = |entry| {
        LazyRabitqHandle::open_from_cached_header_with_cache(
            f.dir.path().to_owned(),
            key.clone(),
            f.store.clone(),
            Some(f.cache.clone()),
            primary.vec_entry.clone(),
            Some(entry),
            N,
            N,
            f.dim,
        )
    };
    let rebuilt = open(entry.clone())?;
    assert_eq!(
        rebuilt
            .score_rows_via_range(&rows, &q, metric, false)
            .await?[0]
            .score,
        -1.
    );
    assert_eq!(
        primary
            .score_rows_via_range(&rows, &q, metric, false)
            .await?[0]
            .score,
        1.
    );
    assert_eq!(f.store.metrics().range_gets - before, 3);
    let mut broken = entry;
    broken.offset = u64::MAX;
    assert!(open(broken).is_err());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bad_responses_never_poison_concurrent_exact_row_fills() -> Result<()> {
    let mut f = Fixture::new(1536)?;
    let h = Arc::new(f.add_space(None, 1.)?);
    let rows = [("1".into(), 1), ("2".into(), 2)];
    let q = axis(f.dim, 2, 1.);
    let metric = DistanceMetric::Cosine;
    let before = f.store.metrics().range_gets;
    assert!(h
        .score_rows_via_range(&[("bad".into(), N)], &q, metric, false)
        .await
        .is_err());
    assert_eq!(f.store.metrics().range_gets, before);
    let end = f.bytes.len();
    f.put(&h.seg_key, &f.bytes[..end - 1]).await?;
    assert!(h
        .score_rows_via_range(&rows, &q, metric, false)
        .await
        .is_err());
    let mut corrupt = f.bytes.clone();
    corrupt[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    f.put(&h.seg_key, &corrupt).await?;
    assert!(h
        .score_rows_via_range(&rows, &q, metric, false)
        .await
        .is_err());
    assert_eq!(f.cache.stats().entries, 0);
    f.put(&h.seg_key, &f.bytes).await?;

    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let spawn = || {
        let (h, rows, q, barrier) = (h.clone(), rows.clone(), q.clone(), barrier.clone());
        tokio::spawn(async move {
            barrier.wait().await;
            h.score_rows_via_range(&rows, &q, metric, false).await
        })
    };
    let (a, b) = tokio::join!(spawn(), spawn());
    let expected = a.map_err(std::io::Error::other)??;
    assert_eq!(b.map_err(std::io::Error::other)??, expected);
    assert_eq!(expected[1].score, 1.);
    let stats = f.cache.stats();
    assert_eq!(stats.entries, 2);
    assert_eq!(
        stats.probation_bytes + stats.protected_bytes,
        (f.dim * 8) as u64
    );
    let before = f.store.metrics().range_gets;
    assert_eq!(
        h.score_rows_via_range(&rows, &q, metric, false).await?,
        expected
    );
    assert_eq!(f.store.metrics().range_gets, before);
    Ok(())
}

#[tokio::test]
async fn repeated_dense_search_keeps_exact_order_without_range_reads() -> Result<()> {
    let mut f = Fixture::new(1024)?;
    let mut h = f.add_space(None, 1.)?;
    f.put(&h.seg_key, &f.bytes).await?;
    let q = axis(f.dim, 0, 1.);
    h.block_cache = None;
    let (oracle, stats) = h
        .search_dense_slots_async(&q, &q, DistanceMetric::Cosine, N, true, false, |_| true)
        .await?;
    assert!(stats.exact_reranked > 0);
    h.block_cache = Some(f.cache.clone());
    for cold in [true, false] {
        let before = f.store.metrics().range_gets;
        let (hits, _) = h
            .search_dense_slots_async(&q, &q, DistanceMetric::Cosine, N, true, false, |_| true)
            .await?;
        assert_eq!(hits, oracle);
        assert_eq!(f.store.metrics().range_gets > before, cold);
    }
    Ok(())
}

#[tokio::test]
async fn sparse_prefix_is_checked_and_never_served_as_a_full_leaf() -> Result<()> {
    // One real 4-bit leaf. Use physical slots from its header so that the
    // fixture makes no assumption about the builder's within-leaf ordering.
    let f = Fixture::new(768)?;
    let count = 96;
    let records: Vec<_> = (0..count)
        .map(|i| VectorRecord {
            doc_id: i.to_string(),
            vector: axis(f.dim, i, 1.),
        })
        .collect();
    let file = f.dir.path().join(VEC_HEADER_CACHE_FILE);
    IvfRabitqVectorBackend::new_4bit().build(
        &records,
        f.dim,
        DistanceMetric::Cosine,
        &file,
        &BuildBudget::default(),
    )?;
    let index = fs::read(&file)?;
    let entry = KsegEntrySpec {
        name: VEC_ARTIFACT_FILE.to_owned(),
        offset: 0,
        encoding: EntryEncoding::Raw,
        raw_len: index.len() as u64,
        compressed_len: index.len() as u64,
        crc32: 0,
    };
    let mut reader = LazyRabitqHandle::open_from_cached_header_with_cache(
        f.dir.path().to_owned(),
        f.store.segment_key("sparse", "leaf"),
        f.store.clone(),
        Some(f.cache.clone()),
        entry,
        None,
        count,
        count,
        f.dim,
    )?;
    f.put(&reader.seg_key, &index).await?;
    let dir = reader.coarse.directory[0];
    let bytes = &index[dir.offset as usize..][..dir.byte_len as usize];
    let leaf = [RankedLeafPartition {
        leaf_id: 0,
        dir,
        c_base: 0.,
        q_res_norm: 1.,
    }];
    let row = |i: usize| u32::from_le_bytes(bytes.as_chunks::<4>().0[i]) as usize;
    let mut visible = RowBitset::empty(count);
    visible.set(row(15));
    let mut wrote = false;
    let cold = reader
        .sparse_batch(&leaf, &visible, 48, &mut wrote)
        .await?
        .ok_or_else(|| KallimaError::CorruptArtifact("expected a selective batch".into()))?;
    let prefix = &cold.blocks[0];
    assert_eq!(
        prefix.len(),
        count * 16 + 8 * reader.coarse.header.padded_dim
    );
    assert_eq!(&**prefix, &bytes[..prefix.len()]);
    let query = reader.coarse.prepare_query(&records[0].vector)?;
    let score = |input: &[u8], wanted: usize| {
        let mut out = Vec::new();
        reader.coarse.score_partition_prefix(
            input,
            count,
            &query,
            0.,
            1.,
            |s| s as usize == wanted,
            &mut out,
        )?;
        Ok::<_, KallimaError>(
            out.into_iter()
                .map(|c| (c.vec_slot, c.est_score.to_bits()))
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(score(prefix, row(15))?, score(bytes, row(15))?);
    assert!(score(prefix, row(16)).is_err());

    let gets = f.store.metrics().range_gets;
    assert!(reader
        .sparse_batch(&leaf, &visible, 48, &mut wrote)
        .await?
        .is_some());
    assert!(with_exec_context(
        ExecutionContext::background(Arc::new(SystemClock)),
        reader.sparse_batch(&leaf, &visible, 48, &mut wrote),
    )
    .await?
    .is_none());
    reader.block_cache = None;
    assert!(reader
        .sparse_batch(&leaf, &visible, 48, &mut wrote)
        .await?
        .is_some());
    assert_eq!(f.store.metrics().range_gets, gets);

    // Make an otherwise in-range map claim the next block is unnecessary.
    let slots = f
        .dir
        .path()
        .join(PARTITIONS_CACHE_DIR)
        .join("slot_locations.bin");
    let map = fs::read(&slots)?;
    fs::write(&slots, vec![0; map.len()])?;
    visible.clear(row(15));
    visible.set(row(16));
    assert!(reader
        .sparse_batch(&leaf, &visible, 48, &mut wrote)
        .await?
        .is_none());
    fs::write(&slots, map)?;
    let wider = reader
        .sparse_batch(&leaf, &visible, 48, &mut wrote)
        .await?
        .ok_or_else(|| KallimaError::CorruptArtifact("expected a selective batch".into()))?;
    assert_eq!(&*wider.blocks[0], bytes);
    assert_eq!(f.store.metrics().range_gets, gets + 1);
    let full = reader.fetch_partitions_batch(&leaf, &mut wrote).await?;
    assert_eq!(&*full[0], bytes);
    assert_eq!(f.store.metrics().range_gets, gets + 1);
    Ok(())
}

#[tokio::test]
async fn joined_leaf_reads_validate_before_publish_and_restore_logical_order() -> Result<()> {
    use crate::index::vector::ivf_rabitq::KrbqPartitionDirEntry;
    use crate::runtime::CancellationToken;
    let mut f = Fixture::new(32)?;
    f.store = Arc::new(StorageClient::from_config_with_io(
        &crate::StorageConfig::Memory,
        crate::config::IoConfig {
            s3_coalesce_ranges: true,
            max_parallel_ranges: 1,
            ..Default::default()
        },
    )?);
    let h = f.add_space(None, 1.)?;
    let wave = [1, 0].map(|id| RankedLeafPartition {
        leaf_id: id,
        dir: KrbqPartitionDirEntry {
            offset: (id * 140_000) as u64,
            byte_len: 130_000,
            count: 1,
        },
        c_base: 0.,
        q_res_norm: 0.,
    });
    let mut wrote = false;
    let mut blob = vec![0; 270_000];
    blob[140_000..].fill(1);
    f.put(&h.seg_key, &blob[..269_999]).await?;
    assert!(h.fetch_partitions_batch(&wave, &mut wrote).await.is_err());
    assert!(!wrote);
    let before = f.store.metrics();
    let token = CancellationToken::new();
    token.cancel();
    let ctx = ExecutionContext::builder(Arc::new(SystemClock))
        .cancel_token(token)
        .build();
    assert!(
        with_exec_context(ctx, h.fetch_partitions_batch(&wave, &mut wrote))
            .await
            .is_err()
    );
    assert_eq!(before.range_gets, f.store.metrics().range_gets);
    assert!(!wrote);

    f.put(&h.seg_key, &blob).await?;
    f.store.add_transient_failures(1);
    let retries = f.store.io_scheduler().retries();
    let leaves = h.fetch_partitions_batch(&wave, &mut wrote).await?;
    assert_eq!(f.store.io_scheduler().retries(), retries + 1);
    assert!(wrote);
    assert_eq!(&*leaves[0], &blob[140_000..]);
    assert_eq!(&*leaves[1], &blob[..130_000]);
    assert_eq!(
        f.store.metrics().bytes_downloaded,
        before.bytes_downloaded + 270_000
    );
    assert_eq!(f.store.metrics().range_gets, before.range_gets + 1);
    assert_eq!(h.fetch_partitions_batch(&wave, &mut wrote).await?, leaves);
    assert_eq!(f.store.metrics().range_gets, before.range_gets + 1);
    // Both unjoined responses are live until the whole wave is validated.
    let limited = f.add_space(Some("limited"), 1.)?;
    let mut object = vec![0; limited.vec_entry.offset as usize];
    object.extend_from_slice(&blob);
    f.put(&limited.seg_key, &object).await?;
    // Apply the read limit after the fixture's whole-object upload.
    let memory = MemoryManager::new(250_000);
    f.store.attach_runtime(
        memory.clone(),
        crate::observability::ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    // A 250 kB limit cannot hold both 130 kB spans, even if
    // they finish serially. No partial batch may be published.
    wrote = false;
    assert!(matches!(
        limited.fetch_partitions_batch(&wave, &mut wrote).await,
        Err(KallimaError::ResourceExhausted {
            pool: "inflight_io",
            ..
        })
    ));
    assert!(!wrote);
    assert_eq!(memory.used_bytes(), 0);
    // At 260 kB the two spans fit, but the 270 kB joined span does not.
    let memory = MemoryManager::new(260_000);
    f.store.attach_runtime(
        memory.clone(),
        crate::observability::ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    let low = f.store.metrics();
    assert_eq!(
        limited.fetch_partitions_batch(&wave, &mut wrote).await?,
        leaves
    );
    assert_eq!(f.store.metrics().range_gets, low.range_gets + 2);
    assert_eq!(
        f.store.metrics().bytes_downloaded,
        low.bytes_downloaded + 260_000
    );
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn fixed_prefix_reads_physical_neighbors_without_touching_the_suffix() -> Result<()> {
    use crate::config::{IoConfig, QueryGuardrailsConfig};
    use crate::index::vector::ivf_rabitq::KrbqPartitionDirEntry;
    use crate::runtime::{CancellationToken, QueryGuardrailTracker};

    const BYTES: usize = 20_000;
    let make_leaves = || {
        [2, 7, 0, 6, 5, 3, 8, 1, 4].map(|pos| RankedLeafPartition {
            // Deliberately make logical IDs different from physical ordinals.
            leaf_id: 8 - pos,
            dir: KrbqPartitionDirEntry {
                offset: (pos * BYTES) as u64,
                byte_len: BYTES as u32,
                count: 1,
            },
            c_base: pos as f32 / 9.,
            q_res_norm: (pos + 1) as f32,
        })
    };
    let ids = |leaves: &[RankedLeafPartition]| leaves.iter().map(|r| r.leaf_id).collect::<Vec<_>>();
    let mut f = Fixture::new(32)?;
    f.store = Arc::new(StorageClient::from_config_with_io(
        &crate::StorageConfig::Memory,
        IoConfig {
            s3_coalesce_ranges: true,
            ..Default::default()
        },
    )?);
    let h = f.add_space(None, 1.)?;
    let blob = (0..9)
        .flat_map(|i| std::iter::repeat_n(i, BYTES))
        .collect::<Vec<u8>>();
    f.put(&h.seg_key, &blob).await?;
    let logical = make_leaves();
    let mut leaves = logical;
    ranges::order_fixed_prefix(&f.store, &mut leaves, 7, 2);
    assert_eq!(ids(&leaves), [8, 6, 5, 3, 2, 1, 0, 7, 4]);
    for leaf in leaves {
        let original = logical.iter().find(|r| r.leaf_id == leaf.leaf_id).unwrap();
        assert_eq!(leaf.c_base, original.c_base);
        assert_eq!(leaf.q_res_norm, original.q_res_norm);
        assert_eq!(leaf.dir.offset, original.dir.offset);
    }
    let mut wrote = false;
    let before = f.store.metrics().range_gets;
    for wave in leaves[..7].chunks(2) {
        let blocks = h.fetch_partitions_batch(wave, &mut wrote).await?;
        for (block, leaf) in blocks.iter().zip(wave) {
            assert_eq!(block.len(), BYTES);
            assert!(block.iter().all(|&b| usize::from(b) == 8 - leaf.leaf_id));
        }
    }
    // The contiguous pair at positions 6 and 7 shares one GET.
    assert_eq!(f.store.metrics().range_gets - before, 6);
    for wave in leaves[..7].chunks(2) {
        h.fetch_partitions_batch(wave, &mut wrote).await?;
    }
    assert_eq!(f.store.metrics().range_gets - before, 6);
    let token = CancellationToken::new();
    token.cancel();
    let ctx = ExecutionContext::builder(Arc::new(SystemClock))
        .cancel_token(token)
        .build();
    assert!(
        with_exec_context(ctx, h.fetch_partitions_batch(&leaves[7..], &mut wrote))
            .await
            .is_err()
    );
    assert_eq!(f.store.metrics().range_gets - before, 6);
    h.fetch_partitions_batch(&leaves[7..], &mut wrote).await?;
    assert_eq!(f.store.metrics().range_gets - before, 8);

    for (mem, read) in [(1, 0), (0, 1)] {
        let tracker = QueryGuardrailTracker::new(
            QueryGuardrailsConfig {
                max_memory_per_query: mem,
                max_bytes_to_read: read,
                ..Default::default()
            },
            None,
        );
        let ctx = ExecutionContext::builder(Arc::new(SystemClock))
            .guardrails(Some(tracker))
            .build();
        let mut limited = logical;
        with_exec_context(ctx, async {
            ranges::order_fixed_prefix(&f.store, &mut limited, 7, 2);
        })
        .await;
        assert_eq!(ids(&limited), ids(&logical));
    }
    let custom = StorageClient::from_config_with_io(
        &crate::StorageConfig::Memory,
        IoConfig {
            s3_coalesce_ranges: true,
            range_coalesce_gap_bytes: 0,
            ..Default::default()
        },
    )?;
    let mut unchanged = logical;
    ranges::order_fixed_prefix(&custom, &mut unchanged, 7, 2);
    for n in [0, 2, 9, usize::MAX] {
        ranges::order_fixed_prefix(&f.store, &mut unchanged, n, 2);
    }
    assert_eq!(ids(&unchanged), ids(&logical));
    Ok(())
}
