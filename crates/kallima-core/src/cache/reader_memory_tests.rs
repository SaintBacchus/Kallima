use super::*;
use crate::clock::ManualClock;
use crate::index::default_registry;
use crate::storage::kcol::{mapped_bytes, write_kcol, KcolReader};
use crate::storage::kseg::write_docs_vec_bin_streaming;
use std::borrow::Cow;

#[test]
fn sorted_ids_avoid_hash_heap_but_legacy_order_and_duplicate_winners_survive() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join(DOCS_KCOL_FILE);
    let mut docs: Vec<_> = (0..4096)
        .map(|i| Document {
            id: format!("id-{i:05}"),
            ..Document::default()
        })
        .collect();
    write_kcol(&docs, &path)?;
    let memory = MemoryManager::new(4 << 20);
    let open =
        || KcolReader::open_accounted(&path, true, None, &memory, MemoryPoolKind::HotReaders);
    let reader = open()?;
    let sorted = memory.used_bytes();
    assert_eq!(sorted, reader.reserved_bytes());
    assert!(sorted >= mapped_bytes(fs::metadata(&path)?.len()));
    assert_eq!(reader.get_idx("id-04095"), Some(4095));
    assert_eq!(reader.iter_ids().count(), docs.len());
    drop(reader);
    assert_eq!(memory.used_bytes(), 0);

    docs.swap(0, 4095);
    docs[1].id = docs[0].id.clone();
    write_kcol(&docs, &path)?;
    // Only the fallback lookup table cannot fit. Mapping and footer admission
    // have already succeeded and must both roll back on rejection.
    let other = memory.try_reserve(
        MemoryPoolKind::InflightIo,
        memory.available_bytes() - sorted - 4096,
    )?;
    assert!(matches!(
        open(),
        Err(KallimaError::ResourceExhausted {
            pool: "hot_readers",
            ..
        })
    ));
    assert_eq!(memory.used_bytes(), other.bytes());
    drop(other);
    let reader = open()?;
    assert!(memory.used_bytes() > sorted + 4096 * 32);
    assert_eq!(reader.get_idx("id-04095"), Some(1));
    assert_eq!(reader.get_idx("id-00000"), Some(4095));
    assert_eq!(reader.iter_ids().count(), docs.len() - 1);
    drop(reader);
    assert_eq!(memory.used_bytes(), 0);
    assert!(memory.stats().peak_bytes <= memory.budget_bytes());
    Ok(())
}

#[test]
fn compaction_body_only_skips_existing_primary_and_named_sidecars() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let doc = Document {
        id: "a".into(),
        ..Document::default()
    };
    write_kcol(&[doc], &root.join(DOCS_KCOL_FILE))?;
    for name in [DOCS_VEC_FILE, "docs_vec.title.bin"] {
        assert!(write_docs_vec_bin_streaming(
            1,
            4096,
            &[0],
            [Ok(Cow::Owned(vec![0; 16384]))],
            &root.join(name)
        )?);
    }
    let memory = MemoryManager::new(1 << 20);
    let body = MmapDocStore::open_for_compaction(root, &memory)?;
    assert!(!body.has_lossless_vectors() && !body.has_named_lossless_vectors("title"));
    assert_eq!(
        memory.pool_bytes(MemoryPoolKind::CompactionSpill),
        body.reserved_bytes()
    );
    let live = MmapDocStore::open_tracked(root, &memory, None)?;
    let vector_bytes = mapped_bytes(fs::metadata(root.join(DOCS_VEC_FILE))?.len()) * 2;
    assert_eq!(live.reserved_bytes(), body.reserved_bytes() + vector_bytes);
    assert_eq!(
        memory.pool_bytes(MemoryPoolKind::HotReaders),
        live.reserved_bytes()
    );
    drop((body, live));
    assert_eq!(memory.used_bytes(), 0);
    memory.inject_oom_after(2);
    assert!(matches!(
        MmapDocStore::open_tracked(root, &memory, None),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[tokio::test]
async fn reader_charges_survive_shared_views_failed_upgrades_and_eviction() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let ns = "golden_krbq_v1";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/krbq_v1/ns")
        .join(ns);
    let store = Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?);
    let bytes = fs::read(root.join("manifests/000000000001.json"))?;
    let manifest = crate::storage::manifest::decode_manifest(&bytes, ns, 1)?;
    let id = &manifest.segments[0].seg_id;
    store
        .put_create(
            &store.segment_key(ns, id),
            fs::read(root.join(format!("segments/{id}.kseg")))?.into(),
        )
        .await?;
    store
        .put_create(&store.manifest_epoch_key(ns, 1), bytes.into())
        .await?;
    let cache = NamespaceCacheManager::new(
        CacheConfig {
            dir: tmp.path().to_owned(),
            ..Default::default()
        },
        store,
        Arc::new(default_registry()),
        Arc::new(ManualClock::new(1)),
    )?;
    let charged = || cache.memory.pool_bytes(MemoryPoolKind::HotReaders);
    let (live, _) = cache
        .get_or_hydrate_with(ns, false, SegmentNeeds::DOCS_ONLY)
        .await?
        .ok_or_else(|| KallimaError::CorruptArtifact("missing golden manifest".into()))?;
    let current = || {
        live.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .segments[0]
            .reader
            .clone()
    };
    let old = current();
    let before = charged();
    let (snapshot, _) = cache
        .get_or_open_snapshot(ns, manifest, SegmentNeeds::DOCS_ONLY)
        .await?;
    assert!(Arc::ptr_eq(
        &old,
        &snapshot.segments.read().unwrap_or_else(|e| e.into_inner())[0].reader
    ));
    assert_eq!(charged(), before + snapshot._mem_res.bytes());
    assert_eq!(cache.evict_bytes(u64::MAX), 0);
    let snapshot_only = snapshot._mem_res.bytes();
    drop(snapshot);
    assert_eq!(cache.evict_bytes(u64::MAX), snapshot_only);
    assert_eq!(charged(), before);

    // Pre-stage the artifact to make this a reader admission failure only.
    let seg_ref = live
        .state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .manifest
        .segments[0]
        .clone();
    cache
        .materialize_segment_components(ns, &seg_ref, SegmentNeeds::VECTOR_QUANTIZED)
        .await?;
    let hold = cache
        .memory
        .try_reserve(MemoryPoolKind::InflightIo, cache.memory.available_bytes())?;
    assert!(matches!(
        cache
            .upgrade_handle_segments(&live, &SegmentNeeds::VECTOR_QUANTIZED)
            .await,
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert!(Arc::ptr_eq(&old, &current()));
    assert_eq!(charged(), before);
    drop(hold);
    cache
        .upgrade_handle_segments(&live, &SegmentNeeds::VECTOR_QUANTIZED)
        .await?;
    let new = current();
    assert!(!Arc::ptr_eq(&new, &old) && new.vec_reader.is_some());
    // The golden segment fits in the small-object path, so its point reader
    // already has a complete KDVC. Hold both readers across the upgrade.
    let shared = if cfg!(unix) {
        assert_eq!(
            old.docs.raw_vector_bytes_by_idx(0).unwrap().as_ptr(),
            new.docs.raw_vector_bytes_by_idx(0).unwrap().as_ptr()
        );
        mapped_bytes(fs::metadata(old.seg_dir.join(DOCS_VEC_FILE))?.len())
    } else {
        0
    };
    assert_eq!(charged(), before + new.docs.reserved_bytes());
    let live_only = live
        .state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .hot_res
        .bytes();
    drop(live);
    assert_eq!(cache.evict_bytes(u64::MAX), live_only);
    assert_eq!(
        charged(),
        old.docs.reserved_bytes() + new.docs.reserved_bytes() + shared
    );
    drop(old);
    assert_eq!(charged(), new.docs.reserved_bytes());
    drop(new);
    assert_eq!(charged(), 0);
    assert!(cache.memory.stats().peak_bytes <= cache.memory.budget_bytes());
    Ok(())
}

#[cfg(unix)]
#[test]
fn tight_upgrade_shares_primary_and_named_kdvc_until_the_last_view() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let primary = dir.join(DOCS_VEC_FILE);
    let named = dir.join("docs_vec.title.bin");
    let doc = Document {
        id: "a".into(),
        ..Document::default()
    };
    write_kcol(&[doc], &dir.join(DOCS_KCOL_FILE))?;
    let write = |path: &Path, byte: u8| -> Result<()> {
        assert!(write_docs_vec_bin_streaming(
            1,
            4096,
            &[0],
            [Ok(Cow::Owned(vec![byte; 16384]))],
            path,
        )?);
        Ok(())
    };
    write(&primary, 1)?;
    write(&named, 2)?;
    let size = mapped_bytes(fs::metadata(&primary)?.len());
    let memory = MemoryManager::new(1 << 20);
    let open = |previous: Option<&MmapDocStore>| MmapDocStore::open_tracked(dir, &memory, previous);
    let old = open(None)?;
    let first = memory.used_bytes();
    let body = first - 2 * size;
    // Leave room for a second KCOL reader, but not duplicate KDVC mappings.
    // The old reader must remain usable after a failed attempt.
    let hold = memory.try_reserve(MemoryPoolKind::InflightIo, memory.available_bytes() - body)?;
    assert!(matches!(
        open(None),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(memory.used_bytes(), first + hold.bytes());
    assert_eq!(old.raw_vector_bytes_by_idx(0).unwrap()[0], 1);
    let next = open(Some(&old))?;
    assert_eq!(memory.used_bytes(), first + body + hold.bytes());
    assert_eq!(old.reserved_bytes(), body);
    assert_eq!(next.reserved_bytes(), body);
    assert_eq!(
        old.raw_vector_bytes_by_idx(0).unwrap().as_ptr(),
        next.raw_vector_bytes_by_idx(0).unwrap().as_ptr()
    );
    assert_eq!(
        old.raw_named_vector_bytes_by_idx("title", 0)
            .unwrap()
            .as_ptr(),
        next.raw_named_vector_bytes_by_idx("title", 0)
            .unwrap()
            .as_ptr()
    );
    drop((old, hold));
    assert_eq!(memory.used_bytes(), first);
    assert_eq!(next.reserved_bytes(), first);

    // A separate engine using the same cache directory has its own budget.
    let other = MemoryManager::new(1 << 20);
    let independent = MmapDocStore::open_tracked(dir, &other, Some(&next))?;
    assert_eq!(other.used_bytes(), first);
    drop(independent);
    assert_eq!(other.used_bytes(), 0);

    // Same-size atomic repair: the old mapping is still valid, but the
    // replacement must receive its own charge and expose the new bytes.
    let fresh = dir.join("repair");
    write(&fresh, 3)?;
    fs::rename(fresh, &primary)?;
    let repaired = open(Some(&next))?;
    assert_eq!(next.raw_vector_bytes_by_idx(0).unwrap()[0], 1);
    assert_eq!(repaired.raw_vector_bytes_by_idx(0).unwrap()[0], 3);
    assert_eq!(memory.used_bytes(), first + body + size);
    drop(repaired);
    assert_eq!(memory.used_bytes(), first);
    drop(next);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}
