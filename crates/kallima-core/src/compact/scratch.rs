//! Work owned by a synchronous builder may outlive its cancelled async waiter.
//! The last handle removes the private tree before returning its reservation.
use super::*;
use crate::cache::DiskReservation;
use crate::storage::manifest::NavigationRef;
use std::sync::Mutex;

pub(super) struct ScopedBuildDir {
    pub path: PathBuf,
    usage: Mutex<(DiskReservation, u64)>,
}

impl ScopedBuildDir {
    pub fn create(cache: &NamespaceCacheManager) -> Result<Self> {
        let mut permit = cache.reserve_temp(0)?;
        let path = permit.temp_dir()?.to_owned();
        Ok(Self {
            path,
            usage: Mutex::new((permit, 0)),
        })
    }

    // Never hold a budget lock while doing file IO. The compactor writes the
    // contents of any one private directory from one worker at a time.
    pub fn extend(&self, bytes: u64) -> Result<()> {
        let mut usage = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        let next = usage
            .1
            .checked_add(bytes)
            .ok_or(KallimaError::ResourceExhausted {
                pool: "compaction_backend_disk",
                requested: bytes,
                available: u64::MAX - usage.1,
            })?;
        usage.0.grow_to(next)?;
        usage.1 = next;
        Ok(())
    }

    // The bundle occupies its own private directory. Reserve through the
    // final trailer before emitting any optional bytes. Do not advance the
    // metered writer's position: a buffered partial page may still be pending.
    fn reserve_to(&self, total: u64) -> Result<()> {
        let mut usage = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        usage.0.grow_to(total)
    }

    pub fn admit_navigation(
        &self,
        original: u64,
        payloads: Vec<Bytes>,
        hints: &mut Vec<NavigationRef>,
    ) -> Result<Vec<Bytes>> {
        if payloads.is_empty() {
            return Ok(payloads);
        }
        let total = payloads.iter().try_fold(original, |sum, payload| {
            sum.checked_add(payload.len() as u64)
        });
        if let Some(total) = total {
            match self.reserve_to(total) {
                Ok(()) => return Ok(payloads),
                Err(KallimaError::ResourceExhausted {
                    pool: "disk_cache", ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        // Keep the original immutable output when only the directory
        // exceeds quota. Mandatory bytes still must pass normal admission.
        hints.clear();
        self.reserve_to(original)?;
        Ok(Vec::new())
    }

    // Reuse already admitted space across sequential stages. Never silently
    // account for an oversized path-only backend artifact after the fact.
    pub fn checkpoint(&self) -> Result<u64> {
        let actual = size(&self.path)?;
        let mut usage = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        if actual > usage.1 {
            return Err(KallimaError::ResourceExhausted {
                pool: "compaction_backend_disk",
                requested: actual,
                available: usage.1,
            });
        }
        usage.1 = actual;
        Ok(actual)
    }

    // The bundle already paid for every encoded write. Plan the separate
    // warm copy from the actual footer, including generated cache metadata.
    pub fn finish_bundle(path: &Path, expected: u64) -> Result<u64> {
        let file = File::open(path)?;
        if file.metadata()?.len() != expected {
            return Err(KallimaError::CorruptArtifact(
                "packed segment size mismatch".into(),
            ));
        }
        Ok(KsegUnpackPlan::new(file, u64::MAX)?.expanded_len())
    }

    pub fn kdvc(&self, docs: usize, count: usize, dim: usize) -> Result<()> {
        let values = (count as u64).saturating_mul(dim as u64);
        self.extend(
            (DOCS_VEC_HEADER_SIZE as u64)
                .saturating_add((docs as u64).saturating_add(values).saturating_mul(4)),
        )
    }

    // The current index SPI accepts output paths, not metered writers.
    // Estimates include the staging index and packaging or spill files;
    // success is checked again against the directory after each backend.
    pub fn ft_budget(&self, docs: &[Document]) -> u64 {
        let heap = docs
            .iter()
            .map(crate::cache::delta::estimate_document_heap_bytes)
            .fold(0usize, usize::saturating_add) as u64;
        (96u64 << 10).saturating_add(heap.saturating_mul(4))
    }

    pub fn vector_budget(path: &Path, count: usize, ids: u64) -> Result<u64> {
        Ok(fs::metadata(path)?
            .len()
            .saturating_mul(2)
            .saturating_add(ids.saturating_mul(2))
            .saturating_add(256 * count as u64)
            .saturating_add(16 << 10))
    }

    #[cfg(test)]
    pub fn test(root: &Path, limit: u64) -> Result<(Self, NamespaceCacheManager)> {
        let cache = NamespaceCacheManager::new(
            crate::config::CacheConfig {
                dir: root.to_owned(),
                max_disk_bytes: limit,
                ..Default::default()
            },
            Arc::new(StorageClient::new(
                Arc::new(object_store::memory::InMemory::new()),
                None,
            )),
            Arc::new(crate::index::default_registry()),
            Arc::new(crate::clock::ManualClock::new(1)),
        )?;
        Ok((Self::create(&cache)?, cache))
    }
}

fn size(dir: &Path) -> Result<u64> {
    let mut total = 0u64;
    for item in fs::read_dir(dir)? {
        let entry = item?;
        let meta = entry.metadata()?;
        let len = if meta.is_file() {
            meta.len()
        } else if meta.is_dir() {
            size(&entry.path())?
        } else {
            return Err(KallimaError::CorruptArtifact(
                "unsupported staging file".into(),
            ));
        };
        total = total.saturating_add(len);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_retains_spill_and_quota_until_worker_exit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (scratch, cache) = ScopedBuildDir::test(dir.path(), 16)?;
        let owner = Arc::new(scratch);
        let file = owner.path.join("wal_vecs.bin");
        let mut spill = WalVectorSpill::create(file.clone(), &MemoryManager::new(256 << 10))?;
        spill.append(&[1.0; 5], &owner)?;
        let staged = spill.finish()?;
        let worker = owner.clone();
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|scope| -> Result<()> {
            let barrier = &gate;
            let running = scope.spawn(move || -> Result<()> {
                barrier.wait();
                barrier.wait();
                assert_eq!(fs::metadata(staged)?.len(), 20);
                assert_eq!(worker.checkpoint()?, 20);
                Ok(())
            });
            gate.wait();
            drop(owner);
            let exists = file.exists();
            let used = cache.metrics().disk_reserved_bytes;
            let failed = cache.reserve_temp(1).is_err();
            gate.wait();
            running.join().unwrap()?;
            assert!(exists && failed);
            assert_eq!(used, 20);
            Ok(())
        })?;
        assert!(!file.exists());
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        assert_eq!(cache.metrics().disk_peak_bytes, 20);
        Ok(())
    }

    #[test]
    fn stage_allowance_is_reused_after_checkpoint() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (scratch, cache) = ScopedBuildDir::test(dir.path(), 32)?;
        let file = scratch.path.join("ft.idx");
        scratch.extend(32)?;
        fs::write(&file, [0; 12])?;
        assert_eq!(scratch.checkpoint()?, 12);
        assert!(scratch.extend(29).is_err());
        scratch.extend(28)?;
        assert_eq!(cache.metrics().disk_reserved_bytes, 40);
        drop(scratch);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn kcol_exact_quota_includes_header_once_and_rejects_before_extra_byte() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let docs = [Document {
            id: "a".into(),
            text: Some("hello world".repeat(512)),
            ..Default::default()
        }];
        let reference = dir.path().join("reference.kcol");
        let len = crate::storage::kcol::write_kcol(&docs, &reference)?;
        for short in [1, 0] {
            let root = tempfile::tempdir()?;
            let (stage, cache) = ScopedBuildDir::test(root.path(), len)?;
            let path = stage.path.join("docs.kcol");
            // Occupy the temporary headroom so exactly len - short is left.
            let used = len / 4 + short;
            stage.extend(used)?;
            let result = write_kcol_metered(&docs, &path, None, |n| stage.extend(n));
            if short != 0 {
                assert!(matches!(
                    result,
                    Err(KallimaError::ResourceExhausted { .. })
                ));
                assert!(fs::metadata(&path)?.len() < len);
            } else {
                assert_eq!(result?, len);
                assert_eq!(fs::read(&path)?, fs::read(&reference)?);
                assert_eq!(cache.metrics().disk_reserved_bytes, used + len);
            }
            drop(stage);
            assert!(!path.exists());
            assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        }
        Ok(())
    }

    #[test]
    fn edges_reject_before_creating_temporary_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (stage, cache) = ScopedBuildDir::test(dir.path(), 32)?;
        let path = stage.path.join("edges.kcol");
        assert!(matches!(
            write_edges_kcol_metered(&[], &["e".into()], &path, |n| stage.extend(n)),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(fs::read_dir(&stage.path)?.count(), 0);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn optional_navigation_reserves_the_exact_bundle_or_keeps_the_original() -> Result<()> {
        let input = tempfile::tempdir()?;
        let docs = input.path().join("docs.kcol");
        crate::storage::kcol::write_kcol(&[], &docs)?;
        let meta = SegmentMeta {
            schema_version: KSEG_SCHEMA_VERSION,
            seg_id: "host".into(),
            fulltext_engine: "test".into(),
            vector_engine: "none".into(),
            tokenizer_id: "default".into(),
            doc_count: 0,
            vector_count: 0,
            vector_dim: None,
            named_vector_spaces: Default::default(),
            edge_count: 0,
            distance_metric: crate::types::DistanceMetric::Cosine,
            wal_seq: 1,
            built_at_ms: 0,
        };
        let reference = input.path().join("original.kseg");
        let base = pack_staged_segment(
            &meta,
            &docs,
            None,
            None,
            None,
            None,
            &Default::default(),
            &reference,
            |_| Ok(()),
        )?
        .size_bytes;
        // Cross the buffered writer boundary while the preceding data and
        // the mandatory footer can both fit in a single buffer.
        let payloads = [Bytes::from_static(b"KNAV"), Bytes::from(vec![3; 64 << 10])];
        let full = base + payloads.iter().map(|p| p.len() as u64).sum::<u64>();
        for available in [base - 1, base, full - 1, full] {
            let root = tempfile::tempdir()?;
            let (bundle, cache) = ScopedBuildDir::test(root.path(), full)?;
            let used = full + full / 4 - available;
            let other = cache.reserve_temp(used)?;
            let path = bundle.path.join("host.kseg");
            let mut hints = Vec::new();
            let result = pack_staged_segment_with_extension(
                &meta,
                &docs,
                None,
                None,
                None,
                None,
                &Default::default(),
                &path,
                |n| bundle.extend(n),
                |_, mut offset, original| {
                    assert_eq!(original, base);
                    for (i, bytes) in payloads.iter().enumerate() {
                        let len = bytes.len() as u64;
                        hints.push(NavigationRef {
                            epoch: 1,
                            host: 1,
                            space: (i == 1).then(|| "title".to_owned()),
                            offset,
                            len,
                            crc32: crc32fast::hash(bytes),
                        });
                        offset += len;
                    }
                    bundle.admit_navigation(original, payloads.to_vec(), &mut hints)
                },
            );
            if available < base {
                assert!(matches!(
                    result,
                    Err(KallimaError::ResourceExhausted {
                        pool: "disk_cache",
                        ..
                    })
                ));
                assert!(hints.is_empty());
            } else {
                let expected = if available == full { full } else { base };
                assert_eq!(result?.size_bytes, expected);
                assert_eq!(bundle.checkpoint()?, expected);
                assert_eq!(cache.metrics().disk_reserved_bytes, used + expected);
                if available == full {
                    assert_eq!(hints.len(), 2);
                } else {
                    assert!(hints.is_empty());
                    assert_eq!(fs::read(&path)?, fs::read(&reference)?);
                }
            }
            drop(bundle);
            drop(other);
            assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        }
        Ok(())
    }

    #[test]
    fn zstd_and_tar_streams_cannot_grow_past_budget_and_warm_size_is_exact() -> Result<()> {
        use crate::storage::kseg::{pack_kseg_from_staged_files, unpack_kseg_file_atomic};
        let dir = tempfile::tempdir()?;
        let docs = dir.path().join("docs.kcol");
        crate::storage::kcol::write_kcol(&[], &docs)?;
        let index = dir.path().join("index");
        fs::create_dir(&index)?;
        let file = index.join("x".repeat(128));
        let mut seed = 17u32;
        let bytes: Vec<u8> = (0..(512 << 10))
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect();
        fs::write(&file, bytes)?;
        let meta = SegmentMeta {
            schema_version: KSEG_SCHEMA_VERSION,
            seg_id: "segment".into(),
            fulltext_engine: "test".into(),
            vector_engine: "none".into(),
            tokenizer_id: "default".into(),
            doc_count: 0,
            vector_count: 0,
            vector_dim: None,
            named_vector_spaces: Default::default(),
            edge_count: 0,
            distance_metric: crate::types::DistanceMetric::Cosine,
            wal_seq: 1,
            built_at_ms: 0,
        };
        for artifact in [&file, &index] {
            let reference = dir.path().join("reference.kseg");
            let len =
                pack_kseg_from_staged_files(&meta, &docs, Some(artifact), None, None, &reference)?;
            assert!(len > 256 << 10);
            for available in [128 << 10, len - 1, len] {
                let root = tempfile::tempdir()?;
                let (stage, cache) = ScopedBuildDir::test(root.path(), len)?;
                let out = stage.path.join("segment.kseg");
                let used = len + len / 4 - available;
                stage.extend(used)?;
                let result = pack_staged_segment(
                    &meta,
                    &docs,
                    None,
                    Some(artifact),
                    None,
                    None,
                    &Default::default(),
                    &out,
                    |n| stage.extend(n),
                );
                if available < len {
                    assert!(matches!(
                        result,
                        Err(KallimaError::ResourceExhausted { .. })
                    ));
                    assert!(fs::metadata(&out)?.len() <= available);
                } else {
                    let packed = result?;
                    assert_eq!(packed.size_bytes, len);
                    assert_eq!(cache.metrics().disk_reserved_bytes, used + len);
                    assert_eq!(fs::read(&out)?, fs::read(&reference)?);
                    let warm = tempfile::tempdir()?;
                    let target = warm.path().join("unpacked");
                    let expanded = ScopedBuildDir::finish_bundle(&out, packed.size_bytes)?;
                    unpack_kseg_file_atomic(&out, &target)?;
                    assert_eq!(expanded, size(&target)?);
                }
                drop(stage);
                assert!(!out.exists());
                assert_eq!(cache.metrics().disk_reserved_bytes, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn rejected_wal_append_and_kdvc_do_not_write_or_leak() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (scratch, cache) = ScopedBuildDir::test(dir.path(), 32)?;
        let mut spill = WalVectorSpill::create(
            scratch.path.join("wal_vecs.bin"),
            &MemoryManager::new(256 << 10),
        )?;
        spill.append(&[1.0; 8], &scratch)?;
        assert!(matches!(
            spill.append(&[2.0; 3], &scratch),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(fs::metadata(spill.finish()?)?.len(), 32);
        assert!(scratch.kdvc(1, 1, 1).is_err());
        assert_eq!(cache.metrics().disk_reserved_bytes, 32);
        drop(scratch);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        Ok(())
    }
}
