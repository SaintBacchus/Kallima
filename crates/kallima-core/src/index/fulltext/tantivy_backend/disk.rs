//! Meter the same mmap-backed files used by the ordinary builder. Tantivy
//! copies Directory into worker and merge threads, so the budget must travel
//! with each directory and writer rather than the calling thread.
use super::*;
use std::fmt;
use std::io;
use tantivy::directory::{error::LockError, DirectoryLock, Lock, MmapDirectory};

#[derive(Clone)]
pub(super) struct BuildDirectory {
    inner: MmapDirectory,
    meter: DiskMeter,
}

impl fmt::Debug for BuildDirectory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildDirectory").finish_non_exhaustive()
    }
}

impl BuildDirectory {
    pub(super) fn create_index(
        path: &Path,
        schema: Schema,
        meter: &DiskMeter,
    ) -> tantivy::Result<Index> {
        let inner = MmapDirectory::open(path)?;
        if Index::exists(&inner)? {
            return Err(tantivy::TantivyError::IndexAlreadyExists);
        }
        Index::create(
            Self {
                inner,
                meter: meter.clone(),
            },
            schema,
            Default::default(),
        )
    }
}

impl<W: TerminatingWrite> TerminatingWrite for Metered<W> {
    fn terminate_ref(&mut self, token: AntiCallToken) -> io::Result<()> {
        self.inner.terminate_ref(token)
    }
}

impl Directory for BuildDirectory {
    fn get_file_handle(
        &self,
        path: &Path,
    ) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        self.inner.get_file_handle(path)
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        self.inner.delete(path)
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        self.inner.exists(path)
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        // ManagedDirectory strips this BufWriter and puts its own footer
        // encoder on the inner writer. Charge both payload and footer there.
        let inner = self
            .inner
            .open_write(path)?
            .into_inner()
            .map_err(|e| OpenWriteError::wrap_io_error(e.into_error(), path.to_owned()))?;
        Ok(BufWriter::new(Box::new(Metered {
            inner,
            meter: Some(self.meter.clone()),
        })))
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        self.inner.atomic_read(path)
    }

    fn atomic_write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        // The old file and the full replacement coexist until the rename.
        self.meter.charge(bytes.len())?;
        self.inner.atomic_write(path, bytes)
    }

    fn sync_directory(&self) -> io::Result<()> {
        self.inner.sync_directory()
    }

    fn watch(&self, callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        self.inner.watch(callback)
    }

    fn acquire_lock(&self, lock: &Lock) -> std::result::Result<DirectoryLock, LockError> {
        // MmapDirectory's lock files contain zero bytes.
        self.inner.acquire_lock(lock)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::NamespaceCacheManager;
    use crate::storage::StorageClient;
    use std::sync::Mutex;

    fn cache(root: &Path, limit: u64) -> Result<NamespaceCacheManager> {
        NamespaceCacheManager::new(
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
        )
    }

    fn budget(cache: &NamespaceCacheManager) -> Result<(PathBuf, BuildDiskBudget)> {
        let mut permit = cache.reserve_temp(0)?;
        let path = permit.temp_dir()?.to_owned();
        let ledger = Mutex::new((permit, 0u64));
        let reserve = Arc::new(move |n| -> Result<()> {
            let mut guard = ledger.lock().unwrap();
            let next = guard.1 + n;
            guard.0.grow_to(next)?;
            guard.1 = next;
            Ok(())
        });
        Ok((
            path,
            BuildDiskBudget {
                reserve,
                fallback_bytes: u64::MAX,
            },
        ))
    }

    #[test]
    fn atomic_replacement_preserves_old_metadata_and_failed_writer_cannot_retry_on_drop(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cache = cache(tmp.path(), 32)?;
        let other = cache.reserve_temp(20)?;
        let (path, disk) = budget(&cache)?;
        let dir = BuildDirectory {
            inner: MmapDirectory::open(&path).unwrap(),
            meter: DiskMeter::new(disk),
        };
        let meta = Path::new("meta.json");
        dir.atomic_write(meta, &[1; 10])?;
        let mut stream = dir.open_write(Path::new("s.term")).unwrap();
        stream.write_all(&[2; 5])?;
        stream.flush()?;
        assert!(dir.atomic_write(meta, &[3; 6]).is_err());
        assert_eq!(fs::read(path.join(meta))?, vec![1; 10]);
        drop(other);
        stream.write_all(&[4])?;
        assert!(stream.flush().is_err());
        drop(stream);
        assert_eq!(fs::metadata(path.join("s.term"))?.len(), 5);
        assert_eq!(cache.metrics().disk_reserved_bytes, 15);
        assert_eq!(cache.metrics().disk_peak_bytes, 35);
        assert!(matches!(
            dir.meter.finish(Ok(())),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        drop(dir);
        assert!(!path.exists());
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        Ok(())
    }

    fn wait_for_refund(cache: &NamespaceCacheManager) {
        // A native thread may still be releasing its last directory clone.
        let start = std::time::Instant::now();
        while cache.metrics().disk_reserved_bytes != 0 {
            assert!(start.elapsed() < std::time::Duration::from_secs(2));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn build(
        backend: &TantivyBackend,
        path: &Path,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        let doc = Document {
            id: "marker".into(),
            text: Some("orange".into()),
            ..Default::default()
        };
        backend.build_streaming_with_disk_budget(
            1,
            &mut std::iter::once(Ok(doc)),
            path,
            &BuildBudget::default(),
            DEFAULT_TOKENIZER_ID,
            disk,
        )
    }

    #[test]
    fn all_packagers_share_the_directory_ledger_and_preserve_search_results() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cache = cache(tmp.path(), 1 << 20)?;
        for packaging in [
            TantivyPackaging::SingleFileSplitV2,
            TantivyPackaging::SingleFileSplit,
            TantivyPackaging::TarZst,
        ] {
            let backend = TantivyBackend::new(packaging);
            let (dir, disk) = budget(&cache)?;
            let path = dir.join("ft.idx");
            let artifact = build(&backend, &path, disk.clone())?;
            assert_eq!(artifact.size_bytes, fs::metadata(&path)?.len());
            assert!(cache.metrics().disk_reserved_bytes > artifact.size_bytes);
            assert!(!path.with_extension("tantivy_build_tmp").exists());
            // Read-side TarZst extraction is outside the build reservation.
            let published = tmp.path().join(backend.engine_id());
            fs::copy(&path, &published)?;
            drop(disk);
            wait_for_refund(&cache);
            let hits = backend
                .open(&published)?
                .search_bm25("orange", None, 0, 1)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "marker");
        }
        Ok(())
    }

    #[test]
    fn split_v2_surfaces_quota_failure_at_worker_and_package_boundaries() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cache = cache(tmp.path(), 1 << 20)?;
        let backend = TantivyBackend::new(TantivyPackaging::SingleFileSplitV2);
        for deny_package in [false, true] {
            let (dir, disk) = budget(&cache)?;
            let output = dir.join("ft.idx");
            let path = output.clone();
            let caller = std::thread::current().id();
            let orig = disk.reserve.clone();
            let deny = BuildDiskBudget {
                reserve: Arc::new(move |n| {
                    let reject = if deny_package {
                        path.exists()
                    } else {
                        std::thread::current().id() != caller
                    };
                    orig(if reject { 2 << 20 } else { n })
                }),
                fallback_bytes: disk.fallback_bytes,
            };
            assert!(matches!(
                build(&backend, &output, deny),
                Err(KallimaError::ResourceExhausted { .. })
            ));
            assert!(!output.exists());
            assert!(!output.with_extension("tantivy_build_tmp").exists());
            drop(disk);
            wait_for_refund(&cache);
        }
        Ok(())
    }
}
