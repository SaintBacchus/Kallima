//! Optional exact-row admission. Each file belongs to one physical segment
//! and is evictable by the namespace disk LRU even while the reader is hot.
use super::{BlockCacheKey, BlockWrite, LazyRabitqHandle};
use crate::config::{EngineConfig, RerankDiskCache, StorageConfig};
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Read;
use std::path::PathBuf;

pub(crate) const DIR: &str = "rerank_rows";

pub(crate) struct Policy {
    pub(super) repeated: bool,
    origin: u64,
    cap: u64,
}

impl Policy {
    pub(crate) fn for_store(cfg: &EngineConfig) -> Option<Self> {
        if cfg.rerank_disk_cache == RerankDiskCache::Off
            || cfg.cache.max_disk_bytes == 0
            || cfg.encryption.master_key_hex.is_some()
        {
            return None;
        }
        // Never include access credentials in a key. Only a configured store
        // can supply a stable identity across processes.
        let mut hash = DefaultHasher::new();
        match &cfg.storage {
            StorageConfig::S3 {
                bucket,
                region,
                endpoint,
                prefix,
                ..
            } => ("s3", bucket, region, endpoint, prefix).hash(&mut hash),
            StorageConfig::Oss {
                bucket,
                endpoint,
                prefix,
                ..
            } => ("oss", bucket, endpoint, prefix).hash(&mut hash),
            StorageConfig::Cos {
                bucket,
                endpoint,
                prefix,
                ..
            } => ("cos", bucket, endpoint, prefix).hash(&mut hash),
            StorageConfig::Local { .. } | StorageConfig::Memory => return None,
        }
        Some(Self {
            repeated: cfg.rerank_disk_cache == RerankDiskCache::Repeated,
            origin: hash.finish(),
            cap: cfg.cache.max_disk_bytes,
        })
    }

    fn file(&self, h: &LazyRabitqHandle, key: &BlockCacheKey) -> (PathBuf, u64) {
        let mut hash = DefaultHasher::new();
        self.origin.hash(&mut hash);
        key.hash(&mut hash);
        h.space.hash(&mut hash);
        h.docs_vec_entry.as_ref().map(|v| v.crc32).hash(&mut hash);
        let tag = hash.finish();
        (h.seg_dir.join(DIR).join(format!("{tag:016x}.row")), tag)
    }

    pub(super) fn load(
        &self,
        h: &LazyRabitqHandle,
        cache: &super::SegmentedBlockCache,
        key: &BlockCacheKey,
        size: usize,
    ) -> crate::error::Result<Option<bytes::Bytes>> {
        let (path, tag) = self.file(h, key);
        let lease = h.disk.as_ref().map(|d| d.lease_disk(&path));
        let Ok(mut file) = File::open(&path) else {
            return Ok(None);
        };
        let result =
            super::SegmentedBlockCache::read_block(Some(cache), key.clone(), false, size, |row| {
                let mut stored = [0; 8];
                let mut crc = [0; 4];
                file.metadata().map(|m| m.len()).ok() == Some(size as u64 + 12)
                    && file.read_exact(&mut stored).is_ok()
                    && stored == tag.to_le_bytes()
                    && file.read_exact(row).is_ok()
                    && file.read_exact(&mut crc).is_ok()
                    && u32::from_le_bytes(crc) == crc32fast::hash(row)
            })?;
        drop(file);
        if result.is_none() {
            if let Some(lease) = lease {
                lease.discard(&path);
            } else if h.disk.is_none() {
                let _ = fs::remove_file(&path);
            }
        } else if let Some(disk) = &h.disk {
            disk.touch(&path);
        }
        Ok(result)
    }

    pub(super) fn prepare(
        &self,
        h: &LazyRabitqHandle,
        key: &BlockCacheKey,
        size: usize,
    ) -> Option<RowWrite> {
        let total = (size as u64).checked_add(12)?;
        let (path, tag) = self.file(h, key);
        if total > self.cap || path.exists() {
            return None;
        }
        let write = BlockWrite::prepare(h.disk.as_ref(), path, total, false)?;
        Some(RowWrite { write, tag })
    }
}

pub(super) struct RowWrite {
    write: BlockWrite,
    tag: u64,
}

impl RowWrite {
    pub(super) fn save(self, h: &LazyRabitqHandle, row: &[u8]) -> bool {
        let mut bytes = Vec::with_capacity(row.len() + 12);
        bytes.extend(self.tag.to_le_bytes());
        bytes.extend(row);
        bytes.extend(crc32fast::hash(row).to_le_bytes());
        self.write.save(&h.storage, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::super::row_tests::Fixture;
    use super::*;
    use crate::cache::SegmentedBlockCache;
    use crate::error::Result;
    use crate::observability::lazy::LazyQueryTimer;
    use crate::runtime::MemoryManager;
    use crate::types::DistanceMetric;
    use std::sync::Arc;

    #[tokio::test]
    async fn managed_row_repairs_corruption_without_overriding_a_pin() -> Result<()> {
        use crate::cache::{LazyDiskTracker, NamespaceCacheManager};
        let mut fixture = Fixture::new(128)?;
        let mut h = fixture.add_space(None, 1.)?;
        fixture.put(&h.seg_key, &fixture.bytes).await?;
        let dir = tempfile::tempdir()?;
        let row = 128 * 4 + 12;
        let cache = NamespaceCacheManager::new(
            crate::config::CacheConfig {
                dir: dir.path().to_owned(),
                max_disk_bytes: row,
                ..Default::default()
            },
            h.storage.clone(),
            Arc::new(crate::index::default_registry()),
            Arc::new(crate::clock::ManualClock::new(1)),
        )?;
        h.seg_dir = cache.seg_cache_dir("books/g/1", "s");
        h.disk = Some(LazyDiskTracker::new(&cache.residency, "books"));
        let blocks = SegmentedBlockCache::with_row_policy(
            1 << 20,
            MemoryManager::new(8 << 20),
            Some(Policy {
                repeated: false,
                origin: 1,
                cap: row,
            }),
        );
        h.block_cache = Some(blocks.clone());
        let q = vec![1.; 128];
        let run = async |i: usize, wrote: &mut bool| {
            h.score_rows_timed(
                &[(i.to_string(), i)],
                &q,
                DistanceMetric::Cosine,
                false,
                &LazyQueryTimer::new(None),
                Some(wrote),
            )
            .await
        };
        let mut wrote = false;
        let expected = run(0, &mut wrote).await?;
        assert!(wrote);
        assert_eq!(cache.metrics().disk_cache_bytes, row);
        cache.pin_namespace("books")?;
        let path = cache.disk_blocks_snapshot().pop().unwrap().0;
        let original = fs::read(&path)?;
        let mut broken = original.clone();
        broken[8] ^= 1;
        fs::write(&path, broken)?;
        blocks.invalidate_prefix("");
        wrote = false;
        assert_eq!(run(0, &mut wrote).await?, expected);
        assert!(wrote);
        assert_eq!(fs::read(&path)?, original);
        wrote = false;
        assert_eq!(run(1, &mut wrote).await?.len(), 1);
        assert!(!wrote);
        assert_eq!(cache.metrics().disk_rejections, 1);
        assert_eq!(cache.metrics().disk_peak_bytes, row);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        assert_eq!(fs::read(path)?, original);
        Ok(())
    }

    #[tokio::test]
    async fn disk_rows_reopen_corrupt_and_repeat() -> Result<()> {
        for repeated in [false, true] {
            let mut f = Fixture::new(128)?;
            let mut h = f.add_space(None, 1.)?;
            f.put(&h.seg_key, &f.bytes).await?;
            let reset = |handle: &mut LazyRabitqHandle, origin| {
                handle.block_cache = Some(SegmentedBlockCache::with_row_policy(
                    1 << 20,
                    MemoryManager::new(8 << 20),
                    Some(Policy {
                        repeated,
                        origin,
                        cap: 1 << 20,
                    }),
                ));
            };
            let query = vec![1.; 128];
            let rows = [("0".to_string(), 0)];
            let run = async |h: &LazyRabitqHandle, w: &mut bool| {
                h.score_rows_timed(
                    &rows,
                    &query,
                    DistanceMetric::Cosine,
                    false,
                    &LazyQueryTimer::new(None),
                    Some(w),
                )
                .await
            };
            reset(&mut h, 1);
            let mut dirty = false;
            let expected = run(&h, &mut dirty).await?;
            assert_eq!(dirty, !repeated);
            assert_eq!(run(&h, &mut dirty).await?, expected);
            assert!(dirty);
            let before = h.storage.metrics().range_gets;
            reset(&mut h, 1);
            dirty = false;
            assert_eq!(run(&h, &mut dirty).await?, expected);
            assert_eq!(h.storage.metrics().range_gets, before);
            assert!(!dirty);
            let path = fs::read_dir(h.seg_dir.join(DIR))?.next().unwrap()?.path();
            let mut raw = fs::read(&path)?;
            raw[9] ^= 1;
            fs::write(&path, &raw)?;
            reset(&mut h, 1);
            assert_eq!(run(&h, &mut dirty).await?, expected);
            assert_eq!(h.storage.metrics().range_gets, before + 1);
            reset(&mut h, 2);
            assert_eq!(run(&h, &mut dirty).await?, expected);
            assert_eq!(h.storage.metrics().range_gets, before + 2);
        }
        Ok(())
    }
}
