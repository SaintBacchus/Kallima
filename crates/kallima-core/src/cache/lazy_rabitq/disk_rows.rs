//! Optional exact-row admission. Each file belongs to one physical segment
//! and is evictable by the namespace disk LRU even while the reader is hot.
use super::{write_atomic_file, BlockCacheKey, LazyRabitqHandle};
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
        let Ok(mut file) = File::open(&path) else {
            return Ok(None);
        };
        super::SegmentedBlockCache::read_block(Some(cache), key.clone(), false, size, |row| {
            let mut stored = [0; 8];
            let mut crc = [0; 4];
            if file.metadata().map(|m| m.len()).ok() != Some(size as u64 + 12)
                || file.read_exact(&mut stored).is_err()
                || stored != tag.to_le_bytes()
                || file.read_exact(row).is_err()
                || file.read_exact(&mut crc).is_err()
                || u32::from_le_bytes(crc) != crc32fast::hash(row)
            {
                let _ = fs::remove_file(path);
                return false;
            }
            true
        })
    }

    pub(super) fn save(&self, h: &LazyRabitqHandle, key: &BlockCacheKey, row: &[u8]) -> bool {
        if row.len() as u64 + 12 > self.cap {
            return false;
        }
        let (path, tag) = self.file(h, key);
        if path.exists() {
            return false;
        }
        let mut bytes = Vec::with_capacity(row.len() + 12);
        bytes.extend(tag.to_le_bytes());
        bytes.extend(row);
        bytes.extend(crc32fast::hash(row).to_le_bytes());
        write_atomic_file(&h.storage, &path, &bytes).is_ok()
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
