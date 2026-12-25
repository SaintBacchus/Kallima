//! Object identities for opt-in routed journal validation. Tags are opaque
//! validators, never content checksums or substitutes for a first full read.
use super::{current_io_priority, data_generation, KallimaError, ObjPath, Result, StorageClient};
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::ObjectMeta;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ValidationTag {
    size: u64,
    etag: String,
}

impl ValidationTag {
    fn from_meta(meta: &ObjectMeta) -> Option<Self> {
        // Some S3 implementations omit the HTTP quotes in the XML listing.
        let tag = meta.e_tag.as_deref()?;
        let tag = match tag.strip_prefix('"') {
            Some(inner) => inner.strip_suffix('"')?,
            None => tag,
        };
        if tag.is_empty()
            || tag.len() > 256
            || tag == "*"
            || tag.starts_with("W/")
            || tag.starts_with("w/")
            || !tag.bytes().all(|b| b.is_ascii_graphic() && b != b'"')
        {
            return None;
        }
        Some(Self {
            size: meta.size,
            etag: tag.to_owned(),
        })
    }
}

fn journal_prefix(root: &ObjPath, path: &ObjPath) -> Option<ObjPath> {
    let below = path
        .as_ref()
        .strip_prefix(root.as_ref())?
        .strip_prefix('/')?;
    let (_, rel) = below.split_once('/')?;
    let (_, data) = data_generation(rel)?;
    let (kind, rest) = data.split_once('/')?;
    match kind {
        "runs" if rest.ends_with(".krun") && !rest.contains('/') => {}
        "streams" => {
            let (partition, name) = rest.split_once('/')?;
            if partition.parse::<u64>().ok()? == 0 || name.contains('/') || !name.ends_with(".wal")
            {
                return None;
            }
        }
        _ => return None,
    }
    let ns = path.as_ref().strip_suffix(data)?;
    ObjPath::parse(format!("{ns}{kind}")).ok()
}

impl StorageClient {
    fn supports_tags(&self) -> bool {
        // Byte identity cannot establish continued authorization to decrypt.
        if self.key_provider().is_some() {
            return false;
        }
        // The test backend assigns a new tag on every PUT. Production uses
        // only the explicit S3 client, never an arbitrary ObjectStore or the
        // inode/mtime-derived LocalFileSystem ETag.
        #[cfg(test)]
        if self.store.to_string() == "InMemory" {
            return true;
        }
        self.s3_heads.is_some()
    }

    pub(crate) async fn get_tagged(
        &self,
        path: &ObjPath,
    ) -> Result<Option<(Bytes, Option<ValidationTag>)>> {
        let enabled = self.supports_tags();
        self.get_with_meta(path, |meta| {
            if enabled && &meta.location == path {
                ValidationTag::from_meta(meta)
            } else {
                None
            }
        })
        .await
    }

    /// Stream S3 pages for just the active data prefixes. As with log head
    /// discovery, count one logical LIST per prefix. Retain only requested
    /// keys and discard partial evidence if the scheduler retries the stream.
    pub(crate) async fn validation_tags(
        &self,
        paths: &BTreeSet<ObjPath>,
    ) -> Result<BTreeMap<ObjPath, ValidationTag>> {
        let mut tags = BTreeMap::new();
        if paths.is_empty() || !self.supports_tags() {
            return Ok(tags);
        }
        let root = self.key("ns");
        let prefixes: BTreeSet<_> = paths
            .iter()
            .filter_map(|p| journal_prefix(&root, p))
            .collect();
        for prefix in prefixes {
            self.shared.lists.fetch_add(1, Ordering::Relaxed);
            let fresh = self
                .io
                .execute(current_io_priority(), || async {
                    let mut matches = BTreeMap::new();
                    let mut stream = self.store.list(Some(&prefix));
                    while let Some(meta) = stream
                        .try_next()
                        .await
                        .map_err(|e| KallimaError::Storage(e.to_string()))?
                    {
                        if paths.contains(&meta.location)
                            && journal_prefix(&root, &meta.location).as_ref() == Some(&prefix)
                        {
                            let tag = ValidationTag::from_meta(&meta);
                            // A key seen twice during pagination is ambiguous.
                            matches
                                .entry(meta.location)
                                .and_modify(|v| *v = None)
                                .or_insert(tag);
                        }
                    }
                    Ok(matches)
                })
                .await?;
            tags.extend(fresh.into_iter().filter_map(|(p, t)| t.map(|t| (p, t))));
        }
        Ok(tags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::InMemoryKeyProvider;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn physical_prefixes_and_same_size_replacements() -> Result<()> {
        let store = StorageClient::new(Arc::new(InMemory::new()), Some("db".into()));
        let wal = store.key("ns/log/g/00000000000000000002/streams/42/current.wal");
        let run = store.key("ns/log/g/00000000000000000002/runs/base.krun");
        let stale = store.key("ns/log/streams/42/current.wal");
        let unrelated = store.key("ns/log/g/00000000000000000002/runs/other.krun");
        for path in [&wal, &run, &stale, &unrelated] {
            store.put_create(path, Bytes::from_static(b"old")).await?;
        }
        let paths = BTreeSet::from([wal.clone(), run.clone()]);
        let before = store.metrics();
        let tags = store.validation_tags(&paths).await?;
        assert_eq!(store.metrics().lists - before.lists, 2);
        assert_eq!(tags.len(), 2);
        for p in &paths {
            assert_eq!(
                store.get_tagged(p).await?,
                Some((Bytes::from_static(b"old"), Some(tags[p].clone())))
            );
        }
        let mut meta = store
            .store
            .head(&wal)
            .await
            .map_err(|e| KallimaError::Storage(e.to_string()))?;
        for value in [
            None,
            Some(""),
            Some("\"\""),
            Some("W/\"weak\""),
            Some("*"),
            Some(" bad"),
        ] {
            meta.e_tag = value.map(str::to_owned);
            assert!(ValidationTag::from_meta(&meta).is_none());
        }
        store.delete_key(&wal).await?;
        assert!(!store.validation_tags(&paths).await?.contains_key(&wal));
        store.put_create(&wal, Bytes::from_static(b"new")).await?;
        let current = store.validation_tags(&paths).await?;
        assert_ne!(current[&wal], tags[&wal]);
        assert_eq!(current[&run], tags[&run]);
        Ok(())
    }

    #[tokio::test]
    async fn encrypted_get_preserves_accounting_without_authorizing_reuse() -> Result<()> {
        let store = StorageClient::new(Arc::new(InMemory::new()), None).with_key_provider(
            Arc::new(InMemoryKeyProvider::from_master_key("test", [7; 32])),
        );
        let p = store.key("ns/log/streams/1/current.wal");
        let body = Bytes::from_static(b"content");
        store.put_create(&p, body.clone()).await?;
        let before = store.metrics();
        assert_eq!(store.get_tagged(&p).await?, Some((body.clone(), None)));
        assert!(store
            .validation_tags(&BTreeSet::from([p]))
            .await?
            .is_empty());
        let after = store.metrics();
        assert_eq!(after.gets - before.gets, 1);
        assert!(after.bytes_downloaded - before.bytes_downloaded > body.len() as u64);
        assert_eq!(after.lists, before.lists);
        Ok(())
    }
}
