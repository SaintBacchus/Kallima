//! S3 head discovery. Never combine an early manifest page with a later
//! WAL page: concurrent compaction could make both appear absent.
use super::{current_io_priority, generation_ns, NamespaceRemoteListing, ObjPath, StorageClient};
use crate::error::{KallimaError, Result};
use futures::TryStreamExt;
use object_store::list::{PaginatedListOptions, PaginatedListStore};
use object_store::ObjectMeta;
use std::collections::HashSet;
use std::sync::{atomic::Ordering, Arc, Mutex};

const LARGE_HEAD_KEYS: usize = 128;
const MAX_HINTS: usize = 4096;
// Once an offset no longer starts with zero, a new 13-digit key could
// compare below it. Fall back to scanning that log without a cursor.
const OFFSET_LIMIT: u64 = 100_000_000_000;

pub(super) struct S3Heads {
    client: Arc<dyn PaginatedListStore>,
    ordered: bool,
    // Bounded performance hints only. They never contain authoritative state.
    large: Mutex<HashSet<String>>,
}

impl S3Heads {
    pub(super) fn new(client: Arc<dyn PaginatedListStore>, ordered: bool) -> Self {
        Self {
            client,
            ordered,
            large: Mutex::default(),
        }
    }

    fn large(&self, ns: &str) -> bool {
        self.large
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(ns)
    }

    pub(super) async fn small_head(
        &self,
        store: &StorageClient,
        ns: &str,
        prefix: &str,
    ) -> Result<Option<Vec<ObjectMeta>>> {
        if self.large(ns) {
            return Ok(None);
        }
        store.lists.fetch_add(1, Ordering::Relaxed);
        let page = store
            .io
            .execute(current_io_priority(), || async {
                self.client
                    .list_paginated(
                        Some(prefix),
                        PaginatedListOptions {
                            // g/ is the first relevant subtree, before generation,
                            // incarnations/, manifests/, tombstone.json and wal/.
                            offset: self.ordered.then(|| format!("{prefix}g")),
                            max_keys: Some(LARGE_HEAD_KEYS),
                            ..Default::default()
                        },
                    )
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))
            })
            .await?;
        if page.page_token.is_none() {
            return Ok(Some(page.result.objects));
        }
        // Discard the truncated page. Resolve the active generation and
        // list only its logs instead of walking every segment directory.
        let mut hints = self.large.lock().unwrap_or_else(|e| e.into_inner());
        if hints.len() >= MAX_HINTS {
            hints.clear();
        }
        hints.insert(ns.to_owned());
        Ok(None)
    }
}

impl StorageClient {
    /// Read the tail including the caller's position, never infer existence
    /// from a cached counter. Fixed-width names are ordered only up to 12 digits.
    async fn positions(
        &self,
        prefix: ObjPath,
        offset: Option<ObjPath>,
        suffix: &str,
    ) -> Result<Vec<u64>> {
        let strip = format!("{prefix}/");
        self.lists.fetch_add(1, Ordering::Relaxed);
        self.io
            .execute(current_io_priority(), || async {
                let mut objects = match &offset {
                    Some(start) => self.store.list_with_offset(Some(&prefix), start),
                    None => self.store.list(Some(&prefix)),
                };
                let mut positions = Vec::new();
                while let Some(meta) = objects
                    .try_next()
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))?
                {
                    if let Some(n) = meta
                        .location
                        .as_ref()
                        .strip_prefix(&strip)
                        .and_then(|s| s.strip_suffix(suffix))
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        positions.push(n);
                    }
                }
                positions.sort_unstable();
                Ok(positions)
            })
            .await
    }

    async fn head_control(&self, ns: &str) -> Result<(Option<String>, bool)> {
        // With a delimiter, no segment, WAL or retired data subtrees are listed.
        let prefix = self.ns_prefix(ns);
        self.lists.fetch_add(1, Ordering::Relaxed);
        let control = self
            .io
            .execute(current_io_priority(), || async {
                self.store
                    .list_with_delimiter(Some(&prefix))
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))
            })
            .await?;
        if control
            .common_prefixes
            .contains(&prefix.child("incarnations"))
        {
            let fences = self
                .positions(prefix.child("incarnations"), None, "")
                .await?;
            let current = fences.last().ok_or_else(|| {
                KallimaError::PreconditionFailed(format!(
                    "cannot resolve retirement marker for {ns}"
                ))
            })?;
            let generation = format!("r-{current}");
            let physical = generation_ns(ns, Some(&generation));
            let deleted = self.exists(&self.tombstone_key(&physical)).await?;
            return Ok((Some(generation), deleted));
        }
        let deleted = control
            .objects
            .iter()
            .any(|m| m.location == self.tombstone_key(ns));
        let marker = prefix.child("generation");
        let generation = match control.objects.iter().find(|m| m.location == marker) {
            Some(meta) => Some(
                self.read_generation(ns, &marker, meta.e_tag.as_deref())
                    .await?,
            ),
            None => None,
        };
        Ok((generation, deleted))
    }

    /// Only hot refresh and post-append verification accept partial log tails.
    /// A new manifest can still require WALs before the old local cursor.
    pub(crate) async fn inspect_hot_namespace(
        &self,
        ns: &str,
        generation: Option<&str>,
        epoch: Option<u64>,
        seq: u64,
    ) -> Result<NamespaceRemoteListing> {
        if self.s3_heads.as_ref().is_some_and(|s| s.large(ns)) {
            self.large_head(ns, Some((generation, epoch, seq))).await
        } else {
            self.inspect_namespace(ns).await
        }
    }

    pub(super) async fn large_head(
        &self,
        ns: &str,
        cursor: Option<(Option<&str>, Option<u64>, u64)>,
    ) -> Result<NamespaceRemoteListing> {
        let (mut generation, mut deleted) = match cursor {
            Some((g, _, _)) => (g.map(str::to_owned), false),
            None => self.head_control(ns).await?,
        };
        for attempt in 0..3 {
            let physical = generation_ns(ns, generation.as_deref());
            let tail = cursor.filter(|_| attempt == 0);
            let wal_offset = tail
                .and_then(|(_, _, n)| (n < OFFSET_LIMIT).then_some(n))
                .and_then(|n| n.checked_sub(1))
                .map(|n| self.wal_key(&physical, n));
            let epoch = tail.and_then(|(_, e, _)| e);
            let manifest_offset = epoch
                .filter(|n| *n < OFFSET_LIMIT)
                .and_then(|n| n.checked_sub(1))
                .map(|n| self.manifest_epoch_key(&physical, n));
            // WAL first. If GC already removed a committed WAL, the subsequent
            // manifest read must see the compaction that covered it.
            let wal_seqs = self
                .positions(self.wal_prefix(&physical), wal_offset, ".wal")
                .await?;
            let (manifest_epochs, (observed, tombstone)) = tokio::try_join!(
                self.positions(self.manifests_prefix(&physical), manifest_offset, ".json"),
                self.head_control(ns),
            )?;
            let latest_manifest_epoch = manifest_epochs.last().copied();
            if generation == observed
                && deleted == tombstone
                && (tail.is_none() || latest_manifest_epoch == epoch)
            {
                return Ok(NamespaceRemoteListing {
                    generation,
                    has_tombstone: deleted,
                    latest_manifest_epoch,
                    manifest_epochs,
                    wal_seqs,
                });
            }
            // A change invalidates even a completely empty tail. Re-read all
            // positions from the newly observed prefix before using the result.
            generation = observed;
            deleted = tombstone;
        }
        Err(KallimaError::PreconditionFailed(format!(
            "namespace {ns} changed while listing its logs"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn s3_refresh_never_uses_a_partial_inventory_after_a_head_change() -> Result<()> {
        let store = StorageClient::new(Arc::new(InMemory::new()), Some("db".into()));
        let ns = "logs";
        let generation = store.ensure_generation(ns).await?;
        let initial = Some(generation.as_str());
        for i in 1..=4 {
            store
                .put_create(&store.wal_key(ns, i), Bytes::new())
                .await?;
        }
        store
            .put_create(&store.manifest_epoch_key(ns, 1), Bytes::new())
            .await?;
        for n in 0..LARGE_HEAD_KEYS {
            store
                .put_create(&store.segment_key(ns, &format!("old{n}")), Bytes::new())
                .await?;
        }
        let head = store.large_head(ns, None).await?;
        assert_eq!(head.generation.as_deref(), initial);
        assert_eq!(head.wal_seqs, [1, 2, 3, 4]);
        let tail = store.large_head(ns, Some((initial, Some(1), 3))).await?;
        assert_eq!(tail.wal_seqs, [3, 4]);
        assert_eq!(tail.latest_manifest_epoch, Some(1));

        // A metadata-only epoch leaves the earlier WALs live. Rehydrating
        // from the incremental tail here would lose two acknowledged writes.
        store
            .put_create(&store.manifest_epoch_key(ns, 2), Bytes::new())
            .await?;
        let changed = store.large_head(ns, Some((initial, Some(1), 3))).await?;
        assert_eq!(changed.latest_manifest_epoch, Some(2));
        assert_eq!(changed.wal_seqs, [1, 2, 3, 4]);
        store
            .put_create(&store.tombstone_key(ns), Bytes::new())
            .await?;
        assert!(
            store
                .large_head(ns, Some((initial, Some(2), 4)))
                .await?
                .has_tombstone
        );

        // Simulate a published fence with all the original keys still present.
        for n in 1..=2 {
            let mark = store.key(&format!("ns/{ns}/incarnations/{n:020}"));
            store.put_create(&mark, Bytes::new()).await?;
            let generation = format!("r-{n}");
            let physical = generation_ns(ns, Some(&generation));
            store
                .put_create(&store.wal_key(&physical, 1), Bytes::new())
                .await?;
            let prior = if n == 1 { initial } else { Some("r-1") };
            let fresh = store.large_head(ns, Some((prior, None, 1))).await?;
            assert_eq!(fresh.generation.as_deref(), Some(generation.as_str()));
            assert_eq!(fresh.wal_seqs, [1]);
            assert!(!fresh.has_tombstone);
            assert!(store.head_control(ns).await?.0 == Some(generation));
        }
        let inventory = store.list_generation_objects(ns).await?;
        assert_eq!(inventory.objects.len(), 1);
        assert!(inventory.retired.len() >= LARGE_HEAD_KEYS);
        Ok(())
    }
}
