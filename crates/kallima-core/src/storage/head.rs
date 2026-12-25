//! S3 head discovery. Never combine an early manifest page with a later
//! WAL page: concurrent compaction could make both appear absent.
use super::{current_io_priority, generation_ns, NamespaceRemoteListing, ObjPath, StorageClient};
use crate::error::{KallimaError, Result};
use futures::TryStreamExt;
use object_store::list::{PaginatedListOptions, PaginatedListResult, PaginatedListStore};
use object_store::ObjectMeta;
use std::collections::HashSet;
use std::sync::{atomic::Ordering, Arc, Mutex};

#[cfg(test)]
const LARGE_HEAD_KEYS: usize = 128;
const MAX_HINTS: usize = 4096;
// Once an offset no longer starts with zero, a new 13-digit key could
// compare below it. Fall back to scanning that log without a cursor.
const OFFSET_LIMIT: u64 = 100_000_000_000;

pub(super) enum HeadPage {
    Complete(Vec<ObjectMeta>),
    Logs(Option<WalPrefix>),
}

/// Only WALs from an ordered first page in the original namespace layout.
/// This value is single-use and is never retained in a performance hint.
pub(super) struct WalPrefix {
    marker: ObjectMeta,
    after: ObjPath,
    seqs: Vec<u64>,
}

fn canonical_wal(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("wal/")?.strip_suffix(".wal")?;
    if digits.len() != 12 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

impl WalPrefix {
    fn from_truncated(
        ordered: bool,
        prefix: &str,
        keys: &[ObjectMeta],
        page_keys: usize,
    ) -> Option<Self> {
        // Without a delimiter StartAfter=g covers g/, generation,
        // incarnations/ and tombstone.json before reaching wal/. Accept
        // only the original layout and fail closed on unexpected keys.
        if !ordered || keys.len() != page_keys {
            return None;
        }
        let (marker, rest) = keys.split_first()?;
        if marker.location.as_ref().strip_prefix(prefix)? != "generation" {
            return None;
        }
        let mut previous = marker.location.as_ref();
        let mut seqs = Vec::new();
        for key in rest {
            let path = key.location.as_ref();
            if path <= previous {
                return None;
            }
            previous = path;
            let name = path.strip_prefix(prefix)?;
            if name.starts_with("manifests/") || name.starts_with("segments/") {
                continue;
            }
            let seq = canonical_wal(name)?;
            if seq >= OFFSET_LIMIT {
                return None;
            }
            seqs.push(seq);
        }
        // Strict lexical order means the last key is a WAL iff any was seen.
        if seqs.is_empty() {
            return None;
        }
        Some(Self {
            marker: marker.clone(),
            after: keys.last()?.location.clone(),
            seqs,
        })
    }
}

#[derive(Clone)]
pub(super) struct S3Heads {
    client: Arc<dyn PaginatedListStore>,
    ordered: bool,
    // Bounded performance hints only. They never contain authoritative state.
    large: Arc<Mutex<HashSet<String>>>,
}

impl S3Heads {
    pub(super) fn new(client: Arc<dyn PaginatedListStore>, ordered: bool) -> Self {
        Self {
            client,
            ordered,
            large: Arc::default(),
        }
    }

    fn large(&self, ns: &str) -> bool {
        self.large
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(ns)
    }

    async fn page(
        &self,
        store: &StorageClient,
        prefix: &str,
        group_wals: bool,
    ) -> Result<PaginatedListResult> {
        let mut options = PaginatedListOptions {
            // g/ is the first relevant subtree, before generation,
            // incarnations/, manifests/, tombstone.json and wal/.
            offset: self.ordered.then(|| format!("{prefix}g")),
            delimiter: group_wals.then(|| ".wal".into()),
            max_keys: Some(store.io_config().s3_head_page_keys),
            ..Default::default()
        };
        if store.io_config().s3_compact_head {
            options.extensions.insert(super::head_http::HeadPageRequest);
        }
        store.shared.lists.fetch_add(1, Ordering::Relaxed);
        store
            .io
            .execute(current_io_priority(), || async {
                self.client
                    .list_paginated(Some(prefix), options.clone())
                    .await
                    .map_err(|e| KallimaError::Storage(e.to_string()))
            })
            .await
    }

    pub(super) async fn small_head(
        &self,
        store: &StorageClient,
        ns: &str,
        prefix: &str,
    ) -> Result<HeadPage> {
        if self.large(ns) {
            return Ok(HeadPage::Logs(None));
        }
        let page_keys = store.io_config().s3_head_page_keys;
        let page = self.page(store, prefix, false).await?;
        // A full page can be complete. Only trust an undelimited result
        // without a continuation, never infer completeness from its length.
        let flat = page.result.common_prefixes.is_empty();
        if flat && page.page_token.is_none() && page.result.objects.len() <= page_keys {
            return Ok(HeadPage::Complete(page.result.objects));
        }
        // Never forward a continuation token under a different prefix.
        let wal = WalPrefix::from_truncated(
            self.ordered && flat,
            prefix,
            &page.result.objects,
            page_keys,
        );
        let mut hints = self.large.lock().unwrap_or_else(|e| e.into_inner());
        if hints.len() >= MAX_HINTS {
            hints.clear();
        }
        hints.insert(ns.to_owned());
        Ok(HeadPage::Logs(wal))
    }
}

// ListObjectsV2 returns keys ending in the delimiter as CommonPrefixes
// or Contents, depending on the store. Both must be covered by our cursor.
// Do not infer order across the two arrays or completeness from their size.
fn covered_wal_groups(page: &PaginatedListResult, prefix: &str, seq: u64, limit: usize) -> bool {
    let result = &page.result;
    if page.page_token.is_some() || result.objects.len() + result.common_prefixes.len() > limit {
        return false;
    }
    let covered = |name: &str| canonical_wal(name).is_some_and(|n| n > 0 && n <= seq);
    result
        .common_prefixes
        .iter()
        .all(|key| key.as_ref().strip_prefix(prefix).is_some_and(covered))
        && result.objects.iter().all(|meta| {
            meta.location
                .as_ref()
                .strip_prefix(prefix)
                .is_some_and(|name| !name.starts_with("wal/") || covered(name))
        })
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
        self.shared.lists.fetch_add(1, Ordering::Relaxed);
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
        self.shared.lists.fetch_add(1, Ordering::Relaxed);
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

    /// Finish the WAL scan before reading manifests or rechecking control.
    /// The offset is the last physical key, even if GC just deleted that key.
    async fn resume_wal(
        &self,
        ns: &str,
        mut first: WalPrefix,
    ) -> Result<Option<(String, Vec<u64>)>> {
        let marker = &first.marker;
        let tag = marker.e_tag.as_deref().filter(|s| !s.is_empty());
        let (generation, mut tail) = match tokio::try_join!(
            self.read_generation(ns, &marker.location, tag),
            self.positions(self.wal_prefix(ns), Some(first.after), ".wal"),
        ) {
            Ok(pair) => pair,
            // Retirement can remove the generation marker after page one.
            Err(KallimaError::NamespaceDeleted(_)) => return Ok(None),
            Err(err) => return Err(err),
        };
        if tail
            .first()
            .zip(first.seqs.last())
            .is_some_and(|(next, prev)| next <= prev)
        {
            // A non-canonical tail or ignored StartAfter must not duplicate WALs.
            return Ok(None);
        }
        first.seqs.append(&mut tail);
        Ok(Some((generation, first.seqs)))
    }

    /// Only the read refresh may use a negative result. A common prefix
    /// could come from "NNN.wal.tmp": it can rule out a newer WAL, but it
    /// cannot prove that a WAL exists, authorize a write or supply a replay.
    pub(crate) async fn inspect_read_head(
        &self,
        ns: &str,
        generation: Option<&str>,
        epoch: Option<u64>,
        seq: u64,
    ) -> Result<Option<NamespaceRemoteListing>> {
        if let Some(s3) = self.s3_heads.as_ref().filter(|s| {
            self.io_config().s3_compact_head
                && s.ordered
                && epoch.is_some()
                && generation.is_some_and(|g| !g.starts_with("r-"))
                && seq > 0
                && !s.large(ns)
        }) {
            let prefix = format!("{}/", self.ns_prefix(ns));
            // Some S3-compatible endpoints support only '/' as a delimiter.
            // A rejected or ambiguous probe never grants reuse of a view.
            match s3.page(self, &prefix, true).await {
                Ok(page)
                    if covered_wal_groups(
                        &page,
                        &prefix,
                        seq,
                        self.io_config().s3_head_page_keys,
                    ) =>
                {
                    let head = self
                        .inventory_from_keys(ns, prefix, page.result.objects, false)
                        .await?
                        .head;
                    if !head.has_tombstone
                        && head.generation.as_deref() == generation
                        && head.latest_manifest_epoch == epoch
                        && head.wal_seqs.last().is_none_or(|&n| n <= seq)
                    {
                        return Ok(None);
                    }
                }
                Ok(_) | Err(KallimaError::Storage(_)) => {}
                Err(err) => return Err(err),
            }
        }
        self.inspect_hot_namespace(ns, generation, epoch, seq)
            .await
            .map(Some)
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
            self.large_head(ns, Some((generation, epoch, seq)), None)
                .await
        } else {
            self.inspect_namespace(ns).await
        }
    }

    pub(super) async fn large_head(
        &self,
        ns: &str,
        cursor: Option<(Option<&str>, Option<u64>, u64)>,
        first: Option<WalPrefix>,
    ) -> Result<NamespaceRemoteListing> {
        let mut first_wals = None;
        let (mut generation, mut deleted) = match (cursor, first) {
            (Some((g, _, _)), _) => (g.map(str::to_owned), false),
            (None, Some(page)) => match self.resume_wal(ns, page).await? {
                Some((marker, seqs)) => {
                    first_wals = Some(seqs);
                    (Some(marker), false)
                }
                None => self.head_control(ns).await?,
            },
            (None, None) => self.head_control(ns).await?,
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
            // A generation change consumes and invalidates the whole prefix.
            let wal_seqs = match first_wals.take() {
                Some(seqs) => seqs,
                None => {
                    self.positions(self.wal_prefix(&physical), wal_offset, ".wal")
                        .await?
                }
            };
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
    use crate::config::IoConfig;
    use bytes::Bytes;
    use futures::future::BoxFuture;
    use object_store::list::PaginatedListResult;
    use object_store::memory::InMemory;
    use object_store::{ListResult, ObjectStore};

    const NS: &str = "logs";

    #[derive(Clone, Copy)]
    enum Delimiter {
        Forbidden,
        Group,
        Ignore,
        Reject,
    }

    struct MemoryPages {
        store: Arc<dyn ObjectStore>,
        mode: Delimiter,
        compact: bool,
    }

    impl PaginatedListStore for MemoryPages {
        fn list_paginated<'a, 'b, 'f>(
            &'a self,
            prefix: Option<&'b str>,
            opts: PaginatedListOptions,
        ) -> BoxFuture<'f, object_store::Result<PaginatedListResult>>
        where
            'a: 'f,
            'b: 'f,
            Self: 'f,
        {
            assert_eq!(prefix, Some("db/ns/logs/"));
            assert!(opts.page_token.is_none());
            assert_eq!(
                opts.extensions
                    .get::<crate::storage::head_http::HeadPageRequest>()
                    .is_some(),
                self.compact,
            );
            let grouped = if let Some(delimiter) = opts.delimiter {
                assert_eq!(delimiter, ".wal");
                match self.mode {
                    Delimiter::Forbidden => panic!("unexpected compact LIST"),
                    Delimiter::Reject => {
                        return Box::pin(async { Err(object_store::Error::NotImplemented) })
                    }
                    Delimiter::Group => true,
                    Delimiter::Ignore => false,
                }
            } else {
                false
            };
            let limit = opts.max_keys.unwrap();
            let root = ObjPath::from(prefix.unwrap());
            let mut stream = match opts.offset {
                Some(offset) => {
                    assert_eq!(offset, "db/ns/logs/g");
                    self.store
                        .list_with_offset(Some(&root), &ObjPath::from(offset))
                }
                None => self.store.list(Some(&root)),
            };
            Box::pin(async move {
                let mut objects = Vec::new();
                let mut common_prefixes = Vec::new();
                let mut page_token = None;
                while let Some(meta) = stream.try_next().await? {
                    let group = meta
                        .location
                        .as_ref()
                        .split_once(".wal")
                        .filter(|_| grouped)
                        .map(|(name, _)| ObjPath::from(format!("{name}.wal")));
                    if group.is_some() && group.as_ref() == common_prefixes.last() {
                        continue;
                    }
                    if objects.len() + common_prefixes.len() == limit {
                        page_token = Some("more".to_owned());
                        break;
                    }
                    match group {
                        Some(path) => common_prefixes.push(path),
                        None => objects.push(meta),
                    }
                }
                Ok(PaginatedListResult {
                    result: ListResult {
                        objects,
                        common_prefixes,
                    },
                    page_token,
                })
            })
        }
    }

    fn reader(writer: &StorageClient, io: IoConfig) -> StorageClient {
        paged_reader(writer, io, Delimiter::Forbidden)
    }

    fn paged_reader(writer: &StorageClient, io: IoConfig, delimiter: Delimiter) -> StorageClient {
        let pages = Arc::new(MemoryPages {
            store: writer.store.clone(),
            mode: delimiter,
            compact: io.s3_compact_head,
        });
        let mut reader = StorageClient::new_with_io(writer.store.clone(), Some("db".into()), io);
        reader.s3_heads = Some(S3Heads::new(pages, true));
        reader
    }

    async fn fixture() -> Result<(StorageClient, Vec<ObjectMeta>)> {
        let store = StorageClient::new(Arc::new(InMemory::new()), Some("db".into()));
        store.ensure_generation(NS).await?;
        store
            .put_create(&store.manifest_epoch_key(NS, 1), Bytes::new())
            .await?;
        for seq in 1..=140 {
            store
                .put_create(&store.wal_key(NS, seq), Bytes::new())
                .await?;
        }
        let mut keys = store.list_metas(&store.ns_prefix(NS)).await?;
        keys.sort_by(|a, b| a.location.cmp(&b.location));
        keys.truncate(LARGE_HEAD_KEYS);
        assert_eq!(keys.last().unwrap().location, store.wal_key(NS, 126));
        Ok((store, keys))
    }

    fn first(keys: &[ObjectMeta]) -> Option<WalPrefix> {
        WalPrefix::from_truncated(true, "db/ns/logs/", keys, LARGE_HEAD_KEYS)
    }

    fn compact_io() -> IoConfig {
        IoConfig {
            s3_compact_head: true,
            s3_head_page_keys: 256,
            ..Default::default()
        }
    }

    async fn read_after(
        reader: &StorageClient,
        prior: &NamespaceRemoteListing,
    ) -> Result<Option<NamespaceRemoteListing>> {
        reader
            .inspect_read_head(
                NS,
                prior.generation.as_deref(),
                prior.latest_manifest_epoch,
                *prior.wal_seqs.last().unwrap(),
            )
            .await
    }

    #[tokio::test]
    async fn compact_read_checks_grouped_and_plain_wals() -> Result<()> {
        for mode in [Delimiter::Group, Delimiter::Ignore] {
            let (writer, _) = fixture().await?;
            let reader = paged_reader(&writer, compact_io(), mode);
            let head = reader.inspect_namespace(NS).await?;
            let before = reader.metrics();
            let same = read_after(&reader, &head).await?;
            assert!(same.is_none());
            assert_eq!(reader.metrics().lists - before.lists, 1);
            assert_eq!(reader.metrics().gets, before.gets);

            writer
                .put_create(&writer.wal_key(NS, 141), Bytes::new())
                .await?;
            let changed = read_after(&reader, &head).await?.unwrap();
            assert_eq!(changed.wal_seqs, (1..=141).collect::<Vec<_>>());
            assert_eq!(reader.metrics().lists - before.lists, 3);
        }
        Ok(())
    }

    #[tokio::test]
    async fn compact_read_rechecks_epoch_tombstone_and_incarnation() -> Result<()> {
        let (writer, _) = fixture().await?;
        let reader = paged_reader(&writer, compact_io(), Delimiter::Group);
        let head = reader.inspect_namespace(NS).await?;
        writer
            .put_create(&writer.manifest_epoch_key(NS, 2), Bytes::new())
            .await?;
        let changed = read_after(&reader, &head).await?.unwrap();
        assert_eq!(changed.latest_manifest_epoch, Some(2));
        assert_eq!(changed.wal_seqs, head.wal_seqs);
        writer
            .put_create(&writer.tombstone_key(NS), Bytes::new())
            .await?;
        let deleted = read_after(&reader, &changed).await?.unwrap();
        assert!(deleted.has_tombstone);

        // Both generations have epoch 2. The fence alone invalidates the cursor.
        writer.delete_key(&writer.tombstone_key(NS)).await?;
        writer
            .put_create(
                &writer.key("ns/logs/incarnations/00000000000000000001"),
                Bytes::new(),
            )
            .await?;
        let physical = generation_ns(NS, Some("r-1"));
        writer
            .put_create(&writer.manifest_epoch_key(&physical, 2), Bytes::new())
            .await?;
        let fresh = read_after(&reader, &changed).await?.unwrap();
        assert_eq!(fresh.generation.as_deref(), Some("r-1"));
        assert_eq!(fresh.latest_manifest_epoch, Some(2));
        assert!(fresh.wal_seqs.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn compact_read_rejects_ambiguous_groups_and_unsupported_delimiters() -> Result<()> {
        let (writer, _) = fixture().await?;
        let head = writer.inspect_namespace(NS).await?;
        for name in [
            "segments/stray.wal",
            "wal/+00000000100.wal",
            "wal/000000000000.wal",
            "wal/0000000000100.wal",
            // A grouped prefix cannot prove that WAL 141 actually exists.
            "wal/000000000141.wal",
        ] {
            let key = writer.key(&format!("ns/logs/{name}.tmp"));
            writer.put_create(&key, Bytes::new()).await?;
            let reader = paged_reader(&writer, compact_io(), Delimiter::Group);
            let actual = read_after(&reader, &head).await?.unwrap();
            assert_eq!(actual.wal_seqs, head.wal_seqs, "{name}");
            assert_eq!(reader.metrics().lists, 2, "{name}");
            writer.delete_key(&key).await?;
        }
        let reader = paged_reader(&writer, compact_io(), Delimiter::Reject);
        let actual = read_after(&reader, &head).await?.unwrap();
        assert_eq!(actual.wal_seqs, head.wal_seqs);
        assert_eq!(reader.metrics().lists, 2);
        Ok(())
    }

    #[tokio::test]
    async fn compact_read_never_skips_a_wal_beyond_the_first_page() -> Result<()> {
        let (writer, _) = fixture().await?;
        let mut io = compact_io();
        io.s3_head_page_keys = 142;
        let reader = paged_reader(&writer, io, Delimiter::Group);
        let head = reader.inspect_namespace(NS).await?;
        writer
            .put_create(&writer.wal_key(NS, 141), Bytes::new())
            .await?;
        let changed = read_after(&reader, &head).await?.unwrap();
        assert_eq!(changed.wal_seqs.last(), Some(&141));
        let before = reader.metrics();
        let tail = read_after(&reader, &changed).await?.unwrap();
        assert_eq!(tail.wal_seqs, [141]);
        assert_eq!(reader.metrics().lists - before.lists, 3);
        Ok(())
    }

    #[tokio::test]
    async fn compact_read_requires_an_opted_in_stable_cursor() -> Result<()> {
        let (writer, _) = fixture().await?;
        let mut enabled = reader(&writer, compact_io());
        let head = enabled.inspect_namespace(NS).await?;
        let g = head.generation.as_deref();
        for (generation, epoch, seq) in [
            (None, Some(1), 140),
            (Some("r-1"), Some(1), 140),
            (g, None, 140),
            (g, Some(1), 0),
        ] {
            assert!(enabled
                .inspect_read_head(NS, generation, epoch, seq)
                .await?
                .is_some());
        }
        enabled.s3_heads.as_mut().unwrap().ordered = false;
        assert!(read_after(&enabled, &head).await?.is_some());
        let disabled = reader(
            &writer,
            IoConfig {
                s3_head_page_keys: 256,
                ..Default::default()
            },
        );
        assert!(!disabled.io_config().s3_compact_head);
        assert!(read_after(&disabled, &head).await?.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn single_page_refresh_observes_gc_deletion_and_recreation() -> Result<()> {
        let (writer, _) = fixture().await?;
        assert_eq!(IoConfig::default().s3_head_page_keys, LARGE_HEAD_KEYS);
        let default = reader(&writer, IoConfig::default());
        let initial = default.inspect_namespace(NS).await?;
        assert_eq!(default.metrics().lists, 4);
        let generation = initial.generation.as_deref();
        let tail = default
            .inspect_hot_namespace(NS, generation, Some(1), 140)
            .await?;
        assert_eq!(tail.wal_seqs, [140]);
        assert_eq!(default.metrics().lists, 7);
        let reader = reader(
            &writer,
            IoConfig {
                s3_head_page_keys: 256,
                ..Default::default()
            },
        );
        let warm = reader.inspect_namespace(NS).await?;
        assert_eq!(warm.generation, initial.generation);
        let before = reader.metrics();
        let hot = reader
            .inspect_hot_namespace(NS, generation, Some(1), 140)
            .await?;
        assert_eq!(hot.wal_seqs, initial.wal_seqs);
        assert_eq!(reader.metrics().lists - before.lists, 1);
        assert_eq!(reader.metrics().gets, before.gets);

        writer
            .put_create(&writer.manifest_epoch_key(NS, 2), Bytes::new())
            .await?;
        for seq in 1..=139 {
            writer.delete_key(&writer.wal_key(NS, seq)).await?;
        }
        let compacted = reader
            .inspect_hot_namespace(NS, generation, Some(1), 140)
            .await?;
        assert_eq!(compacted.latest_manifest_epoch, Some(2));
        assert_eq!(compacted.wal_seqs, [140]);
        writer
            .put_create(&writer.tombstone_key(NS), Bytes::new())
            .await?;
        let deleted = reader
            .inspect_hot_namespace(NS, generation, Some(2), 140)
            .await?;
        assert!(deleted.has_tombstone);

        // The old generation's tombstone and WAL still exist.
        writer
            .put_create(
                &writer.key("ns/logs/incarnations/00000000000000000001"),
                Bytes::new(),
            )
            .await?;
        let physical = generation_ns(NS, Some("r-1"));
        writer
            .put_create(&writer.wal_key(&physical, 1), Bytes::new())
            .await?;
        let fresh = reader
            .inspect_hot_namespace(NS, generation, Some(2), 140)
            .await?;
        assert_eq!(fresh.generation.as_deref(), Some("r-1"));
        assert_eq!(fresh.wal_seqs, [1]);
        assert!(!fresh.has_tombstone);
        assert_eq!(fresh.latest_manifest_epoch, None);
        assert_eq!(reader.metrics().lists - before.lists, 4);
        Ok(())
    }

    #[tokio::test]
    async fn configured_page_boundary_resumes_wals_then_uses_hot_tail() -> Result<()> {
        let (writer, _) = fixture().await?;
        let reader = reader(
            &writer,
            IoConfig {
                s3_head_page_keys: 256,
                ..Default::default()
            },
        );
        // The generation, one manifest and 254 WALs exactly fill one page.
        for seq in 141..=254 {
            writer
                .put_create(&writer.wal_key(NS, seq), Bytes::new())
                .await?;
        }
        let full = reader.inspect_namespace(NS).await?;
        assert_eq!(full.wal_seqs, (1..=254).collect::<Vec<_>>());
        assert_eq!(reader.metrics().lists, 1);
        let generation = full.generation.as_deref();
        writer
            .put_create(&writer.wal_key(NS, 255), Bytes::new())
            .await?;
        let overflow = reader
            .inspect_hot_namespace(NS, generation, Some(1), 254)
            .await?;
        assert_eq!(overflow.wal_seqs, (1..=255).collect::<Vec<_>>());
        // First page, resumed WAL, manifests and control. A hard-coded 128
        // would reject the prefix and require another control request.
        assert_eq!(reader.metrics().lists, 5);
        for seq in 256..=257 {
            writer
                .put_create(&writer.wal_key(NS, seq), Bytes::new())
                .await?;
            let before = reader.metrics();
            let tail = reader
                .inspect_hot_namespace(NS, generation, Some(1), seq - 1)
                .await?;
            assert_eq!(tail.wal_seqs, [seq - 1, seq]);
            assert_eq!(reader.metrics().lists - before.lists, 3);
        }
        Ok(())
    }

    #[tokio::test]
    async fn truncated_pages_require_order_and_full_control_coverage() -> Result<()> {
        let (store, keys) = fixture().await?;
        let good = first(&keys).unwrap();
        assert_eq!(good.seqs, (1..=126).collect::<Vec<_>>());
        assert_eq!(good.after, store.wal_key(NS, 126));
        assert!(WalPrefix::from_truncated(false, "db/ns/logs/", &keys, LARGE_HEAD_KEYS).is_none());
        assert!(first(&keys[..127]).is_none());
        let mut page = keys.clone();
        page.swap(43, 44);
        assert!(first(&page).is_none());
        let mut page = keys.clone();
        page[0].location = store.key("ns/logs/g/00000000000000000001/generation");
        assert!(first(&page).is_none());
        for bad in [
            "incarnations/00000000000000000001",
            "tombstone.json",
            "wal/0000000000000.wal",
            "wal/+00000000000.wal",
        ] {
            let mut page = keys.clone();
            page[1].location = store.key(&format!("ns/logs/{bad}"));
            assert!(first(&page).is_none(), "{bad}");
        }
        let mut page = keys.clone();
        for (i, item) in page.iter_mut().enumerate().skip(2) {
            item.location = store.segment_key(NS, &format!("{i:04}"));
        }
        assert!(first(&page).is_none());
        let mut page = keys.clone();
        page[127].location = store.wal_key(NS, OFFSET_LIMIT - 1);
        assert!(first(&page).is_some());
        page[127].location = store.wal_key(NS, OFFSET_LIMIT);
        assert!(first(&page).is_none());
        Ok(())
    }

    #[tokio::test]
    async fn truncated_wals_resume_across_append_compaction_and_gc() -> Result<()> {
        let (store, keys) = fixture().await?;
        // Deterministically interleave a manifest publication and GC between
        // page one and the continuation. Even the StartAfter key disappears.
        store
            .put_create(&store.manifest_epoch_key(NS, 2), Bytes::new())
            .await?;
        for seq in 1..=130 {
            store.delete_key(&store.wal_key(NS, seq)).await?;
        }
        store
            .put_create(&store.wal_key(NS, 141), Bytes::new())
            .await?;
        let before = store.metrics();
        let state = store.large_head(NS, None, first(&keys)).await?;
        // After the first page: WAL tail, manifests and control. This
        // assertion catches silently taking the old four-LIST fallback.
        assert_eq!(store.metrics().lists - before.lists, 3);
        assert_eq!(state.manifest_epochs, [1, 2]);
        assert_eq!(state.latest_manifest_epoch, Some(2));
        assert_eq!(
            state.wal_seqs,
            (1..=126).chain(131..=141).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[tokio::test]
    async fn changing_control_never_reuses_a_retired_wal_prefix() -> Result<()> {
        let (store, keys) = fixture().await?;
        store
            .put_create(&store.tombstone_key(NS), Bytes::new())
            .await?;
        let deleted = store.large_head(NS, None, first(&keys)).await?;
        assert!(deleted.has_tombstone);
        // With a cached generation the fence must be detected by the
        // *final* control check, even while every old object still exists.
        store
            .put_create(
                &store.key("ns/logs/incarnations/00000000000000000001"),
                Bytes::new(),
            )
            .await?;
        let physical = generation_ns(NS, Some("r-1"));
        store
            .put_create(&store.wal_key(&physical, 7), Bytes::new())
            .await?;
        store
            .put_create(&store.manifest_epoch_key(&physical, 3), Bytes::new())
            .await?;
        let fresh = store.large_head(NS, None, first(&keys)).await?;
        assert_eq!(fresh.generation.as_deref(), Some("r-1"));
        assert_eq!(fresh.manifest_epochs, [3]);
        assert_eq!(fresh.wal_seqs, [7]);
        assert!(!fresh.has_tombstone);
        // On a different cold reader the initial generation GET can race
        // with a completed purge. Resolve the actual incarnation instead.
        store.delete_key(&keys[0].location).await?;
        let cold = StorageClient::new(store.store.clone(), Some("db".into()));
        let retried = cold.large_head(NS, None, first(&keys)).await?;
        assert_eq!(retried.generation.as_deref(), Some("r-1"));
        assert_eq!(retried.wal_seqs, [7]);
        Ok(())
    }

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
        let head = store.large_head(ns, None, None).await?;
        assert_eq!(head.generation.as_deref(), initial);
        assert_eq!(head.wal_seqs, [1, 2, 3, 4]);
        let tail = store
            .large_head(ns, Some((initial, Some(1), 3)), None)
            .await?;
        assert_eq!(tail.wal_seqs, [3, 4]);
        assert_eq!(tail.latest_manifest_epoch, Some(1));

        // A metadata-only epoch leaves the earlier WALs live. Rehydrating
        // from the incremental tail here would lose two acknowledged writes.
        store
            .put_create(&store.manifest_epoch_key(ns, 2), Bytes::new())
            .await?;
        let changed = store
            .large_head(ns, Some((initial, Some(1), 3)), None)
            .await?;
        assert_eq!(changed.latest_manifest_epoch, Some(2));
        assert_eq!(changed.wal_seqs, [1, 2, 3, 4]);
        store
            .put_create(&store.tombstone_key(ns), Bytes::new())
            .await?;
        assert!(
            store
                .large_head(ns, Some((initial, Some(2), 4)), None)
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
            let fresh = store.large_head(ns, Some((prior, None, 1)), None).await?;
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
