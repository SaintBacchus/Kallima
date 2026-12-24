//! One immutable packed object per covered layer. The root checksums the
//! sparse directory, then each parent checks the exact Range of its children.
//! A negative is authoritative only within a committed, matching layer.
mod impacts;
pub(crate) use impacts::{Impact, Impacts, Sample, LEADERS};
mod lengths;
mod terms;
pub(crate) use terms::{BodyFilter, Pruning, Totals};
mod scan;
use super::*;
pub(crate) use lengths::TextStats;
pub(crate) use scan::{Ahead, LeafScan};
use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use streams::spool::Spool;
use tempfile::NamedTempFile;

const LEAF: usize = 512;
const FANOUT: usize = 256;
const LIMIT: usize = 8 << 20;
const WORDS: usize = 32;

fn invalid() -> KallimaError {
    corrupt("damaged primary index")
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct Span(u64, u32, u32, u32); // offset, size, plaintext length, CRC

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Index {
    id: String,
    binding: u32,
    count: u64,
    size: u64,
    crc: u32,
    directory: Span,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lengths: Option<Span>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terms: Option<Span>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    impacts: bool,
}

#[derive(Serialize, Deserialize)]
struct Fence(String, String, Span);

#[derive(Serialize, Deserialize)]
struct Filtered(Fence, [u64; WORDS]);

#[derive(Serialize, Deserialize, Copy, Clone)]
pub(crate) struct Location(pub u32, pub u32, pub Option<Span>);

type Leaf = Vec<(String, Location)>;

fn bits(id: &str) -> [(usize, u64); 2] {
    let hash = crc32fast::hash(id.as_bytes());
    [hash, hash >> 16].map(|v| (v as usize / 64 % WORDS, 1 << (v % 64)))
}

impl Fence {
    fn covers(&self, id: &str) -> bool {
        self.0.as_str() <= id && id <= self.1.as_str()
    }
}

struct Packed {
    out: BufWriter<NamedTempFile>,
    scratch: budget::Scratch,
    size: u64,
    crc: crc32fast::Hasher,
}

impl Packed {
    fn page(&mut self, data: &[u8]) -> Result<Span> {
        if data.len() > LIMIT {
            return Err(KallimaError::ResourceExhausted {
                pool: "primary_page",
                requested: data.len() as u64,
                available: LIMIT as u64,
            });
        }
        let compressed = zstd::bulk::compress(data, 1)?;
        let len = u32::try_from(compressed.len()).map_err(corrupt)?;
        let span = Span(
            self.size,
            len,
            data.len() as u32,
            crc32fast::hash(&compressed),
        );
        self.scratch.reserve(u64::from(len))?;
        self.out.write_all(&compressed)?;
        self.crc.update(&compressed);
        self.size += u64::from(len);
        Ok(span)
    }

    fn leaf(&mut self, rows: &Leaf) -> Result<Filtered> {
        let mut filter = [0; WORDS];
        for (key, _) in rows {
            for (slot, mask) in bits(key) {
                filter[slot] |= mask;
            }
        }
        let first = rows.first().ok_or_else(invalid)?.0.clone();
        let last = rows.last().ok_or_else(invalid)?.0.clone();
        Ok(Filtered(
            Fence(first, last, self.page(&encode(rows)?)?),
            filter,
        ))
    }

    fn branch(&mut self, leaves: &[Filtered]) -> Result<Fence> {
        let first = (leaves.first().ok_or_else(invalid)?.0).0.clone();
        let last = (leaves.last().ok_or_else(invalid)?.0).1.clone();
        Ok(Fence(first, last, self.page(&encode(&leaves)?)?))
    }
}

/// External last-write-wins merge. Input order is manifest order, never
/// hash-partition order. An expired row must still shadow older documents.
pub(crate) struct Builder {
    sort: Spool,
    file: Packed,
    lengths: Vec<lengths::Segment>,
    terms: terms::Writer,
    pub(crate) impacts: Impacts,
}

impl Builder {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            sort: Spool::new(131072, LIMIT as u64)?,
            lengths: Vec::new(),
            terms: Default::default(),
            impacts: Default::default(),
            file: Packed {
                out: BufWriter::new(NamedTempFile::new()?),
                scratch: budget::Scratch::default(),
                size: 0,
                crc: crc32fast::Hasher::new(),
            },
        })
    }

    pub(crate) fn projection(&mut self, page: &[u8]) -> Result<Option<Span>> {
        if page.len() > LIMIT {
            return Ok(None);
        }
        self.file.page(page).map(Some)
    }

    pub(super) fn push(&mut self, key: &str, object: u32, row: u32) -> Result<()> {
        self.insert(key, Location(object, row, None))
    }

    pub(crate) fn insert(&mut self, key: &str, location: Location) -> Result<()> {
        self.sort
            .insert(key, serde_json::to_vec(&location).map_err(corrupt)?)
    }

    pub(crate) async fn finish(self, log: &RootLog, root: &Root) -> Result<Index> {
        self.publish(log, root.view.legacy_binding()?).await
    }

    async fn publish(self, log: &RootLog, binding: u32) -> Result<Index> {
        let Self {
            sort,
            mut file,
            lengths,
            terms,
            impacts,
        } = self;
        let (terms, impacts) = terms.finish(&mut file, lengths.len(), impacts)?;
        let lengths = if lengths.is_empty() {
            None
        } else {
            Some(file.page(&encode(&lengths)?)?)
        };
        let (mut rows, mut leaves, mut branches) = (Vec::new(), Vec::new(), Vec::new());
        let mut count = 0;
        for result in sort.sorted()? {
            let (key, data) = result?;
            rows.push((key, serde_json::from_slice(&data).map_err(corrupt)?));
            count += 1;
            if rows.len() == LEAF {
                file.flush_leaf(&rows, &mut leaves, &mut branches)?;
                rows.clear();
            }
        }
        if !rows.is_empty() {
            file.flush_leaf(&rows, &mut leaves, &mut branches)?;
        }
        if !leaves.is_empty() {
            branches.push(file.branch(&leaves)?);
        }
        let directory = file.page(&encode(&branches)?)?;
        file.out.flush()?;
        let index = Index {
            id: Ulid::new().to_string(),
            binding,
            count,
            directory,
            lengths,
            terms,
            impacts,
            size: file.size,
            crc: file.crc.finalize(),
        };
        // Multipart KENC reports physical transfer bytes. The index and
        // the verification read both use plaintext offsets.
        let stage = file.out.get_ref();
        if stage.as_file().metadata()?.len() != index.size {
            return Err(invalid());
        }
        log.store
            .put_create_file(&index.path(log), stage.path())
            .await?;
        Ok(index)
    }
}

impl Packed {
    fn flush_leaf(
        &mut self,
        rows: &Leaf,
        leaves: &mut Vec<Filtered>,
        branches: &mut Vec<Fence>,
    ) -> Result<()> {
        leaves.push(self.leaf(rows)?);
        if leaves.len() == FANOUT {
            branches.push(self.branch(leaves)?);
            leaves.clear();
        }
        Ok(())
    }
}

pub(super) async fn checksum(
    log: &RootLog,
    key: &object_store::path::Path,
    size: u64,
) -> Result<u32> {
    let mut crc = crc32fast::Hasher::new();
    for off in (0..size).step_by(LIMIT) {
        let end = off.saturating_add(LIMIT as u64).min(size);
        let data = log
            .store
            .get_range(key, off..end)
            .await?
            .filter(|v| v.len() as u64 == end - off)
            .ok_or_else(invalid)?;
        crc.update(&data);
    }
    Ok(crc.finalize())
}

impl Index {
    pub(super) fn key(&self) -> String {
        format!("points/{}.kpi", self.id)
    }
    pub(super) fn size(&self) -> u64 {
        self.size
    }

    fn path(&self, log: &RootLog) -> object_store::path::Path {
        log.store.key(&format!(
            "ns/{}/{}",
            generation_ns(&log.ns, log.generation()),
            self.key()
        ))
    }

    pub(super) fn has_impacts(&self) -> bool {
        self.impacts
    }

    pub(super) fn check(&self, binding: u32) -> Result<()> {
        if self.impacts && self.terms.is_none() {
            return Err(invalid());
        }
        let Span(start, n, _, _) = self.directory;
        if let Some(terms) = self.terms {
            if terms.range(self)?.end != self.lengths.ok_or_else(invalid)?.0 {
                return Err(invalid());
            }
        }
        if let Some(span) = self.lengths {
            if span.range(self)?.end > start {
                return Err(invalid());
            }
        }
        if self.binding != binding
            || n == 0
            || start.checked_add(u64::from(n)) != Some(self.size)
            || !self
                .id
                .parse::<Ulid>()
                .is_ok_and(|id| id.to_string() == self.id)
        {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) async fn verify(&self, log: &RootLog) -> Result<()> {
        if checksum(log, &self.path(log), self.size).await? != self.crc {
            return Err(invalid());
        }
        Ok(())
    }

    pub(crate) async fn page<T: serde::de::DeserializeOwned>(
        &self,
        log: &RootLog,
        span: Span,
    ) -> Result<T> {
        let range = span.range(self)?;
        let bytes = log
            .store
            .get_range(&self.path(log), range)
            .await?
            .ok_or_else(invalid)?;
        span.decode(&bytes)
    }

    // Sorted probes share one directory, one branch and one exact leaf at a
    // time. No persistent per-reader cache or per-namespace ID hash table.
    async fn locate(
        &self,
        log: &RootLog,
        keys: &BTreeSet<&str>,
    ) -> Result<BTreeMap<String, Location>> {
        let mut hits = BTreeMap::new();
        if keys.is_empty() {
            return Ok(hits);
        }
        let dirs: Vec<Fence> = self.page(log, self.directory).await?;
        if dirs.len() as u64 != self.count.div_ceil((LEAF * FANOUT) as u64) {
            return Err(invalid());
        }
        let mut branch = None;
        let mut leaves = Vec::<Filtered>::new();
        let mut leaf = None;
        let mut rows = Leaf::new();
        for &key in keys {
            let i = dirs.partition_point(|d| d.1.as_str() < key);
            let Some(dir) = dirs.get(i).filter(|d| d.covers(key)) else {
                continue;
            };
            if branch != Some(i) {
                leaves = self.page(log, dir.2).await?;
                branch = Some(i);
                leaf = None;
            }
            let j = leaves.partition_point(|p| (p.0).1.as_str() < key);
            let Some(Filtered(range, filter)) = leaves.get(j) else {
                continue;
            };
            if !range.covers(key) || bits(key).iter().any(|&(i, mask)| filter[i] & mask == 0) {
                continue;
            }
            if leaf != Some(j) {
                rows = self.page(log, range.2).await?;
                leaf = Some(j);
            }
            if let Ok(pos) = rows.binary_search_by(|p| p.0.as_str().cmp(key)) {
                hits.insert(key.to_owned(), rows[pos].1);
            }
        }
        Ok(hits)
    }
}

impl RootLog {
    pub(crate) fn legacy_key_count(&self, root: &Root) -> Result<u64> {
        self.check_scope(root)?;
        let index = root.view.legacy_index.as_ref().ok_or_else(|| {
            KallimaError::PreconditionFailed("publish a primary index for the legacy layer".into())
        })?;
        index.check(root.view.legacy_binding()?)?;
        Ok(index.count)
    }

    pub(super) async fn build_runs(&self, root: &Root) -> Result<Option<Index>> {
        let mut index = Builder::new()?;
        self.index_runs(root, &mut index).await?;
        index
            .publish(self, root.view.run_binding()?)
            .await
            .map(Some)
    }

    pub(super) async fn locate_runs(
        &self,
        root: &Root,
        keys: &BTreeSet<&str>,
    ) -> Result<Option<BTreeMap<String, (u32, u32)>>> {
        let Some(index) = &root.view.run_index else {
            return Ok(None);
        };
        let hits = index.locate(self, keys).await?;
        Ok(Some(
            hits.into_iter()
                .map(|(k, Location(i, j, _))| (k, (i, j)))
                .collect(),
        ))
    }

    pub(crate) async fn locate_legacy<'a>(
        &self,
        root: &'a Root,
        keys: &BTreeSet<&str>,
    ) -> Result<Option<(&'a Index, BTreeMap<String, Location>)>> {
        let Some(index) = &root.view.legacy_index else {
            return Ok(None);
        };
        Ok(Some((index, index.locate(self, keys).await?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn spilled_duplicates_and_sparse_boundaries_keep_full_keys() -> Result<()> {
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let log = RootLog::bind(store.clone(), "primary-boundaries").await?;
        let mut builder = Builder::new()?;
        // Enough keys to spill and cross a sparse directory boundary. Probe
        // both sides of every leaf without building an in-memory reference.
        let mut ids = Vec::new();
        for n in 0..=FANOUT * LEAF {
            let key = format!("prefix-{n:07}");
            builder.push(&key, 0, n as u32)?;
            if n % LEAF == 0 || n % LEAF == LEAF - 1 {
                ids.push(key);
            }
        }
        let long = "雪".repeat(128);
        builder.push(&long, 1, 0)?;
        builder.push(&ids[0], 1, 1)?;
        let index = builder.publish(&log, 17).await?;
        assert!(index.check(18).is_err());
        index.verify(&log).await?;
        let mut probes: BTreeSet<_> = ids.iter().map(String::as_str).collect();
        probes.extend([long.as_str(), "prefix-0000000a", "prefix-0000000\0"]);
        let hits = index.locate(&log, &probes).await?;
        assert_eq!(hits.len(), ids.len() + 1);
        assert!(matches!(hits[&long], Location(1, 0, None)));
        assert!(matches!(hits[&ids[0]], Location(1, 1, None)));
        // An inclusive seek can start inside a leaf or between two IDs.
        // The 3 leaf payloads are adjacent, so the seek costs one branch
        // and one data request, without consulting point filters.
        let mut scan = LeafScan::open(index.clone(), &log, Some("prefix-0000511")).await?;
        let before = store.metrics().range_gets;
        let batch = scan.read(&log, LEAF * 3).await?;
        assert_eq!(batch.len(), 1 + LEAF * 2);
        assert_eq!(batch[0].0, "prefix-0000511");
        assert_eq!(store.metrics().range_gets - before, 2);
        assert_eq!(scan.read(&log, 1).await?[0].0, "prefix-0001536");
        let key = format!("prefix-{:07}x", FANOUT * LEAF - 2);
        let mut scan = LeafScan::open(index.clone(), &log, Some(&key)).await?;
        let batch = scan.read(&log, 3).await?;
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].0, format!("prefix-{:07}", FANOUT * LEAF - 1));
        let batch = scan.read(&log, 2).await?;
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[1].0, long);
        assert!(scan.read(&log, 1).await?.is_empty());
        let mut scan = LeafScan::open(index, &log, Some("龍")).await?;
        assert!(scan.read(&log, 1).await?.is_empty());
        for id in ids.iter().skip(1) {
            let Location(obj, row, _) = hits[id];
            assert_eq!(obj, 0);
            assert_eq!(*id, format!("prefix-{row:07}"));
        }
        Ok(())
    }
}
