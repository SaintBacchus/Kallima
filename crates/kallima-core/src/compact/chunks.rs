//! The merge holds one output batch and, at the cut, one lookahead row.
//! Count source bytes before building backend-specific indexes.
use super::*;
use crate::schema::ColumnCatalog;
use crate::storage::kcol::DocumentCursor;
use crate::storage::RangeFetch;
use std::collections::VecDeque;

#[cfg(test)]
mod merge_input_tests;

#[derive(Clone, Copy)]
pub(super) struct Limits {
    rows: usize,
    bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            rows: 250_000,
            bytes: 256 * 1024 * 1024,
        }
    }
}

impl Limits {
    pub(super) fn new(rows: usize, bytes: u64) -> Result<Self> {
        if rows == 0 || bytes == 0 || rows > i32::MAX as usize || bytes > u32::MAX as u64 {
            return Err(KallimaError::InvalidArgument(
                "segment limits require 1..=i32::MAX rows and 1..=u32::MAX input bytes".into(),
            ));
        }
        Ok(Self { rows, bytes })
    }
}

pub(super) struct Source<'a> {
    pub segments: &'a [WorkingSegment],
    pub wal: &'a BTreeMap<String, Document>,
    pub catalog: &'a ColumnCatalog,
    pub now: i64,
}

type Slot = Option<(usize, u32)>;

struct MergeCursor<'a> {
    cursor: DocumentCursor<'a>,
    window: Option<RangeFetch>,
}

impl MergeCursor<'_> {
    fn window_bytes(&self) -> usize {
        self.window
            .as_ref()
            .and_then(|f| f.data.as_ref())
            .map_or(0, Bytes::len)
    }

    fn retained_bytes(&self) -> usize {
        self.cursor.retained_bytes() + self.window_bytes()
    }

    // A remote page can be served from either representation. Discard
    // one copy before evicting any reader. A window alone is sufficient
    // to decode and recheck the same frame without another Range.
    fn release_duplicate(&mut self) -> usize {
        let wire = self.window_bytes();
        let decoded = self.cursor.retained_bytes();
        if wire == 0 || decoded == 0 {
            return 0;
        }
        if decoded > wire {
            self.cursor.release_page();
            decoded
        } else {
            self.window = None;
            wire
        }
    }
}

/// Keep one physical input page and at most one private Range window per
/// cursor across interleaved winners. The byte limit includes both layers.
/// A single oversized page may stay live only until we switch readers.
#[derive(Default)]
pub(super) struct MergePages<'a> {
    readers: VecDeque<MergeCursor<'a>>,
    bytes: usize,
    slots: Option<crate::runtime::MemoryReservation>,
}

impl<'a> MergePages<'a> {
    const MAX_BYTES: usize = 96 * 1024 * 1024;
    const MAX_READERS: usize = 128;

    /// A final output cannot revisit the input. Never carry a single
    /// exceptionally large input page across an index build either.
    pub(super) fn before_build(&mut self, final_output: bool) {
        if final_output || self.bytes > Self::MAX_BYTES {
            *self = Self::default();
        }
    }

    fn admit_slot(&mut self, reader: &KcolReader) -> Result<()> {
        if self.readers.len() == Self::MAX_READERS {
            if let Some(evicted) = self.readers.pop_back() {
                self.bytes -= evicted.retained_bytes();
            }
        }
        if self.readers.len() < self.readers.capacity() {
            return Ok(());
        }
        let next = (self.readers.len() * 2).clamp(1, Self::MAX_READERS);
        if let Some(memory) = reader.memory() {
            let bytes = (next * size_of::<MergeCursor<'_>>()) as u64;
            if let Some(slots) = &mut self.slots {
                slots.resize(bytes)?;
            } else {
                self.slots = Some(memory.try_reserve(MemoryPoolKind::CompactionSpill, bytes)?);
            }
        }
        self.readers.reserve_exact(next - self.readers.len());
        Ok(())
    }

    fn load(
        &mut self,
        docs: &MmapDocStore,
        reader: &'a KcolReader,
        idx: u32,
        catalog: &ColumnCatalog,
    ) -> Result<Document> {
        self.load_bounded(docs, reader, idx, catalog, Self::MAX_BYTES)
    }

    fn load_bounded(
        &mut self,
        docs: &MmapDocStore,
        reader: &'a KcolReader,
        idx: u32,
        catalog: &ColumnCatalog,
        capacity: usize,
    ) -> Result<Document> {
        let hit = self
            .readers
            .iter()
            .position(|p| p.cursor.belongs_to(reader));
        let mut cursor = match hit.and_then(|pos| self.readers.remove(pos)) {
            Some(cursor) => {
                self.bytes -= cursor.retained_bytes();
                cursor
            }
            None => {
                if self.bytes > capacity {
                    *self = Self::default();
                }
                self.admit_slot(reader)?;
                MergeCursor {
                    cursor: reader.merge_cursor()?,
                    window: None,
                }
            }
        };
        let doc = cursor.cursor.load_from(idx, catalog, |page| {
            docs.merge_page(page, &mut cursor.window)
        })?;
        self.bytes += cursor.retained_bytes();
        if self.bytes > capacity {
            // Compact the incoming reader first. Otherwise decoding one
            // window evicts the next decoded page in a round-robin merge.
            self.bytes -= cursor.release_duplicate();
            for other in self.readers.iter_mut().rev() {
                if self.bytes <= capacity {
                    break;
                }
                self.bytes -= other.release_duplicate();
            }
        }
        while self.bytes > capacity || self.readers.len() >= Self::MAX_READERS {
            let Some(evicted) = self.readers.pop_back() else {
                break;
            };
            self.bytes -= evicted.retained_bytes();
        }
        self.readers.push_front(cursor);
        Ok(doc)
    }
}

impl<'a> Source<'a> {
    /// The catalog pass needs only attributes and liveness. The output pass
    /// uses the physical winner chosen by the merge, including its original ID.
    pub fn live(
        &self,
        id: &str,
        slot: Slot,
        pages: Option<&mut MergePages<'a>>,
    ) -> Result<Option<Cow<'a, Document>>> {
        let row = if let Some((m, idx)) = slot {
            let docs = &self.segments[m].docs;
            let doc = match (docs.kcol(), pages) {
                (Some(reader), Some(pages)) => Some(pages.load(docs, reader, idx, self.catalog)?),
                (Some(reader), None) => reader.load_doc_projected_with_catalog(
                    idx,
                    false,
                    true,
                    None,
                    Some(self.catalog),
                )?,
                (None, pages) => docs.load_doc_projected_with_catalog(
                    id,
                    pages.is_some(),
                    false,
                    true,
                    None,
                    Some(self.catalog),
                )?,
            };
            doc.map(Cow::Owned)
        } else {
            self.wal.get(id).map(Cow::Borrowed)
        }
        .ok_or_else(|| KallimaError::CorruptArtifact(format!("missing merge input {id}")))?;
        if row.id != id {
            return Err(KallimaError::CorruptArtifact("merge key mismatch".into()));
        }
        Ok(row.is_alive(self.now).then_some(row))
    }
}

/// The vector SPI accepts an infallible callback. Never publish a partition
/// Bloom filter missing tokens because a KCOL page could not be admitted.
pub(super) struct Summaries<'a> {
    reader: &'a KcolReader,
    catalog: &'a ColumnCatalog,
    failure: std::cell::RefCell<Option<KallimaError>>,
}

impl<'a> Summaries<'a> {
    pub(super) fn new(reader: &'a KcolReader, catalog: &'a ColumnCatalog) -> Self {
        Self {
            reader,
            catalog,
            failure: Default::default(),
        }
    }

    pub(super) fn read(&self, idx: u32) -> VectorFilterSummaryRecord {
        let mut failure = self.failure.borrow_mut();
        if failure.is_none() {
            *failure = Some(
                match self.reader.load_doc_projected_with_catalog(
                    idx,
                    false,
                    true,
                    None,
                    Some(self.catalog),
                ) {
                    Ok(Some(doc)) => return extract_doc_filter_summary(&doc, Some(self.catalog)),
                    Ok(None) => {
                        KallimaError::CorruptArtifact(format!("missing staged KCOL row {idx}"))
                    }
                    Err(e) => e,
                },
            );
        }
        VectorFilterSummaryRecord {
            created_at_ms: 0,
            tokens: Vec::new(),
        }
    }

    pub(super) fn check(&self) -> Result<()> {
        self.failure.take().map_or(Ok(()), Err)
    }
}

#[cfg(test)]
#[test]
fn summary_failure_blocks_publication_after_transient_page_oom() -> Result<()> {
    use crate::types::AttrValue;
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("docs.kcol");
    let docs = [AttrValue::I64(1), AttrValue::Bool(true)]
        .into_iter()
        .enumerate()
        .map(|(i, value)| Document {
            id: i.to_string(),
            attributes: BTreeMap::from([("k".into(), value)]),
            ..Default::default()
        })
        .collect::<Vec<_>>();
    write_kcol_with_catalog(&docs, &path, None)?;
    let memory = MemoryManager::new(1 << 20);
    let reader =
        KcolReader::open_accounted(&path, false, None, &memory, MemoryPoolKind::CompactionSpill)?;
    let catalog = ColumnCatalog::default();
    let summaries = Summaries::new(&reader, &catalog);
    let before = memory.used_bytes();
    memory.inject_oom_after(0);
    assert!(summaries.read(0).tokens.is_empty());
    assert!(summaries.read(1).tokens.is_empty());
    assert!(matches!(
        summaries.check(),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(memory.used_bytes(), before);
    assert!(!summaries.read(0).tokens.is_empty());
    summaries.check()
}

pub(super) struct Vectors<'a> {
    pub primary: &'a HashMap<String, VectorSource>,
    pub named: &'a HashMap<String, BTreeMap<String, VectorSource>>,
    pub inherited: &'a HashMap<String, (usize, u32)>,
    pub dimension: Option<usize>,
    pub dimensions: &'a BTreeMap<String, usize>,
    pub spaces: &'a BTreeSet<String>,
}

pub(super) struct Row<'a> {
    doc: Cow<'a, Document>,
    primary: VectorSource,
    named: Vec<VectorSource>,
    bytes: u64,
}

struct Counter(u64);
impl Write for Counter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len() as u64);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn vector_bytes(src: VectorSource, dim: Option<usize>) -> Result<u64> {
    if matches!(src, VectorSource::None) {
        return Ok(4);
    }
    let dim = dim
        .filter(|d| *d > 0)
        .ok_or_else(|| KallimaError::CorruptArtifact("missing merge vector dimension".into()))?;
    Ok((dim as u64).saturating_mul(4).saturating_add(4))
}

fn from_slot(slot: Slot) -> VectorSource {
    slot.map_or(VectorSource::None, |(seg_idx, doc_idx)| {
        VectorSource::SegmentSlot { seg_idx, doc_idx }
    })
}

impl Vectors<'_> {
    pub fn row<'a>(
        &self,
        doc: Cow<'a, Document>,
        slot: Slot,
        inputs: &mut vector_inputs::Inputs,
    ) -> Result<Row<'a>> {
        let mut counter = Counter(0);
        serde_json::to_writer(&mut counter, &doc)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?;
        let key = &doc.id;
        let src = if slot.is_some() {
            from_slot(slot)
        } else {
            self.primary.get(key).copied().unwrap_or(VectorSource::None)
        };
        let primary = inputs.resolve(None, src)?;
        let mut bytes = counter
            .0
            .saturating_add(vector_bytes(primary, self.dimension)?);
        let mut named = Vec::with_capacity(self.spaces.len());
        for space in self.spaces {
            let src = if slot.is_some() {
                from_slot(slot)
            } else {
                self.named
                    .get(key)
                    .and_then(|map| map.get(space))
                    .copied()
                    .unwrap_or_else(|| from_slot(self.inherited.get(key).copied()))
            };
            let src = inputs.resolve(Some(space), src)?;
            bytes = bytes.saturating_add(vector_bytes(src, self.dimensions.get(space).copied())?);
            named.push(src);
        }
        Ok(Row {
            doc,
            primary,
            named,
            bytes,
        })
    }
}

pub(super) struct Chunk<'a> {
    pub docs: Vec<Document>,
    pub primary: Vec<VectorSource>,
    pub named: BTreeMap<String, Vec<VectorSource>>,
    pub lookahead: u64,
    bytes: u64,
    heap: u64,
    writer: u64,
    held: &'a mut crate::runtime::MemoryReservation,
}

impl<'a> Chunk<'a> {
    pub fn new(
        spaces: &BTreeSet<String>,
        held: &'a mut crate::runtime::MemoryReservation,
        writer: u64,
    ) -> Self {
        Self {
            docs: Vec::new(),
            primary: Vec::new(),
            named: spaces.iter().cloned().map(|s| (s, Vec::new())).collect(),
            bytes: 0,
            heap: 0,
            lookahead: 0,
            writer,
            held,
        }
    }

    // Writers start after dropping the input, so reuse their allowance.
    // Charge vector source descriptors and slot tables, not spilled payloads.
    fn admit(&mut self, cap: usize, heap: u64) -> Result<()> {
        let width = size_of::<Document>()
            + size_of::<i32>()
            + (1 + self.named.len()) * (size_of::<VectorSource>() + 2 * size_of::<u32>());
        let live = heap + cap.max(2) as u64 * width as u64 + self.lookahead;
        self.held.resize(self.writer.max(live))
    }

    pub fn push<'d>(&mut self, row: Row<'d>, limits: Limits) -> Result<Option<Row<'d>>> {
        if row.bytes > limits.bytes {
            return Err(KallimaError::ResourceExhausted {
                pool: "compaction_row",
                requested: row.bytes,
                available: limits.bytes,
            });
        }
        let owned = crate::cache::delta::estimate_document_heap_bytes(&row.doc);
        let cap = self.docs.capacity();
        if self.docs.len() >= limits.rows || self.bytes > limits.bytes - row.bytes {
            let pending_heap = if matches!(&row.doc, Cow::Owned(_)) {
                owned
            } else {
                0
            };
            self.lookahead =
                (pending_heap + row.named.capacity() * size_of::<VectorSource>()) as u64;
            self.admit(cap, self.heap)?;
            return Ok(Some(row));
        }
        let heap = self.heap + (owned - size_of::<Document>()) as u64;
        if self.docs.len() == cap {
            let next = (cap * 2).max(4).min(limits.rows);
            self.admit(next, heap)?;
            self.docs.reserve_exact(next - cap);
            self.primary.reserve_exact(next - cap);
            for col in self.named.values_mut() {
                col.reserve_exact(next - cap);
            }
        } else {
            self.admit(cap, heap)?;
        }
        self.heap = heap;
        self.bytes += row.bytes;
        // Clone borrowed WAL documents only after their batch has been admitted.
        self.docs.push(row.doc.into_owned());
        self.primary.push(row.primary);
        for (col, src) in self.named.values_mut().zip(row.named) {
            col.push(src);
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(len: usize) -> Row<'static> {
        Row {
            doc: Cow::Owned(Document {
                text: Some("x".repeat(len)),
                ..Default::default()
            }),
            primary: VectorSource::SpillOffset {
                offset: 0,
                dim: 16_384,
            },
            named: vec![],
            bytes: (len + 65_536) as u64,
        }
    }

    #[test]
    fn input_reuses_writer_and_counts_pending_but_not_spilled_values() -> Result<()> {
        let memory = MemoryManager::new(16_384);
        let mut guard = memory.try_reserve(MemoryPoolKind::CompactionSpill, 4096)?;
        let mut chunk = Chunk::new(&BTreeSet::new(), &mut guard, 4096);
        let limits = Limits::new(1, 1 << 20)?;
        assert!(chunk.push(row(100), limits)?.is_none());
        assert_eq!(memory.used_bytes(), 4096);
        let pending = chunk.push(row(6000), limits)?.unwrap();
        assert!(memory.used_bytes() > 6000);
        drop(chunk);
        let mut next = Chunk::new(&BTreeSet::new(), &mut guard, 4096);
        assert!(next.push(pending, limits)?.is_none());
        assert!(memory.used_bytes() < 8192);
        drop(next);
        drop(guard);
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn rejected_growth_leaves_input_empty_and_drops_on_error() -> Result<()> {
        let memory = MemoryManager::new(16_384);
        let mut guard = memory.try_reserve(MemoryPoolKind::CompactionSpill, 1024)?;
        let mut chunk = Chunk::new(&BTreeSet::new(), &mut guard, 1024);
        memory.inject_oom_after(0);
        assert!(matches!(
            chunk.push(row(8000), Limits::default()),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(chunk.docs.capacity(), 0);
        assert_eq!(memory.used_bytes(), 1024);
        drop(chunk);
        drop(guard);
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }
}
