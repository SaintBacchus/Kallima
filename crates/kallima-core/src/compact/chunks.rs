//! The merge holds one output batch and, at the cut, one lookahead row.
//! Count source bytes before building backend-specific indexes.
use super::*;
use crate::schema::ColumnCatalog;
use crate::storage::kcol::DocumentCursor;
use std::collections::VecDeque;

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

/// Keep hot input pages across interleaved merge winners. Bound both the
/// number of readers and the decoded bytes, independent of segment count.
/// A single oversized page may stay live only until we switch readers.
#[derive(Default)]
pub(super) struct MergePages<'a> {
    readers: VecDeque<DocumentCursor<'a>>,
    bytes: usize,
}

impl<'a> MergePages<'a> {
    const MAX_BYTES: usize = 8 * 1024 * 1024;
    const MAX_READERS: usize = 16;

    /// A final output cannot revisit the input. Never carry a single
    /// exceptionally large input page across an index build either.
    pub(super) fn before_build(&mut self, final_output: bool) {
        if final_output || self.bytes > Self::MAX_BYTES {
            self.readers.clear();
            self.bytes = 0;
        }
    }

    fn load(
        &mut self,
        reader: &'a KcolReader,
        idx: u32,
        catalog: &ColumnCatalog,
    ) -> Result<Document> {
        let hit = self.readers.iter().position(|p| p.belongs_to(reader));
        let mut cursor = match hit.and_then(|pos| self.readers.remove(pos)) {
            Some(cursor) => {
                self.bytes -= cursor.retained_bytes();
                cursor
            }
            None => {
                if self.bytes > Self::MAX_BYTES {
                    *self = Self::default();
                }
                reader.document_cursor()?
            }
        };
        let doc = cursor.load(idx, catalog)?;
        self.bytes += cursor.retained_bytes();
        while self.bytes > Self::MAX_BYTES || self.readers.len() >= Self::MAX_READERS {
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
                (Some(reader), Some(pages)) => Some(pages.load(reader, idx, self.catalog)?),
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

pub(super) struct Vectors<'a> {
    pub primary: &'a HashMap<String, VectorSource>,
    pub named: &'a HashMap<String, BTreeMap<String, VectorSource>>,
    pub inherited: &'a HashMap<String, (usize, u32)>,
    pub dimension: Option<usize>,
    pub dimensions: &'a BTreeMap<String, usize>,
    pub spaces: &'a BTreeSet<String>,
}

pub(super) struct Row {
    doc: Document,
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

fn checked(src: VectorSource, reader: impl Fn(usize, u32) -> bool) -> VectorSource {
    match src {
        VectorSource::SegmentSlot { seg_idx, doc_idx } if !reader(seg_idx, doc_idx) => {
            VectorSource::None
        }
        _ => src,
    }
}

fn from_slot(slot: Slot) -> VectorSource {
    slot.map_or(VectorSource::None, |(seg_idx, doc_idx)| {
        VectorSource::SegmentSlot { seg_idx, doc_idx }
    })
}

impl Vectors<'_> {
    pub fn row(
        &self,
        doc: Document,
        slot: Slot,
        primary_readers: &HashMap<usize, SegmentDocsVecFileReader>,
        named_readers: &HashMap<(usize, String), SegmentDocsVecFileReader>,
    ) -> Result<Row> {
        let mut counter = Counter(0);
        serde_json::to_writer(&mut counter, &doc)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?;
        let key = &doc.id;
        let src = if slot.is_some() {
            from_slot(slot)
        } else {
            self.primary.get(key).copied().unwrap_or(VectorSource::None)
        };
        let primary = checked(src, |m, i| {
            primary_readers.get(&m).is_some_and(|r| r.has_vector(i))
        });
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
            let src = checked(src, |m, i| {
                named_readers
                    .get(&(m, space.clone()))
                    .is_some_and(|r| r.has_vector(i))
            });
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

#[derive(Default)]
pub(super) struct Chunk {
    pub docs: Vec<Document>,
    pub primary: Vec<VectorSource>,
    pub named: BTreeMap<String, Vec<VectorSource>>,
    bytes: u64,
}

impl Chunk {
    pub fn new(spaces: &BTreeSet<String>) -> Self {
        Self {
            named: spaces.iter().cloned().map(|s| (s, Vec::new())).collect(),
            ..Self::default()
        }
    }

    pub fn push(&mut self, row: Row, limits: Limits) -> Result<Option<Row>> {
        if row.bytes > limits.bytes {
            return Err(KallimaError::ResourceExhausted {
                pool: "compaction_row",
                requested: row.bytes,
                available: limits.bytes,
            });
        }
        if self.docs.len() >= limits.rows || self.bytes > limits.bytes - row.bytes {
            return Ok(Some(row));
        }
        self.bytes += row.bytes;
        self.docs.push(row.doc);
        self.primary.push(row.primary);
        for (col, src) in self.named.values_mut().zip(row.named) {
            col.push(src);
        }
        Ok(None)
    }
}
