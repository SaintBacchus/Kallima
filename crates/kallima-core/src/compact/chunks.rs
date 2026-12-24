//! The merge holds one output batch and, at the cut, one lookahead row.
//! Count source bytes before building backend-specific indexes.
use super::*;
use crate::schema::ColumnCatalog;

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

impl Source<'_> {
    pub fn live(&self, id: &str, slot: Slot) -> Result<Option<Cow<'_, Document>>> {
        let row = if let Some((m, _)) = slot {
            self.segments[m]
                .docs
                .load_doc_with_vector_and_catalog(id, false, Some(self.catalog))?
                .map(Cow::Owned)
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
