//! Optional immutable vector-space directory. Copy the exact coarse bytes of
//! each eligible index. A missing route means use the ordinary KSEG probe.
//! Never suppress a segment, change nprobe, or skip the active delete mask.
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;

use crate::error::{KallimaError, Result};
use crate::index::vector::ivf_rabitq::{KrbqCoarseIndex, KrbqHeader};
use crate::runtime::{
    check_current_interrupt_now, MemoryManager, MemoryPoolKind, MemoryReservation,
};
use crate::storage::kseg::{
    named_vec_artifact_file, EntryEncoding, KsegEntrySpec, KsegV2Footer, VEC_ARTIFACT_FILE,
};
use crate::storage::manifest::{Manifest, SegmentRef};
use crate::types::DistanceMetric;

// The caller checks the bound BEFORE a Range GET, and then requires the
// directory length and CRC32 from the same immutable manifest reference.
pub(crate) use crate::storage::manifest::MAX_NAVIGATION_BYTES as MAX_BYTES;
use crate::storage::manifest::MAX_NAVIGATION_SEGMENTS as MAX_SEGMENTS;
const MAGIC: &[u8; 8] = b"KNAV\x01\0\0\0";

fn invalid() -> KallimaError {
    KallimaError::CorruptArtifact("invalid vector navigation directory".into())
}

struct Buffer {
    bytes: Vec<u8>,
    held: MemoryReservation,
}

impl AsRef<[u8]> for Buffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Buffer {
    fn reserve(&mut self, extra: usize) -> Result<()> {
        let len = self
            .bytes
            .len()
            .checked_add(extra)
            .filter(|n| *n <= MAX_BYTES)
            .ok_or_else(invalid)?;
        let old = self.bytes.capacity();
        if len > old {
            // A moving realloc can hold both buffers simultaneously.
            let next = len.max(old.saturating_mul(2)).min(MAX_BYTES);
            self.held.grow(next as u64)?;
            self.bytes
                .try_reserve_exact(next - self.bytes.len())
                .map_err(|_| invalid())?;
            self.held.shrink(old as u64);
        }
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<()> {
        let len = u16::try_from(text.len()).map_err(|_| invalid())?;
        self.reserve(2 + text.len())?;
        self.bytes.extend(len.to_le_bytes());
        self.bytes.extend_from_slice(text.as_bytes());
        Ok(())
    }

    fn word(&mut self, value: u64) -> Result<()> {
        self.reserve(8)?;
        self.bytes.extend(value.to_le_bytes());
        Ok(())
    }
}

fn dimension(view: &Manifest, space: Option<&str>) -> Result<usize> {
    match space {
        Some(s) => view.named_vector_dims.get(s).copied(),
        None => view.vector_dim,
    }
    .filter(|d| *d > 0)
    .ok_or_else(invalid)
}

// Compare the actual ordered identity, not only a checksum or epoch. The
// runtime generation is #[serde(skip)] in Manifest and must be explicit.
fn binding(
    view: &Manifest,
    space: Option<&str>,
    memory: &Arc<MemoryManager>,
    pool: MemoryPoolKind,
) -> Result<Buffer> {
    if !(2..=MAX_SEGMENTS).contains(&view.segments.len())
        || space == Some("")
        || view.generation.as_deref() == Some("")
    {
        return Err(invalid());
    }
    let mut out = Buffer {
        bytes: Vec::new(),
        held: memory.try_reserve(pool, 0)?,
    };
    out.reserve(128)?;
    out.bytes.extend_from_slice(MAGIC);
    out.text(&view.namespace_id)?;
    out.text(view.generation.as_deref().unwrap_or_default())?;
    out.word(view.epoch)?;
    out.word(view.compacted_wal_seq)?;
    out.text(space.unwrap_or_default())?;
    out.word(dimension(view, space)? as u64)?;
    out.word(match view.distance_metric {
        DistanceMetric::Cosine => 1,
        DistanceMetric::Dot => 2,
        DistanceMetric::L2 => 3,
    })?;
    out.word(view.segments.len() as u64)?;
    for seg in &view.segments {
        out.text(&seg.seg_id)?;
        out.text(&seg.vector_engine)?;
        out.word(seg.size_bytes)?;
        out.word(seg.doc_count as u64)?;
        out.word(seg.del_gen)?;
        out.word(seg.deleted_count as u64)?;
        out.word(seg.vector_nlist.map_or(u64::MAX, |n| n as u64))?;
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Entry {
    offset: u64,
    len: u64,
    crc: u32,
}

impl From<&KsegEntrySpec> for Entry {
    fn from(spec: &KsegEntrySpec) -> Self {
        Self {
            offset: spec.offset,
            len: spec.raw_len,
            crc: spec.crc32,
        }
    }
}

struct Route {
    ordinal: usize,
    entry: Entry,
    vectors: usize,
    prefix: Range<usize>,
}

fn artifact_name(space: Option<&str>) -> String {
    space.map_or_else(|| VEC_ARTIFACT_FILE.to_owned(), named_vec_artifact_file)
}

impl Route {
    fn agrees(&self, view: &Manifest, space: Option<&str>, footer: &KsegV2Footer) -> bool {
        let seg = &view.segments[self.ordinal];
        let meta = &footer.meta;
        let Some(spec) = footer.entry(&artifact_name(space)) else {
            return false;
        };
        let shape = match space {
            None => meta.vector_dim.map(|d| (d, meta.vector_count)),
            Some(name) => meta
                .named_vector_spaces
                .get(name)
                .map(|s| (s.vector_dim, s.vector_count)),
        };
        meta.seg_id == seg.seg_id
            && meta.vector_engine == seg.vector_engine
            && meta.doc_count == seg.doc_count
            && meta.distance_metric == view.distance_metric
            && shape == dimension(view, space).ok().map(|d| (d, self.vectors))
            && spec.encoding == EntryEncoding::Raw
            && spec.offset == self.entry.offset
            && spec.raw_len == self.entry.len
            && spec.compressed_len == self.entry.len
            && spec.crc32 == self.entry.crc
    }

    fn check(
        view: &Manifest,
        space: Option<&str>,
        ordinal: usize,
        entry: Entry,
        data: &[u8],
        start: usize,
        memory: &Arc<MemoryManager>,
    ) -> Result<Self> {
        check_current_interrupt_now()?;
        let seg = view.segments.get(ordinal).ok_or_else(invalid)?;
        let h = KrbqHeader::parse(data)?;
        // Tiny indexes have a separate offset-table validation in the
        // ordinary probe. Keep them on that path, including on upgrades.
        if entry.len <= 32 << 10
            || entry
                .offset
                .checked_add(entry.len)
                .is_none_or(|end| end > seg.size_bytes)
            || h.coarse_prefix_bytes() != data.len()
            || data.len() as u64 >= entry.len
            || h.num_vecs == 0
            || h.num_vecs > seg.doc_count
            || h.dim != dimension(view, space)?
            || h.metric != view.distance_metric
            || h.bits.engine_id() != seg.vector_engine
            || (space.is_none() && seg.vector_nlist.is_some_and(|n| n != h.nlist))
        {
            return Err(invalid());
        }
        h.id_bytes_len(entry.len)?;
        let _decode = memory.try_reserve(MemoryPoolKind::InflightIo, 3 * data.len() as u64)?;
        // This validates flat directory extents and hierarchical L1/L2
        // descriptors using the SAME parser as the normal Range reader.
        KrbqCoarseIndex::from_prefix_bytes(data)?;
        Ok(Self {
            ordinal,
            entry,
            vectors: h.num_vecs,
            prefix: start..start + data.len(),
        })
    }
}

mod write;
pub(crate) use write::Writer;

pub(crate) struct Directory<'a> {
    view: &'a Manifest,
    space: Option<&'a str>,
    bytes: Bytes,
    records: HashMap<&'a str, Route>,
    _index: MemoryReservation,
}

fn read<const N: usize>(cursor: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = (*cursor).split_at_checked(N).ok_or_else(invalid)?;
    *cursor = rest;
    head.try_into().map_err(|_| invalid())
}

impl<'a> Directory<'a> {
    /// Bytes already own the transport reservation. Construct the index
    /// atomically. On any error discard it, never install a partial route.
    pub(crate) fn open(
        view: &'a Manifest,
        space: Option<&'a str>,
        bytes: Bytes,
        expected_len: u64,
        expected_crc: u32,
        memory: &Arc<MemoryManager>,
    ) -> Result<Self> {
        if bytes.len() > MAX_BYTES
            || expected_len != bytes.len() as u64
            || crc32fast::hash(&bytes) != expected_crc
        {
            return Err(invalid());
        }
        let identity = binding(view, space, memory, MemoryPoolKind::InflightIo)?;
        let mut cursor = bytes
            .strip_prefix(&identity.bytes[..])
            .ok_or_else(invalid)?;
        drop(identity);
        let index =
            memory.try_reserve(MemoryPoolKind::InflightIo, view.segments.len() as u64 * 256)?;
        let mut records = HashMap::with_capacity(view.segments.len());
        let mut last = None;
        while !cursor.is_empty() {
            let ordinal = u32::from_le_bytes(read(&mut cursor)?) as usize;
            if last.is_some_and(|i| i >= ordinal) {
                return Err(invalid());
            }
            let seg = view.segments.get(ordinal).ok_or_else(invalid)?;
            let entry = Entry {
                offset: u64::from_le_bytes(read(&mut cursor)?),
                len: u64::from_le_bytes(read(&mut cursor)?),
                crc: u32::from_le_bytes(read(&mut cursor)?),
            };
            let n = u32::from_le_bytes(read(&mut cursor)?) as usize;
            let start = bytes.len() - cursor.len();
            let (data, rest) = cursor.split_at_checked(n).ok_or_else(invalid)?;
            let route = Route::check(view, space, ordinal, entry, data, start, memory)?;
            if records.insert(seg.seg_id.as_str(), route).is_some() {
                return Err(invalid());
            }
            cursor = rest;
            last = Some(ordinal);
        }
        if records.len() < 2 {
            return Err(invalid());
        }
        Ok(Self {
            view,
            space,
            bytes,
            records,
            _index: index,
        })
    }

    /// Call only within the hydration of this bound view. The independent
    /// KSEG footer must confirm the exact physical entry before installation.
    pub(crate) fn prefix(&self, segment: &SegmentRef, footer: &KsegV2Footer) -> Option<&[u8]> {
        let route = self.records.get(segment.seg_id.as_str())?;
        if &self.view.segments[route.ordinal] != segment
            || !route.agrees(self.view, self.space, footer)
        {
            return None;
        }
        self.bytes.get(route.prefix.clone())
    }
}

#[cfg(test)]
mod tests;
