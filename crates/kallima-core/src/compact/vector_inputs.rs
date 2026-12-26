//! Keep a bounded window for every participating vector column. Interleaved
//! IDs may revisit every segment before reading the second row of any one.
//! A small LRU of segment readers would cause one GET for nearly every row.
use super::*;
use crate::runtime::{check_current_interrupt_now, MemoryReservation};
use crate::storage::kseg::{EntryEncoding, KsegEntrySpec, KsegV2Footer};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path as ObjPath;
use std::ops::Range;

const HEADER: u64 = DOCS_VEC_HEADER_SIZE as u64;

fn invalid() -> KallimaError {
    KallimaError::CorruptArtifact("invalid compaction KDVC input".into())
}

fn named_space(file: &str) -> Option<&str> {
    file.strip_prefix("docs_vec.")?
        .strip_suffix(".bin")
        .filter(|s| !s.is_empty())
}

struct Io {
    storage: Arc<StorageClient>,
    runtime: tokio::runtime::Handle,
    memory: Arc<MemoryManager>,
    slots: u64,
    rows: u64,
}

#[derive(Default)]
struct Page {
    start: u64,
    bytes: Bytes,
}

impl Page {
    fn slice(&self, start: u64, n: usize) -> Option<&[u8]> {
        let i = usize::try_from(start.checked_sub(self.start)?).ok()?;
        self.bytes.get(i..i.checked_add(n)?)
    }
}

#[derive(Default)]
struct Checksum {
    next: u64,
    state: crc32fast::Hasher,
}

impl Checksum {
    fn observe(&mut self, page: &Page) {
        if page.start == self.next {
            self.state.update(&page.bytes);
            self.next += page.bytes.len() as u64;
        }
    }
}

struct Remote {
    key: ObjPath,
    entry: KsegEntrySpec,
    docs: usize,
    count: usize,
    dim: usize,
    // Retained prefix segments supply only individual inherited WAL rows.
    sparse: bool,
    slots: Page,
    rows: Page,
    metadata_crc: Checksum,
    data_crc: Checksum,
}

impl Remote {
    fn new(
        key: ObjPath,
        entry: &KsegEntrySpec,
        footer: &KsegV2Footer,
        sparse: bool,
    ) -> Result<Self> {
        let docs = footer.meta.doc_count;
        let (count, dimension) = match named_space(&entry.name) {
            Some(space) => {
                let shape = footer
                    .meta
                    .named_vector_spaces
                    .get(space)
                    .ok_or_else(invalid)?;
                (shape.vector_count, Some(shape.vector_dim))
            }
            None => (footer.meta.vector_count, footer.meta.vector_dim),
        };
        if count == 0
            || count > docs
            || docs > u32::MAX as usize
            || entry.offset.checked_add(entry.compressed_len).is_none()
            || entry.encoding == EntryEncoding::TarZstd
            || (entry.encoding == EntryEncoding::Raw && entry.compressed_len != entry.raw_len)
        {
            return Err(invalid());
        }
        // Historical writers could omit the primary dimension. The exact
        // extent must agree with both the header and any declared dimension.
        let start = HEADER + docs as u64 * 4;
        let payload = entry.raw_len.checked_sub(start).ok_or_else(invalid)?;
        let stride = count as u64 * 4;
        let dim = usize::try_from(payload / stride).map_err(|_| invalid())?;
        if !payload.is_multiple_of(stride)
            || dim == 0
            || dim > u32::MAX as usize
            || dim.checked_mul(4).is_none()
            || dimension.is_some_and(|d| d != dim)
        {
            return Err(invalid());
        }
        Ok(Self {
            key,
            entry: entry.clone(),
            docs,
            count,
            dim,
            sparse,
            slots: Page::default(),
            rows: Page::default(),
            metadata_crc: Checksum::default(),
            data_crc: Checksum {
                next: start,
                ..Default::default()
            },
        })
    }

    fn check_header(&self, header: &[u8]) -> Result<()> {
        if header.len() < DOCS_VEC_HEADER_SIZE
            || &header[..4] != DOCS_VEC_MAGIC
            || header[4..8] != 1u32.to_le_bytes()
            || header[8..12] != (self.dim as u32).to_le_bytes()
            || header[12..16] != (self.docs as u32).to_le_bytes()
            || header[16..20] != (self.count as u32).to_le_bytes()
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn row(&self, slot: u32) -> u64 {
        HEADER + self.docs as u64 * 4 + slot as u64 * self.dim as u64 * 4
    }

    async fn range(&self, io: &Io, range: Range<u64>) -> Result<Bytes> {
        let len = range.end - range.start;
        let start = self.entry.offset;
        check_current_interrupt_now()?;
        io.storage
            .get_range_with_priority(
                &self.key,
                start + range.start..start + range.end,
                IoPriority::Background,
            )
            .await?
            .filter(|bytes| bytes.len() as u64 == len)
            .ok_or_else(invalid)
    }

    async fn page(&self, io: &Io, mut range: Range<u64>) -> Result<Page> {
        if range.start >= range.end || range.end > self.entry.raw_len {
            return Err(invalid());
        }
        if self.entry.encoding == EntryEncoding::Raw {
            let start = range.start;
            let bytes = self.range(io, range).await?;
            return Ok(Page { start, bytes });
        }
        // Older compressed entries have one CRC and no seek table. Verify
        // the complete wire stream, but keep only the requested decoded
        // region unless the entire column fits both of its window shares.
        let wire = self.range(io, 0..self.entry.compressed_len).await?;
        if crc32fast::hash(&wire) != self.entry.crc32 {
            return Err(invalid());
        }
        if self.entry.raw_len <= io.slots + io.rows {
            range = 0..self.entry.raw_len;
        }
        let n = range.end - range.start;
        let reservation = io.memory.try_reserve(MemoryPoolKind::CompactionSpill, n)?;
        let mut decoder = zstd::Decoder::with_buffer(wire.as_ref()).map_err(|_| invalid())?;
        decoder.window_log_max(23)?;
        let skip = |r: &mut dyn Read, len: u64| -> Result<()> {
            if std::io::copy(&mut r.take(len), &mut std::io::sink()).map_err(|_| invalid())? != len
            {
                return Err(invalid());
            }
            Ok(())
        };
        if range.start != 0 {
            let mut header = [0; DOCS_VEC_HEADER_SIZE];
            decoder.read_exact(&mut header).map_err(|_| invalid())?;
            self.check_header(&header)?;
            skip(
                &mut decoder,
                range.start.checked_sub(HEADER).ok_or_else(invalid)?,
            )?;
        }
        let mut raw = vec![0; usize::try_from(n).map_err(|_| invalid())?];
        decoder.read_exact(&mut raw).map_err(|_| invalid())?;
        skip(&mut decoder, self.entry.raw_len - range.end)?;
        if decoder.read(&mut [0]).map_err(|_| invalid())? != 0 {
            return Err(invalid());
        }
        struct Decoded {
            raw: Vec<u8>,
            _charge: MemoryReservation,
        }
        impl AsRef<[u8]> for Decoded {
            fn as_ref(&self) -> &[u8] {
                &self.raw
            }
        }
        Ok(Page {
            start: range.start,
            bytes: Bytes::from_owner(Decoded {
                raw,
                _charge: reservation,
            }),
        })
    }

    fn resolve(&mut self, io: &Io, seg_idx: usize, doc: u32) -> Result<VectorSource> {
        if doc as usize >= self.docs {
            return Err(invalid());
        }
        let offset = HEADER + doc as u64 * 4;
        if self.slots.slice(offset, 4).is_none() {
            let first = self.slots.bytes.is_empty();
            let n = if self.sparse {
                1
            } else {
                (io.slots / 4).max(1)
            };
            let from = doc as u64 / n * n;
            let start = if from == 0 { 0 } else { HEADER + from * 4 };
            let stop = (HEADER + (from + n) * 4).min(self.row(0));
            self.slots = Page::default();
            let page = io.runtime.block_on(async {
                if first && start != 0 && self.entry.encoding == EntryEncoding::Raw {
                    let (header, page) = if io.storage.io_config().max_parallel_ranges > 1 {
                        tokio::try_join!(self.range(io, 0..HEADER), self.page(io, start..stop))?
                    } else {
                        (
                            self.range(io, 0..HEADER).await?,
                            self.page(io, start..stop).await?,
                        )
                    };
                    self.check_header(&header)?;
                    Ok::<_, KallimaError>(page)
                } else {
                    self.page(io, start..stop).await
                }
            })?;
            if page.start == 0 {
                self.check_header(&page.bytes)?;
                // Reject a missing vector before skipping its data window.
                // The whole-entry CRC alone cannot protect that case, since
                // only rows with nonnegative slots are subsequently fetched.
                let bytes = self.docs.checked_mul(4).ok_or_else(invalid)?;
                if let Some(table) = page.slice(HEADER, bytes) {
                    let present = table
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|&&slot| i32::from_le_bytes(slot) >= 0)
                        .count();
                    if present != self.count {
                        return Err(invalid());
                    }
                }
            }
            self.metadata_crc.observe(&page);
            self.verify_complete()?;
            self.slots = page;
        }
        let slot = i32::from_le_bytes(
            self.slots
                .slice(offset, 4)
                .ok_or_else(invalid)?
                .try_into()
                .map_err(|_| invalid())?,
        );
        match slot {
            -1 if self.count < self.docs => Ok(VectorSource::None),
            i if i >= 0 && (i as usize) < self.count => Ok(VectorSource::RemoteSlot {
                seg_idx,
                slot: i as u32,
            }),
            _ => Err(invalid()),
        }
    }

    fn cached(&self, slot: u32) -> Option<&[u8]> {
        let pos = self.row(slot);
        self.rows
            .slice(pos, self.dim * 4)
            .or_else(|| self.slots.slice(pos, self.dim * 4))
    }

    fn row_page(&self, io: &Io, slot: u32) -> Range<u64> {
        let n = if self.sparse {
            1
        } else {
            (io.rows / (self.dim as u64 * 4)).max(1)
        };
        let from = slot as u64 / n * n;
        self.row(from as u32)..self.row((from + n).min(self.count as u64) as u32)
    }

    fn verify_complete(&self) -> Result<()> {
        // Full ordered coverage has a verifiable CRC even when windows of
        // slots and payload arrived interleaved. A sparse inheritance read
        // has no independent row CRC in this format.
        if self.entry.encoding == EntryEncoding::Raw
            && self.metadata_crc.next == self.row(0)
            && self.data_crc.next == self.entry.raw_len
        {
            let mut state = self.metadata_crc.state.clone();
            state.combine(&self.data_crc.state);
            if state.finalize() != self.entry.crc32 {
                return Err(invalid());
            }
        }
        Ok(())
    }

    fn accept_rows(&mut self, page: Page) -> Result<()> {
        self.data_crc.observe(&page);
        self.verify_complete()?;
        self.rows = page;
        Ok(())
    }
}

enum Column {
    Local(SegmentDocsVecFileReader),
    Remote(Box<Remote>),
}

// An intact slot count does not rule out a permuted table or a bit flip in
// the payload. Check the same open file the merge will use before admitting
// any of its rows. Zstd entries have only a checksum of the compressed wire.
fn verify_local(
    local: &mut SegmentDocsVecFileReader,
    entry: &KsegEntrySpec,
    memory: &Arc<MemoryManager>,
) -> Result<()> {
    if entry.raw_len != local.file.metadata()?.len() {
        return Err(invalid());
    }
    if entry.encoding == EntryEncoding::Zstd {
        return Ok(());
    }
    if entry.encoding != EntryEncoding::Raw || entry.compressed_len != entry.raw_len {
        return Err(invalid());
    }
    let window = entry.raw_len.min(64 << 10);
    let _held = memory.try_reserve(MemoryPoolKind::CompactionSpill, window)?;
    let mut buf = vec![0; window as usize];
    let mut crc = crc32fast::Hasher::new();
    local.file.rewind()?;
    let mut left = entry.raw_len;
    while left > 0 {
        check_current_interrupt_now()?;
        let n = left.min(window) as usize;
        local.file.read_exact(&mut buf[..n])?;
        crc.update(&buf[..n]);
        left -= n as u64;
    }
    if crc.finalize() != entry.crc32 {
        return Err(invalid());
    }
    Ok(())
}

type Readers = HashMap<usize, Column>;

pub(super) struct Inputs {
    io: Io,
    primary: Readers,
    named: BTreeMap<String, Readers>,
}

impl Inputs {
    pub(super) fn new(storage: Arc<StorageClient>, memory: Arc<MemoryManager>) -> Result<Self> {
        Ok(Self {
            io: Io {
                storage,
                memory,
                runtime: tokio::runtime::Handle::try_current()
                    .map_err(|err| KallimaError::Storage(err.to_string()))?,
                slots: 0,
                rows: 0,
            },
            primary: Readers::new(),
            named: BTreeMap::new(),
        })
    }

    pub(super) fn add(
        &mut self,
        ns: &str,
        idx: usize,
        segment: &WorkingSegment,
        dir: &Path,
        sparse: bool,
    ) -> Result<()> {
        let file = dir.join(crate::storage::kseg::KSEG_V2_FOOTER_CACHE_FILE);
        let _footer_bytes = if file.try_exists()? {
            Some(self.io.memory.try_reserve(
                MemoryPoolKind::CompactionSpill,
                file.metadata()?.len().saturating_mul(3),
            )?)
        } else {
            None
        };
        let footer = read_cached_kseg_v2_footer(dir)?;
        let names = if let Some(f) = &footer {
            if f.meta.doc_count != segment.seg_ref.doc_count
                || (f.meta.vector_count > 0 && !f.has_entry(DOCS_VEC_FILE))
                || f.meta.named_vector_spaces.iter().any(|(space, shape)| {
                    shape.vector_count > 0 && !f.has_entry(&named_docs_vec_file(space))
                })
            {
                return Err(invalid());
            }
            f.entries.iter().map(|e| e.name.clone()).collect::<Vec<_>>()
        } else {
            if !dir
                .join(crate::storage::kseg::DOCS_JSONL_FILE)
                .try_exists()?
            {
                return Err(invalid());
            }
            fs::read_dir(dir)?
                .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
                .collect::<std::io::Result<Vec<_>>>()?
        };
        for name in names {
            let readers = if name == DOCS_VEC_FILE {
                &mut self.primary
            } else if let Some(space) = named_space(&name) {
                self.named.entry(space.to_owned()).or_default()
            } else {
                continue;
            };
            let local = SegmentDocsVecFileReader::open_path_if_exists(
                &dir.join(&name),
                &self.io.memory,
                segment.lease.as_ref(),
            )?;
            let column = if let Some(mut local) = local {
                if local.vec_slots.len() != segment.seg_ref.doc_count {
                    return Err(invalid());
                }
                if let Some(f) = &footer {
                    verify_local(
                        &mut local,
                        f.entry(&name).ok_or_else(invalid)?,
                        &self.io.memory,
                    )?;
                }
                Column::Local(local)
            } else {
                let f = footer.as_ref().ok_or_else(invalid)?;
                let entry = f.entry(&name).ok_or_else(invalid)?;
                Column::Remote(Box::new(Remote::new(
                    self.io.storage.segment_key(ns, &segment.seg_ref.seg_id),
                    entry,
                    f,
                    sparse,
                )?))
            };
            readers.insert(idx, column);
        }
        Ok(())
    }

    pub(super) fn configure(
        &mut self,
        dim: &mut Option<usize>,
        dims: &mut BTreeMap<String, usize>,
        spaces: &mut BTreeSet<String>,
    ) -> Result<()> {
        let mut count = 0u64;
        for (space, readers) in std::iter::once((None, &self.primary))
            .chain(self.named.iter().map(|(s, m)| (Some(s), m)))
        {
            for reader in readers.values() {
                let d = match reader {
                    Column::Local(local) => local.dim(),
                    Column::Remote(column) => {
                        count += 1;
                        column.dim
                    }
                };
                let expected = match space {
                    Some(name) => {
                        spaces.insert(name.clone());
                        dims.entry(name.clone()).or_insert(d)
                    }
                    None => dim.get_or_insert(d),
                };
                if *expected != d || d == 0 {
                    return Err(KallimaError::DimensionMismatch {
                        expected: *expected,
                        actual: d,
                    });
                }
            }
        }
        let budget = self.io.memory.budget_bytes();
        self.io.slots = ((budget / 64).min(48 << 20) / count.max(1)).min(1 << 20);
        self.io.rows = ((budget / 32).min(96 << 20) / count.max(1)).min(1 << 20);
        Ok(())
    }

    pub(super) fn resolve(
        &mut self,
        space: Option<&str>,
        source: VectorSource,
    ) -> Result<VectorSource> {
        let VectorSource::SegmentSlot { seg_idx, doc_idx } = source else {
            return Ok(source);
        };
        let columns = match space {
            Some(name) => self.named.get_mut(name),
            None => Some(&mut self.primary),
        };
        match columns.and_then(|m| m.get_mut(&seg_idx)) {
            None => Ok(VectorSource::None),
            Some(Column::Local(local)) => Ok(if local.has_vector(doc_idx) {
                source
            } else {
                VectorSource::None
            }),
            Some(Column::Remote(remote)) => remote.resolve(&self.io, seg_idx, doc_idx),
        }
    }

    pub(super) fn write(
        &mut self,
        space: Option<&str>,
        slots: &[i32],
        sources: &[VectorSource],
        dim: usize,
        spill: Option<&PathBuf>,
        path: &Path,
    ) -> Result<bool> {
        let columns = match space {
            Some(name) => self.named.entry(name.to_owned()).or_default(),
            None => &mut self.primary,
        };
        let width = dim.checked_mul(4).ok_or_else(invalid)?;
        let _row = self
            .io
            .memory
            .try_reserve(MemoryPoolKind::CompactionSpill, width as u64)?;
        let mut spill = spill.map(File::open).transpose()?;
        let rows = sources.iter().enumerate().filter_map(|(i, src)| {
            if matches!(src, VectorSource::None) {
                return None;
            }
            let mut raw = || -> Result<Cow<'static, [u8]>> {
                crate::runtime::check_current_interrupt(i)?;
                let mut buf = vec![0; width];
                match *src {
                    VectorSource::None => return Err(invalid()),
                    VectorSource::SpillOffset {
                        offset,
                        dim: actual,
                    } => {
                        if actual != dim {
                            return Err(KallimaError::DimensionMismatch {
                                expected: dim,
                                actual,
                            });
                        }
                        let file = spill.as_mut().ok_or_else(invalid)?;
                        file.seek(SeekFrom::Start(offset))?;
                        file.read_exact(&mut buf)?;
                    }
                    VectorSource::SegmentSlot { seg_idx, doc_idx } => {
                        let Some(Column::Local(column)) = columns.get_mut(&seg_idx) else {
                            return Err(invalid());
                        };
                        column.read_raw_vector_bytes(doc_idx, &mut buf)?;
                    }
                    VectorSource::RemoteSlot { seg_idx, slot } => {
                        let Some(Column::Remote(column)) = columns.get(&seg_idx) else {
                            return Err(invalid());
                        };
                        if column.cached(slot).is_none() {
                            Self::fetch(&self.io, columns, &sources[i..])?;
                        }
                        let Some(Column::Remote(column)) = columns.get_mut(&seg_idx) else {
                            return Err(invalid());
                        };
                        let data = column
                            .cached(slot)
                            .filter(|row| row.len() == width)
                            .ok_or_else(invalid)?;
                        buf.copy_from_slice(data);
                        if width as u64 > self.io.rows {
                            column.rows = Page::default();
                        }
                    }
                }
                Ok(Cow::Owned(buf))
            };
            Some(raw())
        });
        write_docs_vec_bin_streaming(slots.len(), dim, slots, rows, path)
    }

    fn fetch(io: &Io, columns: &mut Readers, sources: &[VectorSource]) -> Result<()> {
        let width = io.storage.io_config().max_parallel_ranges.clamp(1, 4);
        let mut planned = Vec::with_capacity(width);
        let mut seen = HashSet::new();
        for &source in sources.iter().take(256) {
            let VectorSource::RemoteSlot { seg_idx, slot } = source else {
                continue;
            };
            if !seen.insert(seg_idx) {
                continue;
            }
            let Some(Column::Remote(column)) = columns.get_mut(&seg_idx) else {
                return Err(invalid());
            };
            if column.cached(slot).is_none() {
                let range = column.row_page(io, slot);
                if range.end - range.start > io.rows && !planned.is_empty() {
                    continue;
                }
                column.rows = Page::default();
                planned.push((seg_idx, range));
                if planned.len() == width {
                    break;
                }
            }
        }
        // All reads share the normal scheduler and cancellation context.
        // There is no unbounded prefetch queue or task surviving this call.
        let read_only: &Readers = columns;
        let replies = io.runtime.block_on(
            futures::stream::iter(planned)
                .map(|(idx, range)| {
                    let reader = read_only.get(&idx);
                    async move {
                        let Some(Column::Remote(column)) = reader else {
                            return Err(invalid());
                        };
                        Ok((idx, column.page(io, range).await?))
                    }
                })
                .buffer_unordered(width)
                .try_collect::<Vec<_>>(),
        )?;
        for (idx, page) in replies {
            let Some(Column::Remote(column)) = columns.get_mut(&idx) else {
                return Err(invalid());
            };
            column.accept_rows(page)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
