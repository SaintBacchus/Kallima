mod point_vectors;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde::Deserialize;
use tokio::sync::OnceCell;

use super::lazy_docs::{LazyDocs, TextRead};
use super::{parse_named_docs_vec_space_from_file, NamespaceCacheManager, OpenedSegment};
use crate::error::{KallimaError, Result};
use crate::runtime::{MemoryManager, MemoryPoolKind, MemoryReservation};
use crate::storage::kcol::{id_index_bytes, mapped_bytes, DecodedChunk, KcolReader};
use crate::storage::kseg::{EntryEncoding, KsegEntrySpec, KsegV2Footer};
use crate::storage::kseg::{DOCS_JSONL_FILE, DOCS_KCOL_FILE, DOCS_VEC_FILE, DOCS_VEC_MAGIC};
use crate::types::{is_valid_at, Document, ValidityScope};

#[derive(Debug, Clone, Copy)]
pub struct DocMetaSlot {
    pub doc_idx: u32,
    pub offset: u64,
    pub len: u32,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
    pub valid_from_ms: Option<i64>,
    pub valid_until_ms: Option<i64>,
}

struct MmapVecSidecar {
    mmap: Mmap,
    #[cfg(unix)]
    identity: (u64, u64),
    dim: usize,
    num_docs: usize,
    slots_end: usize,
    reservation: Option<MemoryReservation>,
}

impl MmapVecSidecar {
    fn open(
        path: &Path,
        memory: Option<&Arc<MemoryManager>>,
        previous: Option<&Arc<Self>>,
    ) -> Result<Option<Arc<Self>>> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let metadata = file.metadata()?;
        let len = metadata.len() as usize;
        // The old mmap pins its inode. Compare the open file, never just its
        // path: pruning or an atomic repair can replace it during an upgrade.
        #[cfg(unix)]
        let identity = {
            use std::os::unix::fs::MetadataExt;
            let identity = (metadata.dev(), metadata.ino());
            if let (Some(old), Some(manager)) = (previous, memory) {
                if old.identity == identity
                    && old.mmap.len() == len
                    && old
                        .reservation
                        .as_ref()
                        .is_some_and(|r| r.belongs_to(manager))
                {
                    return Ok(Some(old.clone()));
                }
            }
            identity
        };
        // Retain independent mappings when file identity is unavailable.
        #[cfg(not(unix))]
        let _ = previous;
        if len < 20 {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin header".into(),
            ));
        }
        let reservation = memory
            .map(|m| m.try_reserve(MemoryPoolKind::HotReaders, mapped_bytes(len as u64)))
            .transpose()?;
        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        if &mmap[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs_vec.bin magic".into(),
            ));
        }
        let dim = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]) as usize;
        let num_docs = u32::from_le_bytes([mmap[12], mmap[13], mmap[14], mmap[15]]) as usize;
        let num_vecs = u32::from_le_bytes([mmap[16], mmap[17], mmap[18], mmap[19]]) as usize;
        let slots_end = 20 + num_docs * 4;
        if mmap.len() < slots_end + num_vecs * dim * 4 {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin body".into(),
            ));
        }
        Ok(Some(Arc::new(Self {
            mmap,
            #[cfg(unix)]
            identity,
            dim,
            num_docs,
            slots_end,
            reservation,
        })))
    }

    fn raw_vector_bytes(&self, doc_idx: usize) -> Option<&[u8]> {
        if doc_idx >= self.num_docs {
            return None;
        }
        let so = 20 + doc_idx * 4;
        let slot = i32::from_le_bytes([
            self.mmap[so],
            self.mmap[so + 1],
            self.mmap[so + 2],
            self.mmap[so + 3],
        ]);
        if slot < 0 {
            return None;
        }
        let base = self.slots_end + (slot as usize) * self.dim * 4;
        let end = base + self.dim * 4;
        if end > self.mmap.len() {
            return None;
        }
        Some(&self.mmap[base..end])
    }

    fn read_vector(&self, doc_idx: usize) -> Option<Vec<f32>> {
        let bytes = self.raw_vector_bytes(doc_idx)?;
        let mut out = Vec::with_capacity(self.dim);
        for d in 0..self.dim {
            let fo = d * 4;
            out.push(f32::from_le_bytes([
                bytes[fo],
                bytes[fo + 1],
                bytes[fo + 2],
                bytes[fo + 3],
            ]));
        }
        Some(out)
    }
}

/// Lightweight header-only deserialization for legacy `.kseg v1` `docs.jsonl`.
#[derive(Deserialize)]
struct DocHeaderOnly {
    id: String,
    created_at_ms: i64,
    updated_at_ms: i64,
    expires_at_ms: Option<i64>,
    #[serde(default)]
    valid_from_ms: Option<i64>,
    #[serde(default)]
    valid_until_ms: Option<i64>,
}

enum DocStoreBackend {
    Empty,
    Kcol(Box<KcolReader>),
    Jsonl {
        mmap: Mmap,
        index: HashMap<String, DocMetaSlot>,
    },
}

/// Zero-copy `mmap`-backed document store supporting:
/// - **`.kseg v2` `docs.kcol`** (preferred): O(1) mmap open, built-in Bitmap/ZoneMap scalar filtering,
///   dictionary-accelerated aggregations, and column-pruned row hydration;
/// - **Legacy `.kseg v1` `docs.jsonl`** fallback;
/// - Plus lazy `docs_vec.bin` (`KDVC`) & independent `docs_vec.{space}.bin` sidecars for lossless `f32`
///   vectors and Stage-2 SIMD reranking.
pub struct MmapDocStore {
    remote: Option<LazyDocs>,
    // Retain just the still-unopened vector entries from this immutable
    // generation. Point reads need neither the full footer nor an ANN reader.
    deferred: Option<Box<DeferredVectors>>,
    backend: DocStoreBackend,
    vec_sidecar: Option<Arc<MmapVecSidecar>>,
    named_vec_sidecars: std::collections::BTreeMap<String, Arc<MmapVecSidecar>>,
    // One owner per opened segment, even across shared live and snapshot views.
    reservation: Option<MemoryReservation>,
    pub(super) disk_lease: Option<super::DiskLease>,
}

fn open_materialized_named_vec_sidecars(
    seg_dir: &Path,
    memory: Option<&Arc<MemoryManager>>,
    previous: Option<&MmapDocStore>,
) -> Result<std::collections::BTreeMap<String, Arc<MmapVecSidecar>>> {
    let mut out = std::collections::BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(seg_dir) else {
        return Ok(out);
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(fname) = name.to_str() else {
            continue;
        };
        if let Some(rest) = fname.strip_prefix("docs_vec.") {
            if let Some(space) = rest.strip_suffix(".bin") {
                if !space.is_empty() && !space.contains('.') {
                    let old = previous.and_then(|docs| docs.sidecar(fname));
                    if let Some(sc) = MmapVecSidecar::open(&entry.path(), memory, old)? {
                        out.insert(space.to_string(), sc);
                    }
                }
            }
        }
    }
    Ok(out)
}

impl MmapDocStore {
    // A previously deferred compressed column may already have been
    // materialized by a point read. An in-progress fill remains isolated.
    fn sidecar(&self, name: &str) -> Option<&Arc<MmapVecSidecar>> {
        let mapped = if name == DOCS_VEC_FILE {
            self.vec_sidecar.as_ref()
        } else {
            self.named_vec_sidecars
                .get(parse_named_docs_vec_space_from_file(name)?)
        };
        mapped.or_else(|| {
            self.deferred
                .as_ref()?
                .entries
                .iter()
                .find_map(|(entry, column)| match column {
                    ColumnReader::Local(cell) if entry.name == name => cell.get(),
                    _ => None,
                })
        })
    }

    pub fn open(seg_dir: &Path) -> Result<Self> {
        Self::open_local(seg_dir, None, MemoryPoolKind::HotReaders, None)
    }

    pub(crate) fn open_for_compaction(seg_dir: &Path, memory: &Arc<MemoryManager>) -> Result<Self> {
        Self::open_local(seg_dir, Some(memory), MemoryPoolKind::CompactionSpill, None)
    }

    /// Compaction owns its input directory lease separately. Never map
    /// lossless columns here, even if a foreground reader has warmed them.
    pub(crate) fn merge_input(
        cache: &NamespaceCacheManager,
        ns: &str,
        seg_id: &str,
        dir: &Path,
        footer: Option<&KsegV2Footer>,
        memory: &Arc<MemoryManager>,
    ) -> Result<Self> {
        let Some((footer, ranges)) = footer
            .and_then(|f| f.docs_ranges.as_ref().map(|ranges| (f, ranges)))
            .filter(|_| !dir.join(DOCS_KCOL_FILE).exists())
        else {
            return Self::open_for_compaction(dir, memory);
        };
        let pool = MemoryPoolKind::CompactionSpill;
        let tables = ranges.frame_count() * size_of::<crate::storage::kseg::DocsFrame>();
        let reservation = memory.try_reserve(
            pool,
            (size_of::<Self>()
                + size_of::<KcolReader>()
                + tables
                + dir.as_os_str().len()
                + ns.len()
                + seg_id.len()) as u64,
        )?;
        let source = LazyDocs::new(cache, ns, seg_id, dir, footer)?;
        let reader = source.open_metadata(dir, memory, pool)?;
        Ok(Self {
            backend: DocStoreBackend::Kcol(Box::new(reader)),
            remote: Some(source),
            disk_lease: None,
            deferred: None,
            vec_sidecar: None,
            named_vec_sidecars: Default::default(),
            reservation: Some(reservation),
        })
    }

    /// An inherited WAL row must retain the entire old text even for a
    /// metadata-only patch, supersession or access counter update.
    pub(crate) async fn load_merge_base(
        &self,
        id: &str,
        idx: u32,
        catalog: &crate::schema::ColumnCatalog,
    ) -> Result<Option<Document>> {
        if !self.is_lazy() {
            return self.load_doc_with_vector_and_catalog(id, false, Some(catalog));
        }
        let missing = || KallimaError::CorruptArtifact("missing inherited KCOL row".into());
        let reader = self.kcol().ok_or_else(missing)?;
        let mut doc = reader
            .load_doc_projected_with_catalog(idx, false, true, None, Some(catalog))?
            .filter(|row| row.id == id)
            .ok_or_else(missing)?;
        doc.text = self
            .remote
            .as_ref()
            .ok_or_else(missing)?
            .merge_text(reader, idx)
            .await?;
        Ok(Some(doc))
    }

    pub(crate) fn merge_page(
        &self,
        page: usize,
        window: &mut Option<crate::storage::RangeFetch>,
    ) -> Result<DecodedChunk> {
        let Some((source, memory)) = self
            .remote
            .as_ref()
            .zip(self.kcol().and_then(KcolReader::memory))
        else {
            return Err(KallimaError::CorruptArtifact(
                "missing remote KCOL merge source".into(),
            ));
        };
        source.merge_page(page, window, memory)
    }

    pub(super) fn open_tracked(
        seg_dir: &Path,
        memory: &Arc<MemoryManager>,
        previous: Option<&Self>,
    ) -> Result<Self> {
        Self::open_local(seg_dir, Some(memory), MemoryPoolKind::HotReaders, previous)
    }

    fn open_local(
        seg_dir: &Path,
        memory: Option<&Arc<MemoryManager>>,
        pool: MemoryPoolKind,
        previous: Option<&Self>,
    ) -> Result<Self> {
        let mut reservation = memory
            .map(|m| m.try_reserve(pool, std::mem::size_of::<Self>() as u64))
            .transpose()?;
        let (vec_sidecar, named_vec_sidecars) = if pool == MemoryPoolKind::CompactionSpill {
            (None, Default::default())
        } else {
            (
                MmapVecSidecar::open(
                    &seg_dir.join(DOCS_VEC_FILE),
                    memory,
                    previous.and_then(|docs| docs.sidecar(DOCS_VEC_FILE)),
                )?,
                open_materialized_named_vec_sidecars(seg_dir, memory, previous)?,
            )
        };

        let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
        if kcol_path.exists() {
            let reader = if let Some(memory) = memory {
                KcolReader::open_accounted(&kcol_path, true, None, memory, pool)?
            } else {
                KcolReader::open(&kcol_path)?
            };
            return Ok(Self {
                remote: None,
                disk_lease: None,
                deferred: None,
                backend: DocStoreBackend::Kcol(Box::new(reader)),
                vec_sidecar,
                named_vec_sidecars,
                reservation,
            });
        }

        if seg_dir.join(super::lazy_docs::META_FILE).exists() {
            return Err(KallimaError::CorruptArtifact(
                "partial docs.kcol cache requires a range reader".into(),
            ));
        }
        let path = seg_dir.join(DOCS_JSONL_FILE);
        if !path.exists() {
            return Ok(Self {
                remote: None,
                disk_lease: None,
                deferred: None,
                backend: DocStoreBackend::Empty,
                vec_sidecar,
                named_vec_sidecars,
                reservation,
            });
        }
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(Self {
                remote: None,
                disk_lease: None,
                deferred: None,
                backend: DocStoreBackend::Empty,
                vec_sidecar,
                named_vec_sidecars,
                reservation,
            });
        }

        if let Some(guard) = &mut reservation {
            guard.grow(mapped_bytes(file_len))?;
        }
        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        let bytes = &mmap[..];
        let rows = bytes
            .split(|&b| b == b'\n')
            .filter(|line| !line.is_empty())
            .count();
        if let Some(guard) = &mut reservation {
            guard.grow(id_index_bytes::<DocMetaSlot>(rows, 0))?;
        }
        let mut index = HashMap::with_capacity(rows);
        let mut start = 0usize;
        let mut doc_idx = 0u32;

        while start < bytes.len() {
            let rel_end = bytes[start..]
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(bytes.len() - start);
            let line = &bytes[start..start + rel_end];
            if !line.is_empty() {
                let hdr: DocHeaderOnly = serde_json::from_slice(line).map_err(|e| {
                    KallimaError::CorruptArtifact(format!("corrupt docs.jsonl header: {e}"))
                })?;
                if let Some(guard) = &mut reservation {
                    guard.grow(hdr.id.capacity() as u64)?;
                }
                index.insert(
                    hdr.id,
                    DocMetaSlot {
                        doc_idx,
                        offset: start as u64,
                        len: rel_end as u32,
                        created_at_ms: hdr.created_at_ms,
                        updated_at_ms: hdr.updated_at_ms,
                        expires_at_ms: hdr.expires_at_ms,
                        valid_from_ms: hdr.valid_from_ms,
                        valid_until_ms: hdr.valid_until_ms,
                    },
                );
                doc_idx += 1;
            }
            start += rel_end + 1;
        }

        Ok(Self {
            remote: None,
            disk_lease: None,
            deferred: None,
            backend: DocStoreBackend::Jsonl { mmap, index },
            vec_sidecar,
            named_vec_sidecars,
            reservation,
        })
    }

    pub(super) fn open_lazy(
        seg_dir: &Path,
        source: LazyDocs,
        memory: &Arc<MemoryManager>,
        previous: Option<&Self>,
    ) -> Result<Self> {
        let reservation = memory.try_reserve(
            MemoryPoolKind::HotReaders,
            source
                .frame_bytes()
                .saturating_add(std::mem::size_of::<Self>() as u64),
        )?;
        let reader = source.open_metadata(seg_dir, memory, MemoryPoolKind::HotReaders)?;
        Ok(Self {
            backend: DocStoreBackend::Kcol(Box::new(reader)),
            remote: Some(source),
            disk_lease: None,
            deferred: None,
            vec_sidecar: MmapVecSidecar::open(
                &seg_dir.join(DOCS_VEC_FILE),
                Some(memory),
                previous.and_then(|docs| docs.sidecar(DOCS_VEC_FILE)),
            )?,
            named_vec_sidecars: open_materialized_named_vec_sidecars(
                seg_dir,
                Some(memory),
                previous,
            )?,
            reservation: Some(reservation),
        })
    }

    pub(super) fn grow_reader(&mut self, bytes: u64) -> Result<()> {
        if let Some(guard) = &mut self.reservation {
            guard.grow(bytes)?;
        }
        Ok(())
    }

    pub(super) fn reserve_local_vector_index(&mut self, path: &Path, count: usize) -> Result<()> {
        use crate::index::vector::ivf_rabitq::{
            KrbqHeader, KRBQ_HEADER_SIZE, KRBQ_MAGIC, KRBQ_VERSION_3,
        };
        use std::io::Read;
        let metadata = std::fs::metadata(path)?;
        let mut bytes = mapped_bytes(metadata.len());
        if metadata.is_dir() {
            // Directory-backed optional ANN engines retain their child files.
            for entry in std::fs::read_dir(path)? {
                let child = entry?.metadata()?;
                if child.is_file() {
                    bytes = bytes.saturating_add(mapped_bytes(child.len()));
                }
            }
        } else if metadata.len() >= KRBQ_HEADER_SIZE as u64 {
            let mut header = [0; KRBQ_HEADER_SIZE];
            File::open(path)?.read_exact(&mut header)?;
            if &header[..4] == KRBQ_MAGIC {
                let h = KrbqHeader::parse(&header)?;
                let id_len = h.id_bytes_len(metadata.len())?;
                let lookup = if h.version == KRBQ_VERSION_3 {
                    h.num_vecs as u64 * 4
                } else {
                    id_index_bytes::<usize>(h.num_vecs, id_len)
                };
                // The full reader also expands the coarse directory into owned arrays.
                return self.grow_reader(
                    bytes
                        .saturating_add(lookup)
                        .saturating_add(h.partitions_off),
                );
            }
        }
        // Flat and IVF-SQ8 build String -> slot maps. For sparse
        // columns use the full ID payload as a bound without scanning all rows.
        let keys = match &self.backend {
            DocStoreBackend::Kcol(reader) => reader.id_bytes(),
            DocStoreBackend::Jsonl { index, .. } => index.keys().map(|s| s.len() as u64).sum(),
            DocStoreBackend::Empty => 0,
        };
        self.grow_reader(bytes.saturating_add(id_index_bytes::<usize>(count, keys)))
    }

    pub(super) fn reserved_bytes(&self) -> u64 {
        let deferred = self
            .deferred
            .iter()
            .flat_map(|d| &d.entries)
            .filter_map(|(_, reader)| match reader {
                ColumnReader::Local(cell) => cell.get(),
                ColumnReader::Raw(_) => None,
            });
        let maps = self
            .vec_sidecar
            .iter()
            .chain(self.named_vec_sidecars.values())
            .chain(deferred)
            // Evicting a view cannot reclaim a mapping still pinned by an
            // older query or another snapshot. The last owner releases its charge.
            .filter(|v| Arc::strong_count(v) == 1)
            .filter_map(|v| v.reservation.as_ref())
            .map(MemoryReservation::bytes)
            .sum::<u64>();
        self.reservation
            .as_ref()
            .map_or(0, MemoryReservation::bytes)
            + self.kcol().map_or(0, KcolReader::reserved_bytes)
            + maps
    }

    pub(crate) fn is_lazy(&self) -> bool {
        self.remote.is_some()
    }

    pub(crate) fn max_text_frame_bytes(&self) -> u64 {
        self.remote
            .as_ref()
            .map_or(0, |docs| docs.max_text_frame_bytes)
    }

    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) fn text_frame(&self, page: usize) -> Option<crate::storage::kseg::DocsFrame> {
        self.remote.as_ref()?.text_frame(page)
    }

    #[cfg(any(test, feature = "experimental-routing"))]
    pub(crate) async fn load_remote_text(&self, idx: u32) -> Result<Option<String>> {
        let (Some(source), Some(reader)) = (&self.remote, self.kcol()) else {
            return Err(KallimaError::InvalidArgument(
                "missing lazy KCOL reader".into(),
            ));
        };
        let mut out = [None];
        let mut reads = Vec::new();
        source.plan_text_reads(reader, vec![(0, idx)], &mut out, &mut 0, &mut reads)?;
        super::lazy_docs::fetch_text_reads_async(&mut reads, &mut out).await?;
        Ok(out[0].take())
    }

    pub(super) fn defer_vectors(&mut self, ns: &str, footer: &KsegV2Footer) -> Result<()> {
        let entries: Vec<_> = footer
            .entries
            .iter()
            .filter(|e| {
                if e.name == DOCS_VEC_FILE {
                    !self.has_lossless_vectors()
                } else {
                    parse_named_docs_vec_space_from_file(&e.name)
                        .is_some_and(|space| !self.has_named_lossless_vectors(space))
                }
            })
            .map(|entry| {
                let reader = if entry.encoding == EntryEncoding::Raw {
                    ColumnReader::Raw(point_vectors::RawColumn::new(footer, entry))
                } else {
                    ColumnReader::Local(OnceCell::new())
                };
                (entry.clone(), reader)
            })
            .collect();
        if !entries.is_empty() {
            // Each Raw point column retains at most 256 cached BTreeMap slots.
            let raw = entries
                .iter()
                .filter(|(_, r)| matches!(r, ColumnReader::Raw(_)))
                .count();
            self.grow_reader(std::mem::size_of_val(entries.as_slice()) as u64 + raw as u64 * 8192)?;
            self.deferred = Some(Box::new(DeferredVectors {
                ns: ns.to_string(),
                entries,
            }));
        }
        Ok(())
    }

    pub(crate) fn needs_point_vectors(&self) -> bool {
        self.deferred.is_some()
    }

    pub(crate) async fn load_point_text<'a>(
        batches: impl IntoIterator<Item = (&'a Self, Vec<(usize, u32)>)>,
        out: &mut [Option<String>],
    ) -> Result<()> {
        // Only contiguous hit pages may be combined. A miss never probes the body.
        let mut reads = Self::plan_batches(batches, out, &mut 0)?;
        super::lazy_docs::fetch_text_reads_async(&mut reads, out).await
    }

    pub(crate) fn load_text_batches<'a>(
        batches: impl IntoIterator<Item = (&'a Self, Vec<(usize, u32)>)>,
        out: &mut [Option<String>],
        gap_budget: &mut u64,
    ) -> Result<()> {
        let mut reads = Self::plan_batches(batches, out, gap_budget)?;
        super::lazy_docs::fetch_text_reads(&mut reads, out)
    }

    fn plan_batches<'a>(
        batches: impl IntoIterator<Item = (&'a Self, Vec<(usize, u32)>)>,
        out: &mut [Option<String>],
        gap_budget: &mut u64,
    ) -> Result<Vec<TextRead<'a>>> {
        let mut reads = Vec::new();
        for (docs, rows) in batches {
            let (Some(source), Some(reader)) = (&docs.remote, docs.kcol()) else {
                return Err(KallimaError::InvalidArgument(
                    "missing lazy KCOL reader".into(),
                ));
            };
            source.plan_text_reads(reader, rows, out, gap_budget, &mut reads)?;
        }
        Ok(reads)
    }

    pub(super) fn prepare_id_filter(&mut self) -> Result<()> {
        if let DocStoreBackend::Kcol(reader) = &mut self.backend {
            reader.prepare_id_filter()?;
        }
        Ok(())
    }

    #[inline]
    pub fn kcol(&self) -> Option<&KcolReader> {
        match &self.backend {
            DocStoreBackend::Kcol(r) => Some(r),
            _ => None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.backend {
            DocStoreBackend::Empty => 0,
            DocStoreBackend::Kcol(r) => r.len(),
            DocStoreBackend::Jsonl { index, .. } => index.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn mapped_slots(&self, space: Option<&str>) -> Option<&[u8]> {
        let column = match space {
            Some(name) => self.named_vec_sidecars.get(name)?,
            None => self.vec_sidecar.as_ref()?,
        };
        column.mmap.get(..column.slots_end)
    }

    #[inline]
    pub fn has_lossless_vectors(&self) -> bool {
        self.vec_sidecar.is_some()
    }

    #[inline]
    pub fn has_named_lossless_vectors(&self, space: &str) -> bool {
        self.named_vec_sidecars.contains_key(space)
    }

    #[inline]
    pub fn vector_dim(&self) -> Option<usize> {
        self.vec_sidecar.as_ref().map(|s| s.dim)
    }

    #[inline]
    pub fn named_vector_dim(&self, space: &str) -> Option<usize> {
        self.named_vec_sidecars.get(space).map(|s| s.dim)
    }

    /// Returns `true` if `doc_idx` has a lossless `f32` vector in the mmap'd `docs_vec.bin` sidecar
    /// (O(1) zero-allocation check).
    #[inline]
    pub fn has_vector_at(&self, doc_idx: u32) -> bool {
        self.vec_sidecar
            .as_ref()
            .and_then(|s| s.raw_vector_bytes(doc_idx as usize))
            .is_some()
    }

    /// Zero-copy slice of the raw little-endian `f32` vector bytes (`dim * 4` bytes) for `doc_idx`.
    #[inline]
    pub fn raw_vector_bytes_by_idx(&self, doc_idx: u32) -> Option<&[u8]> {
        self.vec_sidecar
            .as_ref()
            .and_then(|s| s.raw_vector_bytes(doc_idx as usize))
    }

    /// Zero-copy slice of raw little-endian `f32` vector bytes for named space `space` at `doc_idx`.
    #[inline]
    pub fn raw_named_vector_bytes_by_idx(&self, space: &str, doc_idx: u32) -> Option<&[u8]> {
        self.named_vec_sidecars
            .get(space)
            .and_then(|s| s.raw_vector_bytes(doc_idx as usize))
    }

    #[inline]
    pub fn get_meta(&self, doc_id: &str) -> Option<DocMetaSlot> {
        match &self.backend {
            DocStoreBackend::Empty => None,
            DocStoreBackend::Kcol(r) => {
                let doc_idx = r.get_idx(doc_id)?;
                let (created_at_ms, updated_at_ms, expires_at_ms) = r.timestamps(doc_idx);
                let (valid_from_ms, valid_until_ms, _) = r.bitemporal(doc_idx);
                Some(DocMetaSlot {
                    doc_idx,
                    offset: 0,
                    len: 0,
                    created_at_ms,
                    updated_at_ms,
                    expires_at_ms,
                    valid_from_ms,
                    valid_until_ms,
                })
            }
            DocStoreBackend::Jsonl { index, .. } => index.get(doc_id).copied(),
        }
    }

    #[inline]
    pub fn has_bitemporal(&self) -> bool {
        match &self.backend {
            DocStoreBackend::Empty => false,
            DocStoreBackend::Kcol(r) => r.has_bitemporal(),
            DocStoreBackend::Jsonl { index, .. } => index
                .values()
                .any(|m| m.valid_from_ms.is_some() || m.valid_until_ms.is_some()),
        }
    }

    #[inline]
    pub fn is_valid_in(&self, doc_id: &str, scope: ValidityScope, now_ms: i64) -> bool {
        let Some(at_ms) = scope.eval_at_ms(now_ms) else {
            return true;
        };
        let Some(m) = self.get_meta(doc_id) else {
            return false;
        };
        is_valid_at(m.valid_from_ms, m.valid_until_ms, at_ms)
    }

    /// O(1) lookup of `(valid_from_ms, valid_until_ms, superseded_by)` for `doc_id`.
    pub fn get_bitemporal(&self, doc_id: &str) -> (Option<i64>, Option<i64>, Option<String>) {
        match &self.backend {
            DocStoreBackend::Empty => (None, None, None),
            DocStoreBackend::Kcol(r) => {
                let Some(doc_idx) = r.get_idx(doc_id) else {
                    return (None, None, None);
                };
                let (vf, vu, sup) = r.bitemporal(doc_idx);
                (vf, vu, sup.map(str::to_string))
            }
            DocStoreBackend::Jsonl { .. } => self
                .load_doc(doc_id)
                .ok()
                .flatten()
                .map(|d| (d.valid_from_ms, d.valid_until_ms, d.superseded_by))
                .unwrap_or((None, None, None)),
        }
    }

    /// O(1) lookup of `(access_count, last_accessed_at_ms, importance)` for `doc_id`.
    pub fn get_actr(&self, doc_id: &str) -> (u64, Option<i64>, Option<f32>) {
        match &self.backend {
            DocStoreBackend::Empty => (0, None, None),
            DocStoreBackend::Kcol(r) => {
                let Some(doc_idx) = r.get_idx(doc_id) else {
                    return (0, None, None);
                };
                r.actr(doc_idx)
            }
            DocStoreBackend::Jsonl { .. } => self
                .load_doc(doc_id)
                .ok()
                .flatten()
                .map(|d| (d.access_count, d.last_accessed_at_ms, d.importance))
                .unwrap_or((0, None, None)),
        }
    }

    /// Collects `(doc_id, superseded_by)` pairs in this segment (O(1) empty when non-bitemporal).
    pub fn collect_superseded_links(&self) -> Vec<(String, String)> {
        match &self.backend {
            DocStoreBackend::Empty => Vec::new(),
            DocStoreBackend::Kcol(r) => r.collect_superseded_links(),
            DocStoreBackend::Jsonl { index, .. } => {
                let mut links = Vec::new();
                for id in index.keys() {
                    if let Ok(Some(d)) = self.load_doc(id) {
                        if let Some(sup) = d.superseded_by {
                            links.push((d.id, sup));
                        }
                    }
                }
                links
            }
        }
    }

    pub fn iter_meta(&self) -> Box<dyn Iterator<Item = (&str, DocMetaSlot)> + '_> {
        match &self.backend {
            DocStoreBackend::Empty => Box::new(std::iter::empty()),
            DocStoreBackend::Kcol(r) => Box::new(r.iter_ids().map(|(id, doc_idx)| {
                let (created_at_ms, updated_at_ms, expires_at_ms) = r.timestamps(doc_idx);
                let (valid_from_ms, valid_until_ms, _) = r.bitemporal(doc_idx);
                (
                    id,
                    DocMetaSlot {
                        doc_idx,
                        offset: 0,
                        len: 0,
                        created_at_ms,
                        updated_at_ms,
                        expires_at_ms,
                        valid_from_ms,
                        valid_until_ms,
                    },
                )
            })),
            DocStoreBackend::Jsonl { index, .. } => {
                Box::new(index.iter().map(|(k, &v)| (k.as_str(), v)))
            }
        }
    }

    /// Zero-allocation exact lossless `f32` similarity scoring directly over `docs_vec.bin` mmap bytes.
    /// For `Cosine`, `q_prepared` must already be L2-normalized (`||q_prepared||_2 == 1`).
    #[inline]
    pub fn score_doc_exact(
        &self,
        doc_id: &str,
        q_prepared: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let vc = self.vec_sidecar.as_ref()?;
        Self::score_sidecar_exact(self, vc, doc_id, q_prepared, metric)
    }

    /// Zero-allocation exact lossless `f32` similarity scoring directly over `docs_vec.{space}.bin` mmap bytes.
    #[inline]
    pub fn score_doc_exact_named(
        &self,
        space: &str,
        doc_id: &str,
        q_prepared: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let vc = self.named_vec_sidecars.get(space)?;
        Self::score_sidecar_exact(self, vc, doc_id, q_prepared, metric)
    }

    #[inline]
    fn score_sidecar_exact(
        &self,
        vc: &MmapVecSidecar,
        doc_id: &str,
        q_prepared: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        if vc.dim != q_prepared.len() {
            return None;
        }
        let slot = self.get_meta(doc_id)?;
        let raw_bytes = vc.raw_vector_bytes(slot.doc_idx as usize)?;
        Some(match metric {
            crate::types::DistanceMetric::Cosine => {
                crate::simd::cosine_unit_q_f32_bytes(q_prepared, raw_bytes)
            }
            crate::types::DistanceMetric::Dot => crate::simd::dot_f32_bytes(q_prepared, raw_bytes),
            crate::types::DistanceMetric::L2 => {
                -crate::simd::l2_sq_f32_bytes(q_prepared, raw_bytes)
            }
        })
    }

    pub fn load_doc(&self, doc_id: &str) -> Result<Option<Document>> {
        self.load_doc_with_vector(doc_id, false)
    }

    pub fn load_doc_with_vector(
        &self,
        doc_id: &str,
        include_vector: bool,
    ) -> Result<Option<Document>> {
        self.load_doc_projected_with_catalog(doc_id, true, include_vector, true, None, None)
    }

    /// Loads a full document (with optional vector) resolving attributes through `catalog`
    /// (applying online `RENAME` mappings and masking retired/dropped `ColumnId`s).
    pub fn load_doc_with_vector_and_catalog(
        &self,
        doc_id: &str,
        include_vector: bool,
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) -> Result<Option<Document>> {
        self.load_doc_projected_with_catalog(doc_id, true, include_vector, true, None, catalog)
    }

    /// Column-pruned document hydration: on `docs.kcol` segments, skips decompressing `text` chunks
    /// when `include_text == false` and skips unprojected attribute columns completely!
    pub fn load_doc_projected(
        &self,
        doc_id: &str,
        include_text: bool,
        include_vector: bool,
        include_attributes: bool,
        attr_projection: Option<&HashSet<&str>>,
    ) -> Result<Option<Document>> {
        self.load_doc_projected_with_catalog(
            doc_id,
            include_text,
            include_vector,
            include_attributes,
            attr_projection,
            None,
        )
    }

    /// Column-pruned document hydration resolving physical `ColumnId`s and `_overflow` through `catalog`.
    pub fn load_doc_projected_with_catalog(
        &self,
        doc_id: &str,
        include_text: bool,
        include_vector: bool,
        include_attributes: bool,
        attr_projection: Option<&HashSet<&str>>,
        catalog: Option<&crate::schema::ColumnCatalog>,
    ) -> Result<Option<Document>> {
        match &self.backend {
            DocStoreBackend::Empty => Ok(None),
            DocStoreBackend::Kcol(r) => {
                let Some(doc_idx) = r.get_idx(doc_id) else {
                    return Ok(None);
                };
                let Some(mut doc) = r.load_doc_projected_with_catalog(
                    doc_idx,
                    include_text,
                    include_attributes,
                    attr_projection,
                    catalog,
                )?
                else {
                    return Ok(None);
                };
                if include_vector {
                    if let Some(ref vc) = self.vec_sidecar {
                        doc.vector = vc.read_vector(doc_idx as usize);
                    }
                    for (space, sc) in &self.named_vec_sidecars {
                        if let Some(v) = sc.read_vector(doc_idx as usize) {
                            doc.named_vectors.insert(space.clone(), v);
                        }
                    }
                }
                Ok(Some(doc))
            }
            DocStoreBackend::Jsonl { mmap, index } => {
                let Some(slot) = index.get(doc_id) else {
                    return Ok(None);
                };
                let s = slot.offset as usize;
                let e = s + (slot.len as usize);
                let mut doc: Document = serde_json::from_slice(&mmap[s..e]).map_err(|err| {
                    KallimaError::CorruptArtifact(format!("corrupt doc {doc_id}: {err}"))
                })?;
                if !include_text {
                    doc.text = None;
                }
                if include_vector {
                    if doc.vector.is_none() {
                        if let Some(ref vc) = self.vec_sidecar {
                            doc.vector = vc.read_vector(slot.doc_idx as usize);
                        }
                    }
                    for (space, sc) in &self.named_vec_sidecars {
                        if !doc.named_vectors.contains_key(space) {
                            if let Some(v) = sc.read_vector(slot.doc_idx as usize) {
                                doc.named_vectors.insert(space.clone(), v);
                            }
                        }
                    }
                } else {
                    doc.vector = None;
                    doc.named_vectors.clear();
                }
                if !include_attributes {
                    doc.attributes.clear();
                } else {
                    if let Some(cat) = catalog.filter(|c| !c.is_empty()) {
                        let raw_attrs = std::mem::take(&mut doc.attributes);
                        for (k, v) in raw_attrs {
                            if let Some(active_name) = cat.active_name_for_legacy(&k) {
                                doc.attributes.insert(active_name.to_string(), v);
                            } else if !cat.is_legacy_name_retired(&k) {
                                doc.attributes.insert(k, v);
                            }
                        }
                    }
                    if let Some(proj) = attr_projection {
                        doc.attributes.retain(|k, _| proj.contains(k.as_str()));
                    }
                }
                Ok(Some(doc))
            }
        }
    }
}

struct DeferredVectors {
    ns: String,
    entries: Vec<(KsegEntrySpec, ColumnReader)>,
}

enum ColumnReader {
    Raw(point_vectors::RawColumn),
    Local(OnceCell<Arc<MmapVecSidecar>>),
}

impl NamespaceCacheManager {
    /// Match physical rows in the original read view even after a concurrent
    /// publish or namespace replacement. Never re-resolve the live head here.
    pub(crate) async fn fill_point_vectors(
        &self,
        reader: &OpenedSegment,
        rows: &[(usize, u32)],
        out: &mut [Document],
    ) -> Result<()> {
        let Some(source) = &reader.docs.deferred else {
            return Ok(());
        };
        let key = self.storage.segment_key(&source.ns, &reader.seg_id);
        for (entry, column) in &source.entries {
            crate::runtime::check_current_interrupt_now()?;
            let cell = match column {
                ColumnReader::Raw(raw) => {
                    raw.fill(self, &key, entry, reader.docs.len(), rows, out)
                        .await?;
                    continue;
                }
                ColumnReader::Local(cell) => cell,
            };
            // Concurrent hits in the same view share the fill. A cancelled or
            // failed initializer leaves this cell available for the next read.
            let sidecar = cell
                .get_or_try_init(|| async {
                    let path = reader.seg_dir.join(&entry.name);
                    let mut opened = MmapVecSidecar::open(&path, Some(&self.memory), None)?;
                    // A manifest refresh may prune the directory between publish
                    // and open. Retry only that missing file, in the original generation.
                    for _ in 0..2 {
                        if opened.is_some() {
                            break;
                        }
                        self.fetch_kseg_v2_entries_coalesced(
                            &key,
                            std::slice::from_ref(entry),
                            &reader.seg_dir,
                        )
                        .await?;
                        self.record_disk_usage(&source.ns);
                        opened = MmapVecSidecar::open(&path, Some(&self.memory), None)?;
                    }
                    let sidecar = opened.ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing point vector entry {}",
                            entry.name
                        ))
                    })?;
                    if sidecar.num_docs != reader.docs.len() {
                        return Err(KallimaError::CorruptArtifact(
                            "point vector row count mismatch".into(),
                        ));
                    }
                    Ok(sidecar)
                })
                .await?;
            let space = parse_named_docs_vec_space_from_file(&entry.name);
            for &(position, row) in rows {
                if let Some(v) = sidecar.read_vector(row as usize) {
                    let doc = &mut out[position];
                    if let Some(name) = space {
                        doc.named_vectors.entry(name.to_owned()).or_insert(v);
                    } else {
                        doc.vector.get_or_insert(v);
                    }
                }
            }
        }
        Ok(())
    }
}
