pub mod block_cache;
pub mod delta;
mod disk_budget;
use disk_budget::{collect_files_recursive, DiskBudget};
pub(crate) use disk_budget::{DiskLease, DiskReservation};
pub mod doc_store;
mod lazy_docs;
pub mod lazy_ft;
pub mod lazy_rabitq;
pub(crate) mod navigation;
mod routes;
use routes::{Headers, Routes};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Instant;

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use ulid::Ulid;

pub use crate::cache::block_cache::{BlockCacheKey, BlockCacheStats, SegmentedBlockCache};
use crate::cache::delta::DeltaOverlay;
use crate::cache::doc_store::{DocMetaSlot, MmapDocStore};
#[cfg(feature = "ft-tantivy")]
use crate::cache::lazy_ft::open_tracked_lazy_ft;
use crate::cache::lazy_ft::{FT_BLOCKS_CACHE_DIR, FT_HOTCACHE_FILE};
use crate::cache::lazy_rabitq::{
    ensure_header_with_probe, primary_probe, vec_header_cache_file_for, LazyRabitqHandle,
    VEC_HEADER_CACHE_FILE,
};
use crate::clock::Clock;
use crate::config::CacheConfig;
use crate::error::{KallimaError, Result};
use crate::index::spi::{EngineRegistry, FullTextReader, VectorReader};
use crate::runtime::context::current_profile;
use crate::runtime::{
    current_guardrails, reserve_current_query_memory, MemoryEvictor, MemoryManager, MemoryPoolKind,
    MemoryReservation, QueryMemoryGuard,
};
use crate::storage::del_bitmap::DeletionBitmap;
use crate::storage::edges::EdgesKcolReader;
use crate::storage::kseg::{
    edges_kcol_path, extract_kseg_v2_entry_atomic, ft_artifact_path, named_docs_vec_file,
    named_vec_artifact_file, named_vec_artifact_path, parse_kseg_v2_footer, parse_kseg_v2_trailer,
    read_cached_kseg_v2_footer, vec_artifact_path, EntryEncoding, KsegEntrySpec, KsegUnpackPlan,
    KsegV2Footer, DOCS_KCOL_FILE, DOCS_VEC_FILE, EDGES_KCOL_FILE, FT_ARTIFACT_FILE,
    KSEG_V2_FOOTER_CACHE_FILE, KSEG_V2_TRAILER_LEN, MAX_METADATA_PROBE_BYTES, SEG_META_FILE,
    VEC_ARTIFACT_FILE,
};
use crate::storage::manifest::{load_manifest_epoch_in, Manifest, SegmentRef};
use crate::storage::wal::read_for_generation;
use crate::storage::{current_io_priority, generation_ns, StorageClient};
use crate::types::Document;

/// Component-level hydration requirements for `.kseg v2` partial HTTP `Range` cold queries.
/// Allows cold `get` / `count` / `aggregate` / `scan` / pure-filter / pure-BM25 / quantized-vector,
/// `ivf-rabitq-v1` partition-level cold queries, `tantivy-split-v2` Hotcache lazy BM25, optional
/// `edges.kcol` graph expansion, and independent named multi-vector space queries to download
/// ONLY the exact bytes they need!
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegmentNeeds {
    /// Final ranked hits may fetch KCOL text after scoring. Maintenance and
    /// replay paths that need whole documents always require a full local file.
    pub lazy_docs_ok: bool,
    pub fulltext: bool,
    pub vector: bool,
    pub lossless_vec: bool,
    /// When true, `tantivy-split-v2` (`KSPL v2`) `.kseg v2` segments satisfy `fulltext`
    /// via `ft_hotcache.bin` + on-demand `16 KiB` block HTTP `Range` GETs without downloading
    /// the full `ft.idx`.
    pub lazy_ft_ok: bool,
    /// When true, large `ivf-rabitq*` `.kseg v2` segments satisfy `vector` + `lossless_vec`
    /// via partition-level HTTP `Range` (`vec_header.bin` + `partitions/` + random-row
    /// `docs_vec.bin` Range rerank) without downloading full `vec.idx` or `docs_vec.bin`.
    pub lazy_vec_ok: bool,
    /// Named multi-vector spaces whose `vec.{space}.idx` (and `docs_vec.{space}.bin` if
    /// `lossless_vec`) must be hydrated via independent HTTP `Range` requests.
    pub named_vectors: BTreeSet<String>,
    /// When true, hydrates every `docs_vec.{space}.bin` sidecar present in the segment
    /// (used by `get`/`scan(include_vectors=true)`, `patch`/`supersede` WAL replay, and compaction).
    pub all_named_lossless: bool,
    /// When true, hydrates optional `edges.kcol` (`KEDG v1`) via HTTP `Range`.
    pub graph: bool,
}

impl SegmentNeeds {
    pub const DOCS_ONLY: Self = Self {
        lazy_docs_ok: false,
        fulltext: false,
        vector: false,
        lossless_vec: false,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: false,
    };
    pub(crate) fn point() -> Self {
        Self {
            lazy_docs_ok: true,
            ..Self::DOCS_ONLY
        }
    }
    pub const BM25: Self = Self {
        lazy_docs_ok: false,
        fulltext: true,
        vector: false,
        lossless_vec: false,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: false,
    };
    pub const VECTOR_QUANTIZED: Self = Self {
        lazy_docs_ok: false,
        fulltext: false,
        vector: true,
        lossless_vec: false,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: false,
    };
    pub const VECTOR_EXACT: Self = Self {
        lazy_docs_ok: false,
        fulltext: false,
        vector: true,
        lossless_vec: true,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: false,
    };
    pub const HYBRID_QUANTIZED: Self = Self {
        lazy_docs_ok: false,
        fulltext: true,
        vector: true,
        lossless_vec: false,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: false,
    };
    pub const DOCS_AND_LOSSLESS_VEC: Self = Self {
        lazy_docs_ok: false,
        fulltext: false,
        vector: false,
        lossless_vec: true,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: true,
        graph: false,
    };
    pub const DOCS_AND_GRAPH: Self = Self {
        lazy_docs_ok: false,
        fulltext: false,
        vector: false,
        lossless_vec: false,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: false,
        graph: true,
    };
    pub const ALL: Self = Self {
        lazy_docs_ok: false,
        fulltext: true,
        vector: true,
        lossless_vec: true,
        lazy_ft_ok: false,
        lazy_vec_ok: false,
        named_vectors: BTreeSet::new(),
        all_named_lossless: true,
        graph: true,
    };

    #[inline]
    pub fn is_all(&self) -> bool {
        self.fulltext
            && self.vector
            && self.lossless_vec
            && !self.lazy_ft_ok
            && !self.lazy_vec_ok
            && self.all_named_lossless
            && self.graph
    }

    pub fn union(&self, other: &Self) -> Self {
        // WAL replay needs every lossless column but no ANN index.
        // A caller that explicitly requires a local index still wins.
        let permits_lazy = |n: &Self| {
            n.lazy_vec_ok
                || (!n.vector
                    && n.named_vectors.is_empty()
                    && (!n.lossless_vec || n.all_named_lossless))
        };
        let mut named_vectors = self.named_vectors.clone();
        named_vectors.extend(other.named_vectors.iter().cloned());
        Self {
            lazy_docs_ok: self.lazy_docs_ok && other.lazy_docs_ok,
            fulltext: self.fulltext || other.fulltext,
            vector: self.vector || other.vector,
            lossless_vec: self.lossless_vec || other.lossless_vec,
            lazy_ft_ok: (self.lazy_ft_ok || !self.fulltext)
                && (other.lazy_ft_ok || !other.fulltext)
                && (self.lazy_ft_ok || other.lazy_ft_ok),
            lazy_vec_ok: permits_lazy(self)
                && permits_lazy(other)
                && (self.lazy_vec_ok || other.lazy_vec_ok),
            named_vectors,
            all_named_lossless: self.all_named_lossless || other.all_named_lossless,
            graph: self.graph || other.graph,
        }
    }
}

/// Cache tier hit classification returned with query responses and metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    /// Served directly from in-memory open readers.
    Hot,
    /// Readers reopened from local NVMe/disk cache without downloading `.kseg`.
    Warm,
    /// Hydrated from object storage (`manifest` + `.kseg` + WALs).
    Cold,
}

/// Read-only opened handles for an immutable `.kseg` (fully or partially materialized on local disk).
pub struct OpenedSegment {
    pub seg_id: String,
    pub seg_dir: PathBuf,
    pub ft_reader: Option<Box<dyn FullTextReader>>,
    /// True when `ft_reader` is a lazy `KSPL v2` `Hotcache` HTTP-Range handle (`ft.idx` not fully downloaded).
    pub ft_is_lazy: bool,
    pub vec_reader: Option<Box<dyn VectorReader>>,
    /// Lazy partition-addressable `ivf-rabitq-*` handle for large `.kseg v2` segments (zero full `vec.idx` / `docs_vec.bin` download).
    pub lazy_rabitq: Option<Arc<LazyRabitqHandle>>,
    /// Independently hydrated per-space vector index readers (`space -> VectorReader`).
    pub named_vec_readers: BTreeMap<String, Box<dyn VectorReader>>,
    /// Independently hydrated per-space lazy `ivf-rabitq-*` handles (`space -> LazyRabitqHandle`).
    pub named_lazy_rabitq: BTreeMap<String, Arc<LazyRabitqHandle>>,
    /// Optional mmap'd `edges.kcol` (`KEDG v1`) CSR graph reader (`None` when segment has no edges or graph not yet hydrated).
    pub edges: Option<Arc<EdgesKcolReader>>,
    pub has_remote_ft: bool,
    pub has_remote_vec: bool,
    pub has_remote_lossless_vec: bool,
    pub has_remote_edges: bool,
    pub remote_named_vec_spaces: BTreeSet<String>,
    pub remote_named_lossless_spaces: BTreeSet<String>,
    // Drop the boxed local index readers before their segment-owned charge.
    pub docs: MmapDocStore,
}

impl OpenedSegment {
    /// Returns true if all components requested by `needs` that exist in this segment are loaded.
    pub fn satisfies(&self, needs: &SegmentNeeds) -> bool {
        if self.docs.is_lazy() && !needs.lazy_docs_ok {
            return false;
        }
        if needs.fulltext && self.has_remote_ft {
            let ok = self.ft_reader.is_some() && (!self.ft_is_lazy || needs.lazy_ft_ok);
            if !ok {
                return false;
            }
        }
        if needs.vector && self.has_remote_vec {
            let ok = self.vec_reader.is_some() || (needs.lazy_vec_ok && self.lazy_rabitq.is_some());
            if !ok {
                return false;
            }
        }
        if needs.lossless_vec
            && self.has_remote_lossless_vec
            && (needs.vector || needs.all_named_lossless || needs.named_vectors.is_empty())
        {
            let ok = self.docs.has_lossless_vectors()
                || (needs.lazy_vec_ok
                    && !needs.all_named_lossless
                    && self
                        .lazy_rabitq
                        .as_ref()
                        .is_some_and(|l| l.can_range_rerank()));
            if !ok {
                return false;
            }
        }
        if needs.graph && self.has_remote_edges && self.edges.is_none() {
            return false;
        }
        for space in &needs.named_vectors {
            if self.remote_named_vec_spaces.contains(space) {
                let ok = self.named_vec_readers.contains_key(space)
                    || (needs.lazy_vec_ok && self.named_lazy_rabitq.contains_key(space));
                if !ok {
                    return false;
                }
            }
            if needs.lossless_vec && self.remote_named_lossless_spaces.contains(space) {
                let ok = self.docs.has_named_lossless_vectors(space)
                    || (needs.lazy_vec_ok
                        && !needs.all_named_lossless
                        && self
                            .named_lazy_rabitq
                            .get(space)
                            .is_some_and(|l| l.can_range_rerank()));
                if !ok {
                    return false;
                }
            }
        }
        if needs.is_all() {
            for space in &self.remote_named_vec_spaces {
                if !self.named_vec_readers.contains_key(space) {
                    return false;
                }
            }
        }
        if needs.all_named_lossless {
            for space in &self.remote_named_lossless_spaces {
                if !self.docs.has_named_lossless_vectors(space) {
                    return false;
                }
            }
        }
        true
    }

    fn upgrade_needs(&self, needs: &SegmentNeeds) -> SegmentNeeds {
        // Both local and lazy KCOL openers automatically mmap all available
        // KDVC files. Their presence is not a request to materialize the
        // other columns, or to promote a new ANN reader to a whole file.
        let mut loaded = self.loaded_needs();
        loaded.lossless_vec = false;
        loaded.all_named_lossless = false;
        if needs.lazy_vec_ok {
            loaded.lazy_vec_ok = true;
        }
        loaded.union(needs)
    }

    pub fn loaded_needs(&self) -> SegmentNeeds {
        let mut named_vectors: BTreeSet<String> = self.named_vec_readers.keys().cloned().collect();
        named_vectors.extend(self.named_lazy_rabitq.keys().cloned());
        let all_named_lossless = !self.remote_named_lossless_spaces.is_empty()
            && self
                .remote_named_lossless_spaces
                .iter()
                .all(|s| self.docs.has_named_lossless_vectors(s));
        let any_lazy = (self.vec_reader.is_none() && self.lazy_rabitq.is_some())
            || self
                .named_lazy_rabitq
                .keys()
                .any(|s| !self.named_vec_readers.contains_key(s));
        SegmentNeeds {
            lazy_docs_ok: self.docs.is_lazy(),
            fulltext: self.ft_reader.is_some(),
            vector: self.vec_reader.is_some() || self.lazy_rabitq.is_some(),
            lossless_vec: self.docs.has_lossless_vectors()
                || self
                    .remote_named_lossless_spaces
                    .iter()
                    .any(|s| self.docs.has_named_lossless_vectors(s)),
            lazy_ft_ok: self.ft_is_lazy,
            lazy_vec_ok: any_lazy,
            named_vectors,
            all_named_lossless,
            graph: self.edges.is_some(),
        }
    }
}

/// Pairs an immutable `Arc<OpenedSegment>` with its active deletion-bitmap generation (`del_gen`).
/// When a compaction updates `.del` without rewriting `.kseg`, `reader` is reused in-place with zero mmap churn!
#[derive(Clone)]
pub struct ActiveSegment {
    pub reader: Arc<OpenedSegment>,
    pub del_gen: u64,
    pub del_bitmap: Arc<DeletionBitmap>,
}

/// Report only bytes that dropping this view can actually release. A cloned
/// reader, ANN cursor or graph reader can outlive either namespace LRU.
fn reclaimable_readers(segments: &[ActiveSegment]) -> u64 {
    segments
        .iter()
        .map(|seg| &seg.reader)
        .filter(|reader| Arc::strong_count(reader) == 1)
        .map(|reader| {
            let lazy = reader
                .lazy_rabitq
                .iter()
                .chain(reader.named_lazy_rabitq.values())
                .filter(|h| Arc::strong_count(h) == 1)
                .map(|h| h.reserved_bytes())
                .sum::<u64>();
            let graph = reader
                .edges
                .as_ref()
                .filter(|h| Arc::strong_count(h) == 1)
                .map_or(0, |h| h.reserved_bytes());
            reader.docs.reserved_bytes() + lazy + graph
        })
        .sum()
}

impl ActiveSegment {
    #[inline]
    pub fn is_idx_deleted(&self, doc_idx: u32) -> bool {
        self.del_bitmap.contains(doc_idx)
    }

    #[inline]
    pub fn is_doc_deleted(&self, doc_id: &str) -> bool {
        self.reader
            .docs
            .get_meta(doc_id)
            .is_some_and(|m| self.del_bitmap.contains(m.doc_idx))
    }

    /// Returns true if `doc_id` exists in this segment and is not masked by `del_bitmap`.
    #[inline]
    pub fn has_live_id_unexpired_unchecked(&self, doc_id: &str) -> bool {
        self.reader
            .docs
            .get_meta(doc_id)
            .is_some_and(|m| !self.del_bitmap.contains(m.doc_idx))
    }

    /// Returns `DocMetaSlot` iff `doc_id` is in this segment, NOT masked by `del_bitmap`, and alive at `now_ms`.
    #[inline]
    pub fn get_live_meta(&self, doc_id: &str, now_ms: i64) -> Option<DocMetaSlot> {
        let meta = self.reader.docs.get_meta(doc_id)?;
        if self.del_bitmap.contains(meta.doc_idx) {
            return None;
        }
        if meta.expires_at_ms.is_some_and(|exp| exp <= now_ms) {
            return None;
        }
        Some(meta)
    }

    pub fn load_live_doc(
        &self,
        doc_id: &str,
        include_vector: bool,
        now_ms: i64,
    ) -> Result<Option<Document>> {
        if self.get_live_meta(doc_id, now_ms).is_none() {
            return Ok(None);
        }
        self.reader
            .docs
            .load_doc_with_vector(doc_id, include_vector)
    }
}

/// Mutable state inside a Hot Namespace protected by a fast `std::sync::RwLock`.
pub struct NamespaceState {
    /// Distinguish a WAL-only synthetic epoch 0 from the first persisted epoch 0.
    pub manifest_persisted: bool,
    pub(crate) delta_res: MemoryReservation,
    hot_res: MemoryReservation,
    pub manifest: Manifest,
    /// Ordered OLDEST -> NEWEST (`segments.iter().rev()` visits NEWEST -> OLDEST).
    pub segments: Vec<ActiveSegment>,
    pub delta: DeltaOverlay,
    pub last_sync_ms: i64,
}

impl NamespaceState {
    /// A metadata-only commit may follow a remote compaction. Do not attach
    /// its epoch to a stale set of readers or skip WAL replay on refresh.
    pub(crate) fn install_metadata(&mut self, next: &Manifest) {
        if next.generation != self.manifest.generation
            || next.epoch < self.manifest.epoch
            || next.segments != self.manifest.segments
            || next.compacted_wal_seq != self.manifest.compacted_wal_seq
        {
            return;
        }
        let dim = self.manifest.vector_dim;
        let named = self.manifest.named_vector_dims.clone();
        self.manifest = next.clone();
        self.manifest.vector_dim = next.vector_dim.or(dim);
        for (space, d) in named {
            self.manifest.named_vector_dims.entry(space).or_insert(d);
        }
        self.manifest_persisted = true;
    }
}

/// Zero-IO plan for one immutable segment.
enum SegmentSource {
    Reused(Arc<OpenedSegment>),
    Fetch(SegmentNeeds, Option<Arc<OpenedSegment>>),
}

struct SegmentPlan<'a> {
    seg_ref: &'a SegmentRef,
    source: SegmentSource,
    reuse_del: Option<Arc<DeletionBitmap>>,
}

struct HydratedSegment {
    reader: Arc<OpenedSegment>,
    seg_warm: bool,
    del_bitmap: Arc<DeletionBitmap>,
    del_warm: bool,
}

/// Hard per-Hot-Namespace entry cap for the in-memory ACT-R access reinforcement buffer
/// (0 OSS PUTs on read hot path; opportunistically flushed on subsequent writes or compaction).
pub const MAX_ACCESS_BUFFER_ENTRIES: usize = 4_096;

/// Bounded FIFO in-memory buffer accumulating ACT-R `(delta_count, last_accessed_at_ms)` per doc ID.
/// Uses a two-phase `pending` + `in_flight` split so concurrent writers and compaction NEVER
/// double-count flushed accesses, failed CAS/IO rolls back cleanly, and readers never observe
/// a transient drop in `access_count` while a flush is in progress.
#[derive(Debug, Default)]
pub struct AccessBuffer {
    entries: HashMap<String, (u64, i64)>,
    order: VecDeque<String>,
    in_flight: HashMap<String, (u64, i64)>,
}

impl AccessBuffer {
    pub fn record(&mut self, doc_id: &str, now_ms: i64) {
        if let Some(slot) = self.entries.get_mut(doc_id) {
            slot.0 = slot.0.saturating_add(1);
            slot.1 = slot.1.max(now_ms);
            return;
        }
        while self.entries.len() >= MAX_ACCESS_BUFFER_ENTRIES {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        let owned = doc_id.to_string();
        self.entries.insert(owned.clone(), (1, now_ms));
        self.order.push_back(owned);
    }

    #[inline]
    pub fn peek(&self, doc_id: &str) -> Option<(u64, i64)> {
        match (self.entries.get(doc_id), self.in_flight.get(doc_id)) {
            (Some(&(c1, t1)), Some(&(c2, t2))) => Some((c1.saturating_add(c2), t1.max(t2))),
            (Some(&p), None) => Some(p),
            (None, Some(&f)) => Some(f),
            (None, None) => None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Atomically claims all currently pending access deltas and moves them into `in_flight`.
    /// Call [`AccessBuffer::commit_flush`] after durable commit + local state refresh, or
    /// [`AccessBuffer::rollback_flush`] on error/conflict.
    pub fn begin_flush(&mut self) -> Vec<(String, u64, i64)> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(String, u64, i64)> = self
            .entries
            .drain()
            .filter(|(_, (cnt, _))| *cnt > 0)
            .map(|(id, (cnt, ts))| (id, cnt, ts))
            .collect();
        self.order.clear();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        for (id, cnt, ts) in &out {
            self.in_flight
                .entry(id.clone())
                .and_modify(|slot| {
                    slot.0 = slot.0.saturating_add(*cnt);
                    slot.1 = slot.1.max(*ts);
                })
                .or_insert((*cnt, *ts));
        }
        out
    }

    /// Completes a previously claimed flush once durably persisted and reflected in local state.
    pub fn commit_flush(&mut self, flushed: &[(String, u64, i64)]) {
        for (id, cnt, _) in flushed {
            if let Some(slot) = self.in_flight.get_mut(id) {
                slot.0 = slot.0.saturating_sub(*cnt);
                if slot.0 == 0 {
                    self.in_flight.remove(id);
                }
            }
        }
    }

    /// Restores a previously claimed flush back into `entries` when WAL/Manifest commit fails.
    pub fn rollback_flush(&mut self, flushed: &[(String, u64, i64)]) {
        self.commit_flush(flushed);
        for (id, cnt, ts) in flushed {
            if *cnt == 0 {
                continue;
            }
            if let Some(slot) = self.entries.get_mut(id) {
                slot.0 = slot.0.saturating_add(*cnt);
                slot.1 = slot.1.max(*ts);
                continue;
            }
            while self.entries.len() >= MAX_ACCESS_BUFFER_ENTRIES {
                if let Some(evicted) = self.order.pop_front() {
                    self.entries.remove(&evicted);
                } else {
                    break;
                }
            }
            self.entries.insert(id.clone(), (*cnt, *ts));
            self.order.push_back(id.clone());
        }
    }
}

/// RAII guard for an in-flight [`AccessBuffer`] flush. Automatically rolls back into `pending`
/// on drop unless [`AccessFlushGuard::commit`] is called after durable persistence.
pub struct AccessFlushGuard {
    handle: Arc<HotNamespace>,
    entries: Vec<(String, u64, i64)>,
    committed: bool,
}

impl AccessFlushGuard {
    pub(crate) fn handle(&self) -> Arc<HotNamespace> {
        Arc::clone(&self.handle)
    }

    #[inline]
    pub fn entries(&self) -> &[(String, u64, i64)] {
        &self.entries
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn commit(mut self) {
        if !self.committed && !self.entries.is_empty() {
            self.handle
                .access_buffer
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commit_flush(&self.entries);
            self.committed = true;
        }
    }
}

impl Drop for AccessFlushGuard {
    fn drop(&mut self) {
        if !self.committed && !self.entries.is_empty() {
            self.handle
                .access_buffer
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rollback_flush(&self.entries);
        }
    }
}

/// Active Hot Namespace handle cached in RAM.
pub struct HotNamespace {
    pub generation: Option<String>,
    pub namespace_id: String,
    /// Per-namespace async write/compaction mutex so local concurrent writers serialize cleanly.
    pub write_lock: tokio::sync::Mutex<()>,
    pub state: RwLock<NamespaceState>,
    /// Bounded zero-PUT in-memory ACT-R access reinforcement buffer (`<= 4,096` entries).
    pub access_buffer: Mutex<AccessBuffer>,
    pub last_access_ms: AtomicI64,
    /// Set once `delete_namespace` acquires `write_lock` so in-flight writers abort immediately.
    pub deleted: AtomicBool,
}

impl HotNamespace {
    pub fn touch(&self, now_ms: i64) {
        self.last_access_ms.store(now_ms, Ordering::Relaxed);
    }

    #[inline]
    pub fn reserved_mem_bytes(&self) -> u64 {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        st.hot_res.bytes() + st.delta_res.bytes() + reclaimable_readers(&st.segments)
    }

    /// Records query recalls in RAM (0 OSS PUTs; bounded to `MAX_ACCESS_BUFFER_ENTRIES`).
    pub fn record_accesses(&self, doc_ids: &[String], now_ms: i64) {
        if doc_ids.is_empty() {
            return;
        }
        let mut buf = self.access_buffer.lock().unwrap_or_else(|e| e.into_inner());
        for id in doc_ids {
            buf.record(id, now_ms);
        }
    }

    /// Peeks pending + in-flight buffered `(delta_count, last_accessed_at_ms)` for `doc_id`.
    #[inline]
    pub fn peek_access(&self, doc_id: &str) -> Option<(u64, i64)> {
        self.access_buffer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peek(doc_id)
    }

    /// Atomically claims pending buffered accesses for durable WAL/compaction persistence.
    pub fn begin_access_flush(self: &Arc<Self>) -> AccessFlushGuard {
        let entries = self
            .access_buffer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_flush();
        AccessFlushGuard {
            handle: Arc::clone(self),
            entries,
            committed: false,
        }
    }
}

/// Read-only immutable historical snapshot handle cached separately from live Hot namespaces
/// so `as_of` time-travel queries never pollute or evict live `DeltaOverlay` state.
pub struct SnapshotHandle {
    _mem_res: MemoryReservation,
    pub namespace_id: String,
    pub epoch: u64,
    pub manifest: Manifest,
    /// Ordered OLDEST -> NEWEST, paired with each segment's historical `.del` bitmap.
    pub segments: RwLock<Vec<ActiveSegment>>,
    pub last_access_ms: AtomicI64,
}

impl SnapshotHandle {
    pub fn touch(&self, now_ms: i64) {
        self.last_access_ms.store(now_ms, Ordering::Relaxed);
    }
}

/// Priority tier for block-level local NVMe/disk cache eviction (RocksDB / ES Searchable Snapshots).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskBlockTier {
    /// Small critical metadata (`kseg_v2_footer.json`, `seg_meta.json`, `vec_header.bin`, `docs.kcol`, `.del`).
    Metadata,
    /// Large evictable data blocks (`partitions/p_*.bin`, `vec.idx`, `ft.idx`, `docs_vec.bin`).
    Data,
}

#[derive(Debug, Clone)]
struct DiskBlockEntry {
    ns: String,
    size_bytes: u64,
    last_access_ms: i64,
    tier: DiskBlockTier,
    /// `true` for lazy KRBQ partitions and full-text blocks, which can be evicted independently
    /// even while the namespace is Hot without wiping the segment directory or breaking open mmaps.
    evictable_while_hot: bool,
}

#[derive(Debug, Clone)]
struct DiskCacheEntry {
    size_bytes: u64,
    last_access_ms: i64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CacheMetrics {
    pub hot_namespaces: usize,
    pub warm_namespaces: usize,
    pub disk_cache_bytes: u64,
    #[serde(default)]
    pub disk_reserved_bytes: u64,
    #[serde(default)]
    pub disk_peak_bytes: u64,
    #[serde(default)]
    pub disk_rejections: u64,
    #[serde(default)]
    pub disk_recovered_temps: u64,
    pub delta_heap_bytes: u64,
    pub hits_hot: u64,
    pub hits_warm: u64,
    pub hits_cold: u64,
    pub hot_evictions: u64,
    pub disk_evictions: u64,
    #[serde(default)]
    pub disk_block_evictions: u64,
}

/// Read-only per-namespace introspection snapshot for `__sys_namespaces`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceCacheSnapshot {
    pub namespace: String,
    pub state: &'static str,
    pub pinned: bool,
    pub epoch: u64,
    pub live_docs: u64,
    pub segment_count: u64,
    pub segment_bytes: u64,
    pub delta_bytes: u64,
    pub uncompacted_wals: u64,
    pub disk_cache_bytes: u64,
    pub last_access_ms: i64,
}

/// Read-only per-segment introspection snapshot for `__sys_segments`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCacheSnapshot {
    pub namespace: String,
    pub seg_id: String,
    pub level: u64,
    pub fulltext_engine: String,
    pub vector_engine: String,
    pub tokenizer_id: String,
    pub kcol_edition: u64,
    pub size_bytes: u64,
    pub doc_count: u64,
    pub live_docs: u64,
    pub del_gen: u64,
    pub tombstones: u64,
    pub cache_state: String,
}

fn detect_segment_kcol_edition(seg_dir: &Path) -> u64 {
    let kcol_path = seg_dir.join(DOCS_KCOL_FILE);
    let Ok(mut f) =
        fs::File::open(kcol_path).or_else(|_| fs::File::open(seg_dir.join(lazy_docs::META_FILE)))
    else {
        return 0;
    };
    let mut magic = [0u8; 4];
    use std::io::Read as _;
    if f.read_exact(&mut magic).is_err() {
        return 0;
    }
    if &magic == crate::storage::layout::tree::KCOL2_MAGIC {
        2
    } else if &magic == b"KCOL" {
        1
    } else {
        0
    }
}

/// Layer 3 Scale-to-Zero Cache & Namespace Lifecycle Manager:
/// - Dormant namespaces consume **0 bytes** in RAM and **0 bytes** on local disk
/// - Cancellation-safe Per-Namespace Single-Flight prevents cold-start stampedes
/// - Hot Handle LRU bounds open readers (`max_hot_namespaces`, default 64 on 2C2G)
/// - Bounded read-only Snapshot Handle LRU (`max_snapshot_handles`, default 16) isolates `as_of` queries
/// - Block-Level Local Disk LRU with High-Priority Metadata Tier (`max_disk_bytes`, default 2 GiB)
type SnapshotInflightMap = Mutex<HashMap<(String, u64), Weak<tokio::sync::Mutex<()>>>>;

const HOT_HANDLE_ESTIMATED_BYTES: u64 = 16 * 1024;

/// Handle-owned vectors and segment descriptors only. Reader allocations
/// have their own lifetime, distinct from both live and snapshot handles.
fn handle_bytes(manifest: &Manifest, segments: &[ActiveSegment]) -> u64 {
    let mut bytes = HOT_HANDLE_ESTIMATED_BYTES
        + std::mem::size_of_val(segments) as u64
        + (manifest.segments.capacity() * std::mem::size_of::<SegmentRef>()) as u64;
    for s in &manifest.segments {
        bytes += (s.seg_id.capacity()
            + s.fulltext_engine.capacity()
            + s.vector_engine.capacity()
            + s.tokenizer_id.capacity()) as u64;
    }
    bytes
}

// Physical generation paths share the logical namespace's disk quota and pin.
fn logical_namespace(ns: &str) -> &str {
    ns.split_once('/').map_or(ns, |(logical, _)| logical)
}

#[derive(Default)]
struct DiskUsage {
    namespaces: HashMap<String, DiskCacheEntry>,
    blocks: HashMap<PathBuf, DiskBlockEntry>,
    total_bytes: u64,
    evictions: u64,
    block_evictions: u64,
    owners: Vec<Weak<CacheResidency>>,
    leases: HashMap<PathBuf, Weak<()>>,
    lease_calls: u64,
    fills: HashMap<PathBuf, Weak<tokio::sync::Mutex<()>>>,
    pending: HashSet<PathBuf>,
    orphans: Vec<(PathBuf, u64)>,
    growth_bytes: u64,
    reserved_bytes: u64,
    peak_bytes: u64,
    rejections: u64,
    recovered_temps: u64,
}

impl DiskUsage {
    fn set_size(&mut self, ns: &str, size_bytes: u64, now: i64) {
        let old = if size_bytes == 0 {
            self.namespaces.remove(ns)
        } else {
            self.namespaces.insert(
                ns.to_string(),
                DiskCacheEntry {
                    size_bytes,
                    last_access_ms: now,
                },
            )
        };
        self.total_bytes = self
            .total_bytes
            .saturating_sub(old.map_or(0, |e| e.size_bytes))
            .saturating_add(size_bytes);
    }

    // Serialize a full refresh with incremental publication and eviction. In particular
    // a snapshot taken before a concurrent lazy fetch must not erase its accounting.
    fn scan_namespace(
        &mut self,
        ns: &str,
        dir: &Path,
        now: i64,
        recover: bool,
    ) -> std::io::Result<()> {
        let mut files = Vec::new();
        collect_files_recursive(dir, &mut files, recover, &mut self.recovered_temps)?;
        if self.namespaces.contains_key(ns) {
            let present: HashSet<&Path> = files.iter().map(|(p, _)| p.as_path()).collect();
            self.blocks
                .retain(|p, e| e.ns != ns || present.contains(p.as_path()));
        }
        let mut size = 0u64;
        for (path, size_bytes) in files {
            size = size.saturating_add(size_bytes);
            if self
                .blocks
                .get(&path)
                .is_some_and(|old| old.size_bytes == size_bytes)
            {
                continue;
            }
            let (tier, evictable_while_hot) = classify_disk_block(&path);
            self.blocks.insert(
                path,
                DiskBlockEntry {
                    ns: ns.to_string(),
                    size_bytes,
                    last_access_ms: now,
                    tier,
                    evictable_while_hot,
                },
            );
        }
        self.set_size(ns, size, now);
        Ok(())
    }
}

// The reader lives inside a resident handle. Only a weak link may point back to
// this state, otherwise dropping an engine would leak every lazy full-text reader.
struct CacheResidency {
    hot: Mutex<HashMap<String, Arc<HotNamespace>>>,
    pinned: Mutex<HashSet<String>>,
    snapshots: Mutex<HashMap<(String, u64), Arc<SnapshotHandle>>>,
    budget: Arc<DiskBudget>,
    max_disk_bytes: u64,
    metadata_disk_reserve_ratio: f64,
    clock: Arc<dyn Clock>,
}

impl CacheResidency {
    fn disk(&self) -> std::sync::MutexGuard<'_, DiskUsage> {
        self.budget.usage.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn hot(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<HotNamespace>>> {
        self.hot.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn snapshots(&self) -> std::sync::MutexGuard<'_, HashMap<(String, u64), Arc<SnapshotHandle>>> {
        self.snapshots.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pinned(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.pinned.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn enforce_budget(&self, disk: &mut DiskUsage, protected_ns: Option<&str>) {
        let target = self.max_disk_bytes.saturating_sub(disk.growth_bytes);
        self.trim_to(disk, protected_ns, target, false);
    }

    fn trim_to(
        &self,
        disk: &mut DiskUsage,
        protected_ns: Option<&str>,
        target: u64,
        admission: bool,
    ) {
        if disk.total_bytes <= target {
            return;
        }
        // Lock order is disk -> hot -> snapshots -> pinned across all engines
        // attached to this cache root. Hold none of the latter during unlink.
        let mut active = HashSet::new();
        let mut pinned = HashSet::new();
        for owner in disk.owners.iter().filter_map(Weak::upgrade) {
            active.extend(owner.hot().keys().cloned());
            active.extend(owner.snapshots().values().map(|h| h.namespace_id.clone()));
            pinned.extend(owner.pinned().iter().cloned());
        }
        let reserve = (self.max_disk_bytes as f64 * self.metadata_disk_reserve_ratio) as u64;
        let metadata: u64 = disk
            .blocks
            .values()
            .filter(|b| b.tier == DiskBlockTier::Metadata)
            .map(|b| b.size_bytes)
            .sum();
        // A v1 segment is one archive. A v2 directory index is also a
        // single archive, even when it contains many physical files.
        // Removing only a child would leave a false cache hit on reopen.
        let legacy: HashSet<_> = disk
            .blocks
            .keys()
            .filter(|p| p.ends_with(crate::storage::kseg::DOCS_JSONL_FILE))
            .filter_map(|p| p.parent())
            .collect();
        let mut trees: HashMap<PathBuf, disk_budget::EvictionTree> = HashMap::new();
        let mut reclaimable = 0u64;
        let mut victims = Vec::new();
        for (path, block) in &disk.blocks {
            if pinned.contains(&block.ns) {
                continue;
            }
            let cold = protected_ns != Some(block.ns.as_str()) && !active.contains(&block.ns);
            if let Some(tree) = disk_budget::archive_root(path, &legacy) {
                if cold {
                    trees.entry(tree.to_owned()).or_default().push(path, block);
                }
                continue;
            }
            if disk.protected(path, block.evictable_while_hot) {
                continue;
            }
            let priority = match block.tier {
                DiskBlockTier::Data if cold => 0,
                DiskBlockTier::Data if block.evictable_while_hot => 1,
                DiskBlockTier::Metadata if cold && metadata > reserve => 2,
                DiskBlockTier::Metadata if cold => 3,
                _ => continue,
            };
            reclaimable = reclaimable.saturating_add(block.size_bytes);
            victims.push((priority, block.last_access_ms, path.clone()));
        }
        for (path, tree) in &trees {
            if disk.tree_busy(path) {
                continue;
            }
            let priority = if !tree.metadata {
                0
            } else if metadata > reserve {
                2
            } else {
                3
            };
            reclaimable = reclaimable.saturating_add(tree.bytes);
            victims.push((priority, tree.last_access_ms, path.clone()));
        }
        // An impossible admission should not flush unrelated cache entries.
        if admission && disk.total_bytes.saturating_sub(reclaimable) > target {
            return;
        }
        victims.sort_unstable();
        for (_, _, path) in victims {
            if disk.total_bytes <= target {
                break;
            }
            if let Some(tree) = trees.remove(&path) {
                self.evict_tree(disk, &path, tree);
                continue;
            }
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    // A failed unlink still consumes budget. Try other victims.
                    continue;
                }
            }
            let Some(block) = disk.blocks.remove(&path) else {
                continue;
            };
            disk.block_evictions += 1;
            disk.total_bytes = disk.total_bytes.saturating_sub(block.size_bytes);
            if let Some(entry) = disk.namespaces.get_mut(&block.ns) {
                entry.size_bytes = entry.size_bytes.saturating_sub(block.size_bytes);
                if entry.size_bytes == 0 {
                    disk.namespaces.remove(&block.ns);
                    disk.evictions += 1;
                    // Do not recursively delete a directory where a concurrent
                    // lazy fetch may have just published a still-unregistered file.
                }
            }
        }
    }
}

fn write_file_atomic(storage: &StorageClient, path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", Ulid::new()));
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = storage.check_cache_rename(path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        if path.exists() {
            return Ok(());
        }
        return Err(e.into());
    }
    Ok(())
}

struct LazyDiskTracker {
    owner: Weak<CacheResidency>,
    // The ledger has only weak links to managers. Keep it alive for
    // read leases after an engine closes without retaining its LRU.
    budget: Arc<DiskBudget>,
}

impl LazyDiskTracker {
    fn new(owner: &Arc<CacheResidency>, _ns: &str) -> Self {
        Self {
            owner: Arc::downgrade(owner),
            budget: owner.budget.clone(),
        }
    }

    fn touch(&self, path: &Path) {
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let mut disk = owner.disk();
        if let Some(entry) = disk.blocks.get_mut(path) {
            entry.last_access_ms = owner.clock.now_ms();
        }
    }
}

// A hint for the last private read. The complete immutable manifest lives
// in the ordinary bounded block cache. No filtered readers are retained.
#[derive(Clone)]
struct PruningRoot {
    namespace: String,
    generation: Option<String>,
    epoch: u64,
    checksum: u32,
}

pub struct NamespaceCacheManager {
    cfg: CacheConfig,
    storage: Arc<StorageClient>,
    registry: Arc<EngineRegistry>,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryManager>,
    block_cache: Arc<SegmentedBlockCache>,
    pruning_root: Mutex<Option<PruningRoot>>,
    residency: Arc<CacheResidency>,
    inflight: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
    snapshot_inflight: SnapshotInflightMap,
    #[cfg(feature = "ft-tantivy")]
    ft_tail: Option<lazy_ft::TailHint>,

    hits_hot: AtomicU64,
    hits_warm: AtomicU64,
    hits_cold: AtomicU64,
    hot_evictions: AtomicU64,
}

impl NamespaceCacheManager {
    pub fn new(
        cfg: CacheConfig,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        let memory = MemoryManager::new(512 * 1024 * 1024);
        let block_cache = SegmentedBlockCache::new(64 * 1024 * 1024, memory.clone());
        Self::new_with_runtime(cfg, storage, registry, clock, memory, block_cache, 0.15)
    }

    pub fn new_with_runtime(
        mut cfg: CacheConfig,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        clock: Arc<dyn Clock>,
        memory: Arc<MemoryManager>,
        block_cache: Arc<SegmentedBlockCache>,
        metadata_disk_reserve_ratio: f64,
    ) -> Result<Self> {
        fs::create_dir_all(&cfg.dir)?;
        let mgr = Self {
            residency: Arc::new(CacheResidency {
                hot: Mutex::new(HashMap::new()),
                pinned: Mutex::new(HashSet::new()),
                snapshots: Mutex::new(HashMap::new()),
                budget: DiskBudget::open(&mut cfg, clock.now_ms())?,
                max_disk_bytes: cfg.max_disk_bytes,
                metadata_disk_reserve_ratio: metadata_disk_reserve_ratio.clamp(0.0, 0.8),
                clock: clock.clone(),
            }),
            cfg,
            storage,
            registry,
            clock,
            memory,
            block_cache,
            pruning_root: Mutex::default(),
            inflight: Mutex::new(HashMap::new()),
            snapshot_inflight: Mutex::new(HashMap::new()),
            #[cfg(feature = "ft-tantivy")]
            ft_tail: None,
            hits_hot: AtomicU64::new(0),
            hits_warm: AtomicU64::new(0),
            hits_cold: AtomicU64::new(0),
            hot_evictions: AtomicU64::new(0),
        };
        {
            let mut disk = mgr.residency.disk();
            disk.owners.retain(|v| v.strong_count() != 0);
            disk.owners.push(Arc::downgrade(&mgr.residency));
            mgr.residency.enforce_budget(&mut disk, None);
            if disk.total_bytes > mgr.cfg.max_disk_bytes {
                return Err(KallimaError::ResourceExhausted {
                    pool: "disk_cache",
                    requested: disk.total_bytes,
                    available: mgr.cfg.max_disk_bytes,
                });
            }
            disk.peak_bytes = disk.peak_bytes.max(disk.total_bytes + disk.reserved_bytes);
        }
        Ok(mgr)
    }

    #[cfg(all(feature = "ft-tantivy", any(test, feature = "experimental-routing")))]
    pub(crate) fn with_sequential_ft_probes(mut self) -> Self {
        self.ft_tail = Some(lazy_ft::TailHint::default());
        self
    }

    /// Pins `ns` so it is exempt from Hot LRU, idle unload, memory-pressure eviction, and Disk LRU.
    /// Enforces `CacheConfig::max_pinned_namespaces` (`default = 8`). Returns `Ok(true)` if newly
    /// pinned or `Ok(false)` if already pinned.
    pub fn pin_namespace(&self, ns: &str) -> Result<bool> {
        let mut pinned = self.residency.pinned();
        if pinned.contains(ns) {
            return Ok(false);
        }
        let cap = self.cfg.max_pinned_namespaces;
        if cap == 0 || pinned.len() >= cap {
            return Err(KallimaError::QuotaExceeded {
                namespace: ns.to_string(),
                resource: "pinned_namespaces",
                current: pinned.len() as u64,
                limit: cap as u64,
            });
        }
        pinned.insert(ns.to_string());
        Ok(true)
    }

    /// Unpins `ns`, returning `true` if it was previously pinned.
    pub fn unpin_namespace(&self, ns: &str) -> bool {
        self.residency.pinned().remove(ns)
    }

    #[inline]
    pub fn is_pinned(&self, ns: &str) -> bool {
        self.residency.pinned().contains(ns)
    }

    pub fn pinned_namespaces(&self) -> Vec<String> {
        let mut out: Vec<String> = self.residency.pinned().iter().cloned().collect();
        out.sort_unstable();
        out
    }

    pub fn max_pinned_namespaces(&self) -> usize {
        self.cfg.max_pinned_namespaces
    }

    pub fn block_cache(&self) -> &Arc<SegmentedBlockCache> {
        &self.block_cache
    }

    pub fn block_cache_stats(&self) -> BlockCacheStats {
        self.block_cache.stats()
    }

    pub fn ns_cache_dir(&self, ns: &str) -> PathBuf {
        self.cfg.dir.join("ns").join(ns)
    }

    pub fn seg_cache_dir(&self, ns: &str, seg_id: &str) -> PathBuf {
        self.ns_cache_dir(ns).join(format!("seg_{seg_id}"))
    }

    pub fn del_cache_path(&self, ns: &str, seg_id: &str, del_gen: u64) -> PathBuf {
        self.ns_cache_dir(ns)
            .join(format!("del_{seg_id}_{del_gen:06}.bin"))
    }

    pub fn tmp_build_dir(&self, tag: &str) -> PathBuf {
        self.cfg.dir.join(".tmp").join(tag)
    }

    /// Returns `(total_delta_heap_bytes, heaviest_uncompacted_ns)` across all currently Hot namespaces.
    pub fn delta_memory_snapshot(&self) -> (usize, Option<(String, usize)>) {
        let handles: Vec<(String, Arc<HotNamespace>)> = {
            let hot = self.residency.hot();
            hot.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let mut total = 0usize;
        let mut heaviest: Option<(String, usize)> = None;
        for (ns, h) in handles {
            let st = h.state.read().unwrap_or_else(|e| e.into_inner());
            let bytes = st.delta.estimated_heap_bytes;
            total = total.saturating_add(bytes);
            if st.delta.uncompacted_wal_count > 0
                && bytes > 0
                && heaviest.as_ref().is_none_or(|(_, best)| bytes > *best)
            {
                heaviest = Some((ns, bytes));
            }
        }
        (total, heaviest)
    }

    pub fn metrics(&self) -> CacheMetrics {
        let (delta_heap_bytes, _) = self.delta_memory_snapshot();
        let disk = self.residency.disk();
        let hot_guard = self.residency.hot();
        let hot_len = hot_guard.len();
        let warm_count = disk
            .namespaces
            .keys()
            .filter(|ns| !hot_guard.contains_key(*ns))
            .count();
        drop(hot_guard);

        CacheMetrics {
            hot_namespaces: hot_len,
            warm_namespaces: warm_count,
            disk_cache_bytes: disk.total_bytes,
            disk_reserved_bytes: disk.reserved_bytes,
            disk_peak_bytes: disk.peak_bytes,
            disk_rejections: disk.rejections,
            disk_recovered_temps: disk.recovered_temps,
            delta_heap_bytes: delta_heap_bytes as u64,
            hits_hot: self.hits_hot.load(Ordering::Relaxed),
            hits_warm: self.hits_warm.load(Ordering::Relaxed),
            hits_cold: self.hits_cold.load(Ordering::Relaxed),
            hot_evictions: self.hot_evictions.load(Ordering::Relaxed),
            disk_evictions: disk.evictions,
            disk_block_evictions: disk.block_evictions,
        }
    }

    /// Looks up or hydrates a namespace (defaulting to full `SegmentNeeds::ALL`).
    pub async fn get_or_hydrate(
        &self,
        ns: &str,
        create_if_missing: bool,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        self.get_or_hydrate_with(ns, create_if_missing, SegmentNeeds::ALL)
            .await
    }

    /// Looks up or hydrates a namespace with component-level `.kseg v2` HTTP `Range` partial loading.
    /// Returns `Ok(None)` if `create_if_missing == false` and the namespace does not exist.
    pub async fn get_or_hydrate_with(
        &self,
        ns: &str,
        create_if_missing: bool,
        needs: SegmentNeeds,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        self.hydrate_filtered(ns, create_if_missing, needs, None)
            .await
    }

    fn pruning_root_key(&self, ns: &str, generation: Option<&str>, epoch: u64) -> BlockCacheKey {
        let path = self
            .storage
            .manifest_epoch_key(&generation_ns(ns, generation), epoch);
        BlockCacheKey::new(path.as_ref(), "complete-manifest")
    }

    fn previous_pruning_root(&self, ns: &str) -> Option<Manifest> {
        let hint = self
            .pruning_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|h| h.namespace == ns)
            .cloned()?;
        let key = self.pruning_root_key(ns, hint.generation.as_deref(), hint.epoch);
        let bytes = self.block_cache.get_leased(&key, false)?;
        if crc32fast::hash(&bytes) != hint.checksum {
            return None;
        }
        let mut root = crate::storage::manifest::decode_manifest(&bytes, ns, hint.epoch).ok()?;
        root.generation = hint.generation;
        Some(root)
    }

    fn remember_pruning_root(&self, ns: &str, root: &Manifest, bytes: &[u8]) {
        if !self.block_cache.can_hold(bytes.len() as u64) {
            return;
        }
        let key = self.pruning_root_key(ns, root.generation.as_deref(), root.epoch);
        if self.block_cache.insert(key, Arc::from(bytes), false) {
            let hint = PruningRoot {
                namespace: ns.to_owned(),
                generation: root.generation.clone(),
                epoch: root.epoch,
                checksum: crc32fast::hash(bytes),
            };
            *self.pruning_root.lock().unwrap_or_else(|e| e.into_inner()) = Some(hint);
        }
    }

    pub(crate) async fn hydrate_filtered(
        &self,
        ns: &str,
        create_if_missing: bool,
        needs: SegmentNeeds,
        filter: Option<&crate::types::Filter>,
    ) -> Result<Option<(Arc<HotNamespace>, CacheStatus)>> {
        let now = self.clock.now_ms();
        // Never upgrade excluded readers on a shared handle. A filtered view
        // uses a fresh listing and a private handle when the old view can prune.
        let hot = || {
            self.peek_hot(ns).filter(|handle| {
                filter.is_none_or(|f| {
                    let state = handle.state.read().unwrap_or_else(|e| e.into_inner());
                    state.manifest.pruned_segments(f).is_none()
                })
            })
        };

        // 1. Fast in-memory Hot path (zero async lock contention) when all requested components are ready.
        if let Some(handle) = hot() {
            let satisfied = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                st.segments.iter().all(|s| s.reader.satisfies(&needs))
            };
            if satisfied {
                handle.touch(now);
                self.touch_disk_lru(ns, now);
                self.hits_hot.fetch_add(1, Ordering::Relaxed);
                return Ok(Some((handle, CacheStatus::Hot)));
            }
        }

        // 2. Acquire per-namespace Single-Flight hydration mutex.
        let flight_lock = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, w| w.strong_count() > 0);
            if let Some(existing) = map.get(ns).and_then(Weak::upgrade) {
                existing
            } else {
                let lock = Arc::new(tokio::sync::Mutex::new(()));
                map.insert(ns.to_string(), Arc::downgrade(&lock));
                lock
            }
        };

        let _guard = flight_lock.lock().await;

        // 3. Double-check `hot` map: either share an already-hydrated handle or upgrade missing components in-place!
        let now = self.clock.now_ms();
        if let Some(handle) = hot() {
            let satisfied = {
                let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
                st.segments.iter().all(|s| s.reader.satisfies(&needs))
            };
            if satisfied {
                handle.touch(now);
                self.touch_disk_lru(ns, now);
                self.hits_hot.fetch_add(1, Ordering::Relaxed);
                return Ok(Some((handle, CacheStatus::Hot)));
            }
            // A component upgrade returns Warm/Cold and callers won't perform a Hot refresh.
            self.refresh_if_needed_with(&handle, true, needs.clone())
                .await?;
            // Serialize publication with WAL replay and manifest refresh. A
            // concurrent upgrade must never replace a full reader with a
            // metadata-only reader computed from an earlier snapshot.
            let all_warm = {
                let _writer = handle.write_lock.lock().await;
                self.upgrade_handle_segments(&handle, &needs).await?
            };
            handle.touch(now);
            self.touch_disk_lru(ns, now);
            let tier = if all_warm {
                self.hits_warm.fetch_add(1, Ordering::Relaxed);
                CacheStatus::Warm
            } else {
                self.hits_cold.fetch_add(1, Ordering::Relaxed);
                CacheStatus::Cold
            };
            return Ok(Some((handle, tier)));
        }

        // 4. Validate exactly as for Hot refresh. The cursor starts at the
        // compacted WAL boundary because private reads always replay the tail.
        let t_manifest = Instant::now();
        let use_hint = filter.is_some() && !crate::runtime::context::current_bypass_cache();
        let prior = use_hint.then(|| self.previous_pruning_root(ns)).flatten();
        let listing = match &prior {
            Some(root) => {
                self.storage
                    .inspect_hot_namespace(
                        ns,
                        root.generation.as_deref(),
                        Some(root.epoch),
                        root.compacted_wal_seq,
                    )
                    .await?
            }
            None => self.storage.inspect_namespace(ns).await?,
        };
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }

        if listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty() {
            if !create_if_missing {
                return Ok(None);
            }
            let generation = match listing.generation {
                Some(id) => id,
                None => self.storage.ensure_generation(ns).await?,
            };
            let mut manifest = Manifest::new_empty(ns, now);
            manifest.generation = Some(generation.clone());
            let mem_res = self
                .memory
                .try_reserve(MemoryPoolKind::HotReaders, HOT_HANDLE_ESTIMATED_BYTES)?;
            let handle = Arc::new(HotNamespace {
                generation: Some(generation),
                namespace_id: ns.to_string(),
                write_lock: tokio::sync::Mutex::new(()),
                state: RwLock::new(NamespaceState {
                    hot_res: mem_res,
                    delta_res: self.memory.try_reserve(MemoryPoolKind::DeltaOverlay, 0)?,
                    manifest_persisted: false,
                    manifest,
                    segments: Vec::new(),
                    delta: DeltaOverlay::new(0),
                    last_sync_ms: now,
                }),
                access_buffer: Mutex::new(AccessBuffer::default()),
                last_access_ms: AtomicI64::new(now),
                deleted: AtomicBool::new(false),
            });
            self.insert_hot_with_lru(ns, handle.clone());
            self.hits_cold.fetch_add(1, Ordering::Relaxed);
            return Ok(Some((handle, CacheStatus::Cold)));
        }

        // 5. Load latest manifest (or synthesize epoch 0 if only WALs exist prior to manifest creation).
        let mut fetched = None;
        let validated = prior.filter(|m| {
            m.generation == listing.generation && Some(m.epoch) == listing.latest_manifest_epoch
        });
        let mut manifest = match (validated, listing.latest_manifest_epoch) {
            (Some(root), _) => root,
            (None, Some(ep)) => {
                let (root, bytes) = crate::storage::manifest::load_manifest_with_bytes(
                    &self.storage,
                    ns,
                    ep,
                    listing.generation.as_deref(),
                )
                .await?
                .ok_or_else(|| {
                    KallimaError::PreconditionFailed(format!(
                        "manifest {ep} changed during hydration of {ns}"
                    ))
                })?;
                if use_hint {
                    fetched = Some(bytes);
                }
                root
            }
            (None, None) => {
                let mut empty = Manifest::new_empty(ns, now);
                empty.generation = listing.generation.clone();
                empty
            }
        };
        if let Some(prof) = current_profile() {
            prof.add_manifest_us(t_manifest.elapsed().as_micros() as u64);
        }

        // 6. Fetch uncompacted WALs (`seq > manifest.compacted_wal_seq`); if any `WalOp::Patch` or
        //    `WalOp::Supersede` is present, include `lossless_vec` so mutated docs preserve vectors.
        let t_wal = Instant::now();
        let mut pending_wals = Vec::new();
        let mut has_patch = false;
        for &seq in &listing.wal_seqs {
            if seq > manifest.compacted_wal_seq {
                {
                    let (batch, len, crc) =
                        read_for_generation(&self.storage, ns, seq, listing.generation.as_deref())
                            .await?
                            .ok_or_else(|| {
                                KallimaError::PreconditionFailed(format!(
                                    "WAL {seq} changed during hydration of {ns}"
                                ))
                            })?;
                    if batch.ops.iter().any(|op| {
                        matches!(
                            op,
                            crate::storage::wal::WalOp::Patch { .. }
                                | crate::storage::wal::WalOp::Supersede { .. }
                        )
                    }) {
                        has_patch = true;
                    }
                    pending_wals.push((batch, len, crc));
                }
            }
        }
        let open_needs = if has_patch {
            needs.union(&SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
        } else {
            needs
        };

        // Patches and supersessions can turn an excluded row into a match.
        // They need the original body and vectors before applying the filter.
        let selected = filter
            .filter(|_| !has_patch)
            .and_then(|f| manifest.pruned_segments(f));
        if let Some(bytes) = fetched.filter(|_| selected.is_some()) {
            self.remember_pruning_root(ns, &manifest, &bytes);
        }
        let physical = generation_ns(ns, listing.generation.as_deref());
        let (segments, all_warm) = self
            .open_view_segments(
                &physical,
                Some(&manifest),
                selected.as_deref().unwrap_or(&manifest.segments),
                &[],
                open_needs,
            )
            .await?;
        let tier = if !segments.is_empty() && all_warm {
            CacheStatus::Warm
        } else {
            CacheStatus::Cold
        };

        let mut delta = DeltaOverlay::new(manifest.compacted_wal_seq);
        for (batch, len, crc) in pending_wals {
            delta.apply_wal_batch_with_catalog(
                &batch,
                len,
                crc,
                &segments,
                Some(&manifest.column_catalog),
            );
        }
        if let Some(prof) = current_profile() {
            prof.add_wal_replay_us(t_wal.elapsed().as_micros() as u64);
        }
        if manifest.vector_dim.is_none() {
            manifest.vector_dim = delta
                .upserts
                .values()
                .find_map(|d| d.vector.as_ref().map(Vec::len));
        }
        for (space, &dim) in &delta.named_vector_dims {
            manifest
                .named_vector_dims
                .entry(space.clone())
                .or_insert(dim);
        }

        match tier {
            CacheStatus::Warm => {
                self.hits_warm.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.hits_cold.fetch_add(1, Ordering::Relaxed);
            }
        }

        let est_mem = handle_bytes(&manifest, &segments);
        let mem_res = self
            .memory
            .try_reserve(MemoryPoolKind::HotReaders, est_mem)?;

        let handle = Arc::new(HotNamespace {
            generation: listing.generation,
            namespace_id: ns.to_string(),
            write_lock: tokio::sync::Mutex::new(()),
            state: RwLock::new(NamespaceState {
                hot_res: mem_res,
                delta_res: self.memory.try_reserve(
                    MemoryPoolKind::DeltaOverlay,
                    delta.estimated_heap_bytes as u64,
                )?,
                manifest_persisted: listing.latest_manifest_epoch.is_some(),
                manifest,
                segments,
                delta,
                last_sync_ms: now,
            }),
            access_buffer: Mutex::new(AccessBuffer::default()),
            last_access_ms: AtomicI64::new(now),
            deleted: AtomicBool::new(false),
        });

        // Keep the full manifest for quota accounting. A partial reader set
        // must never leak into writes, unfiltered queries or another filter.
        if selected.is_none() && (filter.is_none() || self.peek_hot(ns).is_none()) {
            self.insert_hot_with_lru(ns, handle.clone());
        }
        Ok(Some((handle, tier)))
    }

    /// Another read can refresh HEAD between hydration and cloning a view.
    /// Check and capture the same segment set under one state read lock.
    pub(crate) async fn read_state_with_needs<'a>(
        &self,
        handle: &'a HotNamespace,
        needs: &SegmentNeeds,
    ) -> Result<std::sync::RwLockReadGuard<'a, NamespaceState>> {
        {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            if st.segments.iter().all(|s| s.reader.satisfies(needs)) {
                return Ok(st);
            }
        }
        let _writer = handle.write_lock.lock().await;
        self.upgrade_handle_segments(handle, needs).await?;
        Ok(handle.state.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Upgrades any partially-hydrated segments on an already-Hot handle to satisfy `needs`,
    /// preserving already-loaded readers and fetching ONLY missing `.kseg v2` components via HTTP `Range`.
    pub(crate) async fn upgrade_handle_segments(
        &self,
        handle: &HotNamespace,
        needs: &SegmentNeeds,
    ) -> Result<bool> {
        let physical = generation_ns(&handle.namespace_id, handle.generation.as_deref());
        let (view, cur_segs) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            // Keep only the immutable directory binding while awaiting I/O.
            let root = &st.manifest;
            let mut view = Manifest::new_empty(&root.namespace_id, root.created_at_ms);
            view.segments = root.segments.clone();
            if needs.lazy_vec_ok && !root.navigation.is_empty() {
                view.generation = root.generation.clone();
                view.epoch = root.epoch;
                view.compacted_wal_seq = root.compacted_wal_seq;
                view.vector_dim = root.vector_dim;
                view.named_vector_dims = root.named_vector_dims.clone();
                view.distance_metric = root.distance_metric;
                view.navigation = root.navigation.clone();
            }
            (view, st.segments.clone())
        };
        let routes = Routes::upgrade(self, &physical, &view, needs, &cur_segs);

        let mut upgraded_map: HashMap<String, Arc<OpenedSegment>> = HashMap::new();
        let mut all_warm = true;

        for seg_ref in &view.segments {
            let existing = cur_segs.iter().find(|a| a.reader.seg_id == seg_ref.seg_id);
            let combined_needs = match existing {
                Some(a) if a.reader.satisfies(needs) => continue,
                Some(a) => a.reader.upgrade_needs(needs),
                None => needs.clone(),
            };
            let (opened, w) = self
                .load_segment_reusing_sidecars(
                    &physical,
                    seg_ref,
                    combined_needs,
                    existing.map(|a| a.reader.as_ref()),
                    routes.as_ref(),
                )
                .await?;
            if !w {
                all_warm = false;
            }
            upgraded_map.insert(seg_ref.seg_id.clone(), Arc::new(opened));
        }

        if !upgraded_map.is_empty() {
            let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
            for active in &mut st.segments {
                if let Some(new_reader) = upgraded_map.get(&active.reader.seg_id) {
                    active.reader = new_reader.clone();
                }
            }
        }
        Ok(all_warm)
    }

    /// Returns the currently Hot handle for `ns` without hydrating or altering LRU state.
    pub fn peek_hot(&self, ns: &str) -> Option<Arc<HotNamespace>> {
        self.residency.hot().get(ns).cloned()
    }

    /// Snapshot of the currently Hot handles (bounded by `max_hot_namespaces`) — the only namespaces
    /// the maintenance scheduler may inspect, so it never performs a dormant scan.
    pub fn hot_handles(&self) -> Vec<(String, Arc<HotNamespace>)> {
        self.residency
            .hot()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// A delayed refresh can discover deletion after the replacement handle has
    /// already been installed. Evict only the handle and files it actually used.
    pub(crate) fn retire_generation(&self, handle: &HotNamespace) {
        handle.deleted.store(true, Ordering::Release);
        let ns = &handle.namespace_id;
        {
            let mut hot = self.residency.hot();
            if hot
                .get(ns)
                .is_some_and(|h| std::ptr::eq(h.as_ref(), handle))
            {
                hot.remove(ns);
                self.unpin_namespace(ns);
            }
        }
        self.residency
            .snapshots()
            .retain(|_, h| h.namespace_id != *ns || h.manifest.generation != handle.generation);
        let physical = generation_ns(ns, handle.generation.as_deref());
        self.block_cache
            .invalidate_prefix(&format!("{}/segments/", self.storage.ns_prefix(&physical)));
        // Legacy segments live directly under the logical namespace alongside
        // the directory containing later generations. Never remove that tree.
        self.prune_local_old_segments(&physical, &[]);
    }

    pub(crate) fn check_generation(
        &self,
        handle: &HotNamespace,
        listing: &crate::storage::NamespaceRemoteListing,
    ) -> Result<()> {
        if listing.has_tombstone || listing.generation != handle.generation {
            self.retire_generation(handle);
            return Err(KallimaError::NamespaceDeleted(handle.namespace_id.clone()));
        }
        Ok(())
    }

    /// Synchronizes an already-Hot namespace against remote object storage (retaining loaded needs).
    pub async fn refresh_if_needed(&self, handle: &HotNamespace, strong: bool) -> Result<()> {
        self.refresh_if_needed_with(handle, strong, SegmentNeeds::DOCS_ONLY)
            .await
    }

    pub async fn refresh_if_needed_with(
        &self,
        handle: &HotNamespace,
        strong: bool,
        needs: SegmentNeeds,
    ) -> Result<()> {
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(handle.namespace_id.clone()));
        }
        let now = self.clock.now_ms();
        if !strong {
            let last_sync = handle
                .state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .last_sync_ms;
            if now - last_sync <= self.cfg.eventual_window_ms {
                return Ok(());
            }
        }

        let ns = &handle.namespace_id;
        let (pre_epoch, pre_wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest_persisted.then_some(st.manifest.epoch),
                st.delta.latest_wal_seq,
            )
        };

        let Some(pre_listing) = self
            .storage
            .inspect_read_head(ns, handle.generation.as_deref(), pre_epoch, pre_wal_seq)
            .await?
        else {
            handle
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .last_sync_ms = now;
            return Ok(());
        };
        self.check_generation(handle, &pre_listing)?;
        let remote_epoch = pre_listing.latest_manifest_epoch;
        let remote_max_wal = pre_listing.wal_seqs.last().copied().unwrap_or(0);

        if remote_epoch == pre_epoch
            && (remote_epoch.is_some() || remote_max_wal == pre_wal_seq)
            && remote_max_wal <= pre_wal_seq
        {
            handle
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .last_sync_ms = now;
            return Ok(());
        }

        let _wguard = handle.write_lock.lock().await;
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        let (locked_epoch, locked_wal_seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest_persisted.then_some(st.manifest.epoch),
                st.delta.latest_wal_seq,
            )
        };
        let listing = if locked_epoch != pre_epoch || locked_wal_seq != pre_wal_seq {
            self.storage.inspect_namespace(ns).await?
        } else {
            pre_listing
        };
        self.apply_remote_listing_locked(handle, listing, needs)
            .await
    }

    pub async fn refresh_while_write_locked(&self, handle: &HotNamespace) -> Result<()> {
        if handle.deleted.load(Ordering::Acquire) {
            return Err(KallimaError::NamespaceDeleted(handle.namespace_id.clone()));
        }
        let (epoch, seq) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest_persisted.then_some(st.manifest.epoch),
                st.delta.latest_wal_seq,
            )
        };
        let listing = self
            .storage
            .inspect_hot_namespace(
                &handle.namespace_id,
                handle.generation.as_deref(),
                epoch,
                seq,
            )
            .await?;
        self.apply_remote_listing_locked(handle, listing, SegmentNeeds::DOCS_ONLY)
            .await
    }

    async fn apply_remote_listing_locked(
        &self,
        handle: &HotNamespace,
        listing: crate::storage::NamespaceRemoteListing,
        needs: SegmentNeeds,
    ) -> Result<()> {
        let now = self.clock.now_ms();
        let ns = &handle.namespace_id;
        self.check_generation(handle, &listing)?;

        let (cur_epoch, cur_wal_seq, prev_segments) = {
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());
            (
                st.manifest_persisted.then_some(st.manifest.epoch),
                st.delta.latest_wal_seq,
                st.segments.clone(),
            )
        };

        let remote_epoch = listing.latest_manifest_epoch;
        let remote_max_wal = listing.wal_seqs.last().copied().unwrap_or(0);

        if remote_epoch == cur_epoch
            && (remote_epoch.is_some() || remote_max_wal == cur_wal_seq)
            && remote_max_wal <= cur_wal_seq
        {
            handle
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .last_sync_ms = now;
            return Ok(());
        }

        if remote_epoch < cur_epoch || (remote_epoch.is_none() && remote_max_wal < cur_wal_seq) {
            self.retire_generation(handle);
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        if let Some(ep) = remote_epoch {
            if Some(ep) > cur_epoch {
                if let Some(new_manifest) =
                    load_manifest_epoch_in(&self.storage, ns, ep, listing.generation.as_deref())
                        .await?
                {
                    let mut pending_wals = Vec::new();
                    let mut has_patch = false;
                    for &seq in &listing.wal_seqs {
                        if seq > new_manifest.compacted_wal_seq {
                            {
                                let (batch, len, crc) = read_for_generation(
                                    &self.storage,
                                    ns,
                                    seq,
                                    listing.generation.as_deref(),
                                )
                                .await?
                                .ok_or_else(|| {
                                    KallimaError::PreconditionFailed(format!(
                                        "WAL {seq} changed during hydration of {ns}"
                                    ))
                                })?;
                                if batch.ops.iter().any(|op| {
                                    matches!(
                                        op,
                                        crate::storage::wal::WalOp::Patch { .. }
                                            | crate::storage::wal::WalOp::Supersede { .. }
                                    )
                                }) {
                                    has_patch = true;
                                }
                                pending_wals.push((batch, len, crc));
                            }
                        }
                    }
                    let open_needs = if has_patch {
                        needs.union(&SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
                    } else {
                        needs
                    };
                    let physical = generation_ns(ns, listing.generation.as_deref());
                    let (new_segments, _) = self
                        .open_view_segments(
                            &physical,
                            Some(&new_manifest),
                            &new_manifest.segments,
                            &prev_segments,
                            open_needs,
                        )
                        .await?;
                    self.prune_local_old_segments(&physical, &new_manifest.segments);

                    let mut new_delta = DeltaOverlay::new(new_manifest.compacted_wal_seq);
                    for (batch, len, crc) in pending_wals {
                        new_delta.apply_wal_batch_with_catalog(
                            &batch,
                            len,
                            crc,
                            &new_segments,
                            Some(&new_manifest.column_catalog),
                        );
                    }
                    let mut new_manifest = new_manifest;
                    new_manifest.vector_dim = new_manifest.vector_dim.or_else(|| {
                        new_delta
                            .upserts
                            .values()
                            .find_map(|d| d.vector.as_ref().map(Vec::len))
                    });
                    for (space, &dim) in &new_delta.named_vector_dims {
                        new_manifest
                            .named_vector_dims
                            .entry(space.clone())
                            .or_insert(dim);
                    }
                    let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                    let growth = self.memory.try_reserve(
                        MemoryPoolKind::DeltaOverlay,
                        (new_delta.estimated_heap_bytes as u64)
                            .saturating_sub(st.delta_res.bytes()),
                    )?;
                    st.hot_res
                        .resize(handle_bytes(&new_manifest, &new_segments))?;
                    st.delta_res.absorb(growth);
                    st.delta_res.resize(new_delta.estimated_heap_bytes as u64)?;
                    st.manifest_persisted = true;
                    st.manifest = new_manifest;
                    st.segments = new_segments;
                    st.delta = new_delta;
                    st.last_sync_ms = now;
                    return Ok(());
                }
                return Err(KallimaError::PreconditionFailed(format!(
                    "manifest {ep} changed during refresh of {ns}"
                )));
            }
        }

        let mut new_batches = Vec::new();
        let mut has_patch = false;
        for &seq in &listing.wal_seqs {
            if seq > cur_wal_seq {
                {
                    let (batch, len, crc) =
                        read_for_generation(&self.storage, ns, seq, listing.generation.as_deref())
                            .await?
                            .ok_or_else(|| {
                                KallimaError::PreconditionFailed(format!(
                                    "WAL {seq} changed during hydration of {ns}"
                                ))
                            })?;
                    if batch.ops.iter().any(|op| {
                        matches!(
                            op,
                            crate::storage::wal::WalOp::Patch { .. }
                                | crate::storage::wal::WalOp::Supersede { .. }
                        )
                    }) {
                        has_patch = true;
                    }
                    new_batches.push((batch, len, crc));
                }
            }
        }
        if has_patch {
            let _ = self
                .upgrade_handle_segments(handle, &SegmentNeeds::DOCS_AND_LOSSLESS_VEC)
                .await?;
        }
        {
            let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
            let segs_clone = st.segments.clone();
            let cat_clone = st.manifest.column_catalog.clone();
            for (batch, len, crc) in new_batches {
                let projected = st
                    .delta
                    .projected_heap_bytes(&batch, &segs_clone, &cat_clone);
                st.delta_res.resize(projected as u64)?;
                st.delta.apply_wal_batch_with_catalog(
                    &batch,
                    len,
                    crc,
                    &segs_clone,
                    Some(&cat_clone),
                );
            }
            if st.manifest.vector_dim.is_none() {
                st.manifest.vector_dim = st
                    .delta
                    .upserts
                    .values()
                    .find_map(|d| d.vector.as_ref().map(Vec::len));
            }
            let delta_dims = st.delta.named_vector_dims.clone();
            for (space, dim) in delta_dims {
                st.manifest.named_vector_dims.entry(space).or_insert(dim);
            }
            st.last_sync_ms = now;
        }
        Ok(())
    }

    pub async fn open_manifest_segments(
        &self,
        ns: &str,
        seg_refs: &[SegmentRef],
        reuse_pool: &[ActiveSegment],
    ) -> Result<(Vec<ActiveSegment>, bool)> {
        self.open_manifest_segments_with(ns, seg_refs, reuse_pool, SegmentNeeds::ALL)
            .await
    }

    /// `ns` is the physical namespace of the manifest. The segment, deletion bitmap,
    /// and any future lazy range reads must use that same generation.
    /// Opens an ordered list of `SegmentRef`s, reusing any already-open `Arc<OpenedSegment>` from `reuse_pool`
    /// that already satisfies `needs` so untouched base tiers incur **zero reader reopen or mmap churn**!
    ///
    /// Segments needing remote components are hydrated concurrently (at most `io.max_parallel_ranges`
    /// in flight via `buffer_unordered`) so a cold multi-segment LSM namespace pays one Range
    /// round-trip of latency instead of one per segment.
    pub async fn open_manifest_segments_with(
        &self,
        ns: &str,
        seg_refs: &[SegmentRef],
        reuse_pool: &[ActiveSegment],
        needs: SegmentNeeds,
    ) -> Result<(Vec<ActiveSegment>, bool)> {
        self.open_view_segments(ns, None, seg_refs, reuse_pool, needs)
            .await
    }

    async fn open_view_segments(
        &self,
        ns: &str,
        view: Option<&Manifest>,
        seg_refs: &[SegmentRef],
        reuse_pool: &[ActiveSegment],
        needs: SegmentNeeds,
    ) -> Result<(Vec<ActiveSegment>, bool)> {
        let ns_dir = self.ns_cache_dir(ns);
        let plans: Vec<SegmentPlan<'_>> = seg_refs
            .iter()
            .map(|seg_ref| {
                let prev = reuse_pool.iter().find(|a| {
                    a.reader.seg_id == seg_ref.seg_id
                        && a.reader.seg_dir.parent() == Some(ns_dir.as_path())
                });
                let source = match prev {
                    Some(a) if a.reader.satisfies(&needs) => {
                        SegmentSource::Reused(a.reader.clone())
                    }
                    Some(a) => {
                        SegmentSource::Fetch(a.reader.upgrade_needs(&needs), Some(a.reader.clone()))
                    }
                    None => SegmentSource::Fetch(needs.clone(), None),
                };
                let reuse_del = prev
                    .filter(|a| a.del_gen == seg_ref.del_gen)
                    .map(|a| a.del_bitmap.clone());
                SegmentPlan {
                    seg_ref,
                    source,
                    reuse_del,
                }
            })
            .collect();

        let parallel = self.storage.io_config().max_parallel_ranges.max(1);
        let routes = view.and_then(|view| {
            Routes::plan(
                self,
                ns,
                view,
                &needs,
                plans.iter().filter_map(|p| {
                    matches!(p.source, SegmentSource::Fetch(..)).then_some(p.seg_ref)
                }),
            )
        });
        let routes = routes.as_ref();
        let mut futs = Vec::with_capacity(plans.len());
        for (idx, plan) in plans.iter().enumerate() {
            futs.push(async move {
                let res = self.hydrate_segment_plan(ns, plan, routes).await;
                (idx, res)
            });
        }
        let mut hydrated: Vec<(usize, Result<HydratedSegment>)> = futures::stream::iter(futs)
            .buffer_unordered(parallel)
            .collect()
            .await;
        hydrated.sort_by_key(|(idx, _)| *idx);

        let mut out = Vec::with_capacity(plans.len());
        let mut all_warm = true;
        for (plan, (_, res)) in plans.iter().zip(hydrated) {
            let seg = res?;
            if !seg.seg_warm || !seg.del_warm {
                all_warm = false;
            }
            out.push(ActiveSegment {
                reader: seg.reader,
                del_gen: plan.seg_ref.del_gen,
                del_bitmap: seg.del_bitmap,
            });
        }
        self.record_disk_usage(ns);
        Ok((out, all_warm))
    }

    async fn hydrate_segment_plan(
        &self,
        ns: &str,
        plan: &SegmentPlan<'_>,
        routes: Option<&Routes<'_>>,
    ) -> Result<HydratedSegment> {
        let (reader, seg_warm) = match &plan.source {
            SegmentSource::Reused(reader) => (reader.clone(), true),
            SegmentSource::Fetch(fetch_needs, previous) => {
                let (opened, warm) = self
                    .load_segment_reusing_sidecars(
                        ns,
                        plan.seg_ref,
                        fetch_needs.clone(),
                        previous.as_deref(),
                        routes,
                    )
                    .await?;
                (Arc::new(opened), warm)
            }
        };
        let (del_bitmap, del_warm) = match &plan.reuse_del {
            Some(d) => (d.clone(), true),
            None => {
                let (bm, warm) = self
                    .load_or_fetch_del_bitmap(ns, &plan.seg_ref.seg_id, plan.seg_ref.del_gen)
                    .await?;
                (Arc::new(bm), warm)
            }
        };
        Ok(HydratedSegment {
            reader,
            seg_warm,
            del_bitmap,
            del_warm,
        })
    }

    /// Loads or downloads an immutable `.del` deletion bitmap (`{seg_id}.{del_gen:06}.del`).
    pub async fn load_or_fetch_del_bitmap(
        &self,
        ns: &str,
        seg_id: &str,
        del_gen: u64,
    ) -> Result<(DeletionBitmap, bool)> {
        if del_gen == 0 {
            return Ok((DeletionBitmap::new(), true));
        }
        let local_path = self.del_cache_path(ns, seg_id, del_gen);
        let _guard = self.fill_guard(&local_path).await;
        let _lease = self.lease_disk(&local_path);
        if local_path.exists() {
            let raw = fs::read(&local_path)?;
            if let Ok(bm) = DeletionBitmap::decode(&raw) {
                return Ok((bm, true));
            }
            drop(_lease);
            self.invalidate_disk(&local_path)?;
        }

        let key = self.storage.del_bitmap_key(ns, seg_id, del_gen);
        let bytes = self.storage.get_bytes(&key).await?.ok_or_else(|| {
            KallimaError::CorruptArtifact(format!(
                "missing deletion bitmap {} for namespace {ns}",
                key
            ))
        })?;
        let bm = DeletionBitmap::decode(&bytes)?;
        self.cache_del_bitmap_bytes(ns, seg_id, del_gen, &bytes)?;
        Ok((bm, false))
    }

    /// Atomically writes raw `.del` bytes into local NVMe cache.
    pub fn cache_del_bitmap_bytes(
        &self,
        ns: &str,
        seg_id: &str,
        del_gen: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let local_path = self.del_cache_path(ns, seg_id, del_gen);
        match self.reserve_disk(&local_path, bytes.len() as u64) {
            Ok(reservation) => reservation.write_atomic(&self.storage, bytes),
            Err(KallimaError::ResourceExhausted { .. }) => Ok(()),
            Err(e) => Err(e),
        }
    }

    // Readers in live and historical views may open the same physical segment
    // concurrently. Repeat the existence checks under the shared path lock.
    async fn fill_guard(&self, path: &Path) -> tokio::sync::OwnedMutexGuard<()> {
        let guard = {
            let mut disk = self.residency.disk();
            if disk.fills.len() >= 256 {
                disk.fills.retain(|_, w| w.strong_count() != 0);
            }
            if let Some(old) = disk.fills.get(path).and_then(Weak::upgrade) {
                old
            } else {
                let guard = Arc::new(tokio::sync::Mutex::new(()));
                disk.fills.insert(path.to_owned(), Arc::downgrade(&guard));
                guard
            }
        };
        guard.lock_owned().await
    }

    // Transfer-backed Bytes now carry their global reservation through
    // parsing. Keep the query limit and conservative headroom preflight.
    fn reserve_metadata_probe(&self, bytes: u64) -> Option<QueryMemoryGuard> {
        self.reserve_probe(bytes, MAX_METADATA_PROBE_BYTES)
    }

    fn reserve_probe(&self, bytes: u64, ceiling: u64) -> Option<QueryMemoryGuard> {
        let limit = self.storage.io_config().max_inflight_bytes;
        if bytes > ceiling
            || (limit != 0 && bytes > limit)
            || bytes > self.memory.available_bytes() / 2
        {
            return None;
        }
        if let Some(tracker) = current_guardrails() {
            let limits = tracker.limits();
            let usage = tracker.usage();
            let fits = |max: u64, used| max == 0 || bytes <= max.saturating_sub(used);
            if !fits(limits.max_memory_per_query, usage.memory_bytes)
                || !fits(limits.max_bytes_to_read, usage.bytes_read)
            {
                return None;
            }
        }
        reserve_current_query_memory(bytes).ok()
    }

    /// Ensures the requested components (`docs.kcol`, optional `ft.idx`, `vec.idx`, `docs_vec.bin`)
    /// of `seg_ref` exist in local disk cache.
    ///
    /// For `.kseg v2` (`KSG2`) objects, downloads ONLY the missing entries via coalesced HTTP `Range`
    /// requests (skipping up to 99% of bytes on cold `get`/`count`/`aggregate`/`scan`/BM25 queries!).
    /// Seamlessly falls back to full download + atomic unpack for legacy `.kseg v1` (`tar.zst`) or `SegmentNeeds::ALL`.
    /// Returns `Ok(true)` if all requested components were already Warm on local disk.
    pub async fn materialize_segment_components(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
        needs: SegmentNeeds,
    ) -> Result<bool> {
        self.materialize_for_view(ns, seg_ref, needs, None).await
    }

    async fn materialize_for_view(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
        needs: SegmentNeeds,
        routes: Option<&Routes<'_>>,
    ) -> Result<bool> {
        let seg_dir = self.seg_cache_dir(ns, &seg_ref.seg_id);
        let _lease = self.lease_disk(&seg_dir);
        let _guard = self.fill_guard(&seg_dir).await;
        let key = self.storage.segment_key(ns, &seg_ref.seg_id);
        let is_rabitq = seg_ref.vector_engine.starts_with("ivf-rabitq");
        let is_split_v2 = seg_ref.fulltext_engine == "tantivy-split-v2";
        let wants_lazy_ft = cfg!(feature = "ft-tantivy")
            && needs.lazy_ft_ok
            && needs.fulltext
            && is_split_v2
            && !seg_dir.join(FT_ARTIFACT_FILE).exists();
        let wants_lazy_primary = needs.lazy_vec_ok
            && needs.vector
            && is_rabitq
            && !seg_dir.join(VEC_ARTIFACT_FILE).exists();
        let wants_lazy_named = |footer: &KsegV2Footer| -> BTreeSet<String> {
            let mut set = BTreeSet::new();
            if needs.lazy_vec_ok && is_rabitq {
                for space in &needs.named_vectors {
                    if !named_vec_artifact_path(&seg_dir, space).exists()
                        && can_footer_use_lazy_rabitq_for_space(
                            footer,
                            Some(space),
                            true,
                            needs.lossless_vec && !needs.all_named_lossless,
                        )
                    {
                        set.insert(space.clone());
                    }
                }
            }
            set
        };

        // Either arm of a concurrent hydration can publish files before the
        // other errors or is cancelled. Reconcile those files on every exit.
        struct TrackHydration<'a> {
            cache: &'a NamespaceCacheManager,
            ns: &'a str,
            dirty: bool,
        }
        impl Drop for TrackHydration<'_> {
            fn drop(&mut self) {
                if self.dirty {
                    self.cache.record_disk_usage(self.ns);
                }
            }
        }
        let mut hydration = TrackHydration {
            cache: self,
            ns,
            dirty: false,
        };

        // Case A: Partial or full `.kseg v2` local cache already has its footer cached!
        let cached = match read_cached_kseg_v2_footer(&seg_dir) {
            Err(KallimaError::CorruptArtifact(_)) => {
                self.invalidate_disk(&seg_dir.join(KSEG_V2_FOOTER_CACHE_FILE))?;
                None
            }
            result => result?,
        };
        if let Some(footer) = cached {
            let use_lazy_ft = can_footer_use_lazy_ft(&footer, wants_lazy_ft);
            let use_lazy_primary = can_footer_use_lazy_rabitq_for_space(
                &footer,
                None,
                wants_lazy_primary,
                needs.lossless_vec && !needs.all_named_lossless,
            );
            let lazy_named = wants_lazy_named(&footer);
            let missing = missing_entries_for_needs(
                &footer,
                &seg_dir,
                &needs,
                use_lazy_ft,
                use_lazy_primary,
                &lazy_named,
            );
            hydration.dirty = true;
            let entries = self.hydrate_query_entries(
                &key,
                &missing,
                &seg_dir,
                needs.lazy_docs_ok.then_some(&footer),
                footer.entry(FT_ARTIFACT_FILE).filter(|_| use_lazy_ft),
                None,
            );
            let all_warm = self
                .hydrate_with_vectors(
                    &key,
                    &seg_dir,
                    &footer,
                    Headers {
                        seg: seg_ref,
                        primary: use_lazy_primary,
                        named: &lazy_named,
                        routes,
                    },
                    entries,
                )
                .await?;
            hydration.dirty = !all_warm;
            return Ok(all_warm);
        }

        // Case B: Legacy `.kseg v1` completely unpacked on disk (no `kseg_v2_footer.json`).
        // KSG2 may retain a complete KCOL but only some of its sidecars
        // after interruption or eviction. Only a real v1 directory is final.
        if seg_dir.join(SEG_META_FILE).exists()
            && seg_dir.join(crate::storage::kseg::DOCS_JSONL_FILE).exists()
        {
            return Ok(true);
        }

        let wants_any_lazy = wants_lazy_ft
            || wants_lazy_primary
            || (needs.lazy_vec_ok
                && is_rabitq
                && needs
                    .named_vectors
                    .iter()
                    .any(|s| !named_vec_artifact_path(&seg_dir, s).exists()));

        // Case C: Pure Cold segment — full GET ONLY when caller needs ALL entries and is NOT using lazy Range handles!
        // An interrupted partial hydration can leave a directory without a
        // footer. Merge missing entries below instead of discarding a full
        // unpack when its destination already exists.
        if needs.is_all() && !wants_any_lazy && !seg_dir.exists() {
            self.fetch_whole_segment(&key, &seg_dir, seg_ref.size_bytes)
                .await?;
            return Ok(false);
        }

        // Case D: Pure Cold segment with partial `needs` (or lazy `ivf-rabitq-*` / `tantivy-split-v2`) ->
        // use `.kseg v2` HTTP `Range` partial fetch for segments > 64 KiB (tiny <= 64 KiB segments download in 1 RTT).
        const PARTIAL_RANGE_MIN_SEG_BYTES: u64 = 64 * 1024;
        let total_size = if seg_ref.size_bytes > 0 {
            seg_ref.size_bytes
        } else {
            self.storage.head_size(&key).await?.unwrap_or(0)
        };

        // Only RaBitQ packs a tiny KDVC as Raw. Preserve one-GET
        // verification for legacy compressed tiny segments, and never
        // discard a repair by unpacking over an existing partial directory.
        let point_ranges =
            needs == SegmentNeeds::point() && (is_rabitq || seg_ref.docs_tail_bytes.is_some());
        let ann_ranges =
            needs.lazy_vec_ok && is_rabitq && (needs.vector || !needs.named_vectors.is_empty());
        if (total_size <= PARTIAL_RANGE_MIN_SEG_BYTES
            && !seg_dir.exists()
            && !point_ranges
            && !ann_ranges)
            || total_size < KSEG_V2_TRAILER_LEN as u64
        {
            self.fetch_whole_segment(&key, &seg_dir, total_size).await?;
            return Ok(false);
        }

        let hint = seg_ref.docs_tail_bytes.filter(|&n| {
            n > KSEG_V2_TRAILER_LEN as u64 && n <= crate::storage::kseg::docs_tail_limit(total_size)
        });
        // A short tail bounds the ordinary probe too. After footer eviction
        // a full 4 KiB could otherwise reach into the final text page.
        // A short footer on mixed segments can put the last vector inside
        // a speculative 4 KiB probe. Read the exact trailer on ID lookups
        // without a text-only tail hint, even when the ID is absent.
        let ordinary = if (needs == SegmentNeeds::point()
            || (ann_ranges && total_size <= PARTIAL_RANGE_MIN_SEG_BYTES))
            && hint.is_none()
        {
            KSEG_V2_TRAILER_LEN as u64
        } else {
            hint.unwrap_or(4096).min(4096)
        };
        // Large vector segments can have a frame directory just beyond
        // 4 KiB. A docs-tail hint always takes precedence over speculation.
        let probe = hint.or_else(|| {
            (wants_lazy_primary && seg_ref.doc_count >= 32_768 && self.storage.coalesce_s3_ranges())
                .then_some(8 * 1024)
        });
        let hinted = probe
            .filter(|_| needs.lazy_docs_ok && !lazy_docs::metadata_cached(&seg_dir))
            .and_then(|n| self.reserve_metadata_probe(n).map(|guard| (n, guard)));
        // A partial directory may now send even sub-4 KiB objects down
        // the Range repair path. Never start a tail before offset zero.
        let tail_start =
            total_size.saturating_sub(hinted.as_ref().map_or(ordinary, |(len, _)| *len));
        let tail = self
            .storage
            .get_range(&key, tail_start..total_size)
            .await?
            .ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing segment object {} for namespace {ns}",
                    key
                ))
            })?;

        if tail.len() as u64 != total_size - tail_start {
            return Err(KallimaError::CorruptArtifact(format!(
                "invalid tail length in {key}"
            )));
        }
        let Some((footer_offset, footer_len, footer_crc)) = parse_kseg_v2_trailer(&tail) else {
            // Legacy `.kseg v1` (`tar.zst`) — transparently fall back to full GET + unpack!
            self.fetch_whole_segment(&key, &seg_dir, total_size).await?;
            return Ok(false);
        };

        let footer_end = total_size - KSEG_V2_TRAILER_LEN as u64;
        if footer_offset.checked_add(u64::from(footer_len)) != Some(footer_end) {
            return Err(KallimaError::CorruptArtifact(format!(
                "invalid footer extent in {key}"
            )));
        }
        let footer = if footer_offset >= tail_start {
            let s = (footer_offset - tail_start) as usize;
            let e = (footer_end - tail_start) as usize;
            parse_kseg_v2_footer(&tail[s..e], footer_crc)?
        } else {
            // The tail already contains the end of this footer. Fetch only
            // its missing prefix and exclude the trailer from the CRC.
            let prefix = self
                .storage
                .get_range(&key, footer_offset..tail_start)
                .await?
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing kseg v2 footer in {} for namespace {ns}",
                        key
                    ))
                })?;
            if prefix.len() as u64 != tail_start - footer_offset {
                return Err(KallimaError::CorruptArtifact(format!(
                    "invalid footer prefix length in {key}"
                )));
            }
            let suffix = &tail[..tail.len() - KSEG_V2_TRAILER_LEN];
            crate::storage::kseg::parse_kseg_v2_footer_parts(&prefix, suffix, footer_crc)?
        };

        let use_lazy_ft = can_footer_use_lazy_ft(&footer, wants_lazy_ft);
        let use_lazy_primary = can_footer_use_lazy_rabitq_for_space(
            &footer,
            None,
            wants_lazy_primary,
            needs.lossless_vec && !needs.all_named_lossless,
        );
        let lazy_named = wants_lazy_named(&footer);

        // Extract requested entries directly from `tail` if they fit inside the probe,
        // otherwise fetch ONLY the requested entries via coalesced HTTP Range GETs!
        let wanted = missing_entries_for_needs(
            &footer,
            &seg_dir,
            &needs,
            use_lazy_ft,
            use_lazy_primary,
            &lazy_named,
        );
        hydration.dirty = true;
        let mut remote_needed = Vec::new();
        for entry in wanted {
            if entry.offset >= tail_start && entry.end() <= footer_offset {
                let s = (entry.offset - tail_start) as usize;
                let e = (entry.end() - tail_start) as usize;
                let reservation = self.reserve_disk(&seg_dir.join(&entry.name), entry.raw_len)?;
                self.install_entry(reservation, &entry, &tail[s..e])?;
            } else {
                remote_needed.push(entry);
            }
        }
        let entries = async {
            let result = self
                .hydrate_query_entries(
                    &key,
                    &remote_needed,
                    &seg_dir,
                    needs.lazy_docs_ok.then_some(&footer),
                    footer.entry(FT_ARTIFACT_FILE).filter(|_| use_lazy_ft),
                    Some((
                        tail_start,
                        &tail[..footer_offset.saturating_sub(tail_start) as usize],
                    )),
                )
                .await;
            drop(tail);
            drop(hinted);
            result
        };
        self.hydrate_with_vectors(
            &key,
            &seg_dir,
            &footer,
            Headers {
                seg: seg_ref,
                primary: use_lazy_primary,
                named: &lazy_named,
                routes,
            },
            entries,
        )
        .await?;
        let footer_bytes = serde_json::to_vec(&footer)
            .map_err(|err| KallimaError::Serialization(err.to_string()))?;
        self.reserve_disk(
            &seg_dir.join(KSEG_V2_FOOTER_CACHE_FILE),
            footer_bytes.len() as u64,
        )?
        .write_atomic(&self.storage, &footer_bytes)?;
        Ok(false)
    }

    /// Once the footer is validated, KRBQ prefixes have no dependency on
    /// document or full-text metadata. Both paths for opening a KSEG share
    /// the same ordering and only publish a cold footer after both succeed.
    async fn hydrate_with_vectors(
        &self,
        key: &object_store::path::Path,
        seg_dir: &Path,
        footer: &KsegV2Footer,
        selection: Headers<'_, '_>,
        entries: impl std::future::Future<Output = Result<bool>>,
    ) -> Result<bool> {
        let primary = selection.primary.then_some(selection.seg);
        let named = selection.named;
        if primary.is_none() && named.is_empty() {
            return entries.await;
        }
        let io = self.storage.io_config();
        let available = self.memory.available_bytes();
        // Fixed and adaptive requests both acquire the scheduler's shared
        // Range slots, foreground permits and in-flight byte reservations.
        // Fixed mode does not split large transfers, so retain serial
        // hydration without a byte semaphore or room for its full budget.
        let overlap = io.max_parallel_ranges > 1
            && io.max_foreground_concurrency > 1
            && available >= 2 * MAX_METADATA_PROBE_BYTES
            && (io.adaptive_ranges
                || (io.max_inflight_bytes != 0 && available >= io.max_inflight_bytes))
            && (io.max_inflight_bytes == 0
                || io.max_inflight_bytes >= 2 * MAX_METADATA_PROBE_BYTES);
        let headers = async {
            let spaces = primary
                .map(|_| None)
                .into_iter()
                .chain(named.iter().map(|s| Some(s.as_str())));
            let mut warm = true;
            for space in spaces {
                let name = space.map(named_vec_artifact_file);
                if let Some(entry) = footer.entry(name.as_deref().unwrap_or(VEC_ARTIFACT_FILE)) {
                    if let Some(routes) = selection.routes {
                        if routes
                            .install(self, selection.seg, footer, seg_dir, space)
                            .await?
                        {
                            warm = false;
                            continue;
                        }
                    }
                    // Hold the query charge across the GET and parse.
                    // A named index never inherits the primary leaf count.
                    let probe = primary
                        .filter(|_| {
                            space.is_none()
                                && io.max_inflight_bytes != 0
                                && self.storage.key_provider().is_none()
                        })
                        .and_then(|segment| primary_probe(segment, &footer.meta, entry))
                        .filter(|_| !seg_dir.join(VEC_HEADER_CACHE_FILE).exists())
                        .and_then(|n| self.reserve_probe(n, 2 << 20).map(|guard| (n, guard)))
                        // Leave the full transport window for overlapping metadata.
                        .filter(|(n, _)| {
                            self.memory.available_bytes().saturating_sub(*n)
                                >= io.max_inflight_bytes
                        });
                    let (_, cached) = ensure_header_with_probe(
                        &self.storage,
                        key,
                        entry,
                        seg_dir,
                        space,
                        probe.as_ref().map(|p| p.0),
                        Some(self),
                    )
                    .await?;
                    warm &= cached;
                }
            }
            Ok::<_, KallimaError>(warm)
        };
        let (entries_warm, headers_warm) = if overlap {
            tokio::try_join!(entries, headers)?
        } else {
            (entries.await?, headers.await?)
        };
        Ok(entries_warm && headers_warm)
    }

    /// All three independent readers share the query's range slots. A document
    /// frame index is optional, so old segments still take the whole-entry path.
    async fn hydrate_query_entries(
        &self,
        key: &object_store::path::Path,
        entries: &[KsegEntrySpec],
        seg_dir: &Path,
        lazy_docs: Option<&KsegV2Footer>,
        lazy_ft: Option<&KsegEntrySpec>,
        tail: Option<(u64, &[u8])>,
    ) -> Result<bool> {
        let metadata = lazy_docs::MetadataRead::plan(seg_dir, lazy_docs, tail)?;
        #[cfg(feature = "ft-tantivy")]
        let probe_bytes = lazy_ft.map_or(0, |ft| {
            ft.raw_len.min(self.ft_tail.as_ref().map_or(
                crate::index::fulltext::tantivy_hotcache::KSP2_INITIAL_TAIL_PROBE_BYTES,
                lazy_ft::TailHint::probe_bytes,
            ))
        });
        #[cfg(not(feature = "ft-tantivy"))]
        let probe_bytes = 0;

        // No competing entry reads on the paired path. A split-v2 probe or
        // one requested whole index can share a GET with the first KCOL frame.
        let adjacent = match (entries, lazy_ft) {
            ([], Some(ft))
                if ft.raw_len == ft.compressed_len && !seg_dir.join(FT_HOTCACHE_FILE).exists() =>
            {
                Some((ft, probe_bytes))
            }
            ([ft], None) if ft.name == FT_ARTIFACT_FILE => Some((ft, ft.compressed_len)),
            _ => None,
        };
        if let (Some(docs), Some((ft, len))) = (&metadata, adjacent) {
            let reserve = |size| {
                let end = ft.offset.checked_add(ft.compressed_len)?;
                let span = docs.join_index(end.checked_sub(size)?..end)?;
                let guard = self.reserve_metadata_probe(span.end - span.start)?;
                Some((span, guard, size))
            };
            let joined = reserve(len);
            // A larger speculative tail must not displace a feasible
            // ordinary joint read under a tight memory or I/O budget.
            #[cfg(feature = "ft-tantivy")]
            let joined = joined.or_else(|| {
                let initial =
                    crate::index::fulltext::tantivy_hotcache::KSP2_INITIAL_TAIL_PROBE_BYTES;
                lazy_ft
                    .filter(|_| len > initial)
                    .and_then(|_| reserve(initial))
            });
            if let Some((span, _reservation, _probe_len)) = joined {
                #[cfg(feature = "ft-tantivy")]
                let ft_disk = lazy_ft
                    .map(|_| lazy_ft::reserve_probe(self, seg_dir))
                    .transpose()?;
                let whole = if lazy_ft.is_none() {
                    Some(self.reserve_disk(&seg_dir.join(&ft.name), ft.raw_len)?)
                } else {
                    None
                };
                let bytes = docs.fetch(self, key, seg_dir, Some(span)).await?;
                #[cfg(feature = "ft-tantivy")]
                if lazy_ft.is_some() {
                    lazy_ft::hydrate_ksp2_hotcache(
                        &self.storage,
                        key,
                        ft,
                        seg_dir,
                        Some(lazy_ft::JoinedProbe {
                            disk: ft_disk,
                            bytes,
                            len: _probe_len,
                            hint: self.ft_tail.as_ref(),
                        }),
                        Some(self),
                    )
                    .await?;
                    return Ok(false);
                }
                if let Some(reservation) = whole {
                    self.install_entry(reservation, ft, &bytes)?;
                }
                return Ok(false);
            }
        }
        let entries_read = self.fetch_kseg_v2_entries_coalesced(key, entries, seg_dir);
        let docs = async {
            if let Some(read) = metadata {
                read.fetch(self, key, seg_dir, None).await?;
                return Ok(false);
            }
            Ok(true)
        };
        let hotcache = async {
            #[cfg(feature = "ft-tantivy")]
            if let Some(ft) = lazy_ft {
                return lazy_ft::hydrate_ksp2_hotcache(
                    &self.storage,
                    key,
                    ft,
                    seg_dir,
                    None,
                    Some(self),
                )
                .await;
            }
            #[cfg(not(feature = "ft-tantivy"))]
            let _ = lazy_ft;
            Ok(true)
        };
        let parallel = entries.len() <= 1
            && self.storage.io_config().max_parallel_ranges >= 2
            && self.memory.available_bytes()
                >= entries
                    .first()
                    .map_or(0, |e| e.compressed_len)
                    .saturating_add(probe_bytes);
        let ((), docs_warm, ft_warm) = if parallel {
            tokio::try_join!(entries_read, docs, hotcache)?
        } else {
            (entries_read.await?, docs.await?, hotcache.await?)
        };
        Ok(entries.is_empty() && docs_warm && ft_warm)
    }

    /// Fetches `.kseg v2` entries via `StorageClient::get_ranges_coalesced`: adjacent entries (gap
    /// `<= io.range_coalesce_gap_bytes`) share one bounded HTTP `Range` GET and the resulting spans
    /// are downloaded concurrently (at most `io.max_parallel_ranges` in flight). Each entry is then
    /// CRC32-verified and atomically extracted into `seg_dir`.
    async fn fetch_kseg_v2_entries_coalesced(
        &self,
        key: &object_store::path::Path,
        entries: &[KsegEntrySpec],
        seg_dir: &Path,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let reservations = entries
            .iter()
            .map(|entry| self.reserve_disk(&seg_dir.join(&entry.name), entry.raw_len))
            .collect::<Result<Vec<_>>>()?;
        let ranges: Vec<std::ops::Range<u64>> = entries.iter().map(|e| e.offset..e.end()).collect();
        let spans = self
            .storage
            .get_ranges_coalesced(key, &ranges, current_io_priority())
            .await?;
        for (entry, reservation) in entries.iter().zip(reservations) {
            let span = spans
                .iter()
                .find(|f| entry.offset >= f.span.start && entry.end() <= f.span.end)
                .ok_or_else(|| {
                    KallimaError::CorruptArtifact(format!(
                        "missing coalesced range for kseg v2 entry '{}' in {key}",
                        entry.name
                    ))
                })?;
            let buf = span.data.as_ref().ok_or_else(|| {
                KallimaError::CorruptArtifact(format!(
                    "missing kseg v2 byte range {}..{} in {key}",
                    span.span.start, span.span.end
                ))
            })?;
            let s = (entry.offset - span.span.start) as usize;
            let e = (entry.end() - span.span.start) as usize;
            if e > buf.len() {
                return Err(KallimaError::CorruptArtifact(format!(
                    "truncated range response for kseg v2 entry '{}'",
                    entry.name
                )));
            }
            self.install_entry(reservation, entry, &buf[s..e])?;
        }
        Ok(())
    }

    fn install_entry(
        &self,
        reservation: DiskReservation,
        entry: &KsegEntrySpec,
        bytes: &[u8],
    ) -> Result<()> {
        reservation.install(&self.storage, |path| {
            let dir = path
                .parent()
                .ok_or_else(|| KallimaError::InvalidArgument("missing staging directory".into()))?;
            extract_kseg_v2_entry_atomic(entry, bytes, dir)
        })
    }

    async fn fetch_whole_segment(
        &self,
        key: &object_store::path::Path,
        seg_dir: &Path,
        len: u64,
    ) -> Result<()> {
        let mut reservation = self.reserve_disk(seg_dir, len)?;
        let bytes = self.storage.get_bytes(key).await?.ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("missing segment object {key}"))
        })?;
        let plan = KsegUnpackPlan::new(
            std::io::Cursor::new(bytes.as_ref()),
            self.cfg.max_disk_bytes,
        )?;
        reservation.grow_to(plan.expanded_len())?;
        reservation.install(&self.storage, |staged| plan.unpack_atomic(staged).map(drop))
    }

    pub async fn load_or_open_segment(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
    ) -> Result<(OpenedSegment, bool)> {
        self.load_or_open_segment_with(ns, seg_ref, SegmentNeeds::ALL)
            .await
    }

    /// Materializes ONLY the needed components of `seg_ref` and opens the read-only handles.
    pub async fn load_or_open_segment_with(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
        needs: SegmentNeeds,
    ) -> Result<(OpenedSegment, bool)> {
        self.load_segment_reusing_sidecars(ns, seg_ref, needs, None, None)
            .await
    }

    // Keep upgrades atomic: old queries retain their view while the new
    // one opens. Share only unchanged KDVC mappings from the same physical
    // namespace and immutable segment, never an unrelated generation.
    async fn load_segment_reusing_sidecars(
        &self,
        ns: &str,
        seg_ref: &SegmentRef,
        needs: SegmentNeeds,
        previous: Option<&OpenedSegment>,
        routes: Option<&Routes<'_>>,
    ) -> Result<(OpenedSegment, bool)> {
        let _lease = self.lease_disk(&self.seg_cache_dir(ns, &seg_ref.seg_id));
        let is_warm = self
            .materialize_for_view(ns, seg_ref, needs.clone(), routes)
            .await?;
        let seg_dir = self.seg_cache_dir(ns, &seg_ref.seg_id);
        let opened = self.open_local_segment_dir_for_ns(
            Some(ns),
            &seg_ref.seg_id,
            &seg_dir,
            seg_ref,
            &needs,
            previous
                .filter(|old| old.seg_id == seg_ref.seg_id && old.seg_dir == seg_dir)
                .map(|old| &old.docs),
        )?;
        self.record_disk_usage(ns);
        Ok((opened, is_warm))
    }

    pub fn open_local_segment_dir(
        &self,
        seg_id: &str,
        seg_dir: &Path,
        seg_ref: &SegmentRef,
    ) -> Result<OpenedSegment> {
        self.open_local_segment_dir_for_ns(None, seg_id, seg_dir, seg_ref, &SegmentNeeds::ALL, None)
    }

    pub fn open_local_segment_dir_with(
        &self,
        seg_id: &str,
        seg_dir: &Path,
        seg_ref: &SegmentRef,
        needs: SegmentNeeds,
    ) -> Result<OpenedSegment> {
        self.open_local_segment_dir_for_ns(None, seg_id, seg_dir, seg_ref, &needs, None)
    }

    fn open_local_segment_dir_for_ns(
        &self,
        ns_opt: Option<&str>,
        seg_id: &str,
        seg_dir: &Path,
        seg_ref: &SegmentRef,
        needs: &SegmentNeeds,
        previous: Option<&MmapDocStore>,
    ) -> Result<OpenedSegment> {
        let lease = self.lease_disk(seg_dir);
        let cached_footer = read_cached_kseg_v2_footer(seg_dir)?;
        let mut docs = match (ns_opt, cached_footer.as_ref()) {
            (Some(ns), Some(footer))
                if needs.lazy_docs_ok
                    && footer.docs_ranges.is_some()
                    && !seg_dir.join(DOCS_KCOL_FILE).exists() =>
            {
                let source = lazy_docs::LazyDocs::new(self, ns, seg_id, seg_dir, footer)?;
                MmapDocStore::open_lazy(seg_dir, source, &self.memory, previous)?
            }
            _ => MmapDocStore::open_tracked(seg_dir, &self.memory, previous)?,
        };
        docs.grow_reader(
            (std::mem::size_of::<OpenedSegment>() - std::mem::size_of::<MmapDocStore>()
                + seg_dir.as_os_str().len()
                + seg_id.len()) as u64,
        )?;
        if let (Some(ns), Some(footer)) = (ns_opt, cached_footer.as_ref()) {
            docs.defer_vectors(ns, footer)?;
        }

        if needs.fulltext || needs.vector || !needs.named_vectors.is_empty() {
            docs.prepare_id_filter()?;
        }
        if needs.fulltext {
            crate::types::validate_tokenizer_id(&seg_ref.tokenizer_id)?;
        }
        let ft_path = ft_artifact_path(seg_dir);
        let (ft_reader, ft_is_lazy) = if needs.fulltext && ft_path.exists() {
            let backend = self.registry.get_fulltext(&seg_ref.fulltext_engine)?;
            docs.grow_reader(crate::storage::kcol::mapped_bytes(
                fs::metadata(&ft_path)?.len(),
            ))?;
            (
                Some(backend.open_with_tokenizer(&ft_path, &seg_ref.tokenizer_id)?),
                false,
            )
        } else {
            #[cfg(feature = "ft-tantivy")]
            {
                if needs.fulltext
                    && needs.lazy_ft_ok
                    && seg_ref.fulltext_engine == "tantivy-split-v2"
                    && seg_dir.join(FT_HOTCACHE_FILE).exists()
                {
                    match (
                        ns_opt,
                        cached_footer.as_ref(),
                        tokio::runtime::Handle::try_current().ok(),
                    ) {
                        (Some(ns), Some(footer), Some(rt_handle)) => {
                            if let Some(ft_entry) = footer.entry(FT_ARTIFACT_FILE) {
                                if ft_entry.encoding == EntryEncoding::Raw {
                                    let seg_key = self.storage.segment_key(ns, seg_id);
                                    let reader = open_tracked_lazy_ft(
                                        seg_dir.to_path_buf(),
                                        seg_key,
                                        self.storage.clone(),
                                        self.block_cache.clone(),
                                        ft_entry,
                                        &seg_ref.tokenizer_id,
                                        rt_handle,
                                        Some(LazyDiskTracker::new(&self.residency, ns)),
                                    )?;
                                    (Some(reader), true)
                                } else {
                                    (None, false)
                                }
                            } else {
                                (None, false)
                            }
                        }
                        _ => (None, false),
                    }
                } else {
                    (None, false)
                }
            }
            #[cfg(not(feature = "ft-tantivy"))]
            {
                (None, false)
            }
        };

        if let Some(id) = ft_reader.as_ref().and_then(|ft| ft.tokenizer_id()) {
            if id != seg_ref.tokenizer_id {
                return Err(KallimaError::CorruptArtifact(format!(
                    "segment {seg_id} tokenizer mismatch: manifest {}, index {id}",
                    seg_ref.tokenizer_id
                )));
            }
        }

        let vec_path = vec_artifact_path(seg_dir);
        let vec_reader = if needs.vector && vec_path.exists() {
            let backend = self.registry.get_vector(&seg_ref.vector_engine)?;
            let count = cached_footer
                .as_ref()
                .map_or(seg_ref.doc_count, |f| f.meta.vector_count);
            docs.reserve_local_vector_index(&vec_path, count)?;
            Some(backend.open(&vec_path)?)
        } else {
            None
        };

        let lazy_rabitq = if vec_reader.is_none()
            && needs.vector
            && seg_ref.vector_engine.starts_with("ivf-rabitq")
            && seg_dir.join(VEC_HEADER_CACHE_FILE).exists()
        {
            match (ns_opt, cached_footer.as_ref()) {
                (Some(ns), Some(footer)) => {
                    if let Some(vec_entry) = footer.entry(VEC_ARTIFACT_FILE) {
                        if vec_entry.encoding == EntryEncoding::Raw {
                            let seg_key = self.storage.segment_key(ns, seg_id);
                            let handle = LazyRabitqHandle::open_from_cached_header_with_cache(
                                seg_dir.to_path_buf(),
                                seg_key,
                                self.storage.clone(),
                                Some(self.block_cache.clone()),
                                vec_entry.clone(),
                                footer.entry(DOCS_VEC_FILE).cloned(),
                                footer.meta.doc_count,
                                footer.meta.vector_count,
                                footer.meta.vector_dim.unwrap_or(0),
                            )?;
                            Some(Arc::new(handle.local_budget(self, ns, &docs)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        // Open optional `edges.kcol` (`KEDG v1`) CSR reader only when graph hydration was requested.
        let edges_path = edges_kcol_path(seg_dir);
        let edges = if needs.graph && edges_path.exists() {
            Some(Arc::new(
                EdgesKcolReader::open_accounted(
                    &edges_path,
                    &self.memory,
                    MemoryPoolKind::HotReaders,
                )?
                .hold_file(lease.clone()),
            ))
        } else {
            None
        };

        // Open independently requested named multi-vector spaces (regular reader or per-space lazy RaBitQ).
        let mut target_spaces: BTreeSet<String> = needs.named_vectors.clone();
        if needs.is_all() {
            if let Some(footer) = cached_footer.as_ref() {
                for sp in footer.meta.named_vector_spaces.keys() {
                    target_spaces.insert(sp.clone());
                }
            } else if let Ok(entries) = fs::read_dir(seg_dir) {
                for entry in entries.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if let Some(sp) = parse_named_vec_space_from_file(name) {
                            target_spaces.insert(sp.to_string());
                        }
                    }
                }
            }
        }

        let mut named_vec_readers: BTreeMap<String, Box<dyn VectorReader>> = BTreeMap::new();
        let mut named_lazy_rabitq: BTreeMap<String, Arc<LazyRabitqHandle>> = BTreeMap::new();
        for space in &target_spaces {
            let sp_path = named_vec_artifact_path(seg_dir, space);
            if sp_path.exists() {
                let backend = self.registry.get_vector(&seg_ref.vector_engine)?;
                let count = cached_footer
                    .as_ref()
                    .and_then(|f| f.meta.named_vector_spaces.get(space))
                    .map_or(seg_ref.doc_count, |v| v.vector_count);
                docs.reserve_local_vector_index(&sp_path, count)?;
                named_vec_readers.insert(space.clone(), backend.open(&sp_path)?);
            } else if seg_ref.vector_engine.starts_with("ivf-rabitq")
                && seg_dir
                    .join(vec_header_cache_file_for(Some(space)))
                    .exists()
            {
                if let (Some(ns), Some(footer)) = (ns_opt, cached_footer.as_ref()) {
                    let vec_name = named_vec_artifact_file(space);
                    let dv_name = named_docs_vec_file(space);
                    if let Some(vec_entry) = footer.entry(&vec_name) {
                        if vec_entry.encoding == EntryEncoding::Raw {
                            let seg_key = self.storage.segment_key(ns, seg_id);
                            let (sp_vec_count, sp_vec_dim) = footer
                                .meta
                                .named_vector_spaces
                                .get(space)
                                .map(|m| (m.vector_count, m.vector_dim))
                                .unwrap_or((0, 0));
                            let handle =
                                LazyRabitqHandle::open_from_cached_header_with_cache_for_space(
                                    seg_dir.to_path_buf(),
                                    seg_key,
                                    Some(space.clone()),
                                    self.storage.clone(),
                                    Some(self.block_cache.clone()),
                                    vec_entry.clone(),
                                    footer.entry(&dv_name).cloned(),
                                    footer.meta.doc_count,
                                    sp_vec_count,
                                    sp_vec_dim,
                                )?;
                            named_lazy_rabitq.insert(
                                space.clone(),
                                Arc::new(handle.local_budget(self, ns, &docs)?),
                            );
                        }
                    }
                }
            }
        }

        let (
            has_remote_ft,
            has_remote_vec,
            has_remote_lossless_vec,
            has_remote_edges,
            remote_named_vec_spaces,
            remote_named_lossless_spaces,
        ) = if let Some(footer) = cached_footer {
            let mut vec_spaces = BTreeSet::new();
            let mut dv_spaces = BTreeSet::new();
            for e in &footer.entries {
                if let Some(sp) = parse_named_vec_space_from_file(&e.name) {
                    vec_spaces.insert(sp.to_string());
                } else if let Some(sp) = parse_named_docs_vec_space_from_file(&e.name) {
                    dv_spaces.insert(sp.to_string());
                }
            }
            (
                footer.has_entry(FT_ARTIFACT_FILE),
                footer.has_entry(VEC_ARTIFACT_FILE),
                footer.has_entry(DOCS_VEC_FILE),
                footer.has_entry(EDGES_KCOL_FILE),
                vec_spaces,
                dv_spaces,
            )
        } else {
            let mut vec_spaces = BTreeSet::new();
            let mut dv_spaces = BTreeSet::new();
            if let Ok(entries) = fs::read_dir(seg_dir) {
                for entry in entries.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if let Some(sp) = parse_named_vec_space_from_file(name) {
                            vec_spaces.insert(sp.to_string());
                        } else if let Some(sp) = parse_named_docs_vec_space_from_file(name) {
                            dv_spaces.insert(sp.to_string());
                        }
                    }
                }
            }
            (
                ft_path.exists(),
                vec_path.exists(),
                seg_dir.join(DOCS_VEC_FILE).exists(),
                edges_path.exists(),
                vec_spaces,
                dv_spaces,
            )
        };

        docs.disk_lease = Some(lease);
        Ok(OpenedSegment {
            seg_id: seg_id.to_string(),
            seg_dir: seg_dir.to_path_buf(),
            docs,
            ft_reader,
            ft_is_lazy,
            vec_reader,
            lazy_rabitq,
            named_vec_readers,
            named_lazy_rabitq,
            edges,
            has_remote_ft,
            has_remote_vec,
            has_remote_lossless_vec,
            has_remote_edges,
            remote_named_vec_spaces,
            remote_named_lossless_spaces,
        })
    }

    /// Opens (or retrieves from the bounded read-only snapshot LRU) an immutable historical snapshot
    /// for `(physical namespace, manifest.epoch)` without evicting live Hot `DeltaOverlay` handles.
    pub async fn get_or_open_snapshot(
        &self,
        ns: &str,
        manifest: Manifest,
        needs: SegmentNeeds,
    ) -> Result<(Arc<SnapshotHandle>, CacheStatus)> {
        self.open_filtered_snapshot(ns, manifest, needs, None).await
    }

    pub(crate) async fn open_filtered_snapshot(
        &self,
        ns: &str,
        manifest: Manifest,
        needs: SegmentNeeds,
        filter: Option<&crate::types::Filter>,
    ) -> Result<(Arc<SnapshotHandle>, CacheStatus)> {
        let selected = filter.and_then(|f| manifest.pruned_segments(f));
        let key = (
            generation_ns(ns, manifest.generation.as_deref()).into_owned(),
            manifest.epoch,
        );
        let same_snapshot = |h: &Arc<SnapshotHandle>| {
            h.manifest.generation == manifest.generation && h.manifest.segments == manifest.segments
        };
        let now = self.clock.now_ms();

        // 1. Fast path: already open in bounded snapshot LRU with all requested components.
        let fast_hit = { self.residency.snapshots().get(&key).cloned() };
        if let Some(handle) = fast_hit
            .filter(same_snapshot)
            .filter(|_| selected.is_none())
        {
            let satisfied = {
                let segs = handle.segments.read().unwrap_or_else(|e| e.into_inner());
                segs.iter().all(|s| s.reader.satisfies(&needs))
            };
            if satisfied {
                handle.touch(now);
                self.touch_disk_lru(ns, now);
                self.hits_hot.fetch_add(1, Ordering::Relaxed);
                return Ok((handle, CacheStatus::Hot));
            }
        }

        // 2. Per-(ns, epoch) Single-Flight hydration lock.
        let flight_lock = {
            let mut map = self
                .snapshot_inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, w| w.strong_count() > 0);
            if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
                existing
            } else {
                let lock = Arc::new(tokio::sync::Mutex::new(()));
                map.insert(key.clone(), Arc::downgrade(&lock));
                lock
            }
        };
        let _guard = flight_lock.lock().await;

        let now = self.clock.now_ms();
        let locked_hit = { self.residency.snapshots().get(&key).cloned() };
        if let Some(handle) = locked_hit
            .filter(same_snapshot)
            .filter(|_| selected.is_none())
        {
            let satisfied = {
                let segs = handle.segments.read().unwrap_or_else(|e| e.into_inner());
                segs.iter().all(|s| s.reader.satisfies(&needs))
            };
            if satisfied {
                handle.touch(now);
                self.touch_disk_lru(ns, now);
                self.hits_hot.fetch_add(1, Ordering::Relaxed);
                return Ok((handle, CacheStatus::Hot));
            }
            let all_warm = self.upgrade_snapshot_segments(&handle, &needs).await?;
            handle.touch(now);
            self.touch_disk_lru(ns, now);
            let tier = if all_warm {
                self.hits_warm.fetch_add(1, Ordering::Relaxed);
                CacheStatus::Warm
            } else {
                self.hits_cold.fetch_add(1, Ordering::Relaxed);
                CacheStatus::Cold
            };
            return Ok((handle, tier));
        }

        // 3. Reuse immutable `Arc<OpenedSegment>` handles already open in live Hot state (if any).
        let reuse_pool: Vec<ActiveSegment> = self
            .peek_hot(ns)
            .filter(|h| h.generation == manifest.generation && !h.deleted.load(Ordering::Acquire))
            .map(|h| {
                h.state
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .segments
                    .clone()
            })
            .unwrap_or_default();

        let (segments, all_warm) = self
            .open_view_segments(
                &key.0,
                Some(&manifest),
                selected.as_deref().unwrap_or(&manifest.segments),
                &reuse_pool,
                needs,
            )
            .await?;
        let tier = if !segments.is_empty() && all_warm {
            self.hits_warm.fetch_add(1, Ordering::Relaxed);
            CacheStatus::Warm
        } else {
            self.hits_cold.fetch_add(1, Ordering::Relaxed);
            CacheStatus::Cold
        };

        let handle = Arc::new(SnapshotHandle {
            _mem_res: self.memory.try_reserve(
                MemoryPoolKind::HotReaders,
                handle_bytes(&manifest, &segments),
            )?,
            namespace_id: ns.to_string(),
            epoch: manifest.epoch,
            manifest,
            segments: RwLock::new(segments),
            last_access_ms: AtomicI64::new(now),
        });
        if selected.is_none() {
            self.insert_snapshot_with_lru(key, handle.clone());
        }
        Ok((handle, tier))
    }

    async fn upgrade_snapshot_segments(
        &self,
        handle: &SnapshotHandle,
        needs: &SegmentNeeds,
    ) -> Result<bool> {
        let physical = generation_ns(&handle.namespace_id, handle.manifest.generation.as_deref());
        let cur_segs = handle
            .segments
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let mut upgraded_map: HashMap<String, Arc<OpenedSegment>> = HashMap::new();
        let mut all_warm = true;

        let routes = Routes::upgrade(self, &physical, &handle.manifest, needs, &cur_segs);
        for seg_ref in &handle.manifest.segments {
            let existing = cur_segs.iter().find(|a| a.reader.seg_id == seg_ref.seg_id);
            let combined_needs = match existing {
                Some(a) if a.reader.satisfies(needs) => continue,
                Some(a) => a.reader.upgrade_needs(needs),
                None => needs.clone(),
            };
            let (opened, w) = self
                .load_segment_reusing_sidecars(
                    &physical,
                    seg_ref,
                    combined_needs,
                    existing.map(|a| a.reader.as_ref()),
                    routes.as_ref(),
                )
                .await?;
            if !w {
                all_warm = false;
            }
            upgraded_map.insert(seg_ref.seg_id.clone(), Arc::new(opened));
        }

        if !upgraded_map.is_empty() {
            let mut segs = handle.segments.write().unwrap_or_else(|e| e.into_inner());
            for active in segs.iter_mut() {
                if let Some(new_reader) = upgraded_map.get(&active.reader.seg_id) {
                    active.reader = new_reader.clone();
                }
            }
        }
        Ok(all_warm)
    }

    fn insert_snapshot_with_lru(&self, key: (String, u64), handle: Arc<SnapshotHandle>) {
        let mut snaps = self.residency.snapshots();
        snaps.insert(key.clone(), handle);

        let cap = self.cfg.max_snapshot_handles.max(1);
        while snaps.len() > cap {
            let victim = snaps
                .iter()
                .filter(|(k, _)| *k != &key)
                .min_by_key(|(_, h)| h.last_access_ms.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            if let Some(v) = victim {
                snaps.remove(&v);
            } else {
                break;
            }
        }
    }

    fn insert_hot_with_lru(&self, ns: &str, handle: Arc<HotNamespace>) {
        let mut hot = self.residency.hot();
        let pinned = self.residency.pinned();
        hot.insert(ns.to_string(), handle);

        let cap = self.cfg.max_hot_namespaces.max(1);
        while hot.len() > cap {
            let victim = hot
                .iter()
                .filter(|(k, _)| k.as_str() != ns && !pinned.contains(k.as_str()))
                .min_by_key(|(_, h)| h.last_access_ms.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            if let Some(v) = victim {
                hot.remove(&v);
                self.hot_evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }

    /// A refresh may need both generations of immutable files at once.
    /// Release a stale, otherwise idle handle so the next strong read can
    /// hydrate from the published manifest using a single set of leases.
    pub(crate) fn release_stale_after_commit(
        &self,
        ns: &str,
        generation: Option<&str>,
        published: u64,
    ) {
        let mut hot = self.residency.hot();
        let Some(handle) = hot.get(ns) else {
            return;
        };
        if Arc::strong_count(handle) != 1
            || handle.generation.as_deref() != generation
            || self.residency.pinned().contains(ns)
            || handle
                .state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .manifest
                .epoch
                >= published
        {
            return;
        }
        {
            let buffer = handle
                .access_buffer
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !buffer.is_empty() || !buffer.in_flight.is_empty() {
                return;
            }
        }
        let retired = hot.remove(ns);
        drop(hot);
        drop(retired);
        self.hot_evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn evict_idle_hot(&self) -> usize {
        let now = self.clock.now_ms();
        let idle_ms = (self.cfg.idle_unload_secs as i64) * 1000;
        let count = {
            let mut hot = self.residency.hot();
            let pinned = self.residency.pinned();
            let victims: Vec<String> = hot
                .iter()
                .filter(|(k, h)| {
                    !pinned.contains(k.as_str())
                        && now - h.last_access_ms.load(Ordering::Relaxed) >= idle_ms
                })
                .map(|(k, _)| k.clone())
                .collect();
            let c = victims.len();
            for v in victims {
                hot.remove(&v);
                self.hot_evictions.fetch_add(1, Ordering::Relaxed);
            }
            c
        };
        {
            let mut snaps = self.residency.snapshots();
            snaps.retain(|_, h| now - h.last_access_ms.load(Ordering::Relaxed) < idle_ms);
        }
        count
    }

    pub fn unload_all_hot(&self) -> usize {
        let count = {
            let mut hot = self.residency.hot();
            let c = hot.len();
            hot.clear();
            self.hot_evictions.fetch_add(c as u64, Ordering::Relaxed);
            c
        };
        self.residency.snapshots().clear();
        count
    }

    fn touch_disk_lru(&self, ns: &str, now_ms: i64) {
        let mut disk = self.residency.disk();
        if let Some(entry) = disk.namespaces.get_mut(ns) {
            entry.last_access_ms = now_ms;
        }
        for b in disk.blocks.values_mut() {
            if b.ns == ns && b.tier == DiskBlockTier::Metadata {
                b.last_access_ms = now_ms;
            }
        }
    }

    pub fn record_disk_usage(&self, ns: &str) {
        let ns = logical_namespace(ns);
        let mut disk = self.residency.disk();
        // Preserve the last complete ledger on transient directory errors.
        if disk
            .scan_namespace(ns, &self.ns_cache_dir(ns), self.clock.now_ms(), false)
            .is_err()
        {
            return;
        }
        self.residency.enforce_budget(&mut disk, Some(ns));
    }

    /// Cleans up obsolete unpacked `seg_*` directories and old `del_*` bitmap files under `{cache.dir}/ns/{ns}/`.
    /// Preserves any segment or deletion bitmap currently open in the bounded snapshot cache for `ns`.
    pub fn prune_local_old_segments(&self, ns: &str, keep_segs: &[SegmentRef]) {
        let ns_dir = self.ns_cache_dir(ns);
        let mut keep_dirs: HashSet<String> = keep_segs
            .iter()
            .map(|s| format!("seg_{}", s.seg_id))
            .collect();
        let mut keep_dels: HashSet<String> = keep_segs
            .iter()
            .filter(|s| s.del_gen > 0)
            .map(|s| format!("del_{}_{:06}.bin", s.seg_id, s.del_gen))
            .collect();

        {
            let snaps = self.residency.snapshots();
            for ((snap_ns, _), handle) in snaps.iter() {
                if snap_ns == ns {
                    for s in &handle.manifest.segments {
                        keep_dirs.insert(format!("seg_{}", s.seg_id));
                        if s.del_gen > 0 {
                            keep_dels.insert(format!("del_{}_{:06}.bin", s.seg_id, s.del_gen));
                        }
                    }
                }
            }
        }

        if let Ok(entries) = fs::read_dir(&ns_dir) {
            let disk = self.residency.disk();
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if (name.starts_with("seg_") && !keep_dirs.contains(name))
                        || (name.starts_with("del_") && !keep_dels.contains(name))
                    {
                        disk.remove_idle_tree(&entry.path());
                    }
                }
            }
        }
        self.record_disk_usage(ns);
    }

    /// Block-level local disk LRU eviction with High-Priority Metadata Tier:
    /// 1. Evicts coldest `Data` blocks first (including `partitions/p_*.bin` independently without
    ///    wiping the surrounding segment directory or `kseg_v2_footer.json` / `vec_header.bin` / `docs.kcol`).
    /// 2. Preserves high-priority `Metadata` blocks up to `metadata_disk_reserve_ratio`, evicting
    ///    cold non-Hot namespace `Metadata` only when no evictable `Data` blocks remain.
    pub fn enforce_disk_budget(&self, protected_ns: Option<&str>) {
        let mut disk = self.residency.disk();
        self.residency
            .enforce_budget(&mut disk, protected_ns.map(logical_namespace));
    }

    /// Lock-safe read-only introspection snapshot of all Hot and Warm namespaces and their segments
    /// for `__sys_namespaces` and `__sys_segments` virtual tables (never triggers remote IO).
    pub fn introspect_namespaces_and_segments(
        &self,
    ) -> (Vec<NamespaceCacheSnapshot>, Vec<SegmentCacheSnapshot>) {
        let hot_handles: Vec<(String, Arc<HotNamespace>)> = {
            let guard = self.residency.hot();
            guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let pinned_set: HashSet<String> = self.residency.pinned().clone();
        let disk_map = self.residency.disk().namespaces.clone();

        let mut ns_rows: Vec<NamespaceCacheSnapshot> = Vec::new();
        let mut seg_rows: Vec<SegmentCacheSnapshot> = Vec::new();
        let mut seen_ns: HashSet<String> = HashSet::new();

        for (ns, handle) in hot_handles {
            if handle.deleted.load(Ordering::Acquire) {
                continue;
            }
            seen_ns.insert(ns.clone());
            let disk_bytes = disk_map.get(&ns).map_or(0, |d| d.size_bytes);
            let last_access_ms = handle.last_access_ms.load(Ordering::Relaxed);
            let st = handle.state.read().unwrap_or_else(|e| e.into_inner());

            let seg_live: u64 = st
                .manifest
                .segments
                .iter()
                .map(|s| s.live_docs() as u64)
                .sum();
            let live_docs = seg_live
                .saturating_add(st.delta.upserts.len() as u64)
                .saturating_sub(st.delta.deleted_ids.len() as u64);

            ns_rows.push(NamespaceCacheSnapshot {
                namespace: ns.clone(),
                state: "hot",
                pinned: pinned_set.contains(&ns),
                epoch: st.manifest.epoch,
                live_docs,
                segment_count: st.manifest.segments.len() as u64,
                segment_bytes: st.manifest.total_segment_bytes(),
                delta_bytes: st.delta.estimated_heap_bytes as u64,
                uncompacted_wals: st.delta.uncompacted_wal_count as u64,
                disk_cache_bytes: disk_bytes,
                last_access_ms,
            });

            let active_by_id: HashMap<&str, &ActiveSegment> = st
                .segments
                .iter()
                .map(|a| (a.reader.seg_id.as_str(), a))
                .collect();

            for seg_ref in &st.manifest.segments {
                let (kcol_edition, cache_state) =
                    if let Some(active) = active_by_id.get(seg_ref.seg_id.as_str()) {
                        let kcol_ed = detect_segment_kcol_edition(&active.reader.seg_dir);
                        let cstate = if active.reader.ft_reader.is_some()
                            && (active.reader.vec_reader.is_some() || !active.reader.has_remote_vec)
                        {
                            "loaded_full"
                        } else if active.reader.lazy_rabitq.is_some()
                            && active.reader.vec_reader.is_none()
                        {
                            "loaded_lazy_rabitq"
                        } else {
                            "loaded_partial"
                        };
                        (kcol_ed, cstate.to_string())
                    } else {
                        let physical = generation_ns(&ns, handle.generation.as_deref());
                        let seg_dir = self.seg_cache_dir(&physical, &seg_ref.seg_id);
                        if seg_dir.exists() {
                            (
                                detect_segment_kcol_edition(&seg_dir),
                                "disk_warm".to_string(),
                            )
                        } else {
                            (0, "remote_only".to_string())
                        }
                    };

                seg_rows.push(SegmentCacheSnapshot {
                    namespace: ns.clone(),
                    seg_id: seg_ref.seg_id.clone(),
                    level: u64::from(seg_ref.level),
                    fulltext_engine: seg_ref.fulltext_engine.clone(),
                    vector_engine: seg_ref.vector_engine.clone(),
                    tokenizer_id: seg_ref.tokenizer_id.clone(),
                    kcol_edition,
                    size_bytes: seg_ref.size_bytes,
                    doc_count: seg_ref.doc_count as u64,
                    live_docs: seg_ref.live_docs() as u64,
                    del_gen: seg_ref.del_gen,
                    tombstones: seg_ref.deleted_count as u64,
                    cache_state,
                });
            }
        }

        // Include Warm namespaces present in local disk LRU but unloaded from Hot RAM handles.
        for (ns, entry) in disk_map {
            if seen_ns.contains(&ns) {
                continue;
            }
            let is_pinned = pinned_set.contains(&ns);
            ns_rows.push(NamespaceCacheSnapshot {
                namespace: ns,
                state: "warm",
                pinned: is_pinned,
                epoch: 0,
                live_docs: 0,
                segment_count: 0,
                segment_bytes: 0,
                delta_bytes: 0,
                uncompacted_wals: 0,
                disk_cache_bytes: entry.size_bytes,
                last_access_ms: entry.last_access_ms,
            });
        }

        ns_rows.sort_by(|a, b| a.namespace.cmp(&b.namespace));
        seg_rows.sort_by(|a, b| {
            a.namespace
                .cmp(&b.namespace)
                .then_with(|| a.level.cmp(&b.level))
                .then_with(|| a.seg_id.cmp(&b.seg_id))
        });
        (ns_rows, seg_rows)
    }

    /// Remove only the incarnation targeted by a successful namespace
    /// retirement. The caller has already released its own reader lease.
    /// Unlink empty ancestors non-recursively so a new generation or a
    /// concurrently opened file cannot be removed as collateral.
    pub(crate) fn purge_retired(&self, ns: &str, generation: Option<&str>) {
        {
            let mut hot = self.residency.hot();
            if let Some(h) = hot
                .get(ns)
                .filter(|h| h.generation.as_deref() == generation)
            {
                h.deleted.store(true, Ordering::Release);
                hot.remove(ns);
                self.unpin_namespace(ns);
            }
        }
        self.residency
            .snapshots()
            .retain(|_, h| h.namespace_id != ns || h.manifest.generation.as_deref() != generation);
        let physical = generation_ns(ns, generation);
        self.block_cache
            .invalidate_prefix(&format!("{}/segments/", self.storage.ns_prefix(&physical)));
        self.prune_local_old_segments(&physical, &[]);
        let dir = self.ns_cache_dir(ns);
        let _ = fs::remove_dir(self.ns_cache_dir(&physical));
        if physical != ns {
            let _ = fs::remove_dir(dir.join("g"));
            let _ = fs::remove_dir(dir);
        }
    }

    pub fn purge_local(&self, ns: &str) {
        self.residency.hot().remove(ns);
        self.residency.pinned().remove(ns);
        self.residency
            .snapshots()
            .retain(|_, h| h.namespace_id != ns);
        self.block_cache
            .invalidate_prefix(&format!("{}/", self.storage.ns_prefix(ns)));
        self.residency
            .disk()
            .remove_idle_tree(&self.ns_cache_dir(ns));
        self.record_disk_usage(ns);
    }

    /// Returns a snapshot of currently tracked disk blocks `(path, size_bytes, tier)` for diagnostics & tests.
    pub fn disk_blocks_snapshot(&self) -> Vec<(PathBuf, u64, DiskBlockTier)> {
        self.residency
            .disk()
            .blocks
            .iter()
            .map(|(p, e)| (p.clone(), e.size_bytes, e.tier))
            .collect()
    }
}

impl MemoryEvictor for NamespaceCacheManager {
    fn pool(&self) -> MemoryPoolKind {
        MemoryPoolKind::HotReaders
    }

    fn evict_bytes(&self, target_bytes: u64) -> u64 {
        let mut freed = 0u64;
        // 1. Evict coldest historical snapshot handles first.
        while freed < target_bytes {
            let removed = {
                let mut snaps = self.residency.snapshots();
                let victim = snaps
                    .iter()
                    .filter(|(_, h)| Arc::strong_count(h) == 1)
                    .min_by_key(|(_, h)| h.last_access_ms.load(Ordering::Relaxed))
                    .map(|(k, _)| k.clone());
                victim.and_then(|k| snaps.remove(&k))
            };
            let Some(handle) = removed else {
                break;
            };
            if Arc::strong_count(&handle) == 1 {
                let segments = handle.segments.read().unwrap_or_else(|e| e.into_inner());
                freed =
                    freed.saturating_add(handle._mem_res.bytes() + reclaimable_readers(&segments));
            }
        }
        // 2. Evict coldest UNPINNED Hot namespace handles (releasing their RAII MemoryReservation on drop).
        while freed < target_bytes {
            let removed = {
                let mut hot = self.residency.hot();
                let pinned = self.residency.pinned();
                let victim = hot
                    .iter()
                    .filter(|(k, h)| !pinned.contains(k.as_str()) && Arc::strong_count(h) == 1)
                    .min_by_key(|(_, h)| h.last_access_ms.load(Ordering::Relaxed))
                    .map(|(k, _)| k.clone());
                victim.and_then(|k| hot.remove(&k))
            };
            let Some(handle) = removed else {
                break;
            };
            let bytes = if Arc::strong_count(&handle) == 1 {
                handle.reserved_mem_bytes()
            } else {
                0
            };
            drop(handle);
            self.hot_evictions.fetch_add(1, Ordering::Relaxed);
            freed = freed.saturating_add(bytes);
        }
        freed
    }
}

fn parse_named_vec_space_from_file(name: &str) -> Option<&str> {
    let sp = name.strip_prefix("vec.")?.strip_suffix(".idx")?;
    if sp.is_empty() {
        None
    } else {
        Some(sp)
    }
}

fn parse_named_docs_vec_space_from_file(name: &str) -> Option<&str> {
    let sp = name.strip_prefix("docs_vec.")?.strip_suffix(".bin")?;
    if sp.is_empty() {
        None
    } else {
        Some(sp)
    }
}

fn classify_disk_block(path: &Path) -> (DiskBlockTier, bool) {
    let in_evictable_blocks_dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .is_some_and(|dir_name| {
            dir_name == crate::cache::lazy_rabitq::PARTITIONS_CACHE_DIR
                || dir_name.starts_with("partitions_")
                || dir_name == FT_BLOCKS_CACHE_DIR
                || dir_name == lazy_rabitq::disk_rows::DIR
                || dir_name == lazy_docs::BLOCKS_DIR
        });
    if in_evictable_blocks_dir {
        return (DiskBlockTier::Data, true);
    }
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let is_meta = matches!(
        fname,
        "kseg_v2_footer.json"
            | SEG_META_FILE
            | VEC_HEADER_CACHE_FILE
            | FT_HOTCACHE_FILE
            | lazy_docs::META_FILE
            | DOCS_KCOL_FILE
            | crate::cache::lazy_rabitq::DOCS_VEC_SLOTS_CACHE_FILE
    ) || fname.starts_with("del_")
        || (fname.starts_with("vec_header.") && fname.ends_with(".bin"))
        || (fname.starts_with("docs_vec_slots.") && fname.ends_with(".bin"));
    if is_meta {
        (DiskBlockTier::Metadata, false)
    } else {
        (DiskBlockTier::Data, false)
    }
}

fn can_footer_use_lazy_ft(footer: &KsegV2Footer, wants_lazy_ft: bool) -> bool {
    if !wants_lazy_ft || !footer.has_entry(DOCS_KCOL_FILE) {
        return false;
    }
    footer
        .entry(FT_ARTIFACT_FILE)
        .is_some_and(|e| e.encoding == EntryEncoding::Raw)
}

fn can_footer_use_lazy_rabitq_for_space(
    footer: &KsegV2Footer,
    space: Option<&str>,
    wants_lazy_rabitq: bool,
    needs_lossless: bool,
) -> bool {
    if !wants_lazy_rabitq || !footer.has_entry(DOCS_KCOL_FILE) {
        return false;
    }
    let vec_name = match space {
        Some(sp) => named_vec_artifact_file(sp),
        None => VEC_ARTIFACT_FILE.to_string(),
    };
    let Some(vec_entry) = footer.entry(&vec_name) else {
        return false;
    };
    if vec_entry.encoding != EntryEncoding::Raw {
        return false;
    }
    let sparse = match space {
        Some(name) => footer
            .meta
            .named_vector_spaces
            .get(name)
            .is_some_and(|m| m.vector_count < footer.meta.doc_count),
        None => footer.meta.vector_count < footer.meta.doc_count,
    };
    if needs_lossless || sparse {
        let dv_name = match space {
            Some(sp) => named_docs_vec_file(sp),
            None => DOCS_VEC_FILE.to_string(),
        };
        if let Some(dv_entry) = footer.entry(&dv_name) {
            if dv_entry.encoding != EntryEncoding::Raw {
                return false;
            }
        } else if sparse {
            return false;
        }
    }
    true
}

fn missing_entries_for_needs(
    footer: &KsegV2Footer,
    seg_dir: &Path,
    needs: &SegmentNeeds,
    use_lazy_ft: bool,
    use_lazy_primary: bool,
    lazy_named_spaces: &BTreeSet<String>,
) -> Vec<KsegEntrySpec> {
    let mut missing = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut check = |name: &str| {
        if !seen.insert(name.to_string()) {
            return;
        }
        if let Some(spec) = footer.entry(name) {
            if !seg_dir.join(name).exists() {
                missing.push(spec.clone());
            }
        }
    };
    if needs.is_all() {
        for spec in &footer.entries {
            check(&spec.name);
        }
        return missing;
    }

    if !needs.lazy_docs_ok || footer.docs_ranges.is_none() {
        check(DOCS_KCOL_FILE);
    }
    if needs.fulltext && !use_lazy_ft {
        check(FT_ARTIFACT_FILE);
    }
    if needs.vector && !use_lazy_primary {
        check(VEC_ARTIFACT_FILE);
    }
    let need_primary_lossless = needs.lossless_vec
        && (needs.vector || needs.all_named_lossless || needs.named_vectors.is_empty());
    if need_primary_lossless && (!use_lazy_primary || needs.all_named_lossless) {
        check(DOCS_VEC_FILE);
    }
    if needs.graph {
        check(EDGES_KCOL_FILE);
    }
    for space in &needs.named_vectors {
        let lazy_s = lazy_named_spaces.contains(space);
        if !lazy_s {
            let v_file = named_vec_artifact_file(space);
            check(&v_file);
        }
        if needs.lossless_vec && !lazy_s {
            let dv_file = named_docs_vec_file(space);
            check(&dv_file);
        }
    }
    if needs.all_named_lossless {
        for spec in &footer.entries {
            if parse_named_docs_vec_space_from_file(&spec.name).is_some() {
                check(&spec.name);
            }
        }
    }
    missing
}

#[cfg(test)]
mod range_tests;
#[cfg(test)]
mod reader_memory_tests;

#[cfg(test)]
mod generation_tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::index::default_registry;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn snapshot_and_bitmap_reuse_stops_at_the_generation_boundary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let cache = NamespaceCacheManager::new(
            CacheConfig {
                dir: dir.path().to_owned(),
                ..Default::default()
            },
            store.clone(),
            Arc::new(default_registry()),
            Arc::new(ManualClock::new(1000)),
        )?;
        let ns = "tenant";
        let (old, _) = cache.get_or_hydrate(ns, true).await?.unwrap();
        let original = old.state.read().unwrap().manifest.clone();
        assert_eq!(original.generation, old.generation);
        let mut replacement = original.clone();
        replacement.generation = Some("r-1".into());
        let physical = generation_ns(ns, replacement.generation.as_deref());
        let (first, _) = cache
            .get_or_open_snapshot(ns, original, SegmentNeeds::DOCS_ONLY)
            .await?;
        let (second, _) = cache
            .get_or_open_snapshot(ns, replacement.clone(), SegmentNeeds::DOCS_ONLY)
            .await?;
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(second.namespace_id, ns);

        // The same segment and bitmap IDs can appear in different lifetimes.
        for (path, row) in [(ns, 1), (physical.as_ref(), 2)] {
            let mut bitmap = DeletionBitmap::new();
            bitmap.insert(row);
            store
                .put_create(&store.del_bitmap_key(path, "s", 1), bitmap.encode())
                .await?;
            let (read, warm) = cache.load_or_fetch_del_bitmap(path, "s", 1).await?;
            assert!(!warm);
            assert_eq!(read, bitmap);
            cache.record_disk_usage(path);
        }
        let (rows, _) = cache.introspect_namespaces_and_segments();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].namespace, ns);

        cache.retire_generation(&old);
        cache.purge_retired(ns, old.generation.as_deref());
        assert!(!cache.del_cache_path(ns, "s", 1).exists());
        let (bitmap, warm) = cache.load_or_fetch_del_bitmap(&physical, "s", 1).await?;
        assert!(warm && bitmap.contains(2));
        let (again, _) = cache
            .get_or_open_snapshot(ns, replacement, SegmentNeeds::DOCS_ONLY)
            .await?;
        assert!(Arc::ptr_eq(&again, &second));
        Ok(())
    }
}
