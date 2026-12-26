use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use ulid::Ulid;

use crate::cache::doc_store::MmapDocStore;
use crate::cache::{AccessFlushGuard, DiskLease, NamespaceCacheManager, SegmentNeeds};
use crate::clock::{Clock, SystemClock};
use crate::config::{CompactionConfig, RuntimeConfig};
use crate::error::{KallimaError, Result};
use crate::index::spi::{
    extract_doc_filter_summary, BuildBudget, EngineRegistry, VectorFilterSummaryRecord,
};
use crate::runtime::{
    with_exec_context, ExecutionContext, MemoryManager, MemoryPoolKind, RuntimeExecutor,
};
use crate::storage::del_bitmap::DeletionBitmap;
use crate::storage::edges::{write_edges_kcol_metered, EdgesKcolReader};
#[cfg(test)]
use crate::storage::kcol::write_kcol_with_catalog;
use crate::storage::kcol::{write_kcol_metered, KcolReader};
use crate::storage::kseg::{
    edges_kcol_path, named_docs_vec_file, named_vec_artifact_file, pack_staged_segment,
    read_cached_kseg_v2_footer, write_docs_vec_bin_streaming, KsegUnpackPlan, SegmentMeta,
    StreamingDocsVecReader, DOCS_VEC_FILE, DOCS_VEC_HEADER_SIZE, DOCS_VEC_MAGIC, EDGES_KCOL_FILE,
    KSEG_SCHEMA_VERSION,
};
use crate::storage::manifest::{
    commit_from_validated_base, load_manifest_epoch_in, Manifest, PendingGcObject, PinnedSnapshot,
    SegmentRef, MANIFEST_SCHEMA_VERSION, MAX_MANIFEST_IDEMPOTENCY_KEYS,
};
use crate::storage::wal::{read_for_generation, Setsum, WalOp};
pub mod scheduler;

use crate::storage::{generation_ns, with_io_priority, IoPriority, StorageClient};
use crate::types::{Document, EdgeRecord, NamedVectorSpaceMeta, VectorRecord};

pub use scheduler::{
    CompactionOutcome, DirtySnapshot, MaintenanceScheduler, SchedulerStats, TickReport,
    LIST_CALLS_PER_ORPHAN_SWEEP, MAX_TRACKED_DIRTY_NAMESPACES, MAX_TRACKED_TOUCHED_NAMESPACES,
};

/// Returns freed pages from glibc per-thread arenas back to the Linux kernel after heavy
/// compaction phases drop temporary buffers so repeated streaming waves stay flat on 2C2G hosts.
#[inline]
fn maybe_trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is a thread-safe glibc standard library function.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

mod chunks;
mod merge;
mod scratch;
use chunks::Limits;
use scratch::ScopedBuildDir;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactionReport {
    pub performed: bool,
    pub new_epoch: u64,
    pub compacted_wal_seq: u64,
    /// Total live documents across all active LSM segments after compaction.
    pub live_docs: usize,
    pub ttl_purged_docs: usize,
    pub gc_deleted_objects: usize,
    /// Total active `.kseg` size in bytes across all active segments after compaction.
    pub segment_size_bytes: u64,
    /// Exact artifact bytes (`.kseg` + `.del`) uploaded to object storage in this cycle.
    #[serde(default)]
    pub written_bytes: u64,
    #[serde(default)]
    pub segments_before: usize,
    #[serde(default)]
    pub segments_after: usize,
    #[serde(default)]
    pub merged_segments: usize,
    #[serde(default)]
    pub updated_del_bitmaps: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanSweepReport {
    pub namespaces_scanned: usize,
    pub orphan_objects_deleted: usize,
    pub orphan_bytes_reclaimed: u64,
}

/// Single unreachable object candidate identified by [`Compactor::plan_namespace_orphans`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanCandidate {
    pub rel_key: String,
    pub size_bytes: u64,
    pub last_modified_ms: i64,
    pub age_ms: i64,
}

/// Read-only `--dry-run` plan (or executed summary) for orphan object sweeping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanSweepPlan {
    pub namespaces_scanned: usize,
    pub dry_run: bool,
    pub orphan_objects: Vec<OrphanCandidate>,
    pub orphan_bytes_reclaimable: u64,
}

struct WorkingSegment {
    seg_ref: SegmentRef,
    docs: MmapDocStore,
    orig_del: DeletionBitmap,
    working_del: DeletionBitmap,
    has_edges: bool,
    lease: Option<DiskLease>,
}

/// Decouples document metadata merge from heavy `f32` vector payloads during streaming compaction
/// so ZERO `Vec<f32>` accumulates in heap RAM across WAL replay or suffix segment merges.
#[derive(Debug, Clone, Copy)]
enum VectorSource {
    None,
    SegmentSlot { seg_idx: usize, doc_idx: u32 },
    SpillOffset { offset: u64, dim: usize },
}

/// Append-only scratch file spilling WAL upsert vectors off-heap during WAL replay.
struct WalVectorSpill {
    path: PathBuf,
    writer: BufWriter<File>,
    written: u64,
}

impl WalVectorSpill {
    fn create(path: PathBuf) -> Result<Self> {
        let file = File::create(&path)?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(256 * 1024, file),
            written: 0,
        })
    }

    fn append(&mut self, vec: &[f32], scratch: &ScopedBuildDir) -> Result<VectorSource> {
        let offset = self.written;
        let bytes_len = (vec.len() as u64).saturating_mul(4);
        scratch.extend(bytes_len)?;
        for &f in vec {
            self.writer.write_all(&f.to_le_bytes())?;
        }
        self.written = self.written.saturating_add(bytes_len);
        Ok(VectorSource::SpillOffset {
            offset,
            dim: vec.len(),
        })
    }

    fn finish(mut self) -> Result<PathBuf> {
        self.writer.flush()?;
        Ok(self.path)
    }
}

/// File-backed `docs_vec.bin` / `docs_vec.{space}.bin` (`KDVC`) reader used during streaming
/// compaction instead of touching `MmapVecSidecar` data pages, keeping `RssFile` / `VmHWM` flat.
struct SegmentDocsVecFileReader {
    file: File,
    dim: usize,
    slots_end: u64,
    vec_slots: Vec<[u8; 4]>,
    _slots: crate::runtime::MemoryReservation,
    _lease: Option<DiskLease>,
}

impl SegmentDocsVecFileReader {
    fn open_path_if_exists(
        path: &Path,
        memory: &Arc<MemoryManager>,
        lease: Option<&DiskLease>,
    ) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < DOCS_VEC_HEADER_SIZE as u64 {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin header".into(),
            ));
        }
        let mut hdr = [0u8; DOCS_VEC_HEADER_SIZE];
        file.read_exact(&mut hdr)?;
        if &hdr[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs_vec.bin magic".into(),
            ));
        }
        let dim = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let num_docs = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        let num_vecs = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        let slots_bytes = num_docs.saturating_mul(4);
        let slots_end = (DOCS_VEC_HEADER_SIZE as u64).saturating_add(slots_bytes as u64);
        let expected_end =
            slots_end.saturating_add((num_vecs as u64).saturating_mul((dim as u64) * 4));
        if file_len < expected_end {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin body".into(),
            ));
        }
        // Keep just the little-endian table. Decode individual slots instead
        // of allocating a second full copy alongside the wire bytes.
        let slots = memory.try_reserve(MemoryPoolKind::CompactionSpill, slots_bytes as u64)?;
        let mut vec_slots = vec![[0u8; 4]; num_docs];
        file.read_exact(vec_slots.as_flattened_mut())?;
        Ok(Some(Self {
            file,
            dim,
            slots_end,
            vec_slots,
            _slots: slots,
            _lease: lease.cloned(),
        }))
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn slot(&self, doc_idx: u32) -> Option<i32> {
        self.vec_slots
            .get(doc_idx as usize)
            .copied()
            .map(i32::from_le_bytes)
    }

    #[inline]
    fn has_vector(&self, doc_idx: u32) -> bool {
        self.slot(doc_idx).is_some_and(|slot| slot >= 0)
    }

    fn read_raw_vector_bytes(&mut self, doc_idx: u32, buf: &mut [u8]) -> Result<()> {
        let Some(slot) = self.slot(doc_idx) else {
            return Err(KallimaError::CorruptArtifact(format!(
                "docs_vec.bin doc_idx {doc_idx} out of range"
            )));
        };
        if slot < 0 {
            return Err(KallimaError::CorruptArtifact(format!(
                "docs_vec.bin missing vector for doc_idx {doc_idx}"
            )));
        }
        let row_bytes = (self.dim as u64).saturating_mul(4);
        if buf.len() as u64 != row_bytes {
            return Err(KallimaError::DimensionMismatch {
                expected: self.dim,
                actual: buf.len() / 4,
            });
        }
        let pos = self
            .slots_end
            .saturating_add((slot as u64).saturating_mul(row_bytes));
        self.file.seek(SeekFrom::Start(pos))?;
        self.file.read_exact(buf)?;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn compaction_keeps_one_slot_table_until_file_reader_drop() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(DOCS_VEC_FILE);
    let mut slots = [-1; 256];
    slots[255] = 0;
    let value = 42f32.to_le_bytes();
    let stream = [Ok(Cow::Borrowed(&value[..]))];
    assert!(write_docs_vec_bin_streaming(
        slots.len(),
        1,
        &slots,
        stream,
        &path
    )?);
    let memory = MemoryManager::new(1024);
    let mut reader = SegmentDocsVecFileReader::open_path_if_exists(&path, &memory, None)?.unwrap();
    assert_eq!(memory.pool_bytes(MemoryPoolKind::CompactionSpill), 1024);
    assert!(!reader.has_vector(0));
    assert!(reader.has_vector(255));
    let mut bytes = [0; 4];
    reader.read_raw_vector_bytes(255, &mut bytes)?;
    assert_eq!(bytes, value);
    assert!(matches!(
        SegmentDocsVecFileReader::open_path_if_exists(&path, &memory, None),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    drop(reader);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

/// Layer 4 Bounded Tiered-LSM Compactor & Crash-Orphan Sweeper:
/// - Strictly caps concurrent index builds via `Semaphore` (`concurrency = 1` on 2C2G)
/// - Runs all heavy CPU index/segment builds on the isolated `RuntimeExecutor` Background CPU Pool
/// - Sets `ExecutionContext::bypass_cache = true` so compaction reads never pollute hot caches
/// - Maintains an ordered multi-segment LSM stack (`Manifest.segments`, oldest -> newest)
///   with geometric suffix selection (`max_segments`, `tier_size_ratio`, `< 25%` tombstone threshold)
/// - Emits Roaring-style per-segment deletion bitmaps (`{seg_id}.{del_gen:06}.del`, `KDEL` + CRC32)
///   so small updates, patches, and deletes never rewrite large untouched base `.kseg` files
/// - Commits numbered immutable Manifest (`epoch + 1`) via `PutMode::Create` CAS + commutative `Setsum`
/// - Provides `sweep_namespace_orphans` to reclaim crash-orphaned `.kseg`/`.del` objects safely
pub struct Compactor {
    cfg: CompactionConfig,
    scalar_segment_pruning: bool,
    ft_engine_id: String,
    vec_engine_id: String,
    tokenizer_id: String,
    storage: Arc<StorageClient>,
    registry: Arc<EngineRegistry>,
    cache: Arc<NamespaceCacheManager>,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryManager>,
    executor: Arc<RuntimeExecutor>,
    semaphore: Arc<Semaphore>,

    compactions_completed: AtomicU64,
    compaction_conflicts: AtomicU64,
    ttl_purged_total: AtomicU64,
}

impl Compactor {
    pub(crate) fn with_scalar_segment_pruning(mut self, enabled: bool) -> Self {
        self.scalar_segment_pruning = enabled;
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: CompactionConfig,
        ft_engine_id: String,
        vec_engine_id: String,
        tokenizer_id: String,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        cache: Arc<NamespaceCacheManager>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let memory = MemoryManager::new(512 * 1024 * 1024);
        let rt_cfg = RuntimeConfig {
            query_cpu_threads: 1,
            bg_cpu_threads: cfg.concurrency.max(1),
            ..RuntimeConfig::default()
        };
        let executor = Arc::new(RuntimeExecutor::new(&rt_cfg, None).unwrap_or_else(|_| {
            RuntimeExecutor::new(
                &RuntimeConfig {
                    query_cpu_threads: 1,
                    bg_cpu_threads: 1,
                    ..RuntimeConfig::default()
                },
                None,
            )
            .ok()
            .unwrap_or_else(|| unreachable!("failed to create fallback executor"))
        }));
        Self::new_with_runtime(
            cfg,
            ft_engine_id,
            vec_engine_id,
            tokenizer_id,
            storage,
            registry,
            cache,
            clock,
            memory,
            executor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_runtime(
        cfg: CompactionConfig,
        ft_engine_id: String,
        vec_engine_id: String,
        tokenizer_id: String,
        storage: Arc<StorageClient>,
        registry: Arc<EngineRegistry>,
        cache: Arc<NamespaceCacheManager>,
        clock: Arc<dyn Clock>,
        memory: Arc<MemoryManager>,
        executor: Arc<RuntimeExecutor>,
    ) -> Self {
        let permits = cfg.concurrency.max(1);
        Self {
            cfg,
            scalar_segment_pruning: false,
            ft_engine_id,
            vec_engine_id,
            tokenizer_id,
            storage,
            registry,
            cache,
            clock,
            memory,
            executor,
            semaphore: Arc::new(Semaphore::new(permits)),
            compactions_completed: AtomicU64::new(0),
            compaction_conflicts: AtomicU64::new(0),
            ttl_purged_total: AtomicU64::new(0),
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.compactions_completed.load(Ordering::Relaxed),
            self.compaction_conflicts.load(Ordering::Relaxed),
            self.ttl_purged_total.load(Ordering::Relaxed),
        )
    }

    /// Runs a single bounded tiered-LSM compaction cycle for `ns`.
    /// Every storage operation issued by the compactor (segment reads, `.kseg`/`.del` uploads,
    /// GC deletes) runs under `IoPriority::Background` and `bypass_cache = true`.
    pub async fn compact_namespace(&self, ns: &str) -> Result<CompactionReport> {
        use tracing::Instrument;
        let span = tracing::info_span!("kallima.compact", ns, force_full = false);
        let ctx = ExecutionContext::background(self.clock.clone());
        with_exec_context(
            ctx,
            with_io_priority(
                IoPriority::Background,
                Box::pin(self.compact_namespace_opts(ns, false, None)),
            ),
        )
        .instrument(span)
        .await
    }

    /// Forces a major compaction rebuilding all tiers into clean capacity-bounded segments.
    pub async fn compact_namespace_full(&self, ns: &str) -> Result<CompactionReport> {
        use tracing::Instrument;
        let span = tracing::info_span!("kallima.compact", ns, force_full = true);
        let ctx = ExecutionContext::background(self.clock.clone());
        with_exec_context(
            ctx,
            with_io_priority(
                IoPriority::Background,
                Box::pin(self.compact_namespace_opts(ns, true, None)),
            ),
        )
        .instrument(span)
        .await
    }

    pub(crate) async fn compact_bounded(
        &self,
        ns: &str,
        rows: usize,
        bytes: u64,
    ) -> Result<CompactionReport> {
        let limits = Limits::new(rows, bytes)?;
        with_exec_context(
            ExecutionContext::background(self.clock.clone()),
            with_io_priority(
                IoPriority::Background,
                Box::pin(self.compact_namespace_opts(ns, true, Some(limits))),
            ),
        )
        .await
    }

    async fn compact_namespace_opts(
        &self,
        ns: &str,
        force_full: bool,
        explicit: Option<Limits>,
    ) -> Result<CompactionReport> {
        let limits = explicit.unwrap_or_default();
        let permit = Arc::new(
            self.semaphore
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| KallimaError::Storage("compactor semaphore closed".into()))?,
        );

        let now_ms = self.clock.now_ms();
        let listing = self.storage.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.to_string()));
        }
        if listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty() {
            return Ok(CompactionReport::default());
        }

        let physical = generation_ns(ns, listing.generation.as_deref());
        let mut base_manifest = match listing.latest_manifest_epoch {
            Some(ep) => {
                load_manifest_epoch_in(&self.storage, ns, ep, listing.generation.as_deref())
                    .await?
                    .ok_or_else(|| {
                        KallimaError::PreconditionFailed(format!(
                            "manifest {ep} disappeared during compaction of {ns}"
                        ))
                    })?
            }
            None => Manifest::new_empty(ns, now_ms),
        };

        base_manifest.generation = listing.generation.clone();
        let segments_before = base_manifest.segments.len();
        let uncompacted_seqs: Vec<u64> = listing
            .wal_seqs
            .iter()
            .copied()
            .filter(|&s| s > base_manifest.compacted_wal_seq)
            .collect();

        // 1. Open lightweight MmapDocStore metadata (`docs.kcol` via partial Range fetch if cold) +
        //    current DeletionBitmap for each existing segment. Untouched base tiers never download `docs_vec.bin`!
        let mut working_segs = Vec::with_capacity(segments_before);
        for seg_ref in &base_manifest.segments {
            let seg_dir = self.cache.seg_cache_dir(&physical, &seg_ref.seg_id);
            let lease = self.cache.lease_disk(&seg_dir);
            self.cache
                .materialize_segment_components(&physical, seg_ref, SegmentNeeds::DOCS_ONLY)
                .await?;
            // Only body lookups here. Slot readers below own the selected vector inputs.
            let docs = MmapDocStore::open_for_compaction(&seg_dir, &self.memory)?;
            let (orig_del, _) = self
                .cache
                .load_or_fetch_del_bitmap(&physical, &seg_ref.seg_id, seg_ref.del_gen)
                .await?;
            let has_edges = read_cached_kseg_v2_footer(&seg_dir)?
                .is_some_and(|f| f.has_entry(EDGES_KCOL_FILE))
                || edges_kcol_path(&seg_dir).exists();
            let working_del = orig_del.clone();
            working_segs.push(WorkingSegment {
                seg_ref: seg_ref.clone(),
                docs,
                orig_del,
                working_del,
                has_edges,
                lease: Some(lease),
            });
        }

        // 2. Replay incremental WALs in strict contiguous sequence order and verify commutative Setsum.
        //    Vectors from WAL upserts (both primary and named spaces) spill immediately off-heap inside
        //    `scratch_dir` so ZERO `Vec<f32>` accumulates in heap RAM during large WAL compactions.
        let scratch_dir = Arc::new(ScopedBuildDir::create(&self.cache)?);
        let mut wal_spill: Option<WalVectorSpill> = None;
        let mut wal_named_spills: BTreeMap<String, WalVectorSpill> = BTreeMap::new();
        let mut target_wal_seq = base_manifest.compacted_wal_seq;
        let mut delta_setsum = Setsum::default();
        let mut inferred_dim = base_manifest.vector_dim;
        let mut inferred_named_dims: BTreeMap<String, usize> =
            base_manifest.named_vector_dims.clone();
        let mut wal_upserts: BTreeMap<String, Document> = BTreeMap::new();
        let mut wal_vec_sources: HashMap<String, VectorSource> = HashMap::new();
        let mut wal_named_vec_sources: HashMap<String, BTreeMap<String, VectorSource>> =
            HashMap::new();
        let mut wal_inherited_slot: HashMap<String, (usize, u32)> = HashMap::new();
        let mut wal_deletes: HashSet<String> = HashSet::new();
        let mut wal_access_deltas: HashMap<String, (u64, i64)> = HashMap::new();
        let mut wal_edge_upserts: BTreeMap<String, EdgeRecord> = BTreeMap::new();
        let mut wal_edge_deletes: HashSet<String> = HashSet::new();
        let mut next_idempotency_keys: Vec<(String, String)> =
            base_manifest.recent_idempotency_keys.clone();
        let mut seen_idem_keys: HashSet<String> = next_idempotency_keys
            .iter()
            .map(|(k, _)| k.clone())
            .collect();

        for (idx, &seq) in uncompacted_seqs.iter().enumerate() {
            let expected_seq = base_manifest.compacted_wal_seq + (idx as u64) + 1;
            if seq != expected_seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "non-contiguous WAL sequence for namespace '{ns}': expected {expected_seq}, found {seq}"
                )));
            }
            let (batch, _, crc) =
                read_for_generation(&self.storage, ns, seq, listing.generation.as_deref())
                    .await?
                    .ok_or_else(|| {
                        KallimaError::CorruptArtifact(format!(
                            "missing WAL object seq {seq} during compaction of namespace '{ns}'"
                        ))
                    })?;
            if batch.seq != seq {
                return Err(KallimaError::CorruptArtifact(format!(
                    "WAL header seq {} does not match key seq {seq} in '{ns}'",
                    batch.seq
                )));
            }
            delta_setsum.insert(Setsum::from_wal(batch.seq, batch.ops.len(), crc));

            for op in batch.ops {
                match op {
                    WalOp::Upsert { mut document } => {
                        if let Some(v) = document.vector.take() {
                            if inferred_dim.is_none() {
                                inferred_dim = Some(v.len());
                            }
                            if wal_spill.is_none() {
                                wal_spill = Some(WalVectorSpill::create(
                                    scratch_dir.path.join("wal_vecs.bin"),
                                )?);
                            }
                            if let Some(ref mut spill) = wal_spill {
                                let src = spill.append(&v, &scratch_dir)?;
                                wal_vec_sources.insert(document.id.clone(), src);
                            }
                        } else {
                            wal_vec_sources.remove(&document.id);
                        }
                        let taken_named = std::mem::take(&mut document.named_vectors);
                        if !taken_named.is_empty() {
                            let mut sp_srcs = BTreeMap::new();
                            for (space, vec) in taken_named {
                                inferred_named_dims
                                    .entry(space.clone())
                                    .or_insert(vec.len());
                                if !wal_named_spills.contains_key(&space) {
                                    let spill = WalVectorSpill::create(
                                        scratch_dir.path.join(format!("wal_vecs.{space}.bin")),
                                    )?;
                                    wal_named_spills.insert(space.clone(), spill);
                                }
                                if let Some(spill) = wal_named_spills.get_mut(&space) {
                                    let src = spill.append(&vec, &scratch_dir)?;
                                    sp_srcs.insert(space, src);
                                }
                            }
                            wal_named_vec_sources.insert(document.id.clone(), sp_srcs);
                        } else {
                            wal_named_vec_sources.remove(&document.id);
                        }
                        wal_inherited_slot.remove(&document.id);
                        wal_deletes.remove(&document.id);
                        wal_access_deltas.remove(&document.id);
                        wal_upserts.insert(document.id.clone(), document);
                    }
                    WalOp::Patch { patch } => {
                        if wal_deletes.contains(&patch.id) {
                            continue;
                        }
                        if let Some(doc) = wal_upserts.get_mut(&patch.id) {
                            if doc.is_alive(batch.written_at_ms) {
                                patch.apply_to(doc, batch.written_at_ms);
                                if let Some((dc, lts)) = wal_access_deltas.remove(&patch.id) {
                                    doc.access_count = doc.access_count.saturating_add(dc);
                                    doc.last_accessed_at_ms =
                                        Some(doc.last_accessed_at_ms.map_or(lts, |p| p.max(lts)));
                                }
                            }
                        } else {
                            // Lookup newest unmasked version in existing segments using `orig_del`
                            // WITHOUT loading its `f32` vector into heap; preserve primary + named vectors via `SegmentSlot`.
                            for (seg_idx, wseg) in working_segs.iter().enumerate().rev() {
                                if let Some(meta) = wseg.docs.get_meta(&patch.id) {
                                    if wseg.orig_del.contains(meta.doc_idx) {
                                        continue;
                                    }
                                    if let Some(mut doc) =
                                        wseg.docs.load_doc_with_vector_and_catalog(
                                            &patch.id,
                                            false,
                                            Some(&base_manifest.column_catalog),
                                        )?
                                    {
                                        if doc.is_alive(batch.written_at_ms) {
                                            patch.apply_to(&mut doc, batch.written_at_ms);
                                            if let Some((dc, lts)) =
                                                wal_access_deltas.remove(&patch.id)
                                            {
                                                doc.access_count =
                                                    doc.access_count.saturating_add(dc);
                                                doc.last_accessed_at_ms = Some(
                                                    doc.last_accessed_at_ms
                                                        .map_or(lts, |p| p.max(lts)),
                                                );
                                            }
                                            wal_vec_sources.insert(
                                                doc.id.clone(),
                                                VectorSource::SegmentSlot {
                                                    seg_idx,
                                                    doc_idx: meta.doc_idx,
                                                },
                                            );
                                            wal_inherited_slot
                                                .insert(doc.id.clone(), (seg_idx, meta.doc_idx));
                                            wal_upserts.insert(doc.id.clone(), doc);
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    WalOp::Delete { id } => {
                        wal_upserts.remove(&id);
                        wal_vec_sources.remove(&id);
                        wal_named_vec_sources.remove(&id);
                        wal_inherited_slot.remove(&id);
                        wal_access_deltas.remove(&id);
                        wal_deletes.insert(id);
                    }
                    WalOp::Supersede {
                        old_id,
                        mut new_document,
                        effective_at_ms,
                        idempotency_key,
                    } => {
                        if let Some(ref key) = idempotency_key {
                            if seen_idem_keys.contains(key) {
                                continue;
                            }
                        }
                        let new_id = new_document.id.clone();

                        // 1) Invalidate `old_id` while preserving its primary + named vectors off-heap!
                        if !wal_deletes.contains(&old_id) {
                            if let Some(old_doc) = wal_upserts.get_mut(&old_id) {
                                if old_doc.is_alive(batch.written_at_ms) {
                                    old_doc.valid_until_ms = Some(effective_at_ms);
                                    old_doc.superseded_by = Some(new_id.clone());
                                    old_doc.updated_at_ms = batch.written_at_ms;
                                    if let Some((dc, lts)) = wal_access_deltas.remove(&old_id) {
                                        old_doc.access_count =
                                            old_doc.access_count.saturating_add(dc);
                                        old_doc.last_accessed_at_ms = Some(
                                            old_doc.last_accessed_at_ms.map_or(lts, |p| p.max(lts)),
                                        );
                                    }
                                }
                            } else {
                                for (seg_idx, wseg) in working_segs.iter().enumerate().rev() {
                                    if let Some(meta) = wseg.docs.get_meta(&old_id) {
                                        if wseg.orig_del.contains(meta.doc_idx) {
                                            continue;
                                        }
                                        if let Some(mut old_doc) =
                                            wseg.docs.load_doc_with_vector_and_catalog(
                                                &old_id,
                                                false,
                                                Some(&base_manifest.column_catalog),
                                            )?
                                        {
                                            if old_doc.is_alive(batch.written_at_ms) {
                                                old_doc.valid_until_ms = Some(effective_at_ms);
                                                old_doc.superseded_by = Some(new_id.clone());
                                                old_doc.updated_at_ms = batch.written_at_ms;
                                                if let Some((dc, lts)) =
                                                    wal_access_deltas.remove(&old_id)
                                                {
                                                    old_doc.access_count =
                                                        old_doc.access_count.saturating_add(dc);
                                                    old_doc.last_accessed_at_ms = Some(
                                                        old_doc
                                                            .last_accessed_at_ms
                                                            .map_or(lts, |p| p.max(lts)),
                                                    );
                                                }
                                                wal_vec_sources.insert(
                                                    old_doc.id.clone(),
                                                    VectorSource::SegmentSlot {
                                                        seg_idx,
                                                        doc_idx: meta.doc_idx,
                                                    },
                                                );
                                                wal_inherited_slot.insert(
                                                    old_doc.id.clone(),
                                                    (seg_idx, meta.doc_idx),
                                                );
                                                wal_upserts.insert(old_doc.id.clone(), old_doc);
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }

                        // 2) Insert `new_document` (spilling primary + named vectors off-heap).
                        if let Some(v) = new_document.vector.take() {
                            if inferred_dim.is_none() {
                                inferred_dim = Some(v.len());
                            }
                            if wal_spill.is_none() {
                                wal_spill = Some(WalVectorSpill::create(
                                    scratch_dir.path.join("wal_vecs.bin"),
                                )?);
                            }
                            if let Some(ref mut spill) = wal_spill {
                                let src = spill.append(&v, &scratch_dir)?;
                                wal_vec_sources.insert(new_id.clone(), src);
                            }
                        } else {
                            wal_vec_sources.remove(&new_id);
                        }
                        let taken_named = std::mem::take(&mut new_document.named_vectors);
                        if !taken_named.is_empty() {
                            let mut sp_srcs = BTreeMap::new();
                            for (space, vec) in taken_named {
                                inferred_named_dims
                                    .entry(space.clone())
                                    .or_insert(vec.len());
                                if !wal_named_spills.contains_key(&space) {
                                    let spill = WalVectorSpill::create(
                                        scratch_dir.path.join(format!("wal_vecs.{space}.bin")),
                                    )?;
                                    wal_named_spills.insert(space.clone(), spill);
                                }
                                if let Some(spill) = wal_named_spills.get_mut(&space) {
                                    let src = spill.append(&vec, &scratch_dir)?;
                                    sp_srcs.insert(space, src);
                                }
                            }
                            wal_named_vec_sources.insert(new_id.clone(), sp_srcs);
                        } else {
                            wal_named_vec_sources.remove(&new_id);
                        }
                        wal_inherited_slot.remove(&new_id);
                        wal_deletes.remove(&new_id);
                        wal_access_deltas.remove(&new_id);
                        wal_upserts.insert(new_id.clone(), new_document);

                        if let Some(key) = idempotency_key {
                            seen_idem_keys.insert(key.clone());
                            if let Some(pos) =
                                next_idempotency_keys.iter().position(|(k, _)| k == &key)
                            {
                                next_idempotency_keys[pos].1 = new_id;
                            } else {
                                next_idempotency_keys.push((key, new_id));
                                if next_idempotency_keys.len() > MAX_MANIFEST_IDEMPOTENCY_KEYS {
                                    let excess =
                                        next_idempotency_keys.len() - MAX_MANIFEST_IDEMPOTENCY_KEYS;
                                    next_idempotency_keys.drain(0..excess);
                                }
                            }
                        }
                    }
                    WalOp::RecordAccess { entries } => {
                        for (id, delta_cnt, last_ts) in entries {
                            if delta_cnt == 0 || wal_deletes.contains(&id) {
                                continue;
                            }
                            if let Some(doc) = wal_upserts.get_mut(&id) {
                                doc.access_count = doc.access_count.saturating_add(delta_cnt);
                                doc.last_accessed_at_ms = Some(
                                    doc.last_accessed_at_ms.map_or(last_ts, |p| p.max(last_ts)),
                                );
                            } else {
                                wal_access_deltas
                                    .entry(id)
                                    .and_modify(|slot| {
                                        slot.0 = slot.0.saturating_add(delta_cnt);
                                        slot.1 = slot.1.max(last_ts);
                                    })
                                    .or_insert((delta_cnt, last_ts));
                            }
                        }
                    }
                    WalOp::UpsertEdges { edges } => {
                        for edge in edges {
                            wal_edge_deletes.remove(&edge.id);
                            wal_edge_upserts.insert(edge.id.clone(), edge);
                        }
                    }
                    WalOp::DeleteEdges { edge_ids } => {
                        for eid in edge_ids {
                            wal_edge_upserts.remove(&eid);
                            wal_edge_deletes.insert(eid);
                        }
                    }
                }
            }
            target_wal_seq = seq;
        }

        // Cross-verify commutative Setsum against Hot DeltaOverlay (when at the exact same epoch & wal_seq)
        // AND atomically claim pending ACT-R `AccessBuffer` deltas via RAII `AccessFlushGuard` so they
        // are persisted durably in this compaction without ever double-counting with concurrent writers.
        let mut hot_access_guard: Option<AccessFlushGuard> = None;
        if let Some(hot_handle) = self
            .cache
            .peek_hot(ns)
            .filter(|h| h.generation == listing.generation)
        {
            let matches_head = {
                let st = hot_handle.state.read().unwrap_or_else(|e| e.into_inner());
                if !uncompacted_seqs.is_empty()
                    && st.manifest.epoch == base_manifest.epoch
                    && st.delta.latest_wal_seq == target_wal_seq
                    && st.delta.uncompacted_setsum != delta_setsum
                {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "WAL Setsum mismatch for namespace '{ns}' at seq {target_wal_seq}: expected {:?}, got {:?}",
                        st.delta.uncompacted_setsum, delta_setsum
                    )));
                }
                st.manifest.epoch == base_manifest.epoch
                    && st.delta.latest_wal_seq == target_wal_seq
            };
            if matches_head {
                let guard = hot_handle.begin_access_flush();
                if !guard.is_empty() {
                    for (id, delta_cnt, last_ts) in guard.entries() {
                        if *delta_cnt == 0 || wal_deletes.contains(id) {
                            continue;
                        }
                        if let Some(doc) = wal_upserts.get_mut(id) {
                            doc.access_count = doc.access_count.saturating_add(*delta_cnt);
                            doc.last_accessed_at_ms = Some(
                                doc.last_accessed_at_ms
                                    .map_or(*last_ts, |p| p.max(*last_ts)),
                            );
                        } else {
                            wal_access_deltas
                                .entry(id.clone())
                                .and_modify(|slot| {
                                    slot.0 = slot.0.saturating_add(*delta_cnt);
                                    slot.1 = slot.1.max(*last_ts);
                                })
                                .or_insert((*delta_cnt, *last_ts));
                        }
                    }
                    hot_access_guard = Some(guard);
                }
            }
        }

        // Fold remaining `wal_access_deltas` targeting existing segments by promoting metadata-only
        // docs + `VectorSource::SegmentSlot` into `wal_upserts` (zero vector heap copy!).
        for (id, (delta_cnt, last_ts)) in wal_access_deltas.drain() {
            if delta_cnt == 0 || wal_deletes.contains(&id) {
                continue;
            }
            if let Some(doc) = wal_upserts.get_mut(&id) {
                doc.access_count = doc.access_count.saturating_add(delta_cnt);
                doc.last_accessed_at_ms =
                    Some(doc.last_accessed_at_ms.map_or(last_ts, |p| p.max(last_ts)));
                continue;
            }
            for (seg_idx, wseg) in working_segs.iter().enumerate().rev() {
                if let Some(meta) = wseg.docs.get_meta(&id) {
                    if wseg.orig_del.contains(meta.doc_idx) {
                        continue;
                    }
                    if let Some(mut doc) = wseg.docs.load_doc_with_vector_and_catalog(
                        &id,
                        false,
                        Some(&base_manifest.column_catalog),
                    )? {
                        if doc.is_alive(now_ms) {
                            doc.access_count = doc.access_count.saturating_add(delta_cnt);
                            doc.last_accessed_at_ms =
                                Some(doc.last_accessed_at_ms.map_or(last_ts, |p| p.max(last_ts)));
                            wal_vec_sources.insert(
                                doc.id.clone(),
                                VectorSource::SegmentSlot {
                                    seg_idx,
                                    doc_idx: meta.doc_idx,
                                },
                            );
                            wal_inherited_slot.insert(doc.id.clone(), (seg_idx, meta.doc_idx));
                            wal_upserts.insert(doc.id.clone(), doc);
                        }
                    }
                    break;
                }
            }
        }

        // 3. Apply TTL expiration at `now_ms` and propagate WAL shadowing + TTL masks into `working_del`!
        let mut ttl_purged_docs = 0usize;
        let mut wal_expired_ids: Vec<String> = Vec::new();
        wal_upserts.retain(|id, doc| {
            if doc.is_alive(now_ms) {
                true
            } else {
                ttl_purged_docs += 1;
                wal_expired_ids.push(id.clone());
                false
            }
        });
        for id in &wal_expired_ids {
            wal_vec_sources.remove(id);
            wal_named_vec_sources.remove(id);
            wal_inherited_slot.remove(id);
        }

        for id in wal_upserts
            .keys()
            .chain(wal_deletes.iter())
            .chain(wal_expired_ids.iter())
        {
            for wseg in &mut working_segs {
                if let Some(meta) = wseg.docs.get_meta(id) {
                    wseg.working_del.insert(meta.doc_idx);
                }
            }
        }

        for wseg in &mut working_segs {
            let mut expired_indices = Vec::new();
            for (_id, meta) in wseg.docs.iter_meta() {
                if !wseg.working_del.contains(meta.doc_idx)
                    && meta.expires_at_ms.is_some_and(|exp| exp <= now_ms)
                {
                    expired_indices.push(meta.doc_idx);
                }
            }
            for doc_idx in expired_indices {
                if wseg.working_del.insert(doc_idx) {
                    ttl_purged_docs += 1;
                }
            }
        }

        // 4. Compute pinned-snapshot reachability union so no live pinned manifest, `.kseg`,
        //    or `.del` can ever be deleted by GC even when `gc_grace_period_secs == 0`.
        let (pinned_protected, active_pins) =
            collect_pinned_protected_keys(&self.storage, ns, &base_manifest, now_ms).await?;

        // Check No-Op vs Pure Grace-Period GC Fast Path.
        let any_del_changed = working_segs
            .iter()
            .any(|w| w.working_del.len() != w.orig_del.len());
        let engine_changed_any = working_segs.iter().any(|w| {
            w.seg_ref.fulltext_engine != self.ft_engine_id
                || w.seg_ref.vector_engine != self.vec_engine_id
                || w.seg_ref.tokenizer_id != self.tokenizer_id
        });
        let force_merge_needed = force_full
            && ((explicit.is_some() && !working_segs.is_empty())
                || working_segs.len() > 1
                || working_segs.iter().any(|w| !w.working_del.is_empty()));
        let has_due_gc = base_manifest
            .pending_gc
            .iter()
            .any(|g| g.delete_after_ms <= now_ms && !pinned_protected.contains(&g.rel_key));
        let has_edge_work = !wal_edge_upserts.is_empty() || !wal_edge_deletes.is_empty();

        let needs_data_work = !uncompacted_seqs.is_empty()
            || !wal_upserts.is_empty()
            || has_edge_work
            || any_del_changed
            || engine_changed_any
            || force_merge_needed;

        if !needs_data_work && !has_due_gc {
            if let Some(guard) = hot_access_guard {
                guard.commit();
            }
            return Ok(CompactionReport {
                performed: false,
                new_epoch: base_manifest.epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: base_manifest.total_live_docs(),
                segment_size_bytes: base_manifest.total_segment_bytes(),
                segments_before,
                segments_after: segments_before,
                ..CompactionReport::default()
            });
        }

        let cfg_grace_ms = (self.cfg.gc_grace_period_secs as i64).saturating_mul(1000);
        let effective_grace_ms = cfg_grace_ms.max(base_manifest.retention_ms.unwrap_or(0).max(0));
        let delete_after_ms = now_ms.saturating_add(effective_grace_ms);
        let mut due_gc_keys: Vec<String> = Vec::new();
        let mut due_gc_seen: HashSet<String> = HashSet::new();
        let mut next_pending_gc: Vec<PendingGcObject> = Vec::new();
        let mut pending_seen: HashSet<String> = HashSet::new();

        let prefix = format!("ns/{ns}/");
        for item in &base_manifest.pending_gc {
            if item.delete_after_ms <= now_ms && !pinned_protected.contains(&item.rel_key) {
                if due_gc_seen.insert(item.rel_key.clone()) {
                    // A grace root can describe a layout unknown to this client. Check
                    // before staging data or publishing a GC-only retirement barrier.
                    if let Some(epoch) =
                        item.rel_key.strip_prefix(&prefix).and_then(manifest_number)
                    {
                        load_protected_manifest(
                            &self.storage,
                            ns,
                            epoch,
                            listing.generation.as_deref(),
                        )
                        .await?;
                    }
                    due_gc_keys.push(item.rel_key.clone());
                }
            } else if pending_seen.insert(item.rel_key.clone()) {
                next_pending_gc.push(item.clone());
            }
        }

        let mut schedule_gc = |rel_key: String| {
            if effective_grace_ms == 0 && !pinned_protected.contains(&rel_key) {
                if due_gc_seen.insert(rel_key.clone()) {
                    due_gc_keys.push(rel_key);
                }
            } else if pending_seen.insert(rel_key.clone()) {
                next_pending_gc.push(PendingGcObject {
                    rel_key,
                    delete_after_ms,
                });
            }
        };

        // Pure Grace-Period GC sweep fast path: zero `.kseg` or `.del` build/upload!
        if !needs_data_work {
            if listing.latest_manifest_epoch.is_some() {
                schedule_gc(StorageClient::manifest_epoch_rel_key(
                    ns,
                    base_manifest.epoch,
                ));
            }
            let live_keys = manifest_segment_rel_keys(ns, &base_manifest.segments);
            next_pending_gc.retain(|g| !live_keys.contains(&g.rel_key));
            let new_epoch = base_manifest.epoch + 1;
            let next_manifest = Manifest {
                schema_version: MANIFEST_SCHEMA_VERSION,
                epoch: new_epoch,
                active_segment: None,
                pending_gc: next_pending_gc,
                pinned_snapshots: active_pins,
                updated_at_ms: now_ms,
                ..base_manifest.clone()
            };
            if let Err(e) =
                commit_from_validated_base(&self.storage, ns, &next_manifest, base_manifest.epoch)
                    .await
            {
                if matches!(e, KallimaError::PreconditionFailed(_)) {
                    self.compaction_conflicts.fetch_add(1, Ordering::Relaxed);
                }
                return Err(e);
            }
            let gc_deleted = self
                .delete_retired(
                    ns,
                    &next_manifest,
                    &due_gc_keys,
                    &pinned_protected,
                    &live_keys,
                )
                .await;

            if let Some(handle) = self
                .cache
                .peek_hot(ns)
                .filter(|h| h.generation == listing.generation)
            {
                let _wguard = handle.write_lock.lock().await;
                let mut st = handle.state.write().unwrap_or_else(|e| e.into_inner());
                if st.manifest.epoch == base_manifest.epoch
                    && st.manifest.segments == base_manifest.segments
                {
                    st.manifest_persisted = true;
                    st.manifest = next_manifest.clone();
                    st.last_sync_ms = self.clock.now_ms();
                }
            }
            if let Some(guard) = hot_access_guard {
                guard.commit();
            }
            self.compactions_completed.fetch_add(1, Ordering::Relaxed);
            return Ok(CompactionReport {
                performed: true,
                new_epoch,
                compacted_wal_seq: base_manifest.compacted_wal_seq,
                live_docs: next_manifest.total_live_docs(),
                ttl_purged_docs: 0,
                gc_deleted_objects: gc_deleted,
                segment_size_bytes: next_manifest.total_segment_bytes(),
                written_bytes: 0,
                segments_before,
                segments_after: next_manifest.segments.len(),
                merged_segments: 0,
                updated_del_bitmaps: 0,
            });
        }

        // 5. Select Tiered-LSM Suffix Split (`split_idx` in `0..=k`).
        //    Prefix `0..split_idx` keeps its `.kseg` untouched (only receiving tiny `.del` updates if needed);
        //    Suffix `split_idx..k` + `wal_upserts` + edges merges into at most 1 new `.kseg`.
        let k = working_segs.len();
        let rem_live: Vec<usize> = working_segs
            .iter()
            .map(|w| w.seg_ref.doc_count.saturating_sub(w.working_del.len()))
            .collect();
        let max_segs = self.cfg.max_segments.max(1);
        let size_ratio = self.cfg.tier_size_ratio.max(2);

        let split_idx = if force_full {
            0
        } else {
            let mut chosen = 0usize;
            for s in (0..=k).rev() {
                let prefix_valid = (0..s).all(|j| {
                    let w = &working_segs[j];
                    if rem_live[j] == 0 {
                        // Drop completely empty prefix segments ONLY if they carry no live edges!
                        return !w.has_edges;
                    }
                    w.seg_ref.fulltext_engine == self.ft_engine_id
                        && w.seg_ref.vector_engine == self.vec_engine_id
                        && w.seg_ref.tokenizer_id == self.tokenizer_id
                        && w.working_del.len().saturating_mul(4) < w.seg_ref.doc_count
                });
                if !prefix_valid {
                    continue;
                }

                let kept_prefix: Vec<usize> = (0..s).filter(|&j| rem_live[j] > 0).collect();
                let merged_est = wal_upserts.len() + (s..k).map(|m| rem_live[m]).sum::<usize>();
                let suffix_has_edges = has_edge_work || (s..k).any(|m| working_segs[m].has_edges);
                let will_emit_new = merged_est > 0 || suffix_has_edges;
                let after_count = kept_prefix.len() + usize::from(will_emit_new);
                if after_count > max_segs {
                    continue;
                }

                if merged_est > 0 {
                    if let Some(&last_p) = kept_prefix.last() {
                        if rem_live[last_p] < size_ratio.saturating_mul(merged_est) {
                            continue;
                        }
                    }
                }

                chosen = s;
                break;
            }
            chosen
        };

        let merged_segments = k.saturating_sub(split_idx);

        // 6. Stream live unmasked document METADATA ONLY from merged suffix `split_idx..k` + `wal_upserts`.
        //    Primary AND named vectors stay off-heap (`SegmentDocsVecFileReader` / `wal_vecs*.bin`) so
        //    ZERO `Vec<f32>` accumulates in RAM and `MmapVecSidecar` pages are never faulted into `RssFile`!
        let mut vec_segs_needed: HashSet<usize> = (split_idx..k).collect();
        for src in wal_vec_sources.values() {
            if let VectorSource::SegmentSlot { seg_idx, .. } = *src {
                vec_segs_needed.insert(seg_idx);
            }
        }
        for &(seg_idx, _) in wal_inherited_slot.values() {
            vec_segs_needed.insert(seg_idx);
        }
        let mut seg_vec_readers: HashMap<usize, SegmentDocsVecFileReader> =
            HashMap::with_capacity(vec_segs_needed.len());
        let mut seg_named_vec_readers: HashMap<(usize, String), SegmentDocsVecFileReader> =
            HashMap::new();
        let mut all_named_spaces: BTreeSet<String> = wal_named_spills.keys().cloned().collect();
        let mut needed_sorted: Vec<usize> = vec_segs_needed.into_iter().collect();
        needed_sorted.sort_unstable();
        for seg_idx in needed_sorted {
            let mut seg_needs = SegmentNeeds::DOCS_AND_LOSSLESS_VEC;
            if seg_idx >= split_idx && working_segs[seg_idx].has_edges {
                seg_needs.graph = true;
            }
            self.cache
                .materialize_segment_components(
                    &physical,
                    &working_segs[seg_idx].seg_ref,
                    seg_needs,
                )
                .await?;
            let seg_dir = self
                .cache
                .seg_cache_dir(&physical, &working_segs[seg_idx].seg_ref.seg_id);
            if let Some(reader) = SegmentDocsVecFileReader::open_path_if_exists(
                &seg_dir.join(DOCS_VEC_FILE),
                &self.memory,
                working_segs[seg_idx].lease.as_ref(),
            )? {
                if inferred_dim.is_none() && reader.dim() > 0 {
                    inferred_dim = Some(reader.dim());
                }
                seg_vec_readers.insert(seg_idx, reader);
            }
            if let Ok(entries) = fs::read_dir(&seg_dir) {
                for entry in entries.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if let Some(sp) = name
                            .strip_prefix("docs_vec.")
                            .and_then(|r| r.strip_suffix(".bin"))
                        {
                            if !sp.is_empty() {
                                if let Some(reader) = SegmentDocsVecFileReader::open_path_if_exists(
                                    &entry.path(),
                                    &self.memory,
                                    working_segs[seg_idx].lease.as_ref(),
                                )? {
                                    if reader.dim() > 0 {
                                        inferred_named_dims
                                            .entry(sp.to_string())
                                            .or_insert(reader.dim());
                                    }
                                    all_named_spaces.insert(sp.to_string());
                                    seg_named_vec_readers.insert((seg_idx, sp.to_string()), reader);
                                }
                            }
                        }
                    }
                }
            }
        }

        // A first ordered pass fixes the shared catalog for ALL output
        // segments. Keep counts, not documents, across the boundary.
        let mut promotions = crate::schema::PromotionCounts::default();
        let mut live_rows = 0usize;
        {
            let source = chunks::Source {
                segments: &working_segs,
                wal: &wal_upserts,
                catalog: &base_manifest.column_catalog,
                now: now_ms,
            };
            let runs = ScopedBuildDir::create(&self.cache)?;
            for entry in merge::ordered(&working_segs, split_idx, &wal_upserts, &runs)? {
                let (key, slot) = entry?;
                if let Some(doc) = source.live(&key, slot, None)? {
                    promotions.observe(&doc);
                    live_rows += 1;
                }
            }
        }

        let wal_spill_path = match wal_spill {
            Some(spill) => Some(spill.finish()?),
            None => None,
        };
        let mut wal_named_spill_paths: BTreeMap<String, PathBuf> = BTreeMap::new();
        for (sp, spill) in wal_named_spills {
            wal_named_spill_paths.insert(sp, spill.finish()?);
        }

        // 6b. Merge graph edges (`edges.kcol`, `KEDG v1`) LWW across `[WAL, merged suffix newest..oldest]`.
        //     Preserve LSM edge tombstones ONLY when an older kept prefix segment holds edges
        //     (minor compaction), and purge all tombstones completely on `compact_full` (`split_idx == 0`).
        let has_older_edges_prefix =
            (0..split_idx).any(|j| rem_live[j] > 0 && working_segs[j].has_edges);
        let mut merged_edges_map: BTreeMap<String, EdgeRecord> = BTreeMap::new();
        let mut merged_edge_tombstones: BTreeSet<String> = BTreeSet::new();
        let mut seen_edge_ids: HashSet<String> = HashSet::new();

        for (eid, edge) in wal_edge_upserts {
            seen_edge_ids.insert(eid.clone());
            merged_edges_map.insert(eid, edge);
        }
        for eid in wal_edge_deletes {
            if seen_edge_ids.insert(eid.clone()) && has_older_edges_prefix {
                merged_edge_tombstones.insert(eid);
            }
        }
        for m in (split_idx..k).rev() {
            if !working_segs[m].has_edges {
                continue;
            }
            let seg_dir = self
                .cache
                .seg_cache_dir(&physical, &working_segs[m].seg_ref.seg_id);
            let ep = edges_kcol_path(&seg_dir);
            if !ep.exists() {
                continue;
            }
            let reader = EdgesKcolReader::open_accounted(
                &ep,
                &self.memory,
                MemoryPoolKind::CompactionSpill,
            )?;
            for edge in reader.all_edges() {
                if seen_edge_ids.insert(edge.id.clone()) {
                    merged_edges_map.insert(edge.id.clone(), edge);
                }
            }
            for tid in reader.all_tombstones() {
                if seen_edge_ids.insert(tid.to_string()) && has_older_edges_prefix {
                    merged_edge_tombstones.insert(tid.to_string());
                }
            }
        }
        drop(seen_edge_ids);
        let merged_edges_vec: Vec<EdgeRecord> = merged_edges_map.into_values().collect();
        let merged_edge_tombstones_vec: Vec<String> = merged_edge_tombstones.into_iter().collect();
        let has_new_edges = !merged_edges_vec.is_empty() || !merged_edge_tombstones_vec.is_empty();

        let new_epoch = base_manifest.epoch + 1;
        let mut next_catalog = base_manifest.column_catalog.clone();
        // Adopt any pre-Slice-15 untagged columns from untouched prefix segments before promoting
        // new suffix columns so legacy prefix segments remain bound across subsequent DDL.
        for w in &working_segs[0..split_idx] {
            if let Some(kcol) = w.docs.kcol() {
                for (col_name, col_dt) in kcol.untagged_columns() {
                    if !next_catalog.is_legacy_name_retired(&col_name)
                        && !next_catalog.columns.contains_key(&col_name)
                    {
                        next_catalog.adopt_legacy_column(&col_name, col_dt, new_epoch)?;
                    }
                }
            }
        }
        if let Some(ref schema) = base_manifest.schema {
            next_catalog.sync_schema(schema, new_epoch)?;
        }
        next_catalog.promote_counts(promotions, new_epoch)?;

        let new_seg_level: u8 = if split_idx == k {
            0
        } else {
            let max_merged_lvl = (split_idx..k)
                .map(|m| working_segs[m].seg_ref.level)
                .max()
                .unwrap_or(0);
            (max_merged_lvl + 1).min(3)
        };

        // 7. Stream-build new suffix `.kseg` (skipped completely on pure-delete / pure-mask compactions
        //    with no live suffix docs and no graph edges/tombstones!).
        let metric = base_manifest.distance_metric;
        // Bundles survive through upload and local warming. Keep their charge
        // separate from the staging trees which are reusable between outputs.
        let bundles = Arc::new(ScopedBuildDir::create(&self.cache)?);
        let (build_results, working_segs) = if live_rows == 0 && !has_new_edges {
            drop(seg_vec_readers);
            drop(seg_named_vec_readers);
            (Vec::new(), working_segs)
        } else {
            let kcol_memory = self.memory.clone();
            let ft_backend = self.registry.get_fulltext(&self.ft_engine_id)?;
            let vec_backend = self.registry.get_vector(&self.vec_engine_id)?;
            // Full text, primary vectors and named spaces run sequentially
            // for each output, so the same per-build allowance can be reused.
            let budget = BuildBudget {
                writer_memory_bytes: self.cfg.writer_memory_bytes,
                num_threads: self.executor.stats().bg_threads,
            }
            .per_build(self.cfg.concurrency);
            let ft_id = self.ft_engine_id.clone();
            let vec_id = self.vec_engine_id.clone();
            let tok_id = self.tokenizer_id.clone();
            let input_catalog = base_manifest.column_catalog.clone();
            let catalog_for_pack = next_catalog.clone();
            let scalar_segment_pruning = self.scalar_segment_pruning;
            let scratch = scratch_dir.clone();
            let build_cache = self.cache.clone();
            let packed_dir = bundles.clone();
            let build_permit = permit.clone();
            let named_dims_for_pack = inferred_named_dims.clone();
            let writer_floor = if live_rows == 0 {
                0
            } else {
                ft_backend.min_writer_memory_bytes()
            };
            let spill_est = budget.writer_memory_bytes.max(writer_floor).max(1024) as u64;
            let spill_res = self
                .memory
                .try_reserve(MemoryPoolKind::CompactionSpill, spill_est)?;

            // Dropping an async waiter cannot detach the file, memory or
            // concurrency guards from a still-running synchronous writer.
            struct PendingBuild(Option<crate::runtime::CancellationToken>);
            impl Drop for PendingBuild {
                fn drop(&mut self) {
                    if let Some(token) = self.0.take() {
                        token.cancel();
                    }
                }
            }
            let mut pending_build = PendingBuild(
                crate::runtime::current_exec_context().map(|ctx| ctx.cancel_token.clone()),
            );
            let built = self.executor.spawn_bg_cpu(move || -> Result<_> {
                let _permit = build_permit;
                let mut spill_res = spill_res;
                let _wal_files = scratch;
                let runs = ScopedBuildDir::create(&build_cache)?;
                let mut outputs = Vec::new();
                let source = chunks::Source {
                    segments: &working_segs,
                    wal: &wal_upserts,
                    catalog: &input_catalog,
                    now: now_ms,
                };
                let vectors = chunks::Vectors {
                    primary: &wal_vec_sources,
                    named: &wal_named_vec_sources,
                    inherited: &wal_inherited_slot,
                    dimension: inferred_dim,
                    dimensions: &named_dims_for_pack,
                    spaces: &all_named_spaces,
                };
                let mut pages = chunks::MergePages::default();
                let mut entries = merge::ordered(&working_segs, split_idx, &wal_upserts, &runs)?;
                let mut pending = None;
                let mut emitted = 0;
                loop {
                    let mut chunk = chunks::Chunk::new(&all_named_spaces, &mut spill_res, spill_est);
                    if let Some(row) = pending.take() {
                        chunk.push(row, limits)?;
                    }
                    for item in entries.by_ref() {
                        let (id, slot) = item?;
                        let Some(doc) = source.live(&id, slot, Some(&mut pages))? else {
                            continue;
                        };
                        let row = vectors.row(
                            doc,
                            slot,
                            &seg_vec_readers,
                            &seg_named_vec_readers,
                        )?;
                        pending = chunk.push(row, limits)?;
                        if pending.is_some() {
                            break;
                        }
                    }
                    let final_output = pending.is_none();
                    pages.before_build(final_output);
                    let chunks::Chunk {
                        docs: rows,
                        primary: suffix_vec_sources,
                        named: suffix_named_vec_sources,
                        lookahead,
                        ..
                    } = chunk;
                    let doc_count = rows.len();
                    emitted += doc_count;
                    let seg_id_clone = Ulid::new().to_string();
                    let stage = Arc::new(ScopedBuildDir::create(&build_cache)?);
                    let disk_budget=|fallback_bytes| {
                        let stage=stage.clone();
                        crate::index::spi::BuildDiskBudget {reserve:Arc::new(move |n|stage.extend(n)),fallback_bytes}
                    };
                    let scratch_path = &stage.path;
                    let kcol_out = scratch_path.join("docs.kcol");
                    let edges_out = scratch_path.join(EDGES_KCOL_FILE);
                    let docs_vec_out = scratch_path.join("docs_vec.bin");
                    let ft_out = scratch_path.join("ft_build.idx");
                    let vec_out = scratch_path.join("vec_build.idx");
                    let kseg_out = packed_dir.path.join(format!("{seg_id_clone}.kseg"));

                    // 7a. Stream primary `docs_vec.bin` AND each named space `docs_vec.{space}.bin`
                    //     (`256 KiB` buffer) directly from segment file readers & WAL spills, then drop immediately!
                    let mut vec_slots: Vec<i32> = Vec::with_capacity(doc_count);
                    let mut vec_slot_to_doc_idx: Vec<u32> = Vec::new();
                    for (doc_idx, src) in suffix_vec_sources.iter().enumerate() {
                        if matches!(src, VectorSource::None) {
                            vec_slots.push(-1);
                        } else {
                            vec_slots.push(vec_slot_to_doc_idx.len() as i32);
                            vec_slot_to_doc_idx.push(doc_idx as u32);
                        }
                    }
                    let vector_count = vec_slot_to_doc_idx.len();
                    let dim = inferred_dim.unwrap_or(0);
                    let has_vec_bin = if vector_count > 0 && dim > 0 {
                        stage.kdvc(doc_count, vector_count, dim)?;
                        let row_bytes = dim.saturating_mul(4);
                        let mut wal_spill_file = match &wal_spill_path {
                            Some(p) => Some(File::open(p)?),
                            None => None,
                        };
                        let stream = suffix_vec_sources.iter().filter_map(|src| match *src {
                            VectorSource::None => None,
                            VectorSource::SegmentSlot { seg_idx, doc_idx } => {
                                let mut buf = vec![0u8; row_bytes];
                                let res = match seg_vec_readers.get_mut(&seg_idx) {
                                    Some(reader) => reader
                                        .read_raw_vector_bytes(doc_idx, &mut buf)
                                        .map(|()| Cow::Owned(buf)),
                                    None => Err(KallimaError::CorruptArtifact(format!(
                                        "missing docs_vec reader for segment index {seg_idx}"
                                    ))),
                                };
                                Some(res)
                            }
                            VectorSource::SpillOffset {
                                offset,
                                dim: src_dim,
                            } => {
                                if src_dim != dim {
                                    return Some(Err(KallimaError::DimensionMismatch {
                                        expected: dim,
                                        actual: src_dim,
                                    }));
                                }
                                let mut buf = vec![0u8; row_bytes];
                                let res = match wal_spill_file.as_mut() {
                                    Some(f) => f
                                        .seek(SeekFrom::Start(offset))
                                        .and_then(|_| f.read_exact(&mut buf))
                                        .map(|()| Cow::Owned(buf))
                                        .map_err(KallimaError::Io),
                                    None => Err(KallimaError::CorruptArtifact(
                                        "missing wal_vecs.bin spill file".into(),
                                    )),
                                };
                                Some(res)
                            }
                        });
                        let wrote =
                            write_docs_vec_bin_streaming(doc_count, dim, &vec_slots, stream, &docs_vec_out)?;
                        drop(wal_spill_file);
                        wrote
                    } else {
                        false
                    };
                    drop(suffix_vec_sources);
                    drop(vec_slots);

                    struct StagedNamedSpace {
                        space: String,
                        vector_count: usize,
                        dim: usize,
                        slot_to_doc_idx: Vec<u32>,
                        docs_vec_path: PathBuf,
                        vec_idx_path: PathBuf,
                    }
                    let mut staged_named: Vec<StagedNamedSpace> = Vec::new();
                    for (space, sources) in suffix_named_vec_sources {
                        let mut sp_slots: Vec<i32> = Vec::with_capacity(doc_count);
                        let mut sp_slot_to_doc: Vec<u32> = Vec::new();
                        for (doc_idx, src) in sources.iter().enumerate() {
                            if matches!(src, VectorSource::None) {
                                sp_slots.push(-1);
                            } else {
                                sp_slots.push(sp_slot_to_doc.len() as i32);
                                sp_slot_to_doc.push(doc_idx as u32);
                            }
                        }
                        let sp_vec_count = sp_slot_to_doc.len();
                        let sp_dim = named_dims_for_pack.get(&space).copied().unwrap_or(0);
                        if sp_vec_count > 0 && sp_dim > 0 {
                            stage.kdvc(doc_count, sp_vec_count, sp_dim)?;
                            let row_bytes = sp_dim.saturating_mul(4);
                            let sp_docs_vec_out = scratch_path.join(named_docs_vec_file(&space));
                            let sp_vec_idx_out = scratch_path.join(named_vec_artifact_file(&space));
                            let mut sp_spill_file = match wal_named_spill_paths.get(&space) {
                                Some(p) => Some(File::open(p)?),
                                None => None,
                            };
                            let stream = sources.iter().filter_map(|src| match *src {
                                VectorSource::None => None,
                                VectorSource::SegmentSlot { seg_idx, doc_idx } => {
                                    let mut buf = vec![0u8; row_bytes];
                                    let res = match seg_named_vec_readers.get_mut(&(seg_idx, space.clone())) {
                                        Some(reader) => reader
                                            .read_raw_vector_bytes(doc_idx, &mut buf)
                                            .map(|()| Cow::Owned(buf)),
                                        None => Err(KallimaError::CorruptArtifact(format!(
                                            "missing docs_vec.{space}.bin reader for segment index {seg_idx}"
                                        ))),
                                    };
                                    Some(res)
                                }
                                VectorSource::SpillOffset {
                                    offset,
                                    dim: src_dim,
                                } => {
                                    if src_dim != sp_dim {
                                        return Some(Err(KallimaError::DimensionMismatch {
                                            expected: sp_dim,
                                            actual: src_dim,
                                        }));
                                    }
                                    let mut buf = vec![0u8; row_bytes];
                                    let res = match sp_spill_file.as_mut() {
                                        Some(f) => f
                                            .seek(SeekFrom::Start(offset))
                                            .and_then(|_| f.read_exact(&mut buf))
                                            .map(|()| Cow::Owned(buf))
                                            .map_err(KallimaError::Io),
                                        None => Err(KallimaError::CorruptArtifact(format!(
                                            "missing wal_vecs.{space}.bin spill file"
                                        ))),
                                    };
                                    Some(res)
                                }
                            });
                            let wrote = write_docs_vec_bin_streaming(
                                doc_count,
                                sp_dim,
                                &sp_slots,
                                stream,
                                &sp_docs_vec_out,
                            )?;
                            drop(sp_spill_file);
                            if wrote {
                                staged_named.push(StagedNamedSpace {
                                    space,
                                    vector_count: sp_vec_count,
                                    dim: sp_dim,
                                    slot_to_doc_idx: sp_slot_to_doc,
                                    docs_vec_path: sp_docs_vec_out,
                                    vec_idx_path: sp_vec_idx_out,
                                });
                            }
                        }
                    }
                    // 7b. Write columnar `docs.kcol`, IMMEDIATELY drop `rows` + trim
                    //     heap, and open zero-heap `KcolReader::open_sequential(&kcol_out)` so
                    //     NEITHER `ft.idx` NOR `vec*.idx` overlaps with `Vec<Document>` in RAM!
                    let ft_allowance = stage.ft_budget(&rows);
                    let ids = rows.iter().map(|d| d.id.len() as u64).sum::<u64>();
                    write_kcol_metered(&rows, &kcol_out, Some(&catalog_for_pack), |n| stage.extend(n))?;
                    stage.checkpoint()?;
                    drop(rows);
                    // Only reverse slot maps and the next input survive into the writers.
                    let retained = staged_named.iter().map(|sp| sp.slot_to_doc_idx.capacity())
                        .sum::<usize>() + vec_slot_to_doc_idx.capacity();
                    spill_res.resize(spill_est + lookahead + (retained * size_of::<u32>()) as u64)?;
                    maybe_trim_heap();

                    let kcol_seq = KcolReader::open_accounted(
                        &kcol_out, false, None, &kcol_memory, MemoryPoolKind::CompactionSpill,
                    )?;
                    let summary = if scalar_segment_pruning {
                        kcol_seq.scalar_summary(&seg_id_clone)
                    } else {
                        None
                    };
                    let ft_path_opt = if doc_count > 0 {
                        let mut ft_iter = kcol_seq.index_documents(doc_count, &catalog_for_pack)?;
                        ft_backend.build_streaming_with_disk_budget(
                            doc_count,
                            &mut ft_iter,
                            &ft_out,
                            &budget,
                            &tok_id,
                            disk_budget(ft_allowance),
                        )?;
                        drop(ft_iter);
                        stage.checkpoint()?;
                        maybe_trim_heap();
                        Some(ft_out.as_path())
                    } else {
                        None
                    };

                    // 7c. Stream-build primary `vec.idx` and each named space `vec.{space}.idx`
                    //     straight from staged `docs_vec*.bin` reusing zero-heap `kcol_seq`.
                    let summaries = chunks::Summaries::new(&kcol_seq, &catalog_for_pack);
                    let vec_path_opt = if has_vec_bin {
                        let docs_vec_ref = docs_vec_out.as_path();
                        let slot_to_doc_ref = vec_slot_to_doc_idx.as_slice();
                        let id_lookup =
                            |slot_idx: usize| -> &str { kcol_seq.doc_id(slot_to_doc_ref[slot_idx]) };
                        let stream_factory =
                            || -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + '_>> {
                                Ok(Box::new(StreamingDocsVecReader::open_with_id_lookup(
                                    docs_vec_ref,
                                    vector_count,
                                    &id_lookup,
                                )?))
                            };
                        let summary_for_slot = |slot: usize| summaries.read(slot_to_doc_ref[slot]);
                        let disk=disk_budget(ScopedBuildDir::vector_budget(docs_vec_ref,vector_count,ids)?);
                        vec_backend.build_streaming_with_disk_budget(
                            vector_count,
                            dim,
                            metric,
                            &vec_out,
                            &budget,
                            &stream_factory,
                            Some(&summary_for_slot),
                            disk,
                        )?;
                        summaries.check()?;
                        stage.checkpoint()?;
                        Some(vec_out.as_path())
                    } else {
                        None
                    };
                    // Capture the trained leaf count before removing the staging
                    // file. Hierarchical training need not keep its target count.
                    let vector_nlist = match vec_path_opt {
                        Some(path) => crate::index::vector::artifact_nlist(&vec_id, path)?,
                        None if vec_id.starts_with("ivf-") => Some(0),
                        None => None,
                    };
                    drop(vec_slot_to_doc_idx);

                    let mut named_spaces_meta: BTreeMap<String, NamedVectorSpaceMeta> = BTreeMap::new();
                    let mut named_vec_artifacts: BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)> =
                        BTreeMap::new();
                    for sp in &staged_named {
                        let dv_ref = sp.docs_vec_path.as_path();
                        let slot_to_doc_ref = sp.slot_to_doc_idx.as_slice();
                        let id_lookup =
                            |slot_idx: usize| -> &str { kcol_seq.doc_id(slot_to_doc_ref[slot_idx]) };
                        let sp_vc = sp.vector_count;
                        let stream_factory =
                            || -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + '_>> {
                                Ok(Box::new(StreamingDocsVecReader::open_with_id_lookup(
                                    dv_ref, sp_vc, &id_lookup,
                                )?))
                            };
                        let summary_for_slot = |slot: usize| summaries.read(slot_to_doc_ref[slot]);
                        let disk=disk_budget(ScopedBuildDir::vector_budget(dv_ref,sp.vector_count,ids)?);
                        vec_backend.build_streaming_with_disk_budget(
                            sp.vector_count,
                            sp.dim,
                            metric,
                            &sp.vec_idx_path,
                            &budget,
                            &stream_factory,
                            Some(&summary_for_slot),
                            disk,
                        )?;
                        summaries.check()?;
                        stage.checkpoint()?;
                        named_spaces_meta.insert(
                            sp.space.clone(),
                            NamedVectorSpaceMeta {
                                vector_count: sp.vector_count,
                                vector_dim: sp.dim,
                            },
                        );
                        named_vec_artifacts.insert(
                            sp.space.clone(),
                            (
                                Some(sp.vec_idx_path.clone()),
                                Some(sp.docs_vec_path.clone()),
                            ),
                        );
                        maybe_trim_heap();
                    }
                    drop(kcol_seq);
                    maybe_trim_heap();

                    // 7d. Write optional `edges.kcol` (`KEDG v1`) ONLY when edges or tombstones exist (0 B otherwise).
                    let edge_count = if final_output {
                        merged_edges_vec.len()
                    } else {
                        0
                    };
                    let edges_path_opt = if has_new_edges && final_output {
                        write_edges_kcol_metered(
                            &merged_edges_vec, &merged_edge_tombstones_vec, &edges_out,
                            |n| stage.extend(n),
                        )?;
                        Some(edges_out.as_path())
                    } else {
                        None
                    };

                    let meta = SegmentMeta {
                        schema_version: KSEG_SCHEMA_VERSION,
                        seg_id: seg_id_clone.clone(),
                        fulltext_engine: ft_id.clone(),
                        vector_engine: vec_id.clone(),
                        tokenizer_id: tok_id.clone(),
                        doc_count,
                        vector_count,
                        vector_dim: inferred_dim,
                        distance_metric: metric,
                        wal_seq: target_wal_seq,
                        built_at_ms: now_ms,
                        named_vector_spaces: named_spaces_meta,
                        edge_count,
                    };

                    // 7e. Stream all staged files into `bundle.kseg` (`64 KiB` constant buffer).
                    stage.checkpoint()?;
                    let packed = pack_staged_segment(
                        &meta,
                        &kcol_out,
                        edges_path_opt,
                        ft_path_opt,
                        vec_path_opt,
                        has_vec_bin.then_some(docs_vec_out.as_path()),
                        &named_vec_artifacts,
                        &kseg_out,
                        |n| packed_dir.extend(n),
                    )?;

                    let allowance = ScopedBuildDir::finish_bundle(&kseg_out, packed.size_bytes)?;
                    drop(stage);
                    maybe_trim_heap();

                    outputs.push((seg_id_clone, kseg_out, packed, doc_count, vector_nlist, summary, allowance));
                    if final_output {
                        break;
                    }
                }
                if emitted != live_rows {
                    return Err(KallimaError::CorruptArtifact(
                        "ordered merge count changed".into(),
                    ));
                }
                drop(entries);
                drop(pending);
                Ok((outputs, working_segs))
            }).await;
            pending_build.0 = None;
            built?
        };

        drop(scratch_dir);

        struct WorkingSegPlan {
            seg_ref: SegmentRef,
            orig_del: DeletionBitmap,
            working_del: DeletionBitmap,
        }
        let seg_plans: Vec<WorkingSegPlan> = working_segs
            .into_iter()
            .map(|w| WorkingSegPlan {
                seg_ref: w.seg_ref,
                orig_del: w.orig_del,
                working_del: w.working_del,
            })
            .collect();

        // 8. Upload updated prefix `.del` bitmaps and stream-upload new suffix `.kseg` BEFORE Manifest CAS!
        //    Track every uploaded relative key so failed uploads or CAS conflicts clean up 100%.
        let mut uploaded_keys = Vec::new();
        let mut staged_del_caches: Vec<(String, u64, Bytes)> = Vec::new();
        let mut next_segments: Vec<SegmentRef> = Vec::with_capacity(split_idx + 1);
        let mut written_bytes: u64 = 0;
        let mut updated_del_bitmaps: usize = 0;

        let upload_res: Result<Vec<(SegmentRef, PathBuf, u64)>> = async {
            for j in 0..split_idx {
                let w = &seg_plans[j];
                if rem_live[j] == 0 {
                    // Entire prefix segment is now dead (and verified to have no edges): drop & GC!
                    schedule_gc(StorageClient::segment_rel_key(ns, &w.seg_ref.seg_id));
                    if w.seg_ref.del_gen > 0 {
                        schedule_gc(StorageClient::del_bitmap_rel_key(
                            ns,
                            &w.seg_ref.seg_id,
                            w.seg_ref.del_gen,
                        ));
                    }
                    continue;
                }

                if w.working_del.len() > w.orig_del.len() {
                    // The usual identifier is tied to this publishing epoch. On
                    // collision, never consume a future epoch's slot: a delayed
                    // sweep or losing compactor can still be deleting that path.
                    // A branch can inherit a bitmap number above its reset epoch.
                    // Keep such a lineage out of the low, epoch-derived slots.
                    let fresh_id =
                        || (1 << 62) | (u128::from(Ulid::new()) as u64 & ((1 << 62) - 1));
                    let mut new_del_gen = if base_manifest.epoch > w.seg_ref.del_gen {
                        base_manifest.epoch
                    } else {
                        fresh_id()
                    };
                    let del_bytes = w.working_del.encode();
                    let key = loop {
                        let key =
                            self.storage
                                .del_bitmap_key(&physical, &w.seg_ref.seg_id, new_del_gen);
                        match self.storage.put_create(&key, del_bytes.clone()).await {
                            Ok(_) => break key,
                            // Other compactors and interrupted uploads can also own a generation.
                            Err(KallimaError::AlreadyExists(_)) => {
                                new_del_gen = fresh_id();
                            }
                            Err(e) => return Err(e),
                        }
                    };
                    uploaded_keys.push(key);
                    written_bytes += del_bytes.len() as u64;
                    updated_del_bitmaps += 1;
                    staged_del_caches.push((w.seg_ref.seg_id.clone(), new_del_gen, del_bytes));

                    if w.seg_ref.del_gen > 0 {
                        schedule_gc(StorageClient::del_bitmap_rel_key(
                            ns,
                            &w.seg_ref.seg_id,
                            w.seg_ref.del_gen,
                        ));
                    }

                    let mut updated_ref = w.seg_ref.clone();
                    updated_ref.del_gen = new_del_gen;
                    updated_ref.deleted_count = w.working_del.len();
                    next_segments.push(updated_ref);
                } else {
                    next_segments.push(w.seg_ref.clone());
                }
            }

            // Schedule merged suffix segments (`split_idx..k`) and their old `.del` sidecars for GC.
            for seg in &seg_plans[split_idx..k] {
                let old_seg = &seg.seg_ref;
                schedule_gc(StorageClient::segment_rel_key(ns, &old_seg.seg_id));
                if old_seg.del_gen > 0 {
                    schedule_gc(StorageClient::del_bitmap_rel_key(
                        ns,
                        &old_seg.seg_id,
                        old_seg.del_gen,
                    ));
                }
            }

            let mut staged = Vec::with_capacity(build_results.len());
            for (new_seg_id, kseg_path, packed, count, vector_nlist, scalar_summary, allowance) in
                build_results
            {
                let seg_key = self.storage.segment_key(&physical, &new_seg_id);
                self.storage.put_create_file(&seg_key, &kseg_path).await?;
                uploaded_keys.push(seg_key);
                written_bytes += packed.size_bytes;

                let sref = SegmentRef {
                    seg_id: new_seg_id.clone(),
                    fulltext_engine: self.ft_engine_id.clone(),
                    vector_engine: self.vec_engine_id.clone(),
                    tokenizer_id: self.tokenizer_id.clone(),
                    size_bytes: packed.size_bytes,
                    docs_tail_bytes: packed.docs_tail_bytes,
                    vector_nlist,
                    scalar_summary,
                    doc_count: count,
                    level: new_seg_level,
                    del_gen: 0,
                    deleted_count: 0,
                };
                next_segments.push(sref.clone());
                staged.push((sref, kseg_path, allowance));
            }
            Ok(staged)
        }
        .await;

        let new_kseg_pairs = match upload_res {
            Ok(pair) => pair,
            Err(e) => {
                for key in &uploaded_keys {
                    let _ = self.storage.delete_key(key).await;
                }
                return Err(e);
            }
        };

        for &seq in &uncompacted_seqs {
            schedule_gc(StorageClient::wal_rel_key(ns, seq));
        }
        if listing.latest_manifest_epoch.is_some() {
            schedule_gc(StorageClient::manifest_epoch_rel_key(
                ns,
                base_manifest.epoch,
            ));
        }

        let mut next_setsum = base_manifest.compacted_setsum;
        next_setsum.insert(delta_setsum);

        let live_keys = manifest_segment_rel_keys(ns, &next_segments);
        next_pending_gc.retain(|g| !live_keys.contains(&g.rel_key));

        let next_manifest = Manifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            namespace_id: ns.to_string(),
            generation: listing.generation.clone(),
            epoch: new_epoch,
            compacted_wal_seq: target_wal_seq,
            segments: next_segments,
            active_segment: None,
            vector_dim: inferred_dim,
            named_vector_dims: inferred_named_dims,
            distance_metric: metric,
            compacted_setsum: next_setsum,
            pending_gc: next_pending_gc,
            quota: base_manifest.quota.clone(),
            retention_ms: base_manifest.retention_ms,
            pinned_snapshots: active_pins,
            schema: base_manifest.schema.clone(),
            column_catalog: next_catalog,
            recent_idempotency_keys: next_idempotency_keys,
            created_at_ms: base_manifest.created_at_ms,
            updated_at_ms: now_ms,
        };

        // 9. Atomic CAS commit of `manifests/{new_epoch:012}.json`!
        match commit_from_validated_base(&self.storage, ns, &next_manifest, base_manifest.epoch)
            .await
        {
            Ok(_) => {}
            Err(KallimaError::PreconditionFailed(msg)) => {
                self.compaction_conflicts.fetch_add(1, Ordering::Relaxed);
                for key in &uploaded_keys {
                    let _ = self.storage.delete_key(key).await;
                }
                return Err(KallimaError::PreconditionFailed(msg));
            }
            Err(
                e @ KallimaError::ResourceExhausted {
                    pool: "inflight_io",
                    ..
                },
            ) => {
                // No manifest PUT was dispatched. These new artifacts are safe to discard.
                for key in &uploaded_keys {
                    let _ = self.storage.delete_key(key).await;
                }
                return Err(e);
            }
            // Unknown commit outcome: retain artifacts until a reachability sweep can prove
            // they are orphaned. The manifest may have been committed despite a transport error.
            Err(e) => return Err(e),
        }

        drop(seg_plans);

        // 10. Execute due GC deletions ONLY after new Manifest epoch is durably committed,
        //     and NEVER delete anything reachable from active pinned snapshots or `next_manifest`!
        let gc_deleted = self
            .delete_retired(
                ns,
                &next_manifest,
                &due_gc_keys,
                &pinned_protected,
                &live_keys,
            )
            .await;

        // 11. Warm-cache new `.del` bitmaps and stream-unpack `.kseg` locally (constant 64 KiB buf)
        //     via `RuntimeExecutor::spawn_bg_cpu`, refresh Hot handle, and prune obsolete local dirs.
        let local_refresh_res: Result<()> = async {
            for (seg_id, del_gen, del_bytes) in &staged_del_caches {
                self.cache
                    .cache_del_bitmap_bytes(&physical, seg_id, *del_gen, del_bytes)?;
            }
            for (sref, kseg_path, allowance) in &new_kseg_pairs {
                let seg_dir = self.cache.seg_cache_dir(&physical, &sref.seg_id);
                if seg_dir.try_exists()? {
                    continue;
                }
                // A warm copy is optional. Never turn pressure after durable CAS
                // into another mandatory copy of the newly published segment.
                let fill = match self.cache.reserve_disk(&seg_dir, *allowance) {
                    Ok(permit) => permit,
                    Err(KallimaError::ResourceExhausted { .. }) => continue,
                    Err(e) => return Err(e),
                };
                let storage = self.storage.clone();
                let kp = kseg_path.clone();
                let admitted = *allowance;
                // The waiter can disappear after commit while the worker still needs the file.
                let refresh_guards = (bundles.clone(), permit.clone());
                self.executor
                    .spawn_bg_cpu(move || {
                        let _guards = refresh_guards;
                        fill.install(&storage, |stage| {
                            KsegUnpackPlan::new(File::open(&kp)?, admitted)?
                                .unpack_atomic(stage)
                                .map(drop)
                        })
                    })
                    .await?;
            }
            drop(bundles);

            if let Some(handle) = self
                .cache
                .peek_hot(ns)
                .filter(|h| h.generation == listing.generation)
            {
                let _wguard = handle.write_lock.lock().await;
                self.cache.refresh_while_write_locked(&handle).await?;
            }
            Ok(())
        }
        .await;
        // Manifest is already durably committed on OSS, so commit `hot_access_guard` unconditionally
        // after local refresh (whether refresh succeeded or errored) to prevent any double-count.
        if let Some(guard) = hot_access_guard {
            guard.commit();
        }
        local_refresh_res?;
        self.cache
            .prune_local_old_segments(&physical, &next_manifest.segments);
        maybe_trim_heap();

        self.compactions_completed.fetch_add(1, Ordering::Relaxed);
        self.ttl_purged_total
            .fetch_add(ttl_purged_docs as u64, Ordering::Relaxed);

        Ok(CompactionReport {
            performed: true,
            new_epoch,
            compacted_wal_seq: target_wal_seq,
            live_docs: next_manifest.total_live_docs(),
            ttl_purged_docs,
            gc_deleted_objects: gc_deleted,
            segment_size_bytes: next_manifest.total_segment_bytes(),
            written_bytes,
            segments_before,
            segments_after: next_manifest.segments.len(),
            merged_segments,
            updated_del_bitmaps,
        })
    }

    /// Bind every deletion to the committed incarnation, even if the physical
    /// DELETE is delayed until after another client recreates this namespace.
    async fn delete_retired(
        &self,
        ns: &str,
        committed: &Manifest,
        due: &[String],
        pinned: &HashSet<String>,
        live: &HashSet<String>,
    ) -> usize {
        let prefix = format!("ns/{ns}/");
        let physical = generation_ns(ns, committed.generation.as_deref());
        let mut deleted = 0;
        for key in due {
            let Some(name) = key.strip_prefix(&prefix) else {
                continue;
            };
            if live.contains(key)
                || pinned.contains(key)
                || !sweepable_artifact(name, committed.epoch, committed.compacted_wal_seq)
            {
                continue;
            }
            let path = self.storage.key(&format!("ns/{physical}/{name}"));
            if self.storage.delete_key(&path).await.is_ok() {
                deleted += 1;
            }
        }
        deleted
    }

    /// Reclaims unreachable crash-orphaned `.kseg` / `.del` / `.wal` / `.json` objects in `ns`
    /// older than `min_age_ms`.
    ///
    /// A nonempty sweep competes for the next immutable manifest slot with any writer
    /// staging an upload. Only the winner may act on its reachability calculation.
    /// A losing compactor must rebuild from the surviving WAL and live segments.
    pub async fn sweep_namespace_orphans(
        &self,
        ns: &str,
        min_age_ms: i64,
    ) -> Result<OrphanSweepReport> {
        let plan = with_io_priority(
            IoPriority::Background,
            self.plan_or_sweep_namespace_orphans_inner(ns, min_age_ms, false),
        )
        .await?;
        Ok(OrphanSweepReport {
            namespaces_scanned: plan.namespaces_scanned,
            orphan_objects_deleted: plan.orphan_objects.len(),
            orphan_bytes_reclaimed: plan.orphan_bytes_reclaimable,
        })
    }

    /// Strictly read-only `--dry-run` orphan sweep planner: computes the exact list of unreachable
    /// objects older than `min_age_ms` using the identical reachability proof as
    /// [`Compactor::sweep_namespace_orphans`] without deleting any object.
    pub async fn plan_namespace_orphans(
        &self,
        ns: &str,
        min_age_ms: i64,
    ) -> Result<OrphanSweepPlan> {
        with_io_priority(
            IoPriority::Background,
            self.plan_or_sweep_namespace_orphans_inner(ns, min_age_ms, true),
        )
        .await
    }

    async fn plan_or_sweep_namespace_orphans_inner(
        &self,
        ns: &str,
        min_age_ms: i64,
        dry_run: bool,
    ) -> Result<OrphanSweepPlan> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| KallimaError::Storage("compactor semaphore closed".into()))?;

        let crate::storage::NamespaceInventory {
            objects,
            retired,
            head: listing,
        } = self.storage.list_generation_objects(ns).await?;
        // Never create a visible namespace solely to collect stray files.
        let empty = listing.latest_manifest_epoch.is_none() && listing.wal_seqs.is_empty();
        if listing.has_tombstone || (empty && retired.is_empty()) {
            return Ok(OrphanSweepPlan {
                namespaces_scanned: 1,
                dry_run,
                ..Default::default()
            });
        }

        let now_ms = self.clock.now_ms();
        let ref_now_ms = SystemClock.now_ms().max(now_ms);
        let latest = if let Some(epoch) = listing.latest_manifest_epoch {
            load_protected_manifest(&self.storage, ns, epoch, listing.generation.as_deref()).await?
        } else {
            // WAL-only namespaces use the same initial epoch as the first compaction.
            let mut initial = Manifest::new_empty(ns, now_ms);
            initial.generation = listing.generation;
            initial
        };
        let mut reachable = protected_keys(&self.storage, ns, &latest, now_ms).await?;
        let mut min_compacted_wal = latest.compacted_wal_seq;
        let prefix = format!("ns/{ns}/");
        for item in &latest.pending_gc {
            if let Some(epoch) = item.rel_key.strip_prefix(&prefix).and_then(manifest_number) {
                let grace =
                    load_protected_manifest(&self.storage, ns, epoch, latest.generation.as_deref())
                        .await?;
                min_compacted_wal = min_compacted_wal.min(grace.compacted_wal_seq);
                reachable.extend(manifest_segment_rel_keys(ns, &grace.segments));
                reachable.extend(grace.pending_gc.into_iter().map(|g| g.rel_key));
            }
        }

        let mut candidates = Vec::new();
        let mut paths = Vec::new();
        let mut reclaimable = 0u64;

        let mut needs_barrier = false;
        for (obj, old) in objects
            .iter()
            .map(|o| (o, false))
            .chain(retired.iter().map(|o| (o, true)))
        {
            let Some(name) = obj.rel_key.strip_prefix(&prefix) else {
                continue;
            };
            if !old
                && (empty
                    || reachable.contains(&obj.rel_key)
                    || !sweepable_artifact(name, latest.epoch, min_compacted_wal))
            {
                continue;
            }
            let age_ms = ref_now_ms.saturating_sub(obj.last_modified_ms);
            let age_ok = min_age_ms <= 0 || age_ms >= min_age_ms;
            if !age_ok {
                continue;
            }
            needs_barrier |= !old;
            paths.push(&obj.location);
            reclaimable = reclaimable.saturating_add(obj.size_bytes);
            candidates.push(OrphanCandidate {
                rel_key: obj.rel_key.clone(),
                size_bytes: obj.size_bytes,
                last_modified_ms: obj.last_modified_ms,
                age_ms,
            });
        }
        if !dry_run && needs_barrier {
            let mut barrier = latest;
            let prev = barrier.epoch;
            barrier.epoch = prev.checked_add(1).ok_or_else(|| {
                KallimaError::CorruptArtifact(format!("manifest epoch overflow for {ns}"))
            })?;
            barrier.schema_version = MANIFEST_SCHEMA_VERSION;
            barrier.updated_at_ms = now_ms;
            if listing.latest_manifest_epoch.is_some() {
                let grace_ms = i64::try_from(self.cfg.gc_grace_period_secs.saturating_mul(1000))
                    .unwrap_or(i64::MAX)
                    .max(barrier.retention_ms.unwrap_or(0));
                barrier.pending_gc.push(PendingGcObject {
                    rel_key: StorageClient::manifest_epoch_rel_key(ns, prev),
                    delete_after_ms: now_ms.saturating_add(grace_ms),
                });
            }
            // A conflicting or ambiguous CAS must leave all candidate objects untouched.
            // Use the physical locations from the original generation even after a recreate.
            commit_from_validated_base(&self.storage, ns, &barrier, prev).await?;
        }
        if !dry_run {
            for path in paths {
                self.storage.delete_key(path).await?;
            }
        }
        candidates.sort_by(|a, b| a.rel_key.cmp(&b.rel_key));

        Ok(OrphanSweepPlan {
            namespaces_scanned: 1,
            dry_run,
            orphan_objects: candidates,
            orphan_bytes_reclaimable: reclaimable,
        })
    }
}

fn manifest_number(name: &str) -> Option<u64> {
    name.strip_prefix("manifests/")?
        .strip_suffix(".json")?
        .parse()
        .ok()
}

/// A future object type or control file is never an orphan by default.
fn sweepable_artifact(name: &str, head_epoch: u64, compacted_wal: u64) -> bool {
    if let Some(epoch) = manifest_number(name) {
        return epoch < head_epoch && name == format!("manifests/{epoch:012}.json");
    }
    if let Some(seq) = name
        .strip_prefix("wal/")
        .and_then(|file| file.strip_suffix(".wal"))
        .and_then(|stem| stem.parse::<u64>().ok())
    {
        return seq > 0 && seq <= compacted_wal && name == format!("wal/{seq:012}.wal");
    }
    let Some(file) = name.strip_prefix("segments/").filter(|s| !s.contains('/')) else {
        return false;
    };
    if let Some(id) = file.strip_suffix(".kseg") {
        return !id.is_empty();
    }
    let Some((id, generation)) = file.strip_suffix(".del").and_then(|s| s.rsplit_once('.')) else {
        return false;
    };
    !id.is_empty()
        && generation
            .parse::<u64>()
            .is_ok_and(|n| n > 0 && generation == format!("{n:06}"))
}

/// Collects relative storage keys for every `.kseg` and active `.del` bitmap in `segments`.
pub(crate) fn manifest_segment_rel_keys(ns: &str, segments: &[SegmentRef]) -> HashSet<String> {
    let mut keys = HashSet::with_capacity(segments.len() * 2);
    for s in segments {
        keys.insert(StorageClient::segment_rel_key(ns, &s.seg_id));
        if s.del_gen > 0 {
            keys.insert(StorageClient::del_bitmap_rel_key(ns, &s.seg_id, s.del_gen));
        }
    }
    keys
}

/// Even a single transient 404 invalidates the proof needed to reclaim objects.
async fn load_protected_manifest(
    storage: &StorageClient,
    ns: &str,
    epoch: u64,
    generation: Option<&str>,
) -> Result<Manifest> {
    load_manifest_epoch_in(storage, ns, epoch, generation)
        .await?
        .ok_or_else(|| {
            KallimaError::CorruptArtifact(format!("missing protected manifest {epoch} for {ns}"))
        })
}

/// Authoritative roots shared by restore and sweep. Pending objects remain eligible
/// to be made live until a successful GC commit removes them from this set.
async fn protected_keys(
    storage: &StorageClient,
    ns: &str,
    latest: &Manifest,
    now_ms: i64,
) -> Result<HashSet<String>> {
    let (mut keys, _) = collect_pinned_protected_keys(storage, ns, latest, now_ms).await?;
    keys.insert(StorageClient::manifest_epoch_rel_key(ns, latest.epoch));
    keys.extend(manifest_segment_rel_keys(ns, &latest.segments));
    keys.extend(latest.pending_gc.iter().map(|g| g.rel_key.clone()));
    Ok(keys)
}

/// Physical existence alone cannot authorize restore: a GC winner may be about
/// to unlink an object. The caller must commit against this exact latest epoch.
pub(crate) async fn ensure_restore_reachable(
    storage: &StorageClient,
    ns: &str,
    latest: &Manifest,
    target: &Manifest,
    now_ms: i64,
) -> Result<()> {
    let protected = protected_keys(storage, ns, latest, now_ms).await?;
    if latest.generation != target.generation
        || target.namespace_id != ns
        || !protected.contains(&StorageClient::manifest_epoch_rel_key(ns, target.epoch))
        || !manifest_segment_rel_keys(ns, &target.segments).is_subset(&protected)
    {
        return Err(KallimaError::SnapshotExpired(format!(
            "snapshot {} is no longer retained in namespace '{ns}' at epoch {}",
            target.epoch, latest.epoch
        )));
    }
    Ok(())
}

/// Computes the exact reachability proof union across all unexpired `pinned_snapshots` in `manifest`,
/// returning `(protected_rel_keys, active_pinned_snapshots)`.
pub(crate) async fn collect_pinned_protected_keys(
    storage: &StorageClient,
    ns: &str,
    manifest: &Manifest,
    now_ms: i64,
) -> Result<(HashSet<String>, BTreeMap<String, PinnedSnapshot>)> {
    let mut protected = HashSet::new();
    let mut active_pins = BTreeMap::new();
    let mut visited_epochs = HashSet::new();

    for (name, snap) in &manifest.pinned_snapshots {
        if !snap.is_active(now_ms) {
            continue;
        }
        active_pins.insert(name.clone(), snap.clone());
        protected.insert(StorageClient::manifest_epoch_rel_key(ns, snap.epoch));
        if !visited_epochs.insert(snap.epoch) {
            continue;
        }
        if snap.epoch == manifest.epoch {
            protected.extend(manifest_segment_rel_keys(ns, &manifest.segments));
        } else {
            let pinned_m =
                load_protected_manifest(storage, ns, snap.epoch, manifest.generation.as_deref())
                    .await?;
            protected.extend(manifest_segment_rel_keys(ns, &pinned_m.segments));
        }
    }
    Ok((protected, active_pins))
}
