//! Read an immutable v3 prefix without opening a writer or mutating its objects.
use super::*;
mod primary;
pub(super) mod text;
pub(super) mod vector;
use crate::cache::{delta::DeltaOverlay, ActiveSegment, NamespaceCacheManager, SegmentNeeds};
use crate::storage::{
    generation_ns,
    manifest::{Manifest, SegmentRef},
    validate_namespace_id,
};
pub(super) use primary::{lookup_many, scan::BaseScan};
use std::path::PathBuf;

/// A replay must not reuse files from another incarnation, even across processes.
struct Scratch(PathBuf);

impl Scratch {
    fn create() -> Result<Self> {
        let path = std::env::temp_dir().join(format!("kallima-legacy-{}", ulid::Ulid::new()));
        let mut dir = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir.mode(0o700);
        }
        dir.create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn graph_unsupported() -> KallimaError {
    KallimaError::UnsupportedManifest("routed replay cannot preserve v3 graph edges".into())
}

fn check_vector(v: &[f32], dim: usize) -> Result<()> {
    if v.is_empty() || v.len() != dim || !v.iter().all(|x| x.is_finite()) {
        return Err(KallimaError::CorruptArtifact("invalid v3 vector".into()));
    }
    Ok(())
}

/// The manifest knows dimensions only through compaction. A later delete must
/// not release a dimension established by an earlier WAL entry.
pub(super) fn state(source: &Manifest, batches: &[(WalBatch, usize, u32)]) -> Result<WriteState> {
    if source.distance_metric != crate::DistanceMetric::Cosine {
        return Err(KallimaError::UnsupportedManifest(
            "routed search requires cosine distance".into(),
        ));
    }
    let mut state = WriteState {
        namespace: source.namespace_id.clone(),
        quota: source.quota.clone().unwrap_or_default(),
        live: None,
        schema: source.schema.clone(),
        vector_dim: source.vector_dim,
        named_dims: source.named_vector_dims.clone(),
        wal_seq: source.compacted_wal_seq,
        // Compaction retained only (key, new_id), never invent a full receipt.
        legacy_keys: source.recent_idempotency_keys.iter().cloned().collect(),
        keys: BTreeMap::new(),
    };
    for (batch, _, _) in batches {
        advance_state(&mut state, source, batch)?;
    }
    Ok(state)
}

pub(super) fn advance_state(
    state: &mut WriteState,
    source: &Manifest,
    batch: &WalBatch,
) -> Result<()> {
    if state.wal_seq.checked_add(1) != Some(batch.seq) {
        return Err(KallimaError::CorruptArtifact(
            "non-contiguous v3 WAL tail".into(),
        ));
    }
    state.wal_seq = batch.seq;
    for op in &batch.ops {
        let doc = match op {
            WalOp::Upsert { document } => document,
            WalOp::Supersede {
                old_id,
                new_document,
                effective_at_ms,
                idempotency_key,
            } => {
                if let Some(key) = idempotency_key {
                    if state.legacy_keys.contains_key(key) || state.keys.contains_key(key) {
                        return Err(KallimaError::CorruptArtifact(
                            "duplicate v3 supersede key".into(),
                        ));
                    }
                    state.keys.insert(
                        key.clone(),
                        SupersedeResult {
                            namespace: source.namespace_id.clone(),
                            wal_seq: batch.seq,
                            old_id: old_id.clone(),
                            new_id: new_document.id.clone(),
                            effective_at_ms: *effective_at_ms,
                            deduplicated: false,
                        },
                    );
                }
                new_document
            }
            WalOp::Patch { .. } | WalOp::Delete { .. } | WalOp::RecordAccess { .. } => continue,
            WalOp::UpsertEdges { .. } | WalOp::DeleteEdges { .. } => {
                return Err(graph_unsupported())
            }
        };
        if let Some(v) = &doc.vector {
            check_vector(v, *state.vector_dim.get_or_insert(v.len()))?;
        }
        for (space, v) in &doc.named_vectors {
            crate::validate_vector_space_name(space)?;
            check_vector(v, *state.named_dims.entry(space.clone()).or_insert(v.len()))?;
        }
    }
    Ok(())
}

fn check_manifest(source: &Manifest) -> Result<()> {
    validate_namespace_id(&source.namespace_id)?;
    let mut seen = std::collections::BTreeSet::new();
    for reference in &source.segments {
        validate_namespace_id(&reference.seg_id)?;
        if !seen.insert(&reference.seg_id) {
            return Err(KallimaError::CorruptArtifact("duplicate v3 segment".into()));
        }
    }
    Ok(())
}

fn scratch_cache(store: Arc<StorageClient>) -> Result<(Scratch, NamespaceCacheManager)> {
    let scratch = Scratch::create()?;
    let cache = NamespaceCacheManager::new(
        crate::config::CacheConfig {
            dir: scratch.0.clone(),
            idle_unload_secs: 0,
            ..Default::default()
        },
        store,
        Arc::new(crate::index::default_registry()),
        Arc::new(crate::clock::SystemClock),
    )?;
    Ok((scratch, cache))
}

fn check_segment(
    source: &Manifest,
    reference: &SegmentRef,
    seg: &ActiveSegment,
    needs: &SegmentNeeds,
) -> Result<()> {
    let reader = &seg.reader;
    if let Some(kcol) = reader.docs.kcol() {
        kcol.check_replay_layout()?;
    }
    if reader.has_remote_edges {
        return Err(graph_unsupported());
    }
    // A KCOL row cannot carry inline vectors. Index bytes alone cannot
    // reconstruct the original f32 payload of a quantized vector.
    if needs.lossless_vec
        && reader.docs.kcol().is_some()
        && ((reader.has_remote_vec && !reader.has_remote_lossless_vec)
            || !reader
                .remote_named_vec_spaces
                .is_subset(&reader.remote_named_lossless_spaces)
            || reader
                .docs
                .vector_dim()
                .is_some_and(|dim| Some(dim) != source.vector_dim)
            || reader.remote_named_lossless_spaces.iter().any(|space| {
                // Only requested sidecars are local during a routed ANN query.
                // Lazy handles validate their own coarse header and row layout.
                let local = reader.docs.named_vector_dim(space);
                (needs.all_named_lossless
                    || (!needs.lazy_vec_ok && needs.named_vectors.contains(space))
                    || local.is_some())
                    && local != source.named_vector_dims.get(space).copied()
            }))
    {
        return Err(KallimaError::CorruptArtifact(format!(
            "missing or inconsistent v3 lossless vectors in {}",
            reference.seg_id
        )));
    }
    if reader.docs.len() != reference.doc_count
        || seg.del_bitmap.len() != reference.deleted_count
        || seg
            .del_bitmap
            .iter()
            .any(|i| i as usize >= reference.doc_count)
        || !reader.satisfies(needs)
    {
        return Err(KallimaError::CorruptArtifact(format!(
            "incomplete v3 segment {}",
            reference.seg_id
        )));
    }
    Ok(())
}

async fn materialize(
    store: Arc<StorageClient>,
    source: &Manifest,
    delta: &mut DeltaOverlay,
) -> Result<()> {
    check_manifest(source)?;
    let (_scratch, cache) = scratch_cache(store)?;
    let physical = generation_ns(&source.namespace_id, source.generation.as_deref());
    let (segments, _) = cache
        .open_manifest_segments_with(
            &physical,
            &source.segments,
            &[],
            SegmentNeeds::DOCS_AND_LOSSLESS_VEC,
        )
        .await?;
    // Newer unmasked rows shadow older rows even if the newer row has expired.
    // Hydrate eagerly so a corrupt base read can never turn into a skipped patch.
    for (seg, reference) in segments.iter().zip(&source.segments).rev() {
        check_segment(source, reference, seg, &SegmentNeeds::DOCS_AND_LOSSLESS_VEC)?;
        let reader = &seg.reader;
        if let Some(kcol) = reader.docs.kcol() {
            // iter_meta uses a hash index. Replaying in that order would decode
            // a complete compressed text block for every individual document.
            kcol.scan_text(|idx, id, text| {
                if seg.is_idx_deleted(idx) || delta.upserts.contains_key(id) {
                    return Ok(());
                }
                let mut doc = reader
                    .docs
                    .load_doc_projected_with_catalog(
                        id,
                        false,
                        true,
                        true,
                        None,
                        Some(&source.column_catalog),
                    )?
                    .filter(|doc| doc.id == id)
                    .ok_or_else(|| KallimaError::CorruptArtifact("invalid v3 document".into()))?;
                doc.text = text;
                delta.upserts.insert(id.to_owned(), doc);
                Ok(())
            })?;
        } else {
            for (id, meta) in reader.docs.iter_meta() {
                if seg.is_idx_deleted(meta.doc_idx) || delta.upserts.contains_key(id) {
                    continue;
                }
                let doc = reader
                    .docs
                    .load_doc_with_vector_and_catalog(id, true, Some(&source.column_catalog))?
                    .filter(|doc| doc.id == id)
                    .ok_or_else(|| KallimaError::CorruptArtifact("invalid v3 document".into()))?;
                delta.upserts.insert(id.to_owned(), doc);
            }
        }
    }
    delta.estimated_heap_bytes = delta.recompute_heap_bytes();
    Ok(())
}

pub(super) async fn replay(
    store: Arc<StorageClient>,
    source: &Manifest,
    batches: &[(WalBatch, usize, u32)],
) -> Result<BTreeMap<String, Document>> {
    state(source, batches)?;
    let mut delta = DeltaOverlay::new(source.compacted_wal_seq);
    if !source.segments.is_empty() {
        materialize(store, source, &mut delta).await?;
    }
    // All base rows now belong to the overlay. TTL checks for patches use the
    // original batch timestamp. Read visibility is decided later by the snapshot.
    for (batch, len, crc) in batches {
        delta.apply_wal_batch_with_catalog(batch, *len, *crc, &[], Some(&source.column_catalog));
    }
    Ok(delta.upserts.into_iter().collect())
}

impl crate::storage::root_chain::Upgrade {
    /// Read the contiguous legacy prefix during recovery, before the first
    /// routed root exists. Like RoutedWriter::replay, this retains expired rows.
    pub async fn replay_pending(&self) -> Result<BTreeMap<String, Document>> {
        let (store, (source, batches)) = self.pending().await?;
        replay(store, &source, &batches).await
    }
}

/// Legacy references have no persistent primary-key index. Probe newest
/// first and drop each segment's local files and ID table before the next.
async fn base_row(
    store: Arc<StorageClient>,
    source: &Manifest,
    id: &str,
) -> Result<Option<Document>> {
    let physical = generation_ns(&source.namespace_id, source.generation.as_deref());
    let metadata = SegmentNeeds {
        lazy_docs_ok: true,
        ..SegmentNeeds::DOCS_ONLY
    };
    let complete = SegmentNeeds {
        lazy_docs_ok: true,
        ..SegmentNeeds::DOCS_AND_LOSSLESS_VEC
    };
    for reference in source.segments.iter().rev() {
        let (_scratch, cache) = scratch_cache(store.clone())?;
        let refs = std::slice::from_ref(reference);
        let (segments, _) = cache
            .open_manifest_segments_with(&physical, refs, &[], metadata.clone())
            .await?;
        let incomplete = || KallimaError::CorruptArtifact("missing legacy reader".into());
        let segment = segments.first().ok_or_else(incomplete)?;
        check_segment(source, reference, segment, &metadata)?;
        let Some(meta) = segment.reader.docs.get_meta(id) else {
            continue;
        };
        if segment.is_idx_deleted(meta.doc_idx) {
            continue;
        }
        // Hydrate lossless vector sidecars only for the winning segment.
        let (loaded, _) = cache
            .open_manifest_segments_with(&physical, refs, &segments, complete.clone())
            .await?;
        let hit = loaded.first().ok_or_else(incomplete)?;
        check_segment(source, reference, hit, &complete)?;
        let docs = &hit.reader.docs;
        let mut doc = docs
            .load_doc_projected_with_catalog(
                id,
                !docs.is_lazy(),
                true,
                true,
                None,
                Some(&source.column_catalog),
            )?
            .filter(|d| d.id == id)
            .ok_or_else(incomplete)?;
        if docs.is_lazy() {
            doc.text = docs.load_remote_text(meta.doc_idx).await?;
        }
        return Ok(Some(doc));
    }
    Ok(None)
}

/// Older roots with a max_docs quota have no expiry summary. Reconcile
/// duplicate IDs by manifest order and seed only the rows whose v3 patches
/// need an old TTL. Superseding a row changes its validity, not its TTL.
pub(super) async fn collect_expiries(
    store: Arc<StorageClient>,
    source: &Manifest,
    batches: &[(WalBatch, usize, u32)],
    rows: &mut crate::storage::root_chain::ExpiryRows,
) -> Result<()> {
    check_manifest(source)?;
    let patched: std::collections::BTreeSet<_> = batches
        .iter()
        .flat_map(|(b, _, _)| &b.ops)
        .filter_map(|op| match op {
            WalOp::Patch { patch } => Some(patch.id.as_str()),
            _ => None,
        })
        .collect();
    let mut delta = DeltaOverlay::new(source.compacted_wal_seq);
    let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
    let needs = SegmentNeeds {
        lazy_docs_ok: true,
        ..SegmentNeeds::DOCS_ONLY
    };
    for reference in &source.segments {
        let (_scratch, cache) = scratch_cache(store.clone())?;
        let (segments, _) = cache
            .open_manifest_segments_with(&ns, std::slice::from_ref(reference), &[], needs.clone())
            .await?;
        let segment = segments
            .first()
            .ok_or_else(|| KallimaError::CorruptArtifact("missing quota input".into()))?;
        check_segment(source, reference, segment, &needs)?;
        for (id, meta) in segment.reader.docs.iter_meta() {
            if segment.is_idx_deleted(meta.doc_idx) {
                continue;
            }
            rows.put(id, meta.expires_at_ms)?;
            if patched.contains(id) {
                delta.upserts.insert(
                    id.into(),
                    Document {
                        id: id.into(),
                        expires_at_ms: meta.expires_at_ms,
                        ..Default::default()
                    },
                );
            }
        }
    }
    for (batch, size, crc) in batches {
        delta.apply_wal_batch_with_catalog(batch, *size, *crc, &[], Some(&source.column_catalog));
    }
    for id in &delta.deleted_ids {
        rows.delete(id)?;
    }
    for (id, row) in &delta.upserts {
        rows.put(id, row.expires_at_ms)?;
    }
    Ok(())
}
