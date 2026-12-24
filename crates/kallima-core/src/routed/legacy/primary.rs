//! Index the immutable v3 layer before applying any v3 WAL patches. Text
//! remains in KSEG. Only seekable scalar pages carry a covering projection.
mod lengths;
pub(in crate::routed) mod scan;
use super::*;
use crate::storage::{
    kcol::{KcolReader, KCOL_BLOCK_SIZE as BLOCK},
    kseg::DocsFrame,
    root_chain::points::{BodyFilter, Builder, Impacts, Index, Location, Sample, Span},
};
use std::collections::BTreeSet;

fn invalid() -> KallimaError {
    KallimaError::CorruptArtifact("primary index does not match historical row".into())
}

#[derive(Serialize, Deserialize)]
struct Projection {
    segment: String,
    page: usize,
    frame: DocsFrame,
    compressed: bool,
    rows: Vec<Document>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Coverage {
    Primary,
    Lengths,
    Pruning,
    Impacts,
}

impl RoutedWriter {
    /// Stage immutable primary-key indexes. Publish with RootLog::commit.
    /// The proposal belongs to this exact root; after a conflict rebuild it.
    pub async fn prepare_primary_index(&self) -> Result<Proposal> {
        self.prepare_index(Coverage::Primary).await
    }

    /// Stage exact body lengths for the sealed KCOL layer. Compatible KSP2
    /// sources also publish cross-segment summaries (text_pruning_v1)
    /// and eligible frequent-term blocks (text_impacts_v1).
    /// Upgrade all routed readers before committing this feature.
    pub async fn prepare_text_index(&self) -> Result<Proposal> {
        self.prepare_index(Coverage::Impacts).await
    }

    /// Request cross-segment pruning without introducing a new dependency
    /// on impact blocks. Preserve those blocks if already published.
    pub async fn prepare_text_pruning(&self) -> Result<Proposal> {
        self.prepare_index(Coverage::Pruning).await
    }

    /// Request the lengths-only format for older readers or splits without
    /// verifiable tokenizer metadata. Never downgrade a published feature.
    pub async fn prepare_text_lengths(&self) -> Result<Proposal> {
        self.prepare_index(Coverage::Lengths).await
    }

    async fn prepare_index(&self, coverage: Coverage) -> Result<Proposal> {
        let root = self.log.select_read_root(None).await?;
        let text = coverage >= Coverage::Lengths || root.has_text_index();
        let impacts = coverage >= Coverage::Impacts || root.has_text_impacts();
        let mut index = None;
        let mut limit = self.initial.quota.max_storage_bytes;
        if let Some((source, batches)) = self.log.legacy_input(&root).await? {
            limit = state(&source, &batches)?.quota.max_storage_bytes;
            check_manifest(&source)?;
            if !source.segments.is_empty() {
                let prune = root.has_text_pruning()
                    || (coverage >= Coverage::Pruning
                        && cfg!(feature = "ft-tantivy")
                        && source
                            .segments
                            .iter()
                            .all(|r| r.fulltext_engine == "tantivy-split-v2"));
                let mut builder = Builder::new()?;
                let physical = generation_ns(&source.namespace_id, source.generation.as_deref());
                for (i, reference) in source.segments.iter().enumerate() {
                    crate::runtime::check_current_interrupt_now()?;
                    let (_temp, cache) = scratch_cache(self.store.clone())?;
                    let needs = SegmentNeeds {
                        lazy_docs_ok: true,
                        fulltext: prune,
                        lazy_ft_ok: prune,
                        ..SegmentNeeds::DOCS_ONLY
                    };
                    let (segments, _) = cache
                        .open_manifest_segments_with(
                            &physical,
                            std::slice::from_ref(reference),
                            &[],
                            needs.clone(),
                        )
                        .await?;
                    let seg = segments.first().ok_or_else(invalid)?;
                    check_segment(&source, reference, seg, &needs)?;
                    let object = u32::try_from(i).map_err(|_| invalid())?;
                    if text {
                        if prune
                            && !seg.reader.ft_reader.as_ref().is_some_and(|reader| {
                                reader.supports_body_summary(&reference.tokenizer_id)
                            })
                        {
                            return Err(KallimaError::UnsupportedManifest(
                                "body summary requires matching KSP2 tokenizer and raw FAST IDs"
                                    .into(),
                            ));
                        }
                        let mut filter =
                            prune.then(|| BodyFilter::new(reference.doc_count, reference.del_gen));
                        if prune && impacts && i == 0 {
                            builder.impacts =
                                lengths::sample(&self.store, &physical, reference, seg).await?;
                        }
                        let lengths = lengths::collect(
                            &self.store,
                            &physical,
                            reference,
                            seg,
                            filter.as_mut().map(|f| (f, &mut builder.impacts)),
                        )
                        .await?;
                        builder.add_lengths(i, &reference.seg_id, &lengths)?;
                        if let Some(filter) = filter {
                            builder.add_body_filter(i, filter)?;
                        }
                    }
                    add_segment(&mut builder, object, &source, reference, seg)?;
                }
                index = Some(builder.finish(&self.log, &root).await?);
            }
        }
        if text && index.is_none() {
            return Err(KallimaError::PreconditionFailed(
                "no sealed KCOL segments for text indexing".into(),
            ));
        }
        if !root.write_state().is_empty() {
            limit = self.state(&root)?.quota.max_storage_bytes;
        }
        self.log.prepare_indexes(&root, index, limit).await
    }
}

fn project(
    builder: &mut Builder,
    source: &Manifest,
    reference: &SegmentRef,
    seg: &ActiveSegment,
    kcol: &KcolReader,
    range: std::ops::Range<usize>,
) -> Result<Option<Span>> {
    let reader = &seg.reader;
    if reader.has_remote_vec
        || reader.has_remote_lossless_vec
        || !reader.remote_named_lossless_spaces.is_empty()
        || !reader.remote_named_vec_spaces.is_empty()
    {
        return Ok(None);
    }
    let page = range.start / BLOCK;
    let (Some(frame), Some(compressed)) =
        (reader.docs.text_frame(page), kcol.text_compression(page))
    else {
        return Ok(None);
    };
    let mut rows = Vec::with_capacity(range.len());
    let mut remaining = 1usize << 20;
    for i in range {
        let row = u32::try_from(i).map_err(|_| invalid())?;
        if seg.is_idx_deleted(row) {
            rows.push(Document::default());
            continue;
        }
        let doc = kcol
            .load_doc_projected_with_catalog(row, false, true, None, Some(&source.column_catalog))?
            .ok_or_else(invalid)?;
        // Cap dictionary expansion and keep floating-point values in their
        // lossless native columns instead of round-tripping through JSON.
        let Some(left) =
            remaining.checked_sub(crate::cache::delta::estimate_document_heap_bytes(&doc))
        else {
            return Ok(None);
        };
        remaining = left;
        if doc.importance.is_some()
            || doc
                .attributes
                .values()
                .any(|a| matches!(a, crate::AttrValue::F64(_)))
        {
            return Ok(None);
        }
        rows.push(doc);
    }
    let block = Projection {
        segment: reference.seg_id.clone(),
        page,
        frame,
        compressed,
        rows,
    };
    builder.projection(&serde_json::to_vec(&block).map_err(|_| invalid())?)
}

fn add_segment(
    builder: &mut Builder,
    object: u32,
    source: &Manifest,
    reference: &SegmentRef,
    seg: &ActiveSegment,
) -> Result<()> {
    let docs = &seg.reader.docs;
    if let Some(kcol) = docs.kcol() {
        for start in (0..docs.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(docs.len());
            let span = project(builder, source, reference, seg, kcol, start..end)?;
            for idx in start..end {
                let row = u32::try_from(idx).map_err(|_| invalid())?;
                if !seg.is_idx_deleted(row) {
                    builder.insert(kcol.doc_id(row), Location(object, row, span))?;
                }
            }
        }
    } else {
        for (key, meta) in docs.iter_meta() {
            if !seg.is_idx_deleted(meta.doc_idx) {
                builder.insert(key, Location(object, meta.doc_idx, None))?;
            }
        }
    }
    Ok(())
}

impl Projection {
    fn validate(&self, reference: &SegmentRef) -> Result<()> {
        let start = self
            .page
            .checked_mul(BLOCK)
            .filter(|n| *n < reference.doc_count)
            .ok_or_else(invalid)?;
        if self.segment != reference.seg_id
            || self.rows.len() != (reference.doc_count - start).min(BLOCK)
            || self.frame.range.end > reference.size_bytes
            || self.frame.range.is_empty()
        {
            return Err(invalid());
        }
        Ok(())
    }
}

type Group<'a> = Vec<(&'a str, u32)>;

async fn read_block(
    reader: &RoutedWriter,
    source: &Manifest,
    reference: &SegmentRef,
    index: &Index,
    span: Span,
    group: Group<'_>,
    rows: &mut BTreeMap<String, Document>,
) -> Result<()> {
    let block: Projection = index.page(&reader.log, span).await?;
    block.validate(reference)?;
    let mut positions = Vec::new();
    for (slot, &(id, row)) in group.iter().enumerate() {
        if row as usize / BLOCK != block.page
            || block
                .rows
                .get(row as usize % BLOCK)
                .is_none_or(|d| d.id != id)
        {
            return Err(invalid());
        }
        positions.push((slot, row));
    }
    let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
    let key = reader.store.segment_key(&ns, &reference.seg_id);
    let bytes = reader
        .store
        .get_range(&key, block.frame.range.clone())
        .await?
        .ok_or_else(invalid)?;
    let raw = block.frame.decode(&bytes)?;
    let mut texts = vec![None; group.len()];
    KcolReader::decode_text_rows(
        &raw,
        block.compressed,
        block.rows.len(),
        &positions,
        &mut texts,
    )?;
    for ((id, row), text) in group.into_iter().zip(texts) {
        let mut doc = block.rows[row as usize % BLOCK].clone();
        doc.text = text;
        rows.insert(id.to_owned(), doc);
    }
    Ok(())
}

pub(in crate::routed) async fn lookup_many(
    reader: &RoutedWriter,
    root: &Root,
    source: &Manifest,
    mut batches: Vec<(WalBatch, usize, u32)>,
    keys: &BTreeSet<&str>,
) -> Result<BTreeMap<String, Document>> {
    check_manifest(source)?;
    let mut needed = keys.clone();
    for (batch, _, _) in &mut batches {
        batch.ops.retain_mut(|op| match op {
            WalOp::Upsert { document } => {
                needed.remove(document.id.as_str());
                keys.contains(document.id.as_str())
            }
            WalOp::Delete { id } => {
                needed.remove(id.as_str());
                keys.contains(id.as_str())
            }
            WalOp::Patch { patch } => keys.contains(patch.id.as_str()),
            WalOp::Supersede {
                old_id,
                new_document,
                ..
            } => {
                needed.remove(new_document.id.as_str());
                keys.contains(old_id.as_str()) || keys.contains(new_document.id.as_str())
            }
            WalOp::RecordAccess { entries } => {
                entries.retain(|(id, _, _)| keys.contains(id.as_str()));
                !entries.is_empty()
            }
            WalOp::UpsertEdges { .. } | WalOp::DeleteEdges { .. } => false,
        });
    }
    let mut delta = DeltaOverlay::new(source.compacted_wal_seq);
    let mut rows = BTreeMap::new();
    if let Some((index, hits)) = reader.log.locate_legacy(root, &needed).await? {
        let mut groups = BTreeMap::<(u32, Option<Span>), Group<'_>>::new();
        for (id, &Location(obj, row, span)) in &hits {
            groups.entry((obj, span)).or_default().push((id, row));
        }
        for ((obj, span), group) in groups {
            let reference = source.segments.get(obj as usize).ok_or_else(invalid)?;
            if let Some(span) = span {
                read_block(reader, source, reference, index, span, group, &mut rows).await?;
            } else {
                // JSONL, non-seekable KCOL or vector sidecars: only open the
                // addressed segment. An inconsistent coordinate is never a miss.
                let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
                let (_temp, cache) = scratch_cache(reader.store.clone())?;
                let needs = SegmentNeeds {
                    lazy_docs_ok: true,
                    ..SegmentNeeds::DOCS_AND_LOSSLESS_VEC
                };
                let (segments, _) = cache
                    .open_manifest_segments_with(
                        &ns,
                        std::slice::from_ref(reference),
                        &[],
                        needs.clone(),
                    )
                    .await?;
                let seg = segments.first().ok_or_else(invalid)?;
                check_segment(source, reference, seg, &needs)?;
                let docs = &seg.reader.docs;
                for (id, row) in group {
                    if docs.get_meta(id).is_none_or(|meta| meta.doc_idx != row)
                        || seg.is_idx_deleted(row)
                    {
                        return Err(invalid());
                    }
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
                        .ok_or_else(invalid)?;
                    if docs.is_lazy() {
                        doc.text = docs.load_remote_text(row).await?;
                    }
                    rows.insert(id.to_owned(), doc);
                }
            }
        }
    } else {
        for id in needed {
            if let Some(row) = base_row(reader.store.clone(), source, id).await? {
                rows.insert(row.id.clone(), row);
            }
        }
    }
    delta.upserts.extend(rows);
    for (batch, len, crc) in batches {
        delta.apply_wal_batch_with_catalog(&batch, len, crc, &[], Some(&source.column_catalog));
    }
    Ok(delta
        .upserts
        .into_iter()
        .filter(|(k, _)| keys.contains(k.as_str()))
        .collect())
}
