//! Unpatched winners from the immutable v3 layer. A scan retains
//! addresses for one bounded window only. An older unindexed root uses the
//! same physical reader after an external merge of unmasked addresses.
use super::*;
use crate::cache::delta::estimate_document_heap_bytes;
use crate::runtime::check_current_interrupt_now;
use crate::storage::root_chain::{
    points::{Ahead, LeafScan},
    Spool,
};
use futures::{stream, StreamExt};
use std::collections::VecDeque;
use std::ops::Range;

const ADDRESSES: usize = 65_536;
const PAGE_BYTES: usize = 32 << 20;
const DOCUMENT_BYTES: usize = 96 << 20;
const MERGE_BYTES: u64 = 2 << 20;

type Entries = Box<dyn Iterator<Item = Result<(String, Vec<u8>)>> + Send>;

enum Source {
    Indexed(Box<LeafScan>),
    Sorted(Entries),
}

pub(in crate::routed) struct BaseScan {
    source: Source,
    projections: Ahead,
    text: Ahead,
    window: usize,
    pending: VecDeque<(String, Location)>,
}

impl BaseScan {
    pub(in crate::routed) async fn open(
        reader: &RoutedWriter,
        root: &Root,
        source: &Manifest,
        start: Option<&str>,
    ) -> Result<Self> {
        check_current_interrupt_now()?;
        check_manifest(source)?;
        let source = if let Some(index) = reader.log.scan_legacy(root, start).await? {
            Source::Indexed(Box::new(index))
        } else {
            Source::Sorted(unindexed(reader, source, start).await?)
        };
        Ok(Self {
            source,
            pending: VecDeque::new(),
            projections: Ahead::new(64 << 10),
            text: Ahead::new(256 << 10),
            window: ADDRESSES,
        })
    }

    pub(in crate::routed) async fn next(
        &mut self,
        reader: &RoutedWriter,
        source: &Manifest,
        max_rows: usize,
    ) -> Result<Vec<Document>> {
        if max_rows == 0 {
            return Err(KallimaError::InvalidArgument("empty scan window".into()));
        }
        check_current_interrupt_now()?;
        let limit = max_rows.min(self.window);
        let mut hits = Vec::new();
        let mut pages = BTreeSet::new();
        let mut cost = 0;
        while hits.len() < limit {
            if self.pending.is_empty() {
                check_current_interrupt_now()?;
                match &mut self.source {
                    Source::Indexed(cursor) => {
                        self.pending = cursor.read(&reader.log, limit - hits.len()).await?.into()
                    }
                    Source::Sorted(rows) => {
                        for row in rows.take((limit - hits.len()).min(512)) {
                            let (id, data) = row?;
                            let location = serde_json::from_slice(&data).map_err(|_| invalid())?;
                            self.pending.push_back((id, location));
                        }
                    }
                }
            }
            let Some((id, Location(_, _, span))) = self.pending.front() else {
                break;
            };
            cost += id.len() + span.filter(|p| pages.insert(*p)).map_or(0, Span::cost);
            if cost > PAGE_BYTES && !hits.is_empty() {
                break;
            }
            hits.push(self.pending.pop_front().ok_or_else(invalid)?);
        }
        let index = match &self.source {
            Source::Indexed(cursor) => Some(&cursor.index),
            Source::Sorted(_) => None,
        };
        // Variable-width text and vectors can make even a small address
        // window too large. Shrink it and retain the surplus addresses in
        // order. Only a single oversized document must fail the scan.
        loop {
            match Box::pin(hydrate(
                reader,
                source,
                index,
                &hits,
                Mode::Scan(&self.projections, &self.text),
            ))
            .await
            {
                Err(KallimaError::ResourceExhausted {
                    pool: "scan_documents",
                    ..
                }) if hits.len() > 1 => {
                    self.window = hits.len().div_ceil(2);
                    for hit in hits.drain(self.window..).rev() {
                        self.pending.push_front(hit);
                    }
                }
                Ok(rows) => {
                    // A short stretch of large documents must not lock
                    // the remainder of a long scan into tiny reads.
                    if self.window < max_rows
                        && rows.iter().map(estimate_document_heap_bytes).sum::<usize>()
                            < DOCUMENT_BYTES / 3
                    {
                        self.window = (self.window * 2).min(ADDRESSES);
                    }
                    return Ok(rows);
                }
                Err(e) => return Err(e),
            }
        }
    }
}

async fn unindexed(
    reader: &RoutedWriter,
    source: &Manifest,
    start: Option<&str>,
) -> Result<Entries> {
    let mut sort = Spool::new(ADDRESSES, 8 << 20)?;
    let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
    let needs = SegmentNeeds {
        lazy_docs_ok: true,
        ..SegmentNeeds::DOCS_ONLY
    };
    for (i, reference) in source.segments.iter().enumerate() {
        check_current_interrupt_now()?;
        let (_temp, cache) = scratch_cache(reader.store.clone())?;
        let (segments, _) = cache
            .open_manifest_segments_with(&ns, std::slice::from_ref(reference), &[], needs.clone())
            .await?;
        let seg = segments.first().ok_or_else(invalid)?;
        check_segment(source, reference, seg, &needs)?;
        let object = u32::try_from(i).map_err(|_| invalid())?;
        for (n, (id, meta)) in seg.reader.docs.iter_meta().enumerate() {
            crate::runtime::check_current_interrupt(n)?;
            if !seg.is_idx_deleted(meta.doc_idx) && start.is_none_or(|key| id >= key) {
                let loc = Location(object, meta.doc_idx, None);
                sort.insert(id, serde_json::to_vec(&loc).map_err(|_| invalid())?)?;
            }
        }
    }
    sort.sorted()
}

// A point batch owns its result, so scan window limits must not reject
// a previously readable document. Use exact, request-local page reads.
enum Mode<'a> {
    Scan(&'a Ahead, &'a Ahead),
    Points,
}

pub(super) async fn hydrate_points(
    reader: &RoutedWriter,
    source: &Manifest,
    index: &Index,
    hits: BTreeMap<String, Location>,
) -> Result<BTreeMap<String, Document>> {
    let mut hits: Vec<_> = hits.into_iter().collect();
    hits.sort_unstable_by_key(|(_, loc)| (loc.0, loc.2, loc.1));
    let mut remaining = hits.as_slice();
    let mut out = BTreeMap::new();
    while let Some((_, first)) = remaining.first() {
        check_current_interrupt_now()?;
        // Uncovered rows share one segment open. Write directly into the
        // output instead of allocating a window as large as the segment.
        if let Location(obj, _, None) = *first {
            let n = remaining.partition_point(|(_, loc)| loc.0 == obj && loc.2.is_none());
            let (group, tail) = remaining.split_at(n);
            read_uncovered(reader, source, obj, group, &mut out).await?;
            remaining = tail;
            continue;
        }
        // Finish a projection before splitting the batch. Its full block
        // contains at most BLOCK rows, including for repeated input IDs.
        let mut previous = None;
        let (mut cost, mut pages, mut count) = (0, 0, 0);
        for (_, Location(obj, _, span)) in remaining {
            let Some(span) = span else {
                break;
            };
            let group = (*obj, *span);
            if previous != Some(group) {
                cost += span.cost();
                if count != 0 && (cost > PAGE_BYTES || pages == 64) {
                    break;
                }
                pages += 1;
                previous = Some(group);
            }
            count += 1;
        }
        let (window, tail) = remaining.split_at(count);
        remaining = tail;
        let rows = hydrate(reader, source, Some(index), window, Mode::Points).await?;
        out.extend(rows.into_iter().map(|row| (row.id.clone(), row)));
    }
    Ok(out)
}

type Slots = Vec<(usize, u32)>;

struct Frame {
    text: DocsFrame,
    compressed: bool,
    count: usize,
    slots: Slots,
}

struct Window {
    rows: Vec<Document>,
    frames: BTreeMap<(u32, u64), Frame>,
    bytes: usize,
    scanning: bool,
}

impl Window {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        if !self.scanning {
            return Ok(());
        }
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > DOCUMENT_BYTES {
            return Err(KallimaError::ResourceExhausted {
                pool: "scan_documents",
                requested: self.bytes as u64,
                available: DOCUMENT_BYTES as u64,
            });
        }
        Ok(())
    }

    fn place(&mut self, slot: usize, document: Document) -> Result<()> {
        self.charge(estimate_document_heap_bytes(&document))?;
        self.rows[slot] = document;
        Ok(())
    }

    async fn read_segment(
        &mut self,
        reader: &RoutedWriter,
        source: &Manifest,
        obj: u32,
        hits: &[(String, Location)],
        slots: Slots,
    ) -> Result<()> {
        let reference = source.segments.get(obj as usize).ok_or_else(invalid)?;
        let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
        let (_temp, cache) = scratch_cache(reader.store.clone())?;
        let needs = SegmentNeeds {
            lazy_docs_ok: true,
            ..SegmentNeeds::DOCS_AND_LOSSLESS_VEC
        };
        let (segments, _) = cache
            .open_manifest_segments_with(&ns, std::slice::from_ref(reference), &[], needs.clone())
            .await?;
        let seg = segments.first().ok_or_else(invalid)?;
        check_segment(source, reference, seg, &needs)?;
        let docs = &seg.reader.docs;
        for (slot, row) in slots {
            crate::runtime::check_current_interrupt(slot)?;
            let id = &hits[slot].0;
            if seg.is_idx_deleted(row) || docs.get_meta(id).is_none_or(|m| m.doc_idx != row) {
                return Err(invalid());
            }
            let doc = docs
                .load_doc_projected_with_catalog(
                    id,
                    !docs.is_lazy(),
                    true,
                    true,
                    None,
                    Some(&source.column_catalog),
                )?
                .filter(|d| d.id == *id)
                .ok_or_else(invalid)?;
            self.place(slot, doc)?;
            if docs.is_lazy() {
                let page = row as usize / BLOCK;
                let text = docs.text_frame(page).ok_or_else(invalid)?;
                let compressed = docs
                    .kcol()
                    .and_then(|r| r.text_compression(page))
                    .ok_or_else(invalid)?;
                self.frames
                    .entry((obj, text.range.start))
                    .or_insert_with(|| Frame {
                        text,
                        compressed,
                        count: (docs.len() - page * BLOCK).min(BLOCK),
                        slots: Vec::new(),
                    })
                    .slots
                    .push((slot, row));
            }
        }
        Ok(())
    }

    // Physical order is unrelated to ID order. Merge only adjacent frames
    // of the same object, scatter decoded strings to the original positions.
    async fn text(
        mut self,
        reader: &RoutedWriter,
        source: &Manifest,
        ahead: &Ahead,
    ) -> Result<Vec<Document>> {
        let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
        // Estimate the share of each frame before issuing requests. A
        // compressed KCOL block can expand again after KSEG decompression.
        // This hint may split a window early. Actual rows are still charged
        // below and a single candidate always gets its exact check.
        if self.scanning && self.rows.len() > 1 {
            let estimated = self.frames.values().fold(self.bytes, |total, frame| {
                let bytes = frame
                    .text
                    .raw_len
                    .saturating_mul(if frame.compressed { 2 } else { 1 });
                let share = bytes.saturating_mul(frame.slots.len() as u64) / frame.count as u64;
                total.saturating_add(usize::try_from(share).unwrap_or(usize::MAX))
            });
            if estimated > DOCUMENT_BYTES {
                return Err(KallimaError::ResourceExhausted {
                    pool: "scan_documents",
                    requested: estimated as u64,
                    available: DOCUMENT_BYTES as u64,
                });
            }
        }
        let mut reads: Vec<(u32, Range<u64>, Vec<Frame>)> = Vec::new();
        for ((obj, _), frame) in std::mem::take(&mut self.frames) {
            let range = frame.text.range.clone();
            if let Some((i, span, group)) = reads.last_mut() {
                if *i == obj && range.start == span.end && range.end - span.start <= MERGE_BYTES {
                    span.end = range.end;
                    group.push(frame);
                    continue;
                }
            }
            reads.push((obj, range, vec![frame]));
        }
        // chunks() preallocates to its argument, including on empty input.
        let io = reader.store.io_config();
        let mut wave = io.max_parallel_ranges.clamp(1, reads.len().max(1));
        if !self.scanning {
            // Completed HTTP requests release their permits before the
            // wave is decoded. Bound those retained bytes independently,
            // including individual frames larger than the merge target.
            let largest = reads
                .iter()
                .map(|(_, r, _)| r.end - r.start)
                .max()
                .unwrap_or(1);
            let budget = match io.max_inflight_bytes {
                0 => PAGE_BYTES as u64,
                n => n.min(PAGE_BYTES as u64),
            };
            wave = wave.min((budget / largest).max(1) as usize);
        }
        let tasks = stream::iter(reads)
            .map(|(obj, range, frames)| {
                let key = reader
                    .store
                    .segment_key(&ns, &source.segments[obj as usize].seg_id);
                async move {
                    check_current_interrupt_now()?;
                    let data = ahead
                        .read(
                            &reader.store,
                            &key,
                            obj,
                            range.clone(),
                            source.segments[obj as usize].size_bytes,
                        )
                        .await?;
                    Ok::<_, KallimaError>((range.start, data, frames))
                }
            })
            // Complete the bounded wave before decoding it. An oversized
            // window must not abandon sibling HTTP requests on retry.
            .chunks(wave)
            .then(futures::future::join_all)
            .flat_map(stream::iter);
        futures::pin_mut!(tasks);
        let mut texts = vec![None; self.rows.len()];
        while let Some(read) = tasks.next().await {
            let (offset, bytes, frames) = read?;
            for frame in frames {
                check_current_interrupt_now()?;
                let range = &frame.text.range;
                let raw = frame.text.decode(
                    &bytes[(range.start - offset) as usize..(range.end - offset) as usize],
                )?;
                KcolReader::decode_text_rows(
                    &raw,
                    frame.compressed,
                    frame.count,
                    &frame.slots,
                    &mut texts,
                )?;
                for (slot, _) in frame.slots {
                    let text = texts[slot].take();
                    self.charge(text.as_ref().map_or(0, String::len))?;
                    self.rows[slot].text = text;
                }
            }
        }
        Ok(self.rows)
    }
}

async fn hydrate(
    reader: &RoutedWriter,
    source: &Manifest,
    index: Option<&Index>,
    hits: &[(String, Location)],
    mode: Mode<'_>,
) -> Result<Vec<Document>> {
    let exact = Ahead::new(0);
    let (projections, text) = match mode {
        Mode::Points => (&exact, &exact),
        Mode::Scan(projections, text) => (projections, text),
    };
    let mut result = Window {
        rows: vec![Document::default(); hits.len()],
        frames: BTreeMap::new(),
        bytes: 0,
        scanning: matches!(mode, Mode::Scan(..)),
    };
    let mut projected = BTreeMap::<Span, (u32, Slots)>::new();
    let mut uncovered = BTreeMap::<u32, Slots>::new();
    for (slot, (_, Location(obj, row, span))) in hits.iter().enumerate() {
        let slots = if let Some(span) = span {
            let (i, slots) = projected.entry(*span).or_insert_with(|| (*obj, Vec::new()));
            if i != obj {
                return Err(invalid());
            }
            slots
        } else {
            uncovered.entry(*obj).or_default()
        };
        slots.push((slot, *row));
    }
    if !projected.is_empty() {
        let spans: Vec<_> = projected.iter().map(|(s, (i, _))| (*s, *i)).collect();
        let bytes = index
            .ok_or_else(invalid)?
            .projections(&reader.log, &spans, projections)
            .await?;
        for ((span, (obj, slots)), data) in projected.into_iter().zip(bytes) {
            check_current_interrupt_now()?;
            let mut block: Projection = span.decode(&data)?;
            block.validate(source.segments.get(obj as usize).ok_or_else(invalid)?)?;
            for &(slot, row) in &slots {
                if row as usize / BLOCK != block.page {
                    return Err(invalid());
                }
                let doc = std::mem::take(
                    block
                        .rows
                        .get_mut(row as usize % BLOCK)
                        .ok_or_else(invalid)?,
                );
                if doc.id != hits[slot].0 {
                    return Err(invalid());
                }
                result.place(slot, doc)?;
            }
            let frame = Frame {
                text: block.frame,
                compressed: block.compressed,
                count: block.rows.len(),
                slots,
            };
            if result
                .frames
                .insert((obj, frame.text.range.start), frame)
                .is_some()
            {
                return Err(invalid());
            }
        }
    }
    for (obj, slots) in uncovered {
        result
            .read_segment(reader, source, obj, hits, slots)
            .await?;
    }
    if result.frames.is_empty() {
        return Ok(result.rows);
    }
    result.text(reader, source, text).await
}
