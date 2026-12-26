//! Assemble optional prefixes while the staged indexes still exist. Keep
//! only fixed-size route proofs and exact coarse bytes between uploads.
use super::*;
use crate::index::vector::ivf_rabitq::KRBQ_HEADER_SIZE;
use crate::storage::manifest::NavigationRef;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const RECORD: usize = 4 + 8 + 8 + 4 + 4;
const POOL: MemoryPoolKind = MemoryPoolKind::CompactionSpill;

pub(crate) struct Writer {
    view: Manifest,
    memory: Arc<MemoryManager>,
    descriptors: MemoryReservation,
    spaces: BTreeMap<Option<String>, (usize, Buffer)>,
    total: usize,
}

impl Writer {
    pub(crate) fn new(view: Manifest, memory: Arc<MemoryManager>) -> Option<Self> {
        let descriptors = memory.try_reserve(POOL, 8192).ok()?;
        Some(Self {
            view,
            memory,
            descriptors,
            spaces: BTreeMap::new(),
            total: 0,
        })
    }

    /// Each call sees the final entry offsets and CRCs for one new segment.
    /// A missing column in one batch never suppresses a search of that batch.
    pub(crate) fn output<'a>(
        pending: &mut Option<Self>,
        segment: &SegmentRef,
        footer: &KsegV2Footer,
        columns: impl Iterator<Item = (Option<&'a str>, &'a Path)>,
        last_offset: Option<u64>,
        hints: &mut Vec<NavigationRef>,
    ) -> Result<Vec<Bytes>> {
        let Some(mut writer) = pending.take() else {
            return Ok(Vec::new());
        };
        if writer.view.segments.is_empty() && last_offset.is_some() {
            return Ok(Vec::new());
        }
        let result = (|| {
            if writer.view.segments.len() >= MAX_SEGMENTS {
                return Err(invalid());
            }
            // The one extra SegmentRef is a bounded identity projection. Do
            // not duplicate potentially large column summaries or footers.
            writer.descriptors.grow(
                (2 * size_of::<SegmentRef>()
                    + segment.seg_id.len()
                    + segment.tokenizer_id.len()
                    + segment.fulltext_engine.len()
                    + segment.vector_engine.len()) as u64,
            )?;
            writer.view.segments.push(segment.clone());
            for (space, path) in columns {
                let spec = footer.entry(&artifact_name(space)).ok_or_else(invalid)?;
                if spec.encoding == EntryEncoding::Raw && spec.raw_len > 32 << 10 {
                    writer.append(footer, space, spec, File::open(path)?)?;
                }
            }
            if let Some(offset) = last_offset {
                let (refs, payloads) = writer.finish(offset)?;
                *hints = refs;
                Ok(payloads)
            } else {
                *pending = Some(writer);
                Ok(Vec::new())
            }
        })();
        match result {
            // Admission and format failures disable only this optional
            // optimization. Never swallow cancellation or staging failures.
            Err(KallimaError::ResourceExhausted { .. } | KallimaError::CorruptArtifact(_)) => {
                check_current_interrupt_now()?;
                Ok(Vec::new())
            }
            other => other,
        }
    }

    fn append(
        &mut self,
        footer: &KsegV2Footer,
        space: Option<&str>,
        spec: &KsegEntrySpec,
        mut source: impl Read,
    ) -> Result<()> {
        check_current_interrupt_now()?;
        let mut head = [0; KRBQ_HEADER_SIZE];
        source.read_exact(&mut head)?;
        let h = KrbqHeader::parse(&head)?;
        h.id_bytes_len(spec.raw_len)?;
        let n = h.coarse_prefix_bytes();
        if !(KRBQ_HEADER_SIZE..=MAX_BYTES).contains(&n)
            || n as u64 >= spec.raw_len
            || self.total + RECORD + n > MAX_BYTES
        {
            return Err(invalid());
        }

        let ordinal = self.view.segments.len() - 1;
        let (count, out) = self.spaces.entry(space.map(str::to_owned)).or_insert((
            0,
            Buffer {
                bytes: Vec::new(),
                held: self.memory.try_reserve(POOL, 0)?,
            },
        ));
        out.reserve(RECORD + n)?;
        let buf = &mut out.bytes;
        buf.extend((ordinal as u32).to_le_bytes());
        buf.extend(spec.offset.to_le_bytes());
        buf.extend(spec.raw_len.to_le_bytes());
        buf.extend(spec.crc32.to_le_bytes());
        buf.extend((n as u32).to_le_bytes());
        let pos = buf.len();
        buf.extend(head);
        buf.resize(pos + n, 0);
        source.read_exact(&mut buf[pos + head.len()..])?;
        // Validate the complete staged artifact against the actual bytes
        // packed in this immutable host. Never retain its partition payload.
        let mut state = crc32fast::Hasher::new();
        state.update(&buf[pos..]);
        let mut left = spec.raw_len - n as u64;
        let mut scratch = [0; 16384];
        while left != 0 {
            check_current_interrupt_now()?;
            let take = left.min(scratch.len() as u64) as usize;
            source.read_exact(&mut scratch[..take])?;
            state.update(&scratch[..take]);
            left -= take as u64;
        }
        if state.finalize() != spec.crc32 {
            return Err(invalid());
        }
        let route = Route::check(
            &self.view,
            space,
            ordinal,
            Entry::from(spec),
            &buf[pos..],
            0,
            &self.memory,
        )?;
        if !route.agrees(&self.view, space, footer) {
            return Err(invalid());
        }
        self.total += RECORD + n;
        *count += 1;
        Ok(())
    }

    fn finish(mut self, mut offset: u64) -> Result<(Vec<NavigationRef>, Vec<Bytes>)> {
        // Size fields in the identity use fixed-width words. Measure with
        // the original length, then bind the final host size before hashing.
        self.spaces.retain(|_, (n, _)| *n >= 2);
        let mut total = 0;
        for (space, (_, payload)) in &self.spaces {
            total += binding(&self.view, space.as_deref(), &self.memory, POOL)?
                .bytes
                .len()
                + payload.bytes.len();
            if total > MAX_BYTES {
                return Err(invalid());
            }
        }
        let host = self.view.segments.len() - 1;
        let size = &mut self.view.segments[host].size_bytes;
        *size = size.checked_add(total as u64).ok_or_else(invalid)?;
        let mut hints = Vec::new();
        let mut output = Vec::new();
        for (space, (_, payload)) in self.spaces {
            let mut envelope = binding(&self.view, space.as_deref(), &self.memory, POOL)?;
            envelope.reserve(payload.bytes.len())?;
            envelope.bytes.extend_from_slice(&payload.bytes);
            let len = envelope.bytes.len() as u64;
            hints.push(NavigationRef {
                epoch: self.view.epoch,
                host,
                space,
                offset,
                len,
                crc32: crc32fast::hash(&envelope.bytes),
            });
            output.push(Bytes::from_owner(envelope));
            offset = offset.checked_add(len).ok_or_else(invalid)?;
        }
        Ok((hints, output))
    }
}
