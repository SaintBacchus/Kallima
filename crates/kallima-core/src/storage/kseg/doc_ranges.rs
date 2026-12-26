//! An indexed `docs.kcol` is still one standard Zstd entry. A streaming decoder
//! concatenates the frames back into the original KCOL file, byte for byte.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::ops::Range;
use std::path::Path;

use crc32fast::Hasher;
use serde::{Deserialize, Serialize};

use super::{append_v2_path, CrcCountingWriter, EntryEncoding, KsegEntrySpec, DOCS_KCOL_FILE};
use crate::error::{KallimaError, Result};
use crate::storage::kcol::{text_ranges, KCOL_HEADER_LEN};

const MIN_TEXT_BYTES: u64 = 256 * 1024;
const MIN_TEXT_CHUNKS: usize = 4;

/// Compact KSG2 footer table of (compressed length, KCOL length, compressed
/// CRC32) triples in file order. The first and last frames hold the columns
/// before and after the text section. Each intervening frame holds one chunk.
/// The starting offset is already part of the entry, so offsets are implicit.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DocsRanges(Vec<(u64, u64, u32)>);

/// One independently verifiable frame. `range` uses absolute offsets in the
/// plaintext KSG2 object, before the storage client's encryption translation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocsFrame {
    pub range: Range<u64>,
    pub raw_len: u64,
    pub crc32: u32,
}

fn corrupt(message: &str) -> KallimaError {
    KallimaError::CorruptArtifact(format!("docs.kcol frame {message}"))
}

impl DocsRanges {
    pub(crate) fn frame_count(&self) -> usize {
        self.0.len()
    }

    pub(super) fn suffix_len(&self) -> Option<u64> {
        self.0.last().map(|frame| frame.0)
    }

    /// Verify coverage and the combined entry CRC before issuing any Range GETs.
    pub fn frames(&self, entry: &KsegEntrySpec) -> Result<Vec<DocsFrame>> {
        if entry.name != DOCS_KCOL_FILE
            || entry.encoding != EntryEncoding::Zstd
            || self.0.len() < 3
            || self.0[0].1 < KCOL_HEADER_LEN as u64
        {
            return Err(corrupt("table is incompatible with the entry"));
        }

        let end = entry
            .offset
            .checked_add(entry.compressed_len)
            .ok_or_else(|| corrupt("entry offset overflow"))?;
        let mut pos = entry.offset;
        let mut remaining = entry.raw_len;
        let mut crc = Hasher::new();
        let mut frames = Vec::with_capacity(self.0.len());
        for &(compressed_len, raw_len, crc32) in &self.0 {
            if compressed_len == 0
                || compressed_len > isize::MAX as u64
                || raw_len == 0
                || raw_len > isize::MAX as u64
            {
                return Err(corrupt("invalid length"));
            }
            let next = pos
                .checked_add(compressed_len)
                .filter(|&n| n <= end)
                .ok_or_else(|| corrupt("range exceeds entry"))?;
            remaining = remaining
                .checked_sub(raw_len)
                .ok_or_else(|| corrupt("raw length exceeds entry"))?;
            crc.combine(&Hasher::new_with_initial_len(crc32, compressed_len));
            frames.push(DocsFrame {
                range: pos..next,
                raw_len,
                crc32,
            });
            pos = next;
        }
        if pos != end || remaining != 0 || crc.finalize() != entry.crc32 {
            return Err(corrupt("table does not match entry lengths or CRC32"));
        }
        Ok(frames)
    }
}

impl DocsFrame {
    /// Check the wire bytes before decoding. A text frame decodes to the exact
    /// KCOL chunk, which can itself contain KCOL's original Zstd payload.
    pub fn decode(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        self.decode_into(bytes, &mut raw)?;
        Ok(raw)
    }

    pub(crate) fn reader<'a>(&self, bytes: &'a [u8]) -> Result<impl Read + 'a> {
        if bytes.is_empty()
            || self.range.end.checked_sub(self.range.start) != Some(bytes.len() as u64)
        {
            return Err(corrupt("compressed length mismatch"));
        }
        if crc32fast::hash(bytes) != self.crc32 {
            return Err(corrupt("CRC32 mismatch"));
        }
        if self.raw_len == 0
            || self.raw_len > isize::MAX as u64
            || zstd::zstd_safe::find_frame_compressed_size(bytes) != Ok(bytes.len())
            || zstd::zstd_safe::get_frame_content_size(bytes)
                .ok()
                .flatten()
                != Some(self.raw_len)
        {
            return Err(corrupt("invalid Zstd frame or content size"));
        }
        // Do not preallocate from a potentially corrupted length. Limit the
        // decoder window as well as the number of bytes it can emit.
        let mut decoder =
            zstd::Decoder::with_buffer(bytes).map_err(|_| corrupt("invalid Zstd header"))?;
        decoder.window_log_max(23)?;
        Ok(decoder)
    }

    pub(crate) fn decode_into(&self, bytes: &[u8], raw: &mut Vec<u8>) -> Result<()> {
        let decoder = self.reader(bytes)?;
        let decoded = decoder
            .take(self.raw_len + 1)
            .read_to_end(raw)
            .map_err(|_| corrupt("Zstd decompression failed"))?;
        if decoded as u64 != self.raw_len {
            return Err(corrupt("decoded length mismatch"));
        }
        Ok(())
    }
}

pub(super) struct DocsPlan {
    raw_len: u64,
    chunks: Vec<Range<u64>>,
}

pub(super) fn plan(path: &Path) -> Result<Option<DocsPlan>> {
    let meta = path.metadata()?;
    let raw_len = meta.len();
    let chunks = if meta.is_file() && raw_len >= MIN_TEXT_BYTES {
        text_ranges(path)?
    } else {
        Vec::new()
    };
    if chunks.len() < MIN_TEXT_CHUNKS
        || chunks[chunks.len() - 1].end.saturating_sub(chunks[0].start) < MIN_TEXT_BYTES
    {
        return Ok(None);
    }
    Ok(Some(DocsPlan { raw_len, chunks }))
}

pub(super) fn append_docs(
    out: &mut impl Write,
    cursor: &mut u64,
    path: &Path,
    entries: &mut Vec<KsegEntrySpec>,
    plan: Option<DocsPlan>,
) -> Result<Option<DocsRanges>> {
    let Some(DocsPlan { raw_len, chunks }) = plan else {
        append_v2_path(out, cursor, DOCS_KCOL_FILE, path, 3, entries)?;
        return Ok(None);
    };

    let mut frames = Vec::with_capacity(chunks.len() + 2);
    let prefix = 0..chunks[0].start;
    let suffix = chunks[chunks.len() - 1].end..raw_len;
    let mut input = BufReader::with_capacity(64 * 1024, File::open(path)?);
    let mut raw_pos = 0;
    let mut entry = CrcCountingWriter::new(out);
    for span in std::iter::once(prefix)
        .chain(chunks)
        .chain(std::iter::once(suffix))
    {
        if span.start != raw_pos || span.is_empty() || span.end > raw_len {
            return Err(corrupt("non-contiguous KCOL source ranges"));
        }
        let size = span.end - span.start;
        let mut enc = zstd::Encoder::new(CrcCountingWriter::new(&mut entry), 3)?;
        enc.include_contentsize(true)?;
        enc.set_pledged_src_size(Some(size))?;
        if std::io::copy(&mut input.by_ref().take(size), &mut enc)? != size {
            return Err(corrupt("truncated KCOL source"));
        }
        let (_, len, crc32) = enc.finish()?.finish();
        frames.push((len, size, crc32));
        raw_pos = span.end;
    }

    let (_, compressed_len, crc32) = entry.finish();
    let offset = *cursor;
    *cursor = offset
        .checked_add(compressed_len)
        .ok_or_else(|| corrupt("entry offset overflow"))?;
    entries.push(KsegEntrySpec {
        name: DOCS_KCOL_FILE.into(),
        offset,
        compressed_len,
        raw_len,
        encoding: EntryEncoding::Zstd,
        crc32,
    });
    Ok(Some(DocsRanges(frames)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::kcol::{write_kcol, KCOL_BLOCK_SIZE};
    use crate::storage::kseg::{
        pack_kseg_from_staged_files, parse_kseg_v2_footer, parse_kseg_v2_trailer,
        unpack_kseg_atomic, unpack_kseg_file_atomic, KsegV2Footer, SegmentMeta,
        KSEG_SCHEMA_VERSION, KSEG_V2_TRAILER_LEN,
    };
    use crate::types::{DistanceMetric, Document};
    use std::fs;
    use std::io::BufWriter;

    // Deterministic high-entropy ASCII so the text stays large after KCOL compression.
    fn documents(n: usize, text_len: usize) -> Vec<Document> {
        let mut state = 13u32;
        (0..n)
            .map(|i| {
                let text = (0..text_len)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        char::from(b' ' + (state >> 26) as u8)
                    })
                    .collect();
                Document {
                    id: format!("d{i}"),
                    text: Some(text),
                    ..Document::default()
                }
            })
            .collect()
    }

    #[test]
    fn framed_kcol_roundtrips_by_range_and_both_whole_entry_readers() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join(DOCS_KCOL_FILE);
        let kseg = tmp.path().join("segment.kseg");
        let n = 4 * KCOL_BLOCK_SIZE + 1;
        write_kcol(&documents(n, 512), &path)?;
        let meta = SegmentMeta {
            schema_version: KSEG_SCHEMA_VERSION,
            seg_id: "segment".into(),
            fulltext_engine: "none".into(),
            vector_engine: "none".into(),
            tokenizer_id: "default".into(),
            doc_count: n,
            vector_count: 0,
            vector_dim: None,
            named_vector_spaces: Default::default(),
            edge_count: 0,
            distance_metric: DistanceMetric::Cosine,
            wal_seq: 1,
            built_at_ms: 0,
        };
        pack_kseg_from_staged_files(&meta, &path, None, None, None, &kseg)?;
        let original = fs::read(&path)?;
        let object = fs::read(&kseg)?;
        let (offset, len, crc) = parse_kseg_v2_trailer(&object).unwrap();
        assert!(len as usize + KSEG_V2_TRAILER_LEN <= 4096);
        let footer = parse_kseg_v2_footer(&object[offset as usize..][..len as usize], crc)?;
        let entry = footer.entry(DOCS_KCOL_FILE).unwrap();
        let index = footer.docs_ranges.as_ref().unwrap();
        let frames = index.frames(entry)?;
        let chunks = text_ranges(&path)?;
        assert_eq!(frames.len(), chunks.len() + 2);
        assert_eq!(frames[0].range.start, entry.offset);
        assert_eq!(frames.last().unwrap().range.end, entry.end());
        let mut pos = 0;
        for (i, frame) in frames.iter().enumerate() {
            let bytes = &object[frame.range.start as usize..frame.range.end as usize];
            let end = pos + frame.raw_len;
            if i > 0 && i <= chunks.len() {
                assert_eq!(pos..end, chunks[i - 1]);
            }
            assert_eq!(frame.decode(bytes)?, original[pos as usize..end as usize]);
            pos = end;
        }
        assert_eq!(pos as usize, original.len());
        let memory = tmp.path().join("memory");
        let file = tmp.path().join("file");
        unpack_kseg_atomic(&object, &memory)?;
        unpack_kseg_file_atomic(&kseg, &file)?;
        assert_eq!(fs::read(memory.join(DOCS_KCOL_FILE))?, original);
        assert_eq!(fs::read(file.join(DOCS_KCOL_FILE))?, original);

        let mut legacy = footer.clone();
        legacy.docs_ranges = None;
        let json = serde_json::to_string(&legacy).unwrap();
        assert!(!json.contains("docs_ranges"));
        assert!(serde_json::from_str::<KsegV2Footer>(&json)
            .unwrap()
            .docs_ranges
            .is_none());

        // A corrupt local index must fail before a GET, including offset overflow,
        // a correct total byte count with a false frame CRC, and a truncated table.
        let mut bad = entry.clone();
        bad.offset = u64::MAX;
        assert!(index.frames(&bad).is_err());
        let mut bad_crc = index.clone();
        bad_crc.0[1].2 ^= 1;
        assert!(bad_crc.frames(entry).is_err());
        let mut bad_len = index.clone();
        bad_len.0[1].1 += 1;
        assert!(bad_len.frames(entry).is_err());
        let mut truncated = index.clone();
        truncated.0.pop();
        assert!(truncated.frames(entry).is_err());

        // A seekable KCOL alone must not disturb a mixed segment's order.
        let artifact = tmp.path().join("index");
        fs::write(&artifact, b"opaque index")?;
        let charged = std::cell::Cell::new(0);
        let packed = crate::storage::kseg::pack_staged_segment(
            &meta,
            &path,
            None,
            Some(&artifact),
            Some(&artifact),
            None,
            &Default::default(),
            &kseg,
            |bytes| {
                charged.set(charged.get() + bytes);
                Ok(())
            },
        )?;
        assert_eq!(charged.get(), packed.size_bytes);
        assert_eq!(packed.docs_tail_bytes, None);
        let bytes = fs::read(&kseg)?;
        let (offset, len, crc) = parse_kseg_v2_trailer(&bytes).unwrap();
        let mixed = parse_kseg_v2_footer(&bytes[offset as usize..][..len as usize], crc)?;
        assert!(mixed.docs_ranges.is_some());
        assert_eq!(
            mixed
                .entries
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            ["seg_meta.json", DOCS_KCOL_FILE, "ft.idx", "vec.idx"]
        );
        Ok(())
    }

    #[test]
    fn frame_decode_rejects_truncation_corruption_and_extra_frames() -> Result<()> {
        let mut payload = zstd::bulk::compress(&[42; 4096], 3)?;
        let mut frame = DocsFrame {
            range: 9..9 + payload.len() as u64,
            raw_len: 4096,
            crc32: crc32fast::hash(&payload),
        };
        assert_eq!(frame.decode(&payload)?, vec![42; 4096]);
        assert!(frame.decode(&payload[1..]).is_err());
        payload[0] ^= 1;
        assert!(frame.decode(&payload).is_err());
        payload[0] ^= 1;
        frame.raw_len -= 1;
        assert!(frame.decode(&payload).is_err());
        frame.raw_len = 4096;
        payload.extend_from_slice(&zstd::bulk::compress(&[], 3)?);
        frame.range.end = frame.range.start + payload.len() as u64;
        frame.crc32 = crc32fast::hash(&payload);
        assert!(frame.decode(&payload).is_err());
        Ok(())
    }

    #[test]
    fn few_chunks_small_text_and_other_formats_keep_original_encoding() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join(DOCS_KCOL_FILE);
        let encoded = tmp.path().join("entry");
        for (rows, len) in [
            (3 * KCOL_BLOCK_SIZE, 1024),
            (4 * KCOL_BLOCK_SIZE, 4),
            (0, 0),
        ] {
            if rows == 0 {
                let mut other = vec![0; MIN_TEXT_BYTES as usize];
                other[..4].copy_from_slice(b"KCL2");
                fs::write(&path, other)?;
            } else {
                write_kcol(&documents(rows, len), &path)?;
            }
            let mut out = BufWriter::new(File::create(&encoded)?);
            let mut cursor = 0;
            let mut entries = Vec::new();
            assert!(
                append_docs(&mut out, &mut cursor, &path, &mut entries, plan(&path)?)?.is_none()
            );
            out.flush()?;
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].compressed_len, cursor);
            assert_eq!(entries[0].encoding, EntryEncoding::Zstd);
            assert_eq!(
                zstd::stream::decode_all(File::open(&encoded)?)?,
                fs::read(&path)?
            );
        }
        Ok(())
    }
}
