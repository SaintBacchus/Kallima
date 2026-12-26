//! Plan final logical bytes before publication. Every writer enforces its
//! bound independently, even if a staged input changes after planning.

use super::*;
use std::cell::Cell;
use std::collections::HashSet;
use std::io;
use std::path::Component;

fn invalid(message: impl Into<String>) -> KallimaError {
    KallimaError::CorruptArtifact(message.into())
}

fn add(total: u64, bytes: u64, limit: u64) -> Result<u64> {
    let requested = total
        .checked_add(bytes)
        .ok_or_else(|| invalid("KSEG length overflow"))?;
    if requested > limit {
        return Err(KallimaError::ResourceExhausted {
            pool: "disk_cache",
            requested,
            available: limit,
        });
    }
    Ok(requested)
}

fn validate_entry(entry: &KsegEntrySpec) -> Result<()> {
    let name = &entry.name;
    if name.is_empty()
        || name == KSEG_V2_FOOTER_CACHE_FILE
        || name.contains(['/', '\\', '\0', ':'])
        || !matches!(
            Path::new(name).components().next(),
            Some(Component::Normal(_))
        )
        || (name == SEG_META_FILE && entry.encoding == EntryEncoding::TarZstd)
        || (entry.encoding == EntryEncoding::Raw && entry.raw_len != entry.compressed_len)
    {
        return Err(invalid(format!("invalid KSEG entry '{name}'")));
    }
    Ok(())
}

pub(super) fn validate_entries(footer: &KsegV2Footer, offset: u64) -> Result<()> {
    let mut names = HashSet::new();
    for entry in &footer.entries {
        validate_entry(entry)?;
        if !names.insert(&entry.name)
            || entry
                .offset
                .checked_add(entry.compressed_len)
                .is_none_or(|end| end > offset)
        {
            return Err(invalid(format!(
                "duplicate or out-of-bounds KSEG entry '{}'",
                entry.name
            )));
        }
    }
    Ok(())
}

fn verify(entry: &KsegEntrySpec, len: u64, crc: u32) -> Result<()> {
    if len != entry.compressed_len {
        return Err(invalid(format!(
            "kseg v2 entry '{}' length mismatch: expected {}, got {len}",
            entry.name, entry.compressed_len
        )));
    }
    if crc != entry.crc32 {
        return Err(invalid(format!(
            "kseg v2 entry '{}' CRC32 mismatch: expected {:#x}, got {crc:#x}",
            entry.name, entry.crc32
        )));
    }
    Ok(())
}

// Use exactly the same encodings when measuring and materializing generated
// files. seg_meta.json is normally already a regular entry in the bundle.
fn metadata(footer: &KsegV2Footer, target: Option<&Path>) -> Result<u64> {
    let mut total = 0;
    for name in [KSEG_V2_FOOTER_CACHE_FILE, SEG_META_FILE] {
        if name == SEG_META_FILE && footer.has_entry(name) {
            continue;
        }
        let mut out = CrcCountingWriter::new(match target {
            Some(dir) => {
                Box::new(BufWriter::new(File::create_new(dir.join(name))?)) as Box<dyn Write>
            }
            None => Box::new(io::sink()),
        });
        let result = if name == SEG_META_FILE {
            serde_json::to_writer_pretty(&mut out, &footer.meta)
        } else {
            serde_json::to_writer(&mut out, footer)
        };
        result.map_err(|e| {
            if e.is_io() {
                KallimaError::Io(e.into())
            } else {
                KallimaError::Serialization(e.to_string())
            }
        })?;
        out.flush()?;
        total = add(total, out.finish().1, u64::MAX)?;
    }
    Ok(total)
}

/// A validated input bound to its decompressed size. Construct from
/// `Cursor::new(bytes)` or an already-open `File`. Planning makes no writes.
pub struct KsegUnpackPlan<R> {
    source: R,
    footer: Option<KsegV2Footer>,
    expanded_len: u64,
}

impl<R: Read + Seek> KsegUnpackPlan<R> {
    /// Enforce the final cache limit, including locally generated metadata.
    /// V1 has no directory, so stream its payload to a sink before any writes.
    pub fn new(mut source: R, limit: u64) -> Result<Self> {
        let len = source.seek(SeekFrom::End(0))?;
        let mut tail = [0; KSEG_V2_TRAILER_LEN];
        if len >= tail.len() as u64 {
            source.seek(SeekFrom::End(-(KSEG_V2_TRAILER_LEN as i64)))?;
            source.read_exact(&mut tail)?;
        }
        let Some((offset, size, expected_crc)) = parse_kseg_v2_trailer(&tail) else {
            source.rewind()?;
            let expanded_len = tar_body(&mut source, None, limit)?;
            return Ok(Self {
                source,
                footer: None,
                expanded_len,
            });
        };
        if offset.checked_add(size as u64) != len.checked_sub(KSEG_V2_TRAILER_LEN as u64) {
            return Err(invalid("kseg v2 footer out of bounds"));
        }
        source.seek(SeekFrom::Start(offset))?;
        let mut input = CrcCountingReader::new(source.by_ref().take(size as u64));
        let parsed = serde_json::from_reader::<_, KsegV2Footer>(BufReader::new(&mut input));
        input.drain_remaining()?;
        let (read, actual_crc) = input.finish();
        if read != size as u64 || actual_crc != expected_crc {
            return Err(invalid("kseg v2 footer CRC32 mismatch"));
        }
        let footer = parsed.map_err(|e| invalid(format!("corrupt kseg v2 footer JSON: {e}")))?;
        let mut expanded_len = 0;
        validate_entries(&footer, offset)?;
        for entry in &footer.entries {
            expanded_len = add(expanded_len, entry.raw_len, limit)?;
        }
        expanded_len = add(expanded_len, metadata(&footer, None)?, limit)?;
        Ok(Self {
            source,
            footer: Some(footer),
            expanded_len,
        })
    }

    pub fn expanded_len(&self) -> u64 {
        self.expanded_len
    }

    /// Validate every body and publish only a fully materialized segment.
    pub fn unpack_atomic(mut self, target: &Path) -> Result<SegmentMeta> {
        publish(target, |stage| {
            fs::create_dir(stage)?;
            if let Some(footer) = self.footer {
                for entry in &footer.entries {
                    self.source.seek(SeekFrom::Start(entry.offset))?;
                    let mut compressed =
                        CrcCountingReader::new(self.source.by_ref().take(entry.compressed_len));
                    decode(entry, &mut compressed, &stage.join(&entry.name))?;
                    compressed.drain_remaining()?;
                    let (len, crc) = compressed.finish();
                    verify(entry, len, crc)?;
                }
                metadata(&footer, Some(stage))?;
                Ok(footer.meta)
            } else {
                self.source.rewind()?;
                tar_body(&mut self.source, Some(stage), self.expanded_len)?;
                let file = File::open(stage.join(SEG_META_FILE))
                    .map_err(|e| invalid(format!("missing {SEG_META_FILE} in .kseg: {e}")))?;
                serde_json::from_reader(BufReader::new(file))
                    .map_err(|e| invalid(format!("corrupt {SEG_META_FILE} in .kseg: {e}")))
            }
        })
    }
}

fn publish<T>(target: &Path, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = target.file_name().and_then(|s| s.to_str()).unwrap_or("seg");
    let stage = target.with_file_name(format!(".tmp_{name}_{}", Ulid::new()));
    let result = write(&stage).and_then(|value| {
        if !target.try_exists()? {
            if let Err(error) = fs::rename(&stage, target) {
                if !target.try_exists()? {
                    return Err(error.into());
                }
            }
        }
        Ok(value)
    });
    if stage.is_dir() {
        let _ = fs::remove_dir_all(&stage);
    } else {
        let _ = fs::remove_file(&stage);
    }
    result
}

/// Extract a single KSEG component, limiting output to `entry.raw_len`
/// before each write. A directory's length excludes TAR headers and padding.
pub fn extract_kseg_v2_entry_atomic(
    entry: &KsegEntrySpec,
    compressed_bytes: &[u8],
    target_dir: &Path,
) -> Result<()> {
    validate_entry(entry)?;
    verify(
        entry,
        compressed_bytes.len() as u64,
        crc32fast::hash(compressed_bytes),
    )?;
    let target = target_dir.join(&entry.name);
    if target.try_exists()? {
        return Ok(());
    }
    publish(&target, |stage| decode(entry, compressed_bytes, stage))
}

fn decode(entry: &KsegEntrySpec, mut source: impl Read, stage: &Path) -> Result<()> {
    if entry.encoding == EntryEncoding::TarZstd {
        fs::create_dir(stage)?;
        tar_body(source, Some(stage), entry.raw_len)?;
        return Ok(());
    }
    let mut output = BufWriter::with_capacity(64 * 1024, File::create_new(stage)?);
    if entry.encoding == EntryEncoding::Raw {
        copy_exact(&mut source, &mut output, entry.raw_len)?;
    } else {
        copy_exact(&mut zstd::Decoder::new(source)?, &mut output, entry.raw_len)?;
    }
    output.flush()?;
    Ok(())
}

// Take the admitted prefix, then probe one extra byte without writing it.
fn copy_exact(source: &mut impl Read, output: &mut impl Write, expected: u64) -> Result<()> {
    let mut left = expected;
    let mut buf = [0; 64 * 1024];
    while left > 0 {
        crate::runtime::check_current_interrupt_now()?;
        let n = left.min(buf.len() as u64) as usize;
        let read = source.read(&mut buf[..n])?;
        if read == 0 {
            return Err(invalid("KSEG payload shorter than declared"));
        }
        output.write_all(&buf[..read])?;
        left -= read as u64;
    }
    if source.read(&mut buf[..1])? != 0 {
        return Err(invalid("KSEG payload exceeds declared length"));
    }
    Ok(())
}

// The TAR reader can consume GNU long-name, sparse and PAX extension
// metadata before exposing a member's size. Limit that work separately
// from file data. Reset only after draining a complete member.
const HEADER_LIMIT: u64 = 64 * 1024;
struct TarReader<'a, R> {
    source: R,
    left: &'a Cell<u64>,
}

impl<R: Read> Read for TarReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.left.get();
        if remaining == 0 && !buf.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "excessive TAR metadata",
            ));
        }
        let max = remaining.min(buf.len() as u64) as usize;
        let read = self.source.read(&mut buf[..max])?;
        self.left.set(remaining - read as u64);
        Ok(read)
    }
}

fn tar_body(source: impl Read, target: Option<&Path>, limit: u64) -> Result<u64> {
    let left = Cell::new(HEADER_LIMIT);
    let mut archive = tar::Archive::new(TarReader {
        source: zstd::Decoder::new(source)?,
        left: &left,
    });
    let mut total = 0;
    let mut seen = HashSet::new();
    let mut valid_meta = false;
    // Bound bookkeeping even for an archive full of empty members.
    let mut names_left = 8 * 1024 * 1024usize;
    for entry in archive.entries()? {
        crate::runtime::check_current_interrupt_now()?;
        let mut entry = entry?;
        let kind = entry.header().entry_type();
        let mut relative = PathBuf::new();
        for component in entry.path()?.components() {
            match component {
                Component::Normal(s) => relative.push(s),
                Component::CurDir => (),
                _ => return Err(invalid("invalid KSEG archive path")),
            }
        }
        names_left = names_left
            .checked_sub(relative.as_os_str().len() + 64)
            .ok_or_else(|| invalid("excessive KSEG archive paths"))?;
        if !seen.insert(relative.clone()) {
            return Err(invalid("duplicate KSEG archive entry"));
        }
        let size = entry.size();
        if kind.is_dir() && size == 0 {
            if let Some(dir) = target {
                fs::create_dir_all(dir.join(relative))?;
            }
            left.set(HEADER_LIMIT);
            continue;
        }
        if relative.as_os_str().is_empty() || !(kind.is_file() || kind.is_gnu_sparse()) {
            return Err(invalid("unsupported KSEG archive member"));
        }
        if target.is_some() && size > limit - total {
            return Err(invalid("KSEG archive exceeds declared length"));
        }
        total = add(total, size, limit)?;
        left.set(size);
        if let Some(dir) = target {
            let path = dir.join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut out = File::create_new(path)?;
            copy_exact(&mut entry, &mut out, size)?;
        } else if relative == Path::new(SEG_META_FILE) {
            let mut limited = entry.take(size);
            serde_json::from_reader::<_, SegmentMeta>(BufReader::new(&mut limited))
                .map_err(|e| invalid(format!("corrupt {SEG_META_FILE} in .kseg: {e}")))?;
            if limited.limit() != 0 {
                return Err(invalid("truncated seg_meta.json in KSEG"));
            }
            valid_meta = true;
        } else {
            copy_exact(&mut entry, &mut io::sink(), size)?;
        }
        left.set(HEADER_LIMIT);
    }
    if target.is_none() && !valid_meta {
        return Err(invalid("missing seg_meta.json in KSEG"));
    }
    if target.is_some() && total != limit {
        return Err(invalid("KSEG archive shorter than declared"));
    }
    // The tar iterator stops at its first zero block. Consume through the
    // zstd checksum, accepting only a bounded tail of zero padding.
    let mut tail = archive.into_inner().source.take(HEADER_LIMIT + 1);
    let mut buf = [0; 1024];
    loop {
        let read = tail.read(&mut buf)?;
        if read == 0 {
            break;
        }
        if tail.limit() == 0 || buf[..read].iter().any(|&b| b != 0) {
            return Err(invalid("invalid KSEG TAR padding"));
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests;
