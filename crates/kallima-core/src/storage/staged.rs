//! Charge new logical bytes before a staging file grows. Sit below BufWriter
//! and all codecs so small fields are batched and only encoded bytes count.

use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{KallimaError, Result};

pub(super) struct StagedFile<'a> {
    file: File,
    position: Option<u64>,
    admitted: u64,
    extend: &'a dyn Fn(u64) -> Result<()>,
    denied: Option<KallimaError>,
}

impl Seek for StagedFile<'_> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        // A failed seek can leave an unknown position. Require a successful
        // seek before allowing the next write.
        self.position = None;
        let pos = self.file.seek(from)?;
        self.position = Some(pos);
        Ok(pos)
    }
}

impl Write for StagedFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.denied.is_some() {
            return Err(io::Error::other("staging quota denied"));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let pos = self
            .position
            .ok_or_else(|| io::Error::other("unknown staging offset"))?;
        let end = pos
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::other("staging offset overflow"))?;
        if end > self.admitted {
            if let Err(error) = (self.extend)(end - self.admitted) {
                // Keep the domain error even through a codec's io::Error.
                self.denied = Some(error);
                return Err(io::Error::other("staging quota denied"));
            }
            // A short write retains the reservation until its retry. Failed
            // output is removed with its owner before the budget is returned.
            self.admitted = end;
        }
        let n = self.file.write(buf)?;
        self.position = Some(pos + n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Create a private output, optionally preallocating a header to backpatch.
/// The enclosing directory's permit owns each successful growth until cleanup.
pub(super) fn write_file<T>(
    path: &Path,
    header: u64,
    extend: impl Fn(u64) -> Result<()>,
    encode: impl FnOnce(&mut BufWriter<StagedFile<'_>>) -> Result<T>,
) -> Result<T> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if header != 0 {
        extend(header)?;
    }
    let mut file = File::create(path)?;
    if header != 0 {
        file.set_len(header)?;
        file.seek(SeekFrom::Start(header))?;
    }
    let file = StagedFile {
        file,
        position: Some(header),
        admitted: header,
        extend: &extend,
        denied: None,
    };
    let mut out = BufWriter::with_capacity(64 * 1024, file);
    let result = encode(&mut out).and_then(|value| {
        out.flush()?;
        Ok(value)
    });
    // Do not let BufWriter::drop retry a failed flush or publish a buffered
    // tail after an encoder error.
    let (file, _) = out.into_parts();
    match file.denied {
        Some(error) => Err(error),
        None => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn charge(used: &Cell<u64>, limit: u64, bytes: u64) -> Result<()> {
        let available = limit - used.get();
        if bytes > available {
            return Err(KallimaError::ResourceExhausted {
                pool: "test",
                requested: bytes,
                available,
            });
        }
        used.set(used.get() + bytes);
        Ok(())
    }

    #[test]
    fn preallocation_holes_and_overwrites_charge_only_new_high_water() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("output");
        let used = Cell::new(0);
        let reserve = |bytes| charge(&used, 16, bytes);
        assert!(matches!(
            write_file(&path, 17, reserve, |_| Ok(())),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert!(!path.exists());
        let result = write_file(&path, 4, reserve, |out| {
            assert_eq!(fs::metadata(&path)?.len(), 4);
            assert_eq!(used.get(), 4);
            out.write_all(&[1; 4])?;
            out.seek(SeekFrom::Start(2))?;
            out.write_all(&[2; 6])?;
            out.seek(SeekFrom::End(6))?;
            assert_eq!(used.get(), 8);
            out.write_all(&[3; 2])?;
            out.flush()?;
            assert_eq!(used.get(), 16);
            out.write_all(&[4])?;
            Ok(())
        });
        assert!(matches!(
            result,
            Err(KallimaError::ResourceExhausted {
                requested: 1,
                available: 0,
                ..
            })
        ));
        assert_eq!(
            fs::read(path)?,
            [0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 3, 3]
        );
        Ok(())
    }
}
