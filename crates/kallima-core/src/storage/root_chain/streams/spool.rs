//! External last-write-wins sort for a sequence of materialized operations.
//! Calls arrive oldest first. A run covers a contiguous input interval, so
//! later runs win ties even if a document's local clock went backwards.
use super::key;
use crate::error::{KallimaError, Result};
use crate::storage::root_chain::budget::Scratch;
use crate::storage::wal::WalOp;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use tempfile::TempDir;

const FAN_IN: usize = 8;
type Row = (String, Vec<u8>);

#[derive(Clone, Copy)]
struct Limits {
    rows: usize,
    bytes: u64,
}

pub(crate) struct Spool {
    limits: Limits,
    pending: BTreeMap<String, Vec<u8>>,
    used: u64,
    runs: Vec<Run>,
}

impl Spool {
    pub(crate) fn new(rows: usize, bytes: u64) -> Result<Self> {
        if rows == 0 || bytes == 0 {
            return Err(KallimaError::InvalidArgument("zero spool limit".into()));
        }
        Ok(Self {
            limits: Limits { rows, bytes },
            pending: BTreeMap::new(),
            used: 0,
            runs: Vec::new(),
        })
    }

    pub(super) fn push(&mut self, op: WalOp) -> Result<()> {
        let id = key(&op)?;
        let data =
            serde_json::to_vec(&op).map_err(|e| KallimaError::Serialization(e.to_string()))?;
        self.insert_charged(id, data, 0)
    }

    pub(crate) fn insert(&mut self, id: &str, data: Vec<u8>) -> Result<()> {
        // Index payloads, unlike WAL operations, do not contain their key.
        self.insert_charged(id, data, id.len() as u64)
    }

    fn insert_charged(&mut self, id: &str, data: Vec<u8>, key_bytes: u64) -> Result<()> {
        let size = data.len() as u64 + key_bytes;
        if size > self.limits.bytes {
            return Err(KallimaError::ResourceExhausted {
                pool: "run_row",
                requested: size,
                available: self.limits.bytes,
            });
        }
        if self.pending.len() == self.limits.rows || self.used > self.limits.bytes - size {
            self.flush()?;
        }
        if let Some(replaced) = self.pending.insert(id.to_owned(), data) {
            self.used -= replaced.len() as u64 + key_bytes;
        }
        self.used += size;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if !self.pending.is_empty() {
            let rows = std::mem::take(&mut self.pending).into_iter().map(Ok);
            self.runs.push(Run::write(self.limits, 0, rows)?);
            self.used = 0;
            self.reduce(false)?;
        }
        Ok(())
    }

    // Fold adjacent groups of equal depth as they fill. This keeps only
    // O(log n) run descriptors and never opens all the spill files at once.
    fn reduce(&mut self, finish: bool) -> Result<()> {
        while self.runs.len() >= FAN_IN {
            let start = self.runs.len() - FAN_IN;
            let depth = self.runs[start].depth;
            if !finish && self.runs[start..].iter().any(|r| r.depth != depth) {
                break;
            }
            let rows = Merge::new(self.runs.split_off(start))?;
            self.runs.push(Run::write(self.limits, depth + 1, rows)?);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<impl Iterator<Item = Result<WalOp>> + Send> {
        Ok(self.sorted()?.map(|row| {
            let (id, data) = row?;
            let op = serde_json::from_slice(&data).map_err(|_| damaged())?;
            if key(&op)? != id {
                return Err(damaged());
            }
            Ok(op)
        }))
    }

    pub(crate) fn sorted(mut self) -> Result<Box<dyn Iterator<Item = Result<Row>> + Send>> {
        if self.runs.is_empty() {
            return Ok(Box::new(self.pending.into_iter().map(Ok)));
        }
        self.flush()?;
        self.reduce(true)?;
        Ok(Box::new(Merge::new(self.runs)?))
    }
}

/// A compact external merge for rebuilding only TTL accounting. An empty
/// payload is a deletion; JSON null is a present row without expiry.
pub(crate) struct ExpiryRows(Spool);

impl ExpiryRows {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(Spool::new(131072, 8 << 20)?))
    }

    pub(crate) fn put(&mut self, id: &str, expiry: Option<i64>) -> Result<()> {
        self.0
            .insert(id, serde_json::to_vec(&expiry).map_err(|_| damaged())?)
    }

    pub(crate) fn delete(&mut self, id: &str) -> Result<()> {
        self.0.insert(id, Vec::new())
    }

    pub(crate) fn visit(self, mut apply: impl FnMut(Option<i64>) -> Result<()>) -> Result<()> {
        for entry in self.0.sorted()? {
            let (_, bytes) = entry?;
            if !bytes.is_empty() {
                apply(serde_json::from_slice(&bytes).map_err(|_| damaged())?)?;
            }
        }
        Ok(())
    }
}

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("invalid temporary merge frame".into())
}

fn checksum(index: u64, id: &str, data: &[u8]) -> [u8; 4] {
    let mut crc = crc32fast::Hasher::new();
    crc.update(&index.to_le_bytes());
    crc.update(&(id.len() as u64).to_le_bytes());
    crc.update(id.as_bytes());
    crc.update(data);
    crc.finalize().to_le_bytes()
}

// A sorted stream may span multiple bounded files after a merge. Keep
// counts outside the files so truncating at a frame boundary is also fatal.
struct Run {
    dir: TempDir,
    // Fields drop in declaration order: unlink every part before returning
    // its space to other jobs, including on a failed merge or partial write.
    scratch: Scratch,
    depth: usize,
    rows: u64,
    files: u64,
    max_frame: usize,
}

impl Run {
    fn seal_part(out: &mut BufWriter<File>, reserved: u64) -> Result<()> {
        out.flush()?;
        if out.get_ref().metadata()?.len() != reserved {
            return Err(damaged());
        }
        Ok(())
    }

    fn write(
        limits: Limits,
        depth: usize,
        rows: impl Iterator<Item = Result<Row>>,
    ) -> Result<Self> {
        let mut builder = tempfile::Builder::new();
        builder.prefix("kallima-fold-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let mut run = Self {
            dir: builder.tempdir()?,
            scratch: Scratch::default(),
            depth,
            rows: 0,
            files: 1,
            max_frame: 0,
        };
        let mut out = BufWriter::new(File::create_new(run.dir.path().join("1"))?);
        let (mut count, mut bytes, mut reserved) = (0, 0, 0u64);
        for row in rows {
            crate::runtime::check_current_interrupt_now()?;
            let (id, data) = row?;
            let size = data.len() as u64;
            if size > limits.bytes {
                return Err(damaged());
            }
            if count == limits.rows || bytes > limits.bytes - size {
                Self::seal_part(&mut out, reserved)?;
                run.files += 1;
                out = BufWriter::new(File::create_new(
                    run.dir.path().join(run.files.to_string()),
                )?);
                (count, bytes, reserved) = (0, 0, 0);
            }
            // Capacity limits count operation payload. Disk admission counts
            // the exact same slices the writer is about to append.
            let id_len = (id.len() as u64).to_le_bytes();
            let data_len = size.to_le_bytes();
            let crc = checksum(run.rows, &id, &data);
            let frame: [&[u8]; 5] = [&id_len, id.as_bytes(), &data_len, &crc, &data];
            let disk_bytes = frame.iter().map(|part| part.len() as u64).sum();
            reserved = reserved.checked_add(disk_bytes).ok_or_else(damaged)?;
            run.scratch.reserve(disk_bytes)?;
            for part in frame {
                out.write_all(part)?;
            }
            run.max_frame = run.max_frame.max(data.len()).max(id.len());
            run.rows += 1;
            count += 1;
            bytes += size;
        }
        Self::seal_part(&mut out, reserved)?;
        Ok(run)
    }
}

struct Cursor {
    input: BufReader<File>,
    run: Run,
    part: u64,
    index: u64,
}

impl Cursor {
    fn open(run: Run) -> Result<Self> {
        Ok(Self {
            input: BufReader::new(File::open(run.dir.path().join("1"))?),
            run,
            part: 1,
            index: 0,
        })
    }

    fn length(&mut self) -> Result<usize> {
        let mut buf = [0; 8];
        self.input.read_exact(&mut buf)?;
        let len = u64::from_le_bytes(buf);
        if len > self.run.max_frame as u64 {
            return Err(damaged());
        }
        Ok(len as usize)
    }

    // Prefetch only the ID. The heap must not retain FAN_IN large documents.
    fn head(&mut self) -> Result<Option<String>> {
        let eof = self.input.fill_buf()?.is_empty();
        if self.index == self.run.rows {
            if !eof || self.part != self.run.files {
                return Err(damaged());
            }
            return Ok(None);
        }
        if eof {
            if self.part >= self.run.files {
                return Err(damaged());
            }
            self.part += 1;
            self.input =
                BufReader::new(File::open(self.run.dir.path().join(self.part.to_string()))?);
        }
        let mut id = vec![0; self.length()?];
        self.input.read_exact(&mut id)?;
        Ok(Some(String::from_utf8(id).map_err(|_| damaged())?))
    }

    fn body(&mut self, id: &str) -> Result<Vec<u8>> {
        let mut data = vec![0; self.length()?];
        let mut expected = [0; 4];
        self.input.read_exact(&mut expected)?;
        self.input.read_exact(&mut data)?;
        if checksum(self.index, id, &data) != expected {
            return Err(damaged());
        }
        self.index += 1;
        Ok(data)
    }
}

struct Merge {
    sources: Vec<Cursor>,
    heads: BinaryHeap<Reverse<(String, usize)>>,
}

impl Merge {
    fn new(runs: Vec<Run>) -> Result<Self> {
        let mut sources = Vec::new();
        let mut heads = BinaryHeap::new();
        for run in runs {
            let mut cursor = Cursor::open(run)?;
            if let Some(id) = cursor.head()? {
                heads.push(Reverse((id, sources.len())));
            }
            sources.push(cursor);
        }
        Ok(Self { sources, heads })
    }

    fn winner(&mut self) -> Result<Option<Row>> {
        while let Some(Reverse((id, i))) = self.heads.pop() {
            let data = self.sources[i].body(&id)?;
            if let Some(next) = self.sources[i].head()? {
                if next <= id {
                    return Err(damaged());
                }
                self.heads.push(Reverse((next, i)));
            }
            if self
                .heads
                .peek()
                .is_none_or(|Reverse((next, _))| *next != id)
            {
                return Ok(Some((id, data)));
            }
        }
        Ok(None)
    }
}

impl Iterator for Merge {
    type Item = Result<Row>;

    fn next(&mut self) -> Option<Self::Item> {
        let result = self.winner();
        if result.is_err() {
            self.heads.clear();
        }
        result.transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;

    fn delete(id: &str) -> WalOp {
        WalOp::Delete { id: id.into() }
    }

    fn upsert(id: &str, time: i64) -> WalOp {
        WalOp::Upsert {
            document: Document {
                id: id.into(),
                vector: Some(vec![0.125, -0.5]),
                expires_at_ms: Some(time + 1),
                updated_at_ms: time,
                ..Default::default()
            },
        }
    }

    fn size(op: &WalOp) -> Result<usize> {
        Ok(serde_json::to_vec(op).map_err(std::io::Error::other)?.len())
    }

    #[tokio::test]
    async fn foreground_limit_reclaims_files_and_reservations_on_failure() -> Result<()> {
        crate::storage::root_chain::with_scratch_limit(22, async {
            let mut spool = Spool::new(1, 128)?;
            spool.insert("a", vec![1])?;
            spool.insert("b", vec![2])?;
            let path = spool.runs[0].dir.path().to_owned();
            assert!(path.exists());
            assert!(matches!(
                spool.sorted(),
                Err(KallimaError::ResourceExhausted {
                    pool: "scan_scratch",
                    available: 0,
                    ..
                })
            ));
            assert!(!path.exists());
            // Retry inside the *same* scope. The second run is still open
            // when its owning iterator is dropped before the first row.
            let run = Run::write(
                Limits {
                    rows: 1,
                    bytes: 128,
                },
                0,
                std::iter::once(Ok(("a".into(), vec![1]))),
            )?;
            let retry = run.dir.path().to_owned();
            drop(Merge::new(vec![run])?);
            assert!(!retry.exists());
            Ok(())
        })
        .await
    }

    #[test]
    fn framed_lengths_cover_row_and_byte_rollovers_until_reader_drop() -> Result<()> {
        let limits = Limits { rows: 2, bytes: 5 };
        let rows = [("a", 1), ("b", 1), ("c", 4), ("雪", 2)]
            .into_iter()
            .map(|(id, n)| Ok((id.to_owned(), vec![0; n])));
        let run = Run::write(limits, 0, rows)?;
        let path = run.dir.path().to_owned();
        assert_eq!(run.files, 3);
        // Two u64 lengths, the UTF-8 ID, a u32 checksum and the payload.
        for (part, size) in [("1", 44), ("2", 25), ("3", 25)] {
            assert_eq!(path.join(part).metadata()?.len(), size);
        }
        let mut merge = Merge::new(vec![run])?;
        assert!(merge.next().transpose()?.is_some());
        assert!(path.exists());
        drop(merge);
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn multiple_levels_preserve_last_operation_including_tombstones_and_expiry() -> Result<()> {
        let mut spool = Spool::new(1, 4096)?;
        let expired = "雪\n\0";
        spool.push(upsert(expired, 900))?;
        spool.push(upsert("hidden", 10))?;
        let n = FAN_IN * FAN_IN;
        for i in (0..n).rev() {
            spool.push(delete(&format!("{i:03}")))?;
        }
        spool.push(delete("hidden"))?;
        spool.push(upsert(expired, 1))?;
        let rows = spool.finish()?.collect::<Result<Vec<_>>>()?;
        assert_eq!(rows.len(), n + 2);
        for (i, row) in rows[..n].iter().enumerate() {
            assert_eq!(key(row)?, format!("{i:03}"));
        }
        assert!(matches!(&rows[n], WalOp::Delete { id } if id == "hidden"));
        let WalOp::Upsert { document } = &rows[n + 1] else {
            return Err(damaged());
        };
        assert_eq!(document.id, expired);
        assert_eq!(document.expires_at_ms, Some(2));
        assert_eq!(document.vector, Some(vec![0.125, -0.5]));
        Ok(())
    }

    #[test]
    fn byte_limit_is_inclusive_and_independent_of_row_count() -> Result<()> {
        let bytes = size(&delete("a"))? as u64;
        let mut spool = Spool::new(100, bytes)?;
        spool.push(delete("b"))?;
        assert!(spool.runs.is_empty());
        spool.push(delete("a"))?;
        assert_eq!(spool.runs.len(), 1);
        let rows = spool.finish()?.collect::<Result<Vec<_>>>()?;
        assert_eq!(key(&rows[0])?, "a");
        assert_eq!(key(&rows[1])?, "b");
        let mut small = Spool::new(100, bytes - 1)?;
        assert!(matches!(
            small.push(delete("a")),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert!(small
            .push(WalOp::RecordAccess {
                entries: Vec::new()
            })
            .is_err());
        assert!(small.finish()?.next().is_none());
        Ok(())
    }

    #[test]
    fn damaged_overwritten_frame_and_boundary_truncation_abort_the_merge() -> Result<()> {
        for truncate in [false, true] {
            let mut spool = Spool::new(2, 4096)?;
            spool.push(upsert("a", 3))?;
            spool.push(delete("b"))?;
            spool.push(delete("a"))?;
            let path = spool.runs[0].dir.path().join("1");
            let mut bytes = std::fs::read(&path)?;
            if truncate {
                // Cut at the exact end of the first complete frame.
                bytes.truncate(8 + 1 + 8 + 4 + size(&upsert("a", 3))?);
            } else {
                bytes[8 + 1 + 8] ^= 1;
            }
            std::fs::write(&path, bytes)?;
            assert!(spool.finish()?.collect::<Result<Vec<_>>>().is_err());
            assert!(!path.exists());
        }
        Ok(())
    }
}
