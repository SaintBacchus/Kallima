//! Merge ID locators before hydrating a document or any of its vectors.
//! The manifest is oldest first. WAL takes precedence over every segment.
use super::{ScopedBuildDir, WorkingSegment};
use crate::error::{KallimaError, Result};
use crate::types::Document;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const RUN_ROWS: usize = 16_384;
const FAN_IN: usize = 16;
const WAL: usize = usize::MAX;
type Row<'a> = (Cow<'a, str>, usize, u32);
type Input<'a> = Box<dyn Iterator<Item = Result<Row<'a>>> + Send + 'a>;
type Winner = (String, Option<(usize, u32)>);

struct Merge<'a> {
    inputs: Vec<Input<'a>>,
    heads: BinaryHeap<Reverse<(Row<'a>, usize)>>,
}

impl<'a> Merge<'a> {
    fn new(inputs: Vec<Input<'a>>) -> Result<Self> {
        let mut merge = Self {
            heads: BinaryHeap::with_capacity(inputs.len()),
            inputs,
        };
        for i in 0..merge.inputs.len() {
            merge.advance(i)?;
        }
        Ok(merge)
    }

    fn advance(&mut self, i: usize) -> Result<()> {
        if let Some(row) = self.inputs[i].next() {
            self.heads.push(Reverse((row?, i)));
        }
        Ok(())
    }

    fn winner(&mut self) -> Result<Option<Row<'a>>> {
        let Some(Reverse((mut row, i))) = self.heads.pop() else {
            return Ok(None);
        };
        self.advance(i)?;
        // Equal IDs leave the min-heap in increasing segment order. Only
        // the final version may participate in the caller's TTL check.
        while let Some(Reverse((next, _))) = self.heads.peek() {
            if next.0 != row.0 {
                break;
            }
            if let Some(Reverse((newer, i))) = self.heads.pop() {
                row = newer;
                self.advance(i)?;
            }
        }
        Ok(Some(row))
    }
}

impl<'a> Iterator for Merge<'a> {
    type Item = Result<Row<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        let result = self.winner();
        if result.is_err() {
            self.heads.clear();
        }
        result.transpose()
    }
}

// Only the out-of-order fallback needs disk. Each run contains locators,
// never document bodies. JSON escapes arbitrary UTF-8 IDs including newlines.
struct Run {
    path: PathBuf,
    depth: usize,
    rows: u64,
    max_line: u64,
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Run {
    fn checksum(index: u64, bytes: &[u8]) -> [u8; 4] {
        let mut crc = crc32fast::Hasher::new();
        crc.update(&index.to_le_bytes());
        crc.update(bytes);
        crc.finalize().to_le_bytes()
    }

    fn write<'a>(
        scratch: &ScopedBuildDir,
        depth: usize,
        rows: impl Iterator<Item = Result<Row<'a>>>,
    ) -> Result<Self> {
        scratch.checkpoint()?;
        let path = scratch
            .path
            .join(format!("merge-{}.run", ulid::Ulid::new()));
        let file = File::create_new(&path)?;
        let mut run = Self {
            path,
            depth,
            rows: 0,
            max_line: 0,
        };
        let mut out = BufWriter::new(file);
        let mut line = Vec::new();
        for row in rows {
            line.clear();
            serde_json::to_writer(&mut line, &row?)
                .map_err(|e| KallimaError::Serialization(e.to_string()))?;
            line.push(b'\n');
            scratch.extend(line.len() as u64 + 4)?;
            out.write_all(&Self::checksum(run.rows, &line))?;
            out.write_all(&line)?;
            run.rows += 1;
            run.max_line = run.max_line.max(line.len() as u64);
        }
        out.flush()?;
        Ok(run)
    }

    fn read<'a>(self) -> Result<Input<'a>> {
        let mut file = BufReader::new(File::open(&self.path)?);
        let mut line = Vec::new();
        Ok(Box::new((0..self.rows).map(move |i| {
            // Check a locator before it can be used as a segment index.
            // A missing delimiter must not load the rest of the run.
            let mut expected = [0; 4];
            file.read_exact(&mut expected)?;
            line.clear();
            (&mut file)
                .take(self.max_line)
                .read_until(b'\n', &mut line)?;
            if Self::checksum(i, &line) != expected {
                return Err(KallimaError::CorruptArtifact(
                    "merge run checksum mismatch".into(),
                ));
            }
            let (id, seg, idx): (String, usize, u32) = serde_json::from_slice(&line)
                .map_err(|e| KallimaError::CorruptArtifact(format!("invalid merge run: {e}")))?;
            Ok((Cow::Owned(id), seg, idx))
        })))
    }
}

// Carry full groups up one level as they arrive. Only O(log n) closed
// files and at most FAN_IN open run readers are needed, even for old imports.
fn reduce(runs: &mut Vec<Run>, scratch: &ScopedBuildDir, finish: bool) -> Result<()> {
    while runs.len() >= FAN_IN {
        let start = runs.len() - FAN_IN;
        let depth = runs[start].depth;
        if !finish && runs[start..].iter().any(|r| r.depth != depth) {
            break;
        }
        let group = runs.drain(start..).map(Run::read).collect::<Result<_>>()?;
        runs.push(Run::write(scratch, depth + 1, Merge::new(group)?)?);
    }
    Ok(())
}

pub(super) fn ordered<'a>(
    segs: &'a [WorkingSegment],
    start: usize,
    wal: &'a BTreeMap<String, Document>,
    scratch: &ScopedBuildDir,
) -> Result<impl Iterator<Item = Result<Winner>> + 'a> {
    let mut inputs: Vec<Input<'a>> = Vec::new();
    let mut runs = Vec::new();
    let mut chunk: Vec<Row<'a>> = Vec::new();
    for (seg, entry) in segs.iter().enumerate().skip(start) {
        let mask = &entry.working_del;
        if let Some(kcol) = entry.docs.kcol() {
            // Mixed columns use the same block size, even in the catalog-only pass.
            kcol.check_page_layout()?;
            let ids = (0..kcol.len() as u32).map(|idx| kcol.doc_id(idx));
            if ids.is_sorted_by(|a, b| a < b) {
                let rows = (0..kcol.len() as u32)
                    .filter(move |&idx| !mask.contains(idx))
                    .map(move |idx| Ok((Cow::Borrowed(kcol.doc_id(idx)), seg, idx)));
                inputs.push(Box::new(rows));
                continue;
            }
        }
        // Unordered KCOL or legacy JSONL. Match the store's canonical row
        // for duplicate IDs so hydration and vector slot selection agree.
        for (id, meta) in entry.docs.iter_meta() {
            if !mask.contains(meta.doc_idx) {
                chunk.push((Cow::Borrowed(id), seg, meta.doc_idx));
                if chunk.len() == RUN_ROWS {
                    chunk.sort_unstable();
                    runs.push(Run::write(scratch, 0, chunk.drain(..).map(Ok))?);
                    reduce(&mut runs, scratch, false)?;
                }
            }
        }
    }
    reduce(&mut runs, scratch, true)?;
    for run in runs {
        inputs.push(run.read()?);
    }
    chunk.sort_unstable();
    inputs.push(Box::new(chunk.into_iter().map(Ok)));
    inputs.push(Box::new(
        wal.keys()
            .map(|id| Ok((Cow::Borrowed(id.as_str()), WAL, 0))),
    ));
    Ok(Merge::new(inputs)?.map(|row| {
        let (id, seg, idx) = row?;
        Ok((id.into_owned(), (seg != WAL).then_some((seg, idx))))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::doc_store::MmapDocStore;
    use crate::storage::kcol::write_kcol;
    use crate::storage::kseg::{DOCS_JSONL_FILE, DOCS_KCOL_FILE};
    use crate::storage::manifest::SegmentRef;
    use std::path::Path;

    fn segment(dir: &Path, name: &str, ids: &[&str], legacy: bool) -> Result<WorkingSegment> {
        let dir = dir.join(name);
        std::fs::create_dir(&dir)?;
        let rows = ids.iter().map(|&id| Document {
            id: id.into(),
            text: Some(format!("{name}/{id}")),
            ..Default::default()
        });
        if legacy {
            let mut file = File::create(dir.join(DOCS_JSONL_FILE))?;
            for doc in rows {
                serde_json::to_writer(&mut file, &doc).map_err(std::io::Error::other)?;
                writeln!(file)?;
            }
        } else {
            write_kcol(&rows.collect::<Vec<_>>(), &dir.join(DOCS_KCOL_FILE))?;
        }
        Ok(WorkingSegment {
            seg_ref: SegmentRef {
                seg_id: name.into(),
                fulltext_engine: String::new(),
                vector_engine: String::new(),
                tokenizer_id: String::new(),
                size_bytes: 0,
                docs_tail_bytes: None,
                vector_nlist: None,
                scalar_summary: None,
                doc_count: ids.len(),
                level: 0,
                del_gen: 0,
                deleted_count: 0,
            },
            docs: MmapDocStore::open(&dir)?,
            orig_del: Default::default(),
            working_del: Default::default(),
            has_edges: false,
            lease: None,
        })
    }

    #[test]
    fn suffix_merges_sorted_disordered_and_legacy_rows_with_physical_masks() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let mut segs = [
            segment(dir, "prefix", &["excluded"], false)?,
            segment(
                dir,
                "sorted",
                &["a", "b", "dup", "masked", "wal", "雪"],
                false,
            )?,
            segment(
                dir,
                "unordered",
                &["wal", "masked", "dup", "c", "dup"],
                false,
            )?,
            segment(dir, "legacy", &["雪", "q", "b", "c"], true)?,
        ];
        segs[2].working_del.insert(1);
        segs[3].working_del.insert(3);
        let wal = BTreeMap::from([
            ("wal".into(), Document::default()),
            ("z".into(), Document::default()),
        ]);
        let (runs, _) = ScopedBuildDir::test(dir, 1 << 20)?;
        let rows = ordered(&segs, 1, &wal, &runs)?.collect::<Result<Vec<_>>>()?;
        assert_eq!(
            rows,
            [
                ("a".into(), Some((1, 0))),
                ("b".into(), Some((3, 2))),
                ("c".into(), Some((2, 3))),
                ("dup".into(), Some((2, 4))),
                ("masked".into(), Some((1, 3))),
                ("q".into(), Some((3, 1))),
                ("wal".into(), None),
                ("z".into(), None),
                ("雪".into(), Some((3, 0))),
            ]
        );
        Ok(())
    }

    #[test]
    fn catalog_pass_skips_text_and_output_pass_keeps_interleaved_readers_separate() -> Result<()> {
        use super::super::chunks::{MergePages, Source};
        let tmp = tempfile::tempdir()?;
        let segs = [
            segment(tmp.path(), "left", &["a", "c", "e"], false)?,
            segment(tmp.path(), "right", &["f", "b", "d"], false)?,
            segment(tmp.path(), "json", &["g"], true)?,
        ];
        let catalog = crate::schema::ColumnCatalog::default();
        let wal = BTreeMap::new();
        let source = Source {
            segments: &segs,
            wal: &wal,
            catalog: &catalog,
            now: 0,
        };
        let mut pages = MergePages::default();
        let mut seen = Vec::new();
        let (runs, _) = ScopedBuildDir::test(tmp.path(), 1 << 20)?;
        for row in ordered(&segs, 0, &wal, &runs)? {
            let (id, slot) = row?;
            let mut stats = source.live(&id, slot, None)?.unwrap().into_owned();
            assert!(stats.text.is_none());
            let full = source.live(&id, slot, Some(&mut pages))?.unwrap();
            let prefix = ["left", "right", "json"][slot.unwrap().0];
            stats.text = Some(format!("{prefix}/{id}"));
            assert_eq!(stats, *full);
            seen.push(id);
        }
        assert_eq!(seen, ["a", "b", "c", "d", "e", "f", "g"]);
        assert!(source.live("c", Some((0, 0)), Some(&mut pages)).is_err());
        Ok(())
    }

    #[test]
    fn run_budget_rejected_before_writing_a_record() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (stage, cache) = ScopedBuildDir::test(tmp.path(), 1)?;
        let row = (Cow::Borrowed("雪"), 0, 1);
        assert!(matches!(
            Run::write(&stage, 0, std::iter::once(Ok(row))),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(stage.path.read_dir()?.count(), 0);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn bounded_run_merge_preserves_ids_rejects_truncation_and_cleans_up() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (stage, _) = ScopedBuildDir::test(tmp.path(), 1 << 20)?;
        let dir = &stage;
        let mut runs = Vec::new();
        for seg in 0..FAN_IN {
            let row = (Cow::Borrowed("雪\n\0"), seg, 42);
            runs.push(Run::write(dir, 0, std::iter::once(Ok(row)))?);
        }
        reduce(&mut runs, dir, false)?;
        assert_eq!(runs.len(), 1);
        let run = runs.remove(0);
        let rows = run.read()?.collect::<Result<Vec<_>>>()?;
        assert_eq!(rows, [(Cow::Borrowed("雪\n\0"), FAN_IN - 1, 42)]);
        let damaged = Run::write(dir, 0, rows.into_iter().map(Ok))?;
        File::create(&damaged.path)?;
        assert!(damaged.read()?.collect::<Result<Vec<_>>>().is_err());
        assert_eq!(dir.path.read_dir()?.count(), 0);
        Ok(())
    }
}
