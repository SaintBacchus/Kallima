use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use ulid::Ulid;

use crate::error::{KallimaError, Result};
use crate::types::{DistanceMetric, Document};

pub const KSEG_SCHEMA_VERSION: u32 = 1;
pub const SEG_META_FILE: &str = "seg_meta.json";
pub const DOCS_JSONL_FILE: &str = "docs.jsonl";
pub const DOCS_VEC_FILE: &str = "docs_vec.bin";
pub const DOCS_VEC_MAGIC: &[u8; 4] = b"KDVC";
pub const FT_ARTIFACT_FILE: &str = "ft.idx";
pub const VEC_ARTIFACT_FILE: &str = "vec.idx";

/// Self-describing metadata stored inside every `.kseg` bundle (inspired by Vortex).
/// Records exact `fulltext_engine` and `vector_engine` IDs so `EngineRegistry` can open
/// historical segments seamlessly even after switching or hand-rolling default engines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentMeta {
    pub schema_version: u32,
    pub seg_id: String,
    pub fulltext_engine: String,
    pub vector_engine: String,
    pub doc_count: usize,
    pub vector_count: usize,
    pub vector_dim: Option<usize>,
    pub distance_metric: DistanceMetric,
    pub wal_seq: u64,
    pub built_at_ms: i64,
}

/// Canonical JSONL projection without the inline `vector` float array (stored losslessly in `docs_vec.bin`).
#[derive(Serialize)]
struct DocJsonlRecord<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    attributes: &'a std::collections::BTreeMap<String, crate::types::AttrValue>,
    created_at_ms: i64,
    updated_at_ms: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at_ms: Option<i64>,
}

/// Packs `seg_meta.json`, compact text/metadata `docs.jsonl`, lossless binary `docs_vec.bin`,
/// and optional opaque FT/Vector artifacts into a single zstd-compressed `.kseg` archive file.
pub fn pack_kseg(
    meta: &SegmentMeta,
    docs: &[Document],
    ft_artifact: Option<&Path>,
    vec_artifact: Option<&Path>,
    output_kseg: &Path,
) -> Result<u64> {
    if let Some(parent) = output_kseg.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_dir = output_kseg.with_extension(format!("pack_{}", Ulid::new()));
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<u64> {
        // 1. Write seg_meta.json
        let meta_path = tmp_dir.join(SEG_META_FILE);
        let meta_bytes = serde_json::to_vec_pretty(meta)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?;
        fs::write(&meta_path, meta_bytes)?;

        // 2. Write lightweight `docs.jsonl` (without ASCII float arrays) + lossless binary `docs_vec.bin`
        let docs_path = tmp_dir.join(DOCS_JSONL_FILE);
        let mut vec_slots: Vec<i32> = Vec::with_capacity(docs.len());
        let mut vec_dim: Option<usize> = meta.vector_dim;
        let mut vec_count: u32 = 0;

        {
            let mut w = BufWriter::with_capacity(64 * 1024, File::create(&docs_path)?);
            for doc in docs {
                if let Some(ref v) = doc.vector {
                    if vec_dim.is_none() {
                        vec_dim = Some(v.len());
                    }
                    vec_slots.push(vec_count as i32);
                    vec_count += 1;
                } else {
                    vec_slots.push(-1);
                }
                let rec = DocJsonlRecord {
                    id: &doc.id,
                    text: doc.text.as_deref(),
                    attributes: &doc.attributes,
                    created_at_ms: doc.created_at_ms,
                    updated_at_ms: doc.updated_at_ms,
                    expires_at_ms: doc.expires_at_ms,
                };
                serde_json::to_writer(&mut w, &rec)
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                w.write_all(b"\n")?;
            }
            w.flush()?;
        }

        let vec_bin_path = tmp_dir.join(DOCS_VEC_FILE);
        let has_vec_bin = vec_count > 0 && vec_dim.unwrap_or(0) > 0;
        if has_vec_bin {
            let dim = vec_dim.unwrap_or(0) as u32;
            let mut vw = BufWriter::with_capacity(64 * 1024, File::create(&vec_bin_path)?);
            vw.write_all(DOCS_VEC_MAGIC)?;
            vw.write_all(&1u32.to_le_bytes())?;
            vw.write_all(&dim.to_le_bytes())?;
            vw.write_all(&(docs.len() as u32).to_le_bytes())?;
            vw.write_all(&vec_count.to_le_bytes())?;
            for &slot in &vec_slots {
                vw.write_all(&slot.to_le_bytes())?;
            }
            for doc in docs {
                if let Some(ref v) = doc.vector {
                    for &f in v {
                        vw.write_all(&f.to_le_bytes())?;
                    }
                }
            }
            vw.flush()?;
        }

        // 3. Stream everything into a single zstd-compressed tar archive.
        let out_file = File::create(output_kseg)?;
        let enc = zstd::Encoder::new(BufWriter::with_capacity(64 * 1024, out_file), 3)?;
        let mut tar_builder = tar::Builder::new(enc);

        tar_builder.append_path_with_name(&meta_path, SEG_META_FILE)?;
        tar_builder.append_path_with_name(&docs_path, DOCS_JSONL_FILE)?;
        if has_vec_bin {
            tar_builder.append_path_with_name(&vec_bin_path, DOCS_VEC_FILE)?;
        }

        if let Some(ft_path) = ft_artifact {
            if ft_path.is_file() {
                tar_builder.append_path_with_name(ft_path, FT_ARTIFACT_FILE)?;
            } else if ft_path.is_dir() {
                tar_builder.append_dir_all(FT_ARTIFACT_FILE, ft_path)?;
            }
        }

        if let Some(vec_path) = vec_artifact {
            if vec_path.is_file() {
                tar_builder.append_path_with_name(vec_path, VEC_ARTIFACT_FILE)?;
            } else if vec_path.is_dir() {
                tar_builder.append_dir_all(VEC_ARTIFACT_FILE, vec_path)?;
            }
        }

        let enc = tar_builder.into_inner()?;
        let mut inner = enc.finish()?;
        inner.flush()?;
        drop(inner);

        Ok(fs::metadata(output_kseg)?.len())
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

/// Unpacks a `.kseg` archive atomically into `target_dir`:
/// extracts into a sibling `.tmp_<ulid>` directory, validates `seg_meta.json`, and atomically
/// renames into place so crashes never leave half-written segment caches.
pub fn unpack_kseg_atomic(kseg_bytes: &[u8], target_dir: &Path) -> Result<SegmentMeta> {
    if let Some(parent) = target_dir.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp_name = format!(
        ".tmp_{}_{}",
        target_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("seg"),
        Ulid::new()
    );
    let tmp_dir = target_dir.with_file_name(tmp_name);
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<SegmentMeta> {
        let dec = zstd::Decoder::new(Cursor::new(kseg_bytes))?;
        let mut archive = tar::Archive::new(dec);
        archive.unpack(&tmp_dir)?;

        let meta_path = tmp_dir.join(SEG_META_FILE);
        let meta_bytes = fs::read(&meta_path).map_err(|e| {
            KallimaError::CorruptArtifact(format!("missing {SEG_META_FILE} in .kseg: {e}"))
        })?;
        let meta: SegmentMeta = serde_json::from_slice(&meta_bytes).map_err(|e| {
            KallimaError::CorruptArtifact(format!("corrupt {SEG_META_FILE} in .kseg: {e}"))
        })?;

        if target_dir.exists() {
            // Another concurrent unpack may have already materialized the exact same immutable seg_id.
            let _ = fs::remove_dir_all(&tmp_dir);
            return Ok(meta);
        }

        match fs::rename(&tmp_dir, target_dir) {
            Ok(()) => Ok(meta),
            Err(e) => {
                // Handle benign race if target_dir appeared concurrently.
                if target_dir.join(SEG_META_FILE).exists() {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    Ok(meta)
                } else {
                    Err(KallimaError::Io(e))
                }
            }
        }
    })();

    if res.is_err() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    res
}

pub fn read_segment_meta(seg_dir: &Path) -> Result<SegmentMeta> {
    let bytes = fs::read(seg_dir.join(SEG_META_FILE))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt seg_meta.json: {e}")))
}

/// Reads all canonical `Document` records from `seg_dir`, transparently re-attaching lossless
/// `f32` vectors from `docs_vec.bin` (while remaining backward-compatible with inline JSON vectors).
pub fn read_docs_jsonl(seg_dir: &Path) -> Result<Vec<Document>> {
    let path = seg_dir.join(DOCS_JSONL_FILE);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let reader = BufReader::new(File::open(path)?);
    let mut docs = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let doc: Document = serde_json::from_str(&line)
            .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt docs.jsonl line: {e}")))?;
        docs.push(doc);
    }

    let vec_path = seg_dir.join(DOCS_VEC_FILE);
    if vec_path.exists() {
        let raw = fs::read(&vec_path)?;
        if raw.len() < 20 || &raw[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs_vec.bin header".into(),
            ));
        }
        let dim = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let num_docs = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let num_vecs = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let slots_end = 20 + num_docs * 4;
        let expected_len = slots_end + num_vecs * dim * 4;
        if raw.len() < expected_len {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin payload".into(),
            ));
        }
        for (doc_idx, doc) in docs.iter_mut().enumerate().take(num_docs) {
            if doc.vector.is_some() {
                continue;
            }
            let so = 20 + doc_idx * 4;
            let slot = i32::from_le_bytes([raw[so], raw[so + 1], raw[so + 2], raw[so + 3]]);
            if slot >= 0 {
                let s = slot as usize;
                let base = slots_end + s * dim * 4;
                let mut v = Vec::with_capacity(dim);
                for d in 0..dim {
                    let fo = base + d * 4;
                    v.push(f32::from_le_bytes([
                        raw[fo],
                        raw[fo + 1],
                        raw[fo + 2],
                        raw[fo + 3],
                    ]));
                }
                doc.vector = Some(v);
            }
        }
    }

    Ok(docs)
}

pub fn ft_artifact_path(seg_dir: &Path) -> PathBuf {
    seg_dir.join(FT_ARTIFACT_FILE)
}

pub fn vec_artifact_path(seg_dir: &Path) -> PathBuf {
    seg_dir.join(VEC_ARTIFACT_FILE)
}

/// Computes total disk usage of a directory recursively (for Disk LRU accounting).
pub fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                total = total.saturating_add(dir_size_bytes(&path));
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}
