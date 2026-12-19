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

/// Packs `seg_meta.json`, canonical `docs.jsonl`, and optional opaque FT/Vector artifacts
/// into a single zstd-compressed `.kseg` archive file.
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

        // 2. Write canonical docs.jsonl (enables lossless rebuild on engine swap)
        let docs_path = tmp_dir.join(DOCS_JSONL_FILE);
        {
            let mut w = BufWriter::with_capacity(64 * 1024, File::create(&docs_path)?);
            for doc in docs {
                serde_json::to_writer(&mut w, doc)
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                w.write_all(b"\n")?;
            }
            w.flush()?;
        }

        // 3. Stream everything into a single zstd-compressed tar archive.
        let out_file = File::create(output_kseg)?;
        let enc = zstd::Encoder::new(BufWriter::with_capacity(64 * 1024, out_file), 3)?;
        let mut tar_builder = tar::Builder::new(enc);

        tar_builder.append_path_with_name(&meta_path, SEG_META_FILE)?;
        tar_builder.append_path_with_name(&docs_path, DOCS_JSONL_FILE)?;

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
