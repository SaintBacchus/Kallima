use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{KallimaError, Result};
use crate::storage::kseg::{DOCS_JSONL_FILE, DOCS_VEC_FILE, DOCS_VEC_MAGIC};
use crate::types::Document;

#[derive(Debug, Clone, Copy)]
pub struct DocMetaSlot {
    pub doc_idx: u32,
    pub offset: u64,
    pub len: u32,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

struct MmapVecSidecar {
    mmap: Mmap,
    dim: usize,
    num_docs: usize,
    slots_end: usize,
}

impl MmapVecSidecar {
    fn open(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 20 {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin header".into(),
            ));
        }
        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        if &mmap[0..4] != DOCS_VEC_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid docs_vec.bin magic".into(),
            ));
        }
        let dim = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]) as usize;
        let num_docs = u32::from_le_bytes([mmap[12], mmap[13], mmap[14], mmap[15]]) as usize;
        let num_vecs = u32::from_le_bytes([mmap[16], mmap[17], mmap[18], mmap[19]]) as usize;
        let slots_end = 20 + num_docs * 4;
        if mmap.len() < slots_end + num_vecs * dim * 4 {
            return Err(KallimaError::CorruptArtifact(
                "truncated docs_vec.bin body".into(),
            ));
        }
        Ok(Some(Self {
            mmap,
            dim,
            num_docs,
            slots_end,
        }))
    }

    fn raw_vector_bytes(&self, doc_idx: usize) -> Option<&[u8]> {
        if doc_idx >= self.num_docs {
            return None;
        }
        let so = 20 + doc_idx * 4;
        let slot = i32::from_le_bytes([
            self.mmap[so],
            self.mmap[so + 1],
            self.mmap[so + 2],
            self.mmap[so + 3],
        ]);
        if slot < 0 {
            return None;
        }
        let base = self.slots_end + (slot as usize) * self.dim * 4;
        let end = base + self.dim * 4;
        if end > self.mmap.len() {
            return None;
        }
        Some(&self.mmap[base..end])
    }

    fn read_vector(&self, doc_idx: usize) -> Option<Vec<f32>> {
        let bytes = self.raw_vector_bytes(doc_idx)?;
        let mut out = Vec::with_capacity(self.dim);
        for d in 0..self.dim {
            let fo = d * 4;
            out.push(f32::from_le_bytes([
                bytes[fo],
                bytes[fo + 1],
                bytes[fo + 2],
                bytes[fo + 3],
            ]));
        }
        Some(out)
    }
}

/// Lightweight header-only deserialization when scanning `docs.jsonl` on segment open,
/// avoiding allocating `text` or `attributes` on the heap for all N documents.
#[derive(Deserialize)]
struct DocHeaderOnly {
    id: String,
    created_at_ms: i64,
    updated_at_ms: i64,
    expires_at_ms: Option<i64>,
}

/// Zero-copy `mmap`-backed document lookup over `docs.jsonl` + lazy `docs_vec.bin`.
/// Keeps per-hot-namespace RAM minimal on 2C2G hosts: full documents are only parsed for final Top-K hits.
pub struct MmapDocStore {
    mmap: Option<Mmap>,
    vec_sidecar: Option<MmapVecSidecar>,
    index: HashMap<String, DocMetaSlot>,
}

impl MmapDocStore {
    pub fn open(seg_dir: &Path) -> Result<Self> {
        let path = seg_dir.join(DOCS_JSONL_FILE);
        if !path.exists() {
            return Ok(Self {
                mmap: None,
                vec_sidecar: None,
                index: HashMap::new(),
            });
        }
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(Self {
                mmap: None,
                vec_sidecar: None,
                index: HashMap::new(),
            });
        }

        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        let vec_sidecar = MmapVecSidecar::open(&seg_dir.join(DOCS_VEC_FILE))?;
        let mut index = HashMap::new();
        let bytes = &mmap[..];
        let mut start = 0usize;
        let mut doc_idx = 0u32;

        while start < bytes.len() {
            let rel_end = bytes[start..]
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(bytes.len() - start);
            let line = &bytes[start..start + rel_end];
            if !line.is_empty() {
                let hdr: DocHeaderOnly = serde_json::from_slice(line).map_err(|e| {
                    KallimaError::CorruptArtifact(format!("corrupt docs.jsonl header: {e}"))
                })?;
                index.insert(
                    hdr.id,
                    DocMetaSlot {
                        doc_idx,
                        offset: start as u64,
                        len: rel_end as u32,
                        created_at_ms: hdr.created_at_ms,
                        updated_at_ms: hdr.updated_at_ms,
                        expires_at_ms: hdr.expires_at_ms,
                    },
                );
                doc_idx += 1;
            }
            start += rel_end + 1;
        }

        Ok(Self {
            mmap: Some(mmap),
            vec_sidecar,
            index,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn has_lossless_vectors(&self) -> bool {
        self.vec_sidecar.is_some()
    }

    #[inline]
    pub fn get_meta(&self, doc_id: &str) -> Option<DocMetaSlot> {
        self.index.get(doc_id).copied()
    }

    pub fn iter_meta(&self) -> impl Iterator<Item = (&str, DocMetaSlot)> {
        self.index.iter().map(|(k, &v)| (k.as_str(), v))
    }

    /// Zero-allocation exact lossless `f32` similarity scoring directly over `docs_vec.bin` mmap bytes.
    /// For `Cosine`, `q_prepared` must already be L2-normalized (`||q_prepared||_2 == 1`).
    #[inline]
    pub fn score_doc_exact(
        &self,
        doc_id: &str,
        q_prepared: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let vc = self.vec_sidecar.as_ref()?;
        if vc.dim != q_prepared.len() {
            return None;
        }
        let slot = self.index.get(doc_id)?;
        let raw_bytes = vc.raw_vector_bytes(slot.doc_idx as usize)?;
        Some(match metric {
            crate::types::DistanceMetric::Cosine => {
                crate::simd::cosine_unit_q_f32_bytes(q_prepared, raw_bytes)
            }
            crate::types::DistanceMetric::Dot => crate::simd::dot_f32_bytes(q_prepared, raw_bytes),
            crate::types::DistanceMetric::L2 => {
                -crate::simd::l2_sq_f32_bytes(q_prepared, raw_bytes)
            }
        })
    }

    pub fn load_doc(&self, doc_id: &str) -> Result<Option<Document>> {
        self.load_doc_with_vector(doc_id, false)
    }

    pub fn load_doc_with_vector(
        &self,
        doc_id: &str,
        include_vector: bool,
    ) -> Result<Option<Document>> {
        let Some(slot) = self.index.get(doc_id) else {
            return Ok(None);
        };
        let Some(ref mmap) = self.mmap else {
            return Ok(None);
        };
        let s = slot.offset as usize;
        let e = s + (slot.len as usize);
        let mut doc: Document = serde_json::from_slice(&mmap[s..e])
            .map_err(|err| KallimaError::CorruptArtifact(format!("corrupt doc {doc_id}: {err}")))?;
        if include_vector && doc.vector.is_none() {
            if let Some(ref vc) = self.vec_sidecar {
                doc.vector = vc.read_vector(slot.doc_idx as usize);
            }
        }
        Ok(Some(doc))
    }
}
