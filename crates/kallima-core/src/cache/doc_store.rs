use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{KallimaError, Result};
use crate::storage::kseg::DOCS_JSONL_FILE;
use crate::types::Document;

#[derive(Debug, Clone, Copy)]
pub struct DocMetaSlot {
    pub offset: u64,
    pub len: u32,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

/// Lightweight header-only deserialization when scanning `docs.jsonl` on segment open,
/// avoiding allocating `text`, `vector`, or `attributes` on the heap for all N documents.
#[derive(Deserialize)]
struct DocHeaderOnly {
    id: String,
    created_at_ms: i64,
    updated_at_ms: i64,
    expires_at_ms: Option<i64>,
}

/// Zero-copy `mmap`-backed document lookup over `docs.jsonl`.
/// Keeps per-hot-namespace RAM minimal on 2C2G hosts: full documents are only parsed for final Top-K hits.
pub struct MmapDocStore {
    mmap: Option<Mmap>,
    index: HashMap<String, DocMetaSlot>,
}

impl MmapDocStore {
    pub fn open(seg_dir: &Path) -> Result<Self> {
        let path = seg_dir.join(DOCS_JSONL_FILE);
        if !path.exists() {
            return Ok(Self {
                mmap: None,
                index: HashMap::new(),
            });
        }
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(Self {
                mmap: None,
                index: HashMap::new(),
            });
        }

        // SAFETY: Unpacked segment directories are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut index = HashMap::new();
        let bytes = &mmap[..];
        let mut start = 0usize;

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
                        offset: start as u64,
                        len: rel_end as u32,
                        created_at_ms: hdr.created_at_ms,
                        updated_at_ms: hdr.updated_at_ms,
                        expires_at_ms: hdr.expires_at_ms,
                    },
                );
            }
            start += rel_end + 1;
        }

        Ok(Self {
            mmap: Some(mmap),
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
    pub fn get_meta(&self, doc_id: &str) -> Option<DocMetaSlot> {
        self.index.get(doc_id).copied()
    }

    pub fn iter_meta(&self) -> impl Iterator<Item = (&str, DocMetaSlot)> {
        self.index.iter().map(|(k, &v)| (k.as_str(), v))
    }

    pub fn load_doc(&self, doc_id: &str) -> Result<Option<Document>> {
        let Some(slot) = self.index.get(doc_id) else {
            return Ok(None);
        };
        let Some(ref mmap) = self.mmap else {
            return Ok(None);
        };
        let s = slot.offset as usize;
        let e = s + (slot.len as usize);
        let doc: Document = serde_json::from_slice(&mmap[s..e])
            .map_err(|err| KallimaError::CorruptArtifact(format!("corrupt doc {doc_id}: {err}")))?;
        Ok(Some(doc))
    }
}
