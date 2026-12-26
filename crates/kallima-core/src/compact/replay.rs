//! The merge keeps one winner per touched key. Reserve that state through
//! the lifetime of the CPU producer, including time parked during uploads.
use super::VectorSource;
use crate::cache::delta::{
    estimate_attr_heap_bytes, estimate_document_heap_bytes, estimate_edge_heap_bytes,
};
use crate::error::Result;
use crate::runtime::{MemoryManager, MemoryPoolKind, MemoryReservation};
use crate::storage::wal::WalOp;
use crate::types::{Document, EdgeRecord};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

pub(super) fn payload(op: &WalOp) -> u64 {
    let doc = |d: &Document| estimate_document_heap_bytes(d) - size_of::<Document>() - 64;
    let bytes = match op {
        WalOp::Upsert { document } => doc(document),
        WalOp::Supersede {
            new_document,
            old_id,
            idempotency_key,
            ..
        } => doc(new_document) + old_id.len() + idempotency_key.as_ref().map_or(0, String::len),
        WalOp::Patch { patch } => {
            patch.id.len()
                + patch.text.as_ref().map_or(0, String::len)
                + patch
                    .set_attributes
                    .iter()
                    .map(|(key, val)| key.len() + 48 + estimate_attr_heap_bytes(val))
                    .sum::<usize>()
                + patch
                    .unset_attributes
                    .iter()
                    .map(|key| size_of::<String>() + key.len())
                    .sum::<usize>()
        }
        WalOp::Delete { id } => id.len(),
        WalOp::RecordAccess { entries } => entries
            .iter()
            .map(|(id, _, _)| id.len() + size_of::<(String, u64, i64)>())
            .sum(),
        WalOp::UpsertEdges { edges } => edges.iter().map(estimate_edge_heap_bytes).sum(),
        WalOp::DeleteEdges { edge_ids } => edge_ids
            .iter()
            .map(|id| size_of::<String>() + id.len())
            .sum(),
    };
    bytes as u64
}

pub(super) fn batch_bytes(batch: &crate::storage::wal::WalBatch) -> u64 {
    let ops = &batch.ops;
    (ops.capacity() * size_of::<WalOp>()) as u64 + ops.iter().map(payload).sum::<u64>()
}

pub(super) fn key_bytes(id: &str) -> u64 {
    (size_of::<String>() + 48 + id.len()) as u64
}

pub(super) type Named = BTreeMap<String, VectorSource>;

pub(super) struct Replay {
    pub docs: BTreeMap<String, Document>,
    pub primary: HashMap<String, VectorSource>,
    pub named: HashMap<String, Named>,
    pub inherited: HashMap<String, (usize, u32)>,
    pub deletes: HashSet<String>,
    pub accesses: HashMap<String, (u64, i64)>,
    pub edges: BTreeMap<String, EdgeRecord>,
    pub tombstones: HashSet<String>,
    pub held: MemoryReservation,
}

impl Replay {
    pub fn new(memory: &Arc<MemoryManager>) -> Result<Self> {
        Ok(Self {
            docs: BTreeMap::new(),
            primary: HashMap::new(),
            named: HashMap::new(),
            inherited: HashMap::new(),
            deletes: HashSet::new(),
            accesses: HashMap::new(),
            edges: BTreeMap::new(),
            tombstones: HashSet::new(),
            held: memory.try_reserve(MemoryPoolKind::CompactionSpill, 0)?,
        })
    }

    fn row_bytes(&self, id: &str) -> u64 {
        let key = key_bytes(id);
        let Some(doc) = self.docs.get(id) else {
            return if self.deletes.contains(id) || self.accesses.contains_key(id) {
                key
            } else {
                0
            };
        };
        let mut bytes = estimate_document_heap_bytes(doc) as u64 + key;
        if self.primary.contains_key(id) {
            bytes += key;
        }
        if self.inherited.contains_key(id) {
            bytes += key;
        }
        if let Some(slots) = self.named.get(id) {
            bytes += key + slots.keys().map(|space| key_bytes(space)).sum::<u64>();
        }
        bytes
    }

    /// Changes in this scratch overlay are private. Admission failure aborts
    /// the entire compaction before the next row or any publication.
    pub fn change(&mut self, id: &str, apply: impl FnOnce(&mut Self)) -> Result<()> {
        let before = self.row_bytes(id);
        apply(self);
        self.held
            .resize(self.held.bytes() - before + self.row_bytes(id))
    }

    pub async fn promote(
        &mut self,
        inputs: &[super::WorkingSegment],
        id: &str,
        catalog: &crate::schema::ColumnCatalog,
        now_ms: i64,
        update: impl FnOnce(&mut Document),
    ) -> Result<()> {
        for (seg_idx, input) in inputs.iter().enumerate().rev() {
            let Some(meta) = input.docs.get_meta(id) else {
                continue;
            };
            if input.orig_del.contains(meta.doc_idx) {
                continue;
            }
            if let Some(mut doc) = input
                .docs
                .load_merge_base(id, meta.doc_idx, catalog)
                .await?
            {
                if doc.is_alive(now_ms) {
                    update(&mut doc);
                    if let Some(&(count, ts)) = self.accesses.get(id) {
                        doc.access_count = doc.access_count.saturating_add(count);
                        doc.last_accessed_at_ms =
                            Some(doc.last_accessed_at_ms.map_or(ts, |p| p.max(ts)));
                    }
                    self.inherit(doc, seg_idx, meta.doc_idx)?;
                }
            }
            break;
        }
        Ok(())
    }

    fn inherit(&mut self, doc: Document, seg_idx: usize, doc_idx: u32) -> Result<()> {
        let id = &doc.id;
        debug_assert!(!self.docs.contains_key(id) && !self.deletes.contains(id));
        let bytes = estimate_document_heap_bytes(&doc) as u64 + 3 * key_bytes(id);
        self.held
            .resize(self.held.bytes() - self.row_bytes(id) + bytes)?;
        self.accesses.remove(id);
        self.primary
            .insert(id.clone(), VectorSource::SegmentSlot { seg_idx, doc_idx });
        self.inherited.insert(id.clone(), (seg_idx, doc_idx));
        self.docs.insert(id.clone(), doc);
        Ok(())
    }

    pub fn access(&mut self, id: String, count: u64, timestamp: i64) -> Result<()> {
        if count == 0 || self.deletes.contains(&id) {
            return Ok(());
        }
        if let Some(doc) = self.docs.get_mut(&id) {
            doc.access_count = doc.access_count.saturating_add(count);
            doc.last_accessed_at_ms = Some(
                doc.last_accessed_at_ms
                    .map_or(timestamp, |t| t.max(timestamp)),
            );
        } else if let Some((delta, time)) = self.accesses.get_mut(&id) {
            *delta = delta.saturating_add(count);
            *time = (*time).max(timestamp);
        } else {
            self.held.grow(key_bytes(&id))?;
            self.accesses.insert(id, (count, timestamp));
        }
        Ok(())
    }

    pub fn edge(&mut self, id: String, new: Option<EdgeRecord>) -> Result<()> {
        let bytes = |edge: &EdgeRecord| estimate_edge_heap_bytes(edge) as u64 + 2 * key_bytes(&id);
        let old_bytes = self.edges.get(&id).map_or_else(
            || {
                if self.tombstones.contains(&id) {
                    2 * key_bytes(&id)
                } else {
                    0
                }
            },
            bytes,
        );
        let next_bytes = new.as_ref().map_or_else(|| 2 * key_bytes(&id), bytes);
        self.held
            .resize(self.held.bytes() - old_bytes + next_bytes)?;
        if let Some(edge) = new {
            self.tombstones.remove(&id);
            self.edges.insert(id, edge);
        } else {
            self.edges.remove(&id);
            self.tombstones.insert(id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KallimaError;

    fn row(id: &str, len: usize) -> Document {
        Document {
            id: id.to_string(),
            text: Some("x".repeat(len)),
            ..Default::default()
        }
    }

    #[test]
    fn inheritance_admits_the_body_once_and_rejects_the_next_winner() -> Result<()> {
        let mem = MemoryManager::new(16 << 10);
        let mut overlay = Replay::new(&mem)?;
        overlay.access("a".into(), 2, 5)?;
        overlay.inherit(row("a", 10 << 10), 1, 17)?;
        let held = mem.used_bytes();
        assert_eq!(held, overlay.row_bytes("a"));
        assert!(held > 10 << 10);
        assert!(matches!(
            overlay.inherit(row("b", 10 << 10), 0, 1),
            Err(KallimaError::ResourceExhausted {
                pool: "compaction_spill",
                ..
            })
        ));
        assert_eq!(overlay.docs.len(), 1);
        assert_eq!(mem.used_bytes(), held);
        drop(overlay);
        assert_eq!(mem.used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn repeated_replacements_charge_only_active_values_and_spill_locators() -> Result<()> {
        let mem = MemoryManager::new(8192);
        let mut overlay = Replay::new(&mem)?;
        overlay.edge("e".into(), None)?;
        for n in 0..64 {
            overlay.change("a", |r| {
                r.docs.insert("a".into(), row("a", n * 10));
                let slot = VectorSource::SpillOffset {
                    offset: 0,
                    dim: 1 << 20,
                };
                r.primary.insert("a".into(), slot);
                r.named
                    .insert("a".into(), BTreeMap::from([("extra".to_owned(), slot)]));
            })?;
            assert_eq!(
                mem.used_bytes(),
                overlay.row_bytes("a") + 2 * key_bytes("e")
            );
            overlay.edge(
                "e".into(),
                Some(EdgeRecord {
                    id: "e".to_owned(),
                    src: "x".repeat(200),
                    ..Default::default()
                }),
            )?;
            overlay.edge("e".into(), None)?;
            assert_eq!(
                mem.used_bytes(),
                overlay.row_bytes("a") + 2 * key_bytes("e")
            );
        }
        drop(overlay);
        assert_eq!(mem.used_bytes(), 0);
        Ok(())
    }
}
