//! Order old partial edits by (ID, ordinal). Routed rows are already
//! materialized, so a common last ordinal keeps just the newest per ID.
use super::*;
use crate::cache::delta::DeltaOverlay;
use crate::runtime::check_current_interrupt_now as check;
use crate::storage::{manifest::Manifest, root_chain::Spool};
use crate::AttrValue;

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("invalid scan operation".into())
}

fn attributes(op: &mut WalOp) -> Option<&mut BTreeMap<String, AttrValue>> {
    match op {
        WalOp::Upsert { document }
        | WalOp::Supersede {
            new_document: document,
            ..
        } => Some(&mut document.attributes),
        WalOp::Patch { patch } => Some(&mut patch.set_attributes),
        _ => None,
    }
}

#[derive(Serialize, Deserialize)]
struct Edit {
    op: WalOp,
    time: i64,
    floats: Vec<(String, u64)>,
}

fn add(
    rows: &mut Spool,
    start: Option<&str>,
    ordinal: u64,
    time: i64,
    mut op: WalOp,
) -> Result<()> {
    check()?;
    // JSON's default decimal parser need not round-trip an exact f64.
    let mut floats = Vec::new();
    if let Some(attrs) = attributes(&mut op) {
        attrs.retain(|name, value| {
            if let AttrValue::F64(v) = value {
                floats.push((name.clone(), v.to_bits()));
                return false;
            }
            true
        });
    }
    let edit = Edit { op, time, floats };
    let mut save = |id: &str| {
        if start.is_some_and(|lo| id < lo) {
            return Ok(());
        }
        // NUL escapes to 00 01. The 00 00 terminator sorts before any
        // continuation and keeps arbitrary UTF-8 IDs distinct.
        let key = format!("{}\0\0{ordinal:016x}", id.replace('\0', "\0\x01"));
        rows.insert(&key, serde_json::to_vec(&edit).map_err(|_| damaged())?)
    };
    match &edit.op {
        WalOp::Upsert { document } => save(&document.id),
        WalOp::Delete { id } => save(id),
        WalOp::Patch { patch } => save(&patch.id),
        WalOp::Supersede {
            old_id,
            new_document,
            ..
        } => {
            save(old_id)?;
            save(&new_document.id)
        }
        WalOp::RecordAccess { entries } if entries.len() == 1 => save(&entries[0].0),
        _ => Err(damaged()),
    }
}

type Rows = Box<dyn Iterator<Item = Result<(String, Vec<u8>)>> + Send>;
pub(super) struct Pending {
    rows: Rows,
    head: Option<(String, Vec<u8>)>,
}

impl Pending {
    pub(super) async fn open(
        view: &LazySnapshot,
        start: Option<&str>,
    ) -> Result<(Self, Option<Manifest>, WriteState)> {
        let mut spool = Spool::new(8192, 16 << 20)?;
        let mut state = None;
        let mut index = 0u64;
        let log = &view.reader.log;
        let source = log
            .visit_legacy(&view.root, |m, batch| {
                if state.is_none() {
                    state = Some(legacy::state(m, &[])?);
                }
                legacy::advance_state(state.as_mut().ok_or_else(damaged)?, m, &batch)?;
                let mut append = |op| {
                    add(&mut spool, start, index, batch.written_at_ms, op)?;
                    index = index.checked_add(1).ok_or_else(damaged)?;
                    Ok::<_, KallimaError>(())
                };
                for op in batch.ops {
                    if let WalOp::RecordAccess { entries } = op {
                        for entry in entries {
                            append(WalOp::RecordAccess {
                                entries: vec![entry],
                            })?;
                        }
                    } else {
                        append(op)?;
                    }
                }
                Ok(())
            })
            .await?;
        let state = match (&source, state) {
            (Some(m), s) if view.root.write_state().is_empty() => match s {
                Some(s) => s,
                None => legacy::state(m, &[])?,
            },
            _ => view.reader.state(&view.root)?,
        };
        let mut status = Ok(());
        log.replay_batches(&view.root, &view.directory, |op| {
            if status.is_ok() {
                status = add(&mut spool, start, u64::MAX, 0, op);
            }
        })
        .await?;
        status?;
        let mut input = Self {
            rows: spool.sorted()?,
            head: None,
        };
        input.advance()?;
        Ok((input, source, state))
    }

    fn advance(&mut self) -> Result<()> {
        self.head = match self.rows.next().transpose()? {
            None => None,
            Some((key, data)) => {
                let id = key
                    .get(..key.len().checked_sub(16).ok_or_else(damaged)?)
                    .and_then(|k| k.strip_suffix("\0\0"))
                    .ok_or_else(damaged)?;
                Some((id.replace("\0\x01", "\0"), data))
            }
        };
        Ok(())
    }

    pub(super) fn id(&self) -> Option<&str> {
        self.head.as_ref().map(|(id, _)| id.as_str())
    }

    pub(super) fn needs_base(&self) -> Result<bool> {
        let (id, data) = self.head.as_ref().ok_or_else(damaged)?;
        let edit: Edit = serde_json::from_slice(data).map_err(|_| damaged())?;
        Ok(match edit.op {
            WalOp::Upsert { .. } | WalOp::Delete { .. } => false,
            WalOp::Supersede { old_id, .. } => &old_id == id,
            _ => true,
        })
    }

    pub(super) fn resolve(&mut self, mut row: Option<Document>) -> Result<Option<Document>> {
        let id = self.id().ok_or_else(damaged)?.to_owned();
        while self.id() == Some(&id) {
            check()?;
            let (_, data) = self.head.take().ok_or_else(damaged)?;
            let Edit {
                mut op,
                time,
                floats,
            } = serde_json::from_slice(&data).map_err(|_| damaged())?;
            for (name, bits) in floats {
                attributes(&mut op)
                    .ok_or_else(damaged)?
                    .insert(name, AttrValue::F64(f64::from_bits(bits)));
            }
            row = match op {
                WalOp::Upsert { document } if document.id == id => Some(document),
                WalOp::Delete { id: key } if key == id => None,
                WalOp::Patch { .. } | WalOp::RecordAccess { .. } | WalOp::Supersede { .. } => {
                    // Partial edits use the same old-row and edit-time semantics
                    // as full replay. Never retain a second ID between edits.
                    let mut delta = DeltaOverlay::new(0);
                    if let Some(doc) = row {
                        delta.upserts.insert(id.clone(), doc);
                    }
                    let batch = WalBatch {
                        seq: 1,
                        written_at_ms: time,
                        ops: vec![op],
                    };
                    delta.apply_wal_batch_with_catalog(&batch, 0, 0, &[], None);
                    delta.upserts.remove(&id)
                }
                _ => return Err(damaged()),
            };
            self.advance()?;
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spilled_keys_preserve_prefixes_partial_edits_and_float_bits() -> Result<()> {
        let mut rows = Spool::new(1, 4096)?;
        let value = AttrValue::F64(f64::from_bits(0x3ff0_0000_0000_0001));
        for id in ["a\0", "a\0\x01", "aa", "a", "雪"] {
            let document = Document {
                id: id.into(),
                attributes: BTreeMap::from([("v".to_owned(), value.clone())]),
                ..Default::default()
            };
            add(&mut rows, None, 0, 10, WalOp::Upsert { document })?;
            for i in [1, 2] {
                add(
                    &mut rows,
                    None,
                    i,
                    11,
                    WalOp::RecordAccess {
                        entries: vec![(id.into(), i, 100 + i as i64)],
                    },
                )?;
            }
        }
        add(
            &mut rows,
            None,
            u64::MAX,
            0,
            WalOp::Delete { id: "aa".into() },
        )?;
        let mut pending = Pending {
            rows: rows.sorted()?,
            head: None,
        };
        pending.advance()?;
        for id in ["a", "a\0", "a\0\x01", "aa", "雪"] {
            assert_eq!(pending.id(), Some(id));
            let row = pending.resolve(None)?;
            if id == "aa" {
                assert!(row.is_none());
            } else {
                let doc = row.ok_or_else(damaged)?;
                assert_eq!(doc.access_count, 3);
                assert_eq!(doc.last_accessed_at_ms, Some(102));
                assert_eq!(doc.attributes["v"], value);
            }
        }
        assert!(pending.id().is_none());
        Ok(())
    }
}
