//! A routed replacement shadows every historical owner, even if it is
//! deleted, fails a filter or is no longer valid at evaluation time.
use super::*;
use crate::runtime::check_current_interrupt_now as check;
use crate::storage::{
    del_bitmap::DeletionBitmap, manifest::Manifest, root_chain::points::Location,
};

#[derive(Default)]
pub(super) struct Owners {
    winners: Option<BTreeMap<u32, DeletionBitmap>>,
    replaced: BTreeMap<u32, DeletionBitmap>,
}

fn corrupt() -> KallimaError {
    KallimaError::CorruptArtifact("invalid physical row in primary index".into())
}

impl Owners {
    // Physical live totals are unsafe if the primary index selected
    // winners across segments or a routed edit shadowed any row here.
    pub(super) fn unchanged(&self, object: u32) -> bool {
        self.winners.is_none() && !self.replaced.contains_key(&object)
    }

    pub(super) fn visible(&self, object: u32, row: u32) -> bool {
        self.winners
            .as_ref()
            .is_none_or(|map| map.get(&object).is_some_and(|set| set.contains(row)))
            && !self
                .replaced
                .get(&object)
                .is_some_and(|set| set.contains(row))
    }

    fn mark(
        bitmap: &mut BTreeMap<u32, DeletionBitmap>,
        source: &Manifest,
        Location(obj, row, _): Location,
    ) -> Result<()> {
        if source
            .segments
            .get(obj as usize)
            .is_none_or(|r| row as usize >= r.doc_count)
            || !bitmap.entry(obj).or_default().insert(row)
        {
            return Err(corrupt());
        }
        Ok(())
    }

    async fn shadow(
        &mut self,
        view: &LazySnapshot,
        source: &Manifest,
        ids: &mut Vec<String>,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let keys = ids.iter().map(String::as_str).collect();
        let (_, hits) = view
            .reader
            .log
            .locate_legacy(&view.root, &keys)
            .await?
            .ok_or_else(corrupt)?;
        for (_, loc) in hits {
            Self::mark(&mut self.replaced, source, loc)?;
        }
        ids.clear();
        Ok(())
    }

    pub(super) async fn build(
        view: &LazySnapshot,
        mut edits: pending::Pending,
        source: Option<&Manifest>,
        key_count: u64,
        state: &WriteState,
        mut accept: impl FnMut(Document) -> Result<()>,
    ) -> Result<Self> {
        let mut owners = Self::default();
        let base = source.filter(|s| !s.segments.is_empty());
        if let Some(m) = base {
            legacy::text::Local::validate(m)?;
            let count = m
                .segments
                .iter()
                .try_fold(0u64, |n, r| {
                    n.checked_add(r.doc_count.checked_sub(r.deleted_count)? as u64)
                })
                .ok_or_else(corrupt)?;
            if key_count > count {
                return Err(corrupt());
            }
            if key_count < count {
                // Only overlapping unmasked IDs need a winner bitmap.
                let mut cursor = view
                    .reader
                    .log
                    .scan_legacy(&view.root, None)
                    .await?
                    .ok_or_else(corrupt)?;
                let mut map = BTreeMap::new();
                loop {
                    let rows = cursor.read(&view.reader.log, 8192).await?;
                    if rows.is_empty() {
                        break;
                    }
                    for (_, loc) in rows {
                        Self::mark(&mut map, m, loc)?;
                    }
                }
                owners.winners = Some(map);
            }
        }
        let mut ids = Vec::new();
        while let Some(id) = edits.id() {
            check()?;
            let row = if let Some(source) = base {
                ids.push(id.to_owned());
                if ids.len() == 4096 {
                    owners.shadow(view, source, &mut ids).await?;
                }
                if edits.needs_base()? {
                    legacy::lookup_many(
                        &view.reader,
                        &view.root,
                        source,
                        Vec::new(),
                        &BTreeSet::from([id]),
                    )
                    .await?
                    .remove(id)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(mut doc) = edits
                .resolve(row)?
                .filter(|doc| doc.is_alive_and_valid(view.validity(), view.eval_ts_ms()))
            {
                if let Some(schema) = &state.schema {
                    schema.apply_read_defaults(&mut doc.attributes, None);
                }
                accept(doc)?;
            }
        }
        if let Some(m) = base {
            owners.shadow(view, m, &mut ids).await?;
        }
        Ok(owners)
    }
}
