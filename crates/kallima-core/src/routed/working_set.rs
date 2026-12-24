//! Prepare writes against raw versions in one immutable cut. The user-facing
//! get_many applies defaults and validity filters which must not reach WAL.
use super::*;
use crate::storage::root_chain::ExpiryRows;
use std::collections::BTreeSet;

fn dependencies(changes: &[Change]) -> BTreeSet<&str> {
    let mut keys = BTreeSet::new();
    for Change { op, condition } in changes {
        if let WriteCondition::IfDocUpdatedAtEq { id, .. } = condition {
            keys.insert(id.as_str());
        }
        match op {
            WalOp::Upsert { document } => keys.insert(document.id.as_str()),
            WalOp::Patch { patch } => keys.insert(patch.id.as_str()),
            WalOp::Delete { id } => keys.insert(id.as_str()),
            WalOp::Supersede {
                old_id,
                new_document,
                ..
            } => {
                keys.insert(old_id.as_str());
                keys.insert(new_document.id.as_str())
            }
            // Existing validation rejects these operations.
            _ => false,
        };
    }
    keys
}

impl RoutedWriter {
    pub(super) async fn working_set(
        &self,
        changes: &[Change],
        now: i64,
    ) -> Result<(Root, Directory, BTreeMap<String, Document>, WriteState)> {
        let snapshot = self.lazy_snapshot(now, crate::ValidityScope::All).await?;
        let raw = snapshot.read_keys(&dependencies(changes)).await;
        let (root, directory) = snapshot.into_parts();
        let (docs, mut state) = raw?;
        if state.quota.max_docs.is_some() {
            let usable = match &mut state.live {
                Some(summary) => summary.advance(now)?,
                None => false,
            };
            if !usable {
                state.live = Some(Box::pin(self.recount(&root, &directory, now)).await?);
            }
        }
        // Also fence no-op and idempotent requests that may skip root CAS.
        LazySnapshot::check_cut(&self.log, &root).await?;
        Ok((root, directory, docs, state))
    }

    async fn recount(&self, root: &Root, dir: &Directory, now: i64) -> Result<live::Live> {
        let mut rows = ExpiryRows::new()?;
        if let Some((source, batches)) = self.log.legacy_input(root).await? {
            legacy::collect_expiries(self.store.clone(), &source, &batches, &mut rows).await?;
        }
        let mut status = Ok(());
        self.log
            .replay_batches(root, dir, |op| {
                if status.is_ok() {
                    status = match op {
                        WalOp::Upsert { document } => {
                            rows.put(&document.id, document.expires_at_ms)
                        }
                        WalOp::Delete { id } => rows.delete(&id),
                        _ => unreachable!("validated replacement or delete"),
                    };
                }
            })
            .await?;
        status?;
        let mut summary = live::Live::new(now);
        rows.visit(|expires| summary.add(expires))?;
        Ok(summary)
    }
}
