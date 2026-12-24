//! Protection belongs to a particular committed root, not to a reusable object key.
//! All changes compete with the GC barrier in the same next manifest slot.
use super::*;
use crate::schema::validate_snapshot_name;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Protection {
    Snapshot,
    Restore,
    Task,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hold {
    kind: Protection,
    target: Identity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    eval_ts_ms: Option<i64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Guards {
    named: BTreeMap<String, Hold>,
    // Task names are attempt IDs. A delayed release must never revoke a new job.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    spent: BTreeSet<String>,
    last_n: u32,
    // Newest first. Growing a window never reattaches an unprotected historical slot.
    recent: Vec<Identity>,
}

impl Guards {
    pub(super) fn is_empty(&self) -> bool {
        self.spent.is_empty() && self.named.is_empty() && self.last_n == 0 && self.recent.is_empty()
    }

    pub(super) fn identities(&self) -> impl Iterator<Item = &Identity> {
        self.named.values().map(|h| &h.target).chain(&self.recent)
    }

    pub(super) fn task(&self, name: &str) -> Option<&Identity> {
        self.named
            .get(name)
            .filter(|h| h.kind == Protection::Task)
            .map(|h| &h.target)
    }

    pub(super) fn advance(&mut self, parent: Option<&Identity>) {
        let Some(parent) = parent.filter(|_| self.last_n > 0) else {
            self.recent.clear();
            return;
        };
        // A batch may finalize an already prepared view. Count its parent once.
        if self.recent.first() != Some(parent) {
            self.recent.insert(0, parent.clone());
        }
        self.recent.truncate(self.last_n as usize);
    }

    pub(super) fn follows(&self, old: &Self, parent: &Identity) -> bool {
        let expected = std::iter::once(parent)
            .chain(&old.recent)
            .take(self.last_n as usize);
        self.spent.is_superset(&old.spent)
            && old.named.iter().all(|(name, hold)| {
                hold.kind != Protection::Task
                    || self.named.contains_key(name)
                    || self.spent.contains(name)
            })
            && self.recent.iter().eq(expected)
            && self.named.iter().all(|(name, hold)| {
                validate_snapshot_name(name).is_ok()
                    && !self.spent.contains(name)
                    && old.named.get(name).is_none_or(|previous| previous == hold)
                    && (hold.target == *parent
                        || (hold.target.epoch > 0 && hold.target.epoch < parent.epoch))
            })
    }
}

impl RootLog {
    /// Check the target itself, not all the guards it carried when it was current.
    /// Propagating those transitively would keep a released pin alive forever.
    pub(super) async fn read_held(&self, target: &Identity) -> Result<Root> {
        let physical = generation_ns(&self.ns, self.generation());
        let key = self.store.manifest_epoch_key(&physical, target.epoch);
        let bytes = self
            .store
            .get_bytes(&key)
            .await?
            .ok_or_else(|| corrupt(format!("missing protected root {}", target.epoch)))?;
        let root = self.decode(&bytes)?;
        if root.identity() != *target {
            return Err(corrupt(format!("protected root {} replaced", target.epoch)));
        }
        let dir = Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            root.directory().clone(),
        )
        .await?;
        self.replay_batches(&root, &dir, |_| {}).await?;
        Ok(root)
    }

    /// Add an exclusive name on the verified active chain or on an existing hold.
    /// Never retry against a newer base after losing to retirement or collection.
    pub async fn protect(&self, name: &str, epoch: u64, kind: Protection) -> Result<Root> {
        self.insert_hold(name, epoch, kind, None).await
    }

    pub(crate) async fn pin(&self, name: &str, root: &Root, eval_ts_ms: i64) -> Result<Root> {
        self.check_scope(root)?;
        self.insert_hold(
            name,
            root.epoch(),
            Protection::Snapshot,
            Some((root.identity(), eval_ts_ms)),
        )
        .await
    }

    async fn insert_hold(
        &self,
        name: &str,
        epoch: u64,
        kind: Protection,
        expected: Option<(Identity, i64)>,
    ) -> Result<Root> {
        validate_snapshot_name(name)?;
        // The base and historical bytes must come from the *same* active-chain proof.
        let (base, active) = self
            .verified(Some(epoch))
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(self.ns.clone()))?;
        if base.view.guards.named.contains_key(name) || base.view.guards.spent.contains(name) {
            return Err(KallimaError::AlreadyExists(name.into()));
        }
        let target = match active {
            Some(bytes) => self.decode(&bytes)?.identity(),
            None => base
                .view
                .guards
                .identities()
                .find(|id| id.epoch == epoch)
                .cloned()
                .ok_or_else(|| {
                    KallimaError::SnapshotExpired(format!("root {epoch} not protected"))
                })?,
        };
        if expected.as_ref().is_some_and(|(id, _)| &target != id) {
            return Err(KallimaError::SnapshotExpired("pin target changed".into()));
        }
        self.read_held(&target).await?;
        let mut view = self.edit(&base)?;
        view.guards.named.insert(
            name.into(),
            Hold {
                kind,
                target,
                eval_ts_ms: expected.map(|(_, ts)| ts),
            },
        );
        self.commit(&self.proposal(view)?).await
    }

    /// Resolve an exact held identity, including one behind the active checkpoint.
    pub async fn protected(&self, name: &str) -> Result<Root> {
        self.held_at(name).await.map(|(root, _)| root)
    }

    pub(crate) async fn held_at(&self, name: &str) -> Result<(Root, Option<i64>)> {
        validate_snapshot_name(name)?;
        let base = self.select_read_root(None).await?;
        let hold =
            base.view.guards.named.get(name).ok_or_else(|| {
                KallimaError::SnapshotExpired(format!("unknown protection '{name}'"))
            })?;
        Ok((self.read_held(&hold.target).await?, hold.eval_ts_ms))
    }

    /// Revoke input protection and the task's authority over its outputs atomically.
    pub async fn release(&self, name: &str) -> Result<Root> {
        self.remove_hold(name, false).await
    }

    pub(crate) async fn remove_hold(&self, name: &str, snapshot_only: bool) -> Result<Root> {
        validate_snapshot_name(name)?;
        let base = self.current_root().await?;
        let mut view = self.edit(&base)?;
        let hold =
            view.guards.named.remove(name).ok_or_else(|| {
                KallimaError::SnapshotExpired(format!("unknown protection '{name}'"))
            })?;
        if snapshot_only && hold.eval_ts_ms.is_none() {
            return Err(KallimaError::SnapshotExpired(
                "not a named read snapshot".into(),
            ));
        }
        self.read_held(&hold.target).await?;
        if hold.kind == Protection::Task {
            view.guards.spent.insert(name.to_owned());
        }
        view.attempts.remove(name);
        self.commit(&self.proposal(view)?).await
    }

    /// Keep the last N parent roots, starting with this commit's parent.
    /// Zero disables the rolling window without affecting named holds.
    pub async fn retain(&self, last_n: u32) -> Result<Root> {
        let base = self.current_root().await?;
        let mut view = self.edit(&base)?;
        view.guards.last_n = last_n;
        self.commit(&self.proposal(view)?).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rolling_window_advances_once_and_cannot_revive_a_dropped_parent() {
        let id = |epoch| Identity {
            epoch,
            commit_id: Ulid::from(epoch as u128).to_string(),
            crc32: epoch as u32,
        };
        let mut current = Guards::default();
        for n in 1..=3 {
            let previous = current.clone();
            current.last_n = 2;
            current.advance(Some(&id(n)));
            current.advance(Some(&id(n)));
            assert!(current.follows(&previous, &id(n)));
        }
        assert_eq!(current.recent, [id(3), id(2)]);
        let mut next = current.clone();
        next.last_n = 5;
        next.advance(Some(&id(4)));
        assert!(next.follows(&current, &id(4)));
        assert_eq!(next.recent, [id(4), id(3), id(2)]);
        next.recent.push(id(1));
        assert!(!next.follows(&current, &id(4)));
        next.recent.truncate(2);
        assert!(!next.follows(&current, &id(4)));
        next.recent.push(id(2));
        next.recent[2].crc32 ^= 1;
        assert!(!next.follows(&current, &id(4)));
        next.last_n = 0;
        next.advance(Some(&id(4)));
        assert!(next.follows(&current, &id(4)));
        assert!(next.is_empty());
    }
}
