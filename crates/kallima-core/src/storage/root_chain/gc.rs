//! A mark is only a dry run. Quarantine must win the next numbered slot,
//! just like any writer. The barrier travels with all subsequent roots until
//! the whole batch has been checked, deleted and confirmed absent.
use super::*;
use crate::storage::wal::Setsum;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Fingerprint {
    size: u64,
    crc32: u32,
    modified: i64,
}

type Candidates = BTreeMap<String, Fingerprint>;

fn sum(objects: &Candidates) -> Result<Setsum> {
    let mut sum = Setsum::default();
    for (key, fp) in objects {
        sum.insert(Setsum::from_wal(
            fp.size,
            key.len(),
            crc32fast::hash(&encode(&(key, fp))?),
        ));
    }
    Ok(sum)
}

pub struct GcPlan {
    base: Root,
    objects: Candidates,
    sum: Setsum,
}

impl GcPlan {
    pub fn candidates(&self) -> impl Iterator<Item = &str> {
        self.objects.keys().map(String::as_str)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Barrier {
    epoch: u64,
    commit_id: String,
    objects: Candidates,
    sum: Setsum,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reclamation {
    barrier: Option<Barrier>,
    // Prevent a late worker or a delayed second DELETE racing a reused
    // staging name after the barrier clears. Retired manifest slots are
    // already fenced by the monotonically advancing checkpoint.
    retired: BTreeSet<String>,
}

impl Reclamation {
    pub(super) fn is_empty(&self) -> bool {
        !self.pending() && self.retired.is_empty()
    }
    pub(super) fn pending(&self) -> bool {
        self.barrier.is_some()
    }
    pub(super) fn follows(&self, old: &Self) -> bool {
        match (&old.barrier, &self.barrier) {
            (Some(_), Some(_)) => old == self,
            (Some(b), None) => {
                let mut closed = old.clone();
                closed.close(b);
                &closed == self
            }
            _ => self.retired == old.retired,
        }
    }
    fn close(&mut self, b: &Barrier) {
        self.retired.extend(
            b.objects
                .keys()
                .filter(|k| !k.starts_with("manifests/"))
                .cloned(),
        );
        self.barrier = None;
    }
}

fn eligible(key: &str, checkpoint: u64) -> bool {
    let ulid = |s: &str| s.parse::<Ulid>().is_ok_and(|u| u.to_string() == s);
    if let Some(id) = key
        .strip_prefix("routing/")
        .and_then(|s| s.strip_suffix(".json"))
    {
        ulid(id)
    } else if let Some(id) = key
        .strip_prefix("runs/")
        .and_then(|v| v.strip_suffix(".krun"))
    {
        ulid(id)
    } else if let Some(id) = key
        .strip_prefix("points/")
        .and_then(|v| v.strip_suffix(".kpi"))
    {
        ulid(id)
    } else if let Some((part, id)) = key
        .strip_prefix("streams/")
        .and_then(|s| s.strip_suffix(".wal"))
        .and_then(|s| s.split_once('/'))
    {
        part.parse::<u64>()
            .is_ok_and(|p| p != 0 && p.to_string() == part)
            && ulid(id)
    } else if let Some(n) = key
        .strip_prefix("manifests/")
        .and_then(|s| s.strip_suffix(".json"))
    {
        n.parse::<u64>()
            .is_ok_and(|epoch| epoch != 0 && epoch <= checkpoint && format!("{epoch:012}") == n)
    } else {
        false
    }
}

impl View {
    fn data_objects(&self) -> impl Iterator<Item = String> + '_ {
        self.directory
            .objects()
            .chain(self.journal.objects())
            .chain(self.build.iter().flat_map(Build::objects))
            .chain(
                self.legacy_index
                    .iter()
                    .chain(&self.run_index)
                    .map(points::Index::key),
            )
    }

    pub(super) fn check_references(&self) -> Result<()> {
        self.check_indexes()?;
        if self.attempts.iter().any(|(name, dir)| {
            self.guards.task(name).is_none()
                || !dir.belongs_to(&self.namespace_id, Some(&self.generation))
        }) {
            return Err(corrupt(
                "output lacks a task or belongs to another generation",
            ));
        }
        if self.gc.is_empty() {
            return Ok(());
        }
        if let Some(b) = &self.gc.barrier {
            let checkpoint = self.checkpoint.as_ref().map_or(0, |i| i.epoch);
            if b.epoch <= checkpoint
                || b.epoch > self.epoch
                || (b.epoch == self.epoch && b.commit_id != self.commit_id)
                || b.objects.is_empty()
                || b.objects.keys().any(|k| !eligible(k, checkpoint))
                || b.sum != sum(&b.objects)?
            {
                return Err(corrupt("invalid GC barrier"));
            }
        }
        for key in self
            .data_objects()
            .chain(self.attempts.values().flat_map(RoutingRoot::objects))
        {
            if self.gc.retired.contains(&key)
                || self
                    .gc
                    .barrier
                    .as_ref()
                    .is_some_and(|b| b.objects.contains_key(&key))
            {
                return Err(KallimaError::PreconditionFailed(
                    "cannot attach a quarantined object".into(),
                ));
            }
        }
        Ok(())
    }
}

impl RootLog {
    /// Register a prepared directory against a still-live task. Losing to GC
    /// requires rebuilding with fresh page IDs, not attaching an old upload.
    pub async fn protect_output(&self, name: &str, directory: &Directory) -> Result<Root> {
        let base = self.current_root().await?;
        let input = base
            .view
            .guards
            .task(name)
            .ok_or_else(|| KallimaError::PreconditionFailed("inactive task".into()))?;
        let root = self.read_held(input).await?;
        if base.view.attempts.contains_key(name) || !directory.root().follows(root.directory()) {
            return Err(KallimaError::PreconditionFailed(
                "stale or duplicate output".into(),
            ));
        }
        Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            directory.root().clone(),
        )
        .await?;
        let mut view = self.edit(&base)?;
        directory.claim(format!("task/{name}"))?;
        view.attempts
            .insert(name.to_string(), directory.root().clone());
        self.commit(&self.proposal(view)?).await
    }

    pub(super) async fn current_root(&self) -> Result<Root> {
        self.latest()
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(self.ns.clone()))
    }

    async fn unchanged(&self, base: &Root) -> Result<()> {
        if self.head().await? != Some(base.epoch()) {
            return Err(KallimaError::PreconditionFailed("GC lost its base".into()));
        }
        Ok(())
    }

    /// The active chain covers unexpired cursors. Explicit holds and the
    /// retention window may reach across a checkpoint. Read held roots by
    /// their full identity, never by trusting the contents of a retired slot.
    async fn mark(&self, base: &Root) -> Result<BTreeSet<String>> {
        self.validate_build(base).await?;
        let mut live = BTreeSet::new();
        let mut marked = BTreeMap::new();
        let mut protect = |root: &Root| {
            marked.insert(root.epoch(), root.identity());
            live.insert(format!("manifests/{:012}.json", root.epoch()));
            live.extend(root.view.data_objects());
        };
        protect(base);
        let mut parent = base.view.parent.clone();
        while let Some(id) = parent.filter(|i| i.epoch > base.checkpoint_epoch()) {
            let root = self.read_held(&id).await?;
            protect(&root);
            parent = root.view.parent;
        }
        for id in base.view.guards.identities() {
            if let Some(previous) = marked.get(&id.epoch) {
                if previous != id {
                    return Err(corrupt("conflicting protection identities"));
                }
                continue;
            }
            let root = self.read_held(id).await?;
            live.insert(format!("manifests/{:012}.json", id.epoch));
            live.extend(root.view.data_objects());
            marked.insert(id.epoch, id.clone());
        }
        for dir in base.view.attempts.values() {
            Directory::open(self.store.clone(), &self.ns, self.generation(), dir.clone()).await?;
            live.extend(dir.objects());
        }
        self.unchanged(base).await?;
        Ok(live)
    }

    async fn inventory_at(
        &self,
        base: &Root,
    ) -> Result<BTreeMap<String, crate::storage::RemoteObjectMeta>> {
        let inventory = self.store.list_generation_objects(&self.ns).await?;
        let head = &inventory.head;
        if head.generation.as_deref() != self.generation()
            || head.has_tombstone
            || head.latest_manifest_epoch != Some(base.epoch())
        {
            return Err(KallimaError::PreconditionFailed(
                "GC inventory changed".into(),
            ));
        }
        let prefix = format!("ns/{}/", self.ns);
        let mut entries = BTreeMap::new();
        for item in inventory.objects {
            if let Some(key) = item.rel_key.strip_prefix(&prefix) {
                // The immutable v3 chain and upgrade record are evidence for
                // the sealed prefix, even after later v4 checkpoints advance.
                if eligible(key, base.checkpoint_epoch()) && !base.legacy_manifest(key) {
                    entries.insert(key.to_string(), item);
                }
            }
        }
        Ok(entries)
    }

    async fn fingerprint(&self, item: &crate::storage::RemoteObjectMeta) -> Result<Fingerprint> {
        let missing = || corrupt("GC candidate disappeared");
        let crc32 = if item.rel_key.ends_with(".kpi") {
            let size = self
                .store
                .head_size(&item.location)
                .await?
                .ok_or_else(missing)?;
            points::checksum(self, &item.location, size).await?
        } else {
            let bytes = self
                .store
                .get_bytes(&item.location)
                .await?
                .ok_or_else(missing)?;
            crc32fast::hash(&bytes)
        };
        Ok(Fingerprint {
            size: item.size_bytes,
            crc32,
            modified: item.last_modified_ms,
        })
    }

    pub async fn plan_gc(&self, now_ms: i64, grace_ms: u64) -> Result<GcPlan> {
        let base = self.current_root().await?;
        if base.view.gc.pending() {
            return Err(KallimaError::PreconditionFailed("unfinished sweep".into()));
        }
        let live = self.mark(&base).await?;
        let mut objects = Candidates::new();
        for (key, item) in self.inventory_at(&base).await? {
            if !live.contains(&key)
                && i128::from(now_ms) - i128::from(item.last_modified_ms) >= i128::from(grace_ms)
            {
                objects.insert(key, self.fingerprint(&item).await?);
            }
        }
        self.unchanged(&base).await?;
        Ok(GcPlan {
            base,
            sum: sum(&objects)?,
            objects,
        })
    }

    pub async fn quarantine(&self, plan: &GcPlan) -> Result<Root> {
        if plan.objects.is_empty() {
            return Err(KallimaError::InvalidArgument("empty GC plan".into()));
        }
        let mut view = self.edit(&plan.base)?;
        view.gc.barrier = Some(Barrier {
            epoch: view.epoch,
            commit_id: view.commit_id.clone(),
            objects: plan.objects.clone(),
            sum: plan.sum,
        });
        self.commit(&self.proposal(view)?).await
    }

    /// Abandon a stale candidate list without any deletes. Retained staging
    /// fences still prevent delayed workers from reattaching its old outputs.
    /// A fresh dry run can consider a recreated checkpoint slot by its new identity.
    pub async fn cancel_gc(&self, barrier: &Root) -> Result<Root> {
        self.check_scope(barrier)?;
        let base = self.current_root().await?;
        let Some(b) = &base.view.gc.barrier else {
            return Err(KallimaError::PreconditionFailed("no pending sweep".into()));
        };
        if b.epoch != barrier.epoch()
            || b.commit_id != barrier.commit_id()
            || barrier.view.gc.barrier.as_ref() != Some(b)
        {
            return Err(KallimaError::PreconditionFailed(
                "different GC barrier".into(),
            ));
        }
        self.mark(&base).await?;
        let mut view = self.edit(&base)?;
        view.gc.close(b);
        self.commit(&self.proposal(view)?).await
    }

    /// Resume from the durable barrier, including after a partial delete.
    /// Verify the complete set before the first destructive operation.
    pub async fn sweep(&self) -> Result<usize> {
        let base = self.current_root().await?;
        let Some(b) = &base.view.gc.barrier else {
            return Ok(0);
        };
        let proof = self.select_read_root(Some(b.epoch)).await?;
        if proof.commit_id() != b.commit_id || proof.view.gc.barrier.as_ref() != Some(b) {
            return Err(corrupt("lost GC publication proof"));
        }
        let live = self.mark(&base).await?;
        let inventory = self.inventory_at(&base).await?;
        let mut pending = Vec::new();
        for (key, expected) in &b.objects {
            if live.contains(key) {
                return Err(corrupt("GC candidate became reachable"));
            }
            if let Some(item) = inventory.get(key) {
                if &self.fingerprint(item).await? != expected {
                    return Err(corrupt("GC candidate changed"));
                }
                pending.push(&item.location);
            }
        }
        for path in &pending {
            self.unchanged(&base).await?;
            self.store.delete_key(path).await?;
        }
        let remaining = self.inventory_at(&base).await?;
        if b.objects.keys().any(|k| remaining.contains_key(k)) {
            return Err(corrupt("GC delete not confirmed"));
        }
        let mut view = self.edit(&base)?;
        view.gc.close(b);
        self.commit(&self.proposal(view)?).await?;
        Ok(pending.len())
    }
}
