//! Experimental numbered roots for isolated prefixes. A complete root selects
//! an immutable directory. A successful page upload alone grants no visibility.
//! Only a verified, committed quarantine permits deleting unreachable objects.
use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use ulid::Ulid;

use super::routing::{Directory, RoutingRoot};
use super::{generation_ns, validate_namespace_id, NamespaceRemoteListing, StorageClient};
use crate::error::{KallimaError, Result};

mod adaptive;
pub use adaptive::{
    AdaptiveRouting, RoutingDecision, RoutingHold, RoutingPolicy, RoutingPressure, WindowLoad,
};
pub(super) mod budget;
pub use budget::{MaintenanceBudget, MaintenanceOutcome, MaintenancePool, MaintenanceReport};
mod gc;
mod guards;
mod point_commit;
pub(crate) mod points;
pub(crate) use points::TextStats;
mod streams;
mod topology;
pub use topology::TopologyChange;
mod upgrade;
pub(crate) use budget::with_scratch_limit;
pub use gc::GcPlan;
use gc::Reclamation;
use guards::Guards;
pub use guards::Protection;
use streams::fold::workers::Build;
pub use streams::fold::workers::{
    BuildTicket, BulkImportOptions, PartOutput, PreparedBulkImport, StreamImport,
};
pub(crate) use streams::spool::{ExpiryRows, Spool};
use streams::Journal;
use upgrade::Legacy;
pub use upgrade::{InFlightAppend, Isolation, Upgrade};

const VERSION: u32 = 4;
const FEATURES: [&str; 2] = ["root_chain_v1", "routing_v1"];

fn corrupt(reason: impl std::fmt::Display) -> KallimaError {
    KallimaError::CorruptArtifact(format!("invalid root: {reason}"))
}

fn encode<T: Serialize>(v: &T) -> Result<Bytes> {
    serde_json::to_vec(v)
        .map(Bytes::from)
        .map_err(|e| KallimaError::Serialization(e.to_string()))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    epoch: u64,
    commit_id: String,
    crc32: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct View {
    namespace_id: String,
    generation: String,
    epoch: u64,
    commit_id: String,
    parent: Option<Identity>,
    checkpoint: Option<Identity>,
    directory: RoutingRoot,
    #[serde(default, skip_serializing_if = "Journal::is_empty")]
    journal: Journal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    build: Option<Build>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_build: Option<BuildTicket>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    legacy: Option<Legacy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    legacy_index: Option<points::Index>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_index: Option<points::Index>,
    #[serde(default, skip_serializing_if = "Guards::is_empty")]
    guards: Guards,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    attempts: BTreeMap<String, RoutingRoot>,
    #[serde(default, skip_serializing_if = "Reclamation::is_empty")]
    gc: Reclamation,
}

/// Complete snapshot. Only a verified chain can return one to callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    view: View,
    crc32: u32,
}

impl Root {
    pub fn wal_seq(&self) -> u64 {
        self.legacy_seq().saturating_add(self.view.journal.seq())
    }
    pub(crate) fn write_state(&self) -> &str {
        &self.view.journal.state
    }

    pub fn epoch(&self) -> u64 {
        self.view.epoch
    }
    pub fn commit_id(&self) -> &str {
        &self.view.commit_id
    }
    pub fn checkpoint_epoch(&self) -> u64 {
        self.view.checkpoint.as_ref().map_or(0, |c| c.epoch)
    }
    pub fn directory(&self) -> &RoutingRoot {
        &self.view.directory
    }
    fn identity(&self) -> Identity {
        Identity {
            epoch: self.epoch(),
            commit_id: self.view.commit_id.clone(),
            crc32: self.crc32,
        }
    }

    fn follows(&self, parent: &Self) -> bool {
        self.view.parent == Some(parent.identity())
            && (self.view.checkpoint == parent.view.checkpoint
                || self.view.checkpoint == self.view.parent)
            && self.directory().follows(parent.directory())
            && self.view.legacy == parent.view.legacy
            && self.view.build_follows(&parent.view)
            && self
                .view
                .guards
                .follows(&parent.view.guards, &parent.identity())
            && self.view.gc.follows(&parent.view.gc)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema_version: u32,
    required_features: Vec<String>,
    view: View,
    crc32: u32,
}

/// Save these exact bytes before submitting. The same proposal can be resolved
/// after a lost response without ever generating a second operation ID.
#[derive(Clone, Debug)]
pub struct Proposal {
    root: Root,
    bytes: Bytes,
}

impl Proposal {
    pub fn bytes(&self) -> Bytes {
        self.bytes.clone()
    }
}

#[derive(Clone)]
pub struct RootLog {
    proofs: Option<streams::ProofCache>,
    store: Arc<StorageClient>,
    ns: String,
    generation: String,
}

fn features(view: &View) -> Vec<String> {
    let mut features = FEATURES.map(String::from).to_vec();
    if view.build.is_some() || view.last_build.is_some() {
        features.push("parallel_build_v1".into());
    }
    if view.legacy.is_some() {
        features.push("sealed_v3_v1".into());
    }
    if view
        .legacy
        .as_ref()
        .and_then(Legacy::tokenizer_v2)
        .is_some()
    {
        features.push(upgrade::TOKENIZER_FEATURE.into());
    }
    if !view.journal.is_empty() {
        features.push("partition_wal_v1".into());
    }
    if view.journal.has_runs() {
        features.push("sorted_runs_v1".into());
    }
    if view.journal.has_history() {
        features.push("routing_history_v1".into());
    }
    if view.legacy_index.is_some() || view.run_index.is_some() {
        features.push("primary_index_v1".into());
    }
    if view
        .legacy_index
        .as_ref()
        .is_some_and(points::Index::has_lengths)
    {
        features.push("text_lengths_v1".into());
        if view
            .legacy_index
            .as_ref()
            .is_some_and(points::Index::has_terms)
        {
            features.push("text_pruning_v1".into());
            if view
                .legacy_index
                .as_ref()
                .is_some_and(points::Index::has_impacts)
            {
                features.push("text_impacts_v1".into());
            }
        }
    }
    if !view.guards.is_empty() || !view.attempts.is_empty() || !view.gc.is_empty() {
        features.push("reachability_v1".into());
    }
    features
}

impl RootLog {
    pub(crate) fn enable_incremental_validation(&mut self) {
        self.proofs.get_or_insert_with(Default::default);
    }

    fn strict(&self) -> Self {
        Self {
            proofs: None,
            ..self.clone()
        }
    }

    /// For isolated experimental namespaces only. No upgrade of a live v3 namespace.
    pub async fn bind(store: Arc<StorageClient>, ns: &str) -> Result<Self> {
        validate_namespace_id(ns)?;
        let listing = store.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.into()));
        }
        if listing.latest_manifest_epoch.is_none() && !listing.wal_seqs.is_empty() {
            return Err(KallimaError::UnsupportedManifest(
                "single-stream data requires migration".into(),
            ));
        }
        let generation = match listing.generation {
            Some(tag) => tag,
            None if listing.latest_manifest_epoch.is_none() => store.ensure_generation(ns).await?,
            None => return Err(corrupt("missing generation")),
        };
        let log = Self {
            store,
            ns: ns.into(),
            generation,
            proofs: None,
        };
        if listing.latest_manifest_epoch.is_some() {
            log.latest()
                .await?
                .ok_or_else(|| corrupt("head disappeared while binding"))?;
        }
        Ok(log)
    }

    /// Bind a continuation to its recorded lifetime without creating any
    /// objects or preloading an unrelated, possibly much larger, latest WAL.
    /// head() compares the live generation before deriving any object path.
    pub(crate) fn for_cursor(
        store: Arc<StorageClient>,
        ns: &str,
        generation: String,
    ) -> Result<Self> {
        validate_namespace_id(ns)?;
        Ok(Self {
            store,
            ns: ns.into(),
            generation,
            proofs: None,
        })
    }

    pub fn generation(&self) -> Option<&str> {
        Some(&self.generation)
    }

    async fn head(&self) -> Result<Option<u64>> {
        Ok(self.head_with_tip().await?.0)
    }

    // Migrated namespaces already read and validate the tip to check
    // the seal. Keep that proof local to a single head observation.
    async fn head_with_tip(&self) -> Result<(Option<u64>, Option<Root>)> {
        let listing = self.store.inspect_namespace(&self.ns).await?;
        if listing.generation.as_deref() != self.generation() {
            return Err(KallimaError::NamespaceDeleted(self.ns.clone()));
        }
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(self.ns.clone()));
        }
        let tip = if !listing.wal_seqs.is_empty() || listing.manifest_epochs.contains(&0) {
            Some(self.check_legacy_layout(&listing).await?)
        } else {
            None
        };
        Ok((listing.latest_manifest_epoch, tip))
    }

    fn check_scope(&self, root: &Root) -> Result<()> {
        if root.view.namespace_id != self.ns
            || root.view.generation != self.generation
            || !root.directory().belongs_to(&self.ns, self.generation())
        {
            return Err(corrupt("namespace or generation mismatch"));
        }
        Ok(())
    }

    pub fn prepare(
        &self,
        base: Option<&Root>,
        directory: &Directory,
        advance_checkpoint: bool,
    ) -> Result<Proposal> {
        if let Some(previous) = base {
            self.check_scope(previous)?;
            if previous.view.build.is_some() && directory.root() != previous.directory() {
                return Err(KallimaError::PreconditionFailed(
                    "active build holds the directory".into(),
                ));
            }
            if !directory.root().follows(previous.directory()) {
                return Err(KallimaError::PreconditionFailed(
                    "unrelated routing directory".into(),
                ));
            }
        } else if advance_checkpoint {
            return Err(KallimaError::InvalidArgument(
                "first root has no checkpoint".into(),
            ));
        }
        let mut view = match base {
            Some(parent) => self.edit(parent)?,
            None => View {
                namespace_id: self.ns.clone(),
                generation: self.generation.clone(),
                epoch: 1,
                commit_id: Ulid::new().to_string(),
                parent: None,
                checkpoint: None,
                directory: directory.root().clone(),
                journal: Journal::default(),
                build: None,
                last_build: None,
                legacy: None,
                legacy_index: None,
                run_index: None,
                guards: Guards::default(),
                attempts: BTreeMap::new(),
                gc: Reclamation::default(),
            },
        };
        if let Some(parent) = base.filter(|p| p.directory() != directory.root()) {
            let owner = parent
                .view
                .attempts
                .iter()
                .find(|(_, root)| *root == directory.root())
                .map(|(name, _)| format!("task/{name}"))
                .unwrap_or_else(|| format!("root/{}", parent.commit_id()));
            directory.claim(owner)?;
            view.journal.close(parent.directory());
        }
        view.directory = directory.root().clone();
        if advance_checkpoint {
            if view.gc.pending() {
                return Err(KallimaError::PreconditionFailed(
                    "complete pending sweep before checkpointing".into(),
                ));
            }
            view.checkpoint = view.parent.clone();
        }
        self.proposal(view)
    }

    fn edit(&self, base: &Root) -> Result<View> {
        self.check_scope(base)?;
        let mut view = base.view.clone();
        view.epoch = base
            .epoch()
            .checked_add(1)
            .filter(|&n| n <= 999_999_999_999)
            .ok_or_else(|| corrupt("epoch exhausted"))?;
        view.commit_id = Ulid::new().to_string();
        view.parent = Some(base.identity());
        Ok(view)
    }

    fn proposal(&self, mut view: View) -> Result<Proposal> {
        view.guards.advance(view.parent.as_ref());
        view.check_references()?;
        let crc32 = crc32fast::hash(&encode(&view)?);
        let root = Root { view, crc32 };
        self.check_scope(&root)?;
        let bytes = encode(&Envelope {
            schema_version: VERSION,
            required_features: features(&root.view),
            view: root.view.clone(),
            crc32,
        })?;
        Ok(Proposal { root, bytes })
    }

    fn decode(&self, data: &[u8]) -> Result<Root> {
        let frame: Envelope = serde_json::from_slice(data).map_err(corrupt)?;
        if frame.schema_version != VERSION || frame.required_features != features(&frame.view) {
            return Err(KallimaError::UnsupportedManifest(
                "incompatible root layout".into(),
            ));
        }
        let root = Root {
            view: frame.view,
            crc32: frame.crc32,
        };
        self.check_scope(&root)?;
        let parent = root.view.parent.as_ref().map_or(0, |id| id.epoch);
        if root.epoch() == 0
            || root.epoch() > 999_999_999_999
            || root.view.parent.is_some() != (root.epoch() > 1)
            || parent != root.epoch() - 1
            || root.checkpoint_epoch() > parent
            || root.view.checkpoint.as_ref().is_some_and(|c| c.epoch == 0)
            || root.commit_id().parse::<Ulid>().is_err()
            || crc32fast::hash(&encode(&root.view)?) != root.crc32
        {
            return Err(corrupt("header or checksum mismatch"));
        }
        root.view.check_references()?;
        Ok(root)
    }

    async fn validate_view(&self, root: &Root) -> Result<()> {
        self.legacy_input(root).await?;
        let directory = Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            root.directory().clone(),
        )
        .await?;
        // Unpublished worker output is checked at registration, publication
        // and GC. It must never prevent a cold bind or a task cancellation.
        self.validate_batches(root, &directory).await
    }

    /// Verify exactly the chain above the head's checkpoint. A delayed PUT can
    /// recreate a retired slot, so its current contents are never evidence.
    async fn verified(&self, wanted: Option<u64>) -> Result<Option<(Root, Option<Bytes>)>> {
        let Some(epoch) = self.head().await? else {
            return Ok(None);
        };
        self.verify_from(epoch, wanted, true).await.map(Some)
    }

    async fn verify_from(
        &self,
        mut epoch: u64,
        wanted: Option<u64>,
        validate_latest: bool,
    ) -> Result<(Root, Option<Bytes>)> {
        for _ in 0..4 {
            let proof = self.read_chain(epoch, wanted, validate_latest).await;
            // A new checkpoint can retire and reopen the slot we just read.
            // Discard the entire proof (including any candidate) on head advance.
            match self.head().await? {
                Some(n) if n == epoch => return proof,
                Some(n) if n > epoch => epoch = n,
                _ => return Err(corrupt("head regressed")),
            }
        }
        Err(KallimaError::ConflictExhausted(
            "root advanced during verification".into(),
        ))
    }

    async fn read_chain(
        &self,
        mut epoch: u64,
        wanted: Option<u64>,
        validate_latest: bool,
    ) -> Result<(Root, Option<Bytes>)> {
        let physical = generation_ns(&self.ns, self.generation());
        let mut head: Option<Root> = None;
        let mut child: Option<Root> = None;
        let mut candidate = None;
        loop {
            let key = self.store.manifest_epoch_key(&physical, epoch);
            let bytes = self
                .store
                .get_bytes(&key)
                .await?
                .ok_or_else(|| corrupt(format!("missing epoch {epoch}")))?;
            let root = self.decode(&bytes)?;
            if root.epoch() != epoch || child.as_ref().is_some_and(|c| !c.follows(&root)) {
                return Err(corrupt(format!("broken link at epoch {epoch}")));
            }
            if wanted == Some(epoch) {
                candidate = Some(bytes);
            }
            let latest = head.get_or_insert_with(|| root.clone());
            if epoch == latest.checkpoint_epoch() + 1 {
                if root.view.parent != latest.view.checkpoint {
                    return Err(corrupt("checkpoint identity mismatch"));
                }
                if validate_latest {
                    Box::pin(self.validate_view(latest)).await?;
                }
                return Ok((latest.clone(), candidate));
            }
            child = Some(root);
            epoch -= 1;
        }
    }

    /// Select metadata only. The reader must validate the selected directory
    /// and its complete WAL frontier during replay before exposing any rows.
    /// Later appends are not part of the pinned view.
    pub(crate) async fn select_read_root(&self, wanted: Option<u64>) -> Result<Root> {
        let missing = || match wanted {
            Some(n) => KallimaError::SnapshotExpired(format!("root {n} is no longer active")),
            None => KallimaError::NamespaceNotFound(self.ns.clone()),
        };
        let epoch = self.head().await?.ok_or_else(missing)?;
        let (tip, candidate) = self.verify_from(epoch, wanted, false).await?;
        match wanted {
            None => Ok(tip),
            Some(_) => self.decode(&candidate.ok_or_else(missing)?),
        }
    }

    /// A fixed snapshot has already verified its complete ancestry. Reuse
    /// that proof only for the identical tip between two live head checks.
    /// Once the tip changes, prove the cut on the new chain (including the
    /// checkpoint fence); a late PUT cannot revive a retired epoch.
    pub(crate) async fn recheck_read_root(&self, previous: &Root) -> Result<Root> {
        let epoch = previous.epoch();
        let (first, tip) = self.head_with_tip().await?;
        if first == Some(epoch) {
            // In both layouts the tip GET is between two independent live
            // listings. Re-check the layout and abandon the proof on advance.
            if let Some(tip) = tip {
                let (last, confirmed) = self.head_with_tip().await?;
                if last == first && confirmed.as_ref() == Some(&tip) {
                    return Ok(tip);
                }
            } else {
                let physical = generation_ns(&self.ns, self.generation());
                let path = self.store.manifest_epoch_key(&physical, epoch);
                let bytes = self.store.get_bytes(&path).await?;
                if self.head().await? == Some(epoch) {
                    return self.decode(&bytes.ok_or_else(|| corrupt("missing read root"))?);
                }
            }
        }
        self.select_read_root(Some(epoch)).await
    }

    pub async fn latest(&self) -> Result<Option<Root>> {
        Ok(self.strict().verified(None).await?.map(|(root, _)| root))
    }

    /// Acknowledgement requires the exact proposal on the active chain.
    pub async fn resolve(&self, proposal: &Proposal) -> Result<Root> {
        self.strict().resolve_active(proposal).await
    }

    async fn resolve_active(&self, proposal: &Proposal) -> Result<Root> {
        self.check_scope(&proposal.root)?;
        let unknown = |reason: &str| {
            KallimaError::CommitUnknown(format!(
                "{} epoch {} commit {}: {reason}",
                self.ns,
                proposal.root.epoch(),
                proposal.root.commit_id()
            ))
        };
        match self.verified(Some(proposal.root.epoch())).await {
            Ok(Some((_, Some(bytes)))) if bytes == proposal.bytes => Ok(proposal.root.clone()),
            Ok(Some((_, Some(bytes)))) => {
                let other = self.decode(&bytes)?;
                if other.commit_id() == proposal.root.commit_id() {
                    Err(unknown("same ID with different contents"))
                } else {
                    Err(KallimaError::PreconditionFailed(
                        "another root won this slot".into(),
                    ))
                }
            }
            Ok(_) => Err(unknown("no active proof")),
            Err(e) => Err(unknown(&e.to_string())),
        }
    }

    /// Read-only resolution from saved bytes after process restart.
    pub async fn recover(&self, bytes: Bytes) -> Result<Root> {
        self.resolve(&Proposal {
            root: self.decode(&bytes)?,
            bytes,
        })
        .await
    }

    pub async fn commit(&self, proposal: &Proposal) -> Result<Root> {
        let root = &proposal.root;
        self.check_scope(root)?;
        let latest = self.verified(None).await?.map(|(root, _)| root);
        if latest
            .as_ref()
            .is_some_and(|current| current.epoch() >= root.epoch())
        {
            return self.resolve(proposal).await;
        }
        if latest.as_ref().map(Root::identity) != root.view.parent {
            return Err(KallimaError::PreconditionFailed("base changed".into()));
        }
        self.validate_view(root).await?;
        self.verify_staged_indexes(root, latest.as_ref()).await?;
        let key = self
            .store
            .manifest_epoch_key(&generation_ns(&self.ns, self.generation()), root.epoch());
        // Even an AlreadyExists or a transport failure can follow a successful
        // first PUT. Neither permits deleting staged data or rebuilding a batch.
        let _outcome = self.store.put_create(&key, proposal.bytes()).await;
        self.resolve_active(proposal).await
    }
}

#[cfg(test)]
mod tests;
