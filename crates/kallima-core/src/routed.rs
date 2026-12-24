//! Experimental group commits. Conditions see raw versions selected from
//! one fixed root, including earlier changes in the same request. Upgrading
//! a live v3 writer always requires an explicit migration.
use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::config::NamespaceQuota;
use crate::error::{KallimaError, Result};
use crate::schema::{NamespaceSchema, WriteCondition};
use crate::storage::root_chain::{Proposal, Root, RootLog};
use crate::storage::routing::Directory;
use crate::storage::wal::{WalBatch, WalOp};
use crate::storage::StorageClient;
use crate::{Document, SupersedeResult};

mod bulk;
mod legacy;
mod live;
mod search;
mod snapshot;
mod stream;
mod validate;
mod working_set;
pub use crate::storage::root_chain::StreamImport;
pub use search::{RoutedHits, RoutedPlan, RoutedQuery, SharedRange};
pub use snapshot::{LazySnapshot, RoutedPage, RoutedSnapshot};

/// Opt-in comparison for immutable, multi-term body search. Both
/// experimental modes use the same exact, global BM25 statistics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextSchedule {
    Baseline,
    OrderOnly,
    Prune,
}

#[derive(Default, Debug)]
pub struct TextScheduleStats {
    /// Segments with at least one possible term and a proven score bound.
    pub bounded: usize,
    /// Bounded segments strictly below the current branch cutoff.
    pub skipped: usize,
    /// Actual posting scans, excluding Bloom misses and score cutoffs.
    pub scanned: usize,
}

#[derive(Clone, Debug)]
pub struct Change {
    pub op: WalOp,
    pub condition: WriteCondition,
}

#[derive(Debug, Clone)]
pub struct Receipt {
    pub wal_seq: u64,
    pub revisions: Vec<SupersedeResult>,
}

#[derive(Serialize, Deserialize, Default, Clone)]
struct WriteState {
    namespace: String,
    quota: NamespaceQuota,
    schema: Option<NamespaceSchema>,
    vector_dim: Option<usize>,
    named_dims: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    live: Option<live::Live>,
    keys: BTreeMap<String, SupersedeResult>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    legacy_keys: BTreeMap<String, String>,
    wal_seq: u64,
}

pub struct PreparedBatch {
    namespace: String,
    generation: Option<String>,
    proposal: Option<Proposal>,
    receipt: Receipt,
}

impl PreparedBatch {
    /// Persist before commit if recovery after process loss is required.
    /// A fully deduplicated group does not need a new proposal.
    pub fn proposal_bytes(&self) -> Option<Bytes> {
        self.proposal.as_ref().map(Proposal::bytes)
    }
}

#[derive(Clone)]
pub struct RoutedWriter {
    store: Arc<StorageClient>,
    log: RootLog,
    initial: WriteState,
}

impl RoutedWriter {
    /// Reuse validation only on stores with strong per-object identity and
    /// consistent listings. Every cold bind and explicit audit remains strict.
    /// Proofs are bounded, process-local and shared by subsequent clones.
    pub fn enable_incremental_validation(&mut self) {
        self.log.enable_incremental_validation();
    }

    /// Use the same validation context for topology changes and compaction.
    pub fn root_log(&self) -> &RootLog {
        &self.log
    }

    pub async fn open(store: Arc<StorageClient>, ns: &str) -> Result<Self> {
        Self::open_with(store, ns, NamespaceQuota::default(), None).await
    }

    /// Bootstrap policy only. Once the first batch wins, all writers inherit
    /// its durable policy, including writers that staged against a stale root.
    pub async fn open_with(
        store: Arc<StorageClient>,
        ns: &str,
        quota: NamespaceQuota,
        schema: Option<NamespaceSchema>,
    ) -> Result<Self> {
        let log = RootLog::bind(store.clone(), ns).await?;
        Ok(Self {
            store,
            log,
            initial: WriteState {
                namespace: ns.to_owned(),
                quota,
                schema,
                ..Default::default()
            },
        })
    }

    async fn load(&self) -> Result<(Root, Directory, BTreeMap<String, Document>, WriteState)> {
        let ns = &self.initial.namespace;
        let root = self
            .log
            .latest()
            .await?
            .ok_or_else(|| KallimaError::NamespaceNotFound(ns.clone()))?;
        let (dir, docs, state, _) = self.materialize(&root).await?;
        Ok((root, dir, docs, state))
    }

    async fn materialize(
        &self,
        root: &Root,
    ) -> Result<(
        Directory,
        BTreeMap<String, Document>,
        WriteState,
        legacy::text::BodyCompatibility,
    )> {
        let ns = &self.initial.namespace;
        let dir = Directory::open(
            self.store.clone(),
            ns,
            self.log.generation(),
            root.directory().clone(),
        )
        .await?;
        let (mut docs, state, body) =
            if let Some((source, batches)) = self.log.legacy_input(root).await? {
                let docs = legacy::replay(self.store.clone(), &source, &batches).await?;
                let state = if root.write_state().is_empty() {
                    legacy::state(&source, &batches)?
                } else {
                    self.state(root)?
                };
                (
                    docs,
                    state,
                    legacy::text::BodyCompatibility::for_source(root, &source),
                )
            } else {
                (BTreeMap::new(), self.state(root)?, Default::default())
            };
        self.log
            .replay_batches(root, &dir, |op| match op {
                WalOp::Upsert { document } => {
                    docs.insert(document.id.clone(), document);
                }
                WalOp::Delete { id } => {
                    docs.remove(&id);
                }
                _ => unreachable!("validated replacement or delete"),
            })
            .await?;
        Ok((dir, docs, state, body))
    }

    /// Materialized reference replay, including unexpired and expired records.
    pub async fn replay(&self) -> Result<(Root, BTreeMap<String, Document>)> {
        let (root, _, docs, _) = self.load().await?;
        Ok((root, docs))
    }

    fn state(&self, base: &Root) -> Result<WriteState> {
        let state = if base.wal_seq() == 0 {
            self.initial.clone()
        } else {
            serde_json::from_str(base.write_state())
                .map_err(|e| KallimaError::CorruptArtifact(e.to_string()))?
        };
        if state.namespace != self.initial.namespace || state.wal_seq != base.wal_seq() {
            return Err(KallimaError::CorruptArtifact(
                "routed write state mismatch".into(),
            ));
        }
        Ok(state)
    }

    pub async fn prepare(&self, changes: &[Change], now: i64) -> Result<PreparedBatch> {
        self.prepare_changes(changes, now, false).await
    }

    async fn prepare_changes(
        &self,
        changes: &[Change],
        now: i64,
        offline: bool,
    ) -> Result<PreparedBatch> {
        let (base, dir, mut docs, mut state) = Box::pin(self.working_set(changes, now)).await?;
        if offline && !base.can_import() {
            return Err(KallimaError::PreconditionFailed(
                "import requires an empty routed namespace".into(),
            ));
        }
        let (ops, revisions) =
            validate::normalize(changes, base.epoch(), now, &mut docs, &mut state)?;
        let proposal = if ops.is_empty() {
            None
        } else {
            state.wal_seq = state
                .wal_seq
                .checked_add(1)
                .ok_or_else(|| KallimaError::InvalidArgument("WAL sequence exhausted".into()))?;
            let (wal, segments) = base.legacy_sizes();
            let limit = [
                state
                    .quota
                    .max_wal_pending_bytes
                    .map(|n| n.saturating_sub(wal)),
                state.quota.max_storage_bytes.map(|n| {
                    n.saturating_sub(wal)
                        .saturating_sub(segments)
                        .saturating_sub(base.run_bytes())
                        .saturating_sub(base.primary_index_bytes())
                }),
            ]
            .into_iter()
            .flatten()
            .min();
            let encoded = serde_json::to_string(&state)
                .map_err(|e| KallimaError::Serialization(e.to_string()))?;
            let batch = WalBatch {
                seq: state.wal_seq,
                written_at_ms: now,
                ops,
            };
            Some(
                self.log
                    .stage_batch(&base, &dir, batch, encoded, limit)
                    .await?,
            )
        };
        Ok(PreparedBatch {
            namespace: self.initial.namespace.clone(),
            generation: self.log.generation().map(str::to_owned),
            proposal,
            receipt: Receipt {
                wal_seq: state.wal_seq,
                revisions,
            },
        })
    }

    /// Stage a normalized offline batch in an empty routed namespace.
    /// The input WAL remains private until all assigned ranges are published.
    pub async fn begin_import(
        &self,
        changes: &[Change],
        now_ms: i64,
        cuts: Vec<String>,
        max_rows: usize,
        max_bytes: u64,
    ) -> Result<crate::storage::root_chain::BuildTicket> {
        RootLog::validate_build_limits(&cuts, max_rows, max_bytes)?;
        let batch = self.prepare_changes(changes, now_ms, true).await?;
        let input = batch
            .proposal
            .ok_or_else(|| KallimaError::InvalidArgument("empty import".into()))?;
        self.log
            .begin_import_proposal(input, cuts, max_rows, max_bytes)
            .await
    }

    pub async fn commit(&self, batch: &PreparedBatch) -> Result<Receipt> {
        if batch.namespace != self.initial.namespace
            || batch.generation.as_deref() != self.log.generation()
        {
            return Err(KallimaError::PreconditionFailed("foreign batch".into()));
        }
        if let Some(proposal) = &batch.proposal {
            self.log.commit(proposal).await?;
        }
        Ok(batch.receipt.clone())
    }

    pub async fn recover(&self, bytes: Bytes) -> Result<Root> {
        self.log.recover(bytes).await
    }

    pub async fn write(&self, changes: &[Change], now: i64) -> Result<Receipt> {
        for _ in 0..4 {
            let batch = self.prepare(changes, now).await?;
            match self.commit(&batch).await {
                // Only a verified, different winner permits a fresh evaluation.
                Err(KallimaError::PreconditionFailed(_)) => continue,
                outcome => return outcome,
            }
        }
        Err(KallimaError::ConflictExhausted(
            self.initial.namespace.clone(),
        ))
    }
}

#[cfg(test)]
mod tests;
