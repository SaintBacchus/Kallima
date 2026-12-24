//! Frozen, materialized read reference for fixed-route roots. A cursor names a
//! view, it does not retain it or authorize a historical read.
mod lazy;
pub use lazy::LazySnapshot;

use super::*;
use crate::ValidityScope;
use std::ops::Bound::{Excluded, Unbounded};

#[derive(Debug)]
pub struct RoutedPage {
    pub documents: Vec<Document>,
    pub next: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cut {
    namespace: String,
    generation: Option<String>,
    epoch: u64,
    commit_id: String,
    routing_epoch: u64,
    wal_seq: u64,
    heads: BTreeMap<u64, u64>,
    eval_ts_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pin: Option<String>,
    validity: ValidityScope,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cursor {
    cut: Cut,
    after: String,
}

fn invalid() -> KallimaError {
    KallimaError::InvalidArgument("invalid routed cursor".into())
}

fn expired() -> KallimaError {
    KallimaError::SnapshotExpired("routed cursor has lost its original view".into())
}

impl Cursor {
    // Accidental corruption detection only. Never accept a path from a token.
    fn encode(&self) -> Result<String> {
        let json =
            serde_json::to_string(self).map_err(|e| KallimaError::Serialization(e.to_string()))?;
        Ok(format!(
            "ks1-{:08x}-{json}",
            crc32fast::hash(json.as_bytes())
        ))
    }

    fn decode(token: &str) -> Result<Self> {
        let (sum, json) = token
            .strip_prefix("ks1-")
            .and_then(|s| s.split_once('-'))
            .ok_or_else(invalid)?;
        if sum != format!("{:08x}", crc32fast::hash(json.as_bytes())) {
            return Err(invalid());
        }
        serde_json::from_str(json).map_err(|_| invalid())
    }
}

/// Visible replacements after global batch and ordinal replay. This in-memory
/// view needs no further reads, even when a later checkpoint retires its root.
pub struct RoutedSnapshot {
    root: Root,
    cut: Cut,
    pub(super) body: legacy::text::BodyCompatibility,
    pub(super) documents: BTreeMap<String, Document>,
    pub(super) directory: Directory,
}

impl RoutedSnapshot {
    pub fn root(&self) -> &Root {
        &self.root
    }
    pub fn eval_ts_ms(&self) -> i64 {
        self.cut.eval_ts_ms
    }
    pub fn validity(&self) -> ValidityScope {
        self.cut.validity
    }
    pub fn get(&self, id: &str) -> Option<&Document> {
        self.documents.get(id)
    }
    /// Borrow the already materialized rows in ascending ID order.
    pub fn iter(&self) -> impl Iterator<Item = &Document> {
        self.documents.values()
    }

    pub fn count(&self) -> usize {
        self.documents.len()
    }

    /// Ascending UTF-8 ID order, matching the default single-stream scan.
    pub fn page(&self, limit: usize) -> Result<RoutedPage> {
        self.page_after(None, limit)
    }

    fn page_after(&self, after: Option<&str>, limit: usize) -> Result<RoutedPage> {
        if after.is_some_and(|s| !self.documents.contains_key(s)) {
            return Err(invalid());
        }
        let mut rows = self
            .documents
            .range::<str, _>((after.map_or(Unbounded, Excluded), Unbounded));
        let documents: Vec<_> = rows.by_ref().take(limit).map(|(_, d)| d.clone()).collect();
        let next = match documents.last() {
            Some(last) if rows.next().is_some() => Some(
                Cursor {
                    cut: self.cut.clone(),
                    after: last.id.clone(),
                }
                .encode()?,
            ),
            _ => None,
        };
        Ok(RoutedPage { documents, next })
    }
}

impl RoutedWriter {
    pub async fn snapshot(&self, now_ms: i64, validity: ValidityScope) -> Result<RoutedSnapshot> {
        self.read_cut(None, None, now_ms, validity).await
    }

    /// Persist a verified root and evaluation instant. The original cursor
    /// remains ordinary; open the named view for a retained continuation.
    pub async fn pin_snapshot(&self, name: &str, view: &RoutedSnapshot) -> Result<Root> {
        self.log.pin(name, view.root(), view.eval_ts_ms()).await
    }

    pub async fn pinned_snapshot(
        &self,
        name: &str,
        validity: ValidityScope,
    ) -> Result<RoutedSnapshot> {
        self.read_cut(None, Some(name), 0, validity).await
    }

    pub async fn unpin_snapshot(&self, name: &str) -> Result<Root> {
        self.log.remove_hold(name, true).await
    }

    /// Resume on a fresh client without initializing a missing namespace or
    /// reading any WAL beyond the cursor's cut.
    pub async fn resume_in(
        store: Arc<StorageClient>,
        ns: &str,
        token: &str,
        limit: usize,
    ) -> Result<RoutedPage> {
        let cursor = Cursor::decode(token)?;
        let generation = cursor.cut.generation.clone().ok_or_else(invalid)?;
        Self::at_generation(store, ns, generation)?
            .continue_page(cursor, limit)
            .await
    }

    fn at_generation(store: Arc<StorageClient>, ns: &str, generation: String) -> Result<Self> {
        Ok(Self {
            log: RootLog::for_cursor(store.clone(), ns, generation)?,
            store,
            initial: WriteState {
                namespace: ns.into(),
                ..Default::default()
            },
        })
    }

    /// A cursor can be resumed after a cold open, but never on a newer root.
    pub async fn resume(&self, token: &str, limit: usize) -> Result<RoutedPage> {
        self.continue_page(Cursor::decode(token)?, limit).await
    }

    async fn continue_page(&self, cursor: Cursor, limit: usize) -> Result<RoutedPage> {
        let cut = &cursor.cut;
        if cut.namespace != self.initial.namespace
            || cut.generation.as_deref() != self.log.generation()
        {
            return Err(expired());
        }
        let result = self
            .read_cut(Some(cut), cut.pin.as_deref(), cut.eval_ts_ms, cut.validity)
            .await;
        match result {
            Err(KallimaError::NamespaceDeleted(_)) => Err(expired()),
            other => other?.page_after(Some(&cursor.after), limit),
        }
    }

    fn cut(
        &self,
        root: &Root,
        directory: &Directory,
        eval_ts_ms: i64,
        validity: ValidityScope,
        pin: Option<&str>,
    ) -> Cut {
        Cut {
            namespace: self.initial.namespace.clone(),
            generation: self.log.generation().map(str::to_owned),
            epoch: root.epoch(),
            commit_id: root.commit_id().into(),
            routing_epoch: directory.epoch(),
            wal_seq: root.wal_seq(),
            heads: root.stream_heads().clone(),
            eval_ts_ms,
            pin: pin.map(str::to_owned),
            validity,
        }
    }

    async fn read_cut(
        &self,
        wanted: Option<&Cut>,
        pin: Option<&str>,
        eval_ts_ms: i64,
        validity: ValidityScope,
    ) -> Result<RoutedSnapshot> {
        let (root, eval_ts_ms) = if let Some(name) = pin {
            let (root, time) = self.log.held_at(name).await?;
            (root, time.ok_or_else(expired)?)
        } else {
            (
                self.log.select_read_root(wanted.map(|c| c.epoch)).await?,
                eval_ts_ms,
            )
        };
        if wanted.is_some_and(|c| {
            c.commit_id != root.commit_id()
                || c.wal_seq != root.wal_seq()
                || &c.heads != root.stream_heads()
        }) {
            return Err(expired());
        }
        let (directory, mut documents, state, body) = match self.materialize(&root).await {
            Ok(rows) => rows,
            Err(error) => {
                // A missing dependency is corruption while the original root
                // is still protected. A checkpoint racing replay can retire it.
                if let Some(name) = pin {
                    let (held, _) = self.log.held_at(name).await?;
                    if held != root {
                        return Err(expired());
                    }
                } else if wanted.is_some() {
                    self.log.select_read_root(Some(root.epoch())).await?;
                }
                return Err(error);
            }
        };
        let cut = self.cut(&root, &directory, eval_ts_ms, validity, pin);
        if wanted.is_some_and(|c| c != &cut) {
            return Err(expired());
        }
        // Applying TTL before choosing the last replacement would resurrect
        // an older, longer-lived version of the same ID.
        documents.retain(|_, d| d.is_alive_and_valid(validity, eval_ts_ms));
        if let Some(schema) = state.schema {
            for d in documents.values_mut() {
                schema.apply_read_defaults(&mut d.attributes, None);
            }
        }
        Ok(RoutedSnapshot {
            root,
            cut,
            body,
            directory,
            documents,
        })
    }
}
