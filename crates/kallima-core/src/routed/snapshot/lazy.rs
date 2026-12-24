//! Read-only, unpinned metadata cuts. A handle cannot publish or authorize GC.
use super::*;
mod aggregate;
mod pending;
mod scan;
mod text;
mod vector;
mod visible;
use std::collections::BTreeSet;

/// A fixed snapshot identity with deferred payload checks. Opening never
/// creates a namespace, reads historical data files, or registers a pin.
/// A checkpoint can retire the cut. Use a named snapshot for durable retention.
pub struct LazySnapshot {
    reader: RoutedWriter,
    root: Root,
    directory: Directory,
    cut: Cut,
    negatives: text::Negatives,
    cache: tokio::sync::OnceCell<Arc<legacy::text::Local>>,
}

impl RoutedWriter {
    /// Capture the current root on an existing writer. For a cold, read-only
    /// open use [LazySnapshot::open] directly to avoid a writer's eager bind.
    pub async fn lazy_snapshot(
        &self,
        now_ms: i64,
        validity: ValidityScope,
    ) -> Result<LazySnapshot> {
        LazySnapshot::capture(self.clone(), now_ms, validity).await
    }
}

impl LazySnapshot {
    /// Check the live generation, root chain, route pages and migration seal.
    /// WAL, compacted runs and historical rows are checked on access.
    pub async fn open(
        store: Arc<StorageClient>,
        ns: &str,
        now_ms: i64,
        validity: ValidityScope,
    ) -> Result<Self> {
        crate::storage::validate_namespace_id(ns)?;
        let listing = store.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.into()));
        }
        let generation = listing
            .generation
            .ok_or_else(|| KallimaError::NamespaceNotFound(ns.into()))?;
        Self::capture(
            RoutedWriter::at_generation(store, ns, generation)?,
            now_ms,
            validity,
        )
        .await
    }

    async fn capture(reader: RoutedWriter, now_ms: i64, validity: ValidityScope) -> Result<Self> {
        Self::at(reader, now_ms, validity, None).await
    }

    async fn at(
        reader: RoutedWriter,
        now_ms: i64,
        validity: ValidityScope,
        epoch: Option<u64>,
    ) -> Result<Self> {
        let root = reader.log.select_read_root(epoch).await?;
        let opened = async {
            reader.log.check_legacy_seal(&root).await?;
            Directory::open(
                reader.store.clone(),
                &reader.initial.namespace,
                reader.log.generation(),
                root.directory().clone(),
            )
            .await
        }
        .await;
        let directory = match opened {
            Ok(directory) => directory,
            Err(error) => {
                Self::check_cut(&reader.log, &root).await?;
                return Err(error);
            }
        };
        let cut = reader.cut(&root, &directory, now_ms, validity, None);
        Ok(Self {
            reader,
            root,
            directory,
            cut,
            negatives: Default::default(),
            cache: Default::default(),
        })
    }

    pub fn root(&self) -> &Root {
        &self.root
    }

    pub(in crate::routed) fn into_parts(self) -> (Root, Directory) {
        (self.root, self.directory)
    }

    pub fn eval_ts_ms(&self) -> i64 {
        self.cut.eval_ts_ms
    }

    pub fn validity(&self) -> ValidityScope {
        self.cut.validity
    }

    // Prove reachability through the *current* chain. A late PUT can recreate
    // a retired epoch, so a direct GET at that epoch is insufficient.
    pub(in crate::routed) async fn check_cut(log: &RootLog, root: &Root) -> Result<()> {
        match log.recheck_read_root(root).await {
            Ok(current) if &current == root => Ok(()),
            Ok(_) | Err(KallimaError::NamespaceDeleted(_)) => Err(expired()),
            Err(error) => Err(error),
        }
    }

    /// Read a single ID at this fixed view.
    pub async fn get(&self, id: &str) -> Result<Option<Document>> {
        Ok(self.get_many(&[id]).await?.pop().flatten())
    }

    /// Results preserve input order, duplicates and missing slots. The batch
    /// shares one proof, one WAL verification, and each selected index page.
    pub async fn get_many(&self, ids: &[&str]) -> Result<Vec<Option<Document>>> {
        Self::check_cut(&self.reader.log, &self.root).await?;
        let result = self.read_keys(&ids.iter().copied().collect()).await;
        // Also recheck after errors: racing GC may have retired this root.
        Self::check_cut(&self.reader.log, &self.root).await?;
        let (mut rows, state) = result?;
        rows.retain(|_, d| d.is_alive_and_valid(self.validity(), self.eval_ts_ms()));
        if let Some(schema) = state.schema {
            for row in rows.values_mut() {
                schema.apply_read_defaults(&mut row.attributes, None);
            }
        }
        Ok(ids.iter().map(|id| rows.get(*id).cloned()).collect())
    }

    pub(in crate::routed) async fn read_keys(
        &self,
        keys: &BTreeSet<&str>,
    ) -> Result<(BTreeMap<String, Document>, WriteState)> {
        let reader = &self.reader;
        let mut needed = keys.clone();
        let mut rows = BTreeMap::new();
        reader
            .log
            .replay_points(&self.root, &self.directory, keys, |op| match op {
                WalOp::Upsert { document } => {
                    needed.remove(document.id.as_str());
                    rows.insert(document.id.clone(), document);
                }
                WalOp::Delete { id } => {
                    needed.remove(id.as_str());
                    rows.remove(&id);
                }
                _ => unreachable!("validated replacement or delete"),
            })
            .await?;
        // Both routed tombstones and expired replacements mask older rows.
        let state = if let Some((source, batches)) = reader.log.legacy_input(&self.root).await? {
            let legacy_state = legacy::state(&source, &batches)?;
            if !needed.is_empty() {
                rows.extend(
                    legacy::lookup_many(reader, &self.root, &source, batches, &needed).await?,
                );
            }
            if self.root.write_state().is_empty() {
                legacy_state
            } else {
                reader.state(&self.root)?
            }
        } else {
            reader.state(&self.root)?
        };
        Ok((rows, state))
    }

    /// Explicitly pay the cost of building the complete synchronous reference
    /// view. The returned view is independent of later remote retention.
    pub async fn materialize(&self) -> Result<RoutedSnapshot> {
        let result = self
            .reader
            .read_cut(Some(&self.cut), None, self.eval_ts_ms(), self.validity())
            .await;
        Self::check_cut(&self.reader.log, &self.root).await?;
        result
    }
}
