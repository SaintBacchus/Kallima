//! Read-only, unpinned metadata cuts. A handle cannot publish or authorize GC.
use super::*;

/// A fixed snapshot identity with deferred payload checks. Opening never
/// creates a namespace, reads historical data files, or registers a pin.
/// A checkpoint can retire the cut. Use a named snapshot for durable retention.
pub struct LazySnapshot {
    reader: RoutedWriter,
    root: Root,
    directory: Directory,
    cut: Cut,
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
        let root = reader.log.select_read_root(None).await?;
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
        })
    }

    pub fn root(&self) -> &Root {
        &self.root
    }

    pub fn eval_ts_ms(&self) -> i64 {
        self.cut.eval_ts_ms
    }

    pub fn validity(&self) -> ValidityScope {
        self.cut.validity
    }

    // Prove reachability through the *current* chain. A late PUT can recreate
    // a retired epoch, so a direct GET at that epoch is insufficient.
    async fn check_cut(log: &RootLog, root: &Root) -> Result<()> {
        match log.select_read_root(Some(root.epoch())).await {
            Ok(current) if &current == root => Ok(()),
            Ok(_) | Err(KallimaError::NamespaceDeleted(_)) => Err(expired()),
            Err(error) => Err(error),
        }
    }

    /// Read only the requested document. Until runs have a persistent key
    /// index this verifies all committed fragments, keeping one winning row.
    pub async fn get(&self, id: &str) -> Result<Option<Document>> {
        Self::check_cut(&self.reader.log, &self.root).await?;
        let result = self.read_one(id).await;
        // Also recheck after errors: racing GC may have retired this root.
        Self::check_cut(&self.reader.log, &self.root).await?;
        result
    }

    async fn read_one(&self, id: &str) -> Result<Option<Document>> {
        let reader = &self.reader;
        let mut replacement = None;
        reader
            .log
            .replay_batches(&self.root, &self.directory, |op| match op {
                WalOp::Upsert { document } if document.id == id => {
                    replacement = Some(Some(document))
                }
                WalOp::Delete { id: key } if key == id => replacement = Some(None),
                _ => {}
            })
            .await?;

        // A routed tombstone or an expired replacement must mask every
        // older row. Only a missing routed operation can consult the base.
        let needs_base = replacement.is_none();
        let mut row = replacement.flatten();
        let state = if let Some((source, batches)) = reader.log.legacy_input(&self.root).await? {
            let legacy_state = legacy::state(&source, &batches)?;
            if needs_base {
                row = legacy::lookup(reader.store.clone(), &source, batches, id).await?;
            }
            if self.root.write_state().is_empty() {
                legacy_state
            } else {
                reader.state(&self.root)?
            }
        } else {
            reader.state(&self.root)?
        };
        let mut visible = row.filter(|d| d.is_alive_and_valid(self.validity(), self.eval_ts_ms()));
        if let (Some(doc), Some(schema)) = (&mut visible, state.schema) {
            schema.apply_read_defaults(&mut doc.attributes, None);
        }
        Ok(visible)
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
