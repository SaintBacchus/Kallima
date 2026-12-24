//! Normalize one disjoint group at a time. Keep dimension checks, the
//! expiring live count and the upload budget shared across the whole input.
use super::*;
use crate::storage::root_chain::{BulkImportOptions, MaintenancePool, PreparedBulkImport};

impl RoutedWriter {
    /// Read one immutable, disjoint ID range per call, in cut order. Empty
    /// ranges are allowed, duplicate IDs are not. Each group contains at
    /// most `options.max_rows` documents. A restart replays these groups to
    /// verify the same input, without re-uploading complete matching runs.
    ///
    /// Persist each checkpoint atomically before returning from `save`.
    /// Source and checkpoint callbacks are synchronous. Keep blocking work
    /// off latency-sensitive runtime threads. After preparation, save the
    /// ticket and use the ordinary bulk registration and publication APIs.
    pub async fn prepare_stream_import(
        &self,
        input: StreamImport,
        options: BulkImportOptions,
        pool: &MaintenancePool,
        mut read: impl FnMut(usize) -> Result<Vec<Document>>,
        save: impl FnMut(Bytes) -> Result<()>,
    ) -> Result<PreparedBulkImport> {
        options.validate()?;
        pool.background(&self.initial.namespace, async {
            let now = input.now_ms();
            let snapshot = self.lazy_snapshot(now, crate::ValidityScope::All).await?;
            let (base, directory) = snapshot.into_parts();
            let mut state = self.state(&base)?;
            if state.quota.max_docs.is_some() {
                state.live = Some(live::Live::new(now));
            }
            let encode = |state: &WriteState| {
                serde_json::to_string(state).map_err(|e| KallimaError::Serialization(e.to_string()))
            };
            let limit = options.max_rows;
            let mut stream = self
                .log
                .begin_stream(input, &base, options, encode(&state)?)?;
            stream
                .stage(
                    &directory,
                    |index| {
                        let rows = read(index)?;
                        if rows.is_empty() {
                            return Ok(Vec::new());
                        }
                        if rows.len() > limit {
                            return Err(KallimaError::InvalidArgument(
                                "stream group exceeds row limit".into(),
                            ));
                        }
                        let changes: Vec<_> = rows
                            .into_iter()
                            .map(|document| Change {
                                op: WalOp::Upsert { document },
                                condition: WriteCondition::None,
                            })
                            .collect();
                        let mut documents = BTreeMap::new();
                        let (ops, _) = validate::normalize(
                            &changes,
                            base.epoch(),
                            now,
                            &mut documents,
                            &mut state,
                        )?;
                        if documents.len() != changes.len() {
                            return Err(KallimaError::InvalidArgument(
                                "duplicate stream ID".into(),
                            ));
                        }
                        Ok(ops)
                    },
                    save,
                )
                .await?;
            state.wal_seq = 1;
            stream.finish(encode(&state)?)
        })
        .await
    }
}
