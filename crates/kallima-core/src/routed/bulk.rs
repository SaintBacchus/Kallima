//! Direct-to-run ingestion for an existing, empty routed namespace.
use super::*;
use crate::storage::root_chain::{BulkImportOptions, MaintenancePool, PreparedBulkImport};

impl RoutedWriter {
    /// Prepare a single offline batch. This uploads unreachable immutable
    /// runs only. Save the ticket before registration, then register via
    /// RootLog::register_bulk_import and publish via RootLog::publish_build.
    /// A change to the selected root before registration invalidates the work.
    ///
    /// Input and normalization state are batch-sized. Range scratch and
    /// transfer rates are charged to the supplied shared maintenance pool.
    pub async fn prepare_bulk_import(
        &self,
        changes: &[Change],
        now_ms: i64,
        options: BulkImportOptions,
        pool: &MaintenancePool,
    ) -> Result<PreparedBulkImport> {
        options.validate()?;
        pool.background(&self.initial.namespace, async {
            let snapshot = self
                .lazy_snapshot(now_ms, crate::ValidityScope::All)
                .await?;
            let (base, directory) = snapshot.into_parts();
            if !base.can_import() {
                return Err(KallimaError::PreconditionFailed(
                    "bulk import requires an empty routed namespace".into(),
                ));
            }
            let mut state = self.state(&base)?;
            if state.quota.max_docs.is_some() {
                state.live = Some(live::Live::new(now_ms));
            }
            // A repeated key or condition observes all earlier changes, even
            // across range cuts. No per-worker clock or policy decision.
            let (ops, _) = validate::normalize(
                changes,
                base.epoch(),
                now_ms,
                &mut BTreeMap::new(),
                &mut state,
            )?;
            if ops.is_empty() {
                return Err(KallimaError::InvalidArgument("empty import".into()));
            }
            state.wal_seq = 1;
            let encoded = serde_json::to_string(&state)
                .map_err(|e| KallimaError::Serialization(e.to_string()))?;
            self.log
                .stage_bulk(&base, &directory, ops, encoded, options)
                .await
        })
        .await
    }
}
