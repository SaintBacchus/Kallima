//! A primary index is visible only through the numbered root that names it.
//! Shared v3 segments survive routing edits. A run replacement retires only
//! its own index, keeping the sealed prefix eligible for indexed reads.
use super::*;
use points::Index;

impl View {
    pub(super) fn legacy_binding(&self) -> Result<u32> {
        let source = self
            .legacy
            .as_ref()
            .ok_or_else(|| corrupt("no sealed input"))?;
        Ok(crc32fast::hash(&encode(&(
            "legacy_index_v1",
            &self.namespace_id,
            &self.generation,
            source,
        ))?))
    }

    pub(super) fn run_binding(&self) -> Result<u32> {
        if !self.journal.has_runs() {
            return Err(corrupt("no compacted input"));
        }
        Ok(crc32fast::hash(&encode(&(
            "run_index_v1",
            &self.namespace_id,
            &self.generation,
            self.journal.run_binding_crc()?,
        ))?))
    }

    pub(super) fn check_indexes(&self) -> Result<()> {
        if let Some(index) = &self.legacy_index {
            index.check(self.legacy_binding()?)?;
        }
        if let Some(index) = &self.run_index {
            if index.has_lengths() {
                return Err(corrupt("unexpected text lengths on a run index"));
            }
            index.check(self.run_binding()?)?;
        }
        Ok(())
    }
}

impl Root {
    /// Active, published primary-index bytes. Superseded files held by
    /// checkpoints and pending uploads are excluded, as for compacted runs.
    pub fn primary_index_bytes(&self) -> u64 {
        self.view
            .legacy_index
            .as_ref()
            .map_or(0, Index::size)
            .saturating_add(self.view.run_index.as_ref().map_or(0, Index::size))
    }
}

impl RootLog {
    pub(crate) async fn prepare_indexes(
        &self,
        base: &Root,
        legacy: Option<Index>,
        limit: Option<u64>,
    ) -> Result<Proposal> {
        let mut view = self.edit(base)?;
        if let Some(index) = legacy {
            view.legacy_index = Some(index);
        }
        if base.run_count() > 0 {
            view.run_index = Some(
                self.build_runs(base)
                    .await?
                    .ok_or_else(|| corrupt("missing run index"))?,
            );
        }
        if view.legacy_index.is_none() && view.run_index.is_none() {
            return Err(KallimaError::PreconditionFailed(
                "no immutable rows to index".into(),
            ));
        }
        let (wal, segments) = base.legacy_sizes();
        let current = [wal, segments, base.run_bytes(), base.pending_bytes()]
            .into_iter()
            .chain(
                view.legacy_index
                    .iter()
                    .chain(&view.run_index)
                    .map(Index::size),
            )
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| corrupt("active storage size overflow"))?;
        if let Some(limit) = limit.filter(|&n| current > n) {
            return Err(KallimaError::QuotaExceeded {
                namespace: self.ns.clone(),
                resource: "max_storage_bytes",
                current,
                limit,
            });
        }
        self.proposal(view)
    }

    /// Read back every newly attached page before the manifest CAS. A stale
    /// writer cannot reattach an upload that lost the slot to quarantine.
    /// Inherited immutable files need no extra IO on unrelated publications.
    pub(super) async fn verify_staged_indexes(
        &self,
        root: &Root,
        base: Option<&Root>,
    ) -> Result<()> {
        for (next, old) in [
            (
                root.view.legacy_index.as_ref(),
                base.and_then(|r| r.view.legacy_index.as_ref()),
            ),
            (
                root.view.run_index.as_ref(),
                base.and_then(|r| r.view.run_index.as_ref()),
            ),
        ] {
            if let Some(index) = next.filter(|_| next != old) {
                index.verify(self).await?;
            }
        }
        Ok(())
    }
}
