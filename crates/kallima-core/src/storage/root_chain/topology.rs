//! Manual, same-generation topology changes. Publish the final parent
//! frontiers and new write targets in one numbered root. No KSEG reader,
//! bitmap reconstruction or server-side object copy is involved.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyChange {
    Split { parent: u64, at: u64 },
    Merge { left: u64, right: u64 },
}

impl RootLog {
    /// Prepare once when the caller needs to retain proposal bytes for
    /// recovery after a crash. Only commit grants the new streams visibility.
    pub async fn prepare_switch(&self, change: TopologyChange) -> Result<Proposal> {
        let base = self.select_read_root(None).await?;
        self.stage_switch(&base, change).await
    }

    async fn stage_switch(&self, base: &Root, change: TopologyChange) -> Result<Proposal> {
        let next = self.changed_directory(base, change).await?;
        self.prepare(Some(base), &next, false)
    }

    pub(super) async fn changed_directory(
        &self,
        base: &Root,
        change: TopologyChange,
    ) -> Result<Directory> {
        let old = Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            base.directory().clone(),
        )
        .await?;
        match change {
            TopologyChange::Split { parent, at } => old.split(parent, at).await,
            TopologyChange::Merge { left, right } => old.merge(left, right).await,
        }
    }

    /// Rebuild on a proven competing publication only. A lost reply is
    /// resolved against the original proposal, never by allocating new IDs.
    pub async fn switch(&self, change: TopologyChange) -> Result<Root> {
        let mut base = self.select_read_root(None).await?;
        for _ in 0..4 {
            let proposal = self.stage_switch(&base, change).await?;
            match self.commit(&proposal).await {
                Err(KallimaError::PreconditionFailed(_)) => {
                    let current = self.select_read_root(None).await?;
                    if current.directory() != base.directory() {
                        return Err(KallimaError::PreconditionFailed(
                            "routing changed during switch".into(),
                        ));
                    }
                    base = current;
                }
                result => return result,
            }
        }
        Err(KallimaError::ConflictExhausted(
            "manual routing change".into(),
        ))
    }
}
