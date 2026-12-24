//! A cache entry proves a complete sequence of object *identities*, never
//! the result of a point read. Every use re-lists the relevant data prefixes.
//! No locks are held during I/O. A competing fill can only cost cache hits.
use super::*;
use crate::storage::ValidationTag;
use object_store::path::Path;
use std::sync::Mutex;

const PART_LIMIT: usize = 4096;

#[derive(Clone, Default)]
pub(in crate::storage::root_chain) struct ProofCache(Arc<Mutex<Option<Arc<Verified>>>>);

struct Verified {
    cut: Identity,
    checkpoint: Option<Identity>,
    runs: Option<fold::RunProof>,
    batches: BTreeMap<u64, Arc<Group>>,
}

pub(super) struct Group {
    route: Arc<RoutingRoot>,
    parts: Vec<Part>,
    tags: BTreeMap<Path, ValidationTag>,
    // A negative answer permits skipping bodies. On a possible hit the
    // entire batch, including all non-matching siblings, is checked again.
    filter: [u64; 32],
}

impl Group {
    pub(super) fn new(route: Arc<RoutingRoot>, parts: &[Part]) -> Self {
        Self {
            route,
            parts: parts.to_vec(),
            tags: BTreeMap::new(),
            filter: [0; 32],
        }
    }

    fn bits(id: &str) -> [(usize, u64); 2] {
        let hash = crc32fast::hash(id.as_bytes());
        [hash, hash >> 16].map(|v| (v as usize / 64 % 32, 1 << (v % 64)))
    }

    pub(super) fn record(&mut self, path: Path, tag: Option<ValidationTag>) {
        if let Some(tag) = tag {
            self.tags.insert(path, tag);
        }
    }

    pub(super) fn include(&mut self, id: &str) {
        for (i, mask) in Self::bits(id) {
            self.filter[i] |= mask;
        }
    }

    fn might_contain(&self, key: &str) -> bool {
        Self::bits(key)
            .iter()
            .all(|&(i, mask)| self.filter[i] & mask != 0)
    }
}

pub(super) struct Pass {
    cache: ProofCache,
    prior: Option<Arc<Verified>>,
    pub(super) tags: BTreeMap<Path, ValidationTag>,
    next: Verified,
}

impl Pass {
    pub(super) async fn begin(log: &RootLog, root: &Root, enabled: bool) -> Result<Option<Self>> {
        let Some(cache) = log.proofs.as_ref().filter(|_| enabled) else {
            return Ok(None);
        };
        let prior = cache
            .0
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
            .filter(|v| {
                v.checkpoint == root.view.checkpoint
                    && (v.cut == root.identity() || Some(&v.cut) == root.view.parent.as_ref())
            });
        let mut paths = BTreeSet::new();
        if let Some(old) = &prior {
            paths.extend(old.batches.values().flat_map(|g| g.tags.keys().cloned()));
            if let Some(proof) = &old.runs {
                paths.extend(proof.paths(log));
            }
        }
        let tags = if paths.is_empty() {
            BTreeMap::new()
        } else {
            log.store.validation_tags(&paths).await?
        };
        let next = Verified {
            cut: root.identity(),
            checkpoint: root.view.checkpoint.clone(),
            runs: None,
            batches: BTreeMap::new(),
        };
        Ok(Some(Self {
            cache: cache.clone(),
            prior,
            tags,
            next,
        }))
    }

    pub(super) fn runs(&self) -> Option<&fold::RunProof> {
        self.prior.as_ref()?.runs.as_ref()
    }

    pub(super) fn keep_runs(&mut self, proof: Option<fold::RunProof>) {
        self.next.runs = proof;
    }

    pub(super) fn reuse(
        &mut self,
        seq: u64,
        route: &RoutingRoot,
        parts: &[Part],
        keys: Option<&BTreeSet<&str>>,
    ) -> bool {
        let Some(g) = self.prior.as_ref().and_then(|v| v.batches.get(&seq)) else {
            return false;
        };
        if g.parts != parts
            || g.route.as_ref() != route
            || g.tags
                .iter()
                .any(|(path, tag)| self.tags.get(path) != Some(tag))
            || keys.is_some_and(|ids| ids.iter().any(|id| g.might_contain(id)))
        {
            return false;
        }
        self.next.batches.insert(seq, g.clone());
        true
    }

    pub(super) fn group(&self, route: &RoutingRoot, parts: &[Part], total: usize) -> Option<Group> {
        if total > PART_LIMIT {
            return None;
        }
        let route = self
            .next
            .batches
            .last_key_value()
            .map(|(_, p)| &p.route)
            .filter(|r| r.as_ref() == route)
            .cloned()
            .unwrap_or_else(|| Arc::new(route.clone()));
        Some(Group::new(route, parts))
    }

    pub(super) fn checked(&mut self, seq: u64, g: Group) {
        if g.tags.len() == g.parts.len() {
            self.next.batches.insert(seq, Arc::new(g));
        }
    }

    pub(super) fn finish(self) {
        if let Ok(mut slot) = self.cache.0.lock() {
            *slot = Some(Arc::new(self.next));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn cached_group_cannot_hide_duplicate_positions_with_valid_checksums() -> Result<()> {
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let mut log = RootLog::bind(store.clone(), "wal-positions").await?;
        log.enable_incremental_validation();
        let directory = Directory::single(store.clone(), "wal-positions", log.generation()).await?;
        let initial = log.commit(&log.prepare(None, &directory, false)?).await?;
        let batch = WalBatch {
            seq: 1,
            written_at_ms: 1,
            ops: ["a", "b"]
                .into_iter()
                .map(|id| WalOp::Delete { id: id.into() })
                .collect(),
        };
        let proposal = log
            .stage_batch(&initial, &directory, batch, String::new(), None)
            .await?;
        let parent = log.commit(&proposal).await?;
        let mut view = log.edit(&parent)?;
        let part = &mut view.journal.batches[0][0];
        let path = store.key(&part.key(&log));
        let mut bytes = store
            .get_bytes(&path)
            .await?
            .ok_or_else(|| corrupt("missing test WAL"))?
            .to_vec();
        // Repeat position 0 in KPW1, leaving the embedded WAL frame intact.
        bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
        part.crc32 = crc32fast::hash(&bytes);
        view.journal.setsum = Setsum::from_wal(1, 2, part.crc32);
        store.put_overwrite(&path, bytes.into()).await?;
        let child = log.proposal(view)?;
        assert!(matches!(
            log.validate_batches(&child.root, &directory).await,
            Err(KallimaError::CorruptArtifact(message)) if message.contains("batch position gap or duplicate")
        ));
        Ok(())
    }
}
