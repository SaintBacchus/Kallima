//! Reuse globally ordered run boundaries only for the exact verified
//! frontier. A changed member invalidates the proof for the entire set.
use super::*;
use crate::storage::ValidationTag;
use object_store::path::Path;
use std::ops::Bound::Included;

const MAX_RUNS: usize = 4096;
const MAX_FENCES: usize = 2 << 20;

#[derive(Debug)]
struct Fence {
    tag: ValidationTag,
    first: String,
    last: String,
}

impl Fence {
    fn intersects(&self, keys: &BTreeSet<&str>) -> bool {
        keys.range::<str, _>((Included(self.first.as_str()), Included(self.last.as_str())))
            .next()
            .is_some()
    }
}

#[derive(Debug)]
struct Witness {
    namespace: String,
    generation: String,
    frontier: Compacted,
    fences: Vec<Fence>,
}

#[derive(Clone, Debug)]
pub(in crate::storage::root_chain::streams) struct RunProof(Arc<Witness>);

impl RunProof {
    pub(in crate::storage::root_chain::streams) fn paths(&self, log: &RootLog) -> Vec<Path> {
        self.0
            .frontier
            .runs
            .iter()
            .map(|run| run.path(log))
            .collect()
    }

    fn matches(
        &self,
        log: &RootLog,
        base: &Compacted,
        tags: &BTreeMap<Path, ValidationTag>,
    ) -> bool {
        self.0.namespace == log.ns
            && self.0.generation == log.generation
            && self.0.frontier == *base
            && self.0.fences.len() == base.runs.len()
            && base
                .runs
                .iter()
                .zip(&self.0.fences)
                .all(|(run, fence)| tags.get(&run.path(log)) == Some(&fence.tag))
    }
}

fn bounds(ops: &[WalOp]) -> Result<(&str, &str)> {
    let (head, tail) = ops
        .split_first()
        .ok_or_else(|| corrupt("empty compacted run"))?;
    let first = key(head)?;
    let mut last = first;
    for op in tail {
        let id = key(op)?;
        if id <= last {
            return Err(corrupt("unsorted or duplicate compacted row"));
        }
        last = id;
    }
    Ok((first, last))
}

impl RootLog {
    /// Validation consumes no rows. Point probes may skip only fully proven
    /// ranges. A cold scan derives fences and tags from the same GETs.
    pub(in crate::storage::root_chain::streams) async fn prove_runs(
        &self,
        base: &Compacted,
        prior: Option<&RunProof>,
        tags: &BTreeMap<Path, ValidationTag>,
        keys: Option<&BTreeSet<&str>>,
        apply: &mut impl FnMut(WalOp),
    ) -> Result<Option<RunProof>> {
        base.check_manifest()?;
        let trusted = prior.filter(|p| p.matches(self, base, tags));
        let mut retain = base.runs.len() <= MAX_RUNS && base.heads.len() <= MAX_RUNS;
        let mut remaining = MAX_FENCES;
        let mut fences = Vec::new();
        let mut previous: Option<String> = None;
        for (i, run) in base.runs.iter().enumerate() {
            let verified = trusted.map(|p| &p.0.fences[i]);
            if verified.is_some_and(|f| keys.is_none_or(|ids| !f.intersects(ids))) {
                continue;
            }
            let (payload, tag) = self
                .store
                .get_tagged(&run.path(self))
                .await?
                .ok_or_else(|| corrupt("missing compacted run"))?;
            let ops = self.decode_run(base, i, run, &payload)?;
            let (first, last) = bounds(&ops)?;
            if let Some(fence) = verified {
                // Detect replacement between the fresh listing and GET.
                if tag.as_ref() != Some(&fence.tag) || first != fence.first || last != fence.last {
                    return Err(corrupt("compacted run changed during probe"));
                }
            } else {
                if previous.as_deref().is_some_and(|id| id >= first) {
                    return Err(corrupt("overlapping compacted runs"));
                }
                previous = Some(last.to_owned());
                if retain {
                    let size = first.len().saturating_add(last.len());
                    if let Some(tag) = tag.filter(|_| size <= remaining) {
                        remaining -= size;
                        fences.push(Fence {
                            tag,
                            first: first.into(),
                            last: last.into(),
                        });
                    } else {
                        retain = false;
                        fences.clear();
                    }
                }
            }
            if let Some(ids) = keys {
                for op in ops {
                    if ids.contains(key(&op)?) {
                        apply(op);
                    }
                }
            }
        }
        if let Some(proof) = trusted {
            return Ok(Some(proof.clone()));
        }
        Ok(retain.then(|| {
            RunProof(Arc::new(Witness {
                namespace: self.ns.clone(),
                generation: self.generation.clone(),
                frontier: base.clone(),
                fences,
            }))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn proof_needs_complete_run_coverage_and_filters_by_inclusive_bounds() -> Result<()> {
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let log = RootLog::bind(store.clone(), "run-proof").await?;
        let mut base = Compacted {
            through: 1,
            heads: BTreeMap::from([(1, 1)]),
            sum: Setsum::default(),
            runs: Vec::new(),
            output_sum: Setsum::default(),
        };
        for ids in [["a", "c"], ["e", "g"], ["x", "z"]] {
            let rows = ids
                .into_iter()
                .map(|id| WalOp::Delete { id: id.into() })
                .collect();
            log.upload_run(&mut base, rows, None).await?;
        }
        let before = store.metrics().gets;
        let proof = log
            .prove_runs(&base, None, &BTreeMap::new(), None, &mut |_| {})
            .await?
            .ok_or_else(|| corrupt("expected in-memory object identities"))?;
        assert_eq!(store.metrics().gets - before, 3);
        let paths = proof.paths(&log).into_iter().collect();
        let tags = store.validation_tags(&paths).await?;
        let before = store.metrics().gets;
        log.prove_runs(&base, Some(&proof), &tags, None, &mut |_| {})
            .await?;
        assert_eq!(store.metrics().gets, before);
        let mut found = Vec::new();
        let probes = BTreeSet::from(["a", "c", "d", "w", "z"]);
        log.prove_runs(&base, Some(&proof), &tags, Some(&probes), &mut |op| {
            if let WalOp::Delete { id } = op {
                found.push(id);
            }
        })
        .await?;
        assert_eq!(found, ["a", "c", "z"]);
        assert_eq!(store.metrics().gets - before, 2);
        // Same paths, but a different stream frontier cannot reuse the proof.
        let mut changed = base.clone();
        changed.heads.insert(2, 1);
        log.prove_runs(&changed, Some(&proof), &tags, None, &mut |_| {})
            .await?;
        assert_eq!(store.metrics().gets - before, 5);
        log.prove_runs(&base, Some(&proof), &BTreeMap::new(), None, &mut |_| {})
            .await?;
        assert_eq!(store.metrics().gets - before, 8);
        // A late PUT after LIST can replace even an identical valid body.
        let path = base.runs[0].path(&log);
        let body = store
            .get_bytes(&path)
            .await?
            .ok_or_else(|| corrupt("test run missing"))?;
        store.delete_key(&path).await?;
        store.put_create(&path, body).await?;
        assert!(matches!(
            log.prove_runs(&base, Some(&proof), &tags, Some(&probes), &mut |_| {})
                .await,
            Err(KallimaError::CorruptArtifact(_))
        ));
        let fresh = store.validation_tags(&paths).await?;
        let before = store.metrics().gets;
        log.prove_runs(&base, Some(&proof), &fresh, None, &mut |_| {})
            .await?;
        assert_eq!(store.metrics().gets - before, 3);
        Ok(())
    }
}
