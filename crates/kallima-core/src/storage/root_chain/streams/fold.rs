//! A compacted frontier is a replacement for *all* routed groups through a
//! pinned root. New runs remain unreachable until that same root wins CAS.
//! Legacy KSEG and WAL objects remain immutable underneath the overlay.
use super::spool::Spool;
use super::*;
pub(in crate::storage::root_chain) mod workers;
use workers::Origin;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<Origin>,
    count: u32,
    size: u64,
    crc32: u32,
}
impl Run {
    fn key(&self) -> String {
        format!("runs/{}.krun", self.id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Compacted {
    through: u64,
    pub(super) heads: BTreeMap<u64, u64>,
    pub(super) sum: Setsum,
    runs: Vec<Run>,
    output_sum: Setsum,
}

impl Compacted {
    pub(super) fn objects(&self) -> impl Iterator<Item = String> + '_ {
        self.runs.iter().map(Run::key)
    }
}

impl Journal {
    // Check the candidate, not the frozen input. Splitting a WAL into many
    // small runs can increase its footprint, and foreground appends still count.
    // Project only the persisted policy from the writer's state.
    fn check_storage_quota(&self, base: &Root) -> Result<()> {
        #[derive(Deserialize)]
        struct Policy {
            quota: crate::config::NamespaceQuota,
        }
        let policy: Policy = serde_json::from_str(&self.state).map_err(corrupt)?;
        let Some(limit) = policy.quota.max_storage_bytes else {
            return Ok(());
        };
        let (wal, segments) = base.legacy_sizes();
        let current = self
            .base
            .iter()
            .flat_map(|b| &b.runs)
            .map(|r| r.size)
            .chain([wal, segments, self.bytes])
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| corrupt("active storage size overflow"))?;
        if current > limit {
            return Err(KallimaError::QuotaExceeded {
                namespace: base.view.namespace_id.clone(),
                resource: "max_storage_bytes",
                current,
                limit,
            });
        }
        Ok(())
    }

    pub(in crate::storage::root_chain) fn has_runs(&self) -> bool {
        self.base.is_some()
    }
    pub(super) fn floor(&self) -> u64 {
        self.base.as_ref().map_or(0, |b| b.through)
    }

    pub(super) fn replaces(&self, old: &Self) -> bool {
        self.base.as_ref().is_some_and(|b| {
            b.through == old.seq()
                && b.through > old.floor()
                && b.heads == old.heads
                && b.sum == old.setsum
        }) && self.heads == old.heads
            && self.setsum == old.setsum
            && self.state == old.state
            && self.batches.is_empty()
            && self.closed.is_empty()
            && self.bytes == 0
    }
}
impl Root {
    /// Last global sequence represented by the retained legacy prefix and
    /// complete routed runs. Never a partial batch, even across partitions.
    pub fn compacted_seq(&self) -> u64 {
        self.legacy_seq().saturating_add(self.view.journal.floor())
    }
    pub fn run_count(&self) -> usize {
        self.view.journal.base.as_ref().map_or(0, |b| b.runs.len())
    }
    pub fn run_bytes(&self) -> u64 {
        self.view
            .journal
            .base
            .iter()
            .flat_map(|b| &b.runs)
            .fold(0u64, |n, r| n.saturating_add(r.size))
    }
}

impl RootLog {
    fn run_binding(&self, through: u64, id: &str, origin: Option<&Origin>) -> String {
        let mut tag = format!("krun1:{}:{}:{through}:{id}", self.ns, self.generation);
        if let Some(o) = origin {
            tag.push_str(&o.binding());
        }
        tag
    }

    async fn upload_run(
        &self,
        frontier: &mut Compacted,
        ops: Vec<WalOp>,
        worker: Option<(&BuildTicket, usize)>,
    ) -> Result<()> {
        let id = Ulid::new().to_string();
        let count = u32::try_from(ops.len()).map_err(corrupt)?;
        let seq = frontier.runs.len() as u64 + 1;
        let origin = worker.map(|(ticket, part)| Origin::new(ticket, part, seq));
        let packet = WalBatch {
            seq,
            written_at_ms: 0,
            ops,
        };
        let (payload, crc32) = encode_for_generation(
            &packet,
            Some(&self.run_binding(frontier.through, &id, origin.as_ref())),
        )?;
        let run = Run {
            origin,
            id,
            count,
            size: payload.len() as u64,
            crc32,
        };
        let path = self.store.key(&format!(
            "ns/{}/{}",
            generation_ns(&self.ns, self.generation()),
            run.key()
        ));
        self.store.put_create(&path, payload).await?;
        frontier
            .output_sum
            .insert(Setsum::from_wal(seq, count as usize, crc32));
        frontier.runs.push(run);
        Ok(())
    }

    pub(super) async fn replay_runs(
        &self,
        base: &Compacted,
        apply: &mut impl FnMut(WalOp),
        byte_limit: Option<u64>,
    ) -> Result<()> {
        if base.through == 0
            || base.heads.is_empty()
            || base.runs.is_empty()
            || base
                .heads
                .iter()
                .any(|(p, n)| *p == 0 || *n == 0 || *n > base.through)
        {
            return Err(corrupt("invalid compacted frontier"));
        }
        let mut prior: Option<String> = None;
        let mut sum = Setsum::default();
        for (index, run) in base.runs.iter().enumerate() {
            if run.count == 0
                || !run
                    .id
                    .parse::<Ulid>()
                    .is_ok_and(|u| u.to_string() == run.id)
            {
                return Err(corrupt("invalid run reference"));
            }
            let path = self.store.key(&format!(
                "ns/{}/{}",
                generation_ns(&self.ns, self.generation()),
                run.key()
            ));
            let payload = self
                .store
                .get_bytes(&path)
                .await?
                .ok_or_else(|| corrupt("missing compacted run"))?;
            let (batch, crc) = decode_for_generation(
                &payload,
                Some(&self.run_binding(base.through, &run.id, run.origin.as_ref())),
            )?;
            if batch.seq
                != run
                    .origin
                    .as_ref()
                    .map_or(index as u64 + 1, Origin::sequence)
                || batch.ops.len() != run.count as usize
                || payload.len() as u64 != run.size
                || crc != run.crc32
            {
                return Err(corrupt("invalid run coverage"));
            }
            sum.insert(Setsum::from_wal(index as u64 + 1, batch.ops.len(), crc));
            let mut remaining = byte_limit;
            for op in batch.ops {
                if let Some(available) = remaining {
                    remaining = Some(
                        available
                            .checked_sub(encode(&op)?.len() as u64)
                            .ok_or_else(|| corrupt("worker run exceeds input byte limit"))?,
                    );
                }
                let id = key(&op)?;
                if prior.as_deref().is_some_and(|p| p >= id) {
                    return Err(corrupt("unsorted or duplicate compacted row"));
                }
                prior = Some(id.to_owned());
                apply(op);
            }
        }
        if sum != base.output_sum {
            return Err(corrupt("run set mismatch"));
        }
        Ok(())
    }

    /// Compact the exact input snapshot. Keep tombstones to mask legacy
    /// data, and retain expired latest versions for historical read times.
    /// Save proposal bytes before commit when recovery is required.
    pub async fn prepare_compaction(&self, max_rows: usize, max_bytes: u64) -> Result<Proposal> {
        self.prepare_compaction_at(self.select_read_root(None).await?, max_rows, max_bytes)
            .await
    }

    pub(in crate::storage::root_chain) async fn prepare_compaction_at(
        &self,
        base: Root,
        max_rows: usize,
        max_bytes: u64,
    ) -> Result<Proposal> {
        if max_rows == 0
            || max_rows > u32::MAX as usize
            || max_bytes == 0
            || max_bytes > u32::MAX as u64
        {
            return Err(KallimaError::InvalidArgument("invalid run capacity".into()));
        }
        if base.view.build.is_some() {
            return Err(KallimaError::PreconditionFailed(
                "parallel build already active".into(),
            ));
        }
        let journal = &base.view.journal;
        if journal.batches.is_empty() {
            return Err(KallimaError::PreconditionFailed(
                "no pending routed batches".into(),
            ));
        }
        let directory = Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            base.directory().clone(),
        )
        .await?;
        let mut spool = Spool::new(max_rows, max_bytes)?;
        let mut status = Ok(());
        self.replay_batches(&base, &directory, |op| {
            if status.is_ok() {
                status = spool.push(op);
            }
        })
        .await?;
        status?;
        let next = self
            .flush_spool(journal, spool, max_rows, max_bytes, None)
            .await?;
        let mut view = self.edit(&base)?;
        view.journal.base = Some(next);
        view.journal.batches.clear();
        view.journal.closed.clear();
        view.journal.bytes = 0;
        view.journal.check_storage_quota(&base)?;
        self.proposal(view)
    }

    async fn flush_spool(
        &self,
        journal: &Journal,
        spool: Spool,
        max_rows: usize,
        max_bytes: u64,
        worker: Option<(&BuildTicket, usize)>,
    ) -> Result<Compacted> {
        let mut next = Compacted {
            through: journal.seq(),
            heads: journal.heads.clone(),
            sum: journal.setsum,
            runs: Vec::new(),
            output_sum: Setsum::default(),
        };
        let mut ops = Vec::new();
        let mut bytes = 0u64;
        for row in spool.finish()? {
            let op = row?;
            let size = encode(&op)?.len() as u64;
            if size > max_bytes {
                return Err(KallimaError::ResourceExhausted {
                    pool: "run_row",
                    requested: size,
                    available: max_bytes,
                });
            }
            if ops.len() == max_rows || bytes > max_bytes - size {
                self.upload_run(&mut next, std::mem::take(&mut ops), worker)
                    .await?;
                bytes = 0;
            }
            bytes += size;
            ops.push(op);
        }
        if !ops.is_empty() {
            self.upload_run(&mut next, ops, worker).await?;
        }
        Ok(next)
    }
}
