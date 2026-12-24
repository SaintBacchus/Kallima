//! Shared-nothing range workers. The active root is both the durable job
//! record and the fence. Workers need only a ticket and storage access.
use super::*;
mod bulk;
pub use bulk::{BulkImportOptions, PreparedBulkImport, StreamImport};

fn stale() -> KallimaError {
    KallimaError::PreconditionFailed("missing or stale build attempt".into())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildTicket {
    pub id: String,
    pub token: u64,
    namespace: String,
    generation: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Origin {
    ticket: BuildTicket,
    part: usize,
    seq: u64,
}

impl Origin {
    pub(super) fn new(ticket: &BuildTicket, part: usize, seq: u64) -> Self {
        Self {
            ticket: ticket.clone(),
            part,
            seq,
        }
    }
    pub(super) fn binding(&self) -> String {
        format!(
            ":{}:{}:{}:{}",
            self.ticket.id, self.ticket.token, self.part, self.seq
        )
    }
    pub(super) fn sequence(&self) -> u64 {
        self.seq
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartOutput {
    ticket: BuildTicket,
    index: usize,
    frontier: Compacted,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Coverage {
    rows: u64,
    sum: Setsum,
}

impl Coverage {
    fn add(&mut self, op: &WalOp) -> Result<()> {
        self.add_encoded(&encode(op)?);
        Ok(())
    }
    fn add_encoded(&mut self, bytes: &[u8]) {
        self.rows += 1;
        self.sum.insert(Setsum::from_wal(
            self.rows,
            bytes.len(),
            crc32fast::hash(bytes),
        ));
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::storage::root_chain) struct Build {
    ticket: BuildTicket,
    offline: bool,
    input: Journal,
    cuts: Vec<String>,
    max_rows: usize,
    max_bytes: u64,
    expected: Vec<Coverage>,
    accepted: BTreeMap<usize, PartOutput>,
}

impl Build {
    pub(in crate::storage::root_chain) fn offline(&self) -> bool {
        self.offline
    }
    pub(in crate::storage::root_chain) fn objects(&self) -> impl Iterator<Item = String> + '_ {
        self.input
            .objects()
            .chain(self.accepted.values().flat_map(|p| p.frontier.objects()))
    }
    fn index(&self, id: &str) -> usize {
        self.cuts.partition_point(|cut| cut.as_str() <= id)
    }

    fn covers(&self, live: &Journal) -> bool {
        if self.offline {
            live.is_empty() && self.input.seq() == 1
        } else {
            live.base == self.input.base
                && live.closed == self.input.closed
                && live.batches.starts_with(&self.input.batches)
        }
    }

    fn finish(&self, live: &Journal) -> Result<Journal> {
        if !self.covers(live) || self.accepted.len() != self.expected.len() {
            return Err(stale());
        }
        let mut compacted = Compacted {
            through: self.input.seq(),
            heads: self.input.heads.clone(),
            sum: self.input.setsum,
            runs: Vec::new(),
            output_sum: Setsum::default(),
        };
        for i in 0..self.expected.len() {
            let out = self.accepted.get(&i).ok_or_else(stale)?;
            for run in &out.frontier.runs {
                compacted.runs.push(run.clone());
                compacted.output_sum.insert(Setsum::from_wal(
                    compacted.runs.len() as u64,
                    run.count as usize,
                    run.crc32,
                ));
            }
        }
        let mut result = if self.offline {
            self.input.clone()
        } else {
            live.clone()
        };
        // Preserve post-cut appends, including their state, local stream
        // numbers and cumulative Setsum. No offset is renumbered.
        result.batches.drain(..self.input.batches.len());
        result.bytes = result
            .bytes
            .checked_sub(self.input.bytes)
            .ok_or_else(stale)?;
        result.closed.clear();
        result.base = Some(compacted);
        Ok(result)
    }
}

impl View {
    fn job(&self, ticket: &BuildTicket) -> Result<&Build> {
        self.build
            .as_ref()
            .filter(|j| j.ticket == *ticket)
            .ok_or_else(stale)
    }

    pub(in crate::storage::root_chain) fn build_follows(&self, old: &View) -> bool {
        let changed = (self.directory != old.directory).then_some(&old.directory);
        if let Some(job) = &old.build {
            if changed.is_some() {
                return false;
            }
            if let Some(next) = &self.build {
                if job.ticket.id != next.ticket.id
                    || next.input != job.input
                    || next.cuts != job.cuts
                    || next.expected != job.expected
                    || next.offline != job.offline
                    || next.max_rows != job.max_rows
                    || next.max_bytes != job.max_bytes
                    || next.ticket.namespace != job.ticket.namespace
                    || next.ticket.generation != job.ticket.generation
                    || !if next.ticket == job.ticket {
                        job.accepted
                            .iter()
                            .all(|(i, out)| next.accepted.get(i) == Some(out))
                    } else {
                        job.ticket.token.checked_add(1) == Some(next.ticket.token)
                            && next
                                .accepted
                                .iter()
                                .all(|(i, out)| job.accepted.get(i) == Some(out))
                    }
                    || !next.covers(&self.journal)
                {
                    return false;
                }
            } else if self.last_build.as_ref() == Some(&job.ticket) {
                return job
                    .finish(&old.journal)
                    .is_ok_and(|expected| self.journal == expected);
            } else if self.journal != old.journal {
                return false;
            }
        } else if let Some(job) = &self.build {
            if changed.is_some()
                || job.ticket.token != 1
                || !job.accepted.is_empty()
                || self.journal != old.journal
                || !job.covers(&self.journal)
            {
                return false;
            }
        }
        self.last_build == old.last_build && self.journal.follows(&old.journal, changed)
    }
}

impl Root {
    pub(crate) fn can_import(&self) -> bool {
        self.wal_seq() == 0 && self.view.legacy.is_none() && self.view.build.is_none()
    }
}

impl RootLog {
    /// Recover the durable task after losing the coordinator, without
    /// listing other namespaces or depending on worker-local scratch files.
    pub async fn active_build(&self) -> Result<Option<BuildTicket>> {
        Ok(self
            .select_read_root(None)
            .await?
            .view
            .build
            .map(|b| b.ticket))
    }

    /// Only unfinished ranges are eligible for reassignment. Accepted
    /// outputs keep their original immutable attempt identities.
    pub async fn pending_parts(&self, ticket: &BuildTicket) -> Result<Vec<usize>> {
        let base = self.select_read_root(None).await?;
        let job = base.view.job(ticket)?;
        Ok((0..job.expected.len())
            .filter(|i| !job.accepted.contains_key(i))
            .collect())
    }

    pub(crate) fn validate_build_limits(cuts: &[String], rows: usize, bytes: u64) -> Result<()> {
        if rows == 0
            || bytes == 0
            || rows > u32::MAX as usize
            || bytes > u32::MAX as u64
            || cuts.iter().any(String::is_empty)
            || cuts.windows(2).any(|s| s[0] >= s[1])
        {
            return Err(KallimaError::InvalidArgument(
                "invalid build cuts or capacity".into(),
            ));
        }
        Ok(())
    }

    pub(crate) async fn begin_import_proposal(
        &self,
        proposal: Proposal,
        cuts: Vec<String>,
        rows: usize,
        bytes: u64,
    ) -> Result<BuildTicket> {
        let base = self.select_read_root(None).await?;
        if !base.can_import() || !proposal.root.follows(&base) {
            return Err(stale());
        }
        self.start_job(base, Some(proposal.root.view.journal), cuts, rows, bytes)
            .await
    }

    /// Pin the routed input through the last complete group. Range cuts are
    /// ordered document IDs, independent of the physical worker count.
    pub async fn begin_build(
        &self,
        cuts: Vec<String>,
        max_rows: usize,
        max_bytes: u64,
    ) -> Result<BuildTicket> {
        let base = self.select_read_root(None).await?;
        if base.pending_batches() == 0 {
            return Err(stale());
        }
        self.start_job(base, None, cuts, max_rows, max_bytes).await
    }

    async fn start_job(
        &self,
        base: Root,
        offline: Option<Journal>,
        cuts: Vec<String>,
        rows: usize,
        bytes: u64,
    ) -> Result<BuildTicket> {
        Self::validate_build_limits(&cuts, rows, bytes)?;
        if base.view.build.is_some() {
            return Err(stale());
        }
        let ticket = BuildTicket {
            id: Ulid::new().to_string(),
            token: 1,
            namespace: self.ns.clone(),
            generation: self.generation.clone(),
        };
        let mut job = Build {
            ticket: ticket.clone(),
            offline: offline.is_some(),
            input: offline.unwrap_or_else(|| base.view.journal.clone()),
            expected: vec![Coverage::default(); cuts.len() + 1],
            accepted: BTreeMap::new(),
            cuts,
            max_rows: rows,
            max_bytes: bytes,
        };
        // Establish an independent expected set from the exact staged
        // input. Workers cannot authorize a partial range by declaring it done.
        for op in self.build_spool(&base, &job, None).await?.finish()? {
            let op = op?;
            let i = job.index(key(&op)?);
            job.expected[i].add(&op)?;
        }
        let mut view = self.edit(&base)?;
        view.build = Some(job);
        self.commit(&self.proposal(view)?).await?;
        Ok(ticket)
    }

    async fn build_spool(&self, base: &Root, job: &Build, part: Option<usize>) -> Result<Spool> {
        let mut input = base.clone();
        input.view.journal = job.input.clone();
        let directory = Directory::open(
            self.store.clone(),
            &self.ns,
            self.generation(),
            base.directory().clone(),
        )
        .await?;
        let mut spool = Spool::new(job.max_rows, job.max_bytes)?;
        let mut result = Ok(());
        self.replay_batches(&input, &directory, |op| {
            if result.is_ok() {
                result = key(&op).map(|id| job.index(id)).and_then(|i| {
                    if part.is_none_or(|n| n == i) {
                        spool.push(op)
                    } else {
                        Ok(())
                    }
                });
            }
        })
        .await?;
        result?;
        Ok(spool)
    }

    pub async fn take_over(&self, ticket: &BuildTicket) -> Result<BuildTicket> {
        self.take_over_rebuilding(ticket, &[]).await
    }

    /// Revoke damaged partial outputs and fence their original producers
    /// atomically. Unaffected accepted ranges retain their object identities.
    pub async fn take_over_rebuilding(
        &self,
        ticket: &BuildTicket,
        discard: &[usize],
    ) -> Result<BuildTicket> {
        let base = self.select_read_root(None).await?;
        let mut job = base.view.job(ticket)?.clone();
        for index in discard {
            job.accepted.remove(index).ok_or_else(stale)?;
        }
        job.ticket.token = job.ticket.token.checked_add(1).ok_or_else(stale)?;
        let mut view = self.edit(&base)?;
        view.build = Some(job.clone());
        self.commit(&self.proposal(view)?).await?;
        Ok(job.ticket)
    }

    pub async fn build_part(&self, ticket: &BuildTicket, index: usize) -> Result<PartOutput> {
        let base = self.select_read_root(None).await?;
        let job = base.view.job(ticket)?;
        if index >= job.expected.len() || job.accepted.contains_key(&index) {
            return Err(stale());
        }
        let spool = self.build_spool(&base, job, Some(index)).await?;
        let frontier = self
            .flush_spool(
                &job.input,
                spool,
                job.max_rows,
                job.max_bytes,
                Some(RunWorker {
                    ticket,
                    index,
                    gate: None,
                }),
            )
            .await?;
        Ok(PartOutput {
            ticket: ticket.clone(),
            index,
            frontier,
        })
    }

    pub async fn accept_part(&self, ticket: &BuildTicket, output: PartOutput) -> Result<Root> {
        if output.ticket != *ticket {
            return Err(stale());
        }
        for _ in 0..4 {
            let base = self.select_read_root(None).await?;
            let job = base.view.job(ticket)?;
            self.validate_part(job, output.index, &output).await?;
            if let Some(old) = job.accepted.get(&output.index) {
                return if old == &output {
                    Ok(base)
                } else {
                    Err(stale())
                };
            }
            let mut view = self.edit(&base)?;
            view.build
                .as_mut()
                .ok_or_else(stale)?
                .accepted
                .insert(output.index, output.clone());
            match self.commit(&self.proposal(view)?).await {
                Err(KallimaError::PreconditionFailed(_)) => continue,
                result => return result,
            }
        }
        Err(stale())
    }

    pub async fn cancel_build(&self, ticket: &BuildTicket) -> Result<Root> {
        let base = self.select_read_root(None).await?;
        base.view.job(ticket)?;
        let mut view = self.edit(&base)?;
        view.build = None;
        self.commit(&self.proposal(view)?).await
    }

    pub async fn publish_build(&self, ticket: &BuildTicket) -> Result<Root> {
        for _ in 0..4 {
            let base = self.current_root().await?;
            if base.view.last_build.as_ref() == Some(ticket) {
                return Ok(base);
            }
            let job = base.view.job(ticket)?;
            let mut view = self.edit(&base)?;
            view.journal = job.finish(&view.journal)?;
            view.run_index = None;
            self.validate_build(&base).await?;
            view.journal.check_storage_quota(&base)?;
            view.build = None;
            view.last_build = Some(ticket.clone());
            match self.commit(&self.proposal(view)?).await {
                Err(KallimaError::PreconditionFailed(_)) => continue,
                result => return result,
            }
        }
        Err(stale())
    }

    pub(in crate::storage::root_chain) async fn validate_build(&self, root: &Root) -> Result<()> {
        let Some(job) = &root.view.build else {
            return Ok(());
        };
        Self::validate_build_limits(&job.cuts, job.max_rows, job.max_bytes)?;
        if job.ticket.namespace != self.ns
            || job.ticket.generation != self.generation
            || job.ticket.token == 0
            || job.ticket.id.parse::<Ulid>().is_err()
            || job.expected.len() != job.cuts.len() + 1
            || !job.covers(&root.view.journal)
        {
            return Err(corrupt("invalid build input"));
        }
        if job.offline {
            let mut input = root.clone();
            input.view.journal = job.input.clone();
            let dir = Directory::open(
                self.store.clone(),
                &self.ns,
                self.generation(),
                root.directory().clone(),
            )
            .await?;
            // A direct import binds the same physical runs as both input
            // and output. Equality with finish checks the through value,
            // heads, Setsum, ordered run identities and global output sum.
            // The per-range validation below then reads *every* run, checks
            // its binding, ordering and coverage. Strictly ordered disjoint
            // cuts imply strict global ordering across those ranges.
            let shared = job.input.batches.is_empty()
                && job.input.closed.is_empty()
                && job.input.bytes == 0
                && job.finish(&root.view.journal).is_ok_and(|j| j == job.input);
            if shared {
                self.check_scope(&input)?;
                job.input
                    .base
                    .as_ref()
                    .ok_or_else(|| corrupt("missing bulk runs"))?
                    .check_manifest()?;
            } else {
                // Partial jobs, rebuilt outputs and WAL imports have distinct
                // inputs. GC and publication must still verify those objects.
                self.replay_batches(&input, &dir, |_| {}).await?;
            }
        }
        for (&i, part) in &job.accepted {
            self.validate_part(job, i, part).await?;
        }
        Ok(())
    }

    async fn validate_part(&self, job: &Build, i: usize, part: &PartOutput) -> Result<()> {
        let out = &part.frontier;
        if i != part.index
            || i >= job.expected.len()
            || part.ticket.id != job.ticket.id
            || part.ticket.namespace != job.ticket.namespace
            || part.ticket.generation != job.ticket.generation
            || part.ticket.token == 0
            || part.ticket.token > job.ticket.token
            || out.through != job.input.seq()
            || out.heads != job.input.heads
            || out.sum != job.input.setsum
            || (out.runs.is_empty() && out.output_sum != Setsum::default())
            || out.runs.iter().enumerate().any(|(n, r)| {
                r.origin != Some(Origin::new(&part.ticket, i, n as u64 + 1))
                    || r.count as usize > job.max_rows
            })
        {
            return Err(corrupt("invalid worker output identity"));
        }
        let mut proof = Coverage::default();
        if !out.runs.is_empty() {
            let mut remaining = 0;
            self.scan_runs(out, |_, row, op| {
                if job.index(key(&op)?) != i {
                    return Err(corrupt("worker key outside assigned bounds"));
                }
                // One canonical encoding supplies both the per-run byte cap
                // and the ordered coverage checksum.
                if row == 0 {
                    remaining = job.max_bytes;
                }
                let encoded = encode(&op)?;
                remaining = remaining
                    .checked_sub(encoded.len() as u64)
                    .ok_or_else(|| corrupt("worker run exceeds input byte limit"))?;
                proof.add_encoded(&encoded);
                Ok(())
            })
            .await?;
        }
        if proof != job.expected[i] {
            return Err(corrupt("partial or conflicting range"));
        }
        Ok(())
    }
}
