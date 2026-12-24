//! Offline input is already a compacted journal. Build protects its files
//! across the two private commits and the final, ordinary publish_build CAS.
use super::*;
mod streamed;
pub use streamed::StreamImport;

#[derive(Clone)]
pub struct BulkImportOptions {
    /// Share the host executor with other maintenance and compaction tasks.
    pub executor: Arc<crate::runtime::RuntimeExecutor>,
    /// Strictly increasing UTF-8 document IDs. Each cut belongs to its right range.
    pub cuts: Vec<String>,
    pub max_rows: usize,
    pub max_bytes: u64,
    /// Maximum concurrent sort/spill/upload workers for this invocation.
    pub parallelism: usize,
}

impl BulkImportOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        RootLog::validate_build_limits(&self.cuts, self.max_rows, self.max_bytes)?;
        if self.parallelism == 0 {
            return Err(KallimaError::InvalidArgument(
                "zero bulk parallelism".into(),
            ));
        }
        Ok(())
    }
}

/// A sealed registration against one specific empty root. No method on
/// this handle can turn a stale registration into a new attempt.
pub struct PreparedBulkImport {
    registration: Proposal,
    ticket: BuildTicket,
    acceptance: Proposal,
    parallelism: usize,
}

impl PreparedBulkImport {
    /// Persist the ticket before registering. After process loss, compare
    /// it to active_build before attempting any takeover or cancellation.
    pub fn ticket(&self) -> &BuildTicket {
        &self.ticket
    }
}

fn range_proof(ops: &[WalOp]) -> Result<Coverage> {
    // Independently determine the winning versions before external sort.
    // Only row indices and keys are needed to establish expected coverage.
    let mut latest = BTreeMap::new();
    for (i, op) in ops.iter().enumerate() {
        latest.insert(key(op)?, i);
    }
    let mut coverage = Coverage::default();
    for i in latest.into_values() {
        coverage.add(&ops[i])?;
    }
    Ok(coverage)
}

fn sort_range(ops: Vec<WalOp>, max_rows: usize, max_bytes: u64) -> Result<(Spool, Coverage)> {
    let coverage = range_proof(&ops)?;
    let mut spool = Spool::new(max_rows, max_bytes)?;
    for op in ops {
        spool.push(op)?;
    }
    Ok((spool, coverage))
}

// The first logical group is born compacted. Its input checksum
// binds the normalized caller order, including superseded versions.
// Build::finish replaces this local empty frontier before any CAS.
fn bulk_input(state: String, heads: BTreeMap<u64, u64>, sum: Setsum) -> Journal {
    Journal {
        state,
        base: Some(Compacted {
            through: 1,
            heads: heads.clone(),
            sum,
            runs: Vec::new(),
            output_sum: Setsum::default(),
        }),
        heads,
        setsum: sum,
        ..Default::default()
    }
}

impl RootLog {
    pub(crate) async fn stage_bulk(
        &self,
        base: &Root,
        directory: &Directory,
        ops: Vec<WalOp>,
        state: String,
        limits: BulkImportOptions,
    ) -> Result<PreparedBulkImport> {
        if !base.can_import() || base.directory() != directory.root() || ops.is_empty() {
            return Err(stale());
        }
        let ticket = BuildTicket {
            id: Ulid::new().to_string(),
            namespace: self.ns.clone(),
            generation: self.generation.clone(),
            token: 1,
        };
        let BulkImportOptions {
            executor,
            cuts,
            max_rows,
            max_bytes,
            parallelism,
        } = limits;
        let mut parts = vec![Vec::new(); cuts.len() + 1];
        let mut heads = BTreeMap::new();
        let mut input = Coverage::default();
        for op in ops {
            let id = key(&op)?;
            heads.insert(directory.route(id), 1);
            input.add(&op)?;
            parts[cuts.partition_point(|cut| cut.as_str() <= id)].push(op);
        }
        let mut job = Build {
            ticket: ticket.clone(),
            offline: true,
            input: bulk_input(state, heads, input.sum),
            expected: vec![Coverage::default(); cuts.len() + 1],
            accepted: BTreeMap::new(),
            cuts,
            max_rows,
            max_bytes,
        };
        {
            let journal = &job.input;
            let ticket = &ticket;
            let executor = executor.as_ref();
            // No legacy layer, existing runs, or WAL are allowed here. The
            // candidate consists solely of these independently encoded runs.
            let gate = &UploadGate {
                limit: journal.storage_limit()?,
                bytes: 0.into(),
                stopped: false.into(),
            };
            let mut waiting = parts
                .into_iter()
                .enumerate()
                .map(|(index, ops)| async move {
                    if gate.stopped.load(Relaxed) {
                        return Err(stale());
                    }
                    let (spool, proof) = budget::blocking_range(executor, move || {
                        sort_range(ops, max_rows, max_bytes)
                    })
                    .await?;
                    let frontier = self
                        .flush_spool(
                            journal,
                            spool,
                            max_rows,
                            max_bytes,
                            Some(RunWorker {
                                ticket,
                                index,
                                gate: Some(gate),
                            }),
                        )
                        .await?;
                    Ok::<_, KallimaError>((
                        index,
                        proof,
                        PartOutput {
                            ticket: ticket.clone(),
                            index,
                            frontier,
                        },
                    ))
                });
            // A buffered stream would pull a new range whenever we drain a
            // failed one. Refill only after success and fence subsequent
            // uploads from multi-run ranges already in flight.
            let mut workers = waiting
                .by_ref()
                .take(parallelism)
                .collect::<stream::FuturesUnordered<_>>();
            let mut failure = None;
            while let Some(result) = workers.next().await {
                match result {
                    Ok((i, proof, out)) => {
                        job.expected[i] = proof;
                        job.accepted.insert(i, out);
                        if failure.is_some() {
                            continue;
                        }
                        if let Some(next) = waiting.next() {
                            workers.push(next);
                        }
                    }
                    Err(e) => {
                        gate.stopped.store(true, Relaxed);
                        failure.get_or_insert(e);
                    }
                }
            }
            if let Some(e) = failure {
                return Err(e);
            }
        }
        self.seal_bulk(base, job, parallelism)
    }

    fn seal_bulk(
        &self,
        base: &Root,
        mut job: Build,
        parallelism: usize,
    ) -> Result<PreparedBulkImport> {
        let ticket = job.ticket.clone();
        job.input = job.finish(&base.view.journal)?;
        job.input.check_storage_quota(base)?;
        let outputs = std::mem::take(&mut job.accepted);
        let mut view = self.edit(base)?;
        view.build = Some(job);
        let registration = self.proposal(view)?;
        // Freeze both proposal IDs up front. Reuse the second proposal
        // unless unrelated metadata wins its slot after input protection.
        let mut view = self.edit(&registration.root)?;
        view.build.as_mut().ok_or_else(stale)?.accepted = outputs;
        let acceptance = self.proposal(view)?;
        Ok(PreparedBulkImport {
            registration,
            ticket,
            acceptance,
            parallelism,
        })
    }

    /// Bind the offline input and then register its ranges in one group.
    /// Both states have an empty visible journal. If the coordinator dies
    /// between them, ordinary take_over/build_part can reconstruct each
    /// range from the private, already validated immutable input.
    ///
    /// An error can leave a durable private build. Compare active_build()
    /// with the saved ticket before taking over or cancelling. With the
    /// prepared handle, retry this operation to finish the exact same build
    /// even if a checkpoint or protection advanced the root in between.
    pub async fn register_bulk_import(&self, prepared: &PreparedBulkImport) -> Result<Root> {
        let ticket = prepared.ticket();
        self.check_scope(&prepared.registration.root)?;
        let registration = &prepared.registration.root;
        let acceptance = &prepared.acceptance.root;
        let job = acceptance.view.job(ticket)?;
        if !acceptance.follows(registration) || job.finish(&acceptance.view.journal)? != job.input {
            return Err(stale());
        }
        // Recheck the exact files and ordered coverage *before* granting GC
        // protection. A concurrent quarantine wins the same parent slot.
        // Reuse the caller's range limit for the independent input reads.
        // Drain these before checking the parent and starting either CAS.
        {
            let mut checks = job
                .accepted
                .iter()
                .map(|(&i, part)| self.validate_part(job, i, part));
            let mut active = checks
                .by_ref()
                .take(prepared.parallelism)
                .collect::<stream::FuturesUnordered<_>>();
            while let Some(status) = active.next().await {
                status?;
                if let Some(next) = checks.next() {
                    active.push(next);
                }
            }
        }
        let mut base = self.select_read_root(None).await?;
        if base.epoch() < registration.epoch() {
            // Only the first proposal may introduce the private input and
            // only on the original parent. Never rebase this proposal.
            base = self.commit(&prepared.registration).await?;
        }
        for _ in 0..4 {
            // The exact private Build survives an unrelated root change.
            // Never reuse a historical receipt after cancellation, partial
            // replacement, takeover, or a change of namespace generation.
            let active = base.view.job(ticket)?;
            if base.directory() != registration.directory()
                || base.view.journal != registration.view.journal
            {
                return Err(stale());
            }
            if active == job {
                return Ok(base);
            }
            if active != registration.view.job(ticket)? {
                return Err(stale());
            }
            let fresh;
            let proposal = if &base == registration {
                &prepared.acceptance
            } else {
                let mut view = self.edit(&base)?;
                view.build = Some(job.clone());
                fresh = self.proposal(view)?;
                &fresh
            };
            match self.commit(proposal).await {
                Err(e @ (KallimaError::PreconditionFailed(_) | KallimaError::CommitUnknown(_))) => {
                    let latest = self.select_read_root(None).await?;
                    if latest.epoch() <= base.epoch() {
                        // The second write failed without another winner.
                        // The caller still has its exact cancellation ticket.
                        return Err(e);
                    }
                    base = latest;
                }
                result => return result,
            }
        }
        Err(KallimaError::ConflictExhausted(
            "bulk acceptance contention".into(),
        ))
    }
}
