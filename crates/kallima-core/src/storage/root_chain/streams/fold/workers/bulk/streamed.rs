//! Before registration a checkpoint is a resumable upload hint, never
//! authority to publish. Recompute all normalized proofs from the supplied
//! source and pass the completed job through normal bulk validation and CAS.
use super::*;

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Binding {
    root: Identity,
    fingerprint: String,
    now_ms: i64,
    policy: String,
    cuts: Vec<String>,
    max_rows: usize,
    max_bytes: u64,
    parallelism: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    binding: Binding,
    ticket: BuildTicket,
    completed: BTreeMap<usize, (Coverage, Compacted)>,
}

impl Progress {
    fn bytes(&self) -> Result<Bytes> {
        let mut bytes =
            serde_json::to_vec(self).map_err(|e| KallimaError::Serialization(e.to_string()))?;
        bytes.extend_from_slice(&crc32fast::hash(&bytes).to_le_bytes());
        Ok(bytes.into())
    }
}

/// Immutable source identity and fixed write time for a streaming import.
/// Supply the same content fingerprint on every restart, including the
/// assignment of rows to stable, non-overlapping ID ranges.
pub struct StreamImport {
    fingerprint: String,
    now_ms: i64,
    prior: Option<Progress>,
}

impl StreamImport {
    pub fn new(fingerprint: &str, now_ms: i64) -> Result<Self> {
        if fingerprint.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "empty stream fingerprint".into(),
            ));
        }
        Ok(Self {
            fingerprint: fingerprint.into(),
            now_ms,
            prior: None,
        })
    }

    /// Only resume an unregistered job. Once registration begins, use
    /// active_build and the saved ticket instead of replaying this file.
    pub fn resume(checkpoint: Bytes, fingerprint: &str, now_ms: i64) -> Result<Self> {
        let mut next = Self::new(fingerprint, now_ms)?;
        let (data, sum) = checkpoint
            .split_last_chunk::<4>()
            .ok_or_else(|| corrupt("truncated stream checkpoint"))?;
        if crc32fast::hash(data) != u32::from_le_bytes(*sum) {
            return Err(corrupt("damaged stream checkpoint"));
        }
        let prior: Progress = serde_json::from_slice(data).map_err(corrupt)?;
        if prior.binding.fingerprint != fingerprint || prior.binding.now_ms != now_ms {
            return Err(stale());
        }
        next.prior = Some(prior);
        Ok(next)
    }

    pub(crate) fn now_ms(&self) -> i64 {
        self.now_ms
    }
}

pub(crate) struct Streaming<'a> {
    log: &'a RootLog,
    base: &'a Root,
    progress: Progress,
    executor: Arc<crate::runtime::RuntimeExecutor>,
    heads: BTreeMap<u64, u64>,
    input: Coverage,
}

impl RootLog {
    pub(crate) fn begin_stream<'a>(
        &'a self,
        source: StreamImport,
        base: &'a Root,
        options: BulkImportOptions,
        policy: String,
    ) -> Result<Streaming<'a>> {
        if !base.can_import() {
            return Err(stale());
        }
        let binding = Binding {
            root: base.identity(),
            fingerprint: source.fingerprint,
            now_ms: source.now_ms,
            policy,
            cuts: options.cuts,
            max_rows: options.max_rows,
            max_bytes: options.max_bytes,
            parallelism: options.parallelism,
        };
        let progress = if let Some(p) = source.prior {
            if p.binding != binding
                || p.ticket.namespace != self.ns
                || p.ticket.generation != self.generation
                || p.ticket.token != 1
                || p.ticket.id.parse::<Ulid>().is_err()
                || p.completed.keys().any(|&i| i > binding.cuts.len())
            {
                return Err(stale());
            }
            p
        } else {
            Progress {
                binding,
                ticket: BuildTicket {
                    id: Ulid::new().to_string(),
                    namespace: self.ns.clone(),
                    generation: self.generation.clone(),
                    token: 1,
                },
                completed: BTreeMap::new(),
            }
        };
        Ok(Streaming {
            log: self,
            base,
            progress,
            executor: options.executor,
            heads: BTreeMap::new(),
            input: Coverage::default(),
        })
    }
}

impl Streaming<'_> {
    pub(crate) async fn stage(
        &mut self,
        directory: &Directory,
        mut read: impl FnMut(usize) -> Result<Vec<WalOp>>,
        mut save: impl FnMut(Bytes) -> Result<()>,
    ) -> Result<()> {
        if directory.root() != self.base.directory() {
            return Err(stale());
        }
        // Only the sequence and origin enter the immutable run binding.
        // Attach final stream heads and the full input sum after the last
        // row group. The provisional frontier is never registered.
        let scratch = bulk_input(
            self.progress.binding.policy.clone(),
            BTreeMap::new(),
            Setsum::default(),
        );
        let gate = UploadGate {
            limit: scratch.storage_limit()?,
            bytes: 0.into(),
            stopped: false.into(),
        };
        let parts = self.progress.binding.cuts.len() + 1;
        let width = self.progress.binding.parallelism.min(parts);
        let mut heads = BTreeMap::new();
        let mut input = Coverage::default();
        for first in (0..parts).step_by(width) {
            let mut workers = stream::FuturesUnordered::new();
            for i in first..(first + width).min(parts) {
                let ops = read(i)?;
                for op in &ops {
                    let id = key(op)?;
                    if self
                        .progress
                        .binding
                        .cuts
                        .partition_point(|cut| cut.as_str() <= id)
                        != i
                    {
                        return Err(KallimaError::InvalidArgument(
                            "document outside stream range".into(),
                        ));
                    }
                    heads.insert(directory.route(id), 1);
                    input.add(op)?;
                }
                workers.push(self.group(i, ops, &scratch, &gate));
            }
            let mut error = None;
            let mut ready = Vec::new();
            while let Some(result) = workers.next().await {
                match result {
                    Ok(part) => ready.push(part),
                    Err(e) => {
                        gate.stopped.store(true, Relaxed);
                        error.get_or_insert(e);
                    }
                }
            }
            drop(workers);
            for (i, proof, frontier) in ready {
                self.progress.completed.insert(i, (proof, frontier));
                save(self.progress.bytes()?)?;
            }
            if let Some(e) = error {
                return Err(e);
            }
        }
        self.heads = heads;
        self.input = input;
        Ok(())
    }

    async fn group(
        &self,
        index: usize,
        ops: Vec<WalOp>,
        scratch: &Journal,
        gate: &UploadGate,
    ) -> Result<(usize, Coverage, Compacted)> {
        let b = &self.progress.binding;
        let (rows, bytes) = (b.max_rows, b.max_bytes);
        let prior = self.progress.completed.get(&index);
        if let Some((expected, frontier)) = prior {
            let mut complete = true;
            for run in &frontier.runs {
                if run.id.parse::<Ulid>().is_err() {
                    return Err(corrupt("invalid checkpoint run"));
                }
                if self.log.store.head_size(&run.path(self.log)).await? != Some(run.size) {
                    complete = false;
                    break;
                }
            }
            if complete {
                // A replay should not need scratch space for another spill
                // when every referenced immutable object is still present.
                let proof =
                    budget::blocking_range(&self.executor, move || range_proof(&ops)).await?;
                if &proof != expected {
                    return Err(stale());
                }
                for run in &frontier.runs {
                    gate.reserve(&self.log.ns, run.size)?;
                }
                return Ok((index, proof, frontier.clone()));
            }
        }
        let (spool, proof) =
            budget::blocking_range(&self.executor, move || sort_range(ops, rows, bytes)).await?;
        if prior.is_some_and(|(expected, _)| expected != &proof) {
            return Err(stale());
        }
        let frontier = self
            .log
            .flush_spool(
                scratch,
                spool,
                rows,
                bytes,
                Some(RunWorker {
                    ticket: &self.progress.ticket,
                    index,
                    gate: Some(gate),
                }),
            )
            .await?;
        Ok((index, proof, frontier))
    }

    pub(crate) fn finish(self, state: String) -> Result<PreparedBulkImport> {
        if self.input.rows == 0 {
            return Err(KallimaError::InvalidArgument("empty import".into()));
        }
        let Progress {
            binding,
            ticket,
            completed,
        } = self.progress;
        let mut job = Build {
            ticket: ticket.clone(),
            offline: true,
            input: bulk_input(state, self.heads, self.input.sum),
            expected: vec![Coverage::default(); binding.cuts.len() + 1],
            accepted: BTreeMap::new(),
            cuts: binding.cuts,
            max_rows: binding.max_rows,
            max_bytes: binding.max_bytes,
        };
        for (index, (proof, mut frontier)) in completed {
            frontier.heads.clone_from(&job.input.heads);
            frontier.sum = job.input.setsum;
            job.expected[index] = proof;
            job.accepted.insert(
                index,
                PartOutput {
                    ticket: ticket.clone(),
                    index,
                    frontier,
                },
            );
        }
        self.log.seal_bulk(self.base, job, binding.parallelism)
    }
}
