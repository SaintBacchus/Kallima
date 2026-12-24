//! A physical fragment is never independently visible. Only the ordered
//! groups in a verified root are replayed, never a prefix listing.
use std::collections::{BTreeMap, BTreeSet};

use futures::{stream, StreamExt};

use super::*;
use crate::storage::wal::{decode_for_generation, encode_for_generation, Setsum, WalBatch, WalOp};

pub(super) mod fold;
mod proof;
use crate::storage::ValidationTag;
use proof::Pass;
pub(super) use proof::ProofCache;
pub(super) mod spool;
use fold::Compacted;

const CONCURRENCY: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Part {
    partition: u64,
    seq: u64,
    id: String,
    count: u32,
    size: u64,
    crc32: u32,
}

impl Part {
    fn key(&self, log: &RootLog) -> String {
        let physical = generation_ns(&log.ns, log.generation());
        format!("ns/{physical}/streams/{}/{}.wal", self.partition, self.id)
    }

    fn binding(&self, log: &RootLog, global: u64, route: u64) -> String {
        format!(
            "{}:{}:{route}:{global}:{}:{}",
            log.ns, log.generation, self.partition, self.id
        )
    }
}

/// Inclusive group count in the routed journal (excludes the legacy
/// prefix). Only epochs which actually accepted data need an old directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    through: u64,
    directory: RoutingRoot,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    pub(super) state: String,
    batches: Vec<Vec<Part>>,
    heads: BTreeMap<u64, u64>,
    bytes: u64,
    setsum: Setsum,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    closed: Vec<Span>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base: Option<Compacted>,
}

impl Root {
    /// Routed WAL bytes above the compacted frontier, excluding sealed v3 data.
    pub fn pending_bytes(&self) -> u64 {
        self.view.journal.bytes
    }

    /// Number of earlier routing directories still needed for WAL replay.
    pub fn routing_history(&self) -> usize {
        self.view.journal.closed.len()
    }

    /// Inclusive local sequence numbers, including retired streams. The
    /// current directory alone decides which streams accept new writes.
    /// Streams absent from this map are empty.
    pub fn stream_heads(&self) -> &BTreeMap<u64, u64> {
        &self.view.journal.heads
    }
}

impl Journal {
    pub(super) fn objects(&self) -> impl Iterator<Item = String> + '_ {
        self.batches
            .iter()
            .flatten()
            .map(|p| format!("streams/{}/{}.wal", p.partition, p.id))
            .chain(self.base.iter().flat_map(Compacted::objects))
            .chain(self.closed.iter().flat_map(|span| span.directory.objects()))
    }
    pub(super) fn is_empty(&self) -> bool {
        self.batches.is_empty() && self.base.is_none()
    }
    pub(super) fn seq(&self) -> u64 {
        self.floor().saturating_add(self.batches.len() as u64)
    }
    pub(super) fn has_history(&self) -> bool {
        !self.closed.is_empty()
    }

    fn current_start(&self) -> u64 {
        self.closed.last().map_or(self.floor(), |s| s.through)
    }

    pub(super) fn close(&mut self, directory: &RoutingRoot) {
        if self.seq() > self.current_start() {
            self.closed.push(Span {
                through: self.seq(),
                directory: directory.clone(),
            });
        }
    }

    pub(super) fn follows(&self, old: &Self, retired: Option<&RoutingRoot>) -> bool {
        if self.base != old.base {
            return retired.is_none() && self.replaces(old);
        }
        let Some(directory) = retired else {
            return self == old
                || (Some(self.seq()) == old.seq().checked_add(1)
                    && self.closed == old.closed
                    && self.batches.starts_with(&old.batches));
        };
        // A switch publishes no user operations. It cannot modify any
        // prior frontier or slip a new group in under an old route.
        if old.current_start() == old.seq() {
            return self == old;
        }
        self.closed.split_last().is_some_and(|(last, prefix)| {
            last.directory == *directory && last.through == old.seq() && prefix == old.closed
        }) && self.state == old.state
            && self.batches == old.batches
            && self.heads == old.heads
            && self.bytes == old.bytes
            && self.setsum == old.setsum
    }
}

fn key(op: &WalOp) -> Result<&str> {
    match op {
        WalOp::Upsert { document } => Ok(&document.id),
        WalOp::Delete { id } => Ok(id),
        _ => Err(corrupt("unmaterialized partition operation")),
    }
}

impl RootLog {
    pub(crate) async fn stage_batch(
        &self,
        base: &Root,
        directory: &Directory,
        batch: WalBatch,
        state: String,
        byte_limit: Option<u64>,
    ) -> Result<Proposal> {
        if base.view.build.as_ref().is_some_and(Build::offline) {
            return Err(KallimaError::PreconditionFailed(
                "offline publication in progress".into(),
            ));
        }
        if batch.ops.is_empty()
            || batch.seq != base.wal_seq() + 1
            || directory.root() != base.directory()
        {
            return Err(corrupt("batch sequence or directory mismatch"));
        }
        let mut view = self.edit(base)?;
        let mut grouped = BTreeMap::<u64, Vec<(u32, WalOp)>>::new();
        for (i, op) in batch.ops.into_iter().enumerate() {
            let index = u32::try_from(i).map_err(corrupt)?;
            grouped
                .entry(directory.route(key(&op)?))
                .or_default()
                .push((index, op));
        }
        let journal = &mut view.journal;
        let mut files = Vec::new();
        let mut parts = Vec::new();
        for (partition, entries) in grouped {
            let (indices, ops): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
            let local = journal.heads.entry(partition).or_default();
            *local = local
                .checked_add(1)
                .ok_or_else(|| corrupt("stream sequence exhausted"))?;
            let mut part = Part {
                partition,
                seq: *local,
                id: Ulid::new().to_string(),
                count: u32::try_from(indices.len()).map_err(corrupt)?,
                size: 0,
                crc32: 0,
            };
            let fragment = WalBatch {
                seq: *local,
                written_at_ms: batch.written_at_ms,
                ops,
            };
            let (frame, _) = encode_for_generation(
                &fragment,
                Some(&part.binding(self, batch.seq, directory.epoch())),
            )?;
            let mut data = b"KPW1".to_vec();
            for i in indices {
                data.extend(i.to_le_bytes());
            }
            data.extend_from_slice(&frame);
            part.size = data.len() as u64;
            part.crc32 = crc32fast::hash(&data);
            journal.bytes = journal
                .bytes
                .checked_add(part.size)
                .ok_or_else(|| corrupt("stream size overflow"))?;
            journal
                .setsum
                .insert(Setsum::from_wal(batch.seq, part.count as usize, part.crc32));
            files.push((self.store.key(&part.key(self)), Bytes::from(data)));
            parts.push(part);
        }
        if let Some(limit) = byte_limit.filter(|max| journal.bytes > *max) {
            return Err(KallimaError::QuotaExceeded {
                namespace: self.ns.clone(),
                resource: "partition_wal_bytes",
                current: journal.bytes,
                limit,
            });
        }
        journal.state = state;
        journal.batches.push(parts);
        let proposal = self.proposal(view)?;
        // Drain all in-flight requests. A failed group leaves only unreachable
        // objects and never enters the root CAS. Retries allocate fresh keys.
        let mut uploads = stream::iter(files)
            .map(|(path, data)| async move { self.store.put_create(&path, data).await })
            .buffer_unordered(CONCURRENCY);
        let mut error = None;
        while let Some(result) = uploads.next().await {
            if let Err(e) = result {
                error.get_or_insert(e);
            }
        }
        if let Some(e) = error {
            return Err(e);
        }
        Ok(proposal)
    }

    async fn read_part(
        &self,
        part: &Part,
        global: u64,
        route: u64,
    ) -> Result<(Vec<(u32, WalOp)>, Option<ValidationTag>)> {
        if !part
            .id
            .parse::<Ulid>()
            .is_ok_and(|id| id.to_string() == part.id)
            || part.count == 0
        {
            return Err(corrupt("invalid fragment ID or count"));
        }
        let path = self.store.key(&part.key(self));
        let (raw, tag) = self
            .store
            .get_tagged(&path)
            .await?
            .ok_or_else(|| corrupt("missing partition WAL"))?;
        if raw.len() as u64 != part.size
            || !raw.starts_with(b"KPW1")
            || crc32fast::hash(&raw) != part.crc32
        {
            return Err(corrupt("damaged partition WAL"));
        }
        let bytes = (part.count as usize)
            .checked_mul(4)
            .ok_or_else(|| corrupt("position overflow"))?;
        let (positions, frame) = raw[4..]
            .split_at_checked(bytes)
            .ok_or_else(|| corrupt("short position list"))?;
        let (batch, _) = decode_for_generation(frame, Some(&part.binding(self, global, route)))?;
        if batch.seq != part.seq || batch.ops.len() != part.count as usize {
            return Err(corrupt("fragment sequence or count mismatch"));
        }
        Ok((
            positions
                .as_chunks::<4>()
                .0
                .iter()
                .zip(batch.ops)
                .map(|(i, op)| (u32::from_le_bytes(*i), op))
                .collect(),
            tag,
        ))
    }
    pub(super) async fn validate_batches(&self, root: &Root, directory: &Directory) -> Result<()> {
        Box::pin(self.replay_selected(root, directory, None, true, |_| {})).await
    }

    pub(crate) async fn replay_batches(
        &self,
        root: &Root,
        directory: &Directory,
        apply: impl FnMut(WalOp),
    ) -> Result<()> {
        // Keep the nested read plan off the stack of commit and GC futures.
        Box::pin(self.replay_selected(root, directory, None, false, apply)).await
    }

    /// Prune indexed runs and proven negative WAL groups. Other groups require
    /// every sibling, route, sequence and original operation position.
    pub(crate) async fn replay_points(
        &self,
        root: &Root,
        directory: &Directory,
        keys: &BTreeSet<&str>,
        apply: impl FnMut(WalOp),
    ) -> Result<()> {
        Box::pin(self.replay_selected(root, directory, Some(keys), true, apply)).await
    }

    async fn replay_selected(
        &self,
        root: &Root,
        directory: &Directory,
        keys: Option<&BTreeSet<&str>>,
        allow_reuse: bool,
        mut apply: impl FnMut(WalOp),
    ) -> Result<()> {
        self.check_scope(root)?;
        if directory.root() != root.directory() {
            return Err(corrupt("routing mismatch"));
        }
        let journal = &root.view.journal;
        let mut pass = Pass::begin(self, root, allow_reuse).await?;
        let (mut heads, mut sum) = if let Some(base) = &journal.base {
            let hits = match keys {
                Some(ids) => self.locate_runs(root, ids).await?,
                None => None,
            };
            if let Some(hits) = hits {
                self.replay_hits(base, hits, &mut apply).await?;
                if let Some(p) = &mut pass {
                    p.keep_runs(p.runs().cloned());
                }
            } else if let Some(p) = &mut pass {
                let proof = self
                    .prove_runs(base, p.runs(), &p.tags, keys, &mut apply)
                    .await?;
                p.keep_runs(proof);
            } else {
                self.scan_runs(base, None, |_, _, op| {
                    if selected(keys, &op)? {
                        apply(op);
                    }
                    Ok(())
                })
                .await?;
            }
            (base.heads.clone(), base.sum)
        } else {
            (BTreeMap::new(), Setsum::default())
        };
        let mut bytes = 0u64;
        let mut parts = 0usize;
        let mut previous = journal.floor();
        let mut previous_epoch = None;
        let mut closed = journal.closed.iter();
        let mut historical = None;
        for (index, group) in journal.batches.iter().enumerate() {
            let index = journal
                .floor()
                .checked_add(index as u64)
                .ok_or_else(|| corrupt("routed offset overflow"))?;
            if index == previous {
                if let Some(span) = closed.next() {
                    let old = Directory::open(
                        self.store.clone(),
                        &self.ns,
                        self.generation(),
                        span.directory.clone(),
                    )
                    .await?;
                    if span.through <= previous
                        || span.through > journal.seq()
                        || previous_epoch.is_some_and(|epoch| old.epoch() <= epoch)
                        || old.epoch() >= directory.epoch()
                    {
                        return Err(corrupt("invalid closed routing span"));
                    }
                    previous = span.through;
                    previous_epoch = Some(old.epoch());
                    historical = Some(old);
                } else {
                    historical = None;
                }
            }
            let directory = historical.as_ref().unwrap_or(directory);
            let seq = root
                .legacy_seq()
                .checked_add(index)
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| corrupt("sequence overflow"))?;
            if group.is_empty() || group.windows(2).any(|p| p[0].partition >= p[1].partition) {
                return Err(corrupt("invalid stream group"));
            }
            // Derive the complete frontier even for unchanged fragments.
            parts = parts.saturating_add(group.len());
            for p in group {
                let head = heads.entry(p.partition).or_default();
                *head = head
                    .checked_add(1)
                    .ok_or_else(|| corrupt("stream exhausted"))?;
                if *head != p.seq {
                    return Err(corrupt("stream gap"));
                }
                sum.insert(Setsum::from_wal(seq, p.count as usize, p.crc32));
                bytes = bytes
                    .checked_add(p.size)
                    .ok_or_else(|| corrupt("stream size overflow"))?;
            }
            if pass
                .as_mut()
                .is_some_and(|p| p.reuse(seq, directory.root(), group, keys))
            {
                continue;
            }
            let mut proof = pass
                .as_ref()
                .and_then(|p| p.group(directory.root(), group, parts));
            let mut reads = stream::iter(group)
                .map(|p| async move { (p, self.read_part(p, seq, directory.epoch()).await) })
                .buffer_unordered(CONCURRENCY);
            let mut rows = Vec::new();
            while let Some((p, result)) = reads.next().await {
                let (entries, tag) = result?;
                if let Some(g) = &mut proof {
                    g.record(self.store.key(&p.key(self)), tag);
                }
                for (position, op) in entries {
                    if directory.route(key(&op)?) != p.partition {
                        return Err(corrupt("fragment misrouted"));
                    }
                    rows.push((position, op));
                }
            }
            rows.sort_unstable_by_key(|r| r.0);
            for (i, (position, op)) in rows.into_iter().enumerate() {
                if position as usize != i {
                    return Err(corrupt("batch position gap or duplicate"));
                }
                if let Some(g) = &mut proof {
                    g.include(key(&op)?);
                }
                if selected(keys, &op)? {
                    apply(op);
                }
            }
            if let (Some(pass), Some(valid)) = (&mut pass, proof) {
                pass.checked(seq, valid);
            }
        }
        if closed.next().is_some()
            || heads != journal.heads
            || sum != journal.setsum
            || bytes != journal.bytes
        {
            return Err(corrupt("stream frontier mismatch"));
        }
        if let Some(pass) = pass {
            pass.finish();
        }
        Ok(())
    }
}

fn selected(keys: Option<&BTreeSet<&str>>, op: &WalOp) -> Result<bool> {
    match keys {
        Some(ids) => Ok(ids.contains(key(op)?)),
        None => Ok(true),
    }
}
