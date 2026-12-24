//! A physical fragment is never independently visible. Only the ordered
//! groups in a verified root are replayed, never a prefix listing.
use std::collections::BTreeMap;

use futures::{stream, StreamExt};

use super::*;
use crate::storage::wal::{decode_for_generation, encode_for_generation, Setsum, WalBatch, WalOp};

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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Journal {
    pub(super) state: String,
    batches: Vec<Vec<Part>>,
    heads: BTreeMap<u64, u64>,
    bytes: u64,
    setsum: Setsum,
}

impl Root {
    /// Inclusive local sequence numbers. Streams absent from this map are empty.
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
    }
    pub(super) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }
    pub(super) fn seq(&self) -> u64 {
        self.batches.len() as u64
    }
    pub(super) fn follows(&self, old: &Self) -> bool {
        self == old || (self.seq() == old.seq() + 1 && self.batches.starts_with(&old.batches))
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

    async fn read_part(&self, part: &Part, global: u64, route: u64) -> Result<Vec<(u32, WalOp)>> {
        if !part
            .id
            .parse::<Ulid>()
            .is_ok_and(|id| id.to_string() == part.id)
            || part.count == 0
        {
            return Err(corrupt("invalid fragment ID or count"));
        }
        let path = self.store.key(&part.key(self));
        let raw = self
            .store
            .get_bytes(&path)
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
        Ok(positions
            .as_chunks::<4>()
            .0
            .iter()
            .zip(batch.ops)
            .map(|(i, op)| (u32::from_le_bytes(*i), op))
            .collect())
    }

    pub(crate) async fn replay_batches(
        &self,
        root: &Root,
        directory: &Directory,
        mut apply: impl FnMut(WalOp),
    ) -> Result<()> {
        self.check_scope(root)?;
        if directory.root() != root.directory() {
            return Err(corrupt("routing mismatch"));
        }
        let journal = &root.view.journal;
        let mut heads = BTreeMap::<u64, u64>::new();
        let mut sum = Setsum::default();
        let mut bytes = 0u64;
        for (index, group) in journal.batches.iter().enumerate() {
            let seq = root
                .legacy_seq()
                .checked_add(index as u64 + 1)
                .ok_or_else(|| corrupt("sequence overflow"))?;
            if group.is_empty() || group.windows(2).any(|p| p[0].partition >= p[1].partition) {
                return Err(corrupt("invalid stream group"));
            }
            let mut reads = stream::iter(group)
                .map(|p| async move { (p, self.read_part(p, seq, directory.epoch()).await) })
                .buffer_unordered(CONCURRENCY);
            let mut rows = Vec::new();
            while let Some((p, result)) = reads.next().await {
                let head = heads.entry(p.partition).or_default();
                *head += 1;
                if *head != p.seq {
                    return Err(corrupt("stream gap"));
                }
                sum.insert(Setsum::from_wal(seq, p.count as usize, p.crc32));
                bytes = bytes
                    .checked_add(p.size)
                    .ok_or_else(|| corrupt("stream size overflow"))?;
                for (position, op) in result? {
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
                apply(op);
            }
        }
        if heads != journal.heads || sum != journal.setsum || bytes != journal.bytes {
            return Err(corrupt("stream frontier mismatch"));
        }
        Ok(())
    }
}
