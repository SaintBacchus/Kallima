//! Scan-local read-ahead for interleaved IDs. The first request for each
//! segment is exact. Only a contiguous follow-up can extend the range.
//! A slot collision or out-of-order completion merely loses locality.
use super::*;
use object_store::path::Path;
use std::sync::Mutex;

struct Block {
    obj: u32,
    next: u64,
    offset: u64,
    bytes: Bytes,
}

const SLOTS: u32 = 128;

pub(crate) struct Ahead {
    width: u64,
    slots: Mutex<BTreeMap<u32, Block>>,
}

impl Ahead {
    pub(crate) fn new(width: u64) -> Self {
        Self {
            width,
            slots: Mutex::new(BTreeMap::new()),
        }
    }

    // One instance per immutable source: obj identifies a physical
    // segment, or that segment's projection region within a single KPI.
    pub(crate) async fn read(
        &self,
        store: &StorageClient,
        key: &Path,
        obj: u32,
        range: Range<u64>,
        size: u64,
    ) -> Result<Bytes> {
        check_current_interrupt_now()?;
        if range.is_empty() || range.end > size {
            return Err(invalid());
        }
        let slot = obj % SLOTS;
        let prior = self
            .slots
            .lock()
            .ok()
            .and_then(|mut slots| slots.remove(&slot))
            .filter(|b| b.obj == obj && b.offset <= range.start && range.start <= b.next);
        let sequential = prior.is_some();
        let mut block =
            if let Some(block) = prior.filter(|b| range.end - b.offset <= b.bytes.len() as u64) {
                block
            } else {
                let requested = range.end - range.start;
                let end = if sequential && requested < self.width {
                    range.start.saturating_add(self.width).min(size)
                } else {
                    range.end
                };
                let bytes = store
                    .get_range(key, range.start..end)
                    .await?
                    .filter(|b| b.len() as u64 == end - range.start)
                    .ok_or_else(invalid)?;
                Block {
                    obj,
                    next: range.start,
                    offset: range.start,
                    bytes,
                }
            };
        let slice = (range.start - block.offset) as usize..(range.end - block.offset) as usize;
        // Don't let references to small projections pin speculative bytes
        // outside the bounded slots.
        let data = if slice.len() == block.bytes.len() {
            if block.bytes.len() as u64 > self.width {
                std::mem::take(&mut block.bytes)
            } else {
                block.bytes.clone()
            }
        } else {
            Bytes::copy_from_slice(&block.bytes[slice])
        };
        block.next = range.end;
        if let Ok(mut slots) = self.slots.lock() {
            slots.insert(slot, block);
        }
        Ok(data)
    }
}

impl Index {
    pub(crate) async fn projections(
        &self,
        log: &RootLog,
        spans: &[(Span, u32)],
        ahead: &Ahead,
    ) -> Result<Vec<Bytes>> {
        use futures::{stream, StreamExt, TryStreamExt};
        let mut groups: Vec<(u32, Range<u64>, usize)> = Vec::new();
        for &(span, obj) in spans {
            let range = span.range(self)?;
            if let Some((last, prev, count)) = groups.last_mut() {
                if *last == obj && prev.end == range.start && range.end - prev.start <= 2 << 20 {
                    prev.end = range.end;
                    *count += 1;
                    continue;
                }
            }
            groups.push((obj, range, 1));
        }
        let path = self.path(log);
        let mut cursor = 0;
        let mut out = Vec::with_capacity(spans.len());
        let mut reads = stream::iter(groups)
            .map(|(obj, range, count)| {
                let read = ahead.read(&log.store, &path, obj, range, self.size);
                async move { read.await.map(|bytes| (bytes, count)) }
            })
            .buffered(log.store.io_config().max_parallel_ranges.max(1));
        while let Some((bytes, count)) = reads.try_next().await? {
            let mut offset = 0;
            for (span, _) in &spans[cursor..cursor + count] {
                let end = offset + span.1 as usize;
                out.push(bytes.slice(offset..end));
                offset = end;
            }
            cursor += count;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn adjacent_frames_only_and_bounded_slot_collisions() -> Result<()> {
        let store = StorageClient::new(Arc::new(object_store::memory::InMemory::new()), None);
        let p = store.key("rows");
        let q = store.key("other");
        store
            .put_create(&p, Bytes::from_static(b"abcdefghijkl"))
            .await?;
        store
            .put_create(&q, Bytes::from_static(b"ABCDEFGHIJKL"))
            .await?;
        let cache = Ahead::new(6);
        let before = store.metrics();
        assert_eq!(cache.read(&store, &p, 0, 0..2, 12).await?, &b"ab"[..]);
        assert_eq!(
            store.metrics().bytes_downloaded - before.bytes_downloaded,
            2
        );
        assert_eq!(cache.read(&store, &p, 0, 2..4, 12).await?, &b"cd"[..]);
        assert_eq!(cache.read(&store, &p, 0, 4..6, 12).await?, &b"ef"[..]);
        // The next logical window can start in the same physical frame.
        assert_eq!(cache.read(&store, &p, 0, 4..6, 12).await?, &b"ef"[..]);
        assert_eq!(store.metrics().range_gets - before.range_gets, 2);
        assert_eq!(
            store.metrics().bytes_downloaded - before.bytes_downloaded,
            8
        );
        assert_eq!(cache.read(&store, &q, SLOTS, 6..8, 12).await?, &b"GH"[..]);
        assert_eq!(cache.read(&store, &p, 0, 6..8, 12).await?, &b"gh"[..]);
        assert_eq!(cache.read(&store, &p, 0, 8..10, 12).await?, &b"ij"[..]);
        assert_eq!(cache.read(&store, &p, 0, 10..12, 12).await?, &b"kl"[..]);
        assert_eq!(store.metrics().range_gets - before.range_gets, 5);
        assert!(cache.read(&store, &p, 0, 12..13, 12).await.is_err());
        Ok(())
    }
}
