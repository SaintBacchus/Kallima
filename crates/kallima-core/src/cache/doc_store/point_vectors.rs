//! Slot-addressed point reads on immutable Raw KDVC columns. A slot is
//! independent of document order, even when every document has a vector.
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use object_store::path::Path as ObjPath;
use tokio::sync::Mutex;

use super::{parse_named_docs_vec_space_from_file, NamespaceCacheManager};
use crate::cache::BlockCacheKey;
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt, check_current_interrupt_now, current_bypass_cache,
    current_exec_context, reserve_current_query_memory,
};
use crate::storage::kseg::{
    docs_vec_row_byte_range, KsegEntrySpec, KsegV2Footer, DOCS_VEC_HEADER_SIZE, DOCS_VEC_MAGIC,
};
use crate::storage::{current_io_priority, RangeFetch};
use crate::types::{Document, NamedVectorSpaceMeta};

const HEADER: u64 = DOCS_VEC_HEADER_SIZE as u64;
const MAX_ROWS: usize = 256;
const WAVE_BYTES: usize = 1 << 20;

fn invalid() -> KallimaError {
    KallimaError::CorruptArtifact("invalid Raw KDVC point read".into())
}

/// Keep only a small window of validated slots per opened column. No slot
/// table proportional to segment size. Row bytes use the shared block cache.
pub(super) struct RawColumn {
    shape: Option<NamedVectorSpaceMeta>,
    slots: Mutex<BTreeMap<u32, i32>>,
}

impl RawColumn {
    pub(super) fn new(footer: &KsegV2Footer, entry: &KsegEntrySpec) -> Self {
        let meta = &footer.meta;
        let shape = match parse_named_docs_vec_space_from_file(&entry.name) {
            Some(name) => meta.named_vector_spaces.get(name).copied(),
            None => meta
                .vector_dim
                .or_else(|| {
                    // Legacy packers could infer the dimension while writing
                    // KDVC but leave it out of SegmentMeta. Reconcile the exact
                    // extent below and always verify the independent header.
                    let slots = u64::try_from(meta.doc_count).ok()?.checked_mul(4)?;
                    let n = u64::try_from(meta.vector_count).ok()?.checked_mul(4)?;
                    let bytes = entry.raw_len.checked_sub(HEADER)?.checked_sub(slots)?;
                    usize::try_from(bytes.checked_div(n)?).ok()
                })
                .map(|vector_dim| NamedVectorSpaceMeta {
                    vector_dim,
                    vector_count: meta.vector_count,
                }),
        };
        Self {
            shape,
            slots: Mutex::default(),
        }
    }

    async fn lock_slots(&self) -> Result<tokio::sync::MutexGuard<'_, BTreeMap<u32, i32>>> {
        Ok(if let Some(ctx) = current_exec_context() {
            tokio::select! {
                lock = self.slots.lock() => lock,
                _ = ctx.cancel_token.cancelled() => return Err(KallimaError::Cancelled(
                    "cancelled while waiting for a vector page".into())),
            }
        } else {
            self.slots.lock().await
        })
    }

    pub(super) async fn fill(
        &self,
        manager: &NamespaceCacheManager,
        key: &ObjPath,
        entry: &KsegEntrySpec,
        docs: usize,
        rows: &[(usize, u32)],
        out: &mut [Document],
    ) -> Result<()> {
        let shape = self.shape.ok_or_else(invalid)?;
        let width = row_width(entry, docs, shape)?;
        let mut destinations = BTreeMap::<u32, Vec<usize>>::new();
        for (i, &(position, row)) in rows.iter().enumerate() {
            check_current_interrupt(i)?;
            if row as usize >= docs || position >= out.len() {
                return Err(invalid());
            }
            destinations.entry(row).or_default().push(position);
        }
        let rows: Vec<_> = destinations.keys().copied().collect();
        let mut seen = HashSet::new();
        let wave = (WAVE_BYTES / width).clamp(1, MAX_ROWS);
        let bypass = current_bypass_cache();
        for batch in rows.chunks(wave) {
            check_current_interrupt_now()?;
            // Share cold fills within a view. Never hold two locks or wait
            // for a cache fill while holding an I/O permit.
            let mut cached = self.lock_slots().await?;
            check_current_interrupt_now()?;
            let meta_memory = Arc::new(reserve_current_query_memory(
                HEADER + batch.len() as u64 * 4,
            )?);
            let header = entry.offset..entry.offset + HEADER;
            let slot_range = |row: u32| {
                let start = header.end + u64::from(row) * 4;
                start..start + 4
            };
            let mut missing = Vec::new();
            if cached.is_empty() {
                missing.push(header.clone());
            }
            for &row in batch {
                if !cached.contains_key(&row) {
                    missing.push(slot_range(row));
                }
            }
            let fresh_slots = missing.len() - usize::from(cached.is_empty());
            let meta = manager
                .storage
                .get_reserved_ranges_exact(key, &missing, current_io_priority(), &meta_memory)
                .await?;
            check_current_interrupt_now()?;
            if cached.is_empty() {
                validate_header(bytes(&meta, &header)?, docs, shape)?;
            }

            let mut slots = Vec::with_capacity(batch.len());
            let mut plan = Vec::new();
            missing.clear();
            for &row in batch {
                let slot = match cached.get(&row) {
                    Some(&slot) => slot,
                    None => i32::from_le_bytes(
                        bytes(&meta, &slot_range(row))?
                            .try_into()
                            .map_err(|_| invalid())?,
                    ),
                };
                slots.push((row, slot));
                if slot == -1 && shape.vector_count < docs {
                    continue;
                }
                if slot < 0 || slot as usize >= shape.vector_count || !seen.insert(slot) {
                    return Err(invalid());
                }
                let span =
                    docs_vec_row_byte_range(entry.offset, docs, shape.vector_dim, slot as usize);
                let cache_key =
                    BlockCacheKey::new(key.as_ref(), format!("rerank/{}-{}", span.start, span.end));
                let hit = manager.block_cache.get_leased(&cache_key, bypass);
                if hit.is_none() {
                    missing.push(span.clone());
                }
                plan.push((row, span, cache_key, hit));
            }
            let memory = Arc::new(reserve_current_query_memory(
                missing.len() as u64 * width as u64,
            )?);
            let data = manager
                .storage
                .get_reserved_ranges_exact(key, &missing, current_io_priority(), &memory)
                .await?;
            check_current_interrupt_now()?;
            let mut fills = Vec::new();
            for (row, span, cache_key, hit) in plan {
                let raw = match &hit {
                    Some(raw) => raw.as_ref(),
                    None => {
                        let raw = bytes(&data, &span)?;
                        fills.push((cache_key, raw));
                        raw
                    }
                };
                let vector = decode(raw, width)?;
                if let Some((&last, others)) = destinations[&row].split_last() {
                    let mut put = |pos: usize, v: Vec<f32>| {
                        let doc = &mut out[pos];
                        if let Some(space) = parse_named_docs_vec_space_from_file(&entry.name) {
                            doc.named_vectors.entry(space.to_owned()).or_insert(v);
                        } else {
                            doc.vector.get_or_insert(v);
                        }
                    };
                    for (i, &pos) in others.iter().enumerate() {
                        check_current_interrupt(i)?;
                        put(pos, vector.clone());
                    }
                    put(last, vector);
                }
            }
            check_current_interrupt_now()?;
            if !bypass {
                if cached.len() + fresh_slots > MAX_ROWS {
                    cached.clear();
                }
                cached.extend(slots);
                for (cache_key, raw) in fills {
                    manager.block_cache.insert_row(cache_key, raw, false);
                }
            }
        }
        Ok(())
    }
}

fn row_width(entry: &KsegEntrySpec, docs: usize, shape: NamedVectorSpaceMeta) -> Result<usize> {
    let dim = shape.vector_dim;
    let count = shape.vector_count;
    if dim == 0 || dim > u32::MAX as usize || docs > u32::MAX as usize || count > docs {
        return Err(invalid());
    }
    let width = dim.checked_mul(4).ok_or_else(invalid)?;
    let extent = (count as u64)
        .checked_mul(width as u64)
        .and_then(|size| size.checked_add(HEADER + docs as u64 * 4))
        .ok_or_else(invalid)?;
    if entry.raw_len != extent
        || entry.compressed_len != extent
        || entry.offset.checked_add(extent).is_none()
    {
        return Err(invalid());
    }
    Ok(width)
}

fn validate_header(raw: &[u8], docs: usize, shape: NamedVectorSpaceMeta) -> Result<()> {
    if raw.len() != DOCS_VEC_HEADER_SIZE
        || &raw[..4] != DOCS_VEC_MAGIC
        || raw[4..8] != 1u32.to_le_bytes()
        || raw[8..12] != (shape.vector_dim as u32).to_le_bytes()
        || raw[12..16] != (docs as u32).to_le_bytes()
        || raw[16..20] != (shape.vector_count as u32).to_le_bytes()
    {
        return Err(invalid());
    }
    Ok(())
}

fn bytes<'a>(responses: &'a [RangeFetch], wanted: &Range<u64>) -> Result<&'a [u8]> {
    let i = responses.partition_point(|r| r.span.end <= wanted.start);
    let response = responses.get(i).ok_or_else(invalid)?;
    let bytes = response.data.as_ref().ok_or_else(invalid)?;
    let span = &response.span;
    if span.start > wanted.start
        || span.end < wanted.end
        || span.end - span.start != bytes.len() as u64
    {
        return Err(invalid());
    }
    bytes
        .get((wanted.start - span.start) as usize..(wanted.end - span.start) as usize)
        .ok_or_else(invalid)
}

fn decode(bytes: &[u8], width: usize) -> Result<Vec<f32>> {
    if bytes.len() != width {
        return Err(invalid());
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let v = f32::from_le_bytes(*b);
            if v.is_finite() {
                Ok(v)
            } else {
                Err(invalid())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{with_exec_context, ExecutionContext};
    use crate::storage::kseg::EntryEncoding;

    #[test]
    fn reject_bad_extents_headers_and_short_responses() -> Result<()> {
        let shape = NamedVectorSpaceMeta {
            vector_count: 1,
            vector_dim: 2,
        };
        let mut entry = KsegEntrySpec {
            name: "docs_vec.bin".into(),
            offset: 100,
            raw_len: 36,
            compressed_len: 36,
            encoding: EntryEncoding::Raw,
            crc32: 0,
        };
        assert_eq!(row_width(&entry, 2, shape)?, 8);
        assert!(row_width(&entry, 1, shape).is_err());
        entry.offset = u64::MAX - 35;
        assert!(row_width(&entry, 2, shape).is_err());
        let mut header = DOCS_VEC_MAGIC.to_vec();
        for value in [1u32, 2, 2, 1] {
            header.extend_from_slice(&value.to_le_bytes());
        }
        validate_header(&header, 2, shape)?;
        for i in [0, 4, 8, 12, 16] {
            header[i] ^= 1;
            assert!(validate_header(&header, 2, shape).is_err());
            header[i] ^= 1;
        }
        let spans = [RangeFetch {
            span: 100..120,
            data: Some(header.into()),
        }];
        assert!(bytes(&spans, &(100..121)).is_err());
        let truncated = [RangeFetch {
            span: 100..120,
            data: Some(vec![0; 19].into()),
        }];
        assert!(bytes(&truncated, &(104..108)).is_err());
        assert!(decode(&[0; 3], 4).is_err());
        assert!(decode(&f32::INFINITY.to_le_bytes(), 4).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_waiter_does_not_poison_the_column() -> Result<()> {
        let column = RawColumn {
            shape: None,
            slots: Mutex::default(),
        };
        let guard = column.lock_slots().await?;
        let context = ExecutionContext::default_system();
        let token = context.cancel_token.clone();
        let mut pending = std::pin::pin!(with_exec_context(context, column.lock_slots()));
        assert!(futures::poll!(&mut pending).is_pending());
        token.cancel();
        assert!(matches!(pending.await, Err(KallimaError::Cancelled(_))));
        drop(guard);
        assert!(column.lock_slots().await?.is_empty());
        Ok(())
    }
}
