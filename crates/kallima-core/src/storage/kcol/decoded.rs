//! Temporary bytes stay charged until the decoded page's last consumer.
//! The KSEG wire response and the block cache own separate reservations.
use std::{io::Read, ops::Deref, sync::Arc};

use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, reserve_current_query_memory, MemoryManager, MemoryPoolKind,
    MemoryReservation, QueryMemoryGuard,
};

#[derive(Default)]
pub(crate) struct DecodedChunk {
    pub(crate) bytes: Vec<u8>,
    global: Option<MemoryReservation>,
    query: Option<QueryMemoryGuard>,
}

impl Deref for DecodedChunk {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl DecodedChunk {
    pub(crate) fn allocate(memory: Option<&Arc<MemoryManager>>, n: u64) -> Result<Self> {
        Self::allocate_inner(memory, n, true)
    }

    // Shared reader metadata is populated once under the cache fill lock.
    // Charge this to the engine just like the mmap that replaces it. Text
    // pages and all other per-query decode buffers use allocate() above.
    pub(crate) fn reader_metadata(memory: &Arc<MemoryManager>, n: u64) -> Result<Self> {
        Self::allocate_inner(Some(memory), n, false)
    }

    fn allocate_inner(memory: Option<&Arc<MemoryManager>>, n: u64, query: bool) -> Result<Self> {
        check_current_interrupt_now()?;
        if n > isize::MAX as u64 {
            return Err(KallimaError::CorruptArtifact("oversized KCOL chunk".into()));
        }
        let mut chunk = Self {
            bytes: Vec::new(),
            query: query.then(|| reserve_current_query_memory(n)).transpose()?,
            global: memory
                .map(|m| m.try_reserve(MemoryPoolKind::InflightIo, n))
                .transpose()?,
        };
        chunk.reserve(n)?;
        Ok(chunk)
    }

    fn reserve(&mut self, n: u64) -> Result<()> {
        self.bytes
            .try_reserve_exact(n as usize - self.bytes.len())
            .map_err(|_| KallimaError::ResourceExhausted {
                pool: "kcol_decode",
                requested: n,
                available: 0,
            })
    }

    pub(crate) fn decode(
        raw: &[u8],
        compressed: bool,
        memory: Option<&Arc<MemoryManager>>,
    ) -> Result<Self> {
        if !compressed {
            let mut out = Self::allocate(memory, raw.len() as u64)?;
            out.bytes.extend_from_slice(raw);
            return Ok(out);
        }
        let corrupt = || KallimaError::CorruptArtifact("corrupt KCOL zstd chunk".into());
        // The KCOL writer uses one bulk Zstd frame. Decode directly into the
        // admitted buffer, without a second allocation or a streaming window.
        if let Ok(Some(n)) = zstd::zstd_safe::get_frame_content_size(raw) {
            if zstd::zstd_safe::find_frame_compressed_size(raw) == Ok(raw.len()) {
                if n > u32::MAX as u64 {
                    return Err(corrupt());
                }
                let mut out = Self::allocate(memory, n)?;
                let len = zstd::bulk::Decompressor::new()?
                    .decompress_to_buffer(raw, &mut out.bytes)
                    .map_err(|_| corrupt())?;
                if len as u64 != n {
                    return Err(corrupt());
                }
                return Ok(out);
            }
        }
        // Preserve legacy streams with no content size or concatenated frames.
        let mut decoder = zstd::Decoder::with_buffer(raw).map_err(|_| corrupt())?;
        decoder.window_log_max(23)?;
        let mut out = Self::allocate(memory, 0)?;
        let mut block = [0; 16 * 1024];
        loop {
            check_current_interrupt_now()?;
            let n = decoder.read(&mut block).map_err(|_| corrupt())?;
            if n == 0 {
                return Ok(out);
            }
            let len = out.len() + n;
            if len > u32::MAX as usize {
                return Err(corrupt());
            }
            if len > out.bytes.capacity() {
                let next = len
                    .max(out.bytes.capacity().saturating_mul(2))
                    .min(u32::MAX as usize);
                let delta = (next - out.bytes.capacity()) as u64;
                if let Some(query) = &mut out.query {
                    query.grow(delta)?;
                }
                if let Some(global) = &mut out.global {
                    global.grow(delta)?;
                }
                out.reserve(next as u64)?;
            }
            out.bytes.extend_from_slice(&block[..n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_lifetime_and_failed_decode_return_exact_admission() -> Result<()> {
        let memory = MemoryManager::new(65536);
        let raw = vec![17; 65536];
        let bulk = zstd::bulk::compress(&raw, 3)?;
        let stream = zstd::stream::encode_all(&raw[..], 3)?;
        for (input, compressed) in [(&raw, false), (&bulk, true), (&stream, true)] {
            let first = DecodedChunk::decode(input, compressed, Some(&memory))?;
            assert_eq!(&*first, raw);
            assert_eq!(memory.used_bytes(), raw.len() as u64);
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        assert!(matches!(
                            DecodedChunk::decode(input, compressed, Some(&memory)),
                            Err(KallimaError::ResourceExhausted { .. })
                        ));
                    })
                    .join()
                    .unwrap();
            });
            drop(first);
            assert_eq!(memory.used_bytes(), 0);
        }
        assert!(DecodedChunk::decode(&stream[..stream.len() - 1], true, Some(&memory)).is_err());
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn query_charge_rolls_back_after_global_rejection() {
        use crate::runtime::{with_exec_context, ExecutionContext, QueryGuardrailTracker};
        let tracker = QueryGuardrailTracker::new(Default::default(), None);
        let ctx = ExecutionContext::builder(Arc::new(crate::clock::SystemClock))
            .guardrails(Some(tracker.clone()))
            .build();
        let memory = MemoryManager::new(1024);
        with_exec_context(ctx, async {
            assert!(DecodedChunk::allocate(Some(&memory), 2048).is_err());
            assert_eq!(tracker.usage().memory_bytes, 0);
            let chunk = DecodedChunk::allocate(Some(&memory), 1024).unwrap();
            assert_eq!(tracker.usage().memory_bytes, 1024);
            drop(chunk);
            assert_eq!(tracker.usage().memory_bytes, 0);
        })
        .await;
        assert_eq!(memory.used_bytes(), 0);
    }
}
