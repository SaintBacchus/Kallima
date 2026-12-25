//! For constrained projections, pipe the two Zstd layers together. Consume the
//! entire frame, including unselected rows, before accepting any result.
use std::io::{BufReader, Read};

use super::{bit_bytes, get_bit, read_u32_le, DecodedChunk, KcolReader, KCOL_BLOCK_SIZE};
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_guardrails, reserve_current_query_memory, MemoryManager,
    MemoryPoolKind,
};
use std::sync::Arc;

const BUFFER: usize = 4096;

fn corrupt() -> KallimaError {
    KallimaError::CorruptArtifact("invalid streamed KCOL text page".into())
}

impl KcolReader {
    pub(crate) fn needs_stream(n: u64) -> bool {
        current_guardrails().is_some_and(|tracker| {
            let max = tracker.limits().max_memory_per_query;
            max != 0 && n > max.saturating_sub(tracker.usage().memory_bytes)
        })
    }

    pub(crate) fn stream_text_rows(
        &self,
        page: usize,
        len: u64,
        input: impl Read,
        rows: &[(usize, u32)],
        out: &mut [Option<String>],
    ) -> Result<()> {
        let span = self
            .footer
            .text_chunks
            .get(page)
            .filter(|s| u64::from(s.len) == len)
            .ok_or_else(corrupt)?;
        let count = (self.num_docs - page * KCOL_BLOCK_SIZE).min(KCOL_BLOCK_SIZE);
        let mut input = input.take(len + 1);
        if span.compressed {
            let _query = reserve_current_query_memory(BUFFER as u64)?;
            let _global = self
                .memory()
                .map(|m| m.try_reserve(MemoryPoolKind::InflightIo, BUFFER as u64))
                .transpose()?;
            let buf = BufReader::with_capacity(BUFFER, &mut input);
            let mut decoder = zstd::Decoder::with_buffer(buf).map_err(|_| corrupt())?;
            decoder.window_log_max(23)?;
            project(&mut decoder, count, rows, out, self.memory())?;
        } else {
            project(&mut input, count, rows, out, self.memory())?;
        }
        if input.limit() != 1 {
            return Err(corrupt());
        }
        Ok(())
    }
}

fn project(
    input: &mut dyn Read,
    count: usize,
    rows: &[(usize, u32)],
    out: &mut [Option<String>],
    memory: Option<&Arc<MemoryManager>>,
) -> Result<()> {
    check_current_interrupt_now()?;
    let bitmap = bit_bytes(count);
    let size = bitmap + (count + 1) * 4;
    let mut scratch = DecodedChunk::allocate(memory, (size + BUFFER) as u64)?;
    scratch.bytes.resize(size + BUFFER, 0);
    let (header, skip) = scratch.bytes.split_at_mut(size);
    input.read_exact(header).map_err(|_| corrupt())?;
    if read_u32_le(header, bitmap) != 0 {
        return Err(corrupt());
    }
    let mut start = 0;
    for i in 0..count {
        let end = read_u32_le(header, bitmap + 4 * (i + 1)) as usize;
        let mut len = end.checked_sub(start).ok_or_else(corrupt)?;
        start = end;
        let mut slots = rows
            .iter()
            .filter(|(_, idx)| *idx as usize % KCOL_BLOCK_SIZE == i)
            .peekable();
        if !get_bit(header, i) {
            if len != 0 {
                return Err(corrupt());
            }
            for &(slot, _) in slots {
                out[slot] = None;
            }
        } else if slots.peek().is_some() {
            let mut value = DecodedChunk::allocate(memory, len as u64)?;
            value.bytes.resize(len, 0);
            input.read_exact(&mut value.bytes).map_err(|_| corrupt())?;
            let text = std::str::from_utf8(&value).map_err(|_| corrupt())?;
            for &(slot, _) in slots {
                out[slot] = Some(text.to_owned());
            }
        } else {
            while len > 0 {
                check_current_interrupt_now()?;
                let n = len.min(skip.len());
                input.read_exact(&mut skip[..n]).map_err(|_| corrupt())?;
                len -= n;
            }
        }
    }
    if input.read(&mut skip[..1]).map_err(|_| corrupt())? != 0 {
        return Err(corrupt());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_projection_checks_skipped_tail_and_handles_duplicate_slots() -> Result<()> {
        let mut page = vec![0b1101];
        for n in [0u32, 3, 3, 3, 131075] {
            page.extend_from_slice(&n.to_le_bytes());
        }
        page.extend_from_slice(b"hit");
        page.resize(page.len() + 131072, b'x');
        let memory = MemoryManager::new(8192);
        let mut out = vec![None; 4];
        let rows = [(3, 0), (1, 1), (2, 2), (0, 0)];
        project(&mut page.as_slice(), 4, &rows, &mut out, Some(&memory))?;
        assert_eq!(
            out,
            [
                Some("hit".into()),
                None,
                Some("".into()),
                Some("hit".into())
            ]
        );
        for data in [&page[..page.len() - 1], &[page.as_slice(), &[0]].concat()] {
            assert!(project(&mut &data[..], 4, &rows, &mut out, Some(&memory)).is_err());
        }
        page[9] = 2;
        assert!(project(&mut page.as_slice(), 4, &rows, &mut out, Some(&memory)).is_err());
        assert_eq!(memory.used_bytes(), 0);
        Ok(())
    }
}
