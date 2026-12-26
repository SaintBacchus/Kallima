//! Bounded WAL frame admission for compaction. A compressed frame can be tiny
//! on the wire and a long list of deletes can dwarf even its plaintext.
use super::{checked_payload, WalBatch, WalOp};
use crate::error::{KallimaError, Result};
use crate::runtime::{MemoryManager, MemoryPoolKind, MemoryReservation};
use crate::storage::{generation_ns, StorageClient};
use serde::de::{IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::io::Read;
use std::sync::Arc;

#[derive(Deserialize)]
struct Layout {
    #[serde(deserialize_with = "count_ops")]
    ops: usize,
}

fn count_ops<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<usize, D::Error> {
    struct Count;
    impl<'de> Visitor<'de> for Count {
        type Value = usize;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("WAL operations")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<usize, A::Error> {
            let mut n = 0;
            while seq.next_element::<IgnoredAny>()?.is_some() {
                n += 1;
            }
            Ok(n)
        }
    }
    d.deserialize_seq(Count)
}

// Do not decode through #[serde(flatten)] here. It would first stage the
// entire batch as untyped content, including every dimension of every vector.
#[derive(Deserialize)]
struct Frame {
    seq: u64,
    written_at_ms: i64,
    ops: Vec<WalOp>,
    generation: Option<String>,
    #[serde(rename = "append_id")]
    _append_id: Option<String>,
}

fn decode(
    bytes: &[u8],
    generation: Option<&str>,
    memory: &Arc<MemoryManager>,
) -> Result<(WalBatch, u32, MemoryReservation)> {
    let (payload, compressed, crc) = checked_payload(bytes)?;
    let mut plaintext = Vec::new();
    let mut held = memory.try_reserve(MemoryPoolKind::CompactionSpill, 0)?;
    let raw = if compressed {
        let mut input = zstd::stream::read::Decoder::new(payload)?;
        let mut window = [0u8; 8192];
        loop {
            let n = input.read(&mut window)?;
            if n == 0 {
                break;
            }
            let end = plaintext.len() + n;
            if end > plaintext.capacity() {
                let target = end.max(plaintext.capacity().saturating_mul(2));
                held.resize(target as u64)?;
                plaintext.reserve_exact(target - plaintext.len());
            }
            plaintext.extend_from_slice(&window[..n]);
        }
        plaintext.as_slice()
    } else {
        payload
    };
    let invalid = |e| KallimaError::CorruptArtifact(format!("corrupt WAL JSON: {e}"));
    let layout: Layout = serde_json::from_slice(raw).map_err(invalid)?;
    // serde_json has no size hint for arrays. Vec<WalOp> grows geometrically.
    // Reserve the array and decoded variable fields before materializing them.
    let slots = layout.ops.next_power_of_two().max(4) * size_of::<WalOp>();
    let decoded = memory.try_reserve(
        MemoryPoolKind::CompactionSpill,
        (slots as u64).saturating_add((raw.len() as u64).saturating_mul(2)),
    )?;
    let frame: Frame = serde_json::from_slice(raw).map_err(invalid)?;
    if frame.generation.as_deref() != generation {
        return Err(KallimaError::PreconditionFailed(format!(
            "WAL {} belongs to a different namespace generation",
            frame.seq
        )));
    }
    let batch = WalBatch {
        seq: frame.seq,
        written_at_ms: frame.written_at_ms,
        ops: frame.ops,
    };
    Ok((batch, crc, decoded))
}

pub(crate) async fn read(
    store: &StorageClient,
    ns: &str,
    seq: u64,
    generation: Option<&str>,
    memory: &Arc<MemoryManager>,
) -> Result<Option<(WalBatch, u32, MemoryReservation)>> {
    let key = store.wal_key(&generation_ns(ns, generation), seq);
    let Some(bytes) = store.get_bytes(&key).await? else {
        return Ok(None);
    };
    let (batch, crc, held) = decode(&bytes, generation, memory)?;
    if batch.seq != seq {
        return Err(KallimaError::CorruptArtifact(format!(
            "WAL {} does not match key {seq} for {ns}",
            batch.seq
        )));
    }
    Ok(Some((batch, crc, held)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::wal::encode_for_generation;
    use crate::types::Document;

    fn frame(ops: Vec<WalOp>) -> Result<(bytes::Bytes, u32)> {
        encode_for_generation(
            &WalBatch {
                seq: 7,
                written_at_ms: 8,
                ops,
            },
            Some("g"),
        )
    }

    #[test]
    fn compressed_replay_limits_plaintext_and_releases_after_errors() -> Result<()> {
        let (bytes, crc) = frame(vec![WalOp::Upsert {
            document: Document {
                id: "item".into(),
                text: Some("abcdefgh".repeat(16 << 10)),
                vector: Some(vec![0.125; 512]),
                ..Default::default()
            },
        }])?;
        let small = MemoryManager::new(32 << 10);
        assert!(bytes.len() < 4096);
        assert!(matches!(
            decode(&bytes, Some("g"), &small),
            Err(KallimaError::ResourceExhausted {
                pool: "compaction_spill",
                ..
            })
        ));
        assert_eq!(small.used_bytes(), 0);
        let large = MemoryManager::new(1 << 20);
        assert!(matches!(
            decode(&bytes, Some("other"), &large),
            Err(KallimaError::PreconditionFailed(_))
        ));
        assert_eq!(large.used_bytes(), 0);
        let (batch, checksum, held) = decode(&bytes, Some("g"), &large)?;
        assert_eq!(crc, checksum);
        assert_eq!(batch.seq, 7);
        assert_eq!(batch.ops.len(), 1);
        assert_eq!(large.used_bytes(), held.bytes());
        drop(held);
        assert_eq!(large.used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn compact_delete_frames_are_charged_for_operation_slots_before_decoding() -> Result<()> {
        let (bytes, _) = frame(vec![WalOp::Delete { id: "tiny".into() }; 256])?;
        let mem = MemoryManager::new(32 << 10);
        assert!(matches!(
            decode(&bytes, Some("g"), &mem),
            Err(KallimaError::ResourceExhausted {
                pool: "compaction_spill",
                ..
            })
        ));
        assert_eq!(mem.used_bytes(), 0);
        let (bytes, _) = frame(vec![WalOp::Delete { id: "tiny".into() }])?;
        assert!(!checked_payload(&bytes)?.1);
        let (batch, _, _held) = decode(&bytes, Some("g"), &mem)?;
        assert!(matches!(&batch.ops[..],[WalOp::Delete{id}] if id=="tiny"));
        Ok(())
    }
}
