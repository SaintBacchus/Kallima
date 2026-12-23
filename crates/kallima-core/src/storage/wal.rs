use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::{KallimaError, Result};
use crate::storage::StorageClient;
use crate::types::{Document, EdgeRecord, PatchDoc};

const WAL_MAGIC: &[u8; 4] = b"KWAL";
const WAL_VERSION: u16 = 1;
const FLAG_ZSTD: u16 = 1;
const HEADER_LEN: usize = 16;

/// Associative & commutative checksum (inspired by Chroma wal3 `Setsum`).
/// Allows order-independent verification that compaction & GC never drop an uncompacted WAL.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Setsum(pub [u64; 2]);

impl Setsum {
    pub fn from_wal(seq: u64, op_count: usize, crc32: u32) -> Self {
        let h0 = splitmix64(seq ^ ((op_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let h1 = splitmix64(((crc32 as u64) << 32) ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        Self([h0, h1])
    }

    pub fn insert(&mut self, other: Setsum) {
        self.0[0] = self.0[0].wrapping_add(other.0[0]);
        self.0[1] = self.0[1].wrapping_add(other.0[1]);
    }

    pub fn remove(&mut self, other: Setsum) {
        self.0[0] = self.0[0].wrapping_sub(other.0[0]);
        self.0[1] = self.0[1].wrapping_sub(other.0[1]);
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WalOp {
    Upsert {
        document: Document,
    },
    Patch {
        patch: PatchDoc,
    },
    Delete {
        id: String,
    },
    /// Atomic bi-temporal supersession: invalidates `old_id` (`valid_until_ms = effective_at_ms`,
    /// `superseded_by = new_document.id`, preserving its vector for `AtMs` recall) and inserts
    /// `new_document` in a single Conditional Put WAL object.
    Supersede {
        old_id: String,
        new_document: Document,
        effective_at_ms: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        idempotency_key: Option<String>,
    },
    /// Opportunistically flushed ACT-R access reinforcement deltas `(doc_id, delta_count, last_accessed_at_ms)`.
    /// Piggybacked on subsequent writes or compactions; NEVER written on read hot paths.
    RecordAccess {
        entries: Vec<(String, u64, i64)>,
    },
    /// Upserts directed bi-temporal knowledge-graph edges into `edges.kcol` (accounted in `DeltaOverlay`).
    UpsertEdges {
        edges: Vec<EdgeRecord>,
    },
    /// Deletes knowledge-graph edges by edge ID (tombstoned across LSM tiers until `compact_full`).
    DeleteEdges {
        edge_ids: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalBatch {
    pub seq: u64,
    pub written_at_ms: i64,
    pub ops: Vec<WalOp>,
}

/// Encodes a `WalBatch` into the framed `KWAL` binary format with CRC32 checksum.
pub fn encode_wal_batch(batch: &WalBatch) -> Result<(Bytes, u32)> {
    encode_for_generation(batch, None)
}

// An old, delayed PUT must not inject data into a freshly recreated namespace. The
// additional field lives inside the CRC-protected payload and is absent on legacy WALs.
#[derive(Serialize, Deserialize)]
struct StoredWal<T> {
    #[serde(flatten)]
    batch: T,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generation: Option<String>,
}

pub(crate) fn encode_for_generation(
    batch: &WalBatch,
    generation: Option<&str>,
) -> Result<(Bytes, u32)> {
    let raw = serde_json::to_vec(&StoredWal {
        batch,
        generation: generation.map(str::to_owned),
    })
    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
    let (flags, payload) = if raw.len() >= 256 {
        let compressed = zstd::bulk::compress(&raw, 3)?;
        if compressed.len() < raw.len() {
            (FLAG_ZSTD, compressed)
        } else {
            (0u16, raw)
        }
    } else {
        (0u16, raw)
    };

    let crc = crc32fast::hash(&payload);
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(WAL_MAGIC);
    out.extend_from_slice(&WAL_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok((Bytes::from(out), crc))
}

/// Decodes and CRC-verifies a `KWAL` binary frame.
pub fn decode_wal_batch(bytes: &[u8]) -> Result<(WalBatch, u32)> {
    decode_stored_wal(bytes).map(|(wal, crc)| (wal.batch, crc))
}

pub(crate) fn decode_for_generation(
    bytes: &[u8],
    generation: Option<&str>,
) -> Result<(WalBatch, u32)> {
    let (wal, crc) = decode_stored_wal(bytes)?;
    if wal.generation.as_deref() != generation {
        return Err(KallimaError::PreconditionFailed(format!(
            "WAL {} belongs to a different namespace generation",
            wal.batch.seq
        )));
    }
    Ok((wal.batch, crc))
}

fn decode_stored_wal(bytes: &[u8]) -> Result<(StoredWal<WalBatch>, u32)> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != WAL_MAGIC {
        return Err(KallimaError::CorruptArtifact(
            "invalid KWAL magic or size".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != WAL_VERSION {
        return Err(KallimaError::CorruptArtifact(format!(
            "unsupported KWAL version {version}"
        )));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

    if HEADER_LEN + payload_len != bytes.len() {
        return Err(KallimaError::CorruptArtifact(
            "KWAL payload length mismatch".into(),
        ));
    }
    let payload = &bytes[HEADER_LEN..];
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != expected_crc {
        return Err(KallimaError::CorruptArtifact(format!(
            "KWAL crc32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
        )));
    }

    let raw = if (flags & FLAG_ZSTD) != 0 {
        zstd::stream::decode_all(payload)?
    } else {
        payload.to_vec()
    };

    let batch: StoredWal<WalBatch> = serde_json::from_slice(&raw)
        .map_err(|e| KallimaError::CorruptArtifact(format!("corrupt WAL JSON: {e}")))?;
    Ok((batch, actual_crc))
}

/// Writes an immutable WAL object using `PutMode::Create` (`If-None-Match: *`).
/// Returns `(encoded_bytes_len, crc32)` on success, or `KallimaError::AlreadyExists` on OCC conflict.
pub async fn append_wal_conditional(
    store: &StorageClient,
    ns: &str,
    batch: &WalBatch,
) -> Result<(usize, u32)> {
    let listing = store.inspect_namespace(ns).await?;
    if listing.has_tombstone {
        return Err(KallimaError::NamespaceDeleted(ns.to_owned()));
    }
    append_for_generation(store, ns, batch, listing.generation.as_deref()).await
}

pub(crate) async fn append_for_generation(
    store: &StorageClient,
    ns: &str,
    batch: &WalBatch,
    generation: Option<&str>,
) -> Result<(usize, u32)> {
    let (data, crc) = encode_for_generation(batch, generation)?;
    let len = data.len();
    let key = store.wal_key(ns, batch.seq);
    let _ = store.put_create(&key, data).await?;
    Ok((len, crc))
}

/// Lists WAL sequence numbers strictly greater than `after_seq`, sorted ascending.
pub async fn list_wal_seqs_after(
    store: &StorageClient,
    ns: &str,
    after_seq: u64,
) -> Result<Vec<u64>> {
    let prefix = store.wal_prefix(ns);
    let keys = store.list_prefix(&prefix).await?;
    let mut seqs = Vec::new();
    for k in keys {
        if let Some(fname) = k.filename() {
            if let Some(stem) = fname.strip_suffix(".wal") {
                if let Ok(seq) = stem.parse::<u64>() {
                    if seq > after_seq {
                        seqs.push(seq);
                    }
                }
            }
        }
    }
    seqs.sort_unstable();
    Ok(seqs)
}

/// Reads and verifies a single WAL batch by sequence number.
pub async fn read_wal_batch(
    store: &StorageClient,
    ns: &str,
    seq: u64,
) -> Result<Option<(WalBatch, usize, u32)>> {
    let listing = store.inspect_namespace(ns).await?;
    read_for_generation(store, ns, seq, listing.generation.as_deref()).await
}

pub(crate) async fn read_for_generation(
    store: &StorageClient,
    ns: &str,
    seq: u64,
    generation: Option<&str>,
) -> Result<Option<(WalBatch, usize, u32)>> {
    let key = store.wal_key(ns, seq);
    let Some(bytes) = store.get_bytes(&key).await? else {
        return Ok(None);
    };
    let len = bytes.len();
    let (batch, crc) = decode_for_generation(&bytes, generation)?;
    if batch.seq != seq {
        return Err(KallimaError::CorruptArtifact(format!(
            "WAL {} does not match key {seq} for {ns}",
            batch.seq
        )));
    }
    Ok(Some((batch, len, crc)))
}
