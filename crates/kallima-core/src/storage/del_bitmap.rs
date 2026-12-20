use std::collections::BTreeMap;

use bytes::Bytes;

use crate::error::{KallimaError, Result};

pub const DEL_BITMAP_MAGIC: &[u8; 4] = b"KDEL";
const DEL_BITMAP_VERSION: u16 = 1;
const CONTAINER_ARRAY: u8 = 0;
const CONTAINER_BITSET: u8 = 1;
/// Same promotion threshold as RoaringBitmap: > 4096 u16 entries (8 KiB) promotes to an 8 KiB bitset.
const ARRAY_MAX_LEN: usize = 4096;
const BITSET_WORDS: usize = 1024; // 1024 * 64 = 65536 bits = 8192 bytes

#[derive(Debug, Clone, PartialEq, Eq)]
enum Container {
    /// Sorted, deduplicated low-16-bit offsets (`len <= 4096`).
    Array(Vec<u16>),
    /// Dense 65,536-bit chunk (`8 KiB`) with cached cardinality.
    Bitset {
        words: Box<[u64; BITSET_WORDS]>,
        len: usize,
    },
}

impl Container {
    #[inline]
    fn contains(&self, lo: u16) -> bool {
        match self {
            Container::Array(v) => v.binary_search(&lo).is_ok(),
            Container::Bitset { words, .. } => {
                let idx = (lo as usize) >> 6;
                let bit = (lo as usize) & 63;
                (words[idx] & (1u64 << bit)) != 0
            }
        }
    }

    /// Inserts `lo`, returning `true` if newly added.
    fn insert(&mut self, lo: u16) -> bool {
        match self {
            Container::Array(v) => match v.binary_search(&lo) {
                Ok(_) => false,
                Err(pos) => {
                    if v.len() < ARRAY_MAX_LEN {
                        v.insert(pos, lo);
                    } else {
                        let mut words = Box::new([0u64; BITSET_WORDS]);
                        for &existing in v.iter() {
                            words[(existing as usize) >> 6] |= 1u64 << ((existing as usize) & 63);
                        }
                        words[(lo as usize) >> 6] |= 1u64 << ((lo as usize) & 63);
                        let new_len = v.len() + 1;
                        *self = Container::Bitset {
                            words,
                            len: new_len,
                        };
                    }
                    true
                }
            },
            Container::Bitset { words, len } => {
                let idx = (lo as usize) >> 6;
                let mask = 1u64 << ((lo as usize) & 63);
                if (words[idx] & mask) != 0 {
                    false
                } else {
                    words[idx] |= mask;
                    *len += 1;
                    true
                }
            }
        }
    }
}

/// Roaring-style 2-level sparse/dense deletion bitmap over 32-bit segment row indices (`doc_idx`).
/// Persisted as immutable `ns/{ns}/segments/{seg_id}.{del_gen:06}.del` objects (`KDEL` + CRC32).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeletionBitmap {
    containers: BTreeMap<u16, Container>,
    cardinality: usize,
}

impl DeletionBitmap {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cardinality
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cardinality == 0
    }

    #[inline]
    pub fn contains(&self, doc_idx: u32) -> bool {
        if self.cardinality == 0 {
            return false;
        }
        let hi = (doc_idx >> 16) as u16;
        let lo = (doc_idx & 0xFFFF) as u16;
        self.containers.get(&hi).is_some_and(|c| c.contains(lo))
    }

    /// Marks `doc_idx` as deleted, returning `true` if it was not already marked.
    pub fn insert(&mut self, doc_idx: u32) -> bool {
        let hi = (doc_idx >> 16) as u16;
        let lo = (doc_idx & 0xFFFF) as u16;
        let added = self
            .containers
            .entry(hi)
            .or_insert_with(|| Container::Array(Vec::new()))
            .insert(lo);
        if added {
            self.cardinality += 1;
        }
        added
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.containers.iter().flat_map(|(&hi, c)| {
            let base = (hi as u32) << 16;
            let lows: Vec<u32> = match c {
                Container::Array(v) => v.iter().map(|&lo| base | (lo as u32)).collect(),
                Container::Bitset { words, len } => {
                    let mut out = Vec::with_capacity(*len);
                    for (w_idx, &word) in words.iter().enumerate() {
                        let mut w = word;
                        while w != 0 {
                            let tz = w.trailing_zeros();
                            let lo = ((w_idx << 6) as u32) + tz;
                            out.push(base | lo);
                            w &= w - 1;
                        }
                    }
                    out
                }
            };
            lows.into_iter()
        })
    }

    /// Encodes into `KDEL` binary format with trailing CRC32 checksum.
    pub fn encode(&self) -> Bytes {
        let mut buf = Vec::with_capacity(32 + self.containers.len() * 16);
        buf.extend_from_slice(DEL_BITMAP_MAGIC);
        buf.extend_from_slice(&DEL_BITMAP_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        buf.extend_from_slice(&(self.cardinality as u32).to_le_bytes());
        buf.extend_from_slice(&(self.containers.len() as u32).to_le_bytes());

        for (&hi, container) in &self.containers {
            buf.extend_from_slice(&hi.to_le_bytes());
            match container {
                Container::Array(v) => {
                    buf.push(CONTAINER_ARRAY);
                    buf.extend_from_slice(&(v.len() as u16).to_le_bytes());
                    for &lo in v {
                        buf.extend_from_slice(&lo.to_le_bytes());
                    }
                }
                Container::Bitset { words, len } => {
                    buf.push(CONTAINER_BITSET);
                    // Store `len - 1` in u16 so full 65536 fits in 16 bits (`0..=65535`).
                    let encoded_len = (*len).saturating_sub(1) as u16;
                    buf.extend_from_slice(&encoded_len.to_le_bytes());
                    for &w in words.iter() {
                        buf.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }

        let crc = crc32fast::hash(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Bytes::from(buf)
    }

    /// Decodes and validates a `KDEL` binary buffer (bounds, monotonicity, cardinality, and CRC32).
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 20 || &bytes[0..4] != DEL_BITMAP_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid KDEL deletion bitmap header or magic".into(),
            ));
        }
        let body = &bytes[..bytes.len() - 4];
        let expected_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        let actual_crc = crc32fast::hash(body);
        if actual_crc != expected_crc {
            return Err(KallimaError::CorruptArtifact(format!(
                "KDEL deletion bitmap crc32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            )));
        }

        let version = u16::from_le_bytes([body[4], body[5]]);
        if version != DEL_BITMAP_VERSION {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported KDEL version {version}"
            )));
        }

        let declared_card = u32::from_le_bytes([body[8], body[9], body[10], body[11]]) as usize;
        let num_containers = u32::from_le_bytes([body[12], body[13], body[14], body[15]]) as usize;

        let mut pos = 16usize;
        let mut containers = BTreeMap::new();
        let mut total_card = 0usize;
        let mut prev_hi: Option<u16> = None;

        for _ in 0..num_containers {
            if pos + 5 > body.len() {
                return Err(KallimaError::CorruptArtifact(
                    "truncated KDEL container header".into(),
                ));
            }
            let hi = u16::from_le_bytes([body[pos], body[pos + 1]]);
            if let Some(p) = prev_hi {
                if hi <= p {
                    return Err(KallimaError::CorruptArtifact(
                        "non-monotonic KDEL container keys".into(),
                    ));
                }
            }
            prev_hi = Some(hi);

            let kind = body[pos + 2];
            let raw_len = u16::from_le_bytes([body[pos + 3], body[pos + 4]]) as usize;
            pos += 5;

            match kind {
                CONTAINER_ARRAY => {
                    let byte_len = raw_len * 2;
                    if raw_len == 0 || raw_len > ARRAY_MAX_LEN || pos + byte_len > body.len() {
                        return Err(KallimaError::CorruptArtifact(
                            "invalid or truncated KDEL array container".into(),
                        ));
                    }
                    let mut arr = Vec::with_capacity(raw_len);
                    let mut prev_lo: Option<u16> = None;
                    for i in 0..raw_len {
                        let o = pos + i * 2;
                        let lo = u16::from_le_bytes([body[o], body[o + 1]]);
                        if let Some(pl) = prev_lo {
                            if lo <= pl {
                                return Err(KallimaError::CorruptArtifact(
                                    "unsorted values in KDEL array container".into(),
                                ));
                            }
                        }
                        prev_lo = Some(lo);
                        arr.push(lo);
                    }
                    pos += byte_len;
                    total_card += arr.len();
                    containers.insert(hi, Container::Array(arr));
                }
                CONTAINER_BITSET => {
                    let byte_len = BITSET_WORDS * 8;
                    if pos + byte_len > body.len() {
                        return Err(KallimaError::CorruptArtifact(
                            "truncated KDEL bitset container".into(),
                        ));
                    }
                    let mut words = Box::new([0u64; BITSET_WORDS]);
                    let mut pop = 0usize;
                    for i in 0..BITSET_WORDS {
                        let o = pos + i * 8;
                        let w = u64::from_le_bytes([
                            body[o],
                            body[o + 1],
                            body[o + 2],
                            body[o + 3],
                            body[o + 4],
                            body[o + 5],
                            body[o + 6],
                            body[o + 7],
                        ]);
                        pop += w.count_ones() as usize;
                        words[i] = w;
                    }
                    let expected_pop = raw_len + 1;
                    if pop != expected_pop {
                        return Err(KallimaError::CorruptArtifact(format!(
                            "KDEL bitset popcount mismatch: header {expected_pop}, actual {pop}"
                        )));
                    }
                    pos += byte_len;
                    total_card += pop;
                    containers.insert(hi, Container::Bitset { words, len: pop });
                }
                other => {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "unknown KDEL container type {other}"
                    )));
                }
            }
        }

        if pos != body.len() || total_card != declared_card {
            return Err(KallimaError::CorruptArtifact(
                "KDEL trailing bytes or cardinality mismatch".into(),
            ));
        }

        Ok(Self {
            containers,
            cardinality: total_card,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deletion_bitmap_sparse_dense_promotion_roundtrip_and_crc() {
        let mut bm = DeletionBitmap::new();
        assert!(bm.is_empty());
        assert!(!bm.contains(42));

        // Sparse chunk 0 & chunk 3
        for x in [0u32, 7, 42, 4095, (3 << 16) + 19] {
            assert!(bm.insert(x));
            assert!(!bm.insert(x)); // idempotent
        }
        assert_eq!(bm.len(), 5);

        // Dense chunk 1: insert 5000 items (> 4096) to trigger Array -> Bitset promotion!
        for i in 0..5000u32 {
            assert!(bm.insert((1 << 16) + i * 3 % 65536));
        }

        let raw = bm.encode();
        let decoded = DeletionBitmap::decode(&raw).unwrap();
        assert_eq!(decoded, bm);
        let items_a: Vec<u32> = bm.iter().collect();
        let items_b: Vec<u32> = decoded.iter().collect();
        assert_eq!(items_a, items_b);

        // Flip 1 bit -> must return CorruptArtifact without panicking!
        let mut corrupted = raw.to_vec();
        corrupted[10] ^= 0x01;
        assert!(matches!(
            DeletionBitmap::decode(&corrupted),
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
}
