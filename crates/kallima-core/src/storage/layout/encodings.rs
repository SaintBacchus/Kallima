//! Pluggable physical encodings, `EncodingRegistry`, and Vortex/BtrBlocks-inspired
//! adaptive sampling encoder selection for `KCOL v2`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{format_did_you_mean, KallimaError, Result};

pub const ENCODING_PLAIN_V1: &str = "plain-v1";
pub const ENCODING_BITPACKED_V1: &str = "bitpacked-v1";
pub const ENCODING_DELTA_BITPACKED_V1: &str = "delta-bitpacked-v1";
pub const ENCODING_ZSTD_V1: &str = "zstd-v1";
pub const ENCODING_RAW_V1: &str = "raw-v1";

/// Pluggable physical byte-buffer codec registered in [`EncodingRegistry`].
pub trait EncodingCodec: Send + Sync {
    fn id(&self) -> &'static str;
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>>;
    fn decode_bytes(&self, encoded: &[u8], expected_raw_len: usize) -> Result<Vec<u8>>;
}

struct PlainCodec;
impl EncodingCodec for PlainCodec {
    fn id(&self) -> &'static str {
        ENCODING_PLAIN_V1
    }
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        Ok(raw.to_vec())
    }
    fn decode_bytes(&self, encoded: &[u8], _expected_raw_len: usize) -> Result<Vec<u8>> {
        Ok(encoded.to_vec())
    }
}

struct RawCodec;
impl EncodingCodec for RawCodec {
    fn id(&self) -> &'static str {
        ENCODING_RAW_V1
    }
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        Ok(raw.to_vec())
    }
    fn decode_bytes(&self, encoded: &[u8], _expected_raw_len: usize) -> Result<Vec<u8>> {
        Ok(encoded.to_vec())
    }
}

struct ZstdCodec;
impl EncodingCodec for ZstdCodec {
    fn id(&self) -> &'static str {
        ENCODING_ZSTD_V1
    }
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        zstd::bulk::compress(raw, 3)
            .map_err(|e| KallimaError::Serialization(format!("kcol v2 zstd compress failed: {e}")))
    }
    fn decode_bytes(&self, encoded: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
        let cap = expected_raw_len.max(64);
        zstd::bulk::decompress(encoded, cap).map_err(|e| {
            KallimaError::CorruptArtifact(format!("kcol v2 zstd decompress failed: {e}"))
        })
    }
}

/// BitPacked integer codec wrapper (stores raw bytes as bit-packed u64 words when used as a generic codec;
/// direct typed integer chunks use [`encode_bitpacked_u64`] / [`decode_bitpacked_u64`]).
struct BitPackedCodec;
impl EncodingCodec for BitPackedCodec {
    fn id(&self) -> &'static str {
        ENCODING_BITPACKED_V1
    }
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        if !raw.len().is_multiple_of(8) {
            return Ok(raw.to_vec());
        }
        let vals: Vec<u64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        Ok(encode_bitpacked_u64(&vals))
    }
    fn decode_bytes(&self, encoded: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
        if !expected_raw_len.is_multiple_of(8) {
            return Ok(encoded.to_vec());
        }
        let vals = decode_bitpacked_u64(encoded)?;
        let mut out = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }
}

/// Delta+BitPacked signed i64 codec wrapper.
struct DeltaBitPackedCodec;
impl EncodingCodec for DeltaBitPackedCodec {
    fn id(&self) -> &'static str {
        ENCODING_DELTA_BITPACKED_V1
    }
    fn encode_bytes(&self, raw: &[u8]) -> Result<Vec<u8>> {
        if !raw.len().is_multiple_of(8) {
            return Ok(raw.to_vec());
        }
        let vals: Vec<i64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        Ok(encode_delta_bitpacked_i64(&vals))
    }
    fn decode_bytes(&self, encoded: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
        if !expected_raw_len.is_multiple_of(8) {
            return Ok(encoded.to_vec());
        }
        let vals = decode_delta_bitpacked_i64(encoded)?;
        let mut out = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }
}

/// Extensible runtime registry of `KCOL v2` physical encodings.
#[derive(Clone, Default)]
pub struct EncodingRegistry {
    codecs: HashMap<String, Arc<dyn EncodingCodec>>,
}

impl EncodingRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(PlainCodec));
        reg.register(Arc::new(RawCodec));
        reg.register(Arc::new(ZstdCodec));
        reg.register(Arc::new(BitPackedCodec));
        reg.register(Arc::new(DeltaBitPackedCodec));
        reg
    }

    pub fn register(&mut self, codec: Arc<dyn EncodingCodec>) {
        self.codecs.insert(codec.id().to_string(), codec);
    }

    pub fn get(&self, id: &str) -> Result<Arc<dyn EncodingCodec>> {
        self.codecs.get(id).cloned().ok_or_else(|| {
            let hint = format_did_you_mean(id, self.codecs.keys().map(String::as_str));
            KallimaError::UnsupportedEngine(format!("kcol v2 encoding '{id}'{hint}"))
        })
    }

    pub fn contains(&self, id: &str) -> bool {
        self.codecs.contains_key(id)
    }

    pub fn ids(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.codecs.keys().map(String::as_str).collect();
        out.sort_unstable();
        out
    }
}

#[inline]
pub fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
pub fn zigzag_decode_i64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

#[inline]
fn bits_needed(max_val: u64) -> u8 {
    if max_val == 0 {
        0
    } else {
        (64 - max_val.leading_zeros()) as u8
    }
}

/// Bit-packs `values: &[u64]` into `[count: u32][bit_width: u8][packed_bits...]`.
pub fn encode_bitpacked_u64(values: &[u64]) -> Vec<u8> {
    let max_v = values.iter().copied().max().unwrap_or(0);
    let bw = bits_needed(max_v);
    let total_bits = values.len().saturating_mul(bw as usize);
    let payload_bytes = total_bits.div_ceil(8);
    let mut out = Vec::with_capacity(5 + payload_bytes);
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    out.push(bw);
    if bw == 0 || values.is_empty() {
        return out;
    }
    let mut acc: u128 = 0;
    let mut acc_bits: u32 = 0;
    let bw_u32 = u32::from(bw);
    for &v in values {
        acc |= u128::from(v) << acc_bits;
        acc_bits += bw_u32;
        while acc_bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
    out
}

/// Decodes a bit-packed `u64` buffer created by [`encode_bitpacked_u64`].
pub fn decode_bitpacked_u64(encoded: &[u8]) -> Result<Vec<u64>> {
    if encoded.len() < 5 {
        return Err(KallimaError::CorruptArtifact(
            "truncated bitpacked header".into(),
        ));
    }
    let count = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
    let bw = encoded[4];
    if bw > 64 {
        return Err(KallimaError::CorruptArtifact(format!(
            "invalid bitpacked width {bw}"
        )));
    }
    if bw == 0 {
        return Ok(vec![0u64; count]);
    }
    let need_bytes = count.saturating_mul(bw as usize).div_ceil(8);
    if encoded.len() < 5 + need_bytes {
        return Err(KallimaError::CorruptArtifact(
            "truncated bitpacked payload".into(),
        ));
    }
    let mask: u128 = if bw == 64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << bw) - 1
    };
    let bw_u32 = u32::from(bw);
    let mut out = Vec::with_capacity(count);
    let mut acc: u128 = 0;
    let mut acc_bits: u32 = 0;
    let mut pos = 5usize;
    for _ in 0..count {
        while acc_bits < bw_u32 {
            let b = encoded.get(pos).copied().unwrap_or(0);
            pos += 1;
            acc |= u128::from(b) << acc_bits;
            acc_bits += 8;
        }
        out.push((acc & mask) as u64);
        acc >>= bw_u32;
        acc_bits -= bw_u32;
    }
    Ok(out)
}

/// Encodes `values: &[i64]` using Frame-of-Reference + ZigZag Delta + BitPacking.
/// Layout: `[count: u32][first: i64][bitpacked zigzag deltas...]`.
pub fn encode_delta_bitpacked_i64(values: &[i64]) -> Vec<u8> {
    if values.is_empty() {
        return 0u32.to_le_bytes().to_vec();
    }
    let first = values[0];
    let mut deltas = Vec::with_capacity(values.len().saturating_sub(1));
    let mut prev = first;
    for &v in &values[1..] {
        let d = v.wrapping_sub(prev);
        deltas.push(zigzag_encode_i64(d));
        prev = v;
    }
    let packed = encode_bitpacked_u64(&deltas);
    let mut out = Vec::with_capacity(12 + packed.len());
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    out.extend_from_slice(&first.to_le_bytes());
    out.extend_from_slice(&packed);
    out
}

/// Decodes a delta+bitpacked `i64` buffer created by [`encode_delta_bitpacked_i64`].
pub fn decode_delta_bitpacked_i64(encoded: &[u8]) -> Result<Vec<i64>> {
    if encoded.len() < 4 {
        return Err(KallimaError::CorruptArtifact(
            "truncated delta-bitpacked header".into(),
        ));
    }
    let count = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    if encoded.len() < 12 {
        return Err(KallimaError::CorruptArtifact(
            "truncated delta-bitpacked base".into(),
        ));
    }
    let first = i64::from_le_bytes([
        encoded[4],
        encoded[5],
        encoded[6],
        encoded[7],
        encoded[8],
        encoded[9],
        encoded[10],
        encoded[11],
    ]);
    let deltas = decode_bitpacked_u64(&encoded[12..])?;
    if deltas.len() + 1 != count {
        return Err(KallimaError::CorruptArtifact(format!(
            "delta-bitpacked count mismatch: header={count}, deltas={}",
            deltas.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    out.push(first);
    let mut cur = first;
    for zz in deltas {
        cur = cur.wrapping_add(zigzag_decode_i64(zz));
        out.push(cur);
    }
    Ok(out)
}

/// Encodes `values: &[i64]` using ZigZag + BitPacking (ideal for small bounded signed integers).
pub fn encode_zigzag_bitpacked_i64(values: &[i64]) -> Vec<u8> {
    let zz: Vec<u64> = values.iter().map(|&v| zigzag_encode_i64(v)).collect();
    encode_bitpacked_u64(&zz)
}

/// Decodes a ZigZag+BitPacked `i64` buffer created by [`encode_zigzag_bitpacked_i64`].
pub fn decode_zigzag_bitpacked_i64(encoded: &[u8]) -> Result<Vec<i64>> {
    let zz = decode_bitpacked_u64(encoded)?;
    Ok(zz.into_iter().map(zigzag_decode_i64).collect())
}

/// Vortex/BtrBlocks-inspired **1% adaptive sampling** encoding selector for `i64` / `Date32` / `Timestamp` chunks.
/// Samples up to 512 elements (min 32 when available) and picks the smallest compressed encoding
/// among `plain-v1`, `bitpacked-v1`, `delta-bitpacked-v1`, and `zstd-v1` (with 12% hysteresis favoring `plain-v1`).
pub fn select_best_i64_encoding(values: &[i64]) -> &'static str {
    if values.len() < 16 {
        return ENCODING_PLAIN_V1;
    }
    let sample_len = (values.len() / 100).clamp(32, 512).min(values.len());
    // Take a contiguous window for delta locality (stride breaks monotonic deltas!).
    let sample = &values[..sample_len];
    let plain_len = sample.len() * 8;
    let bp_len = encode_zigzag_bitpacked_i64(sample).len();
    let delta_len = encode_delta_bitpacked_i64(sample).len();

    let mut plain_bytes = Vec::with_capacity(plain_len);
    for &v in sample {
        plain_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let zstd_len = zstd::bulk::compress(&plain_bytes, 1)
        .map(|b| b.len())
        .unwrap_or(usize::MAX);

    let mut best_id = ENCODING_PLAIN_V1;
    let mut best_len = (plain_len * 88) / 100; // 12% hysteresis threshold
    for (id, sz) in [
        (ENCODING_DELTA_BITPACKED_V1, delta_len),
        (ENCODING_BITPACKED_V1, bp_len),
        (ENCODING_ZSTD_V1, zstd_len),
    ] {
        if sz < best_len {
            best_len = sz;
            best_id = id;
        }
    }
    best_id
}

/// Adaptive sampling encoding selector for arbitrary byte payloads (`Utf8`, `Binary`, `Struct`, `Decimal`).
pub fn select_best_bytes_encoding(raw: &[u8]) -> &'static str {
    if raw.len() < 128 {
        return ENCODING_PLAIN_V1;
    }
    let sample_len = (raw.len() / 10).clamp(256, 8192).min(raw.len());
    let sample = &raw[..sample_len];
    if let Ok(compressed) = zstd::bulk::compress(sample, 1) {
        if compressed.len() * 100 < sample.len() * 88 {
            return ENCODING_ZSTD_V1;
        }
    }
    ENCODING_PLAIN_V1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitpacked_and_delta_bitpacked_roundtrip_and_adaptive_selection() {
        let small_u64: Vec<u64> = (0..1024).map(|i| (i % 15) as u64).collect();
        let enc = encode_bitpacked_u64(&small_u64);
        assert!(enc.len() < small_u64.len()); // 4 bits per value!
        assert_eq!(decode_bitpacked_u64(&enc).unwrap(), small_u64);

        let monotonic_ts: Vec<i64> = (0..1024).map(|i| 1_700_000_000_000 + i * 1000).collect();
        let d_enc = encode_delta_bitpacked_i64(&monotonic_ts);
        assert!(d_enc.len() < monotonic_ts.len() * 2);
        assert_eq!(decode_delta_bitpacked_i64(&d_enc).unwrap(), monotonic_ts);
        assert_eq!(
            select_best_i64_encoding(&monotonic_ts),
            ENCODING_DELTA_BITPACKED_V1
        );

        let small_signed: Vec<i64> = (0..1024).map(|i| (i % 7) - 3).collect();
        let best_small = select_best_i64_encoding(&small_signed);
        assert!(matches!(
            best_small,
            ENCODING_BITPACKED_V1 | ENCODING_DELTA_BITPACKED_V1 | ENCODING_ZSTD_V1
        ));

        let reg = EncodingRegistry::with_defaults();
        let err = reg.get("bitpakced-v1").err().unwrap();
        assert_eq!(err.code(), "KLM-1003");
        assert!(err.to_string().contains("Did you mean 'bitpacked-v1'?"));
    }
}
