//! Typed chunk encoding/decoding, per-block CRC32 verification, `ZoneSummary` computation,
//! and low-cardinality Dictionary + Inverted Bitmap builders for `KCOL v2`.

use std::collections::HashMap;

use crate::dtype::{
    f16_bits_to_f32, f32_to_f16_bits, DType, FloatWidth, IntWidth, ScalarValue, UIntWidth,
};
use crate::error::{KallimaError, Result};
use crate::storage::kcol::RowBitset;
use crate::storage::layout::encodings::{
    decode_bitpacked_u64, decode_delta_bitpacked_i64, decode_zigzag_bitpacked_i64,
    encode_bitpacked_u64, encode_delta_bitpacked_i64, encode_zigzag_bitpacked_i64,
    select_best_bytes_encoding, select_best_i64_encoding, EncodingRegistry, ENCODING_BITPACKED_V1,
    ENCODING_DELTA_BITPACKED_V1, ENCODING_PLAIN_V1, ENCODING_RAW_V1, ENCODING_ZSTD_V1,
};
use crate::storage::layout::tree::{ChunkSpanV2, ZoneSummary};

#[inline]
pub fn bit_bytes(n: usize) -> usize {
    n.div_ceil(8)
}

#[inline]
fn set_bit(buf: &mut [u8], idx: usize) {
    buf[idx >> 3] |= 1u8 << (idx & 7);
}

#[inline]
fn get_bit(buf: &[u8], idx: usize) -> bool {
    (buf[idx >> 3] & (1u8 << (idx & 7))) != 0
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    if off + 4 > buf.len() {
        return Err(KallimaError::CorruptArtifact(
            "kcol v2 unexpected EOF reading u32".into(),
        ));
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

#[inline]
fn read_i64_le(buf: &[u8], off: usize) -> Result<i64> {
    if off + 8 > buf.len() {
        return Err(KallimaError::CorruptArtifact(
            "kcol v2 unexpected EOF reading i64".into(),
        ));
    }
    Ok(i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    if off + 8 > buf.len() {
        return Err(KallimaError::CorruptArtifact(
            "kcol v2 unexpected EOF reading u64".into(),
        ));
    }
    Ok(u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ]))
}

/// Strictly verifies a chunk's CRC32 checksum before any decoding (Block Verify-on-Read).
pub fn verify_chunk_crc(span: &ChunkSpanV2, payload: &[u8], label: &str) -> Result<()> {
    if payload.len() != span.len as usize {
        return Err(KallimaError::CorruptArtifact(format!(
            "kcol v2 block '{label}' length mismatch: expected {}, got {}",
            span.len,
            payload.len()
        )));
    }
    let actual = crc32fast::hash(payload);
    if actual != span.crc32 {
        return Err(KallimaError::CorruptArtifact(format!(
            "kcol v2 block '{label}' CRC32 mismatch: expected {:#010x}, got {:#010x}",
            span.crc32, actual
        )));
    }
    Ok(())
}

/// Computes a [`ZoneSummary`] for a typed chunk slice so predicates can prune chunks with 0 IO.
pub fn compute_zone_summary(row_start: u32, values: &[ScalarValue]) -> ZoneSummary {
    let mut min_v: Option<ScalarValue> = None;
    let mut max_v: Option<ScalarValue> = None;
    let mut null_count = 0u32;
    let mut non_null_count = 0u32;
    let mut has_nan = false;

    for v in values {
        if v.is_null() {
            null_count += 1;
            continue;
        }
        non_null_count += 1;
        match v {
            ScalarValue::F32(f) if f.is_nan() => {
                has_nan = true;
                continue;
            }
            ScalarValue::F64(f) if f.is_nan() => {
                has_nan = true;
                continue;
            }
            ScalarValue::F16(b) if f16_bits_to_f32(*b).is_nan() => {
                has_nan = true;
                continue;
            }
            // Only keep compact scalar min/max for orderable scalar types (skip huge lists/structs/binaries).
            ScalarValue::List(_)
            | ScalarValue::FixedSizeList(_)
            | ScalarValue::Struct(_)
            | ScalarValue::Binary(_) => continue,
            _ => {}
        }
        if let Some(ref cur_min) = min_v {
            if v.partial_cmp_sql(cur_min).is_some_and(|o| o.is_lt()) {
                min_v = Some(v.clone());
            }
        } else {
            min_v = Some(v.clone());
        }
        if let Some(ref cur_max) = max_v {
            if v.partial_cmp_sql(cur_max).is_some_and(|o| o.is_gt()) {
                max_v = Some(v.clone());
            }
        } else {
            max_v = Some(v.clone());
        }
    }

    ZoneSummary {
        row_start,
        row_count: values.len() as u32,
        min: min_v,
        max: max_v,
        null_count,
        non_null_count,
        has_nan,
    }
}

/// Encodes one typed chunk using adaptive sampling encoding selection.
/// Returns `(encoding_id, encoded_bytes, raw_len)`.
pub fn encode_typed_chunk(
    dtype: &DType,
    values: &[ScalarValue],
    encodings: &EncodingRegistry,
) -> Result<(String, Vec<u8>, u32)> {
    let n = values.len();
    let vbytes = bit_bytes(n);
    let mut validity = vec![0u8; vbytes];
    for (i, v) in values.iter().enumerate() {
        if !v.is_null() {
            set_bit(&mut validity, i);
        }
    }

    match dtype {
        DType::Int { .. } | DType::Date32 | DType::Timestamp { .. } => {
            let mut ints = Vec::with_capacity(n);
            for v in values {
                ints.push(v.as_i64().unwrap_or(0));
            }
            let chosen = select_best_i64_encoding(&ints);
            let body = match chosen {
                ENCODING_DELTA_BITPACKED_V1 => encode_delta_bitpacked_i64(&ints),
                ENCODING_BITPACKED_V1 => encode_zigzag_bitpacked_i64(&ints),
                ENCODING_ZSTD_V1 => {
                    let mut raw = Vec::with_capacity(n * 8);
                    for v in &ints {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    encodings.get(ENCODING_ZSTD_V1)?.encode_bytes(&raw)?
                }
                _ => {
                    let mut raw = Vec::with_capacity(n * 8);
                    for v in &ints {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    raw
                }
            };
            let mut out = Vec::with_capacity(vbytes + body.len());
            out.extend_from_slice(&validity);
            out.extend_from_slice(&body);
            let raw_len = (vbytes + n * 8) as u32;
            Ok((chosen.to_string(), out, raw_len))
        }
        DType::UInt { .. } => {
            let mut uints = Vec::with_capacity(n);
            for v in values {
                let u = match v {
                    ScalarValue::U8(x) => u64::from(*x),
                    ScalarValue::U16(x) => u64::from(*x),
                    ScalarValue::U32(x) => u64::from(*x),
                    ScalarValue::U64(x) => *x,
                    other => other.as_i64().unwrap_or(0).max(0) as u64,
                };
                uints.push(u);
            }
            let bp = encode_bitpacked_u64(&uints);
            let plain_len = n * 8;
            let (chosen, body) = if n >= 16 && bp.len() * 100 < plain_len * 88 {
                (ENCODING_BITPACKED_V1, bp)
            } else {
                let mut raw = Vec::with_capacity(plain_len);
                for u in &uints {
                    raw.extend_from_slice(&u.to_le_bytes());
                }
                (ENCODING_PLAIN_V1, raw)
            };
            let mut out = Vec::with_capacity(vbytes + body.len());
            out.extend_from_slice(&validity);
            out.extend_from_slice(&body);
            Ok((chosen.to_string(), out, (vbytes + plain_len) as u32))
        }
        DType::Bool => {
            let mut bits = vec![0u8; vbytes];
            for (i, v) in values.iter().enumerate() {
                if matches!(v, ScalarValue::Bool(true)) {
                    set_bit(&mut bits, i);
                }
            }
            let mut out = Vec::with_capacity(vbytes * 2);
            out.extend_from_slice(&validity);
            out.extend_from_slice(&bits);
            Ok((ENCODING_PLAIN_V1.to_string(), out, (vbytes * 2) as u32))
        }
        DType::Float { width } => {
            let elem_sz = match width {
                FloatWidth::F16 => 2,
                FloatWidth::F32 => 4,
                FloatWidth::F64 => 8,
            };
            let mut raw = Vec::with_capacity(vbytes + n * elem_sz);
            raw.extend_from_slice(&validity);
            for v in values {
                match width {
                    FloatWidth::F16 => {
                        let bits = match v {
                            ScalarValue::F16(b) => *b,
                            other => f32_to_f16_bits(other.as_f64().unwrap_or(0.0) as f32),
                        };
                        raw.extend_from_slice(&bits.to_le_bytes());
                    }
                    FloatWidth::F32 => {
                        let f = match v {
                            ScalarValue::F32(x) => *x,
                            other => other.as_f64().unwrap_or(0.0) as f32,
                        };
                        raw.extend_from_slice(&f.to_le_bytes());
                    }
                    FloatWidth::F64 => {
                        let f = v.as_f64().unwrap_or(0.0);
                        raw.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
            encode_byte_payload(&raw, encodings)
        }
        DType::Decimal { .. } => {
            let mut raw = Vec::with_capacity(vbytes + n * 16);
            raw.extend_from_slice(&validity);
            for v in values {
                let d = match v {
                    ScalarValue::Decimal { value, .. } => *value,
                    other => other.as_i64().map(i128::from).unwrap_or(0),
                };
                raw.extend_from_slice(&d.to_le_bytes());
            }
            encode_byte_payload(&raw, encodings)
        }
        DType::Utf8 | DType::Binary => {
            let mut offsets: Vec<u32> = Vec::with_capacity(n + 1);
            let mut data: Vec<u8> = Vec::new();
            offsets.push(0);
            for v in values {
                match v {
                    ScalarValue::Utf8(s) => data.extend_from_slice(s.as_bytes()),
                    ScalarValue::Binary(b) => data.extend_from_slice(b),
                    _ => {}
                }
                offsets.push(data.len() as u32);
            }
            let mut raw = Vec::with_capacity(vbytes + (n + 1) * 4 + data.len());
            raw.extend_from_slice(&validity);
            for o in offsets {
                raw.extend_from_slice(&o.to_le_bytes());
            }
            raw.extend_from_slice(&data);
            encode_byte_payload(&raw, encodings)
        }
        DType::FixedSizeList { elem, len }
            if matches!(
                elem.as_ref(),
                DType::Float {
                    width: FloatWidth::F32
                }
            ) =>
        {
            let dim = *len as usize;
            let mut raw = Vec::with_capacity(vbytes + n * dim * 4);
            raw.extend_from_slice(&validity);
            for v in values {
                if let ScalarValue::FixedSizeList(items) = v {
                    for d in 0..dim {
                        let f = items.get(d).and_then(ScalarValue::as_f64).unwrap_or(0.0) as f32;
                        raw.extend_from_slice(&f.to_le_bytes());
                    }
                } else {
                    raw.resize(raw.len() + dim * 4, 0u8);
                }
            }
            let raw_len = raw.len() as u32;
            Ok((ENCODING_RAW_V1.to_string(), raw, raw_len))
        }
        _ => {
            // General typed fallback (`List`, `Struct`, `FixedSizeList` non-f32, `Extension`, `Null`)
            let json = serde_json::to_vec(values).map_err(|e| {
                KallimaError::Serialization(format!("kcol v2 serialize typed chunk failed: {e}"))
            })?;
            encode_byte_payload(&json, encodings)
        }
    }
}

fn encode_byte_payload(raw: &[u8], encodings: &EncodingRegistry) -> Result<(String, Vec<u8>, u32)> {
    let chosen = select_best_bytes_encoding(raw);
    let encoded = encodings.get(chosen)?.encode_bytes(raw)?;
    Ok((chosen.to_string(), encoded, raw.len() as u32))
}

/// Decodes one typed chunk after verifying its CRC32.
pub fn decode_typed_chunk(
    dtype: &DType,
    encoding: &str,
    span: &ChunkSpanV2,
    payload: &[u8],
    row_count: usize,
    encodings: &EncodingRegistry,
) -> Result<Vec<ScalarValue>> {
    verify_chunk_crc(span, payload, encoding)?;
    let vbytes = bit_bytes(row_count);

    match dtype {
        DType::Int { width } => {
            let (validity, ints) =
                decode_i64_chunk(payload, vbytes, row_count, encoding, encodings)?;
            let mut out = Vec::with_capacity(row_count);
            for (i, val) in ints.into_iter().enumerate() {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    out.push(match width {
                        IntWidth::I8 => ScalarValue::I8(val as i8),
                        IntWidth::I16 => ScalarValue::I16(val as i16),
                        IntWidth::I32 => ScalarValue::I32(val as i32),
                        IntWidth::I64 => ScalarValue::I64(val),
                    });
                }
            }
            Ok(out)
        }
        DType::Date32 => {
            let (validity, ints) =
                decode_i64_chunk(payload, vbytes, row_count, encoding, encodings)?;
            let mut out = Vec::with_capacity(row_count);
            for (i, val) in ints.into_iter().enumerate() {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    out.push(ScalarValue::Date32(val as i32));
                }
            }
            Ok(out)
        }
        DType::Timestamp { unit, tz } => {
            let (validity, ints) =
                decode_i64_chunk(payload, vbytes, row_count, encoding, encodings)?;
            let mut out = Vec::with_capacity(row_count);
            for (i, val) in ints.into_iter().enumerate() {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    out.push(ScalarValue::Timestamp {
                        value: val,
                        unit: *unit,
                        tz: tz.clone(),
                    });
                }
            }
            Ok(out)
        }
        DType::UInt { width } => {
            if payload.len() < vbytes {
                return Err(KallimaError::CorruptArtifact(
                    "truncated uint chunk validity".into(),
                ));
            }
            let validity = &payload[..vbytes];
            let body = &payload[vbytes..];
            let uints = if encoding == ENCODING_BITPACKED_V1 {
                decode_bitpacked_u64(body)?
            } else {
                let mut v = Vec::with_capacity(row_count);
                for i in 0..row_count {
                    v.push(read_u64_le(body, i * 8)?);
                }
                v
            };
            if uints.len() != row_count {
                return Err(KallimaError::CorruptArtifact(
                    "uint chunk row count mismatch".into(),
                ));
            }
            let mut out = Vec::with_capacity(row_count);
            for (i, val) in uints.into_iter().enumerate() {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    out.push(match width {
                        UIntWidth::U8 => ScalarValue::U8(val as u8),
                        UIntWidth::U16 => ScalarValue::U16(val as u16),
                        UIntWidth::U32 => ScalarValue::U32(val as u32),
                        UIntWidth::U64 => ScalarValue::U64(val),
                    });
                }
            }
            Ok(out)
        }
        DType::Bool => {
            if payload.len() < vbytes * 2 {
                return Err(KallimaError::CorruptArtifact("truncated bool chunk".into()));
            }
            let validity = &payload[..vbytes];
            let bits = &payload[vbytes..vbytes * 2];
            let mut out = Vec::with_capacity(row_count);
            for i in 0..row_count {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    out.push(ScalarValue::Bool(get_bit(bits, i)));
                }
            }
            Ok(out)
        }
        DType::Float { width } => {
            let raw = encodings
                .get(encoding)?
                .decode_bytes(payload, span.raw_len as usize)?;
            if raw.len() < vbytes {
                return Err(KallimaError::CorruptArtifact(
                    "truncated float chunk validity".into(),
                ));
            }
            let validity = &raw[..vbytes];
            let body = &raw[vbytes..];
            let mut out = Vec::with_capacity(row_count);
            for i in 0..row_count {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                    continue;
                }
                match width {
                    FloatWidth::F16 => {
                        let o = i * 2;
                        if o + 2 > body.len() {
                            return Err(KallimaError::CorruptArtifact(
                                "truncated f16 chunk".into(),
                            ));
                        }
                        out.push(ScalarValue::F16(u16::from_le_bytes([body[o], body[o + 1]])));
                    }
                    FloatWidth::F32 => {
                        let o = i * 4;
                        if o + 4 > body.len() {
                            return Err(KallimaError::CorruptArtifact(
                                "truncated f32 chunk".into(),
                            ));
                        }
                        out.push(ScalarValue::F32(f32::from_le_bytes([
                            body[o],
                            body[o + 1],
                            body[o + 2],
                            body[o + 3],
                        ])));
                    }
                    FloatWidth::F64 => {
                        let o = i * 8;
                        if o + 8 > body.len() {
                            return Err(KallimaError::CorruptArtifact(
                                "truncated f64 chunk".into(),
                            ));
                        }
                        out.push(ScalarValue::F64(f64::from_le_bytes([
                            body[o],
                            body[o + 1],
                            body[o + 2],
                            body[o + 3],
                            body[o + 4],
                            body[o + 5],
                            body[o + 6],
                            body[o + 7],
                        ])));
                    }
                }
            }
            Ok(out)
        }
        DType::Decimal { precision, scale } => {
            let raw = encodings
                .get(encoding)?
                .decode_bytes(payload, span.raw_len as usize)?;
            if raw.len() < vbytes + row_count * 16 {
                return Err(KallimaError::CorruptArtifact(
                    "truncated decimal chunk".into(),
                ));
            }
            let validity = &raw[..vbytes];
            let body = &raw[vbytes..];
            let mut out = Vec::with_capacity(row_count);
            for i in 0..row_count {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                } else {
                    let o = i * 16;
                    let mut arr = [0u8; 16];
                    arr.copy_from_slice(&body[o..o + 16]);
                    out.push(ScalarValue::Decimal {
                        value: i128::from_le_bytes(arr),
                        precision: *precision,
                        scale: *scale,
                    });
                }
            }
            Ok(out)
        }
        DType::Utf8 | DType::Binary => {
            let raw = encodings
                .get(encoding)?
                .decode_bytes(payload, span.raw_len as usize)?;
            let off_base = vbytes;
            let data_base = vbytes + (row_count + 1) * 4;
            if raw.len() < data_base {
                return Err(KallimaError::CorruptArtifact(
                    "truncated utf8/binary chunk".into(),
                ));
            }
            let validity = &raw[..vbytes];
            let mut out = Vec::with_capacity(row_count);
            for i in 0..row_count {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                    continue;
                }
                let s = read_u32_le(&raw, off_base + i * 4)? as usize;
                let e = read_u32_le(&raw, off_base + (i + 1) * 4)? as usize;
                if s > e || data_base + e > raw.len() {
                    return Err(KallimaError::CorruptArtifact(
                        "utf8/binary chunk slice out of bounds".into(),
                    ));
                }
                let slice = &raw[data_base + s..data_base + e];
                if matches!(dtype, DType::Utf8) {
                    let text = std::str::from_utf8(slice).map_err(|err| {
                        KallimaError::CorruptArtifact(format!("invalid utf8 in kcol v2: {err}"))
                    })?;
                    out.push(ScalarValue::Utf8(text.to_string()));
                } else {
                    out.push(ScalarValue::Binary(slice.to_vec()));
                }
            }
            Ok(out)
        }
        DType::FixedSizeList { elem, len }
            if matches!(
                elem.as_ref(),
                DType::Float {
                    width: FloatWidth::F32
                }
            ) =>
        {
            let dim = *len as usize;
            let raw = encodings
                .get(encoding)?
                .decode_bytes(payload, span.raw_len as usize)?;
            if raw.len() < vbytes + row_count * dim * 4 {
                return Err(KallimaError::CorruptArtifact(
                    "truncated f32 fixed_size_list chunk".into(),
                ));
            }
            let validity = &raw[..vbytes];
            let body = &raw[vbytes..];
            let mut out = Vec::with_capacity(row_count);
            for i in 0..row_count {
                if !get_bit(validity, i) {
                    out.push(ScalarValue::Null);
                    continue;
                }
                let base = i * dim * 4;
                let mut vec = Vec::with_capacity(dim);
                for d in 0..dim {
                    let o = base + d * 4;
                    let f = f32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]);
                    vec.push(ScalarValue::F32(f));
                }
                out.push(ScalarValue::FixedSizeList(vec));
            }
            Ok(out)
        }
        _ => {
            let raw = encodings
                .get(encoding)?
                .decode_bytes(payload, span.raw_len as usize)?;
            let vals: Vec<ScalarValue> = serde_json::from_slice(&raw).map_err(|e| {
                KallimaError::CorruptArtifact(format!("corrupt kcol v2 json chunk: {e}"))
            })?;
            if vals.len() != row_count {
                return Err(KallimaError::CorruptArtifact(
                    "kcol v2 json chunk row count mismatch".into(),
                ));
            }
            Ok(vals)
        }
    }
}

fn decode_i64_chunk<'a>(
    payload: &'a [u8],
    vbytes: usize,
    row_count: usize,
    encoding: &str,
    encodings: &EncodingRegistry,
) -> Result<(&'a [u8], Vec<i64>)> {
    if payload.len() < vbytes {
        return Err(KallimaError::CorruptArtifact(
            "truncated i64 chunk validity".into(),
        ));
    }
    let validity = &payload[..vbytes];
    let body = &payload[vbytes..];
    let ints = match encoding {
        ENCODING_DELTA_BITPACKED_V1 => decode_delta_bitpacked_i64(body)?,
        ENCODING_BITPACKED_V1 => decode_zigzag_bitpacked_i64(body)?,
        ENCODING_ZSTD_V1 => {
            let raw = encodings
                .get(ENCODING_ZSTD_V1)?
                .decode_bytes(body, row_count * 8)?;
            let mut v = Vec::with_capacity(row_count);
            for i in 0..row_count {
                v.push(read_i64_le(&raw, i * 8)?);
            }
            v
        }
        _ => {
            let mut v = Vec::with_capacity(row_count);
            for i in 0..row_count {
                v.push(read_i64_le(body, i * 8)?);
            }
            v
        }
    };
    if ints.len() != row_count {
        return Err(KallimaError::CorruptArtifact(format!(
            "i64 chunk row count mismatch: expected {row_count}, got {}",
            ints.len()
        )));
    }
    Ok((validity, ints))
}

/// Encodes a UTF-8 dictionary block `[count: u32][offsets: (count+1)*u32][utf8_bytes]`.
pub fn encode_string_dict(dict: &[String]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(dict.len() + 1);
    offsets.push(0u32);
    for s in dict {
        data.extend_from_slice(s.as_bytes());
        offsets.push(data.len() as u32);
    }
    let mut out = Vec::with_capacity(4 + offsets.len() * 4 + data.len());
    out.extend_from_slice(&(dict.len() as u32).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&data);
    out
}

/// Decodes a UTF-8 dictionary block after CRC32 verification.
pub fn decode_string_dict(span: &ChunkSpanV2, payload: &[u8]) -> Result<Vec<String>> {
    verify_chunk_crc(span, payload, "dict")?;
    let count = read_u32_le(payload, 0)? as usize;
    let off_base = 4;
    let data_base = 4 + (count + 1) * 4;
    if payload.len() < data_base {
        return Err(KallimaError::CorruptArtifact("truncated dict block".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s = read_u32_le(payload, off_base + i * 4)? as usize;
        let e = read_u32_le(payload, off_base + (i + 1) * 4)? as usize;
        if s > e || data_base + e > payload.len() {
            return Err(KallimaError::CorruptArtifact(
                "dict string slice out of bounds".into(),
            ));
        }
        let text = std::str::from_utf8(&payload[data_base + s..data_base + e])
            .map_err(|err| KallimaError::CorruptArtifact(format!("invalid dict utf8: {err}")))?;
        out.push(text.to_string());
    }
    Ok(out)
}

/// Encodes one chunk of nullable dictionary codes (`u64::MAX` / validity bitmap + bitpacked codes).
pub fn encode_dict_codes_chunk(codes: &[Option<u32>]) -> Vec<u8> {
    let vbytes = bit_bytes(codes.len());
    let mut validity = vec![0u8; vbytes];
    let mut raw_codes = Vec::with_capacity(codes.len());
    for (i, c) in codes.iter().enumerate() {
        if let Some(code) = c {
            set_bit(&mut validity, i);
            raw_codes.push(u64::from(*code));
        } else {
            raw_codes.push(0);
        }
    }
    let packed = encode_bitpacked_u64(&raw_codes);
    let mut out = Vec::with_capacity(vbytes + packed.len());
    out.extend_from_slice(&validity);
    out.extend_from_slice(&packed);
    out
}

/// Decodes one chunk of nullable dictionary codes into UTF-8 [`ScalarValue`]s.
pub fn decode_dict_codes_chunk(
    span: &ChunkSpanV2,
    payload: &[u8],
    row_count: usize,
    dict: &[String],
) -> Result<Vec<ScalarValue>> {
    verify_chunk_crc(span, payload, "dict-codes")?;
    let vbytes = bit_bytes(row_count);
    if payload.len() < vbytes {
        return Err(KallimaError::CorruptArtifact(
            "truncated dict codes validity".into(),
        ));
    }
    let validity = &payload[..vbytes];
    let codes = decode_bitpacked_u64(&payload[vbytes..])?;
    if codes.len() != row_count {
        return Err(KallimaError::CorruptArtifact(
            "dict codes chunk count mismatch".into(),
        ));
    }
    let mut out = Vec::with_capacity(row_count);
    for (i, c) in codes.into_iter().enumerate() {
        if !get_bit(validity, i) {
            out.push(ScalarValue::Null);
        } else {
            let s = dict.get(c as usize).ok_or_else(|| {
                KallimaError::CorruptArtifact(format!("dict code {c} out of range"))
            })?;
            out.push(ScalarValue::Utf8(s.clone()));
        }
    }
    Ok(out)
}

/// Encodes per-dictionary-code inverted postings (`[cardinality: u32][offsets: (card+1)*u32][entries...]`).
/// Each entry uses Tag 0 (sparse `u32` list) or Tag 1 (dense bitset), whichever is smaller.
pub fn encode_inverted_bitmap(num_rows: usize, postings: &[Vec<u32>]) -> Vec<u8> {
    let dense_len = bit_bytes(num_rows);
    let mut entries = Vec::with_capacity(postings.len());
    let mut offsets = Vec::with_capacity(postings.len() + 1);
    let mut cur = 0u32;
    offsets.push(0);
    for list in postings {
        let mut e = Vec::new();
        if list.len() * 4 + 4 <= dense_len {
            e.push(0u8);
            e.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for &r in list {
                e.extend_from_slice(&r.to_le_bytes());
            }
        } else {
            e.push(1u8);
            let mut bits = vec![0u8; dense_len];
            for &r in list {
                set_bit(&mut bits, r as usize);
            }
            e.extend_from_slice(&bits);
        }
        cur = cur.saturating_add(e.len() as u32);
        offsets.push(cur);
        entries.push(e);
    }
    let mut out = Vec::with_capacity(4 + offsets.len() * 4 + cur as usize);
    out.extend_from_slice(&(postings.len() as u32).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for e in entries {
        out.extend_from_slice(&e);
    }
    out
}

/// Looks up one dictionary code's matching rows in an inverted bitmap block (O(1) sparse/bitset).
pub fn lookup_inverted_bitmap(
    span: &ChunkSpanV2,
    payload: &[u8],
    code: usize,
    num_rows: usize,
) -> Result<RowBitset> {
    verify_chunk_crc(span, payload, "inverted-bitmap")?;
    let card = read_u32_le(payload, 0)? as usize;
    if code >= card {
        return Ok(RowBitset::empty(num_rows));
    }
    let off_base = 4;
    let body_base = 4 + (card + 1) * 4;
    if payload.len() < body_base {
        return Err(KallimaError::CorruptArtifact(
            "truncated inverted bitmap header".into(),
        ));
    }
    let s = read_u32_le(payload, off_base + code * 4)? as usize;
    let e = read_u32_le(payload, off_base + (code + 1) * 4)? as usize;
    if s >= e || body_base + e > payload.len() {
        return Err(KallimaError::CorruptArtifact(
            "inverted bitmap posting slice out of bounds".into(),
        ));
    }
    let entry = &payload[body_base + s..body_base + e];
    match entry[0] {
        0 => {
            let count = read_u32_le(entry, 1)? as usize;
            if entry.len() < 5 + count * 4 {
                return Err(KallimaError::CorruptArtifact(
                    "truncated sparse posting list".into(),
                ));
            }
            let mut bs = RowBitset::empty(num_rows);
            for i in 0..count {
                let r = read_u32_le(entry, 5 + i * 4)? as usize;
                bs.set(r);
            }
            Ok(bs)
        }
        1 => Ok(RowBitset::from_raw_bytes(&entry[1..], num_rows)),
        tag => Err(KallimaError::CorruptArtifact(format!(
            "unknown inverted bitmap entry tag {tag}"
        ))),
    }
}

/// Output of [`try_build_string_dict`]: `(dict_strings, nullable_codes, inverted_postings)`.
pub type StringDictData = (Vec<String>, Vec<Option<u32>>, Vec<Vec<u32>>);

/// Builds a dictionary + code list + inverted postings when a `Utf8` column has `<= max_cardinality`
/// distinct values; returns `None` for high-cardinality string columns.
pub fn try_build_string_dict(
    values: &[ScalarValue],
    max_cardinality: usize,
) -> Option<StringDictData> {
    let mut map: HashMap<&str, u32> = HashMap::new();
    let mut dict: Vec<String> = Vec::new();
    let mut codes: Vec<Option<u32>> = Vec::with_capacity(values.len());
    let mut postings: Vec<Vec<u32>> = Vec::new();

    for (row_idx, v) in values.iter().enumerate() {
        match v {
            ScalarValue::Null => codes.push(None),
            ScalarValue::Utf8(s) => {
                let code = if let Some(&c) = map.get(s.as_str()) {
                    c
                } else {
                    if dict.len() >= max_cardinality {
                        return None;
                    }
                    let c = dict.len() as u32;
                    dict.push(s.clone());
                    postings.push(Vec::new());
                    map.insert(s.as_str(), c);
                    c
                };
                codes.push(Some(code));
                postings[code as usize].push(row_idx as u32);
            }
            _ => return None,
        }
    }
    if dict.is_empty() {
        return None;
    }
    Some((dict, codes, postings))
}
