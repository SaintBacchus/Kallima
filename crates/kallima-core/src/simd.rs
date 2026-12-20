//! Layer 0 Hardware-Accelerated SIMD Vector Distance & Quantization Kernels.
//!
//! Zero third-party dependencies (`std::arch` + portable scalar fallback):
//! - x86_64: runtime-detected `AVX2 + FMA` (and `F16C` for hardware `f16 -> f32`), 4x unrolled (32 dims/iter)
//! - aarch64: `NEON` 4x unrolled (16 dims/iter)
//! - Fallback: 4x unrolled portable scalar auto-vectorizable loops

use half::f16;

/// Returns the highest SIMD ISA tier active on the current CPU at runtime.
pub fn active_simd_isa() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        let has_avx512_vpopcnt = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq");
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                if has_avx512_vpopcnt {
                    return "avx512+vpopcntdq+avx2+fma+f16c";
                }
                return "avx2+fma+f16c";
            }
            if has_avx512_vpopcnt {
                return "avx512+vpopcntdq+avx2+fma";
            }
            return "avx2+fma";
        }
        if has_avx512_vpopcnt {
            return "avx512+vpopcntdq";
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        return "neon";
    }
    "scalar"
}

/// Inner product `sum(a[i] * b[i])`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature flags checked at runtime and slices have equal length `n`.
            return unsafe { x86_avx2::dot_f32_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on aarch64 and slices have equal length `n`.
        return unsafe { arm_neon::dot_f32_neon(a, b) };
    }
    scalar::dot_f32_scalar(a, b)
}

/// Squared Euclidean distance `sum((a[i] - b[i])^2)`.
#[inline]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature flags checked at runtime and slices have equal length `n`.
            return unsafe { x86_avx2::l2_sq_f32_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on aarch64 and slices have equal length `n`.
        return unsafe { arm_neon::l2_sq_f32_neon(a, b) };
    }
    scalar::l2_sq_f32_scalar(a, b)
}

/// Squared L2 norm `sum(a[i]^2)`.
#[inline]
pub fn norm_sq_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

/// Inner product between `q: &[f32]` and little-endian raw `f32` bytes (zero-copy over `mmap`).
#[inline]
pub fn dot_f32_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let n = q.len().min(bytes.len() / 4);
    let q = &q[..n];
    let bytes = &bytes[..n * 4];
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU flags verified; `bytes.len() == n * 4`; `_mm256_loadu_ps` supports unaligned pointers.
            return unsafe { x86_avx2::dot_f32_bytes_avx2(q, bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: `bytes.len() == n * 4`; unaligned loads via `ptr::read_unaligned` / `vld1q_f32`.
        return unsafe { arm_neon::dot_f32_bytes_neon(q, bytes) };
    }
    scalar::dot_f32_bytes_scalar(q, bytes)
}

/// Squared L2 distance between `q: &[f32]` and little-endian raw `f32` bytes (zero-copy over `mmap`).
#[inline]
pub fn l2_sq_f32_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let n = q.len().min(bytes.len() / 4);
    let q = &q[..n];
    let bytes = &bytes[..n * 4];
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU flags verified; `bytes.len() == n * 4`; unaligned loads supported.
            return unsafe { x86_avx2::l2_sq_f32_bytes_avx2(q, bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: `bytes.len() == n * 4`.
        return unsafe { arm_neon::l2_sq_f32_bytes_neon(q, bytes) };
    }
    scalar::l2_sq_f32_bytes_scalar(q, bytes)
}

/// Fused single-pass Cosine similarity between unit-normalized `q_unit` and unnormalized raw `f32`
/// little-endian bytes in `docs_vec.bin` (`dot(q_unit, v) / ||v||_2`), zero heap allocation.
#[inline]
pub fn cosine_unit_q_f32_bytes(q_unit: &[f32], raw_v_bytes: &[u8]) -> f32 {
    let n = q_unit.len().min(raw_v_bytes.len() / 4);
    let q = &q_unit[..n];
    let bytes = &raw_v_bytes[..n * 4];
    let (dot, norm_sq) = {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: CPU flags verified; `bytes.len() == n * 4`.
                unsafe { x86_avx2::dot_and_norm_sq_f32_bytes_avx2(q, bytes) }
            } else {
                scalar::dot_and_norm_sq_f32_bytes_scalar(q, bytes)
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            // SAFETY: `bytes.len() == n * 4`.
            unsafe { arm_neon::dot_and_norm_sq_f32_bytes_neon(q, bytes) }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_endian = "little"),
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            scalar::dot_and_norm_sq_f32_bytes_scalar(q, bytes)
        }
    };
    if norm_sq > 0.0 {
        dot / norm_sq.sqrt()
    } else {
        0.0
    }
}

/// Inner product between `q: &[f32]` and little-endian IEEE-754 `f16` bytes (uses hardware `F16C` when present).
#[inline]
pub fn dot_f16_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let n = q.len().min(bytes.len() / 2);
    let q = &q[..n];
    let bytes = &bytes[..n * 2];
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2+FMA+F16C verified at runtime; `bytes.len() == n * 2`.
            return unsafe { x86_avx2::dot_f16_bytes_f16c(q, bytes) };
        }
    }
    scalar::dot_f16_bytes_scalar(q, bytes)
}

/// Squared L2 distance between `q: &[f32]` and little-endian IEEE-754 `f16` bytes (uses hardware `F16C` when present).
#[inline]
pub fn l2_sq_f16_bytes(q: &[f32], bytes: &[u8]) -> f32 {
    let n = q.len().min(bytes.len() / 2);
    let q = &q[..n];
    let bytes = &bytes[..n * 2];
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2+FMA+F16C verified at runtime; `bytes.len() == n * 2`.
            return unsafe { x86_avx2::l2_sq_f16_bytes_f16c(q, bytes) };
        }
    }
    scalar::l2_sq_f16_bytes_scalar(q, bytes)
}

/// Inner product between `q` and SQ8 quantized vector `v[i] = min_v + scale * codes[i]`:
/// `min_v * q_sum + scale * sum(q[i] * codes[i])`.
#[inline]
pub fn dot_sq8(q: &[f32], q_sum: f32, min_v: f32, scale: f32, codes: &[u8]) -> f32 {
    let n = q.len().min(codes.len());
    let (q, codes) = (&q[..n], &codes[..n]);
    let dot_qc = {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2+FMA verified; `q.len() == codes.len() == n`.
                unsafe { x86_avx2::dot_f32_u8_avx2(q, codes) }
            } else {
                scalar::dot_f32_u8_scalar(q, codes)
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            // SAFETY: NEON mandatory on aarch64; `q.len() == codes.len() == n`.
            unsafe { arm_neon::dot_f32_u8_neon(q, codes) }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_endian = "little"),
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        {
            scalar::dot_f32_u8_scalar(q, codes)
        }
    };
    min_v * q_sum + scale * dot_qc
}

/// Squared L2 distance between `q` and SQ8 quantized vector `v[i] = min_v + scale * codes[i]`.
#[inline]
pub fn l2_sq_sq8(q: &[f32], min_v: f32, scale: f32, codes: &[u8]) -> f32 {
    let n = q.len().min(codes.len());
    let (q, codes) = (&q[..n], &codes[..n]);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA verified; `q.len() == codes.len() == n`.
            return unsafe { x86_avx2::l2_sq_sq8_avx2(q, min_v, scale, codes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON mandatory on aarch64; `q.len() == codes.len() == n`.
        return unsafe { arm_neon::l2_sq_sq8_neon(q, min_v, scale, codes) };
    }
    scalar::l2_sq_sq8_scalar(q, min_v, scale, codes)
}

/// Returns the power-of-2 padded dimension (`>= 16`) used by [`fwht_rotate_f32`] and RaBitQ.
#[inline]
pub fn fwht_padded_dim(dim: usize) -> usize {
    dim.max(16).next_power_of_two()
}

/// Deterministic 2-round randomized Fast Walsh-Hadamard Transform (`H D2 H D1 / padded_dim`).
///
/// Properties:
/// - $O(D_{\text{pad}} \log D_{\text{pad}})$ compute, **0 bytes** of stored rotation matrix.
/// - Exact orthogonal embedding $\mathbb{R}^D \hookrightarrow \mathbb{R}^{D_{\text{pad}}}$:
///   $\|Rx\|_2 = \|x\|_2$ and $\langle Rx, Ry \rangle = \langle x, y \rangle$.
/// - `dst.len()` must be a power of two `>= src.len()`.
pub fn fwht_rotate_f32(src: &[f32], dst: &mut [f32], seed_lo: u64, seed_hi: u64) {
    let pad = dst.len();
    debug_assert!(pad.is_power_of_two() && pad >= src.len());
    let copy_len = src.len().min(pad);
    dst[..copy_len].copy_from_slice(&src[..copy_len]);
    dst[copy_len..].fill(0.0);
    if pad == 0 {
        return;
    }

    apply_sign_flips_f32(dst, seed_lo);
    fwht_inplace_f32(dst);
    apply_sign_flips_f32(dst, seed_hi);
    fwht_inplace_f32(dst);

    let inv = 1.0 / (pad as f32);
    for x in dst.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn apply_sign_flips_f32(buf: &mut [f32], seed: u64) {
    let mut state = seed;
    let n = buf.len();
    let mut i = 0usize;
    while i < n {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let bits = z ^ (z >> 31);
        let chunk = (n - i).min(64);
        for b in 0..chunk {
            if ((bits >> b) & 1) != 0 {
                buf[i + b] = -buf[i + b];
            }
        }
        i += chunk;
    }
}

#[inline]
fn fwht_inplace_f32(buf: &mut [f32]) {
    let n = buf.len();
    let mut half = 1usize;
    while half < n {
        let step = half * 2;
        let mut i = 0usize;
        while i < n {
            let (left, right) = buf[i..i + step].split_at_mut(half);
            for j in 0..half {
                let a = left[j];
                let b = right[j];
                left[j] = a + b;
                right[j] = a - b;
            }
            i += step;
        }
        half = step;
    }
}

/// Builds a 4-dim-group 16-entry `u8` FastScan lookup table for rotated query `q_rot`.
///
/// `q_rot.len()` must be a multiple of 4, and `lut_out.len()` must be `(q_rot.len() / 4) * 16`.
/// Returns `(sum_min, delta)` such that for any binary bit-plane vector $b \in \{0, 1\}^{D_{\text{pad}}}$:
/// $$\sum_{d=0}^{D_{\text{pad}}-1} q_{\text{rot}}[d] \cdot b_d \approx \text{sum\_min} + \Delta \cdot \sum_{g=0}^{D_{\text{pad}}/4 - 1} \text{lut}[g][n_g]$$
/// where $n_g \in \{0..15\}$ packs the 4 bits of group $g$.
pub fn rabitq_build_lut4(q_rot: &[f32], lut_out: &mut [u8]) -> (f32, f32) {
    let num_groups = q_rot.len() / 4;
    debug_assert_eq!(q_rot.len(), num_groups * 4);
    debug_assert!(lut_out.len() >= num_groups * 16);

    let mut sum_min = 0.0f32;
    let mut max_span = 0.0f32;
    for g in 0..num_groups {
        let base = g * 4;
        let q0 = q_rot[base];
        let q1 = q_rot[base + 1];
        let q2 = q_rot[base + 2];
        let q3 = q_rot[base + 3];
        let g_min = q0.min(0.0) + q1.min(0.0) + q2.min(0.0) + q3.min(0.0);
        let g_max = q0.max(0.0) + q1.max(0.0) + q2.max(0.0) + q3.max(0.0);
        sum_min += g_min;
        let span = g_max - g_min;
        if span > max_span {
            max_span = span;
        }
    }

    if max_span <= 1e-12 {
        lut_out[..num_groups * 16].fill(0);
        return (sum_min, 0.0);
    }

    let delta = max_span / 255.0;
    let inv_delta = 255.0 / max_span;

    for g in 0..num_groups {
        let base = g * 4;
        let q0 = q_rot[base];
        let q1 = q_rot[base + 1];
        let q2 = q_rot[base + 2];
        let q3 = q_rot[base + 3];
        let g_min = q0.min(0.0) + q1.min(0.0) + q2.min(0.0) + q3.min(0.0);
        let dst = &mut lut_out[g * 16..(g + 1) * 16];
        for (mask, cell) in dst.iter_mut().enumerate() {
            let mut val = 0.0f32;
            if (mask & 1) != 0 {
                val += q0;
            }
            if (mask & 2) != 0 {
                val += q1;
            }
            if (mask & 4) != 0 {
                val += q2;
            }
            if (mask & 8) != 0 {
                val += q3;
            }
            *cell = ((val - g_min) * inv_delta).round().clamp(0.0, 255.0) as u8;
        }
    }

    (sum_min, delta)
}

/// Evaluates 16 consecutive vectors' transposed 4-dim nibble bit-plane against `lut` using
/// hardware FastScan (`AVX2 _mm256_shuffle_epi8` / `NEON vqtbl1q_u8` / bit-exact scalar fallback).
///
/// Layout of `packed_plane`:
/// - Groups are paired `(2k, 2k+1)` into 16-byte blocks (1 byte per vector `j in 0..16`):
///   - low nibble `packed_plane[k * 16 + j] & 0x0F` = 4-bit code of vector `j` in group `2k`
///   - high nibble `packed_plane[k * 16 + j] >> 4`   = 4-bit code of vector `j` in group `2k + 1`
/// - `packed_plane.len()` must be `>= num_groups.div_ceil(2) * 16`.
/// - `lut.len()` must be `>= num_groups * 16`.
/// - Writes exact accumulated `u32` sums into `out[0..16]` (overwriting previous contents).
#[inline]
pub fn rabitq4_lut_scan_block16(
    packed_plane: &[u8],
    lut: &[u8],
    num_groups: usize,
    out: &mut [u32; 16],
) {
    if num_groups == 0 {
        *out = [0u32; 16];
        return;
    }
    let pairs = num_groups / 2;
    debug_assert!(packed_plane.len() >= num_groups.div_ceil(2) * 16);
    debug_assert!(lut.len() >= num_groups * 16);

    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime; buffer lengths checked against `num_groups`.
            unsafe {
                x86_avx2::rabitq4_lut_scan_block16_avx2(packed_plane, lut, num_groups, pairs, out);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on aarch64; buffer lengths checked against `num_groups`.
        unsafe {
            arm_neon::rabitq4_lut_scan_block16_neon(packed_plane, lut, num_groups, pairs, out);
        }
        return;
    }
    scalar::rabitq4_lut_scan_block16_scalar(packed_plane, lut, num_groups, out);
}

/// Bitwise binary inner product `popcnt(q_bits & v_bits)` across packed `u64` words
/// (used for 1-bit RaBitQ 32x ultra-compact mode).
///
/// Dispatches to x86_64 `AVX-512 VPOPCNTDQ` (`_mm512_popcnt_epi64`, 512 bits/instruction,
/// 2x unrolled = 1024 bits/iter) at runtime when supported, falling back to 4x-unrolled
/// hardware `POPCNT` scalar loops.
#[inline]
pub fn rabitq1_dot_u64(q_bits: &[u64], v_bits: &[u64]) -> u32 {
    let n = q_bits.len().min(v_bits.len());
    let (q_bits, v_bits) = (&q_bits[..n], &v_bits[..n]);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if n >= 8
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        {
            // SAFETY: CPU flags verified at runtime; `q_bits.len() == v_bits.len() == n`.
            return unsafe { x86_avx512::rabitq1_dot_u64_avx512(q_bits, v_bits) };
        }
    }
    scalar::rabitq1_dot_u64_scalar(q_bits, v_bits)
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86_avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vpopcntdq")]
    pub unsafe fn rabitq1_dot_u64_avx512(q_bits: &[u64], v_bits: &[u64]) -> u32 {
        let n = q_bits.len();
        let qp = q_bits.as_ptr();
        let vp = v_bits.as_ptr();
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut i = 0usize;

        while i + 16 <= n {
            let qa0 = _mm512_loadu_si512(qp.add(i).cast());
            let va0 = _mm512_loadu_si512(vp.add(i).cast());
            let qa1 = _mm512_loadu_si512(qp.add(i + 8).cast());
            let va1 = _mm512_loadu_si512(vp.add(i + 8).cast());
            acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(_mm512_and_si512(qa0, va0)));
            acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(_mm512_and_si512(qa1, va1)));
            i += 16;
        }
        while i + 8 <= n {
            let qa = _mm512_loadu_si512(qp.add(i).cast());
            let va = _mm512_loadu_si512(vp.add(i).cast());
            acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(_mm512_and_si512(qa, va)));
            i += 8;
        }
        let total_vec = _mm512_add_epi64(acc0, acc1);
        let mut sum = _mm512_reduce_add_epi64(total_vec) as u32;
        while i < n {
            sum += (*qp.add(i) & *vp.add(i)).count_ones();
            i += 1;
        }
        sum
    }
}

pub(crate) mod scalar {
    use super::f16;

    #[inline]
    pub fn rabitq1_dot_u64_scalar(q_bits: &[u64], v_bits: &[u64]) -> u32 {
        let n = q_bits.len().min(v_bits.len());
        let mut sum = 0u32;
        let chunks = n / 4;
        for c in 0..chunks {
            let i = c * 4;
            sum += (q_bits[i] & v_bits[i]).count_ones()
                + (q_bits[i + 1] & v_bits[i + 1]).count_ones()
                + (q_bits[i + 2] & v_bits[i + 2]).count_ones()
                + (q_bits[i + 3] & v_bits[i + 3]).count_ones();
        }
        for i in (chunks * 4)..n {
            sum += (q_bits[i] & v_bits[i]).count_ones();
        }
        sum
    }

    #[inline]
    fn le_f32(b: &[u8], off: usize) -> f32 {
        f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = a.len() / 4;
        for i in 0..chunks {
            let idx = i * 4;
            s0 += a[idx] * b[idx];
            s1 += a[idx + 1] * b[idx + 1];
            s2 += a[idx + 2] * b[idx + 2];
            s3 += a[idx + 3] * b[idx + 3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for idx in (chunks * 4)..a.len() {
            sum += a[idx] * b[idx];
        }
        sum
    }

    pub fn l2_sq_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = a.len() / 4;
        for i in 0..chunks {
            let idx = i * 4;
            let d0 = a[idx] - b[idx];
            let d1 = a[idx + 1] - b[idx + 1];
            let d2 = a[idx + 2] - b[idx + 2];
            let d3 = a[idx + 3] - b[idx + 3];
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for idx in (chunks * 4)..a.len() {
            let d = a[idx] - b[idx];
            sum += d * d;
        }
        sum
    }

    pub fn dot_f32_bytes_scalar(q: &[f32], bytes: &[u8]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = q.len() / 4;
        for i in 0..chunks {
            let idx = i * 4;
            let b = idx * 4;
            s0 += q[idx] * le_f32(bytes, b);
            s1 += q[idx + 1] * le_f32(bytes, b + 4);
            s2 += q[idx + 2] * le_f32(bytes, b + 8);
            s3 += q[idx + 3] * le_f32(bytes, b + 12);
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (idx, &qv) in q.iter().enumerate().skip(chunks * 4) {
            sum += qv * le_f32(bytes, idx * 4);
        }
        sum
    }

    pub fn l2_sq_f32_bytes_scalar(q: &[f32], bytes: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        for (idx, &qv) in q.iter().enumerate() {
            let d = qv - le_f32(bytes, idx * 4);
            sum += d * d;
        }
        sum
    }

    pub fn dot_and_norm_sq_f32_bytes_scalar(q: &[f32], bytes: &[u8]) -> (f32, f32) {
        let mut dot = 0.0f32;
        let mut norm_sq = 0.0f32;
        for (idx, &qv) in q.iter().enumerate() {
            let v = le_f32(bytes, idx * 4);
            dot += qv * v;
            norm_sq += v * v;
        }
        (dot, norm_sq)
    }

    pub fn dot_f16_bytes_scalar(q: &[f32], bytes: &[u8]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = q.len() / 4;
        for i in 0..chunks {
            let idx = i * 4;
            let b = idx * 2;
            s0 += q[idx] * f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
            s1 += q[idx + 1] * f16::from_le_bytes([bytes[b + 2], bytes[b + 3]]).to_f32();
            s2 += q[idx + 2] * f16::from_le_bytes([bytes[b + 4], bytes[b + 5]]).to_f32();
            s3 += q[idx + 3] * f16::from_le_bytes([bytes[b + 6], bytes[b + 7]]).to_f32();
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (idx, &qv) in q.iter().enumerate().skip(chunks * 4) {
            let b = idx * 2;
            sum += qv * f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
        }
        sum
    }

    pub fn l2_sq_f16_bytes_scalar(q: &[f32], bytes: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        for (idx, &qv) in q.iter().enumerate() {
            let b = idx * 2;
            let d = qv - f16::from_le_bytes([bytes[b], bytes[b + 1]]).to_f32();
            sum += d * d;
        }
        sum
    }

    pub fn dot_f32_u8_scalar(q: &[f32], codes: &[u8]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = q.len() / 4;
        for i in 0..chunks {
            let idx = i * 4;
            s0 += q[idx] * (codes[idx] as f32);
            s1 += q[idx + 1] * (codes[idx + 1] as f32);
            s2 += q[idx + 2] * (codes[idx + 2] as f32);
            s3 += q[idx + 3] * (codes[idx + 3] as f32);
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for idx in (chunks * 4)..q.len() {
            sum += q[idx] * (codes[idx] as f32);
        }
        sum
    }

    pub fn l2_sq_sq8_scalar(q: &[f32], min_v: f32, scale: f32, codes: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        for (idx, &qv) in q.iter().enumerate() {
            let v = min_v + scale * (codes[idx] as f32);
            let d = qv - v;
            sum += d * d;
        }
        sum
    }

    pub fn rabitq4_lut_scan_block16_scalar(
        packed_plane: &[u8],
        lut: &[u8],
        num_groups: usize,
        out: &mut [u32; 16],
    ) {
        *out = [0u32; 16];
        let pairs = num_groups / 2;
        for k in 0..pairs {
            let p_base = k * 16;
            let l0 = (2 * k) * 16;
            let l1 = (2 * k + 1) * 16;
            for j in 0..16 {
                let b = packed_plane[p_base + j];
                let lo = (b & 0x0F) as usize;
                let hi = (b >> 4) as usize;
                out[j] += lut[l0 + lo] as u32 + lut[l1 + hi] as u32;
            }
        }
        if (num_groups & 1) != 0 {
            let g = num_groups - 1;
            let p_base = pairs * 16;
            let l0 = g * 16;
            for j in 0..16 {
                let lo = (packed_plane[p_base + j] & 0x0F) as usize;
                out[j] += lut[l0 + lo] as u32;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86_avx2 {
    use std::arch::x86_64::*;

    use super::f16;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let total = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(total)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_sq_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            let d1 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
            );
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
            );
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
            );
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            acc0 = _mm256_fmadd_ps(d, d, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            sum += d * d;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_bytes_avx2(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let b0 = _mm256_loadu_ps(pb.add(i * 4) as *const f32);
            let b1 = _mm256_loadu_ps(pb.add((i + 8) * 4) as *const f32);
            let b2 = _mm256_loadu_ps(pb.add((i + 16) * 4) as *const f32);
            let b3 = _mm256_loadu_ps(pb.add((i + 24) * 4) as *const f32);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), b0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 8)), b1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 16)), b2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 24)), b3, acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let b0 = _mm256_loadu_ps(pb.add(i * 4) as *const f32);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), b0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            sum += *pq.add(i) * v;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_sq_f32_bytes_avx2(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let d0 = _mm256_sub_ps(
                _mm256_loadu_ps(pq.add(i)),
                _mm256_loadu_ps(pb.add(i * 4) as *const f32),
            );
            let d1 = _mm256_sub_ps(
                _mm256_loadu_ps(pq.add(i + 8)),
                _mm256_loadu_ps(pb.add((i + 8) * 4) as *const f32),
            );
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(pq.add(i + 16)),
                _mm256_loadu_ps(pb.add((i + 16) * 4) as *const f32),
            );
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(pq.add(i + 24)),
                _mm256_loadu_ps(pb.add((i + 24) * 4) as *const f32),
            );
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let d = _mm256_sub_ps(
                _mm256_loadu_ps(pq.add(i)),
                _mm256_loadu_ps(pb.add(i * 4) as *const f32),
            );
            acc0 = _mm256_fmadd_ps(d, d, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            let d = *pq.add(i) - v;
            sum += d * d;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_and_norm_sq_f32_bytes_avx2(q: &[f32], bytes: &[u8]) -> (f32, f32) {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();
        let mut n0 = _mm256_setzero_ps();
        let mut n1 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(pb.add(i * 4) as *const f32);
            let v1 = _mm256_loadu_ps(pb.add((i + 8) * 4) as *const f32);
            let q0 = _mm256_loadu_ps(pq.add(i));
            let q1 = _mm256_loadu_ps(pq.add(i + 8));
            d0 = _mm256_fmadd_ps(q0, v0, d0);
            d1 = _mm256_fmadd_ps(q1, v1, d1);
            n0 = _mm256_fmadd_ps(v0, v0, n0);
            n1 = _mm256_fmadd_ps(v1, v1, n1);
            i += 16;
        }
        d0 = _mm256_add_ps(d0, d1);
        n0 = _mm256_add_ps(n0, n1);
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(pb.add(i * 4) as *const f32);
            let q0 = _mm256_loadu_ps(pq.add(i));
            d0 = _mm256_fmadd_ps(q0, v0, d0);
            n0 = _mm256_fmadd_ps(v0, v0, n0);
            i += 8;
        }
        let mut dot = hsum256_ps(d0);
        let mut norm_sq = hsum256_ps(n0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            dot += *pq.add(i) * v;
            norm_sq += v * v;
            i += 1;
        }
        (dot, norm_sq)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_bytes_f16c(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add(i * 2) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add((i + 8) * 2) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add((i + 16) * 2) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add((i + 24) * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), v0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 8)), v1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 16)), v2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 24)), v3, acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), v0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let o = i * 2;
            sum += *pq.add(i) * f16::from_le_bytes([bytes[o], bytes[o + 1]]).to_f32();
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn l2_sq_f16_bytes_f16c(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 16 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add(i * 2) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add((i + 8) * 2) as *const __m128i));
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i)), v0);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i + 8)), v1);
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pb.add(i * 2) as *const __m128i));
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i)), v0);
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let o = i * 2;
            let d = *pq.add(i) - f16::from_le_bytes([bytes[o], bytes[o + 1]]).to_f32();
            sum += d * d;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_u8_avx2(q: &[f32], codes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pc = codes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            // `_mm_loadl_epi64` loads strictly 8 bytes per call (never over-reads).
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i) as *const __m128i
            )));
            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i + 8) as *const __m128i
            )));
            let c2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i + 16) as *const __m128i
            )));
            let c3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i + 24) as *const __m128i
            )));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), c0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 8)), c1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 16)), c2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 24)), c3, acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i) as *const __m128i
            )));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), c0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            sum += *pq.add(i) * (*pc.add(i) as f32);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_sq_sq8_avx2(q: &[f32], min_v: f32, scale: f32, codes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pc = codes.as_ptr();
        let vmin = _mm256_set1_ps(min_v);
        let vscale = _mm256_set1_ps(scale);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 16 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i) as *const __m128i
            )));
            let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i + 8) as *const __m128i
            )));
            let v0 = _mm256_fmadd_ps(c0, vscale, vmin);
            let v1 = _mm256_fmadd_ps(c1, vscale, vmin);
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i)), v0);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i + 8)), v1);
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                pc.add(i) as *const __m128i
            )));
            let v0 = _mm256_fmadd_ps(c0, vscale, vmin);
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pq.add(i)), v0);
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < n {
            let v = min_v + scale * (*pc.add(i) as f32);
            let d = *pq.add(i) - v;
            sum += d * d;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn rabitq4_lut_scan_block16_avx2(
        packed_plane: &[u8],
        lut: &[u8],
        num_groups: usize,
        pairs: usize,
        out: &mut [u32; 16],
    ) {
        let pp = packed_plane.as_ptr();
        let pl = lut.as_ptr();
        let mask0f = _mm_set1_epi8(0x0F);

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc16 = _mm256_setzero_si256();
        let mut batch = 0usize;

        for k in 0..pairs {
            let p = _mm_loadu_si128(pp.add(k * 16) as *const __m128i);
            let lo_idx = _mm_and_si128(p, mask0f);
            let hi_idx = _mm_and_si128(_mm_srli_epi16(p, 4), mask0f);
            let idx256 = _mm256_set_m128i(hi_idx, lo_idx);
            let lut256 = _mm256_loadu_si256(pl.add(k * 32) as *const __m256i);
            let res256 = _mm256_shuffle_epi8(lut256, idx256);

            let res_lo = _mm256_castsi256_si128(res256);
            let res_hi = _mm256_extracti128_si256::<1>(res256);
            let u16_lo = _mm256_cvtepu8_epi16(res_lo);
            let u16_hi = _mm256_cvtepu8_epi16(res_hi);
            acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(u16_lo, u16_hi));
            batch += 1;

            // Flush every 64 pairs (= 128 groups, max 128 * 255 = 32,640 < u16::MAX).
            if batch == 64 {
                acc32_0 = _mm256_add_epi32(
                    acc32_0,
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc16)),
                );
                acc32_1 = _mm256_add_epi32(
                    acc32_1,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(acc16)),
                );
                acc16 = _mm256_setzero_si256();
                batch = 0;
            }
        }

        if batch > 0 {
            acc32_0 = _mm256_add_epi32(
                acc32_0,
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc16)),
            );
            acc32_1 = _mm256_add_epi32(
                acc32_1,
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(acc16)),
            );
        }

        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc32_0);
        _mm256_storeu_si256(out.as_mut_ptr().add(8) as *mut __m256i, acc32_1);

        if (num_groups & 1) != 0 {
            let g = num_groups - 1;
            let p_base = pairs * 16;
            let l0 = g * 16;
            for (j, slot) in out.iter_mut().enumerate() {
                let lo = (*pp.add(p_base + j) & 0x0F) as usize;
                *slot += *pl.add(l0 + lo) as u32;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm_neon {
    use std::arch::aarch64::*;

    #[inline]
    unsafe fn load_unaligned_f32x4(ptr: *const u8) -> float32x4_t {
        let mut buf = [0.0f32; 4];
        std::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr() as *mut u8, 16);
        vld1q_f32(buf.as_ptr())
    }

    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        while i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }

    pub unsafe fn l2_sq_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        while i + 8 <= n {
            let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            let d1 = vsubq_f32(vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            acc0 = vfmaq_f32(acc0, d0, d0);
            acc1 = vfmaq_f32(acc1, d1, d1);
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        while i + 4 <= n {
            let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc0 = vfmaq_f32(acc0, d0, d0);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            sum += d * d;
            i += 1;
        }
        sum
    }

    pub unsafe fn dot_f32_bytes_neon(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        while i + 8 <= n {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(pq.add(i)),
                load_unaligned_f32x4(pb.add(i * 4)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(pq.add(i + 4)),
                load_unaligned_f32x4(pb.add((i + 4) * 4)),
            );
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        while i + 4 <= n {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(pq.add(i)),
                load_unaligned_f32x4(pb.add(i * 4)),
            );
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            sum += *pq.add(i) * v;
            i += 1;
        }
        sum
    }

    pub unsafe fn l2_sq_f32_bytes_neon(q: &[f32], bytes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let d = vsubq_f32(vld1q_f32(pq.add(i)), load_unaligned_f32x4(pb.add(i * 4)));
            acc0 = vfmaq_f32(acc0, d, d);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            let d = *pq.add(i) - v;
            sum += d * d;
            i += 1;
        }
        sum
    }

    pub unsafe fn dot_and_norm_sq_f32_bytes_neon(q: &[f32], bytes: &[u8]) -> (f32, f32) {
        let n = q.len();
        let pq = q.as_ptr();
        let pb = bytes.as_ptr();
        let mut d0 = vdupq_n_f32(0.0);
        let mut n0 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let v = load_unaligned_f32x4(pb.add(i * 4));
            let qv = vld1q_f32(pq.add(i));
            d0 = vfmaq_f32(d0, qv, v);
            n0 = vfmaq_f32(n0, v, v);
            i += 4;
        }
        let mut dot = vaddvq_f32(d0);
        let mut norm_sq = vaddvq_f32(n0);
        while i < n {
            let o = i * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            dot += *pq.add(i) * v;
            norm_sq += v * v;
            i += 1;
        }
        (dot, norm_sq)
    }

    pub unsafe fn dot_f32_u8_neon(q: &[f32], codes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pc = codes.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        while i + 8 <= n {
            let u8x8 = vld1_u8(pc.add(i));
            let u16x8 = vmovl_u8(u8x8);
            let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16x8)));
            let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16x8)));
            acc0 = vfmaq_f32(acc0, vld1q_f32(pq.add(i)), f0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(pq.add(i + 4)), f1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *pq.add(i) * (*pc.add(i) as f32);
            i += 1;
        }
        sum
    }

    pub unsafe fn l2_sq_sq8_neon(q: &[f32], min_v: f32, scale: f32, codes: &[u8]) -> f32 {
        let n = q.len();
        let pq = q.as_ptr();
        let pc = codes.as_ptr();
        let vmin = vdupq_n_f32(min_v);
        let vscale = vdupq_n_f32(scale);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        while i + 8 <= n {
            let u8x8 = vld1_u8(pc.add(i));
            let u16x8 = vmovl_u8(u8x8);
            let c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16x8)));
            let c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16x8)));
            let v0 = vfmaq_f32(vmin, c0, vscale);
            let v1 = vfmaq_f32(vmin, c1, vscale);
            let d0 = vsubq_f32(vld1q_f32(pq.add(i)), v0);
            let d1 = vsubq_f32(vld1q_f32(pq.add(i + 4)), v1);
            acc0 = vfmaq_f32(acc0, d0, d0);
            acc1 = vfmaq_f32(acc1, d1, d1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let v = min_v + scale * (*pc.add(i) as f32);
            let d = *pq.add(i) - v;
            sum += d * d;
            i += 1;
        }
        sum
    }

    pub unsafe fn rabitq4_lut_scan_block16_neon(
        packed_plane: &[u8],
        lut: &[u8],
        num_groups: usize,
        pairs: usize,
        out: &mut [u32; 16],
    ) {
        let pp = packed_plane.as_ptr();
        let pl = lut.as_ptr();
        let mask0f = vdupq_n_u8(0x0F);

        let mut acc32_0 = vdupq_n_u32(0);
        let mut acc32_1 = vdupq_n_u32(0);
        let mut acc32_2 = vdupq_n_u32(0);
        let mut acc32_3 = vdupq_n_u32(0);
        let mut acc16_lo = vdupq_n_u16(0);
        let mut acc16_hi = vdupq_n_u16(0);
        let mut batch = 0usize;

        for k in 0..pairs {
            let p = vld1q_u8(pp.add(k * 16));
            let lo_idx = vandq_u8(p, mask0f);
            let hi_idx = vshrq_n_u8(p, 4);
            let lut0 = vld1q_u8(pl.add((2 * k) * 16));
            let lut1 = vld1q_u8(pl.add((2 * k + 1) * 16));
            let r0 = vqtbl1q_u8(lut0, lo_idx);
            let r1 = vqtbl1q_u8(lut1, hi_idx);

            acc16_lo = vaddw_u8(acc16_lo, vget_low_u8(r0));
            acc16_hi = vaddw_high_u8(acc16_hi, r0);
            acc16_lo = vaddw_u8(acc16_lo, vget_low_u8(r1));
            acc16_hi = vaddw_high_u8(acc16_hi, r1);
            batch += 1;

            if batch == 64 {
                acc32_0 = vaddw_u16(acc32_0, vget_low_u16(acc16_lo));
                acc32_1 = vaddw_high_u16(acc32_1, acc16_lo);
                acc32_2 = vaddw_u16(acc32_2, vget_low_u16(acc16_hi));
                acc32_3 = vaddw_high_u16(acc32_3, acc16_hi);
                acc16_lo = vdupq_n_u16(0);
                acc16_hi = vdupq_n_u16(0);
                batch = 0;
            }
        }

        if batch > 0 {
            acc32_0 = vaddw_u16(acc32_0, vget_low_u16(acc16_lo));
            acc32_1 = vaddw_high_u16(acc32_1, acc16_lo);
            acc32_2 = vaddw_u16(acc32_2, vget_low_u16(acc16_hi));
            acc32_3 = vaddw_high_u16(acc32_3, acc16_hi);
        }

        vst1q_u32(out.as_mut_ptr(), acc32_0);
        vst1q_u32(out.as_mut_ptr().add(4), acc32_1);
        vst1q_u32(out.as_mut_ptr().add(8), acc32_2);
        vst1q_u32(out.as_mut_ptr().add(12), acc32_3);

        if (num_groups & 1) != 0 {
            let g = num_groups - 1;
            let p_base = pairs * 16;
            let l0 = g * 16;
            for j in 0..16 {
                let lo = (*pp.add(p_base + j) & 0x0F) as usize;
                out[j] += *pl.add(l0 + lo) as u32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_kernels_match_scalar_reference_all_lengths_and_unaligned_offsets() {
        let lengths = [
            0, 1, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 127, 768, 1024, 1536,
        ];
        for &n in &lengths {
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            let mut codes = Vec::with_capacity(n);
            let mut f32_bytes = vec![0xAAu8; 3]; // intentionally unaligned by +3 bytes!
            let mut f16_bytes = vec![0x55u8; 1]; // intentionally unaligned by +1 byte!

            for i in 0..n {
                let va = ((i as f32 * 0.37).sin() * 1.5) - 0.25;
                let vb = ((i as f32 * 0.61).cos() * 1.2) + 0.15;
                a.push(va);
                b.push(vb);
                codes.push(((i * 37 + 11) % 256) as u8);
                f32_bytes.extend_from_slice(&vb.to_le_bytes());
                f16_bytes.extend_from_slice(&f16::from_f32(vb).to_le_bytes());
            }

            let fb = &f32_bytes[3..];
            let hb = &f16_bytes[1..];
            let tol = (n as f32).max(1.0) * 1e-4;

            assert!(
                (dot_f32(&a, &b) - scalar::dot_f32_scalar(&a, &b)).abs() <= tol,
                "dot_f32 mismatch at n={n}"
            );
            assert!(
                (l2_sq_f32(&a, &b) - scalar::l2_sq_f32_scalar(&a, &b)).abs() <= tol,
                "l2_sq_f32 mismatch at n={n}"
            );
            assert!(
                (dot_f32_bytes(&a, fb) - scalar::dot_f32_bytes_scalar(&a, fb)).abs() <= tol,
                "dot_f32_bytes mismatch at n={n}"
            );
            assert!(
                (l2_sq_f32_bytes(&a, fb) - scalar::l2_sq_f32_bytes_scalar(&a, fb)).abs() <= tol,
                "l2_sq_f32_bytes mismatch at n={n}"
            );

            let (sd, sn) = scalar::dot_and_norm_sq_f32_bytes_scalar(&a, fb);
            let expected_cos = if sn > 0.0 { sd / sn.sqrt() } else { 0.0 };
            assert!(
                (cosine_unit_q_f32_bytes(&a, fb) - expected_cos).abs() <= tol,
                "cosine_unit_q_f32_bytes mismatch at n={n}"
            );

            assert!(
                (dot_f16_bytes(&a, hb) - scalar::dot_f16_bytes_scalar(&a, hb)).abs() <= tol,
                "dot_f16_bytes mismatch at n={n}"
            );
            assert!(
                (l2_sq_f16_bytes(&a, hb) - scalar::l2_sq_f16_bytes_scalar(&a, hb)).abs() <= tol,
                "l2_sq_f16_bytes mismatch at n={n}"
            );

            let q_sum: f32 = a.iter().copied().sum();
            let min_v = -0.75f32;
            let scale = 1.5f32 / 255.0;
            let ref_sq8_dot = min_v * q_sum + scale * scalar::dot_f32_u8_scalar(&a, &codes);
            assert!(
                (dot_sq8(&a, q_sum, min_v, scale, &codes) - ref_sq8_dot).abs() <= tol,
                "dot_sq8 mismatch at n={n}"
            );
            assert!(
                (l2_sq_sq8(&a, min_v, scale, &codes)
                    - scalar::l2_sq_sq8_scalar(&a, min_v, scale, &codes))
                .abs()
                    <= tol,
                "l2_sq_sq8 mismatch at n={n}"
            );
        }
    }

    #[test]
    fn test_fwht_rotate_f32_orthogonality_and_inner_product_preservation() {
        let dims = [4usize, 15, 16, 17, 128, 384, 512, 768, 1024, 1536];
        let seed_lo = 0x517C_C1B7_2722_0A95u64;
        let seed_hi = 0x9E37_79B9_7F4A_7C15u64;

        for &dim in &dims {
            let pad = fwht_padded_dim(dim);
            assert!(pad.is_power_of_two() && pad >= dim && pad >= 16);

            let mut x = Vec::with_capacity(dim);
            let mut y = Vec::with_capacity(dim);
            for i in 0..dim {
                x.push(((i as f32 * 0.41 + 0.1).sin()) * 0.8);
                y.push(((i as f32 * 0.73 - 0.3).cos()) * 0.9);
            }
            // Normalize to realistic unit norms
            let nx = norm_sq_f32(&x).sqrt();
            let ny = norm_sq_f32(&y).sqrt();
            for v in &mut x {
                *v /= nx;
            }
            for v in &mut y {
                *v /= ny;
            }

            let mut rx = vec![0.0f32; pad];
            let mut ry = vec![0.0f32; pad];
            fwht_rotate_f32(&x, &mut rx, seed_lo, seed_hi);
            fwht_rotate_f32(&y, &mut ry, seed_lo, seed_hi);

            let orig_dot = dot_f32(&x, &y);
            let rot_dot = dot_f32(&rx, &ry);
            let orig_nx = norm_sq_f32(&x).sqrt();
            let rot_nx = norm_sq_f32(&rx).sqrt();
            let orig_l2 = l2_sq_f32(&x, &y);
            let rot_l2 = l2_sq_f32(&rx, &ry);

            assert!(
                (rot_dot - orig_dot).abs() < 1e-4,
                "FWHT inner product drift at dim={dim}: orig={orig_dot}, rot={rot_dot}"
            );
            assert!(
                (rot_nx - orig_nx).abs() < 1e-4,
                "FWHT norm drift at dim={dim}: orig={orig_nx}, rot={rot_nx}"
            );
            assert!(
                (rot_l2 - orig_l2).abs() < 1e-4,
                "FWHT L2 drift at dim={dim}: orig={orig_l2}, rot={rot_l2}"
            );
        }
    }

    #[test]
    fn test_rabitq4_lut_scan_block16_bit_exact_and_rabitq1_dot_u64() {
        let group_counts = [
            0usize, 1, 2, 7, 15, 16, 17, 33, 64, 100, 128, 129, 256, 384, 512,
        ];
        for &num_groups in &group_counts {
            let pairs = num_groups.div_ceil(2);
            // Intentionally unaligned offsets (+3 for packed, +5 for lut)
            let mut packed_buf = vec![0xEEu8; 3 + pairs * 16];
            let mut lut_buf = vec![0xBBu8; 5 + num_groups * 16];

            for i in 0..(pairs * 16) {
                packed_buf[3 + i] = ((i.wrapping_mul(73) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8;
            }
            for i in 0..(num_groups * 16) {
                lut_buf[5 + i] = ((i.wrapping_mul(37).wrapping_add(19)) & 0xFF) as u8;
            }

            let packed = &packed_buf[3..];
            let lut = &lut_buf[5..];

            let mut actual = [0xDEAD_BEEFu32; 16];
            let mut expected = [0xDEAD_BEEFu32; 16];
            rabitq4_lut_scan_block16(packed, lut, num_groups, &mut actual);
            scalar::rabitq4_lut_scan_block16_scalar(packed, lut, num_groups, &mut expected);
            assert_eq!(
                actual, expected,
                "rabitq4_lut_scan_block16 mismatch at num_groups={num_groups}"
            );
        }

        // Verify `rabitq_build_lut4` + `rabitq4_lut_scan_block16` matches exact binary inner product!
        let pad = 256usize;
        let q_rot: Vec<f32> = (0..pad).map(|i| ((i as f32 * 0.29).sin()) * 0.1).collect();
        let num_groups = pad / 4;
        let mut lut = vec![0u8; num_groups * 16];
        let (sum_min, delta) = rabitq_build_lut4(&q_rot, &mut lut);

        let mut bits = [[0u8; 256]; 16];
        let mut packed = vec![0u8; (num_groups / 2) * 16];
        for j in 0..16 {
            for (d, bit) in bits[j].iter_mut().enumerate().take(pad) {
                *bit = (((j * 31 + d * 17 + 5) >> 3) & 1) as u8;
            }
            for k in 0..(num_groups / 2) {
                let g0 = 2 * k;
                let g1 = g0 + 1;
                let n0 = bits[j][g0 * 4]
                    | (bits[j][g0 * 4 + 1] << 1)
                    | (bits[j][g0 * 4 + 2] << 2)
                    | (bits[j][g0 * 4 + 3] << 3);
                let n1 = bits[j][g1 * 4]
                    | (bits[j][g1 * 4 + 1] << 1)
                    | (bits[j][g1 * 4 + 2] << 2)
                    | (bits[j][g1 * 4 + 3] << 3);
                packed[k * 16 + j] = n0 | (n1 << 4);
            }
        }
        let mut sums = [0u32; 16];
        rabitq4_lut_scan_block16(&packed, &lut, num_groups, &mut sums);
        for j in 0..16 {
            let exact: f32 = (0..pad).map(|d| q_rot[d] * (bits[j][d] as f32)).sum();
            let est = sum_min + delta * (sums[j] as f32);
            assert!(
                (est - exact).abs() < 0.02,
                "LUT binary dot mismatch for vec {j}: exact={exact}, est={est}"
            );
        }

        // Verify `rabitq1_dot_u64` across edge word counts (including AVX-512 8/16/32+ word paths)
        for &words in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 32, 33] {
            let a: Vec<u64> = (0..words)
                .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xAAAA_5555_1234_5678)
                .collect();
            let b: Vec<u64> = (0..words)
                .map(|i| (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0xF0F0_0F0F_8765_4321)
                .collect();
            let expected: u32 = a.iter().zip(&b).map(|(x, y)| (x & y).count_ones()).sum();
            assert_eq!(rabitq1_dot_u64(&a, &b), expected);
            assert_eq!(scalar::rabitq1_dot_u64_scalar(&a, &b), expected);
        }
    }
}
