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
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                return "avx2+fma+f16c";
            }
            return "avx2+fma";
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

pub(crate) mod scalar {
    use super::f16;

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
}
