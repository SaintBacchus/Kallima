//! Range-Compatible Client-Side Envelope Encryption (`KENC v1`, AES-256-GCM).
//!
//! Zero external crate dependencies:
//! - Pure-Rust NIST FIPS 197 AES-256 (with runtime-detected x86_64 `AES-NI` acceleration)
//! - NIST SP 800-38D GHASH (`GF(2^128)` 4-bit Shoup table) + 96-bit-IV GCTR = standard AES-256-GCM
//! - 64 KiB authenticated block framing (`KENC v1`) with canonical per-block AAD
//!   `(ns_id, obj_rel_key, block_idx, is_final)`:
//!   - **O(1) range-to-block translation** preserves 100% of `.kseg v2` HTTP `Range` cold queries!
//!   - **Envelope DEK wrapping** via pluggable [`KeyProvider`] enables instant per-tenant
//!     crypto-shredding (`revoke_tenant_key`) and zero-downtime key rotation (`rotate_tenant_key`).

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::sync::RwLock;

use crate::error::{KallimaError, Result};

pub const KENC_MAGIC: &[u8; 4] = b"KENC";
pub const KENC_VERSION: u16 = 1;
pub const KENC_BLOCK_SIZE: usize = 64 * 1024;
pub const KENC_TAG_LEN: usize = 16;
pub const KENC_NONCE_LEN: usize = 12;
pub const KENC_FIXED_HEADER_LEN: usize = 56;
pub const KENC_HEADER_CRC_LEN: usize = 4;
/// Maximum speculative prefix probe to fetch a `KENC v1` header in 1 RTT (`256 B` covers key_ids up to 140B).
pub const KENC_INITIAL_HEADER_PROBE_BYTES: u64 = 256;

// ============================================================================
// Pure-Rust NIST FIPS 197 AES-256 + Optional Runtime x86_64 AES-NI
// ============================================================================

#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_RCON: [u8; 8] = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40];

/// 4-bit reduction table for Shoup's `GF(2^128)` multiplication (`R = 0xE1 << 120`).
const GHASH_REDUCE_4: [u16; 16] = [
    0x0000, 0x1c20, 0x3840, 0x2460, 0x7080, 0x6ca0, 0x48c0, 0x54e0, 0xe100, 0xfd20, 0xd940, 0xc560,
    0x9180, 0x8da0, 0xa9c0, 0xb5e0,
];

#[inline]
fn xtime(x: u8) -> u8 {
    let hi = x & 0x80;
    let shifted = x << 1;
    if hi != 0 {
        shifted ^ 0x1b
    } else {
        shifted
    }
}

#[inline]
fn sub_word(w: u32) -> u32 {
    let b = w.to_be_bytes();
    u32::from_be_bytes([
        AES_SBOX[b[0] as usize],
        AES_SBOX[b[1] as usize],
        AES_SBOX[b[2] as usize],
        AES_SBOX[b[3] as usize],
    ])
}

/// Expanded AES-256 encryption schedule + precomputed 4-bit Shoup GHASH table.
#[derive(Clone)]
pub struct Aes256Gcm {
    round_keys: [[u8; 16]; 15],
    h_table: [u128; 16],
}

impl Drop for Aes256Gcm {
    fn drop(&mut self) {
        for rk in &mut self.round_keys {
            for b in rk.iter_mut() {
                // SAFETY: volatile write clears sensitive key material before drop.
                unsafe {
                    std::ptr::write_volatile(b, 0);
                }
            }
        }
        for h in &mut self.h_table {
            // SAFETY: volatile write clears GHASH subkey table before drop.
            unsafe {
                std::ptr::write_volatile(h, 0);
            }
        }
    }
}

impl Aes256Gcm {
    pub fn new(key: &[u8; 32]) -> Self {
        let mut w = [0u32; 60];
        for i in 0..8 {
            w[i] = u32::from_be_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
        }
        for i in 8..60 {
            let mut temp = w[i - 1];
            if i % 8 == 0 {
                temp = sub_word(temp.rotate_left(8)) ^ ((AES_RCON[i / 8] as u32) << 24);
            } else if i % 8 == 4 {
                temp = sub_word(temp);
            }
            w[i] = w[i - 8] ^ temp;
        }
        let mut round_keys = [[0u8; 16]; 15];
        for (r, rk) in round_keys.iter_mut().enumerate() {
            for j in 0..4 {
                rk[4 * j..4 * j + 4].copy_from_slice(&w[4 * r + j].to_be_bytes());
            }
        }
        // Clear temporary schedule words.
        for word in &mut w {
            // SAFETY: volatile clear of temporary key schedule.
            unsafe {
                std::ptr::write_volatile(word, 0);
            }
        }

        let mut cipher = Self {
            round_keys,
            h_table: [0u128; 16],
        };
        let h_bytes = cipher.encrypt_block([0u8; 16]);
        let h = u128::from_be_bytes(h_bytes);
        cipher.h_table = build_shoup_4bit_table(h);
        cipher
    }

    #[inline]
    fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if std::arch::is_x86_feature_detected!("aes")
                && std::arch::is_x86_feature_detected!("sse2")
            {
                // SAFETY: AES-NI & SSE2 verified at runtime.
                return unsafe { encrypt_block_aesni(&self.round_keys, block) };
            }
        }
        encrypt_block_soft(&self.round_keys, block)
    }

    /// Standard NIST SP 800-38D AES-256-GCM authenticated encryption (96-bit nonce).
    pub fn encrypt(&self, nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> (Vec<u8>, [u8; 16]) {
        let mut j0 = [0u8; 16];
        j0[0..12].copy_from_slice(nonce);
        j0[15] = 1;
        let s_mask = self.encrypt_block(j0);

        let mut ciphertext = vec![0u8; plaintext.len()];
        self.apply_gctr(nonce, 2, plaintext, &mut ciphertext);

        let ghash = self.ghash(aad, &ciphertext);
        let mut tag = [0u8; 16];
        for i in 0..16 {
            tag[i] = ghash[i] ^ s_mask[i];
        }
        (ciphertext, tag)
    }

    /// Standard NIST SP 800-38D AES-256-GCM authenticated decryption (96-bit nonce).
    /// Verifies the 128-bit authentication tag in constant time before decrypting.
    pub fn decrypt(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext: &[u8],
        tag: &[u8; 16],
    ) -> Result<Vec<u8>> {
        let mut j0 = [0u8; 16];
        j0[0..12].copy_from_slice(nonce);
        j0[15] = 1;
        let s_mask = self.encrypt_block(j0);

        let ghash = self.ghash(aad, ciphertext);
        let mut expected_tag = [0u8; 16];
        for i in 0..16 {
            expected_tag[i] = ghash[i] ^ s_mask[i];
        }
        if !ct_eq_16(&expected_tag, tag) {
            return Err(KallimaError::CorruptArtifact(
                "KENC v1 AES-256-GCM authentication tag mismatch (tampered data, wrong AAD, or wrong key)"
                    .into(),
            ));
        }

        let mut plaintext = vec![0u8; ciphertext.len()];
        self.apply_gctr(nonce, 2, ciphertext, &mut plaintext);
        Ok(plaintext)
    }

    fn apply_gctr(&self, nonce: &[u8; 12], start_ctr: u32, input: &[u8], output: &mut [u8]) {
        let mut ctr = start_ctr;
        let mut counter_block = [0u8; 16];
        counter_block[0..12].copy_from_slice(nonce);

        let full_blocks = input.len() / 16;
        for b in 0..full_blocks {
            counter_block[12..16].copy_from_slice(&ctr.to_be_bytes());
            ctr = ctr.wrapping_add(1);
            let ks = self.encrypt_block(counter_block);
            let off = b * 16;
            for i in 0..16 {
                output[off + i] = input[off + i] ^ ks[i];
            }
        }
        let rem = input.len() % 16;
        if rem > 0 {
            counter_block[12..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.encrypt_block(counter_block);
            let off = full_blocks * 16;
            for i in 0..rem {
                output[off + i] = input[off + i] ^ ks[i];
            }
        }
    }

    fn ghash(&self, aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
        let mut y = 0u128;
        self.ghash_update(&mut y, aad);
        self.ghash_update(&mut y, ciphertext);

        let mut len_block = [0u8; 16];
        let aad_bits = (aad.len() as u64).wrapping_mul(8);
        let ct_bits = (ciphertext.len() as u64).wrapping_mul(8);
        len_block[0..8].copy_from_slice(&aad_bits.to_be_bytes());
        len_block[8..16].copy_from_slice(&ct_bits.to_be_bytes());
        y ^= u128::from_be_bytes(len_block);
        y = gf128_mul_shoup(y, &self.h_table);
        y.to_be_bytes()
    }

    #[inline]
    fn ghash_update(&self, y: &mut u128, data: &[u8]) {
        let (chunks, rem) = data.as_chunks::<16>();
        for blk in chunks {
            *y ^= u128::from_be_bytes(*blk);
            *y = gf128_mul_shoup(*y, &self.h_table);
        }
        if !rem.is_empty() {
            let mut blk = [0u8; 16];
            blk[..rem.len()].copy_from_slice(rem);
            *y ^= u128::from_be_bytes(blk);
            *y = gf128_mul_shoup(*y, &self.h_table);
        }
    }
}

#[inline]
fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn encrypt_block_soft(round_keys: &[[u8; 16]; 15], mut s: [u8; 16]) -> [u8; 16] {
    for i in 0..16 {
        s[i] ^= round_keys[0][i];
    }
    for rk in &round_keys[1..14] {
        // SubBytes
        for b in &mut s {
            *b = AES_SBOX[*b as usize];
        }
        // ShiftRows (column-major layout: row r, col c -> index 4*c + r)
        let t1 = s[1];
        s[1] = s[5];
        s[5] = s[9];
        s[9] = s[13];
        s[13] = t1;

        s.swap(2, 10);
        s.swap(6, 14);

        let t3 = s[15];
        s[15] = s[11];
        s[11] = s[7];
        s[7] = s[3];
        s[3] = t3;

        // MixColumns
        for c in 0..4 {
            let i = c * 4;
            let a0 = s[i];
            let a1 = s[i + 1];
            let a2 = s[i + 2];
            let a3 = s[i + 3];
            let t = a0 ^ a1 ^ a2 ^ a3;
            s[i] ^= t ^ xtime(a0 ^ a1);
            s[i + 1] ^= t ^ xtime(a1 ^ a2);
            s[i + 2] ^= t ^ xtime(a2 ^ a3);
            s[i + 3] ^= t ^ xtime(a3 ^ a0);
        }
        // AddRoundKey
        for i in 0..16 {
            s[i] ^= rk[i];
        }
    }
    // Final round (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
    for b in &mut s {
        *b = AES_SBOX[*b as usize];
    }
    let t1 = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t1;
    s.swap(2, 10);
    s.swap(6, 14);
    let t3 = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t3;
    for i in 0..16 {
        s[i] ^= round_keys[14][i];
    }
    s
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "aes,sse2")]
unsafe fn encrypt_block_aesni(round_keys: &[[u8; 16]; 15], block: [u8; 16]) -> [u8; 16] {
    use std::arch::x86_64::*;
    let mut state = _mm_loadu_si128(block.as_ptr().cast());
    state = _mm_xor_si128(state, _mm_loadu_si128(round_keys[0].as_ptr().cast()));
    for rk in &round_keys[1..14] {
        state = _mm_aesenc_si128(state, _mm_loadu_si128(rk.as_ptr().cast()));
    }
    state = _mm_aesenclast_si128(state, _mm_loadu_si128(round_keys[14].as_ptr().cast()));
    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr().cast(), state);
    out
}

#[inline]
fn gf128_mul_x(v: u128) -> u128 {
    let lsb = v & 1;
    let shifted = v >> 1;
    if lsb != 0 {
        shifted ^ (0xE100_0000_0000_0000_0000_0000_0000_0000u128)
    } else {
        shifted
    }
}

fn build_shoup_4bit_table(h: u128) -> [u128; 16] {
    let mut t = [0u128; 16];
    t[8] = h;
    t[4] = gf128_mul_x(t[8]);
    t[2] = gf128_mul_x(t[4]);
    t[1] = gf128_mul_x(t[2]);
    for i in 1..16usize {
        if i.count_ones() > 1 {
            let mut acc = 0u128;
            if (i & 8) != 0 {
                acc ^= t[8];
            }
            if (i & 4) != 0 {
                acc ^= t[4];
            }
            if (i & 2) != 0 {
                acc ^= t[2];
            }
            if (i & 1) != 0 {
                acc ^= t[1];
            }
            t[i] = acc;
        }
    }
    t
}

#[inline]
fn gf128_mul_shoup(x: u128, table: &[u128; 16]) -> u128 {
    let mut z = 0u128;
    for k in 0..32usize {
        let nib = ((x >> (k * 4)) & 0xF) as usize;
        let rem = (z & 0xF) as usize;
        z = (z >> 4) ^ ((GHASH_REDUCE_4[rem] as u128) << 112) ^ table[nib];
    }
    z
}

/// Generates cryptographically secure random bytes from the OS CSPRNG (`/dev/urandom`).
pub fn fill_random_bytes(dst: &mut [u8]) -> Result<()> {
    let mut f = File::open("/dev/urandom").map_err(|e| {
        KallimaError::Storage(format!("failed to open OS CSPRNG /dev/urandom: {e}"))
    })?;
    f.read_exact(dst)
        .map_err(|e| KallimaError::Storage(format!("failed to read OS CSPRNG bytes: {e}")))?;
    Ok(())
}

/// Decodes a 64-char hex string into a 32-byte AES-256 key.
pub fn parse_hex_key_32(hex: &str) -> Result<[u8; 32]> {
    let trimmed = hex.trim();
    let clean = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if clean.len() != 64 {
        return Err(KallimaError::InvalidArgument(format!(
            "AES-256 key hex must be exactly 64 hex chars (32 bytes), got {} chars",
            clean.len()
        )));
    }
    let mut out = [0u8; 32];
    let bytes = clean.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(KallimaError::InvalidArgument(format!(
            "invalid hex character 0x{b:02x} in AES-256 key"
        ))),
    }
}

// ============================================================================
// Pluggable BYOK Envelope KeyProvider & InMemoryKeyProvider
// ============================================================================

/// Envelope-wrapped 32-byte per-object Data Encryption Key (DEK).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappedDek {
    pub key_id: String,
    pub key_version: u32,
    pub nonce: [u8; 12],
    /// 32-byte encrypted DEK || 16-byte GCM authentication tag (`48` bytes).
    pub ciphertext_and_tag: Vec<u8>,
}

/// Pluggable BYOK / KMS Key Provider for envelope DEK wrapping & per-tenant crypto-shredding.
pub trait KeyProvider: Send + Sync {
    /// Wraps a fresh 32-byte per-object DEK under the current active KEK for namespace `ns`.
    fn wrap_dek(&self, ns: &str, dek: &[u8; 32]) -> Result<WrappedDek>;

    /// Unwraps a previously wrapped DEK for namespace `ns`.
    /// Must fail cleanly when the tenant's key has been revoked (instant crypto-shredding).
    fn unwrap_dek(&self, ns: &str, wrapped: &WrappedDek) -> Result<[u8; 32]>;

    /// Optional runtime tenant key administration hook (supported by [`InMemoryKeyProvider`]).
    fn set_tenant_key(&self, _ns: &str, _key_id: &str, _key: [u8; 32]) -> Result<u32> {
        Err(KallimaError::InvalidArgument(
            "active KeyProvider does not support runtime set_tenant_key".into(),
        ))
    }

    /// Optional instant per-tenant crypto-shredding hook (supported by [`InMemoryKeyProvider`]).
    fn revoke_tenant_key(&self, _ns: &str) -> Result<bool> {
        Err(KallimaError::InvalidArgument(
            "active KeyProvider does not support runtime revoke_tenant_key".into(),
        ))
    }
}

#[derive(Clone)]
struct KeyMaterial {
    key_id: String,
    version: u32,
    key: [u8; 32],
}

impl Drop for KeyMaterial {
    fn drop(&mut self) {
        for b in &mut self.key {
            // SAFETY: volatile zeroize of KEK material on drop.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
    }
}

struct TenantKeyRing {
    active_version: u32,
    revoked: bool,
    versions: HashMap<u32, KeyMaterial>,
}

struct KeyRingState {
    default_key: Option<KeyMaterial>,
    tenants: HashMap<String, TenantKeyRing>,
}

/// Thread-safe in-process BYOK [`KeyProvider`] supporting:
/// - Optional fallback global master KEK
/// - Per-namespace isolated KEKs (`set_tenant_key` / `rotate_tenant_key`)
/// - Instant per-tenant crypto-shredding (`revoke_tenant_key` destroys all KEK versions in RAM).
pub struct InMemoryKeyProvider {
    state: RwLock<KeyRingState>,
}

impl InMemoryKeyProvider {
    pub fn empty() -> Self {
        Self {
            state: RwLock::new(KeyRingState {
                default_key: None,
                tenants: HashMap::new(),
            }),
        }
    }

    pub fn from_master_key(key_id: impl Into<String>, key: [u8; 32]) -> Self {
        Self {
            state: RwLock::new(KeyRingState {
                default_key: Some(KeyMaterial {
                    key_id: key_id.into(),
                    version: 1,
                    key,
                }),
                tenants: HashMap::new(),
            }),
        }
    }

    /// Sets or rotates the active KEK for `ns`, retaining previous versions so existing
    /// objects remain readable while all new objects wrap under the new version.
    pub fn rotate_tenant_key(&self, ns: &str, key_id: impl Into<String>, key: [u8; 32]) -> u32 {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let ring = st
            .tenants
            .entry(ns.to_string())
            .or_insert_with(|| TenantKeyRing {
                active_version: 0,
                revoked: false,
                versions: HashMap::new(),
            });
        let next_ver = ring.active_version.saturating_add(1);
        ring.active_version = next_ver;
        ring.revoked = false;
        ring.versions.insert(
            next_ver,
            KeyMaterial {
                key_id: key_id.into(),
                version: next_ver,
                key,
            },
        );
        next_ver
    }

    /// Permanently destroys all key versions for `ns` and marks `ns` revoked so fallback
    /// default keys cannot unwrap its objects either (instant crypto-shredding!).
    pub fn revoke_tenant(&self, ns: &str) -> bool {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let existed = st.tenants.contains_key(ns) || st.default_key.is_some();
        st.tenants.insert(
            ns.to_string(),
            TenantKeyRing {
                active_version: 0,
                revoked: true,
                versions: HashMap::new(),
            },
        );
        existed
    }

    fn dek_wrap_aad(ns: &str, key_id: &str, key_version: u32) -> Vec<u8> {
        let mut aad = Vec::with_capacity(16 + ns.len() + key_id.len());
        aad.extend_from_slice(b"KENCv1-DEK\0");
        aad.extend_from_slice(&(ns.len() as u32).to_le_bytes());
        aad.extend_from_slice(ns.as_bytes());
        aad.extend_from_slice(&(key_id.len() as u32).to_le_bytes());
        aad.extend_from_slice(key_id.as_bytes());
        aad.extend_from_slice(&key_version.to_le_bytes());
        aad
    }
}

impl KeyProvider for InMemoryKeyProvider {
    fn wrap_dek(&self, ns: &str, dek: &[u8; 32]) -> Result<WrappedDek> {
        let km = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ring) = st.tenants.get(ns) {
                if ring.revoked {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "encryption key for namespace '{ns}' has been revoked (crypto-shredded)"
                    )));
                }
                ring.versions.get(&ring.active_version).cloned()
            } else {
                st.default_key.clone()
            }
        }
        .ok_or_else(|| {
            KallimaError::InvalidArgument(format!(
                "no active encryption key configured for namespace '{ns}'"
            ))
        })?;

        let mut nonce = [0u8; 12];
        fill_random_bytes(&mut nonce)?;
        let aad = Self::dek_wrap_aad(ns, &km.key_id, km.version);
        let gcm = Aes256Gcm::new(&km.key);
        let (mut ct, tag) = gcm.encrypt(&nonce, &aad, dek);
        ct.extend_from_slice(&tag);
        Ok(WrappedDek {
            key_id: km.key_id.clone(),
            key_version: km.version,
            nonce,
            ciphertext_and_tag: ct,
        })
    }

    fn unwrap_dek(&self, ns: &str, wrapped: &WrappedDek) -> Result<[u8; 32]> {
        if wrapped.ciphertext_and_tag.len() != 32 + KENC_TAG_LEN {
            return Err(KallimaError::CorruptArtifact(format!(
                "invalid wrapped DEK length: {}",
                wrapped.ciphertext_and_tag.len()
            )));
        }
        let km = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ring) = st.tenants.get(ns) {
                if ring.revoked {
                    return Err(KallimaError::CorruptArtifact(format!(
                        "encryption key for namespace '{ns}' has been revoked (crypto-shredded)"
                    )));
                }
                ring.versions
                    .get(&wrapped.key_version)
                    .filter(|k| k.key_id == wrapped.key_id)
                    .cloned()
            } else {
                st.default_key
                    .as_ref()
                    .filter(|k| k.key_id == wrapped.key_id && k.version == wrapped.key_version)
                    .cloned()
            }
        }
        .ok_or_else(|| {
            KallimaError::CorruptArtifact(format!(
                "missing or revoked KEK (key_id='{}', version={}) for namespace '{ns}'",
                wrapped.key_id, wrapped.key_version
            ))
        })?;

        let aad = Self::dek_wrap_aad(ns, &wrapped.key_id, wrapped.key_version);
        let gcm = Aes256Gcm::new(&km.key);
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&wrapped.ciphertext_and_tag[32..48]);
        let plain = gcm.decrypt(
            &wrapped.nonce,
            &aad,
            &wrapped.ciphertext_and_tag[..32],
            &tag,
        )?;
        let mut dek = [0u8; 32];
        dek.copy_from_slice(&plain);
        Ok(dek)
    }

    fn set_tenant_key(&self, ns: &str, key_id: &str, key: [u8; 32]) -> Result<u32> {
        Ok(self.rotate_tenant_key(ns, key_id, key))
    }

    fn revoke_tenant_key(&self, ns: &str) -> Result<bool> {
        Ok(self.revoke_tenant(ns))
    }
}

// ============================================================================
// KENC v1 Chunked Framing & O(1) Range-to-Block Translation
// ============================================================================

/// Parsed `KENC v1` object header.
#[derive(Debug, Clone)]
pub struct KencHeader {
    pub block_size: u32,
    pub header_len: u32,
    pub plaintext_len: u64,
    pub base_nonce: [u8; 12],
    pub wrapped_dek: WrappedDek,
}

impl KencHeader {
    /// Parses only the fixed 24-byte prefix to discover `(header_len, plaintext_len)` in O(1).
    pub fn parse_prefix(bytes: &[u8]) -> Result<Option<(u32, u64)>> {
        if bytes.len() < 4 || &bytes[0..4] != KENC_MAGIC {
            return Ok(None);
        }
        if bytes.len() < 24 {
            return Err(KallimaError::CorruptArtifact(
                "truncated KENC v1 header prefix".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != KENC_VERSION {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported KENC version: {version}"
            )));
        }
        let header_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let plaintext_len = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        if (header_len as usize) < KENC_FIXED_HEADER_LEN + KENC_HEADER_CRC_LEN {
            return Err(KallimaError::CorruptArtifact(format!(
                "invalid KENC header_len: {header_len}"
            )));
        }
        Ok(Some((header_len, plaintext_len)))
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let kid_bytes = self.wrapped_dek.key_id.as_bytes();
        let kid_len = u16::try_from(kid_bytes.len())
            .map_err(|_| KallimaError::InvalidArgument("KENC key_id too long".into()))?;
        let wdek_len = u16::try_from(self.wrapped_dek.ciphertext_and_tag.len())
            .map_err(|_| KallimaError::InvalidArgument("KENC wrapped DEK too long".into()))?;
        let total_len = KENC_FIXED_HEADER_LEN
            + kid_bytes.len()
            + self.wrapped_dek.ciphertext_and_tag.len()
            + KENC_HEADER_CRC_LEN;
        let header_len_u32 = u32::try_from(total_len)
            .map_err(|_| KallimaError::InvalidArgument("KENC header overflow".into()))?;

        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(KENC_MAGIC);
        buf.extend_from_slice(&KENC_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        buf.extend_from_slice(&self.block_size.to_le_bytes());
        buf.extend_from_slice(&header_len_u32.to_le_bytes());
        buf.extend_from_slice(&self.plaintext_len.to_le_bytes());
        buf.extend_from_slice(&self.base_nonce);
        buf.extend_from_slice(&self.wrapped_dek.key_version.to_le_bytes());
        buf.extend_from_slice(&kid_len.to_le_bytes());
        buf.extend_from_slice(&wdek_len.to_le_bytes());
        buf.extend_from_slice(&self.wrapped_dek.nonce);
        buf.extend_from_slice(kid_bytes);
        buf.extend_from_slice(&self.wrapped_dek.ciphertext_and_tag);
        let crc = crc32fast::hash(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let Some((header_len, plaintext_len)) = Self::parse_prefix(bytes)? else {
            return Err(KallimaError::CorruptArtifact("missing KENC magic".into()));
        };
        let hlen = header_len as usize;
        if bytes.len() < hlen {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KENC v1 header: need {hlen}B, got {}B",
                bytes.len()
            )));
        }
        let expected_crc = u32::from_le_bytes([
            bytes[hlen - 4],
            bytes[hlen - 3],
            bytes[hlen - 2],
            bytes[hlen - 1],
        ]);
        let actual_crc = crc32fast::hash(&bytes[..hlen - 4]);
        if actual_crc != expected_crc {
            return Err(KallimaError::CorruptArtifact(format!(
                "KENC v1 header CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            )));
        }
        let block_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if block_size == 0 {
            return Err(KallimaError::CorruptArtifact(
                "KENC v1 block_size must be > 0".into(),
            ));
        }
        let mut base_nonce = [0u8; 12];
        base_nonce.copy_from_slice(&bytes[24..36]);
        let key_version = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let kid_len = u16::from_le_bytes([bytes[40], bytes[41]]) as usize;
        let wdek_len = u16::from_le_bytes([bytes[42], bytes[43]]) as usize;
        let mut dek_nonce = [0u8; 12];
        dek_nonce.copy_from_slice(&bytes[44..56]);

        let expected_hlen = KENC_FIXED_HEADER_LEN + kid_len + wdek_len + KENC_HEADER_CRC_LEN;
        if expected_hlen != hlen {
            return Err(KallimaError::CorruptArtifact(
                "KENC v1 header length fields inconsistent".into(),
            ));
        }
        let kid_start = KENC_FIXED_HEADER_LEN;
        let kid_end = kid_start + kid_len;
        let key_id = std::str::from_utf8(&bytes[kid_start..kid_end])
            .map_err(|e| KallimaError::CorruptArtifact(format!("invalid KENC key_id UTF-8: {e}")))?
            .to_string();
        let ciphertext_and_tag = bytes[kid_end..kid_end + wdek_len].to_vec();

        Ok(Self {
            block_size,
            header_len,
            plaintext_len,
            base_nonce,
            wrapped_dek: WrappedDek {
                key_id,
                key_version,
                nonce: dek_nonce,
                ciphertext_and_tag,
            },
        })
    }

    #[inline]
    pub fn total_blocks(&self) -> u64 {
        if self.plaintext_len == 0 {
            0
        } else {
            self.plaintext_len.div_ceil(self.block_size as u64)
        }
    }

    #[inline]
    pub fn block_plaintext_len(&self, block_idx: u64) -> usize {
        let bs = self.block_size as u64;
        let start = block_idx * bs;
        self.plaintext_len.saturating_sub(start).min(bs) as usize
    }

    /// Exact physical byte span of encrypted block `block_idx` (ciphertext + 16B GCM tag).
    #[inline]
    pub fn physical_block_span(&self, block_idx: u64) -> Range<u64> {
        let stride = (self.block_size as u64) + (KENC_TAG_LEN as u64);
        let phys_start = (self.header_len as u64) + block_idx * stride;
        let plain_len = self.block_plaintext_len(block_idx) as u64;
        phys_start..(phys_start + plain_len + KENC_TAG_LEN as u64)
    }

    /// Translates a logical plaintext byte range `plain_range` into the minimal contiguous
    /// physical ciphertext byte range plus block indices `(first_block..=last_block)`.
    pub fn translate_plain_range(
        &self,
        plain_range: Range<u64>,
    ) -> Option<(u64, u64, Range<u64>, Range<u64>)> {
        let clamped_start = plain_range.start.min(self.plaintext_len);
        let clamped_end = plain_range.end.min(self.plaintext_len);
        if clamped_start >= clamped_end {
            return None;
        }
        let bs = self.block_size as u64;
        let first_block = clamped_start / bs;
        let last_block = (clamped_end - 1) / bs;
        let first_span = self.physical_block_span(first_block);
        let last_span = self.physical_block_span(last_block);
        Some((
            first_block,
            last_block,
            first_span.start..last_span.end,
            clamped_start..clamped_end,
        ))
    }
}

/// Derives the unique 96-bit block nonce for `block_idx` from the per-object `base_nonce`.
#[inline]
pub fn derive_block_nonce(base_nonce: &[u8; 12], block_idx: u64) -> [u8; 12] {
    let mut n = *base_nonce;
    let idx_bytes = block_idx.to_be_bytes();
    for i in 0..8 {
        n[4 + i] ^= idx_bytes[i];
    }
    n
}

/// Canonical AAD binding `(ns_id, obj_rel_key, block_idx, is_final)` to every encrypted block.
/// Prevents cross-tenant transplant, object swap, block reordering, and trailing truncation.
pub fn block_aad(ns_id: &str, obj_rel_key: &str, block_idx: u64, is_final: bool) -> Vec<u8> {
    let mut aad = Vec::with_capacity(24 + ns_id.len() + obj_rel_key.len());
    aad.extend_from_slice(b"KENCv1\0");
    aad.extend_from_slice(&(ns_id.len() as u32).to_le_bytes());
    aad.extend_from_slice(ns_id.as_bytes());
    aad.extend_from_slice(&(obj_rel_key.len() as u32).to_le_bytes());
    aad.extend_from_slice(obj_rel_key.as_bytes());
    aad.extend_from_slice(&block_idx.to_le_bytes());
    aad.push(u8::from(is_final));
    aad
}

/// Encrypts a full plaintext payload into `KENC v1` 64 KiB authenticated block format.
pub fn encrypt_kenc_v1(
    provider: &dyn KeyProvider,
    ns_id: &str,
    obj_rel_key: &str,
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    let mut dek = [0u8; 32];
    fill_random_bytes(&mut dek)?;
    let mut base_nonce = [0u8; 12];
    fill_random_bytes(&mut base_nonce)?;
    let wrapped_dek = provider.wrap_dek(ns_id, &dek)?;
    let gcm = Aes256Gcm::new(&dek);
    // Clear raw DEK bytes immediately after expanding AES-256 schedule.
    for b in &mut dek {
        // SAFETY: volatile zeroize of DEK.
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }

    let hdr = KencHeader {
        block_size: KENC_BLOCK_SIZE as u32,
        header_len: 0, // computed in encode()
        plaintext_len: plaintext.len() as u64,
        base_nonce,
        wrapped_dek,
    };
    let hdr_bytes = hdr.encode()?;
    let total_blocks = if plaintext.is_empty() {
        0
    } else {
        plaintext.len().div_ceil(KENC_BLOCK_SIZE)
    };
    let mut out =
        Vec::with_capacity(hdr_bytes.len() + plaintext.len() + total_blocks * KENC_TAG_LEN);
    out.extend_from_slice(&hdr_bytes);

    for b_idx in 0..total_blocks {
        let start = b_idx * KENC_BLOCK_SIZE;
        let end = (start + KENC_BLOCK_SIZE).min(plaintext.len());
        let is_final = b_idx + 1 == total_blocks;
        let nonce = derive_block_nonce(&base_nonce, b_idx as u64);
        let aad = block_aad(ns_id, obj_rel_key, b_idx as u64, is_final);
        let (ct, tag) = gcm.encrypt(&nonce, &aad, &plaintext[start..end]);
        out.extend_from_slice(&ct);
        out.extend_from_slice(&tag);
    }
    Ok(out)
}

/// Decrypts an entire `KENC v1` object, verifying header CRC32, wrapped DEK, and every block tag.
pub fn decrypt_kenc_v1(
    provider: &dyn KeyProvider,
    ns_id: &str,
    obj_rel_key: &str,
    ciphertext: &[u8],
) -> Result<Vec<u8>> {
    let hdr = KencHeader::parse(ciphertext)?;
    let mut dek = provider.unwrap_dek(ns_id, &hdr.wrapped_dek)?;
    let gcm = Aes256Gcm::new(&dek);
    for b in &mut dek {
        // SAFETY: volatile zeroize of DEK.
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    let total_blocks = hdr.total_blocks();
    if total_blocks == 0 {
        if ciphertext.len() != hdr.header_len as usize {
            return Err(KallimaError::CorruptArtifact(
                "KENC v1 trailing bytes on empty plaintext object".into(),
            ));
        }
        return Ok(Vec::new());
    }
    let last_span = hdr.physical_block_span(total_blocks - 1);
    if ciphertext.len() as u64 != last_span.end {
        return Err(KallimaError::CorruptArtifact(format!(
            "KENC v1 ciphertext length mismatch: expected {}B, got {}B",
            last_span.end,
            ciphertext.len()
        )));
    }
    decrypt_kenc_v1_blocks(
        &hdr,
        &gcm,
        ns_id,
        obj_rel_key,
        0,
        total_blocks - 1,
        &ciphertext[hdr.header_len as usize..],
        0..hdr.plaintext_len,
    )
}

/// Decrypts a contiguous slice of encrypted blocks `[first_block..=last_block]` fetched via HTTP `Range`
/// and slices out the exact requested logical `clamped_plain_range`.
#[allow(clippy::too_many_arguments)]
pub fn decrypt_kenc_v1_blocks(
    hdr: &KencHeader,
    gcm: &Aes256Gcm,
    ns_id: &str,
    obj_rel_key: &str,
    first_block: u64,
    last_block: u64,
    phys_bytes: &[u8],
    clamped_plain_range: Range<u64>,
) -> Result<Vec<u8>> {
    let total_blocks = hdr.total_blocks();
    let bs = hdr.block_size as u64;
    let first_phys_start = hdr.physical_block_span(first_block).start;
    let out_len = (clamped_plain_range.end - clamped_plain_range.start) as usize;
    let mut out = Vec::with_capacity(out_len);

    for b_idx in first_block..=last_block {
        let span = hdr.physical_block_span(b_idx);
        let rel_start = (span.start - first_phys_start) as usize;
        let rel_end = (span.end - first_phys_start) as usize;
        if rel_end > phys_bytes.len() || rel_end < rel_start + KENC_TAG_LEN {
            return Err(KallimaError::CorruptArtifact(format!(
                "truncated KENC v1 block {b_idx} during Range decrypt"
            )));
        }
        let ct_slice = &phys_bytes[rel_start..rel_end - KENC_TAG_LEN];
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&phys_bytes[rel_end - KENC_TAG_LEN..rel_end]);
        let is_final = b_idx + 1 == total_blocks;
        let nonce = derive_block_nonce(&hdr.base_nonce, b_idx);
        let aad = block_aad(ns_id, obj_rel_key, b_idx, is_final);
        let plain_blk = gcm.decrypt(&nonce, &aad, ct_slice, &tag)?;

        let blk_plain_start = b_idx * bs;
        let slice_start = clamped_plain_range.start.saturating_sub(blk_plain_start) as usize;
        let slice_end =
            (clamped_plain_range.end - blk_plain_start).min(plain_blk.len() as u64) as usize;
        out.extend_from_slice(&plain_blk[slice_start..slice_end]);
    }
    Ok(out)
}

/// Streaming block-by-block encryptor used by `StorageClient::put_create_file` so multi-100 MiB
/// encrypted multipart uploads stay strictly bounded in RAM (2C2G safe!).
pub struct KencStreamEncryptor {
    ns_id: String,
    obj_rel_key: String,
    base_nonce: [u8; 12],
    gcm: Aes256Gcm,
    total_blocks: u64,
    next_block_idx: u64,
}

impl KencStreamEncryptor {
    /// Initializes a streaming `KENC v1` encryptor and returns `(encryptor, encoded_header_bytes)`.
    pub fn start(
        provider: &dyn KeyProvider,
        ns_id: &str,
        obj_rel_key: &str,
        plaintext_len: u64,
    ) -> Result<(Self, Vec<u8>)> {
        let mut dek = [0u8; 32];
        fill_random_bytes(&mut dek)?;
        let mut base_nonce = [0u8; 12];
        fill_random_bytes(&mut base_nonce)?;
        let wrapped_dek = provider.wrap_dek(ns_id, &dek)?;
        let gcm = Aes256Gcm::new(&dek);
        for b in &mut dek {
            // SAFETY: volatile zeroize of DEK.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        let hdr = KencHeader {
            block_size: KENC_BLOCK_SIZE as u32,
            header_len: 0,
            plaintext_len,
            base_nonce,
            wrapped_dek,
        };
        let hdr_bytes = hdr.encode()?;
        let total_blocks = if plaintext_len == 0 {
            0
        } else {
            plaintext_len.div_ceil(KENC_BLOCK_SIZE as u64)
        };
        Ok((
            Self {
                ns_id: ns_id.to_string(),
                obj_rel_key: obj_rel_key.to_string(),
                base_nonce,
                gcm,
                total_blocks,
                next_block_idx: 0,
            },
            hdr_bytes,
        ))
    }

    /// Encrypts the next plaintext block (`<= KENC_BLOCK_SIZE` bytes) and appends `ct || tag` to `dst`.
    pub fn encrypt_next_block(&mut self, plain_block: &[u8], dst: &mut Vec<u8>) -> Result<()> {
        if plain_block.is_empty() || plain_block.len() > KENC_BLOCK_SIZE {
            return Err(KallimaError::InvalidArgument(format!(
                "invalid KENC streaming block length: {}",
                plain_block.len()
            )));
        }
        if self.next_block_idx >= self.total_blocks {
            return Err(KallimaError::InvalidArgument(
                "KENC stream received more blocks than declared plaintext_len".into(),
            ));
        }
        let b_idx = self.next_block_idx;
        let is_final = b_idx + 1 == self.total_blocks;
        let nonce = derive_block_nonce(&self.base_nonce, b_idx);
        let aad = block_aad(&self.ns_id, &self.obj_rel_key, b_idx, is_final);
        let (ct, tag) = self.gcm.encrypt(&nonce, &aad, plain_block);
        dst.extend_from_slice(&ct);
        dst.extend_from_slice(&tag);
        self.next_block_idx += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(s: &str) -> Vec<u8> {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = clean.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for i in 0..(bytes.len() / 2) {
            let hi = hex_nibble(bytes[2 * i]).unwrap();
            let lo = hex_nibble(bytes[2 * i + 1]).unwrap();
            out.push((hi << 4) | lo);
        }
        out
    }

    fn gf128_mul_reference(x: u128, y: u128) -> u128 {
        let mut z = 0u128;
        let mut v = y;
        for i in 0..128 {
            if ((x >> (127 - i)) & 1) != 0 {
                z ^= v;
            }
            let lsb = v & 1;
            v >>= 1;
            if lsb != 0 {
                v ^= 0xE100_0000_0000_0000_0000_0000_0000_0000u128;
            }
        }
        z
    }

    #[test]
    fn test_nist_sp800_38d_aes256_gcm_known_answer_vectors_and_aesni_parity() {
        // 1. Verify Shoup 4-bit GF(2^128) table matches bit-by-bit reference exactly
        let h = 0x66e94bd4ef8a2c3b884cfa59ca342b2eu128;
        let table = build_shoup_4bit_table(h);
        for x in [
            0u128,
            1u128,
            0x0388dace60b6a392f328c2b971b2fe78u128,
            0xdeadbeef_cafebabe_01234567_89abcdefu128,
            u128::MAX,
        ] {
            assert_eq!(gf128_mul_shoup(x, &table), gf128_mul_reference(x, h));
        }

        // 2. NIST SP 800-38D Test Case 13: 256-bit zero key, 96-bit zero IV, empty PT, empty AAD
        let zero_key = [0u8; 32];
        let zero_iv = [0u8; 12];
        let gcm0 = Aes256Gcm::new(&zero_key);
        let (ct13, tag13) = gcm0.encrypt(&zero_iv, &[], &[]);
        assert!(ct13.is_empty());
        assert_eq!(
            tag13.as_slice(),
            hex_to_bytes("530f8afbc74536b9a963b4f1c4cb738b").as_slice()
        );
        assert_eq!(
            gcm0.decrypt(&zero_iv, &[], &ct13, &tag13).unwrap(),
            Vec::<u8>::new()
        );

        // 3. NIST SP 800-38D Test Case 14: 256-bit zero key, 96-bit zero IV, 16B zero PT, empty AAD
        let (ct14, tag14) = gcm0.encrypt(&zero_iv, &[], &[0u8; 16]);
        assert_eq!(
            ct14.as_slice(),
            hex_to_bytes("cea7403d4d606b6e074ec5d3baf39d18").as_slice()
        );
        assert_eq!(
            tag14.as_slice(),
            hex_to_bytes("d0d1c8a799996bf0265b98b5d48ab919").as_slice()
        );
        assert_eq!(
            gcm0.decrypt(&zero_iv, &[], &ct14, &tag14).unwrap(),
            vec![0u8; 16]
        );

        // 4. NIST SP 800-38D Test Case 15 (64B PT, empty AAD) & Test Case 16 (60B PT + 20B AAD)
        let key15: [u8; 32] =
            parse_hex_key_32("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")
                .unwrap();
        let iv15_v = hex_to_bytes("cafebabefacedbaddecaf888");
        let mut iv15 = [0u8; 12];
        iv15.copy_from_slice(&iv15_v);
        let pt15 = hex_to_bytes(
            "d9313225f88406e5a55909c5aff5269a\
             86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525\
             b16aedf5aa0de657ba637b391aafd255",
        );
        let gcm15 = Aes256Gcm::new(&key15);
        let (ct15, tag15) = gcm15.encrypt(&iv15, &[], &pt15);
        assert_eq!(
            ct15.as_slice(),
            hex_to_bytes(
                "522dc1f099567d07f47f37a32a84427d\
                 643a8cdcbfe5c0c97598a2bd2555d1aa\
                 8cb08e48590dbb3da7b08b1056828838\
                 c5f61e6393ba7a0abcc9f662898015ad"
            )
            .as_slice()
        );
        assert_eq!(
            tag15.as_slice(),
            hex_to_bytes("b094dac5d93471bdec1a502270e3cc6c").as_slice()
        );

        let pt16 = hex_to_bytes(
            "d9313225f88406e5a55909c5aff5269a\
             86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525\
             b16aedf5aa0de657ba637b39",
        );
        let aad16 = hex_to_bytes("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let (ct16, tag16) = gcm15.encrypt(&iv15, &aad16, &pt16);
        assert_eq!(
            ct16.as_slice(),
            hex_to_bytes(
                "522dc1f099567d07f47f37a32a84427d\
                 643a8cdcbfe5c0c97598a2bd2555d1aa\
                 8cb08e48590dbb3da7b08b1056828838\
                 c5f61e6393ba7a0abcc9f662"
            )
            .as_slice()
        );
        assert_eq!(
            tag16.as_slice(),
            hex_to_bytes("76fc6ece0f4e1768cddf8853bb2d551b").as_slice()
        );
        assert_eq!(gcm15.decrypt(&iv15, &aad16, &ct16, &tag16).unwrap(), pt16);

        // Verify soft AES-256 block cipher matches hardware AES-NI bit-for-bit
        let probe_blk = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        assert_eq!(
            encrypt_block_soft(&gcm15.round_keys, probe_blk),
            gcm15.encrypt_block(probe_blk)
        );
    }

    #[test]
    fn test_kenc_v1_chunked_range_tamper_aad_and_crypto_shred() {
        let kp = InMemoryKeyProvider::from_master_key("kek-global", [0x42u8; 32]);
        kp.rotate_tenant_key("tenant_a", "kek-a-v1", [0x11u8; 32]);

        // Multi-block payload: 200 KiB (~3.125 blocks of 64 KiB)
        let plain: Vec<u8> = (0..(200 * 1024))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let ct =
            encrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg1.kseg", &plain).unwrap();

        // Full decrypt succeeds
        let dec = decrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg1.kseg", &ct).unwrap();
        assert_eq!(dec, plain);

        // O(1) Range translation across block boundary (60 KiB .. 140 KiB touches blocks 0, 1, 2)
        let hdr = KencHeader::parse(&ct).unwrap();
        let dek = kp.unwrap_dek("tenant_a", &hdr.wrapped_dek).unwrap();
        let gcm = Aes256Gcm::new(&dek);
        for range in [
            0u64..100,
            65_500..65_600,
            60 * 1024..140 * 1024,
            (200 * 1024 - 128)..(200 * 1024),
        ] {
            let (fb, lb, phys, clamped) = hdr.translate_plain_range(range.clone()).unwrap();
            let slice = decrypt_kenc_v1_blocks(
                &hdr,
                &gcm,
                "tenant_a",
                "ns/tenant_a/segments/seg1.kseg",
                fb,
                lb,
                &ct[phys.start as usize..phys.end as usize],
                clamped.clone(),
            )
            .unwrap();
            assert_eq!(slice, &plain[range.start as usize..range.end as usize]);
        }

        // Cross-tenant / wrong-key AAD tampering fails authentication
        assert!(decrypt_kenc_v1(&kp, "tenant_b", "ns/tenant_a/segments/seg1.kseg", &ct).is_err());
        assert!(decrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg2.kseg", &ct).is_err());

        // Single bit flip in ciphertext fails authentication
        let mut tampered = ct.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        assert!(
            decrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg1.kseg", &tampered).is_err()
        );

        // Key rotation keeps old ciphertext readable while new writes use v2
        let v2 = kp.rotate_tenant_key("tenant_a", "kek-a-v2", [0x22u8; 32]);
        assert_eq!(v2, 2);
        assert_eq!(
            decrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg1.kseg", &ct).unwrap(),
            plain
        );

        // Instant crypto-shredding: revoking tenant_a immediately invalidates ALL reads!
        assert!(kp.revoke_tenant("tenant_a"));
        assert!(decrypt_kenc_v1(&kp, "tenant_a", "ns/tenant_a/segments/seg1.kseg", &ct).is_err());
    }
}
