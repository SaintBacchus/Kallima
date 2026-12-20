//! Adversarial corruption suite for every binary container (see `docs/TESTING.md` §5).
//!
//! Contract under test, for each of `KWAL`, `KDEL`, `.kseg v2` (`KSG2`) and `docs.kcol`:
//! 1. **Truncation** at every byte boundary never panics and is rejected with `CorruptArtifact`
//!    (or another `Err`), never silently accepted.
//! 2. **Bit flips** never panic. Flips inside checksummed regions must be rejected.
//! 3. **Hostile length/offset fields** (`0xFF…` written over every 4-byte window of the header and
//!    trailer) never panic, never over-read and never trigger an allocation larger than the input.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use kallima_core::storage::del_bitmap::DeletionBitmap;
use kallima_core::storage::kcol::{write_kcol, KcolReader};
use kallima_core::storage::kseg::{pack_kseg, unpack_kseg_atomic, SegmentMeta};
use kallima_core::storage::wal::{decode_wal_batch, encode_wal_batch, WalBatch, WalOp};
use kallima_core::types::{AttrValue, DistanceMetric, Document, Filter};
use kallima_core::KallimaError;

fn docs(n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| {
            let mut attributes = BTreeMap::new();
            attributes.insert("category".into(), AttrValue::String(format!("c{}", i % 7)));
            attributes.insert("importance".into(), AttrValue::I64((i % 11) as i64));
            attributes.insert("score".into(), AttrValue::F64(i as f64 * 0.25));
            attributes.insert("verified".into(), AttrValue::Bool(i % 2 == 0));
            attributes.insert(
                "tags".into(),
                AttrValue::StringList(vec![format!("t{}", i % 3), "common".into()]),
            );
            Document {
                id: format!("doc_{i:05}"),
                text: Some(format!("memory {i} 对象存储冷热分离 oat milk cortado")),
                vector: Some((0..8).map(|d| ((i * 31 + d) % 17) as f32 / 17.0).collect()),
                attributes,
                created_at_ms: 1_700_000_000_000 + i as i64,
                updated_at_ms: 1_700_000_000_000 + i as i64,
                expires_at_ms: if i % 5 == 0 {
                    Some(1_800_000_000_000)
                } else {
                    None
                },
            }
        })
        .collect()
}

/// Runs `f` and fails the test if it panics. Returns whether it produced `Ok`.
fn no_panic<T>(what: &str, f: impl FnOnce() -> Result<T, KallimaError>) -> bool {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r.is_ok(),
        Err(_) => panic!("decoder panicked on corrupt input: {what}"),
    }
}

/// Every strict prefix must be rejected without panicking.
fn assert_all_truncations_rejected<T>(
    name: &str,
    bytes: &[u8],
    step: usize,
    decode: impl Fn(&[u8]) -> Result<T, KallimaError>,
) {
    let mut cut = 0;
    while cut < bytes.len() {
        let prefix = &bytes[..cut];
        let ok = no_panic(
            &format!("{name} truncated to {cut}/{}", bytes.len()),
            || decode(prefix),
        );
        assert!(
            !ok,
            "{name} accepted a truncated input ({cut}/{} bytes)",
            bytes.len()
        );
        cut += step;
    }
}

/// Flips every bit of `bytes[range]` (one at a time). Returns how many mutants were still accepted.
fn flip_bits<T>(
    name: &str,
    bytes: &[u8],
    range: std::ops::Range<usize>,
    decode: impl Fn(&[u8]) -> Result<T, KallimaError>,
) -> usize {
    let mut accepted = 0;
    let mut buf = bytes.to_vec();
    for i in range {
        for bit in 0..8 {
            buf[i] ^= 1 << bit;
            if no_panic(&format!("{name} flip byte {i} bit {bit}"), || decode(&buf)) {
                accepted += 1;
            }
            buf[i] ^= 1 << bit;
        }
    }
    accepted
}

/// Overwrites every 4-byte window in `range` with `0xFF` (hostile `u32::MAX` lengths/counts).
fn hostile_windows<T>(
    name: &str,
    bytes: &[u8],
    range: std::ops::Range<usize>,
    decode: impl Fn(&[u8]) -> Result<T, KallimaError>,
) {
    let mut buf = bytes.to_vec();
    for start in range {
        if start + 4 > bytes.len() {
            break;
        }
        buf[start..start + 4].copy_from_slice(&[0xFF; 4]);
        no_panic(&format!("{name} 0xFF window @{start}"), || decode(&buf));
        buf[start..start + 4].copy_from_slice(&bytes[start..start + 4]);
    }
}

// ---------------------------------------------------------------------------------------------
// KWAL
// ---------------------------------------------------------------------------------------------

fn wal_bytes(n_docs: usize) -> Vec<u8> {
    let batch = WalBatch {
        seq: 7,
        written_at_ms: 1_700_000_000_000,
        ops: docs(n_docs)
            .into_iter()
            .map(|document| WalOp::Upsert { document })
            .chain([WalOp::Delete {
                id: "doc_00001".into(),
            }])
            .collect(),
    };
    let (bytes, _crc) = encode_wal_batch(&batch).expect("encode wal");
    bytes.to_vec()
}

#[test]
fn wal_roundtrip_then_every_truncation_is_rejected() {
    for n in [1, 40] {
        // n=40 exceeds the 256-byte threshold and exercises the zstd-framed path.
        let bytes = wal_bytes(n);
        assert!(decode_wal_batch(&bytes).is_ok());
        assert_all_truncations_rejected("KWAL", &bytes, 1, |b| decode_wal_batch(b).map(|_| ()));
    }
}

#[test]
fn wal_every_bit_flip_is_rejected_except_reserved_flag_bits() {
    for n in [1, 40] {
        let bytes = wal_bytes(n);
        // Header bytes 6..8 are `flags`: only bit 0 (zstd) is defined, higher bits are ignored.
        let accepted_header = flip_bits("KWAL header", &bytes, 0..6, |b| {
            decode_wal_batch(b).map(|_| ())
        }) + flip_bits("KWAL len+crc", &bytes, 8..16, |b| {
            decode_wal_batch(b).map(|_| ())
        });
        assert_eq!(accepted_header, 0, "header flips must be rejected");
        let accepted_payload = flip_bits("KWAL payload", &bytes, 16..bytes.len(), |b| {
            decode_wal_batch(b).map(|_| ())
        });
        assert_eq!(
            accepted_payload, 0,
            "CRC32 must reject every payload bit flip"
        );
        // Flag bit 0 flips the framing mode; it must fail cleanly rather than mis-decode.
        let mut buf = bytes.clone();
        buf[6] ^= 1;
        assert!(!no_panic("KWAL zstd flag flip", || decode_wal_batch(&buf).map(|_| ())));
    }
}

#[test]
fn wal_hostile_length_fields_do_not_over_read_or_over_allocate() {
    let bytes = wal_bytes(40);
    hostile_windows("KWAL", &bytes, 0..16, |b| decode_wal_batch(b).map(|_| ()));
    // `payload_len = u32::MAX` must be refused by the length check before any allocation.
    let mut buf = bytes.clone();
    buf[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_wal_batch(&buf),
        Err(KallimaError::CorruptArtifact(_))
    ));
}

#[test]
fn wal_unknown_future_version_is_refused_not_guessed() {
    let mut buf = wal_bytes(3);
    buf[4..6].copy_from_slice(&999u16.to_le_bytes());
    assert!(matches!(
        decode_wal_batch(&buf),
        Err(KallimaError::CorruptArtifact(m)) if m.contains("version")
    ));
}

// ---------------------------------------------------------------------------------------------
// KDEL
// ---------------------------------------------------------------------------------------------

fn kdel_bytes() -> Vec<u8> {
    let mut bm = DeletionBitmap::new();
    for x in [0u32, 7, 42, 4095, (3 << 16) + 19] {
        bm.insert(x);
    }
    for i in 0..5000u32 {
        bm.insert((1 << 16) + (i * 3) % 65536); // forces the dense bitset container
    }
    bm.encode().to_vec()
}

#[test]
fn kdel_truncations_flips_and_hostile_lengths() {
    let bytes = kdel_bytes();
    assert!(DeletionBitmap::decode(&bytes).is_ok());
    assert_all_truncations_rejected("KDEL", &bytes, 1, |b| DeletionBitmap::decode(b).map(|_| ()));
    let accepted = flip_bits("KDEL", &bytes, 0..bytes.len(), |b| {
        DeletionBitmap::decode(b).map(|_| ())
    });
    assert_eq!(accepted, 0, "KDEL CRC must reject every single-bit flip");
    hostile_windows("KDEL", &bytes, 0..bytes.len().min(64), |b| {
        DeletionBitmap::decode(b).map(|_| ())
    });
}

// ---------------------------------------------------------------------------------------------
// docs.kcol
// ---------------------------------------------------------------------------------------------

fn kcol_bytes(dir: &Path) -> Vec<u8> {
    let path = dir.join("docs.kcol");
    write_kcol(&docs(300), &path).expect("write kcol");
    std::fs::read(path).expect("read kcol")
}

/// Opens a possibly-corrupt `docs.kcol` and drives every read path: full materialization,
/// every filter family (bitmap / zone-map / dense column / string-list), aggregation and point loads.
fn open_kcol(dir: &Path, bytes: &[u8]) -> Result<(), KallimaError> {
    let path = dir.join("mutant.kcol");
    std::fs::write(&path, bytes)?;
    let reader = KcolReader::open(&path)?;
    let s = |v: &str| AttrValue::String(v.to_string());
    let filters = [
        Filter::Eq {
            field: "category".into(),
            value: s("c3"),
        },
        Filter::Gte {
            field: "importance".into(),
            value: AttrValue::I64(4),
        },
        Filter::Lt {
            field: "score".into(),
            value: AttrValue::F64(20.0),
        },
        Filter::Eq {
            field: "verified".into(),
            value: AttrValue::Bool(true),
        },
        Filter::Contains {
            field: "tags".into(),
            value: "t1".into(),
        },
        Filter::Prefix {
            field: "category".into(),
            prefix: "c".into(),
        },
        Filter::Regex {
            field: "category".into(),
            pattern: "^c[0-3]$".into(),
        },
        Filter::In {
            field: "category".into(),
            values: vec![s("c1"), s("c5")],
        },
        Filter::Exists {
            field: "score".into(),
        },
    ];
    for f in &filters {
        let bits = reader.evaluate_filter_bitset(Some(f), 1_750_000_000_000)?;
        for field in ["category", "importance", "tags"] {
            reader.aggregate_single_column(field, &bits, field == "tags")?;
        }
    }
    for field in ["category", "importance", "score", "verified", "tags"] {
        for i in (0..reader.len() as u32).step_by(7) {
            reader.load_attr(field, i)?;
        }
    }
    let _ = reader.alive_bitset(1_900_000_000_000);
    reader.read_all_docs().map(|_| ())
}

#[test]
fn kcol_truncations_flips_and_hostile_lengths() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bytes = kcol_bytes(tmp.path());
    assert!(
        open_kcol(tmp.path(), &bytes).is_ok(),
        "pristine kcol must open"
    );

    // Truncations: step through the whole file (the footer/trailer lives at the end).
    let step = (bytes.len() / 600).max(1);
    assert_all_truncations_rejected("docs.kcol", &bytes, step, |b| open_kcol(tmp.path(), b));
    for tail_cut in 1..=64.min(bytes.len()) {
        let prefix = &bytes[..bytes.len() - tail_cut];
        assert!(
            !no_panic(&format!("kcol drop last {tail_cut}"), || open_kcol(
                tmp.path(),
                prefix
            )),
            "kcol accepted a file missing its last {tail_cut} bytes"
        );
    }

    // Bit flips: exhaustive over header and the tail, sampled over the body.
    let hdr = 0..bytes.len().min(48);
    let tail = bytes.len().saturating_sub(96)..bytes.len();
    flip_bits("docs.kcol header", &bytes, hdr, |b| {
        open_kcol(tmp.path(), b)
    });
    flip_bits("docs.kcol tail", &bytes, tail, |b| open_kcol(tmp.path(), b));
    let mut i = 48;
    while i + 96 < bytes.len() {
        flip_bits("docs.kcol body", &bytes, i..i + 1, |b| {
            open_kcol(tmp.path(), b)
        });
        i += (bytes.len() / 150).max(1);
    }

    // Hostile u32::MAX windows over the header and the footer trailer.
    hostile_windows("docs.kcol", &bytes, 0..48, |b| open_kcol(tmp.path(), b));
    hostile_windows(
        "docs.kcol",
        &bytes,
        bytes.len().saturating_sub(96)..bytes.len(),
        |b| open_kcol(tmp.path(), b),
    );
}

// ---------------------------------------------------------------------------------------------
// .kseg v2
// ---------------------------------------------------------------------------------------------

fn kseg_bytes(dir: &Path) -> Vec<u8> {
    let d = docs(120);
    let meta = SegmentMeta {
        schema_version: 2,
        seg_id: "01TESTSEGMENT0000000000000".into(),
        fulltext_engine: "tantivy-split-v1".into(),
        vector_engine: "flat-sq8-v1".into(),
        tokenizer_id: "default".into(),
        doc_count: d.len(),
        vector_count: d.len(),
        vector_dim: Some(8),
        distance_metric: DistanceMetric::Cosine,
        wal_seq: 3,
        built_at_ms: 1_700_000_000_000,
    };
    let out = dir.join("pristine.kseg");
    pack_kseg(&meta, &d, None, None, &out).expect("pack kseg");
    std::fs::read(out).expect("read kseg")
}

fn unpack(dir: &Path, bytes: &[u8]) -> Result<(), KallimaError> {
    let target = dir.join(format!("seg_{}", bytes.len()));
    let _ = std::fs::remove_dir_all(&target);
    unpack_kseg_atomic(bytes, &target).map(|_| ())
}

#[test]
fn kseg_v2_truncations_flips_and_hostile_trailer() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bytes = kseg_bytes(tmp.path());
    assert!(
        unpack(tmp.path(), &bytes).is_ok(),
        "pristine kseg must unpack"
    );

    let step = (bytes.len() / 500).max(1);
    assert_all_truncations_rejected(".kseg v2", &bytes, step, |b| unpack(tmp.path(), b));
    for tail_cut in 1..=48.min(bytes.len()) {
        let prefix = &bytes[..bytes.len() - tail_cut];
        assert!(
            !no_panic(&format!("kseg drop last {tail_cut}"), || unpack(
                tmp.path(),
                prefix
            )),
            "kseg accepted a file missing its last {tail_cut} bytes"
        );
    }

    // The 24-byte trailer and footer JSON are CRC-protected: every flip there must be rejected.
    let trailer = bytes.len() - 24..bytes.len();
    let accepted = flip_bits(".kseg trailer", &bytes, trailer, |b| unpack(tmp.path(), b));
    assert_eq!(
        accepted, 0,
        "a flipped trailer bit must never yield a usable segment"
    );

    // Sampled body flips: must not panic (entry-level CRCs decide accept/reject).
    let mut i = 0;
    let mut accepted_body = 0;
    while i < bytes.len() - 24 {
        accepted_body += flip_bits(".kseg body", &bytes, i..i + 1, |b| unpack(tmp.path(), b));
        i += (bytes.len() / 400).max(1);
    }
    assert_eq!(
        accepted_body, 0,
        "per-entry CRC32 in the KSG2 footer must reject every body bit flip"
    );

    // Hostile footer_offset / footer_len / footer_crc32 fields.
    hostile_windows(
        ".kseg trailer",
        &bytes,
        bytes.len() - 24..bytes.len(),
        |b| unpack(tmp.path(), b),
    );
}

// ---------------------------------------------------------------------------------------------
// Decompression bombs
// ---------------------------------------------------------------------------------------------

/// A CRC-valid KWAL frame whose zstd payload expands far beyond any legitimate batch must be
/// refused with a bounded amount of work/memory instead of being fully inflated.
#[test]
fn wal_zstd_decompression_bomb_is_capped() {
    // 1.2 GiB of zeros compresses to ~40 KiB; streamed so the test itself stays small.
    let mut enc = zstd::stream::write::Encoder::new(Vec::new(), 3).expect("encoder");
    let chunk = vec![0u8; 1 << 20];
    for _ in 0..1200 {
        std::io::Write::write_all(&mut enc, &chunk).expect("write");
    }
    let payload = enc.finish().expect("finish");
    let crc = crc32fast::hash(&payload);
    let mut frame = Vec::new();
    frame.extend_from_slice(b"KWAL");
    frame.extend_from_slice(&1u16.to_le_bytes());
    frame.extend_from_slice(&1u16.to_le_bytes()); // FLAG_ZSTD
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&crc.to_le_bytes());
    frame.extend_from_slice(&payload);
    match decode_wal_batch(&frame) {
        Err(KallimaError::CorruptArtifact(m)) => assert!(m.contains("exceeds"), "{m}"),
        other => panic!("expected CorruptArtifact(exceeds ...), got {other:?}"),
    }
}
