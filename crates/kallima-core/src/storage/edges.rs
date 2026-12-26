//! `edges.kcol` (`KEDG v1`) — Zero-daemon embedded columnar CSR graph store.
//!
//! Optional per-segment `.kseg v2` entry (**0 bytes** when a namespace has no edges):
//! - Sorted UTF-8 Entity & Relation dictionaries (`O(log V)` / `O(log R)` zero-copy lookup)
//! - Forward CSR (`src -> edge_idx`) and Reverse CSR (`dst -> edge_idx`) (`O(1)` adjacency slicing)
//! - Typed columnar edge table (`edge_id`, `src_id`, `rel_id`, `dst_id`, optional `doc_id`, `weight`,
//!   `created_at_ms`, `updated_at_ms`, plus optional bi-temporal `[valid_from_ms, valid_until_ms)`)
//! - Optional sorted `tombstone_edge_ids` (for lossless minor L0 LSM deletes without resurrecting
//!   older immutable segments; purged automatically on `compact_full`)
//! - Full CRC32 Verify-on-Read and atomic `.tmp` + `rename` writer.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;
use ulid::Ulid;

use crate::error::{KallimaError, Result};
use crate::types::EdgeRecord;

pub const KEDG_MAGIC: &[u8; 4] = b"KEDG";
pub const KEDG_VERSION: u32 = 1;
pub const KEDG_HEADER_LEN: usize = 128;
pub const KEDG_TRAILER_LEN: usize = 8;
pub const KEDG_FLAG_HAS_BITEMPORAL: u32 = 1 << 0;
pub const KEDG_FLAG_HAS_TOMBSTONES: u32 = 1 << 1;

#[inline]
fn bit_bytes(n: usize) -> usize {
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
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn write_string_table(buf: &mut Vec<u8>, items: &[&str]) -> Result<(u64, u64)> {
    let offsets_off = buf.len() as u64;
    let mut blob_len: usize = 0;
    for s in items {
        blob_len = blob_len.checked_add(s.len()).ok_or_else(|| {
            KallimaError::InvalidArgument("edges.kcol string table overflow".into())
        })?;
    }
    if blob_len > u32::MAX as usize {
        return Err(KallimaError::InvalidArgument(
            "edges.kcol string blob exceeds u32::MAX".into(),
        ));
    }
    let mut cur = 0u32;
    buf.extend_from_slice(&cur.to_le_bytes());
    for s in items {
        cur = cur.saturating_add(s.len() as u32);
        buf.extend_from_slice(&cur.to_le_bytes());
    }
    let blob_off = buf.len() as u64;
    for s in items {
        buf.extend_from_slice(s.as_bytes());
    }
    Ok((offsets_off, blob_off))
}

/// Atomically writes `edges` and optional LSM `tombstones` to `path` in `KEDG v1` columnar CSR format.
/// Returns exact bytes written on disk.
pub fn write_edges_kcol(edges: &[EdgeRecord], tombstones: &[String], path: &Path) -> Result<u64> {
    write_edges_kcol_metered(edges, tombstones, path, |_| Ok(()))
}

pub(crate) fn write_edges_kcol_metered(
    edges: &[EdgeRecord],
    tombstones: &[String],
    path: &Path,
    extend: impl Fn(u64) -> Result<()>,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    // 1. Canonical sort of edges by `id` for deterministic binary artifacts.
    let mut sorted_edges: Vec<&EdgeRecord> = edges.iter().collect();
    sorted_edges.sort_by(|a, b| a.id.cmp(&b.id));

    let mut entity_set: BTreeSet<&str> = BTreeSet::new();
    let mut rel_set: BTreeSet<&str> = BTreeSet::new();
    let mut has_bitemporal = false;
    for e in &sorted_edges {
        entity_set.insert(e.src.as_str());
        entity_set.insert(e.dst.as_str());
        rel_set.insert(e.rel.as_str());
        if e.has_bitemporal_fields() {
            has_bitemporal = true;
        }
    }

    let entities: Vec<&str> = entity_set.into_iter().collect();
    let rels: Vec<&str> = rel_set.into_iter().collect();
    let ent_map: BTreeMap<&str, u32> = entities
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as u32))
        .collect();
    let rel_map: BTreeMap<&str, u32> = rels
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as u32))
        .collect();

    let mut tomb_set: BTreeSet<&str> = BTreeSet::new();
    for t in tombstones {
        tomb_set.insert(t.as_str());
    }
    let sorted_tombs: Vec<&str> = tomb_set.into_iter().collect();
    let has_tombstones = !sorted_tombs.is_empty();

    let v_count = entities.len();
    let r_count = rels.len();
    let e_count = sorted_edges.len();
    let t_count = sorted_tombs.len();

    let mut src_ids = Vec::with_capacity(e_count);
    let mut rel_ids = Vec::with_capacity(e_count);
    let mut dst_ids = Vec::with_capacity(e_count);
    let mut fwd_deg = vec![0u32; v_count];
    let mut rev_deg = vec![0u32; v_count];

    for e in &sorted_edges {
        let s = *ent_map
            .get(e.src.as_str())
            .ok_or_else(|| KallimaError::CorruptArtifact("missing src entity in dict".into()))?;
        let r = *rel_map
            .get(e.rel.as_str())
            .ok_or_else(|| KallimaError::CorruptArtifact("missing rel in dict".into()))?;
        let d = *ent_map
            .get(e.dst.as_str())
            .ok_or_else(|| KallimaError::CorruptArtifact("missing dst entity in dict".into()))?;
        src_ids.push(s);
        rel_ids.push(r);
        dst_ids.push(d);
        fwd_deg[s as usize] = fwd_deg[s as usize].saturating_add(1);
        rev_deg[d as usize] = rev_deg[d as usize].saturating_add(1);
    }

    // Build Forward & Reverse CSR arrays in O(V + E)
    let mut fwd_offsets = vec![0u32; v_count + 1];
    let mut rev_offsets = vec![0u32; v_count + 1];
    for i in 0..v_count {
        fwd_offsets[i + 1] = fwd_offsets[i].saturating_add(fwd_deg[i]);
        rev_offsets[i + 1] = rev_offsets[i].saturating_add(rev_deg[i]);
    }
    let mut fwd_cursor = fwd_offsets[..v_count].to_vec();
    let mut rev_cursor = rev_offsets[..v_count].to_vec();
    let mut fwd_edges = vec![0u32; e_count];
    let mut rev_edges = vec![0u32; e_count];
    for idx in 0..e_count {
        let s = src_ids[idx] as usize;
        let d = dst_ids[idx] as usize;
        let fp = fwd_cursor[s] as usize;
        fwd_edges[fp] = idx as u32;
        fwd_cursor[s] += 1;
        let rp = rev_cursor[d] as usize;
        rev_edges[rp] = idx as u32;
        rev_cursor[d] += 1;
    }

    // Assemble payload buffer starting with 128-byte header placeholder
    let mut buf: Vec<u8> = Vec::with_capacity(KEDG_HEADER_LEN + e_count * 64 + KEDG_TRAILER_LEN);
    buf.resize(KEDG_HEADER_LEN, 0);

    // Sections 0..1: Entities
    let (ent_offsets_off, ent_blob_off) = write_string_table(&mut buf, &entities)?;
    // Sections 2..3: Relations
    let (rel_offsets_off, rel_blob_off) = write_string_table(&mut buf, &rels)?;

    // Section 4: Forward CSR
    let fwd_csr_off = buf.len() as u64;
    for &o in &fwd_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    for &ei in &fwd_edges {
        buf.extend_from_slice(&ei.to_le_bytes());
    }

    // Section 5: Reverse CSR
    let rev_csr_off = buf.len() as u64;
    for &o in &rev_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    for &ei in &rev_edges {
        buf.extend_from_slice(&ei.to_le_bytes());
    }

    // Section 6: Edge IDs string table
    let edge_id_strs: Vec<&str> = sorted_edges.iter().map(|e| e.id.as_str()).collect();
    let (edge_ids_off, _) = write_string_table(&mut buf, &edge_id_strs)?;

    // Section 7: Fixed-width typed edge columns
    let edge_cols_off = buf.len() as u64;
    for &s in &src_ids {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for &r in &rel_ids {
        buf.extend_from_slice(&r.to_le_bytes());
    }
    for &d in &dst_ids {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    for e in &sorted_edges {
        buf.extend_from_slice(&e.weight.to_le_bytes());
    }
    for e in &sorted_edges {
        buf.extend_from_slice(&e.created_at_ms.to_le_bytes());
    }
    for e in &sorted_edges {
        buf.extend_from_slice(&e.updated_at_ms.to_le_bytes());
    }

    // Section 8: Optional doc_id bitset + string table
    let doc_ids_off = buf.len() as u64;
    let mut has_doc_bits = vec![0u8; bit_bytes(e_count)];
    let mut doc_id_strs: Vec<&str> = Vec::with_capacity(e_count);
    for (i, e) in sorted_edges.iter().enumerate() {
        if let Some(ref did) = e.doc_id {
            set_bit(&mut has_doc_bits, i);
            doc_id_strs.push(did.as_str());
        } else {
            doc_id_strs.push("");
        }
    }
    buf.extend_from_slice(&has_doc_bits);
    let _ = write_string_table(&mut buf, &doc_id_strs)?;

    // Section 9: Optional Bi-Temporal columns (0 bytes when unused!)
    let bitemp_off = buf.len() as u64;
    if has_bitemporal {
        let mut has_vf = vec![0u8; bit_bytes(e_count)];
        let mut has_vu = vec![0u8; bit_bytes(e_count)];
        for (i, e) in sorted_edges.iter().enumerate() {
            if e.valid_from_ms.is_some() {
                set_bit(&mut has_vf, i);
            }
            if e.valid_until_ms.is_some() {
                set_bit(&mut has_vu, i);
            }
        }
        buf.extend_from_slice(&has_vf);
        for e in &sorted_edges {
            buf.extend_from_slice(&e.valid_from_ms.unwrap_or(0).to_le_bytes());
        }
        buf.extend_from_slice(&has_vu);
        for e in &sorted_edges {
            buf.extend_from_slice(&e.valid_until_ms.unwrap_or(0).to_le_bytes());
        }
    }

    // Section 10: Optional sorted tombstones (0 bytes when empty!)
    let tomb_off = buf.len() as u64;
    if has_tombstones {
        let _ = write_string_table(&mut buf, &sorted_tombs)?;
    }

    let end_off = buf.len() as u64;

    // Populate 128-byte header
    let mut flags = 0u32;
    if has_bitemporal {
        flags |= KEDG_FLAG_HAS_BITEMPORAL;
    }
    if has_tombstones {
        flags |= KEDG_FLAG_HAS_TOMBSTONES;
    }
    buf[0..4].copy_from_slice(KEDG_MAGIC);
    buf[4..8].copy_from_slice(&KEDG_VERSION.to_le_bytes());
    buf[8..12].copy_from_slice(&flags.to_le_bytes());
    buf[12..16].copy_from_slice(&(v_count as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(r_count as u32).to_le_bytes());
    buf[20..24].copy_from_slice(&(e_count as u32).to_le_bytes());
    buf[24..28].copy_from_slice(&(t_count as u32).to_le_bytes());
    buf[28..32].copy_from_slice(&0u32.to_le_bytes());

    let section_offs: [u64; 12] = [
        ent_offsets_off,
        ent_blob_off,
        rel_offsets_off,
        rel_blob_off,
        fwd_csr_off,
        rev_csr_off,
        edge_ids_off,
        edge_cols_off,
        doc_ids_off,
        bitemp_off,
        tomb_off,
        end_off,
    ];
    for (idx, off) in section_offs.iter().enumerate() {
        let pos = 32 + idx * 8;
        buf[pos..pos + 8].copy_from_slice(&off.to_le_bytes());
    }

    let crc = crc32fast::hash(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(KEDG_MAGIC);

    // The complete encoded length is known before the temporary file exists.
    extend(buf.len() as u64)?;
    // Atomic write via temp file + rename
    let tmp = path.with_file_name(format!(".tmp_edges_{}", Ulid::new()));
    let write_res = (|| -> Result<u64> {
        let mut w = BufWriter::with_capacity(64 * 1024, File::create(&tmp)?);
        w.write_all(&buf)?;
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(buf.len() as u64)
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Zero-copy `mmap`-backed reader for `edges.kcol` (`KEDG v1`).
/// Verifies full file CRC32 and section bounds on open (zero panics on corrupted artifacts).
pub struct EdgesKcolReader {
    mmap: Mmap,
    flags: u32,
    num_entities: usize,
    num_rels: usize,
    num_edges: usize,
    num_tombstones: usize,
    ent_offsets_off: usize,
    ent_blob_off: usize,
    rel_offsets_off: usize,
    rel_blob_off: usize,
    fwd_csr_off: usize,
    rev_csr_off: usize,
    edge_ids_off: usize,
    edge_cols_off: usize,
    doc_ids_off: usize,
    bitemp_off: usize,
    tomb_off: usize,
    reservation: Option<crate::runtime::MemoryReservation>,
    _file_guard: Option<Box<dyn Send + Sync>>,
}

impl EdgesKcolReader {
    // An Arc to this reader may outlive its enclosing segment. Keep the
    // owner's guard until after the mmap drops, without knowing its type.
    pub(crate) fn hold_file(mut self, guard: impl Send + Sync + 'static) -> Self {
        self._file_guard = Some(Box::new(guard));
        self
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::open_inner(path, None)
    }

    pub(crate) fn open_accounted(
        path: &Path,
        memory: &std::sync::Arc<crate::runtime::MemoryManager>,
        pool: crate::runtime::MemoryPoolKind,
    ) -> Result<Self> {
        let reservation =
            memory.try_reserve(pool, super::kcol::mapped_bytes(fs::metadata(path)?.len()))?;
        Self::open_inner(path, Some(reservation))
    }

    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.reservation.as_ref().map_or(0, |guard| guard.bytes())
    }

    fn open_inner(
        path: &Path,
        reservation: Option<crate::runtime::MemoryReservation>,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < KEDG_HEADER_LEN + KEDG_TRAILER_LEN {
            return Err(KallimaError::CorruptArtifact(
                "truncated edges.kcol file".into(),
            ));
        }
        // SAFETY: `edges.kcol` inside an unpacked immutable segment dir is written atomically and never mutated.
        let mmap = unsafe { Mmap::map(&file)? };
        if &mmap[0..4] != KEDG_MAGIC || &mmap[len - 4..len] != KEDG_MAGIC {
            return Err(KallimaError::CorruptArtifact(
                "invalid edges.kcol KEDG magic".into(),
            ));
        }
        let version = read_u32_le(&mmap, 4);
        if version != KEDG_VERSION {
            return Err(KallimaError::CorruptArtifact(format!(
                "unsupported edges.kcol version {version}"
            )));
        }
        let expected_crc = read_u32_le(&mmap, len - KEDG_TRAILER_LEN);
        let actual_crc = crc32fast::hash(&mmap[..len - KEDG_TRAILER_LEN]);
        if actual_crc != expected_crc {
            return Err(KallimaError::CorruptArtifact(format!(
                "edges.kcol CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            )));
        }

        let flags = read_u32_le(&mmap, 8);
        let num_entities = read_u32_le(&mmap, 12) as usize;
        let num_rels = read_u32_le(&mmap, 16) as usize;
        let num_edges = read_u32_le(&mmap, 20) as usize;
        let num_tombstones = read_u32_le(&mmap, 24) as usize;

        let mut offs = [0usize; 12];
        for (i, slot) in offs.iter_mut().enumerate() {
            let v = read_u64_le(&mmap, 32 + i * 8);
            if v as usize > len - KEDG_TRAILER_LEN {
                return Err(KallimaError::CorruptArtifact(
                    "edges.kcol section offset out of bounds".into(),
                ));
            }
            *slot = v as usize;
        }
        if offs[11] != len - KEDG_TRAILER_LEN {
            return Err(KallimaError::CorruptArtifact(
                "edges.kcol end offset mismatch".into(),
            ));
        }
        // Basic monotonic & table bounds validation
        for w in offs.windows(2) {
            if w[0] > w[1] {
                return Err(KallimaError::CorruptArtifact(
                    "edges.kcol non-monotonic section offsets".into(),
                ));
            }
        }
        let payload_end = offs[11];
        let need_fwd = (num_entities + 1) * 4 + num_edges * 4;
        if offs[4].saturating_add(need_fwd) > payload_end
            || offs[5].saturating_add(need_fwd) > payload_end
        {
            return Err(KallimaError::CorruptArtifact(
                "edges.kcol CSR bounds out of range".into(),
            ));
        }
        let need_cols = num_edges.saturating_mul(4 * 4 + 8 * 2);
        if offs[7].saturating_add(need_cols) > payload_end {
            return Err(KallimaError::CorruptArtifact(
                "edges.kcol edge columns out of range".into(),
            ));
        }
        if (flags & KEDG_FLAG_HAS_BITEMPORAL) != 0 {
            let need_bt = (bit_bytes(num_edges) + num_edges * 8) * 2;
            if offs[9].saturating_add(need_bt) > payload_end {
                return Err(KallimaError::CorruptArtifact(
                    "edges.kcol bi-temporal section truncated".into(),
                ));
            }
        }

        Ok(Self {
            mmap,
            flags,
            num_entities,
            num_rels,
            num_edges,
            num_tombstones,
            ent_offsets_off: offs[0],
            ent_blob_off: offs[1],
            rel_offsets_off: offs[2],
            rel_blob_off: offs[3],
            fwd_csr_off: offs[4],
            rev_csr_off: offs[5],
            edge_ids_off: offs[6],
            edge_cols_off: offs[7],
            doc_ids_off: offs[8],
            bitemp_off: offs[9],
            tomb_off: offs[10],
            reservation,
            _file_guard: None,
        })
    }

    #[inline]
    pub fn num_entities(&self) -> usize {
        self.num_entities
    }

    #[inline]
    pub fn num_rels(&self) -> usize {
        self.num_rels
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    #[inline]
    pub fn num_tombstones(&self) -> usize {
        self.num_tombstones
    }

    #[inline]
    pub fn has_bitemporal(&self) -> bool {
        (self.flags & KEDG_FLAG_HAS_BITEMPORAL) != 0
    }

    #[inline]
    fn read_str_from_table(&self, offsets_off: usize, blob_off: usize, idx: usize) -> &str {
        let s = read_u32_le(&self.mmap, offsets_off + idx * 4) as usize;
        let e = read_u32_le(&self.mmap, offsets_off + (idx + 1) * 4) as usize;
        std::str::from_utf8(&self.mmap[blob_off + s..blob_off + e]).unwrap_or("")
    }

    #[inline]
    pub fn entity_name(&self, ent_id: u32) -> &str {
        self.read_str_from_table(self.ent_offsets_off, self.ent_blob_off, ent_id as usize)
    }

    #[inline]
    pub fn rel_name(&self, rel_id: u32) -> &str {
        self.read_str_from_table(self.rel_offsets_off, self.rel_blob_off, rel_id as usize)
    }

    /// O(log V) zero-copy binary search over the sorted entity dictionary.
    pub fn entity_id(&self, name: &str) -> Option<u32> {
        let mut lo = 0usize;
        let mut hi = self.num_entities;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.entity_name(mid as u32).cmp(name) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    /// O(log R) zero-copy binary search over the sorted relation dictionary.
    pub fn rel_id(&self, name: &str) -> Option<u32> {
        let mut lo = 0usize;
        let mut hi = self.num_rels;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.rel_name(mid as u32).cmp(name) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    /// O(log T) zero-copy binary search over optional sorted tombstone edge IDs.
    pub fn is_tombstoned(&self, edge_id: &str) -> bool {
        if self.num_tombstones == 0 || (self.flags & KEDG_FLAG_HAS_TOMBSTONES) == 0 {
            return false;
        }
        let blob_off = self.tomb_off + (self.num_tombstones + 1) * 4;
        let mut lo = 0usize;
        let mut hi = self.num_tombstones;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self
                .read_str_from_table(self.tomb_off, blob_off, mid)
                .cmp(edge_id)
            {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    }

    /// O(1) outgoing edge index iterator from Forward CSR for `ent_id`.
    pub fn outgoing_edges(&self, ent_id: u32) -> Vec<u32> {
        let idx = ent_id as usize;
        if idx >= self.num_entities {
            return Vec::new();
        }
        let start = read_u32_le(&self.mmap, self.fwd_csr_off + idx * 4) as usize;
        let end = read_u32_le(&self.mmap, self.fwd_csr_off + (idx + 1) * 4) as usize;
        let edges_base = self.fwd_csr_off + (self.num_entities + 1) * 4;
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for p in start..end {
            out.push(read_u32_le(&self.mmap, edges_base + p * 4));
        }
        out
    }

    /// O(1) incoming edge index iterator from Reverse CSR for `ent_id`.
    pub fn incoming_edges(&self, ent_id: u32) -> Vec<u32> {
        let idx = ent_id as usize;
        if idx >= self.num_entities {
            return Vec::new();
        }
        let start = read_u32_le(&self.mmap, self.rev_csr_off + idx * 4) as usize;
        let end = read_u32_le(&self.mmap, self.rev_csr_off + (idx + 1) * 4) as usize;
        let edges_base = self.rev_csr_off + (self.num_entities + 1) * 4;
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for p in start..end {
            out.push(read_u32_le(&self.mmap, edges_base + p * 4));
        }
        out
    }

    /// Hydrates a single typed [`EdgeRecord`] at `edge_idx` from the mmap'd columnar edge table.
    pub fn edge_record(&self, edge_idx: u32) -> Option<EdgeRecord> {
        let i = edge_idx as usize;
        if i >= self.num_edges {
            return None;
        }
        let e = self.num_edges;
        let id_blob_off = self.edge_ids_off + (e + 1) * 4;
        let id = self
            .read_str_from_table(self.edge_ids_off, id_blob_off, i)
            .to_string();

        let src_off = self.edge_cols_off;
        let rel_off = src_off + e * 4;
        let dst_off = rel_off + e * 4;
        let w_off = dst_off + e * 4;
        let cr_off = w_off + e * 4;
        let up_off = cr_off + e * 8;

        let src_id = read_u32_le(&self.mmap, src_off + i * 4);
        let rel_id = read_u32_le(&self.mmap, rel_off + i * 4);
        let dst_id = read_u32_le(&self.mmap, dst_off + i * 4);
        let weight = read_f32_le(&self.mmap, w_off + i * 4);
        let created_at_ms = read_i64_le(&self.mmap, cr_off + i * 8);
        let updated_at_ms = read_i64_le(&self.mmap, up_off + i * 8);

        let bb = bit_bytes(e);
        let has_doc = get_bit(&self.mmap[self.doc_ids_off..self.doc_ids_off + bb], i);
        let doc_id = if has_doc {
            let doc_offs_off = self.doc_ids_off + bb;
            let doc_blob_off = doc_offs_off + (e + 1) * 4;
            Some(
                self.read_str_from_table(doc_offs_off, doc_blob_off, i)
                    .to_string(),
            )
        } else {
            None
        };

        let (valid_from_ms, valid_until_ms) = if self.has_bitemporal() {
            let vf_bits_off = self.bitemp_off;
            let vf_vals_off = vf_bits_off + bb;
            let vu_bits_off = vf_vals_off + e * 8;
            let vu_vals_off = vu_bits_off + bb;
            let vf = if get_bit(&self.mmap[vf_bits_off..vf_bits_off + bb], i) {
                Some(read_i64_le(&self.mmap, vf_vals_off + i * 8))
            } else {
                None
            };
            let vu = if get_bit(&self.mmap[vu_bits_off..vu_bits_off + bb], i) {
                Some(read_i64_le(&self.mmap, vu_vals_off + i * 8))
            } else {
                None
            };
            (vf, vu)
        } else {
            (None, None)
        };

        Some(EdgeRecord {
            id,
            src: self.entity_name(src_id).to_string(),
            rel: self.rel_name(rel_id).to_string(),
            dst: self.entity_name(dst_id).to_string(),
            doc_id,
            weight,
            valid_from_ms,
            valid_until_ms,
            created_at_ms,
            updated_at_ms,
        })
    }

    pub fn all_edges(&self) -> Vec<EdgeRecord> {
        let mut out = Vec::with_capacity(self.num_edges);
        for i in 0..self.num_edges {
            if let Some(e) = self.edge_record(i as u32) {
                out.push(e);
            }
        }
        out
    }

    pub fn all_tombstones(&self) -> Vec<String> {
        if self.num_tombstones == 0 || (self.flags & KEDG_FLAG_HAS_TOMBSTONES) == 0 {
            return Vec::new();
        }
        let blob_off = self.tomb_off + (self.num_tombstones + 1) * 4;
        let mut out = Vec::with_capacity(self.num_tombstones);
        for i in 0..self.num_tombstones {
            out.push(
                self.read_str_from_table(self.tomb_off, blob_off, i)
                    .to_string(),
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edges_kcol_roundtrip_csr_bitemporal_tombstones_and_crc() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("edges.kcol");
        let edges = vec![
            EdgeRecord {
                id: "e1".into(),
                src: "Alice".into(),
                rel: "works_at".into(),
                dst: "Acme".into(),
                doc_id: Some("doc_1".into()),
                weight: 0.9,
                valid_from_ms: Some(1_000),
                valid_until_ms: Some(5_000),
                created_at_ms: 1_000,
                updated_at_ms: 1_000,
            },
            EdgeRecord {
                id: "e2".into(),
                src: "Acme".into(),
                rel: "located_in".into(),
                dst: "Shanghai".into(),
                doc_id: Some("doc_2".into()),
                weight: 0.8,
                valid_from_ms: Some(1_000),
                valid_until_ms: None,
                created_at_ms: 1_200,
                updated_at_ms: 1_200,
            },
            EdgeRecord {
                id: "e3".into(),
                src: "Bob".into(),
                rel: "works_at".into(),
                dst: "Acme".into(),
                doc_id: None,
                weight: 1.0,
                valid_from_ms: None,
                valid_until_ms: None,
                created_at_ms: 1_500,
                updated_at_ms: 1_500,
            },
        ];
        let tombs = vec!["e_deleted".to_string()];

        let bytes = write_edges_kcol(&edges, &tombs, &path).expect("write edges.kcol");
        assert!(bytes > KEDG_HEADER_LEN as u64);

        let reader = EdgesKcolReader::open(&path).expect("open edges.kcol");
        assert_eq!(reader.num_entities(), 4);
        assert_eq!(reader.num_rels(), 2);
        assert_eq!(reader.num_edges(), 3);
        assert_eq!(reader.num_tombstones(), 1);
        assert!(reader.has_bitemporal());
        assert!(reader.is_tombstoned("e_deleted"));
        assert!(!reader.is_tombstoned("e1"));

        let alice_id = reader.entity_id("Alice").expect("Alice");
        let fwd = reader.outgoing_edges(alice_id);
        assert_eq!(fwd.len(), 1);
        let e1 = reader.edge_record(fwd[0]).expect("e1");
        assert_eq!(e1, edges[0]);

        let acme_id = reader.entity_id("Acme").expect("Acme");
        let rev = reader.incoming_edges(acme_id);
        assert_eq!(rev.len(), 2);
        let all = reader.all_edges();
        assert_eq!(all, edges);
        assert_eq!(reader.all_tombstones(), tombs);

        // Tamper 1 byte -> CRC32 Verify-on-Read MUST reject!
        let mut raw = fs::read(&path).expect("read");
        raw[KEDG_HEADER_LEN + 2] ^= 0xFF;
        fs::write(&path, &raw).expect("tamper");
        assert!(EdgesKcolReader::open(&path).is_err());
    }
}
