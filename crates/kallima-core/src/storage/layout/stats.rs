//! Compact Per-Column Statistics (`10-bit HyperLogLog NDV` + `Top-16 MCV` + `null_fraction` + `min/max`)
//! embedded inside `KCOL v1`/`KCOL v2` footers (zero extra RTT on cold reads!).
//!
//! - **HyperLogLog (p = 10, m = 1,024 registers)**: `~1 KiB` binary sketch (~3.25% standard error),
//!   order-independent & mergeable across tiered LSM segments in `O(1024)` via register-wise `max`.
//!   Serialized compactly as sparse `(idx, val)` pairs when sparse (`< 256` active registers) or
//!   dense zero-dependency Base64 (`1,368` chars) when populated.
//! - **Top-16 Most Common Values (MCV)**: exact counts for low-cardinality columns (`<= 4,096` distinct)
//!   and bounded `O(1)` Space-Saving heavy-hitter tracking for high-cardinality columns (2C2G safe).

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::dtype::ScalarValue;
use crate::types::{AttrValue, Document};

/// HyperLogLog precision (`p = 10` -> `m = 1,024` 1-byte registers = `1 KiB`).
pub const HLL_PRECISION: u32 = 10;
pub const HLL_REGISTERS: usize = 1 << HLL_PRECISION; // 1024
/// Maximum number of Most Common Values stored in each column's footer stats.
pub const MCV_MAX_ENTRIES: usize = 16;
/// Exact counting switchover threshold before falling back to bounded Space-Saving heavy hitters.
const MCV_EXACT_LIMIT: usize = 4096;
/// Bounded Space-Saving capacity for high-cardinality streams (keeps build RAM strictly O(1)).
const MCV_SPACE_SAVING_CAP: usize = 64;

/// Compact 10-bit HyperLogLog sketch (`1,024` registers = `1 KiB` raw).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HyperLogLog10 {
    registers: Vec<u8>,
}

impl Default for HyperLogLog10 {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperLogLog10 {
    pub fn new() -> Self {
        Self {
            registers: vec![0u8; HLL_REGISTERS],
        }
    }

    pub fn from_registers(registers: Vec<u8>) -> Self {
        let mut regs = vec![0u8; HLL_REGISTERS];
        let n = registers.len().min(HLL_REGISTERS);
        regs[..n].copy_from_slice(&registers[..n]);
        Self { registers: regs }
    }

    #[inline]
    pub fn registers(&self) -> &[u8] {
        &self.registers
    }

    /// Inserts a pre-hashed 64-bit uniform hash value into the 10-bit HLL register table.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        let idx = (hash >> (64 - HLL_PRECISION)) as usize;
        let rem = hash << HLL_PRECISION;
        // Remaining width is 54 bits, so rank rho is in 1..=55.
        let max_rank = (64 - HLL_PRECISION + 1) as u8;
        let rho = (rem.leading_zeros() as u8).saturating_add(1).min(max_rank);
        if let Some(slot) = self.registers.get_mut(idx) {
            if rho > *slot {
                *slot = rho;
            }
        }
    }

    /// Inserts a canonical [`ScalarValue`] (no-op for `Null`).
    #[inline]
    pub fn insert_scalar(&mut self, val: &ScalarValue) {
        if matches!(val, ScalarValue::Null) {
            return;
        }
        self.insert_hash(hash_scalar_deterministic(val));
    }

    /// Inserts a canonical [`AttrValue`] (for `StringList`, hashes each list element).
    #[inline]
    pub fn insert_attr(&mut self, val: &AttrValue) {
        match val {
            AttrValue::StringList(items) => {
                for item in items {
                    self.insert_hash(hash_str_deterministic(item));
                }
            }
            other => {
                self.insert_scalar(&ScalarValue::from(other.clone()));
            }
        }
    }

    /// Merges `other` into `self` in-place via register-wise `max` (`O(1024)`).
    pub fn merge_in_place(&mut self, other: &Self) {
        for (dst, &src) in self.registers.iter_mut().zip(other.registers.iter()) {
            if src > *dst {
                *dst = src;
            }
        }
    }

    /// Returns a merged [`HyperLogLog10`] combining `self` and `other`.
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.merge_in_place(other);
        out
    }

    /// Returns the bias-corrected approximate distinct count (NDV).
    pub fn estimate(&self) -> f64 {
        let m = HLL_REGISTERS as f64;
        // Standard Flajolet alpha_m for m = 1024.
        let alpha_m = 0.7213 / (1.0 + 1.079 / m);
        let mut inv_sum = 0.0f64;
        let mut zero_regs = 0usize;
        for &r in &self.registers {
            if r == 0 {
                zero_regs += 1;
                inv_sum += 1.0;
            } else {
                inv_sum += f64::from_bits(((1023u64).saturating_sub(r as u64)) << 52);
            }
        }
        if zero_regs == HLL_REGISTERS {
            return 0.0;
        }
        let raw = alpha_m * m * m / inv_sum;
        // LinearCounting small-range correction when raw <= 2.5 * m and empty registers exist.
        if raw <= 2.5 * m && zero_regs > 0 {
            m * (m / (zero_regs as f64)).ln()
        } else {
            raw
        }
    }
}

/// Wire representation for compact JSON serialization of [`HyperLogLog10`].
#[derive(Serialize, Deserialize)]
#[serde(tag = "enc", content = "data", rename_all = "snake_case")]
enum HllWire {
    /// Sparse list of `(register_index, value)` pairs for low-cardinality columns.
    Sparse(Vec<(u16, u8)>),
    /// Standard Base64 of all `1,024` register bytes (`1,368` ASCII chars) for dense columns.
    DenseB64(String),
}

impl Serialize for HyperLogLog10 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let non_zero = self.registers.iter().filter(|&&r| r != 0).count();
        if non_zero < 220 {
            let mut pairs = Vec::with_capacity(non_zero);
            for (idx, &val) in self.registers.iter().enumerate() {
                if val != 0 {
                    pairs.push((idx as u16, val));
                }
            }
            HllWire::Sparse(pairs).serialize(serializer)
        } else {
            HllWire::DenseB64(encode_base64(&self.registers)).serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for HyperLogLog10 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = HllWire::deserialize(deserializer)?;
        let mut regs = vec![0u8; HLL_REGISTERS];
        match wire {
            HllWire::Sparse(pairs) => {
                for (idx, val) in pairs {
                    if let Some(slot) = regs.get_mut(idx as usize) {
                        *slot = val;
                    }
                }
            }
            HllWire::DenseB64(b64) => {
                let decoded = decode_base64(&b64).map_err(serde::de::Error::custom)?;
                let n = decoded.len().min(HLL_REGISTERS);
                regs[..n].copy_from_slice(&decoded[..n]);
            }
        }
        Ok(Self { registers: regs })
    }
}

/// One Top-K Most Common Value entry inside [`ColumnStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McvEntry {
    pub value: ScalarValue,
    pub frequency: u64,
}

/// Per-column lightweight statistics embedded in `KCOL v1` / `KCOL v2` footers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnStats {
    pub total_rows: u64,
    pub null_count: u64,
    pub hll: HyperLogLog10,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcv: Vec<McvEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_value: Option<ScalarValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_value: Option<ScalarValue>,
    #[serde(default)]
    pub has_bitmap_index: bool,
    #[serde(default)]
    pub has_zonemap: bool,
}

impl ColumnStats {
    /// Approximate distinct count (NDV), clamped cleanly to `[0, non_null_rows]`.
    #[inline]
    pub fn ndv(&self) -> f64 {
        let non_null = self.total_rows.saturating_sub(self.null_count);
        if non_null == 0 {
            return 0.0;
        }
        let est = self.hll.estimate();
        // If MCV already accounts for all non-null rows, we know exact NDV = mcv.len().
        let mcv_sum: u64 = self.mcv.iter().map(|e| e.frequency).sum();
        if !self.mcv.is_empty() && mcv_sum >= non_null {
            return self.mcv.len() as f64;
        }
        est.clamp(self.mcv.len().max(1) as f64, non_null as f64)
    }

    /// Fraction of rows where this column is `NULL` / absent (`[0.0, 1.0]`).
    #[inline]
    pub fn null_fraction(&self) -> f64 {
        if self.total_rows == 0 {
            0.0
        } else {
            (self.null_count as f64 / self.total_rows as f64).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn non_null_rows(&self) -> u64 {
        self.total_rows.saturating_sub(self.null_count)
    }

    /// Merges two segment-level [`ColumnStats`] in `O(1024)` (order-independent!).
    pub fn merge(&self, other: &Self) -> Self {
        let total_rows = self.total_rows.saturating_add(other.total_rows);
        let null_count = self.null_count.saturating_add(other.null_count);
        let hll = self.hll.merge(&other.hll);

        // Merge MCV frequency tables using canonical string key grouping.
        let mut combined: Vec<McvEntry> = Vec::with_capacity(self.mcv.len() + other.mcv.len());
        for entry in self.mcv.iter().chain(other.mcv.iter()) {
            if let Some(existing) = combined
                .iter_mut()
                .find(|e| e.value.cmp_canonical(&entry.value, false, false) == Ordering::Equal)
            {
                existing.frequency = existing.frequency.saturating_add(entry.frequency);
            } else {
                combined.push(entry.clone());
            }
        }
        combined.sort_by(|a, b| {
            b.frequency
                .cmp(&a.frequency)
                .then_with(|| a.value.cmp_canonical(&b.value, false, false))
        });
        combined.truncate(MCV_MAX_ENTRIES);

        let min_value = match (&self.min_value, &other.min_value) {
            (Some(a), Some(b)) => Some(if a.cmp_canonical(b, false, false) != Ordering::Greater {
                a.clone()
            } else {
                b.clone()
            }),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        let max_value = match (&self.max_value, &other.max_value) {
            (Some(a), Some(b)) => Some(if a.cmp_canonical(b, false, false) != Ordering::Less {
                a.clone()
            } else {
                b.clone()
            }),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };

        Self {
            total_rows,
            null_count,
            hll,
            mcv: combined,
            min_value,
            max_value,
            has_bitmap_index: self.has_bitmap_index || other.has_bitmap_index,
            has_zonemap: self.has_zonemap || other.has_zonemap,
        }
    }

    /// Estimates selectivity of `col = val` in `[0.0, 1.0]` using MCV exact frequency + HLL NDV + min/max bounds.
    pub fn estimate_eq(&self, val: &ScalarValue) -> f64 {
        if self.total_rows == 0 || matches!(val, ScalarValue::Null) {
            return 0.0;
        }
        let non_null = self.non_null_rows();
        if non_null == 0 {
            return 0.0;
        }
        // Check exact MCV table first.
        if let Some(hit) = self.mcv.iter().find(|e| scalar_eq_loose(&e.value, val)) {
            return (hit.frequency as f64 / self.total_rows as f64).clamp(0.0, 1.0);
        }
        // Outside global min/max range -> selectivity is 0!
        if let Some(ref min_v) = self.min_value {
            if cmp_numeric_or_canonical(val, min_v) == Some(Ordering::Less) {
                return 0.0;
            }
        }
        if let Some(ref max_v) = self.max_value {
            if cmp_numeric_or_canonical(val, max_v) == Some(Ordering::Greater) {
                return 0.0;
            }
        }
        // Remaining uniform probability after subtracting MCV mass.
        let mcv_freq: u64 = self.mcv.iter().map(|e| e.frequency).sum();
        if mcv_freq >= non_null {
            // MCV covers 100% of observed values and `val` was not present!
            return 0.0;
        }
        let rem_rows = non_null.saturating_sub(mcv_freq) as f64;
        let ndv = self.ndv();
        let rem_ndv = (ndv - self.mcv.len() as f64).max(1.0);
        let est_matches = (rem_rows / rem_ndv).max(1.0);
        (est_matches / self.total_rows as f64).clamp(0.0, 1.0)
    }

    /// Estimates selectivity of `col IN (vals...)`.
    pub fn estimate_in(&self, vals: &[ScalarValue]) -> f64 {
        if self.total_rows == 0 || vals.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f64;
        for v in vals {
            sum += self.estimate_eq(v);
        }
        let max_non_null = 1.0 - self.null_fraction();
        sum.clamp(0.0, max_non_null)
    }

    /// Estimates selectivity of a numeric/ordered range predicate `[low, high]`.
    pub fn estimate_range(
        &self,
        low: Option<(&ScalarValue, bool)>,
        high: Option<(&ScalarValue, bool)>,
    ) -> f64 {
        if self.total_rows == 0 {
            return 0.0;
        }
        let non_null_frac = 1.0 - self.null_fraction();
        if non_null_frac <= 0.0 {
            return 0.0;
        }

        // Fast empty-range rejection against min/max bounds.
        if let (Some((lo, lo_inc)), Some(ref max_v)) = (low, &self.max_value) {
            if let Some(ord) = cmp_numeric_or_canonical(lo, max_v) {
                if ord == Ordering::Greater || (ord == Ordering::Equal && !lo_inc) {
                    return 0.0;
                }
            }
        }
        if let (Some((hi, hi_inc)), Some(ref min_v)) = (high, &self.min_value) {
            if let Some(ord) = cmp_numeric_or_canonical(hi, min_v) {
                if ord == Ordering::Less || (ord == Ordering::Equal && !hi_inc) {
                    return 0.0;
                }
            }
        }

        // Linear interpolation when numeric bounds are available.
        if let (Some(min_f), Some(max_f)) = (
            self.min_value.as_ref().and_then(ScalarValue::as_f64),
            self.max_value.as_ref().and_then(ScalarValue::as_f64),
        ) {
            if min_f.is_finite() && max_f.is_finite() {
                let span = max_f - min_f;
                if span <= 0.0 {
                    // Constant column: check if the single constant satisfies bounds.
                    let ok_lo = match low {
                        Some((v, inc)) => {
                            v.as_f64()
                                .is_none_or(|lv| if inc { min_f >= lv } else { min_f > lv })
                        }
                        None => true,
                    };
                    let ok_hi = match high {
                        Some((v, inc)) => {
                            v.as_f64()
                                .is_none_or(|hv| if inc { min_f <= hv } else { min_f < hv })
                        }
                        None => true,
                    };
                    return if ok_lo && ok_hi { non_null_frac } else { 0.0 };
                }

                let lo_clamped = low
                    .and_then(|(v, _)| v.as_f64())
                    .map_or(min_f, |lv| lv.clamp(min_f, max_f));
                let hi_clamped = high
                    .and_then(|(v, _)| v.as_f64())
                    .map_or(max_f, |hv| hv.clamp(min_f, max_f));
                if hi_clamped < lo_clamped {
                    return 0.0;
                }
                let frac = ((hi_clamped - lo_clamped) / span).clamp(0.0, 1.0);
                // Ensure inclusive point match at boundary doesn't round down to 0.
                let min_one_row = 1.0 / (self.total_rows as f64);
                let eff = if frac == 0.0 {
                    let point_inc =
                        low.is_some_and(|(_, inc)| inc) && high.is_some_and(|(_, inc)| inc);
                    if point_inc {
                        min_one_row
                    } else {
                        0.0
                    }
                } else {
                    frac.max(min_one_row)
                };
                return (eff * non_null_frac).clamp(0.0, non_null_frac);
            }
        }

        // Textbook fallback when non-numeric.
        let fallback = match (low, high) {
            (Some(_), Some(_)) => 0.25,
            (Some(_), None) | (None, Some(_)) => 0.33,
            (None, None) => 1.0,
        };
        (fallback * non_null_frac).clamp(0.0, non_null_frac)
    }

    /// Estimates selectivity of `col STARTS WITH prefix`.
    pub fn estimate_prefix(&self, prefix: &str) -> f64 {
        if self.total_rows == 0 {
            return 0.0;
        }
        let non_null = self.non_null_rows();
        if non_null == 0 {
            return 0.0;
        }
        let mcv_freq: u64 = self.mcv.iter().map(|e| e.frequency).sum();
        let mcv_matched: u64 = self
            .mcv
            .iter()
            .filter(|e| matches!(&e.value, ScalarValue::Utf8(s) if s.starts_with(prefix)))
            .map(|e| e.frequency)
            .sum();
        if mcv_freq >= non_null {
            return (mcv_matched as f64 / self.total_rows as f64).clamp(0.0, 1.0);
        }
        let rem_frac = (non_null.saturating_sub(mcv_freq) as f64) / (self.total_rows as f64);
        let base = (mcv_matched as f64) / (self.total_rows as f64);
        (base + rem_frac * 0.10).clamp(0.0, 1.0 - self.null_fraction())
    }

    /// Estimates selectivity of `col REGEX pattern`.
    pub fn estimate_regex(&self) -> f64 {
        if self.total_rows == 0 {
            return 0.0;
        }
        (0.05 * (1.0 - self.null_fraction())).clamp(0.0, 1.0)
    }
}

/// Streaming, bounded-memory builder for [`ColumnStats`] (2C2G safe: never unbounded heap).
pub struct ColumnStatsBuilder {
    total_rows: u64,
    null_count: u64,
    hll: HyperLogLog10,
    /// Exact mode map while distinct count <= `MCV_EXACT_LIMIT`; switches to Space-Saving beyond.
    exact_counts: Option<HashMap<HashableKey, (ScalarValue, u64)>>,
    space_saving: HashMap<HashableKey, (ScalarValue, u64)>,
    min_value: Option<ScalarValue>,
    max_value: Option<ScalarValue>,
    has_bitmap_index: bool,
    has_zonemap: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct HashableKey(u64, String);

impl HashableKey {
    fn from_scalar(v: &ScalarValue) -> Self {
        let h = hash_scalar_deterministic(v);
        let repr = match v {
            ScalarValue::Bool(b) => format!("b:{b}"),
            ScalarValue::I8(x) => format!("i:{x}"),
            ScalarValue::I16(x) => format!("i:{x}"),
            ScalarValue::I32(x) => format!("i:{x}"),
            ScalarValue::I64(x) => format!("i:{x}"),
            ScalarValue::U8(x) => format!("u:{x}"),
            ScalarValue::U16(x) => format!("u:{x}"),
            ScalarValue::U32(x) => format!("u:{x}"),
            ScalarValue::U64(x) => format!("u:{x}"),
            ScalarValue::F32(x) => format!("f:{:016x}", (*x as f64).to_bits()),
            ScalarValue::F64(x) => format!("f:{:016x}", x.to_bits()),
            ScalarValue::Utf8(s) => format!("s:{s}"),
            ScalarValue::Date32(d) => format!("d:{d}"),
            ScalarValue::Timestamp { value, .. } => format!("t:{value}"),
            other => format!("o:{other:?}"),
        };
        Self(h, repr)
    }
}

impl Default for ColumnStatsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnStatsBuilder {
    pub fn new() -> Self {
        Self {
            total_rows: 0,
            null_count: 0,
            hll: HyperLogLog10::new(),
            exact_counts: Some(HashMap::new()),
            space_saving: HashMap::new(),
            min_value: None,
            max_value: None,
            has_bitmap_index: false,
            has_zonemap: false,
        }
    }

    pub fn with_index_flags(mut self, has_bitmap_index: bool, has_zonemap: bool) -> Self {
        self.has_bitmap_index = has_bitmap_index;
        self.has_zonemap = has_zonemap;
        self
    }

    /// Observes one row's [`ScalarValue`] (handles `Null` automatically).
    pub fn push_scalar(&mut self, val: &ScalarValue) {
        self.total_rows += 1;
        if matches!(val, ScalarValue::Null) {
            self.null_count += 1;
            return;
        }
        self.observe_non_null_scalar(val);
    }

    /// Observes one row's optional [`AttrValue`].
    pub fn push_attr_opt(&mut self, val: Option<&AttrValue>) {
        self.total_rows += 1;
        let Some(v) = val else {
            self.null_count += 1;
            return;
        };
        match v {
            AttrValue::StringList(items) => {
                if items.is_empty() {
                    return;
                }
                for item in items {
                    let s = ScalarValue::Utf8(item.clone());
                    self.observe_non_null_scalar(&s);
                }
            }
            other => {
                let s = ScalarValue::from(other.clone());
                self.observe_non_null_scalar(&s);
            }
        }
    }

    fn observe_non_null_scalar(&mut self, val: &ScalarValue) {
        self.hll.insert_scalar(val);

        // Track min/max for ordered primitive types (skip Binary/List/Struct to keep footer compact).
        if is_compact_orderable(val) {
            match &self.min_value {
                None => self.min_value = Some(val.clone()),
                Some(cur) if val.cmp_canonical(cur, false, false) == Ordering::Less => {
                    self.min_value = Some(val.clone());
                }
                _ => {}
            }
            match &self.max_value {
                None => self.max_value = Some(val.clone()),
                Some(cur) if val.cmp_canonical(cur, false, false) == Ordering::Greater => {
                    self.max_value = Some(val.clone());
                }
                _ => {}
            }
        }

        // Only track MCV for compact scalar types (skip huge strings > 256 bytes or nested structs).
        if !is_mcv_eligible(val) {
            return;
        }
        let key = HashableKey::from_scalar(val);

        if let Some(ref mut exact) = self.exact_counts {
            if let Some(entry) = exact.get_mut(&key) {
                entry.1 += 1;
                return;
            }
            if exact.len() < MCV_EXACT_LIMIT {
                exact.insert(key, (val.clone(), 1));
                return;
            }
            // Spill from exact map into bounded Space-Saving top-K table (`64` slots).
            let mut entries: Vec<(HashableKey, (ScalarValue, u64))> = exact.drain().collect();
            entries.sort_by_key(|a| std::cmp::Reverse(a.1 .1));
            entries.truncate(MCV_SPACE_SAVING_CAP);
            self.space_saving = entries.into_iter().collect();
            self.exact_counts = None;
        }

        // Bounded Space-Saving update.
        if let Some(entry) = self.space_saving.get_mut(&key) {
            entry.1 += 1;
        } else if self.space_saving.len() < MCV_SPACE_SAVING_CAP {
            self.space_saving.insert(key, (val.clone(), 1));
        } else if let Some((min_key, min_cnt)) = self
            .space_saving
            .iter()
            .min_by_key(|(_, (_, c))| *c)
            .map(|(k, (_, c))| (k.clone(), *c))
        {
            self.space_saving.remove(&min_key);
            self.space_saving
                .insert(key, (val.clone(), min_cnt.saturating_add(1)));
        }
    }

    pub fn finish(self) -> ColumnStats {
        let is_exact = self.exact_counts.is_some();
        let source = self.exact_counts.unwrap_or(self.space_saving);
        let distinct_seen = source.len();
        let mut entries: Vec<McvEntry> = source
            .into_values()
            .map(|(value, frequency)| McvEntry { value, frequency })
            .collect();
        entries.sort_by(|a, b| {
            b.frequency
                .cmp(&a.frequency)
                .then_with(|| a.value.cmp_canonical(&b.value, false, false))
        });

        // Keep all entries when exact & <= 16 distinct; otherwise keep only genuine heavy hitters
        // (frequency >= 2 and in Space-Saving mode >= 1% of rows so uniform UUIDs emit empty MCV).
        if is_exact && distinct_seen <= MCV_MAX_ENTRIES {
            entries.truncate(MCV_MAX_ENTRIES);
        } else {
            let min_freq = if is_exact {
                2u64
            } else {
                (self.total_rows / 100).max(2)
            };
            entries.retain(|e| e.frequency >= min_freq);
            entries.truncate(MCV_MAX_ENTRIES);
        }

        ColumnStats {
            total_rows: self.total_rows,
            null_count: self.null_count,
            hll: self.hll,
            mcv: entries,
            min_value: self.min_value,
            max_value: self.max_value,
            has_bitmap_index: self.has_bitmap_index,
            has_zonemap: self.has_zonemap,
        }
    }
}

/// Namespace-wide merged statistics aggregated across all LSM segments + live `DeltaOverlay`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TableStats {
    pub namespace: String,
    pub total_rows: u64,
    pub segment_count: usize,
    pub vector_dim: usize,
    pub vector_engine: String,
    pub fulltext_engine: String,
    /// Maximum primary IVF leaf count over visible segments. Zero when
    /// unpartitioned or unknown, for backwards-compatible planner fallback.
    pub vector_nlist: usize,
    /// False when any visible IVF segment lacks trustworthy metadata.
    #[serde(default)]
    pub vector_nlist_known: bool,
    pub has_lossless_vectors: bool,
    pub is_cold: bool,
    pub stats_source: String,
    pub columns: BTreeMap<String, ColumnStats>,
}

impl TableStats {
    /// Merges per-segment column statistics into `self` in `O(segments * columns * 1024)`.
    pub fn merge_column_stats(&mut self, seg_cols: &BTreeMap<String, ColumnStats>) {
        for (name, st) in seg_cols {
            self.columns
                .entry(name.clone())
                .and_modify(|existing| *existing = existing.merge(st))
                .or_insert_with(|| st.clone());
        }
    }

    /// Computes live [`ColumnStats`] from uncompacted `DeltaOverlay` documents and merges them.
    pub fn merge_live_docs<'a>(&mut self, docs: impl Iterator<Item = &'a Document>) {
        let doc_vec: Vec<&Document> = docs.collect();
        if doc_vec.is_empty() {
            return;
        }
        let mut col_names = std::collections::BTreeSet::new();
        for d in &doc_vec {
            for k in d.attributes.keys() {
                col_names.insert(k.clone());
            }
        }
        let mut delta_cols = BTreeMap::new();
        for name in col_names {
            let mut b = ColumnStatsBuilder::new();
            for d in &doc_vec {
                b.push_attr_opt(d.attributes.get(&name));
            }
            delta_cols.insert(name, b.finish());
        }
        // Also track built-in `created_at_ms` & `updated_at_ms`.
        let mut b_created = ColumnStatsBuilder::new();
        let mut b_updated = ColumnStatsBuilder::new();
        for d in &doc_vec {
            b_created.push_scalar(&ScalarValue::I64(d.created_at_ms));
            b_updated.push_scalar(&ScalarValue::I64(d.updated_at_ms));
        }
        delta_cols.insert("created_at_ms".into(), b_created.finish());
        delta_cols.insert("updated_at_ms".into(), b_updated.finish());
        self.merge_column_stats(&delta_cols);
    }
}

/// Builds a [`ColumnStats`] directly from a slice of [`ScalarValue`] (used by `KcolV2Writer`).
pub fn build_column_stats_from_scalars(
    values: &[ScalarValue],
    has_bitmap_index: bool,
    has_zonemap: bool,
) -> ColumnStats {
    let mut b = ColumnStatsBuilder::new().with_index_flags(has_bitmap_index, has_zonemap);
    for v in values {
        b.push_scalar(v);
    }
    b.finish()
}

/// Builds a [`ColumnStats`] for attribute `col_name` across `docs` (used by `kcol::write_kcol`).
pub fn build_column_stats_from_docs(
    docs: &[Document],
    col_name: &str,
    has_bitmap_index: bool,
    has_zonemap: bool,
) -> ColumnStats {
    let mut b = ColumnStatsBuilder::new().with_index_flags(has_bitmap_index, has_zonemap);
    for d in docs {
        b.push_attr_opt(d.attributes.get(col_name));
    }
    b.finish()
}

#[inline]
fn is_compact_orderable(val: &ScalarValue) -> bool {
    match val {
        ScalarValue::Bool(_)
        | ScalarValue::I8(_)
        | ScalarValue::I16(_)
        | ScalarValue::I32(_)
        | ScalarValue::I64(_)
        | ScalarValue::U8(_)
        | ScalarValue::U16(_)
        | ScalarValue::U32(_)
        | ScalarValue::U64(_)
        | ScalarValue::F32(_)
        | ScalarValue::F64(_)
        | ScalarValue::Date32(_)
        | ScalarValue::Timestamp { .. } => true,
        ScalarValue::Utf8(s) => s.len() <= 128,
        _ => false,
    }
}

#[inline]
fn is_mcv_eligible(val: &ScalarValue) -> bool {
    match val {
        ScalarValue::Bool(_)
        | ScalarValue::I8(_)
        | ScalarValue::I16(_)
        | ScalarValue::I32(_)
        | ScalarValue::I64(_)
        | ScalarValue::U8(_)
        | ScalarValue::U16(_)
        | ScalarValue::U32(_)
        | ScalarValue::U64(_)
        | ScalarValue::F32(_)
        | ScalarValue::F64(_)
        | ScalarValue::Date32(_)
        | ScalarValue::Timestamp { .. } => true,
        ScalarValue::Utf8(s) => s.len() <= 128,
        _ => false,
    }
}

/// Numeric-tolerant equality for MCV lookups (`I64(5)` matches `F64(5.0)` or `U64(5)`).
fn scalar_eq_loose(a: &ScalarValue, b: &ScalarValue) -> bool {
    if a.cmp_canonical(b, false, false) == Ordering::Equal {
        return true;
    }
    if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) {
        if !fa.is_nan() && !fb.is_nan() && (fa - fb).abs() == 0.0 {
            return true;
        }
    }
    false
}

fn cmp_numeric_or_canonical(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) {
        if !fa.is_nan() && !fb.is_nan() {
            return fa.partial_cmp(&fb);
        }
    }
    match (a, b) {
        (ScalarValue::Utf8(sa), ScalarValue::Utf8(sb)) => Some(sa.cmp(sb)),
        (ScalarValue::Bool(ba), ScalarValue::Bool(bb)) => Some(ba.cmp(bb)),
        _ => None,
    }
}

/// Deterministic 64-bit Murmur3 `fmix64` avalanche finalizer.
#[inline]
fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^= k >> 33;
    k
}

#[inline]
fn fnv1a_mix(mut state: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        state ^= b as u64;
        state = state.wrapping_mul(0x100000001b3);
    }
    state
}

#[inline]
pub fn hash_str_deterministic(s: &str) -> u64 {
    let h = fnv1a_mix(0xcbf29ce484222325 ^ 0x05u64, s.as_bytes());
    fmix64(h ^ (s.len() as u64))
}

/// Deterministic cross-platform 64-bit hash of any [`ScalarValue`].
pub fn hash_scalar_deterministic(val: &ScalarValue) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    match val {
        ScalarValue::Null => fmix64(0x1111_2222_3333_4444),
        ScalarValue::Bool(b) => fmix64(FNV_OFFSET ^ 0x01 ^ ((*b as u64) << 8)),
        ScalarValue::I8(x) => fmix64(FNV_OFFSET ^ 0x02 ^ (*x as i64 as u64)),
        ScalarValue::I16(x) => fmix64(FNV_OFFSET ^ 0x02 ^ (*x as i64 as u64)),
        ScalarValue::I32(x) => fmix64(FNV_OFFSET ^ 0x02 ^ (*x as i64 as u64)),
        ScalarValue::I64(x) => fmix64(FNV_OFFSET ^ 0x02 ^ (*x as u64)),
        ScalarValue::U8(x) => fmix64(FNV_OFFSET ^ 0x03 ^ (*x as u64)),
        ScalarValue::U16(x) => fmix64(FNV_OFFSET ^ 0x03 ^ (*x as u64)),
        ScalarValue::U32(x) => fmix64(FNV_OFFSET ^ 0x03 ^ (*x as u64)),
        ScalarValue::U64(x) => fmix64(FNV_OFFSET ^ 0x03 ^ *x),
        ScalarValue::F16(bits) => fmix64(FNV_OFFSET ^ 0x0d ^ (*bits as u64)),
        ScalarValue::F32(x) => {
            let bits = if *x == 0.0 {
                0u64
            } else {
                (*x as f64).to_bits()
            };
            fmix64(FNV_OFFSET ^ 0x04 ^ bits)
        }
        ScalarValue::F64(x) => {
            let bits = if *x == 0.0 { 0u64 } else { x.to_bits() };
            fmix64(FNV_OFFSET ^ 0x04 ^ bits)
        }
        ScalarValue::Utf8(s) => hash_str_deterministic(s),
        ScalarValue::Binary(b) => fmix64(fnv1a_mix(FNV_OFFSET ^ 0x06, b) ^ (b.len() as u64)),
        ScalarValue::Date32(d) => fmix64(FNV_OFFSET ^ 0x07 ^ (*d as i64 as u64)),
        ScalarValue::Timestamp { value, .. } => fmix64(FNV_OFFSET ^ 0x08 ^ (*value as u64)),
        ScalarValue::Decimal { value, scale, .. } => {
            let lo = *value as u64;
            let hi = (*value >> 64) as u64;
            fmix64(FNV_OFFSET ^ 0x09 ^ lo ^ fmix64(hi) ^ ((*scale as u64) << 16))
        }
        ScalarValue::List(items) => {
            let mut h = FNV_OFFSET ^ 0x0a;
            for item in items {
                h = fmix64(h ^ hash_scalar_deterministic(item));
            }
            fmix64(h ^ (items.len() as u64))
        }
        ScalarValue::FixedSizeList(items) => {
            let mut h = FNV_OFFSET ^ 0x0b;
            for item in items {
                h = fmix64(h ^ hash_scalar_deterministic(item));
            }
            fmix64(h ^ (items.len() as u64))
        }
        ScalarValue::Struct(fields) => {
            let mut h = FNV_OFFSET ^ 0x0c;
            for (k, v) in fields {
                h = fmix64(h ^ hash_str_deterministic(k) ^ hash_scalar_deterministic(v));
            }
            fmix64(h ^ (fields.len() as u64))
        }
        ScalarValue::Extension { id, value } => fmix64(
            FNV_OFFSET ^ 0x0e ^ hash_str_deterministic(id) ^ hash_scalar_deterministic(value),
        ),
    }
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    let val = |b: u8| -> std::result::Result<u32, String> {
        match b {
            b'A'..=b'Z' => Ok((b - b'A') as u32),
            b'a'..=b'z' => Ok((b - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((b - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte: {b}")),
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let c0 = val(chunk[0])?;
        let c1 = val(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        let c2 = if pad2 { 0 } else { val(chunk[2])? };
        let c3 = if pad3 { 0 } else { val(chunk[3])? };
        let triple = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
        out.push(((triple >> 16) & 0xff) as u8);
        if !pad2 {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if !pad3 {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hll10_accuracy_merge_and_compact_serde() {
        // Segment 1: 0..30_000, Segment 2: 20_000..50_000 -> true merged NDV = 50_000
        let mut h1 = HyperLogLog10::new();
        for i in 0..30_000i64 {
            h1.insert_scalar(&ScalarValue::Utf8(format!("user_{i:06}")));
        }
        let mut h2 = HyperLogLog10::new();
        for i in 20_000..50_000i64 {
            h2.insert_scalar(&ScalarValue::Utf8(format!("user_{i:06}")));
        }

        // Roundtrip dense Base64 serde
        let json1 = serde_json::to_string(&h1).unwrap();
        assert!(
            json1.len() < 1500,
            "dense HLL10 JSON should stay ~1.4 KiB, got {}B",
            json1.len()
        );
        let h1_rt: HyperLogLog10 = serde_json::from_str(&json1).unwrap();
        assert_eq!(h1, h1_rt);

        let merged = h1_rt.merge(&h2);
        let est = merged.estimate();
        let rel_err = (est - 50_000.0).abs() / 50_000.0;
        assert!(
            rel_err <= 0.06,
            "merged HLL10 estimate {est:.1} deviated {:.2}% from 50,000 (> 6%)",
            rel_err * 100.0
        );

        // Sparse serde roundtrip
        let mut sparse = HyperLogLog10::new();
        for cat in ["alpha", "beta", "gamma"] {
            sparse.insert_scalar(&ScalarValue::Utf8(cat.into()));
        }
        let s_json = serde_json::to_string(&sparse).unwrap();
        assert!(s_json.len() < 120, "sparse HLL should be tiny: {s_json}");
        let s_rt: HyperLogLog10 = serde_json::from_str(&s_json).unwrap();
        assert_eq!(sparse, s_rt);
    }

    #[test]
    fn test_column_stats_mcv_skew_and_range_selectivity() {
        let mut b = ColumnStatsBuilder::new().with_index_flags(true, false);
        for i in 0..10_000 {
            if i < 6_000 {
                b.push_scalar(&ScalarValue::Utf8("hot_tier".into()));
            } else if i < 9_000 {
                b.push_scalar(&ScalarValue::Utf8("warm_tier".into()));
            } else if i < 9_500 {
                b.push_scalar(&ScalarValue::Null);
            } else {
                b.push_scalar(&ScalarValue::Utf8(format!("tail_{i}")));
            }
        }
        let st = b.finish();
        assert_eq!(st.total_rows, 10_000);
        assert_eq!(st.null_count, 500);
        assert!((st.null_fraction() - 0.05).abs() < 1e-6);
        assert!((st.estimate_eq(&ScalarValue::Utf8("hot_tier".into())) - 0.60).abs() < 1e-6);
        assert!((st.estimate_eq(&ScalarValue::Utf8("warm_tier".into())) - 0.30).abs() < 1e-6);
        let tail_sel = st.estimate_eq(&ScalarValue::Utf8("tail_9800".into()));
        assert!(tail_sel > 0.0 && tail_sel < 0.005, "tail_sel={tail_sel}");

        // Numeric range interpolation
        let mut nb = ColumnStatsBuilder::new().with_index_flags(false, true);
        for i in 0..1_000i64 {
            nb.push_scalar(&ScalarValue::I64(i));
        }
        let nst = nb.finish();
        let lo = ScalarValue::I64(100);
        let hi = ScalarValue::I64(200);
        let rsel = nst.estimate_range(Some((&lo, true)), Some((&hi, true)));
        assert!((rsel - 0.10).abs() < 0.01, "rsel={rsel}");

        let oob = ScalarValue::I64(5_000);
        assert_eq!(nst.estimate_range(Some((&oob, true)), None), 0.0);
    }
}
