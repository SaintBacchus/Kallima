//! Zero-dependency lock-free logarithmic microsecond histogram (`LogHistogram`) and 60-slot
//! rolling latency heatmaps (`RollingHeatmap`) with JSON, ASCII/ANSI, HTML, and Prometheus outputs.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::clock::Clock;

pub const HISTOGRAM_BUCKETS: usize = 64;

/// Strictly monotonic 64-bucket microsecond upper bounds covering `10 µs .. 60 s` plus `+Inf` (`u64::MAX`).
/// ~1.28x logarithmic resolution (~512 B per metric).
pub const HISTOGRAM_BOUNDS_US: [u64; HISTOGRAM_BUCKETS] = [
    10,
    13,
    17,
    22,
    28,
    36,
    46,
    60,
    78,
    100,
    130,
    170,
    220,
    280,
    360,
    460,
    600,
    780,
    1_000,
    1_300,
    1_700,
    2_200,
    2_800,
    3_600,
    4_600,
    6_000,
    7_800,
    10_000,
    13_000,
    17_000,
    22_000,
    28_000,
    36_000,
    46_000,
    60_000,
    78_000,
    100_000,
    130_000,
    170_000,
    220_000,
    280_000,
    360_000,
    460_000,
    600_000,
    780_000,
    1_000_000,
    1_300_000,
    1_700_000,
    2_200_000,
    2_800_000,
    3_600_000,
    4_600_000,
    6_000_000,
    7_800_000,
    10_000_000,
    13_000_000,
    17_000_000,
    22_000_000,
    28_000_000,
    36_000_000,
    46_000_000,
    60_000_000,
    120_000_000,
    u64::MAX,
];

/// Maps a microsecond sample to its bucket index `0..64` in O(log 64) = 6 comparisons.
#[inline]
pub fn bucket_index_for_us(us: u64) -> usize {
    match HISTOGRAM_BOUNDS_US.binary_search(&us) {
        Ok(idx) => idx,
        Err(idx) => idx.min(HISTOGRAM_BUCKETS - 1),
    }
}

/// Lock-free cumulative 64-bucket logarithmic latency histogram (`528 B` footprint).
pub struct LogHistogram {
    buckets: [AtomicU64; HISTOGRAM_BUCKETS],
    count: AtomicU64,
    sum_us: AtomicU64,
}

impl Default for LogHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LogHistogram {
    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn record_us(&self, us: u64) {
        let idx = bucket_index_for_us(us);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> HistogramSnapshot {
        let mut counts = [0u64; HISTOGRAM_BUCKETS];
        let mut total = 0u64;
        for (i, b) in self.buckets.iter().enumerate() {
            let c = b.load(Ordering::Relaxed);
            counts[i] = c;
            total = total.saturating_add(c);
        }
        let sum_us = self.sum_us.load(Ordering::Relaxed);
        HistogramSnapshot {
            count: total,
            sum_us,
            p50_us: quantile_from_counts(&counts, total, 0.50),
            p95_us: quantile_from_counts(&counts, total, 0.95),
            p99_us: quantile_from_counts(&counts, total, 0.99),
            bucket_counts: counts.to_vec(),
        }
    }

    /// Emits Prometheus cumulative `_bucket`, `_sum`, `_count` lines for `prom_name` + optional `labels`
    /// (e.g. `labels = Some("tier=\"hot\"")`). Guaranteed strictly monotonic cumulative buckets!
    pub fn append_prometheus(&self, out: &mut String, prom_name: &str, labels: Option<&str>) {
        let snap = self.snapshot();
        let mut cumulative = 0u64;
        for (i, &c) in snap.bucket_counts.iter().enumerate() {
            cumulative = cumulative.saturating_add(c);
            let le_str = if i == HISTOGRAM_BUCKETS - 1 {
                "+Inf".to_string()
            } else {
                HISTOGRAM_BOUNDS_US[i].to_string()
            };
            match labels {
                Some(lbl) if !lbl.is_empty() => {
                    let _ = writeln!(
                        out,
                        "{prom_name}_bucket{{{lbl},le=\"{le_str}\"}} {cumulative}"
                    );
                }
                _ => {
                    let _ = writeln!(out, "{prom_name}_bucket{{le=\"{le_str}\"}} {cumulative}");
                }
            }
        }
        match labels {
            Some(lbl) if !lbl.is_empty() => {
                let _ = writeln!(out, "{prom_name}_sum{{{lbl}}} {}", snap.sum_us);
                let _ = writeln!(out, "{prom_name}_count{{{lbl}}} {}", snap.count);
            }
            _ => {
                let _ = writeln!(out, "{prom_name}_sum {}", snap.sum_us);
                let _ = writeln!(out, "{prom_name}_count {}", snap.count);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistogramSnapshot {
    pub count: u64,
    pub sum_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub bucket_counts: Vec<u64>,
}

fn quantile_from_counts(counts: &[u64; HISTOGRAM_BUCKETS], total: u64, q: f64) -> u64 {
    if total == 0 {
        return 0;
    }
    let target = ((total as f64) * q).ceil().max(1.0) as u64;
    let mut cum = 0u64;
    for (i, &c) in counts.iter().enumerate() {
        cum = cum.saturating_add(c);
        if cum >= target {
            return if i == HISTOGRAM_BUCKETS - 1 {
                HISTOGRAM_BOUNDS_US[HISTOGRAM_BUCKETS - 2]
            } else {
                HISTOGRAM_BOUNDS_US[i]
            };
        }
    }
    HISTOGRAM_BOUNDS_US[HISTOGRAM_BUCKETS - 2]
}

#[derive(Clone)]
struct RingSlot {
    epoch_slot: i64,
    counts: [u64; HISTOGRAM_BUCKETS],
    total: u64,
    sum_us: u64,
}

impl Default for RingSlot {
    fn default() -> Self {
        Self {
            epoch_slot: i64::MIN,
            counts: [0u64; HISTOGRAM_BUCKETS],
            total: 0,
            sum_us: 0,
        }
    }
}

/// One time-bucket column of a rolling latency heatmap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeatmapSlotSnapshot {
    pub start_ms: i64,
    pub count: u64,
    pub sum_us: u64,
    pub buckets: Vec<u64>,
}

/// Complete JSON-serializable snapshot of a rolling latency heatmap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeatmapSnapshot {
    pub metric: String,
    pub slot_secs: u64,
    pub bounds_us: Vec<u64>,
    pub total_count: u64,
    pub total_sum_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub slots: Vec<HeatmapSlotSnapshot>,
}

/// Combined cumulative Prometheus histogram + rolling time-vs-latency ring buffer heatmap.
pub struct RollingHeatmap {
    metric: &'static str,
    slot_secs: u64,
    num_slots: usize,
    clock: Arc<dyn Clock>,
    cumulative: LogHistogram,
    ring: Mutex<Vec<RingSlot>>,
}

impl RollingHeatmap {
    pub fn new(
        metric: &'static str,
        slot_secs: u64,
        num_slots: usize,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let n = num_slots.clamp(1, 360);
        Self {
            metric,
            slot_secs: slot_secs.max(1),
            num_slots: n,
            clock,
            cumulative: LogHistogram::new(),
            ring: Mutex::new(vec![RingSlot::default(); n]),
        }
    }

    pub fn metric(&self) -> &'static str {
        self.metric
    }

    pub fn cumulative(&self) -> &LogHistogram {
        &self.cumulative
    }

    /// Records a microsecond observation into both the cumulative histogram and current rolling slot.
    pub fn record_us(&self, us: u64) {
        self.cumulative.record_us(us);
        let idx = bucket_index_for_us(us);
        let now_ms = self.clock.now_ms();
        let slot_ms = (self.slot_secs as i64).saturating_mul(1000).max(1000);
        let epoch_slot = now_ms.div_euclid(slot_ms);
        let ring_idx = (epoch_slot.rem_euclid(self.num_slots as i64)) as usize;

        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut ring[ring_idx];
        if slot.epoch_slot != epoch_slot {
            slot.epoch_slot = epoch_slot;
            slot.counts = [0u64; HISTOGRAM_BUCKETS];
            slot.total = 0;
            slot.sum_us = 0;
        }
        slot.counts[idx] = slot.counts[idx].saturating_add(1);
        slot.total = slot.total.saturating_add(1);
        slot.sum_us = slot.sum_us.saturating_add(us);
    }

    /// Exports the rolling time-ordered window (`oldest -> newest`) plus cumulative percentiles.
    pub fn snapshot(&self) -> HeatmapSnapshot {
        let cum = self.cumulative.snapshot();
        let now_ms = self.clock.now_ms();
        let slot_ms = (self.slot_secs as i64).saturating_mul(1000).max(1000);
        let cur_epoch_slot = now_ms.div_euclid(slot_ms);
        let oldest_epoch_slot = cur_epoch_slot.saturating_sub(self.num_slots as i64 - 1);

        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots = Vec::with_capacity(self.num_slots);
        for epoch_slot in oldest_epoch_slot..=cur_epoch_slot {
            let ring_idx = (epoch_slot.rem_euclid(self.num_slots as i64)) as usize;
            let s = &ring[ring_idx];
            if s.epoch_slot == epoch_slot {
                slots.push(HeatmapSlotSnapshot {
                    start_ms: epoch_slot.saturating_mul(slot_ms),
                    count: s.total,
                    sum_us: s.sum_us,
                    buckets: s.counts.to_vec(),
                });
            } else {
                slots.push(HeatmapSlotSnapshot {
                    start_ms: epoch_slot.saturating_mul(slot_ms),
                    count: 0,
                    sum_us: 0,
                    buckets: vec![0u64; HISTOGRAM_BUCKETS],
                });
            }
        }

        HeatmapSnapshot {
            metric: self.metric.to_string(),
            slot_secs: self.slot_secs,
            bounds_us: HISTOGRAM_BOUNDS_US.to_vec(),
            total_count: cum.count,
            total_sum_us: cum.sum_us,
            p50_us: cum.p50_us,
            p95_us: cum.p95_us,
            p99_us: cum.p99_us,
            slots,
        }
    }

    /// Renders a compact terminal ASCII/Unicode block heatmap (` ░▒▓█`) for instant CLI diagnosis.
    pub fn render_ascii(&self) -> String {
        let snap = self.snapshot();
        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "Kallima Latency Heatmap: {} (count={}, p50={}, p95={}, p99={}, slot={}s)",
            snap.metric,
            snap.total_count,
            format_us(snap.p50_us),
            format_us(snap.p95_us),
            format_us(snap.p99_us),
            snap.slot_secs
        );

        // Collapse 64 buckets into 16 display rows (4 buckets per row) for crisp terminal readability.
        const ROWS: usize = 16;
        let mut grid = vec![vec![0u64; snap.slots.len()]; ROWS];
        let mut max_cell = 0u64;
        for (col, slot) in snap.slots.iter().enumerate() {
            for (r, row) in grid.iter_mut().enumerate() {
                let sum = slot.buckets[(r * 4)..((r + 1) * 4)]
                    .iter()
                    .copied()
                    .fold(0u64, u64::saturating_add);
                row[col] = sum;
                if sum > max_cell {
                    max_cell = sum;
                }
            }
        }

        let ramp = [' ', '░', '▒', '▓', '█'];
        for r in (0..ROWS).rev() {
            let hi_idx = (r + 1) * 4 - 1;
            let label = if hi_idx == HISTOGRAM_BUCKETS - 1 {
                ">120s".to_string()
            } else {
                format_us(HISTOGRAM_BOUNDS_US[hi_idx])
            };
            let _ = write!(out, "{label:>8} |");
            for &val in &grid[r] {
                let ch = if val == 0 || max_cell == 0 {
                    ramp[0]
                } else {
                    let level = ((val as f64 / max_cell as f64) * 4.0).ceil() as usize;
                    ramp[level.clamp(1, 4)]
                };
                out.push(ch);
            }
            out.push_str("|\n");
        }
        let _ = writeln!(out, "         +{}+", "-".repeat(snap.slots.len()));
        out
    }

    /// Renders a self-contained dark-mode interactive HTML latency heatmap (zero external CDN deps).
    pub fn render_html(&self) -> String {
        let snap = self.snapshot();
        let data_json = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
        format!(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Kallima Latency Heatmap — {metric}</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; margin:24px; }}
  h2 {{ margin:0 0 8px 0; font-size:18px; color:#58a6ff; }}
  .stats {{ color:#8b949e; font-size:13px; margin-bottom:14px; }}
  canvas {{ border:1px solid #30363d; background:#161b22; display:block; }}
  #tip {{ margin-top:10px; font-size:12px; color:#c9d1d9; min-height:18px; }}
</style>
</head>
<body>
<h2>Kallima Latency Heatmap: {metric}</h2>
<div class="stats">count={count} &nbsp;|&nbsp; P50={p50} &nbsp;|&nbsp; P95={p95} &nbsp;|&nbsp; P99={p99} &nbsp;|&nbsp; slot={slot}s</div>
<canvas id="hm" width="840" height="360"></canvas>
<div id="tip">Hover over a cell to inspect latency bucket counts.</div>
<script>
const data = {data_json};
const canvas = document.getElementById('hm');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
const padL = 72, padB = 26, padT = 10, padR = 12;
const W = canvas.width - padL - padR;
const H = canvas.height - padT - padB;
const cols = Math.max(1, data.slots.length);
const rows = 32; // 2 buckets merged per row
let maxV = 1;
const grid = Array.from({{length: rows}}, () => new Array(cols).fill(0));
for (let c = 0; c < cols; c++) {{
  for (let r = 0; r < rows; r++) {{
    const v = (data.slots[c].buckets[r*2]||0) + (data.slots[c].buckets[r*2+1]||0);
    grid[r][c] = v;
    if (v > maxV) maxV = v;
  }}
}}
const cw = W / cols, rh = H / rows;
function color(v) {{
  if (v <= 0) return '#161b22';
  const t = Math.log1p(v) / Math.log1p(maxV);
  const r = Math.round(30 + 225 * Math.min(1, t * 1.4));
  const g = Math.round(60 + 180 * (1 - Math.abs(t - 0.5) * 1.6));
  const b = Math.round(140 * (1 - t));
  return `rgb(${{r}},${{g}},${{b}})`;
}}
function fmtUs(us) {{
  if (us >= 1e6) return (us/1e6).toFixed(1)+'s';
  if (us >= 1e3) return (us/1e3).toFixed(1)+'ms';
  return us+'us';
}}
for (let r = 0; r < rows; r++) {{
  const y = padT + H - (r + 1) * rh;
  for (let c = 0; c < cols; c++) {{
    ctx.fillStyle = color(grid[r][c]);
    ctx.fillRect(padL + c * cw, y, Math.max(1, cw - 1), Math.max(1, rh - 1));
  }}
  if (r % 4 === 0) {{
    ctx.fillStyle = '#8b949e';
    ctx.font = '11px monospace';
    const b = data.bounds_us[Math.min(62, r*2+1)];
    ctx.fillText(fmtUs(b), 6, y + rh);
  }}
}}
canvas.addEventListener('mousemove', (e) => {{
  const rect = canvas.getBoundingClientRect();
  const c = Math.floor((e.clientX - rect.left - padL) / cw);
  const r = rows - 1 - Math.floor((e.clientY - rect.top - padT) / rh);
  if (c >= 0 && c < cols && r >= 0 && r < rows) {{
    const lo = r === 0 ? 0 : data.bounds_us[r*2-1];
    const hi = data.bounds_us[Math.min(62, r*2+1)];
    tip.textContent = `slot #${{c}} (ts=${{data.slots[c].start_ms}}ms) | bucket [${{fmtUs(lo)}}..${{fmtUs(hi)}}] | count=${{grid[r][c]}}`;
  }}
}});
</script>
</body>
</html>
"#,
            metric = snap.metric,
            count = snap.total_count,
            p50 = format_us(snap.p50_us),
            p95 = format_us(snap.p95_us),
            p99 = format_us(snap.p99_us),
            slot = snap.slot_secs,
            data_json = data_json
        )
    }
}

fn format_us(us: u64) -> String {
    if us >= 1_000_000 {
        format!("{:.1}s", us as f64 / 1_000_000.0)
    } else if us >= 1_000 {
        format!("{:.1}ms", us as f64 / 1_000.0)
    } else {
        format!("{us}us")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;

    #[test]
    fn test_log_histogram_monotonicity_and_prometheus() {
        let hist = LogHistogram::new();
        for &us in &[5u64, 50, 500, 5_000, 50_000, 500_000, 2_000_000] {
            hist.record_us(us);
        }
        let snap = hist.snapshot();
        assert_eq!(snap.count, 7);
        assert!(snap.p50_us <= snap.p95_us && snap.p95_us <= snap.p99_us);

        let mut prom = String::new();
        hist.append_prometheus(&mut prom, "kallima_test_us", Some("tier=\"hot\""));
        let mut prev = 0u64;
        for line in prom.lines() {
            if line.contains("_bucket{") {
                let val: u64 = line.split_whitespace().last().unwrap().parse().unwrap();
                assert!(val >= prev, "Prometheus buckets must be monotonic");
                prev = val;
            }
        }
        assert_eq!(prev, 7);
        assert!(prom.contains("le=\"+Inf\"} 7"));
        assert!(prom.contains("kallima_test_us_count{tier=\"hot\"} 7"));
    }

    #[test]
    fn test_rolling_heatmap_advances_slots_deterministically() {
        let clock = Arc::new(ManualClock::new(100_000));
        let hm = RollingHeatmap::new("query_e2e_hot", 10, 6, clock.clone());
        hm.record_us(120);
        hm.record_us(450);
        clock.advance_ms(20_000);
        hm.record_us(12_000);

        let snap = hm.snapshot();
        assert_eq!(snap.total_count, 3);
        assert_eq!(snap.slots.len(), 6);
        assert_eq!(snap.slots[5].count, 1);
        assert_eq!(snap.slots[3].count, 2);
        let ascii = hm.render_ascii();
        assert!(ascii.contains("query_e2e_hot"));
        let html = hm.render_html();
        assert!(html.contains("<canvas id=\"hm\""));
    }
}
