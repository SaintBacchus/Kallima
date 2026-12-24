//! Offline replay of single-segment cold vector queries. See BENCHMARKS.md.
//! Read only the production index and individual raw rows. Never tune the SDK.
use clap::Parser;
use kallima_core::index::vector::ivf_rabitq::{
    adaptive_filtered_target_probes, KrbqCoarseIndex, RabitqBits, RabitqCandidate as Candidate,
};
use kallima_core::schema::ColumnCatalog;
use kallima_core::simd::{cosine_unit_q_f32_bytes, norm_sq_f32};
use kallima_core::types::{AttrValue, DistanceMetric, Filter};
use serde::Deserialize;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

const N: usize = 99_000;
const K: usize = 10;
const CAP: usize = 64;
const BASE: usize = 29;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
struct Args {
    /// Directory from scripts/krbq_recall_input.py.
    input: PathBuf,
    /// Use rows 100..1000 only after freezing the comparison on 0..100.
    #[arg(long)]
    holdout: bool,
    /// Also replay the opt-in high-dimensional policy using only centroid scores.
    #[arg(long)]
    adaptive: bool,
    /// Additional unfiltered partition counts. Always replay the native policy.
    #[arg(long, value_delimiter = ',', default_value = "36,44,52,60,72,88")]
    probes: Vec<usize>,
    /// Additional guaranteed rerank counts. Production floor is 30.
    #[arg(long, value_delimiter = ',', default_value = "16,48,64")]
    floors: Vec<usize>,
}

#[derive(Deserialize)]
struct Meta {
    ids: Vec<String>,
    rows: Vec<usize>,
    #[serde(default)]
    column_catalog: ColumnCatalog,
}

#[derive(Deserialize)]
struct Query {
    index: usize,
    vector: Vec<f32>,
    truth: [[u32; K]; 3],
}

fn visible(row: usize, pct: usize) -> bool {
    match pct {
        100 => true,
        20 => row % 10 < 2,
        1 => row.is_multiple_of(100),
        _ => false,
    }
}

// This mirrors the Range branch in LazyRabitqHandle::search_impl. The cap is
// applied *after* bounds, so a low approximate rank is not itself a loss.
fn select(rows: &[Candidate], floor: usize, threshold: f32) -> (Vec<u32>, usize) {
    let mut selected = Vec::with_capacity(CAP);
    for (i, c) in rows.iter().enumerate() {
        if selected.len() == CAP {
            return (selected, i);
        }
        if i < floor || c.upper_bound >= threshold {
            selected.push(c.vec_slot);
        }
    }
    (selected, rows.len())
}

fn loss(rank: Option<usize>, stop: usize, picked: bool, hit: bool) -> &'static str {
    match rank {
        None => "partition",
        Some(i) if i >= stop => "cap",
        _ if !picked => "bound",
        _ if !hit => "final",
        _ => "hit",
    }
}

fn top(mut hits: Vec<(u32, f32)>, ids: &[String]) -> Vec<u32> {
    hits.sort_by(|(a, x), (b, y)| {
        y.total_cmp(x)
            .then_with(|| ids[*a as usize].cmp(&ids[*b as usize]))
    });
    hits.into_iter().take(K).map(|(s, _)| s).collect()
}

struct Replay {
    index: Vec<u8>,
    coarse: KrbqCoarseIndex,
    meta: Meta,
    leaf: Vec<usize>,
    raw: File,
    buf: Vec<u8>,
}

impl Replay {
    fn open(args: &Args) -> Result<Self> {
        let index = fs::read(args.input.join("vec.idx"))?;
        let coarse = KrbqCoarseIndex::from_prefix_bytes(&index)?;
        let h = coarse.header;
        let meta: Meta = serde_json::from_reader(File::open(args.input.join("meta.json"))?)?;
        let mut raw = File::open(args.input.join("docs_vec.bin"))?;
        let mut header = [0; 20];
        raw.read_exact(&mut header)?;
        // The input helper validates the original source bytes and the dense slot map.
        if h.version != 1
            || h.nlist != 315
            || h.num_vecs != N
            || h.metric != DistanceMetric::Cosine
            || h.bits != RabitqBits::Bits4
            || !matches!(h.dim, 1024 | 1536)
            || !coarse.has_filter_summaries()
            || meta.ids.len() != N
            || meta.ids.iter().collect::<HashSet<_>>().len() != N
            || meta.rows.len() != N
            || meta.rows.iter().any(|&i| i >= N)
            || meta.rows.iter().collect::<HashSet<_>>().len() != N
            || &header[..4] != b"KDVC"
            || header[4..]
                != [1, h.dim as u32, N as u32, N as u32]
                    .map(u32::to_le_bytes)
                    .concat()
            || raw.metadata()?.len() != (20 + 4 * N * (1 + h.dim)) as u64
        {
            return Err("expected the dense Slice-63 KRBQ/KDVC fixture".into());
        }
        let mut leaf = vec![usize::MAX; N];
        for (id, part) in coarse.directory.iter().enumerate() {
            let at = part.offset as usize;
            let slots = index
                .get(at..at + part.count as usize * 4)
                .ok_or("missing slots")?;
            for &bytes in slots.as_chunks::<4>().0 {
                let slot = u32::from_le_bytes(bytes) as usize;
                let entry = leaf.get_mut(slot).ok_or("invalid slot")?;
                if *entry != usize::MAX {
                    return Err("duplicate slot".into());
                }
                *entry = id;
            }
        }
        if leaf.contains(&usize::MAX) {
            return Err("incomplete partition map".into());
        }
        Ok(Self {
            index,
            coarse,
            meta,
            leaf,
            raw,
            buf: vec![0; 4 * h.dim],
        })
    }

    fn run(&mut self, q: &Query, args: &Args, out: &mut impl Write) -> Result<()> {
        let pq = self.coarse.prepare_query(&q.vector)?;
        let norm = norm_sq_f32(&q.vector).sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err("invalid query".into());
        }
        let unit: Vec<_> = q.vector.iter().map(|x| x * norm.recip()).collect();
        let mut cache = HashMap::new();
        for (pct, gold) in [100, 20, 1].into_iter().zip(q.truth) {
            let filter = match pct {
                20 => Some(Filter::In {
                    field: "bucket".into(),
                    values: vec![AttrValue::I64(0), AttrValue::I64(1)],
                }),
                1 => Some(Filter::Eq {
                    field: "bucket100".into(),
                    value: AttrValue::I64(0),
                }),
                _ => None,
            };
            let (ranked, _) = self.coarse.rank_partitions_filtered(&pq, |s| {
                filter
                    .as_ref()
                    .is_none_or(|f| s.may_match_filter(f, Some(&self.meta.column_catalog), None))
            });
            // Decide before inspecting any ground truth. Filtered controls
            // reuse the unchanged selectivity budget below.
            let adaptive = (args.adaptive && pct == 100).then(|| {
                self.coarse
                    .header
                    .adaptive_nprobe(BASE, ranked.len(), |i| ranked[i].1)
            });
            let mut order = vec![0; self.coarse.header.nlist];
            for (i, &(pid, _, _)) in ranked.iter().enumerate() {
                order[pid] = i + 1;
            }
            if gold.iter().collect::<HashSet<_>>().len() != K
                || gold.iter().any(|&s| {
                    let i = s as usize;
                    i >= N || !visible(self.meta.rows[i], pct) || order[self.leaf[i]] == 0
                })
            {
                return Err("invalid truth set or false-negative partition pruning".into());
            }
            // Ranks are one-based in both output arrays. A missing approximate
            // rank must agree with the independently decoded partition map.
            let leaves = gold.map(|s| order[self.leaf[s as usize]]);
            let mut rows = Vec::new();
            let mut scanned = 0;
            let mut probed = 0;
            // Score each successive prefix once. Restore approximate order
            // after extending it, before replaying any rerank budgets.
            let mut extend = |rows: &mut Vec<Candidate>, end: usize| -> Result<usize> {
                for &(pid, base, res) in ranked.get(probed..end).ok_or("probe range")? {
                    let d = self.coarse.directory[pid];
                    let at = d.offset as usize;
                    let data = self
                        .index
                        .get(at..at + d.byte_len as usize)
                        .ok_or("truncated partition")?;
                    self.coarse.score_partition_bytes(
                        data,
                        d.count as usize,
                        &pq,
                        base,
                        res,
                        |s| visible(self.meta.rows[s as usize], pct),
                        rows,
                    )?;
                    scanned += d.count as usize;
                }
                probed = end;
                Ok(scanned)
            };
            let first = extend(&mut rows, BASE)?;
            let matched = rows.len();
            let mut plans = if pct == 100 {
                let mut plans = vec![("native", BASE)];
                plans.extend(args.probes.iter().map(|&p| ("fixed", p)));
                plans
            } else {
                let target = adaptive_filtered_target_probes(BASE, ranked.len(), matched, first);
                let reduced = if matched >= CAP {
                    target - (target - BASE) / 5
                } else {
                    target
                };
                vec![
                    ("fixed29", BASE),
                    ("fixed44", 44),
                    ("reduced", reduced),
                    ("native", target),
                ]
            };
            if args.adaptive {
                let native = plans
                    .iter()
                    .find(|(label, _)| *label == "native")
                    .ok_or("missing baseline")?
                    .1;
                plans.push(("adaptive", adaptive.unwrap_or(native)));
            }
            plans.sort_by_key(|&(_, p)| p);
            for (strategy, count) in plans {
                extend(&mut rows, count)?;
                // Reject fixtures requiring a rescue wave instead of silently
                // replaying a shorter prefix than the SDK.
                if pct < 100
                    && matches!(strategy, "native" | "reduced")
                    && rows.len() < 60
                    && count < ranked.len()
                {
                    return Err("additional rescue wave required".into());
                }
                rows.sort_unstable_by(|a, b| {
                    b.est_score
                        .total_cmp(&a.est_score)
                        .then(a.vec_slot.cmp(&b.vec_slot))
                });
                let ranks = gold.map(|s| rows.iter().position(|c| c.vec_slot == s));
                if ranks
                    .iter()
                    .zip(leaves)
                    .any(|(r, l)| r.is_some() != (l <= count))
                {
                    return Err("partition and visibility disagree".into());
                }
                let approx = top(
                    rows.iter()
                        .take(CAP)
                        .map(|c| (c.vec_slot, c.est_score))
                        .collect(),
                    &self.meta.ids,
                );
                let mut lower: Vec<_> = rows.iter().map(|r| r.lower_bound).collect();
                if lower.len() < K {
                    return Err("short scan".into());
                }
                let threshold = *lower.select_nth_unstable_by(K - 1, |a, b| b.total_cmp(a)).1;
                let extra = if pct == 100 || strategy == "native" {
                    &args.floors[..]
                } else {
                    &[]
                };
                for floor in std::iter::once(30).chain(extra.iter().copied()) {
                    let (picked, stop) = select(&rows, floor, threshold);
                    let mut scored = vec![];
                    for &slot in &picked {
                        let score = match cache.entry(slot) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let at = 20 + 4 * N + self.buf.len() * slot as usize;
                                self.raw.seek(SeekFrom::Start(at as u64))?;
                                self.raw.read_exact(&mut self.buf)?;
                                *e.insert(cosine_unit_q_f32_bytes(&unit, &self.buf))
                            }
                        };
                        scored.push((slot, score));
                    }
                    let exact = top(scored, &self.meta.ids);
                    let stages = std::array::from_fn::<_, K, _>(|i| {
                        loss(
                            ranks[i],
                            stop,
                            picked.contains(&gold[i]),
                            exact.contains(&gold[i]),
                        )
                    });
                    let mut report = json!({
                        "q": q.index, "visible": pct, "policy": strategy,
                        "probes": count, "floor": floor, "matched": matched,
                        "scanned": first, "candidates": rows.len(), "truth": gold,
                        "leaf_rank": leaves, "approx_rank": ranks.map(|r| r.map(|i| i+1)),
                        "approx": approx, "picked": picked, "exact": exact, "stage": stages,
                    });
                    if strategy == "adaptive" && pct == 100 {
                        report["second_score"] = json!(ranked[1].1);
                        report["boundary_scores"] = json!(ranked[BASE - 1..52.min(ranked.len())]
                            .iter()
                            .map(|item| item.1)
                            .collect::<Vec<_>>());
                    }
                    serde_json::to_writer(&mut *out, &report)?;
                    writeln!(out)?;
                }
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.probes.iter().any(|p| !(30..=315).contains(p))
        || args
            .floors
            .iter()
            .any(|p| !(K..=CAP).contains(p) || *p == 30)
        || [&args.probes, &args.floors]
            .iter()
            .any(|xs| xs.iter().collect::<HashSet<_>>().len() != xs.len())
    {
        return Err(
            "expected distinct extra probes (30..315) and floors (10..64 excluding 30)".into(),
        );
    }
    let mut replay = Replay::open(&args)?;
    let mut output = BufWriter::new(io::stdout().lock());
    let lines = BufReader::new(File::open(args.input.join("queries.jsonl"))?).lines();
    let (start, n) = if args.holdout { (100, 900) } else { (0, 100) };
    let mut count = 0;
    for line in lines.skip(start).take(n) {
        let query: Query = serde_json::from_str(&line?)?;
        if query.index != start + count {
            return Err("unexpected query order".into());
        }
        replay.run(&query, &args, &mut output)?;
        count += 1;
    }
    if count != n {
        return Err("incomplete query split".into());
    }
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_applied_after_the_floor_and_bounds() {
        let mut rows: Vec<_> = (0..66)
            .map(|i| Candidate {
                vec_slot: i,
                est_score: 66.0 - i as f32,
                upper_bound: 1.0,
                lower_bound: 0.0,
            })
            .collect();
        // Below threshold inside the protected prefix and immediately after it.
        rows[29].upper_bound = 0.5;
        rows[30].upper_bound = 0.5;
        let (chosen, stop) = select(&rows, 30, 1.0);
        assert_eq!(chosen.len(), 64);
        assert_eq!(stop, 65);
        assert!(chosen.contains(&29));
        assert!(!chosen.contains(&30));
        assert!(chosen.contains(&64));
        assert_eq!(loss(None, stop, false, false), "partition");
        assert_eq!(loss(Some(30), stop, false, false), "bound");
        assert_eq!(loss(Some(65), stop, false, false), "cap");
        assert_eq!(loss(Some(64), stop, true, false), "final");
        assert_eq!(loss(Some(64), stop, true, true), "hit");
        let (full, stop) = select(&rows, 64, 1.0);
        assert_eq!(stop, 64);
        assert_eq!(full, (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn equal_scores_use_document_id_at_the_cutoff() {
        let ids: Vec<_> = (0..11).rev().map(|i| format!("{i:02}")).collect();
        let hits = (0..11).map(|i| (i, 1.0)).collect();
        assert_eq!(top(hits, &ids), (1..=10).rev().collect::<Vec<_>>());
    }

    #[test]
    fn original_row_controls_visibility_not_the_physical_slot() {
        for v in [100, 20, 1] {
            assert_eq!((0..N).filter(|&i| visible(i, v)).count(), N * v / 100);
        }
        assert!(visible(101, 20));
        assert!(!visible(101, 1));
        assert!(visible(100, 1));
        assert!(!visible(102, 20));
    }
}
