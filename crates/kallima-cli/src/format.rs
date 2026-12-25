use std::fmt::Write as _;

use kallima_core::{ColumnBatch, QueryProfile, ScalarValue};
use serde_json::{json, Map, Value};

/// Formats byte counts cleanly for human-readable terminal tables.
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Renders an aligned plain-ASCII table with header separator.
pub fn render_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let ncols = headers.len();
    if ncols == 0 {
        return String::new();
    }
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().take(ncols).enumerate() {
            let len = cell.chars().count();
            if len > widths[i] {
                widths[i] = len;
            }
        }
    }

    let mut out = String::new();
    write_row(&mut out, headers.iter().copied(), &widths);
    for (i, w) in widths.iter().enumerate() {
        if i > 0 {
            out.push_str("-+-");
        }
        for _ in 0..*w {
            out.push('-');
        }
    }
    out.push('\n');
    for row in rows {
        write_row(
            &mut out,
            (0..ncols).map(|i| row.get(i).map_or("", String::as_str)),
            &widths,
        );
    }
    out
}

fn write_row<'a>(out: &mut String, cells: impl Iterator<Item = &'a str>, widths: &[usize]) {
    for (i, cell) in cells.enumerate() {
        if i > 0 {
            out.push_str(" | ");
        }
        let w = widths.get(i).copied().unwrap_or(0);
        let len = cell.chars().count();
        out.push_str(cell);
        for _ in len..w {
            out.push(' ');
        }
    }
    out.push('\n');
}

/// Converts a [`ScalarValue`] into a compact display string for terminal tables.
pub fn scalar_to_display(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null => "NULL".to_string(),
        ScalarValue::Bool(b) => b.to_string(),
        ScalarValue::I8(n) => n.to_string(),
        ScalarValue::I16(n) => n.to_string(),
        ScalarValue::I32(n) => n.to_string(),
        ScalarValue::I64(n) => n.to_string(),
        ScalarValue::U8(n) => n.to_string(),
        ScalarValue::U16(n) => n.to_string(),
        ScalarValue::U32(n) => n.to_string(),
        ScalarValue::U64(n) => n.to_string(),
        ScalarValue::F16(bits) => format!("f16({bits:#06x})"),
        ScalarValue::F32(f) => format!("{f:.4}"),
        ScalarValue::F64(f) => format!("{f:.4}"),
        ScalarValue::Decimal { value, scale, .. } => format!("{value}e-{}", *scale),
        ScalarValue::Utf8(s) => s.clone(),
        ScalarValue::Binary(b) => format!("<{} bytes>", b.len()),
        ScalarValue::Date32(d) => format!("date32({d})"),
        ScalarValue::Timestamp { value, .. } => value.to_string(),
        ScalarValue::List(items) | ScalarValue::FixedSizeList(items) => {
            let inner: Vec<String> = items.iter().map(scalar_to_display).collect();
            format!("[{}]", inner.join(", "))
        }
        ScalarValue::Struct(map) => {
            let pairs: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{k}: {}", scalar_to_display(val)))
                .collect();
            format!("{{{}}}", pairs.join(", "))
        }
        ScalarValue::Extension { id, value } => format!("{id}({})", scalar_to_display(value)),
    }
}

/// Converts a [`ScalarValue`] into a structured JSON [`Value`].
pub fn scalar_to_json(v: &ScalarValue) -> Value {
    match v {
        ScalarValue::Null => Value::Null,
        ScalarValue::Bool(b) => Value::Bool(*b),
        ScalarValue::I8(n) => json!(*n),
        ScalarValue::I16(n) => json!(*n),
        ScalarValue::I32(n) => json!(*n),
        ScalarValue::I64(n) => json!(*n),
        ScalarValue::U8(n) => json!(*n),
        ScalarValue::U16(n) => json!(*n),
        ScalarValue::U32(n) => json!(*n),
        ScalarValue::U64(n) => json!(*n),
        ScalarValue::F16(bits) => json!(*bits),
        ScalarValue::F32(f) => json!(*f),
        ScalarValue::F64(f) => json!(*f),
        ScalarValue::Decimal {
            value,
            precision,
            scale,
        } => json!({ "value": value.to_string(), "precision": precision, "scale": scale }),
        ScalarValue::Utf8(s) => Value::String(s.clone()),
        ScalarValue::Binary(b) => json!(b),
        ScalarValue::Date32(d) => json!(*d),
        ScalarValue::Timestamp { value, tz, .. } => {
            json!({ "value": value, "tz": tz })
        }
        ScalarValue::List(items) | ScalarValue::FixedSizeList(items) => {
            Value::Array(items.iter().map(scalar_to_json).collect())
        }
        ScalarValue::Struct(map) => {
            let mut obj = Map::new();
            for (k, val) in map {
                obj.insert(k.clone(), scalar_to_json(val));
            }
            Value::Object(obj)
        }
        ScalarValue::Extension { id, value } => {
            json!({ "id": id, "value": scalar_to_json(value) })
        }
    }
}

/// Renders a typed [`ColumnBatch`] as an aligned terminal table up to `limit` rows.
pub fn format_batch_table(batch: &ColumnBatch, limit: usize) -> String {
    let headers: Vec<&str> = batch.schema.iter().map(|(name, _)| name.as_str()).collect();
    let total = batch.selection.len();
    let take = total.min(limit);
    let mut rows = Vec::with_capacity(take);
    for pos in 0..take {
        let Some(row_idx) = batch.selection.row_at(pos) else {
            continue;
        };
        let row_usize = row_idx as usize;
        let row: Vec<String> = batch
            .columns
            .iter()
            .map(|col| scalar_to_display(&col.get_scalar(row_usize)))
            .collect();
        rows.push(row);
    }
    let mut out = render_table(&headers, &rows);
    let _ = writeln!(out, "({take} / {total} row(s))");
    out
}

/// Converts a typed [`ColumnBatch`] into a stable JSON object `{columns, row_count, total_rows, rows}`.
pub fn batch_to_json(table_name: &str, batch: &ColumnBatch, limit: usize) -> Value {
    let cols: Vec<String> = batch.schema.iter().map(|(name, _)| name.clone()).collect();
    let total = batch.selection.len();
    let take = total.min(limit);
    let mut rows = Vec::with_capacity(take);
    for pos in 0..take {
        let Some(row_idx) = batch.selection.row_at(pos) else {
            continue;
        };
        let row_usize = row_idx as usize;
        let mut obj = Map::new();
        for (col_idx, (name, _)) in batch.schema.iter().enumerate() {
            if let Some(col) = batch.columns.get(col_idx) {
                obj.insert(name.clone(), scalar_to_json(&col.get_scalar(row_usize)));
            }
        }
        rows.push(Value::Object(obj));
    }
    json!({
        "table": table_name,
        "columns": cols,
        "row_count": rows.len(),
        "total_rows": total,
        "rows": rows,
    })
}

/// Formats an ES-style Query Phase / Fetch Phase [`QueryProfile`] breakdown for terminal output.
pub fn format_query_profile(p: &QueryProfile) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Profile [trace_id={} cache={:?} total={:.2} ms results={}]",
        p.trace_id,
        p.cache_status,
        p.total_us as f64 / 1000.0,
        p.result_count
    );
    let _ = writeln!(
        out,
        "  Preparation   {:>6} us (manifest={} wal={})",
        p.prepare_phase_us, p.manifest_us, p.wal_replay_us
    );
    let _ = writeln!(
        out,
        "  Query Phase : {:>6} us (filter={} bm25={} vec_coarse={} vec_part_io={} vec_fastscan={} rrf_decay={})",
        p.query_phase_us,
        p.filter_us,
        p.bm25_us,
        p.vec_coarse_us,
        p.vec_part_io_us,
        p.vec_fastscan_us,
        p.rrf_decay_us
    );
    let _ = writeln!(
        out,
        "  Fetch Phase : {:>6} us (rerank_io={} rerank_cpu={} doc_hydrate={} snippet={})",
        p.fetch_phase_us, p.rerank_io_us, p.rerank_cpu_us, p.doc_hydrate_us, p.snippet_us
    );
    let _ = writeln!(
        out,
        "  Queues & IO : io_wait={} us | cpu_wait={} us | range_gets={} | downloaded={} | peak_mem={}",
        p.io_queue_wait_us,
        p.cpu_queue_wait_us,
        p.range_gets,
        format_bytes(p.bytes_downloaded),
        format_bytes(p.peak_mem_bytes)
    );
    let _ = writeln!(
        out,
        "  Pruning     : parts_probed={} pruned={} cache_hit={} fetched={} | stage1={} exact_reranked={}",
        p.partitions_probed,
        p.partitions_pruned,
        p.partitions_cache_hit,
        p.partitions_fetched,
        p.candidates_stage1,
        p.reranked_exact
    );
    out
}
