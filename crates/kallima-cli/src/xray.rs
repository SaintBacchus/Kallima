use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use kallima_core::{
    is_sys_table_name, ConsistencyLevel, Filter, FullTextOptions, KallimaEngine, KallimaError,
    QueryRequest, ScanRequest, SnapshotRef, ValidityScope, WarmMode,
};
use serde_json::json;

use crate::cli::{ExplainArgs, OutputFormat, QueryArgs};
use crate::format::{
    batch_to_json, format_batch_table, format_bytes, format_query_profile, render_table,
};
use crate::CliResult;

fn parse_vector_arg(raw: &str) -> Result<Vec<f32>, KallimaError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        return serde_json::from_str::<Vec<f32>>(trimmed)
            .map_err(|e| KallimaError::InvalidArgument(format!("invalid --vector JSON: {e}")));
    }
    let mut vals = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: f32 = p.parse().map_err(|e| {
            KallimaError::InvalidArgument(format!("invalid float '{p}' in --vector: {e}"))
        })?;
        vals.push(v);
    }
    if vals.is_empty() {
        return Err(KallimaError::InvalidArgument(
            "--vector must contain at least one f32 value".into(),
        ));
    }
    Ok(vals)
}

fn parse_filter_arg(raw: &str) -> Result<Filter, KallimaError> {
    serde_json::from_str::<Filter>(raw)
        .map_err(|e| KallimaError::InvalidArgument(format!("invalid --filter JSON: {e}")))
}

fn parse_consistency(raw: &str) -> Result<ConsistencyLevel, KallimaError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "strong" => Ok(ConsistencyLevel::Strong),
        "eventual" => Ok(ConsistencyLevel::Eventual),
        other => Err(KallimaError::InvalidArgument(format!(
            "unsupported --consistency '{other}'; expected 'strong' or 'eventual'"
        ))),
    }
}

fn parse_validity(raw: &str) -> Result<ValidityScope, KallimaError> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower == "current" {
        return Ok(ValidityScope::Current);
    }
    if lower == "all" {
        return Ok(ValidityScope::All);
    }
    if let Some(ms_str) = lower.strip_prefix("at:") {
        let ms: i64 = ms_str.trim().parse().map_err(|e| {
            KallimaError::InvalidArgument(format!("invalid --validity '{raw}': {e}"))
        })?;
        return Ok(ValidityScope::AtMs(ms));
    }
    Err(KallimaError::InvalidArgument(format!(
        "unsupported --validity '{raw}'; expected 'current', 'all', or 'at:<unix_ms>'"
    )))
}

/// Runs `kallima query <ns> ... [--profile]`.
pub async fn cmd_query(
    engine: &KallimaEngine,
    args: &QueryArgs,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let vector = args.vector.as_deref().map(parse_vector_arg).transpose()?;
    let filter = args.filter.as_deref().map(parse_filter_arg).transpose()?;
    let consistency = parse_consistency(&args.consistency)?;
    let validity = parse_validity(&args.validity)?;
    let as_of = match (&args.as_of_epoch, &args.as_of_tag, &args.as_of_ts) {
        (Some(ep), None, None) => Some(SnapshotRef::Epoch(*ep)),
        (None, Some(tag), None) => Some(SnapshotRef::Tag(tag.clone())),
        (None, None, Some(ts)) => Some(SnapshotRef::TimestampMs(*ts)),
        (None, None, None) => None,
        _ => {
            return Err(KallimaError::InvalidArgument(
                "specify at most one of --as-of-epoch, --as-of-tag, or --as-of-ts".into(),
            ));
        }
    };

    let req = QueryRequest {
        text: args.text.clone(),
        vector,
        top_k: args.top_k,
        filter,
        consistency,
        rerank_exact: !args.no_rerank_exact || args.rerank_exact,
        fulltext_options: FullTextOptions {
            include_snippets: args.snippets,
            ..FullTextOptions::default()
        },
        as_of,
        validity,
        profile: args.profile,
        ..QueryRequest::default()
    };

    let resp = engine.query(&args.namespace, req).await?;

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "query",
            "namespace": args.namespace,
            "cache_status": resp.cache_status,
            "took_ms": resp.took_ms,
            "result_count": resp.results.len(),
            "results": resp.results,
            "profile": resp.profile,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            let mut out = String::new();
            let _ = writeln!(
                out,
                "Query '{}' -> {} hit(s) in {:.2} ms (cache={:?})",
                args.namespace,
                resp.results.len(),
                resp.took_ms,
                resp.cache_status
            );
            if !resp.results.is_empty() {
                let rows: Vec<Vec<String>> = resp
                    .results
                    .iter()
                    .enumerate()
                    .map(|(i, hit)| {
                        let preview = hit
                            .snippet
                            .as_deref()
                            .or(hit.text.as_deref())
                            .unwrap_or("")
                            .chars()
                            .take(64)
                            .collect::<String>()
                            .replace('\n', " ");
                        vec![
                            (i + 1).to_string(),
                            hit.id.clone(),
                            format!("{:.4}", hit.score),
                            preview,
                        ]
                    })
                    .collect();
                out.push_str(&render_table(
                    &["RANK", "DOC_ID", "SCORE", "TEXT / SNIPPET"],
                    &rows,
                ));
            }
            if let Some(ref prof) = resp.profile {
                out.push('\n');
                out.push_str(&format_query_profile(prof));
            }
            out
        }
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima explain <ns> ... [--analyze] [--scan]`.
pub async fn cmd_explain(
    engine: &KallimaEngine,
    args: &ExplainArgs,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let filter = args.filter.as_deref().map(parse_filter_arg).transpose()?;

    let report = if args.scan || is_sys_table_name(&args.namespace) {
        let req = ScanRequest {
            filter,
            limit: args.top_k,
            ..ScanRequest::default()
        };
        engine
            .explain_scan(&args.namespace, req, args.analyze)
            .await?
    } else {
        let vector = args.vector.as_deref().map(parse_vector_arg).transpose()?;
        let req = QueryRequest {
            text: args.text.clone(),
            vector,
            top_k: args.top_k,
            filter,
            ..QueryRequest::default()
        };
        engine.explain(&args.namespace, req, args.analyze).await?
    };

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "explain",
            "report": report,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            let mut out = String::new();
            let _ = writeln!(
                out,
                "=== EXPLAIN{} '{}' [table_rows={} segs={} stats={} strategy={:?}] ===",
                if report.analyze { " ANALYZE" } else { "" },
                report.namespace,
                report.table_rows,
                report.segment_count,
                report.stats_source,
                report.chosen_vector_strategy
            );
            let _ = writeln!(
                out,
                "Estimated: rows={:.1} selectivity={:.4} | Rules: {}",
                report.estimated_rows,
                report.estimated_selectivity,
                if report.optimizer_rules_applied.is_empty() {
                    "none".to_string()
                } else {
                    report.optimizer_rules_applied.join(", ")
                }
            );
            out.push_str("\nLogical Plan:\n");
            out.push_str(&report.logical_plan);
            if !report.logical_plan.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("\nPhysical Plan:\n");
            out.push_str(&report.physical_plan_text);
            if !report.physical_plan_text.ends_with('\n') {
                out.push('\n');
            }
            out
        }
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima heatmap [<metric|ns>] [--metric M] [--list] [--html path] [--probe-ns ns]`.
#[allow(clippy::too_many_arguments)]
pub async fn cmd_heatmap(
    engine: &KallimaEngine,
    target: Option<&str>,
    metric_flag: Option<&str>,
    list: bool,
    html_out: Option<&Path>,
    probe_ns: Option<&str>,
    probe_text: Option<&str>,
    probe_runs: usize,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let available = engine.heatmap_metrics();
    if list {
        let stdout = match fmt {
            OutputFormat::Json => serde_json::to_string_pretty(&json!({
                "command": "heatmap",
                "metrics": available,
            }))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
            OutputFormat::Table => {
                let rows: Vec<Vec<String>> =
                    available.iter().map(|m| vec![(*m).to_string()]).collect();
                render_table(&["HEATMAP_METRIC"], &rows)
            }
        };
        return Ok(CliResult::ok(stdout));
    }

    // Disambiguate positional `<target>`: if it matches a known metric name, use it as the metric;
    // otherwise treat it as a namespace to live-probe (supporting `kallima heatmap <ns> --html ...`).
    let (resolved_metric, resolved_probe_ns) = match (metric_flag, target, probe_ns) {
        (Some(m), _, p) => (m.to_string(), p.map(str::to_string)),
        (None, Some(t), Some(p)) => (t.to_string(), Some(p.to_string())),
        (None, Some(t), None) => {
            if available.contains(&t) {
                (t.to_string(), None)
            } else {
                ("query_phase".to_string(), Some(t.to_string()))
            }
        }
        (None, None, Some(p)) => ("query_phase".to_string(), Some(p.to_string())),
        (None, None, None) => ("query_phase".to_string(), None),
    };

    if let Some(ref ns) = resolved_probe_ns {
        let runs = probe_runs.clamp(1, 64);
        for _ in 0..runs {
            let req = QueryRequest {
                text: probe_text.map(str::to_string),
                top_k: 5,
                profile: true,
                ..QueryRequest::default()
            };
            let _ = engine.query(ns, req).await?;
        }
    }

    let Some(snapshot) = engine.latency_heatmap(&resolved_metric) else {
        let suggestion =
            kallima_core::format_did_you_mean(&resolved_metric, available.iter().copied());
        return Err(KallimaError::InvalidArgument(format!(
            "unknown heatmap metric '{resolved_metric}'{suggestion}; available: {}",
            available.join(", ")
        )));
    };

    if let Some(html_path) = html_out {
        let html = engine
            .latency_heatmap_html(&resolved_metric)
            .ok_or_else(|| {
                KallimaError::InvalidArgument(format!(
                    "failed to render HTML heatmap for '{resolved_metric}'"
                ))
            })?;
        if let Some(parent) = html_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(html_path, html)?;
    }

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "heatmap",
            "metric": resolved_metric,
            "probed_namespace": resolved_probe_ns,
            "html_written": html_out.map(|p| p.display().to_string()),
            "snapshot": snapshot,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            let mut out = engine
                .latency_heatmap_ascii(&resolved_metric)
                .unwrap_or_default();
            if !out.ends_with('\n') {
                out.push('\n');
            }
            if let Some(p) = html_out {
                let _ = writeln!(out, "Wrote standalone HTML heatmap to {}", p.display());
            }
            out
        }
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima slow-queries [--probe-ns ns --probe-text q]`.
pub async fn cmd_slow_queries(
    engine: &KallimaEngine,
    probe_ns: Option<&str>,
    probe_text: Option<&str>,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    if let Some(ns) = probe_ns {
        let req = QueryRequest {
            text: probe_text.map(str::to_string),
            top_k: 10,
            profile: true,
            ..QueryRequest::default()
        };
        let _ = engine.query(ns, req).await?;
    }

    let slow = engine.slow_queries();
    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "slow-queries",
            "count": slow.len(),
            "slow_queries": slow,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            if slow.is_empty() {
                "No slow queries captured in ring buffer.\n".to_string()
            } else {
                let rows: Vec<Vec<String>> = slow
                    .iter()
                    .map(|p| {
                        vec![
                            p.trace_id.clone(),
                            p.namespace.clone(),
                            format!("{:?}", p.cache_status),
                            format!("{:.2} ms", p.total_us as f64 / 1000.0),
                            format!("{} us", p.prepare_phase_us),
                            format!("{} us", p.query_phase_us),
                            format!("{} us", p.fetch_phase_us),
                            p.range_gets.to_string(),
                            format_bytes(p.bytes_downloaded),
                        ]
                    })
                    .collect();
                render_table(
                    &[
                        "TRACE_ID",
                        "NAMESPACE",
                        "CACHE",
                        "TOTAL",
                        "PREPARE_US",
                        "QUERY_US",
                        "FETCH_US",
                        "RANGES",
                        "DOWNLOADED",
                    ],
                    &rows,
                )
            }
        }
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima sys [<table_name>] [--list] [--warm-ns <ns>] [--limit N]`.
pub async fn cmd_sys(
    engine: &KallimaEngine,
    table: Option<&str>,
    list: bool,
    warm_namespaces: &[String],
    limit: usize,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let available = KallimaEngine::sys_table_names();
    if list || table.is_none() {
        let stdout = match fmt {
            OutputFormat::Json => serde_json::to_string_pretty(&json!({
                "command": "sys",
                "tables": available,
            }))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
            OutputFormat::Table => {
                let rows: Vec<Vec<String>> =
                    available.iter().map(|t| vec![(*t).to_string()]).collect();
                render_table(&["SYSTEM_VIRTUAL_TABLE"], &rows)
            }
        };
        return Ok(CliResult::ok(stdout));
    }

    for ns in warm_namespaces {
        let _ = engine.warm_namespace(ns, WarmMode::MetadataOnly).await?;
    }

    let tbl = table.unwrap_or("");
    let batch = engine.read_sys_table(tbl).await?;
    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&batch_to_json(tbl, &batch, limit))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => format_batch_table(&batch, limit),
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima prometheus` (zero-daemon Prometheus exposition text export).
pub fn cmd_prometheus(
    engine: &KallimaEngine,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let text = engine.render_prometheus_text();
    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "prometheus",
            "text": text,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => text,
    };
    Ok(CliResult::ok(stdout))
}
