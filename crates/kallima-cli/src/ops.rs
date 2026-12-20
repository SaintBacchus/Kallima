use std::fmt::Write as _;

use kallima_core::{
    KallimaEngine, KallimaError, SnapshotRef, VerifyIssue, VerifyOptions, VerifyReport,
};
use serde::Serialize;
use serde_json::json;

use crate::cli::{OutputFormat, SnapshotCommand};
use crate::format::{format_bytes, render_table};
use crate::{CliResult, EXIT_INTEGRITY_VIOLATION, EXIT_OK, EXIT_USAGE};

/// Runs `kallima namespaces [--filter-prefix <P>]` (strictly read-only).
pub async fn cmd_namespaces(
    engine: &KallimaEngine,
    filter_prefix: Option<&str>,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let mut namespaces = engine.list_namespaces(filter_prefix).await?;
    namespaces.sort();
    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "namespaces",
            "count": namespaces.len(),
            "namespaces": namespaces,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            if namespaces.is_empty() {
                "No active namespaces found.\n".to_string()
            } else {
                let rows: Vec<Vec<String>> = namespaces.into_iter().map(|n| vec![n]).collect();
                let mut s = render_table(&["NAMESPACE"], &rows);
                let _ = writeln!(s, "({} namespace(s))", rows.len());
                s
            }
        }
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima inspect <ns> [--stats]` (strictly read-only).
pub async fn cmd_inspect(
    engine: &KallimaEngine,
    ns: &str,
    include_stats: bool,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let insp = engine.inspect_namespace(ns).await?;
    let table_stats = if include_stats && !insp.has_tombstone {
        Some(engine.table_stats(ns).await?)
    } else {
        None
    };

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "inspect",
            "inspection": insp,
            "table_stats": table_stats,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            let mut out = String::new();
            let _ = writeln!(out, "=== Namespace Inspection: {} ===", insp.namespace);
            let _ = writeln!(
                out,
                "Status         : {}",
                if insp.has_tombstone {
                    "TOMBSTONED (deleted)"
                } else {
                    "ACTIVE"
                }
            );
            let _ = writeln!(
                out,
                "Manifest       : latest_epoch={} (retained={}, oldest={:?}, schema_v={:?})",
                insp.latest_manifest_epoch
                    .map_or_else(|| "none".to_string(), |e| e.to_string()),
                insp.manifest_epoch_count,
                insp.oldest_manifest_epoch,
                insp.schema_version
            );
            let _ = writeln!(
                out,
                "WAL            : compacted_seq={} | uncompacted={} ({})",
                insp.compacted_wal_seq,
                insp.uncompacted_wal_count,
                format_bytes(insp.uncompacted_wal_bytes)
            );
            let _ = writeln!(
                out,
                "Docs & Storage : live_docs={} | segments={} ({}) | remote_objects={} ({})",
                insp.total_live_docs,
                insp.segments.len(),
                format_bytes(insp.total_segment_bytes),
                insp.total_remote_objects,
                format_bytes(insp.total_remote_bytes)
            );
            let _ = writeln!(
                out,
                "Vectors        : primary_dim={:?} | metric={:?} | named_spaces={}",
                insp.vector_dim,
                insp.distance_metric,
                if insp.named_vector_dims.is_empty() {
                    "none".to_string()
                } else {
                    insp.named_vector_dims
                        .iter()
                        .map(|(k, d)| format!("{k}:{d}d"))
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
            let _ = writeln!(
                out,
                "GC & Snapshots : pending_gc={} (eligible_now={}) | pinned_snapshots={} | retention_ms={:?}",
                insp.pending_gc_count,
                insp.pending_gc_eligible_count,
                insp.pinned_snapshots.len(),
                insp.retention_ms
            );
            if let Some(ref q) = insp.quota {
                let _ = writeln!(
                    out,
                    "Quota          : max_docs={:?} max_storage={:?} max_qps={:?} max_egress_per_min={:?}",
                    q.max_docs, q.max_storage_bytes, q.max_qps, q.max_egress_bytes_per_min
                );
            }
            if !insp.column_catalog.is_empty() {
                let _ = writeln!(
                    out,
                    "ColumnCatalog  : next_id={} | active_cols={} | dropped_cols={}",
                    insp.column_catalog.next_column_id,
                    insp.column_catalog.columns.len(),
                    insp.column_catalog.dropped_columns.len()
                );
            }

            if !insp.segments.is_empty() {
                out.push('\n');
                let seg_rows: Vec<Vec<String>> = insp
                    .segments
                    .iter()
                    .map(|s| {
                        vec![
                            s.seg_id.clone(),
                            format!("L{}", s.level),
                            s.live_docs().to_string(),
                            format!("{}/{}", s.deleted_count, s.doc_count),
                            s.del_gen.to_string(),
                            format_bytes(s.size_bytes),
                            s.fulltext_engine.clone(),
                            s.vector_engine.clone(),
                            s.tokenizer_id.clone(),
                        ]
                    })
                    .collect();
                out.push_str(&render_table(
                    &[
                        "SEG_ID",
                        "TIER",
                        "LIVE",
                        "DEL/TOTAL",
                        "DEL_GEN",
                        "SIZE",
                        "FT_ENGINE",
                        "VEC_ENGINE",
                        "TOKENIZER",
                    ],
                    &seg_rows,
                ));
            }

            if !insp.pinned_snapshots.is_empty() {
                out.push('\n');
                let pin_rows: Vec<Vec<String>> = insp
                    .pinned_snapshots
                    .iter()
                    .map(|p| {
                        vec![
                            p.name.clone(),
                            p.epoch.to_string(),
                            p.created_at_ms.to_string(),
                            p.expires_at_ms
                                .map_or_else(|| "never".to_string(), |t| t.to_string()),
                        ]
                    })
                    .collect();
                out.push_str(&render_table(
                    &["SNAPSHOT_TAG", "EPOCH", "CREATED_AT_MS", "EXPIRES_AT_MS"],
                    &pin_rows,
                ));
            }

            if let Some(ref ts) = table_stats {
                out.push('\n');
                let _ = writeln!(
                    out,
                    "TableStats [source={} total_rows={} segments={}]",
                    ts.stats_source, ts.total_rows, ts.segment_count
                );
                if !ts.columns.is_empty() {
                    let stat_rows: Vec<Vec<String>> = ts
                        .columns
                        .iter()
                        .map(|(col, st)| {
                            vec![
                                col.clone(),
                                format!("{:.1}", st.ndv()),
                                format!("{:.2}%", st.null_fraction() * 100.0),
                                st.mcv.len().to_string(),
                            ]
                        })
                        .collect();
                    out.push_str(&render_table(
                        &["COLUMN", "HLL_NDV", "NULL_PCT", "MCV_COUNT"],
                        &stat_rows,
                    ));
                }
            }
            out
        }
    };

    Ok(CliResult::ok(stdout))
}

#[derive(Debug, Serialize)]
struct FsckRepairAction {
    action: &'static str,
    target: String,
    bytes: u64,
    applied: bool,
}

#[derive(Debug, Serialize)]
struct FsckEnvelope {
    command: &'static str,
    namespace: String,
    deep: bool,
    repair_requested: bool,
    dry_run: bool,
    healthy: bool,
    report: VerifyReport,
    planned_or_applied_repairs: Vec<FsckRepairAction>,
    unrepairable_issues: Vec<VerifyIssue>,
    post_repair_report: Option<VerifyReport>,
}

fn is_auto_repairable_issue(issue: &VerifyIssue) -> bool {
    matches!(issue, VerifyIssue::OrphanObjectsFound { .. })
}

/// Runs `kallima fsck <ns> [--deep] [--fast] [--repair] [--dry-run] [--min-age-secs N]`.
///
/// Follows HBase `hbck2` safety semantics:
/// - Default (no `--repair`): strictly read-only integrity check; exit `0` if healthy, `3` if unhealthy.
/// - `--repair --dry-run`: computes exact safe orphan sweep actions without deleting or modifying any object!
/// - `--repair` (live): sweeps eligible unreachable orphans, then re-runs `verify_namespace` to report
///   post-repair health (exit `0` if healthy, `3` if unrepairable corruption remains).
#[allow(clippy::too_many_arguments)]
pub async fn cmd_fsck(
    engine: &KallimaEngine,
    ns: &str,
    deep: bool,
    fast: bool,
    repair: bool,
    dry_run: bool,
    min_age_secs: u64,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let verify_checksums = deep && !fast;
    let opts = VerifyOptions {
        verify_checksums,
        detect_orphans: true,
    };
    let report = engine.verify_namespace(ns, opts).await?;
    let unrepairable: Vec<VerifyIssue> = report
        .issues
        .iter()
        .filter(|i| !is_auto_repairable_issue(i))
        .cloned()
        .collect();

    let mut actions: Vec<FsckRepairAction> = Vec::new();
    let mut post_repair_report: Option<VerifyReport> = None;

    if repair && !report.orphan_objects.is_empty() {
        let plan = engine.plan_sweep_orphans(ns, min_age_secs).await?;
        if dry_run {
            for cand in &plan.orphan_objects {
                actions.push(FsckRepairAction {
                    action: "sweep_orphan",
                    target: cand.rel_key.clone(),
                    bytes: cand.size_bytes,
                    applied: false,
                });
            }
        } else {
            let _swept = engine.sweep_orphans(ns, min_age_secs).await?;
            for cand in &plan.orphan_objects {
                actions.push(FsckRepairAction {
                    action: "sweep_orphan",
                    target: cand.rel_key.clone(),
                    bytes: cand.size_bytes,
                    applied: true,
                });
            }
            post_repair_report = Some(engine.verify_namespace(ns, opts).await?);
        }
    }

    let final_healthy = match (&post_repair_report, repair && dry_run) {
        (Some(post), _) => post.healthy,
        (None, true) => unrepairable.is_empty(),
        (None, false) => report.healthy,
    };

    let exit_code = if final_healthy {
        EXIT_OK
    } else {
        EXIT_INTEGRITY_VIOLATION
    };

    let envelope = FsckEnvelope {
        command: "fsck",
        namespace: ns.to_string(),
        deep: verify_checksums,
        repair_requested: repair,
        dry_run,
        healthy: final_healthy,
        report,
        planned_or_applied_repairs: actions,
        unrepairable_issues: unrepairable,
        post_repair_report,
    };

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&envelope)
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => {
            let mut out = String::new();
            let _ = writeln!(
                out,
                "=== FSCK Report: {} [mode={} repair={} dry_run={}] ===",
                envelope.namespace,
                if envelope.deep { "deep" } else { "fast" },
                envelope.repair_requested,
                envelope.dry_run
            );
            let _ = writeln!(
                out,
                "Status   : {} (manifest_epoch={:?})",
                if envelope.healthy {
                    "HEALTHY"
                } else {
                    "UNHEALTHY"
                },
                envelope.report.manifest_epoch
            );
            let _ = writeln!(
                out,
                "Checked  : segments={} | wals={} | del_bitmaps={} | orphans={}",
                envelope.report.checked_segments,
                envelope.report.checked_wals,
                envelope.report.checked_del_bitmaps,
                envelope.report.orphan_objects.len()
            );
            if !envelope.report.issues.is_empty() {
                out.push_str("\nIssues:\n");
                for issue in &envelope.report.issues {
                    let _ = writeln!(out, "  - {issue:?}");
                }
            }
            if !envelope.planned_or_applied_repairs.is_empty() {
                out.push_str(if envelope.dry_run {
                    "\nPlanned Repair Actions (DRY-RUN — 0 mutations applied):\n"
                } else {
                    "\nApplied Repair Actions:\n"
                });
                let rows: Vec<Vec<String>> = envelope
                    .planned_or_applied_repairs
                    .iter()
                    .map(|a| {
                        vec![
                            a.action.to_string(),
                            a.target.clone(),
                            format_bytes(a.bytes),
                            if a.applied { "APPLIED" } else { "DRY_RUN" }.to_string(),
                        ]
                    })
                    .collect();
                out.push_str(&render_table(
                    &["ACTION", "OBJECT_KEY", "SIZE", "STATE"],
                    &rows,
                ));
            }
            if let Some(ref post) = envelope.post_repair_report {
                let _ = writeln!(
                    out,
                    "\nPost-Repair Status: {} (remaining_issues={}, remaining_orphans={})",
                    if post.healthy { "HEALTHY" } else { "UNHEALTHY" },
                    post.issues.len(),
                    post.orphan_objects.len()
                );
            }
            out
        }
    };

    Ok(CliResult {
        exit_code,
        stdout,
        stderr: String::new(),
    })
}

/// Runs `kallima sweep-orphans [<ns> | --all] [--min-age-secs N] [--dry-run]`.
pub async fn cmd_sweep_orphans(
    engine: &KallimaEngine,
    namespace: Option<&str>,
    all: bool,
    min_age_secs: u64,
    dry_run: bool,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    if !all && namespace.is_none() {
        return Ok(CliResult::usage(
            "sweep-orphans requires either <namespace> or --all\n",
        ));
    }
    if all && namespace.is_some() {
        return Ok(CliResult::usage(
            "sweep-orphans accepts either <namespace> or --all, not both\n",
        ));
    }

    if dry_run {
        let plan = if all {
            engine.plan_sweep_all_orphans(min_age_secs).await?
        } else if let Some(ns) = namespace {
            engine.plan_sweep_orphans(ns, min_age_secs).await?
        } else {
            return Ok(CliResult::usage("missing namespace\n"));
        };
        let stdout = match fmt {
            OutputFormat::Json => serde_json::to_string_pretty(&json!({
                "command": "sweep-orphans",
                "scope": if all { "all" } else { namespace.unwrap_or("") },
                "min_age_secs": min_age_secs,
                "plan": plan,
            }))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
            OutputFormat::Table => {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "=== Orphan Sweep Plan (DRY-RUN — 0 objects deleted) ==="
                );
                let _ = writeln!(
                    out,
                    "Namespaces Scanned : {} | Candidates: {} | Reclaimable: {}",
                    plan.namespaces_scanned,
                    plan.orphan_objects.len(),
                    format_bytes(plan.orphan_bytes_reclaimable)
                );
                if !plan.orphan_objects.is_empty() {
                    let rows: Vec<Vec<String>> = plan
                        .orphan_objects
                        .iter()
                        .map(|c| {
                            vec![
                                c.rel_key.clone(),
                                format_bytes(c.size_bytes),
                                format!("{}s", c.age_ms / 1000),
                            ]
                        })
                        .collect();
                    out.push_str(&render_table(&["ORPHAN_KEY", "SIZE", "AGE"], &rows));
                }
                out
            }
        };
        return Ok(CliResult::ok(stdout));
    }

    let report = if all {
        engine.sweep_all_orphans(min_age_secs).await?
    } else if let Some(ns) = namespace {
        engine.sweep_orphans(ns, min_age_secs).await?
    } else {
        return Ok(CliResult::usage("missing namespace\n"));
    };

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "sweep-orphans",
            "scope": if all { "all" } else { namespace.unwrap_or("") },
            "dry_run": false,
            "min_age_secs": min_age_secs,
            "report": report,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => format!(
            "Swept orphans across {} namespace(s): deleted={} object(s), reclaimed={}.\n",
            report.namespaces_scanned,
            report.orphan_objects_deleted,
            format_bytes(report.orphan_bytes_reclaimed)
        ),
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima compact <ns> [--full] [--dry-run]`.
pub async fn cmd_compact(
    engine: &KallimaEngine,
    ns: &str,
    full: bool,
    dry_run: bool,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    if dry_run {
        let plan = engine.plan_compaction(ns, full).await?;
        let stdout = match fmt {
            OutputFormat::Json => serde_json::to_string_pretty(&json!({
                "command": "compact",
                "plan": plan,
            }))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
            OutputFormat::Table => {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "=== Compaction Plan (DRY-RUN — 0 mutations): {} ===",
                    plan.namespace
                );
                let _ = writeln!(
                    out,
                    "Mode         : {} | Would Perform: {}",
                    if plan.force_full {
                        "full-major"
                    } else {
                        "tiered"
                    },
                    plan.would_perform
                );
                let _ = writeln!(out, "Reason       : {}", plan.reason);
                let _ = writeln!(
                    out,
                    "Inputs       : epoch={} | uncompacted_wals={} ({}) | segments={} ({}) | del_bitmaps={}",
                    plan.current_epoch,
                    plan.uncompacted_wal_count,
                    format_bytes(plan.uncompacted_wal_bytes),
                    plan.segments_before,
                    format_bytes(plan.total_segment_bytes),
                    plan.del_bitmaps_active
                );
                let _ = writeln!(
                    out,
                    "GC Protection: pending_gc_eligible={} | pinned_snapshots_protected={}",
                    plan.pending_gc_eligible, plan.pinned_snapshots_protected
                );
                out
            }
        };
        return Ok(CliResult::ok(stdout));
    }

    let report = if full {
        engine.compact_full(ns).await?
    } else {
        engine.compact(ns).await?
    };

    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "compact",
            "namespace": ns,
            "full": full,
            "dry_run": false,
            "report": report,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => format!(
            "Compacted '{ns}' (full={full}): performed={} epoch={} live_docs={} segs={}->{} seg_bytes={} written={} gc_deleted={}\n",
            report.performed,
            report.new_epoch,
            report.live_docs,
            report.segments_before,
            report.segments_after,
            format_bytes(report.segment_size_bytes),
            format_bytes(report.written_bytes),
            report.gc_deleted_objects
        ),
    };
    Ok(CliResult::ok(stdout))
}

/// Runs `kallima snapshots list|create|delete ...`.
pub async fn cmd_snapshots(
    engine: &KallimaEngine,
    action: &SnapshotCommand,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    match action {
        SnapshotCommand::List { namespace } => {
            let snaps = engine.list_snapshots(namespace).await?;
            let stdout = match fmt {
                OutputFormat::Json => serde_json::to_string_pretty(&json!({
                    "command": "snapshots.list",
                    "namespace": namespace,
                    "count": snaps.len(),
                    "snapshots": snaps,
                }))
                .map_err(|e| KallimaError::Serialization(e.to_string()))?,
                OutputFormat::Table => {
                    if snaps.is_empty() {
                        format!("No snapshots found for namespace '{namespace}'.\n")
                    } else {
                        let rows: Vec<Vec<String>> = snaps
                            .iter()
                            .map(|s| {
                                vec![
                                    s.epoch.to_string(),
                                    s.updated_at_ms.to_string(),
                                    s.live_docs.to_string(),
                                    s.segment_count.to_string(),
                                    format_bytes(s.total_segment_bytes),
                                    if s.pinned_names.is_empty() {
                                        "-".to_string()
                                    } else {
                                        s.pinned_names.join(",")
                                    },
                                ]
                            })
                            .collect();
                        render_table(
                            &[
                                "EPOCH",
                                "UPDATED_AT_MS",
                                "LIVE_DOCS",
                                "SEGMENTS",
                                "BYTES",
                                "PINNED_TAGS",
                            ],
                            &rows,
                        )
                    }
                }
            };
            Ok(CliResult::ok(stdout))
        }
        SnapshotCommand::Create {
            namespace,
            name,
            ttl_secs,
            dry_run,
        } => {
            if *dry_run {
                let insp = engine.inspect_namespace(namespace).await?;
                let payload = json!({
                    "command": "snapshots.create",
                    "namespace": namespace,
                    "name": name,
                    "ttl_secs": ttl_secs,
                    "dry_run": true,
                    "current_epoch": insp.latest_manifest_epoch,
                    "would_compact_uncompacted_wals": insp.uncompacted_wal_count,
                    "already_pinned": insp.pinned_snapshots.iter().any(|p| p.name == *name),
                });
                let stdout = match fmt {
                    OutputFormat::Json => serde_json::to_string_pretty(&payload)
                        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
                    OutputFormat::Table => format!(
                        "[DRY-RUN] Would pin snapshot '{name}' on '{namespace}' (current_epoch={:?}, pending_wals_to_flush={}, ttl_secs={:?}).\n",
                        insp.latest_manifest_epoch, insp.uncompacted_wal_count, ttl_secs
                    ),
                };
                return Ok(CliResult::ok(stdout));
            }
            let pin = engine.pin_snapshot(namespace, name, *ttl_secs).await?;
            let stdout = match fmt {
                OutputFormat::Json => serde_json::to_string_pretty(&json!({
                    "command": "snapshots.create",
                    "namespace": namespace,
                    "dry_run": false,
                    "snapshot": pin,
                }))
                .map_err(|e| KallimaError::Serialization(e.to_string()))?,
                OutputFormat::Table => format!(
                    "Pinned snapshot '{}' on '{}' at epoch {} (expires_at_ms={:?}).\n",
                    pin.name, namespace, pin.epoch, pin.expires_at_ms
                ),
            };
            Ok(CliResult::ok(stdout))
        }
        SnapshotCommand::Delete {
            namespace,
            name,
            dry_run,
        } => {
            if *dry_run {
                let insp = engine.inspect_namespace(namespace).await?;
                let exists = insp.pinned_snapshots.iter().any(|p| p.name == *name);
                let stdout = match fmt {
                    OutputFormat::Json => serde_json::to_string_pretty(&json!({
                        "command": "snapshots.delete",
                        "namespace": namespace,
                        "name": name,
                        "dry_run": true,
                        "exists": exists,
                    }))
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?,
                    OutputFormat::Table => format!(
                        "[DRY-RUN] Snapshot '{name}' on '{namespace}' exists={exists} (0 mutations applied).\n"
                    ),
                };
                return Ok(CliResult::ok(stdout));
            }
            let removed = engine.unpin_snapshot(namespace, name).await?;
            let stdout = match fmt {
                OutputFormat::Json => serde_json::to_string_pretty(&json!({
                    "command": "snapshots.delete",
                    "namespace": namespace,
                    "name": name,
                    "dry_run": false,
                    "removed": removed,
                }))
                .map_err(|e| KallimaError::Serialization(e.to_string()))?,
                OutputFormat::Table => {
                    format!("Unpinned snapshot '{name}' on '{namespace}': removed={removed}.\n")
                }
            };
            Ok(CliResult::ok(stdout))
        }
    }
}

/// Runs `kallima restore <ns> (--tag|--epoch|--timestamp-ms) [--dry-run]`.
pub async fn cmd_restore(
    engine: &KallimaEngine,
    ns: &str,
    tag: Option<String>,
    epoch: Option<u64>,
    timestamp_ms: Option<i64>,
    dry_run: bool,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    let target = match (tag, epoch, timestamp_ms) {
        (Some(t), None, None) => SnapshotRef::Tag(t),
        (None, Some(ep), None) => SnapshotRef::Epoch(ep),
        (None, None, Some(ts)) => SnapshotRef::TimestampMs(ts),
        _ => {
            return Ok(CliResult {
                exit_code: EXIT_USAGE,
                stdout: String::new(),
                stderr: "restore requires exactly one of --tag, --epoch, or --timestamp-ms\n"
                    .to_string(),
            });
        }
    };

    if dry_run {
        let plan = engine.plan_restore(ns, target).await?;
        let exit_code = if plan.all_target_artifacts_present {
            EXIT_OK
        } else {
            EXIT_INTEGRITY_VIOLATION
        };
        let stdout = match fmt {
            OutputFormat::Json => serde_json::to_string_pretty(&json!({
                "command": "restore",
                "plan": plan,
            }))
            .map_err(|e| KallimaError::Serialization(e.to_string()))?,
            OutputFormat::Table => {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "=== Restore Plan (DRY-RUN — 0 mutations): {} ===",
                    plan.namespace
                );
                let _ = writeln!(
                    out,
                    "Epoch Transition : {} -> target {} (would commit new epoch {})",
                    plan.current_epoch, plan.target_epoch, plan.next_epoch
                );
                let _ = writeln!(
                    out,
                    "Docs & Segments  : live_docs {} -> {} | target_segments={} ({})",
                    plan.current_live_docs,
                    plan.target_live_docs,
                    plan.target_segment_count,
                    format_bytes(plan.target_segment_bytes)
                );
                let _ = writeln!(
                    out,
                    "WAL Safety       : new_compacted_wal_seq={} | skipped_wals={}",
                    plan.new_compacted_wal_seq,
                    plan.skipped_wal_seqs.len()
                );
                let _ = writeln!(
                    out,
                    "Artifacts Check  : {}",
                    if plan.all_target_artifacts_present {
                        "OK (all target segments & del bitmaps present)"
                    } else {
                        "MISSING ARTIFACTS (restore would fail)"
                    }
                );
                if !plan.missing_artifacts.is_empty() {
                    for missing in &plan.missing_artifacts {
                        let _ = writeln!(out, "  - missing: {missing}");
                    }
                }
                out
            }
        };
        return Ok(CliResult {
            exit_code,
            stdout,
            stderr: String::new(),
        });
    }

    let restored = engine.restore_namespace(ns, target).await?;
    let stdout = match fmt {
        OutputFormat::Json => serde_json::to_string_pretty(&json!({
            "command": "restore",
            "namespace": ns,
            "dry_run": false,
            "new_epoch": restored.epoch,
            "live_docs": restored.total_live_docs(),
            "segment_count": restored.segments.len(),
            "compacted_wal_seq": restored.compacted_wal_seq,
        }))
        .map_err(|e| KallimaError::Serialization(e.to_string()))?,
        OutputFormat::Table => format!(
            "Restored '{ns}' cleanly: new_epoch={} live_docs={} segments={} compacted_wal_seq={}\n",
            restored.epoch,
            restored.total_live_docs(),
            restored.segments.len(),
            restored.compacted_wal_seq
        ),
    };
    Ok(CliResult::ok(stdout))
}
