//! Zero-daemon diagnostic & operations CLI library for Kallima.
//!
//! Exposes [`execute_cli`] and [`run_from_args`] so both the `kallima` binary and automated
//! integration tests share identical argument parsing, exit codes, and JSON/table rendering.

pub mod cli;
pub mod format;
pub mod ops;
pub mod xray;

use clap::Parser;
use kallima_core::{
    parse_hex_key_32, EngineConfig, ErrorCode, KallimaEngine, KallimaError, StorageConfig,
    StorageUriOptions,
};

use crate::cli::{Cli, Commands, OutputFormat};

/// Exit code: command succeeded (and `fsck` healthy).
pub const EXIT_OK: i32 = 0;
/// Exit code: general storage/IO/runtime failure.
pub const EXIT_ERROR: i32 = 1;
/// Exit code: invalid CLI usage, invalid argument, or unknown namespace/table.
pub const EXIT_USAGE: i32 = 2;
/// Exit code: integrity violation (`fsck` unhealthy or `restore --dry-run` missing artifacts).
pub const EXIT_INTEGRITY_VIOLATION: i32 = 3;

#[derive(Debug, Clone)]
pub struct CliResult {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl CliResult {
    pub fn ok(stdout: String) -> Self {
        Self {
            exit_code: EXIT_OK,
            stdout,
            stderr: String::new(),
        }
    }

    pub fn usage(msg: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_USAGE,
            stdout: String::new(),
            stderr: msg.into(),
        }
    }
}

/// Parses arguments from `std::env::args_os()`, executes the command, prints output, and returns
/// the deterministic process exit code (`0`, `1`, `2`, or `3`).
pub async fn run_from_env() -> i32 {
    match Cli::try_parse() {
        Ok(cli) => {
            let res = execute_cli(cli).await;
            if !res.stdout.is_empty() {
                print!("{}", res.stdout);
                if !res.stdout.ends_with('\n') {
                    println!();
                }
            }
            if !res.stderr.is_empty() {
                eprint!("{}", res.stderr);
                if !res.stderr.ends_with('\n') {
                    eprintln!();
                }
            }
            res.exit_code
        }
        Err(err) => {
            let is_help_or_version = matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            );
            let _ = err.print();
            if is_help_or_version {
                EXIT_OK
            } else {
                EXIT_USAGE
            }
        }
    }
}

/// Parses an explicit argument slice (for testing) and executes it without terminating the process.
pub async fn run_from_args<I, T>(args: I) -> CliResult
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    match Cli::try_parse_from(args) {
        Ok(cli) => execute_cli(cli).await,
        Err(err) => {
            let is_help_or_version = matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            );
            let rendered = err.to_string();
            if is_help_or_version {
                CliResult::ok(rendered)
            } else {
                CliResult::usage(rendered)
            }
        }
    }
}

fn exit_code_for_error(err: &KallimaError) -> i32 {
    let code = err.error_code();
    if matches!(
        code,
        ErrorCode::INVALID_ARGUMENT
            | ErrorCode::NAMESPACE_NOT_FOUND
            | ErrorCode::DIMENSION_MISMATCH
            | ErrorCode::UNSUPPORTED_ENGINE
    ) {
        EXIT_USAGE
    } else if code == ErrorCode::CORRUPT_ARTIFACT {
        EXIT_INTEGRITY_VIOLATION
    } else {
        EXIT_ERROR
    }
}

fn format_error_output(err: &KallimaError, fmt: OutputFormat) -> CliResult {
    let code = exit_code_for_error(err);
    match fmt {
        OutputFormat::Json => {
            let env = err.to_envelope(None);
            let body = serde_json::to_string_pretty(&serde_json::json!({
                "ok": false,
                "exit_code": code,
                "error": env,
            }))
            .unwrap_or_else(|_| format!("{{\"ok\":false,\"message\":\"{err}\"}}"));
            CliResult {
                exit_code: code,
                stdout: body,
                stderr: String::new(),
            }
        }
        OutputFormat::Table => CliResult {
            exit_code: code,
            stdout: String::new(),
            stderr: format!("error [{}]: {err}\n", err.error_code()),
        },
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_engine_config(
    cli: &Cli,
) -> Result<(EngineConfig, Option<tempfile::TempDir>), KallimaError> {
    let config_path = cli
        .config
        .clone()
        .or_else(|| env_non_empty("KALLIMA_CONFIG").map(std::path::PathBuf::from));
    let uri = cli.uri.clone().or_else(|| env_non_empty("KALLIMA_URI"));
    let cache_dir = cli
        .cache_dir
        .clone()
        .or_else(|| env_non_empty("KALLIMA_CACHE_DIR").map(std::path::PathBuf::from));
    let enc_hex = cli
        .encryption_key_hex
        .clone()
        .or_else(|| env_non_empty("KALLIMA_ENCRYPTION_MASTER_KEY_HEX"));
    let enc_kid = cli
        .encryption_key_id
        .clone()
        .or_else(|| env_non_empty("KALLIMA_ENCRYPTION_KEY_ID"));

    let mut cfg = if let Some(ref path) = config_path {
        EngineConfig::from_toml_file(path)?
    } else {
        EngineConfig::default()
    };

    if let Some(ref uri_str) = uri {
        let uri_opts = StorageUriOptions {
            region: cli.region.clone(),
            endpoint: cli.endpoint.clone(),
            prefix: cli.prefix.clone(),
            allow_http: cli.allow_http,
            virtual_hosted_style: cli.virtual_hosted_style,
            ..StorageUriOptions::default()
        };
        cfg.storage = StorageConfig::from_uri(uri_str, &uri_opts)?;
    } else if config_path.is_none() {
        return Err(KallimaError::InvalidArgument(
            "either --uri <local://|oss://|s3://|cos://|:memory:> or --config <file.toml> must be provided".into(),
        ));
    }

    // Never leave stray local cache dirs unless the caller explicitly asked for `--cache-dir` or
    // configured a cache dir in `--config` without `--uri`.
    let temp_cache = if let Some(ref cd) = cache_dir {
        cfg.cache.dir = cd.clone();
        None
    } else if config_path.is_none() || uri.is_some() {
        let td = tempfile::Builder::new()
            .prefix("kallima_cli_cache_")
            .tempdir()?;
        cfg.cache.dir = td.path().to_path_buf();
        Some(td)
    } else {
        None
    };

    if let Some(hex) = enc_hex {
        cfg.encryption.master_key_hex = Some(hex);
    }
    if let Some(kid) = enc_kid {
        cfg.encryption.key_id = Some(kid);
    }
    if let Some(thresh) = cli.slow_query_threshold_ms {
        cfg.observability.slow_query_threshold_ms = thresh;
    }

    // Hard CLI safety invariant: NEVER run background auto-compaction or auto-orphan sweeps
    // behind the operator's back during read-only inspection or `--dry-run` invocations!
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    cfg.cache.idle_unload_secs = 0;

    Ok((cfg, temp_cache))
}

fn parse_tenant_key_spec(spec: &str) -> Result<(String, String, [u8; 32]), KallimaError> {
    let mut parts = spec.splitn(3, ':');
    let ns = parts.next().unwrap_or("").trim();
    let key_id = parts.next().unwrap_or("").trim();
    let hex = parts.next().unwrap_or("").trim();
    if ns.is_empty() || key_id.is_empty() || hex.is_empty() {
        return Err(KallimaError::InvalidArgument(format!(
            "invalid --tenant-key '{spec}'; expected 'NS:KEY_ID:HEX64'"
        )));
    }
    let key = parse_hex_key_32(hex)?;
    Ok((ns.to_string(), key_id.to_string(), key))
}

/// Executes a parsed [`Cli`] command end-to-end and guarantees clean engine shutdown.
pub async fn execute_cli(cli: Cli) -> CliResult {
    let fmt = cli.effective_format();
    let (cfg, _temp_cache) = match build_engine_config(&cli) {
        Ok(pair) => pair,
        Err(e) => return format_error_output(&e, fmt),
    };

    let engine = match KallimaEngine::open(cfg) {
        Ok(e) => e,
        Err(e) => return format_error_output(&e, fmt),
    };

    for spec in &cli.tenant_keys {
        match parse_tenant_key_spec(spec)
            .and_then(|(ns, kid, key)| engine.set_tenant_key(&ns, &kid, key))
        {
            Ok(_) => {}
            Err(e) => {
                engine.shutdown().await;
                return format_error_output(&e, fmt);
            }
        }
    }

    let res = dispatch(&engine, &cli.command, fmt).await;
    engine.shutdown().await;

    match res {
        Ok(out) => out,
        Err(e) => format_error_output(&e, fmt),
    }
}

async fn dispatch(
    engine: &KallimaEngine,
    cmd: &Commands,
    fmt: OutputFormat,
) -> Result<CliResult, KallimaError> {
    match cmd {
        Commands::Namespaces { filter_prefix } => {
            ops::cmd_namespaces(engine, filter_prefix.as_deref(), fmt).await
        }
        Commands::Inspect { namespace, stats } => {
            ops::cmd_inspect(engine, namespace, *stats, fmt).await
        }
        Commands::Fsck {
            namespace,
            deep,
            fast,
            repair,
            dry_run,
            min_age_secs,
        } => {
            ops::cmd_fsck(
                engine,
                namespace,
                *deep,
                *fast,
                *repair,
                *dry_run,
                *min_age_secs,
                fmt,
            )
            .await
        }
        Commands::SweepOrphans {
            namespace,
            all,
            min_age_secs,
            dry_run,
        } => {
            ops::cmd_sweep_orphans(
                engine,
                namespace.as_deref(),
                *all,
                *min_age_secs,
                *dry_run,
                fmt,
            )
            .await
        }
        Commands::Compact {
            namespace,
            full,
            dry_run,
        } => ops::cmd_compact(engine, namespace, *full, *dry_run, fmt).await,
        Commands::Snapshots { action } => ops::cmd_snapshots(engine, action, fmt).await,
        Commands::Restore {
            namespace,
            tag,
            epoch,
            timestamp_ms,
            dry_run,
        } => {
            ops::cmd_restore(
                engine,
                namespace,
                tag.clone(),
                *epoch,
                *timestamp_ms,
                *dry_run,
                fmt,
            )
            .await
        }
        Commands::Query(args) => xray::cmd_query(engine, args, fmt).await,
        Commands::Explain(args) => xray::cmd_explain(engine, args, fmt).await,
        Commands::Heatmap {
            target,
            metric,
            list,
            html,
            probe_ns,
            probe_text,
            probe_runs,
        } => {
            xray::cmd_heatmap(
                engine,
                target.as_deref(),
                metric.as_deref(),
                *list,
                html.as_deref(),
                probe_ns.as_deref(),
                probe_text.as_deref(),
                *probe_runs,
                fmt,
            )
            .await
        }
        Commands::SlowQueries {
            probe_ns,
            probe_text,
        } => xray::cmd_slow_queries(engine, probe_ns.as_deref(), probe_text.as_deref(), fmt).await,
        Commands::Sys {
            table,
            list,
            warm_namespaces,
            limit,
        } => {
            xray::cmd_sys(
                engine,
                table.as_deref(),
                *list,
                warm_namespaces,
                *limit,
                fmt,
            )
            .await
        }
        Commands::Prometheus => xray::cmd_prometheus(engine, fmt),
    }
}
