//! Zero-daemon diagnostic & operations CLI library for Kallima.
//!
//! Exposes [`execute_cli`] and [`run_from_args`] so both the `kallima` binary and automated
//! integration tests share identical argument parsing, exit codes, and JSON/table rendering.

pub mod cli;
pub mod format;
pub mod hooks;
pub mod install;
pub mod mcp;
pub mod memory;
pub mod ops;
pub mod xray;

use clap::Parser;
use kallima_core::{
    parse_hex_key_32, EngineConfig, ErrorCode, KallimaEngine, KallimaError, StorageConfig,
    StorageUriOptions,
};

use crate::cli::{Cli, Commands, HookEventArg, McpAction, OutputFormat};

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
    build_engine_config_with_mode(cli, false)
}

/// Builds an `EngineConfig` from CLI flags/env. When `agent_memory_mode` is `true`,
/// defaults missing `--uri` to `local://<HOME>/.kallima/memory` (expanding `~/`),
/// enables bounded WAL-count synchronous compaction (`32`), and keeps zero background daemons.
fn build_engine_config_with_mode(
    cli: &Cli,
    agent_memory_mode: bool,
) -> Result<(EngineConfig, Option<tempfile::TempDir>), KallimaError> {
    let config_path = cli
        .config
        .clone()
        .or_else(|| env_non_empty("KALLIMA_CONFIG").map(std::path::PathBuf::from));
    let mut uri = cli.uri.clone().or_else(|| env_non_empty("KALLIMA_URI"));
    if agent_memory_mode && uri.is_none() && config_path.is_none() {
        uri = Some(memory::default_memory_uri());
    }
    let uri = uri.map(|u| memory::expand_tilde_uri(&u));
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

    // Hard CLI safety invariant: NEVER spawn autonomous background daemons!
    cfg.scheduler.auto_compact = false;
    cfg.scheduler.auto_orphan_sweep = false;
    cfg.cache.idle_unload_secs = 0;
    if agent_memory_mode {
        // Keep agent memory child processes lightweight (2C2G-friendly) with bounded WAL depth.
        cfg.cache.max_hot_namespaces = cfg.cache.max_hot_namespaces.min(16);
        cfg.cache.max_disk_bytes = cfg.cache.max_disk_bytes.min(256 * 1024 * 1024);
        cfg.compaction.wal_count_threshold = 32;
        cfg.compaction.wal_bytes_threshold = 8 * 1024 * 1024;
    } else {
        cfg.compaction.wal_count_threshold = 0;
        cfg.compaction.wal_bytes_threshold = 0;
    }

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

    // 1. Handle `kallima mcp` (install subcommand OR zero-daemon stdio MCP server).
    if let Commands::Mcp(ref mcp_args) = cli.command {
        if let Some(McpAction::Install(ref install_args)) = mcp_args.action {
            return install::cmd_install(install_args, cli.uri.as_deref(), fmt);
        }
        return run_mcp_stdio_command(&cli, mcp_args).await;
    }

    // 2. Handle `kallima hook <event>` with 100% strict fail-open protojson guarantees.
    if let Commands::Hook(ref hook_args) = cli.command {
        return run_hook_command(&cli, hook_args).await;
    }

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

async fn run_mcp_stdio_command(cli: &Cli, args: &cli::McpArgs) -> CliResult {
    let default_ns = args
        .default_namespace
        .clone()
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|p| p.to_str().map(memory::workspace_to_namespace))
        })
        .unwrap_or_else(|| "default".to_string());

    let embed_cfg = memory::EmbeddingConfig::from_flags_and_env(
        args.embed_url.clone(),
        args.embed_model.clone(),
        args.embed_api_key_env.clone(),
        args.embed_timeout_ms,
    );
    let embedder = memory::EmbeddingClient::new(embed_cfg);

    let (engine_res, _temp_cache) = match build_engine_config_with_mode(cli, true) {
        Ok((cfg, tc)) => match KallimaEngine::open(cfg) {
            Ok(eng) => {
                let mut key_err: Option<String> = None;
                for spec in &cli.tenant_keys {
                    if let Err(e) = parse_tenant_key_spec(spec)
                        .and_then(|(ns, kid, key)| eng.set_tenant_key(&ns, &kid, key))
                    {
                        key_err = Some(e.to_string());
                        break;
                    }
                }
                if let Some(err) = key_err {
                    eng.shutdown().await;
                    (Err(err), tc)
                } else {
                    (Ok(eng), tc)
                }
            }
            Err(e) => (Err(e.to_string()), tc),
        },
        Err(e) => (Err(e.to_string()), None),
    };

    if let Err(ref e) = engine_res {
        if args.debug {
            eprintln!("[kallima-mcp] starting in fail-open degraded mode: {e}");
        }
    }

    let opts = mcp::McpServerOptions {
        default_namespace: default_ns,
        tool_timeout_ms: args.tool_timeout_ms,
        strict_tool_errors: args.strict_tool_errors,
        debug: args.debug,
    };

    // MCP writes directly to stdout line-by-line; never emit anything else via CliResult.
    mcp::serve_stdio(engine_res, embedder, opts).await;
    CliResult::ok(String::new())
}

async fn run_hook_command(cli: &Cli, args: &cli::HookArgs) -> CliResult {
    use tokio::io::AsyncReadExt;

    let event = match args.event {
        HookEventArg::SessionStart => hooks::HookEvent::SessionStart,
        HookEventArg::PreInvocation => hooks::HookEvent::PreInvocation,
        HookEventArg::Stop => hooks::HookEvent::Stop,
    };
    let mut opts = hooks::HookOptions::default_for(event);
    opts.namespace_override = args.namespace.clone();
    opts.include_global = !args.no_global;
    opts.top_k = args.top_k;
    opts.max_chars = args.max_chars;
    if let Some(ms) = args.timeout_ms {
        opts.timeout_ms = ms;
    }
    opts.capture_episodes = !args.no_capture_episodes;
    opts.debug = args.debug;

    // Bounded stdin read (256 KiB cap) with fail-open timeout so malformed pipes never hang.
    let mut stdin_buf = Vec::new();
    let mut limited = tokio::io::stdin().take(256 * 1024);
    let _ = tokio::time::timeout(
        std::time::Duration::from_millis(500),
        limited.read_to_end(&mut stdin_buf),
    )
    .await;
    let stdin_str = String::from_utf8_lossy(&stdin_buf).to_string();

    let embed_cfg = memory::EmbeddingConfig::from_flags_and_env(
        args.embed_url.clone(),
        args.embed_model.clone(),
        args.embed_api_key_env.clone(),
        1_000,
    );
    let embedder = memory::EmbeddingClient::new(embed_cfg);

    let out_json = hooks::run_hook_fail_open(
        &stdin_str,
        || build_engine_config_with_mode(cli, true).map_err(|e| e.to_string()),
        embedder,
        opts,
    )
    .await;

    // Hard fail-open contract: ALWAYS exit 0 with valid protojson on stdout.
    CliResult::ok(out_json)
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
        Commands::Mcp(_) | Commands::Hook(_) => Ok(CliResult::ok(String::new())),
    }
}
