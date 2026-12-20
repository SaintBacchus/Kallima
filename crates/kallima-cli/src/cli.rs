use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Zero-daemon diagnostic, inspection, maintenance, and performance X-Ray CLI for Kallima.
///
/// Links `kallima-core` directly in-process and speaks directly to LocalFS, Aliyun OSS,
/// AWS S3 / R2 / MinIO, or Tencent COS object storage without any server daemon.
#[derive(Debug, Parser)]
#[command(
    name = "kallima",
    version,
    about = "Zero-daemon diagnostic & operations CLI for Kallima object-storage engine",
    propagate_version = true
)]
pub struct Cli {
    /// Storage URI (`local:///path`, `/path`, `oss://bucket[/prefix]`, `s3://bucket[/prefix]`,
    /// `cos://bucket[/prefix]`, or `:memory:`). Falls back to `KALLIMA_URI` env var.
    #[arg(long, global = true)]
    pub uri: Option<String>,

    /// Path to a Kallima TOML configuration file (e.g. `config.example.toml`). Falls back to `KALLIMA_CONFIG`.
    #[arg(long, short = 'c', global = true)]
    pub config: Option<PathBuf>,

    /// Optional persistent local cache directory (defaults to an auto-cleaned ephemeral temp dir).
    /// Falls back to `KALLIMA_CACHE_DIR`.
    #[arg(long, global = true)]
    pub cache_dir: Option<PathBuf>,

    /// Optional object-storage region override (for `oss://`, `s3://`, `cos://`).
    #[arg(long, global = true)]
    pub region: Option<String>,

    /// Optional object-storage endpoint override (e.g. `http://127.0.0.1:9000` for MinIO).
    #[arg(long, global = true)]
    pub endpoint: Option<String>,

    /// Optional object-storage key prefix override.
    #[arg(long, global = true)]
    pub prefix: Option<String>,

    /// Allow plaintext HTTP endpoints for S3-compatible object storage (MinIO/localstack).
    #[arg(long, global = true, default_value_t = false)]
    pub allow_http: bool,

    /// Use virtual-hosted-style S3 URLs.
    #[arg(long, global = true, default_value_t = false)]
    pub virtual_hosted_style: bool,

    /// Optional 64-char hex-encoded 256-bit default master KEK for `KENC v1` encrypted stores.
    /// Falls back to `KALLIMA_ENCRYPTION_MASTER_KEY_HEX`.
    #[arg(long, global = true)]
    pub encryption_key_hex: Option<String>,

    /// Logical key identifier for `--encryption-key-hex` (default: `default-kek`).
    /// Falls back to `KALLIMA_ENCRYPTION_KEY_ID`.
    #[arg(long, global = true)]
    pub encryption_key_id: Option<String>,

    /// Optional per-tenant BYOK KEK override(s) in `NS:KEY_ID:HEX64` format (repeatable).
    #[arg(long = "tenant-key", global = true)]
    pub tenant_keys: Vec<String>,

    /// Output format (`table` or `json`).
    #[arg(long, short = 'o', global = true, value_enum, default_value_t = OutputFormat::Table)]
    pub format: OutputFormat,

    /// Shorthand for `--format json` (machine-readable stable JSON output).
    #[arg(long, global = true, default_value_t = false)]
    pub json: bool,

    /// Slow-query threshold in milliseconds (for `query`/`slow-queries`/`__sys_slow_queries`).
    #[arg(long, global = true)]
    pub slow_query_threshold_ms: Option<u64>,

    #[command(subcommand)]
    pub command: Commands,
}

impl Cli {
    pub fn effective_format(&self) -> OutputFormat {
        if self.json {
            OutputFormat::Json
        } else {
            self.format
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Table,
    Json,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// List active namespaces in object storage (strictly read-only).
    Namespaces {
        /// Optional namespace name prefix filter.
        #[arg(long)]
        filter_prefix: Option<String>,
    },

    /// Read-only X-Ray inspection of namespace manifests, LSM segments, WALs, snapshots, quota, and schema.
    Inspect {
        /// Target namespace name.
        namespace: String,

        /// Include zero-data-IO column statistics (`TableStats`: HLL NDV + Top-MCV) when available.
        #[arg(long, default_value_t = false)]
        stats: bool,
    },

    /// Offline/online namespace integrity check (`fsck`) with HBase `hbck2`-style `--repair --dry-run`.
    Fsck {
        /// Target namespace name.
        namespace: String,

        /// Perform full CRC32 verification across every `.kseg`, `.del`, and `.wal` artifact (default: true).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        deep: bool,

        /// Skip deep `.kseg` CRC32 reads (fast metadata & reachability check only).
        #[arg(long, default_value_t = false)]
        fast: bool,

        /// Attempt safe automated repairs (currently sweeps unreachable crash-orphaned objects).
        #[arg(long, default_value_t = false)]
        repair: bool,

        /// Preview repair actions without mutating or deleting any object in storage.
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Minimum object age in seconds before an unreachable orphan is eligible for repair sweep.
        #[arg(long, default_value_t = 0)]
        min_age_secs: u64,
    },

    /// Sweep unreachable crash-orphaned `.kseg` / `.del` / `.wal` objects with `--dry-run` support.
    SweepOrphans {
        /// Target namespace name (omit when passing `--all`).
        namespace: Option<String>,

        /// Scan/sweep across all active namespaces.
        #[arg(long, default_value_t = false)]
        all: bool,

        /// Minimum object age in seconds before an unreachable orphan may be deleted (default: 3600).
        #[arg(long, default_value_t = 3600)]
        min_age_secs: u64,

        /// List exact candidate orphan objects and reclaimable bytes without deleting anything.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Trigger tiered or full major compaction for a namespace (supports `--dry-run` preview).
    Compact {
        /// Target namespace name.
        namespace: String,

        /// Force full major compaction collapsing all tiers and deletion bitmaps into 1 clean base segment.
        #[arg(long, default_value_t = false)]
        full: bool,

        /// Preview compaction eligibility, pending WALs, and segments without mutating storage.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Manage time-travel manifest epochs and GC-protected named snapshots.
    Snapshots {
        #[command(subcommand)]
        action: SnapshotCommand,
    },

    /// O(1) zero-rebuild Git-revert restore to a pinned tag, manifest epoch, or timestamp.
    Restore {
        /// Target namespace name.
        namespace: String,

        /// Named pinned snapshot tag to restore.
        #[arg(long, group = "target")]
        tag: Option<String>,

        /// Manifest epoch number to restore.
        #[arg(long, group = "target")]
        epoch: Option<u64>,

        /// Restore the latest manifest epoch at or before this Unix timestamp (ms).
        #[arg(long, group = "target")]
        timestamp_ms: Option<i64>,

        /// Verify all target artifacts and preview epoch/WAL transitions without committing any manifest.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Execute a live BM25 / vector / hybrid query with optional ES-style Query/Fetch `--profile`.
    Query(QueryArgs),

    /// Run Binder -> LogicalOptimizer -> Cost-Guided PhysicalPlanner (`--analyze` executes with live profile).
    Explain(ExplainArgs),

    /// Render 64-bucket rolling latency heatmaps (terminal Unicode ASCII, JSON, or standalone HTML).
    Heatmap {
        /// Optional metric name (e.g. `query_e2e_cold`, `query_phase`) OR namespace name to live-probe.
        target: Option<String>,

        /// Explicit heatmap metric name (overrides positional `target` metric detection).
        #[arg(long)]
        metric: Option<String>,

        /// List all available built-in latency heatmap metrics.
        #[arg(long, default_value_t = false)]
        list: bool,

        /// Optional output path to write a standalone interactive dark-mode HTML heatmap report.
        #[arg(long)]
        html: Option<PathBuf>,

        /// Optional namespace to execute live probe query(ies) against before rendering the heatmap.
        #[arg(long)]
        probe_ns: Option<String>,

        /// Optional BM25 text query used when probing `--probe-ns` (falls back to `scan`/warm query).
        #[arg(long)]
        probe_text: Option<String>,

        /// Number of probe queries to execute when probing a namespace (default: 3).
        #[arg(long, default_value_t = 3)]
        probe_runs: usize,
    },

    /// Display captured slow queries from the bounded `SlowQueryRing` (with optional live probe).
    SlowQueries {
        /// Optional namespace to execute a live probe query against first.
        #[arg(long)]
        probe_ns: Option<String>,

        /// Optional BM25 text query for `--probe-ns`.
        #[arg(long)]
        probe_text: Option<String>,
    },

    /// Query built-in read-only `__sys_*` system introspection virtual tables directly.
    Sys {
        /// Virtual table name (e.g. `__sys_namespaces`, `__sys_segments`, `__sys_memory_pools`,
        /// `__sys_slow_queries`, `__sys_usage`, `__sys_heatmap`).
        table: Option<String>,

        /// List all available `__sys_*` virtual tables.
        #[arg(long, default_value_t = false)]
        list: bool,

        /// Optional namespace(s) to hydrate into memory before reading `__sys_segments` / `__sys_usage`.
        #[arg(long = "warm-ns")]
        warm_namespaces: Vec<String>,

        /// Maximum rows to display (default: 100).
        #[arg(long, default_value_t = 100)]
        limit: usize,
    },

    /// Export zero-daemon Prometheus exposition metrics text (including 64-bucket `_bucket` histograms).
    Prometheus,

    /// Zero-daemon MCP (Model Context Protocol) JSON-RPC 2.0 `stdio` server & plugin installer for AI coding agents.
    Mcp(McpArgs),

    /// Strict fail-open lifecycle hook handlers (`session-start`, `pre-invocation`, `stop`) for Antigravity & Claude Code.
    Hook(HookArgs),
}

#[derive(Debug, Subcommand)]
pub enum SnapshotCommand {
    /// List retained historical manifest epochs and pinned snapshot tags (read-only).
    List {
        /// Target namespace name.
        namespace: String,
    },

    /// Pin a named GC-protected snapshot at the latest committed epoch (auto-compacts pending WALs).
    Create {
        /// Target namespace name.
        namespace: String,

        /// Snapshot tag name (e.g. `release-v1`).
        name: String,

        /// Optional pin expiration TTL in seconds.
        #[arg(long)]
        ttl_secs: Option<u64>,

        /// Preview snapshot pin metadata without compacting or committing a manifest.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Unpin a named snapshot so subsequent GC cycles may reclaim exclusively retained objects.
    Delete {
        /// Target namespace name.
        namespace: String,

        /// Snapshot tag name to unpin.
        name: String,

        /// Check whether the snapshot exists without modifying the manifest.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

#[derive(Debug, Args)]
pub struct QueryArgs {
    /// Target namespace name.
    pub namespace: String,

    /// Optional full-text BM25 query string.
    #[arg(long)]
    pub text: Option<String>,

    /// Optional query vector as JSON array (`[0.1, 0.2, ...]`) or comma-separated floats (`0.1,0.2,...`).
    #[arg(long)]
    pub vector: Option<String>,

    /// Optional Filter AST JSON (externally-tagged `kallima_core::Filter`, e.g. `{"eq":{"field":"tag","value":"rust"}}`).
    #[arg(long)]
    pub filter: Option<String>,

    /// Maximum number of results to return.
    #[arg(long, default_value_t = 10)]
    pub top_k: usize,

    /// Consistency level (`strong` or `eventual`).
    #[arg(long, default_value = "strong")]
    pub consistency: String,

    /// Explicitly request exact lossless `f32` reranking via `docs_vec.bin` (enabled by default).
    #[arg(long, default_value_t = false)]
    pub rerank_exact: bool,

    /// Disable exact lossless `f32` reranking (Stage-1 quantized scores only).
    #[arg(long, default_value_t = false)]
    pub no_rerank_exact: bool,

    /// Include highlighted UTF-8 snippets in results.
    #[arg(long, default_value_t = false)]
    pub snippets: bool,

    /// Attach full ES-style Query Phase / Fetch Phase `QueryProfile` breakdown.
    #[arg(long, default_value_t = false)]
    pub profile: bool,

    /// Time-travel query as of manifest epoch.
    #[arg(long, group = "as_of")]
    pub as_of_epoch: Option<u64>,

    /// Time-travel query as of named pinned snapshot tag.
    #[arg(long, group = "as_of")]
    pub as_of_tag: Option<String>,

    /// Time-travel query as of Unix timestamp (ms).
    #[arg(long, group = "as_of")]
    pub as_of_ts: Option<i64>,

    /// Bi-temporal valid-time scope: `current`, `all`, or `at:<unix_ms>`.
    #[arg(long, default_value = "current")]
    pub validity: String,
}

#[derive(Debug, Args)]
pub struct ExplainArgs {
    /// Target namespace name (regular namespace or `__sys_*` virtual table for scan explain).
    pub namespace: String,

    /// Optional full-text BM25 query string.
    #[arg(long)]
    pub text: Option<String>,

    /// Optional query vector as JSON array or comma-separated floats.
    #[arg(long)]
    pub vector: Option<String>,

    /// Optional Filter AST JSON.
    #[arg(long)]
    pub filter: Option<String>,

    /// Maximum number of results (`top_k`).
    #[arg(long, default_value_t = 10)]
    pub top_k: usize,

    /// Execute the query and annotate physical operators with live `est_rows` vs `act_rows` and timings.
    #[arg(long, default_value_t = false)]
    pub analyze: bool,

    /// Force scan-plan explanation (`explain_scan`) instead of search-query explanation (`explain`).
    #[arg(long, default_value_t = false)]
    pub scan: bool,
}

#[derive(Debug, Args)]
pub struct McpArgs {
    /// Optional MCP sub-action (omit to run the stdio JSON-RPC 2.0 MCP server).
    #[command(subcommand)]
    pub action: Option<McpAction>,

    /// Default project memory namespace (defaults to normalized current workspace directory name).
    #[arg(long)]
    pub default_namespace: Option<String>,

    /// Optional OpenAI-compatible (`/v1/embeddings`) or Ollama (`/api/embeddings`) URL.
    /// Fail-open: degrades transparently to BM25 + Graph when unset or unreachable.
    #[arg(long)]
    pub embed_url: Option<String>,

    /// Embedding model name (e.g. `text-embedding-v3`, `nomic-embed-text`).
    #[arg(long)]
    pub embed_model: Option<String>,

    /// Environment variable name holding the Bearer API key for `--embed-url`.
    #[arg(long)]
    pub embed_api_key_env: Option<String>,

    /// Embedding HTTP request timeout in milliseconds (default: 1500, fail-open).
    #[arg(long, default_value_t = 1500)]
    pub embed_timeout_ms: u64,

    /// Per-tool fail-open execution timeout in milliseconds (default: 5000).
    #[arg(long, default_value_t = 5000)]
    pub tool_timeout_ms: u64,

    /// Return MCP `isError: true` on tool failures instead of silent fail-open `isError: false`.
    #[arg(long, default_value_t = false)]
    pub strict_tool_errors: bool,

    /// Emit diagnostic failure notes to `stderr` (never touches `stdout`).
    #[arg(long, default_value_t = false)]
    pub debug: bool,
}

#[derive(Debug, Subcommand)]
pub enum McpAction {
    /// Install or preview ready-to-use `kallima-memory` plugin / config for Antigravity, Claude Code, or Codex CLI.
    Install(McpInstallArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum InstallTarget {
    Antigravity,
    Claude,
    Codex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum InstallScope {
    Global,
    Workspace,
}

#[derive(Debug, Args)]
pub struct McpInstallArgs {
    /// Target coding agent (`antigravity`, `claude`, or `codex`).
    #[arg(long, value_enum, default_value_t = InstallTarget::Antigravity)]
    pub target: InstallTarget,

    /// Installation scope for Antigravity plugins (`global` = `~/.gemini/config/plugins`, `workspace` = `.agents/plugins`).
    #[arg(long, value_enum, default_value_t = InstallScope::Global)]
    pub scope: InstallScope,

    /// Workspace root directory when `--scope workspace` is selected (defaults to CWD).
    #[arg(long)]
    pub workspace: Option<PathBuf>,

    /// Explicit path to the `kallima` binary (defaults to the currently running executable).
    #[arg(long)]
    pub bin: Option<PathBuf>,

    /// Optional fixed default namespace to bake into the generated config.
    #[arg(long)]
    pub default_namespace: Option<String>,

    /// Optional embedding endpoint URL to bake into `mcp_config.json`.
    #[arg(long)]
    pub embed_url: Option<String>,

    /// Optional embedding model name to bake into `mcp_config.json`.
    #[arg(long)]
    pub embed_model: Option<String>,

    /// Preview target paths without writing files.
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HookEventArg {
    SessionStart,
    PreInvocation,
    Stop,
}

#[derive(Debug, Args)]
pub struct HookArgs {
    /// Lifecycle hook event to process (`session-start`, `pre-invocation`, or `stop`).
    #[arg(value_enum)]
    pub event: HookEventArg,

    /// Optional explicit memory namespace override (auto-derived from `workspacePaths` otherwise).
    #[arg(long)]
    pub namespace: Option<String>,

    /// Exclude the cross-project `global` namespace during automatic recall.
    #[arg(long, default_value_t = false)]
    pub no_global: bool,

    /// Maximum memories injected per hook invocation (default: 5).
    #[arg(long, default_value_t = 5)]
    pub top_k: usize,

    /// Hard character budget for injected memory text (default: 2000).
    #[arg(long, default_value_t = 2000)]
    pub max_chars: usize,

    /// Hard fail-open internal timeout in milliseconds (defaults: 1500ms pre-invocation, 2500ms others).
    #[arg(long)]
    pub timeout_ms: Option<u64>,

    /// Disable automatic episode capture on `stop` hooks.
    #[arg(long, default_value_t = false)]
    pub no_capture_episodes: bool,

    /// Optional fail-open embedding URL for semantic hook recall.
    #[arg(long)]
    pub embed_url: Option<String>,

    /// Optional embedding model name.
    #[arg(long)]
    pub embed_model: Option<String>,

    /// Environment variable holding Bearer API key for `--embed-url`.
    #[arg(long)]
    pub embed_api_key_env: Option<String>,

    /// Emit fail-open diagnostic messages to `stderr` (never touches `stdout`).
    #[arg(long, default_value_t = false)]
    pub debug: bool,
}
