//! One-command plugin & configuration installer for Antigravity, Claude Code, and Codex CLI.
//!
//! Generates portable, fail-open plugin bundles (`plugin.json`, `mcp_config.json`, `hooks.json`,
//! `rules/AGENTS.md`, `skills/kallima-memory/SKILL.md`) with zero background daemons.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::cli::{InstallScope, InstallTarget, McpInstallArgs, OutputFormat};
use crate::memory::{default_memory_uri, expand_tilde_uri};
use crate::{CliResult, EXIT_ERROR, EXIT_OK};

pub const ANTIGRAVITY_RULES_AGENTS_MD: &str = r#"# Kallima Long-Term Agent Memory Rules

You have access to **Kallima Memory** (`kallima-memory` MCP tools + automatic lifecycle hooks).

## Hard Fail-Open Safety Rule (Non-Negotiable)
- Kallima memory is **strictly optional and best-effort**.
- If any `memory_*` MCP tool fails, times out, returns `"fail_open": true`, or reports degraded mode:
  1. **NEVER** retry the memory tool in a loop.
  2. **NEVER** abort, block, or fail the user's primary coding task because of a memory error.
  3. Immediately continue solving the user's request using normal codebase tools.

## When to Recall
- Session startup and first turn of each prompt automatically inject relevant memories via hooks.
- Call `memory_recall` explicitly when switching to a new subsystem, debugging a subtle regression, or checking past architecture decisions (`as_of` / `validity="all"` for history).

## When to Remember, Supersede, or Relate
- **Remember (`memory_remember`)** only durable, high-signal knowledge:
  - Architectural invariants (`kind: "architecture"`, `importance: 0.85`)
  - Confirmed design decisions (`kind: "decision"`, `importance: 0.8`)
  - Non-obvious bug root causes & fixes (`kind: "bugfix"`, `importance: 0.8`)
  - Explicit user workflow/style preferences (`namespace: "global"`, `kind: "preference"`, `importance: 0.9`)
- **Supersede (`memory_supersede`)** whenever an existing decision, invariant, or workaround changes — pass the recalled `old_id` so the obsolete memory stops polluting future recalls while preserving lineage.
- **Relate (`memory_relate`)** when uncovering durable module/service/dependency edges (`src`, `relation`, `dst`).
- **Do NOT** store noisy step-by-step chatter, temporary compiler errors, or secrets/tokens.
"#;

pub const ANTIGRAVITY_SKILL_MD: &str = r#"---
name: kallima-memory
description: Manage long-term project and cross-project engineering memory using the zero-daemon Kallima MCP server (bi-temporal recall, atomic supersede, lineage history, CSR entity graph, and time-travel snapshots).
---

# Kallima Long-Term Agent Memory Workflow

## Core Principle: Fail-Open First
Kallima memory enhances continuity across sessions, **never** blocks primary work. If any `memory_*` tool returns `fail_open: true` or errors, ignore it and proceed with the main task immediately.

## Standard Workflows

### 1. Recall Before Deep Changes
- Call `memory_recall(query="<topic>", include_global=true, enable_graph=true)` to pull project decisions, prior bug root causes, related graph entities, and global user preferences.
- Use `validity="all"` or `as_of_tag` / `as_of_epoch` when investigating *why* a past design was chosen.

### 2. Record High-Signal Engineering Memory
- Call `memory_remember` with:
  - `content`: concise, self-contained statement (what + why)
  - `kind`: `architecture` | `decision` | `bugfix` | `preference` | `fact`
  - `namespace`: omit for current project workspace, or `"global"` for cross-project user preferences
  - `tags` & `entities`: key symbols, modules, or error codes
  - `relations`: optional `[{src, relation, dst}]` edges written to `edges.kcol`

### 3. Update Outdated Facts Atomically (Zero Stale Hallucinations)
- When a previously recalled memory (`[id=mem_...]`) becomes obsolete:
  - Call `memory_supersede(old_id="mem_...", new_content="...", kind="decision")`.
  - Use `memory_lineage(id="mem_...")` to inspect the full root-to-head revision trail.

### 4. Inspect Entity Dependency Graphs
- Call `memory_graph(seeds=["crate_or_module"], hops=2)` to trace impacted subsystems and supporting memory documents.

### 5. Checkpoint & Safe Cleanup
- Before risky bulk edits, create a snapshot with `memory_snapshot(action="create", tag="before-refactor")`.
- Always preview bulk deletion with `memory_forget(kind="episode", dry_run=true)` before deleting.
"#;

/// Renders all files for an Antigravity `kallima-memory` plugin directory.
pub fn render_antigravity_plugin_files(
    binary_path: &str,
    memory_uri: &str,
    default_namespace: Option<&str>,
    embed_url: Option<&str>,
    embed_model: Option<&str>,
) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();

    let plugin_json = json!({
        "name": "kallima-memory",
        "author": "Kallima",
        "repository": "https://github.com/SaintBacchus/Kallima"
    });
    files.insert(
        "plugin.json".to_string(),
        serde_json::to_string_pretty(&plugin_json).unwrap_or_default() + "\n",
    );

    let mut mcp_args = vec![
        "mcp".to_string(),
        "--uri".to_string(),
        memory_uri.to_string(),
    ];
    if let Some(ns) = default_namespace.filter(|s| !s.trim().is_empty()) {
        mcp_args.push("--default-namespace".to_string());
        mcp_args.push(ns.to_string());
    }
    if let Some(url) = embed_url.filter(|s| !s.trim().is_empty()) {
        mcp_args.push("--embed-url".to_string());
        mcp_args.push(url.to_string());
    }
    if let Some(model) = embed_model.filter(|s| !s.trim().is_empty()) {
        mcp_args.push("--embed-model".to_string());
        mcp_args.push(model.to_string());
    }

    let mcp_config = json!({
        "mcpServers": {
            "kallima-memory": {
                "command": binary_path,
                "args": mcp_args
            }
        }
    });
    files.insert(
        "mcp_config.json".to_string(),
        serde_json::to_string_pretty(&mcp_config).unwrap_or_default() + "\n",
    );

    let quoted_bin = shell_quote(binary_path);
    let quoted_uri = shell_quote(memory_uri);
    let extra_ns = default_namespace
        .filter(|s| !s.trim().is_empty())
        .map(|ns| format!(" --namespace {}", shell_quote(ns)))
        .unwrap_or_default();

    let hooks_json = json!({
        "kallima-memory": {
            "SessionStart": [
                {
                    "type": "command",
                    "command": format!("{quoted_bin} hook session-start --uri {quoted_uri}{extra_ns} --timeout-ms 2000"),
                    "timeout": 5
                }
            ],
            "PreInvocation": [
                {
                    "type": "command",
                    "command": format!("{quoted_bin} hook pre-invocation --uri {quoted_uri}{extra_ns} --timeout-ms 1500"),
                    "timeout": 5
                }
            ],
            "Stop": [
                {
                    "type": "command",
                    "command": format!("{quoted_bin} hook stop --uri {quoted_uri}{extra_ns} --timeout-ms 2000"),
                    "timeout": 5
                }
            ]
        }
    });
    files.insert(
        "hooks.json".to_string(),
        serde_json::to_string_pretty(&hooks_json).unwrap_or_default() + "\n",
    );

    files.insert(
        "rules/AGENTS.md".to_string(),
        ANTIGRAVITY_RULES_AGENTS_MD.to_string(),
    );
    files.insert(
        "skills/kallima-memory/SKILL.md".to_string(),
        ANTIGRAVITY_SKILL_MD.to_string(),
    );

    files
}

pub fn cmd_install(
    args: &McpInstallArgs,
    global_uri: Option<&str>,
    fmt: OutputFormat,
) -> CliResult {
    let binary_path = args
        .bin
        .as_ref()
        .map(|p| p.display().to_string())
        .or_else(|| {
            std::env::current_exe()
                .ok()
                .map(|p| p.display().to_string())
        })
        .unwrap_or_else(|| "kallima".to_string());

    let raw_uri = global_uri
        .map(str::to_string)
        .or_else(|| crate::memory::env_non_empty("KALLIMA_URI"))
        .map(|u| expand_tilde_uri(&u))
        .unwrap_or_else(default_memory_uri);

    match args.target {
        InstallTarget::Antigravity => {
            let dest_root = resolve_antigravity_plugin_dir(args.scope, args.workspace.as_deref());
            let files = render_antigravity_plugin_files(
                &binary_path,
                &raw_uri,
                args.default_namespace.as_deref(),
                args.embed_url.as_deref(),
                args.embed_model.as_deref(),
            );
            let mut written_paths = Vec::with_capacity(files.len());
            if !args.dry_run {
                for (rel, content) in &files {
                    let full = dest_root.join(rel);
                    if let Some(parent) = full.parent() {
                        if let Err(e) = std::fs::create_dir_all(parent) {
                            return CliResult {
                                exit_code: EXIT_ERROR,
                                stdout: String::new(),
                                stderr: format!(
                                    "failed to create directory {}: {e}\n",
                                    parent.display()
                                ),
                            };
                        }
                    }
                    if let Err(e) = write_atomic(&full, content.as_bytes()) {
                        return CliResult {
                            exit_code: EXIT_ERROR,
                            stdout: String::new(),
                            stderr: format!("failed to write {}: {e}\n", full.display()),
                        };
                    }
                    written_paths.push(full.display().to_string());
                }
            } else {
                for rel in files.keys() {
                    written_paths.push(dest_root.join(rel).display().to_string());
                }
            }

            match fmt {
                OutputFormat::Json => CliResult {
                    exit_code: EXIT_OK,
                    stdout: serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "target": "antigravity",
                        "dry_run": args.dry_run,
                        "plugin_dir": dest_root.display().to_string(),
                        "binary": binary_path,
                        "memory_uri": raw_uri,
                        "files": written_paths,
                    }))
                    .unwrap_or_default(),
                    stderr: String::new(),
                },
                OutputFormat::Table => {
                    let verb = if args.dry_run {
                        "Would install"
                    } else {
                        "Installed"
                    };
                    let mut out = format!(
                        "{verb} Antigravity plugin `kallima-memory` at: {}\n",
                        dest_root.display()
                    );
                    out.push_str(&format!("  binary:     {binary_path}\n"));
                    out.push_str(&format!("  memory_uri: {raw_uri}\n"));
                    out.push_str("  files:\n");
                    for p in &written_paths {
                        out.push_str(&format!("    - {p}\n"));
                    }
                    CliResult::ok(out)
                }
            }
        }
        InstallTarget::Claude => {
            let quoted_bin = shell_quote(&binary_path);
            let quoted_uri = shell_quote(&raw_uri);
            let snippet = json!({
                "mcpServers": {
                    "kallima-memory": {
                        "command": binary_path,
                        "args": ["mcp", "--uri", raw_uri]
                    }
                },
                "hooks": {
                    "SessionStart": [{
                        "hooks": [{
                            "type": "command",
                            "command": format!("{quoted_bin} hook session-start --uri {quoted_uri} --timeout-ms 2000")
                        }]
                    }],
                    "UserPromptSubmit": [{
                        "hooks": [{
                            "type": "command",
                            "command": format!("{quoted_bin} hook pre-invocation --uri {quoted_uri} --timeout-ms 1500")
                        }]
                    }],
                    "Stop": [{
                        "hooks": [{
                            "type": "command",
                            "command": format!("{quoted_bin} hook stop --uri {quoted_uri} --timeout-ms 2000")
                        }]
                    }]
                }
            });
            CliResult::ok(serde_json::to_string_pretty(&snippet).unwrap_or_default())
        }
        InstallTarget::Codex => {
            let toml_snippet = format!(
                "[mcp_servers.kallima_memory]\ncommand = {}\nargs = [\"mcp\", \"--uri\", {}]\n",
                serde_json::to_string(&binary_path).unwrap_or_else(|_| "\"kallima\"".into()),
                serde_json::to_string(&raw_uri)
                    .unwrap_or_else(|_| "\"local://~/.kallima/memory\"".into()),
            );
            match fmt {
                OutputFormat::Json => CliResult::ok(
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "target": "codex",
                        "config_toml_snippet": toml_snippet,
                    }))
                    .unwrap_or_default(),
                ),
                OutputFormat::Table => CliResult::ok(toml_snippet),
            }
        }
    }
}

fn resolve_antigravity_plugin_dir(scope: InstallScope, workspace: Option<&Path>) -> PathBuf {
    match scope {
        InstallScope::Global => {
            let home = std::env::var("HOME")
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            home.join(".gemini")
                .join("config")
                .join("plugins")
                .join("kallima-memory")
        }
        InstallScope::Workspace => {
            let base = workspace
                .map(Path::to_path_buf)
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            base.join(".agents").join("plugins").join("kallima-memory")
        }
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b':' | b'~')
        })
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}
