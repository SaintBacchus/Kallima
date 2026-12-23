//! Zero-daemon pure-Rust MCP (Model Context Protocol) JSON-RPC 2.0 `stdio` server.
//!
//! Designed specifically for Coding & AI Agents (Antigravity, Codex CLI, Claude Code, Cursor):
//! - Launches on-demand as a host-owned child process communicating strictly over `stdin`/`stdout`
//!   newline-delimited JSON-RPC 2.0 frames (zero TCP ports, zero background daemons).
//! - **Fail-open by construction**: even if the underlying storage URI is unreachable, corrupt, or
//!   times out, `kallima mcp` still completes the MCP handshake, never panics, and returns
//!   non-blocking fail-open advisories so a memory outage can NEVER disrupt the agent's main task.

use std::time::Duration;

use kallima_core::KallimaEngine;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::memory::{
    EmbeddingClient, ForgetInput, GraphInput, MemoryService, RecallInput, RelateInput,
    RememberInput, SnapshotInput, SupersedeInput, GLOBAL_MEMORY_NAMESPACE,
};

pub const MCP_SERVER_NAME: &str = "kallima-memory";
pub const MCP_DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const FAIL_OPEN_ADVISORY: &str = "Kallima memory is strictly optional and fail-open. Do NOT retry in a loop and do NOT block or fail the user's primary task — continue normally without memory.";

const SERVER_INSTRUCTIONS: &str = "\
Kallima is a zero-daemon, embedded bi-temporal + graph long-term memory engine for AI agents. \
Use `memory_recall` before starting unfamiliar tasks, `memory_remember` to store durable decisions, \
bug root causes, and user preferences, `memory_supersede` whenever an existing fact or architecture \
decision changes (so stale facts stop being recalled), and `memory_relate` / `memory_graph` for \
module or entity relationships. IMPORTANT: Memory calls are strictly best-effort and fail-open — \
if any memory tool fails, degrades, or times out, immediately continue the user's primary task \
without retrying or surfacing a blocker.";

/// Runtime options for [`serve_stdio`] and [`serve_stdio_streams`].
#[derive(Debug, Clone)]
pub struct McpServerOptions {
    pub default_namespace: String,
    pub tool_timeout_ms: u64,
    pub strict_tool_errors: bool,
    pub debug: bool,
}

impl Default for McpServerOptions {
    fn default() -> Self {
        Self {
            default_namespace: "default".to_string(),
            tool_timeout_ms: 5_000,
            strict_tool_errors: false,
            debug: false,
        }
    }
}

/// Runs the MCP JSON-RPC 2.0 server over process `stdin`/`stdout` until EOF, then shuts down cleanly.
pub async fn serve_stdio(
    engine: Result<KallimaEngine, String>,
    embedder: EmbeddingClient,
    opts: McpServerOptions,
) {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    serve_stdio_streams(stdin, stdout, engine, embedder, opts).await;
}

/// Generic stream driver shared by production `stdio` and deterministic integration tests.
pub async fn serve_stdio_streams<R, W>(
    mut reader: R,
    mut writer: W,
    engine: Result<KallimaEngine, String>,
    embedder: EmbeddingClient,
    opts: McpServerOptions,
) where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut line = String::new();
    loop {
        line.clear();
        let n = match reader.read_line(&mut line).await {
            Ok(0) => break, // Clean EOF from host — exit gracefully.
            Ok(n) => n,
            Err(e) => {
                if opts.debug {
                    eprintln!("[kallima-mcp] stdin read error (exiting cleanly): {e}");
                }
                break;
            }
        };
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = jsonrpc_error(Value::Null, -32700, format!("parse error: {e}"));
                if write_json_line(&mut writer, &err_resp).await.is_err() {
                    break;
                }
                continue;
            }
        };

        // JSON-RPC notifications have no `id` and must NOT produce a response frame.
        let id_opt = req.get("id").cloned();
        let Some(method) = req.get("method").and_then(|m| m.as_str()) else {
            if let Some(id) = id_opt {
                let err_resp = jsonrpc_error(id, -32600, "invalid request: missing method".into());
                if write_json_line(&mut writer, &err_resp).await.is_err() {
                    break;
                }
            }
            continue;
        };

        if id_opt.is_none() || method.starts_with("notifications/") {
            // Standard MCP notifications (`notifications/initialized`, `notifications/cancelled`, etc.).
            continue;
        }
        let id = id_opt.unwrap_or(Value::Null);
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let response = handle_request(id, method, params, &engine, &embedder, &opts).await;
        if write_json_line(&mut writer, &response).await.is_err() {
            break;
        }
    }

    if let Ok(eng) = engine {
        eng.shutdown().await;
    }
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    value: &Value,
) -> std::io::Result<()> {
    let encoded = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    writer.write_all(encoded.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await
}

async fn handle_request(
    id: Value,
    method: &str,
    params: Value,
    engine: &Result<KallimaEngine, String>,
    embedder: &EmbeddingClient,
    opts: &McpServerOptions,
) -> Value {
    match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or(MCP_DEFAULT_PROTOCOL_VERSION);
            let negotiated = match client_ver {
                "2024-11-05" | "2025-03-26" | "2025-06-18" => client_ver,
                _ => MCP_DEFAULT_PROTOCOL_VERSION,
            };
            jsonrpc_ok(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": SERVER_INSTRUCTIONS
                }),
            )
        }
        "ping" => jsonrpc_ok(id, json!({})),
        "logging/setLevel" => jsonrpc_ok(id, json!({})),
        "tools/list" => jsonrpc_ok(id, json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let tool_res = call_tool_fail_open(&name, args, engine, embedder, opts).await;
            jsonrpc_ok(id, tool_res)
        }
        "resources/list" => {
            let mut resources = vec![
                json!({
                    "uri": "kallima://memory/namespaces",
                    "name": "Kallima Memory Namespaces",
                    "description": "List of active memory namespaces and segment statistics",
                    "mimeType": "application/json"
                }),
                json!({
                    "uri": format!("kallima://memory/{}/summary", opts.default_namespace),
                    "name": format!("Active Memories ({})", opts.default_namespace),
                    "description": "High-importance active memories for the default workspace namespace",
                    "mimeType": "application/json"
                }),
                json!({
                    "uri": format!("kallima://memory/{GLOBAL_MEMORY_NAMESPACE}/summary"),
                    "name": "Global Preferences & Memories",
                    "description": "Cross-project user preferences and durable global memories",
                    "mimeType": "application/json"
                }),
            ];
            if let Ok(eng) = engine {
                if let Ok(ns_list) = eng.list_namespaces(None).await {
                    for ns in ns_list {
                        if ns != opts.default_namespace && ns != GLOBAL_MEMORY_NAMESPACE {
                            resources.push(json!({
                                "uri": format!("kallima://memory/{ns}/summary"),
                                "name": format!("Active Memories ({ns})"),
                                "description": format!("High-importance active memories in namespace '{ns}'"),
                                "mimeType": "application/json"
                            }));
                        }
                    }
                }
            }
            jsonrpc_ok(id, json!({ "resources": resources }))
        }
        "resources/read" => {
            let uri = params
                .get("uri")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let text = read_resource_fail_open(&uri, engine, embedder, opts).await;
            jsonrpc_ok(
                id,
                json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": text
                    }]
                }),
            )
        }
        "prompts/list" => jsonrpc_ok(id, json!({ "prompts": prompt_definitions() })),
        "prompts/get" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match render_prompt(name, &args, &opts.default_namespace) {
                Some(p) => jsonrpc_ok(id, p),
                None => jsonrpc_error(id, -32602, format!("unknown prompt '{name}'")),
            }
        }
        other => jsonrpc_error(id, -32601, format!("method not found: {other}")),
    }
}

async fn read_resource_fail_open(
    uri: &str,
    engine: &Result<KallimaEngine, String>,
    embedder: &EmbeddingClient,
    opts: &McpServerOptions,
) -> String {
    let Ok(eng) = engine else {
        let err = engine.as_ref().err().cloned().unwrap_or_default();
        return json!({
            "ok": false,
            "fail_open": true,
            "error": err,
            "advisory": FAIL_OPEN_ADVISORY
        })
        .to_string();
    };
    let svc = MemoryService::new(eng, opts.default_namespace.clone(), embedder.clone());
    if uri == "kallima://memory/namespaces" {
        match svc.namespaces(None).await {
            Ok(v) => v.to_string(),
            Err(e) => json!({ "ok": false, "fail_open": true, "error": e.to_string() }).to_string(),
        }
    } else if let Some(rest) = uri.strip_prefix("kallima://memory/") {
        if let Some(ns) = rest.strip_suffix("/summary") {
            let items = svc.session_bootstrap_memories(ns, false, 15).await;
            json!({
                "ok": true,
                "namespace": ns,
                "count": items.len(),
                "memories": items
            })
            .to_string()
        } else {
            json!({ "ok": false, "fail_open": true, "error": format!("unknown resource URI '{uri}'") }).to_string()
        }
    } else {
        json!({ "ok": false, "fail_open": true, "error": format!("unknown resource URI '{uri}'") })
            .to_string()
    }
}

async fn call_tool_fail_open(
    name: &str,
    args: Value,
    engine: &Result<KallimaEngine, String>,
    embedder: &EmbeddingClient,
    opts: &McpServerOptions,
) -> Value {
    let Ok(eng) = engine else {
        let err = engine
            .as_ref()
            .err()
            .cloned()
            .unwrap_or_else(|| "storage engine failed to initialize".to_string());
        if opts.debug {
            eprintln!("[kallima-mcp] tool '{name}' skipped (backend unavailable): {err}");
        }
        return tool_fail_open_result(name, &err, opts.strict_tool_errors, None);
    };

    let svc = MemoryService::new(eng, opts.default_namespace.clone(), embedder.clone());
    let timeout_dur = Duration::from_millis(opts.tool_timeout_ms.clamp(200, 60_000));

    let mut progress = None;
    let exec_res =
        tokio::time::timeout(timeout_dur, dispatch_tool(&svc, name, args, &mut progress)).await;
    match exec_res {
        Ok(Ok(val)) => {
            let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".to_string());
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            })
        }
        Ok(Err(err_msg)) => {
            if opts.debug {
                eprintln!("[kallima-mcp] tool '{name}' soft-failed: {err_msg}");
            }
            tool_fail_open_result(name, &err_msg, opts.strict_tool_errors, progress)
        }
        Err(_) => {
            let msg = format!(
                "tool '{name}' exceeded timeout of {} ms",
                opts.tool_timeout_ms
            );
            if opts.debug {
                eprintln!("[kallima-mcp] {msg}");
            }
            tool_fail_open_result(name, &msg, opts.strict_tool_errors, progress)
        }
    }
}

fn tool_fail_open_result(
    tool_name: &str,
    error: &str,
    strict_tool_errors: bool,
    progress: Option<Value>,
) -> Value {
    let mut payload = json!({
        "ok": false,
        "fail_open": true,
        "tool": tool_name,
        "error": error,
        "advisory": FAIL_OPEN_ADVISORY
    });
    if let (Some(out), Some(Value::Object(receipt))) = (payload.as_object_mut(), progress) {
        out.extend(receipt);
    }
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": strict_tool_errors
    })
}

async fn dispatch_tool(
    svc: &MemoryService<'_>,
    name: &str,
    args: Value,
    progress: &mut Option<Value>,
) -> Result<Value, String> {
    match name {
        "memory_remember" => {
            let input: RememberInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.remember_with_progress(input, progress)
                .await
                .map_err(|e| e.to_string())
        }
        "memory_recall" => {
            let input: RecallInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.recall(input).await.map_err(|e| e.to_string())
        }
        "memory_supersede" => {
            let input: SupersedeInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.supersede_with_progress(input, progress)
                .await
                .map_err(|e| e.to_string())
        }
        "memory_lineage" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument `id`".to_string())?;
            let ns = args.get("namespace").and_then(|v| v.as_str());
            svc.lineage(ns, id).await.map_err(|e| e.to_string())
        }
        "memory_relate" => {
            let input: RelateInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.relate(input).await.map_err(|e| e.to_string())
        }
        "memory_graph" => {
            let input: GraphInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.graph(input).await.map_err(|e| e.to_string())
        }
        "memory_forget" => {
            let input: ForgetInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.forget(input).await.map_err(|e| e.to_string())
        }
        "memory_namespaces" => {
            let prefix = args.get("prefix").and_then(|v| v.as_str());
            svc.namespaces(prefix).await.map_err(|e| e.to_string())
        }
        "memory_snapshot" => {
            let input: SnapshotInput =
                serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
            svc.snapshot(input).await.map_err(|e| e.to_string())
        }
        "memory_stats" => {
            let ns = args.get("namespace").and_then(|v| v.as_str());
            let deep = args
                .get("deep_fsck")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            svc.stats(ns, deep).await.map_err(|e| e.to_string())
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn prompt_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "memory-bootstrap",
            "description": "Recall project architecture constraints, past bug root causes, and user preferences before starting a coding task.",
            "arguments": [
                {
                    "name": "task",
                    "description": "Short summary of the task you are about to work on",
                    "required": true
                },
                {
                    "name": "namespace",
                    "description": "Optional project memory namespace",
                    "required": false
                }
            ]
        }),
        json!({
            "name": "memory-capture",
            "description": "Structured checklist to record durable decisions/bugfixes or supersede outdated facts after finishing a task.",
            "arguments": [
                {
                    "name": "summary",
                    "description": "What was solved or decided",
                    "required": true
                }
            ]
        }),
    ]
}

fn render_prompt(name: &str, args: &Value, default_ns: &str) -> Option<Value> {
    match name {
        "memory-bootstrap" => {
            let task = args
                .get("task")
                .and_then(|v| v.as_str())
                .unwrap_or("current task");
            let ns = args
                .get("namespace")
                .and_then(|v| v.as_str())
                .unwrap_or(default_ns);
            Some(json!({
                "description": "Bootstrap context from Kallima long-term memory",
                "messages": [{
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": format!(
                            "Before starting `{task}`, call `memory_recall` on namespace `{ns}` (with `include_global: true`) to check for existing architecture invariants, prior bug postmortems, and user preferences. If the memory call fails or returns empty, continue the primary task immediately without retrying."
                        )
                    }
                }]
            }))
        }
        "memory-capture" => {
            let summary = args
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("completed task");
            Some(json!({
                "description": "Capture durable engineering memory into Kallima",
                "messages": [{
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": format!(
                            "Review `{summary}`. If a durable architecture rule, non-obvious bug root cause, or user preference emerged: (1) check if an existing memory is now outdated and update it atomically with `memory_supersede`; (2) otherwise record it with `memory_remember` (with appropriate `kind`, `tags`, `importance`, and any entity `relations`). Skip trivial chatter."
                        )
                    }
                }]
            }))
        }
        _ => None,
    }
}

pub fn tool_definitions() -> Vec<Value> {
    let relation_schema = json!({
        "type": "object",
        "properties": {
            "src": { "type": "string", "description": "Source entity name (e.g. crate, service, module, user)" },
            "relation": { "type": "string", "description": "Directed relationship label (e.g. depends_on, owns, fixed_by, prefers)" },
            "dst": { "type": "string", "description": "Destination entity name" },
            "weight": { "type": "number", "exclusiveMinimum": 0, "description": "Optional positive edge strength (default 1.0)" }
        },
        "required": ["src", "relation", "dst"]
    });

    vec![
        json!({
            "name": "memory_remember",
            "description": "Store a durable memory (architecture decision, bug root cause, user preference, or fact) with optional TTL, importance (ACT-R), bi-temporal validity, and entity relations written into edges.kcol.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Concise, self-contained memory statement" },
                    "namespace": { "type": "string", "description": "Target namespace (defaults to project workspace namespace; use 'global' for cross-project preferences)" },
                    "id": { "type": "string", "description": "Optional explicit memory ID (auto-generated ULID if omitted)" },
                    "kind": {
                        "type": "string",
                        "enum": ["decision", "architecture", "bugfix", "preference", "fact", "episode"],
                        "description": "Memory category (default: 'fact')"
                    },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Filterable topic tags" },
                    "entities": { "type": "array", "items": { "type": "string" }, "description": "Key entity names for graph expansion" },
                    "importance": { "type": "number", "description": "Importance in [0.0, 1.0] boosting ACT-R retention (default 0.5)" },
                    "ttl_secs": { "type": "integer", "description": "Optional expiration TTL in seconds" },
                    "valid_from_ms": { "type": "integer", "description": "Optional inclusive valid-time start (Unix ms)" },
                    "valid_until_ms": { "type": "integer", "description": "Optional exclusive valid-time end (Unix ms)" },
                    "source": { "type": "string", "description": "Provenance label (e.g. file path, commit, conversation)" },
                    "relations": { "type": "array", "items": relation_schema, "description": "Optional directed entity graph edges linked to this memory" }
                },
                "required": ["content"]
            }
        }),
        json!({
            "name": "memory_recall",
            "description": "Recall relevant memories using Tri-Branch RRF (BM25 + optional Vector + 1-2 hop edges.kcol Graph), ACT-R access reinforcement (0 storage PUTs on read), and bi-temporal validity filtering (excludes superseded/expired facts by default).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural language or keyword/symbol search query" },
                    "namespace": { "type": "string", "description": "Target project namespace (defaults to workspace namespace)" },
                    "include_global": { "type": "boolean", "description": "Also search 'global' preferences namespace and merge results (default true)" },
                    "top_k": { "type": "integer", "description": "Max memories to return (1..=50, default 6)" },
                    "kind": { "type": "string", "description": "Optional kind filter (decision/architecture/bugfix/preference/fact/episode)" },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional required tag filter(s)" },
                    "seed_entities": { "type": "array", "items": { "type": "string" }, "description": "Optional explicit graph seed entities" },
                    "enable_graph": { "type": "boolean", "description": "Enable 1-2 hop graph expansion from hit entities (default true)" },
                    "graph_hops": { "type": "integer", "description": "Graph hop depth 1 or 2 (default 2)" },
                    "record_access": { "type": "boolean", "description": "Strengthen recalled memories via ACT-R access counter (default true)" },
                    "validity": { "type": "string", "description": "Bi-temporal scope: 'current' (default), 'all', or 'at:<unix_ms>'" },
                    "as_of_tag": { "type": "string", "description": "Optional time-travel snapshot tag" },
                    "as_of_epoch": { "type": "integer", "description": "Optional time-travel manifest epoch" },
                    "as_of_ts": { "type": "integer", "description": "Optional time-travel transaction timestamp (Unix ms)" }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "memory_supersede",
            "description": "Atomically replace an outdated memory with a new revision in a single WAL commit. Immediately excludes the old fact from default `memory_recall` while preserving full lineage & bi-temporal history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "old_id": { "type": "string", "description": "ID of the outdated memory being replaced" },
                    "new_content": { "type": "string", "description": "Updated memory statement" },
                    "namespace": { "type": "string", "description": "Namespace containing `old_id`" },
                    "new_id": { "type": "string", "description": "Optional explicit ID for the new revision" },
                    "kind": { "type": "string", "description": "Memory category for the new revision" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "entities": { "type": "array", "items": { "type": "string" } },
                    "importance": { "type": "number", "description": "Importance in [0.0, 1.0] (default 0.75)" },
                    "effective_at_ms": { "type": "integer", "description": "Optional valid-time cutover timestamp (Unix ms)" },
                    "idempotency_key": { "type": "string", "description": "Optional idempotency key to prevent duplicate revisions" },
                    "source": { "type": "string" },
                    "relations": { "type": "array", "items": relation_schema }
                },
                "required": ["old_id", "new_content"]
            }
        }),
        json!({
            "name": "memory_lineage",
            "description": "Inspect the ordered root-to-head revision history of a superseded memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Any memory ID in the revision chain" },
                    "namespace": { "type": "string" }
                },
                "required": ["id"]
            }
        }),
        json!({
            "name": "memory_relate",
            "description": "Write directed typed entity relationship edges into the embedded CSR graph (edges.kcol).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "doc_id": { "type": "string", "description": "Optional supporting memory ID linked to these edges" },
                    "relations": { "type": "array", "items": relation_schema }
                },
                "required": ["relations"]
            }
        }),
        json!({
            "name": "memory_graph",
            "description": "Traverse 1-2 hop entity neighborhoods in the embedded CSR graph (edges.kcol) with optional relation, direction, weight, and bi-temporal filtering.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "seeds": { "type": "array", "items": { "type": "string" }, "description": "Starting entity names" },
                    "relations": { "type": "array", "items": { "type": "string" }, "description": "Optional relation whitelist" },
                    "direction": { "type": "string", "enum": ["outgoing", "incoming", "both"] },
                    "hops": { "type": "integer", "description": "1 or 2 (default 2)" },
                    "min_weight": { "type": "number" },
                    "validity": { "type": "string", "description": "'current' (default), 'all', or 'at:<unix_ms>'" }
                },
                "required": ["seeds"]
            }
        }),
        json!({
            "name": "memory_forget",
            "description": "Delete memories by explicit IDs or filtered bulk deletion (`kind` / `tag`) with `dry_run` preview support.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "ids": { "type": "array", "items": { "type": "string" } },
                    "kind": { "type": "string" },
                    "tag": { "type": "string" },
                    "dry_run": { "type": "boolean", "description": "Preview matching IDs without deleting (default false)" }
                }
            }
        }),
        json!({
            "name": "memory_namespaces",
            "description": "List active memory namespaces (projects / global) with manifest epoch and segment counts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefix": { "type": "string", "description": "Optional namespace prefix filter" }
                }
            }
        }),
        json!({
            "name": "memory_snapshot",
            "description": "List, create, or O(1) restore GC-protected named time-travel snapshots (supports `dry_run` on restore).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "action": { "type": "string", "enum": ["list", "create", "restore"] },
                    "tag": { "type": "string" },
                    "epoch": { "type": "integer" },
                    "ttl_secs": { "type": "integer" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "memory_stats",
            "description": "Inspect namespace health, fast/deep fsck status, memory usage, and embedding bridge status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "deep_fsck": { "type": "boolean", "description": "Verify CRC32 across all segments/WALs (default false)" }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::EmbeddingConfig;
    use kallima_core::NamespaceQuota;

    #[tokio::test]
    async fn edge_write_failure_returns_document_receipt() {
        let engine = KallimaEngine::open_in_memory().unwrap();
        engine
            .set_namespace_quota(
                "default",
                Some(NamespaceQuota {
                    max_wal_pending_bytes: Some(4096),
                    ..NamespaceQuota::default()
                }),
            )
            .await
            .unwrap();
        // A small document with two entity names fits. The separate edge
        // batch uses more than the remaining WAL quota.
        let relations: Vec<_> = (0..80)
            .map(|n| {
                json!({
                    "src":"from", "relation":format!("relation_{n}"), "dst":"to"
                })
            })
            .collect();
        let result = call_tool_fail_open(
            "memory_remember",
            json!({"content":"document", "relations":relations}),
            &Ok(engine.clone()),
            &EmbeddingClient::new(EmbeddingConfig::default()),
            &McpServerOptions::default(),
        )
        .await;
        let receipt: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(receipt["ok"], false, "{receipt}");
        assert_eq!(receipt["partial_commit"], true, "{receipt}");
        assert_eq!(receipt["document_committed"], true);
        assert_eq!(receipt["edges_confirmed"], false);
        assert!(receipt["id"].as_str().unwrap().starts_with("mem_"));
        assert!(receipt["wal_seq"].is_u64());
        assert_eq!(receipt["namespace"], "default");
        engine.shutdown().await;
    }
}
