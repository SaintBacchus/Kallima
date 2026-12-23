//! End-to-end integration tests for Slice 22:
//! - Zero-daemon `kallima mcp` JSON-RPC 2.0 stdio server (all 10 memory tools + resources + prompts)
//! - Strict fail-open behavior (broken URI, unreachable embedding API, malformed stdin, bad args)
//! - Antigravity lifecycle hooks (`SessionStart`, `PreInvocation` with debounce, non-blocking `Stop`)
//! - One-command plugin installer (`antigravity`, `claude`, `codex`) & multi-process concurrency

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};
use tempfile::TempDir;

fn kallima_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kallima")
}

struct McpChild {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpChild {
    fn spawn(extra_args: &[&str]) -> Self {
        let mut cmd = Command::new(kallima_bin());
        cmd.args(extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn kallima mcp");
        let stdin = child.stdin.take().expect("mcp stdin");
        let stdout = BufReader::new(child.stdout.take().expect("mcp stdout"));
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn send_notification(&mut self, method: &str, params: Value) {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line).unwrap();
        assert!(n > 0, "unexpected EOF waiting for response to {method}");
        let resp: Value = serde_json::from_str(resp_line.trim()).unwrap_or_else(|e| {
            panic!("invalid JSON-RPC response line '{resp_line}': {e}");
        });
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], id);
        resp
    }

    fn call_tool(&mut self, name: &str, args: Value) -> (Value, bool) {
        let resp = self.request(
            "tools/call",
            json!({
                "name": name,
                "arguments": args
            }),
        );
        assert!(
            resp.get("error").is_none(),
            "unexpected JSON-RPC protocol error on {name}: {resp}"
        );
        let result = &resp["result"];
        let is_err = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        let parsed: Value = serde_json::from_str(text).expect("tool JSON text");
        (parsed, is_err)
    }

    fn close_and_wait(mut self) -> i32 {
        drop(self.stdin);
        let status = self.child.wait().expect("wait kallima mcp");
        status.code().unwrap_or(-1)
    }
}

fn run_hook_bin(args: &[&str], stdin_body: &str) -> (i32, String) {
    let mut child = Command::new(kallima_bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kallima hook");
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(stdin_body.as_bytes());
    }
    let out = child.wait_with_output().expect("wait kallima hook");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).trim().to_string(),
    )
}

#[test]
fn test_mcp_stdio_full_lifecycle_all_10_tools_and_resources() {
    let store_dir = TempDir::new().unwrap();
    let uri = format!("local://{}", store_dir.path().display());

    let mut mcp = McpChild::spawn(&["mcp", "--uri", &uri, "--default-namespace", "proj_kallima"]);

    // 1. Handshake + notification (must not emit a response) + ping
    let init = mcp.request(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "antigravity-test", "version": "1.0" }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["serverInfo"]["name"], "kallima-memory");
    assert!(init["result"]["instructions"]
        .as_str()
        .unwrap()
        .contains("fail-open"));

    mcp.send_notification("notifications/initialized", json!({}));
    let ping = mcp.request("ping", json!({}));
    assert_eq!(ping["result"], json!({}));

    // 2. Tools, Prompts listing
    let tools_resp = mcp.request("tools/list", json!({}));
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 10);

    let prompts_resp = mcp.request("prompts/list", json!({}));
    assert_eq!(
        prompts_resp["result"]["prompts"].as_array().unwrap().len(),
        2
    );
    let prompt_get = mcp.request(
        "prompts/get",
        json!({ "name": "memory-bootstrap", "arguments": { "task": "debug KENC v1" } }),
    );
    assert!(prompt_get["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap()
        .contains("debug KENC v1"));

    // 3. Recall on brand-new non-existent namespace must return clean empty list (never error!)
    let (empty_recall, is_err) =
        mcp.call_tool("memory_recall", json!({ "query": "nonexistent topic" }));
    assert!(!is_err);
    assert_eq!(empty_recall["ok"], true);
    assert_eq!(empty_recall["total"], 0);

    // 4. Remember architecture decision + global preference + graph-connected memory
    let (rem1, is_err) = mcp.call_tool(
        "memory_remember",
        json!({
            "id": "mem_arch_v1",
            "content": "Kallima storage uses KSEG v2 with 64 KiB KENC v1 AES-256-GCM blocks.",
            "kind": "architecture",
            "tags": ["crypto", "storage"],
            "entities": ["kenc_v1", "kseg_v2"],
            "importance": 0.9,
            "source": "ARCHITECTURE.md",
            "relations": [
                { "src": "kenc_v1", "relation": "encrypts", "dst": "kseg_v2", "weight": 2.0 }
            ]
        }),
    );
    assert!(!is_err);
    assert_eq!(rem1["ok"], true);
    assert_eq!(rem1["edges_written"], 1);

    let (rem2, _) = mcp.call_tool(
        "memory_remember",
        json!({
            "id": "mem_graph_hop2",
            "content": "Range cold queries skip 95 percent egress using KRBQ v2 partitions.",
            "kind": "architecture",
            "entities": ["krbq_v2"],
            "importance": 0.85
        }),
    );
    assert_eq!(rem2["ok"], true);

    let (rel_res, _) = mcp.call_tool(
        "memory_relate",
        json!({
            "doc_id": "mem_graph_hop2",
            "relations": [
                { "src": "kseg_v2", "relation": "contains", "dst": "krbq_v2", "weight": 2.0 }
            ]
        }),
    );
    assert_eq!(rel_res["ok"], true);
    assert_eq!(rel_res["edges_written"], 1);

    let (rem_global, _) = mcp.call_tool(
        "memory_remember",
        json!({
            "namespace": "global",
            "id": "pref_lang",
            "content": "User prefers concise Chinese technical summaries and zero new external crates.",
            "kind": "preference",
            "tags": ["style"],
            "importance": 0.95
        }),
    );
    assert_eq!(rem_global["ok"], true);

    // 5. Recall with Tri-Branch BM25 + 2-hop graph seed_from_hits + global merge
    let (recall_res, _) = mcp.call_tool(
        "memory_recall",
        json!({
            "query": "AES-256-GCM kenc_v1 concise Chinese",
            "include_global": true,
            "enable_graph": true,
            "graph_hops": 2,
            "top_k": 5
        }),
    );
    assert_eq!(recall_res["ok"], true);
    let ids: Vec<&str> = recall_res["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&"mem_arch_v1"),
        "missing direct BM25 hit: {ids:?}"
    );
    assert!(
        ids.contains(&"pref_lang"),
        "missing global merged hit: {ids:?}"
    );
    assert!(
        ids.contains(&"mem_graph_hop2"),
        "missing 2-hop graph hit via kenc_v1 -> kseg_v2 -> krbq_v2: {ids:?}"
    );

    // 6. Explicit graph traversal
    let (graph_res, _) = mcp.call_tool(
        "memory_graph",
        json!({ "seeds": ["kenc_v1"], "hops": 2, "direction": "outgoing" }),
    );
    assert_eq!(graph_res["ok"], true);
    let reached: Vec<&str> = graph_res["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["entity"].as_str().unwrap())
        .collect();
    assert!(reached.contains(&"kseg_v2"));
    assert!(reached.contains(&"krbq_v2"));

    // 7. Atomic supersede + verify stale fact disappears from default recall + inspect lineage
    let (sup_res, _) = mcp.call_tool(
        "memory_supersede",
        json!({
            "old_id": "mem_arch_v1",
            "new_id": "mem_arch_v2",
            "new_content": "Kallima storage uses KSEG v2 with KENC v1 AES-NI hardware acceleration and fail-open MCP.",
            "kind": "architecture",
            "tags": ["crypto", "mcp"],
            "idempotency_key": "rev-arch-2"
        }),
    );
    assert_eq!(sup_res["ok"], true);
    assert_eq!(sup_res["new_id"], "mem_arch_v2");

    let (post_sup, _) = mcp.call_tool(
        "memory_recall",
        json!({ "query": "KSEG v2 KENC v1", "include_global": false }),
    );
    let post_ids: Vec<&str> = post_sup["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_str().unwrap())
        .collect();
    assert!(post_ids.contains(&"mem_arch_v2"));
    assert!(
        !post_ids.contains(&"mem_arch_v1"),
        "superseded memory must not leak into current recall: {post_ids:?}"
    );

    let (lin_res, _) = mcp.call_tool("memory_lineage", json!({ "id": "mem_arch_v2" }));
    assert_eq!(lin_res["ok"], true);
    assert_eq!(lin_res["length"], 2);
    assert_eq!(lin_res["entries"][0]["id"], "mem_arch_v1");
    assert_eq!(lin_res["entries"][1]["id"], "mem_arch_v2");
    assert_eq!(lin_res["entries"][1]["is_head"], true);

    // 8. Snapshot create -> list -> restore dry_run
    let (snap_create, _) = mcp.call_tool(
        "memory_snapshot",
        json!({ "action": "create", "tag": "v1-baseline" }),
    );
    assert_eq!(snap_create["ok"], true);
    let (snap_restore_dry, _) = mcp.call_tool(
        "memory_snapshot",
        json!({ "action": "restore", "tag": "v1-baseline", "dry_run": true }),
    );
    assert_eq!(snap_restore_dry["ok"], true);
    assert_eq!(snap_restore_dry["dry_run"], true);

    // 9. Forget with dry_run preview, then real delete
    let (forget_dry, _) = mcp.call_tool("memory_forget", json!({ "tag": "mcp", "dry_run": true }));
    assert_eq!(forget_dry["ok"], true);
    assert_eq!(forget_dry["matched"], 1);
    assert_eq!(forget_dry["deleted"], 0);

    let (forget_live, _) = mcp.call_tool(
        "memory_forget",
        json!({ "ids": ["mem_graph_hop2"], "dry_run": false }),
    );
    assert_eq!(forget_live["ok"], true);
    assert_eq!(forget_live["deleted"], 1);

    // 10. Namespaces, stats (deep fsck), and MCP resources
    let (ns_res, _) = mcp.call_tool("memory_namespaces", json!({}));
    assert_eq!(ns_res["ok"], true);
    assert!(ns_res["count"].as_u64().unwrap() >= 2);

    let (stats_res, _) = mcp.call_tool("memory_stats", json!({ "deep_fsck": true }));
    assert_eq!(stats_res["ok"], true);
    assert_eq!(stats_res["healthy"], true);

    let res_list = mcp.request("resources/list", json!({}));
    assert!(res_list["result"]["resources"].as_array().unwrap().len() >= 2);
    let res_read = mcp.request(
        "resources/read",
        json!({ "uri": "kallima://memory/proj_kallima/summary" }),
    );
    let summary_text = res_read["result"]["contents"][0]["text"].as_str().unwrap();
    assert!(summary_text.contains("mem_arch_v2"));

    assert_eq!(mcp.close_and_wait(), 0);
}

#[test]
fn test_mcp_and_hooks_fail_open_never_breaks_host_agent() {
    // A. Broken URI: MCP server MUST still start, complete handshake, and fail open on tool calls.
    let mut broken_mcp = McpChild::spawn(&["mcp", "--uri", "unsupported_scheme://broken"]);
    let init = broken_mcp.request(
        "initialize",
        json!({ "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1" } }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "kallima-memory");
    let (res, is_err) = broken_mcp.call_tool("memory_recall", json!({ "query": "test" }));
    assert!(
        !is_err,
        "fail-open mode must not emit alarming isError=true"
    );
    assert_eq!(res["ok"], false);
    assert_eq!(res["fail_open"], true);
    assert!(res["advisory"]
        .as_str()
        .unwrap()
        .to_ascii_lowercase()
        .contains("do not block"));
    assert_eq!(broken_mcp.close_and_wait(), 0);

    // B. Unreachable embedding endpoint: must degrade transparently to BM25 and STILL succeed!
    let store_dir = TempDir::new().unwrap();
    let uri = format!("local://{}", store_dir.path().display());
    let mut degraded_mcp = McpChild::spawn(&[
        "mcp",
        "--uri",
        &uri,
        "--embed-url",
        "http://127.0.0.1:1/v1/embeddings",
        "--embed-timeout-ms",
        "150",
    ]);
    let _ = degraded_mcp.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
    let (rem, is_err) = degraded_mcp.call_tool(
        "memory_remember",
        json!({ "content": "Fallback BM25 memory works even when embedding API is down." }),
    );
    assert!(!is_err);
    assert_eq!(rem["ok"], true);
    assert_eq!(rem["degraded_mode"], "bm25_only");

    let (rec, is_err) =
        degraded_mcp.call_tool("memory_recall", json!({ "query": "embedding API is down" }));
    assert!(!is_err);
    assert_eq!(rec["ok"], true);
    assert_eq!(rec["total"], 1);
    assert_eq!(rec["degraded_mode"], "bm25_only");

    // C. Bad arguments & unknown tool must fail open without crashing subsequent calls.
    let (bad_args, is_err) = degraded_mcp.call_tool("memory_remember", json!({ "content": "   " }));
    assert!(!is_err);
    assert_eq!(bad_args["fail_open"], true);
    let (unknown_tool, is_err) = degraded_mcp.call_tool("nonexistent_tool", json!({}));
    assert!(!is_err);
    assert_eq!(unknown_tool["fail_open"], true);
    let (still_alive, _) =
        degraded_mcp.call_tool("memory_recall", json!({ "query": "Fallback BM25" }));
    assert_eq!(still_alive["ok"], true);
    assert_eq!(still_alive["total"], 1);
    assert_eq!(degraded_mcp.close_and_wait(), 0);

    // D. All 3 hooks MUST return exit 0 and exact `{}` under malformed stdin & invalid URIs.
    for ev in ["session-start", "pre-invocation", "stop"] {
        let (code1, out1) = run_hook_bin(&["hook", ev, "--uri", &uri], "{{{malformed json");
        assert_eq!(code1, 0, "hook {ev} failed on malformed stdin");
        assert_eq!(out1, "{}", "hook {ev} stdout must be exact empty JSON");

        let (code2, out2) = run_hook_bin(
            &["hook", ev, "--uri", "unsupported_scheme://nowhere"],
            r#"{"conversationId":"c1","invocationNum":0,"lastUserInput":"this is a real query for fail open check"}"#,
        );
        assert_eq!(code2, 0, "hook {ev} failed on broken URI");
        assert_eq!(out2, "{}", "hook {ev} stdout must be exact empty JSON");
    }
}

#[test]
fn test_antigravity_hooks_full_roundtrip_debounce_and_installer() {
    let root = TempDir::new().unwrap();
    let mem_dir = root.path().join("mem_store");
    let ws_dir = root.path().join("Kallima");
    let art_dir = root.path().join("artifacts");
    std::fs::create_dir_all(&ws_dir).unwrap();
    std::fs::create_dir_all(&art_dir).unwrap();
    let uri = format!("local://{}", mem_dir.display());

    // 1. Test Antigravity workspace installer (dry-run + real write) and Claude/Codex snippets
    let dry = Command::new(kallima_bin())
        .args([
            "mcp",
            "install",
            "--target",
            "antigravity",
            "--scope",
            "workspace",
            "--workspace",
            ws_dir.to_str().unwrap(),
            "--uri",
            &uri,
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(dry.status.success());
    let dry_val: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_val["dry_run"], true);
    assert!(!ws_dir
        .join(".agents/plugins/kallima-memory/plugin.json")
        .exists());

    let real = Command::new(kallima_bin())
        .args([
            "mcp",
            "install",
            "--target",
            "antigravity",
            "--scope",
            "workspace",
            "--workspace",
            ws_dir.to_str().unwrap(),
            "--uri",
            &uri,
        ])
        .output()
        .unwrap();
    assert!(real.status.success());

    let plugin_dir = ws_dir.join(".agents/plugins/kallima-memory");
    for rel in [
        "plugin.json",
        "mcp_config.json",
        "hooks.json",
        "rules/AGENTS.md",
        "skills/kallima-memory/SKILL.md",
    ] {
        assert!(
            plugin_dir.join(rel).exists(),
            "missing installed file {rel}"
        );
    }
    let hooks_cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(plugin_dir.join("hooks.json")).unwrap())
            .unwrap();
    assert!(hooks_cfg["kallima-memory"]["SessionStart"].is_array());
    assert!(hooks_cfg["kallima-memory"]["PreInvocation"].is_array());
    assert!(hooks_cfg["kallima-memory"]["Stop"].is_array());

    // Claude & Codex snippet generation
    let claude_out = Command::new(kallima_bin())
        .args(["mcp", "install", "--target", "claude", "--uri", &uri])
        .output()
        .unwrap();
    assert!(claude_out.status.success());
    let claude_json: Value = serde_json::from_slice(&claude_out.stdout).unwrap();
    assert!(claude_json["mcpServers"]["kallima-memory"].is_object());

    let codex_out = Command::new(kallima_bin())
        .args(["mcp", "install", "--target", "codex", "--uri", &uri])
        .output()
        .unwrap();
    assert!(codex_out.status.success());
    assert!(String::from_utf8_lossy(&codex_out.stdout).contains("[mcp_servers.kallima_memory]"));

    // 2. Seed memories via MCP into workspace namespace `proj_kallima` + `global`
    let mut mcp = McpChild::spawn(&["mcp", "--uri", &uri, "--default-namespace", "proj_kallima"]);
    let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
    let _ = mcp.call_tool(
        "memory_remember",
        json!({
            "id": "mem_gitignore_lesson",
            "content": "Always unignore frozen golden .kseg fixtures in .gitignore using !tests/fixtures/golden/**/*.kseg.",
            "kind": "bugfix",
            "tags": ["ci", "golden"],
            "importance": 0.9
        }),
    );
    let _ = mcp.call_tool(
        "memory_remember",
        json!({
            "namespace": "global",
            "id": "mem_global_pref",
            "content": "Always enforce 2C2G CARGO_BUILD_JOBS=2 and zero .unwrap() in kallima-core.",
            "kind": "preference",
            "importance": 0.95
        }),
    );
    assert_eq!(mcp.close_and_wait(), 0);

    // 3. SessionStart hook injects top project + global memories in strict Antigravity protojson format
    let session_payload = json!({
        "conversationId": "conv-dogfood-01",
        "workspacePaths": [ws_dir.to_str().unwrap()],
        "artifactDirectoryPath": art_dir.to_str().unwrap(),
        "hookEventName": "SessionStart"
    })
    .to_string();
    let (code, out) = run_hook_bin(&["hook", "session-start", "--uri", &uri], &session_payload);
    assert_eq!(code, 0);
    let sess_json: Value = serde_json::from_str(&out).unwrap();
    let injected = sess_json["injectSteps"][0]["systemMessage"]["systemMessage"]
        .as_str()
        .expect("SessionStart systemMessage");
    assert!(injected.contains("mem_gitignore_lesson"));
    assert!(injected.contains("mem_global_pref"));

    // 4. PreInvocation hook: invocationNum=0 injects matching memory, invocationNum=1 & duplicate prompt debounce to {}
    let pre0_payload = json!({
        "conversationId": "conv-dogfood-01",
        "workspacePaths": [ws_dir.to_str().unwrap()],
        "artifactDirectoryPath": art_dir.to_str().unwrap(),
        "invocationNum": 0,
        "lastUserInput": "Why did golden .kseg fixtures fail on GitHub CI?",
        "hookEventName": "PreInvocation"
    })
    .to_string();
    let (code, out0) = run_hook_bin(&["hook", "pre-invocation", "--uri", &uri], &pre0_payload);
    assert_eq!(code, 0);
    let pre0_json: Value = serde_json::from_str(&out0).unwrap();
    let pre0_msg = pre0_json["injectSteps"][0]["systemMessage"]["systemMessage"]
        .as_str()
        .expect("PreInvocation systemMessage");
    assert!(pre0_msg.contains("mem_gitignore_lesson"));

    // Duplicate same turn prompt -> idempotently debounced to `{}`
    let (code_dup, out_dup) =
        run_hook_bin(&["hook", "pre-invocation", "--uri", &uri], &pre0_payload);
    assert_eq!(code_dup, 0);
    assert_eq!(out_dup, "{}");

    // Follow-up tool-loop model call (invocationNum = 1) -> fast-path `{}`
    let pre1_payload = json!({
        "conversationId": "conv-dogfood-01",
        "workspacePaths": [ws_dir.to_str().unwrap()],
        "artifactDirectoryPath": art_dir.to_str().unwrap(),
        "invocationNum": 1,
        "lastUserInput": "Why did golden .kseg fixtures fail on GitHub CI?",
        "hookEventName": "PreInvocation"
    })
    .to_string();
    let (code1, out1) = run_hook_bin(&["hook", "pre-invocation", "--uri", &uri], &pre1_payload);
    assert_eq!(code1, 0);
    assert_eq!(out1, "{}");

    // 5. Stop hook captures bounded transcript episode and ALWAYS emits `{}` (never traps loop!)
    let transcript = art_dir.join("transcript.jsonl");
    std::fs::write(
        &transcript,
        "{\"role\":\"user\",\"content\":\"Verify fail-open MCP integration\"}\n\
         {\"role\":\"assistant\",\"content\":\"Verified all 10 MCP tools and Antigravity hooks run fail-open.\"}\n",
    )
    .unwrap();
    let stop_payload = json!({
        "conversationId": "conv-dogfood-01",
        "workspacePaths": [ws_dir.to_str().unwrap()],
        "transcriptPath": transcript.to_str().unwrap(),
        "artifactDirectoryPath": art_dir.to_str().unwrap(),
        "lastUserInput": "Verify fail-open MCP integration end to end",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": false,
        "hookEventName": "Stop"
    })
    .to_string();
    let (code_stop, out_stop) = run_hook_bin(&["hook", "stop", "--uri", &uri], &stop_payload);
    assert_eq!(code_stop, 0);
    assert_eq!(out_stop, "{}");

    // Verify captured episode is recallable via MCP
    let mut mcp2 = McpChild::spawn(&["mcp", "--uri", &uri, "--default-namespace", "proj_kallima"]);
    let _ = mcp2.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
    let (ep_recall, _) = mcp2.call_tool(
        "memory_recall",
        json!({ "query": "fail-open MCP integration", "kind": "episode", "include_global": false }),
    );
    assert_eq!(ep_recall["ok"], true);
    assert!(
        ep_recall["total"].as_u64().unwrap() >= 1,
        "expected Stop-captured episode in recall: {ep_recall}"
    );
    assert_eq!(mcp2.close_and_wait(), 0);
}

#[test]
fn test_concurrent_dual_mcp_processes_zero_loss() {
    let store_dir = TempDir::new().unwrap();
    let uri = format!("local://{}", store_dir.path().display());

    let uri_a = uri.clone();
    let uri_b = uri.clone();

    let t1 = std::thread::spawn(move || {
        let mut mcp =
            McpChild::spawn(&["mcp", "--uri", &uri_a, "--default-namespace", "shared_ws"]);
        let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
        for i in 0..8 {
            let (res, is_err) = mcp.call_tool(
                "memory_remember",
                json!({
                    "id": format!("win_a_{i}"),
                    "content": format!("Window A concurrent memory entry {i} for OCC safety check."),
                    "kind": "fact"
                }),
            );
            assert!(
                !is_err && res["ok"] == true,
                "window A write {i} failed: {res}"
            );
        }
        assert_eq!(mcp.close_and_wait(), 0);
    });

    let t2 = std::thread::spawn(move || {
        let mut mcp =
            McpChild::spawn(&["mcp", "--uri", &uri_b, "--default-namespace", "shared_ws"]);
        let _ = mcp.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
        for i in 0..8 {
            let (res, is_err) = mcp.call_tool(
                "memory_remember",
                json!({
                    "id": format!("win_b_{i}"),
                    "content": format!("Window B concurrent memory entry {i} for OCC safety check."),
                    "kind": "fact"
                }),
            );
            assert!(
                !is_err && res["ok"] == true,
                "window B write {i} failed: {res}"
            );
        }
        assert_eq!(mcp.close_and_wait(), 0);
    });

    t1.join().unwrap();
    t2.join().unwrap();

    // Verify all 16 concurrent memories survived with deep fsck 100% healthy!
    let mut verifier = McpChild::spawn(&["mcp", "--uri", &uri, "--default-namespace", "shared_ws"]);
    let _ = verifier.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
    let (recall, _) = verifier.call_tool(
        "memory_recall",
        json!({ "query": "OCC safety check", "top_k": 30, "include_global": false }),
    );
    assert_eq!(
        recall["total"], 16,
        "expected zero lost writes across dual MCP processes"
    );
    let (stats_wal, _) = verifier.call_tool("memory_stats", json!({ "deep_fsck": false }));
    assert_eq!(
        stats_wal["healthy"], true,
        "unexpected wal-only stats: {stats_wal}"
    );
    let (snap, _) = verifier.call_tool(
        "memory_snapshot",
        json!({ "action": "create", "tag": "post-dual-mcp" }),
    );
    assert_eq!(snap["ok"], true);
    let (stats, _) = verifier.call_tool("memory_stats", json!({ "deep_fsck": true }));
    assert_eq!(stats["healthy"], true, "unexpected fsck failure: {stats}");
    assert_eq!(verifier.close_and_wait(), 0);
}

#[test]
fn test_mcp_validates_before_writing_and_preserves_full_edge_keys() {
    let store = TempDir::new().unwrap();
    let mut mcp = McpChild::spawn(&[
        "mcp",
        "--uri",
        store.path().to_str().unwrap(),
        "--default-namespace",
        "review",
    ]);
    let edge = |src: &str, dst: &str| json!({"src":src, "relation":"认识", "dst":dst});
    let mut invalid = edge("x", "y");
    invalid["weight"] = json!(0);
    let (failed, _) = mcp.call_tool(
        "memory_remember",
        json!({
            "id":"partial", "content":"bluebird", "relations":[edge("a","b"),invalid],
        }),
    );
    assert_eq!(failed["ok"], false);
    let (recall, _) = mcp.call_tool(
        "memory_recall",
        json!({"query":"bluebird", "include_global":false}),
    );
    assert_eq!(recall["total"], 0);

    let (saved, _) = mcp.call_tool(
        "memory_remember",
        json!({"id":"old", "content":"greenbird"}),
    );
    assert_eq!(saved["ok"], true);
    let mut inverted = edge("x", "y");
    inverted["valid_from_ms"] = json!(2);
    inverted["valid_until_ms"] = json!(1);
    let (failed, _) = mcp.call_tool(
        "memory_supersede",
        json!({
            "old_id":"old", "new_content":"redbird", "relations":[inverted],
        }),
    );
    assert_eq!(failed["ok"], false);
    let (lineage, _) = mcp.call_tool("memory_lineage", json!({"id":"old"}));
    assert_eq!(lineage["length"], 1);

    let pairs = [
        ("张三", "李四"),
        ("王五", "赵六"),
        ("prefix_shared_beyond_24_characters_a", "target"),
        ("prefix_shared_beyond_24_characters_b", "target"),
    ];
    for (src, dst) in pairs.into_iter().chain(pairs) {
        let (r, _) = mcp.call_tool("memory_relate", json!({"relations":[edge(src,dst)]}));
        assert_eq!(r["ok"], true);
    }
    for (src, dst) in pairs {
        let (graph, _) = mcp.call_tool(
            "memory_graph",
            json!({"seeds":[src], "hops":1, "direction":"outgoing"}),
        );
        assert_eq!(graph["edges"].as_array().unwrap().len(), 1, "{graph}");
        assert_eq!(graph["edges"][0]["dst"], dst);
    }
    assert_eq!(mcp.close_and_wait(), 0);
}
