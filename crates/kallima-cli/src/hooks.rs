//! Strict fail-open lifecycle hooks for Antigravity (`hooks.json`) and Claude Code.
//!
//! Supported events:
//! - `session-start` (`SessionStart`): injects top active high-priority project & global memories
//!   at conversation startup via strict protojson `injectSteps`.
//! - `pre-invocation` (`PreInvocation`): gated strictly on `invocationNum == 0` with per-turn
//!   deduplication; recalls relevant memories for `lastUserInput` (BM25 + optional Vector +
//!   `edges.kcol` graph + ACT-R reinforcement) and injects a concise `<kallima_memory>` context.
//! - `stop` (`Stop`): records a bounded, deduplicated, 30-day-TTL episode checkpoint from
//!   `lastUserInput` + bounded tail of `transcriptPath` (`<= 64 KiB`), and ALWAYS emits `{}`
//!   (never returning `"decision": "continue"` so it can never trap the agent loop).
//!
//! Hard safety guarantee:
//! EVERY failure path (invalid stdin JSON, corrupt storage, timeout, unwritable path, missing
//! directory) is caught internally and produces exact `{}` on `stdout` with exit code `0`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use kallima_core::{EngineConfig, KallimaEngine};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::memory::{
    normalize_namespace, workspace_to_namespace, EmbeddingClient, MemoryService, RecallInput,
    RecalledItem, RememberInput,
};

const MAX_TRANSCRIPT_TAIL_BYTES: u64 = 64 * 1024;
const EPISODE_DEFAULT_TTL_SECS: u64 = 30 * 86_400; // 30 days
const MAX_STATE_ENTRIES: usize = 64;

/// Which Antigravity lifecycle hook event to handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookEvent {
    SessionStart,
    PreInvocation,
    Stop,
}

/// Options controlling hook execution and strict fail-open time budgets.
#[derive(Debug, Clone)]
pub struct HookOptions {
    pub event: HookEvent,
    pub namespace_override: Option<String>,
    pub include_global: bool,
    pub top_k: usize,
    pub max_chars: usize,
    pub timeout_ms: u64,
    pub capture_episodes: bool,
    pub debug: bool,
}

impl HookOptions {
    pub fn default_for(event: HookEvent) -> Self {
        let timeout_ms = match event {
            HookEvent::PreInvocation => 1_500,
            HookEvent::SessionStart => 2_500,
            HookEvent::Stop => 2_500,
        };
        Self {
            event,
            namespace_override: None,
            include_global: true,
            top_k: 5,
            max_chars: 2_000,
            timeout_ms,
            capture_episodes: true,
            debug: false,
        }
    }
}

/// Antigravity `hooks.json` camelCase stdin payload (unknown fields tolerated for forward compat).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookInput {
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub workspace_paths: Vec<String>,
    #[serde(default)]
    pub transcript_path: Option<String>,
    #[serde(default)]
    pub artifact_directory_path: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub last_user_input: Option<String>,
    #[serde(default)]
    pub hook_event_name: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    // PreInvocation fields
    #[serde(default)]
    pub invocation_num: Option<u64>,
    #[serde(default)]
    pub initial_num_steps: Option<u64>,
    // Stop fields
    #[serde(default)]
    pub execution_num: Option<u64>,
    #[serde(default)]
    pub termination_reason: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub fully_idle: Option<bool>,
    #[serde(default)]
    pub continuation_active: Option<bool>,
}

/// Executes a hook against an explicit `stdin_payload` string and engine configuration builder.
///
/// Always returns a valid protojson string (`"{}"` on any error/skip/timeout). Never panics.
pub async fn run_hook_fail_open<F>(
    stdin_payload: &str,
    build_cfg: F,
    embedder: EmbeddingClient,
    opts: HookOptions,
) -> String
where
    F: FnOnce() -> Result<(EngineConfig, Option<tempfile::TempDir>), String>,
{
    let trimmed = stdin_payload.trim();
    let input: HookInput = if trimmed.is_empty() {
        HookInput::default()
    } else {
        match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                if opts.debug {
                    eprintln!("[kallima-hook] invalid stdin JSON (fail-open): {e}");
                }
                return "{}".to_string();
            }
        }
    };

    // Fast-path early exits BEFORE opening storage (sub-millisecond on non-0 invocations!).
    match opts.event {
        HookEvent::PreInvocation => {
            if input.invocation_num.unwrap_or(0) != 0 {
                return "{}".to_string();
            }
            let user_q = input.last_user_input.as_deref().unwrap_or("").trim();
            if user_q.chars().count() < 4 {
                return "{}".to_string();
            }
        }
        HookEvent::Stop => {
            if !opts.capture_episodes {
                return "{}".to_string();
            }
            if input.continuation_active.unwrap_or(false) {
                return "{}".to_string();
            }
            if let Some(reason) = input.termination_reason.as_deref() {
                if matches!(
                    reason,
                    "USER_CANCELED" | "ERROR" | "MAX_TOKEN_BUDGET_EXCEEDED"
                ) {
                    return "{}".to_string();
                }
            }
            let user_q = input.last_user_input.as_deref().unwrap_or("").trim();
            if user_q.chars().count() < 12 {
                return "{}".to_string();
            }
        }
        HookEvent::SessionStart => {}
    }

    let timeout_dur = Duration::from_millis(opts.timeout_ms.clamp(200, 25_000));
    let fut = run_hook_inner(input, build_cfg, embedder, &opts);
    match tokio::time::timeout(timeout_dur, fut).await {
        Ok(Ok(json_str)) => json_str,
        Ok(Err(err)) => {
            if opts.debug {
                eprintln!("[kallima-hook] fail-open error: {err}");
            }
            "{}".to_string()
        }
        Err(_) => {
            if opts.debug {
                eprintln!(
                    "[kallima-hook] timed out after {} ms (fail-open)",
                    opts.timeout_ms
                );
            }
            "{}".to_string()
        }
    }
}

async fn run_hook_inner<F>(
    input: HookInput,
    build_cfg: F,
    embedder: EmbeddingClient,
    opts: &HookOptions,
) -> Result<String, String>
where
    F: FnOnce() -> Result<(EngineConfig, Option<tempfile::TempDir>), String>,
{
    let target_ns = resolve_hook_namespace(&input, opts.namespace_override.as_deref());

    // Debounce PreInvocation by `(conversationId, hash(lastUserInput))` so identical turns never duplicate.
    let mut debounce_state: Option<(PathBuf, BTreeMap<String, String>, String, String)> = None;
    if opts.event == HookEvent::PreInvocation {
        if let Some(conv) = input
            .conversation_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let query_hash = fnv1a_hex(input.last_user_input.as_deref().unwrap_or("").trim());
            let state_path = hook_state_path(input.artifact_directory_path.as_deref());
            let map = load_state_map(&state_path);
            if map.get(conv).map(String::as_str) == Some(query_hash.as_str()) {
                return Ok("{}".to_string());
            }
            debounce_state = Some((state_path, map, conv.to_string(), query_hash));
        }
    }

    let (cfg, _temp_cache) = build_cfg()?;
    let engine = KallimaEngine::open(cfg).map_err(|e| format!("open engine failed: {e}"))?;
    let svc = MemoryService::new(&engine, target_ns.clone(), embedder);

    let out = match opts.event {
        HookEvent::SessionStart => {
            let items = svc
                .session_bootstrap_memories(
                    &target_ns,
                    opts.include_global,
                    opts.top_k.clamp(1, 12),
                )
                .await;
            if items.is_empty() {
                "{}".to_string()
            } else {
                let text = format_memory_injection(
                    "Kallima Long-Term Memory (Session Bootstrap)",
                    &target_ns,
                    &items,
                    opts.max_chars,
                );
                encode_inject_steps(&text)
            }
        }
        HookEvent::PreInvocation => {
            let query = input
                .last_user_input
                .as_deref()
                .unwrap_or("")
                .trim()
                .to_string();
            let recall_val = svc
                .recall(RecallInput {
                    query,
                    namespace: Some(target_ns.clone()),
                    include_global: Some(opts.include_global),
                    top_k: Some(opts.top_k.clamp(1, 10)),
                    kind: None,
                    tags: Vec::new(),
                    seed_entities: Vec::new(),
                    enable_graph: Some(true),
                    graph_hops: Some(2),
                    record_access: Some(true),
                    validity: Some("current".to_string()),
                    as_of_tag: None,
                    as_of_epoch: None,
                    as_of_ts: None,
                })
                .await
                .map_err(|e| e.to_string())?;

            let hits = extract_recalled_items(&recall_val);
            if hits.is_empty() {
                "{}".to_string()
            } else {
                if let Some((path, mut map, conv, hash)) = debounce_state {
                    map.insert(conv, hash);
                    save_state_map(&path, map);
                }
                let text = format_memory_injection(
                    "Kallima Recalled Memory (Auto-Retrieved for Current Request)",
                    &target_ns,
                    &hits,
                    opts.max_chars,
                );
                encode_inject_steps(&text)
            }
        }
        HookEvent::Stop => {
            let user_prompt = input.last_user_input.as_deref().unwrap_or("").trim();
            let conv_id = input
                .conversation_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("local");
            let assistant_tail = input
                .transcript_path
                .as_deref()
                .and_then(extract_assistant_summary_from_transcript_tail);

            let user_excerpt = truncate_chars(user_prompt, 280);
            let content = match assistant_tail {
                Some(ans) if !ans.is_empty() => format!(
                    "Session episode [conv={}]: User asked: {} | Outcome: {}",
                    short_conv(conv_id),
                    user_excerpt,
                    truncate_chars(&ans, 360)
                ),
                _ => format!(
                    "Session episode [conv={}]: User asked: {}",
                    short_conv(conv_id),
                    user_excerpt
                ),
            };
            let ep_hash = fnv1a_hex(&format!("{conv_id}:{user_excerpt}"));
            let ep_id = format!(
                "ep_{}_{}",
                short_conv(conv_id),
                &ep_hash[..8.min(ep_hash.len())]
            );

            let _ = svc
                .remember(RememberInput {
                    content,
                    namespace: Some(target_ns),
                    id: Some(ep_id),
                    kind: Some("episode".to_string()),
                    tags: vec!["auto_hook".to_string(), "episode".to_string()],
                    entities: Vec::new(),
                    importance: Some(0.25),
                    ttl_secs: Some(EPISODE_DEFAULT_TTL_SECS),
                    valid_from_ms: None,
                    valid_until_ms: None,
                    source: Some(format!("antigravity:stop:{conv_id}")),
                    relations: Vec::new(),
                })
                .await;
            // CRITICAL: Stop hook MUST always emit `{}` and NEVER block turn completion!
            "{}".to_string()
        }
    };

    engine.shutdown().await;
    Ok(out)
}

pub fn resolve_hook_namespace(input: &HookInput, override_ns: Option<&str>) -> String {
    if let Some(ov) = override_ns.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_namespace(Some(ov), "default");
    }
    if let Some(ws) = input
        .workspace_paths
        .iter()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
    {
        return workspace_to_namespace(ws);
    }
    if let Some(cwd) = input
        .cwd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return workspace_to_namespace(cwd);
    }
    "default".to_string()
}

fn encode_inject_steps(system_text: &str) -> String {
    let payload = json!({
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": system_text
                }
            }
        ]
    });
    serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
}

fn format_memory_injection(
    heading: &str,
    primary_ns: &str,
    items: &[RecalledItem],
    max_chars: usize,
) -> String {
    let budget = max_chars.clamp(400, 6_000);
    let mut buf = String::new();
    buf.push_str(&format!(
        "<kallima_memory source=\"{heading}\" namespace=\"{primary_ns}\">\n"
    ));
    buf.push_str(
        "The following relevant long-term memories were automatically retrieved from Kallima. \
         Use them as background context; if any item is outdated, update it via `memory_supersede(old_id=...)`:\n",
    );
    for item in items {
        let content_clean = item.content.replace('\n', " ");
        let line = format!(
            "- [id={} | kind={} | ns={}] {}\n",
            item.id,
            item.kind,
            item.namespace,
            truncate_chars(&content_clean, 320)
        );
        if buf.len() + line.len() + 24 > budget {
            break;
        }
        buf.push_str(&line);
    }
    buf.push_str("</kallima_memory>");
    buf
}

fn extract_recalled_items(val: &Value) -> Vec<RecalledItem> {
    let Some(arr) = val.get("hits").and_then(|h| h.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let id = v
            .get("id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let content = v
            .get("content")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if id.is_empty() || content.is_empty() {
            continue;
        }
        let namespace = v
            .get("namespace")
            .and_then(|x| x.as_str())
            .unwrap_or("default")
            .to_string();
        let kind = v
            .get("kind")
            .and_then(|x| x.as_str())
            .unwrap_or("fact")
            .to_string();
        let score = v.get("score").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        out.push(RecalledItem {
            id,
            namespace,
            score,
            content,
            kind,
            tags: Vec::new(),
            entities: Vec::new(),
            importance: v
                .get("importance")
                .and_then(|x| x.as_f64())
                .map(|f| f as f32),
            access_count: v.get("access_count").and_then(|x| x.as_u64()).unwrap_or(0),
            source: v.get("source").and_then(|x| x.as_str()).map(str::to_string),
            superseded_by: v
                .get("superseded_by")
                .and_then(|x| x.as_str())
                .map(str::to_string),
            snippet: v
                .get("snippet")
                .and_then(|x| x.as_str())
                .map(str::to_string),
            created_at_ms: v.get("created_at_ms").and_then(|x| x.as_i64()).unwrap_or(0),
            updated_at_ms: v.get("updated_at_ms").and_then(|x| x.as_i64()).unwrap_or(0),
        });
    }
    out
}

/// Reads at most the last 64 KiB of an Antigravity `transcript.jsonl` to find the latest
/// assistant text response, completely bounded for 2C2G safety.
fn extract_assistant_summary_from_transcript_tail(path_str: &str) -> Option<String> {
    let path = Path::new(path_str);
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(MAX_TRANSCRIPT_TAIL_BYTES);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::with_capacity((len - start) as usize);
    file.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);

    for line in text.lines().rev() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        // Handle common Antigravity / Claude Code JSONL transcript layouts gracefully.
        let candidate = v
            .get("response")
            .and_then(|x| x.as_str())
            .or_else(|| {
                let role = v.get("role").and_then(|r| r.as_str()).unwrap_or("");
                if role.eq_ignore_ascii_case("assistant") || role.eq_ignore_ascii_case("model") {
                    v.get("content")
                        .and_then(|c| c.as_str())
                        .or_else(|| v.get("text").and_then(|t| t.as_str()))
                } else {
                    None
                }
            })
            .or_else(|| {
                v.get("plannerResponse")
                    .and_then(|p| p.get("response"))
                    .and_then(|x| x.as_str())
            });
        if let Some(s) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(s.replace('\n', " "));
        }
    }
    None
}

fn hook_state_path(artifact_dir: Option<&str>) -> PathBuf {
    if let Some(dir) = artifact_dir.map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(dir)
            .join("scratch")
            .join(".kallima_hook_state.json")
    } else {
        std::env::temp_dir().join("kallima_hook_state.json")
    }
}

fn load_state_map(path: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<BTreeMap<String, String>>(&s).ok())
        .unwrap_or_default()
}

fn save_state_map(path: &Path, mut map: BTreeMap<String, String>) {
    while map.len() > MAX_STATE_ENTRIES {
        if let Some(first_key) = map.keys().next().cloned() {
            map.remove(&first_key);
        } else {
            break;
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(encoded) = serde_json::to_string(&map) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, encoded).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

fn fnv1a_hex(input: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in input.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn short_conv(conv_id: &str) -> String {
    let leaf = conv_id.rsplit('/').next().unwrap_or(conv_id);
    let mut out = String::new();
    for ch in leaf.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            if out.len() >= 8 {
                break;
            }
        }
    }
    if out.is_empty() {
        "sess".to_string()
    } else {
        out
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (count, ch) in s.chars().enumerate() {
        if count >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}
