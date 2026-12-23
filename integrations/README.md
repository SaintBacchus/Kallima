# Kallima Coding-Agent Memory Integrations (Antigravity / Claude Code / Codex)

Zero-daemon, fail-open long-term engineering memory powered directly by the single `kallima` binary (`kallima mcp` + `kallima hook`).

- **Zero background servers / zero ports**: launched strictly on-demand by the host agent over `stdio` JSON-RPC 2.0 and exited cleanly on EOF.
- **100% Fail-Open Guarantee**:
  - Every `kallima hook` (`session-start`, `pre-invocation`, `stop`) catches all storage/timeout/JSON errors internally and exits `0` with `{}` so it can never block or break the agent loop.
  - Even if the storage URI is unreachable or misconfigured, `kallima mcp` stays connected and returns non-blocking `fail_open: true` advisories instead of crashing the host session.
  - Optional embedding APIs (`--embed-url`, OpenAI / DashScope / Ollama) degrade seamlessly to `BM25 + edges.kcol Graph + Bi-Temporal + ACT-R` on timeout or network error.
- **Local or Cloud-Synced**: defaults to `local://~/.kallima/memory`; switch `--uri` to `oss://bucket/prefix` or `s3://bucket/prefix` (optionally with `KENC v1` BYOK encryption) to share memories seamlessly across laptops and remote devboxes.

---

## Quick Install (Recommended)

Build the single static binary from the repository root.

```bash
python3 scripts/dev.py cargo build --release -p kallima-cli
```

### 1. Antigravity (Full Automatic Plugin: MCP + Hooks + Rules + Skill)

Install globally (`~/.gemini/config/plugins/kallima-memory/`) or per-workspace (`.agents/plugins/kallima-memory/`):

```bash
# Global (all workspaces on this machine)
./target/release/kallima mcp install --target antigravity --scope global

# Or workspace-local (checked into a single project)
./target/release/kallima mcp install --target antigravity --scope workspace --workspace /path/to/repo

# Optional: cloud-synced memory on Aliyun OSS + DashScope embeddings
./target/release/kallima mcp install --target antigravity \
  --uri oss://my-bucket/kallima-memory \
  --embed-url https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings \
  --embed-model text-embedding-v3
```

### 2. Claude Code

Print a ready-to-merge `~/.claude/settings.json` snippet (MCP + `SessionStart`/`UserPromptSubmit`/`Stop` hooks):

```bash
./target/release/kallima mcp install --target claude
```

### 3. Codex CLI

Print a ready-to-merge `~/.codex/config.toml` `[mcp_servers.kallima_memory]` snippet:

```bash
./target/release/kallima mcp install --target codex
```

---

## Exposed MCP Tools (`kallima mcp`)

| Tool | Purpose |
|---|---|
| `memory_remember` | Store durable decision / architecture / bugfix / preference with ACT-R importance, TTL, bi-temporal validity & inline `edges.kcol` relations |
| `memory_recall` | Tri-Branch RRF (`BM25 + optional Vector + 1–2 hop Graph`), ACT-R access reinforcement (0 PUTs on read), bi-temporal `Current` / `AtMs` / `All` & `as_of` time travel |
| `memory_supersede` | Atomically replace an outdated memory so stale facts never pollute future recalls while preserving full lineage |
| `memory_lineage` | Inspect root-to-head revision history of any superseded memory |
| `memory_relate` | Add directed typed edges (`src`, `relation`, `dst`, `weight`) into embedded CSR graph `edges.kcol` |
| `memory_graph` | Expand 1–2 hop entity neighborhoods with direction, relation, weight, and bi-temporal filters |
| `memory_forget` | Delete by IDs or conditional `kind`/`tag` filter with `dry_run` preview |
| `memory_namespaces` | List project & global memory namespaces |
| `memory_snapshot` | List, create, or O(1) restore GC-protected named snapshots (`dry_run` supported) |
| `memory_stats` | Inspect health (`fsck`), segment counts, memory usage, and embedding status |
