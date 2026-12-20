---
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
