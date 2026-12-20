# Kallima Long-Term Agent Memory Rules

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
