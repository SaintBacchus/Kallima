# Kallima Declarative Regression Fortress (`tests/regression/`)

Modeled after **ClickHouse `tests/queries/0_stateless/`** and **SQLite `sqllogictest`**, every `.ktest` file pairs with a committed `.reference` golden output verified on every PR by [`regression_runner.rs`](../../crates/kallima-core/tests/regression_runner.rs).

## Suite Layout

| Directory | Purpose | CI Gate |
| :--- | :--- | :--- |
| `0_fast/` | `160` curated fast deterministic cases covering Slices 1–20 | Every PR (`cargo test --workspace`) |
| `1_matrix/` | Full multi-engine (`tantivy-split-v1/v2`, `sqlite-fts5-v1`, `flat-sq8-v1`, `ivf-sq8-v1`, `ivf-rabitq-v1`, `ivf-rabitq-1bit-v1`) × multi-cache-tier (`hot`, `cold_range`) differential matrix | Every PR (`cargo test --workspace`) |
| `2_chaos/` | Deterministic `@failpoint` (WAL / `.kseg` / `.del` / Manifest CAS / GC / cache rename `ENOSPC` / `429`·`503` storms / 1-bit silent corruption) & `@inject_oom` recovery suites | Every PR (`cargo test --workspace`) |

## Bug-to-Regression Iron Rule

Every bug fix MUST add a numbered `NNNNN_short_desc.ktest` + `NNNNN_short_desc.reference` case permanently locked into `0_fast/` (or `1_matrix/` / `2_chaos/`).

## Running & Updating Golden References

```bash
# Run all declarative regression suites
python3 scripts/dev.py cargo test -p kallima-core --test regression_runner

# Intentionally generate/update `.reference` files after adding new `.ktest` cases
KALLIMA_UPDATE_GOLDEN=1 python3 scripts/dev.py cargo test -p kallima-core --test regression_runner
```

## Supported `.ktest` Directives

- `@matrix fulltext=... vector=... cache=hot,cold_range` — Cartesian differential check across engines & cache tiers (every cell must match the single `.reference` byte-for-byte).
- `@config <json>` — Engine, tokenizer, encryption, guardrail, and memory overrides.
- `@clock <epoch_ms>` / `@clock +<delta_ms>` — Deterministic `ManualClock`.
- `@upsert <ns> <json>` / `@upsert_bulk <ns> <count> <dim> [prefix] [with_named]` / `@patch` / `@delete` / `@supersede` / `@delete_where` / `@patch_where` / `@edges <ns> upsert|delete <json>`.
- `@ddl <ns> add_column|rename_column|drop_column|set_schema|set_quota|set_retention_ms|branch ...`.
- `@compact <ns> [minor|full]` / `@cold_restart` / `@snapshot <ns> create|delete|list|restore ...` / `@warm` / `@pin` / `@unpin` / `@sweep_orphans <ns> [dry_run]` / `@fsck <ns> [deep|fast]`.
- `@encryption set_key|revoke_key ...` / `@failpoint <point> <action> ...` / `@clear_failpoints` / `@assert_failpoint_fired <point> >= <n>` / `@inject_oom <n>`.
- `@get` / `@count` / `@scan` / `@aggregate` / `@query` / `@multi_query` / `@expand_graph` / `@explain [analyze]` / `@table_stats` / `@lineage` / `@sys <__sys_*>` / `@inspect` / `@plan_compact` / `@plan_restore` / `@uri_parse`.
- `@reset_egress` / `@assert_egress_pct <ns> <= <pct>` / `@expect_error <KLM-xxxx>`.
