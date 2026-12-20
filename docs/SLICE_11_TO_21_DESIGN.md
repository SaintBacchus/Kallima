# Kallima Phase 3 Master Architecture & Implementation Spec: Slices 11–21

> **Status**: Finalized Implementation-Grade Master Blueprint (supersedes earlier `SLICE_11_TO_14_DESIGN.md` / `SLICE_11_TO_18_DESIGN.md`)
> **Mission**: Evolve Kallima into a battle-tested, long-lived, extensible **Embedded Object-Storage-Native Data & Hybrid Search Engine** — world-leading in **Serverless Multi-Tenant Hybrid Search + Agent Long-Term Memory + Million/Ten-Million-Scale Low-Cost Cold Search**, yet cleanly decoupled so future **custom DSLs / SQL / richer data types / new encodings** drop in with **zero kernel rewrite**.
> **Reference Architectures & Non-Functional DNA**:
> - **DuckDB**: `cgroup v1/v2` container-aware auto-tuning, zero-friction DX (`open(":memory:")` + actionable `"Did you mean...?"` diagnostics), cooperative per-`2048`-row `Interrupt()`, Morsel-driven vectorized `ColumnBatch` + `SelectionVector` + inline German strings, **SQLancer** logical-tautology fuzzing & allocation-failure (OOM) injection testing.
> - **Vortex** (LF AI & Data / SpiralDB): `DType` vs `Encoding` decoupling, composable lazy `Layout Tree`, `Edition` (`min_reader_edition`) forward-safe compatibility, BtrBlocks sampling compression, Late Materialization.
> - **Elasticsearch / Lucene**: Pre-allocation **Circuit Breakers**, block/partition-level shared NVMe cache eviction (**Searchable Snapshots**), separate **Query vs Fetch** slow logs, adaptive merge throttling.
> - **HBase / RocksDB**: Scan-resistant segmented cache (**Probation/Protected** or **W-TinyLFU** + `bypass_cache` for scans/compaction/fsck), high-priority metadata/header/filter pinning, graduated soft/hard write stalls + compaction jitter, `hbck2`-style **`--dry-run`** safe repair previews, background bandwidth `RateLimiter`.
> - **Lance & DataFusion & TiKV**: Unified `MemoryManager` + RAII `MemoryReservation`, `IoScheduler` priority queues + byte-budget backpressure + range dedup, CPU/IO thread-pool isolation (`ComputeExecutor`), `ExecutionContext` cancellation.
> - **Turbopuffer (`ANN v3`) & Quickwit & SPFresh & SlateDB & Chroma (`wal3`)**: Hierarchical RaBitQ + error-bound `<1%` rerank, `Hotcache` term-level S3 Range, `warm`/`pin`/`multi_query`, lock-free object-store durability.
> - **Graphiti / Zep & Letta & Mem0**: Bi-Temporal fact validity (`as_of × valid_at`), atomic `supersede`, cognitive ACT-R decay, lightweight embedded 1–2 hop graph memory.
> - **ClickHouse (`0_stateless`)**: Declarative `.ktest`/`.reference` regression suite with multi-backend differential matrix, `__sys_*` virtual introspection tables, deterministic `Failpoint` chaos testing, and permanent Golden Format Compatibility fixtures.
> **Hard Invariants**: Strictly obeys [AGENTS.md](../AGENTS.md) — pure embedded 5-layer isolation, zero daemon/Raft, 2C2G-first (`CARGO_BUILD_JOBS=2`, peak RSS `< 512 MiB` on `--profile lite` & streaming compaction), zero third-party index leaks outside `index/`, zero production `.unwrap()`/`.expect()`, `ManualClock` determinism, and 100% backward compatibility with v0.1–Slice 10 formats.

---

## Master Sequence Overview (Slices 11–21)

| Phase | Slice | Theme | Core Deliverables & Exit Criteria |
| :--- | :--- | :--- | :--- |
| **3A: 底座与演进架构** | **Slice 11** | **Kernel Runtime Foundation, Non-Functional Resilience & Latency Heatmaps** | `cgroup v1/v2` auto-tuning; `MemoryManager` (RAII + eviction ladder); scan-resistant segmented cache + block/partition-level Disk LRU + high-priority metadata tier; `IoScheduler v2` (4-tier priority + byte budget + bandwidth limiter + range dedup + hedged read); `ComputeExecutor` (IO / Query CPU / Bg CPU) + per-2048-row `Interrupt()`; graduated soft/hard backpressure + jitter; `LogHistogram` rolling heatmaps (Grafana + built-in JSON/ASCII/HTML) + Query/Fetch `QueryProfile` + slow-query ring + `tracing` Spans |
| **3A: 底座与演进架构** | **Slice 12** | **Vortex-Style Extensible Storage (`DType` / `kcol v2` Layout Tree) & Frontend-Agnostic Query IR** | Decoupled Arrow-compatible `DType` vs `Encoding` (100% `AttrValue` compatible); `kcol v2` composable lazy `Layout Tree` + adaptive compression + `min_reader_edition` + Late Materialization + block CRC; thin frontend-agnostic `Expr` / `LogicalPlan` / `ColumnBatch` (zero SQL parser bloat, `ORDER BY` + `SUM/AVG/MIN/MAX`, Kleene 3-valued `NULL`, `ReadSnapshot`, `Catalog/TableId`); structured error codes `KLM-xxxx` + `"Did you mean?"` hints + `open(":memory:")` DX |
| **3A: 底座与演进架构** | **Slice 13** | **Per-Query Resource Guardrails, ES-Style Circuit Breakers & System Introspection Virtual Tables (`__sys_*`)** | Pre-allocation Circuit Breakers (term expansion / regex DFA / `top_k` / fan-out / memory pre-check); per-query hard limits (`max_memory_per_query`, `max_rows_to_read`, `max_bytes_to_read`, `max_execution_ms`, `max_result_rows`); zero-overhead read-only `__sys_*` virtual tables (`__sys_segments`, `__sys_memory`, `__sys_slow_queries`, `__sys_usage`, `__sys_heatmap`) |
| **3A: 底座与演进架构** | **Slice 14** | **Lightweight Column Statistics (HLL NDV + MCV), Cost-Guided Physical Planner & `EXPLAIN [ANALYZE]`** | Per-column ~1 KiB HyperLogLog NDV + Top-K MCV in `kcol v2` footer; 3-stage Binder → Logical Rewriter → Cost-Guided Physical Planner (replaces hardcoded selectivity magic numbers); `EXPLAIN` & `EXPLAIN ANALYZE` execution tree with Est vs Act rows, operator timings & Range IO bills |
| **3A: 底座与演进架构** | **Slice 15** | **Immutable `ColumnId: u32` & Online Safe Schema Evolution (`RENAME` / `DROP+ADD`)** | Monotonic `ColumnId` assigned strictly at Manifest CAS / Compaction (WAL stays conflict-free by column name); capped promoted columns (`<= 256`) + `_overflow` dynamic column; epoch-pinned `name ↔ ColumnId` mapping preserves 100% Time Travel `as_of` accuracy across renames & drop-readd |
| **3B: 性能与 Agent 记忆** | **Slice 16** | **End-to-End 2C2G Streaming Compaction, `KRBQ` Filter Pruning & `warm`/`pin`/`multi_query`** | Full-engine streaming compaction over `MemoryManager` + rate-limited Multipart upload (`100k×768d` `VmHWM < 256 MiB`); `KRBQ` 80B/partition 512-bit Bloom + min/max ts summary lifts `1M` `1%` filtered Recall@10 to `>= 0.96` & cuts egress `>= 50%`; `warm_namespace`, `pin_namespace`, `multi_query` |
| **3B: 性能与 Agent 记忆** | **Slice 17** | **Agent Bi-Temporal Memory, Atomic `supersede`, Conditioned Bulk DML & ACT-R Decay** | `valid_from_ms`/`valid_until_ms`/`superseded_by` composable with `as_of` (true 2D Bi-Temporal); atomic `WalOp::Supersede` + `lineage()`; `delete_where`/`patch_where`; cognitive ACT-R decay (`0` extra OSS PUTs on read via bounded `AccessBuffer`) |
| **3B: 性能与 Agent 记忆** | **Slice 18** | **Zero-Daemon Embedded Graph Memory (`edges.kcol`) & Named Multi-Vector Spaces** | Optional `.kseg v2` columnar CSR `edges.kcol` (`KEDG v1`, `0 B` when unused) supporting bi-temporal 1–2 hop expansion + BM25/Vector/Graph Tri-Branch RRF; up to `8` heterogeneous `named_vectors` (`FixedSizeList<F32, D>`) with independent HTTP `Range` cold fetch |
| **3B: 性能与 Agent 记忆** | **Slice 19** | **10M-Scale Cold Search: Tantivy `Hotcache` (`KSPL v2`), 2-Level `KRBQ v2`/`AVX-512` & Chunked AEAD BYOK (`KENC v1`)** | Quickwit-style `tantivy-split-v2` cold BM25 (`< 5%` `ft.idx` download, `< 2%` at `1M`, exact score parity); 2-level hierarchical `KRBQ v2` (`nlist <= 16,384`, `< 512 KiB` header at `10M`) + multi-thread Pass 2 (`~40s` `1M` build) + `AVX-512 VPOPCNTDQ`; `KENC v1` 64 KiB block AEAD preserves HTTP `Range` |
| **3C: 运维与回归堡垒** | **Slice 20** | **Zero-Daemon Diagnostic & Ops CLI (`crates/kallima-cli`)** | Single static binary directly targeting `local/oss/s3/cos` with HBase `hbck2`-style `--dry-run` safety previews, `inspect`, `fsck`, `compact`, `sweep-orphans`, `snapshots`, `restore`, `query --profile`, `explain`, `heatmap`, `slow-queries` |
| **3C: 运维与回归堡垒** | **Slice 21** | **ClickHouse-Style Declarative Regression Fortress, SQLancer/OOM Fuzz, Failpoints, Golden Matrix & Public Benchmarks** | `tests/regression/` (150+ `.ktest`/`.reference` differential matrix in CI); SQLancer logical-tautology fuzzing + per-allocation OOM injection; deterministic `Failpoint` chaos suite; `tests/fixtures/golden/` permanent backward-compat matrix; reproducible `Cohere-1M` & `LoCoMo` public competitive benchmarks |

> **Explicitly Deferred (P1 — On Demand)**: `cluster_by` configurable segment sort/clustering key (with secondary PK lookup & multi-segment `HeapMerge`), automated Release Pipeline (PyPI/crates.io), Nightly/Dispatch Heavy Regression Pipeline, optional query frontends (lightweight SQL / custom DSL / DataFusion `TableProvider`).
> **Explicitly Out of Scope (Non-Goals for Phase 3)**: Multi-step OCC transactions across operations, out-of-core spillable query Sort/HashAgg, distributed Raft/Etcd/2PL lock manager, multi-table distributed JOINs, embedded stored-procedure VMs.

---

## Phase 3A: Industrial-Grade Kernel Foundation & Evolvable Core (Slices 11–15)

### Slice 11: Kernel Runtime Foundation, Non-Functional Resilience & Latency Heatmaps

#### 11.1 Container-Aware Auto-Tuning (`config.rs`, `runtime/env.rs`)
- Add `EngineConfig::auto_detect()` (inspired by **DuckDB**):
  - Inspects Linux `cgroup v2` (`/sys/fs/cgroup/memory.max`, `cpu.max`) and `cgroup v1` fallbacks before `/proc/meminfo` & `available_parallelism()`, preventing Docker/K8s OOMKills when container RAM `<` host RAM!
  - Automatically derives safe `memory_budget_bytes` (~`70%` of effective limit, clamped `>= 128 MiB`), `query_cpu_threads`, `bg_cpu_threads`, `max_hot_namespaces`, and `max_bg_bytes_per_sec` (`2C2G` default stays strictly identical to current `AGENTS.md` red lines!).

#### 11.2 Unified Memory Manager (`runtime/memory.rs`)
- **`MemoryManager`** enforces a single global budget across 5 `MemoryPoolKind` consumers:
  1. `DeltaOverlay` (graduated soft threshold at `75%` wakes background compaction + gentle write pacing; hard threshold at `100%` applies sync backpressure/rejection — **HBase/RocksDB** anti-cliff pattern!)
  2. `HotReaders` (open `HotNamespace` & `SnapshotHandle` readers; evictable via callback skipping pinned namespaces)
  3. `BlockAndPartitionCache` (in-memory `KRBQ` partitions & `Hotcache` blocks; **Segmented Probation/Protected LRU** resistant to sequential scan pollution; `bypass_cache = true` forced on compaction, `fsck`, and full scans!)
  4. `CompactionSpill` (streaming builders & merge buffers)
  5. `InflightIo` (bounded in-flight HTTP GET/Range/PUT payload buffers)
- **RAII `MemoryReservation`**: `try_reserve(pool, bytes)` runs the cooperative eviction ladder (`BlockAndPartitionCache` → unpinned `HotReaders` → `KallimaError::ResourceExhausted`), guarantees atomic release on `Drop`, and supports fault-injection hooks for Slice 21 OOM testing.
- **High-Priority Metadata Tier & Block-Level Disk LRU** (inspired by **RocksDB** & **ES Searchable Snapshots**):
  - Local Disk Cache transitions from whole-namespace/whole-segment deletion to **file/block-level LRU** (individual `partitions/p_*.bin` & `ft_blocks/b_*.bin` evicted independently on `2 GiB` NVMe cache without wiping `3.5 GiB` segments!).
  - Small metadata artifacts (`kseg_v2_footer.json`, `vec_header.bin`, `ft_hotcache.bin`, `docs.kcol` ZoneMaps) sit in a dedicated **High-Priority Metadata Tier** protected from eviction by large data partition blobs.

#### 11.3 Unified IO Scheduler v2 (`storage/io_scheduler.rs`)
- **4-Tier Priority Queue**: `P0 Critical` (WAL put / Manifest CAS) > `P1 ForegroundQuery` (cold Range / hydration) > `P2 Prewarm` > `P3 Background` (Compaction / GC / orphan sweep).
- **In-Flight Byte Budget + Background Token-Bucket Bandwidth Limiter**: `io.max_inflight_bytes` (`64 MiB` 2C2G default) + `io.max_bg_bytes_per_sec` (`32 MiB/s` 2C2G default, `0` = unlimited) so large `.kseg` uploads never saturate NIC bandwidth or degrade foreground RTT.
- **Range-Level Single-Flight Dedup**: Coalesces concurrent identical `(object_key, Range<u64>)` reads (e.g., 16 cold queries hitting the same `KRBQ` partition) into 1 upstream object-store GET.
- **Cancellation & Optional Hedged Reads**: Honors `ExecutionContext::cancel_token`; optional `io.hedged_read_delay_ms` (`0` default) issues at most 1 hedged replica for small `< 256 KiB` `P1` Range GETs within a `<= 5%` budget.
- **Compaction Jitter**: Maintenance scheduler applies bounded jitter to prevent multi-namespace compaction storms.

#### 11.4 Unified Thread & CPU/IO Isolation (`runtime/executor.rs`)
- **`RuntimeExecutor`** strictly isolates IO from CPU (enforced by `scripts/check_invariants.py` banning ad-hoc `tokio::spawn` / `std::thread::spawn` in core):
  - **IO Pool**: Tokio async runtime (object-store HTTP, timers, Single-Flight & Group Commit coordination).
  - **Query CPU Pool**: Bounded fixed threads (`min(cpus, 2)` on 2C2G) + bounded queue (`256`) executing FastScan SIMD, BM25, `kcol` filters, reranking, and RRF.
  - **Background CPU Pool**: Isolated low-priority threads (`compaction.threads`, default `1`) executing K-Means++, index builds, zstd, CRC32, encryption — **0 queuing impact on Query CPU Pool**.
- **`ExecutionContext` & Per-`2048`-Row Cooperative `Interrupt()`**: Carries `trace_id`, `deadline_ms`, `cancel_token`, and optional `QueryProfileCollector`; every tight scan/scoring/compaction loop polls cancellation every `2,048` items (`< 1 ms` abort latency).

#### 11.5 Full-Stack Observability, Latency Heatmaps & Query/Fetch `QueryProfile` (`observability/`)
- **Zero-Dependency `LogHistogram` & 60-Slot Rolling Heatmap (`heatmap.rs`)**:
  - Lock-free 64-bucket logarithmic microsecond histogram (`10 µs .. 60 s`, `512 B` per metric) for `query_e2e_us{tier}`, `storage_op_us{op, prio}`, `queue_wait_us{kind}`, `query_phase_us`, `fetch_phase_us`, and per-stage timers.
  - Emits standard Prometheus `_bucket`/`_sum`/`_count` for **Grafana Heatmap**, PLUS an in-process 60-slot rolling ring exported via `engine.latency_heatmap(metric)` as **JSON / ANSI ASCII / standalone HTML interactive heatmap**.
- **ES-Style Query/Fetch Split `QueryProfile` (`QueryRequest::profile: bool`) & Slow-Query Ring**:
  - Separates **Query Phase** (`manifest_us`, `wal_replay_us`, `filter_us`, `bm25_us`, `vec_coarse_us`, `vec_part_io_us`, `vec_fastscan_us`, `rrf_decay_us`) from **Fetch Phase** (`rerank_io_us`, `rerank_cpu_us`, `doc_hydrate_us`, `snippet_us`), plus `io_queue_wait_us`, `cpu_queue_wait_us`, pruning counts, and downloaded bytes.
  - Bounded slow-query ring (`64` entries) captures queries exceeding `slow_query_threshold_ms` (`engine.slow_queries()`).
- **Structured `tracing` Spans**: Lightweight `tracing::info_span!` / `debug_span!` across Layer 1–4 carrying `trace_id`, `ns`, `op`, `tier`, `epoch`, `bytes` (directly compatible with OpenTelemetry / Jaeger / `tracing-chrome` Perfetto waterfalls).

#### 11.6 Slice 11 Verification Harness
- `crates/kallima-core/tests/runtime_foundation_and_observability.rs`: cgroup parser unit tests, `MemoryManager` eviction & RAII zero-leak, scan-resistant cache non-pollution under cold scan, block-level disk LRU vs metadata pinning, CPU/IO pool isolation + Range dedup + `< 5 ms` cooperative cancellation, `QueryProfile` Query/Fetch split + Prometheus `_bucket` monotonicity + rolling heatmap export, and Python SDK bindings.

---

### Slice 12: Vortex-Style Extensible Storage (`DType` / `kcol v2` Layout Tree) & Frontend-Agnostic Query IR

#### 12.1 Decoupled Logical `DType` vs Physical `Encoding` (`dtype.rs`)
- Arrow-C-ABI-compatible logical type tree: `Null`, `Bool`, `Int(I8|I16|I32|I64)`, `UInt(U8|U16|U32|U64)`, `Float(F16|F32|F64)`, `Decimal { precision, scale }`, `Utf8`, `Binary`, `Date32`, `Timestamp { unit, tz }`, `List<T>`, `FixedSizeList<T, D>` (vectors!), `Struct(fields)`, `Extension { id, storage, metadata }`.
- Bidirectional lossless bridge with existing `AttrValue` (100% compatibility with legacy docs, WALs, JSON, and Python dicts).
- Forward-compatible `TableId { catalog: Option<String>, namespace: String }` (`"ns"` == `(None, "ns")`, zero storage key change).

#### 12.2 Vortex-Inspired Composable `Layout Tree` (`kcol v2`, `storage/layout/`)
- Self-describing, extensible **`KCOL v2`** (100% backward-compatible with `KCOL v1`):
  - Composable lazy layouts registered in `LayoutRegistry` & `EncodingRegistry`: `StructLayout`, `ChunkedLayout` (4k–8k row chunks for multi-MiB HTTP Range scans), `ZoneMapLayout` (per-chunk `min`/`max`/`null_count`), `DictLayout`, `InvertedBitmapLayout`, `FlatLayout` (`Plain`, `BitPacked`, `DeltaBitPacked`, `Zstd`, `Raw`).
  - **Adaptive Sampling Write Strategy** (Vortex/BtrBlocks): 1% chunk sampling selects optimal encoding automatically.
  - **Vortex `min_reader_edition`**: Footer records exact encoding/layout IDs actually present.
  - **Late Materialization + Block Verify-on-Read**: Predicates evaluate over `ZoneMapLayout` + compressed filter columns → produce `SelectionVector` (`u32` row IDs) → materialize only surviving/Top-K payload chunks via `IoScheduler v2` with per-chunk CRC32 check.

#### 12.3 Thin Frontend-Agnostic Query IR (`Expr`, `LogicalPlan`, `ColumnBatch`, `plan/`)
- **Zero external SQL parser bloat**: Pure-Rust `Expr` AST (`Column`, `Literal`, `Binary`, `Unary`, `InList`, `StringOp`, `ListOp`, `Cast`) + `LogicalPlan` (`Scan`, `VectorSearch`, `FullTextSearch`, `GraphExpand`, `HybridFuse`, `Sort`, `Aggregate`, `Project`, `Limit`) + cache-friendly `2,048`-row vectorized `ColumnBatch` (with `SelectionVector` & DuckDB-style 16B inline short strings).
- Existing `Filter` & `QueryRequest` compile directly to `Expr` + `LogicalPlan`; any future SQL parser, custom search DSL, or DataFusion `TableProvider` simply emits the same `LogicalPlan` with **zero Layer 1–3 refactoring**!
- **Strict SQL-Grade Data Semantics**:
  - Kleene **Three-Valued Logic** (`TRUE / FALSE / UNKNOWN` for `NULL`, ensuring `NOT (NULL == 1)` is `UNKNOWN`, never `TRUE`!).
  - Deterministic tie-breaking (`doc_id` fallback), canonical `NaN` / `NULLS LAST` ordering, checked arithmetic (no silent integer overflow), single type-coercion truth table across DeltaOverlay / `kcol v2` / Python.
  - **`ReadSnapshot` First-Class Consistency**: Multi-branch hybrid queries & multi-page cursor `scan` bind to one immutable `ReadSnapshot(epoch, wal_seq)` (reusing Slice 9 snapshot infrastructure).
  - Unlocks native `scan(..., order_by=...)` and `aggregate(..., metrics=[Count, Sum, Avg, Min, Max])`.

#### 12.4 Ergonomic DX & Actionable Error Taxonomy (`error.rs`)
- Stable machine-readable error codes (`KLM-1xxx` InvalidArg/Schema, `KLM-2xxx` OCC/Conflict, `KLM-3xxx` Quota/CircuitBreaker, `KLM-4xxx` Storage/IO, `KLM-5xxx` Corruption), `err.is_retriable()`, `trace_id`, and **DuckDB-style `"Did you mean '...'?"` suggestions** on misspelled column/engine/snapshot names.
- Zero-config `kallima.open(":memory:")` in Python SDK & `KallimaEngine::open_in_memory()` in Rust for 3-second onboarding.

#### 12.5 Slice 12 Verification Harness
- `crates/kallima-core/tests/vortex_layout_and_query_ir.rs`: extended `DType` roundtrip (`Decimal`/`Date32`/`Timestamp`/`Binary`/`Struct`), `KCOL v1 -> v2` backward compat, `ZoneMapLayout` chunk pruning + Late Materialization Range savings, block CRC tamper rejection, Kleene 3-valued `NULL` truth table, `ReadSnapshot` consistent cursor pagination under concurrent writes, `ORDER BY` + `SUM/AVG/MIN/MAX` oracle parity, error-code & `"Did you mean?"` tests, plus Python SDK bindings.

---

### Slice 13: Per-Query Resource Guardrails, ES-Style Circuit Breakers & System Introspection Virtual Tables (`__sys_*`)

#### 13.1 Pre-Allocation Circuit Breakers & Query Guardrails (`governance.rs`, `runtime/guardrails.rs`)
- **ES-Style Pre-Allocation Circuit Breakers** (checked *before* heap allocation):
  - Rejects pathological inputs cleanly with `KLM-3010 CircuitBreakerTripped`: oversized `top_k` (`> max_top_k`), excessive fuzzy/prefix term expansion (`> max_expanded_terms`), oversized regex DFA (`> 1 MiB`), excessive `multi_query` fan-out, or estimated working-set memory exceeding remaining `MemoryManager` headroom.
- **Per-Query Resource Guardrails** (`QueryGuardrails` on `EngineConfig` with per-request override via `ExecutionContext`):
  - `max_memory_per_query`, `max_rows_to_read`, `max_bytes_to_read`, `max_execution_ms`, `max_result_rows`.
  - Checked cooperatively at every `2,048`-row batch boundary and every `IoScheduler` Range return — prevents any runaway analytical query from starving concurrent online traffic.

#### 13.2 Read-Only System Introspection Virtual Tables (`__sys_*`, `plan/sys_tables.rs`)
- Modeled after **ClickHouse `system.*` / DuckDB `duckdb_*()`**: exposes internal engine telemetry as standard `ColumnBatch` virtual tables queryable via the Slice 12 `LogicalPlan` / `Expr` / Arrow C Stream (and `kallima-cli` / DuckDB SQL):
  - `__sys_namespaces` (hot/warm/pinned state, epoch, live docs, segments, delta bytes)
  - `__sys_segments` (per-segment engine IDs, `kcol` edition, size, del_gen, tombstones, local cache state)
  - `__sys_memory_pools` (per-pool current/peak bytes, evictions, rejections)
  - `__sys_slow_queries` (recent slow-query profiles with Query/Fetch timings & Range bytes)
  - `__sys_usage` (per-namespace QPS, OSS egress, quota utilization)
  - `__sys_heatmap` (rolling 60-slot latency histogram buckets)

#### 13.3 Slice 13 Verification Harness
- `crates/kallima-core/tests/guardrails_and_sys_tables.rs`: verifies every Circuit Breaker & guardrail limit aborts cleanly without panic or memory leak, verifies `__sys_*` virtual tables support filtering, `ORDER BY`, `aggregate`, and zero-copy Arrow/Polars/DuckDB export from Python SDK.

---

### Slice 14: Lightweight Column Statistics (HLL NDV + MCV), Cost-Guided Physical Planner & `EXPLAIN [ANALYZE]`

#### 14.1 Column Statistics in `kcol v2` Footer (`storage/layout/stats.rs`)
- During `kcol v2` segment build, compute compact per-column statistics stored in the footer (zero extra RTT — rides inside the existing footer fetch!):
  - **10-bit HyperLogLog (`1 KiB` register array, `~3%` relative error)** for approximate distinct count (`ndv`).
  - **Top-16 Most Common Values (MCV)** + frequencies + `null_fraction` + `total_rows`.
- Aggregated across segments in O(segments) using HLL register-wise `max` (mergeable across tiered LSM segments!).

#### 14.2 3-Stage Query Pipeline (`plan/{binder,optimizer,planner}.rs`)
1. **Binder**: resolves column names (emitting `"Did you mean?"` on typo), validates types against optional `NamespaceSchema`, inserts casts & default-value projections.
2. **Logical Optimizer**: constant folding, predicate pushdown, projection pruning, `IN`-list sorting/dedup, dead-branch elimination (`AND false → Empty`).
3. **Cost-Guided Physical Planner**: replaces hardcoded magic thresholds (`<= 256`, `<= 512`) with cardinality/selectivity estimation from `ZoneMap` + Bitmap exact counts + HLL NDV/MCV:
   - Ultra-low estimated selectivity → `ScalarIndex → DirectRowRange` (skips all vector partitions);
   - Medium selectivity → `PartitionBloomPrunedVectorScan`;
   - High selectivity → `VectorFastScan → LateMaterializedPostFilter`;
   - Multi-predicate `AND` ordered by lowest estimated selectivity & cheapest evaluation cost first.

#### 14.3 `EXPLAIN` & `EXPLAIN ANALYZE` (`engine.rs`, `kallima-py`)
- `engine.explain(ns, req, analyze: bool) -> Result<ExplainReport>`:
  - `analyze = false`: returns formatted logical + chosen physical plan tree with estimated rows, estimated selectivity, and chosen index/strategy (0 data IO).
  - `analyze = true`: executes the plan with `QueryProfile` attached and renders side-by-side **Est Rows vs Act Rows**, per-operator µs timing, Query/Fetch split, partitions pruned, and Range bytes downloaded.

#### 14.4 Slice 14 Verification Harness
- `crates/kallima-core/tests/stats_planner_and_explain.rs`: HLL NDV merge accuracy (`<= 6%` error on `50k` synthetic distributions), MCV selectivity accuracy, verifies planner chooses optimal physical operators across `0.1% / 5% / 80%` selectivities, verifies `EXPLAIN` & `EXPLAIN ANALYZE` deterministic tree output and Python `db.explain(...)` bindings.

---

### Slice 15: Immutable `ColumnId: u32` & Online Safe Schema Evolution (`RENAME` / `DROP+ADD`)

#### 15.1 Conflict-Free `ColumnId` Architecture (Zero Risk for Schemaless Multi-Writer WAL!)
- **Hard Rule — WAL Never Allocates IDs**: `KWAL` records always store human-readable column names, preserving 100% lock-free multi-writer compatibility with zero central coordinator.
- **`Manifest` Column Registry (`Manifest.column_catalog`)**:
  - Maintains `next_column_id: u32` and `columns: BTreeMap<String, ColumnEntry { id: u32, dtype: DType, dropped: bool, ... }>` serialized safely via `Manifest epoch` CAS (on explicit schema DDL `rename_column` / `drop_column` / `add_column` or during Compaction!).
  - **Dynamic Key Explosion Guard**: Only schema-declared columns + up to `max_promoted_columns = 256` frequent schemaless columns receive dedicated `ColumnId`s; unbounded long-tail ad-hoc keys automatically pack into reserved `_overflow` (`ColumnId = 0`) dynamic storage.
- **`kcol v2` Physical Binding & Time Travel Safety**:
  - `kcol v2` columns tag their physical `column_id: u32` alongside legacy name fallback (pre-Slice-15 `.kseg` files transparently resolve by name!).
  - Historical `as_of(old_epoch)` queries always read using the **historical Manifest's** `name ↔ ColumnId` table — `RENAME COLUMN a TO b` or `DROP COLUMN score (I64)` followed by `ADD COLUMN score (Utf8)` NEVER misreads stale bytes from older segments!

#### 15.2 Slice 15 Verification Harness
- `crates/kallima-core/tests/column_id_and_schema_evolution.rs`: tests `RENAME COLUMN`, `DROP` + re-`ADD` same column name with a DIFFERENT `DType` across multi-segment LSM + Cold Restart + `as_of` Time Travel (old epoch sees old name/type, latest epoch sees clean new type with zero bleed-through!), concurrent schemaless WAL writers creating the same new column without ID conflict, and `> 256` dynamic keys routing cleanly to `_overflow`, plus Python SDK bindings.

---

## Phase 3B: Million/Ten-Million-Scale Cold Search & Agent Memory Moat (Slices 16–19)

### Slice 16: End-to-End 2C2G Streaming Compaction, `KRBQ` Filter Pruning & `warm`/`pin`/`multi_query`
- **End-to-End Streaming Compaction (`compact/mod.rs`, `storage/kseg.rs`, `storage/mod.rs`)**:
  - Separates metadata merge from vector payloads (`VectorSource::{None, SegmentSlot, Inline}`), reserving working buffers via Slice 11 `MemoryPoolKind::CompactionSpill`.
  - Streams `write_docs_vec_bin_streaming` (`256 KiB` buffer) → `vec_backend.build_streaming` → `pack_kseg_from_staged_files` (`64 KiB` buffer) → `StorageClient::put_create_file` (`> 8 MiB` via bandwidth-limited `IoScheduler v2` `put_multipart`, with automatic `abort()` on error; atomicity gated by Manifest `PutMode::Create` CAS).
  - **Exit Metric**: End-to-end `KallimaEngine` `100k × 768d` `compact_full` stays **`< 256 MiB` `VmHWM`**!
- **Per-Partition Filter Summary (`KRBQ` Flag `1 << 3`)**:
  - Adds fixed `80 B`/partition `KrbqPartitionSummary` (`512-bit` 2-hash Split-Block Bloom over `(field, discrete_value)` + `[min_created_at_ms, max_created_at_ms]`) inside `vec_header.bin` (`80 KiB` for `nlist = 1000`, 0 extra RTT!).
  - Zero-false-negative pruning drops 0-match partitions *before* `fetch_partitions_batch` issues HTTP `Range` GETs, and tunes filtered wave probing so **`1M × 768d` `1%` filtered Recall@10 rises from `0.830` to `>= 0.96–0.99`** while cutting filtered egress by **50%–90%**.
- **Prewarm, Pinning & Multi-Namespace Fan-Out**:
  - `engine.warm_namespace(ns, WarmMode::{MetadataOnly, VectorCoarse, Full})` (`P2 Prewarm` IO + Single-Flight).
  - `engine.pin_namespace(ns)` / `unpin_namespace(ns)` (capped by `max_pinned_namespaces = 8`, exempt from Hot eviction).
  - `engine.multi_query(MultiQueryRequest)` bounded parallel fan-out (`<= 16`) with weighted RRF merge & per-ns cache telemetry + Python bindings.
- **Verification**: `crates/kallima-core/tests/streaming_compact_and_fanout.rs` + `kallima-bench --profile 1m` (`1%` filtered Recall@10 `>= 0.96`).

### Slice 17: Agent Bi-Temporal Memory, Atomic `supersede`, Conditioned Bulk DML & ACT-R Decay
- **Bi-Temporal Validity (`valid_from_ms`, `valid_until_ms`, `superseded_by`)**: `#[serde(default)]` fields stored as optional `kcol v2` zoned timestamp columns (`0 B` when unused); `ValidityScope::{Current, AtMs(i64), All}` composes with Slice 9 `as_of` for true 2D Bi-Temporal queries.
- **Atomic `WalOp::Supersede` & `lineage()`**: Single-WAL atomic invalidation of `old_id` (preserving vector for historical `AtMs` recall) + insertion of `new_doc`, honoring `WriteCondition` OCC + optional `idempotency_key` deduplication.
- **Conditioned Bulk DML (`delete_where`, `patch_where`)**: Evaluates Slice 12 `Expr` over `ReadSnapshot` (bounded by `limit <= 50_000`) and commits chunked WAL mutations atomically.
- **ACT-R Access-Reinforced Decay**:
  $$H_{\text{eff}} = H \cdot \left(1 + \beta \ln(1 + \text{access\_count})\right) \cdot \left(1 + \gamma \cdot \max(0, \text{importance})\right)$$
  Optional `QueryRequest::record_access` uses a bounded in-memory `AccessBuffer` (`4,096` entries/Hot ns, **0 OSS PUTs on read**), flushed opportunistically on write/compaction.
- **Verification**: `crates/kallima-core/tests/bitemporal_dml_and_memory.rs` + Python bindings.

### Slice 18: Zero-Daemon Embedded Graph Memory (`edges.kcol`) & Named Multi-Vector Spaces
- **Embedded Columnar CSR Graph (`edges.kcol`, `KEDG v1`)**:
  - `EdgeRecord { id, src, rel, dst, doc_id, weight, valid_from_ms, valid_until_ms }`, `WalOp::UpsertEdges`/`DeleteEdges` accounted in `MemoryPoolKind::DeltaOverlay`.
  - Optional `.kseg v2` Range-addressable entry (`0 B` when unused): sorted entity dict + Forward/Reverse CSR + typed edge columns.
  - `GraphQueryOptions`: bi-temporal 1–2 hop expansion (`max_expanded_docs <= 256`) fused into **Tri-Branch Score-Calibrated RRF** (`BM25 + Vector + Graph`).
- **Named Multi-Vector Spaces (`Document.named_vectors`)**:
  - Up to `8` heterogeneous `FixedSizeList<F32, D>` vector spaces per namespace (`vec.{name}.idx` + `docs_vec.{name}.bin`), independently Range-addressable (querying `"title"` downloads **0 bytes** of `"body"`!) + `QueryRequest::multi_vectors` weighted RRF fusion.
- **Verification**: `crates/kallima-core/tests/graph_memory_and_multivector.rs` + Python bindings.

### Slice 19: 10M-Scale Cold Search — Tantivy `Hotcache` (`KSPL v2`), 2-Level `KRBQ v2`/`AVX-512` & Chunked AEAD BYOK (`KENC v1`)
- **Quickwit-Style `tantivy-split-v2` (`KSPL v2` `Hotcache`)**:
  - Stores inner Tantivy files `Raw` inside `.kseg v2` (`ft.idx > 2 MiB`) + build-time-recorded zstd `Hotcache` (`1%–3%`) + 32B `KSP2` trailer.
  - `LazyTantivyHandle` + `RangeCachedDirectory` (64 KiB block cache in `BlockAndPartitionCache` + `IoScheduler v2` dedup) serves cold BM25 by downloading **`< 5%` (`< 2%` at 1M)** of `ft.idx` with exact BM25 score parity.
- **2-Level Hierarchical `KRBQ v2` + Multi-Thread Pass 2 + `AVX-512 VPOPCNTDQ`**:
  - Auto-activates at `num_vecs > 500_000`: scales `nlist` up to `16,384` via L1 super-centroids (`<= 128`, `< 512 KiB` header even at `10M × 768d`) → 1 coalesced Range GET for L2 sub-centroids → leaf partitions.
  - Multi-thread Pass 2 on `ComputeExecutor` Background Pool (`budget.threads > 1`) cuts `1M × 768d` build to **`~35–45 s`** with byte-identical output vs `threads = 1`.
  - Runtime x86_64 `AVX-512 VPOPCNTDQ` (`_mm512_popcnt_epi64`) in `simd::rabitq1_dot_u64` + local partition split/merge helper.
- **Range-Compatible Client-Side Envelope Encryption (`KENC v1`, `storage/crypto.rs`)**:
  - 64 KiB authenticated AES-256-GCM block framing with `(ns_id, obj_rel_key, block_idx, is_final)` AAD — O(1) range-to-block translation **preserves 100% of `.kseg v2` HTTP `Range` cold search** and supports instant per-tenant crypto-shredding via `KeyProvider`.
- **Verification**: `crates/kallima-core/tests/hotcache_hierarchical_and_crypto.rs` + `kallima-bench` `1M` multi-thread & `tantivy-split-v2` runs.

---

## Phase 3C: Zero-Daemon Ops CLI & ClickHouse-Style Regression Fortress (Slices 20–21)

### Slice 20: Zero-Daemon Diagnostic & Ops CLI (`crates/kallima-cli`)
- Single static binary `kallima` linking `kallima-core` directly (zero daemon), supporting `--uri local://... | oss://... | s3://... | cos://...` or `--config`:
  - **Safe Inspection & HBase `hbck2`-Style `--dry-run` Repair**: `kallima inspect <ns>`, `kallima fsck <ns> [--deep] [--repair --dry-run]`, `kallima sweep-orphans <ns|--all> [--dry-run]`.
  - **Maintenance & Time Travel**: `kallima compact <ns> [--full] [--dry-run]`, `kallima snapshots list|create|delete <ns>`, `kallima restore <ns> --tag|--epoch [--dry-run]`.
  - **Live Performance X-Ray**: `kallima query <ns> ... --profile`, `kallima explain <ns> ... [--analyze]`, `kallima heatmap <ns> [--html report.html]`, `kallima slow-queries`, `kallima sys <table_name>` (queries `__sys_*` virtual tables directly!), `kallima prometheus`.
- **Verification**: `crates/kallima-cli/tests/cli_e2e.rs` verifying read-only safety, `--dry-run` zero-mutation guarantee, JSON output stability, and exit codes.

### Slice 21: ClickHouse-Style Declarative Regression Fortress, SQLancer/OOM Fuzz, Failpoints, Golden Matrix & Public Benchmarks

#### 21.1 Declarative Data-Driven Regression Suite (`tests/regression/`)
- Modeled after **ClickHouse `tests/queries/0_stateless/`** + SQLite `sqllogictest`:
  - `tests/regression/0_fast/` (`150+` curated cases, `< 60s` total on **every PR** in `.github/workflows/ci.yml`);
  - `tests/regression/1_matrix/` (full multi-engine × multi-cache-tier differential matrix);
  - `tests/regression/2_chaos/` (deterministic failpoint & OOM-injection suites).
- Zero-boilerplate `.ktest` + `.reference` format supporting `@matrix`, `@clock`, `@upsert`, `@patch`, `@supersede`, `@edges`, `@compact`, `@cold_restart`, `@snapshot`, `@failpoint`, `@assert_egress_pct`, `@expect_error KLM-...`, and `KALLIMA_UPDATE_GOLDEN=1`.
- **Bug-to-Regression Iron Rule**: Every future bug fix adds a numbered `NNNNN_desc.ktest` + `.reference` permanently locked in CI.

#### 21.2 DuckDB/SQLancer Logical-Tautology Fuzzing & Per-Allocation OOM Injection
- **SQLancer-Style Property Fuzzer**: Generates random schemas, NULLs, types, and predicates verifying mathematical invariants across Hot Delta / Compacted Cold Range / ZoneMap & Bloom pruning ON vs OFF:
  - `count(P) + count(NOT P) + count(P IS NULL) == count(*)`
  - `query(P AND Q) ⊆ query(P)`
  - `pruned_result == unpruned_brute_force_result` (0 false negatives!)
- **Per-Allocation OOM Injection**: Deterministically triggers `MemoryManager` rejection at the N-th reservation across write, query, and compaction paths — asserting **0 panics, 0 corrupt files, 0 leaked FDs, and 0 leaked `MemoryReservation` bytes**!

#### 21.3 Deterministic Failpoints (`storage/fault_inject.rs`) & Golden Binary Compatibility Matrix (`tests/fixtures/golden/`)
- Compile-gated (`#[cfg(any(test, feature = "failpoints"))]`) deterministic crash/fault injection at WAL put, multipart `.kseg` upload, `.del` put, Manifest CAS, GC delete, cache atomic rename, 429/503 storms, slow-tail latency spikes, 1-bit silent corruption, and `ENOSPC`.
- Permanent committed historical binary fixtures (`kseg_v1`, `kseg_v2_kcol_v1`, `kseg_v2_kcol_v2`, `manifest_v1..v4`, `krbq_v1`, `krbq_v2`, `kspl_v1`, `kspl_v2`, `kenc_v1`) verified on every PR for lossless read + zero-downtime upgrade.

#### 21.4 Public Standard Dataset Competitive Benchmarks
- Reproducible scripts evaluating Kallima on industry-standard public datasets:
  - **Vector Scale & Cold Range**: `Cohere-1M (768d)` / `DBpedia-1M (1536d)` (latency, Recall@10, `1%` filtered Recall@10, build RSS, cold Range egress vs LanceDB Embedded / Qdrant / USearch).
  - **Agent Memory Quality**: `LoCoMo` / `LongMemEval` (verifying Bi-Temporal + Graph 1–2 hop + Hybrid RRF accuracy vs Mem0 / Graphiti).

---

## Execution Governance

1. **Zero-Rewrite Discipline**: Every slice obeys the 5-layer boundary in [AGENTS.md](../AGENTS.md) and passes `scripts/check_invariants.py`, `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `pytest -v python/tests`.
2. **One Slice = One Vertical Delivery**: Rust core + deterministic harness tests + Python SDK bindings + docs sync (`ARCHITECTURE.md` / `BENCHMARKS.md` / `README.md`) reviewed and merged cleanly before starting the next slice.
