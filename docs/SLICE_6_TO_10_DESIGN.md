# Kallima Phase 2 Kernel Deepening Design Specification (Slices 6–10)

> **Status**: Official Architecture & Implementation Contract (aligned with [AGENTS.md](../AGENTS.md) and [ARCHITECTURE.md](../ARCHITECTURE.md) §11.2)
> **Goal**: Elevate Kallima to world-leading depth in the **Embedded, Object-Storage-Native Serverless Hybrid Search & Agent Memory** niche across 5 clean, independently verifiable vertical slices.
> **Hard Invariants (apply to EVERY slice)**:
> 1. **Pure Embedded 5-Layer Architecture**: Zero daemon, zero Raft/Etcd, zero third-party index/storage types leaked outside their designated layer (`Layer 0..4`).
> 2. **2C2G First**: `CARGO_BUILD_JOBS=2`, `Peak RSS < 512 MiB`, `compaction.concurrency = 1`, zero resident RAM/tasks/FDs for dormant namespaces (`Scale-to-Zero`).
> 3. **Zero `.unwrap()` / `.expect()`** in non-test code under `crates/kallima-core/src`.
> 4. **100% Backward Compatibility**: All new `Manifest`, `SegmentMeta`, `QueryRequest`, and `EngineConfig` fields MUST carry `#[serde(default)]` and cleanly read historical v1/v2 artifacts.
> 5. **Harness First**: Every slice must ship with deterministic unit tests (using `ManualClock`, never `thread::sleep` for time logic), fault/chaos tests, Python SDK bindings + `pytest` tests, and zero warnings under `cargo test --workspace`.

---

## Slice 6: Autonomous Maintenance Scheduler + Layer 1 Async IO Scheduler

### 6.1 Problem & Goals
Currently:
- Compaction and `sweep_orphans` are triggered manually (or via synchronous write backpressure); there is no event-driven autonomous background maintenance for dirty active namespaces.
- Layer 1 [`StorageClient`](../crates/kallima-core/src/storage/mod.rs) executes `get` / `get_range` / `put` directly with no foreground/background priority isolation, no cross-segment parallel `Range` fan-out, and no transient cloud error retry.
- Dropping [`KallimaEngine`](../crates/kallima-core/src/engine.rs) relies on `Weak` polling for the idle reaper rather than explicit cooperative `shutdown()`.

### 6.2 Layer 1: Async IO Scheduler (`crates/kallima-core/src/storage/io_scheduler.rs`)

Add `IoConfig` to [`EngineConfig`](../crates/kallima-core/src/config.rs) (`#[serde(default)]`):
```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IoConfig {
    /// Max concurrent foreground read/metadata calls (default: 16).
    #[serde(default = "default_fg_io_concurrency")]
    pub max_foreground_concurrency: usize,
    /// Max concurrent background compaction/GC IO calls (default: 2 on 2C2G).
    #[serde(default = "default_bg_io_concurrency")]
    pub max_background_concurrency: usize,
    /// Max concurrent `get_range` requests fanned out across LSM segments (default: 4).
    #[serde(default = "default_max_parallel_ranges")]
    pub max_parallel_ranges: usize,
    /// Gap threshold in bytes for coalescing adjacent `.kseg v2` Range entries (default: 8 KiB).
    #[serde(default = "default_range_coalesce_gap_bytes")]
    pub range_coalesce_gap_bytes: u64,
    /// Max retries for transient 429/500/503/network errors (default: 3; 0 disables).
    #[serde(default = "default_io_max_retries")]
    pub max_retries: usize,
    /// Initial retry backoff in milliseconds (exponential with jitter, default: 25 ms).
    #[serde(default = "default_io_retry_base_ms")]
    pub retry_base_ms: u64,
}
```

Key design contracts:
1. **`IoPriority` enum**: `Foreground` (queries, WAL writes, cold hydration) vs `Background` (compaction uploads, GC deletes, orphan listing).
2. **`IoScheduler` struct** embedded inside [`StorageClient`](../crates/kallima-core/src/storage/mod.rs):
   - Separate `tokio::sync::Semaphore` pools for `Foreground` and `Background` so heavy background `.kseg` uploads or GC deletes **never starve foreground query P99**.
   - **Idempotent Retry Wrapper (`execute_with_retry`)**: Retries ONLY transient storage errors (`429`, `500`, `502`, `503`, `504`, `timeout`, `connection reset`, `broken pipe`). **NEVER** swallows or misclassifies `AlreadyExists` / `PreconditionFailed` / `NotFound` / `409` / `412` — preserving exact `PutMode::Create` OCC semantics!
   - **Coalesced Multi-Range & Cross-Segment Fan-Out**:
     - Expose `StorageClient::get_ranges_coalesced(&self, path, ranges, priority)` and propagate `io.range_coalesce_gap_bytes` + `io.max_parallel_ranges` into [`NamespaceCacheManager`](../crates/kallima-core/src/cache/mod.rs) so hydrating a multi-segment LSM namespace fetches segments concurrently via `futures::stream::iter(...).buffer_unordered(max_parallel_ranges)`.
   - **Observability**: Add `retries: u64` and `bg_io_ops: u64` to `StorageMetrics` (with `#[serde(default)]`).
   - **Test fault injection hook**: Add `StorageClient::with_transient_failures(n)` (or `#[cfg(test)]` / public test helper) to deterministically simulate `N` transient `503` errors and verify retry recovery without touching `AlreadyExists`.

### 6.3 Layer 4: Autonomous Maintenance Scheduler (`crates/kallima-core/src/compact/scheduler.rs`)

Add `SchedulerConfig` to [`EngineConfig`](../crates/kallima-core/src/config.rs) (`#[serde(default)]`):
```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Enable event-driven background auto-compaction for dirty active namespaces (default: false
    /// in `EngineConfig::default()` to keep deterministic unit tests surprise-free, or opt-in
    /// via `auto_compact = true` / `EngineConfig::production_defaults()`).
    #[serde(default)]
    pub auto_compact: bool,
    /// Minimum interval between scheduler ticks in ms (default: 500 ms).
    #[serde(default = "default_scheduler_tick_ms")]
    pub tick_interval_ms: u64,
    /// Enable budgeted background orphan sweep over locally touched namespaces (default: false).
    #[serde(default)]
    pub auto_orphan_sweep: bool,
    /// Minimum interval between orphan sweeps of the same namespace in secs (default: 3600).
    #[serde(default = "default_orphan_sweep_interval_secs")]
    pub orphan_sweep_interval_secs: u64,
    /// Hard cap on `LIST` calls per minute spent by background orphan sweeper (default: 30).
    #[serde(default = "default_max_orphan_list_per_min")]
    pub max_orphan_list_per_min: u32,
    /// Tombstone ratio triggering proactive major compaction (default: 0.25).
    #[serde(default = "default_tombstone_trigger_ratio")]
    pub tombstone_trigger_ratio: f64,
}
```
> **Note on default `auto_compact`**: Keep `auto_compact: false` in `SchedulerConfig::default()` so existing deterministic tests (which explicitly assert exact WAL counts / manifest epochs before calling `compact()`) remain 100% deterministic, while exposing clean config knobs (`auto_compact=True`, `auto_orphan_sweep=True`) in Rust & Python!

Key design contracts:
1. **Event-Driven Dirty Set (ZERO Dormant Scanning)**:
   - Maintain a bounded `Mutex<HashMap<String, DirtyNsState>>` (hard-capped at `max_tracked = 4096` entries; dormant namespaces NEVER enter or stay once clean).
   - Updated in $O(1)$ on `upsert`/`patch`/`delete`/`hydrate`: tracks `uncompacted_wals`, `uncompacted_bytes`, `segment_count`, `tombstone_ratio`, `backoff_until_ms`, `consecutive_failures`.
2. **Urgency Scoring**:
   $$\text{urgency}(ns) = \frac{\text{wal\_count}}{T_{\text{wal}}} + \frac{\text{wal\_bytes}}{T_{\text{bytes}}} + \max\left(0, \frac{\text{seg\_count} - T_{\text{max\_seg}} + 1}{1}\right) + \frac{\text{tombstone\_ratio}}{T_{\text{tomb}}}$$
   - Pick the highest-urgency eligible namespace with `urgency >= 1.0`, run `compactor.compact_namespace(&ns)` under `IoPriority::Background`.
   - On `PreconditionFailed` / `ConflictExhausted` (another process compacted it first): **surrender cleanly** and clear dirty flag — zero wasted retries!
   - On `NamespaceDeleted` / `NamespaceNotFound`: evict from dirty set immediately.
   - On transient error: exponential backoff (`2^failures * tick_interval_ms`, capped at `60s`).
3. **Budgeted Orphan Sweeper**:
   - Tracks a bounded LRU ring of locally touched namespaces + per-minute `LIST` token budget (`max_orphan_list_per_min`). Never issues unbounded bucket-wide scans.
4. **Cooperative Graceful Shutdown (`KallimaEngine::shutdown(&self)`)**:
   - Add `tokio::sync::watch::Sender<bool>` shutdown signal wired into:
     - Idle reaper task,
     - Maintenance scheduler task,
     - Ephemeral group-commit flushers (flush remaining queued items before exit).
   - `KallimaEngine::shutdown().await` cancels background loops and awaits in-flight compaction completion cleanly (idempotent if called multiple times).
   - Expose `db.close()` + Python context manager (`__enter__` / `__exit__` and `__aenter__` / `__aexit__`) in [`python/kallima/__init__.py`](../python/kallima/__init__.py).
   - Add scheduler stats (`auto_compactions_triggered`, `auto_orphan_sweeps`, `io_retries`) to `EngineMetrics`.

### 6.4 Slice 6 Verification Harness
- New test file `crates/kallima-core/tests/scheduler_and_io.rs`:
  1. `test_io_scheduler_transient_retry_and_occ_preservation`: inject 2 transient errors -> succeeds with `metrics.storage.retries >= 2`; inject `AlreadyExists` -> returns `AlreadyExists` immediately with `0` retries.
  2. `test_io_scheduler_priority_isolation_and_parallel_range`: 4-segment LSM cold hydration fetches ranges concurrently (`max_parallel_ranges = 4`) while background permits are saturated without blocking foreground reads.
  3. `test_autonomous_scheduler_urgency_auto_compaction_and_graceful_shutdown`: enable `auto_compact = true`, write past threshold, observe automatic background compaction + dirty queue drain + clean `shutdown()` with zero leaked tasks and zero dormant scanning.
  4. `test_autonomous_orphan_sweeper_respects_list_budget`: verify `max_orphan_list_per_min` strictly caps `LIST` calls and reclaims simulated orphan segments.
- Python test in `python/tests/test_dataframe_and_primitives.py`: `with kallima.open(..., auto_compact=True) as db:` auto-compacts and shuts down cleanly.

---

## Slice 7: Advanced Bilingual Full-Text Search & Extended Filter DSL

### 7.1 Problem & Goals
Currently:
- `QueryRequest.text` is a flat `Option<String>` running basic OR-bag-of-words BM25 over `doc.text` using `tokenize_bilingual` (CJK unigrams+bigrams).
- No phrase matching (`"exact phrase"~slop`), no fuzzy typo tolerance (`Levenshtein <= 2`), no multi-field weighted BM25 (e.g. `title^3.0`), no highlighted snippets, and no dictionary-based Chinese word segmentation (Jieba).
- `Filter` lacks `Exists` / `IsNull`, `Prefix`, and `Regex` — even though `docs.kcol` already stores sorted string dictionaries and validity bitmaps!

### 7.2 Layer 0 Extensions (`crates/kallima-core/src/types.rs`)

1. **Extended `Filter` variants** (with single-source-of-truth evaluation in `Filter::matches_attrs`):
   ```rust
   Exists { field: String },
   IsNull { field: String },
   Prefix { field: String, prefix: String },
   Regex { field: String, pattern: String },
   ```
   - `Exists`: `attrs.contains_key(field)`
   - `IsNull`: `!attrs.contains_key(field)`
   - `Prefix`: `AttrValue::String(s) => s.starts_with(prefix)` or `AttrValue::StringList(v) => v.iter().any(|x| x.starts_with(prefix))`
   - `Regex`: compiled via lightweight `regex::Regex` (cached or validated; invalid regex returns `KallimaError::InvalidArgument`), matches `String` or any element of `StringList`.
2. **Structured Full-Text Options** (`FullTextOptions` attached to `QueryRequest` with `#[serde(default)]`, 100% compatible with existing `text: Option<String>`):
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
   #[serde(rename_all = "snake_case")]
   pub enum TextMatchMode {
       #[default]
       Standard,
       Phrase { #[serde(default)] slop: u32 },
       Prefix,
       Fuzzy { #[serde(default = "default_fuzziness")] distance: u8 },
   }

   #[derive(Debug, Clone, Default, Serialize, Deserialize)]
   pub struct FullTextOptions {
       #[serde(default)]
       pub mode: TextMatchMode,
       /// Optional per-attribute BM25 boosts (e.g. {"title": 3.0, "summary": 1.5}).
       /// `doc.text` has implicit weight `1.0` unless overridden via `"text"`.
       #[serde(default)]
       pub field_boosts: BTreeMap<String, f32>,
       /// Return highlighted match snippet (`<em>...</em>`) in `ScoredDoc.snippet`.
       #[serde(default)]
       pub include_snippets: bool,
       #[serde(default = "default_snippet_max_chars")]
       pub snippet_max_chars: usize,
   }
   ```
   - Add `#[serde(default)] pub fulltext_options: FullTextOptions` to `QueryRequest`, and `#[serde(default, skip_serializing_if = "Option::is_none")] pub snippet: Option<String>` to `ScoredDoc`.
3. **Pluggable Tokenizer Registry**:
   - Add `TokenizerId` (`"bilingual-bigram-v1"` default; `"jieba-v1"` behind optional Cargo feature `tokenizer-jieba` backed by `OnceLock<jieba_rs::Jieba>` global singleton — **0 B per dormant namespace**; `"en-stem-v1"` lightweight ASCII Porter/suffix stemmer).
   - Record `#[serde(default = "default_tokenizer_id")] pub tokenizer_id: String` in `SegmentMeta` (`kseg.rs`) and `EngineConfig::default_tokenizer`, enabling zero-downtime tokenizer migration via Compaction!

### 7.3 Layer 1 `docs.kcol` Filter Acceleration (`crates/kallima-core/src/storage/kcol.rs`)
- `Exists { field }` / `IsNull { field }`: O(1) directly from column's existing presence/null validity bitset (or full-zero/full-one if column absent in segment).
- `Prefix { field, prefix }`: $O(\log D)$ binary search (`partition_point`) over `docs.kcol`'s **sorted string dictionary** to find `[lo, hi)` matching `prefix`, then bitwise OR their inverted bitmaps!
- `Regex { field, pattern }`: evaluate compiled regex once per unique dictionary entry (`D` entries instead of `N` rows), then bitwise OR matching bitmaps!

### 7.4 Layer 2 Full-Text SPI & Backends (`crates/kallima-core/src/index/`)
- Extend [`FullTextReader`](../crates/kallima-core/src/index/spi.rs#L101-L117) with a backward-compatible default method:
  ```rust
  fn search_bm25_with_options(
      &self,
      query: &str,
      options: &FullTextOptions,
      filter: Option<&Filter>,
      now_ms: i64,
      top_k: usize,
  ) -> Result<Vec<TextHit>> {
      let _ = options;
      self.search_bm25(query, filter, now_ms, top_k)
  }
  ```
- In [`tantivy_backend.rs`](../crates/kallima-core/src/index/fulltext/tantivy_backend.rs):
  - Index `text` with positions (`IndexRecordOption::WithFreqsAndPositions`) so `PhraseQuery` (with `slop`) works natively.
  - Index string attributes in a lightweight `attr_text` or field-tagged term stream (`__f_<field>\0<token>`) so multi-field boosted BM25 (`BoostQuery`) works with zero schema explosion across dynamic Agent attributes!
  - Implement `TextMatchMode::Phrase`, `Prefix` (`TermSetQuery`/prefix expansion), and `Fuzzy` (`FuzzyTermQuery` with `distance.min(2)` and `transposition_cost_one = true`).
- In [`cache/delta.rs`](../crates/kallima-core/src/cache/delta.rs):
  - Implement exact parity for `Phrase` (positional window `<= slop`), `Prefix`, `Fuzzy` (Damerau-Levenshtein `<= 2`), and `field_boosts` so Hot uncompacted WAL docs and compacted segments behave identically!
- **Snippet Generator** (`Layer 4 query/snippet.rs`):
  - Pure UTF-8 char-boundary-safe highlighter over matched query tokens/phrases returning `<= snippet_max_chars` fragment wrapped in `<em>...</em>` (works uniformly for both `DeltaOverlay` and `docs.kcol` docs).

### 7.5 Slice 7 Verification Harness
- New test file `crates/kallima-core/tests/advanced_fulltext_and_filters.rs`:
  - Parity matrix across `DeltaOverlay` vs compacted `tantivy-split-v1` + `docs.kcol` for: Phrase+slop, Prefix, Fuzzy typo recovery (`"kalima"` -> `"kallima"`), multi-field `title^3.0` ranking override, UTF-8 Chinese+English snippets, `Exists`/`IsNull`/`Prefix`/`Regex` filters (plus invalid regex error check), and optional `tokenizer-jieba` feature test.
- Extend `stateful_oracle.rs` random walk to include `Exists`, `IsNull`, `Prefix`, `Regex` filters!
- Expose `fulltext_mode`, `field_boosts`, `include_snippets`, `$exists`, `$prefix`, `$regex` in Python SDK + `pytest`.

---

## Slice 8: Multi-Tenant Metering, Quotas, `fsck` Verification & Embedded Observability

### 8.1 Problem & Goals
Serverless multi-tenant deployments need:
1. Per-namespace storage/document/QPS/egress caps enforced in $O(1)$ without adding RAM for 100k dormant namespaces;
2. Per-namespace usage accounting (`read_units`, `write_units`, `storage_bytes`, `oss_egress_bytes`) with bounded memory;
3. Offline/online integrity checker (`verify_namespace` / `fsck`) for corruption diagnosis;
4. Standard structured `tracing` + embedded Prometheus text exporter (zero HTTP daemon).

### 8.2 Layer 0/1/4 Data Model (`crates/kallima-core/src/governance.rs`)

1. **Error Variant** in [`error.rs`](../crates/kallima-core/src/error.rs):
   ```rust
   #[error("quota exceeded for namespace '{namespace}' ({resource}): current={current}, limit={limit}")]
   QuotaExceeded {
       namespace: String,
       resource: &'static str,
       current: u64,
       limit: u64,
   },
   ```
2. **Per-Namespace Quota** stored optionally in [`Manifest`](../crates/kallima-core/src/storage/manifest.rs#L53-L73) (`#[serde(default, skip_serializing_if = "Option::is_none")] pub quota: Option<NamespaceQuota>`) + global fallback in `EngineConfig::default_quota`:
   ```rust
   #[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
   pub struct NamespaceQuota {
       pub max_docs: Option<u64>,
       pub max_storage_bytes: Option<u64>,
       pub max_wal_pending_bytes: Option<u64>,
       pub max_qps: Option<u32>,
       pub max_egress_bytes_per_min: Option<u64>,
   }
   ```
   - `KallimaEngine::set_namespace_quota(ns, Option<NamespaceQuota>)` commits via Manifest CAS (creating epoch 0 if namespace is new).
   - Enforced on `upsert` (`max_docs`, `max_storage_bytes`, `max_wal_pending_bytes`), and on `query`/`scan`/`aggregate`/`get` (`max_qps`, `max_egress_bytes_per_min` via lightweight sliding 1-sec / 60-sec window counters only for currently active namespaces).
3. **Bounded `UsageLedger` + `UsageSink`**:
   - Tracks at most `max_tracked_namespaces` (default `4096`) recently active namespaces in a lock-free/sharded LRU map; on eviction or explicit `drain_usage_events()`, emits `NamespaceUsageSnapshot { namespace, read_queries, write_ops, rows_scanned, storage_bytes, oss_egress_bytes, hot_hits, warm_hits, cold_hits }`.
   - Exposes `KallimaEngine::namespace_usage(ns)` and `KallimaEngine::all_active_usage()`.
   - Also thread `namespace_id` context into `StorageClient` downloads so `oss_egress_bytes` is accurately attributed per namespace!
4. **Integrity Checker (`KallimaEngine::verify_namespace(ns, VerifyOptions) -> VerifyReport`)**:
   - Checks:
     - Manifest epoch monotonicity & valid JSON deserialization,
     - `Setsum` presence & WAL sequence continuity (`wal_seq > compacted_wal_seq`),
     - Every referenced `.kseg` exists, passes `.kseg v2` Trailer + Footer CRC32 + entry CRC32 (when `verify_checksums = true`),
     - Every referenced `.del` bitmap (`del_gen > 0`) exists, passes `KDEL` CRC32, and has `max_row_id < seg.doc_count`,
     - Lists unreferenced orphan objects (dry-run report without deleting).
   - Returns structured `VerifyReport { healthy: bool, manifest_epoch, checked_segments, checked_wals, checked_del_bitmaps, orphan_objects, issues: Vec<VerifyIssue> }`.
5. **Embedded Prometheus Exporter (`KallimaEngine::render_prometheus_text(&self) -> String`)**:
   - Pure Rust formatting (zero extra crates, zero HTTP server!) emitting standard `# HELP` / `# TYPE` exposition lines for cache tiers, RSS/delta heap, storage GET/Range/PUT/egress/retry counters, compaction stats, group commit, and quota rejections.

### 8.3 Slice 8 Verification Harness
- New test file `crates/kallima-core/tests/governance_and_fsck.rs`:
  1. `test_per_namespace_quotas_docs_storage_qps_and_egress`: verifies each quota rejects with typed `KallimaError::QuotaExceeded`, persists across cold restarts via Manifest, and imposes 0 RAM on dormant namespaces.
  2. `test_usage_ledger_tracks_per_ns_egress_and_bounded_lru`: verifies exact per-namespace `oss_egress_bytes` attribution on `.kseg v2` Range downloads + bounded eviction.
  3. `test_verify_namespace_detects_corrupt_kseg_del_and_orphans`: corrupts a `.kseg` byte / `.del` byte / injects orphan -> `verify_namespace` reports exact `VerifyIssue` variants with `healthy == false`.
  4. `test_prometheus_text_format_validity`: verifies metric names, HELP/TYPE headers, and monotonicity after ops.
- Python SDK bindings: `db.set_quota`, `db.namespace_usage`, `db.verify_namespace`, `db.prometheus_metrics()`, `QuotaExceededError`.

---

## Slice 9: Time Travel (`as_of`), Named Snapshots, Zero-Rebuild Restore, Conditional OCC & Optional Schema

### 9.1 Problem & Goals
Because Kallima already persists immutable numbered manifests (`manifests/{epoch:012}.json`), `.kseg`, and `.del` files, adding Agent memory "Time Machine" + safe rollback + optimistic document CAS + optional zero-rewrite schema evolution is exceptionally clean and high-value.

### 9.2 Manifest v3 Extensions (`crates/kallima-core/src/storage/manifest.rs`, 100% v1/v2 Compatible)

Add optional `#[serde(default)]` fields to `Manifest`:
```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedSnapshot {
    pub name: String,
    pub epoch: u64,
    pub created_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaMode {
    #[default]
    Flexible,
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldType { Bool, I64, F64, String, StringList }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub field_type: FieldType,
    #[serde(default = "default_true")]
    pub nullable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<AttrValue>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NamespaceSchema {
    #[serde(default)]
    pub mode: SchemaMode,
    #[serde(default)]
    pub fields: BTreeMap<String, FieldSpec>,
}
```
On `Manifest`:
- `#[serde(default, skip_serializing_if = "Option::is_none")] pub retention_ms: Option<i64>`
- `#[serde(default)] pub pinned_snapshots: BTreeMap<String, PinnedSnapshot>`
- `#[serde(default, skip_serializing_if = "Option::is_none")] pub schema: Option<NamespaceSchema>`

### 9.3 Time Travel, Pinning & GC Reachability Safety
1. **Retention-Aware Deferred GC (`compact/mod.rs`)**:
   - When queuing superseded `.kseg`/`.del`/old `manifests/*.json` into `pending_gc`, compute `effective_grace_ms = max(cfg.gc_grace_period_secs * 1000, manifest.retention_ms.unwrap_or(0))`.
   - **Reachability Proof Union**: Before physically deleting any `pending_gc` object OR sweeping orphans in `sweep_namespace_orphans`, compute the union of all segment/del/manifest keys referenced by:
     - the current latest `Manifest`, AND
     - every non-expired `pinned_snapshots` epoch's `Manifest`!
     Never delete an object reachable from any live pinned snapshot!
2. **Snapshot APIs on `KallimaEngine`**:
   - `pin_snapshot(ns, name, ttl_secs: Option<u64>) -> Result<PinnedSnapshot>`
   - `unpin_snapshot(ns, name) -> Result<bool>`
   - `list_snapshots(ns) -> Result<Vec<SnapshotInfo>>` (lists retained historical epochs + pinned tags)
   - `restore_namespace(ns, target: SnapshotRef) -> Result<Manifest>`: **O(1) zero-rebuild Git-revert semantics** — commits a NEW `epoch + 1` Manifest copying `target`'s `segments`, `vector_dim`, `schema`, and advancing `compacted_wal_seq` past current WALs (so stale post-target WALs are ignored cleanly while history remains intact!).
3. **Read-Only `as_of` Queries**:
   - Add `pub enum SnapshotRef { Epoch(u64), TimestampMs(i64), Tag(String) }`.
   - Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub as_of: Option<SnapshotRef>` to `QueryRequest`, `ScanRequest`, `AggregateRequest`, and `get_at(ns, ids, as_of, ...)`.
   - Implemented via a small bounded read-only snapshot handle cache (`max_snapshot_handles = 16`, keyed by `(ns, epoch)`) in `NamespaceCacheManager` so historical queries never pollute or evict the live Hot `DeltaOverlay`!

### 9.4 Fine-Grained Conditional Write OCC & Optional Schema Enforcement
1. **`WriteCondition`** (optional parameter via `upsert_if` / `patch_if` / `delete_if`):
   ```rust
   #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
   #[serde(tag = "type", rename_all = "snake_case")]
   pub enum WriteCondition {
       None,
       IfManifestEpochEq { epoch: u64 },
       IfDocUpdatedAtEq { id: String, expected_updated_at_ms: Option<i64> },
   }
   ```
   - Evaluated inside the per-namespace serialized write critical section AFTER syncing latest remote WAL/Manifest; fails atomically with `KallimaError::PreconditionFailed` if violated (enabling lock-free CAS updates between concurrent Agents!).
2. **Zero-Rewrite Schema Evolution**:
   - `set_namespace_schema(ns, schema: NamespaceSchema)`: validates compatibility (disallows destructive narrowing in `Strict` mode), commits via Manifest CAS.
   - On write: if `schema.mode == Strict`, rejects unknown fields or mismatched `FieldType` (allowing safe `I64 -> F64` widening coercion) and fills `default_value` when absent.
   - On read (`query`/`get`/`scan`): applies `default_value` for fields added after older segments were built — zero segment rewrite!

### 9.5 Slice 9 Verification Harness
- New test file `crates/kallima-core/tests/time_travel_and_schema.rs`:
  1. `test_time_travel_epochs_tags_and_gc_protection`: multi-epoch writes + compactions + `pin_snapshot("v1")` + further mutations + aggressive GC (`gc_grace_period_secs = 0`) -> verifies `"v1"` segments are NOT deleted, `as_of(Tag("v1"))` and `as_of(TimestampMs(...))` return exact historical docs/scores/counts, and after `unpin_snapshot` GC reclaims them.
  2. `test_zero_rebuild_restore_namespace_and_continued_writes`: restores to epoch 1, confirms new epoch `N+1` has exact epoch-1 state, and new upserts after restore work cleanly without replaying discarded pre-restore WALs.
  3. `test_conditional_occ_doc_version_and_strict_schema_evolution`: concurrent Agents racing `patch_if(IfDocUpdatedAtEq)` -> exactly 1 wins, 1 gets `PreconditionFailed`; strict schema rejects wrong types, accepts `I64 -> F64` widening, and serves `default_value` on legacy segments without rewriting them.
- Python SDK bindings + `pytest`: `pin_snapshot`, `unpin_snapshot`, `list_snapshots`, `restore`, `as_of=`, `set_schema`, `patch(..., if_updated_at_ms=...)`.

---

## Slice 10: Million-Scale `ivf-rabitq-v1` (FastScan SIMD) + Partition-Level HTTP `Range` Cold Search + 2C2G Out-of-Core Streaming Build

### 10.1 Problem & World-Leading Differentiation
With Slices 1–9, Kallima dominates `100k` small-to-medium tenants (`1k–100k` docs/ns). To also lead on **single large namespaces (`500k–10M × 1024d` vectors, `2–40 GiB` raw `docs_vec.bin`)** on a 2C2G host and cloud OSS/S3:
- Downloading a full `4 GiB` `docs_vec.bin` or `1 GiB` `vec.idx` on cold wakeup is unacceptable.
- Classic IVF-PQ suffers from slow codebook training and codebook drift on L0 LSM segments.
- **IVF-RaBitQ (4-bit FastScan + 1-bit mode)** + **Partition-Addressable `.kseg v2` Range Fetch** + **Random-Row `docs_vec.bin` Range Rerank** solves all three simultaneously!

### 10.2 Layer 0 SIMD Kernels (`crates/kallima-core/src/simd.rs`)
Add zero-dependency runtime-dispatched kernels (with exact scalar parity tested across all lengths & unaligned offsets):
1. **Fast Walsh-Hadamard Transform (`fwht_rotate_f32`)**:
   - Deterministic power-of-2 padded ($D_{\text{pad}} = \text{next\_power\_of\_two}(D)$) randomized Hadamard transform: `sign_flip(seed, x) -> FWHT(x) / sqrt(D_pad)` (2 rounds with deterministic SplitMix64 `±1` diagonal signs).
   - $O(D \log D)$ compute, **0 bytes of rotation matrix storage**, exact orthogonality ($\|Rx\|_2 = \|x\|_2$, $\langle Rx, Ry \rangle = \langle x, y \rangle$)!
2. **RaBitQ 4-bit FastScan LUT Kernel (`rabitq4_lut_scan_block16`)**:
   - Packs 16 consecutive vectors' 4-bit codes in transposed nibble layout (4 dims per 16-byte group -> 16-entry `u8` LUT per group).
   - **x86_64 AVX2**: `_mm256_shuffle_epi8` (`vpshufb`) evaluates 16 vectors simultaneously per instruction!
   - **aarch64 NEON**: `vqtbl1q_u8` evaluates 16 vectors simultaneously!
   - **Scalar fallback**: bit-exact match verified by unit tests.
3. **RaBitQ 1-bit Bitwise Inner Product (`rabitq1_dot_u64`)**:
   - `popcnt` / `u64::count_ones` over packed bit-planes (`128 B` per `1024d` vector — **32× compression**).

### 10.3 Layer 2 Vector Backend (`crates/kallima-core/src/index/vector/ivf_rabitq.rs`)

Register engine ID **`"ivf-rabitq-v1"`** (defaulting to 4-bit RaBitQ FastScan for optimal `Recall@10 >= 0.98` before rerank and `0.995–1.000` after sparse rerank; optional config for 1-bit 32× ultra-compact mode).

**Self-Describing Partition-Addressable Binary Layout (`KRBQ` v1)**:
```text
+----------------------------------------------------------------------+
| Header (64B): Magic="KRBQ" | ver=1 | bits(4|1) | metric | dim |      |
|               padded_dim | num_vecs | nlist | seed_lo | seed_hi |    |
|               centroids_off | dir_off | partitions_off | flags       |
+----------------------------------------------------------------------+
| Coarse Centroids Table: nlist × dim (f16 or sq8 quantized, ~1 MiB    |
|   for nlist=1024, dim=1024) + rotated centroid norms                 |
+----------------------------------------------------------------------+
| Partition Directory: nlist × { offset: u64, byte_len: u32, count: u32}|
|   (only 16 KiB for nlist=1024 — fetched together with Header+Centroids|
|    in ONE bounded HTTP Range GET!)                                   |
+----------------------------------------------------------------------+
| Partition 0: [doc_idx: u32 * count]                                  |
|              [per-vec rescale factors: (f_add: f32, f_rescale: f32,  |
|               f_error: f32) * count]                                 |
|              [FastScan 16-vector transposed packed 4-bit codes]      |
| Partition 1: ...                                                     |
| ...                                                                  |
| Partition (nlist-1): ...                                             |
+----------------------------------------------------------------------+
```
> **Crucial detail**: Store `doc_idx: u32` (row index into `docs.kcol` & `docs_vec.bin`) instead of repeating variable-length string `doc_id`s inside `vec.idx` (plus an optional compact `doc_id` fallback table when opened standalone in `VectorBackend` unit tests), slashing `vec.idx` size and enabling **O(1) direct byte-offset lookup into `docs_vec.bin`**!

### 10.4 Partition-Level HTTP `Range` Cold Vector Query & Random-Row `docs_vec.bin` Rerank (`.kseg v2` + Layer 3)

For large `.kseg v2` segments (when `vec.idx` uses `EntryEncoding::Raw` for `"ivf-rabitq-v1"` and `docs_vec.bin` is stored `EntryEncoding::Raw` when `size > 2 MiB` so individual float rows are byte-addressable!):
1. **Lazy Partition Fetching**:
   - On cold vector query against a large `ivf-rabitq-v1` segment (e.g. `> 2 MiB`), Layer 3 (`cache/mod.rs`) does **NOT** download the entire `vec.idx` or `docs_vec.bin`!
   - Step 1: 1 Range GET fetches `KRBQ` Header + Coarse Centroids + Partition Directory (~0.2–1.2 MiB) and caches it locally in `vec_header.bin`.
   - Step 2: Rotate query via `fwht_rotate_f32`, select top `nprobe` partitions (auto-scaled by filter selectivity, falling back to direct `docs_vec.bin` row Range fetch if filter allow-set `<= 256` docs!).
   - Step 3: Check local partition cache (`partitions/p_{id:05}.bin`); fetch ONLY missing partitions via `StorageClient::get_ranges_coalesced` in parallel!
   - Step 4: Score candidates via AVX2/NEON `rabitq4_lut_scan_block16` using RaBitQ's **error-bound pruning** (skip reranking candidates whose upper bound `< current k-th exact score`!).
   - Step 5: For surviving top candidates (typically `2 * top_k` to `4 * top_k`, e.g. `20–40` rows), fetch ONLY their exact `f32` vectors via coalesced bounded Range GETs over `docs_vec.bin` (`header + slots[row_id]` -> `row_bytes[slot * dim * 4]`) — downloading **`~160 KiB` instead of `4 GiB`**!

### 10.5 2C2G Out-of-Core Streaming Build (`VectorBackend::build_streaming`)
Extend [`VectorBackend`](../crates/kallima-core/src/index/spi.rs#L120-L133) with a backward-compatible default method:
```rust
fn build_streaming(
    &self,
    total_hint: usize,
    dim: usize,
    metric: DistanceMetric,
    output_path: &Path,
    budget: &BuildBudget,
    stream_factory: &dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + '_>>,
) -> Result<IndexArtifact>
```
For `ivf-rabitq-v1`:
- **Pass 1 (Reservoir Sampling)**: Sample `min(N, max(8192, nlist * 64))` vectors -> run SIMD K-Means++ in `< 64 MiB` RAM to obtain `nlist` centroids.
- **Pass 2 (External Spill)**: Stream every vector once -> find nearest centroid -> rotate residual via `fwht_rotate_f32` -> encode 4-bit/1-bit RaBitQ code + rescale/error factors -> append to per-partition spill buffers (`<= budget.writer_memory_bytes`, flushing to temp spill files on disk).
- **Pass 3 (Pack)**: Assemble final `KRBQ` file (Header + Centroids + Directory + FastScan-reordered Partitions) and delete temp spill files.
- **Peak RSS guarantee**: Building `500k–1M × 1024d` vectors stays comfortably under `256–350 MiB` on a 2C2G machine!

### 10.6 Slice 10 Verification Harness & Benchmark
- Unit tests in `crates/kallima-core/src/simd.rs`: `fwht_rotate_f32` orthogonality (`|<Rx,Ry> - <x,y>| < 1e-4`), `rabitq4_lut_scan_block16` AVX2/NEON == scalar exact equality across unaligned lengths & edge counts (`1, 7, 15, 16, 17, 33, 100`).
- New integration test `crates/kallima-core/tests/ivf_rabitq_and_partition_range.rs`:
  1. `test_ivf_rabitq_recall_and_error_bound_rerank_against_exact_oracle` (synthetic clustered `20k × 512d` + real Bailian `1,000 × 1024d` cached fixture -> verifies `Recall@10 >= 0.99` after sparse rerank!).
  2. `test_ivf_rabitq_partition_range_cold_query_downloads_under_15_percent`: builds a `10k × 512d` (`> 20 MiB` `docs_vec.bin`) segment, opens fresh cold engine, runs `rerank_exact=true` query -> asserts `bytes_downloaded < 0.15 * seg_size` (and `< 0.02 * seg_size` on `100k+`) while returning **bit-exact** `f32` scores matching brute-force Oracle!
  3. `test_ivf_rabitq_streaming_out_of_core_build_bounded_memory`: verifies streaming build matches in-memory build deterministically under strict `writer_memory_bytes = 8 MiB`.
- `kallima-bench` Suite 1B update: register `ivf-rabitq-v1` alongside `flat-sq8-v1` and `ivf-sq8-v1`, plus add `--profile large-100k` / `1m` benchmark option.
- Live Aliyun OSS `oss://kallima-sg` verification of partition-level Range cold query!

---

## Execution Protocol (Chief Architect + `qodercli` GLM-5.4 Worker Loop)

For each Slice `k` (`6 -> 7 -> 8 -> 9 -> 10`):
1. **Dispatch to `qodercli`** (`bailian/glm5.4-tp`) with the exact section from this document + `AGENTS.md` invariants.
2. **Chief Architect Review**:
   - Inspect `git diff --stat` and review all core/concurrency/unsafe/wire-format diffs line-by-line.
   - Verify zero non-test `.unwrap()`/`.expect()` in `crates/kallima-core/src`.
   - Independently execute `CARGO_BUILD_JOBS=2 cargo test --workspace`, rebuild wheel (`maturin build --release`), run `pytest -v`, and run live Aliyun OSS smoke/verification where applicable.
   - Fix or send back any architectural violations, edge-case bugs, or doc drift.
3. **Commit & Push** one clean, self-contained commit per slice before advancing to the next slice.
