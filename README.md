# Kallima

**Embedded, Object-Storage-Native Serverless Hybrid Search & Agent Memory Engine**

*Named after the dead-leaf butterfly genus **Kallima**: dormant namespaces fold their wings into object storage with zero resident memory, and wake up on demand in milliseconds.*

---

## Why Kallima?

- **Pure Embedded Engine (Zero Daemon)**: Modeled after **SlateDB** and **LanceDB Embedded** — link `kallima-core` directly into your Rust app or Python AI Agent runtime with zero database servers, Raft clusters, or coordinators to operate.
- **Scale-to-Zero Multi-Tenancy**: Built for 100k–1M+ isolated Agent / user namespaces where 99% are idle at any moment. Dormant namespaces consume **0 bytes of RAM** and **0 file descriptors**.
- **Object Storage as Primary Storage**: Zero-dependency Local FS or In-Memory mode for dev/tests; one-config switch to AWS S3 / Cloudflare R2 / MinIO / Aliyun OSS / Tencent COS. Local disk is purely an ephemeral LRU cache.
- **Lock-Free OCC, Group Commit, Tiered LSM & Autonomous Maintenance**:
  - Universal `PutMode::Create` (`If-None-Match: *` / `x-oss-forbid-overwrite`) WAL + heterogeneous **Group Commit** + per-namespace/global `DeltaOverlay` memory backpressure + numbered immutable Manifest CAS (`manifests/{epoch:012}.json`).
  - **Multi-Segment Tiered LSM + `KDEL` Deletion Bitmaps** (50×–750× lower write amplification) + `Setsum` verification + **Layer 1 priority-isolated async IO scheduler** (transient 429/5xx retry + Range coalescing) + **Layer 4 event-driven autonomous Compaction & budgeted orphan sweeper** (`shutdown()` graceful stop).
- **Advanced Bilingual Hybrid Search & Retrieval-Native `docs.kcol` + `.kseg v2`**:
  - Bilingual BM25 (**Phrase with slop, Prefix, Fuzzy Levenshtein, multi-field boosts, UTF-8 highlighted snippets**, pluggable tokenizers `bilingual-bigram-v1` / `en-stem-v1` / optional `jieba-v1`) + Vector Search + extended Filter DSL (`Eq/Ne/Gt/Gte/Lt/Lte/In/Contains/ContainsAny/ContainsAll/Exists/IsNull/Prefix/Regex`) + Score-Calibrated RRF + Exponential Half-Life Time-Decay + TTL Auto-Forgetting + Vector-Preserving `patch`.
  - Independently byte-addressable **`docs.kcol`** columnar store (dictionary + inverted Bitmap + 256-row ZoneMap) cuts cold `count`/`aggregate`/`scan`/`get`/BM25 object-storage egress by **98%–99.45%** via coalesced HTTP `Range` GETs.
- **Million-Scale `ivf-rabitq-v1` (4-bit FastScan SIMD + Partition-Level HTTP `Range` Cold Search)**:
  - Layer 0 runtime SIMD (`AVX2+FMA+F16C` / `NEON`) powers 2-round deterministic FWHT orthogonal rotation, 16-vector parallel `vpshufb`/`vqtbl1q_u8` 4-bit FastScan, and 32× 1-bit POPCNT (`ivf-rabitq-1bit-v1`).
  - **2C2G Out-of-Core Streaming Build (`build_streaming`)**: builds **`1,000,000 × 768d`** (`2.93 GiB` raw `f32`) in **`41.8 MiB` peak RSS (`VmHWM`)** under a `15 MiB` writer budget (`vec.idx = 532.1 MiB`).
  - **Partition-Level Cold `Range` + Error-Bound Exact `f32` Rerank**: on a `3.47 GiB` `1M × 768d` segment, cold query #1 downloads only **`31.20 MiB` (`0.90%`, saving `99.10%` egress)** in **`71.1 ms`**, pruning **`99.9%`** of candidates to reach **`Recall@10 = 1.0000`** (`max_f32_err = 1.79e-7`); local `mmap` P50/P99 is **`9.15 ms / 13.68 ms`**.
- **Enterprise Multi-Tenant Governance, Time Travel & Optional Schema**:
  - Manifest-persisted per-namespace **Quotas** (`max_docs`, `max_storage_bytes`, `max_wal_pending_bytes`, `max_qps`, `max_egress_bytes_per_min`), bounded LRU **`UsageLedger`** with exact per-namespace OSS egress attribution, **`verify_namespace` (`fsck`)**, and zero-daemon **Prometheus text export**.
  - **Time Travel (`as_of` Epoch / Timestamp / Tag)**, GC-protected **named snapshots**, O(1) zero-rebuild **`restore_namespace`**, zero-rebuild **`branch_namespace`**, document/manifest-level **conditional OCC (`WriteCondition`)**, and default-schemaless optional **`NamespaceSchema`** with zero-rewrite read-time defaults & safe `I64 -> F64` widening.
- **Strict 5-Layer Pluggable SPI & 2C2G-First**: Full-text (`FullTextBackend`) and vector (`VectorBackend`) engines sit behind clean traits and `EngineRegistry` (`tantivy-split-v1`, `sqlite-fts5-v1`, `flat-sq8-v1`, `flat-f16-v1`, `flat-f32-v1`, `ivf-sq8-v1`, `ivf-rabitq-v1`, `ivf-rabitq-1bit-v1`) so backends can be swapped with zero downtime.

---

## Python SDK Quickstart (In-Process, Zero Daemon)

Install directly from source via `pip` / `maturin` (compiles `kallima-core` into an in-process CPython wheel — no server to start):

```bash
CARGO_BUILD_JOBS=2 pip install .
```

```python
import kallima

# 1. Local directory (zero config) — or switch one URI to Aliyun OSS / AWS S3 / R2 / COS:
#    embedder = kallima.BailianEmbedder(model="text-embedding-v4", dimensions=1024, region="intl")
#    db = kallima.open("oss://your-bucket/prod", region="oss-ap-southeast-1", embedder=embedder)
db = kallima.open("./my_agent_memory", default_vector_engine="ivf-rabitq-v1")

# 2. Upsert Agent memories (if `embedder=` is set, `text` is embedded automatically!)
db.upsert(
    "agent_alice",
    [
        {
            "id": "mem_001",
            "text": "Alice orders oat milk cortado before the 9am standup 爱丽丝早上喝燕麦奶短笛咖啡",
            "vector": [0.12, -0.44, 0.89, 0.05],
            "attributes": {
                "category": "preference",
                "importance": 5,
                "verified": True,
                "tags": ["coffee", "morning", "routine"],
            },
            "ttl_secs": 30 * 86400,
        }
    ],
)

# 3. Vector-preserving partial patch + named snapshot & Time Travel
db.patch("agent_alice", [{"id": "mem_001", "set": {"importance": 10, "tags": ["coffee", "vip"]}}])
db.compact("agent_alice")
snap = db.create_snapshot("agent_alice", tag="v1-baseline")

# 4. Advanced Hybrid Search: Phrase/Fuzzy BM25 + Vector + Extended Filter DSL + Snippets + Time-Decay
hits = db.query(
    "agent_alice",
    text="燕麦奶咖啡",
    vector=[0.10, -0.40, 0.90, 0.04],
    filter={
        "category": {"$in": ["preference", "fact"]},
        "tags": {"$contains": "vip"},
        "importance": {"$gte": 4},
    },
    include_snippet=True,
    time_decay_half_life_secs=7 * 86400,
    top_k=5,
)
for h in hits:
    print(f"[{h.score:.4f}] {h.id}: {h.snippet or h.text} (tier={hits.cache_status}, {hits.took_ms:.2f}ms)")

# 5. Historical Time Travel query, zero-rebuild restore, quotas, fsck & Prometheus metrics
old_hits = db.query("agent_alice", text="燕麦奶咖啡", as_of={"tag": "v1-baseline"})
fsck = db.verify_namespace("agent_alice")
prom_text = db.prometheus_metrics()
db.close()
```

### Zero-Copy NumPy, Polars, PyArrow & DuckDB SQL Interchange (`__arrow_c_stream__`)

Because `kallima` runs **in-process** and implements the standard **Apache Arrow C Stream `PyCapsule` ABI (`__arrow_c_stream__`)** plus CPython's `Py_buffer` protocol (with zero Cargo dependency bloat), you can ingest and query DataFrames or run DuckDB SQL with zero Python float boxing:

```python
import duckdb, numpy as np, polars as pl

# Zero-copy Polars / PyArrow / Pandas DataFrame or 2D NumPy float32 matrix ingestion
db.upsert_df("analytics_ns", pl_df)
db.upsert_columns("analytics_ns", ids=["n1", "n2"], vectors=np.zeros((2, 4), dtype=np.float32))

# Export query hits or filtered namespace scans directly to Polars / PyArrow / Pandas
df = db.to_polars("agent_alice", filter={"verified": True}, columns=["category", "importance", "tags"])

# Or run ad-hoc DuckDB SQL directly over a pushed-down Kallima Arrow stream!
rel = db.scan_arrow("agent_alice", filter={"verified": True})
duckdb.sql("SELECT category, COUNT(*), AVG(importance) FROM rel GROUP BY 1").show()
```

Additional built-in primitives include `db.get(...)`, `db.count(...)`, `db.aggregate(..., group_by="tags", unwind_list=True)`, `db.scan(...)` keyset cursor pagination, `db.branch_namespace(src, dst)` / `db.restore_namespace(ns, tag=...)`, `db.set_namespace_quota(...)` / `db.namespace_usage(ns)`, `db.set_namespace_schema(...)`, `db.upsert(..., condition=...)` OCC, `db.sweep_orphans(ns)`, `asyncio` (`aupsert` / `aquery` / `apatch` / `aupsert_df`), and `OpenAIEmbedder` / `BailianEmbedder` (`max_budget_rmb` spend cap).

---

## Embedded Rust Quickstart

```rust
use std::collections::BTreeMap;
use kallima_core::{
    AttrValue, EngineConfig, Filter, KallimaEngine, QueryRequest, UpsertDoc,
};
use kallima_core::query::TimeDecayConfig;

#[tokio::main]
async fn main() -> kallima_core::Result<()> {
    let engine = KallimaEngine::open(EngineConfig::default())?;

    // 1. Upsert Agent memories (namespace is created implicitly via lock-free WAL)
    engine
        .upsert(
            "agent_alice",
            vec![UpsertDoc {
                id: "mem_001".into(),
                text: Some("User prefers Rust and deploys on Cloudflare R2 对象存储冷热分离".into()),
                vector: Some(vec![0.12, -0.44, 0.89, 0.05]),
                attributes: BTreeMap::from([
                    ("category".into(), AttrValue::String("preference".into())),
                    ("importance".into(), AttrValue::I64(5)),
                ]),
                ttl_secs: Some(30 * 86_400),
                created_at_ms: None,
            }],
        )
        .await?;

    // 2. Hybrid recall: BM25 + Vector + Scalar Pre-Filter + RRF + Time-Decay + TTL Gate
    let resp = engine
        .query(
            "agent_alice",
            QueryRequest {
                text: Some("Rust 冷热分离".into()),
                vector: Some(vec![0.10, -0.40, 0.90, 0.04]),
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "category".into(),
                    value: AttrValue::String("preference".into()),
                }),
                time_decay: Some(TimeDecayConfig {
                    half_life_secs: 7.0 * 86_400.0,
                    weight: 0.35,
                }),
                ..QueryRequest::default()
            },
        )
        .await?;

    println!("Hits: {} (tier: {:?}, {:.2} ms)", resp.results.len(), resp.cache_status, resp.took_ms);
    engine.shutdown().await?;
    Ok(())
}
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — 5-layer embedded architecture, Tiered LSM + `KDEL` deletion bitmaps, `docs.kcol` + `.kseg v2` Range cold search, `ivf-rabitq-v1` FastScan & streaming out-of-core build, Time Travel / Schema / Quotas, and zero-copy Arrow/Python SDK.
- [BENCHMARKS.md](BENCHMARKS.md) — 5-dimension evaluation metrics, Suite 1 (`lite` / `large-100k` / **`1m` million-scale streaming**), Suite 3 `10,000`-namespace Scale-to-Zero results, and **Suite 4 live Singapore Bailian `text-embedding-v4` + Aliyun OSS results**.
- [docs/SLICE_6_TO_10_DESIGN.md](docs/SLICE_6_TO_10_DESIGN.md) — Phase 2 kernel deepening design spec (Slices 6–10, all delivered).
- [docs/SLICE_11_TO_21_DESIGN.md](docs/SLICE_11_TO_21_DESIGN.md) — Phase 3 master architecture spec (Slices 11–21: Runtime Foundation & Heatmaps, Vortex-style `DType`/`Layout Tree` & Query IR, Guardrails & `__sys_*`, HLL Stats & `EXPLAIN`, `ColumnId`, Streaming Compaction, Bi-Temporal & Graph Memory, 10M Cold Search, `kallima-cli`, and ClickHouse-style Regression Fortress).
- [docs/ROADMAP.md](docs/ROADMAP.md) — Completed milestones and prioritized backlog (Phase 3 Slices 11–21, P1 `cluster_by`/Release/Nightly CI & Phase 4 ecosystem).
- [CONTRIBUTING.md](CONTRIBUTING.md) — Verification gates, review checklist, engineering charter, commit & release conventions.
- [docs/STABILITY.md](docs/STABILITY.md) — Stability tiers, on-disk format evolution rules and stable `KLM-Exxxx` error codes. [docs/TESTING.md](docs/TESTING.md) — Oracle-first test strategy and mode matrix. [CHANGELOG.md](CHANGELOG.md).
- [AGENTS.md](AGENTS.md) — Hard architectural invariants, 2C2G memory budget guardrails, and Harness-First engineering workflow.

---

## Verification & Benchmarks (2C2G Safe)

Every PR / push to `main` is gated by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`scripts/check_invariants.py`, `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace`, and Python `maturin` + `pytest`).

```bash
# 1. Run AGENTS.md architecture & safety guardrails + all Rust unit & integration tests
python3 scripts/check_invariants.py
scripts/policy.sh   # mechanical red lines: index-type leaks, thread::sleep, unwrap/expect ratchet, version sync
CARGO_BUILD_JOBS=2 cargo test --workspace

# 2. Build & test the in-process Python SDK (15 pytest tests incl. Arrow / Polars / DuckDB / Slices 1-10)
CARGO_BUILD_JOBS=2 maturin build --release -m crates/kallima-py/Cargo.toml --out target/wheels
pip install --force-reinstall --no-deps target/wheels/kallima-*.whl
pytest -v python/tests

# 3. Suite 1 component micro-benchmarks (lite / large-100k / 1m streaming out-of-core + Partition Range)
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile large-100k
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile 1m

# 4. Suite 3 Scale-to-Zero multi-tenant benchmark (10,000 isolated namespaces, Peak RSS ~97 MiB)
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite scale --profile lite

# 5. Live Aliyun OSS / S3 / COS smoke & Suite 4 real-embedding benchmark (Keep Bucket Versioning DISABLED!)
export KALLIMA_OSS_BUCKET="your-kallima-bucket"
export KALLIMA_OSS_REGION="oss-ap-southeast-1"
export KALLIMA_OSS_ACCESS_KEY_ID="LTAI..."
export KALLIMA_OSS_SECRET_ACCESS_KEY="..."
export DASHSCOPE_API_KEY="sk-..." # Optional once fixture is cached on OSS
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite oss-smoke
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite real-cloud --max-budget-rmb 1.0
```

---

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/SLICE_11_TO_21_DESIGN.md](docs/SLICE_11_TO_21_DESIGN.md) for the full prioritized plan:

- **Completed — Phase 1 (v0.1) + Phase 2 Kernel Deepening (Slices 1–10) + PR Code-Admission CI**: Full embedded 5-layer engine, Tiered LSM + `KDEL`, Group Commit, `docs.kcol` + `.kseg v2` Range, Layer 1/4 IO & Maintenance Schedulers, Advanced Bilingual Full-Text & Filters, Multi-Tenant Quotas / `UsageLedger` / `fsck` / Prometheus, Time Travel / Snapshots / Restore / OCC / Optional Schema, Million-Scale `ivf-rabitq-v1` + Partition-Range Cold Search + 2C2G Out-of-Core Streaming Build (`1M×768d` in `41.8 MiB` build RSS, `0.90%` cold Range download), in-process Python SDK, and GitHub Actions code-admission CI.
- **P0 — Phase 3 Master Plan (Slices 11–21)**: Runtime Foundation & Heatmaps, Vortex-style `DType`/`Layout Tree` & frontend-agnostic Query IR, Query Guardrails & `__sys_*` tables, HLL Stats & `EXPLAIN [ANALYZE]`, immutable `ColumnId`, Streaming Compaction & Partition Bloom Pruning, Bi-Temporal Agent Memory, Embedded Graph & Multi-Vector, 10M `Hotcache`/2-Level `KRBQ v2`/Chunked AEAD BYOK, `kallima-cli`, and ClickHouse-style Declarative Regression Fortress & Public Benchmarks.
- **P1 (Later)**: Optional `cluster_by` segment clustering, multi-platform Release Pipeline (PyPI / crates.io), Nightly Heavy Regression Pipeline, and optional SQL/DSL frontends.
- **P2 (Ecosystem — Phase 4)**: Zero-daemon stdio MCP Server, TypeScript (`napi-rs`) SDK, Web Playground & Egress/Heatmap dashboard, and OpenAI-compatible Agent memory extraction plugin.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
