# Kallima

**Embedded, Object-Storage-Native Serverless Hybrid Search & Agent Memory Engine**

*Named after the dead-leaf butterfly genus **Kallima**: dormant namespaces fold their wings into object storage with zero resident memory, and wake up on demand in milliseconds.*

---

## Why Kallima?

- **Pure Embedded Engine (Zero Daemon)**: Modeled after **SlateDB** and **LanceDB Embedded** — link `kallima-core` directly into your Rust app or AI Agent runtime with zero database servers to deploy.
- **Scale-to-Zero Multi-Tenancy**: Built for 100k–1M+ isolated Agent / user namespaces where 99% are idle at any moment. Dormant namespaces consume **0 bytes of RAM**.
- **Object Storage as Primary Storage**: Zero-dependency Local FS or In-Memory mode for dev/tests; one-config switch to AWS S3 / Cloudflare R2 / MinIO / Aliyun OSS / Tencent COS. Local disk is purely an ephemeral LRU cache.
- **Lock-Free Optimistic Concurrency, Group Commit & Tiered LSM**: No Raft, no Etcd, no coordinator. Universal `PutMode::Create` (`If-None-Match: *` / `x-oss-forbid-overwrite`) WAL + optional heterogeneous **Group Commit (`group_commit_ms`)** + per-namespace/global **`DeltaOverlay` memory backpressure** + numbered immutable Manifest CAS (`manifests/{epoch:012}.json`) + **Multi-Segment Tiered LSM with Roaring-style `KDEL` Deletion Bitmaps** (50×–750× lower write amplification) + Chroma `wal3`-style `Setsum` verification & crash-orphan GC sweeper.
- **Agent-Memory-First Primitives**: Native bilingual BM25 + Vector Search + Scalar & Multi-Tag (`StringList`) Filter + Score-Calibrated RRF Fusion + Exponential Half-Life Time-Decay + TTL Auto-Forgetting + Vector-Preserving `patch` + Zero-Rebuild `branch_namespace`.
- **Retrieval-Native Mini-Columnar `docs.kcol` + `.kseg v2` HTTP `Range` Partial Cold Queries**: Every `.kseg v2` (`KSG2`) segment stores an independently byte-addressable `docs.kcol` columnar store with dictionary-encoded strings/tags, inverted Bitmap indexes, per-256-row numeric ZoneMaps, and column-pruned scans/aggregations. Cold `count`/`aggregate`/`scan`/`get` and pure `BM25` queries fetch only the needed byte ranges — cutting object-storage egress by **98%–99.1%** while remaining 100% backward compatible with legacy `.kseg v1`.
- **Hardware SIMD + Two-Stage Lossless Reranking**: Zero-dependency Layer 0 `AVX2+FMA+F16C` (x86_64) & `NEON` (ARM64) kernels accelerate `flat-sq8-v1` (`10k×768d` P99 `1.34 ms`, `50k×768d` `6.57 ms`) and K-Means++ `ivf-sq8-v1` (`50k×768d` build `1.12 s`, P99 `2.11 ms`). Default Stage-2 lossless `f32` reranking (`rerank_exact=True`) directly over `mmap`-ed `docs_vec.bin` pushes real Bailian 1024d SQ8 & IVF `Recall@10` from `0.962` to **`1.0000`**.
- **Strict 5-Layer Pluggable SPI**: Full-text (`FullTextBackend`) and vector (`VectorBackend`) engines are isolated behind clean traits and `EngineRegistry` (defaulting to empirically selected `tantivy-split-v1` + `flat-sq8-v1`, with `ivf-sq8-v1` for 50k+ namespaces) so backends can be swapped or hand-rolled with zero downtime.
- **2C2G-Friendly by Design**: Builds, tests, and benchmarks comfortably on a 2 vCPU / 2 GiB RAM machine.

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
db = kallima.open("./my_agent_memory")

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

# 3. Vector-preserving partial patch (updates attributes/tags/TTL WITHOUT re-sending or re-embedding vectors!)
db.patch("agent_alice", [{"id": "mem_001", "set": {"importance": 10, "tags": ["coffee", "vip"]}}])

# 4. Hybrid Search: Bilingual BM25 + Vector + Multi-Tag & Scalar Filter DSL + Score-Calibrated RRF + Time-Decay
hits = db.query(
    "agent_alice",
    text="燕麦奶咖啡",
    vector=[0.10, -0.40, 0.90, 0.04],
    filter={
        "category": {"$in": ["preference", "fact"]},
        "tags": {"$contains": "vip"},
        "importance": {"$gte": 4},
    },
    time_decay_half_life_secs=7 * 86400,
    top_k=5,
)
for h in hits:
    print(f"[{h.score:.4f}] {h.id}: {h.text} (tier={hits.cache_status}, {hits.took_ms:.2f}ms)")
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

Additional built-in primitives include `db.get(...)`, `db.count(...)`, `db.aggregate(..., group_by="tags", unwind_list=True)`, `db.scan(...)` keyset cursor pagination, `db.branch_namespace(src, dst)` zero-rebuild namespace cloning, `db.compact(ns, force_full=False)`, `db.sweep_orphans(ns)` / `db.sweep_all_orphans()`, `asyncio` (`aupsert` / `aquery` / `apatch` / `aupsert_df`), and `OpenAIEmbedder` / `BailianEmbedder` (`max_budget_rmb` spend cap).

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
    Ok(())
}
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — 5-layer embedded architecture, multi-segment Tiered LSM + `KDEL` deletion bitmaps, `docs_vec.bin` binary sidecar, `PutMode::Create` WAL & numbered Manifest CAS, Scale-to-Zero LRU cache, Score-Calibrated RRF, and zero-copy Arrow/Python SDK.
- [BENCHMARKS.md](BENCHMARKS.md) — 5-dimension evaluation metrics, 2C2G `lite` vs `full` profiles, Suite 1 component selection, Suite 3 `10,000`-namespace Scale-to-Zero results, and **Suite 4 live Singapore Bailian `text-embedding-v4` + Aliyun OSS results** (`88.0% Hit@1 / 96.0% Recall@10`, `291 ms` 10k OSS cold wake, `432 ms` 10k `.kseg v2` compaction, and **`99.0%–99.45%`** real OSS egress savings via HTTP `Range`).
- [CONTRIBUTING.md](CONTRIBUTING.md) — Verification gates, review checklist, engineering charter, commit \& release conventions.
- [docs/STABILITY.md](docs/STABILITY.md) — Stability tiers and on-disk format evolution rules. [docs/TESTING.md](docs/TESTING.md) — Oracle-first test strategy and mode matrix. [CHANGELOG.md](CHANGELOG.md).
- [AGENTS.md](AGENTS.md) — Hard architectural invariants, 2C2G memory budget guardrails, and Harness-First engineering workflow.

---

## Verification & Benchmarks (2C2G Safe)

```bash
# 0. 30-second local self-proof (no cloud credentials): `scripts/demo-30s.sh`; mechanical invariants gate: `scripts/policy.sh`

# 1. Run all 35 Rust unit, docs.kcol/Range cold, SIMD/IVF/rerank, Tiered LSM, Group Commit, Oracle, live OSS & chaos tests
CARGO_BUILD_JOBS=2 cargo test --workspace

# 2. Build & test the in-process Python SDK (including zero-copy NumPy / PyArrow / Polars / DuckDB SQL)
CARGO_BUILD_JOBS=2 maturin build --release --out target/wheels
pip install --force-reinstall target/wheels/kallima-*.whl
pytest -v

# 3. Run Suite 1 component micro-benchmarks (Full-text & Vector SPI backends)
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite

# 4. Run Suite 3 Scale-to-Zero multi-tenant benchmark (10,000 isolated namespaces, Peak RSS ~97 MiB)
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

- **Phase 1 (v0.1 — Completed)**: Pure embedded `kallima-core` engine (Local/Memory/S3 + native Aliyun OSS & Tencent COS atomic conditional PUT, WAL + Numbered Manifest CAS + `.kseg` with binary `docs_vec.bin`, `tantivy-split-v1` + `flat-sq8-v1` SPI, Score-Calibrated Hybrid RRF + Time-Decay + TTL, Single-Flight + Hot/Disk LRU + background idle reaper), **in-process Python SDK (`kallima-py` / `import kallima`)**, and `kallima-bench` (Suites 1, 3, `oss-smoke`, and live Bailian+OSS Suite 4).
- **Phase 2 (v0.2)**: Multi-tenant metering & quotas, TypeScript (`napi-rs`) SDK, zero-daemon stdio MCP tool, and 100k+ namespace stress suite.
- **Phase 3 (v0.3)**: Interactive Playground & cost/token dashboard, OpenAI-compatible memory extraction plugin.
- **Phase 4 (v1.0-rc)**: Full benchmark comparison report and PyPI / crates.io release automation.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
