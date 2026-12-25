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
  - Bilingual BM25 (**Phrase with slop, Prefix, Fuzzy Levenshtein, multi-field boosts, UTF-8 highlighted snippets**, [versioned tokenizers](#tokenizer-versions) for bilingual bigrams, English stemming and optional Jieba) + Vector Search + extended Filter DSL (`Eq/Ne/Gt/Gte/Lt/Lte/In/Contains/ContainsAny/ContainsAll/Exists/IsNull/Prefix/Regex`) + Score-Calibrated RRF + Exponential Half-Life Time-Decay + TTL Auto-Forgetting + Vector-Preserving `patch`.
  - Independently byte-addressable **`docs.kcol`** columnar store (dictionary + inverted Bitmap + 256-row ZoneMap) cuts cold `count`/`aggregate`/`scan`/`get`/BM25 object-storage egress by **98%–99.45%** via coalesced HTTP `Range` GETs.
- **Million-scale `ivf-rabitq-v1` vector component benchmark**
  - Layer 0 runtime SIMD (`AVX2+FMA+F16C` / `NEON`) powers 2-round deterministic FWHT orthogonal rotation, 16-vector parallel `vpshufb`/`vqtbl1q_u8` 4-bit FastScan, and 32× 1-bit POPCNT (`ivf-rabitq-1bit-v1`).
  - The [historical single-thread run](BENCHMARKS.md#93-百万向量组件基准) built a **532.1 MiB** index over 1,000,000 synthetic 768-dimensional vectors with a 15 MiB writer budget. The process high-water mark through fixture generation, exact scoring and index construction was **41.8 MiB**. This run bypassed engine ingestion and compaction.
  - The first query with an empty partition cache read **31.20 MiB** of a **3,465.6 MiB** local fixture in **71.13 ms**. The fixture concatenates the index and raw vectors. Recall@10 averaged **1.0000** across 20 queries. This measures local file reads. Remote HTTP latency and billed egress require separate cloud measurements.
  - For bandwidth-sensitive queries, [2-bit FastScan](docs/REMOTE_RESULTS.md#slice-80) is available via `vector_engine="ivf-rabitq-2bit-v1"`. The remote benchmark enables `adaptive_ivf_probes=True` and `lazy_vector_concurrency=2` at open time, then uses `rerank_exact=True` at query time. Skipping exact reranking reduced recall on both datasets. Upgrade every reader before writing 2-bit segments. Existing indexes retain their stored bit width until rebuilt.
  - [Shared IVF reranking](docs/REMOTE_RESULTS.md#slice-81) is opt-in via `shared_ivf_rerank=True`. It pools exact reads across eligible remote 2-bit segments on unfiltered high-dimensional cosine queries. Check recall with your embeddings before enabling. Existing 2-bit indexes need no rebuild.
  - `s3_coalesce_ranges=True` trades bounded extra bytes for fewer cold reads. For new flat 2-bit cosine indexes, `cluster_ivf_partitions=True` places neighboring centroids’ partitions together. **Upgrade all readers before enabling this write option.** Older readers reject the new layout. See [rollout and rollback](docs/COW_MANIFEST_DESIGN.md#cluster-ivf) and [MinIO measurements](docs/REMOTE_RESULTS.md#slice-85).
  - For repeated unfiltered queries with shared reranking, `reuse_ivf_window=True` keeps one query vector and a bounded set of row references in engine memory until replacement or shutdown. Strong reads still refresh and rescore. See [eligibility](docs/COW_MANIFEST_DESIGN.md#reuse-ivf-window) and [latency measurements](docs/REMOTE_RESULTS.md#slice-84) before enabling.
- **Native S3 metadata reads**. The [namespace head LIST limit](docs/COW_MANIFEST_DESIGN.md#s3-head-page) defaults to 128 keys. On high-latency stores, try `kallima.open(uri, s3_head_page_keys=256)` if 129–256 matching keys fit in one response. This reduces round trips at the cost of larger LIST responses on repeated strong reads. Check [measured traffic and latency](docs/REMOTE_RESULTS.md#slice-82) before enabling.
  - To cut repeated LIST downloads, try `s3_compact_head=True` with the same page limit. This negotiates gzip on native S3 head pages and lists WAL names on eligible hot reads. Unchanged views still require a fresh LIST. Check [endpoint behavior and measured transfer sizes](docs/REMOTE_RESULTS.md#slice-83) before enabling.
- **Enterprise Multi-Tenant Governance, Time Travel & Optional Schema**:
  - Manifest-persisted per-namespace **Quotas** (`max_docs`, `max_storage_bytes`, `max_wal_pending_bytes`, `max_qps`, `max_egress_bytes_per_min`), bounded LRU **`UsageLedger`** with exact per-namespace OSS egress attribution, **`verify_namespace` (`fsck`)**, and zero-daemon **Prometheus text export**.
  - **Time Travel (`as_of` Epoch / Timestamp / Tag)**, GC-protected **named snapshots**, O(1) zero-rebuild **`restore_namespace`**, zero-rebuild **`branch_namespace`**, document/manifest-level **conditional OCC (`WriteCondition`)**, and default-schemaless optional **`NamespaceSchema`** with zero-rewrite read-time defaults & safe `I64 -> F64` widening.
- **Strict 5-Layer Pluggable SPI**. Full-text (`FullTextBackend`) and vector (`VectorBackend`) engines sit behind clean traits and `EngineRegistry` (`tantivy-split-v1`, `sqlite-fts5-v1`, `flat-sq8-v1`, `flat-f16-v1`, `flat-f32-v1`, `ivf-sq8-v1`, `ivf-rabitq-v1`, `ivf-rabitq-2bit-v1`, `ivf-rabitq-1bit-v1`) so backends can be swapped with zero downtime.

---

## Python SDK Quickstart (In-Process, Zero Daemon)

Install directly from source via `pip` / `maturin` (compiles `kallima-core` into an in-process CPython wheel — no server to start):

```bash
python3 scripts/dev.py pip install .
```

```python
import kallima

# 1. Local directory (zero config) — or switch one URI to Aliyun OSS / AWS S3 / R2 / COS:
#    embedder = kallima.BailianEmbedder(model="text-embedding-v4", dimensions=1024, region="intl")
#    db = kallima.open("oss://your-bucket/prod", region="oss-ap-southeast-1", embedder=embedder)
db = kallima.open("./my_agent_memory", vector_engine="ivf-rabitq-v1")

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
snap = db.pin_snapshot("agent_alice", "v1-baseline")

# 4. Combine text, vector similarity, metadata filters, snippets and time decay.
hits = db.query(
    "agent_alice",
    text="燕麦奶咖啡",
    vector=[0.10, -0.40, 0.90, 0.04],
    filter={
        "category": {"$in": ["preference", "fact"]},
        "tags": {"$contains": "vip"},
        "importance": {"$gte": 4},
    },
    include_snippets=True,
    time_decay_half_life_secs=7 * 86400,
    top_k=5,
)
for h in hits:
    print(f"[{h.score:.4f}] {h.id}: {h.snippet or h.text} (tier={hits.cache_status}, {hits.took_ms:.2f}ms)")

# 5. Read the pinned version, check storage integrity and export metrics.
old_hits = db.query("agent_alice", text="燕麦奶咖啡", as_of={"tag": "v1-baseline"})
fsck = db.verify_namespace("agent_alice")
prom_text = db.prometheus_metrics()
db.close()
```

### NumPy, Polars, PyArrow and DuckDB

Install the optional packages with `pip install numpy polars pyarrow duckdb`. This example runs independently in memory.

```python
import duckdb
import kallima
import numpy as np
import polars as pl

events = pl.DataFrame({
    "id": ["e1", "e2", "e3"],
    "category": ["coffee", "coffee", "tea"],
    "importance": [4, 6, 2],
    "verified": [True, True, False],
})

with kallima.open(":memory:") as db:
    result = db.upsert_df("events", events, chunk_size=2)
    db.upsert_columns("vectors", ids=["n1", "n2"], vectors=np.eye(2, 4, dtype=np.float32))
    df = db.to_polars("events", filter={"verified": True}, columns=["category", "importance"])

    rel = db.scan_arrow("events", filter={"verified": True}, batch_size=1)
    rows = duckdb.sql("SELECT category, COUNT(*), AVG(importance) FROM rel GROUP BY 1").fetchall()
    print(rows)  # [('coffee', 2, 5.0)]
```

`scan_arrow` binds a read snapshot when the consumer opens the stream. It discovers sparse columns with an extra pass over projected attributes in bounded pages. This costs additional reads. Copying that stream through `upsert_df` preserves absolute `expires_at_ms` deadlines, which take precedence over relative `ttl_secs`.

For Arrow inputs, `upsert_df` defaults to a single atomic write capped at 16 MiB of estimated decoded data. Passing a positive `chunk_size` opts into separate commits whenever the row or byte limit is reached. An oversized row is rejected. The input producer owns its current record batch, so choose a bounded producer batch size too. On success, `result.affected_count` covers all commits and `result.wal_seq` identifies the last one. On failure, the exception exposes `committed_rows` and `last_wal_seq` for confirmed commits. Earlier commits remain visible.

The Python SDK also supports `db.get(ns, ids)`, `db.count(ns)`, `db.aggregate(ns, group_by="tags", unwind_list=True)`, `db.scan(ns)`, `db.branch_namespace(src, dst)`, `db.restore(ns, "v1-baseline")`, `db.set_quota(ns, max_docs=1000)`, `db.namespace_usage(ns)`, `db.set_schema(ns, schema)`, `db.upsert(ns, docs, if_manifest_epoch=epoch)` and `db.sweep_orphans(ns)`. Async methods include `aupsert`, `aquery`, `apatch` and `aupsert_df`.

`OpenAIEmbedder` uses `OPENAI_API_KEY` for its default endpoint. `BailianEmbedder` uses `DASHSCOPE_API_KEY` for its regional endpoints. For a custom service, pass `api_key=` explicitly.

### MCP graph compatibility

The [agent memory tools](integrations/README.md) now identify relationships by the complete, case-sensitive UTF-8 tuple of source, relation and destination. Repeating a tuple updates one edge. Legacy edges remain readable with their original IDs. There is no automatic migration, so re-adding a legacy tuple under the new ID can create a second edge. If a document commits and the separate relationship write fails or times out, the response includes `partial_commit: true`, the document `id`, `namespace`, `wal_seq` and `edges_confirmed: false`. Check the graph before retrying the relationship.

---

### Tokenizer versions

Select a tokenizer when opening the engine. The existing default remains `bilingual-bigram-v1`.

- `bilingual-bigram-v2` keeps every adjacent pair in a continuous CJK span, including 中国 and 上海. It preserves the English word “not”. Use phrase mode to require a sequence like “not active”. Standard BM25 uses OR.
- `en-stem-v2` applies the same rules and Snowball English stemming to alphabetic ASCII words. `en-stem-v1` retains the original suffix rules.
- To enable `jieba-v1`, build the Python wheel with `python3 scripts/dev.py maturin build --release -m crates/kallima-py/Cargo.toml --features extension-module,tokenizer-jieba`. The standard wheel rejects a Jieba index with an explicit error.

Upgrade all readers and writers before publishing v2 segments. Existing segments retain their recorded tokenizer. Uncompacted updates use the current configuration. To migrate a namespace, open it with the desired tokenizer and rebuild from stored documents.

```python
import kallima

with kallima.open("./data/kallima", default_tokenizer="en-stem-v2") as db:
    db.compact("docs", force_full=True)
```

Leave pinned snapshots on their original version. To roll the active namespace back, use a v2-capable binary to compact with the old tokenizer before reverting clients. See [quality and cold-read measurements](BENCHMARKS.md#slice-60).

## Embedded Rust Quickstart

This example uses the default features of `kallima-core` and Tokio with `macros` and `rt-multi-thread`. Run it from the workspace with `python3 scripts/dev.py cargo test -p kallima-core --doc`.

```rust
use std::collections::BTreeMap;
use kallima_core::{
    AttrValue, Filter, KallimaEngine, QueryRequest, UpsertDoc,
};
use kallima_core::query::TimeDecayConfig;

#[tokio::main]
async fn main() -> kallima_core::Result<()> {
    let engine = KallimaEngine::open_in_memory()?;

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
                ..UpsertDoc::default()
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
                    ..TimeDecayConfig::default()
                }),
                ..QueryRequest::default()
            },
        )
        .await?;

    assert_eq!(resp.results.len(), 1);
    assert_eq!(resp.results[0].id, "mem_001");
    println!("Retrieved {} in {:.2} ms", resp.results[0].id, resp.took_ms);
    engine.shutdown().await;
    Ok(())
}
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — 5-layer embedded architecture, Tiered LSM + `KDEL` deletion bitmaps, `docs.kcol` + `.kseg v2` Range cold search, `ivf-rabitq-v1` FastScan & streaming out-of-core build, Time Travel / Schema / Quotas, and zero-copy Arrow/Python SDK.
- [Copy-on-write manifests and online write partitioning](docs/COW_MANIFEST_DESIGN.md) — Design proposal for sharing immutable segments within a namespace generation, switching write routes, and reclaiming shared objects safely. The current engine uses one WAL stream per namespace.
- [BENCHMARKS.md](BENCHMARKS.md) — 5-dimension evaluation metrics, Suite 1 (`lite` / `large-100k` / **`1m` million-scale streaming**), Suite 3 `10,000`-namespace Scale-to-Zero results, and **Suite 4 live Singapore Bailian `text-embedding-v4` + Aliyun OSS results**.
- [docs/SLICE_6_TO_10_DESIGN.md](docs/SLICE_6_TO_10_DESIGN.md) — Phase 2 kernel deepening design spec (Slices 6–10, all delivered).
- [docs/SLICE_11_TO_21_DESIGN.md](docs/SLICE_11_TO_21_DESIGN.md) — Phase 3 master architecture spec (Slices 11–21: Runtime Foundation & Heatmaps, Vortex-style `DType`/`Layout Tree` & Query IR, Guardrails & `__sys_*`, HLL Stats & `EXPLAIN`, `ColumnId`, Streaming Compaction, Bi-Temporal & Graph Memory, 10M Cold Search, `kallima-cli`, and ClickHouse-style Regression Fortress).
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestones including [indexed point reads](docs/COW_MANIFEST_DESIGN.md#point-index) and [conditional writes on 10M documents](BENCHMARKS.md#slice-49). The [roadmap](docs/ROADMAP.md#lazy-roadmap) covers [incremental journal validation](BENCHMARKS.md#slice-50), [streaming scans](BENCHMARKS.md#slice-51), [global BM25 over published postings](BENCHMARKS.md#slice-52), [partitioned vector search and reranking](BENCHMARKS.md#slice-53), [sparse dictionary reads](BENCHMARKS.md#slice-55), [cross-segment term pruning on 10M documents](BENCHMARKS.md#slice-56), [exact early termination for frequent terms](BENCHMARKS.md#slice-57), [batched body hydration](BENCHMARKS.md#slice-58), scale testing and pending multi-host validation.
- [AGENTS.md](AGENTS.md) — Architectural invariants, development resource selection, and verification workflow.

---

## Verification & Benchmarks

Every PR / push to `main` is gated by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`scripts/check_invariants.py`, `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace`, and Python `maturin` + `pytest`).

Run `python3 scripts/dev.py` at the repository root to see the detected CPU and memory limits. For commands run through the script, build jobs and Rust test threads default to one per visible CPU or whole GiB of RAM, whichever is lower, with a minimum of one. On Linux the script checks CPU affinity and cgroup v2 limits, including parent groups. It falls back to cgroup v1 separately for CPU and memory. Set `CARGO_BUILD_JOBS` or `RUST_TEST_THREADS` to override either value.

The `bench` shortcut selects `full` with at least 4 CPUs and 8 GiB, otherwise `lite`. An explicit `--profile` takes precedence over `KALLIMA_BENCH_PROFILE` and automatic selection. A direct `kallima-bench` invocation still defaults to `lite`, the 2 CPU / 2 GiB reference profile.

Compare revisions with identical parameters, data, query order and cache state on the same machine when possible. Across machines, explicitly pin the same `--profile`, concurrency, dataset and queries, and report each machine’s CPU and memory limits.

```bash
# 1. Check architecture invariants and run Rust unit, integration and documentation tests
python3 scripts/check_invariants.py
python3 -m unittest scripts.test_dev
python3 scripts/dev.py cargo test --workspace

# 2. Build and test the Python SDK, including both Python quickstarts
python3 scripts/dev.py maturin build --release -m crates/kallima-py/Cargo.toml --out target/wheels
pip install --force-reinstall --no-deps target/wheels/kallima-*.whl
pytest -v python/tests

# 3. Suite 1 component benchmarks (1m uses a local file and the vector backend)
python3 scripts/dev.py bench
python3 scripts/dev.py bench --profile large-100k
python3 scripts/dev.py bench --profile 1m

# 4. Suite 3 Scale-to-Zero multi-tenant benchmark (10,000 isolated namespaces, Peak RSS ~97 MiB)
python3 scripts/dev.py bench --suite scale --profile lite

# 5. Live Aliyun OSS / S3 / COS smoke & Suite 4 real-embedding benchmark (Keep Bucket Versioning DISABLED!)
export KALLIMA_OSS_BUCKET="your-kallima-bucket"
export KALLIMA_OSS_REGION="oss-ap-southeast-1"
export KALLIMA_OSS_ACCESS_KEY_ID="LTAI..."
export KALLIMA_OSS_SECRET_ACCESS_KEY="..."
export DASHSCOPE_API_KEY="sk-..." # Optional once fixture is cached on OSS
python3 scripts/dev.py bench --suite oss-smoke --profile lite
python3 scripts/dev.py bench --suite real-cloud --profile lite --max-budget-rmb 1.0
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
