# Kallima

**Embedded, Object-Storage-Native Serverless Hybrid Search & Agent Memory Engine**

*Named after the dead-leaf butterfly genus **Kallima**: dormant namespaces fold their wings into object storage with zero resident memory, and wake up on demand in milliseconds.*

---

## Why Kallima?

- **Pure Embedded Engine (Zero Daemon)**: Modeled after **SlateDB** and **LanceDB Embedded** — link `kallima-core` directly into your Rust app or AI Agent runtime with zero database servers to deploy.
- **Scale-to-Zero Multi-Tenancy**: Built for 100k–1M+ isolated Agent / user namespaces where 99% are idle at any moment. Dormant namespaces consume **0 bytes of RAM**.
- **Object Storage as Primary Storage**: Zero-dependency Local FS or In-Memory mode for dev/tests; one-config switch to AWS S3 / Cloudflare R2 / MinIO / Aliyun OSS / Tencent COS. Local disk is purely an ephemeral LRU cache.
- **Lock-Free Optimistic Concurrency**: No Raft, no Etcd, no coordinator. Universal `PutMode::Create` (`If-None-Match: *`) WAL + numbered immutable Manifest CAS (`manifests/{epoch:012}.json`) + Chroma `wal3`-style `Setsum` verification.
- **Agent-Memory-First Primitives**: Native bilingual BM25 + Vector Search + Scalar Filter + RRF Fusion + Exponential Half-Life Time-Decay + TTL Auto-Forgetting.
- **Strict 5-Layer Pluggable SPI**: Full-text (`FullTextBackend`) and vector (`VectorBackend`) engines are isolated behind clean traits and `EngineRegistry` (defaulting to empirically selected `tantivy-split-v1` + `flat-sq8-v1`) so backends can be swapped or hand-rolled with zero downtime.
- **2C2G-Friendly by Design**: Builds, tests, and benchmarks comfortably on a 2 vCPU / 2 GiB RAM machine.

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

- [ARCHITECTURE.md](ARCHITECTURE.md) — 5-layer embedded architecture, immutable object layout, `PutMode::Create` WAL & numbered Manifest CAS, Scale-to-Zero LRU cache, and pluggable SPI contracts.
- [BENCHMARKS.md](BENCHMARKS.md) — 5-dimension evaluation metrics, 2C2G `lite` vs `full` profiles, 4-tier test suite, and empirical **Suite 1** component selection results.
- [AGENTS.md](AGENTS.md) — Hard architectural invariants, 2C2G memory budget guardrails, and Harness-First engineering workflow.

---

## Verification & Benchmarks (2C2G Safe)

```bash
# Run all unit, SPI parity, OCC contention, Single-Flight, TTL, and Scale-to-Zero tests
CARGO_BUILD_JOBS=2 cargo test --workspace

# Run Suite 1 component micro-benchmarks (pure Rust default backends)
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite

# Optionally include USearch HNSW (requires C++11 toolchain)
CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench --features ann-usearch -- --profile lite
```

---

## Roadmap

- **Phase 1 (v0.1 — Current)**: Pure embedded `kallima-core` engine (`object_store` Local/Memory/S3, Conditional Put WAL + Numbered Manifest CAS + `.kseg` Compaction, `tantivy-split-v1` + `flat-sq8-v1` SPI, Hybrid Search + RRF + Time-Decay + TTL, Single-Flight + Hot/Disk LRU) & `kallima-bench`.
- **Phase 2 (v0.2)**: Multi-tenant metering & quotas, in-process Python (`pyo3`) / TypeScript (`napi-rs`) SDK bindings, zero-daemon stdio MCP tool, and 100k-namespace Scale-to-Zero benchmark suite.
- **Phase 3 (v0.3)**: Interactive Playground & cost/token dashboard, OpenAI-compatible memory extraction plugin.
- **Phase 4 (v1.0-rc)**: Full benchmark comparison report and release automation.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
