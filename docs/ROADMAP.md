# Kallima Roadmap & Backlog (`docs/ROADMAP.md`)

> 本文档追踪 Kallima 从内核深化（Phase 1–3）到工程发布、重度回归与生态拓展（Phase 4）的优先级排期与任务状态。
> 详细设计见 [ARCHITECTURE.md](../ARCHITECTURE.md)、[BENCHMARKS.md](../BENCHMARKS.md)、[SLICE_6_TO_10_DESIGN.md](SLICE_6_TO_10_DESIGN.md) 与 [SLICE_11_TO_14_DESIGN.md](SLICE_11_TO_14_DESIGN.md)。

---

## 已完成（Completed）

### Phase 1（v0.1）与 Phase 2 内核深化（Slices 1–10）
- [x] **v0.1 核心基础**：纯嵌入式 5 层架构、`PutMode::Create` WAL + 编号 Manifest CAS、Single-Flight + Hot/Disk LRU + 空闲收割、Score-Calibrated RRF + Time-Decay + TTL、进程内 Python SDK（`kallima-py` + Arrow C Stream）。
- [x] **Slice 1**：`get` / 保向量 `patch` / `StringList` 多标签数组过滤 / `count` / `aggregate` / 游标 `scan` / 零重建 `branch_namespace` / NumPy·PyArrow·Polars·DuckDB 零拷贝互操作。
- [x] **Slice 2**：多段分层 LSM + `KDEL` 稀疏/稠密删除位图（写放大降低 `50×–750×`）+ 孤儿对象巡检 `sweep_orphans`。
- [x] **Slice 3**：异构 Group Commit 合并写 + `DeltaOverlay` 精确堆内存计量与同步背压。
- [x] **Slice 4**：Layer 0 运行时硬件 SIMD（`AVX2+FMA+F16C` / `NEON`）+ K-Means++ `ivf-sq8-v1` + `docs_vec.bin` 两阶段无损 `f32` 重排。
- [x] **Slice 5**：自研检索列存 `docs.kcol`（字典 + Bitmap + ZoneMap）+ `.kseg v2` 合并 HTTP `Range` 冷查（真实 OSS 流量节省 `99.0%–99.45%`）。
- [x] **Slice 6**：Layer 1 前后台隔离异步 IO 调度器 + Layer 4 自治维护调度器 + 优雅停机 `shutdown()`。
- [x] **Slice 7**：高级中英全文检索（Phrase/slop、Prefix、Fuzzy、多字段加权 BM25、UTF-8 摘要高亮、可插拔分词器 + 可选 `jieba-v1`）+ `Exists`/`IsNull`/`Prefix`/`Regex` `docs.kcol` 加速过滤。
- [x] **Slice 8**：Per-Namespace 配额（持久化在 Manifest）+ 有界 `UsageLedger` 与 OSS 下行流量精确归因 + `fsck`（`verify_namespace`）+ 零守护进程 Prometheus 文本导出。
- [x] **Slice 9**：Time Travel（`as_of` Epoch/Timestamp/Tag）、命名快照与 GC 可达集保护、O(1) 零重建 `restore_namespace`、文档/Manifest 细粒度条件写 OCC、可选零重写 `NamespaceSchema`。
- [x] **Slice 10**：`ivf-rabitq-v1`（4-bit FastScan SIMD）+ `ivf-rabitq-1bit-v1`（32× POPCNT）、分区级 HTTP `Range` 冷查 + 随机行 `docs_vec.bin` 重排、2C2G 3 遍有界内存流式外排构建与 `100k` / `1M` 流式验证。

### 工程基础设施（PR 代码准入）
- [x] **PR 代码准入流水线**（[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) + [`scripts/check_invariants.py`](../scripts/check_invariants.py)）：每次 PR / `push main` 自动校验 `AGENTS.md` 架构与安全红线、`cargo fmt --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 与 Python `maturin` + `pytest` 门禁。

---

## P0：Phase 3 内核深化计划（Slices 11–14，已定稿设计）

详细接口、二进制布局与验收矩阵见 [SLICE_11_TO_14_DESIGN.md](SLICE_11_TO_14_DESIGN.md)：

- [ ] **Slice 11（端到端全流式 Compaction + 分区过滤剪枝 + `warm`/`pin`/`multi_query`）**：打通 `Compactor` 到对象存储 multipart 的端到端流式低内存合并；`KRBQ` 分区头内嵌 64B Bloom 摘要实现下载前分区过滤剪枝；新增 `warm_namespace`、`pin_namespace` 与跨租户并发扇出 `multi_query`。
- [ ] **Slice 12（Agent 原生双时间轴 + 原子 `supersede` + 条件批量 DML + ACT-R 衰减）**：补齐事件有效时间轴（`valid_from_ms`/`valid_until_ms`，与 `as_of` 构成真双时间轴）、原子事实替换 `supersede` + 演化链 `lineage`、`delete_where`/`patch_where` 条件批操作，以及访问/重要性强化衰减模型。
- [ ] **Slice 13（零守护进程轻量图记忆 `edges.kcol` + 多向量空间 + `ORDER BY`/数值聚合）**：嵌入式列式 CSR 边表支持 1–2 跳双时间轴子图扩展与 BM25-Vector-Graph 三路 RRF；支持异构命名多向量列独立 Range 冷查；补齐 `docs.kcol` 任意列排序 `ORDER BY` 与 `SUM/AVG/MIN/MAX` 聚合。
- [ ] **Slice 14（千万级冷查：Tantivy `Hotcache` 词项 Range + 两级 `KRBQ v2`/`AVX-512` + 分块 AEAD BYOK 加密）**：Quickwit 式 `tantivy-split-v2` 词项级 Range 冷查（`< 5%` `ft.idx` 下载）；两级分层聚类突破 `nlist = 1024` + 多核 Pass 2 + `AVX-512 VPOPCNTDQ`；64 KiB 分块 AEAD（`KENC v1`）实现不破坏 HTTP `Range` 的租户级客户端加密。
- [ ] **Slice 15（零守护进程诊断运维工具 `kallima-cli`）**：极薄单二进制 CLI（直接链接 `kallima-core`，零后台常驻），支持直连 `local://` / `oss://` / `s3://` / `cos://` 执行 `inspect`、`fsck`、`compact`、`sweep-orphans`、`snapshots`、`restore`、`quota`、`usage` 与快速只读查询诊断。

---

## P1：后续安排（发布流水线与重度回归体系）

- [ ] **自动化发布流水线（Release Pipeline — `.github/workflows/release.yml`）**
  - Tag 触发（`v*.*.*`）多平台 Python wheel 构建（`manylinux_2_28 x86_64/aarch64`、`macOS arm64`、`sdist`）并通过 PyPI Trusted Publishing（OIDC）自动发布 `kallima`。
  - `kallima-core` 自动化 `cargo publish --dry-run` 校验与 crates.io 发布，自动生成 GitHub Release Notes 与校验和。
- [ ] **定时 / 手动重度回归与性能防退化流水线（Nightly / Dispatch Regression — `.github/workflows/nightly-regression.yml`）**
  - 周期性运行 `kallima-bench --profile lite`、`--suite scale`（10k 休眠租户）与 `--profile large-100k` / `--profile 1m`（1M 流式外排 + 分区 Range 回归），记录 P99 延迟、Recall@10 与 `VmHWM` 趋势并报警退化。
  - 受控密钥环境下运行真实云对象存储（阿里云 OSS / S3 / R2）`oss-smoke` 与 `ivf_rabitq_and_partition_range` 真云端到端回归（含零残留清理断言）。
  - 可选开启 `--features tokenizer-jieba` / `--features ann-usearch` 特性矩阵编译与等价性回归。

---

## P2：优先级靠后（Phase 3–4 生态拓展与开源运营）

- [ ] **零守护进程 stdio MCP Server**：极薄二进制/Python 入口直接链接 `kallima-core`，零后台进程挂载至 Claude Desktop / Cursor / IDE Agent 提供长期记忆检索与快照回溯工具。
- [ ] **TypeScript / Node.js 原生绑定（`napi-rs`）**：进程内调用 `KallimaEngine`，面向 TS/JS Agent 框架（Vercel AI SDK / Mastra / LangGraph.js）。
- [ ] **Web Playground 与 Egress / 延迟对比看板**：交互式展示混合检索 RRF 调参、Time Travel 回溯与冷启动 HTTP `Range` 流量节省。
- [ ] **OpenAI 兼容 Agent 记忆抽取插件**：对话流自动切片、去重 `patch` 更新与 TTL 遗忘策略模板。
- [ ] **v1.0-rc 完整横评报告**：单租户百万级（`1M × 768d/1024d`）+ 十万级休眠多租户与主流向量/检索方案（LanceDB / Qdrant / Turbopuffer 口径）的延迟、内存、冷启动与云存储 Egress 成本对比报告。
