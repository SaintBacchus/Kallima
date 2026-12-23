# Kallima Roadmap & Backlog (`docs/ROADMAP.md`)

> 本文档追踪 Kallima 从核心原型（Phase 1–2）、工业级通用数据内核深化（Phase 3：Slices 11–21）到发布流水线与生态拓展（Phase 4）的优先级排期与任务状态。
> 详细设计见 [ARCHITECTURE.md](../ARCHITECTURE.md)、[BENCHMARKS.md](../BENCHMARKS.md)、[SLICE_6_TO_10_DESIGN.md](SLICE_6_TO_10_DESIGN.md) 与 [SLICE_11_TO_21_DESIGN.md](SLICE_11_TO_21_DESIGN.md)。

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
- [x] **Slice 10**：`ivf-rabitq-v1`（4-bit FastScan SIMD）+ `ivf-rabitq-1bit-v1`（32× POPCNT）、分区级 HTTP `Range` 冷查 + 随机行 `docs_vec.bin` 重排、2C2G 3 遍有界内存流式外排构建与 `100k` / `1M × 768d`（构建峰值 `41.8 MiB`、冷查仅下载 `0.90%`、`Recall@10 = 1.000`）实测。

### 工程基础设施（PR 代码准入）
- [x] **PR 代码准入流水线**（[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) + [`scripts/check_invariants.py`](../scripts/check_invariants.py)）：每次 PR / `push main` 自动校验 `AGENTS.md` 架构与安全红线、`cargo fmt --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 与 Python `maturin` + `pytest` 门禁（GitHub Actions 全绿通过）。

---

## P0：Phase 3 工业级通用数据内核计划（Slices 11–21，已终审定稿）

完整实现级设计见 [SLICE_11_TO_21_DESIGN.md](SLICE_11_TO_21_DESIGN.md)：

### Phase 3A：工业级运行时底座与长期演进架构（Slices 11–15）
- [x] **Slice 11（内核运行时底座 + 非功能韧性 + 延迟热力图）**：`cgroup v1/v2` 容器自适应默认档、统一 `MemoryManager`（RAII 预留 + 5 池协作驱逐）、分段防污染缓存（Probation/Protected + `bypass_cache` + 元数据高优驻留）、**块级 Disk LRU**、`IoScheduler v2`（4 级优先级 + 字节背压 + 后台带宽令牌桶 + Range 去重 + 对冲读）、三池 `ComputeExecutor` + 每 `2048` 行 `Interrupt()`、渐进式写背压 + Compaction 抖动、64-bucket `LogHistogram` 滚动延迟热力图（Grafana Prometheus `_bucket` + 内置 JSON/ASCII/HTML）、Query/Fetch 拆分 `QueryProfile`、慢查询环与全链路 `tracing` Span。
- [x] **Slice 12（Vortex 式可扩展存储与前端无关统一查询 IR）**：逻辑 `DType` 与物理 `Encoding` 解耦（100% 兼容 `AttrValue`）、`kcol v2` 自描述可组合 `Layout Tree` + 采样自适应压缩 + `min_reader_edition` + Late Materialization + 块级 CRC、极薄前端无关 `Expr` / `LogicalPlan` / `ColumnBatch`（零外部 SQL 解析依赖，支持 `ORDER BY`、`SUM/AVG/MIN/MAX`、Kleene 三值 `NULL`、`ReadSnapshot`、`Catalog/TableId`）、结构化错误码 `KLM-xxxx` + `"Did you mean?"` 友好提示 + `open(":memory:")` 极简 DX。
- [x] **Slice 13（单查询资源防爆护栏 + ES 式分级熔断器 + 系统自省虚表 `__sys_*`）**：分配前熔断器（词项展开/正则 DFA/`top_k`/扇出/剩余内存预检）、单查询硬护栏（`max_memory_per_query`/`max_rows_to_read`/`max_bytes_to_read`/`max_execution_ms`/`max_result_rows`）、只读虚拟表 `__sys_namespaces` / `__sys_segments` / `__sys_memory_pools` / `__sys_slow_queries` / `__sys_usage` / `__sys_heatmap`（零拷贝 Arrow/Polars/DuckDB SQL 直查）。
- [x] **Slice 14（轻量列统计 HLL NDV + MCV + 代价引导物理规划器 + `EXPLAIN [ANALYZE]`）**：`kcol v1/v2` Footer 内嵌 ~1 KiB 10-bit HLL NDV + Top-16 MCV + `null_fraction` + `min/max`；Binder → Logical Optimizer → Cost-Guided Physical Planner 三段式解耦（取代散落 `<= 256`/`<= 512` 魔数阈值）；`table_stats` / `explain` / `explain_scan` 与 Python `db.explain(..., analyze=...)` 树状估算 vs 实际行数与 IO 剖析。
- [x] **Slice 15（不可变 `ColumnId: u32` 与在线安全 Schema 演进）**：WAL 保持按列名无锁写入、`ColumnId` 仅在 Manifest CAS/Compaction 分配、上限 `256` 高频提升列 + `_overflow` 动态列，历史 `as_of` 按 epoch 映射安全隔离，彻底杜绝 `RENAME` / `DROP+ADD` 错读。

### Phase 3B：百万/千万级冷查性能与 Agent 长期记忆护城河（Slices 16–19）
- [x] **Slice 16（端到端 2C2G 全流式 Compaction + `KRBQ` 分区 Bloom 剪枝 + `warm`/`pin`/`multi_query`）**：全链路流式合并 + `5 MiB` 限速 Multipart 上传（`100k×768d` 实测 `VmHWM = 244.3 MiB < 256 MiB`，稳态 `90.0 MiB`）；`KRBQ` Flag `1 << 3` 80B/分区 Bloom + 时间摘要将 `1M × 768d` `1%` 过滤召回由 `0.830` 拉至 **`1.0000`** 并裁剪 **`85.4%`** 无关分区（兼容在线 `RENAME COLUMN`）；新增 `warm_namespace`、`pin_namespace`/`unpin_namespace`/`pinned_namespaces`、`multi_query` 及 Python 同步/异步 SDK。
- [x] **Slice 17（Agent 双时间轴 + 原子 `supersede` + 条件批量 DML + ACT-R 衰减）**：半开 `[valid_from_ms, valid_until_ms)` 与 `as_of` 构成真 2D 双时间轴（未启用时 `docs.kcol` 严格 `0 B` 开销）；单 WAL 原子 `WalOp::Supersede`（保旧事实无损向量支持历史 `AtMs` 向量查）+ 跨 Compaction/冷重启持久 `idempotency_key` + `lineage`；一致性快照 `delete_where`/`patch_where`（Kleene `NULL` 安全、`limit <= 50k`、`1,000` 条分块 WAL、保向量）；两阶段有界 `AccessBuffer`（`4,096` 条 + RAII `AccessFlushGuard`）支撑 ACT-R 访问强化衰减且**读路径 `0` OSS PUT**；全量同步/异步 Python SDK，Rust **123/123** + Python **22/22** 全绿。
- [x] **Slice 18（嵌入式轻量图记忆 `edges.kcol` + 命名多向量空间）**：可选列式 CSR 边表 `edges.kcol`（`KEDG v1`，Forward/Reverse CSR + 实体/关系有序字典 + CRC32 Verify-on-Read，无图严格 **`0 B`** 开销），支持双时间轴 1–2 跳子图扩展、Minor L0 LSM 边墓碑隔离（`compact_full` 自动清理）、独立 `upsert_edges`/`delete_edges`/`expand_graph` 与 `BM25 + Vector + Graph` 三路 RRF（支持 `seed_from_hits`）；新增 `Document.named_vectors`（单 Namespace 最多 `8` 异构维度空间、`vec.{name}.idx` + `docs_vec.{name}.bin`）、加权 `multi_vectors` RRF 与跨 `patch`/`patch_where`/`supersede`/`branch`/`restore` 完整保留，冷查单空间对 `flat-sq8-v1` 与 `ivf-rabitq-v1` 均实证严格 **`0 B`** 触碰无关向量空间/全文/边表；全量同步/异步 Python SDK，Rust **130/130** + Python **23/23** 全绿（零新增外部 crate 依赖）。
- [x] **Slice 19（千万级冷查：`tantivy-split-v2` `Hotcache` + 两级 `KRBQ v2`/`AVX-512` + 分块 AEAD BYOK 加密）**：Quickwit 式 `tantivy-split-v2`（`KSPL v2` `Hotcache` + `16 KiB` 块缓存 + `SegmentedBlockCache`/`ft_blocks/` 独立驱逐，实测 `2.07 MiB` `ft.idx` 冷 BM25 仅下载 **`4.69%`**、`Hotcache = 20.5 KiB`，与 `tantivy-split-v1` 逐位一致且 `50k` 文档仅增 `+1.29%` 体积）；两级分层 `KRBQ v2` 突破 `nlist = 1024`（`1M × 768d` 头部仅 **`95.0 KiB`**、`L1=45, L2 nlist=2000`，首查冷下仅 **`17.31 MiB / 3,475 MiB` (`0.50%`)**、耗时 **`49.14 ms`**、`Recall@10 = 1.0000`）+ 4 核确定性逐字节一致 Pass 2（`1M` 流式构建 **`33.03 s`**, `VmHWM = 56.5 MiB`）+ 运行时 `AVX-512 VPOPCNTDQ` 与 `rebalance_krbq_partitions`；纯 Rust `KENC v1` `64 KiB` AES-256-GCM（`AES-NI` + NIST SP 800-38D KAT + 租户/键/块强 AAD + 流式 Multipart 加密）完整保留 HTTP `Range` 冷查（加密 `.kseg v2` 仅下 `17.56%`）并支持密钥轮换与瞬间租户级加密销毁；全量同步/异步 Python SDK，Rust **137/137** + Python **24/24** 全绿（零新增外部 crate 依赖，Phase 3B 全面收官）。

### Phase 3C：零守护进程运维工具与 ClickHouse 级回归堡垒（Slices 20–21，Phase 3 全部收官）
- [x] **Slice 20（零守护进程诊断运维工具 `kallima-cli`）**：单静态二进制 `target/release/kallima`（**`24 MiB`**，零新增外部 crate 依赖）直连 `:memory:` / `local://`（自动兼容 Rust 与 Python `/objects` 目录布局）/ `oss://` / `s3://` / `cos://`，强制禁用后台写并提供全链路 HBase `hbck2` 式 `--dry-run` 安全预演（`16` 条只读/`--dry-run` 命令实证 **100% 逐字节零写入**），覆盖 `namespaces`/`inspect`/`fsck [--deep|--fast] [--repair --dry-run]`/`sweep-orphans`/`compact`/`snapshots`/`restore`/`query --profile`/`explain --analyze`/`heatmap --html`/`slow-queries`/`sys __sys_*`/`prometheus`、`KENC v1` BYOK、确定性退出码（`0/1/2/3`）与 `--format table|json`；Rust **142/142** + Python **24/24** 全绿。
- [x] **Slice 21（ClickHouse 式声明式回归套件 + SQLancer/OOM Fuzz + Failpoints + Golden 矩阵 + 公网横评）**：数据驱动 `tests/regression/` 共 **`182` 条 `.ktest` + `.reference`**（`0_fast`: `160`、`1_matrix`: `10`、`2_chaos`: `12`，PR CI 仅 **`30.28 s`**）；SQLancer 120 轮三层 Kleene 逻辑重言式与剪枝差分 Fuzzer + `24` 轮逐点 OOM 注入（`0` 崩溃/`0` 损坏/`0 B` 内存预留泄漏/`0` FD 泄漏，并顺带修复 `DeltaOverlay` 析构计数归零）；编译门控 `storage::fault_inject` 覆盖全链路写/合并/Multipart 中止/缓存重命名 `ENOSPC`/`429`·`503`/1-bit 静默翻转；永久冻结 `tests/fixtures/golden/` 全 `12` 组历史二进制格式（`328 KiB`，无损冷读 + 零停机升级）；提供可复现 `benchmarks/public/`（`bench_cohere_vector.py` `20k×768d` 冷查仅下 `3.17%`、`Recall@10 = 1.0000`；`bench_locomo_memory.py` 5 类 `60` 题 `Hit@5` 由 `56.7%` 跃升至 **`96.7%`**、旧/过期事实泄漏 **`0.0%`**）；Rust **153/153** + Python **24/24** 全绿（零新增外部 crate 依赖，Phase 3 全面收官）。

---

## P1：后续按需安排（进阶能力、发布流水线与重度回归）

- [ ] **可选 Namespace 级 `cluster_by` 段内聚簇排序**：按自定义低基数+时间键物理重排 `.kseg`（带 PK 二级映射与多段 `HeapMerge`，显式 opt-in，默认仍按 `doc_id` 零开销）。
- [ ] **自动化发布流水线（`.github/workflows/release.yml`）**：Tag 触发多平台 Python wheel（`manylinux_2_28 x86_64/aarch64`、`macOS arm64`、`sdist`）PyPI OIDC 发布 + `kallima-core` crates.io 发布 + 静态 `kallima-cli` Release。
- [ ] **定时 / 手动重度回归与性能防退化流水线（`.github/workflows/nightly-regression.yml`）**：全量 `tests/regression/1_matrix/`、`2_chaos/`、`--profile large-100k`/`1m`、热力图趋势防退化与阿里云 OSS 真云定时回归。
- [ ] **可选查询前端（基于 Slice 12 `LogicalPlan`/`Expr`，零内核重构）**：按需挂载轻量 SQL 前端、自定义高阶检索 DSL 或 DataFusion `TableProvider`。
- [ ] **平滑分布式扩展（「可小 · 可多 · 可大」三态合一，兼容千万级 Namespace 与单表十亿级）**：
  - **自适应两态 Sharding（`Manifest v4`）**：99.9% 小/中租户维持 `sharding = None`（零额外 RTT / 零迁移 / 沉睡 0 内存）；超大租户（`> 10M`）按需拆分 `N` 个逻辑 Shard（`hash(doc_id) % N`，单 Shard 控制在 `~5M–10M` 最佳甜点区），读路径并行 Scatter-Gather（Global RRF + 两阶段聚合 + HLL10 跨片归并），写路径按 `(ns_id, shard_id)` 无状态一致性哈希路由吃满 Group Commit；
  - **单段全流式 K-路归并 & 容量封顶**：将 `compact/mod.rs` 的 `suffix_live_docs: Vec<Document>` 升级为基于有序 `docs.kcol` 的 K-路流式归并迭代器；单段达容量上限自动封存为只读 Frozen Base Segment，并将 `KRBQ` `doc_id` 偏移放宽至 `u64`；
  - **存算彻底解耦的无状态弹性构建 Worker**：独立无状态 `kallima-worker`（可用 Spot 机 / K8s Job / Ray）通过对象存储原生条件写 Lease 租约认领脏 Shard 异步 Compaction，并支持 `1B+` 离线按 Shard 并行建库与零停机在线 Resharding；
  - **千万 Namespace 防翻车三红线**：① 严禁中心化全量元数据表（坚持无状态公式哈希路由 + 按需懒加载 Manifest LRU）；② 严禁全桶 `LIST` 扫脏（坚持事件驱动脏任务投递，沉睡租户 0 扫描）；③ 大表与小租户计算池/缓存/IO 物理隔离防噪声邻居。

---

## P2：Phase 4 生态拓展（按需推进）

- [x] **Slice 22（零守护进程 `stdio` MCP Server + Fail-Open Antigravity 生命周期 Hooks + 插件安装器）**：直接内置进单二进制 [`kallima-cli`](../crates/kallima-cli/Cargo.toml)（**`24 MiB`**，零新增外部 crate 依赖），提供 10 大 Agent 记忆工具（`memory_remember`/`recall`/`supersede`/`lineage`/`relate`/`graph`/`forget`/`namespaces`/`snapshot`/`stats`）、Fail-Open 可选 Embedding 桥接、Antigravity `SessionStart`/`PreInvocation`/`Stop` 严格 protojson 钩子与 `kallima mcp install --target antigravity|claude|codex`，完成本机真实 Antigravity 工作区联调（MCP 握手 `7.10 ms`、`PreInvocation` 召回 `23.94 ms`、故障 100% Fail-Open `{}`）。
- [ ] **TypeScript / Node.js 原生绑定（`napi-rs`）**：进程内调用 `KallimaEngine`。
- [ ] **Web Playground 与 Egress / 热力图交互看板** & **Python Agent 框架（LangGraph / Mem0）薄适配层**。

---

## 明确暂不做 / 架构边界（Non-Goals）

- ❌ 多步跨操作 OCC 读写事务（单 Namespace 单步原子 `upsert`/`patch`/`supersede`/`WriteCondition` 已覆盖核心诉求）
- ❌ 查询算子外存溢写（外存流式化优先聚焦 Compaction 构建路径）
- ❌ 独立常驻数据库 Server / Raft / Etcd / 悲观行级 2PL 锁 / 多表分布式 JOIN / 内核存储过程虚拟机
