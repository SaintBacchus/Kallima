# Kallima Roadmap & Backlog (`docs/ROADMAP.md`)

> 已交付特性至 Slice-37。[写时复制与在线分片计划](#cow-roadmap)已在隔离前缀通过固定路由的多 WAL 批写验证。
> 详细设计见 [ARCHITECTURE.md](../ARCHITECTURE.md)、[BENCHMARKS.md](../BENCHMARKS.md)、[SLICE_6_TO_10_DESIGN.md](SLICE_6_TO_10_DESIGN.md)、[SLICE_11_TO_21_DESIGN.md](SLICE_11_TO_21_DESIGN.md) 与 [COW_MANIFEST_DESIGN.md](COW_MANIFEST_DESIGN.md)。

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

## 生态接入与对象存储查询优化（Slices 22–33，已交付）

- [x] **Slice 22（零守护进程 `stdio` MCP Server + Fail-Open Antigravity 生命周期 Hooks + 插件安装器）**：直接内置进单二进制 [`kallima-cli`](../crates/kallima-cli/Cargo.toml)（**`24 MiB`**，零新增外部 crate 依赖），提供 10 大 Agent 记忆工具（`memory_remember`/`recall`/`supersede`/`lineage`/`relate`/`graph`/`forget`/`namespaces`/`snapshot`/`stats`）、Fail-Open 可选 Embedding 桥接、Antigravity `SessionStart`/`PreInvocation`/`Stop` 严格 protojson 钩子与 `kallima mcp install --target antigravity|claude|codex`，完成本机真实 Antigravity 工作区联调（MCP 握手 `7.10 ms`、`PreInvocation` 召回 `23.94 ms`、故障 100% Fail-Open `{}`）。
- [x] **Slices 23–27**　合并查询 Range、受控预取、按需读取正文页、跨段并行回填与全文检索。
- [x] **Slices 28–33**　按需加载词典与 TermInfo，合并段尾探测和正文元数据读取，缓存 FST 导航节点与短倒排表，从快速字段读取命中 ID。各项实现与实测见[架构第 11 节](../ARCHITECTURE.md)和[基准第 22–32 节](../BENCHMARKS.md)。

---

## P1：后续按需安排（进阶能力、发布流水线与重度回归）

- [ ] **可选 Namespace 级 `cluster_by` 段内聚簇排序**：按自定义低基数+时间键物理重排 `.kseg`（带 PK 二级映射与多段 `HeapMerge`，显式 opt-in，默认仍按 `doc_id` 零开销）。
- [ ] **自动化发布流水线（`.github/workflows/release.yml`）**：Tag 触发多平台 Python wheel（`manylinux_2_28 x86_64/aarch64`、`macOS arm64`、`sdist`）PyPI OIDC 发布 + `kallima-core` crates.io 发布 + 静态 `kallima-cli` Release。
- [ ] **定时 / 手动重度回归与性能防退化流水线（`.github/workflows/nightly-regression.yml`）**：全量 `tests/regression/1_matrix/`、`2_chaos/`、`--profile large-100k`/`1m`、热力图趋势防退化与阿里云 OSS 真云定时回归。
- [ ] **可选查询前端（基于 Slice 12 `LogicalPlan`/`Expr`，零内核重构）**：按需挂载轻量 SQL 前端、自定义高阶检索 DSL 或 DataFusion `TableProvider`。

<a id="cow-roadmap"></a>

### 大空间扩展与共享不可变段（Slices 34–46，本地验收通过）

[设计文档](COW_MANIFEST_DESIGN.md) · [故障与性能验收](../BENCHMARKS.md#cow-validation)。按以下顺序逐项验收，已交付项用勾标明。每个空间从单流开始，按实测压力分别扩展写入、存储和计算。千万条是测试档位，十亿级是目标规模。

#### A. 兼容性与根提交（设计第 2–4 节）

目标是在隔离的测试前缀完成可恢复的跨片原子写入。现有 Namespace 继续走 v3 路径。

- [x] **Slice-34　格式兼容与单流对照**。[兼容性与故障注入测试](../crates/kallima-core/tests/manifest_compatibility.rs)验证 v1 至 v3 清单仍可读，未知版本或必需能力阻止写入、恢复和清扫。[MinIO 对照](../BENCHMARKS.md#slice-34)验证单流路径不增加路由请求。
- [x] **Slice-35　稳定哈希与不可变目录**。[路由测试](../crates/kallima-core/src/storage/routing/tests.rs)冻结哈希向量和半开区间编码，验证范围无重叠、无空洞，拆合后未涉及范围的键归属不变。[MinIO 验证](../BENCHMARKS.md#slice-35)核对写入页数及旧根读回。
- [x] **Slice-36　编号根提交与检查点**。用条件创建发布完整目录视图。[故障测试](../crates/kallima-core/src/storage/root_chain/tests.rs)与 [MinIO 验证](../BENCHMARKS.md#slice-36)覆盖并发提交、响应丢失、检查点恢复和旧编号迟到写入。结果不明时保留对象。
- [x] **Slice-37　固定路由的多 WAL 合批**。并行准备载荷，统一根提交。[批写测试](../crates/kallima-core/src/routed/tests.rs)与 [MinIO 实测](../BENCHMARKS.md#slice-37)验证跨片批写、条件写与 `supersede` 在部分上传失败、重试和冷启动后仍整批可见或整批不可见。

#### B. 共享读取、回收与在线切换（依赖 A，设计第 4、5、7 节）

先在固定拓扑验证读写等价与回收安全。通过 Slice-40 后才进入既有空间的升级演练。

- [x] **Slice-38　跨流读快照与版本覆盖**。固定根、各流截点和读时间。[单流对照](../crates/kallima-core/src/routed/tests/oracle.rs)核对点查、分页、计数、Patch、删除与 TTL。[MinIO 验证](../BENCHMARKS.md#slice-38)覆盖冷续页与游标过期。
- [x] **Slice-39　共享段查询与归并**。[双段对照](../crates/kallima-core/src/routed/tests/search.rs)验证每段只调度一次、截断前屏蔽旧版本、全文全局统计、RRF、聚合与过滤。[WikiSplit 与 MinIO 实验](../BENCHMARKS.md#slice-39)另测向量 Recall@10。
- [x] **Slice-40　可达性 GC 与发布隔离**。[故障测试](../crates/kallima-core/src/storage/root_chain/tests/gc.rs)及[读者与代际验证](../crates/kallima-core/src/routed/tests/reads.rs)覆盖固定快照、保留窗口、恢复、未决任务和同名重建。[MinIO 实验](../BENCHMARKS.md#slice-40)验证保护集合零误删、清扫竞争与中断接管。
- [x] **Slice-41　v3 首次升级与故障接管**。[故障测试](../crates/kallima-core/src/storage/root_chain/tests/upgrade.rs)和[真实压实段对照](../crates/kallima-core/src/routed/tests/upgrade.rs)覆盖写入与封存竞争、未知回执和冷接管。[MinIO 记录](../BENCHMARKS.md#slice-41)核对两种顺序下的用户序号和文档集合。
- [x] **Slice-42　手动在线拆分与归并**。[写入竞争](../crates/kallima-core/src/routed/tests/topology.rs)和[持久化测试](../crates/kallima-core/src/storage/root_chain/tests/topology.rs)覆盖两种胜出顺序、冷恢复、检查点与清扫。[MinIO 实测](../BENCHMARKS.md#slice-42)按前台与控制器分别核算历史段流量、最长写入间隔、P99 与根提交冲突。

#### C. 后台整理、并行构建与自适应扩容（设计第 6 节）

有界归并可在固定拓扑上先开发。启用自动拆分前，必须证明持续写入下的历史整理能够收敛。

- [x] **Slice-43　流式归并与容量封顶**。[多段压实测试](../crates/kallima-core/tests/bounded_compaction.rs)覆盖行数、字节上限、写冲突与上传故障。KRBQ 可读旧 32 位与新 64 位 ID 偏移。[跨流回收测试](../crates/kallima-core/src/routed/tests/compaction.rs)核对完整批次与旧快照。[MinIO 对照](../BENCHMARKS.md#slice-43)记录分段开销。
- [x] **Slice-44　后台资源预算与背压**。在[手动拆合负载](../BENCHMARKS.md#slice-44)下分别核算前台、控制器和整理流量。验证磁盘背压、恢复限速与积压消退。[并发测试](../crates/kallima-core/src/routed/tests/maintenance.rs)验证取消、失败和前台获胜时资源归还。
- [x] **Slice-45　无状态并行构建与接管**。复用根提交、任务保护和有界建段，先做离线整批发布，再用本地多容器模拟跨机压实。注入 Worker 退出和过期令牌提交，验证每份输入只生效一次，扩缩进程无需搬迁历史段。[本机进程与容器实验](../BENCHMARKS.md#slice-45)和[故障测试](../crates/kallima-core/src/routed/tests/workers.rs)已通过。本次按本机隔离容器验收，真实跨机压实留作后续验证。
- [x] **Slice-46　自动拆合与规模验收**。实验接口按已提交负载的连续窗口、双水位和冷却期调整目录。[自动拆合测试](../crates/kallima-core/src/storage/root_chain/tests/adaptive.rs)覆盖单键热点、根饱和、整理积压、代际变更和丢失回执。[MinIO 对照](../BENCHMARKS.md#slice-46)覆盖真实读写、单个千万条空间的负载回放、同前缀一万个沉睡空间与本机多容器接管。
- [ ] **真实跨机验证**。补测 Slice-45 和 46 在独立主机上的并行压实、跨机接管和扩缩容，记录网络故障、长时间持续写入下的积压、资源和前台尾延迟。当前本机模拟未覆盖主机故障域。

**共同约束**　按需缓存活跃目录，按事件分配任务，隔离大、小租户的 CPU、缓存和 I/O 预算。禁止为沉睡空间常驻目录、扫描全桶寻找脏任务或维护全量租户路由表。持久化和 GC 的每次改动都需确定性故障测试与集合校验。独立多流提交和跨 Namespace 零复制克隆另行设计。

<a id="lazy-roadmap"></a>

### 按需恢复与有界读取（Slices 47–58）

[设计与逐项准入标准](COW_MANIFEST_DESIGN.md#lazy-roadmap)。保留现有物化模型作为对照，单列冷开、首读与完整扫描成本。

- [x] **Slice-47　轻量恢复与惰性快照**。[只读快照测试](../crates/kallima-core/src/routed/tests/lazy.rs)和[升级测试](../crates/kallima-core/src/routed/tests/upgrade.rs)覆盖根退役、不可见旧版本与依赖损坏。[千万条同参对照](../BENCHMARKS.md#slice-47)分开记录快照可用、首读和完整物化成本。
- [x] **Slice-48　持久化主键索引与点读**。[根提交与分页定位](COW_MANIFEST_DESIGN.md#point-index)覆盖旧段和已归并文件，支持按输入顺序批量读取。[千万条点查和段数对照](../BENCHMARKS.md#slice-48)记录首条、末条、未命中及构建成本。
- [x] **Slice-49　增量写入与条件判断**。[按批读取](../crates/kallima-core/src/routed/working_set.rs)关联 ID，维护精确的存活配额统计。[同根对照](../BENCHMARKS.md#slice-49)分开验证条件写的准备和提交。
- [x] **Slice-50　增量验证 WAL 与 KRUN**。写者可显式开启[同一检查点内的校验复用](COW_MANIFEST_DESIGN.md#proof-reuse)。[逐对象对照](../BENCHMARKS.md#slice-50)覆盖追加、压实、切换和冷开。
- [x] **Slice-51　流式扫描、分页与聚合**。[原根续页、按 ID 归并和分组外排](COW_MANIFEST_DESIGN.md#lazy-scan)通过全量模型对照。分别记录[首屏与逐行全扫](../BENCHMARKS.md#slice-51)。
- [x] **Slice-52　分区全文检索**。[按快照计算全局 BM25](COW_MANIFEST_DESIGN.md#routed-bm25)，支持正文词项和短语。[千万条冷、热查询](../BENCHMARKS.md#slice-52)分别核对倒排流量和正文回填。
- [x] **Slice-53　分区向量检索**。[按候选读取向量、跨段精排与混合排名](COW_MANIFEST_DESIGN.md#routed-vector)。[六组真实语料对照](../BENCHMARKS.md#slice-53)逐组核对召回与精确回退。
- [ ] **Slice-54　固定资源的规模验收**。千万、亿和十亿级分别实测，核对积压与长尾。
- [x] **Slice-55　减少全文查询的远程读取**。在[同一快照按内部词典读 FST 并复用未命中段的统计](COW_MANIFEST_DESIGN.md#sparse-body)。[千万条同根对照](../BENCHMARKS.md#slice-55)记录零命中和单命中的冷、热开销。
- [x] **Slice-56　跨段词项裁剪与全局语料统计**。[在 KPI 内按词项组织分段过滤器](COW_MANIFEST_DESIGN.md#text-pruning)，复用符合快照可见性的精确统计。[同批千万条文本对照](../BENCHMARKS.md#slice-56)核验冷、热查询的物理访问段数和评分。
- [x] **Slice-57　高频词与 Top-K 提前终止**。[按词频和正文长度分组](COW_MANIFEST_DESIGN.md#text-impacts)，按精确分数跳过低分组的 ID 页。[同批千万条高频词实测](../BENCHMARKS.md#slice-57)对照完整评分、冷查、热查和回填。
- [x] **Slice-58　批量正文回填**。[主键页批读、相邻帧合并与跨段并行](COW_MANIFEST_DESIGN.md#batch-hydration)保留逐页校验和快照边界。[同根千万条实测](../BENCHMARKS.md#slice-58)分别记录检索、回填及合计开销。

<a id="build-search-roadmap"></a>

### 构建、召回与对象存储成本（Slices 59–68）

[设计和准入标准](COW_MANIFEST_DESIGN.md#build-search)按常规引擎、Python SDK 和实验路由分别验证。[Issue #2](https://github.com/SaintBacchus/Kallima/issues/2) 提供复测线索。每项使用当时的主线重新跑对照，逐项验收。Slice-54 和真实跨机验证仍独立保留。

- [x] **Slice-59　KCOL 顺序解压与压实**。[逐块供给全文构建，统计旧段时跳过正文](COW_MANIFEST_DESIGN.md#kcol-build)。[同参千万条实测](../BENCHMARKS.md#slice-59)记录首次构建与旧段归并的耗时、流量和峰值内存。
- [x] **Slice-60　中英文分词版本升级**。[保留构词字和否定词，验证 Python 的 Jieba 选项与旧段迁移](COW_MANIFEST_DESIGN.md#tokenizer-upgrade)。[公开语料实测](../BENCHMARKS.md#slice-60)后保留原默认值，双语 v2 和英文词干 v2 均按需启用。
- [x] **Slice-61　精排向量行缓存**。[常规查询复用不可变段的精确行](COW_MANIFEST_DESIGN.md#rerank-cache)。[1024、1536 维实测](../BENCHMARKS.md#slice-61)覆盖冷查、同题、换题和驱逐。
- [x] **Slice-62　向量扫描与候选选择**。[按行号检查可见性，减少热查全排序](COW_MANIFEST_DESIGN.md#vector-cpu)。[零 HTTP 对照](../BENCHMARKS.md#slice-62)包含首组未达标记录和两次独立复测。
- [ ] **Slice-63　高维向量与过滤探测**。[以精确召回约束分区数和早停](COW_MANIFEST_DESIGN.md#probe-recall)。[63A 至 63G](../BENCHMARKS.md#slice-63a) 已完成单段对照和分项优化。自适应探测仍需显式启用，缩减过滤探测时观察到召回损失。
- [x] **Slice-64　Range 并发与串行依赖**。[按延迟、独立请求数和资源预算调度](COW_MANIFEST_DESIGN.md#range-scheduling)。[直连与延迟对照](../BENCHMARKS.md#slice-64)保留固定 4 默认值。
- [x] **Slice-65　大词典和内部多段**。[按页读取词项信息，减少普通全文查询回退](COW_MANIFEST_DESIGN.md#large-term-info)。[逐词典实测](../BENCHMARKS.md#slice-65)记录下载下降和额外请求的代价。
- [x] **Slice-66　受预算约束的并行建索引**。[分别验证全文和向量的扩展效率](COW_MANIFEST_DESIGN.md#parallel-index-build)。[单线程、四线程和同档版本实测](../BENCHMARKS.md#slice-66)含资源与加载状态差异。[Review-6](../BENCHMARKS.md#review-6)修复混合检索的冷热差异。
- [x] **Slice-67　离线批量导入**。[并行生成不可变段，整批原子发布](COW_MANIFEST_DESIGN.md#bulk-import)。[两组导入实测](../BENCHMARKS.md#slice-67)限定实验路由的空 v4 根。
- [x] **Slice-68　RaBitQ 位宽与分区统计**。[对照 1-bit 和 4-bit，补齐不同加载状态的统计](COW_MANIFEST_DESIGN.md#rabitq-observability)。[同参位宽实测](../BENCHMARKS.md#slice-68)后保留默认 4 位。

### 检索与规模验证计划

[Review-8 至 11、Slice-69 至 78 的依据与准入](SCALE_AND_SEARCH_PLAN.md)包括 TrajectDB 源码对照和 Slice-63G 请求回放。各档实测、使用边界和未通过项见[远程检索与导入实测](REMOTE_RESULTS.md)。

- [x] **Review-8 至 11**　查询参数校验、精排计时、路由候选与回退计数、空导入错误分类。
- [x] **Slice-69**　建立两种公开数据在单段、自动、4 段和 16 段上的基线，保留 DBpedia 自动三段召回低于目标的记录。
- [ ] **Slice-70 / 71**　段并发和精排行落盘已提供显式开关。热查、换题或重开退化，未满足扩大默认范围的门槛。
- [ ] **Slice-72 / 73**　标量摘要裁剪和多词上界调度可显式启用。标量空结果在发布构建中减少 95.6% 的冷下载，但全匹配 P95 超过退化预算。千万条多词样例没有有效跳段。
- [ ] **Slice-74**　官方输入检查和分层边界测试已加入，待真实 Cohere Medium 百万档。
- [ ] **Slice-75 / 76**　提供可恢复的分组导入与隔离 KSEG 的带索引首次发布。检查点规模、直接从 KRUN 并行建全文与向量索引、GC 并发仍需验证。
- [ ] **Slice-77 / 78**　已复测千万条加万个沉睡空间的有限混写与进程接管。更长的混合负载、亿级和十亿级档、真实跨机故障域待补。
- [x] **Slice-79**　[跨段共享扩探预算](COW_MANIFEST_DESIGN.md#shared-ivf)。DBpedia 自动三段的主集与确认集召回均达到 95%，中文维基和过滤组结果不变。[同参对照](REMOTE_RESULTS.md#slice-79)后保留显式开关。
- [x] **Slice-80**　[2 位 FastScan 与远程精排上限](COW_MANIFEST_DESIGN.md#two-bit-fastscan)。DBpedia 维持 95% 以上的精排召回，冷查下载低于 18 MiB。[同参对照](REMOTE_RESULTS.md#slice-80)同时记录关闭精排的召回损失。新编码需显式启用并重新建段。
- [x] **Slice-81**　[原向量精排跨段共享](COW_MANIFEST_DESIGN.md#shared-ivf-rerank)。DBpedia 逐题精排结果不变，原向量 Range 减少 49.41%。[同参验证](REMOTE_RESULTS.md#slice-81)中热查尾延迟超预算，保留显式开关。
- [x] **Slice-82**　[强一致读的 S3 单页探测](COW_MANIFEST_DESIGN.md#s3-head-page)。DBpedia 热查从 3 次 LIST 减为 1 次，P95 配对改善 30.79%，单题多下载 51,329 B。[同参验证](REMOTE_RESULTS.md#slice-82)后默认仍为 128 键。
- [x] **Slice-83**　[强一致热查减少元数据下载](COW_MANIFEST_DESIGN.md#compact-s3-head)。相同 256 键页长下，DBpedia 热查保持 1 次 LIST，下载从 53,560 B 降至 1,283 B。部分 P95 超出预算，保留显式开关。[验证与回退成本](REMOTE_RESULTS.md#slice-83)。

### [后续规划与准入标准](SCALE_AND_SEARCH_PLAN.md#slice-84-90)

- [x] **Slice-84**　[同题复用共享精排候选](COW_MANIFEST_DESIGN.md#reuse-ivf-window)。DBpedia 强一致热查 P95 六轮配对改善 29.53%，仍为一次 LIST。[分组、压缩、换题与重开对照](REMOTE_RESULTS.md#slice-84)中部分场景超过预算，保留显式开关。
- [x] **Slice-85**　[冷查合并与 2 位 IVF 物理重排](COW_MANIFEST_DESIGN.md#cluster-ivf)。[三组对照](REMOTE_RESULTS.md#slice-85)中，DBpedia 旧段减少 5.75% 请求，未达目标。重建后减少 28.80%，冷查 P95 配对下降 15.94%。两项默认关闭，构建前须先升级读取方。
- [ ] **Slice-86**　[受控自适应调度](REMOTE_RESULTS.md#slice-86)已支持退让与限流恢复。DBpedia 冷查 P95 改善不足，中文维基退化，维持固定并发默认值。
- [ ] **Slice-87**　[百万级 GloVe](REMOTE_RESULTS.md#slice-87)已核对 200 道题及三组可见范围的精确真值。原始配置无过滤召回低于 95%，Cohere Medium 未取得。
- [x] **Slice-88**　[千万条一小时混写](REMOTE_RESULTS.md#slice-88)核对 360 次读取和 120 条回执。仅覆盖增量回收，3 GiB 引擎配置下进程峰值超过 5 GiB，需继续优化读取放大。
- [ ] **Slice-89**　[1、2、4 路容器](REMOTE_RESULTS.md#slice-89)发布、重试、分裂保护与接管协议通过，亿级并行构建和真实跨机吞吐待测。
- [ ] **Slice-90**　[本机千万档](REMOTE_RESULTS.md#slice-90)的 11 项全文恢复预算通过。亿级和十亿级、含向量的按需读取与跨机接管未验收。
- [ ] **Slice-91**　[低维 2 位 IVF 受限扩探](REMOTE_RESULTS.md#slice-91)。自动五段 4 倍探测下冷查和换题召回均达标，单段 4 倍未达标。额外网络代价较高，默认倍率为 1。

<a id="slice-92-115"></a>

### [按需读取、规模与生产准入](SCALE_AND_SEARCH_PLAN.md#slice-92-115)

- [x] **Slice-92**　[读视图准备时间与传输归因](REMOTE_RESULTS.md#slice-92)。千万档 14 对操作、93,744 次请求逐项对平，独立混合冷查仍有 15,475 次请求。
- [x] **Slice-93**　[按 ID 读取正文](REMOTE_RESULTS.md#slice-93)。千万档带向量首条冷查从 1,884.98 降至 45.47 MiB，换段时需要补读。
- [x] **Slice-94**　[无损向量按行合并读取](REMOTE_RESULTS.md#slice-94)。首条向量侧车仅读 152 B，批次 14 个请求，逐个读 32 个。
- [x] **Slice-95**　[向量索引按需打开](REMOTE_RESULTS.md#slice-95)。已有本地无损列时，向量首查下载 474.23 → 40.05 MiB，复查一次 LIST。首查请求放大与点读耗时回退单列。
- [x] **Slice-96**　[统一内存记账](REMOTE_RESULTS.md#slice-96)。千万条只读进程峰值 1,010.70 MiB，最大采样计费差额 955.99 → 140.95 MiB。向量复查仍有 4,814 次请求。
- [x] **Slice-97**　[磁盘配额与进程重开](REMOTE_RESULTS.md#slice-97)。受管逻辑峰值 511.94 MiB，含暂存预留峰值 511.997 MiB。实际块分配峰值 512.69 MiB。
- [x] **Slice-98**　[流式压实与发布恢复](REMOTE_RESULTS.md#slice-98)。千万条三轮均从 100 段重写成 101 段，耗时中位数 411.76 秒，含预留账本峰值 629.23 MiB。20 万与 100 万档耗时有回退。
- [x] **Slice-99**　[空间级向量导航](REMOTE_RESULTS.md#slice-99)。五段冷查目录请求 5 → 1，4 倍无过滤总请求 967.70 → 963.70。召回、选叶、精排一致，默认倍率冷查均值有回退。
- [x] **Slice-100**　[可选的全局探测与终止](REMOTE_RESULTS.md#slice-100)。五段 4 倍冷查平均 963.70 → 892.50 请求，冷查与换题召回 97.7% / 97.3%。未达扩大默认范围的延迟目标。
- [x] **Slice-101**　[固定分区的物理读取顺序](REMOTE_RESULTS.md#slice-101)。探测和精排量不变，冷查请求下降 18.01%，下载增加 0.94%，主场景热查 P95 退化 8.67%。
- [ ] **Slice-102**　多级量化精排。
- [ ] **Slice-103**　全文跨段规划与 Block-Max WAND。
- [ ] **Slice-104**　混合全局 Top-K 与延迟回填。
- [ ] **Slice-105**　千万条完整混写复测。
- [ ] **Slice-106**　空闲释放。
- [ ] **Slice-107**　多租户公平性。
- [ ] **Slice-108**　十万沉睡空间。
- [ ] **Slice-109**　百万沉睡空间。
- [ ] **Slice-110**　可接管的构建工作进程。
- [ ] **Slice-111**　亿级并行构建。
- [ ] **Slice-112**　真实跨机接管。
- [ ] **Slice-113**　十亿档分级实测。
- [ ] **Slice-114**　长稳与故障注入。
- [ ] **Slice-115**　发布准入与成本。

---

## P2：Phase 4 生态拓展（按需推进）

- [ ] **TypeScript / Node.js 原生绑定（`napi-rs`）**：进程内调用 `KallimaEngine`。
- [ ] **Web Playground 与 Egress / 热力图交互看板** & **Python Agent 框架（LangGraph / Mem0）薄适配层**。

---

## 明确暂不做 / 架构边界（Non-Goals）

- ❌ 多步跨操作 OCC 读写事务（单 Namespace 单步原子 `upsert`/`patch`/`supersede`/`WriteCondition` 已覆盖核心诉求）
- ❌ 查询算子外存溢写（外存流式化优先聚焦 Compaction 构建路径）
- ❌ 独立常驻数据库 Server / Raft / Etcd / 悲观行级 2PL 锁 / 多表分布式 JOIN / 内核存储过程虚拟机
