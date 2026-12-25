# Kallima Benchmarks & Test Suite Specification

> 测试规模可随机器调整，同一组对比的条件必须固定。**2 vCPU / 2 GiB RAM** 是低配参考，历史数据沿用当时的测试条件。

---

[Review-8 至 11 与 Slice-69 至 78 进展](docs/REMOTE_RESULTS.md)包含真实多段召回、MinIO 每请求加 20 ms 的 LanceDB 冷热查与换题对照、TrajectDB 本地索引、全文和流式导入验证。未通过项在[路线图](docs/ROADMAP.md)保留。

[Slice-79 的多段探测对照](docs/REMOTE_RESULTS.md#slice-79)复用两套 99,000 行索引，单列原版、每段固定扩探与共享预算的召回、冷查和热查。

[Slice-83 元数据下载](docs/REMOTE_RESULTS.md#slice-83)固定两组页长 256，对比实际传输字节与解压后的 XML，另列只启用 gzip、只使用 WAL 分组的端点响应及跨客户端回退验证。

[Slice-85 冷查请求](docs/REMOTE_RESULTS.md#slice-85)分别对比同一物理索引上的读取策略和相同 WAL 重建后的分区布局。按逻辑编号核对每个分区、摘要、反向映射和精排行。分项统计段尾、向量目录、叶、原向量和正文，`ivf_base_gap_bytes` 与 `ivf_extra_gap_bytes` 分别计入原有及新增的叶间隙字节。

[Slice-84 热查尾延迟](docs/REMOTE_RESULTS.md#slice-84)以 Slice-82 的 256 键单页强读为基线，分别报告同题、换题与过滤查询。原测法和同步起跑的 1、8 客户端实验分开统计。新增 `ivf_window_hits` 记录候选复用，`head_gzip_bytes` 和 `head_gzip_ns` 记录已解压探测页的线上字节及解压耗时。

[Slice-82 强一致元数据读取](docs/REMOTE_RESULTS.md#slice-82)仅改变原生 S3 探测页的键数上限，分别核对冷热 LIST 请求、响应体字节、读延迟、峰值 RSS 及逐题有序结果。

[Slice-81 跨段共享精排](docs/REMOTE_RESULTS.md#slice-81)在同一份 2 位索引上核对原向量 Range、总流量、精排召回及冷热时延。

[Slice-80 的 4 位和 2 位 FastScan 对照](docs/REMOTE_RESULTS.md#slice-80)复用上轮输入和探测预算，分别核对索引体积、实际分区下载、原向量精排和关闭精排时的召回。

## 1. 测试机资源与运行档位

在仓库根目录运行 `python3 scripts/dev.py` 查看有效 CPU、内存和默认设置。Linux 下综合 CPU 亲和性、主机资源和 cgroup v1/v2 限额。每个构建任务或 Rust 测试线程按一个可见 CPU 和 1 GiB 内存估算，取较小的并发数，至少 1。用 `CARGO_BUILD_JOBS` 和 `RUST_TEST_THREADS` 分别覆盖。引擎的运行时配置独立生效。

`python3 scripts/dev.py bench` 在至少 4 CPU 且内存至少 8 GiB 时运行 `full`，其他机器运行 `lite`。命令行 `--profile` 优先于环境变量 `KALLIMA_BENCH_PROFILE` 和自动选择。直接执行 `kallima-bench` 仍默认运行 `lite`。

**版本对比固定相同参数**。优先在同一台机器交替运行，固定构建模式、档位、数据集、随机种子、查询序列、并发、缓存状态、网络延迟、带宽和重复次数。复测历史 `lite` 数据用 `python3 scripts/dev.py bench --profile lite`，并记录资源和覆盖项。跨机器复测还要列出双方实际 CPU 和内存。档位或条件不同的结果分开列出。

| 档位 | 进程 RSS 参考 | Suite 1 全文文档数 | Suite 1 向量规模 | 单独运行 `--suite scale` 默认命名空间数 |
| :--- | ---: | :--- | :--- | ---: |
| `lite` | < 512 MiB | 1k / 10k / 50k | 1k / 10k / 50k × 768d，10k × 1536d | 10,000 |
| `full` | < 2 GiB | 1k / 10k / 50k / 100k | 1k / 10k / 50k / 100k × 768d，10k × 1536d | 50,000 |

### 低内存环境建议

1. **流式数据生成与逐个释放**：构造 1 万～10 万个沉睡 Namespace 时，必须逐个或小批量写入对象存储后立刻释放内存，**严禁**在测试夹具中把所有文档/向量常驻堆内存。
2. **Compaction 并发度受控**：2C2G 下默认 `compaction_concurrency = 1`，单次 `IndexWriter` 内存预算严格限制在最小安全值（如 Tantivy `15 MiB`），避免多路并发建索引叠加触发 OOM。
3. **编译链接防 OOM 配置**：在 `.cargo/config.toml` 或 Cargo profile 中，为 2C2G 开发机提供低内存构建建议（`CARGO_BUILD_JOBS=2`、`debug = "line-tables-only"` 或 `debug = 0` 降低链接器峰值内存，dev/bench 阶段不开 fat LTO）。
4. **量化优先**：向量评估默认把 `f16`（体积减半）与 `sq8`（体积降为 1/4）纳入一等测试项。以 `50k × 768d` 为例：`f32` 约 `150 MiB`，`f16` 约 `75 MiB`，`sq8` 仅 `37.5 MiB`，在 2C2G 机器上优势巨大。

---

## 2. 核心评估指标体系（Metrics Matrix）

所有候选组件（全文库、向量库）与整机版本均按以下 5 大类指标采集并输出标准 JSON + Markdown 报表。

### 2.1 Scale-to-Zero 与资源效率（核心护城河）

| 指标 ID | 说明 | 采集方式 | `lite` (2C2G) 目标 | `full` 目标 |
| :--- | :--- | :--- | :--- | :--- |
| `rss_idle_baseline_mib` | 空载服务常驻 RSS | `/proc/self/status` (`VmRSS`) | `< 35 MiB` | `< 35 MiB` |
| `rss_idle_dormant_ns_mib` | 存在 `10k`（`full`: `100k`）沉睡 Namespace 且全部卸载后的常驻 RSS | 沉睡完成 + 触发空闲卸载后采样 `VmRSS` | `< 60 MiB` | `< 100 MiB` |
| `rss_per_hot_ns_mib` | 每打开 1 个 Hot Namespace（`10k docs × 768d`）的 RSS 增量 | 打开 16 个 Hot Namespace 取平均斜率 | `< 10 MiB`（`f16`/`sq8`） | `< 8 MiB` |
| `storage_amplification` | `.kseg` 归档体积 / 原始文本与 `f32` 向量体积 | 对比原始 JSON/f32 字节数与对象存储实际字节数 | `< 0.75x` | `< 0.70x` |
| `cold_object_ops` | 单次冷启动发往对象存储的 GET / LIST 请求数（无未合并 WAL） | `InstrumentedObjectStore` 计数器 | `<= 2`（manifest + kseg） | `<= 2` |

### 2.2 冷 / 温 / 热延迟与构建性能（Latency）

所有延迟指标均记录 **`P50` / `P95` / `P99`**（单位：`ms`）：

| 指标 ID | 场景描述 | 2C2G 目标基线（`10k docs × 768d`） |
| :--- | :--- | :--- |
| `lat_hot_bm25_p99` | Hot 态纯 BM25 + 标量过滤 + TTL（Top-10） | `< 8 ms` |
| `lat_hot_vec_p99` | Hot 态纯向量检索 + 标量过滤 + TTL（Top-10） | `< 10 ms` |
| `lat_hot_hybrid_p99` | Hot 态混合检索（BM25 + Vec + Filter + RRF + Time-Decay） | `< 18 ms` |
| `lat_warm_reopen_p99` | 本地磁盘已有缓存、内存句柄已卸载后的二次唤醒并查询 | `< 25 ms` |
| `lat_cold_local_p99` | Local FS 冷启动（拉取 + 解包/mmap + 首次查询） | `< 40 ms` |
| `lat_cold_sim_s3_p99` | 延迟注入模拟 S3（50ms TTFB + 50 MB/s 限速）冷启动 | `< 180 ms` |
| `lat_write_durable_p99` | 单次 Upsert（10 docs）经 Conditional Put WAL 落盘 | `< 15 ms` (Local) |
| `lat_compact_10k_ms` | `10k docs` Namespace 全量 Compaction 耗时与峰值 RSS | `< 2500 ms`，峰值增量 `< 64 MiB` |

### 2.3 检索质量与 Agent 记忆语义（Quality & Correctness）

| 指标 ID | 说明 | 合格门禁 |
| :--- | :--- | :--- |
| `vec_recall_at_10_unfiltered` | 无过滤场景相对精确 `f32` 暴力扫描的 Recall@10 | `>= 0.98` (`f16`), `>= 0.95` (`sq8`/ANN) |
| `vec_recall_at_10_sel10` | **10% 选择率**标量+TTL 过滤下的 Recall@10 | `>= 0.96` |
| `vec_recall_at_10_sel1` | **1% 高选择率**标量+TTL 过滤下的 Recall@10（检验图索引过滤塌陷） | `>= 0.95` |
| `hybrid_bilingual_ndcg10` | 中英混合记忆语料上混合检索（RRF）的 nDCG@10 | 高于单路 BM25 与单路向量 |
| `memory_semantics_pass` | TTL 过期零泄漏、Time-Decay 半衰期单调性、LWW 更新与删除即不可见 | `100%` 通过 |

### 2.4 并发安全与故障恢复（Concurrency & Durability）

运行 `python3 scripts/dev.py cargo test -p kallima-core --lib -- governance::tests` 验证容量为 1 的计量 LRU 淘汰后仍执行 QPS 和下载限额，并检查容量耗尽和过期恢复路径。

运行 `python3 scripts/dev.py cargo test -p kallima-core --test time_travel_and_schema --test regression_runner` 验证持久化与历史视图。测试覆盖 Manifest 已落盘后丢响应、读回结果不可知时冷开与 fsck、恢复快照后的位图隔离、分页所需 WAL 已回收，以及克隆期间源 Manifest 或 WAL 消失。

| 指标 ID | 说明 | 合格门禁 |
| :--- | :--- | :--- |
| `single_flight_get_count` | 64 并发请求同时打向 1 个冷 Namespace 时，对象存储实际 GET 次数 | 严格 `= 1` |
| `occ_concurrent_loss` | 8 并发写入者抢写同一 Namespace（各写 50 批）后的文档丢失数 | 严格 `= 0` |
| `crash_recovery_loss` | 已返回 200 的写入在强制重启 / 清空本地缓存后的丢失数 | 严格 `= 0` |
| `delete_ns_leaked_objects` | `DELETE /v1/namespaces/{ns}` 完成后对象存储与本地缓存残留对象数 | 严格 `= 0` |

### 2.5 单人工程与编译体验（Solo-Dev Ergonomics on 2C2G）

| 指标 ID | 说明 | 2C2G 目标 |
| :--- | :--- | :--- |
| `clean_build_secs` | `CARGO_BUILD_JOBS=2 cargo build --release` 全新编译耗时 | `< 180 s`（2C2G） |
| `build_peak_rss_mib` | 编译与链接过程峰值内存（防止 2C2G 链接器 OOM） | `< 1.4 GiB` |
| `binary_size_mib` | Release 单二进制（strip 后）体积 | `< 35 MiB` |

---

## 3. 标准化数据集规格（Deterministic & Reproducible）

为保证任何机器都能零外部下载、确定性复现测试结果，内置确定性数据生成器（固定随机种子 `seed = 20261219`）：

1. **语料组成（中英双语 Agent 记忆风格）**：
   - 50% 英文技术/事实短文本（30–120 tokens，含实体名、版本号、错误码等精确词项，考验 BM25）；
   - 50% 中文对话/偏好/事件记忆（30–120 字符，考验中文分词与混合检索）；
   - 每个文档附带结构化标量属性：`category`（10 类枚举，便于 10% 选择率测试）、`user_bucket`（100 桶，便于 **1% 高选择率**测试）、`importance`（`1..=5` 整数）、`verified`（布尔）、`created_at_ms`（分布在过去 90 天内）、`expires_at_ms`（10% 已过期、20% 短期 TTL、70% 永不过期）。
2. **向量生成（簇状语义分布，避免纯均匀白噪声失真）**：
   - 纯均匀随机向量会导致 ANN 索引退化失真；生成器采用 **Gaussian Mixture 聚类分布**（如 64 个主题中心 + 局部扰动 + L2 归一化），并与文本主题标签弱关联，真实模拟语义嵌入空间的邻域结构。
3. **Ground Truth 计算**：
   - 对每组查询集（100 条 query），预先用精确 `f32` 全量暴力扫描（配合同一套标量+TTL 谓词）算出精确 Top-10 与 Top-100 作为 Recall 真值基准。

---

## 4. 四层测试套详细设计

### Suite 1：基础组件选型微基准（`crates/kallima-bench` — 选型拍板专用）

**执行时机**：选定默认组件前，在同一档位和同一台机器上复测所有候选，记录有效资源与峰值开销。

#### 1A. 全文 + 标量过滤横向评测
对比实现同一 `FullTextIndex` trait 的候选：
- **Candidate F1**：`Tantivy`（标准多文件目录 + `tar.zst` 打包解包）
- **Candidate F2**：`Tantivy`（自定义单文件 Split `Directory`，免解包直接 `pread`/mmap）
- **Candidate F3**：`SQLite FTS5`（`rusqlite` bundled 单文件 + B-Tree 标量列 + trigram/分词器）

**评测矩阵**：`1k` / `10k` / `50k` docs（每档单测完成后立即释放内存）
**重点观察**：索引构建时间与峰值 RSS、落盘文件体积、冷打开耗时、Hot/Warm 查询延迟、中英文混合检索效果、高并发只读共享开销。

#### 1B. 向量检索横向评测
对比实现同一 `VectorIndex` trait 的候选：
- **Candidate V1**：`FlatSimd-f32`（纯 Rust 精确基线）
- **Candidate V2**：`FlatSimd-f16`（纯 Rust 半精度，体积减半）
- **Candidate V3**：`FlatSimd-sq8`（纯 Rust 8-bit 标量量化，体积 1/4）
- **Candidate V4**：`USearch`（可选 feature，HNSW `f16` / `i8` + `view()` mmap + `filtered_search`）
- **Candidate V5**：`IVF-SQ8`（纯 Rust 质心 + 倒排桶，面向 `>= 50k` 大租户备选）

**评测矩阵**：
- `lite`（2C2G）：`1k × 768d`、`10k × 768d`、`50k × 768d`、`10k × 1536d`
- `full` 追加 `100k × 768d`
**重点观察**：构建耗时、文件体积、`mmap` 冷打开耗时、无过滤 / 10% 过滤 / 1% 过滤三档下的 `P99` 延迟与 `Recall@10`、编译时间与二进制体积增量。

#### 组件选型打分决策规则
- 分别报告各档位的编译和运行峰值，结合部署目标、吞吐和召回评估默认依赖。
- `N <= 50k` 档位下，优先选择**冷打开最快 + 1% 过滤召回 >= 0.95 + 体积最小 + 零 FFI 痛点**的组合作为 v0.1 默认内核。

---

### Suite 2：功能、记忆原语与一致性回归套（`tests/correctness`）

每次 `cargo test` 必跑（2C2G 下 `< 15s`，峰值内存 `< 128 MiB`），采用确定性时钟（可注入 `Clock` trait）避免 `sleep` 导致测试脆弱：

1. **混合检索与排序语义**：
   - 纯 BM25、纯 Vector、BM25+Vector RRF、纯 Filter 四种模式全覆盖；
   - 标量过滤全算子（`Eq/Ne/Gt/Gte/Lt/Lte/In/And/Or/Not`）与类型边界测试；
   - 中英文查询分词命中验证。
2. **Agent 记忆原语**：
   - **TTL 即时遗忘**：推进虚拟时钟跨过 `expires_at_ms` 后，即使尚未 Compaction，查询结果也必须为 0 条；
   - **TTL 物理回收**：触发 Compaction 后，验证新 `.kseg` 的 `doc_count` 与文件体积确已物理剔除过期文档；
   - **Time-Decay 单调性**：相同文本与向量的两条记忆，较新记录在开启 `time_decay` 后严格排在较旧记录之前，且衰减系数符合 $2^{-\Delta t / H}$ 解析值误差 `< 1e-5`。
3. **一致性与故障注入**：
   - **WAL OCC 冲突**：绕过本地互斥锁模拟双节点并发 `PutMode::Create`，验证冲突检测、增量重放与零丢失；
   - **Compaction ETag 冲突**：并发两个 Compactor 同时提交，验证只有一个成功、另一个安全放弃并清理孤立段、数据完好；
   - **崩溃恢复与无状态重启**：写入数批 WAL（含未 Compact 数据）-> 销毁整个本地缓存目录与 Engine 实例 -> 重建 Engine 冷启动，验证所有已确认写入 100% 可检索；
   - **Namespace 彻底删除**：删除后读写返回明确状态，对象存储前缀下 `list` 结果为空。

---

### Suite 3：Scale-to-Zero 多租户与缓存压力套（`benches/scale_to_zero`）

专门验证 Kallima 核心差异化卖点，内置 **Latency-Injected ObjectStore**（可精确模拟云对象存储 TTFB 与带宽）：

1. **海量沉睡测试（Dormant Memory Proof）**：
   - `lite`：流式创建 `10,000` 个 Namespace（每个 50–200 条文档），完成 Compaction 后触发空闲卸载，持续观测 `VmRSS`，验证沉睡租户几乎零内存占用；
   - `lite-100k`（可选 2C2G 极限验证）：流式创建 `100,000` 个轻量 Namespace（每个 20 条文档），同样验证 `VmRSS < 100 MiB`。
2. **Zipf 冷热混合压测**：
   - 在 `10,000` 个租户上按 Zipf($s = 1.2$) 分布发起 60 秒混合读写，配置 `max_hot_namespaces = 64`、`max_disk_bytes = 256 MiB`（强制触发频繁 Warm 卸载与 Disk LRU 淘汰）；
   - 验证：进程 RSS 曲线收敛不泄漏、Disk 占用不突破水位线、无 FD 文件描述符泄漏（采样 `/proc/self/fd`）、无数据损坏。
3. **Single-Flight 防击穿压测**：
   - 64 个并发协程同时查询同一个沉睡 Namespace（在 Latency-Injected ObjectStore 上设置 `TTFB = 80ms`），断言实际对象存储 GET 请求数严格等于最小预期值（manifest 1 次 + kseg 1 次）。

---

### Suite 4：端到端成本与能力对比报告（Phase 3/4）

面向开源发布（`README.md` 与 Web Playground 看板），基于相同工作负载（如 `10,000` 个 Agent 租户、99% 沉睡、1% 活跃）输出可复现的对比数据：
- 常驻内存占用对比（Kallima Scale-to-Zero vs 传统常驻内存引擎）；
- 月度云主机 + 对象存储估算成本对比；
- 冷启动延迟分布曲线（Hot / Warm / Cold-Local / Cold-S3）。

---

## 5. 推进节奏（Benchmark-Driven v0.1）

1. **Step 1（已完成）**：`ARCHITECTURE.md` + `BENCHMARKS.md` + `AGENTS.md` 确立纯嵌入式 5 层 SPI 契约与 2C2G 指标红线。
2. **Step 2（已完成）**：完成 `kallima-core` SPI 与 `kallima-bench`（Suite 1），已在 `CARGO_BUILD_JOBS=2` 下完成全候选实测并拍板 v0.1 默认组件（见第 6 节）。
3. **Step 3（已完成）**：基于拍板组件完成纯嵌入式核心引擎 `KallimaEngine`（`storage` WAL/编号不可变 Manifest CAS/`.kseg` + OpenDAL 原生 OSS/COS `x-oss-forbid-overwrite` -> `cache` Single-Flight/Hot & Disk LRU -> `compact` 零放大延迟 GC -> `engine`）、Suite 2 正确性与 Chaos 故障注入单测、以及 Suite 3 万级多租户 Scale-to-Zero 实测（见第 7 节）。

---

## 6. Suite 1 实测记录与 v0.1 组件选型拍板

> 测试命令：`CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench [--features ann-usearch] -- --profile lite`
> 实测关键资源指标（Slice 4 启用 Layer 0 运行时硬件 SIMD：`avx2+fma+f16c`）：
> - **纯 Rust Release 二进制体积**：`8.6 MiB`（不含云 OSS 驱动） / `17 MiB`（含 Tantivy + SQLite FTS5 + S3 + OpenDAL 原生 OSS/COS）；开启 `ann-usearch` 需额外 C++11 工具链（增量编译 `+234s`）。
> - **全程峰值内存（`VmHWM`）**：**`320.0 MiB`**（远低于 2C2G `512 MiB` 预算红线）。

### 6.1 Suite 1A：全文 + 标量过滤实测结果

| Engine | Docs | Build ms | Size KiB | Open ms | EN P50/P99 ms | ZH P50/P99 ms | 1% Flt P99 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sqlite-fts5-v1` | 10,000 | 312.1 | 6,816.0 | 0.46 | 3.43 / 4.57 | 3.44 / 4.42 | 6.21 |
| **`tantivy-split-v1`** | 10,000 | 442.7 | 786.6 | **0.30** | **0.29 / 0.83** | **0.29 / 0.67** | **0.36** |
| `tantivy-tar-zst-v1` | 10,000 | 487.5 | **267.4** | 2.29 | 0.29 / 0.37 | 0.29 / 0.38 | 0.26 |
| `sqlite-fts5-v1` | 50,000 | 1,676.9 | 33,560.0 | 0.50 | 18.19 / 28.27 | 15.36 / 22.15 | 33.12 |
| **`tantivy-split-v1`** | 50,000 | 1,924.7 | 11,235.3 | **0.34** | **1.36 / 1.62** | **1.22 / 1.69** | **1.21** |
| `tantivy-tar-zst-v1` | 50,000 | 1,995.4 | **3,446.7** | 23.66 | 1.36 / 1.70 | 1.21 / 1.39 | 1.28 |

**选型结论（全文）**：选定 **`tantivy-split-v1`** 作为 v0.1 默认全文内核（并保留 `sqlite-fts5-v1` 作为可选 feature 参照）：
- 对比 `sqlite-fts5-v1`（50k docs）：冷打开更快（`0.34 ms` 零解包直 mmap）、中英文 BM25 快 **13×–17×**、1% 标量过滤快 **27×**。
- 对比 `tantivy-tar-zst-v1`：冷/温打开免解压目录，快 **69×**（`0.34 ms` vs `23.66 ms`），且在本地磁盘缓存中仅占 1 个文件句柄/inode。

### 6.2 Suite 1B：向量检索实测结果（Cosine Top-10，Active SIMD ISA = `avx2+fma+f16c`）

| Engine | Scale | Build ms | Size MiB | Open ms | All P99 ms | Rec@10 | 10% P99 / R | 1% P99 / R |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat-f32-v1` | 10k×768 | 45.6 | 29.43 | 1.76 | 3.32 | 1.000 | 0.63 / 1.00 | 0.07 / 1.00 |
| `flat-f16-v1` | 10k×768 | 51.3 | 14.78 | 1.69 | 1.89 | 0.998 | 0.58 / 1.00 | 0.06 / 1.00 |
| **`flat-sq8-v1`（默认）** | 10k×768 | **70.4** | **7.53** | 1.76 | **1.35** | **0.992** | **0.57 / 0.99** | **0.05 / 0.99** |
| **`ivf-sq8-v1`（K-Means++）** | 10k×768 | **377.2** | **7.90** | 2.65 | **0.41** | **0.992** | **0.61 / 0.99** | **0.04 / 0.99** |
| `flat-f32-v1` | 50k×768 | 260.9 | 147.15 | 9.20 | 19.99 | 1.000 | 5.26 / 1.00 | 0.29 / 1.00 |
| `flat-f16-v1` | 50k×768 | 276.3 | 73.91 | 18.79 | 18.03 | 0.996 | 7.17 / 1.00 | 0.59 / 1.00 |
| **`flat-sq8-v1`（默认）** | 50k×768 | **365.6** | **37.67** | 9.68 | **9.23** | **0.972** | **3.72 / 0.98** | **0.24 / 1.00** |
| **`ivf-sq8-v1`（K-Means++）** | 50k×768 | **1,257.4** | **38.43** | 12.35 | **3.01** | **0.972** | **3.71 / 0.98** | **0.23 / 1.00** |
| `flat-f32-v1` | 10k×1536 | 89.3 | 58.73 | 1.73 | 8.59 | 1.000 | 1.13 / 1.00 | 0.06 / 1.00 |
| `flat-f16-v1` | 10k×1536 | 102.1 | 29.43 | 1.86 | 3.81 | 0.998 | 1.03 / 1.00 | 0.06 / 1.00 |
| **`flat-sq8-v1`（默认）** | 10k×1536 | **140.3** | **14.86** | 1.74 | **2.56** | **0.980** | **0.62 / 1.00** | **0.07 / 1.00** |
| **`ivf-sq8-v1`（K-Means++）** | 10k×1536 | **672.8** | **15.52** | 3.05 | **1.92** | **0.980** | **0.78 / 1.00** | **0.06 / 1.00** |
| *(历史对照) `usearch-f16-v1`* | 50k×768 | 81,244.3 | 81.00 | 10.65 | 2.79 | — | 14.36 / 0.48 | 50.87 / 0.97 |

> *注：Slice 4 同步修正了 `dataset.rs` 的合成簇噪声维度缩放（由固定逐维 `0.25` 修正为 `0.65 / sqrt(dim)`，使 `768d/1536d` 合成簇保持与真实语义嵌入一致的簇内余弦相似度 `0.70–0.85`）。表中为单级索引原始 `Rec@10`；在完整 `KallimaEngine` 查询中，默认开启两阶段 `docs_vec.bin` 无损 `f32` 重排（`rerank_exact=true`），可进一步将量化召回拉升至 **`0.99–1.00`**。*

**选型与 Slice 4 SIMD 加速结论（向量）**：
1. **硬件 SIMD 全线提速 3×–18.5×（零 C++ 依赖、零 `-C target-cpu` 绑死）**：
   - `flat-f16-v1` 经硬件 `F16C` (`_mm256_cvtph_ps`) 提速 **17.1×**（`32.41 ms -> 1.89 ms`）；
   - `flat-sq8-v1` 经 `AVX2+FMA` 32 维展开提速 **5.7×–8.4×**（`10k×768d` `10.63 ms -> 1.35 ms`，`50k×768d` `52.38 ms -> 9.23 ms`，`10k×1536d` `21.61 ms -> 2.56 ms`）；
   - `flat-f32-v1` 提速 **3.0×**（`9.86 ms -> 3.32 ms`）。
2. **`ivf-sq8-v1` 正式成为 50k+ 大租户一等纯 Rust 引擎**：
   - 经 SIMD 确定性 K-Means++ 质心初始化与空簇分裂，`10k×768d` 构建时间由 `6,994 ms` 降至 **`377.2 ms`**（提速 **18.5×**），无过滤 P99 降至 **`0.41 ms`**（比 `flat-sq8-v1` 再快 **3.3×**），`50k×768d` 构建仅 **`1.26 s`**（比 C++ `usearch-f16` 的 `81.2 s` 快 **65×**）、无过滤 P99 **`3.01 ms`** 且召回与全量 `flat-sq8-v1` 持平（`0.972` / `0.992`）；
   - 配合选择率过滤自适应探测与 `<= 15%` 精确 allow-set 快路径，1% 过滤 P99 仅 **`0.04–0.23 ms`**（比 `usearch-f16` 的 `50.87 ms` 快 **220×**）。
3. **默认内核维持 `flat-sq8-v1` + `rerank_exact = true`**：小中租户（`< 20k`）零聚类构建成本且 `1.35 ms` 亚两毫秒查询；超大单租户（`>= 20k–50k+`）可零停机一键切换 `vector_engine = "ivf-sq8-v1"`，经下次 Compaction 无损重建。

---

## 7. Suite 3 实测记录：万级多租户 Scale-to-Zero 与云存储验收

> 测试命令：`CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite scale --profile lite`
> 测试配置：`10,000` 个独立 Namespace（头部 `256` 个已合并 `.kseg` 段 + 长尾 `9,744` 个 `.wal` 租户），`max_hot_namespaces = 64`，`max_disk_bytes = 6 MiB`（故意小于 `.kseg` 总大小以压测本地磁盘 LRU 淘汰），2 个 Tokio 工作线程（模拟 2C2G 环境）。

### 7.1 Suite 3A：万级休眠 Namespace 资源占用与 Single-Flight 防惊群

| 指标项 | 实测值 | 2C2G 红线目标 | 结论 |
| :--- | ---: | ---: | :--- |
| **休眠 Namespace 总数** | **`10,000`** | `>= 10,000` | 流式构建 **`25.99 s`** 完成（Slice 5 `docs.kcol` 提速） |
| **全程峰值进程内存（`VmHWM`）** | **`336.6 MiB`**（Suite 1+3 连跑） / `97.3 MiB`（单跑 Suite 3） | `< 512 MiB` | 稳定低于 2C2G 红线 |
| **休眠态活跃句柄与数据结构** | **`0` 个常驻句柄** | `0 B / dormant ns` | 卸载后 0 活跃 Reader / 0 额外 FD |
| **进程打开 FD 数（初始 / 休眠 / 压测后）** | **`7 / 7 / 7`** | 无 FD 泄漏 | `mmap` 建立后立即释放 `File` 句柄，64 个热租户亦保持 **0 额外 FD** |
| **64 并发 Single-Flight 冷唤醒（模拟 48ms S3 GET）** | **P50 `109.7 ms` / P99 `116.8 ms`** | 合并为 1 次拉取 | 历史版本为 `1 LIST + 2 GETs`。使用代际标记后首次冷开另需一次 GET |

### 7.2 Suite 3B：Zipf($s=1.2$) 万租户混合负载延迟分布（2,000 Ops，`.kseg v2` + `docs.kcol`）

每个查询请求均执行完整的 **中英双语 BM25 + 128d `flat-sq8-v1` SIMD 向量检索 + `docs.kcol` Bitmap/ZoneMap 前置过滤 + RRF 融合 + 7 天半衰期 Time-Decay + TTL 强校验**：

| 路径 / 缓存分层 | 命中次数 | P50 延迟 | P95 延迟 | P99 延迟 |
| :--- | ---: | ---: | ---: | ---: |
| **Hot 热查询（RAM `mmap` + `DeltaOverlay`）** | 1,120 | **`0.23 ms`** | `0.31 ms` | **`0.39 ms`** |
| **Warm 温唤醒（`docs.kcol` O(1) 零 JSON 解析重开 `mmap`）** | 394 | **`1.18 ms`** | `1.49 ms` | **`1.84 ms`** |
| **Cold 冷唤醒（对象存储拉取 + 原子解包 / WAL 回放）** | 386 | **`0.62 ms`** | `2.45 ms` | **`2.68 ms`** |
| **无锁 Conditional Put WAL 增量写入** | 100 | **`0.36 ms`** | `1.16 ms` | **`1.63 ms`** |

- 压测期间共触发 **`10,746` 次 Hot LRU 卸载**，本地磁盘 LRU 淘汰由 `.kseg v1` 的 `350` 次骤降至 **`49` 次（减少 7.1× 磁盘淘汰抖动）**，零错误、零 FD 增长。

### 7.3 Slice 5 实测：`.kseg v2` (`KSG2`) + `docs.kcol` HTTP `Range` 按需冷查询下行流量节省

基于 `500 × 512d` 向量段（单 `.kseg v2` 体积 **`1,193 KiB`**）在空白本地缓存下的真实对象存储 `get_range` 计量（见 [columnar_and_range_cold.rs](crates/kallima-core/tests/columnar_and_range_cold.rs)）：

| 冷查询类型（空本地缓存冷启动） | 实际拉取组件 | HTTP `Range` 次数 | 实际下载字节 | 流量节省比例 |
| :--- | :--- | ---: | ---: | ---: |
| **冷态 `count` / `aggregate` / 列裁剪 `scan` / `get(no vec)`** | `Footer + docs.kcol` | **2** | **`10 KiB`** / 1,193 KiB | **节省 `99.1%`** |
| **冷态纯 `BM25` 全文检索** | `Footer + coalesced(docs.kcol + ft.idx)` | **2**（相邻合并） | **`20 KiB`** / 1,193 KiB | **节省 `98.3%`** |
| **冷态带标量过滤量化向量检索 (`rerank_exact=false`)** | `Footer + docs.kcol + vec.idx`（免 `ft.idx`/`docs_vec.bin`） | **3** | **`267 KiB`** / 1,193 KiB | **节省 `77.6%`** |
| **冷态增量写入 + 分层 LSM L0 Compaction** | 基线段 `S_0` 仅读 `docs.kcol` | **2** | **`14 KiB`** / 1,193 KiB | **节省 `98.8%`** |

### 7.4 云对象存储（阿里云 OSS / S3 / COS）一键实测命令

针对真实阿里云 OSS / AWS S3 / Cloudflare R2 / 腾讯云 COS 环境，`kallima-bench` 内置 7 步端到端验收套件（覆盖 `x-oss-forbid-overwrite` 原子冲突校验、4 写者并发 OCC、远端 `.kseg` Compaction、Cold / Warm / Hot 三级延迟实测与 `delete_namespace` 零残留清理）：

```bash
export KALLIMA_OSS_BUCKET="your-bucket"
export KALLIMA_OSS_REGION="oss-cn-hangzhou"
export KALLIMA_OSS_ACCESS_KEY_ID="LTAI..."
export KALLIMA_OSS_SECRET_ACCESS_KEY="..."

CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite oss-smoke
```

---

## 8. Suite 4 真云实测记录：新加坡百炼 `text-embedding-v4` (`1024d`) + 阿里云 `oss://kallima-sg`

> 测试命令：
> ```bash
> KALLIMA_OSS_BUCKET=kallima-sg KALLIMA_OSS_REGION=oss-ap-southeast-1 \
>   CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite real-cloud --max-budget-rmb 1.0
> ```
> - **真实嵌入模型**：阿里云百炼（新加坡 `dashscope-intl`）`text-embedding-v4`（`1024` 维），首次编码 `1,000` 条中英双语 Agent 记忆语料 + `50` 条标注查询仅消耗 **`45,172 tokens`（约 `¥0.0235 RMB`）**，压缩向量夹具自动持久化至 `oss://kallima-sg/bench-fixtures/bilingual_agent_1000_text-embedding-v4_1024d_v1.json.zst`（`5.04 MiB`），本次 Slice 1–5 复跑 **`0 tokens / ¥0.00`**。
> - **真实对象存储**：阿里云新加坡 `oss://kallima-sg`（`https://oss-ap-southeast-1.aliyuncs.com`，关闭版本控制，启用原生 `x-oss-forbid-overwrite: true` 条件写与 HTTP `Range` 部分拉取）。
> - **全程峰值进程内存（`VmHWM`）**：**`299.3 MiB`**（远低于 2C2G `512 MiB` 预算红线）。

### 8.1 Suite 4A-1：真实语义向量量化精度对比（`1,000 × 1024d` vs 精确 `f32` Oracle，`avx2+fma+f16c`）

| Engine | Size MiB | Build ms | Open ms | 无过滤 P99 | 无过滤 Rec@10 | 10% 过滤 P99 / R | 1% 过滤 P99 / R |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat-f32-v1` | 3.92 | 8.3 | 0.13 | **0.23 ms** *(v0.1: 3.61ms)* | 1.000 | **0.06 ms** / 1.00 | **0.03 ms** / 1.00 |
| `flat-f16-v1` | 1.97 | 8.6 | 0.16 | **0.16 ms** *(v0.1: 5.10ms)* | 0.998 | **0.05 ms** / 1.00 | **0.01 ms** / 1.00 |
| **`flat-sq8-v1`（默认）** | **1.00** | **9.4** | **0.16** | **0.19 ms** *(v0.1: 2.99ms)* | **0.962** | **0.05 ms** / 0.99 | **0.01 ms** / 1.00 |
| **`ivf-sq8-v1`（K-Means++）** | **1.13** | **38.4** *(v0.1: 385ms)* | **0.24** | **0.08 ms** *(v0.1: 0.54ms)* | **0.954** | **0.05 ms** / 0.99 | **0.03 ms** / 1.00 |

> **关键发现**：在真实 `text-embedding-v4` (`1024d`) 语义流形上，Slice 4 硬件 SIMD（`avx2+fma+f16c`）将单级无过滤 P99 压缩至 **`0.08–0.23 ms`**（较 v0.1 提速 **6.8×–31.9×**），K-Means++ `ivf-sq8-v1` 构建提速 **10.0×**（`385.3 ms -> 38.4 ms`）；启用默认两阶段 **`docs_vec.bin` 无损 `f32` SIMD 重排（`rerank_exact = true`）** 后，**`flat-sq8-v1` 与 `ivf-sq8-v1` 的真实百炼 `1,000 × 1024d` 召回均跃升至 `1.0000`（`max_f32_err = 1.79e-7`）**。

### 8.2 Suite 4A-2：端到端双语混合检索质量（50 条真值标注 Agent 记忆查询）

| 查询分组 | 检索模式 | Hit@1 | MRR@10 | Recall@10 |
| :--- | :--- | ---: | ---: | ---: |
| **A. 跨语言 / 零词面重叠改写（15 题，如英文搜中文记忆）** | BM25 Only (`tantivy-split-v1`) | 0.0% | 0.000 | 0.0% |
| **A. 跨语言 / 零词面重叠改写（15 题）** | Vector Only (`flat-sq8-v1` 1024d) | 66.7% | 0.744 | 86.7% |
| **A. 跨语言 / 零词面重叠改写（15 题）** | **Hybrid RRF (Score-Calibrated)** | **60.0%** | **0.680** | **86.7%** |
| **B. 精确故障单号 / 错误码 / 版本号（15 题，含同模板干扰项）** | BM25 Only (`tantivy-split-v1`) | 100.0% | 1.000 | 100.0% |
| **B. 精确故障单号 / 错误码 / 版本号（15 题）** | Vector Only (`flat-sq8-v1` 1024d) | 40.0% | 0.539 | 93.3% |
| **B. 精确故障单号 / 错误码 / 版本号（15 题）** | **Hybrid RRF (Score-Calibrated)** | **100.0%** | **1.000** | **100.0%** |
| **C. 双语自然问答 + 标量前置过滤（20 题）** | BM25 / Vector / **Hybrid RRF** | **100.0%** | **1.000** | **100.0%** |
| **全量 50 题汇总** | BM25 Only (`tantivy-split-v1`) | 70.0% | 0.700 | 70.0% |
| **全量 50 题汇总** | Vector Only (`flat-sq8-v1` 1024d) | 72.0% | 0.785 | 94.0% |
| **全量 50 题汇总** | **Hybrid RRF (BM25 + Vector)** | **88.0%** | **0.904** | **96.0%** |

### 8.3 Suite 4B：阿里云新加坡 `oss://kallima-sg` 真云冷启动、Single-Flight 与并发 OCC（Slice 1–5 复测）

| 评测项 | Slice 1–5 实测 | 对比 v0.1 基线 | 详细说明 |
| :--- | ---: | ---: | :--- |
| **`1k × 1024d` 远端 `.kseg v2` Compaction** | **`443.1 ms`** | `450.6 ms` | 上传 `4,673.8 KiB` 索引容器（含 `docs.kcol` + `docs_vec.bin`） |
| **`1k × 1024d` 64 并发 Single-Flight 冷唤醒** | **P50 `91.9 ms` / P99 `115.7 ms`** | `151.3 / 221.2 ms` | 历史版本为 `1 LIST + 2 GETs`。使用代际标记后首次冷开另需一次 GET |
| **`1k × 1024d` Warm 温唤醒 / Hot 混合查询 P99** | **`20.5 ms` / `1.25 ms`** | `19.0 ms / 2.61 ms` | Hot P50 `1.15 ms`（较 v0.1 提速 **2.1×**，且含无损 `f32` 重排） |
| **`10k × 1024d` 远端 `.kseg v2` Compaction** | **`431.7 ms`** | `3,194.6 ms` (**7.4× 快**) | `.kseg v2` 免对高熵 `40 MiB` `docs_vec.bin` 做无效 zstd，体积仅 `+0.5%` (`45.52 MiB`) |
| **`10k × 1024d` 阿里云 OSS 冷唤醒 / Warm 温唤醒** | **`291.3 ms` / `29.3 ms`** | `345.1 / 61.3 ms` (**2.1× 快**) | `docs.kcol` O(1) `mmap` 彻底消除 10k 文档 JSON 解析 |
| **`10k × 1024d` Hot 混合查询（全量 / 1% 过滤）P99** | **`5.06 ms` / `2.00 ms`** | `26.03 / 0.97 ms` (**5.1× 快**) | 全量 P50 `4.37 ms` / 1% 过滤 P50 `1.21 ms`（含默认两阶段无损 `f32` 重排） |
| **4 实例并发抢写同一 OSS Namespace（40 批 WAL）** | **`926.8 ms`** | `824.4 ms` | 真实触发 **`27` 次 HTTP 409** 冲突并自动重放收敛，**0 丢失** |
| **压测后临时 Namespace 物理清理** | **`0` 残留对象** | `0` 残留 | `ns/bench_cloud_*` 全部清空，保留共享 `bench-fixtures/` |

### 8.4 阿里云新加坡 `oss://kallima-sg` Slice 1–5 端到端功能矩阵实测

基于真实 `oss://kallima-sg` 与 `400 × 1024d` 真实百炼嵌入（单 `.kseg v2` 体积 **`1,865 KiB`**）及 Python SDK（`Polars` + `DuckDB` + 实时百炼 `text-embedding-v4`）全链路验收结果（见 [columnar_and_range_cold.rs](crates/kallima-core/tests/columnar_and_range_cold.rs)、[test_dataframe_and_primitives.py](python/tests/test_dataframe_and_primitives.py) 与 `kallima-bench --suite oss-smoke`）：

| 真云验收项（`oss://kallima-sg`） | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **冷态 `count` / `aggregate(tags, unwind)` / 列裁剪 `scan`** | 仅下载 **`10 KiB / 1,865 KiB` (`0.55%`)**，`2` 次 HTTP `Range` | 真实 OSS 下行流量节省 **`99.45%`** |
| **冷态纯 `BM25` 全文检索** | 仅下载 **`17 KiB / 1,865 KiB` (`0.96%`)**，`2` 次合并 `Range` | 真实 OSS 下行流量节省 **`99.04%`** |
| **冷态带过滤量化向量检索 (`rerank_exact=false`)** | 仅下载 **`383 KiB / 1,865 KiB` (`20.56%`)**，`2` 次 `Range` | 真实 OSS 下行流量节省 **`79.44%`**；同句柄升级 `rerank_exact=true` 按需拉取 `docs_vec.bin` 误差 `< 1e-5` |
| **增量 `patch`（保向量）+ `delete` + L0 分层 LSM Compaction** | `segments: 1 -> 2, merged=0, del_bitmaps=1`，仅写 **`7 KiB`**（vs `S_0 = 1,865 KiB`） | 真云 Compaction 写放大降低 **`266×`** |
| **Group Commit 并发合并写 (`group_commit_ms=60`)** | 12 路并发 `upsert` 合并为 **`1` 次真实 OSS `x-oss-forbid-overwrite` PUT** | `12×` 降低云对象存储 PUT 请求费用与 HTTP 409 冲突 |
| **跨租户克隆 `branch_namespace` & 孤儿文件巡检 `sweep_orphans`** | 零重建克隆多段 + `.del`（`398` docs）；真实解析 OSS XML `LastModified` 精准回收 `1` 个孤儿段 | 真实云端崩溃自愈与零成本 Agent 记忆分支 |
| **Python SDK 端到端（`Polars` + `DuckDB` + 实时百炼 `v4`）** | `oss://kallima-sg` 冷态 `Polars`/`DuckDB` 下行 `< 10%`；实时百炼 E2E 仅 `< 200 tokens`（`< ¥0.0001`） | 端到端零拷贝分析与实时向量化全链路通过 |
| **`kallima-bench --suite oss-smoke`（7 项全检）** | **7/7 PASS**（Cold `36.96 ms` / Warm `19.80 ms` / Hot P50 `0.48 ms`，Peak RSS **`22.1 MiB`**） | 清理后桶内测试命名空间 **`0` 残留对象** |

---

## 9. Phase 2（Slice 10）实测：`ivf-rabitq-v1` FastScan SIMD、`100k×768d` 与分区级 HTTP `Range` 冷查

> 测试命令：
> ```bash
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile large-100k
> KALLIMA_OSS_BUCKET=kallima-sg KALLIMA_OSS_REGION=oss-ap-southeast-1 \
>   CARGO_BUILD_JOBS=2 cargo test --release -p kallima-core --test ivf_rabitq_and_partition_range -- --nocapture
> ```
> - **硬件 SIMD 分发**：`avx2+fma+f16c`（`_mm256_shuffle_epi8` 16 向量并行 FastScan LUT + `F16C` 质心粗排 + 2 轮确定性 FWHT 正交旋转）。
> - **全程峰值内存（`VmHWM`）**：`--profile lite` **`339.0 MiB`**，`--profile large-100k`（含 `307 MiB` 测试夹具）**`418.3 MiB`**，均严守 2C2G `< 512 MiB` 预算红线。

### 9.1 Suite 1B 扩展实测：`ivf-rabitq-v1`（4-bit FastScan）与 `ivf-rabitq-1bit-v1`（32× POPCNT）对比

| Engine | Scale | Build ms | Size MiB | Open ms | All P99 ms | Raw Rec@10 | 10% P99 / R | 1% P99 / R | RSS MiB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat-sq8-v1`（默认） | `10k×768` | 74.0 | 7.53 | 2.02 | 1.62 | 0.992 | 0.65 / 0.99 | 0.07 / 0.99 | 116.1 |
| `ivf-sq8-v1` | `10k×768` | 372.6 | 7.90 | 3.03 | 0.53 | 0.992 | 0.66 / 0.99 | 0.05 / 0.99 | 123.6 |
| **`ivf-rabitq-v1`（4-bit FastScan）** | `10k×768` | 576.7 | **5.83** | 2.11 | **0.50** | 0.922 *(rerank: **1.000**)* | **0.51** / 0.97 | 0.31 / 0.95 | **116.4** |
| `ivf-rabitq-1bit-v1`（1-bit POPCNT） | `10k×768` | 508.4 | **1.78** | 1.34 | 2.20 | 0.544 *(rerank: **1.000**)* | 1.57 / 0.86 | 0.19 / 0.68 | 116.5 |
| `flat-sq8-v1`（默认） | `50k×768` | 361.9 | 37.67 | 10.24 | 8.60 | 0.972 | 4.58 / 0.98 | 0.19 / 1.00 | 192.8 |
| `ivf-sq8-v1` | `50k×768` | 1,289.2 | 38.43 | 15.73 | 4.65 | 0.972 | 4.92 / 0.98 | 0.26 / 1.00 | 254.6 |
| **`ivf-rabitq-v1`（4-bit FastScan）** | `50k×768` | 3,560.8 | **27.56** | **10.34** | **1.28** *(3.6× 快)* | 0.902 *(rerank: **1.000**)* | **3.26** / 0.93 | 1.91 / 0.98 | **218.1** |
| `ivf-rabitq-1bit-v1`（1-bit POPCNT） | `50k×768` | 3,029.2 | **8.36** | 11.24 | 3.17 | 0.428 | 1.65 / 0.64 | 2.35 / 0.85 | 201.4 |
| `flat-sq8-v1`（默认） | `10k×1536` | 161.7 | 14.86 | 2.24 | 3.53 | 0.980 | 0.87 / 1.00 | 0.06 / 1.00 | 216.7 |
| `ivf-sq8-v1` | `10k×1536` | 785.5 | 15.52 | 3.91 | 3.26 | 0.980 | 0.91 / 1.00 | 0.07 / 1.00 | 231.5 |
| **`ivf-rabitq-v1`（4-bit FastScan）** | `10k×1536` | 1,184.0 | **11.30** | **2.20** | **0.73** *(4.5× 快)* | 0.918 *(rerank: **1.000**)* | **0.81** / 0.98 | 0.54 / 0.95 | **217.2** |
| `ivf-rabitq-1bit-v1`（1-bit POPCNT） | `10k×1536` | 1,120.0 | **3.20** | **1.72** | 1.98 | 0.576 | **0.57** / 0.87 | 0.43 / 0.67 | 217.2 |
| `flat-sq8-v1`（`large-100k`） | `100k×768` | 736.5 | 75.34 | 25.01 | 18.15 | 0.978 | 11.04 / 0.99 | 0.72 / 1.00 | 320.2 |
| `ivf-sq8-v1`（`large-100k`） | `100k×768` | 2,037.7 | 76.48 | 31.55 | 5.53 | 0.978 | 11.41 / 0.99 | 0.81 / 1.00 | 418.3 |
| **`ivf-rabitq-v1`（`large-100k`）** | `100k×768` | 7,040.3 | **54.23** | **23.68** | **2.03** *(2.7× 快)* | 0.878 *(rerank: **1.000**)* | **3.15** / 0.91 | 1.41 / 0.97 | **344.9** |
| `ivf-rabitq-1bit-v1`（`large-100k`） | `100k×768` | 6,330.5 | **16.45** | **21.92** | 5.36 | 0.350 | 3.56 / 0.52 | 1.25 / 0.85 | **334.1** |

### 9.2 分区级 HTTP `Range` 冷向量检索、误差界裁剪与流式外排实测

基于 [ivf_rabitq_and_partition_range.rs](crates/kallima-core/tests/ivf_rabitq_and_partition_range.rs) 实测结果：

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **`10k × 512d` 冷态精确向量检索（`.kseg v2 = 22.77 MiB`）** | 仅下载 **`0.86 MiB`（`3.78%`）**，`47` 次合并 Range，8 次查询均达 **`Recall@10 = 1.0000`**，`max_f32_err < 1e-5` | 无需下载整份 `vec.idx` 与 `docs_vec.bin`，下行流量节省 **`96.22%`** |
| **阿里云新加坡 `oss://kallima-sg` 真云冷查（`1.5k × 1024d`, `6.93 MiB`）** | 仅下载 **`0.75 MiB`（`10.83%`）**，`40` 次 Range，端到端冷查 **`188.9 ms`**，**`Recall@10 = 1.000`**，`fsck` 健康 | 真云对象存储上节省 **`89.17%`** 下行流量且零对象残留 |
| **真实百炼 `text-embedding-v4`（`1,000 × 1024d`）冷态分区 Range** | 50 题均达 **`Recall@10 = 0.9940`**，**`max_f32_err = 1.79e-7`** | 真实语义嵌入分布下零精度损失 |
| **RaBitQ 理论误差界在线裁剪（Cosine / Dot / L2 三度量）** | 跳过 **`98.4%–98.7%`** 候选的精确 `f32` 向量读取，三度量重排后均达 **`Recall@10 = 1.0000`** | 大幅减少随机行 IO 与 CPU 重排开销 |
| **高选择率过滤器快路径（`<= 256` 命中）** | 跳过 **`100%`** `KRBQ` 分区下载，直读命中行 `docs_vec.bin` 实现 **`Recall@10 = 1.0000`** | 彻底消除 1% 过滤态冷查的分区放大 |
| **3 遍有界内存流式外排构建（`writer_memory_bytes = 512 KiB` vs `256 MiB`）** | 4-bit 与 1-bit 输出 `.krbq` 文件均 **`100%` 逐字节完全一致**，零临时 spill 文件残留 | 2C2G 低内存宿主机可安全构建百万级向量索引 |

### 9.3 百万向量组件基准

`CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile 1m` 在本地运行[向量后端与惰性读取器基准](crates/kallima-bench/src/bench_1m.rs)。当前实现使用可用并行度与 4 的较小值。下表保留 Slice 10 的历史单线程结果，使用 `avx2+fma+f16c` 和 `15 MiB` 写入预算。

- **构建范围**　程序流式生成 `1,000,000 × 768d` 合成单位向量并计算精确检索结果，然后直接调用向量后端。构建结束时采样的 `VmHWM` 是从进程启动至该时点的峰值，包含生成数据和计算基准答案。引擎写入、WAL 和压缩不在这一路径内。
- **读取范围**　程序把 `vec.idx` 和 `docs_vec.bin` 拼成一个本地文件，手工指定两段的偏移和长度，跳过完整 `.kseg` 的打包及元数据加载。首查从空分区缓存开始计时，包含读取粗索引头、分区检索和精确重排。操作系统页缓存未清空。后续查询复用同一读取器。
- **指标解释**　JSON 输出用 `measurement_scope`、`storage_backend` 和 `num_threads` 标明范围。原有 `*_download_*` 字段保留兼容，表示 `StorageConfig::Local` 返回的逻辑字节数或其占拼接文件的比例。远端 HTTP 延迟、计费流量和生产写入峰值需要单独测量。可对照本节上方的真实 OSS 小规模测试及下文的 `--suite compact-100k` 本地引擎测试。

| 历史实测指标 | 实测值 | 范围 |
| :--- | ---: | :--- |
| **流式外排构建耗时和产物体积** | **`160.00 s`** / **`532.1 MiB`** | 单线程构建 `ivf-rabitq-v1` 索引，原始 `docs_vec.bin` 占 `2,933.5 MiB` |
| **截至构建结束的进程峰值内存** | **`41.8 MiB`** | Linux `VmHWM` |
| **本地首次分区读取量** | **`31.20 MiB` / `3,465.6 MiB`（`0.90%`）** | 跳过本地文件的 `99.10%` |
| **本地首次查询延迟 / `Recall@10`** | **`71.13 ms`** / **`1.0000`** | 单次空分区缓存查询 |
| **20 题精确 `f32` 随机行重排平均 `Recall@10`** | **`1.0000`**（`max_f32_err = 1.79e-7`） | RaBitQ 误差界在线裁剪跳过 **`99.9%`** 候选的 `f32` 读取 |
| **温分区缓存 P50 / P99（含精确 `f32` 重排）** | **`26.61 ms` / `32.68 ms`** | 10% / 1% 过滤态 P99 **`19.71 ms`**（`R@10 = 0.960`）/ **`24.37 ms`** |
| **本地 `mmap` 全索引检索 All P50 / P99** | **`9.15 ms` / `13.68 ms`** | 百万级单机热检索稳定在 10 ms 级 |

---

## 10. Phase 3A（Slice 11）验证基线：运行时底座、非功能韧性与 2C2G 零回退回归

> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 峰值内存（`VmHWM`）** | **`323.8 MiB`**（较 Slice 10 `339.0 MiB` 下降 `15.2 MiB`，严守 `< 512 MiB`） | 引入统一 5 池 `MemoryManager`、隔离线程池、`SegmentedBlockCache` 与 9 条热力图零内存回退 |
| **热路径零回退（`50k × 768d`, `avx2+fma+f16c`）** | `ivf-rabitq-v1` All P99 **`1.02 ms`** / 10% Flt P99 **`1.50 ms`**；`tantivy-split-v1` 50k EN/ZH P99 **`1.77 / 1.76 ms`** | Per-2048 摊还中断检查与 `ObservabilityHub` 原子直方图对查询热路径零可见开销 |
| **统一内存 5 池 + 协作驱逐 + OOM 故障注入** | `runtime_foundation_and_observability` 6/6 全过（RAII 零泄漏、`BlockCache -> HotReaders -> ResourceExhausted` 严格逐级驱逐） | 任意路径受控返回 `ResourceExhausted`，无隐式进程级 OOM |
| **防扫描污染缓存 + 块级 Disk LRU（Metadata 高优）** | `bypass_cache=true` 顺序扫描 `0` 污染 Protected 热点；磁盘压力下仅驱逐冷 `partitions/p_*.bin`、`vec_header.bin`/`docs.kcol` 100% 留存 | 解决单大租户冷扫描冲垮全局热点与热表元数据反复重拉问题 |
| **`IoScheduler v2` 与 CPU 池物理隔离** | 16 路重复 Range 折叠为 `1` 次上游 GET（`15` 次去重命中）；后台令牌桶限速与 `< 5%` 对冲读通过；后台 CPU 100% 饱和时前台查询零排队且取消 `< 50 ms` | 前台 P99 与后台 Compaction / GC 彻底解耦 |
| **全链路可观测性与跨语言门禁** | Rust **81/81** + Python **16/16** 通过；Query/Fetch `QueryProfile`、慢查询环、9 条 64 桶热力图（JSON/ASCII/HTML）与单调 Prometheus `_bucket` 全绿 | 零外部部署一键定位 IO/CPU/缓存/重排瓶颈 |

---

## 11. Phase 3A（Slice 12）验证基线：自研 `KCOL v2` Layout Tree、前端无关查询 IR 与零外部依赖门禁

> 架构红线确认：**零新增外部 crate 依赖**（未引入 Vortex / Arrow / DataFusion / SQL 解析器等任何三方库，100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 峰值内存（`VmHWM`）** | **`338.6 MiB`**（严守 `< 512 MiB` 红线） | 新增 `DType`、`KCOL v2` Layout Tree、`plan` Query IR 与 `KLM-xxxx` 诊断零常驻内存回退 |
| **热路径零回退（`50k × 768d`, `avx2+fma+f16c`）** | `ivf-rabitq-v1` All P99 **`1.04 ms`** / 10% Flt P99 **`1.59 ms`** / 1% Flt P99 **`1.45 ms`**（`R@10=0.98`）；`tantivy-split-v1` 50k EN/ZH P99 **`1.82 / 1.46 ms`** | 所有扩展抽象严格解耦于热路径，向量与全文 P99 无回归 |
| **`KCOL v2` 自描述 Layout Tree 与远端 Late Materialization** | 覆盖全部扩展 `DType`（含 `I8..U64`/`F16`/`Decimal(38,6)`/`Date32`/`Timestamp`/`FixedSizeList`/`Struct`/`Extension`）无损往返；`KCOL v1 -> v2` 自动分发 100% 兼容；远端 Range 查仅拉取过滤后存活块（跳过 >90% 无关 ZoneMap 块），单字节篡改触发块级 CRC32 校验即刻拦截 | 未来演进任意列编码或 SQL 类型无需打破既有段格式，同时防静默位翻转 |
| **前端无关查询 IR、Kleene 三值 `NULL` 与 `ReadSnapshot`** | 16B `InlineStringView`（`size_of == 16`）+ `2048` 行 `ColumnBatch`；严格 SQL 三值逻辑（`NOT (NULL == 1) == Unknown`）；`ORDER BY`（`NaN` 排末、`NULLS LAST`）+ `SUM/AVG/MIN/MAX` 相对 Oracle 100% 一致；并发写入+Compaction 期间 `ReadSnapshot` 分页零重复、零漏行、零漂移 | 未来按需接入轻量 SQL/DSL 前端无需重构 Layer 1–3 |
| **结构化 `KLM-xxxx` 错误体系 + `:memory:` DX + 全量门禁** | Rust **93/93** + Python **17/17** 全绿通过；`open(":memory:")` / `KallimaEngine::open_in_memory()` 退出自动清理临时目录；错误码、`is_retriable()` 与 Damerau-Levenshtein `"Did you mean?"` 提示全链路贯通 | DuckDB 级零配置开箱体验与生产级可观测错误诊断 |

---

## 12. Phase 3A（Slice 13）验证基线：ES 式分级熔断器、单查询护栏与 `__sys_*` 系统自省虚表

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 峰值内存（`VmHWM`）** | **`320.2 MiB`**（较 Slice 12 `338.6 MiB` 下降 `18.4 MiB`，严守 `< 512 MiB`） | 引入熔断器注册表、每查询护栏与 6 张虚表零常驻内存回退 |
| **热路径零回退（`50k × 768d`, `avx2+fma+f16c`）** | `ivf-rabitq-v1` All P99 **`1.19 ms`** / 10% Flt P99 **`1.57 ms`** / 1% Flt P99 **`1.45 ms`**（`R@10=0.98`）；`tantivy-split-v1` 50k EN/ZH P99 **`1.61 / 1.54 ms`** | 熔断预检与协作护栏在热路径上零额外性能开销 |
| **ES 式分配前熔断器（`KLM-3010`）** | `max_top_k`、`max_expanded_terms`（贯通 Delta / Tantivy / SQLite 前缀与模糊展开）、`regex_dfa_size`（区分 `KLM-1001` 语法错与 `KLM-3010` DFA 超限）、`multi_query_fanout`、`memory_headroom`（`is_retriable=true`）与单请求覆写全绿 | 在大块堆分配前快速阻断病态单查询，避免 2C2G OOM 或长尾雪崩 |
| **单查询协作护栏与 RAII 零泄漏** | `max_rows_to_read`、`max_result_rows`、`max_bytes_to_read`（冷态对象存储 Range 拦截）、`max_memory_per_query`（中断后 `memory_bytes == 0` 且零 `Arc` 泄漏）与 `ManualClock` 确定性 `max_execution_ms` 全绿 | 任意慢扫描在 batch/Range 边界立即安全中止且释放全部内存 |
| **`__sys_*` 六张系统虚表 + 零拷贝 DuckDB SQL** | `__sys_namespaces`/`__sys_segments`/`__sys_memory_pools`/`__sys_slow_queries`/`__sys_usage`/`__sys_heatmap` 支持 `LogicalPlan` / `Expr`（`Filter`/`Sort`/`GROUP BY`+`SUM/AVG/MIN/MAX`）、Python `TableBatch` / `scan_arrow("__sys_*")` 直通 PyArrow / Polars / DuckDB SQL；14 个写/删接口全部只读拒绝、拼写错误提示 `"Did you mean?"`；Rust **98/98** + Python **18/18** 全绿 | ClickHouse `system.*` / DuckDB 级原位 SQL 运维自省体验 |

---

## 13. Phase 3A（Slice 14）验证基线：轻量列统计（HLL NDV + MCV）、代价引导物理规划器与 `EXPLAIN [ANALYZE]`

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 峰值内存（`VmHWM`）** | **`320.8 MiB`**（严守 `< 512 MiB`，与 Slice 13 `320.2 MiB` 持平） | Footer 内嵌 ~1 KiB HLL/MCV 与三段式规划管线零常驻内存回退 |
| **热路径零回退（`50k × 768d`, `avx2+fma+f16c`）** | `ivf-rabitq-v1` All P99 **`1.09 ms`** / 10% Flt P99 **`1.45 ms`** / 1% Flt P99 **`1.55 ms`**（`R@10=0.98`）；`tantivy-split-v1` 50k EN/ZH P99 **`1.67 / 1.53 ms`** | 代价解析阈值取代散落魔数常量，热查询路径零性能回退 |
| **10-bit HLL NDV + Top-16 MCV 多段归并精度** | `50,000` 行跨越 5 段 O(1024) 寄存器取大归并 NDV 相对误差 **`<= 6%`**，单列 JSON 序列化 `< 2 KiB`；`KCOL v1` (`docs.kcol`) 与 `KCOL v2` Footer 双写入并零额外 RTT 随 Footer 读取 | 支持多层 LSM 增量合并的紧凑列级统计，消除全表扫描统计开销 |
| **三段式管线（Binder -> LogicalOptimizer -> PhysicalPlanner）** | 严格 Schema / `__sys_*` 拼写纠错（`KLM-1001` + `"Did you mean?"`）、安全拓宽 `Cast`、常量折叠/Kleene 三值 `NULL`/`IN` 去重收敛/谓词下推/投影裁剪/死分支消除；`0.1% / 5% / 80%` 三档选择率精确切换 `ScalarIndexDirectRowRange` / `PartitionBloomPrunedVectorScan` / `VectorFastScanLateMaterializedPostFilter`，多谓词 `AND` 自动将低选择率低代价 Bitmap 等值排在 `Regex` 之前 | 以统一解析代价模型彻底替代 `<= 256` / `<= 512` 硬编码阈值 |
| **`EXPLAIN` / `EXPLAIN ANALYZE` 与 Python SDK** | Hot `table_stats` / `explain(..., analyze=false)` **0 次存储 GET / 0 Range GET / 0 B 下载**，Warm/Cold **0 段数据下载**；`analyze=true` 挂载 `QueryProfile` 输出 `est_rows` vs `act_rows`、`time_us` 与 `Execution Summary`；Rust **106/106** + Python **19/19** 全绿 | 生产级零数据 IO 计划诊断与端到端执行剖析能力 |

---

## 14. Phase 3A（Slice 15）验证基线：不可变 `ColumnId: u32`、`_overflow` 动态键防爆与在线安全 Schema 演进

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现，Phase 3A Slices 11–15 全面收官）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 峰值内存（`VmHWM`）** | **`338.2 MiB`**（严守 `< 512 MiB` 红线；并将 `DocStoreBackend::Kcol` 装箱、`compact_namespace` 异步状态机 `Box::pin` 瘦身） | 全链路 `ColumnCatalog` 与 `_overflow` 路由无常驻内存与栈帧膨胀 |
| **热路径零回退（`50k × 768d`, `avx2+fma+f16c`）** | `ivf-rabitq-v1` All P99 **`1.25 ms`** / 10% Flt P99 **`1.54 ms`** / 1% Flt P99 **`1.67 ms`**（`R@10=0.98`）；`tantivy-split-v1` 50k EN/ZH P50 **`1.27 / 1.18 ms`**、1% Flt P99 **`1.38 ms`** | 不可变 `OpenedSegment` + 读时无锁 `ColumnId` 映射对热路径零可见回退 |
| **在线 `RENAME` & `DROP+ADD` 同名异类型零串台** | 已密封段在线 `rename_column` **0 段重写**（`seg_id` 完全不变、`ColumnId` 恒定）；`DROP score(I64)` 后 `ADD score(Utf8, default="unrated")` 在多段 LSM、BM25/Vector 混合查询、聚合、`table_stats`、冷重启下 **0 脏读串台**，`as_of` Time Travel 与 `restore_namespace` 精确还原旧 `ColumnId` 视图 | 彻底根除未来列重命名与同名复用导致的历史段错映射暗坑 |
| **WAL 零 ID 分配 + 256 动态键上限 + `_overflow` (`id = 0`)** | 多实例并发 WAL 写入同名新列零冲突、零 Manifest 写入，并发 Compaction CAS 收敛出唯一规范 `ColumnId`；320 动态键 + 2 Schema 声明列自动提升 Top-256 频繁动态列并将长尾打包入 `_overflow`（`ColumnId = 0`），全 13 类过滤算子/查询/投影/聚合/单键 `drop_column` 与冷重启 100% 精确 | 兼顾 Serverless Schemaless 无锁并发写与长尾元数据防列爆炸 |
| **KCOL v2 物理绑定 + 跨语言门禁** | `KcolV2Writer`/`KcolV2Reader` 支持 `ColumnId` 绑定、在线 `RENAME`/`DROP+ADD` 与 Slice 15 前未标记旧段（`column_id == 0`）无损回退；Rust **112/112** + Python **20/20**（含同步与 `aadd_column`/`arename_column`/`adrop_column`/`acolumn_catalog`）全绿 | Phase 3A 内核底座全部验收闭环，零历史格式破坏 |

---

## 15. Phase 3B（Slice 16）验证基线：端到端 2C2G 全流式 Compaction、`KRBQ` 分区 Bloom 剪枝与 `warm`/`pin`/`multi_query`

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite compact-100k
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile 1m
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **端到端 `100k × 768d` 全流式 `compact_full`（`--suite compact-100k`）** | 原始 `f32` 约 `307 MiB` → 产出 `348.7 MiB` `.kseg v2`（`31.20 s`、`10` 次 `5 MiB` Multipart 流式上传）；全进程峰值 **`VmHWM = 244.3 MiB`**（严守 `< 256 MiB` 2C2G 红线，无需任何外部环境变量），合并后稳态 `VmRSS = 90.0 MiB`、`RssFile = 13.9 MiB`（`0` `docs_vec.bin` 缺页污染） | 通过 WAL 向量落盘 `wal_vecs.bin`、文件句柄 `SegmentDocsVecFileReader`、写完 `docs.kcol` 即释放 `Vec<Document>` 后零堆 `KcolReader::open_sequential` 串行流式构建 `ft.idx`/`vec.idx` + 64 KiB 流式打包/解包与限速 Multipart 上传，彻底打通 2C2G 大段 Compaction 端到端低内存闭环 |
| **`1M × 768d` `KRBQ` Flag `1 << 3` 分区 Bloom 剪枝（§9.3 本地组件测试，`3,465.7 MiB` 拼接文件）** | `1%` 过滤冷查 Recall@10 由 Slice 10 的 `0.8300` 跃升至 **`1.0000`**（`P99 = 149.39 ms`），读取本地分区前即裁剪 **`85.4%`** 无关分区；`10%` 过滤 Recall@10 **`1.0000`**（`P99 = 76.05 ms`）；无过滤 Q1 本地读取 **`31.28 MiB / 3465.7 MiB`（`0.90%`，节省 `99.10%`）**、`Recall@10 = 1.0000`；`1M` 流式外排构建 **`VmHWM = 43.1 MiB`**（`15 MiB` 预算，保持跨预算逐字节确定性） | 每分区仅增 80B（512-bit 2-hash Split-Block Bloom + `[min, max] created_at_ms`）并绑定 Slice 15 不可变 `#<col_id>`，在线 `RENAME COLUMN` 免重建段零漏召，同时与选择率感知双波探测彻底根治极低选择率过滤召回断崖 |
| **2C2G `--profile lite` 基线与热路径零回退** | `VmHWM = 322.1 MiB`（严守 `< 512 MiB`）；`ivf-rabitq-v1` `50k × 768d` All P99 **`0.98 ms`** / 1% Flt P99 **`1.30 ms`**（`R@10 = 0.97`）；`tantivy-split-v1` `50k` EN/ZH P99 **`1.51 / 1.78 ms`** | 零热路径回退，保持 2C2G 默认档轻量化特性 |
| **`warm_namespace` / `pin_namespace` / `multi_query` 与跨语言门禁** | `WarmMode::{MetadataOnly, VectorCoarse, Full}` 走 P2 `IoPriority::Prewarm` + Single-Flight（8 路并发冷预热折叠为 1 次冷加载）；`pin_namespace` 受 `max_pinned_namespaces = 8` 熔断上限保护并豁免 Hot LRU / 空闲卸载 / 内存驱逐 / Disk LRU 且映射至 `__sys_namespaces.pinned`；`multi_query` 有界并发扇出（`1..=16`）+ Slice 13 `multi_query_fanout` 熔断器 + 确定性加权 RRF + 逐租户缓存档遥测；Rust **117/117** + Python **21/21**（含同步与 `awarm_namespace`/`apin_namespace`/`aunpin_namespace`/`amulti_query`）全绿 | 补齐 Serverless 多租户可控冷预热、VIP 驻留保障与跨租户有界并发联合检索闭环 |

---

## 16. Phase 3B（Slice 17）验证基线：Agent 双时间轴记忆、原子 `supersede`、条件批量 DML 与 ACT-R 访问强化衰减

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 基线与热路径零回退** | `VmHWM = 353.2 MiB`（严守 `< 512 MiB`）；`ivf-rabitq-v1` `50k × 768d` All P99 **`1.00 ms`** / 1% Flt P99 **`1.24 ms`**（`R@10 = 0.97`）；`tantivy-split-v1` `50k` EN/ZH P99 **`1.73 / 1.43 ms`**、1% Flt P99 **`1.11 ms`** | 双时间轴与 ACT-R 能力接入对非双时间轴热路径零可见性能回退 |
| **真 2D 双时间轴与 `docs.kcol` 零字节开销** | 半开区间 `[valid_from_ms, valid_until_ms)` 边界精确（`t == valid_from_ms` 命中、`t == valid_until_ms` 排除），与 Slice 9 `as_of` 正交组合支持 2D 历史审计；未设置双时间轴/ACT-R 字段时 `docs.kcol` 与 `KCOL v2` 写入 **`0 B`** 可选区块（`has_bitemporal == false`、`has_actr == false`）且 100% 兼容旧段 | 零成本按需启用的双时间轴列存扩展，避免拖累纯 RAG 场景体积与延迟 |
| **原子 `supersede`、无损历史向量、持久幂等与 `lineage`** | 单条 Conditional Put `WalOp::Supersede` 原子完成旧事实失效与新事实写入，跨 WAL / Compaction / 冷重启完整保留旧事实 `f32` 向量（历史 `AtMs` 精确向量检索余弦 `1.0000`）；阻断重复取代与过期 OCC 竞争（`PreconditionFailed`）；`idempotency_key` 持久化于 `Manifest.recent_idempotency_keys`，跨 Compaction + 冷重启重复重试 **`0` WAL 写**；多跳 `lineage()` 从链上任意节点返回有序根到头全链路且通过 `fsck` | 解决 Agent 长期记忆事实演进、网络超时重试幂等与历史审计刚需 |
| **条件批量 DML（`delete_where` / `patch_where`）** | 基于一致性 `ReadSnapshot` 求值 Slice 12 `Expr`（严格 Kleene 三值 `NULL` 安全：缺失字段绝不误删/误改）；支持 `dry_run`、`validity`、epoch OCC 守卫、`limit <= 50,000` 防爆护栏、`1,000` 条分块 WAL 提交（`1,250` 文档实测 `wal_batches = 2`），且 `patch_where` 跨 Compaction 100% 保留原有向量 | 安全、可预览、防爆的批量记忆清理与属性订正原语 |
| **ACT-R 衰减、读路径 `0` OSS PUT 与跨语言门禁** | `query(..., record_access=true)` 连续 5 次访问强化实测对象存储 **`PUT = 0`**；两阶段 `AccessBuffer`（有界 `4,096` 条 + RAII `AccessFlushGuard`）立即对后续查询/`get`/`scan` 可见，经下次写顺带 `WalOp::RecordAccess` 与 `compact_full` 持久化至冷重启且 **0 双计 / 0 丢失**；高访问高重要度旧记忆经有效半衰期 $H_{\text{eff}}$ 稳健反超更新的冷记忆；Rust **123/123** + Python **22/22**（含同步与 `asupersede`/`alineage`/`adelete_where`/`apatch_where`）全绿 | 真正零读放大、支持认知记忆强化排序的 Serverless Agent 长期记忆闭环 |

---

## 17. Phase 3B（Slice 18）验证基线：零守护进程嵌入式图记忆（`edges.kcol` / `KEDG v1`）与命名多向量空间

> 架构红线确认：**零新增外部 crate 依赖**（100% 纯 Rust 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 基线与热路径零回退** | `VmHWM = 338.6 MiB`（严守 `< 512 MiB`）；`ivf-rabitq-v1` `50k × 768d` All P99 **`1.21 ms`** / 1% Flt P99 **`1.95 ms`**（`R@10 = 0.97`）；`tantivy-split-v1` `50k` EN/ZH P50 **`1.35 / 1.30 ms`**、1% Flt P99 **`1.25 ms`** | 图边表与多向量空间接入对既有检索热路径无可见性能或内存回退 |
| **未使用时严格 `0 B` 零开销证明** | 普通 Namespace 经 `compact_full` 产出的 `.kseg v2` Footer 中 `edge_count == 0`、`named_vector_spaces == []`，且无任何 `edges.kcol` / `vec.*.idx` / `docs_vec.*.bin` 条目，并通过 `verify_namespace`（`fsck`） | 坚持按需付费原则，不给纯单向量或无图租户带来任何存储与冷启动负担 |
| **嵌入式 CSR 图记忆、双时间轴、L0 边墓碑与三路 RRF** | `edges.kcol`（`KEDG v1`）经 CRC32 篡改校验拦截；覆盖 1–2 跳 `Outgoing`/`Incoming`/`Both`、关系/权重过滤、环路终止与 `ValidityScope::{Current, AtMs, All}`；Minor L0 `delete_edges` 经 LSM 边墓碑准确屏蔽旧基段且在冷重启后仍生效，`as_of` 快照仍可见旧边，`compact_full` 彻底回收墓碑，且仅含活边的前缀段永不被误删；`BM25 + Vector + Graph` 三路 RRF（含 `seed_from_hits` 自动种子扩展）准确召回零词汇/向量重合的关联记忆并严守标量过滤与 TTL | 零外部图数据库守护进程即可在嵌入式对象存储引擎内提供生产级多跳记忆检索 |
| **命名多向量空间与严格 `0 B` HTTP `Range` 隔离（`flat-sq8-v1` & `ivf-rabitq-v1`）** | 支持单 Namespace 最多 `MAX_NAMED_VECTOR_SPACES = 8` 异构维度空间（第 9 个返回 `InvalidArgument`，维数不匹配返回 `DimensionMismatch`）、加权 `multi_vectors` RRF 以及跨 `patch`/`patch_where`/`supersede`/`compact_full`/`branch_namespace`/`restore_namespace` 完整保留；经 `RecordingObjectStore` 逐字节校验：`> 200 KiB` 含主向量 + `title`(16d) + `body`(256d) + `ft.idx` + `edges.kcol` 的段在冷查仅 `"title"` 空间时，对 **`flat-sq8-v1`** 与 **`ivf-rabitq-v1`** 均严格下载 **`0 B`** `vec.body.idx`/`docs_vec.body.bin`/`vec.idx`/`docs_vec.bin`/`ft.idx`/`edges.kcol`；冷态 `expand_graph` 仅拉取 Footer 尾探针 + `edges.kcol`（节省 **`> 95%`** 下行流量、严格 `0 B` 触碰任何向量与全文索引） | 为多模态/多粒度表征（标题/正文/代码/摘要）实现真正的列式按需冷加载与极低 OSS 出网账单 |
| **跨语言全量门禁** | Rust **130/130** + Python **23/23**（含同步与 `aupsert_edges`/`adelete_edges`/`aexpand_graph`/`aquery(multi_vectors=..., graph=...)` 与冷重启验证）全绿 | Rust 内核与 Python SDK 功能、异步接口与类型桩全面对齐 |

---

## 18. Phase 3B（Slice 19）验证基线：千万级冷查（`tantivy-split-v2` `Hotcache`、两级 `KRBQ v2`/`AVX-512`）与分块 AEAD BYOK 加密（`KENC v1`）

> 架构红线确认：**零新增外部 crate 依赖**（`Cargo.toml`、`crates/*/Cargo.toml`、`Cargo.lock` 零变更，100% 纯 Rust + `std::arch` 自研实现）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile 1m
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **2C2G `--profile lite` 基线与 `tantivy-split-v2` 零回退** | `VmHWM = 340.3 MiB`（严守 `< 512 MiB`）；`tantivy-split-v2` `50k` 文档体积 `3,959.9 KiB`（较 `tantivy-split-v1` `3,909.4 KiB` 仅增 **`50.5 KiB` / `+1.29%`** `Hotcache` 开销）、构建 `2,521.8 ms`（`+2.6%`）、Open **`0.31 ms`**、EN/ZH P50 **`1.35 / 1.24 ms`**；`ivf-rabitq-v1` `50k × 768d` All P99 **`1.44 ms`** / 1% Flt P99 **`1.81 ms`**（`R@10 = 0.97`） | 新增 `KSPL v2`、`KRBQ v2` 与 `KENC v1` 对 2C2G 内存与本地热查询路径零回退，且修复 Tantivy 多段合并后遗留旧文件 GC |
| **Quickwit 式 `tantivy-split-v2`（`KSPL v2` `Hotcache`）冷查 BM25** | `10,000` 文档 `ft.idx = 2,168,006 B`（`2.07 MiB`）实测 `ft_hotcache.bin = 20,506 B`（**`0.95%`**），单 Rare Term 冷 BM25 总下载 **`101,719 B`（`4.69% < 5%`）**；与本地 mmap `tantivy-split-v1` 在 Standard/中文双字/Phrase/Prefix/Fuzzy/`field_boosts`/Filter/TTL 上分数 **逐位一致（`< 1e-6`）**；二次相同查询 **`0` 次**远端段 Range GET；`WarmMode::Full` 无缝升级完整本地 `ft.idx` | 彻底补齐大全文段冷态零全量下载缺口，Layer 3 `cache::lazy_ft` 严格保持 0 `tantivy::` 泄漏且 `ft_blocks/` 可独立驱逐 |
| **`1M × 768d` 两级分层 `KRBQ v2` + 4 线程 Pass 2（§9.3 本地组件测试，`3,475.0 MiB` 拼接文件）** | 4 线程 Pass 2 流式外排构建（`15 MiB` 预算）耗时 **`33.03 s`**（构建峰值 **`VmHWM = 56.5 MiB`**，且与 1 线程产出 **100% 逐字节一致**）；冷启动 `vec_header.bin` 仅 **`95.0 KiB`**（`hierarchical=true, L1=45, L2 nlist=2000`，较 v1 缩小 `~22×`）；首查本地读取 **`17.31 MiB / 3,475.0 MiB`（`0.50%`，节省 `99.50%`）**、延迟 **`49.14 ms`**、**`Recall@10 = 1.0000`**（20Q 均 `1.0000`、误差界裁剪 **`99.8%`**、`max_err = 1.79e-7`）；Warm P50/P99 **`17.37 / 22.49 ms`**；10% 过滤 P99 **`55.02 ms`**（`R@10 = 0.9900`）；1% 过滤 P99 **`141.10 ms`**（`R@10 = 0.9550`，L1+L2 Bloom 裁剪 **`75.3%`**）；全进程 `VmHWM = 477.4 MiB`；同期补齐 `AVX-512 VPOPCNTDQ` 运行时分发与 `rebalance_krbq_partitions` 局部分裂/合并 | 本次百万向量组件测试中，分层索引头小于 `512 KiB`，多核流式构建用时小于 `40 s` |
| **分段 AEAD BYOK 客户端加密（`KENC v1`）与瞬间加密销毁** | 纯 Rust NIST FIPS 197 AES-256（支持 x86_64 `AES-NI` 硬件加速）+ 4-bit Shoup GHASH 通过 NIST SP 800-38D KAT Tests 13/14/15/16；全对象以 `KENC` 开头且 **0 字节明文泄露**；`2.38 MiB` 加密 `.kseg v2` 冷 BM25 经 O(1) Range-to-Block 仅下载 **`418,890 B`（`17.56%`，跳过 `82.44%`）**；验证流式 Multipart 加密、`branch_namespace` 跨租户重加密、`set_tenant_key` 平滑轮换、`revoke_tenant_key` 瞬间清除 DEK/热温缓存加密销毁（零波及其他租户），以及 1-bit 篡改与跨租户 AAD 移植 100% 拒绝 | 满足企业多租户零信任 BYOK 合规与毫秒级加密销毁，且零损耗保留 `.kseg v2` HTTP `Range` 冷查省流优势 |
| **跨语言全量门禁** | Rust **137/137** + Python **24/24**（含 `encryption_master_key_hex`、`set_tenant_key`/`revoke_tenant_key` 及 `aset_tenant_key`/`arevoke_tenant_key` 端到端测试）全绿；`clippy --workspace --all-targets -- -D warnings` 0 警告 | Phase 3B（Slices 16–19）全部收官，Rust 内核与 Python SDK 全面对齐 |

---

## 19. Phase 3C（Slice 20）验证基线：零守护进程诊断运维工具 `kallima-cli`

> 架构红线确认：**零新增外部 crate 依赖**（`crates/kallima-cli` 仅复用 workspace 已有 `kallima-core`、`clap`、`serde`、`serde_json`、`tempfile`、`tokio`；Layer 0 `StorageConfig::from_uri` 保持零存储/网络第三方库依赖）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo build --release -p kallima-cli
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **单静态零守护进程二进制体积与依赖红线** | `target/release/kallima` 仅 **`24 MiB`**（`kallima 0.1.0`），单文件直连 `:memory:` / `local://`（自动兼容 Rust `<dir>/ns/` 与 Python SDK `<dir>/objects/ns/` 双布局）/ `oss://` / `s3://` / `cos://`；零新增外部 crate，零常驻服务进程 | 运维/排障时直接下载单二进制即可直连线上对象存储执行诊断、修复与性能 X 光剖析 |
| **只读与 `--dry-run` 严格零写入保证** | CLI 打开引擎时硬关闭 `auto_compact`/`auto_orphan_sweep`/`wal_count_threshold`；端到端真实子进程测试 [`cli_e2e.rs`](crates/kallima-cli/tests/cli_e2e.rs)（`4/4` 耗时 `1.42 s`）对全目录逐文件计算 `(len, fnv1a_64)`，证明连续执行 `16` 条只读及 `--dry-run` 命令（含 `inspect`/`fsck --deep`/`fsck --repair --dry-run`/`sweep-orphans --dry-run`/`compact --dry-run`/`snapshots create --dry-run`/`restore --dry-run`/`explain --analyze`/`heatmap`/`sys __sys_*`/`prometheus`）前后存储目录 **100% 逐字节零变动** | 复刻 HBase `hbck2` 级线上运维安全感，先演练看影响面再真实落盘 |
| **真实修复、时间旅行、X 光剖析与 BYOK / 退出码契约** | 实测 `fsck --repair` 自动清扫孤儿对象使健康度恢复 `healthy = true`（退出码 `0`）、破坏 `.kseg` 字节触发 `unrepairable_issues` 返回退出码 `3`；覆盖 `compact --full`、`snapshots create/delete`、O(1) `restore --tag`、`query --profile`、`explain --analyze`、`heatmap --html`（独立可打开 HTML）、`slow-queries`、`sys __sys_*`、`prometheus`、`KENC v1` BYOK（缺失密钥返回退出码 `3` / `KLM-5001`）、`--config <toml>`、缺参数/未知表返回退出码 `2` 并带 `"Did you mean '__sys_namespaces'?"` 提示 | 覆盖完整线上排障闭环，支持脚本化 CI/告警对接（`0=OK`, `1=ERROR`, `2=USAGE`, `3=INTEGRITY`）与 `--format json` 管道消费 |
| **2C2G `--profile lite` 基线零回退** | `VmHWM = 338.2 MiB`（严守 `< 512 MiB`）；`ivf-rabitq-v1` `50k × 768d` All P99 **`1.30 ms`** / 1% Flt P99 **`1.65 ms`**（`R@10 = 0.97`）；`tantivy-split-v1` `50k` EN/ZH P50 **`1.34 / 1.20 ms`**；`tantivy-split-v2` `50k` Open **`0.28 ms`**（`3,959.9 KiB`） | `kallima-core` 新增规划原语与 CLI 接入对检索热路径与 2C2G 内存红线零回退 |
| **跨语言全量门禁** | Rust **142/142**（`56` core lib + `82` core integration + `4` CLI 真实二进制 E2E）+ Python **24/24**（1 项 live OSS 按需跳过）全绿；`clippy --workspace --all-targets -- -D warnings` 0 警告 | Phase 3C Slice 20 完整交付，进入最终切片 Slice 21 |

---

## 20. Phase 3C（Slice 21）验证基线：ClickHouse 级声明式回归堡垒、SQLancer/OOM Fuzz、确定性 Failpoints、历史 Golden 矩阵与公开标准横评

> 架构红线确认：**零新增外部 crate 依赖**（`storage::fault_inject` 编译门控于 `#[cfg(any(test, feature = "failpoints"))]`，Release 产出的 `kallima-cli` 与 `kallima-py` 保持零指令开销）；PR CI（`.github/workflows/ci.yml`）在 `cargo test --workspace` 中自动执行全量声明式回归、历史 Golden 兼容矩阵与 SQLancer/OOM 混沌验证。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo build --release -p kallima-cli
> CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
> pytest -v python/tests
> python3 benchmarks/public/bench_cohere_vector.py --profile cohere-768d --n 20000 --queries 40 --engine ivf-rabitq-v1
> python3 benchmarks/public/bench_locomo_memory.py
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **ClickHouse 式声明式回归套件（`tests/regression/`）** | 共 **`182` 条 `.ktest` + `.reference`** 永久锁定在 PR CI 中（`0_fast`: **`160`**、`1_matrix`: **`10`** 组多引擎 × 多缓存层差分矩阵、`2_chaos`: **`12`** 组确定性 Failpoint & OOM 恢复用例），全量执行仅 **`30.28 s`**（`< 60 s` 红线），零矩阵分歧、支持 `KALLIMA_UPDATE_GOLDEN=1` 与“每修 1 Bug 固化 1 条编号 `.ktest`”铁律 | 以零样板数据驱动用例锁定 Slices 1–20 全部语义与跨引擎一致性 |
| **DuckDB/SQLancer 逻辑重言式 Fuzz + 逐点 OOM 注入扫描** | [`sqlancer_fuzz_and_oom.rs`](crates/kallima-core/tests/sqlancer_fuzz_and_oom.rs)（`3/3` 耗时 **`5.08 s`**）：在 Hot Delta / LSM+`.del`+Delta / Compacted Cold Range (`ivf-rabitq-v1` + KCOL ZoneMap/Bitmap + KRBQ Bloom) 与 `KCOL v2` 上跑满 `120` 轮随机谓词，100% 满足 `count(P)+count(NOT P)+count(P IS NULL)==count(*)`、`query(P AND Q) ⊆ query(P)` 与 `0` 剪枝假阴性；`24` 轮逐点 `MemoryManager::inject_oom_after(n)` 覆盖写/合并/冷查路径实现 **`0` 崩溃、`0` 损坏、`0 B` 内存预留泄漏、`0` FD 泄漏**（顺带抓出并修复 `EngineInner::drop` 与 `sync_scheduler_after_compaction` 的 `DeltaOverlay` 外部内存计数未归零问题） | 用数学重言式与逐点 OOM 扫荡替代手工猜边界，确保极端资源受限下零静默错查与零泄漏 |
| **确定性 Failpoints 与永久历史二进制 Golden 兼容矩阵** | [`storage::fault_inject`](crates/kallima-core/src/storage/fault_inject.rs) 覆盖 WAL / Multipart `.kseg` (`put_part` + `complete` `abort()` 零残余) / `.del` / Manifest CAS / GC / 本地缓存原子 `rename` `ENOSPC` / `429`·`503` 风暴 / 慢尾尖刺 / 明文与加密 `ReadRange` 1-bit 静默翻转（100% 被 CRC32 & AES-256-GCM 拦截为 `KLM-5001`）；永久冻结 `tests/fixtures/golden/` 全 **`12` 组**历史格式夹具（`manifest_v1..v4`、`kseg_v1`、`kseg_v2_kcol_v1`、`kseg_v2_kcol_v2`、`krbq_v1`、`krbq_v2`、`kspl_v1`、`kspl_v2`、`kenc_v1`，总仅 **`328 KiB`**），[`golden_compat_matrix.rs`](crates/kallima-core/tests/golden_compat_matrix.rs) `5/5`（`1.25 s`）验证无损冷读 + 深度 `fsck` + 零停机升级 | 永久守卫历史格式向后兼容底线，崩溃与静默位翻转 100% 可确定性复现 |
| **公开标准向量冷查横评（`bench_cohere_vector.py`）** | `cohere-768d (20k × 768d)` `ivf-rabitq-v1` + `tantivy-split-v2`（Python SDK）：构建合并 **`7.68 s`**、段体积 **`70.8 MiB`**、`VmHWM = 282.5 MiB`；冷启动首查 **`20.85 ms`**、HTTP Range 仅下载 **`3.17%`**（省流 `96.83%`）；Warm 无过滤 P50/P99 **`8.53 / 17.90 ms`**（**`Recall@10 = 1.0000`**）、`1%` 过滤 P50/P99 **`13.20 / 24.27 ms`**（**`Recall@10 = 1.0000`**）；脚本同步支持真实 `Cohere-1M`/`DBpedia-1M` Parquet 与 `--compare lancedb,usearch,qdrant` | 端到端通过 Python SDK 复现公开标准高维向量冷热查与 1% 精准过滤优势 |
| **Agent 长期记忆 5 大类消融评测（`bench_locomo_memory.py`）** | `LoCoMo` 风格 5 大类 `60` 题消融：`Vector-Only` Hit@5 **`56.7%`**（MRR `0.3839`、旧/过期事实泄漏 **`40.0%`**）→ `Hybrid BM25+Vector` Hit@5 **`60.0%`**（MRR `0.5000`、泄漏 **`40.0%`**）→ **`Kallima Full`（Bi-Temporal + Supersede + 2-Hop CSR Graph + 3-Way RRF + ACT-R）Hit@5 `96.7%`（MRR `0.8603`、泄漏 `0.0%`，P50/P99 `2.40 / 7.18 ms`）**，其中多跳图记忆 `0.0% -> 83.3%`、过期事实拒答 `0.0% -> 100.0%`、时态覆盖旧事实泄漏 `100% -> 0%`；同步支持官方 `locomo10.json` | 量化实证双时间轴 + 嵌入式图记忆 + 三路 RRF 在 Agent 长期记忆场景的代际精度优势 |
| **2C2G `--profile lite` 与全量跨语言门禁** | `target/release/kallima` 保持 **`24 MiB`**；`--profile lite` `VmHWM = 357.0 MiB`（`< 512 MiB`），`ivf-rabitq-v1` `50k × 768d` All P99 **`1.10 ms`** / 1% Flt P99 **`1.50 ms`**（`R@10 = 0.97`）；Rust **`153/153`**（含 `182` 条声明式 `.ktest` + `12` 组 Golden 夹具 + SQLancer/OOM 混沌）+ Python **`24/24`** 全绿，`clippy -D warnings` 0 警告 | **Phase 3（Slices 11–21）全量收官**，具备世界级工业可靠性、性能护城河与长期演进能力 |

---

## 21. Slice 22 验证基线：零守护进程 `stdio` MCP Server（`kallima mcp`）、Fail-Open Antigravity 生命周期 Hooks 与实机联调

> 架构红线确认：**零新增外部 workspace crate 依赖**（`crates/kallima-cli` 仅复用 workspace 已有 `reqwest`/`ulid`/`tokio`；`kallima-core` 保持零网络/模型依赖与零变更）；零后台守护进程、零监听端口；所有 MCP 与 Hook 路径均满足严格 **Fail-Open** 契约（永不阻塞或破坏宿主 Coding Agent 主任务）。
> 必跑验证命令：
> ```bash
> cargo fmt --all -- --check
> python3 scripts/check_invariants.py
> CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings
> CARGO_BUILD_JOBS=2 cargo test --workspace
> CARGO_BUILD_JOBS=2 cargo build --release -p kallima-cli
> ./target/release/kallima mcp install --target antigravity --scope global
> ```

| 验收项 | 实测结果 | 关键工程意义 |
| :--- | :--- | :--- |
| **单二进制体积与零守护进程红线** | `target/release/kallima` 维持 **`24 MiB`**（与 Slice 20 一致）；`kallima mcp` 严格按宿主 `stdin`/`stdout` JSON-RPC 2.0 按需启停，EOF 自动执行 `engine.shutdown()` 零残留进程；双窗口并发实测 2 个独立 `kallima mcp` 子进程同时写入同一本地目录 **16/16 零丢写** 且 `deep_fsck healthy = true` | 零 Docker / 零端口 / 零运维即可为 Antigravity / Claude Code / Codex CLI 注入工业级长期记忆内核 |
| **全链路 10 大工具 + 严格 Fail-Open 故障演练** | [`mcp_and_hooks_e2e.rs`](crates/kallima-cli/tests/mcp_and_hooks_e2e.rs) `4/4` 全绿（`0.31 s`）：覆盖 `memory_remember`/`recall`/`supersede`/`lineage`/`relate`/`graph`/`forget(dry_run)`/`namespaces`/`snapshot`/`stats` 及 MCP Resources/Prompts；实证损坏 URI 下 MCP 仍完成握手并返回 `fail_open: true`（`isError: false`）非阻塞提示，Embedding 接口不可达时自动降级 `degraded_mode: "bm25_only"` 且读写继续成功，3 大 Hook 在非法 JSON / 不可写 URI 下 100% 返回退出码 `0` 与精确 `{}` | 确保记忆模块任何异常绝不拖垮或阻塞 Antigravity 主任务，达到生产日常可用安全底线 |
| **本机 Antigravity 真实工作区实机联调** | 通过 `kallima mcp install --target antigravity --scope global` 安装至 `~/.gemini/config/plugins/kallima-memory/` 并以当前真实工作区与会话 `transcript.jsonl` 实跑：MCP 冷启握手 **`7.10 ms`**；`SessionStart` 注入项目+全局高优记忆 **`16.62 ms`**；`PreInvocation (invocationNum=0)` 中文语义检索精准召回 `slice21_gitignore_bug` 且屏蔽已取代旧状态 **`23.94 ms`**；`PreInvocation (invocationNum=1)` 快速去抖返回 `{}` **`10.94 ms`**；`Stop` 截取 `<= 64 KiB` 尾部记录 30 天 TTL episode 且严格返回 `{}` **`16.76 ms`**；故障断连 URI Hook Fail-Open **`6.99 ms`** | 全自动双向记忆闭环端到端延迟均 `< 25 ms`，可无感运行在每轮 Coding Agent 对话关键路径上 |



## Review-2 命名空间重建与并发回收

用下列命令单独复核本地并发场景。两个测试文件使用独立的客户端和缓存，分别共享内存对象存储与本地文件系统。测试在指定的存储调用处暂停一个操作，让另一个实例完成后再恢复执行。时间推进使用 `ManualClock`。

```bash
CARGO_BUILD_JOBS=2 cargo test --locked -p kallima-core --test namespace_generations --test gc_concurrency
```

- [namespace_generations.rs](crates/kallima-core/tests/namespace_generations.rs) 覆盖迟到的上传、清单提交、WAL、配额和物理删除。反复同名重建后，旧路径上的残留可单独回收。新数据在热读、冷开和后续写入时保持一致。
- [gc_concurrency.rs](crates/kallima-core/tests/gc_concurrency.rs) 覆盖压缩与孤儿清扫、配额与首次压缩、恢复与物理删除、固定快照清单临时缺失，以及分支删除位图缓存复用。含默认 300 秒宽限期和零宽限期。
- 空清扫只需一次 LIST。有当代候选对象时，回收前增加一次清单条件提交和一次 LIST 确认。调度器按最坏情况预留两次 LIST 的预算。删除后的存储检查允许保留一个最新代际控制对象。

这些用例验证指定执行顺序下的数据一致性。未使用在线 OSS 服务，不能由此推算真实网络上的延迟或冲突率。

## 22. Slice 23 查询级 Range 合并与并行预取

在本地 MinIO 前加 HTTP 代理，每次向上游转发前等待 20 ms，带宽不限。基线为 `eb5cfc8`，两版均使用 release Python SDK，强一致 BM25 Top-10，按 AB、BA、AB、BA、AB 交替运行。索引由基线构建一次。共 240 次查询，逐次核对返回 ID、顺序、score 和 bm25_score，22 个清单与段对象的 ETag 保持一致。

下表为单段 16,000 篇文档的 `tantivy-split-v2` 实测中位数。正文每篇从 120,000 个词中抽取 24 个词，每 4 篇加入高频词，每 997 篇加入稀有词和双词短语。HTTP 包含 LIST、元数据和 Range。下载量为所有 HTTP 响应体的总字节数，计时覆盖 Python 的 query 调用。每项按基线 → Slice-23 展示。

| 场景 | HTTP 次数 | Range 次数 | 下载量（B） | 耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 稀有词冷查 | 19 → 10 | 16 → 7 | 2,064,378 → 2,040,969 | 439.0 → 220.9 | -49.7% |
| 短语冷查 | 22 → 13 | 19 → 10 | 2,113,530 → 2,090,121 | 508.9 → 241.3 | -52.6% |
| 多词冷查 | 20 → 11 | 17 → 8 | 2,080,762 → 2,057,353 | 607.0 → 313.7 | -48.3% |
| 高频词冷查 | 11 → 10 | 8 → 7 | 1,933,306 → 1,909,897 | 263.0 → 213.4 | -18.8% |
| 未命中冷查 | 9 → 8 | 6 → 5 | 1,900,538 → 1,877,129 | 212.3 → 170.5 | -19.7% |
| 稀有词热查 | 1 → 1 | 0 → 0 | 2,270 → 2,270 | 24.0 → 23.6 | -1.7% |
| 稀有词磁盘重开 | 3 → 3 | 0 → 0 | 3,727 → 3,727 | 71.7 → 73.9 | +3.0% |

- 主样本稀有词的 9 次连续结果文档读取归并成 1 次 144 KiB Range。复用 KSP2 尾部探测已覆盖的完整块，少传 23,409 B。多词和短语的离散块可同时请求，单段峰值为 2。四段 10,000 篇文档的稀有词冷查共 17 次 HTTP，峰值为 4。
- 对照组默认引擎 `tantivy-split-v1` 的单段稀有词冷查两版均为 5 次 HTTP、2 次 Range、3,009,328 B。Slice-23 耗时 148.6 ms。v2 仍需加载列文件和相应字段词典，节省下载量与减少往返的收益取决于词频、段布局和延迟。
- 冷查使用新客户端和空缓存。热查复用同一客户端，重开保留磁盘目录。未清除 MinIO 和操作系统页缓存。其余样本含 10,000 篇偏斜词频单段及 160 篇高基数文本。时间仅作本地记录，回归测试断言范围、读取字节数、限额和结果一致性。
- 自动回归可运行 `cargo test -p kallima-core --test ksp2_query_ranges` 和 `cargo test -p kallima-core --lib -- cache::lazy_ft separate_range_batches`。

## 23. Slice 24 docs.kcol 按需 Range 读取

基线 `91f86e9` 与 Slice-24 的 release Python SDK 读取同一组由 Slice-24 写入的新段，隔离读取策略的影响。沿用上节语料和查询方式，在本地 MinIO 前为每次 HTTP 请求独立增加 20 ms 等待，不限带宽。每轮交换两版执行顺序，共 5 轮、240 次强一致 BM25 Top-10 查询，返回属性。两版逐次核对排序、ID、分数、正文和属性，并核对 30 个对象的 ETag。

下表按基线 → Slice-24 展示各指标中位数。HTTP 包含 Range、LIST 和元数据请求。下载量统计所有响应体，不含 HTTP 头。`docs.kcol` 为响应范围与该压缩条目的实际重叠字节。耗时覆盖 Python 的 `query` 调用。主样本为 16,000 篇单段文档，除标注 v1 的行外均用 `tantivy-split-v2`。

| 场景 | HTTP 次数 | Range 次数 | docs.kcol（B） | 总下载量（B） | 耗时（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 稀有词冷查 | 10 → 21 | 7 → 18 | 1,406,242 → 274,416 | 2,053,040 → 921,214 | 215.6 → 279.6 |
| 高频词冷查 | 10 → 12 | 7 → 9 | 1,406,242 → 79,779 | 1,921,968 → 595,505 | 220.7 → 227.5 |
| 未命中冷查 | 8 → 9 | 5 → 6 | 1,406,242 → 58,167 | 1,889,200 → 541,125 | 170.1 → 162.5 |
| 短语冷查 | 13 → 24 | 10 → 21 | 1,406,242 → 274,416 | 2,102,192 → 970,366 | 249.5 → 300.2 |
| 多词冷查 | 11 → 22 | 8 → 19 | 1,406,242 → 274,416 | 2,069,424 → 937,598 | 217.2 → 290.3 |
| 稀有词热查 | 1 → 1 | 0 → 0 | 0 → 0 | 2,270 → 2,270 | 23.3 → 23.2 |
| 稀有词磁盘重开 | 3 → 3 | 0 → 0 | 0 → 0 | 3,726 → 3,726 | 72.0 → 70.2 |
| 默认 v1 稀有词冷查 | 5 → 17 | 2 → 14 | 1,406,243 → 274,417 | 3,021,788 → 1,889,962 | 133.5 → 208.0 |
| 四段 10,000 篇稀有词冷查 | 17 → 22 | 14 → 19 | 2,027,541 → 294,431 | 2,250,320 → 517,210 | 193.5 → 229.6 |
| 词频偏斜 10,000 篇稀有词冷查 | 9 → 13 | 6 → 10 | 2,022,693 → 190,935 | 2,131,226 → 299,468 | 164.0 → 196.3 |
| 高基数 160 篇未命中冷查 | 8 → 8 | 5 → 5 | 187,560 → 187,560 | 636,316 → 636,316 | 159.8 → 162.9 |

- 主样本稀有词命中 10 个分散的正文页，加上两个元数据帧，`docs.kcol` 从 1 次整项读取变为 12 次 Range，条目下载量减少 80.5%，总下载量减少 55.1%。峰值并行请求为 4。正文在排名后读取，额外往返使耗时增加 64.0 ms。高频词结果集中在一页，未命中只读两个元数据帧。
- 冷查使用空客户端缓存。热查复用客户端，磁盘重开只保留缓存目录。两者均没有额外段请求。MinIO 与系统页缓存未清空。未限制带宽，不能直接外推公网耗时。
- 新样本 14 个段中 8 个带帧目录。小段及旧段沿用整项读取。另对 Slice-23 存量段执行 120 次兼容性查询，结果、请求次数和下载量与原读取器一致。主样本 v2 的完整压缩条目从旧段的 1,394,170 B 变为新段的 1,406,242 B，增加约 0.9%。旧段重写后才可能获得按页读取收益。
- 可运行 `cargo test --locked -p kallima-core --lib doc_ranges`、`cargo test --locked -p kallima-core --lib metadata_reader_preserves` 和 `cargo test --locked -p kallima-core --test hotcache_hierarchical_and_crypto`。自动回归校验每页实际读取范围、结果和恢复行为，不对耗时设阈值。

## 24. Slice 25 S3 正文页自适应 Range 合并

基线 `9180d6e` 和 Slice-25 的 release Python SDK 读取上节的同一组 MinIO 对象。在本地代理中为每次 HTTP 请求独立增加 20 ms 等待，不限带宽。两版按 AB、BA、AB、BA、AB 交替运行，24 个场景共 240 次强一致 BM25 Top-10 查询，包含属性。逐次核对有序 ID、分数、正文和属性，30 个对象的 ETag 保持一致。

下表为 16,000 篇单段样本的中位数，按 Slice-24 → Slice-25 展示。除标注 v1 的行外均为 `tantivy-split-v2`。冷查使用新客户端和空缓存，未清除服务端或操作系统页缓存。HTTP 包括 LIST 和元数据。下载量含全部响应体，`docs.kcol` 字节按实际 Content-Range 交集统计。计时覆盖 SDK 的 `query` 调用。

| 场景 | HTTP 次数 | Range 次数 | docs.kcol（B） | 总下载量（B） | 耗时（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 稀有词冷查 | 21 → 15 | 18 → 12 | 274,416 → 640,912 | 921,214 → 1,287,710 | 284.1 → 234.2 |
| 短语冷查 | 24 → 18 | 21 → 15 | 274,416 → 640,912 | 970,366 → 1,336,862 | 304.4 → 255.2 |
| 多词冷查 | 22 → 16 | 19 → 13 | 274,416 → 640,912 | 937,598 → 1,304,094 | 283.8 → 238.4 |
| 高频词冷查 | 12 → 12 | 9 → 9 | 79,779 → 79,779 | 595,505 → 595,505 | 228.8 → 228.3 |
| 未命中冷查 | 9 → 9 | 6 → 6 | 58,167 → 58,167 | 541,125 → 541,125 | 161.5 → 162.6 |
| 稀有词热查 | 1 → 1 | 0 → 0 | 0 → 0 | 2,270 → 2,270 | 23.3 → 23.6 |
| 稀有词磁盘重开 | 3 → 3 | 0 → 0 | 0 → 0 | 3,726 → 3,726 | 70.0 → 70.4 |
| 默认 v1 稀有词冷查 | 17 → 11 | 14 → 8 | 274,417 → 640,913 | 1,889,962 → 2,256,458 | 205.1 → 158.2 |

- 高延迟组有 6 个场景触发跨页合并，分别是两个引擎的稀有词、短语和多词冷查。每次查询少 6 个请求，多传 366,496 B。其余 18 个场景请求数与下载量保持一致，包括四段样本、偏斜词频样本和高基数小段。未观察到重复传输正文页。
- v2 稀有词命中的 10 页分散在不同区间。默认 4 路并发下，正文从 10 次 GET、3 轮等待降到 4 次 GET、1 轮等待。两个元数据帧仍单独读取。总下载量增加 39.8%，耗时中位数下降 17.6%。对照上节整项读取的 2,053,040 B，仍少传 37.3%。
- 相同对象另测 1 轮不附加延迟的对照，48 次查询的结果、请求数和下载量均一致。该组保留本地代理和存储开销。合成负载的耗时不代表真实公网表现。
- 另在 20 ms 下单独改变一项条件，测 v2 稀有词冷查。额外读取预算改为 112 KiB 时共 19 次 HTTP、1,028,934 B。设为 0、限制单条响应速度到 4 MiB/s、设置查询读取上限 950,000 B，或将并行度提高至 10，均为 21 次 HTTP、921,214 B。磁盘只缓存命中的 10 页。
- 运行 `cargo test --locked -p kallima-core --lib -- cache::lazy_docs range_cost docs_range_overfetch` 可复核成本估算、并行批次、间隙预算、按帧校验和传输计量。对流量敏感的工作负载可设置 `io.docs_range_overfetch_bytes = 0`，Python 使用 `kallima.open(..., docs_range_overfetch_bytes=0)`。

## 25. Slice 26 跨段并行正文回填

Slice-25（`e2d5908`）和 Slice-26 的 release Python SDK 读取同一批本地 MinIO 对象。代理为每次 HTTP 请求独立增加 20 ms 等待，不限带宽。两个版本按 AB、BA、AB、BA、AB 交替运行。每版每轮 26 个场景，合计 260 次强一致 BM25 Top-10 查询，包含属性。

- 四段样本 15,360 篇，六段样本 64,512 篇。段行数依次减半，最小段有 1,024 篇。分别用 `tantivy-split-v2` 和 `tantivy-split-v1` 建段，20 个段均支持按页读取正文。每段一页的查询在各段各命中一篇，每段两页的查询在四段共命中八篇。集中命中对照将同等数量的结果放在首段同一页。
- 除热查和磁盘重开外，每次使用新客户端和空缓存。热查复用进程内的客户端，磁盘重开仅保留缓存目录。服务端和系统页缓存未清空。并发对照设置 `io.max_parallel_ranges = 1`，其余场景使用默认值 4。
- 下表各项独立取中位数，按 Slice-25 → Slice-26 展示。两版相同的指标只列一次。HTTP 总数包含 LIST 和 Range，总下载量计全部响应体。正文 GET 只计与正文帧相交的请求，正文下载量按实际 Content-Range 与正文帧的交集统计。正文耗时从首个正文请求到达代理算到最后一个正文响应从 MinIO 读完，含请求之间的等待。无正文读取时记为 0。查询耗时覆盖完整的 SDK `query` 调用。

| 场景 | HTTP | Range | 正文 GET | 正文（B） | 总下载量（B） | 正文耗时（ms） | 查询耗时（ms） | 查询耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一页 | 36 | 33 | 4 | 350,256 | 6,139,593 | 91.7 → 23.2 | 634.1 → 576.8 | -9.0% |
| v2 四段各两页 | 39 | 36 | 8 | 699,026 | 6,488,363 | 94.3 → 49.5 | 591.4 → 562.2 | -4.9% |
| v2 六段各一页 | 56 | 53 | 6 | 372,499 | 9,631,523 | 140.7 → 55.3 | 1077.4 → 1078.0 | +0.1% |
| v1 四段各一页 | 23 | 20 | 4 | 350,256 | 3,619,843 | 90.9 → 23.5 | 271.0 → 205.1 | -24.3% |
| v1 四段各两页 | 27 | 24 | 8 | 699,026 | 3,968,613 | 95.6 → 51.2 | 281.1 → 225.8 | -19.6% |
| v1 六段各一页 | 33 | 30 | 6 | 372,499 | 6,079,833 | 134.3 → 46.4 | 377.0 → 290.9 | -22.8% |
| v2 六段集中在首段一页 | 41 | 38 | 1 | 8,480 | 9,070,896 | 21.4 → 21.4 | 656.9 → 667.1 | +1.6% |
| v2 六段各一页、并发设为 1 | 56 | 53 | 6 | 372,499 | 9,631,523 | 137.7 → 136.6 | 1599.8 → 1670.7 | +4.4% |
| v2 六段未命中 | 38 | 35 | 0 | 0 | 9,029,648 | 0.0 → 0.0 | 613.0 → 594.9 | -2.9% |
| v2 六段热查 | 1 | 0 | 0 | 0 | 20,836 | 0.0 → 0.0 | 25.5 → 28.8 | +13.2% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 0 | 30,739 | 0.0 → 0.0 | 112.5 → 126.1 | +12.1% |

- 逐次核对有序 ID、分数、正文、属性及完整结果摘要，28 个对象的 ETag 保持一致。主测共 130 对查询、6,020 次 HTTP 请求。忽略完成顺序后，每对查询的对象、Range、实际返回区间和响应体长度均相同。没有重复传输 `docs.kcol` 字节。同一批对象另做 1 轮无附加延迟的对照，52 次查询也通过相同核对。
- 跨段命中时，同时读取正文的段数峰值从 1 升至 4。四段各一页时，4 次 GET 可以同时进行。四段各两页时，基线已经能并行读取同一段的两页，跨段并行后 8 次 GET 可分两轮完成。将并发设为 1 时仍为串行。命中集中在一页、未命中、热查和磁盘重开时，没有可跨段并行的正文请求。
- 六段 v2 的正文耗时中位数下降 60.7%，完整查询耗时基本持平。5 轮中基线耗时为 988.5–1,211.3 ms，新版为 894.0–1,305.7 ms。该场景的 56 次 HTTP 请求中仅 6 次读取正文。另用相同对象、20 ms 附加延迟和空客户端缓存，单独交替复测 10 轮，正文耗时中位数为 137.8 → 49.4 ms，整次查询为 1,032.6 → 997.7 ms，只有 5 轮整次查询更快。复测单独统计。该场景尚未观察到稳定的端到端提速。
- 这组样本的下载量持平。跨空隙合并仍按段估算成本，其他命中分布和网络条件可能改变合并决策。本地合成负载的耗时不能直接外推到公网。运行 `cargo test --locked -p kallima-core --test hotcache_hierarchical_and_crypto ranked_text_pages_share_range_slots_across_segments` 可复核跨段重叠、并发及字节上限、排名和正文、缓存复用，以及坏页失败后的内存释放和重试。

## 26. Slice 27 跨段并行读取全文索引

Slice-26（`93cdeba`）与 Slice-27 的 release Python SDK 读取上节同一批 MinIO 对象。四段共 15,360 篇，六段共 64,512 篇。代理给每次 HTTP 请求独立增加 20 ms 等待，不限带宽。两版按 AB、BA、AB、BA、AB 交替运行，每轮各测 26 个场景，共 260 次强一致 BM25 Top-10 查询，包含属性。

- 默认 2 个查询 CPU 线程，单次查询最多同时执行 4 个 Range。单路对照将 `io.max_parallel_ranges` 设为 1。v2 使用 `tantivy-split-v2` 的按需索引读取。v1 使用默认的 `tantivy-split-v1`，无 KSP2 索引块请求。
- 除热查和磁盘重开外，每次查询使用新客户端和空缓存。热查复用客户端，磁盘重开仅保留缓存目录。服务端和系统页缓存未清空。耗时为 5 轮中位数，按 Slice-26 → Slice-27 展示。两版相同的计数和下载量只列一次。
- HTTP 总数包含 LIST 和 Range，下载量为全部响应体。索引块 GET 统计从 `ft.idx` 数据区按 16 KiB 边界发起的读取，包含预取及按需读取，排除 KSG2 段尾和 KSP2 热缓存探测与补读。索引块耗时从首个数据块请求到达代理算到最后一个读完上游响应，含请求间隔，无请求时记为 0。查询耗时覆盖 Python SDK 的 `query` 调用。

| 场景 | HTTP | Range | 总下载量（B） | 索引块 GET | 索引块耗时（ms） | 查询耗时（ms） | 查询耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 36 | 33 | 6,139,593 | 13 | 355.1 → 193.5 | 546.5 → 395.9 | -27.6% |
| v2 四段各两条 | 39 | 36 | 6,488,363 | 12 | 324.4 → 185.5 | 544.2 → 412.6 | -24.2% |
| v2 六段各一条 | 56 | 53 | 9,631,523 | 23 | 628.3 → 314.7 | 1,041.5 → 603.5 | -42.1% |
| v2 六段集中命中首段 | 41 | 38 | 9,070,896 | 13 | 362.2 → 228.7 | 629.8 → 484.8 | -23.0% |
| v2 六段未命中 | 38 | 35 | 9,029,648 | 11 | 404.7 → 181.1 | 656.8 → 417.3 | -36.5% |
| v2 六段各一条、并发设为 1 | 56 | 53 | 9,631,523 | 23 | 636.3 → 612.8 | 1,419.2 → 1,452.7 | +2.4% |
| v2 六段热查 | 1 | 0 | 20,836 | 0 | 0.0 → 0.0 | 25.7 → 25.0 | -2.8% |
| v2 六段磁盘重开 | 3 | 0 | 30,739 | 0 | 0.0 → 0.0 | 129.3 → 99.8 | -22.8% |
| v1 四段各一条 | 23 | 20 | 3,619,843 | — | — | 204.5 → 205.6 | +0.5% |
| v1 六段各一条 | 33 | 30 | 6,079,833 | — | — | 285.3 → 287.5 | +0.8% |

- 主测的 130 对查询共发出 6,020 次 HTTP 请求。忽略顺序、保留重复次数，逐对核对请求、实际响应区间、字节数、状态和 ETag，全部相同。28 个对象保持不变。有序 ID、分数、正文、属性和完整结果摘要均与基线一致。另测 3 轮不附加延迟的对照，156 次查询也通过相同核对。
- v2 六段各命中一条时，56 次请求包括 3 次命名空间读取、6 次段尾读取、6 次热缓存探测、12 次列元数据读取、23 次索引块读取和 6 次正文读取。23 次索引块请求合计 8,650,752 B，同时读取索引块的段数峰值从 1 升到 2，索引块耗时中位数下降 49.9%。完整查询 5 轮均更快，基线为 870.3–1,311.6 ms，新版为 592.8–672.9 ms。各阶段单独取中位数，差值不能直接相加。
- v2 四段各一条的完整查询有 4 轮更快，四段各两条有 5 轮更快。即使命中只在首段或完全未命中，搜索仍要检查其他段的全文索引。v1、单路配置和未发出索引块请求的热查及磁盘重开用作对照，本地调度及缓存会影响耗时。此次测量使用合成语料，未限制带宽，不能直接外推到公网。
- 运行 `cargo test --locked -p kallima-core --test hotcache_hierarchical_and_crypto cold_bm25_blocks_overlap_only_with_range_slots_and_query_workers` 可复核真实索引数据块的跨段重叠、单线程、单路 Range、内存回退、取消后重试和结果排序。并发断言要求两个不同段的请求同时到达，不以耗时为判据。

## 27. Slice 28 按查询词读取大词典

Slice-27（`9b986da`）与 Slice-28 的 release Python SDK 交替查询上节同一批 28 个 MinIO 对象，未重建索引。主测每次 HTTP 独立增加 20 ms 等待，不限带宽。四段共 15,360 篇，六段共 64,512 篇。强一致 BM25 Top-10 包含属性，每个场景各 5 对查询。默认 2 个查询线程、4 个并行 Range，单路对照设 `max_parallel_ranges=1`。

除复用客户端的热查和保留磁盘缓存的重开外，均使用空客户端缓存。HTTP 包含 LIST 和 Range，总下载量按全部响应体计。词典列将实际响应区间与 KSP2 内部 `.term` 文件求交，只计索引块读取，排除段尾和打开热缓存的探测。表中为 Slice-27 → Slice-28 的中位数，两版相同的数值只列一次。

| 场景 | HTTP | Range | 词典（B） | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 36 → 43 | 33 → 40 | 5,363,504 → 546,608 | 6,139,593 → 1,322,697 | -78.5% | 404.9 → 406.5 | +0.4% |
| v2 四段各两条 | 39 → 43 | 36 → 40 | 5,363,504 → 300,848 | 6,488,363 → 1,425,707 | -78.0% | 408.7 → 383.4 | -6.2% |
| v2 四段未命中 | 24 → 26 | 21 → 23 | 5,361,367 → 134,871 | 5,625,497 → 399,001 | -92.9% | 290.8 → 254.3 | -12.5% |
| v2 六段各一条 | 56 → 64 | 53 → 61 | 8,410,959 → 989,007 | 9,631,523 → 2,209,571 | -77.1% | 683.8 → 593.3 | -13.2% |
| v2 六段集中命中首段 | 41 → 43 | 38 → 40 | 8,408,811 → 495,339 | 9,070,896 → 1,157,424 | -87.2% | 514.3 → 406.7 | -20.9% |
| v2 六段未命中 | 38 → 40 | 35 → 37 | 8,408,811 → 495,339 | 9,029,648 → 1,116,176 | -87.6% | 442.9 → 329.7 | -25.6% |
| v2 四段各一条、单路 | 36 → 43 | 33 → 40 | 5,363,504 → 546,608 | 6,139,593 → 1,322,697 | -78.5% | 927.1 → 1,102.0 | +18.9% |
| v2 六段各一条、单路 | 56 → 64 | 53 → 61 | 8,410,959 → 989,007 | 9,631,523 → 2,209,571 | -77.1% | 1,510.6 → 1,486.0 | -1.6% |
| v2 六段热查 | 1 | 0 | 0 | 20,836 | 0 | 27.6 → 29.7 | +7.7% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,739 | 0 | 108.9 → 92.3 | -15.3% |
| 默认 v1 六段各一条 | 33 | 30 | — | 6,079,833 | 0 | 291.5 → 279.1 | -4.3% |

- 主测共 260 次查询，HTTP 总数从 3,010 增至 3,225。两版逐对核对全部结果字段、顺序、分数、正文、属性和对象 ETag。45 对 v2 冷查全部减少下载，变化集中在索引块。其余 85 对查询的请求和响应区间相同。另测 3 轮不附加延迟的对照，156 次查询全部通过核对。
- 六段未命中时，词典占基线 8,421,376 B 索引块的 99.85%。按路径读取后索引块共 507,904 B。六段各一条时，索引块从 23 次 GET、8,650,752 B 变为 31 次 GET、1,228,800 B，完整查询有 4 轮更快。更多离散请求会增加往返，单路读取尤其明显。复用客户端仍需构建查询私有词典，热查耗时也可能增加。
- 补充组保留 20 ms 等待，代理按 32 KiB 分块，对所有并行响应体合计限速 100 Mbit/s。各 5 对 v2 六段冷查，每段一条从 1,486.2 降至 734.6 ms，未命中从 1,182.3 降至 411.1 ms。请求数和响应字节与主测一致。合成语料每段包含约 640 KiB 的高熵原始填充数据（转为十六进制写入正文），形成较大的词典。实际收益随词典大小、词项分布、带宽和请求延迟变化。
- 运行 `cargo test --locked -p kallima-core --test ksp2_query_ranges large_ksp2_dictionary_is_sparse_and_query_local` 可复核按需读取、排序与打分、查询隔离、字段加权、截断重试和低内存回退。

## 28. Slice 29 FST 导航节点热缓存

Slice-28（`f0a9a7c`）读取上节原有的 MinIO 样本。Slice-29 的 release SDK 将相同语料按相同行数重新建段，使新增的导航节点进入热缓存。四段共 15,360 篇，六段共 64,512 篇。两套对象分别固定 28 个 ETag，10 对正文 FST 逐字节相同。独立建段产生的时间戳、部分词频表及压缩长度可能不同。所有 KHOT 切片均已逐片对照原始索引文件。

主测给每次 HTTP 独立增加 20 ms 等待，不限带宽。两版按 AB、BA 交替运行 5 轮，每轮各 26 个场景。强一致 BM25 Top-10，包含属性。默认 2 个查询线程、最多 4 个并行 Range。单路对照将 `max_parallel_ranges` 设为 1。除热查复用客户端、磁盘重开保留缓存目录外，均使用新客户端和空缓存。服务端和系统页缓存未清空。

表中为 Slice-28 → Slice-29 的中位数。相同数值只列一次。HTTP 包含 LIST 和 Range，总下载量包含所有响应体，索引数据块 GET 排除段尾和热缓存打开。耗时覆盖 Python SDK 的 `query` 调用。

| 场景 | HTTP | Range | 索引数据块 GET | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 43 → 33 | 40 → 30 | 20 → 10 | 1,322,697 → 863,964 | -34.7% | 408.7 → 312.2 | -23.6% |
| v2 四段各两条 | 43 → 37 | 40 → 34 | 16 → 10 | 1,425,707 → 1,212,734 | -14.9% | 381.3 → 353.5 | -7.3% |
| v2 四段集中命中首段 | 30 → 23 | 27 → 20 | 10 → 3 | 539,420 → 359,215 | -33.4% | 315.3 → 257.3 | -18.4% |
| v2 四段未命中 | 26 → 19 | 23 → 16 | 7 → 0 | 399,001 → 251,564 | -37.0% | 306.8 → 167.2 | -45.5% |
| v2 四段各一条、单路 | 43 → 33 | 40 → 30 | 20 → 10 | 1,322,697 → 863,964 | -34.7% | 1,002.2 → 882.0 | -12.0% |
| v2 六段各一条 | 64 → 49 | 61 → 46 | 31 → 16 | 2,209,571 → 1,636,138 | -26.0% | 613.7 → 476.0 | -22.4% |
| v2 六段集中命中首段 | 43 → 31 | 40 → 28 | 15 → 3 | 1,157,424 → 878,903 | -24.1% | 407.4 → 343.8 | -15.6% |
| v2 六段未命中 | 40 → 27 | 37 → 24 | 13 → 0 | 1,116,176 → 608,279 | -45.5% | 337.4 → 242.5 | -28.1% |
| v2 六段各一条、单路 | 64 → 49 | 61 → 46 | 31 → 16 | 2,209,571 → 1,636,138 | -26.0% | 1,493.4 → 1,135.1 | -24.0% |
| v2 六段热查 | 1 | 0 | 0 | 20,836 | 0 | 28.6 → 29.6 | +3.4% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,739 | 0 | 90.2 → 89.7 | -0.5% |
| v1 六段各一条 | 33 | 30 | — | 6,079,833 → 6,075,124 | -0.1% | 285.3 → 304.2 | +6.6% |

- 45 对 v2 冷查的 HTTP 总数从 1,980 降到 1,505，总下载量从 58,511,320 B 降到 41,554,495 B。每一对的请求数和下载量均减少，42 对更快。六段各一条时，索引块从 1,228,800 B 降到 655,360 B，5 轮均更快。六段热查只剩 1 次 HTTP，耗时中位数增加 1.0 ms。默认 v1 不走该优化，作为本机波动对照。
- 六段未命中时，原有的 13 次索引块 GET 全部消除。余下 27 次请求包括 3 次命名空间读取、6 次段尾读取、6 次 32 KiB 探测和 12 次列元数据读取。探测及段尾仍带回 167,477 B 的 `.term` 字节。六段的压缩热缓存合计从 8,188 B 增到 16,609 B，单段最大的完整打开包为 3,628 B。没有额外的热缓存补读。
- 主测 260 次查询逐对核对有序 ID、分数、正文、属性和除建段时间戳外的稳定结果字段。另在新旧 SDK 间交叉读取两套样本，每套各 106 组词项和匹配模式，同一套段上的完整结果一致，前缀展开超限行为相同。
- 两组补充实验各 3 轮、156 次查询。无附加等待时，六段各一条从 109.1 降到 62.6 ms，未命中从 56.8 降到 39.3 ms。保留每次 20 ms 等待并将并行响应体合计限速至 100 Mbit/s 时，六段各一条从 735.5 降到 585.8 ms，未命中从 392.4 降到 253.9 ms。两组均通过相同的结果核对。
- 本次使用合成语料和本地代理。文档频率仅作为建段时的选择依据，线上查询热点可能不同。建段需额外遍历适用的正文词典，该成本未计入查询耗时。运行 `cargo test --locked -p kallima-core --test ksp2_query_ranges` 可复核导航命中、旧段回退和结果一致性。运行 `cargo test --locked -p kallima-core --lib index::fulltext::` 可复核节点片段不完整及打开包超出容量时的处理。

## 29. Slice 30 段尾与文档元数据合读

本地 MinIO（RELEASE.2025-10-15T17-29-55Z），同一台机器有效配额 4 CPU、32 GiB。基线为 `ca6c7a9` 读取 Slice 29 原段，候选为 Slice 30 读取新建段。两版使用相同的 Release 构建参数、Python 3.12、语料、ID、属性、写入顺序和查询参数。分别固定 28 个对象的 ETag，覆盖 `tantivy-split-v2` 和默认的 `tantivy-split-v1`。下表中 v1 和 v2 指全文后端，两组容器均为 KSG2。

沿用上一轮的 26 个场景。四段按 8,192、4,096、2,048、1,024 篇建段，六段在前面增加 32,768、16,384 篇。每批最多 1,024 篇，每段写完执行一次非全量合并。强一致 BM25 Top-10，返回属性，2 个查询线程，最多 4 个并行 Range，单路对照固定为 1。冷查每次使用新客户端和空缓存。热查复用客户端，磁盘重开保留缓存目录。未清空服务端和系统页缓存。

主测每个 HTTP 请求独立增加 20 ms 等待，不限带宽。两版按 AB、BA 交替运行 5 轮，表中为各场景中位数，左边为旧版，右边为新版，数值相同时只列一次。HTTP 包括 LIST、普通 GET 和 Range，下载量计所有响应体。单独元数据 GET 只统计为读取列元数据而单独发出的请求。计时覆盖 SDK 的 `query` 调用，排除建段和客户端创建。

| 场景 | HTTP | Range | 单独元数据 GET | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 33 → 25 | 30 → 22 | 8 → 0 | 863,964 → 852,210 | -1.4% | 306.6 → 265.8 | -13.3% |
| v2 四段各两条 | 37 → 29 | 34 → 26 | 8 → 0 | 1,212,734 → 1,200,980 | -1.0% | 352.4 → 306.9 | -12.9% |
| v2 四段集中命中首段 | 23 → 15 | 20 → 12 | 8 → 0 | 359,215 → 347,461 | -3.3% | 265.8 → 210.7 | -20.7% |
| v2 四段未命中 | 19 → 11 | 16 → 8 | 8 → 0 | 251,564 → 239,810 | -4.7% | 174.7 → 121.7 | -30.3% |
| v2 四段各一条、单路 | 33 → 25 | 30 → 22 | 8 → 0 | 863,964 → 852,210 | -1.4% | 794.9 → 577.2 | -27.4% |
| v2 六段各一条 | 49 → 37 | 46 → 34 | 12 → 0 | 1,636,138 → 1,589,447 | -2.9% | 575.8 → 430.5 | -25.2% |
| v2 六段集中命中首段 | 31 → 19 | 28 → 16 | 12 → 0 | 878,903 → 832,212 | -5.3% | 347.1 → 280.9 | -19.1% |
| v2 六段未命中 | 27 → 15 | 24 → 12 | 12 → 0 | 608,279 → 594,356 | -2.3% | 249.1 → 170.8 | -31.4% |
| v2 六段各一条、单路 | 49 → 37 | 46 → 34 | 12 → 0 | 1,636,138 → 1,589,447 | -2.9% | 1,162.9 → 869.6 | -25.2% |
| v2 六段热查 | 1 | 0 | 0 | 20,836 → 20,837 | <0.05% | 27.9 → 27.4 | -1.7% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,739 → 30,932 | +0.6% | 94.2 → 91.7 | -2.6% |
| v1 四段各一条 | 23 → 15 | 20 → 12 | 8 → 0 | 3,619,873 → 3,608,073 | -0.3% | 221.5 → 171.5 | -22.6% |
| v1 六段各一条 | 33 → 22 | 30 → 19 | 12 → 1 | 6,075,124 → 6,062,686 | -0.2% | 287.8 → 236.5 | -17.8% |
| v1 六段未命中 | 27 → 16 | 24 → 13 | 12 → 1 | 5,702,625 → 5,690,187 | -0.2% | 238.5 → 185.4 | -22.3% |

- 18 个冷查场景每版各 90 次，HTTP 总数从 2,670 降到 1,810（−32.2%），少掉的 860 次请求全部来自独立元数据 GET（880 → 20）。总下载量从 248,241,155 B 降到 246,633,565 B（−0.65%）。所有冷查场景的耗时中位数均下降，幅度为 12.9% 至 35.1%。这些合计值按本次测试场景等权计算。
- 六段 v2 各命中一条时，段尾 GET 合计从 24,576 B 变为 147,289 B，包含六个完整的后帧。六个前帧随 KSP2 探测带回。正文仍然只读 6 页、372,499 B。未命中时两版都没有读取正文。六段 v1 最大段的全文索引与前帧合计 1,290,987 B，超过 1 MiB 上限，该段保留一次独立前帧 GET。
- 主测的 260 次查询均逐对核对有序 ID、精确分数、正文、属性和除建段时间戳外的稳定字段。两套独立构建的索引物理布局可以不同。六段 v2 各命中一条的 46,691 B 降幅中，32,768 B 来自索引数据块的实际读取量差异（655,360 → 622,592 B）。段尾探测少带回 14,124 B 索引数据，目录及其他响应增加 201 B。热查和磁盘重开都维持零段 Range，清单提示会略增响应体积。
- 两组补充实验各 3 轮、156 次查询，均通过相同的结果和字节覆盖检查。无额外等待时，v2 六段各一条从 75.5 降到 58.1 ms，v1 四段未命中从 30.0 增至 33.4 ms。每请求等待 20 ms 且所有响应体共享 100 Mbit/s 时，v2 六段各一条从 564.7 降到 506.2 ms，未命中从 254.1 降到 200.9 ms。v1 有四个冷查场景的中位数增加 0.2% 至 2.3%，其中六段各一条从 654.8 增至 670.1 ms。v1 仍需完整下载索引。短轮次的本地结果受调度和缓存影响，不能外推到生产端点。

**固定物理对象的独立对照**。为排除重建差异，再让两版 Release SDK 读取同一批 Slice 30 新段，固定 28 个对象的 ETag，仍按相同参数和每次 HTTP 增加 20 ms 的条件交替运行 3 轮。78 对查询的完整结果（包括时间戳）、正文与索引数据块的 Range 和字节数均一致。

| 同一批新段 | HTTP | 总下载量（B） | 重复读取的列数据（B） | 查询耗时中位数（ms） |
| --- | ---: | ---: | ---: | ---: |
| v2 六段各一条 | 49 → 37 | 1,603,563 → 1,589,447 | 14,116 → 0 | 504.9 → 439.8 |
| v2 六段未命中 | 27 → 15 | 608,472 → 594,356 | 14,116 → 0 | 246.6 → 188.2 |
| v1 六段各一条 | 33 → 22 | 6,076,808 → 6,062,686 | 14,122 → 0 | 281.4 → 234.7 |

旧版能读取新段，但会在 4 KiB 探测之后重新获取已部分覆盖的后帧。新版复用这些字节。六段 v2 各一条的索引数据块在两版中均为 622,592 B，正文均为 372,499 B。另用两版 SDK 交叉读取两套六段 v2 样本，每套 106 组词项和模式，完整结果与前缀展开上限行为一致。

执行 `python3 scripts/dev.py cargo test -p kallima-core --test hotcache_hierarchical_and_crypto` 可复核精确范围、短提示补读、异常提示、首尾帧损坏、预算回退、缓存恢复和正文按需读取。全工作区 225 项 Rust 测试与 31 项本地 Python 测试通过。两项需要真实 OSS 的 Python 测试未运行。独立的 Suite 1 在本机自动选择 `full`，进程峰值 RSS 为 647.0 MiB，固定 `--profile lite` 时为 342.5 MiB。

## 30. Slice 31 按命中词读取 TermInfo

本地 MinIO（RELEASE.2025-10-15T17-29-55Z），同一台机器有效配额 4 CPU、32 GiB。基线为 `5521a2d` 的 Release SDK 和 Slice 30 原段，候选为 Slice 31 的 Release SDK 和同样语料重建的段。另让两个 SDK 读取同一批 Slice 31 新段，排除物理布局差异。每套样本逐轮核对 28 个对象的 ETag。v2 和 v1 分别指 `tantivy-split-v2` 和默认的 `tantivy-split-v1`，容器均为 KSG2。

沿用上一节的 26 个场景、Python 3.12、Release 构建参数、语料生成规则、写入次序、查询次序和缓存设置。四段依次为 8,192、4,096、2,048、1,024 篇，六段在前面增加 32,768 和 16,384 篇。每批至多 1,024 篇，每段写完执行一次非全量合并。强一致 BM25 Top-10，返回属性，2 个查询线程，最多 4 个并行 Range，单路对照固定为 1。冷查用新客户端和空缓存，热查复用客户端，磁盘重开保留缓存目录。未清空服务端和系统页缓存。

主测每个 HTTP 请求独立等待 20 ms，不限带宽，两版按 AB、BA 交替运行 5 轮。下表为中位数，左侧为旧版，右侧为新版，相同值只列一次。HTTP 包括 LIST、普通 GET 和 Range，下载量计全部响应体。索引块 GET 只计 KSP2 打开后为查询读取的数据块。计时覆盖 Python SDK 的 `query` 调用，排除建段和客户端创建。

| 场景 | HTTP | Range | 索引块 GET | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 25 → 23 | 22 → 20 | 10 → 8 | 852,210 → 770,254 | -9.6% | 274.3 → 244.2 | -11.0% |
| v2 四段各两条 | 29 → 28 | 26 → 25 | 10 → 9 | 1,200,980 → 1,119,024 | -6.8% | 283.6 → 297.8 | +5.0% |
| v2 四段集中命中首段 | 15 → 14 | 12 → 11 | 3 → 2 | 347,461 → 298,273 | -14.2% | 211.8 → 200.4 | -5.4% |
| v2 四段未命中 | 11 | 8 | 0 | 239,810 → 239,774 | 减少不足 0.05% | 120.6 → 151.0 | +25.2% |
| v2 四段各一条、单路 | 25 → 23 | 22 → 20 | 10 → 8 | 852,210 → 770,254 | -9.6% | 573.6 → 567.8 | -1.0% |
| v2 六段各一条 | 37 → 33 | 34 → 30 | 16 → 12 | 1,589,447 → 1,229,107 | -22.7% | 489.7 → 385.9 | -21.2% |
| v2 六段集中命中首段 | 19 → 18 | 16 → 15 | 3 → 2 | 832,212 → 635,712 | -23.6% | 278.4 → 244.3 | -12.2% |
| v2 六段未命中 | 15 | 12 | 0 | 594,356 → 594,464 | <0.05% | 174.4 → 176.2 | +1.0% |
| v2 六段各一条、单路 | 37 → 33 | 34 → 30 | 16 → 12 | 1,589,447 → 1,229,107 | -22.7% | 859.5 → 805.4 | -6.3% |
| v2 六段热查 | 1 | 0 | 0 | 20,837 | 0 | 40.0 → 28.2 | -29.5% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,932 → 30,931 | 减少不足 0.05% | 96.6 → 88.0 | -8.9% |
| v1 四段各一条 | 15 | 12 | 0 | 3,608,073 → 3,607,484 | 减少不足 0.05% | 172.1 → 173.6 | +0.9% |
| v1 六段各一条 | 22 | 19 | 0 | 6,062,686 → 6,060,456 | 减少不足 0.05% | 252.5 → 245.1 | -2.9% |
| v1 六段未命中 | 16 | 13 | 0 | 5,690,187 → 5,687,957 | 减少不足 0.05% | 181.1 → 180.6 | -0.3% |

- 9 个 v2 冷查场景，每版 45 次。HTTP 总数从 1,065 降至 990（−7.0%），总下载量从 40,490,665 B 降至 34,429,845 B（−15.0%）。其中索引块 GET 从 340 降至 265，索引块下载从 11,714,560 B 降至 5,652,480 B（−51.7%）。每版 45 次查询的平均耗时从 390.2 降至 370.9 ms。这里各场景等权，包含单路对照。
- v1 仍读取整个索引，45 次冷查均合计 745 个请求。两版 v1 的总下载量为 206,142,900 和 206,083,575 B，差异来自重建。混合计算 v1 和 v2 的 90 次冷查，HTTP 总数从 1,810 降至 1,735（−4.1%），下载量从 246,633,565 B 降至 240,513,420 B（−2.5%）。
- 六段 v2 的压缩 KHOT 合计从 16,592 B 增至 31,973 B。新增的原始目录合计 20,454 B，18 个热块共 11,014 B。所有样本中最大的完整打开包为 7,233 B，均在原有的 32 KiB 探测范围内。没有补读。建段时间和新增的本地解压开销未单独测量。

**同一批物理段的对照**。每次请求仍等待 20 ms，交替执行 3 轮。两版共读 28 个固定的新对象，78 对查询的完整结果（含时间戳）、段打开区间和正文区间全部相同。21 对查询减少了索引块的读取范围，总计少读 3,489,792 B，没有新增读取区间。其余 57 对查询的索引块区间完全相同。

| 同一批新段 | HTTP | 总下载量（B） | 索引块下载（B） | 查询耗时中位数（ms） |
| --- | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 25 → 23 | 835,790 → 770,254 | 245,760 → 180,224 | 280.9 → 244.3 |
| v2 四段各两条 | 30 → 28 | 1,184,560 → 1,119,024 | 245,760 → 180,224 | 301.3 → 264.7 |
| v2 四段未命中 | 11 | 239,774 | 0 | 122.6 → 120.5 |
| v2 六段各一条 | 37 → 33 | 1,589,555 → 1,229,107 | 622,592 → 262,144 | 423.3 → 361.4 |
| v2 六段集中命中首段 | 19 → 18 | 832,320 → 635,712 | 229,376 → 32,768 | 279.6 → 280.1 |
| v2 六段未命中 | 15 | 594,464 | 0 | 179.7 → 179.5 |
| v2 六段各一条、单路 | 37 → 33 | 1,589,555 → 1,229,107 | 622,592 → 262,144 | 908.1 → 771.1 |

六段各命中一条时，少读的 360,448 B 全部来自与 `.term` 相交的查询块。按文件边界计算，块内词典字节从 382,799 降至 22,351 B，其中正文 TermInfo 目录和压缩数据分别从 19,252 B 和 315,056 B 降至 0。其余节省来自原先随对齐块带回的相邻数据。两版段打开均为 12 次、563,533 B，正文均为 6 页、372,499 B。主测用独立建段，总下载降幅比同段对照小 108 B，来自打开阶段和段外响应的差异。

**计时波动与补充实验**

- 四段 v2 未命中时，两版均发出 11 个请求，索引块和正文读取均为零。主测中位数增加 25.2%。新版最慢一轮为 322.2 ms，从首个请求进入代理到首个段请求进入代理相隔 153 ms，旧版该轮约 67 ms。这段等待发生在查询词典之前。两版在不同轮次均有较慢的 HTTP 响应，无法从这组结果确定延迟变化的原因。
- 保持对象、参数和顺序不变，另做完整 5 轮复测。主测和复测均保留全部查询。v2 冷查的请求和总下载量与主测相同，平均耗时从 391.4 降至 360.9 ms。四段未命中从 121.3 变为 122.6 ms（+1.1%），四段各两条从 304.6 降至 272.7 ms（−10.5%），主测中该项为 +5.0%。六段各一条从 431.9 降至 373.0 ms（−13.6%），两次的请求与下载收益一致，耗时降幅有差异。
- 两组补充实验各跑 3 轮。六段 v2 分散命中时，无额外等待的耗时从 52.5 变为 52.4 ms。每次请求仍等待 20 ms 且所有响应体共享 100 Mbit/s 时，耗时从 492.1 降至 452.8 ms。两组的 HTTP 次数和下载量与主测相同。六段热查和磁盘重开在各组均无段 Range，不能将这两类查询的时间波动归因于节省了远程读取。
- 5 组共 988 次计时查询。不同批次重建的段逐对核对有序 ID、精确分数、正文、属性及除创建和更新时间外的全部返回字段。另对两套六段 v2 样本交叉验证每套 106 组查询，覆盖多词、短语和前缀限制。再从新样本最大段的 66,079 个词中取各块首词、相邻词和词典末词，共 777 个。逐个核对全部结果并用新版 4 路并发反序重查，结果一致。
- 这些是本地合成语料上的结果。词项分布、段布局、并行调度和链路带宽会影响收益。只对满足稀疏 FST 条件且有完整提示的 v2 正文词典生效。旧段可照常读取，新建段或重新合并后可获得提示。多词查询会合读缺块之间的空隙，命中词相距很远时可能仍需读入大部分词项信息。

执行 `python3 scripts/dev.py cargo test --locked -p kallima-core --test ksp2_query_ranges` 可复核同一索引移除 TermInfo 提示前后的块读取与排序。执行 `python3 scripts/dev.py cargo test --locked -p kallima-core --lib index::fulltext::` 可复核异常目录、不完整块和超预算回退。全工作区 227 项 Rust 测试和 31 项本地 Python 测试通过。两项需要真实 OSS 的 Python 测试未运行。Suite 1 在本机自动选择 `full`，进程峰值 RSS 为 649.5 MiB，固定 `--profile lite` 时为 343.4 MiB。

## 31. Slice 32 缓存短倒排表

本轮优化发生在 `tantivy-split-v2` 建段时。上一轮六段分散命中的 12 次索引块 GET 中，有 6 次仅为读取倒排表发出，每次至少读 16 KiB。Slice 32 在 KHOT v1 中保留一组短倒排表，让原有读端直接命中。超出预算的倒排表仍按需读取。默认后端 `tantivy-split-v1` 保持原有路径。

在同一台有效配额为 4 CPU、32 GiB 的机器上使用本地 MinIO（RELEASE.2025-10-15T17-29-55Z）。基线为 `1c23b83` 的 Release SDK 和 Slice 31 的原始 28 个对象。候选为 Slice 32 的 Release SDK 和按相同参数重建的 28 个对象。逐轮核对每套对象的 ETag。另让两个 SDK 共读同一批新段，验证旧读端对新增缓存片段的兼容性。

沿用上一节的 Python 3.12、Release 构建参数、语料生成器、ID、属性、写入与查询顺序和 26 个场景。四段依次为 8,192、4,096、2,048、1,024 篇，六段在前面增加 32,768、16,384 篇。每批至多 1,024 篇，每段写完执行一次非全量合并。强一致 BM25 Top-10，返回属性，2 个查询线程，最多 4 个并行 Range，单路对照固定为 1。冷查使用新客户端和空缓存。热查复用客户端，磁盘重开保留缓存目录。未清空服务端和系统页缓存。

主测每个 HTTP 请求独立等待 20 ms，不限带宽。两版按 AB、BA 交替运行 5 轮。下表为中位数，左侧为旧版，右侧为新版，相同值只列一次。HTTP 包括 LIST、普通 GET 和 Range，下载量计所有响应体。索引块 GET 只计 KSP2 打开后为查询读取的数据块。计时覆盖 Python SDK 的 `query` 调用，排除建段和客户端创建。

| 场景 | HTTP | Range | 索引块 GET | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 23 → 19 | 20 → 16 | 8 → 4 | 770,254 → 704,710 | -8.5% | 251.8 → 195.1 | -22.5% |
| v2 四段各两条 | 28 → 24 | 25 → 21 | 9 → 5 | 1,119,024 → 1,069,864 | -4.4% | 275.7 → 223.7 | -18.9% |
| v2 四段集中命中首段 | 14 → 13 | 11 → 10 | 2 → 1 | 298,273 → 281,881 | -5.5% | 191.1 → 179.7 | -6.0% |
| v2 四段未命中 | 11 | 8 | 0 | 239,774 → 239,766 | 减少不足 0.05% | 122.5 → 130.5 | +6.5% |
| v2 四段各一条、单路 | 23 → 19 | 20 → 16 | 8 → 4 | 770,254 → 704,710 | -8.5% | 532.3 → 464.0 | -12.8% |
| v2 六段各一条 | 33 → 27 | 30 → 24 | 12 → 6 | 1,229,107 → 1,130,718 | -8.0% | 591.2 → 297.2 | -49.7% |
| v2 六段集中命中首段 | 18 → 17 | 15 → 14 | 2 → 1 | 635,712 → 619,243 | -2.6% | 254.6 → 218.2 | -14.3% |
| v2 六段未命中 | 15 | 12 | 0 | 594,464 → 594,379 | 减少不足 0.05% | 179.5 → 176.7 | -1.6% |
| v2 六段各一条、单路 | 33 → 27 | 30 → 24 | 12 → 6 | 1,229,107 → 1,130,718 | -8.0% | 788.2 → 707.5 | -10.2% |
| v2 六段热查 | 1 | 0 | 0 | 20,837 | 0 | 30.4 → 26.8 | -11.8% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,931 | 0 | 96.5 → 83.8 | -13.2% |
| v1 四段各一条 | 15 | 12 | 0 | 3,607,484 → 3,608,065 | <0.05% | 172.5 → 171.9 | -0.4% |
| v1 六段各一条 | 22 | 19 | 0 | 6,060,456 → 6,063,998 | +0.1% | 248.4 → 242.0 | -2.6% |
| v1 六段未命中 | 16 | 13 | 0 | 5,687,957 → 5,691,499 | +0.1% | 181.1 → 181.5 | +0.2% |

- 9 个 v2 冷查场景每版各 45 次，含单路对照。HTTP 总数从 990 降至 860（−13.1%），下载量从 34,429,845 B 降至 32,379,945 B（−6.0%），平均耗时从 368.1 降至 321.2 ms（−12.7%）。35 次命中查询的请求数均下降，10 次未命中没有索引块 GET。索引块总计从 265 次、5,652,480 B 降至 135 次、3,604,480 B，其中与 `.idx` 文件相交的字节从 2,045,775 B 降至 138,910 B（−93.2%）。
- v1 的 45 次冷查两版均为 745 次请求，下载量从 206,083,575 B 增至 206,168,940 B。v1 仍完整读取全文索引，独立建段的压缩长度和布局可以不同。将两种后端等权合计，每版 90 次冷查的请求数从 1,735 降至 1,605（−7.5%），下载量从 240,513,420 B 降至 238,548,885 B（−0.8%）。
- 六段 v2 分散命中时，索引块 GET 从 12 次降至 6 次，少读 98,304 B。块内 `.idx` 字节从 98,126 降至 5,554 B，剩余字节由相邻的文档存储读取带回。两版段打开均为 12 次，重建后少传 85 B。正文均为 6 页、372,499 B。热查和磁盘重开均维持零段 Range。
- 六段 v2 的 KHOT 压缩后合计从 31,973 B 增至 33,854 B。缓存中 `.idx` 原始片段合计从 2,166 B 增至 25,300 B，含原有的文件元数据。新建样本的 10 个 v2 段逐片核对 `.idx` 原始字节及文件校验和。最大完整打开包为 7,669 B，全部在 32 KiB 探测范围内，没有增加补读。

**20 ms 主测与复测**

主测中六段 v2 各一条的旧版耗时为 387.3 至 980.9 ms。最慢一轮仅打开各段就用了 512.1 ms。两版的查询索引块读取阶段中位耗时分别为 157.4 和 72.7 ms。为观察波动，使用相同对象和参数完整复测 5 轮，保留两次全部数据。下表将每个场景每版的 10 个原始耗时一起取中位数。

| v2 冷查 | 主测（ms） | 复测（ms） | 合并十轮中位数（ms） | 十轮中位数变化 |
| --- | ---: | ---: | ---: | ---: |
| 四段各一条 | 251.8 → 195.1 | 249.4 → 196.3 | 250.6 → 196.3 | -21.7% |
| 四段各两条 | 275.7 → 223.7 | 288.8 → 230.9 | 282.2 → 227.7 | -19.3% |
| 四段集中命中首段 | 191.1 → 179.7 | 191.7 → 171.2 | 191.4 → 178.9 | -6.5% |
| 四段未命中 | 122.5 → 130.5 | 123.5 → 123.9 | 123.0 → 128.8 | +4.7% |
| 四段各一条、单路 | 532.3 → 464.0 | 581.4 → 452.0 | 538.8 → 458.0 | -15.0% |
| 六段各一条 | 591.2 → 297.2 | 367.4 → 302.9 | 387.5 → 302.8 | -21.9% |
| 六段集中命中首段 | 254.6 → 218.2 | 247.9 → 227.8 | 251.2 → 221.2 | -11.9% |
| 六段未命中 | 179.5 → 176.7 | 178.1 → 184.9 | 179.4 → 182.4 | +1.7% |
| 六段各一条、单路 | 788.2 → 707.5 | 798.5 → 662.7 | 793.4 → 682.5 | -14.0% |

两次实验每个场景的请求数和下载量相同。合并十轮后，每版 90 次 v2 冷查的平均耗时从 360.5 降至 312.2 ms（−13.4%）。7 个有命中的场景中位耗时均下降，降幅为 6.5% 至 21.9%。四段和六段未命中分别增加 4.7% 和 1.7%。这两类查询原本就不读取倒排表，HTTP 请求数不变。

**同段对照及带宽影响**

- 两版共读新段，20 ms 条件下交替执行 3 轮。78 对查询的 HTTP、Range、下载量、段打开区间、索引块和正文区间完全相同。六段 v2 各一条均为 27 次、1,130,718 B，中位耗时分别为 315.9 和 308.3 ms。旧读端已经能用新增片段。四段各一条的同段对照即使流量相同也测得 403.2 和 200.3 ms，说明短轮次本地计时波动较大。
- 无额外等待和共享响应体带宽 100 Mbit/s 的对照各跑 3 轮，使用主测的两套独立对象。无额外等待时，六段 v2 分散命中从 89.0 降到 70.8 ms，四段未命中从 22.2 增至 34.3 ms。27 次 v2 冷查的平均耗时从 56.1 增至 65.9 ms。保留 20 ms 等待并限速时，六段分散命中从 449.0 降至 362.6 ms，四段单路从 598.1 增至 716.7 ms，27 次 v2 冷查的平均耗时从 388.4 降至 361.5 ms。

**正确性与适用范围**

- 5 组共 988 次计时查询，逐对核对有序 ID、精确分数、正文、属性和其他返回字段。跨独立建段的比较仅排除创建和更新时间。同段对照包括这两个时间戳。另用两版 SDK 交叉读取两套六段 v2 样本，每套 106 组查询，覆盖冷热词、多词、短语和前缀展开上限。从新样本最大段的 66,079 个词中取 777 个块边界及相邻词，按顺序和 4 路并发反序核对完整结果，均一致。
- 只有新建或重新合并且满足正文 FST 和 TermInfo 条件的 v2 段才能带上新增提示。较长或未选中的倒排表仍会访问远端。实际收益取决于查询词分布、块对齐、网络延迟和缓存状态。新增的建段工作未包含在查询耗时中，本地合成数据的结果不能直接外推至生产对象存储。
- 运行 `python3 scripts/dev.py cargo test --locked -p kallima-core --test ksp2_query_ranges` 可在同一份索引上移除倒排表提示，核对高频词、低频短路径词、冷词及混合查询的读取或评分。运行 `python3 scripts/dev.py cargo test --locked -p kallima-core --lib index::fulltext::` 可复核去重、原始字节预算和打开包超限回退。全工作区 228 项 Rust 测试和 31 项本地 Python 测试通过。两项需要真实 OSS 的 Python 测试未运行。独立的 Suite 1 自动选择 `full`，进程峰值 RSS 为 673.9 MiB，固定 `--profile lite` 时为 343.7 MiB。

## 32. Slice 33 从快速字段读取命中文档 ID

Slice 32 在六段各命中一篇时还需 6 次索引块 GET，均涉及 Tantivy 的 `.store`，用于把排名结果中的段内文档号转成原始文档 ID。Slice 33 在 `tantivy-split-v2` 建段时尝试完整缓存不超过 64 KiB 的单个 `.fast` 文件。压缩后的打开包仍受 32 KiB 探测预算限制。仅当整列可在本地读取且每行有一个原始 ID 时，BM25 才从快速字段取 ID。正文仍从 `docs.kcol` 回填。默认后端 `tantivy-split-v1` 沿用原路径。

**对照方法**

- 同一台机器有效配额为 4 CPU、32 GiB，使用本地 MinIO（RELEASE.2025-10-15T17-29-55Z）、Python 3.12 和相同的 Release SDK 构建参数。基线为 `f1d2d40` 和上节 Slice 32 写出的 28 个对象。新版按相同参数独立建段并固定另 28 个对象。逐轮核对两组对象各自的 ETag。另让两版 SDK 共读同一批新段，分离读端优化与建段布局的影响。
- 复用上轮的语料生成器、ID、属性、写入及查询顺序和 26 个场景。四段依次为 8,192、4,096、2,048、1,024 篇，六段在前面增加 32,768、16,384 篇。每批至多 1,024 篇，每段写完执行一次非全量合并。强一致 BM25 Top-10，返回属性，2 个查询线程，最多 4 个并行 Range，单路对照固定为 1。冷查使用新客户端和空缓存。热查复用客户端，磁盘重开保留缓存目录。未清空服务端和系统页缓存。
- 主测每个 HTTP 请求独立等待 20 ms，不限带宽。两版按 AB、BA 交替运行 5 轮。下表为中位数，左侧为旧版，右侧为新版，相同值只列一次。HTTP 包括 LIST、普通 GET 和 Range，下载量计所有响应体。索引块 GET 只计 KSP2 打开后为查询读取的数据块。计时覆盖 Python SDK 的 `query` 调用，排除建段和客户端创建。

| 场景 | HTTP | Range | 索引块 GET | 总下载量（B） | 下载变化 | 查询耗时（ms） | 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 四段各一条 | 19 → 15 | 16 → 12 | 4 → 0 | 704,710 → 590,034 | -16.3% | 195.5 → 150.3 | -23.1% |
| v2 四段各两条 | 24 → 19 | 21 → 16 | 5 → 0 | 1,069,864 → 938,804 | -12.3% | 226.9 → 181.1 | -20.2% |
| v2 四段集中命中首段 | 13 → 12 | 10 → 9 | 1 → 0 | 281,881 → 265,509 | -5.8% | 166.0 → 141.2 | -15.0% |
| v2 四段未命中 | 11 | 8 | 0 | 239,766 → 239,778 | <0.05% | 120.9 → 119.5 | -1.2% |
| v2 四段各一条、单路 | 19 → 15 | 16 → 12 | 4 → 0 | 704,710 → 590,034 | -16.3% | 452.9 → 349.1 | -22.9% |
| v2 六段各一条 | 27 → 21 | 24 → 18 | 6 → 0 | 1,130,718 → 966,827 | -14.5% | 317.3 → 227.5 | -28.3% |
| v2 六段集中命中首段 | 17 → 16 | 14 → 13 | 1 → 0 | 619,243 → 602,808 | -2.7% | 224.3 → 201.0 | -10.4% |
| v2 六段未命中 | 15 | 12 | 0 | 594,379 → 594,328 | 减少不足 0.05% | 173.1 → 175.6 | +1.5% |
| v2 六段各一条、单路 | 27 → 21 | 24 → 18 | 6 → 0 | 1,130,718 → 966,827 | -14.5% | 647.3 → 505.8 | -21.9% |
| v2 六段热查 | 1 | 0 | 0 | 20,837 | 0 | 27.2 → 26.7 | -1.9% |
| v2 六段磁盘重开 | 3 | 0 | 0 | 30,931 | 0 | 85.2 → 82.6 | -3.0% |
| v1 四段各一条 | 15 | 12 | 0 | 3,608,065 → 3,607,473 | 减少不足 0.05% | 167.5 → 171.1 | +2.1% |
| v1 六段各一条 | 22 | 19 | 0 | 6,063,998 → 6,067,044 | +0.1% | 235.1 → 240.7 | +2.4% |
| v1 六段未命中 | 16 | 13 | 0 | 5,691,499 → 5,694,545 | +0.1% | 176.5 → 178.7 | +1.2% |

**六段各命中一篇的请求拆分**

- 两版均花 3 次请求读取命名空间信息（30,931 B），12 次请求打开段（563,448 → 563,397 B），6 次请求回填正文（372,499 B）。新版省去打开后的全部 6 次索引块 GET，合计 163,840 B，其中与 `.store` 相交的部分为 121,437 B。块对齐会带回相邻区域。总节省的 163,891 B 中另有 51 B 来自重建后的打开响应差异。
- 六个段中完整缓存 `.fast` 的数量从 2 增至 6，缓存的 `.fast` 原始字节从 4,892 增至 72,053。六段 KHOT 压缩后合计从 33,854 增至 47,471 B。四段和六段两个场景的 10 个新版 v2 段都能完整缓存快速字段，最大单段打开包为 14,686 B，均未超出原有 32 KiB 尾部请求。更多常驻字节和更大的段文件是这项优化的代价。
- 额外测两组，每组交替 3 轮，所有场景的请求数和下载量与主测相同。六段各一条在不加延迟时为 62.2 → 41.5 ms，保留 20 ms 延迟且响应体共享 100 Mbit/s 时为 356.7 → 277.7 ms。限速组中，四段各一条单路从 536.7 增至 538.5 ms，六段未命中从 190.7 增至 202.9 ms。

**复测**

在同一批对象上按主测参数再做 5 轮。合并中位数直接取两次实验的全部 10 个值，保留慢样本。

| v2 冷查 | 主测（ms） | 复测（ms） | 合并十轮中位数（ms） | 十轮中位数变化 |
| --- | ---: | ---: | ---: | ---: |
| 四段各一条 | 195.5 → 150.3 | 223.1 → 153.9 | 196.7 → 153.2 | -22.1% |
| 四段各两条 | 226.9 → 181.1 | 227.8 → 177.1 | 227.0 → 179.1 | -21.1% |
| 四段集中命中首段 | 166.0 → 141.2 | 174.0 → 144.6 | 169.5 → 143.9 | -15.1% |
| 四段未命中 | 120.9 → 119.5 | 126.3 → 122.1 | 125.5 → 121.8 | -3.0% |
| 四段各一条、单路 | 452.9 → 349.1 | 448.7 → 348.7 | 451.4 → 348.9 | -22.7% |
| 六段各一条 | 317.3 → 227.5 | 317.9 → 227.1 | 317.6 → 227.3 | -28.4% |
| 六段集中命中首段 | 224.3 → 201.0 | 223.8 → 199.0 | 224.2 → 199.5 | -11.0% |
| 六段未命中 | 173.1 → 175.6 | 176.2 → 175.5 | 173.7 → 175.6 | +1.1% |
| 六段各一条、单路 | 647.3 → 505.8 | 647.5 → 576.5 | 647.4 → 535.7 | -17.3% |

- 10 轮中每版 90 次 v2 冷查，HTTP 请求总数 1,720 → 1,450（减少 15.7%），响应体 64,759,890 → 57,549,490 B（减少 11.1%），单次耗时均值 301.0 → 249.2 ms（减少 17.2%）。这里给 9 个场景相同权重，包含未命中和单路对照。每组 5 轮的请求数都是 860 → 725，下载量都是 32,379,945 → 28,774,745 B。两组的 270 次旧版索引块 GET 均涉及 `.store`，新版均为零。
- 未命中没有 ID 可取，六段未命中中位数上升 1.1%。六段热查和磁盘重开的请求数、下载量均不变。v1 的 90 次冷查每版都是 1,490 个 HTTP 请求，四段、六段各一条的耗时中位数分别上升 4.4%、3.0%。v1 继续使用原有实现，独立建段可能改变压缩长度和块边界。

**两版 SDK 共读相同新段**

保持 20 ms 延迟。首批 3 轮对照中，六段各一条为 27 → 21 次 HTTP，1,163,435 → 966,827 B，294.9 → 241.5 ms。段打开与正文请求相同，差额全是 6 次索引块 GET 的 196,608 B，其中 142,415 B 落在 `.store`。旧版在这批新段上的块对齐与原始段不同，所以节省的字节数也不同。

四段各两条在这组对照中从 23 次请求降至 19 次，但初测耗时从 226.7 增至 336.2 ms。新版 3 个样本为 174.8、336.2、438.4 ms。保持全部 26 个场景和同一批新段，再交替复测 5 轮，未复现同样的中位数回退。下表保留两批结果。两批共 208 对查询的打开区间、正文和完整返回字段一致，其中 56 对少读了索引块，其他 152 对索引块区间相同。没有新增索引块读取。

| v2 冷查 | 同段初测（ms） | 复测（ms） | 合并八轮中位数（ms） | 八轮中位数变化 |
| --- | ---: | ---: | ---: | ---: |
| 四段各一条 | 198.4 → 152.9 | 201.1 → 151.4 | 199.8 → 152.1 | -23.8% |
| 四段各两条 | 226.7 → 336.2 | 224.1 → 181.9 | 225.4 → 190.0 | -15.7% |
| 四段集中命中首段 | 168.0 → 147.2 | 169.2 → 144.1 | 168.6 → 145.0 | -14.0% |
| 四段未命中 | 121.3 → 122.2 | 122.2 → 122.2 | 121.9 → 122.2 | +0.3% |
| 四段各一条、单路 | 451.6 → 343.4 | 442.9 → 368.3 | 447.2 → 346.3 | -22.6% |
| 六段各一条 | 294.9 → 241.5 | 304.0 → 226.5 | 298.6 → 229.2 | -23.2% |
| 六段集中命中首段 | 219.8 → 197.2 | 221.9 → 199.4 | 221.3 → 198.7 | -10.2% |
| 六段未命中 | 181.6 → 172.2 | 178.0 → 173.2 | 178.2 → 172.7 | -3.1% |
| 六段各一条、单路 | 643.5 → 506.7 | 669.9 → 498.3 | 656.7 → 500.3 | -23.8% |

**高命中热查与正确性**

- 逐条解码前缀压缩的 ID 词典会反复读同一块。单段超过 8 个候选命中时，新版按词典序号排列候选，顺序解码并恢复排名。单独让两版直连本地 MinIO 共读相同的六个新 v2 段，查询高频词 `traffic`。这组不加延迟，每个 Top-K 每版每轮预热一次后取 3 次，交替顺序共 3 轮。72 次结果逐组核对一致。下表为每格 9 次的中位数，不计入上面的网络对比。

| Top-K | 进程 CPU 时间（ms） | 查询耗时（ms） |
| ---: | ---: | ---: |
| 10 | 4.66 → 4.68 | 5.68 → 5.58 |
| 1,024 | 24.44 → 20.52 | 22.89 → 20.78 |
| 4,096 | 62.12 → 50.20 | 57.25 → 49.55 |
| 10,000 | 92.65 → 82.56 | 95.73 → 85.40 |

- 6 组网络实验共 1,248 次计时查询，逐对核对有序 ID、精确分数、正文、属性和其他返回字段。跨独立建段的比较仅排除创建和更新时间。同段对照包含这两个时间戳。另用两版 SDK 交叉读取新旧两套六段 v2 样本，各 106 组查询，覆盖冷热词、多词、短语和前缀展开上限。从新样本最大段的 66,079 个词中取 777 个块边界及相邻词，分别顺序及 4 路并发反序核对结果，均一致。
- 旧段已经具备完整小文件时可以直接受益。其他段需新建或重新合并，且满足原长和压缩后预算。列不完整、排序预算不足或 ID 解码失败时，整批回退到原来的 `.store` 读取方式。实际收益取决于 ID 可压缩性、段大小、命中分布和缓存状态。建段开销不计入查询耗时，本地结果不能直接外推至生产对象存储。
- 运行 `python3 scripts/dev.py cargo test --locked -p kallima-core --test ksp2_query_ranges` 可对照同一索引有无完整快速列时的请求、TTL、过滤和评分。运行 `python3 scripts/dev.py cargo test --locked -p kallima-core --lib index::fulltext::` 可复核压缩超预算回退、重复 ID、解码切换边界和排序内存限制。全工作区 230 项 Rust 测试、31 项本地 Python 测试通过，两项需要真实 OSS 的 Python 测试未运行。Suite 1 自动选择 `full`，峰值 RSS 为 661.8 MiB。固定 `--profile lite` 时为 325.8 MiB。两档的 Cargo 任务数和 Rust 测试线程数分别为 4 和 2，不改变查询并发。

---

<a id="cow-validation"></a>

## 33. COW Manifest 与写分区切换验收计划（P1，分项验证中）

对应[设计提案](docs/COW_MANIFEST_DESIGN.md)。本节定义验收方法，进度见[路线图](docs/ROADMAP.md#cow-roadmap)，分项结果从第 34 节开始。上文各 Slice 的实测结果和多个独立前缀的离线构建实验都不能证明单个 Namespace 已支持在线分片。

### 33.1 正确性与故障注入

在确定性时钟下记录操作顺序、原代际、路由版本、提交身份、各流截点及 `Setsum`。用同一输入的单流顺序重放作为参照。每轮清空本地缓存后再恢复验证，按故障点控制先后顺序，不依赖休眠制造竞争。

| 场景 | 必须满足的条件 |
| --- | --- |
| v3 升级与旧程序 | 必需能力不匹配时拒绝访问。未升级写者、清扫器未隔离时禁止迁移。未分片空间不创建路由对象，读写不增加路由 RTT |
| 父 WAL 最后一槽 | 分别让写入或封存胜出，注入超时、冲突、响应丢失和接管。所有确认写入恰好生效一次，无跳号和封存后追加 |
| 批量写与路由竞争 | 覆盖跨片条件写、`supersede`、部分上传、根发布前后崩溃及迟到重试。整批原子可见，未知结果不能冒充成功或重复执行 |
| 共享段与封存尾部 | 两侧同时覆盖、Patch、删除及 TTL 到期。验证半批压实不能推进父流水位，重放无遗漏、无重复，旧版本不复活 |
| 读视图 | 固定读时刻，对照点查、扫描分页、计数、聚合、全文排序、混合重排及过滤。共享物理段在一个查询计划内只搜索一次，ANN 另用精确向量基准检查 Recall@10 |
| GC 与重新建库 | 并发 pin、恢复、清扫、拆合、任务超时和同名重建。检查点退役后注入旧编号迟到 PUT。受保护对象零误删，最终无保护孤儿可回收，固定快照依赖缺失时停止删除 |

### 33.2 性能与 I/O 归因

对照同一代际初始数据的独立副本，依次测单流、启用分片但不切换、切换且暂停后台整理、恢复限速整理。固定机器配额、构建与查询并发、原文版本和摘要、文档大小分布、请求序列、缓存状态与延迟。分别记录本地 MinIO 原始延迟和每请求附加 20 ms 的结果。千万条仅作为可选持续压力档，另测长文、向量、偏斜写入及大量沉睡空间。

| 窗口 | 记录与判定 |
| --- | --- |
| 准备、封存和根切换 | 按请求发起方与对象类型计数。逻辑拆分任务对历史 `.kseg` 和 `.del` 的 GET、PUT、Copy 和重建字节均为零。另列元数据、WAL 及同时发生的用户查询流量 |
| 切换前、中、后 | 比较前台读写吞吐、P50/P95/P99、最长无成功写入间隔、错误率、重试数、根提交冲突率及每批元数据字节。记录失败和超时，不只统计成功样本 |
| 后台整理至积压消退 | 记录实际下载、上传、服务端复制字节和请求数，分别计算相对新增原文的读放大与写放大。无新增时报告绝对值。跟踪共享层数、积压、临时磁盘、峰值 RSS 和旧快照占用 |

上线前以目标业务的延迟和资源预算设定门槛。需同时证明切换不搬迁历史段、后台整理可以收敛、前台尾延迟在预算内。仅将重写推迟到计时窗口之外不算通过。

<a id="slice-34"></a>

## 34. Slice 34 格式兼容与单流对照

**准入条件**　支持 v1 至 v3 清单，遇到未知必需能力或版本时阻止写入、恢复及清扫。普通单流路径不创建路由对象，不增加路由请求。此阶段仍使用单条 WAL，尚未启用分片或在线切换。

**对照方法**　基线为 `e17e90e`。两版均用同一台 4 CPU、32 GiB 机器、Python 3.12、Release SDK 和本地 MinIO（RELEASE.2025-10-15T17-29-55Z）。每个 HTTP 请求额外等待 20 ms，不限带宽。分两组各跑 5 轮，组内按 AB、BA 交替，计时仅覆盖 SDK 方法。总下载量含 LIST 响应体。热查复用客户端，磁盘重开保留本地缓存，冷查使用新客户端和空目录。未清空服务端和系统页缓存。

- 直接复用第 32 节 Slice 33 的 v1、v2 四段及六段样本和 26 个强一致 BM25 场景。按轮次核对对象 ETag、请求类型和范围以及结果摘要。Top-10 返回属性，2 线程，最多 4 个并行 Range，单路对照固定为 1。
- 新增写入对照取 [WikiSplit](https://huggingface.co/datasets/wiki_split) 训练集每隔 16 行的原句，从第 0 行开始取 2,048 条。每批 1,024 条，合批窗口为零，关闭自动压实。空库与四段 v2 副本首次写使用同一批，热追加再写第二批。每轮每版单独准备空库及同一份 24 对象的四段副本。检查 WAL 序号 1、16 和 17，冷重开后逐条核对新增 ID、正文和总数。

下表按每版 10 轮合计请求与字节，耗时为单次调用的算术均值。表内均为基线 → 新版，相同数值只列一次。

| 分组 | 调用次数 | HTTP | 下载 B | 上传 B | 平均耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 个查询场景 | 260 | 3,100 | 471,378,960 | 0 | 190.89 → 193.92 |
| 3 个写入场景 | 30 | 220 | 32,336,540 | 2,471,140 → 2,471,135 | 133.86 → 141.53 |
| 2 个写后重开场景 | 20 | 160 | 34,515,490 → 34,515,485 | 0 | 127.29 → 146.40 |

代表性场景按单次调用列出 10 轮中位数，字节数舍入至整数。

| 场景 | HTTP | LIST / GET / Range / PUT | 下载 B | 上传 B | 耗时 ms | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| v2 四段各一条 | 15 | 1 / 2 / 12 / 0 | 590,034 | 0 | 151.2 → 154.0 | +1.8% |
| v2 四段热查 | 1 | 1 / 0 / 0 / 0 | 6,922 | 0 | 25.3 → 25.8 | +1.7% |
| v2 四段磁盘重开 | 3 | 1 / 2 / 0 / 0 | 11,277 | 0 | 73.0 → 73.4 | +0.5% |
| v2 四段未命中 | 11 | 1 / 2 / 8 / 0 | 239,778 | 0 | 123.5 → 119.6 | -3.2% |
| v2 六段各一条 | 21 | 1 / 2 / 18 / 0 | 966,827 | 0 | 241.2 → 310.0 | +28.6% |
| 空库首次写入 | 5 | 3 / 0 / 0 / 2 | 1,885 | 79,972 | 117.6 → 118.9 | +1.1% |
| 初次写入后重开读取 | 3 | 1 / 2 / 0 / 0 | 80,862 | 0 | 68.8 → 68.7 | -0.1% |
| 四段冷追加 | 14 | 3 / 2 / 8 / 1 | 3,217,121 | 79,947 | 195.2 → 198.3 | +1.6% |
| 四段热追加 | 3 | 2 / 0 / 0 / 1 | 14,648 | 87,194 → 87,195 | 73.1 → 74.6 | +2.0% |
| 两批追加后重开读取 | 13 | 1 / 4 / 8 / 0 | 3,370,687 → 3,370,686 | 0 | 168.9 → 174.1 | +3.1% |

310 对调用的请求类型、对象相对路径和 Range 一致，未访问路由对象。所有查询与写入窗口的下载量逐对相同。新写 WAL 包含运行时信息，压缩长度可能略有变化，影响上传与重开下载量。

**耗时波动**　第一组四段冷追加的一次新版调用耗时 365.9 ms，其中单次清单 GET 在代理内耗时 91.5 ms。第二组同场景中位数为 195.3 → 194.7 ms。上表合并两组且保留全部样本。六段各命中一条的冷查中位数增加 68.8 ms，代理记录的单次最慢请求时长取 10 轮中位数为 25.1 → 38.3 ms。重复测试能确认请求和下载量不变，无法将全部耗时差异归因于清单解析或网络。本项按格式兼容和零额外路由请求验收。

**兼容性验证**　[冻结样本](crates/kallima-core/tests/golden_compat_matrix.rs)逐份走存储加载入口。[引擎回归](crates/kallima-core/tests/manifest_compatibility.rs)覆盖 v1 单段归一化、WAL 回放、压实后集合校验和、热写者看到新清单时首次 GET 返回 404、固定快照和到期历史清单。可运行 `python3 scripts/dev.py cargo test -p kallima-core --test manifest_compatibility --test golden_compat_matrix` 复核。

MinIO 独立副本分别注入带未知 `required_features` 的 v3 和 v4 清单。22 次访问均返回 `KLM-1007`。另两组副本保持当前头可读，固定或待回收的历史清单含未知能力。两次强一致计数均为 15,360，涉及这些历史清单的 7 次操作均被拒绝。代理未观察到任何修改尝试，四组各 26 个对象的 ETag、长度及修改时间均保持不变。

Rust 工作区 235 项测试通过，Suite 1 自动选择 `full`，进程峰值 RSS 为 663.6 MiB。Python 本地测试通过 31 项，另外 2 项需要真实 OSS 凭证，未运行。

<a id="slice-35"></a>

## 35. Slice 35 稳定哈希与不可变路由目录

**准入条件**　[路由测试](crates/kallima-core/src/storage/routing/tests.rs)固定 9 组 UTF-8 哈希向量和半开区间的 JSON 编码。连续拆分 99 次再合并 99 次，检查完整覆盖、分区 ID 不复用、未触及范围的归属与页引用不变。拒绝空洞、重叠、非法上界及跨代际引用。注入 GET 缺页、翻转字节、第二页条件创建冲突和合法旧页错配，验证失败后旧根仍可打开。运行 `python3 scripts/dev.py cargo test -p kallima-core --lib storage::routing` 可复核。

**隔离目录**　启用 `experimental-routing` 的独立 Rust 工具在随机前缀使用本地 MinIO，每次请求增加 20 ms。先从 1 个范围增长至 33 个，再从同一根分别拆左、右两侧，在左侧分支做页内归并，并从原根做跨页归并。按对象名与内容摘要核对复用关系，用独立客户端重开 7 个根。此处只计目录叶页 I/O，根由调用方保存，尚未测量编号根发布和在线切换。

| 操作 | 条件 PUT | GET | 上传 B | 下载 B | 单次实验 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始页及 31 次拆分 | 32 | 0 | 43,465 | 0 | 954.9 |
| 32 → 33 个范围 | 2 | 0 | 2,785 | 0 | 48.6 |
| 单独拆左侧 | 1 | 0 | 1,421 | 0 | 23.2 |
| 单独拆右侧 | 1 | 0 | 1,535 | 0 | 23.6 |
| 页内归并 | 1 | 0 | 1,338 | 0 | 24.1 |
| 跨页归并 | 1 | 0 | 2,699 | 0 | 24.0 |
| 冷开 7 个根 | 0 | 11 | 0 | 16,747 | 262.7 |

共 38 次条件 PUT、11 次 GET，上传 53,243 B、下载 16,747 B。两个拆分分支各复用一个未修改的父页，未访问历史段或 WAL。当前打开目录需要读取全部叶页。

**默认单流**　基线为 `6377047`。沿用第 34 节同一台 4 CPU、32 GiB 机器、Release SDK、原始 MinIO 对象、WikiSplit 输入、缓存状态、线程、Range 参数及 20 ms 延迟。按 AB、BA 交替运行一组 5 轮，共 155 对 SDK 调用。两版均未开启实验特性。所有查询与写入的下载量逐对一致，所有请求类型、路径和范围均匹配，无路由请求。下表合计各版请求与字节，取每次 SDK 调用耗时的算术均值。

| 分组 | 调用次数 | HTTP | 下载 B | 上传 B | 平均耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 个查询场景 | 130 | 1,550 | 235,689,480 | 0 | 194.14 → 191.91 |
| 3 个写入场景 | 15 | 110 | 16,168,270 | 1,235,578 → 1,235,580 | 134.00 → 131.61 |
| 2 个写后重开场景 | 10 | 80 | 17,257,753 → 17,257,755 | 0 | 121.41 → 128.87 |

代表性场景取每次调用的 5 轮中位数。时间差异反映本次对照的波动，实验目录未进入这些 SDK 读写路径。

| 场景 | HTTP | LIST / GET / Range / PUT | 下载 B | 上传 B | 耗时 ms | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| v2 四段各一条 | 15 | 1 / 2 / 12 / 0 | 590,034 | 0 | 173.9 → 152.6 | -12.3% |
| v2 四段未命中 | 11 | 1 / 2 / 8 / 0 | 239,778 | 0 | 125.5 → 121.7 | -3.0% |
| v2 六段各一条 | 21 | 1 / 2 / 18 / 0 | 966,827 | 0 | 236.8 → 240.4 | +1.5% |
| 空库首次写入 | 5 | 3 / 0 / 0 / 2 | 1,885 | 79,973 → 79,974 | 120.0 → 117.3 | -2.2% |
| 初次写入后重开读取 | 3 | 1 / 2 / 0 / 0 | 80,863 → 80,864 | 0 | 71.0 → 70.1 | -1.3% |
| 四段冷追加 | 14 | 3 / 2 / 8 / 1 | 3,217,121 | 79,947 → 79,948 | 206.6 → 203.5 | -1.5% |
| 四段热追加 | 3 | 2 / 0 / 0 / 1 | 14,648 | 87,196 → 87,195 | 72.8 → 73.0 | +0.3% |
| 两批追加后重开读取 | 13 | 1 / 4 / 8 / 0 | 3,370,688 → 3,370,687 | 0 | 173.4 → 172.1 | -0.7% |

工作区测试通过 240 项。补充旧页错配检查后，核心库复测 89 项均通过，其中路由专项 6 项。Suite 1 自动选择 `full`，进程峰值 RSS 为 653.8 MiB。Python 本地测试通过 31 项，2 项真实 OSS 测试未运行。

<a id="slice-36"></a>

## 36. Slice 36 编号根提交与检查点

**准入条件**　并发争用一个槽时只能选择一个完整视图。PUT 响应丢失后能用原始提案确认。检查点允许跳过退役编号，迟到 PUT 不得改变当前视图或冒充成功。证明不完整时保留暂存对象。

**独立故障实验**　4 CPU、32 GiB，在本地 MinIO 的随机隔离前缀运行 Rust 调试构建，开启 `experimental-routing`、`failpoints`。每次请求额外等待 20 ms。两个客户端从同一父根准备不同切点，故障在真实条件 PUT 成功后、结果交给调用者前注入。下表为一次完整流程，各行含该阶段的 LIST、对象操作、校验与重试。耗时为阶段总时长，不能与单次 SDK 查询的中位数直接比较。

| 操作 | HTTP | LIST / GET / PUT / DELETE | 上传 B | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 创建独立代际与首个目录页 | 4 | 2 / 0 / 2 / 0 | 65 | 1,020 | 134.2 |
| 发布 1 号根 | 7 | 3 / 3 / 1 / 0 | 516 | 3,924 | 163.8 |
| 准备并发候选及第二个客户端 | 13 | 5 / 6 / 2 / 0 | 246 | 7,185 | 327.5 |
| 争用 2 号槽 | 22 | 8 / 12 / 2 / 0 | 1,217 | 19,716 | 293.5 |
| 重新确认胜者、拒绝败者 | 15 | 6 / 9 / 0 / 0 | 0 | 16,068 | 348.5 |
| 3 号 PUT 成功后注入 503 | 14 | 4 / 8 / 2 / 0 | 1,216 | 12,531 | 364.4 |
| 冷启动并用原始提案确认 | 20 | 7 / 13 / 0 / 0 | 0 | 21,904 | 655.2 |
| 4 号根推进检查点至 3 | 12 | 4 / 7 / 1 / 0 | 674 | 12,648 | 281.7 |
| 工具回收 2 号槽并确认缺失 | 3 | 0 / 2 / 0 / 1 | 0 | 1,108 | 69.9 |
| 首次冷恢复 | 11 | 5 / 6 / 0 / 0 | 0 | 13,393 | 273.6 |
| 败者迟到 PUT 并核对字节 | 2 | 0 / 1 / 1 / 0 | 608 | 608 | 46.1 |
| 拒绝迟到提交凭据 | 4 | 2 / 2 / 0 / 0 | 0 | 6,009 | 92.6 |
| 再次冷恢复 | 11 | 5 / 6 / 0 / 0 | 0 | 14,773 | 266.9 |

共 138 次请求，上传 4,542 B，下载 130,887 B（含 LIST 和错误响应体）。竞争败者收到 `KLM-2002`。3 号提交丢失响应后，从原提案恢复了同一个提交。4 号根锚定 3 号后，仅测试工具删除 2 号对象并确认 404。原败者重新创建 2 号对象虽然成功，提交确认仍返回 `KLM-4005`。前后两次冷恢复都只读取 4 号清单和它的目录，路由与胜者相同。根协议本身没有删除请求。

[确定性测试](crates/kallima-core/src/storage/root_chain/tests.rs)还覆盖首次读回缺失、活动父根缺失、校验中途检查点推进和误用 v3 前缀。可用 `python3 scripts/dev.py cargo test -p kallima-core --lib storage::root_chain` 复核。实验按每次绑定、发布和确认分别验证整条活动链及目录。检查点之间的读开销随链长增长。后续接入多流时还需验证载荷本身。

工作区测试通过 247 项，Suite 1 自动选择 `full`，进程峰值 RSS 为 692.3 MiB。

<a id="slice-37"></a>

## 37. Slice 37 固定路由的多 WAL 合批

**准入条件**　分区载荷部分失败不产生可见变更。跨片写入整体重试后仅占用一个全局序号。条件冲突不发布，跨片 `supersede` 的两个版本同时生效，冷启动及重复提交保持幂等。

**故障实验**　在同一台 4 CPU、32 GiB 机器的本地 MinIO 隔离前缀建立两个写分区。运行 Rust 调试构建，开启 `experimental-routing` 和 `failpoints`。每个实际请求额外等待 20 ms。首次批写在分区 3 发出 PUT 前注入错误，另一个分区写入成功。重试时在根条件创建成功后模拟响应丢失。表内为一次实验全部阶段的开销，含校验、重开和 LIST 响应体。

| 阶段 | HTTP | LIST / GET / PUT / DELETE | 上传 B | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化两个分区和首根 | 16 | 7 / 5 / 4 / 0 | 730 | 10,572 | 654.2 |
| 分区 3 上传失败 | 6 | 2 / 3 / 1 / 0 | 245 | 3,792 | 151.5 |
| 冷读失败后的状态 | 11 | 5 / 6 / 0 / 0 | 0 | 10,444 | 282.1 |
| 整批重试并丢失根响应 | 22 | 6 / 13 / 3 / 0 | 1,565 | 17,941 | 452.2 |
| 冷读重试结果 | 19 | 5 / 14 / 0 / 0 | 0 | 18,370 | 389.1 |
| 拒绝过期的条件写 | 10 | 2 / 8 / 0 / 0 | 0 | 8,152 | 182.0 |
| 冷读确认未变 | 19 | 5 / 14 / 0 / 0 | 0 | 18,370 | 445.5 |
| 跨片 supersede | 35 | 6 / 26 / 3 / 0 | 2,008 | 29,316 | 762.3 |
| 冷读新旧版本 | 27 | 5 / 22 / 0 / 0 | 0 | 27,272 | 505.1 |
| 同一幂等键再次提交 | 27 | 5 / 22 / 0 / 0 | 0 | 27,272 | 500.9 |
| 冷读确认未重复 | 27 | 5 / 22 / 0 / 0 | 0 | 27,272 | 546.8 |

共 219 次请求，上传 4,548 B，下载 198,773 B。共 11 次条件 PUT，无 DELETE。两片载荷在重试与跨片修订阶段分别有 22.4 ms 和 24.4 ms 的上传重叠。两次根 PUT 均晚于两份载荷上传完成。首次失败遗留的孤立对象未被读取。冷读依次观察到全局序号 0、1、1、2、2。重复修订返回原结果，未新增 PUT。

[专项测试](crates/kallima-core/src/routed/tests.rs)还覆盖提交前缺片、损坏载荷、时钟回退、幂等键误用、两位写者竞争及恢复原始提案。运行 `python3 scripts/dev.py cargo test -p kallima-core --lib routed::tests` 可复核。此实验以完整重放为参照，多次验证根和载荷，读放大明显，尚不适合直接外推至大规模在线写入。

工作区测试通过 254 项，Suite 1 自动选择 `full`，进程峰值 RSS 为 649.2 MiB。

<a id="slice-38"></a>

## 38. Slice 38 跨流读快照与版本覆盖

**准入条件**　同一输入下点查、默认 ID 分页、计数、Patch、删除和 TTL 与单流重放一致。新写入和时钟前进不能改变已返回首页的后续内容。原根退役后拒绝续页。

**实验**　4 CPU、32 GiB，本地 MinIO 随机隔离前缀，双写分区。Rust 调试构建开启 `experimental-routing`，每次 HTTP 请求额外等待 20 ms。两批操作分别以单流 KWAL 编解码并顺序重放，对照跨流可见行、字段和向量。各行记录一次操作的全部请求，包含 LIST 响应体。冷续页使用新客户端，最后一行含重新打开写入端时的最新根校验。

| 阶段 | HTTP | LIST / GET / PUT / DELETE | 上传 B | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化与首根 | 16 | 7 / 5 / 4 / 0 | 730 | 10,498 | 445.5 |
| 六条文档跨片写入 | 22 | 6 / 13 / 3 / 0 | 1,681 | 16,336 | 605.3 |
| 1999 ms 取首页 | 7 | 2 / 5 / 0 / 0 | 0 | 7,036 | 144.5 |
| 2000 ms 当前有效集合 | 7 | 2 / 5 / 0 / 0 | 0 | 7,036 | 142.0 |
| 2000 ms 回看 1999 ms | 7 | 2 / 5 / 0 / 0 | 0 | 7,036 | 138.3 |
| 跨片 Patch、删除和新增 | 35 | 6 / 26 / 3 / 0 | 1,744 | 27,654 | 627.6 |
| 3099 ms 检查更新 | 10 | 2 / 8 / 0 / 0 | 0 | 10,492 | 185.1 |
| 3100 ms 检查 TTL | 10 | 2 / 8 / 0 / 0 | 0 | 10,492 | 183.7 |
| 旧视图内点查、扫描和计数 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0.0 |
| 冷续第 2 页 | 9 | 2 / 7 / 0 / 0 | 0 | 10,046 | 206.6 |
| 冷续末页 | 9 | 2 / 7 / 0 / 0 | 0 | 10,046 | 347.1 |
| 4 号根推进检查点至 3 | 24 | 4 / 19 / 1 / 0 | 1,339 | 21,193 | 457.0 |
| 退役游标冷续页 | 4 | 2 / 2 / 0 / 0 | 0 | 8,321 | 114.8 |
| 冷开并读取最新根 | 18 | 5 / 13 / 0 / 0 | 0 | 22,500 | 359.5 |

共 178 次请求，上传 5,494 B，下载 168,686 B。1999 ms 有 5 条可见。2100 ms 更新一条并保留向量、删除一条、新增一条。3099 ms 有 4 条，3100 ms 到期后剩 3 条。两次冷续页各只读 2 份原批次 WAL，拼回原来 5 条。物化视图内的点查、扫描和计数无额外请求。原根退役后返回 `KLM-1006`，未读取任何 WAL。

[单流引擎对照](crates/kallima-core/src/routed/tests/oracle.rs)另用手动时钟核对主向量、命名向量、属性与三种有效时间范围。[故障测试](crates/kallima-core/src/routed/tests/reads.rs)覆盖活动依赖缺失、损坏令牌、同名重建、版本时钟回退和 TTL。可运行 `python3 scripts/dev.py cargo test -p kallima-core --lib routed::tests` 复核。冷续页仍物化原根的完整文档集，成本随历史增长。

工作区测试通过 259 项，Suite 1 自动选择 `full`，进程峰值 RSS 为 693.7 MiB。

<a id="slice-39"></a>

## 39. Slice 39 共享段查询与归并

**准入条件**　同一物理段只调度一次，过期、删除、覆盖和过滤均在截断前生效。以同一可见集合核对 BM25 全局统计、RRF 和聚合。向量与精确 f32 对照，沿用第 2.3 节质量门槛。

**数据与设置**　4 CPU、32 GiB，Rust 调试构建，启用 `experimental-routing` 和 `ft-tantivy`。本地 MinIO 每次请求额外等待 20 ms。[WikiSplit](https://huggingface.co/datasets/wiki_split) 使用本机缓存的原始文件，按 [Hugging Face Datasets 2.2.2 清单](https://raw.githubusercontent.com/huggingface/datasets/2.2.2/datasets/wiki_split/dataset_infos.json)核对 SHA-256。从第 0 行起，训练集每 16 行取一篇，共 8,192 篇。测试集每 73 行取一条，共 64 条查询。只在训练集拟合 TF-IDF 与截断 SVD，种子 39，128 维，L2 归一化后转为 f32。该实验衡量索引相对穷举的召回率，不评价向量模型的语义质量。

独立 v3 引擎构建一个 `tantivy-split-v2` / `ivf-sq8-v1` 段，在隔离前缀上传并冷开。另一个隔离空间用相同原文、向量和时间写入双分区，逐行核对两个来源。每片删除 8 行，用被删行的原文和向量替换另外 8 行，剩 8,176 行。两个分区传入同一个段的读句柄，v4 根没有持久化跨空间引用。表内记录一次完整流程，下载量包含 LIST 响应体。

| 阶段 | HTTP | LIST / GET / Range / PUT | 上传 B | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 在内存构建 v3 段 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 11907.7 |
| 上传独立段 | 1 | 0 / 0 / 0 / 1 | 7,187,852 | 0 | 111.9 |
| 冷开共享段 | 2 | 0 / 0 / 2 / 0 | 0 | 7,189,846 | 130.4 |
| 建立双分区 | 16 | 7 / 5 / 0 / 4 | 729 | 10,570 | 377.6 |
| 写入原始行 | 22 | 6 / 13 / 0 / 3 | 6,286,971 | 12,587,017 | 3489.2 |
| 核验两端原始行 | 7 | 2 / 5 / 0 / 0 | 0 | 6,292,377 | 3606.1 |
| 修改和删除 | 35 | 6 / 26 / 0 / 3 | 15,221 | 31,481,178 | 4209.4 |
| 冷开写入端并取快照 | 22 | 5 / 17 / 0 / 0 | 0 | 12,621,913 | 1834.7 |
| 核对可见行和段引用 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 11.9 |
| 建立精确计划 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 0.9 |
| 建立共享计划 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 2863.1 |
| 向量对照 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 2503.1 |
| 全文对照 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 1589.7 |
| 混合检索 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 849.6 |

共 105 次请求，上传 13,490,773 B，下载 70,182,901 B。热查询不产生额外网络请求。逐题交替执行原始 f32 穷举与共享段搜索。未加标量过滤的 64 题共调用 64 次向量索引，平均每题访问 2,096.8 条倒排记录，另外精确扫描 16 个更新版本。共享向量读者的候选用原始 f32 重算。

各行用原训练集行号整除 16 后模 100 分桶，随文档替换保留桶号。所有行配置未过期的 TTL。分别选前 10 桶与第 0 桶。小集合由 IVF-SQ8 直接对允许的量化记录评分，尾部仍使用精确 f32。以下每行均为相同的 64 个查询，表中耗时为每题均值。独立 NumPy f64 穷举重建变更和过滤后的真值，192 组 Top 10 的 ID 与顺序均与 Rust 的精确结果一致。

| 过滤 | 可见行 | 索引 / 尾部 | 命中 | Recall@10 | 门槛 | 精确 ms | 共享 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无 | 8,176 | 8,160 / 16 | 618 / 640 | 0.9656 | 0.95 | 25.64 | 4.15 |
| 10% | 820 | 810 / 10 | 637 / 640 | 0.9953 | 0.96 | 3.28 | 3.08 |
| 1% | 82 | 81 / 1 | 639 / 640 | 0.9984 | 0.95 | 1.00 | 1.35 |

| 未加过滤 | 平均 ms | P50 ms | P95 ms | 最大 ms |
| --- | ---: | ---: | ---: | ---: |
| 精确扫描 | 25.64 | 25.30 | 28.04 | 30.16 |
| 共享段 | 4.15 | 3.70 | 4.33 | 34.02 |

**冷读与复用成本**　将冷开写入端、读取快照及各自建计划计入，另给共享路径计入冷开段的开销。只计未加过滤的 64 题，精确路径合计 3.48 s，共享路径合计 5.09 s。按单次实测均值估算，约需复用 140 题才能抵消额外的冷开及逐行核对开销。未计建段、写入和测试工具的独立校验，不能据此推断线上延迟。

[双段测试](crates/kallima-core/src/routed/tests/search.rs)另用两个真实段、四个范围引用和重复引用，核对 Patch、删除、TTL、过滤、同一可见语料的 BM25、全局融合及聚合。独立实验的 4 条全文查询与 2 条混合查询均通过。全文以规范行重算全局统计。`segment_searches` 是去重后的来源调度次数，`vector_searches` 才是向量后端调用数。此路径未使用远端倒排加速。

工作区测试通过 262 项，Suite 1 自动选择 `full`，进程峰值 RSS 为 680.8 MiB。

<a id="slice-40"></a>

## 40. Slice 40 可达性 GC 与发布隔离

**准入条件**　受保护对象零误删。清扫计划和目录发布争用同一个根槽，败者无删除权。未保护的孤儿、已释放的旧根和任务输出最终可以回收。命名快照在检查点退役和清扫后仍能按原时刻读取。旧代任务不得更改同名新代。

**故障实验**　4 CPU、32 GiB，本地 MinIO 随机隔离前缀，Rust 调试构建启用 `experimental-routing` 和 `failpoints`。每次 HTTP 请求额外等待 20 ms。测试工具只允许删除本次创建且已列入确认屏障的对象。下表包含校验、故障与接管开销。

| 阶段 | HTTP | LIST / GET / PUT / DELETE | 上传 B | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 保护 3 个根并登记任务输出 | 163 | 40 / 108 / 15 / 0 | 8,963 | 176,204 | 4272.2 |
| 暂存目录页和未提交 WAL | 20 | 9 / 8 / 3 / 0 | 1,119 | 51,842 | 494.9 |
| 宽限期内预演 | 14 | 5 / 9 / 0 / 0 | 0 | 31,876 | 716.5 |
| 生成首份计划 | 23 | 6 / 17 / 0 / 0 | 0 | 42,310 | 550.5 |
| 并发发布目录 | 11 | 4 / 6 / 1 / 0 | 1,355 | 27,530 | 262.2 |
| 拒绝已失效的计划 | 16 | 7 / 9 / 0 / 0 | 0 | 49,185 | 387.0 |
| 提交一批分区 WAL | 23 | 7 / 14 / 2 / 0 | 1,910 | 54,476 | 534.0 |
| 重新标记 | 28 | 5 / 23 / 0 / 0 | 0 | 47,612 | 1019.7 |
| 发布隔离记录 | 19 | 5 / 13 / 1 / 0 | 2,510 | 45,277 | 463.8 |
| 第 2 次删除前中断 | 41 | 9 / 31 / 0 / 1 | 0 | 86,240 | 938.9 |
| 新客户端接管并完成 | 80 | 21 / 52 / 1 / 6 | 1,881 | 170,280 | 2155.6 |
| 重读受保护根和当前流 | 52 | 11 / 41 / 0 / 0 | 0 | 103,078 | 1437.2 |
| 解除保护并推进检查点 | 128 | 22 / 102 / 4 / 0 | 5,992 | 243,971 | 3148.0 |
| 再次标记 | 24 | 5 / 19 / 0 / 0 | 0 | 48,649 | 543.4 |
| 发布第 2 次隔离 | 15 | 5 / 9 / 1 / 0 | 2,845 | 37,791 | 370.8 |
| 完成第 2 轮清扫 | 89 | 31 / 41 / 1 / 16 | 1,491 | 177,762 | 2071.1 |
| 冷启动核验 | 33 | 10 / 23 / 0 / 0 | 0 | 45,144 | 1113.5 |

共 779 次请求，上传 28,066 B，下载 1,439,227 B。首次计划中的一张暂存路由页由并发写入先发布，原计划未发 DELETE。重新标记后隔离 7 个对象，删除第 1 个后注入错误，新客户端接管并删除余下 6 个。快照、恢复及任务保护的 3 份旧根、3 张路由页和 1 张暂存输出页全部可读。释放保护并推进检查点后又删除 16 个对象。最终候选为空，当前目录和已提交 WAL 仍可用。

[清扫与故障测试](crates/kallima-core/src/storage/root_chain/tests/gc.rs)另验清扫先赢、活动任务撤销、保留窗口、保护依赖损坏、确认失败及迟到写入。重新出现的旧编号若与隔离时不同，必须撤销原清扫并重新标记。[读者与代际测试](crates/kallima-core/src/routed/tests/reads.rs)覆盖 TTL 边界、普通游标过期、命名快照冷续页和同名重建。此阶段逐根核对目录和完整流，检查点间隔和历史长度会放大读取。

工作区测试通过 272 项，Suite 1 自动选择 `full`，进程峰值 RSS 为 680.4 MiB。

<a id="slice-41"></a>

## 41. Slice 41 v3 首次升级与故障接管

**准入条件**　升级前须确认旧客户端已隔离、维护任务已排空。准备记录阻止新的单流读写，先前已准入的追加与封存竞争同一个旧 WAL 槽位。封存控制帧不消耗用户序号。丢失封存响应后，新客户端按原操作 ID 接管，重复完成升级应返回同一根。

**实验设置**　4 CPU、32 GiB，本地 MinIO，两种顺序各运行一次，分别使用随机隔离的 Namespace。每个 HTTP 请求额外等待 20 ms。Rust 调试构建启用 `experimental-routing`、`failpoints` 和 `ft-tantivy`。沿用第 39 节 WikiSplit 训练样本前四条原文与 128 维向量。每个空间从无清单、仅有两个数据帧的 v3 状态开始。

| 顺序 | v3 数据帧 | 封存槽 | v4 首次写入序号 | 冷重开文档数 | HTTP | LIST / GET / PUT | 上传 B | 下载 B | 阶段合计 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 追加先赢 | 3 | 4 | 4 | 4 | 238 | 59 / 169 / 10 | 7,346 | 264,481 | 6,841.5 |
| 封存先赢 | 2 | 3 | 3 | 3 | 213 | 58 / 145 / 10 | 7,347 | 226,892 | 6,173.6 |

各阶段按功能对齐。追加先赢时先提交第 3 帧，封存先赢时先封存再提交旧请求。耗时包含故障注入、接管和校验。收发量按 HTTP 正文计，包含 LIST 和失败请求。

| 阶段 | 追加先赢 HTTP | 下载 B | 耗时 ms | 封存先赢 HTTP | 下载 B | 耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 写入两个 v3 数据帧并预热 | 10 | 6,125 | 312.4 | 10 | 6,124 | 287.5 |
| 拒绝三种隔离不完整的请求 | 1 | 1,194 | 24.4 | 1 | 1,194 | 23.2 |
| 保留已准入的旧追加请求 | 2 | 1,220 | 83.8 | 2 | 1,220 | 61.9 |
| 发布准备记录 | 6 | 5,122 | 275.8 | 6 | 5,122 | 142.6 |
| 验证旧读写入口拒绝新请求 | 4 | 3,572 | 203.0 | 4 | 3,574 | 90.8 |
| 提交已准入的第 3 帧 | 10 | 7,276 | 288.7 | 2 | 868 | 112.3 |
| 冷接管、封存、丢响应并读回 | 12 | 10,022 | 312.7 | 11 | 8,140 | 444.8 |
| 冷接管并发布首个 v4 根 | 33 | 31,487 | 816.9 | 30 | 26,386 | 754.5 |
| 冷接管并重复完成升级 | 23 | 27,642 | 562.4 | 21 | 23,879 | 502.9 |
| 核对冷热单流客户端隔离 | 9 | 14,394 | 595.0 | 9 | 13,306 | 243.6 |
| 冷重放 v3 尾部并校验文档 | 33 | 38,451 | 815.1 | 30 | 33,078 | 1083.4 |
| 向 v4 分区写入一条文档 | 55 | 64,089 | 1579.0 | 50 | 55,767 | 1224.5 |
| 冷重开核对文档与旧槽位 | 40 | 53,887 | 972.4 | 37 | 48,234 | 1201.7 |

两轮共 451 次 HTTP 请求，上传 14,693 B，下载 491,373 B。两轮均在封存 PUT 成功后注入一次 `WalPutResponse` 故障。读回的 KSL1 帧通过 CRC、操作 ID 和最后一个用户序号校验。封存先赢时，旧追加在第 3 槽条件创建失败并返回 `KLM-1007`，旧路径没有第 4 帧。追加先赢时，第 3 帧在冷重放中恰好出现一次。两轮均核对全部文档和向量。

三种隔离条件不完整的组合均返回 `KLM-2002`，没有发布准备记录。升级完成后，原热客户端读写、新冷客户端读取和底层单流追加都返回 `KLM-1007`。重复完成升级没有新增 PUT。隔离由操作者在外部执行并声明，工具不会撤销旧凭证。

本次 MinIO 验证覆盖仅含 WAL 的升级路径。[升级测试](crates/kallima-core/src/routed/tests/upgrade.rs)另验已压实段、未压实尾部和旧命名快照的准入限制。当前实验通过多次读取核对提交证据，表中耗时只适用于这一小规模故障验收。

<a id="slice-42"></a>

## 42. Slice 42 手动在线拆分与归并

**准入条件**　显式切换只改变未来的写分区。历史段与删除位图在切换任务中的读取、重写、重建和复制均为零。记录前台延迟、成功写入间隔及根提交竞争。相同读写序列下逐次校验文档 ID、正文、向量、时间戳和最终水位。另有[确定性并发测试](crates/kallima-core/src/routed/tests/topology.rs)和[清扫及回执测试](crates/kallima-core/src/storage/root_chain/tests/topology.rs)。

**方法**　4 CPU、32 GiB，Rust 调试构建。本地 MinIO，分别跑原始延迟和每次 HTTP 额外等待 20 ms。三种模式使用独立的空前缀和相同的 16 条 WikiSplit 样本、128 维向量及顺序。每次先写入 8 行并压实，再替换 1 行并压实，保留两个真实 KSEG、旧段的删除位图和第 3 批未压实 WAL。先校验读，再按三个窗口各写两次并读一次。第 3、4 次前台写分别与拆分、归并同时发起。各模式均使用一个前台任务，切换模式加一个控制任务。后台整理关闭。每个窗口和冷重开均核对读结果。

以下计量只含三个窗口，合计前台和切换控制器。排除准备、首次升级和结束后核验。收发量按 HTTP 正文计，包含 LIST、失败与重试。每格为一次独立运行。分位数按最近秩计算，每组 6 次写入，P95 与 P99 都是样本最大值。最长间隔按相邻两次成功写入的完成时刻计算，包含中间的前台读。

| 附加延迟 | 模式 | HTTP | 下载 B | 上传 B | 读 P50 ms | 写 P50 ms | 写 P99 ms | 最长间隔 ms | 写重试 | 根 PUT 冲突 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms | v3 | 21 | 56,342 | 6,635 | 3.1 | 8.1 | 8.8 | 13.0 | 0 | 无根提交 |
| 0 ms | v4 固定 | 504 | 1,071,887 | 16,528 | 42.7 | 136.2 | 609.5 | 610.4 | 0 | 0/6 |
| 0 ms | v4 拆合 | 843 | 1,777,036 | 26,772 | 65.0 | 234.3 | 756.6 | 756.9 | 2 | 1/9 |
| 20 ms | v3 | 21 | 56,342 | 6,638 | 33.9 | 80.9 | 285.0 | 365.7 | 0 | 无根提交 |
| 20 ms | v4 固定 | 504 | 1,071,553 | 16,521 | 571.9 | 1,574.0 | 2,132.3 | 2,433.9 | 0 | 0/6 |
| 20 ms | v4 拆合 | 848 | 1,789,957 | 25,207 | 573.3 | 2,285.4 | 4,210.3 | 4,210.5 | 2 | 0/8 |

**控制器流量**　两档均为 87 次元数据请求和 27 次 WAL 读取，合计 18 LIST、92 GET 和 4 PUT。两次写目录页、两次写根。历史 `.kseg` 和 `.del` 均为 0 次请求、0 B，无 Copy。原始延迟下下载 210,173 B、上传 4,182 B，拆分和归并分别用时 143.4 和 173.0 ms。附加 20 ms 时下载 209,682 B、上传 4,177 B，拆分和归并分别用时 1,177.6 和 1,454.6 ms。前台会读取历史段。

| 20 ms 拆合前台 | HTTP | 下载 B | 写入/秒 | 写 P50 ms | 写 P99 ms | 最长间隔 ms | 读 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 切换前 | 132 | 278,267 | 0.64 | 1,236.9 | 1,452.9 | 1,453.2 | 411.2 |
| 切换中 | 362 | 772,267 | 0.24 | 3,459.7 | 4,210.3 | 4,210.5 | 573.3 |
| 切换后 | 240 | 529,741 | 0.36 | 2,285.4 | 2,600.2 | 2,860.0 | 682.4 |

全部读写最终成功，六组无超时。两档拆合各有两次前台重试，部分竞争在提交前发现。附加 20 ms 时最大写间隔为固定路由的 1.73 倍。手动切换满足历史段零搬迁条件，但完整回放、重复验证与失败重试仍有很高成本。该实验不构成生产延迟或自动分片的准入证明。此前并发运行工作区测试时的预跑不参与上表。

<a id="slice-43"></a>

## 43. Slice 43 有界归并与多段发布

**准入条件**　有序多路归并，按行数与逻辑输入字节封段，KRBQ 新旧偏移可读。共享父流按完整批次一次发布，部分输出和陈旧提案均不能推进水位或回收父 WAL。

**单流 MinIO 对照**　4 CPU、32 GiB。两个模式均用本次提交的相同二进制、输入、时钟和查询，唯一改变为封段上限。借助小上限在小样本上触发多段发布，未测大规模吞吐或峰值内存上界。

同一 Rust 调试构建，固定第 42 节 WikiSplit 输入。每组先保留两段及一份删除位图，条件追加七行并删除一行。推进时钟至一行过期，此时可见 13 行。各组独立进程和缓存。每档每模式一次，耗时反映该次样本。

| 附加 ms | 模式 | 各段行数 | 写 ms | 压实 ms | 压实 HTTP | 下载 B | 上传 B | 读 / 写放大倍数 | 冷读 ms | 冷读 HTTP | 冷读下载 B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 默认完整压实 | 13 | 17.6 | 74.4 | 11 | 51,177 | 42,137 | 34.23 / 28.19 | 14.2 | 4 | 45,892 |
| 0 | 按 4 行封段 | 4 + 4 + 4 + 1 | 16.6 | 184.0 | 14 | 52,061 | 64,458 | 34.82 / 43.12 | 23.3 | 7 | 69,088 |
| 0 | 故障后重试 | 4 + 4 + 4 + 1 | 15.6 | 751.3 | 14 | 52,061 | 64,461 | 34.82 / 43.12 | 26.6 | 7 | 69,091 |
| 20 | 默认完整压实 | 13 | 140.1 | 663.0 | 11 | 51,185 | 42,134 | 34.24 / 28.18 | 104.7 | 4 | 45,889 |
| 20 | 按 4 行封段 | 4 + 4 + 4 + 1 | 143.5 | 847.1 | 14 | 52,060 | 64,460 | 34.82 / 43.12 | 106.5 | 7 | 69,090 |
| 20 | 故障后重试 | 4 + 4 + 4 + 1 | 145.5 | 482.3 | 14 | 52,059 | 64,457 | 34.82 / 43.12 | 106.4 | 7 | 69,087 |

写耗时含追加及删除。放大分母为七行新增正文共 1,495 B，分子为单次成功压实期间的 HTTP 下载或上传正文，包含 LIST。显式容量上限每段 4 行、32 KiB 输入。多个输出全部上传后仅条件创建一次清单，水位从 2 推进至 4。冷读逐一核对全部文档与主向量及命名向量。

| 附加 ms | 注入失败 | 失败耗时 ms | HTTP | 下载 B | 上传 B | 清理首段 DELETE | 失败后水位 | 重试后水位 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | KLM-4001 | 157.9 | 10 | 47,457 | 16,812 | 1 | 2 | 4 |
| 20 | KLM-4001 | 473.6 | 10 | 47,455 | 16,809 | 1 | 2 | 4 |

第二个输出在发出 PUT 前触发故障。第一段已上传并由原任务回收，未尝试发布清单。冷开复核清单、原有段及水位和累计 Setsum 均不变，重新压实后与预期数据一致。表中重试仅列成功压实，故障与冷恢复核验另见阶段明细。

附加 20 ms 时，容量限制增加 3 次压实 PUT 和 3 次冷读请求。四段重复封装索引使上传量增加约 53%。故障重试组的压实耗时波动较大，单次数据只用于观察成本。单段默认上限为 25 万行和 256 MiB 逻辑输入。后端索引、映射表、初始 WAL 覆盖集合和临时磁盘另计。

**确定性验证**　[单流故障测试](crates/kallima-core/tests/bounded_compaction.rs)另测陈旧提案及超限单行。[分区流测试](crates/kallima-core/src/routed/tests/compaction.rs)在内存对象存储中注入第二个输出上传失败、已上传文件缺失、数据损坏、根冲突及丢失回执，核对跨片覆盖、删除、二次归并、快照保护与 GC。v4 的有序操作文件独立于上表 v3 KSEG 实验。KRBQ 在冻结的 v1/v2 样本、强制宽编码的小文件及跨越 u32 最大值的逻辑偏移上核对独立读取与远程 Range 查询。没有分配超过 4 GiB 的真实 ID 表。

<a id="slice-44"></a>

## 44. Slice 44 后台资源预算与背压

**方法**　同一 Rust 调试构建，沿用第 42 节的 WikiSplit 样本、两段与删除位图、未压实尾部及三个读写窗口。本地 MinIO 分别测原始代理延迟和每次 HTTP 附加 20 ms。每档依次运行仅拆合、拆合与整理，独立进程及空间。每组 6 次前台单行写、3 次扫描，各组首次预热和最后冷验单列。

后台并发上限为 1，读写分别限速 512 KiB/s，每份输出最多 1 行和 32 KiB 逻辑输入。第 3 次写、拆分和整理并发。临时文件预算 1 B，触发背压。第 4 次写和归并后，恢复到 8 MiB，整理与窗口末尾读并发。等两者完成后再写 2 批，前台结束后继续整理，直到积压清零。

| 附加 ms | 模式 | HTTP | 下载 B | 上传 B | 写 P50/P95/P99 ms | 读 P50/P95/P99 ms | 写/读 次每秒 | 最大写完成间隔 ms | 重试 | 根条件 PUT 冲突 | 进程峰值 RSS MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 仅拆合 | 848 | 1,789,946 | 25,207 | 194.2 / 434.9 / 434.9 | 49.7 / 59.9 / 59.9 | 3.63 / 1.82 | 435.1 | 2 | 0/8 (0.0%) | 41.59 |
| 0 | 拆合与整理 | 946 | 2,073,648 | 30,467 | 281.9 / 793.3 / 793.3 | 57.7 / 69.3 / 69.3 | 2.29 / 1.14 | 1280.5 | 2 | 0/9 (0.0%) | 42.08 |
| 20 | 仅拆合 | 848 | 1,789,470 | 25,188 | 2263.6 / 4258.7 / 4258.7 | 600.8 / 662.9 / 662.9 | 0.35 / 0.18 | 4259.6 | 2 | 0/8 (0.0%) | 41.68 |
| 20 | 拆合与整理 | 940 | 2,059,193 | 30,501 | 2142.2 / 4332.8 / 4332.8 | 570.3 / 657.4 / 657.4 | 0.32 / 0.16 | 4525.7 | 2 | 0/9 (0.0%) | 41.82 |

表中请求数和正文收发量含三个窗口内的前台、控制器和后台，不含准备、绑定、最终整理及冷验。各组前台均成功。分位数按最近秩计算，本组 P95 和 P99 都是最大样本。最长间隔含相邻写之间的读操作及等待并发整理完成的时间。进程峰值为 Linux wait4 记录的 Rust 子进程全生命周期峰值。

| 附加 ms | 写 P50 变化 | 写 P99 变化 | 读 P50 变化 | 读 P99 变化 | 最长写间隔变化 | 等待并发整理额外 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | +45.2% | +82.4% | +16.1% | +15.7% | +194.3% | 429.1 |
| 20 | -5.4% | +1.7% | -5.1% | -0.8% | +6.2% | 1812.8 |

下表只列后台请求。限速时间为各请求申请的等待总和，可能重叠。临时文件峰值按整理任务计量。

| 附加 ms | 阶段 | 窗口 | 待整理批次 | HTTP | 下载 B | 上传 B | 复制 B | 耗时 ms | 限速 μs | 临时文件峰值 B |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 触发背压 | 切换中 | 2 → 2 | 23 | 52,097 | 0 | 0 | 145.3 | 45,406 | 0 |
| 0 | 恢复整理 | 切换中 | 4 → 0 | 90 | 196,032 | 6,300 | 0 | 486.5 | 195,815 | 7,912 |
| 0 | 末尾整理 | 前台结束后 | 2 → 0 | 108 | 260,410 | 8,653 | 0 | 636.3 | 259,439 | 11,804 |
| 20 | 触发背压 | 切换中 | 2 → 2 | 17 | 37,114 | 0 | 0 | 809.4 | 30,463 | 0 |
| 20 | 恢复整理 | 切换中 | 4 → 0 | 90 | 196,077 | 6,320 | 0 | 2382.6 | 195,935 | 7,912 |
| 20 | 末尾整理 | 前台结束后 | 2 → 0 | 108 | 260,523 | 8,688 | 0 | 2843.8 | 259,718 | 11,804 |

按 HTTP 正文计，含 LIST 和失败重试。整理全程合计含背压、恢复和末尾整理，另列加上绑定后的开销。读写放大分别以下载和上传除以相应阶段新写入的 UTF-8 正文字节数。

| 附加 ms | 范围 | HTTP | 下载 B | 上传 B | 新增正文 B | 读放大 | 写放大 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 背压及恢复 | 113 | 248,129 | 6,300 | 962 | 257.93 | 6.55 |
| 0 | 末尾整理 | 108 | 260,410 | 8,653 | 399 | 652.66 | 21.69 |
| 0 | 整理全程 | 221 | 508,539 | 14,953 | 1,361 | 373.65 | 10.99 |
| 0 | 整理全程含绑定 | 234 | 530,738 | 14,953 | 1,361 | 389.96 | 10.99 |
| 20 | 背压及恢复 | 107 | 233,191 | 6,320 | 962 | 242.40 | 6.57 |
| 20 | 末尾整理 | 108 | 260,523 | 8,688 | 399 | 652.94 | 21.77 |
| 20 | 整理全程 | 215 | 493,714 | 15,008 | 1,361 | 362.76 | 11.03 |
| 20 | 整理全程含绑定 | 228 | 515,910 | 15,008 | 1,361 | 379.07 | 11.03 |

逻辑计量与代理记录的成功 GET、条件 PUT 正文字节数逐阶段一致。未纳入逻辑读预算的 LIST 响应仍占用下行带宽。

| 附加 ms | 后台 GET B | 后台 LIST B | 后台限速 μs | 旧输出保留 B | 最终输出 B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 247,594 | 260,945 | 500,660 | 4,494 | 6,697 |
| 20 | 239,916 | 253,798 | 486,116 | 4,514 | 6,729 |

本次未执行 GC。旧输出保留量仅计恢复阶段生成且被末尾整理替换的 KRUN，不含旧 WAL 和根清单。

两档均在背压阶段停止发布。恢复时发布 4 份 KRUN，末尾整理发布 6 份 KRUN，各只发布一次清单。冷开后仅拆合仍有 6 批积压，加入整理后为 0 批，水位为 9，15 行完整文档和向量一致。控制器与后台未读取、改写或复制旧 KSEG 和删除位图。前台仍会读历史对象。本实验按阶段显式驱动整理，不能由此推断连续负载下的吞吐或生产尾延迟。

[单元验证](crates/kallima-core/src/routed/tests/maintenance.rs)还覆盖取消、上传失败、前台获胜和预算恢复。4 CPU、32 GiB。初次使用两行上限时，整理输入只含两行，全部能在内存内合并，未触发磁盘限制。表中所有整理阶段都使用一行上限，同一批次仅调整临时空间额度。先前与工作区测试并发的预跑没有参与汇总。20 ms 时后台 GET 占 239,916 B，另外 253,798 B 来自 LIST 响应。带宽预约只覆盖对象内容，需要分别观察元数据开销。

<a id="slice-45"></a>

## 45. Slice 45 无状态并行构建与接管

**方法**　同一台 Linux 主机上的独立进程通过回环 MinIO 交换数据。每档 20 个 Rust 子进程，各有独立客户端、代理端口、临时目录和工作目录。沿用第 42 节的 16 条 WikiSplit 样本和 128 维向量。以第 7 行的 ID 为切点，两个任务并行处理前 12 行。每份输出最多 3 行，逻辑输入上限 32 KiB。每个延迟档一次，未测跨机器网络或多机加速比。

| 附加 ms | 进程数 | 根提交 | HTTP | LIST / GET / PUT | 下载 B | 上传 B | 两任务墙钟 ms | 重叠 ms | 端到端 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 20 | 11 | 769 | 141 / 602 / 26 | 1,852,180 | 72,570 | 83.5 | 81.6 | 3166.5 |
| 20 | 20 | 11 | 769 | 141 / 602 / 26 | 1,852,543 | 72,596 | 414.7 | 396.6 | 18098.2 |

两任务墙钟取首个构建任务开始至两个任务均返回上传回执，不含等待终止。端到端含进程启动、故障、接管、重试和冷读验证。收发量为 HTTP 正文，含 LIST。

| 附加 ms | 阶段 | HTTP | 下载 B | 上传 B | 耗时 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 初建至空读 | 108 | 143,390 | 24,338 | 467.6 |
| 0 | 接管至首次发布冷读 | 175 | 371,010 | 12,587 | 521.8 |
| 0 | 条件覆盖、删除与追加 | 69 | 162,062 | 5,880 | 158.9 |
| 0 | 压实至最终冷读 | 417 | 1,175,718 | 29,765 | 1959.4 |
| 20 | 初建至空读 | 108 | 143,395 | 24,346 | 2326.6 |
| 20 | 接管至首次发布冷读 | 175 | 371,094 | 12,593 | 4231.9 |
| 20 | 条件覆盖、删除与追加 | 69 | 162,105 | 5,885 | 1600.3 |
| 20 | 压实至最终冷读 | 417 | 1,175,949 | 29,772 | 9905.5 |

**接管验证**　第一份已接收，第二份已上传并返回回执，整批尚未发布。新进程读到零行后，协调器向仍在等待的第二个构建进程发送 SIGKILL，确认退出码为 −9，再用新进程接管。任务 ID 保持不变，令牌加一。原票据和原回执提交返回 KLM-2002，没有发起任何 PUT。

| 附加 ms | 复用 2 份输出 B | 未接收 2 份输出 B | 重建 2 份输出 B | 接管 KRUN 下载 B | 接管 KRUN 上传 B | 压实 5 份输出 B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5,328 | 5,577 | 5,580 | 0 | 0 | 12,916 |
| 20 | 5,328 | 5,579 | 5,582 | 0 | 0 | 12,926 |

首次发布直接引用第一份已接收结果和第二份重建结果。冷读 12 行，逻辑 WAL 序号为 1。一次条件覆盖、删除和三条新增后，按单进程并发度串行压实两个范围。再次冷读得到 14 行，另有一条删除墓碑，逻辑序号及压实水位均为 2，积压为零。ID、正文、向量与时间字段逐行一致。

所有根都引用同一份路由目录。接管和调整并发度没有覆盖旧对象、复制或删除历史数据。验证旧结果仍需 GET，主动压实会另写新对象。空 v4 空间的历史对象是首批发布的 KRUN，本实验未引入 v3 的 KSEG 或删除位图。未接收的输出未发布，此处未执行 GC。

另在同一台 4 CPU、32 GiB 主机用 20 个一次性容器重跑 20 ms 档。每个容器使用只读镜像、独立临时盘、独立进程和网络命名空间。MinIO 访问经过各自挂载的 Unix 套接字代理。两个导入任务重叠 818.2 ms，两个压实任务重叠 1,108.8 ms。第二个导入容器在上传完成后被终止，退出码为 137。接管、拒绝旧回执、前后两次冷读和 11 次根提交均通过校验。合计 767 个 HTTP 请求，下载 1,846,620 B，上传 72,622 B。此轮与仓库测试有时间重叠，只验证正确性。本次以本地多容器模拟完成协议验收。容器共享宿主机内核，后续仍需在独立主机上验证网络故障和并行压实。

[故障回归](crates/kallima-core/src/routed/tests/workers.rs)另覆盖接管时撤销损坏的部分输出、前台追加、丢失发布回执、代际重建、GC、取消和存储配额。按候选根核算超限时，普通压实、离线发布和保留尾部的在线发布均不能推进水位。

### 45.1 无故障的同参数版本对照

基线为 Slice-44（`d7fb7a1`），候选为 Slice-45。本机 4 CPU、32 GiB，同一组 WikiSplit 样本与时间戳，同一份 Rust 依赖锁定版本、开发构建、2 个 Tokio 线程、相同行数和字节上限。每阶段独立进程、空临时目录和新客户端。0 ms 档一次 AB，20 ms 档 AB、BA 各一次。表内按各版本每轮的算术均值列示，请求数含 LIST，流量为 HTTP 正文。耗时含建立客户端、调用与校验，不含进程启动。全程为六阶段相加。

基线先提交 12 行再执行一次普通压实。新路径将 12 行私有暂存，按第 7 行 ID 切为两个范围并发构建，分别验收后一次发布。两者均冷读 12 行，执行同一批条件覆盖、删除和追加，再以各自路径压实并冷读 14 行。两次均核对每行、逻辑序号和水位。首次压实均产生 4 个文件，第二次均产生 5 个。基线写入后可读，候选要等首次发布，二者仅在阶段完成时对齐可见性。

| 附加 ms | 阶段 | HTTP 44 → 45 | 下载 B 44 → 45 | 上传 B 44 → 45 | 耗时 ms 44 → 45 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 创建 | 10 → 10 | 4,256 → 4,257 | 580 → 581 | 43.1 → 42.9 |
| 0 | 导入至压实完成 | 62 → 128 | 100,641 → 219,061 | 22,521 → 28,705 | 155.2 → 267.9 |
| 0 | 首次冷读 | 22 → 26 | 42,996 → 58,095 | 0 → 0 | 60.9 → 67.2 |
| 0 | 前台编辑 | 57 → 65 | 114,911 → 145,630 | 5,096 → 5,884 | 128.3 → 142.4 |
| 0 | 再次压实 | 63 → 267 | 126,960 → 714,058 | 14,156 → 29,757 | 152.4 → 528.5 |
| 0 | 最终冷读 | 28 → 38 | 63,848 → 115,547 | 0 → 0 | 78.8 → 164.7 |
| 0 | 全程 | 242 → 534 | 453,612 → 1,256,648 | 42,353 → 64,927 | 618.7 → 1,213.6 |
| 20 | 创建 | 10 → 10 | 4,257 → 4,256.5 | 581 → 580.5 | 250.3 → 254.1 |
| 20 | 导入至压实完成 | 62 → 128 | 100,698 → 218,996 | 22,540.5 → 28,686.5 | 1,454.6 → 2,799.1 |
| 20 | 首次冷读 | 22 → 26 | 43,028 → 58,063 | 0 → 0 | 530.9 → 617.2 |
| 20 | 前台编辑 | 57 → 65 | 115,006 → 145,525.5 | 5,095.5 → 5,880.5 | 1,317.2 → 1,547.9 |
| 20 | 再次压实 | 63 → 267 | 127,038.5 → 713,744 | 14,174.5 → 29,759 | 1,468.0 → 5,799.7 |
| 20 | 最终冷读 | 28 → 38 | 63,885 → 115,551 | 0 → 0 | 682.1 → 909.5 |
| 20 | 全程 | 242 → 534 | 453,912.5 → 1,256,136 | 42,391.5 → 64,906.5 | 5,703.1 → 11,927.6 |

20 ms 档每轮增加 292 次 HTTP 请求，其中 204 次来自第二次压实。按对象类型拆分，全程元数据请求从 150 增至 364，分区 WAL 从 11 增至 23，KRUN 从 81 增至 147。元数据下载量从 206,204 B 增至 783,936.5 B，含 LIST 响应。

小批次下，分区构建新增任务登记、验收和最终发布。协调者和各任务分别读取冻结输入，冷读还需遍历更多根记录。当前收益是整批可见、故障隔离和结果复用，新增请求和下载开销显著。此样本无法推断大规模构建耗时，也未构建分布式全文或向量索引。默认 SDK 保持单流。

<a id="slice-46"></a>

## 46. Slice 46 自动拆合与规模验收

**结论**　同一组切点下，自动决策与手动切换的请求次数相同，控制器没有读取、重写或复制历史 KSEG 与删除位图。自动路径增加了采样、资源检查和限速等待。本轮验收的是实验接口按负载调整写分区的正确性和成本。默认 SDK 仍走 v3，未自动启用分片。

**对照方法**　基线为 Slice-45（`019e838`），预先指定手动切换时机与切点。Slice-46 的宿主对已确认的变更按完整 ID 与逻辑字节数记账，调用控制器关闭窗口。两版共用同一台 4 CPU、32 GiB 主机、Rust 开发构建、锁定依赖、Tokio 2 线程和本地 MinIO。以独立前缀隔离数据，固定输入、顺序、初始状态和客户端缓存策略。每个 HTTP 请求在代理中额外等待 0 或 20 ms。流量计请求体和响应体，含 LIST XML，不含 HTTP 头。未清空 MinIO 或操作系统页缓存。独立创建的对象 ID 和校验码使部分响应长度略有波动。

### 46.1 真实读写与拆合

沿用第 45 节的 16 条 WikiSplit 和 128 维向量。两版从同样的 9 个可见文档、真实旧段和删除位图开始，预热一次。依次写入 6 条，第 2、4、6 次成功后分别读出 11、13、15 条。拆分高水位为 4 次或 32 MiB。前 4 条合计 878 B，达到次数阈值，按 64 桶选择 `34 × 2^58`。接着分属两侧的两次写入各占一个窗口，分别 238 和 245 B。相邻分区的合计负载连续两窗均不超过 1 次且不超过 1 KiB，于第 6 次提交后合并。本例设冷却为 0。两组末尾都通过维护池整理，1 个任务、8 MiB 临时空间、读写各 524,288 B/s，每个输出最多 1 条、32 KiB。手动调用直接切换，自动路径的切换也受该池限速。

两个延迟档均按 AB、BA 各一轮，表内为每版两轮均值。按阶段分别计时，合计不含建库、升级、预热、绑定、最终冷读与单独的本地记账。控制器与前台在实验中串行，未将控制器等待算进单次写 API 耗时。

| 附加 ms | 阶段 | HTTP 手动 → 自动 | 下载 B 手动 → 自动 | 上传 B 手动 → 自动 | 耗时 ms 手动 → 自动 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 前台 6 写 | 454 → 454 | 909,445 → 909,729 | 17,201 → 17,214.5 | 951.52 → 1,043.38 |
| 0 | 前台 3 读 | 72 → 72 | 206,314.5 → 206,359 | 0 → 0 | 148.69 → 138.27 |
| 0 | 拆合控制 | 144 → 144 | 277,804 → 277,928 | 4,694.5 → 4,699 | 286.93 → 784.60 |
| 0 | 末次整理 | 108 → 108 | 233,014.5 → 233,133.5 | 8,675 → 8,683 | 736.32 → 607.45 |
| 0 | 合计 | 778 → 778 | 1,626,578 → 1,627,149.5 | 30,570.5 → 30,596.5 | 2,123.45 → 2,573.69 |
| 20 | 前台 6 写 | 454 → 454 | 909,525 → 909,505 | 17,207 → 17,204 | 10,592.66 → 10,123.31 |
| 20 | 前台 3 读 | 72 → 72 | 206,311.5 → 206,323.5 | 0 → 0 | 1,596.92 → 1,624.69 |
| 20 | 拆合控制 | 144 → 144 | 277,829 → 277,830.5 | 4,695.5 → 4,696.5 | 3,300.13 → 3,781.06 |
| 20 | 末次整理 | 108 → 108 | 233,050 → 233,003.5 | 8,680 → 8,666.5 | 2,797.22 → 2,864.88 |
| 20 | 合计 | 778 → 778 | 1,626,715.5 → 1,626,662.5 | 30,582.5 → 30,567 | 18,286.93 → 18,393.94 |

20 ms 下，前台合计 12,189.58 → 11,748.00 ms。两个版本在拆分、保持和合并阶段分别发出 63、0、81 次请求。控制器下载元数据 235,827.5 → 235,886 B、WAL 42,001.5 → 41,944.5 B。切换与整理均未访问历史 KSEG 与删除位图。整理将积压从 6 批降到 0，生成 6 个有序文件。独立冷读核对 15 条记录的全文与向量，WAL 序号为 9。所有写入首次成功，无根提交冲突。

按每轮最近秩计算，单写 P50 为 1,672.16 → 1,531.51 ms，P95 和 P99 均为 2,314.28 → 2,267.57 ms。单读 P50 为 547.47 → 523.27 ms，P95 和 P99 均为 651.80 → 675.07 ms。最长写回执间隔含交错读取和控制器等待，为 4,099.37 → 4,205.33 ms。每轮只有 6 写、3 读，高分位等于该轮最大值，无法据此评估生产尾延迟。

### 46.2 单个千万条空间与一万个沉睡空间

每版在独立前缀和代际中构造一个 v3 空间，包含相同的 100 个 KSEG（每段 10 万条，共 1,824,648,842 B），另有 10,000 个空闲的空 v3 空间。输入为公开的 Multi-CPR、WikiSplit、WikiAuto、Multi-XScience、SciTLDR 和 Tatoeba 去重文本，Tatoeba 使用 2022-08-14 社区导出。短句占比较高。逐段对照 SHA-256、文档 ID 及原始输入清单，合计 1,170,329,989 B UTF-8 正文。准备阶段取回并重新发布已有段，两版各自首次升级到 v4 的验证均发出 832 次请求、下载约 1.825 GB。准备和升级均在计时前完成。

两版回放同一千万条 ID 与真实正文长度，各自独立算出末窗最均衡切点作为参照。自动组额外调用 `record`。高水位 500 万次或 20 亿字节，每个热窗口 500 万条，连续 2 窗后在 `2^63` 拆分。冷却 1 窗，再连续 2 个空窗满足低水位（1 次且 1 KiB）后合并。分区上限 4，待整理上限 16 MiB、8 批或 8 个旧目录，维护池 1 个任务、8 MiB 临时空间、读写各 64 MiB/s。冷启动已有编辑历史的目录也先冷却 1 窗。这是单空间路由决策的实测，未在计时内再写入千万条数据或建立全文和向量索引。

20 ms 排除一次预跑后按 AB、BA 各一轮，0 ms 另跑一轮 AB。每对起始目录、根历史深度和水位相同。保留上一轮的已发布历史，因此两轮 20 ms 的窗口请求分别为 83、95 次，最后一轮 0 ms 为 107 次。不同延迟档之间不作加速比比较。

| 附加 ms | 阶段 | HTTP 手动 → 自动 | 下载 B 手动 → 自动 | 上传 B 手动 → 自动 | 耗时 ms 手动 → 自动 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 全部窗口 | 107 → 107 | 831,291 → 831,302 | 2,024 → 2,021 | 2,310.64 → 3,621.02 |
| 20 | 拆分决策与提交 | 43 → 43 | 388,579.5 → 388,590 | 1,051 → 1,052 | 1,560.85 → 1,697.23 |
| 20 | 合并决策与提交 | 46 → 46 | 396,307.5 → 396,323.5 | 967.5 → 968 | 1,167.51 → 1,512.50 |
| 20 | 全部窗口，含采样 | 89 → 89 | 784,887 → 784,913.5 | 2,018.5 → 2,020 | 4,655.47 → 5,998.29 |
| 20 | 加上绑定与冷开目录 | 151 → 151 | 1,373,956.5 → 1,373,998 | 2,018.5 → 2,020 | 6,553.34 → 8,056.57 |

20 ms 下，输入解码和统计耗时 1,920.19 → 2,782.37 ms，所有窗口的决策和提交耗时合计 2,728.69 → 3,212.53 ms。每轮仅拆分、合并各发布一页和一个根，其他窗口无请求。自动组窗口阶段进程峰值 RSS 均值 26,040 KiB。代理只允许访问活动空间，无越界尝试。计时后独立列举核验两组各 20,000 个沉睡对象，键名、长度及 ETag 保持一致，历史段清单及长度未变。

**完整恢复另测**　v3 旧段原先按哈希表逐行读取，同一正文页会重复解压。改为按物理页顺序解压后，自动组从最终根完整重放 1,000 万条，逐行核对 ID 和正文长度，总正文大小一致。20 ms 下共 343 次请求、下载 657,370,777 B，耗时 210.51 秒，峰值 RSS 9,608,596 KiB（约 9.16 GiB）。旧版完成同样数量的请求和下载后仍在运行，经过 401 秒主动结束了这项附加诊断。两次诊断存在并发负载，旧版无完成时间，不计算加速比。完整重放仍会将可见文档保存在内存中。

### 46.3 单机多容器模拟

本机 Docker，独立 PID、临时目录、客户端和进程，禁用容器外网，经本地代理访问同一 MinIO，每请求增加 20 ms。两组都先发布 12 条，再自动拆分，跨两个 WAL 分区提交一批更新、删除和新增，最后压实再自动合并。4 个固定 ID 范围各处理 4、4、4、3 条操作，含一条删除标记。每个输出最多 3 条、32 KiB，均生成 7 个 KRUN。仅将压实并发由两批各 2 个 Worker 改成一批 4 个。

| 20 ms 全流程 | 隔离容器 | HTTP | 下载 B | 上传 B | 压实 Worker 请求 | 压实 Worker 下载 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 路 | 27 | 1,405 | 3,788,981 | 94,219 | 159 | 416,031 |
| 4 路 | 27 | 1,405 | 3,778,558 | 94,224 | 159 | 404,647 |

两组均在导入 Worker 上传后、确认前强制中止该容器，接管时复用已验收输出，拒绝旧令牌（KLM-2002）。均发布 15 个根，独立冷读依次得到 0、12、14、14 条，全文与向量逐行相符。4 路压实实际同时执行 1,635.83 ms。未复制或覆盖历史对象。控制器仍各读取 66 次 KRUN 以校验历史输入，下载 146,664 → 146,646 B。本组仅验证协议与并发正确性，运行期间有其他本机工作负载，未计算跨机加速比。


[确定性回归](crates/kallima-core/src/storage/root_chain/tests/adaptive.rs)另覆盖单键和移动热点、乱序和丢失窗口、分区名额用尽、资源压力、实际积压、过期目录及丢失回执。[根提交测试](crates/kallima-core/src/storage/root_chain/tests/topology.rs)验证竞争发布只允许一个切换胜出。单机容器共用内核、时钟和 MinIO，真实跨机故障、持续写入下的延迟预算和分布式建索引吞吐仍待验证。

<a id="slice-47"></a>

## 47. Slice 47 轻量恢复与惰性快照

**准入结果**　[惰性快照](crates/kallima-core/src/routed/snapshot/lazy.rs)通过[设计第 8.1 节](docs/COW_MANIFEST_DESIGN.md#lazy-roadmap)的本地验收。冷开请求减少 94.4%，下载减少 99.98%，耗时下降 99.69%，进程峰值 RSS 下降 99.74%。仅访问根链、目录、代际和升级证据，未请求任何 KSEG、删除位图、KRUN 或用户 WAL 数据。旧 WAL 路径上的一次 GET 读取的是封存标记。

**同参对照**　基线为 Slice-46（`0f91674`）。沿用其同一个 MinIO 空间及代际，100 个 KSEG 共 1,824,648,842 B，1,000 万条去重公开文本，UTF-8 正文为 1,170,329,989 B。本组没有向量和未压实的用户 WAL。两版均使用根 10、检查点 1、目录版本 8、WAL 序号 0，核对相同的根对象 SHA-256 和提交身份。主对照及独立点读都固定在 1,800,000,000,000 ms，使用 `ValidityScope::All`。

同机 4 CPU、32 GiB、Rust dev、相同依赖版本、Tokio 2 线程。每个 HTTP 请求在代理端额外等待 20 ms。只读代理限定目标空间，统计 LIST 与对象响应体，不含 HTTP 头，上传为零。每版各测一次，使用新进程、新客户端和空临时目录。未清空系统或 MinIO 缓存。各阶段使用单调时钟，内存为 Linux 进程的累计 VmHWM。两版的正式计时与构建及其他压测分开。

### 47.1 从冷启动起的累计成本

旧版从构造客户端到 `RoutedWriter::open` 和 `snapshot` 返回，已构建完整文档表。新版从构造客户端到 `LazySnapshot::open` 返回，已固定可查询的视图，按需读取载荷。两版接着读取 `d000009999999`，再取得相同的同步快照并逐条校验。累计时间为相应阶段计时之和，排除进程启动和析构。各行已包含上行的成本。

| 终点 | HTTP 旧 → 新 | 下载 B 旧 → 新 | 耗时 ms 旧 → 新 | 峰值 KiB 旧 → 新 |
| --- | ---: | ---: | ---: | ---: |
| 冷开快照 | 338 → 19 | 657,309,985 → 141,140 | 150,414.90 → 465.59 | 9,608,652 → 24,964 |
| 取到指定末条 | 338 → 52 | 657,309,985 → 700,997 | 150,414.99 → 1,644.24 | 9,608,652 → 38,716 |
| 取得完整文档表 | 338 → 383 | 657,309,985 → 657,915,097 | 150,415.01 → 167,276.34 | 9,608,652 → 9,609,328 |
| 逐条核验完成 | 338 → 383 | 657,309,985 → 657,915,097 | 160,019.65 → 179,150.60 | 9,608,652 → 9,609,328 |

两版都核对全部 ID 和每条正文的 UTF-8 长度，完整读取的历史段身份、Range 和字节数一致。逐行比对未覆盖正文的每个字节。第 46 节的 210.51 秒来自并发负载中的 `replay` 诊断，计时范围不同，本次重新运行旧版作为基线。

### 47.2 首读、未命中与延后成本

下表分阶段计量请求、下载和耗时。独立进程重新冷开后查询 `d000000000000`，再查不存在的 `d000010000000`。内存继续使用对应进程到该阶段为止的高水位。

| 阶段 | HTTP | 下载 B | KSEG 请求 | 耗时 ms | 峰值 KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧版取得末条 | 0 | 0 | 0 | 0.09 | 9,608,652 |
| 新版取得末条 | 33 | 559,857 | 3 | 1,178.65 | 38,716 |
| 新版显式物化 | 331 | 657,214,100 | 300 | 165,632.10 | 9,609,328 |
| 独立进程打开 | 19 | 141,140 | 0 | 1,402.77 | 25,092 |
| 独立进程查首条 | 231 | 34,735,646 | 201 | 18,579.35 | 51,228 |
| 独立进程查未命中 | 230 | 34,692,257 | 200 | 20,967.71 | 52,424 |

旧版从内存取行。新版从最新段倒序探测，末条在第一个探测的段命中，首条和不存在的 ID 均探测全部 100 段。每次最多保留一个旧段的读者与 ID 表。这个样本主要展示访问位置的影响，不能推算随机点查的延迟分布。第 48 项将补充持久化主键索引。对有大量分区增量的空间，点读还须校验 KRUN 和 WAL。第 50 项单独验证增量校验方案。

**适用范围**　冷开和只取少量文档不再要求全库常驻内存。显式调用 `materialize`、同步快照及旧写入路径仍有完整物化成本。数据依赖的错误会在访问时暴露。[固定视图测试](crates/kallima-core/src/routed/tests/lazy.rs)覆盖跨片完整性、根退役和同名重建。[升级测试](crates/kallima-core/src/routed/tests/upgrade.rs)另覆盖真实删除位图、跨页正文、原始向量、旧 WAL 和过期规则。

<a id="slice-48"></a>

## 48. Slice 48 持久化主键索引与点读

**准入结果**　[分页主键索引](docs/COW_MANIFEST_DESIGN.md#point-index)通过本地验收。以 [Slice 47](#slice-47) 的 `fa0ba91` 为基线。首条、末条和未命中分别减少 92.02%、45.86% 和 96.68% 查询时间。已覆盖的三个点查在 10 段和 100 段时访问相同数量的索引页，命中只取一个历史段的一个正文帧。未命中未读历史段。

**同参对照**　原 MinIO 空间、同一代际和 100 个原始段，1,000 万条去重公开文本，UTF-8 正文 1,170,329,989 B，KSEG 总长 1,824,648,842 B，无向量和未压实用户 WAL。旧版根 10，新版根 11 由根 10 条件提交，只增加索引。两侧目录版本 8、检查点 1、WAL 序号 0，固定时刻 1,800,000,000,000 ms 和 `ValidityScope::All`。核对原根、源分片、首末条 ID 与正文 SHA-256。顺序为 `d000000000000`、`d000009999999`、`d000010000000`。最后一个 ID 超出最大键，范围内未命中及过滤器碰撞另有[正确性测试](crates/kallima-core/src/routed/tests/primary.rs)。

同机 4 CPU、32 GiB，Rust dev 档位、依赖和客户端配置相同，Tokio 2 线程。每个 HTTP 请求在本地代理额外等待 20 ms。每个查询独立启动进程、客户端和空临时目录，每版各三轮，逐指标取中位数。系统与 MinIO 缓存未清空。请求含 LIST、GET、Range 等协议操作，下载统计响应体，不计 HTTP 头。峰值为进程从启动到当前阶段的 Linux VmHWM。查询上传为零。各表均为旧版 → 新版。

### 48.1 快照打开后单次查询

| 场景 | HTTP | 下载 B | 耗时 ms | 峰值 KiB |
| --- | ---: | ---: | ---: | ---: |
| 首条 | 231 → 19 | 34,735,646 → 338,969 | 13,383.81 → 1,067.82 | 46,712 → 25,920 |
| 末条 | 33 → 19 | 559,857 → 243,130 | 903.67 → 489.23 | 37,676 → 25,644 |
| 未命中 | 230 → 15 | 34,692,257 → 212,186 | 12,886.41 → 427.58 | 47,380 → 25,476 |

**从构造客户端至取到结果的累计值**　每轮先合计打开和点读，再跨轮取中位数。包含打开阶段多出的一版根。每个版本在打开阶段均未读主键文件或历史段。

| 场景 | HTTP | 下载 B | 耗时 ms | 峰值 KiB |
| --- | ---: | ---: | ---: | ---: |
| 首条 | 250 → 39 | 34,876,786 → 483,267 | 13,849.84 → 1,585.08 | 46,712 → 25,920 |
| 末条 | 52 → 39 | 700,997 → 387,428 | 1,369.55 → 1,000.34 | 37,676 → 25,644 |
| 未命中 | 249 → 35 | 34,833,397 → 356,484 | 13,352.90 → 1,343.99 | 47,380 → 25,476 |

### 48.2 探测开销与建索引成本

小对照从同一数据中保留前 9 段与末段，100 万条。独立前缀复用不可变段，保持路由变更次数、查询键、逻辑时刻、客户端及缓存配置。小对照每项单次，关注 I/O 数量级。两侧都没有跨请求的常驻索引页缓存，单批至多同时保留一份稀疏目录、一个分支和一个叶页。表中下载和内存包括协议成本，Range 两列只计对应文件。

| 段数 | 场景 | 索引 Range | 正文段 Range | 下载 B | 峰值 KiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | 首条 | 0 → 4 | 21 → 1 | 3,537,171 → 170,261 | 42,856 → 25,984 |
| 10 | 末条 | 0 → 4 | 3 → 1 | 394,061 → 101,105 | 37,132 → 25,572 |
| 10 | 未命中 | 0 → 1 | 20 → 0 | 3,493,782 → 44,908 | 46,724 → 25,124 |
| 100 | 首条 | 0 → 4 | 201 → 1 | 34,735,646 → 338,969 | 46,712 → 25,920 |
| 100 | 末条 | 0 → 4 | 3 → 1 | 559,857 → 243,130 | 37,676 → 25,644 |
| 100 | 未命中 | 0 → 1 | 200 → 0 | 34,692,257 → 212,186 | 47,380 → 25,476 |

**独立构建**　使用现有空间旁路构建，无额外模拟延迟。写入一个 83,963,460 B 的索引，约为原始段字节数的 4.60%。构建阶段耗时 248.08 秒，提交与读回校验耗时 1.28 秒，构建进程峰值 87.36 MiB。构建与其他回归任务有重叠，时间只作成本参考，不计入点查。无原始段改写。

**边界**　上述数字反映本次固定键和数据布局。范围内的未命中可能访问过滤器和精确 ID 页。含向量或不可分帧的命中段可能需要更多读取。未建立索引的旧根按原路径查找。点读仍校验未压实 WAL，完整重放和写入成本另计。补充测试覆盖跨页、碰撞键、删除、过期、旧 WAL 补丁、重复 ID、跨片覆盖、压实替换、页损坏、提交回执丢失和 GC 竞争。

<a id="slice-49"></a>

## 49. Slice 49 增量条件写

**同参实验**　以 Slice 48（`8287121`）为基线。两版分别在独立 MinIO 前缀中复制相同的根 11 及相关元数据，读请求经代理映射到[第 48 节](#slice-48)相同的 100 个原始 KSEG 和一个主键文件。未复制或改写原始数据。前缀内的 LIST 只反映已复制的元数据和本轮新建对象。代际、目录、水位、索引及正文一致。1,000 万条公开文本，无向量、无未压实用户 WAL、无文档数限制。4 CPU、32 GiB、Rust dev、Tokio 2 线程，客户端配置与依赖相同，逻辑时刻固定为 1,800,000,000,000 ms。每次 HTTP 请求在代理额外等待 20 ms。两侧各一个独立冷进程，使用空临时目录，未清空系统与 MinIO 缓存。

**操作**　用写前读取的版本时间作为条件，把首条 `d000000000000` 的重要度改为 0.5。两版均以条件创建一个 WAL 文件和一个新根，序号 1、根 12。独立进程写前写后核查首末条 ID、正文 SHA-256、版本、重要度、未命中、目录及水位，并比对已提交文件与上传内容的 SHA-256。原 101 个不可变对象的大小和 ETag 均未改变。

| 阶段 | HTTP | 下载 B | 上传 B | 耗时 ms | 峰值 KiB | KSEG 请求 | 主键页请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 打开写者 | 21 → 21 | 63,970 → 63,970 | 0 → 0 | 1,082.48 → 508.45 | 24,204 → 24,128 | 0 → 0 | 0 → 0 |
| 准备 | 325 → 33 | 657,082,333 → 228,084 | 481 → 480 | 145,645.51 → 1,147.99 | 9,609,388 → 26,896 | 300 → 1 | 0 → 4 |
| 提交 | 47 → 47 | 152,904 → 152,902 | 1,468 → 1,468 | 1,123.65 → 1,097.87 | 9,609,388 → 27,292 | 0 → 0 | 0 → 0 |
| 准备和提交 | 372 → 80 | 657,235,237 → 380,986 | 1,949 → 1,948 | 146,769.16 → 2,245.86 | 9,609,388 → 27,292 | 300 → 1 | 0 → 4 |
| 含打开的累计成本 | 393 → 101 | 657,299,207 → 444,956 | 1,949 → 1,948 | 147,851.64 → 2,754.31 | 9,609,388 → 27,292 | 300 → 1 | 0 → 4 |

表中均为旧 → 新。计入所有协议请求及其响应体与上传体，不含 HTTP 头。峰值为写进程截至该阶段的 Linux VmHWM。写前、写后的独立读进程计量不在表内。准备和提交合计 HTTP 减少 78.49%，下载减少 99.94%，耗时减少 98.47%，进程峰值降低 99.72%。提交仍保留完整增量校验。单次对照不能代表并发吞吐或尾延迟。

**准入覆盖**　[条件写回归](crates/kallima-core/src/routed/tests/incremental.rs)对照完整重放验证跨片替换、幂等、批内更新与冲突、TTL 和精确配额。[升级测试](crates/kallima-core/src/routed/tests/upgrade.rs)覆盖旧根首次计数、补丁和删除。超出计数覆盖范围时可能扫描全部历史元数据。该成本与无主键索引的旧根回退不在本次计时内。

<a id="slice-50"></a>

## 50. Slice 50 增量验证 WAL 和 KRUN

**同参环境**　基线为第 49 项的 `031bf9b`，新版在写者冷开后显式调用 `enable_incremental_validation()`。同一台 4 CPU、32 GiB 机器，Rust dev、Tokio 2 线程、逻辑时刻 1,800,000,000,000 ms、每次本地 MinIO 请求额外等待 20 ms。沿用[第 49 项](#slice-49)的隔离前缀及只读映射，两侧各一次，原根 11、1,000 万条公开文本和主键文件相同，未清空系统和 MinIO 缓存。

**操作**　各自从相同的四次单条条件更新开始。随后在同一写者上追加两次（a5、a6），将六个 WAL 压成三个 KRUN（compact），再追加两次（a7、a8），拆分原分区 13（switch），最后同批写入分区 14 和 15（a9）。累计 11 次根发布、10 个 WAL 分片、3 个归并文件。逐对象核对新建与读取内容，冷重开确认根 22、写入序号 9、六条正文、版本、权重和分区水位。检查了原始 101 个对象的长度与 ETag。

**测量**　各列为基线 → 新版。HTTP 含 LIST、GET、Range、HEAD、PUT，传输量统计请求体及响应体。时间包括准备和提交，峰值取当前进程截至该阶段的 VmHWM。已有对象包含压实输入。hot 仅汇总 a5 至 a9、压实及拆分。旧版为压实及拆分单独绑定 RootLog，新版从写者借用，单列为 attach。

| 操作 | HTTP | 下载 B | 上传 B | 耗时 ms | 峰值 KiB | WAL GET | KRUN GET | 已有对象 GET | 新对象 GET | LIST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cold_wal | 29 → 29 | 82,552 → 82,557 | 0 → 0 | 706.68 → 705.60 | 27,072 → 27,584 | 4 → 4 | 0 → 0 | 4 → 4 | 0 → 0 | 4 → 4 |
| attach | 28 → 0 | 82,526 → 0 | 0 → 0 | 655.20 → 0.08 | 27,272 → 27,648 | 4 → 0 | 0 → 0 | 4 → 0 | 0 → 0 | 4 → 0 |
| a5 | 108 → 98 | 439,553 → 438,467 | 2,291 → 2,297 | 3,405.71 → 2,760.70 | 28,544 → 28,776 | 18 → 5 | 0 → 0 | 16 → 4 | 2 → 1 | 12 → 15 |
| a6 | 115 → 98 | 359,333 → 357,283 | 2,287 → 2,288 | 3,029.59 → 2,594.03 | 28,568 → 28,776 | 22 → 1 | 0 → 0 | 20 → 0 | 2 → 1 | 12 → 16 |
| compact | 99 → 93 | 254,865 → 255,542 | 3,547 → 3,542 | 2,713.01 → 2,580.57 | 28,696 → 28,880 | 12 → 6 | 6 → 3 | 12 → 6 | 6 → 3 | 9 → 12 |
| a7 | 108 → 101 | 355,048 → 354,848 | 2,521 → 2,517 | 2,851.97 → 2,757.12 | 28,700 → 28,904 | 2 → 1 | 12 → 1 | 12 → 1 | 2 → 1 | 12 → 17 |
| a8 | 115 → 107 | 370,353 → 375,171 | 2,339 → 2,338 | 2,837.72 → 2,769.40 | 28,720 → 28,924 | 6 → 1 | 12 → 1 | 16 → 1 | 2 → 1 | 12 → 20 |
| switch | 105 → 96 | 288,938 → 291,539 | 2,404 → 2,402 | 2,707.83 → 2,468.79 | 28,720 → 28,924 | 6 → 0 | 9 → 0 | 15 → 0 | 0 → 0 | 9 → 15 |
| a9 | 132 → 120 | 405,654 → 411,300 | 3,292 → 3,289 | 2,959.89 → 3,161.35 | 28,784 → 28,980 | 12 → 2 | 12 → 2 | 20 → 2 | 4 → 2 | 12 → 20 |
| hot | 782 → 713 | 2,473,744 → 2,484,150 | 18,681 → 18,673 | 20,505.72 → 19,091.95 | 28,784 → 28,980 | 78 → 16 | 51 → 7 | 111 → 14 | 18 → 9 | 78 → 115 |
| hot_plus_attach | 810 → 713 | 2,556,270 → 2,484,150 | 18,681 → 18,673 | 21,160.92 → 19,092.03 | 28,784 → 28,980 | 82 → 16 | 51 → 7 | 115 → 14 | 18 → 9 | 82 → 115 |
| cold_mixed | 40 → 40 | 118,816 → 118,799 | 0 → 0 | 915.05 → 993.44 | 27,340 → 27,460 | 4 → 4 | 3 → 3 | 7 → 7 | 0 → 0 | 4 → 4 |
| verify | 53 → 53 | 213,669 → 213,634 | 0 → 0 | 1,216.55 → 1,233.97 | 27,852 → 27,776 | 4 → 4 | 3 → 3 | 7 → 7 | 0 → 0 | 8 → 8 |

**结果**　不计接入成本，已有 WAL 和 KRUN 的 GET 从 111 降至 14。单看根提交，a6、a8、switch 和 a9 的既有文件 GET 分别由 15、12、15、15 降至 0。压实仍读六个输入分片，a7、a8 各回读一个命中的 KRUN，a9 读取两个。两次冷开保留完整校验。

**代价**　同一写者七个操作合计少 69 个请求，耗时减少约 6.9%。多个小文件的 GET 被 37 次额外 LIST 抵消了一部分，下载量反增 10,406 B（0.42%）。跨片写 a9 单次耗时增加约 201 ms。一次运行仅验证访问路径和端到端成本，无法推断尾延迟。长目录还会增加 LIST 分页开销，故保留显式启用方式。

<a id="slice-51"></a>

## 51. Slice 51 流式扫描、分页和分组

**条件**　与[第 48 项](#slice-48)相同的原始根 11、100 个段和 1,000 万条公开文本，正文 1,170,329,989 B，无向量或未压实用户 WAL。ID 序号模 100 决定段，前 100 条恰好跨全部 100 个段。4 CPU、32 GiB、Rust dev、Tokio 2 线程、`ValidityScope::All`，逻辑时刻 1,800,000,000,000 ms。每次 HTTP 在本地 MinIO 代理增加 20 ms。两边使用同一二进制，各一次独立冷进程、空临时目录。未主动清空操作系统及 MinIO 缓存。

**对照**　manual 为现有全量快照，auto 为新惰性快照。同一进程依序打开视图、取 100 条、丢弃首屏再从头逐行遍历。表中 open+page 对应冷首屏。全量快照打开时已经恢复所有行，其 scan 仅遍历内存。open+page+scan 反映两种路径完成相同工作的累计成本。HTTP 包含所有 LIST、GET、Range 和 HEAD，下载量只统计响应体，上传为 0。每阶段耗时包含同样的逐行核验，累计峰值为 Linux VmHWM。临时盘按本次 TMPDIR 及打开的已删除文件每约 50 ms 采样，横线表示没有样本。未计入源数据、MinIO、内核页缓存及测试代理。

| 模式 | 阶段 | HTTP | 下载 B | 用时 ms | 累计峰值 KiB | 临时盘逻辑 B | 临时盘分配 B | 采样次数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| manual | open | 340 | 657,316,858 | 145,405.882 | 9,609,652 | 1,036,301,310 | 1,037,115,392 | 2754 |
| manual | page | 0 | 0 | 0.906 | 9,609,652 | — | — | 0 |
| manual | scan | 0 | 0 | 16,051.648 | 9,609,652 | 0 | 0 | 386 |
| manual | open+page | 340 | 657,316,858 | 145,406.789 | 9,609,652 | 1,036,301,310 | 1,037,115,392 | 2754 |
| manual | open+page+scan | 340 | 657,316,858 | 161,458.437 | 9,609,652 | 1,036,301,310 | 1,037,115,392 | 3140 |
| auto | open | 20 | 144,298 | 494.971 | 24,656 | 0 | 0 | 9 |
| auto | page | 217 | 4,599,273 | 2,539.924 | 32,208 | 0 | 0 | 49 |
| auto | scan | 4,338 | 1,052,736,431 | 176,919.041 | 209,380 | 0 | 0 | 3475 |
| auto | open+page | 237 | 4,743,571 | 3,034.894 | 32,208 | 0 | 0 | 58 |
| auto | open+page+scan | 4,575 | 1,057,480,002 | 179,953.936 | 209,380 | 0 | 0 | 3533 |

按 ID 升序完整扫描的 SHA-256 为 `cb95612a63be2d09178078dd5efb16eb65f4d47e0551f7d9c3f682d654bd45ec`。两个进程的有序结果、首屏哈希、游标、总行数、逐行正文长度和正文总量均一致。

**结果**　冷首屏耗时下降 97.91%。完整流程的峰值从 9.16 GiB 降到 204.47 MiB，下降 97.82%。两侧进程退出后均无残余临时文件。高基数分组另以小缓冲强制外排，与全量分组模型逐项比对，覆盖零磁盘限额和取消。千万条测量仅覆盖分页和全扫。

**代价**　完整流程的请求数为原来的 13.46 倍，下载量变化 +60.88%，墙钟变化 +11.46%。跨段交错、预读和长文档的窗口重试增加了全扫流量。单次测量不代表稳定尾延迟。初版在长文档后没有放大窗口，诊断运行中止。第二次尽管有序哈希一致，缩窗时取消的在途请求令网络统计不完整。表中仅列修正后重新运行的两侧结果，逐个核对所有 Range 的状态码和长度。

<a id="slice-52"></a>

## 52. Slice 52 分区全文的冷查、热查与正文回填

**条件**　复用[第 48 项](#slice-48)的 1,000 万条公开文本、100 个 KSG2 段和根 11。在独立前缀发布带精确正文词数的根 12，保留原段。无向量、未压实用户 WAL 或 KRUN。4 CPU、32 GiB、Rust dev、Tokio 2 线程，逻辑时刻 1,800,000,000,000 ms，`ValidityScope::All`，正文标准查询取前 10。每次 HTTP 在本地 MinIO 代理增加 20 ms。两条查询各三次独立进程，轮次间交替先后。各进程首次搜索并回填后，在同一快照上原样再查一次。未主动清空操作系统及 MinIO 缓存。

**一次性发布**　读取原文并分词，主键文件从 83,963,460 B 增到 93,568,751 B，增加 9,605,291 B。打开写者至提交合计 517 次 HTTP，下载 750,427,436 B，上传 93,571,531 B，用时 379.87 s，峰值 97,348 KiB。准备阶段未加延迟，与开发验证有重叠，耗时仅供参考。

**测量**　零命中词为 `kallimanonexistentquery`，单命中词为 `grapeseedoil`。下表搜索不含开快照与回填。各列为三轮中位数，P95 按最近秩取值，样本小，仅代表三次中的最大值。峰值取进程到该阶段的累计 VmHWM。冷开单列在搜索之前。

| 词项 | 阶段 | HTTP | 下载 B | ft.idx B | 正文帧 B | 候选 | P50 ms | P95 ms | 峰值 KiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 零命中 | 冷开 | 21 | 60,291 | 0 | 0 | 0 | 505.46 | 1,177.58 | 24,540 |
| 零命中 | 冷搜 | 1,115 | 399,409,380 | 355,433,575 | 0 | 0 | 67,948.77 | 74,380.66 | 108,320 |
| 零命中 | 热搜 | 115 | 9,504,944 | 0 | 0 | 0 | 44,153.07 | 44,497.63 | 108,860 |
| 单命中 | 冷开 | 21 | 60,291 | 0 | 0 | 0 | 508.72 | 508.78 | 24,552 |
| 单命中 | 冷搜 | 1,117 | 399,442,148 | 355,466,343 | 0 | 1 | 65,613.27 | 66,457.51 | 108,100 |
| 单命中 | 冷回填 | 19 | 198,195 | 0 | 44,550 | 0 | 445.97 | 446.22 | 108,100 |
| 单命中 | 热搜 | 115 | 9,504,944 | 0 | 0 | 1 | 43,554.17 | 44,541.53 | 108,612 |
| 单命中 | 热回填 | 19 | 198,195 | 0 | 44,550 | 0 | 453.35 | 460.20 | 108,612 |

**验证**　逐请求将实际返回的区间与段内倒排、39,100 个压缩正文帧求交。12 次搜索都只访问每个物理段一次，走索引的行数为 10,000,000，现场分词的增量行为 0。无整段 GET，搜索阶段正文帧流量均为 0。零命中跳过回填。单命中每次都返回 `d000000918700`，得分 4.9698768，回填只读取一个正文帧，666 B 原文摘要一致。中英文、短语、属性过滤、拆分后的共享段、覆盖、删除及同分次序在小规模固定快照上另与全量 BM25 对照。

**限制**　热查复用了段缓存，仍需要读取词数页并核对可见性。两个查询每次都检查全部段的元数据。冷查中的倒排流量超过 355 MB，缓存命中后计算也需数十秒。此次实验验证按需回填和评分语义，未在千万条上测量旧版全文查询耗时或高频词长尾。

<a id="slice-53"></a>

## 53. Slice 53 单根向量检索、跨段精排和混合排名

**预设**　复用 Slice 39 的 [WikiSplit](https://huggingface.co/datasets/wiki_split) 公开文本，按步长 16 取训练集 8,192 行，按步长 73 取独立测试集 64 行。使用同一份 TF-IDF、截断 SVD（种子 39）、L2 归一化的 128 维 f32 向量。训练行序号模 100 的桶号小于 10 或 1 时分别保留 820、82 条。每段候选预算分别为 64 和 128，返回全局前 10。每档无过滤、约 10%、约 1% 三组的 Recall@10 下限依次为 0.95、0.96 和 0.95，同时每组不得低于同参预加载基线。

**对照**　两个 4,096 行的 KSEG，每段 64 个 KRBQ 分区，同一个 `ivf-rabitq-v1` 余弦索引和根 3。完整回放后逐行核对向量、正文、属性及 TTL，再用无索引的全量 f32 计划生成每组真值，各 640 个目标。基线为原有 `RoutedSnapshot`、加载完整索引并绑定共享段的计划，按每段预算取近似候选再精排。新版使用 `LazySnapshot::search_vector`。基线打开包括完整回放和建立共享段计划，两步可能重复下载同一对象。两侧用同一二进制和同一段集。

4 CPU、32 GiB、Rust dev、Tokio 2 线程，每次本地 MinIO HTTP 额外等待 20 ms。每组每侧使用独立冷进程、客户端和空缓存目录。每段预算 64 时先跑基线，128 时先跑新版。未清空系统或 MinIO 缓存。固定逻辑时刻 1,700,000,002,000 ms。查询 0 后立即重查一次，再顺序运行其余 63 题。重复请求不计入召回和分位数。一次性建段、升级、主键发布和真值生成未加延迟，不计入查询。

### 53.1 首题与召回

各列为基线 → 新版。请求、下载和耗时含冷开及首题。峰值为整个进程的 VmHWM。

| 每段候选 | 保留行数 | Recall@10 | HTTP | 下载 B | 耗时 ms | 峰值 KiB |
|---:|---:|---|---|---|---|---|
| 64 | 8,192 | 0.96250 → 0.96250 | 38 → 145 | 10,948,206 → 610,702 | 4,291.76 → 2,231.21 | 56,144 → 35,616 |
| 64 | 820 | 1.00000 → 1.00000 | 38 → 157 | 10,948,206 → 1,121,870 | 3,771.68 → 1,706.02 | 60,316 → 32,076 |
| 64 | 82 | 1.00000 → 1.00000 | 38 → 118 | 10,948,206 → 217,918 | 3,705.67 → 1,355.63 | 56,744 → 30,232 |
| 128 | 8,192 | 0.96250 → 0.96406 | 38 → 185 | 10,948,206 → 929,678 | 4,092.52 → 2,047.40 | 59,840 → 37,416 |
| 128 | 820 | 1.00000 → 1.00000 | 38 → 174 | 10,948,206 → 1,231,438 | 3,819.24 → 1,917.01 | 60,588 → 31,900 |
| 128 | 82 | 1.00000 → 1.00000 | 38 → 118 | 10,948,206 → 217,918 | 3,690.37 → 1,444.20 | 56,852 → 30,152 |

六组均通过预设门槛。两侧每题共同返回的文档逐一核对 f32 分数位模式，含立即重复共 390 对查询，有 389 对的前十 ID、顺序和分数全部一致。无过滤、每段预算 128 的第 15 题，新版以真值中的 `train-045664` 替代了基线的 `train-038784`。两侧精排上限相同，量化分区探测的停止粒度不同，预加载版逐分区判定，新版按一批分区判定。这一条差异不足以推断普遍召回提升。命名向量、稀疏槽位、共享段与混合排序另有小规模固定快照对照。这里测量的是与穷举近邻的一致性。

### 53.2 连续查询与精确直读

P50、P95 按每组 64 个查询的最近秩计算，不含打开。以下延迟为基线 → 新版。其余列为新版每题均值。预加载基线打开后的查询没有 HTTP。向量行按实际返回区间与原始 f32 行逐一求交，含合并区间附带的行和重复读。精排数为实际计算量，包含已缓存的向量。直接读取完整允许集合的次数和行数单列。

| 每段候选 | 保留行数 | P50 ms | P95 ms | 重查首题 ms | HTTP | 下载 B | 读到的 f32 行 | 精排行 | 直读次数 / 行 |
|---:|---:|---|---|---|---:|---:|---:|---:|---|
| 64 | 8,192 | 3.87 → 727.35 | 4.26 → 1,380.73 | 4.19 → 347.31 | 73.39 | 133,418.75 | 187.22 | 128.00 | 0 / 0 |
| 64 | 820 | 10.08 → 396.60 | 25.85 → 676.69 | 25.42 → 343.88 | 23.81 | 48,610.50 | 19.91 | 128.00 | 0 / 0 |
| 64 | 82 | 1.61 → 336.97 | 1.87 → 436.72 | 3.39 → 329.44 | 15.44 | 26,158.25 | 1.47 | 82.00 | 2 / 82 |
| 128 | 8,192 | 4.52 → 768.27 | 4.91 → 1,182.59 | 5.00 → 340.51 | 85.89 | 198,754.75 | 314.83 | 256.00 | 0 / 0 |
| 128 | 820 | 10.62 → 373.33 | 34.86 → 768.39 | 12.20 → 344.22 | 21.91 | 49,210.50 | 21.08 | 256.00 | 0 / 0 |
| 128 | 82 | 1.57 → 337.08 | 1.77 → 487.05 | 2.46 → 348.48 | 15.44 | 26,158.25 | 1.47 | 82.00 | 2 / 82 |

**代价与限制**　新版单题最多涉及 1,089 条不同的原始向量行。所有立即重查均未再下载原始向量，但根、可见性和段元数据仍有开销。1% 档逐段精确直读允许的 82 行。无过滤和 10% 档没有穷举回退，选择性过滤仍可能探测全部量化分区。新版首次查询降低下载和进程峰值，连续查询慢于预加载，且可能累积更多请求和总流量。实验规模为 8,192 条向量，历史千万条文本没有向量列。

**诊断**　早期探测会把约 480 KB 的小索引整份读入并在分区阶段重复取数，未缓存的精排行也会重复下载。后续改为按长度限制首次探测并复用有界缓存。最初两个 SIMD 评分路径偶有末位差异，现与全量模型统一了计算顺序。表中只计最终代码重新运行的同参结果。

<a id="slice-55"></a>

## 55. Slice 55　多词典全文查询的远程读取

**条件**　以 `a9b82e9` 为基线在同机重新测量。沿用[第 52 项](#slice-52)的 1,000 万条公开文本、100 个 KSEG、200 份内部词典、第 12 根和同一 KPI。未重建任何索引。4 CPU、32 GiB、Rust dev、Tokio 2 线程，`experimental-routing`、`ft-tantivy`，固定时刻 1,800,000,000,000 ms、`ValidityScope::All`、无过滤、标准正文查询取前 10。本地 MinIO 代理为每次 HTTP 增加 20 ms。查询为 `kallimanonexistentquery` 和 `grapeseedoil`。

**方法**　每个词计入 3 个独立进程，每进程使用空的本地查询缓存，打开快照后冷搜、回填，在同一快照立即重复热搜、回填。不清空操作系统与 MinIO 缓存。两版执行顺序均为零、单、单、零、零、单，最后补跑一次单命中。基线首个单命中进程与清理编译目录重叠，两版均用末次补测替代这个进程。原记录保留并核对结果。

**测量**　箭头表示优化前 → 优化后。请求和下载量取三轮中位数。耗时 P95 用最近秩，三轮时即最大值。峰值为截至该阶段进程累计 VmHWM 的三轮最大值，不能用热查数值推断额外分配。搜索含评分和排序，打开快照与回填单列。

| 查询 | 阶段 | HTTP | 下载 B | ft.idx B | P50 ms | P95 ms | 峰值 KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 零命中 | 打开 | 21 → 21 | 60,291 → 60,291 | 0 → 0 | 506.08 → 859.36 | 517.12 → 911.49 | 24,568 → 25,768 |
| 零命中 | 冷搜 | 1,115 → 1,038 | 399,409,380 → 80,201,382 | 355,433,575 → 36,225,577 | 64,653.99 → 30,898.60 | 64,714.13 → 36,931.33 | 108,740 → 86,132 |
| 零命中 | 热搜 | 115 → 15 | 9,504,944 → 71,619 | 0 → 0 | 43,033.08 → 359.96 | 44,178.96 → 360.62 | 109,616 → 86,132 |
| 单命中 | 打开 | 21 → 21 | 60,291 → 60,291 | 0 → 0 | 501.63 → 502.37 | 549.68 → 507.95 | 24,588 → 25,336 |
| 单命中 | 冷搜 | 1,117 → 1,029 | 399,442,148 → 80,709,286 | 355,466,343 → 36,733,481 | 64,236.20 → 30,122.83 | 64,258.08 → 30,818.26 | 107,656 → 82,804 |
| 单命中 | 冷回填 | 19 → 19 | 198,195 → 198,195 | 0 → 0 | 461.70 → 455.55 | 553.73 → 465.76 | 107,656 → 82,804 |
| 单命中 | 热搜 | 115 → 16 | 9,504,944 → 165,997 | 0 → 0 | 44,103.56 → 480.01 | 44,759.74 → 490.24 | 108,620 → 83,768 |
| 单命中 | 热回填 | 19 → 19 | 198,195 → 198,195 | 0 → 0 | 463.58 → 448.87 | 465.54 → 454.95 | 108,620 → 83,768 |

**核验**　按所有 HTTP 的实际响应体统计，逐个 Range 与段内文件、39,100 个正文帧区间求交。两版每次搜索都计入 100 段和 1,000 万行，无现场分词的增量行，无整段 GET，搜索阶段正文流量为零。零命中不发回填请求。单命中始终为 `d000000918700`，得分 4.9698768，f32 位模式一致。每次回填读取一个 44,550 B 的压缩正文帧，666 B 原文的 SHA-256 一致。

**原因与边界**　旧路径遇到多个内部段就整读词典。[新路径](docs/COW_MANIFEST_DESIGN.md#sparse-body)按内部段查询 FST，未命中时省去大块词项信息读取，代价是仍要读取分散的小块。两版冷搜都校验词数目录和 100 个词数页，还需逐行检查可见性。新版热搜仍检查快照并读取 2,937 B 词数目录，单命中另外读取 94,378 B 的一个词数页。复用的统计只属于当前快照，未缓存最终排名。本次只测两个低命中词，不代表高频词、任意新词、带过滤查询或十亿级时延。

**阶段差异**　零命中组打开快照的中位耗时从 506 ms 增到 859 ms，HTTP 次数与下载量相同。仅有三轮样本，无法判断波动原因。包含打开、搜索和回填的冷查中位耗时按每轮先求和再统计，零命中从 65.16 s 降到 31.76 s，单命中从 65.27 s 降到 31.06 s。单命中热搜加回填从 44.57 s 降到 0.93 s。

<a id="slice-56"></a>

## 56. Slice 56　跨段词项裁剪与全局语料统计

**同参对照**　以 [Slice 55](#slice-55) 的 `d92d111` 为基线，同机重新测量。1,000 万条公开文本、100 个 KSEG、每段 10 万行，复用原始段共 1,824,648,842 B。两份隔离前缀均从同一第 11 根发布第 12 根，代际、目录版本 8 和全部物理段一致。核对每段词数页的身份、行数、原始长度、压缩长度和 CRC32。新增索引改变了文件偏移、根提交 ID 和主键文件大小。无用户增量行或向量。

4 CPU、32 GiB、Rust dev、`experimental-routing`、`ft-tantivy`、Tokio 2 线程。本地 MinIO 代理为每个 HTTP 请求增加 20 ms。沿用同一读取程序、逻辑时刻 1,800,000,000,000 ms、`ValidityScope::All`、无过滤、标准正文查询取前 10。每个词 3 个新进程，顺序为零/单、单/零、零/单。各进程用空查询缓存打开视图，冷搜、回填，再在原视图热搜、回填。未清空操作系统或 MinIO 缓存。零命中词为 `kallimanonexistentquery`，单命中词为 `grapeseedoil`。

**测量**　箭头为基线 → 新版。HTTP 次数、实际响应体字节和访问的不同物理段数取三轮中位数。P95 用最近秩，三次时即最大值。峰值为截至该阶段的进程累计 VmHWM 三轮最大值，热搜的读数包含此前冷搜。打开视图、搜索及正文回填分开统计。

| 查询 | 阶段 | HTTP | 下载 B | 物理段 | P50 ms | P95 ms | 峰值 KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 零命中 | 打开 | 21 → 21 | 60,291 → 60,489 | 0 → 0 | 656.89 → 520.75 | 710.61 → 723.31 | 25,432 → 24,980 |
| 零命中 | 冷搜 | 1,038 → 23 | 80,201,382 → 209,405 | 100 → 0 | 31,352.83 → 562.77 | 32,103.05 → 586.53 | 83,212 → 26,788 |
| 零命中 | 热搜 | 15 → 15 | 71,619 → 72,022 | 0 → 0 | 356.50 → 355.95 | 357.75 → 433.30 | 83,212 → 26,808 |
| 单命中 | 打开 | 21 → 21 | 60,291 → 60,489 | 0 → 0 | 508.25 → 499.48 | 513.98 → 555.12 | 25,200 → 25,012 |
| 单命中 | 冷搜 | 1,029 → 39 | 80,709,286 → 1,974,539 | 100 → 1 | 31,638.60 → 1,222.95 | 31,847.39 → 1,286.49 | 82,828 → 45,712 |
| 单命中 | 冷回填 | 19 → 19 | 198,195 → 198,660 | 1 → 1 | 454.96 → 456.01 | 458.60 → 662.72 | 82,828 → 45,712 |
| 单命中 | 热搜 | 16 → 16 | 165,997 → 166,400 | 0 → 0 | 504.11 → 442.88 | 509.83 → 500.97 | 83,752 → 47,468 |
| 单命中 | 热回填 | 19 → 19 | 198,195 → 198,660 | 1 → 1 | 455.33 → 518.79 | 461.17 → 565.27 | 83,752 → 47,468 |

**评分和正文**　两版每次均覆盖 100 个逻辑段和 1,000 万行。其中 9,047,752 篇正文在分词后至少含一个词项，合计 182,852,435 个词项（含重复）。24 次搜索均无整段 GET，正文帧流量为 0。零命中跳过回填。单命中始终为 `d000000918700`，得分 4.9698768，f32 位模式一致。回填只触及一个 44,550 B 的压缩帧，666 B 正文的 SHA-256 一致。

**索引成本**　同一批物理段的 KPI 从 93,568,751 B 增到 183,322,262 B，增加 89,753,511 B（95.92%），约为原始段总量的 4.92%。显式重建需要扫描已有正文。新版从打开写者到提交的阶段合计 414.70 s，进程峰值 122,796 KiB。构建未注入延迟，且与开发验证有重叠，耗时仅供参考。查询测量在构建、测试和基准全部结束后单独运行。

**取舍**　试验版每个十万行段用 256 KiB 过滤器，离线解码两个查询桶时分别筛出 13 段和 3 段。最终版每段上限 1 MiB，按 32、32、32、4 段分组。按[跨段索引布局](docs/COW_MANIFEST_DESIGN.md#text-pruning)从原始目录、3 张外置页表和每个词的 4 个桶独立重算，零命中筛出 0 段，单命中筛出 1 段，均与冷搜实际读取一致。Bloom 假阳性会额外打开段并复核倒排。高频词、复杂过滤、存在大量更新或过期行的空间可能仍需逐段检查。本次结果不能外推到这些场景或十亿级工作负载。

**端到端与热查**　把每轮打开视图、冷搜和回填先求和再取中位数，零命中从 32.06 s 降至 1.08 s，单命中从 32.60 s 降至 2.20 s。热搜沿用 Slice 55 已验证的未命中记录，未重复读取 Bloom 页。两组热搜 HTTP 数均不变，每次增加 403 B。零命中热搜中位耗时基本持平。单命中热搜加回填从 959.44 ms 变为 968.13 ms（+0.91%）。三轮样本不足以推断长期热查性能。

<a id="slice-57"></a>

## 57. Slice 57　高频词查询与 Top-K 提前终止

**数据与设置**　以 [Slice 56](#slice-56) 的 `18aec3d` 为基线，重新测量高频词 `new`。沿用同一批 1,000 万条公开正文、100 个 KSEG、每段 10 万行，物理段合计 1,824,648,842 B。两个隔离前缀都从同一第 11 根发布第 12 根，代际、目录版本 8 和所有原始段相同。无向量、用户 WAL 或 KRUN。固定逻辑时刻 1,800,000,000,000 ms、`ValidityScope::All`、无过滤、标准正文单词项、权重 1、Top-10。

同机 4 CPU、32 GiB、Rust dev、`experimental-routing` 和 `ft-tantivy`、Tokio 2 线程。使用完全相同的读取程序，本地 MinIO 代理在每个测量 HTTP 请求上增加 20 ms。先测基线再测新版，各运行三个新进程。每轮使用空本地查询缓存打开视图，冷搜和回填后在同一视图立即热搜和回填。未清理系统或 MinIO 缓存。

**测量**　箭头为旧版 → 新版。HTTP 和下载响应体取三轮中位数。各组合阶段按每轮实际耗时相加后统计，P95 用最近秩，三轮时等于最大值。峰值为截至该阶段的进程累计 VmHWM 三轮最大值，热搜包含本轮冷查。

| 阶段 | HTTP | 下载 B | P50 ms | P95 ms | 峰值 KiB |
|---|---:|---:|---:|---:|---:|
| 打开视图 | 21 → 21 | 60,489 → 60,594 | 492.02 → 554.01 | 507.80 → 1,063.31 | 24,660 → 26,340 |
| 冷搜 | 1,675 → 22 | 223,633,988 → 131,406 | 64,189.09 → 502.85 | 64,357.55 → 1,081.41 | 102,460 → 28,104 |
| 冷回填 | 52 → 52 | 887,902 → 888,107 | 1,322.88 → 1,876.47 | 1,328.01 → 2,013.34 | 102,460 → 28,592 |
| 冷搜及回填 | 1,727 → 74 | 224,521,890 → 1,019,513 | 65,488.50 → 2,516.19 | 65,685.56 → 2,581.28 | 102,460 → 28,592 |
| 打开、冷搜及回填 | 1,748 → 95 | 224,582,379 → 1,080,107 | 65,978.30 → 3,083.39 | 66,193.36 → 3,579.50 | 102,460 → 28,592 |
| 热搜 | 123 → 22 | 9,643,086 → 131,406 | 32,688.94 → 516.78 | 33,392.42 → 703.06 | 102,488 → 28,872 |
| 热回填 | 52 → 52 | 887,902 → 888,107 | 1,296.35 → 1,691.72 | 1,428.35 → 1,872.69 | 102,488 → 29,064 |
| 热搜及回填 | 175 → 74 | 10,530,988 → 1,019,513 | 33,967.55 → 2,351.35 | 34,820.78 → 2,394.78 | 102,488 → 29,064 |

**裁剪和正确性**　核对 100 份输入 JSONL 的 SHA-256，复用公开分词器逐行处理原始正文，独立统计并对所有命中行执行完整评分和排序。9,047,752 篇非空正文共 182,852,435 个词项，`new` 的文档频率为 101,853。与发布索引中的 3,445 个词频和长度分组逐项核对数量。两版 12 次搜索的 Top-10 ID、顺序和 f32 得分位模式均与全量结果一致，逐条回填的正文 SHA-256 在两版间一致。

第 10 名得分位模式为 `0x40f7a929`，有 9 篇得分更高，3 篇同分。按[分组上界](docs/COW_MANIFEST_DESIGN.md#text-impacts)只需读取 7 组的 12 个 ID。每次新版搜索的 8 个 KPI 请求包含词数目录、词项目录、词头和 5 个合并后的 ID Range，合计 62,119 B。7 个入选页合计 249 B，未读取其余 3,438 组的 ID 页。另有 14 个根和其他元数据请求。新版冷、热搜索均未请求 KSEG，逻辑统计仍覆盖 100 段和全部 1,000 万行。

**代价和边界**　KPI 从 183,322,262 B 增至 194,662,520 B（+6.19%），为 86 个词发布分组。准备索引时首段抽样增加 31 个 Range 和 450,551 B，准备进程峰值从 122,796 KiB 变为 211,372 KiB。构建未注入延迟，基线复用上次发布记录，本次构建期间另有测试运行，不能据此比较构建速度。

冷搜和热搜中位耗时分别降低 99.22% 和 98.42%。正文回填仍访问 10 个段的 10 个正文帧，压缩正文合计 146,696 B，仍需 52 次 HTTP。冷、热回填中位耗时分别上升 41.85% 和 30.50%，三轮样本无法判断波动原因。包含回填的冷、热查询中位耗时分别降低 96.16% 和 93.08%。仅测了一个被索引的高频词，结果不外推到未收录词、较大 K、多词、带过滤查询和可见性有变化的快照。

<a id="slice-58"></a>

## 58. Slice 58　批量正文回填

**同根对照**　旧版为 [Slice 57](#slice-57) 的 `9210a16`，新版只改读取路径。两侧重测同一份第 12 根 `01MAKVCMANQS2PPA8MY5ET8Y13`、目录版本 8 和 194,662,520 B 的 KPI。沿用已核对输入摘要的 1,000 万条公开正文、100 个 KSEG、每段 10 万行。命中词 `new` 的文档频率为 101,853。两版使用同一份读取程序，无过滤、标准正文查询、权重 1、Top-10、`ValidityScope::All`、逻辑时刻 1,800,000,000,000 ms。无向量、用户 WAL 或 KRUN。

4 CPU、32 GiB、Rust dev、`experimental-routing` 和 `ft-tantivy`、Tokio 2 线程、`max_parallel_ranges=4`。本地 MinIO 代理对每个 HTTP 请求增加 20 ms。三轮顺序为旧新、新旧、旧新，每次均启动新进程并使用空查询缓存打开视图，冷搜及回填后在同一视图热搜及回填。未清空操作系统和 MinIO 缓存。

**结果**　箭头为旧版 → 新版。HTTP 请求数、实际响应体字节取三轮中位数。各轮先求阶段合计再计算分位数，P95 用最近秩，三轮时等于最大值。峰值为截至该阶段的 Rust 查询进程累计 VmHWM 三轮最大值，包含之前的阶段。

| 阶段 | HTTP | 下载 B | P50 ms | P95 ms | 峰值 KiB |
|---|---:|---:|---:|---:|---:|
| 打开视图 | 21 → 21 | 60,594 → 60,594 | 627.510 → 502.037 | 658.528 → 512.354 | 26,084 → 25,296 |
| 冷搜 | 22 → 20 | 131,406 → 128,862 | 527.154 → 413.328 | 898.125 → 414.946 | 28,288 → 27,656 |
| 冷回填 | 52 → 50 | 888,107 → 885,563 | 1,429.155 → 928.234 | 1,736.611 → 933.764 | 28,912 → 28,688 |
| 冷搜及回填 | 74 → 70 | 1,019,513 → 1,014,425 | 2,235.974 → 1,341.562 | 2,327.280 → 1,348.710 | 28,912 → 28,688 |
| 打开、冷搜及回填 | 95 → 91 | 1,080,107 → 1,075,019 | 2,829.032 → 1,843.599 | 2,863.484 → 1,861.063 | 28,912 → 28,688 |
| 热搜 | 22 → 20 | 131,406 → 128,862 | 685.266 → 433.624 | 806.906 → 511.928 | 29,112 → 28,944 |
| 热回填 | 52 → 50 | 888,107 → 885,563 | 1,401.258 → 667.706 | 1,679.437 → 681.268 | 29,268 → 29,028 |
| 热搜及回填 | 74 → 70 | 1,019,513 → 1,014,425 | 2,165.449 → 1,101.330 | 2,208.164 → 1,193.197 | 29,268 → 29,028 |

**归因**　每轮 10 条命中分散在 10 个物理段，主键页也不相邻。[分批调度](docs/COW_MANIFEST_DESIGN.md#batch-hydration)将回填 Range 峰值并发从 1 提升到 4。两版仍各取 28 个 KPI 区间（672,124 B）和 10 个 KSEG 正文帧（146,696 B）。按对象、区间及重复次数核对完全一致，没有为了减少等待而跨空隙多读。冷、热回填耗时中位数分别下降 35.05% 和 52.35%。

每次检索和回填都在开始与结束时各检查一次快照。迁移根的每次复核仍有两次独立 LIST，根 GET 从 3 次降到 2 次。单独回填减少 2 个 GET、2,544 B，检索加回填减少 4 个 GET、5,088 B。冷、热查询含回填的中位耗时分别下降 40.00% 和 49.14%。进程峰值减少 240 KiB，基本持平。打开视图的请求和字节没有变化，耗时也有波动。仅测一个词、每版三轮，不能把全部时间差归因于代码改动。

**核验**　6 个进程共 12 次检索与回填。全部排名、次序、候选数和 f32 分数位模式与上次原始语料的全量扫描一致。逐条检查正文长度、SHA-256、所在段及帧号。搜索未读取任何 KSEG。另用[相邻页回归测试](crates/kallima-core/src/routed/tests/upgrade.rs)覆盖一次 1,026 条有效记录的读取，3 个连续叶页、5 个连续投影和 5 个连续正文帧各合为 1 个 Range，加上目录和分支共 5 个。任一合并响应的最后一个子页损坏时整批失败，重试可恢复。

<a id="slice-59"></a>

## 59. Slice 59　KCOL 按页读取与全文构建

**同源压实**　以 `91a0e55` 为基线，设计提交 `57e7cb8` 未改程序。沿用[上次](#slice-58) 100 份各 10 万行的公开语料，正文共 1,170,329,989 B。原始输入来自 Multi-CPR、WikiSplit、WikiAuto、Multi-XScience、SciTLDR 和 Tatoeba。两侧各自在隔离前缀放入相同的代际记录和 9,800 个原始 WAL，每片 98 批，每批最多 1,024 行。逐对象核对输入，WAL 合计 608,169,420 B。无向量。主对照无旧段输入，使用常规引擎的压实入口。

**配置**　4 CPU、32 GiB，常规 Python SDK，Rust Release。保持原构建参数，每批 4 个进程，每进程 2 个 Tokio 线程、512 MiB 引擎预算、32 MiB/s 后台限速、4 个并行 Range、单线程 15 MiB 写入器、`tantivy-split-v2`、`bilingual-bigram-v1`。关闭自动压实。两侧均经本地 MinIO 代理，每次请求附加 20 ms。每片新进程、独立空缓存。未清空 MinIO 或系统页缓存。

**计时**　每版完整重建一轮，25 组，组内四片同时开始，组间交替先跑旧版和新版。压实墙钟为各组从最早进入到最晚退出 `compact(force_full=True)` 的时长之和，另列各进程累计时长。全文构建在两份独立构建副本中用相同的单调时钟包围 `build_streaming_with_tokenizer`，包含暂存 KCOL 读取、分词、Tantivy 建索引与 KSP2 打包，已计入压实。排除写入和复制 WAL、启动进程及读回校验。单进程峰值用 ru_maxrss，合计峰值按约 20 ms 间隔采样四个工作进程 RSS 求和，实测最大采样间隔为 587.2 和 272.8 ms，可能漏掉短峰并重复计入共享页，不含代理和 MinIO。

| 指标 | Slice-58 | Slice-59 | 变化 |
|---|---:|---:|---:|
| HTTP 请求 | 10,904 | 10,900 | -0.04% |
| 实际响应体 B | 613,640,266 | 613,640,266 | 相同 |
| SDK 计入的 GET 下载 B | 608,172,020 | 608,172,020 | 相同 |
| 上传请求体 B | 1,844,896,696 | 1,832,391,308 | -0.68% |
| 新段合计 B | 1,843,792,718 | 1,831,287,674 | -0.68% |
| 压实墙钟 s | 299.30 | 184.53 | -38.35% |
| 压实吞吐 行/s | 33,411 | 54,192 | +62.20% |
| 各分片压实累计 s | 1,157.62 | 715.37 | -38.20% |
| 其中全文构建累计 s | 788.98 | 345.08 | -56.26% |
| 单进程最大 RSS MiB | 175.82 | 186.45 | +6.04% |
| 四进程合计采样峰值 MiB | 669.84 | 700.90 | +4.64% |

**请求与分布**　旧版 9,900 GET、200 LIST、100 HEAD、504 PUT、200 POST。新版 9,900 GET、200 LIST、100 HEAD、500 PUT、200 POST。HEAD 包含新段发布前的存在性检查。下载统计包含 LIST 和分片上传回执，SDK 的 GET 字节单列。每片压实 P50 为 11.572 → 7.156 s，P95 为 12.591 → 7.646 s。全文构建 P50 为 7.910 → 3.427 s，P95 为 8.647 → 3.949 s。P95 取最近秩。共 100 片压实加快，100 片全文构建加快。

**为何少了 4 次请求**　每侧均读取 9,800 个 WAL 和 100 份代际记录，LIST 响应共 5,377,046 B，分片上传回执共 91,200 B。旧版第 92、93 片各打包了 54 个不在已提交段列表中的文件，合计 19,356,886 B。两个 KSEG 各需 6 个分片 PUT，新版各需 4 个，其他 98 片请求数相同。耗时收益主要来自本地计算。额外 PUT 取决于后台合并与文件清理时机，不能保证每轮都减少。

**峰值位置**　将每个进程的压实起止时间与代理首末请求对齐，按允许的时钟偏移区间核对。两版各 100 个进程的 RSS 采样峰值均在最后一次 GET 结束与发布前 HEAD 之间。这段本地处理累计耗时从 824.85 s 降到 381.78 s，其中全文构建减少 443.89 s。100 片中 99 片的进程最大 RSS 上升，最大值仍低于 187 MiB。此次从 WAL 直接建段，不涉及旧段页缓存。全文迭代器只保留一页，采样无法区分读者、分配器与 Tantivy 合并各自的峰值贡献。

**已存段归并**　另取前 8 个原始段，每两段一组，合计 80 万行。4 个进程分别把两个交错 ID 的旧段压成一个新段，无待处理 WAL。同参数各跑一次，单独核对全部输出行的 ID 与正文。该组覆盖属性统计和旧段正文读取，未与上表相加。

| 指标 | Slice-58 | Slice-59 | 变化 |
|---|---:|---:|---:|
| HTTP 请求 | 87 | 87 | 相同 |
| 实际响应体 B | 52,733,194 | 52,733,194 | 相同 |
| 压实墙钟 s | 37.08 | 9.99 | -73.06% |
| 各分片压实累计 s | 144.46 | 39.89 | -72.39% |
| 其中全文构建累计 s | 65.78 | 27.03 | -58.90% |
| 单进程最大 RSS MiB | 163.88 | 179.76 | +9.69% |
| 四进程合计采样峰值 MiB | 594.18 | 710.27 | +19.54% |

旧段每侧 32 次 GET（含 24 次 Range）、8 次 LIST、4 次 HEAD、35 次 PUT 和 8 次 POST。扣除全文构建后，压实剩余阶段累计从 78.68 s 降至 12.86 s，包含归并、段写出和网络等待。所有进程的采样峰值仍落在本地处理期间。四进程峰值增长大于主对照。将同一时刻的合计峰值除以各自采样峰值之和，比例从 91.8% 升至 98.9%，说明新版各进程更接近同时达到峰值。

**校验**　逐段核对原始段和两版结果的 KSG2 校验和、每行 ID、正文存在位、偏移与正文摘要。每版共 39,100 页，其中 39,100 个压缩页。按布局和[解码次数测试](crates/kallima-core/src/storage/kcol.rs)计算，全文阶段从 1,000 万次整页解码降至 39,100 次。原始与两套重建结果共 300 次独立重开，逐片核对行数、边界点读及 9 词 BM25 Top-10。每套 900 个查询，返回 ID、顺序与正文一致，最大分差 0。

**计时外流量**　两版各用 MinIO 内部复制 9,900 个对象准备 WAL 构建，另复制 8 个旧段准备归并。主对照逐页核验额外读取原始及两版的 300 个 KSEG 共 5,499,729,234 B 和 300 份清单。独立重开校验三套数据，SDK 合计 15,365 GET、3,900 LIST、GET 下载 3,344,214,618 B。以上均未计入压实。

**取舍**　[按页解码](docs/COW_MANIFEST_DESIGN.md#kcol-build)减少本地重复计算，保留 WAL、远端读取及原子发布协议。写入器供给速度变化时，Tantivy 内部合并时机可能改变，内存峰值和索引大小会波动。本次内部段数 198 → 196，新版未打包任何已淘汰组件。实测新段合计减少 12,505,044 B。若仅从旧版大小中扣除无效文件的内容，新版合计反而多 6,851,842 B（约 0.38%），不能据此推断索引会稳定缩小。重开核验时，两套重建结果的 GET 为 5,157 → 5,126 次，GET 字节为 1,112,191,871 → 1,117,194,734 B。这组流量受内部段布局影响，未参与计时。旧段乱序、读者被驱逐或超大页跨输出时仍可能再次解压。测试范围为正文主导的分片构建，未验证高维向量、大量 Mixed 属性、单个千万行大段或跨机吞吐。

<a id="slice-60"></a>

## 60. Slice 60　中英文分词与分版本读取

**主对照**　基线 `832ed9f`。中文对照 `bilingual-bigram-v1` 和 `bilingual-bigram-v2`，英文按 [Issue #2](https://github.com/SaintBacchus/Kallima/issues/2) 的 `en-stem-v1` 对照 `en-stem-v2`。表中箭头左为旧版，右为新版。测试常规 Python SDK 的 BM25 正文查询，不含向量或重排。中文连续双字词保留构词字，英文保留 not，英文词干版使用 Snowball。标准模式仍按 OR 匹配，要求词序请用短语模式。

**数据与标签**

- 中文采用[公开维基快照](https://github.com/watsonjiang/wikizh/tree/6927b32c145ab0289c59cb506bdd7f231f3cf724)，按种子 20261224 选取 99,000 篇，去除首行标题并去掉正文首尾空白，计 119,207,553 B。以 100 个已入库页面的原始标题查找对应页面 ID。另有 100 个未入库页面的标题，只报告非空返回率。原 Issue 没有提供 Cohere 切片、查询 ID 和中文相关性标注，不能把这组结果和原文的 86% 直接对比。
- [BEIR](https://github.com/beir-cellar/beir) 的 SciFact 和 FiQA 分别有 5,183 和 57,638 篇，按标题加正文建索引。压缩包 MD5 与官方记录一致。读取全部 test qrels，分别有 339 和 1,706 个相关对。
- [LoCoMo10](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376) 按 10 个独立空间加载 5,882 轮发言，拼接说话人和原文。去掉 4 个没有证据的提问，剩余 1,982 题。去重后 2,814 个证据对，保留 9 个无法定位的原始证据作为分母，其中 5 道题没有可命中的证据。

**检索质量**　各题按二值相关性计算后取宏平均。Recall 的分母为该题标注的相关文档数，Precision 固定除以 10。Hit 表示前 10 有至少一个标注结果，nDCG 按排名折损。LoCoMo 单列证据召回。未入库中文标题非空率为 97% → 97%。

| 语料 | 题数 | nDCG@10 | Recall@10 | Precision@10 | MRR@10 | Hit@10 |
|---|---:|---:|---:|---:|---:|---:|
| Wiki ZH | 100 | 0.9421 → 0.9461 | 0.9800 → 0.9800 | 0.0980 → 0.0980 | 0.9296 → 0.9352 | 0.9800 → 0.9800 |
| SciFact | 300 | 0.6746 → 0.6882 | 0.8024 → 0.8143 | 0.0880 → 0.0897 | 0.6407 → 0.6541 | 0.8233 → 0.8367 |
| FiQA | 648 | 0.2405 → 0.2522 | 0.3029 → 0.3126 | 0.0662 → 0.0693 | 0.2920 → 0.3117 | 0.4645 → 0.4892 |
| LoCoMo10 | 1982 | 0.4643 → 0.4796 | 0.6080 → 0.6225 | 0.0727 → 0.0745 | 0.4381 → 0.4546 | 0.6615 → 0.6766 |

**分词对照**　以下依次为双语 v1、双语 v2、英文词干 v2。第二列配置保留 not 且改变 CJK 边界，第三列配置在其基础上增加词干化。双语 v2 在 SciFact 和 FiQA 的 nDCG 略降，单独保留否定词没有带来全面改善。保留双语 v1 作为默认配置，两个新 ID 显式启用。中文标题中 3 题 nDCG 提升、2 题下降、95 题不变，召回持平。

| 语料 | nDCG@10 | Recall@10 |
|---|---:|---:|
| SciFact | 0.6686 → 0.6683 → 0.6882 | 0.7849 → 0.7849 → 0.8143 |
| FiQA | 0.2363 → 0.2361 → 0.2522 | 0.3050 → 0.3043 → 0.3126 |
| LoCoMo10 | 0.4430 → 0.4434 → 0.4796 | 0.5792 → 0.5794 → 0.6225 |

**对象与构建**　同机 4 CPU、32 GiB，Rust Release。每份语料按相同顺序最多 1,024 条一批，MinIO 内部复制相同的 generation 与 WAL 到独立前缀，核对 ETag 和长度。强制压实成单个 KSEG，采用 `tantivy-split-v2`、2 个 Tokio 线程、单线程 15 MiB 写入器、512 MiB 引擎预算、32 MiB/s 后台限速、Range 并发上限 4。停用自动压实。共检查 50 个 KSEG 的校验和、行数、Manifest、KSG2、KSP2 和分词标记，同一输入的压缩 KCOL 摘要一致。词典为全部 Tantivy `.term` 文件字节之和。内部段数受后台合并时机影响。

| 语料 | 词典 B | 全文索引 B | 段 B | 内部段数 |
|---|---:|---:|---:|---:|
| Wiki ZH | 32,777,453 → 37,437,618 | 112,844,540 → 147,382,417 | 167,593,612 → 202,131,489 | 13 → 10 |
| SciFact | 378,756 → 345,053 | 2,385,289 → 2,297,680 | 5,125,029 → 5,037,420 | 1 → 1 |
| FiQA | 1,564,838 → 1,055,852 | 14,871,872 → 14,035,212 | 33,448,770 → 32,612,108 | 3 → 1 |
| LoCoMo10 | 157,246 → 148,812 | 721,378 → 703,294 | 1,090,373 → 1,072,292 | 10 → 10 |

**完整查询序列**　每个版本和语料分片用新进程、空 SDK 缓存，按相同查询顺序强一致访问本地 MinIO，每次 HTTP 请求额外等待 20 ms。返回 Top-10 正文和属性，关闭访问计数。以下每题执行一次，包括首次打开，共 12,120 次查询（含两组英文辅助对照）。流量包含 LIST，Range 属于 GET。中文未入库标题接续已入库标题的缓存。准备、重建和校验阶段未计入。此阶段最多 6 个进程并行，仅对比检索结果和实际流量。

| 语料 | 请求 | 其中 Range | 响应体 B | 其中 GET 下载 B |
|---|---:|---:|---:|---:|
| Wiki ZH | 1,583 → 1,638 | 1,481 → 1,536 | 101,727,694 → 108,201,646 | 98,987,794 → 105,461,746 |
| SciFact | 374 → 374 | 72 → 72 | 4,923,189 → 4,841,318 | 4,067,889 → 3,986,018 |
| FiQA | 1,226 → 1,182 | 576 → 532 | 37,858,767 → 36,978,013 | 27,107,151 → 26,226,397 |
| LoCoMo10 | 2,045 → 2,045 | 43 → 43 | 3,928,743 → 3,929,233 | 1,047,413 → 1,047,903 |
| Wiki ZH held-out | 599 → 723 | 499 → 623 | 17,489,243 → 19,114,583 | 14,749,343 → 16,374,683 |

**独立冷、热查询**　固定各自输入顺序前 12 题，LoCoMo 每个空间前 2 题，两组中文标题各取前 12 题。每轮 68 个查询，三轮交替执行新旧版，每题每版独立进程、空缓存，随即同题热查。合计 816 次调用，逐次核对排名、分数和正文摘要。计时从调用 query 到返回字典，排除启动、打开客户端和退出。未清空 MinIO 或系统页缓存。均值按每次调用计算，P95 取最近秩。另用相同的 68 题各版各跑一轮冷、热查询，共 272 次，最多 5 对独立进程同时复核。峰值 RSS 取 Linux 工作进程 VmHWM 最大值，含 Python SDK，不含 MinIO、代理和构建进程。热查继承该进程先前达到的峰值。另测内存的原因是 ru_maxrss 可能带入父进程在 exec 之前的峰值。

| 语料与阶段 | 每版次数 | 平均请求 | 平均下载 B | P50 ms | P95 ms | 峰值 RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| Wiki ZH 冷 | 36 | 101.08 → 81.58 | 35,377,439 → 39,803,568 | 2,540.03 → 2,110.07 | 3,967.38 → 3,547.71 | 105.01 → 108.82 |
| Wiki ZH 同题热 | 36 | 1.00 → 1.00 | 27,399 → 27,399 | 35.01 → 33.91 | 81.63 → 99.64 | 107.34 → 111.04 |
| SciFact 冷 | 36 | 18.75 → 19.42 | 1,610,968 → 1,555,719 | 287.84 → 303.84 | 456.37 → 619.34 | 41.46 → 41.95 |
| SciFact 同题热 | 36 | 1.00 → 1.00 | 2,851 → 2,851 | 28.52 → 28.20 | 37.90 → 73.33 | 42.03 → 42.69 |
| FiQA 冷 | 36 | 46.83 → 34.42 | 3,462,474 → 2,544,187 | 659.81 → 559.94 | 951.60 → 912.72 | 51.88 → 49.39 |
| FiQA 同题热 | 36 | 1.00 → 1.00 | 16,592 → 16,592 | 28.82 → 29.03 | 72.03 → 45.82 | 52.81 → 51.02 |
| LoCoMo10 冷 | 60 | 7.00 → 7.00 | 101,280 → 102,148 | 140.47 → 138.99 | 223.32 → 209.93 | 37.56 → 37.27 |
| LoCoMo10 同题热 | 60 | 1.00 → 1.00 | 1,454 → 1,454 | 23.55 → 23.46 | 29.78 → 28.70 | 38.04 → 37.75 |
| Wiki ZH held-out 冷 | 36 | 100.67 → 81.58 | 35,481,145 → 39,962,954 | 2,492.58 → 2,036.87 | 4,379.62 → 3,812.06 | 105.41 → 109.08 |
| Wiki ZH held-out 同题热 | 36 | 1.00 → 1.00 | 27,399 → 27,399 | 35.67 → 33.42 | 92.78 → 171.37 | 107.77 → 111.32 |

**取舍**　本次 Wiki ZH 的词典增加 14.2%，已入库标题冷查的平均请求减少 19.3%，但平均下载增加 12.5%，同题热查的 P95 也上升。SciFact 的冷查 P50 上升 5.6%。FiQA 的冷查 P50 下降 15.1%，内部段由 3 个变成 1 个。不同查询的缓存收益、返回正文大小和内部段数存在差异。结果只覆盖本次固定语料与查询，不能推断其他语言的收益。迁移与回退见[分词版本说明](README.md#tokenizer-versions)。

<a id="slice-61"></a>

## 61. Slice 61　懒加载向量精排行缓存

基线 `3a6ded1` → 开启常规查询的精排行复用。前后使用相同的只读段、相同 100 条未入库查询与 f32 余弦穷举对照。1024 维来自 [MariaDB 的芬兰历史英文维基文章](https://github.com/MariaDB/mariadb-vector-wikipedia-rag/releases/tag/data-v2)，BGE-M3 原始向量 5,254 条，取前 100 条查询，其余 5,154 行入库，72 个分区。1536 维来自 [OpenAI Cookbook 的 2022 冬奥维基段落](https://github.com/openai/openai-cookbook/blob/fa926368ca71d2ffc725dded5414d11a18f8e73a/examples/Embedding_Wikipedia_articles_for_search.ipynb)，text-embedding-3-small 向量 2,052 条，同法留出 100 条，1,952 行入库，44 个分区。此处验证缓存，不能外推到 99,000 条 DBpedia 的探测召回。

**方法**　同机 4 CPU、32 GiB，Python SDK Release，本地 MinIO 每次 HTTP 附加 20 ms。1 个 KSG2 段，`ivf-rabitq-v1`，Top-10 向量检索，精确重排，强一致，返回正文和属性，开启 profile，关闭访问计数。2 个 Tokio 线程，512 MiB 引擎预算，最大 4 个并发 Range。主对照均配置 64 MiB 块缓存。每个版本每题启动独立进程，空 SDK 与磁盘缓存，连续测首次、立即重查及下一题，末题回到首题。新旧依次交替，最多 2 对实验同时执行。MinIO 及操作系统页缓存未清空。计时含查询到结果字典转换，不含进程启动和打开客户端。下载统计包含 LIST 返回体，按调用取均值。峰值内存取查询进程 VmHWM 最大值，后续查询继承此前峰值。

| 维度与阶段 | 请求 | 下载 B | P50 ms | P95 ms | 峰值 RSS MiB | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 1024 冷 | 49.26 → 49.26 | 4,092,625 → 4,092,625 | 487.93 → 485.40 | 667.72 → 633.57 | 55.04 → 52.75 | 0.9940 → 0.9940 |
| 1024 同题 | 27.78 → 1.00 | 138,107 → 6,789 | 199.29 → 36.43 | 247.36 → 57.27 | 64.84 → 62.52 | 0.9940 → 0.9940 |
| 1024 换题 | 34.99 → 28.39 | 1,650,367 → 1,614,199 | 283.82 → 262.12 | 414.74 → 363.80 | 70.55 → 67.85 | 0.9940 → 0.9940 |
| 1536 冷 | 39.54 → 39.54 | 1,606,462 → 1,606,462 | 375.33 → 371.21 | 518.27 → 518.90 | 39.36 → 39.45 | 0.9950 → 0.9950 |
| 1536 同题 | 19.03 → 1.00 | 197,039 → 3,319 | 137.33 → 25.27 | 206.82 → 34.74 | 40.11 → 39.83 | 0.9950 → 0.9950 |
| 1536 换题 | 22.83 → 17.15 | 457,370 → 370,433 | 175.97 → 139.97 | 254.77 → 256.09 | 40.18 → 39.96 | 0.9950 → 0.9950 |

**远程读取**　每题精排仍用当前查询重新计算分数。分区范围和无损向量行分别计量。段尾探测附带的字节归入段尾，精排行 GET 仅计实际发起的行读取。请求、字节和行数为每次调用均值。

| 维度与阶段 | 一致性请求 | 分区请求 | 分区 B | 精排行数 | 精排行 GET | 精排行 B | 精排 IO P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 冷 | 3.00 → 3.00 | 9.51 → 9.51 | 654,009 → 654,009 | 30.00 → 30.00 | 26.78 → 26.78 | 131,318 → 131,318 | 160.32 → 158.93 |
| 1024 同题 | 1.00 → 1.00 | 0.00 → 0.00 | 0 → 0 | 30.00 → 30.00 | 26.78 → 0.00 | 131,318 → 0 | 159.63 → 0.00 |
| 1024 换题 | 1.00 → 1.00 | 4.44 → 4.44 | 224,233 → 224,233 | 30.00 → 30.00 | 26.78 → 20.18 | 131,318 → 95,150 | 158.43 → 133.74 |
| 1536 冷 | 3.00 → 3.00 | 11.57 → 11.57 | 854,137 → 854,137 | 30.00 → 30.00 | 18.03 → 18.03 | 193,720 → 193,720 | 112.58 → 111.63 |
| 1536 同题 | 1.00 → 1.00 | 0.00 → 0.00 | 0 → 0 | 30.00 → 30.00 | 18.03 → 0.00 | 193,720 → 0 | 111.98 → 0.00 |
| 1536 换题 | 1.00 → 1.00 | 3.03 → 3.03 | 187,787 → 187,787 | 30.00 → 30.00 | 18.03 → 12.35 | 193,720 → 106,783 | 111.98 → 67.37 |

**容量对照**　禁用缓存和 64 KiB 驱逐分别复测前 10 题，列出同题重查。每轮逐题核对两版排序、ID、分数的 f32 位模式以及正文和属性摘要。另核对两版冷查实际精排区间。

| 维度 | 块缓存 | 每版次数 | 精排行 GET | 精排行 B | 零精排 GET 的题数 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | 0 | 10 | 26.80 → 26.80 | 131,891 → 131,891 | 0 → 0 | 0.9900 → 0.9900 |
| 1024 | 64 KiB | 10 | 26.80 → 26.80 | 131,891 → 131,891 | 0 → 0 | 0.9900 → 0.9900 |
| 1024 | 64 MiB | 100 | 26.78 → 0.00 | 131,318 → 0 | 0 → 100 | 0.9940 → 0.9940 |
| 1536 | 0 | 10 | 16.10 → 16.10 | 189,850 → 189,850 | 0 → 0 | 1.0000 → 1.0000 |
| 1536 | 64 KiB | 10 | 16.10 → 16.10 | 189,850 → 189,850 | 0 → 0 | 1.0000 → 1.0000 |
| 1536 | 64 MiB | 100 | 18.03 → 0.00 | 193,720 → 0 | 0 → 100 | 0.9950 → 0.9950 |

缓存键取不可变物理对象和绝对字节范围，复用命中行，缺失行沿用原有 Range 合并。禁用或不足 64 维时跳过行缓存。现有 KDVC 格式没有逐行校验和，读取时检查边界、长度及向量有限性。并发冷读取仍可能重复发出请求。

**结论**　两组共 200 次同题重查没有精排行 GET。每次仍需 1 个强一致性 LIST。同题重查 P50 分别下降 81.7% 和 81.6%。换题 P50 分别下降 7.6% 和 20.5%，1536 维换题 P95 从 254.77 ms 增至 256.09 ms。冷查并未减少请求，收益取决于精排候选的重叠程度和块缓存余量。此次压测只涵盖同机的两个真实小型语料库。

<a id="slice-62"></a>

## 62. Slice 62　向量扫描、候选选择和精排边界

基线 `4dfd9ce` → 行号可见性检查与候选前缀选择。在[上次两组只读数据](#slice-61)的同一对象上，复用查询顺序、f32 穷举结果和 20 ms 本地 MinIO 代理。4 CPU、32 GiB，Python SDK Release，2 个 Tokio 线程、4 个并发 Range、引擎预算 512 MiB、Top-10、候选预算 64、余弦距离，返回正文和属性，开启 profile，关闭访问计数。内存组 64 MiB 块缓存，本地文件组禁用块缓存，操作系统可能命中页缓存。

**执行顺序**　每个维度、模式、版本各用独立进程和空缓存。首次调用用强一致性，后续使用 30 分钟最终一致性窗口，测试期间索引只读。依序查询 100 题，再预热 2 轮，正式计时 20 轮，每轮按种子 62001 加维度的伪随机序列洗牌。新旧轮换先后顺序，同一时刻只有一侧执行。首组每格每版 2,000 次热查。耗时包括 SDK 查询至返回结果字典，CPU 使用进程时钟，RSS 取工作进程 VmHWM。两版均在未添加诊断计时的发布构建上验收。

| 维度与场景 | P50 µs | P95 µs | 平均 CPU µs | 峰值 RSS MiB | Recall@10 |
|---|---:|---:|---:|---:|---:|
| 1024 内存近似 | 9,757.09 → 9,361.03 | 14,276.57 → 14,149.35 | 10,478.34 → 9,985.78 | 88.64 → 89.84 | 0.976 |
| 1024 本地文件近似 | 11,185.46 → 9,976.67 | 16,437.96 → 13,593.30 | 11,837.04 → 10,400.52 | 83.73 → 83.28 | 0.976 |
| 1024 内存精排 | 10,063.27 → 9,557.48 | 13,459.05 → 13,668.89 | 10,553.54 → 10,174.75 | 93.37 → 93.16 | 0.994 |
| 1536 内存近似 | 2,343.40 → 2,321.68 | 3,510.12 → 3,634.03 | 2,340.30 → 2,379.07 | 47.61 → 47.49 | 0.983 |
| 1536 本地文件近似 | 2,818.95 → 2,578.94 | 4,229.59 → 4,118.49 | 2,898.65 → 2,725.92 | 46.73 → 47.80 | 0.983 |
| 1536 内存精排 | 2,451.20 → 2,362.19 | 3,703.50 → 3,662.73 | 2,478.20 → 2,552.85 | 52.95 → 52.87 | 0.995 |

**流量与候选**　逐次核对 ID、顺序、两种分数的 f32 位模式、正文和属性摘要，核对探测数、扫描候选数和精排行数。两版一致的指标只列一次。填充为最初 100 题的合计，统计所有 HTTP 响应体。缓存命中要求 SDK 和代理均无 HTTP。探测、候选和精排行数是每次调用均值。

| 维度与场景 | 探测 | 扫描候选 | 精排行 | 填充请求 | 填充 B | 热查请求 | 热查 B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 内存近似 | 14 | 1144.38 | 0 | 75 | 9367531 | 0 | 0 |
| 1024 本地文件近似 | 14 | 1144.38 | 0 | 75 | 9367531 | 0 | 0 |
| 1024 内存精排 | 14 | 1144.38 | 30 | 701 | 12152811 | 0 | 0 |
| 1536 内存近似 | 15 | 709 | 0 | 53 | 3018874 | 0 | 0 |
| 1536 本地文件近似 | 15 | 709 | 0 | 53 | 3018874 | 0 | 0 |
| 1536 内存精排 | 15 | 709 | 30 | 673 | 8198266 | 0 | 0 |

**诊断构建**　在两版源码副本加上同一套计时点，完整重跑相同序列，逐题对照未插桩版本。表内为各阶段单次墙钟耗时的 P50。内存命中包括键构造，本地文件命中包括读文件和内存包装，扫描包括候选过滤，排序包括部分选择与前缀排序，精排包括下界裁剪、读取、评分与组装。这些分位数不能相加还原端到端 P50。

| 维度与场景 | 内存命中 µs | 本地文件 µs | 扫描 µs | 排序 µs | 精排 µs |
|---|---:|---:|---:|---:|---:|
| 1024 内存近似 | 12.97 → 13.72 | 0.00 → 0.00 | 345.49 → 72.31 | 34.08 → 6.31 | 0.00 → 0.00 |
| 1024 本地文件近似 | 0.00 → 0.00 | 205.22 → 208.93 | 349.45 → 55.10 | 34.62 → 6.72 | 0.00 → 0.00 |
| 1024 内存精排 | 17.31 → 17.06 | 0.00 → 0.00 | 397.89 → 71.13 | 34.28 → 34.54 | 78.31 → 65.09 |
| 1536 内存近似 | 9.25 → 9.09 | 0.00 → 0.00 | 142.02 → 67.32 | 21.05 → 4.45 | 0.00 → 0.00 |
| 1536 本地文件近似 | 0.00 → 0.00 | 159.53 → 161.74 | 128.03 → 59.77 | 20.66 → 4.46 | 0.00 → 0.00 |
| 1536 内存精排 | 11.16 → 11.43 | 0.00 → 0.00 | 134.96 → 64.94 | 20.85 → 20.87 | 57.49 → 49.13 |

**追加验证**　首组 1536 维内存近似的平均 CPU 时间增加 1.7%，未通过首轮准入。该组扫描均值从 139 µs 降至 80 µs，正文回填从 1,878 µs 升至 1,962 µs。保留全部记录，固定相同 SDK、索引、参数、预热、顺序与 20 轮安排，仅对两组内存近似各追加 2 次独立进程复测。合计使用每版每维全部 6,000 次热查，以总 CPU 时间和合并后的单次 P50 判断。胜出轮数为新版在每轮 100 题中 P50 更低或 CPU 合计更低的轮数。

| 维度 | 批次 | 每版样本 | P50 µs | P95 µs | 平均 CPU µs | P50 胜出轮数 | CPU 胜出轮数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 2000 | 9,757.09 → 9,361.03 | 14,276.57 → 14,149.35 | 10,478.34 → 9,985.78 | 18 | 13 |
| 1536 | 1 | 2000 | 2,343.40 → 2,321.68 | 3,510.12 → 3,634.03 | 2,340.30 → 2,379.07 | 11 | 14 |
| 1024 | 2 | 2000 | 9,661.48 → 9,244.46 | 12,644.73 → 12,213.70 | 9,913.40 → 9,620.93 | 19 | 16 |
| 1536 | 2 | 2000 | 2,416.55 → 2,346.55 | 3,826.04 → 3,481.38 | 2,484.28 → 2,353.84 | 16 | 15 |
| 1024 | 3 | 2000 | 9,570.05 → 9,077.50 | 13,249.89 → 12,179.85 | 10,048.64 → 9,336.56 | 20 | 18 |
| 1536 | 3 | 2000 | 2,401.44 → 2,291.99 | 3,676.01 → 3,584.59 | 2,396.98 → 2,298.47 | 17 | 18 |
| 1024 | 合计 | 6000 | 9,666.08 → 9,216.42 | 13,227.73 → 12,687.27 | 10,146.79 → 9,647.75 | 57 | 47 |
| 1536 | 合计 | 6000 | 2,382.95 → 2,320.72 | 3,666.86 → 3,569.71 | 2,407.19 → 2,343.79 | 44 | 47 |

**结论**　合并三组后，1024 维的平均 CPU 时间下降 4.9%，单次 P50 下降 4.7%。1536 维分别下降 2.6% 和 2.6%。保持相同的工作量和远端流量，收益主要在扫描和候选选择。正文回填仍占用大部分端到端时间。1536 维精排对照的 P50 下降，平均 CPU 时间增加约 3.0%，不能据此推断所有向量场景的 CPU 都有改善。此次结论只覆盖这两个语料与 14、15 个探测分区，不代表 315 分区的召回率。

<a id="slice-63a"></a>

## 63A. Slice-63A　高维向量召回损失归因

**范围**　这一项验证离线诊断工具。每个语料的原策略和候选参数共享同一份单段索引，没有调整生产默认值。基线 `a1d2d5e`，4 vCPU、32 GiB，Release，基准档位 full。使用 [Issue #2 原件](https://github.com/SaintBacchus/Kallima/issues/2#issuecomment-8033212372) 的 DBpedia 1536 维和中文维基 1024 维各 100,000 行。前 99,000 行入库，随后 100 行选参，最后 900 行独立验证。各组按可见集合分别做归一化 f32 穷举，同分按 ID 升序。

**复现**　每份数据取一份无删除的单段 Manifest 和对应的 KSG2。按原始顺序写入字符串 `_id`、原始 `emb`、由换行连接的 `title` 和 `text`，整数属性 `bucket = row_idx % 10` 和 `bucket100 = row_idx % 100`。一次压实 99,000 行，允许 2 GiB 逻辑输入。要求稠密、余弦、315 分区、4-bit KRBQ v1。下面命令需要 NumPy 和 PyArrow，输出目录须为新路径。

```bash
python3 scripts/krbq_recall_input.py --parquet "$PARQUET" --manifest "$MANIFEST" \
  --segment "$KSEG" --output "$INPUT"
python3 scripts/dev.py cargo run --release -p kallima-bench --example krbq_recall -- \
  "$INPUT" > grid.jsonl
# 冻结主查询集参数后才运行独立验证
python3 scripts/dev.py cargo run --release -p kallima-bench --example krbq_recall -- \
  "$INPUT" --holdout --probes 44,52 --floors 64 > held.jsonl
```

**读数**　输出每行对应一题的一组参数。按 `visible`、`policy`、`probes`、`floor` 分组。每题用 `truth` 分别与 `approx`、`exact` 取交集，以组内命中总数除以（题数 × 10）得到 Recall@10。真值对应的分区顺位 `leaf_rank` 和近似排名 `approx_rank` 从 1 开始，未扫描的近似排名为空。按 `stage` 统计首次淘汰原因，依次为未选中的分区 `partition`、预算用尽后未访问的候选 `cap`、已访问但未通过误差界的候选 `bound`、已精排但未进入 Top-10 的候选 `final`，其余为 `hit`。精排时上限 64 作用于通过保底或界限检查的行。近似排序不在前 10 的真值仍可被精排找回。工具仅回放单次追加可覆盖的样本，遇到需要继续补探的查询会报错。

**DBpedia 无过滤**　精排保底固定 30 行。主查询集按探测数从小到大扫描 29、36、44、52、60、72、88，选取首个精排 Recall@10 至少 0.95 的档位。在 29、44、52 上做独立验证。下表的遗漏数以 1,000 和 9,000 个真值为分母。

| 探测分区 | 主集近似 | 主集精排 | 主集分区遗漏 | 验证集近似 | 验证集精排 | 验证集分区遗漏 |
|---:|---:|---:|---:|---:|---:|---:|
| 29 | 0.892 | 0.914 | 86 | 0.9069 | 0.9276 | 652 |
| 44 | 0.918 | 0.942 | 58 | 0.9284 | 0.9524 | 428 |
| 52 | 0.934 | 0.960 | 40 | 0.9356 | 0.9608 | 353 |

表内精排遗漏都来自未探测的分区。保底调至 64 行没有额外找回真值。52 相对 29 在独立集多命中 299 个真值，219 题改善，681 题持平。1024 维无过滤维持 29，主集和独立集精排召回分别为 0.964 和 0.977。

**过滤**　20% 可见使用 `bucket IN [0,1]`，1% 使用 `bucket100 = 0`。首轮至少 64 个候选时将追加量减少五分之一（向下取整），对应 58 → 53、145 → 122 个分区。独立集上，中文维基精排召回分别从 0.9863 降到 0.9847、从 0.9950 降到 0.9917，DBpedia 从 0.9539 降到 0.9489、从 0.9788 降到 0.9672。维持原过滤策略。

**远程复核**　本地 MinIO 使用内存盘，每个 HTTP 请求附加 20 ms。独立实验 SDK 记录精排选择，按组控制无过滤探测数。每次强一致查询使用独立进程和空 SDK 缓存，保留操作系统页缓存。最多并行 8 个客户端，每次查询最多并发 4 个 Range。两套数据各 100 题，18 组共 1,800 次冷查，结果顺序、候选计数、分区数和实际精排槽位均与离线回放一致。下表只列 DBpedia 无过滤精排。请求数和下载量按每题均值，响应体含 LIST。耗时含正文和属性回填与 Python 结果转换，不含进程启动和开库。峰值为单次工作进程最高 RSS。

| 分区 | HTTP 请求 | 下载 MiB | P50 ms | P95 ms | 峰值 MiB |
|---:|---:|---:|---:|---:|---:|
| 29 | 73.98 | 15.02 | 796.77 | 1058.67 | 85.13 |
| 44 | 85.97 | 20.63 | 896.94 | 1129.47 | 98.49 |
| 52 | 91.60 | 23.47 | 939.82 | 1210.17 | 104.14 |

52 个分区在两组查询上达到召回目标，代价是相对 29 个分区增加 56.3% 下载量和 18.0% 的 P50。这个档位只作为后续自适应探测的参照。

<a id="slice-63b"></a>

## 63B. Slice-63B　高维向量自适应探测

**方法**　基线 `f7917a8`。使用 [Slice-63A](#slice-63a) 相同的两份原件、行序、过滤条件和逐题 f32 穷举真值。每份数据以 99,000 行建 315 分区单段，余弦 4-bit KRBQ v1，Top-10。保持精排保底 30 行、上限 64 行。设置顶层 `adaptive_ivf_probes = true` 或 Python `kallima.open(..., adaptive_ivf_probes=True)` 试用[按质心分差选择分区](docs/COW_MANIFEST_DESIGN.md#adaptive-ivf)。默认关闭，已有索引可直接使用。

**选参和验证**　第一版以第一名与第 29 名的点积差是否小于 0.16 在 52 和 29 之间选择。主集精排召回 0.9530，原 900 题仅 0.9483，未达标。第二版只用原 100 题选参，要求保留固定 52 的全部主集精排命中，再最小化分区字节数。对照排名 1、2、3、5、10，分差从 0.01 到 0.79，步长 0.01。选出第二名与边界分差至少 0.20 时停止增加分区的规则。原 900 题已在第一版评估中使用。冻结新参数后，另以 DBpedia 第 1,000 至 99,999 行重建同规模索引，用第 0 至 999 行一次性确认，行号从 0 开始。确认集是同源数据上的新切分。

| DBpedia 无过滤 | 原 29 精排 | 固定 52 精排 | 自适应精排 | 自适应近似 | 平均探测分区 |
|---|---:|---:|---:|---:|---:|
| 主集 100 题 | 0.9140 | 0.9600 | 0.9600 | 0.9340 | 48.63 |
| 原验证集 900 题 | 0.9276 | 0.9608 | 0.9589 | 0.9341 | 47.25 |
| 重建确认集 1,000 题 | 0.9276 | 0.9639 | 0.9631 | 0.9372 | 47.92 |

与原策略相比，三组精排分别多命中 46、282、355 个真值。相对固定 52，原验证集少命中 17 个，重建确认集少命中 8 个。中文维基 1024 维无过滤精排维持 0.9640 和 0.9770。两套语料可见比例 20% 和 1% 时，探测仍为 58 和 145，各题返回顺序、候选数和精排选择保持一致。

**远程实测**　4 vCPU、32 GiB，Release，full。本机内存盘 MinIO，每次 HTTP 请求附加 20 ms。独立实验 SDK 用于控制固定 52 组和记录精排槽位。每题独立进程和空 SDK 缓存，保留操作系统页缓存。最多 8 个并行客户端，每查询最多 4 路 Range。轮换策略顺序，两份原始主集各 100 题，含近似、精排和过滤对照，共 2,800 次冷查。实际分区数、候选数、精排槽位和返回顺序均与回放一致，HTTP 事件与 SDK 计数相符。另用 mmap Reader 在两份主集上核对无过滤原策略与自适应近似结果，400 次的候选数和 Top-10 顺序一致。未应用实验补丁的 Python 安装包使用本地存储，两份主集各以两种策略分别执行近似和精排，800 次实测分区数与 Top-10 顺序也与回放一致。下表为 DBpedia 无过滤精排，请求和下载按题均值，含 LIST 响应体。强一致耗时含正文、属性回填和 Python 转换，排除进程启动和开库。RSS 为工作进程峰值。

| 策略 | HTTP 请求 | 下载 MiB | 平均 ms | P50 ms | P95 ms | 峰值 RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| 原 29 | 73.98 | 15.02 | 868.78 | 831.32 | 1153.73 | 85.06 |
| 固定 52 | 91.60 | 23.47 | 1014.01 | 964.10 | 1266.83 | 105.90 |
| 自适应 | 88.97 | 22.20 | 996.85 | 958.61 | 1256.50 | 104.52 |

主集 6 题维持 29，17 题在 30 到 51 之间，77 题达到 52。自适应相对固定 52 少 2.87% 请求和 5.39% 下载，平均耗时低 1.69%。相对原 29 多 20.26% 请求和 47.85% 下载，平均耗时高 14.74%。本次延迟差异受并发调度影响。成本仍接近固定 52，适合优先提高召回的场景。

**离线复现**　按 Slice-63A 准备输入目录。以下两次运行分别覆盖原 100 题和其后 900 题。取 `floor=30`，按 `visible`、`policy` 分组，自适应组另输出 `second_score` 和 `boundary_scores`。

```bash
python3 scripts/dev.py cargo run --release -p kallima-bench --example krbq_recall -- \
  "$INPUT" --adaptive --probes 52 --floors 64 > grid.jsonl
python3 scripts/dev.py cargo run --release -p kallima-bench --example krbq_recall -- \
  "$INPUT" --adaptive --probes 52 --floors 64 --holdout > held.jsonl
```

<a id="slice-63c"></a>

## 63C. Slice-63C　过滤查询的分区读取

**方法**　基线 `6daf50c`。沿用 [Slice-63B](#slice-63b) 主查询集和参数，两版均开启 `adaptive_ivf_probes`。本轮重建后固定每份语料的同一个 99,000 行只读段，两个正式 Python 安装包交替先跑。4 vCPU、32 GiB，Release，full。内存盘 MinIO 每请求增加 20 ms，8 个工作进程，每查询最多 4 路 Range。每题每组用独立进程、空 SDK 缓存，保留系统页缓存，先冷后热各一次强一致精排。每份语料 100 题，100%、20%、1% 可见，前后两版共 2,400 次。

**1% 可见**　原行号对 100 取余为 0，仍探测 145 个分区。冷查平均 HTTP 请求和响应体字节含 LIST、位置表、精排和正文属性回填。耗时含 Python 结果转换，排除启动与开库。峰值为工作进程冷查最高 RSS。两版的精排 Recall@10、文档顺序、得分、结果哈希、实际探测分区数、候选数和精排行数逐题相同。

| 语料 | 版本 | Recall@10 | 请求 | 下载 MiB | 平均 ms | P50 ms | P95 ms | 峰值 RSS MiB | 同题热查均值 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DBpedia 1536 | 前 | 0.977 | 152.64 | 60.32 | 1552.68 | 1520.16 | 1827.44 | 169.54 | 57.96 |
| DBpedia 1536 | 后 | 0.977 | 132.79 | 55.47 | 1407.47 | 1369.31 | 1773.25 | 125.68 | 58.39 |
| 中文维基 1024 | 前 | 0.998 | 149.66 | 33.36 | 1442.61 | 1406.58 | 1738.77 | 117.82 | 68.03 |
| 中文维基 1024 | 后 | 0.998 | 128.41 | 31.31 | 1309.38 | 1287.31 | 1571.88 | 96.49 | 60.57 |

每份语料的 100 题均减少请求和下载，分别有 73 和 74 题冷查更快。位置表新增一次 792,000 字节的 Range，跨轮合并和不可见尾块裁剪抵消这笔成本。所有组的强一致热查均保留 3 次 LIST、0 次 Range。测量的是相同掩码的重复查询，频繁切换过滤条件可能触发完整分区读取。

**对照**　两套语料的 20% 和无过滤组均未触发[低可见比例预取](docs/COW_MANIFEST_DESIGN.md#sparse-ivf)。请求和下载逐题不变。DBpedia 两组精排召回保持 0.949、0.960，中文维基保持 0.991、0.964。合并响应使用后及时释放，无过滤冷查的工作进程峰值分别从 104.28 降至 85.11 MiB、69.39 降至 64.77 MiB。本轮按实际响应体计量，各次重建的段元数据和正文压缩长度可能略有差异，只比较同轮前后两版。

<a id="slice-63d"></a>

## 63D. Slice-63D　冷启动元数据

**方法**　基线 `2a220bf`。沿用 [Slice-63C](#slice-63c) 的两份只读段、原始行序、过滤条件及对照协议。4 vCPU、32 GiB，Release，full。每个 MinIO 请求附加 20 ms，两版均使用固定 4 路 Range、8 个并行客户端。每个版本每题独立进程，空 SDK 缓存，保留系统页缓存。两个版本交替先跑，分别执行一次强一致冷查和一次同题热查，共 2,400 次。每组 100 题，前后各题的探测分区数、候选数、精排行数、返回顺序、文档内容和得分一致。

**元数据**　每个初始代有 197 个对象，包含 194 条 WAL。[有序 S3 的截断首页](docs/COW_MANIFEST_DESIGN.md#cold-query-metadata)已覆盖 125 条 WAL，续读余下 69 条。每次冷查从 5 次 LIST 降到 4 次，LIST 少 34,174 字节。段尾补读复用 4 KiB 探测中除 trailer 外的 4,072 字节。600 对冷查均少 38,246 字节，除段尾补读外每次的 Range 边界与响应体长度都与基线相同。在无过滤组，从查询开始到发出首个叶分区请求的平均时间，DBpedia 从 419.51 降至 281.09 ms，中文维基从 355.45 降至 262.00 ms。

下表数字按改动前 → 改动后排列。请求与响应体含 LIST。平均耗时含正文属性回填与 Python 转换，排除进程启动和开库。峰值取冷查进程最高 RSS。

| 维度 | 可见 | 精排 Recall@10 | 冷查请求 | 冷查 MiB | 冷查均值 ms | 冷查 P95 ms | 热查均值 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 1% | 0.977 | 132.79 → 131.79 | 55.47 → 55.44 | 1485.29 → 1391.16 | 1961.14 → 1928.27 | 58.67 → 65.34 | 124.48 → 123.95 |
| 1536 | 20% | 0.949 | 102.68 → 101.68 | 25.47 → 25.43 | 1183.03 → 1051.16 | 1625.66 → 1569.08 | 66.39 → 63.83 | 87.65 → 88.90 |
| 1536 | 100% | 0.96 | 88.97 → 87.97 | 22.06 → 22.02 | 1063.62 → 911.77 | 1583.27 → 1325.62 | 75.28 → 64.57 | 85.80 → 86.35 |
| 1024 | 1% | 0.998 | 128.41 → 127.41 | 31.31 → 31.27 | 1294.17 → 1204.68 | 1723.13 → 1612.05 | 60.85 → 56.91 | 93.98 → 96.14 |
| 1024 | 20% | 0.991 | 100.57 → 99.57 | 14.34 → 14.31 | 1049.98 → 963.85 | 1475.54 → 1366.54 | 75.51 → 70.05 | 72.16 → 73.12 |
| 1024 | 100% | 0.964 | 70.87 → 69.87 | 8.47 → 8.43 | 813.11 → 734.31 | 1222.34 → 1060.77 | 58.94 → 65.96 | 65.85 → 65.36 |

六组冷查均值和 P95 均下降。强一致热查仍为 3 次 LIST、0 次 Range。热查均值有升有降，DBpedia 的 1% 组和中文维基的无过滤组分别上升 6.67、7.02 ms。并行测试存在调度波动，不能据此推断热查有稳定收益。首页未覆盖 WAL、已换代、键顺序不可靠等情形不使用续读优化。

<a id="slice-63e"></a>

## 63E. Slice-63E　远程精排候选选择

**候选阶段**　[部分选择](docs/COW_MANIFEST_DESIGN.md#remote-rerank-selection)与基线 `29b6672` 的全排序使用相同的输入和比较器。两个版本的候选函数从实际源码提取，基线文件与 `2a220bf` 相同。使用同一 KSEG 生成的无过滤候选，逐题比对阈值的浮点位模式、有序的精排槽号及精确重算的 Top-10。每题每种预算先预热 2 对，再交替先后顺序计时 20 对，取单题中位数后按 100 题取平均。包括计算下界和选择，不计生成候选、输入复制、字符串、精确评分和网络。

| 维度 | 探测 | 平均候选 | 平均保留 | 原耗时 μs | 新耗时 μs | 加速倍数 |
|---|---|---:|---:|---:|---:|---:|
| 1536 | 固定 | 11,516 | 30 | 313.70 | 54.17 | 5.79 |
| 1536 | 自适应 | 18,619 | 30 | 616.49 | 88.04 | 7.00 |
| 1024 | 固定 | 12,652 | 30.14 | 345.67 | 59.20 | 5.84 |
| 1024 | 自适应 | 12,652 | 30.14 | 339.13 | 59.18 | 5.73 |

四组共计 8,000 对。每组 100 题的选择耗时中位数均下降。1024 维的两种预算均探测 29 个分区，计时差异体现重复测量波动。

**端到端**　沿用 [63D](#slice-63d) 的公开数据、99,000 行只读段和 100 题主集。4 vCPU、32 GiB，Release，full，8 个客户端，强一致，4 路 Range，开启自适应探测，本地 MinIO 每请求加 20 ms。每个版本每题用独立进程、空 SDK 缓存，系统页缓存保留，先冷后热。两版交替先跑共 2,400 次。每题结果与分数、探测分区数、精排行数、HTTP 方法、对象、区间和响应体字节逐一相同。下表为改动前 → 改动后。

| 维度 | 可见 | 精排 Recall@10 | 冷查请求 | 冷查 MiB | 冷查均值 ms | 冷查 P95 ms | 热查均值 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 1% | 0.977 | 131.79 → 131.79 | 55.44 → 55.44 | 1315.77 → 1324.36 | 1755.37 → 1753.66 | 59.47 → 67.12 | 124.52 → 124.98 |
| 1536 | 20% | 0.949 | 101.68 → 101.68 | 25.43 → 25.43 | 1032.29 → 1017.12 | 1425.48 → 1440.92 | 75.80 → 80.92 | 87.79 → 87.97 |
| 1536 | 100% | 0.96 | 87.97 → 87.97 | 22.02 → 22.02 | 907.81 → 884.71 | 1278.32 → 1218.93 | 77.50 → 67.03 | 87.81 → 87.33 |
| 1024 | 1% | 0.998 | 127.41 → 127.41 | 31.27 → 31.27 | 1129.80 → 1137.50 | 1276.19 → 1341.50 | 56.56 → 57.09 | 96.13 → 94.57 |
| 1024 | 20% | 0.991 | 99.57 → 99.57 | 14.31 → 14.31 | 906.30 → 913.85 | 1091.02 → 1093.79 | 60.18 → 60.89 | 73.46 → 72.28 |
| 1024 | 100% | 0.964 | 69.87 → 69.87 | 8.43 → 8.43 | 692.73 → 690.65 | 875.46 → 839.15 | 55.12 → 60.51 | 65.37 → 65.35 |

单次候选选择节省约 0.26–0.53 ms，远小于本轮一次网络请求的附加延迟。六组冷查均值三降三升，热查均值一降五升。端到端耗时受并发调度影响，不能用单步加速倍数推断整次查询的收益。

<a id="slice-63f"></a>

## 63F. Slice-63F　按已有元数据读取向量头

**协议**　基线 `d1b0798`，该版本仅更新背压测试，SDK 与 `b0cd5d3` 相同。[向量头首读](docs/COW_MANIFEST_DESIGN.md#vector-prefix-probe)和下方累计对照均沿用 [63C](#slice-63c) 的两份公开数据、99,000 行只读段和各 100 道未入库查询。4 vCPU、32 GiB、Release、full，开启自适应探测，强一致，Top-10 精排。内存盘 MinIO 每个 HTTP 请求附加 20 ms，8 个客户端，每题最多 4 路 Range。每版每条件独立进程，空 SDK 缓存，系统页缓存保留。同题先冷后热，两个版本交替先跑。每轮 2,400 次查询，均按同轮前后两版对照。下载含 LIST，耗时含正文属性回填和 Python 转换，排除启动及开库，峰值为冷查进程最高 RSS。

**向量头**　原来先取 524,288 字节，DBpedia 再补 797,532 字节，中文维基再补 152,412 字节。现在分别一次读 1,321,820 和 676,700 字节。600 对冷查均少 1 次 GET，逐题核对的下载字节、其余请求区间和热查流量相同。下表为改动前 → 改动后。

| 维度 | 可见 | 精排 Recall@10 | 冷查请求 | 冷查 MiB | 冷查均值 ms | 冷查 P95 ms | 热查均值 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 1% | 0.977 | 131.79 → 130.79 | 55.44 → 55.44 | 1409.26 → 1349.06 | 1857.59 → 1792.35 | 61.00 → 72.68 | 124.21 → 123.26 |
| 1536 | 20% | 0.949 | 101.68 → 100.68 | 25.43 → 25.43 | 1088.24 → 1063.61 | 1596.93 → 1580.60 | 61.31 → 64.65 | 88.79 → 89.97 |
| 1536 | 100% | 0.96 | 87.97 → 86.97 | 22.02 → 22.02 | 960.58 → 926.93 | 1462.14 → 1346.24 | 64.48 → 65.80 | 86.53 → 86.08 |
| 1024 | 1% | 0.998 | 127.41 → 126.41 | 31.27 → 31.27 | 1180.32 → 1147.86 | 1474.80 → 1459.53 | 60.20 → 64.04 | 95.51 → 95.08 |
| 1024 | 20% | 0.991 | 99.57 → 98.57 | 14.31 → 14.31 | 946.21 → 913.16 | 1176.33 → 1156.32 | 59.85 → 57.88 | 73.10 → 72.55 |
| 1024 | 100% | 0.964 | 69.87 → 68.87 | 8.43 → 8.43 | 719.72 → 707.93 | 955.56 → 963.50 | 55.51 → 55.18 | 65.21 → 65.90 |

六组冷查的均值下降 11.79–60.20 ms。P95 有五组下降，中文维基无过滤组上升 7.94 ms。四组热查均值上升，两组下降。向量头只在冷查读取。

### 63B 至 63F 同轮对照

单独运行 `6daf50c` 和本次版本。每题均核对候选数、分区数、精排行数、文档内容、顺序和分数。600 对冷查均减少请求与下载，热查均保留 3 次 LIST、0 次 Range。网络延迟可能被并发请求覆盖。

| 维度 | 可见 | 精排 Recall@10 | 冷查请求 | 冷查 MiB | 冷查均值 ms | 冷查 P95 ms | 热查均值 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 1% | 0.977 | 152.64 → 130.79 | 60.32 → 55.44 | 1598.23 → 1325.15 | 1970.24 → 1715.37 | 64.63 → 73.05 | 168.87 → 122.70 |
| 1536 | 20% | 0.949 | 102.68 → 100.68 | 25.47 → 25.43 | 1136.43 → 1009.20 | 1533.20 → 1379.97 | 59.82 → 65.91 | 96.91 → 90.55 |
| 1536 | 100% | 0.96 | 88.97 → 86.97 | 22.06 → 22.02 | 1058.19 → 870.55 | 1492.08 → 1208.78 | 62.82 → 67.46 | 104.08 → 85.75 |
| 1024 | 1% | 0.998 | 149.66 → 126.41 | 33.36 → 31.27 | 1449.85 → 1164.64 | 1728.05 → 1427.98 | 63.86 → 60.67 | 115.93 → 95.46 |
| 1024 | 20% | 0.991 | 100.57 → 98.57 | 14.34 → 14.31 | 1058.12 → 937.69 | 1368.53 → 1329.17 | 62.75 → 61.60 | 75.50 → 72.96 |
| 1024 | 100% | 0.964 | 70.87 → 68.87 | 8.47 → 8.43 | 831.44 → 705.03 | 1193.39 → 1026.14 | 58.26 → 62.69 | 69.11 → 65.51 |

冷查均值下降 11.2%–19.7%，六组 P95 和工作进程峰值 RSS 均下降。共 457 对冷查更快。热查均值四升两降，绝对变化为 −3.19 至 +8.42 ms。用中继时间戳计算首条 LIST 开始至最后一条 LIST 完成的区间，DBpedia 的 1% 和 20% 组均值分别增加 5.14、5.07 ms。强一致校验需要先读 WAL，再核对清单和代际。1% 组另有位置表规划与部分缓存检查成本。

**其余取舍**　从同一只读段取出原始 4-bit 分区，逐个以 Zstd 等级 1、3、9 压缩，解压后逐字节比对。DBpedia 分区合计节省 1.89%、1.92%、2.02%，中文维基节省 1.93%、1.97%、2.05%。此比例只涵盖叶分区。为此变更随机读取格式和解压路径的收益有限。跳过中间的不可见块还会拆分请求。越过现有探测策略直接丢弃分区无法保证召回。暂保留当前布局、探测预算及强一致刷新顺序。

无过滤组的 DBpedia 叶分区和精排分别为 41.62 和 27.05 次请求，中文维基为 25.51 和 24.69 次。对两套数据的 1% 和无过滤组按地址排序，叶分区内部和精排原始行内部均无重叠、无相邻区间。20% 组的叶分区平均还有 4.68 和 5.80 对相邻区间，分处不同探测轮，第二轮取决于第一轮的实际命中比例。预先读完整反向位置表需增加 792,000 字节。直接猜测第二轮可能多读不需要的分区。这里优先避免增加下载量。

<a id="slice-63g"></a>

## 63G. Slice-63G　重开后复用向量分区前缀

**协议**　基线 `9b71de2`，同 [Slice-63F](#slice-63f) 的两套 99,000 行公开索引、各 100 道主集查询和三种可见比例。4 vCPU、32 GiB、Release、full，本地内存盘 MinIO，每请求延迟 20 ms，8 个并行客户端、每题 4 路 Range。两版均强一致、自适应探测、Top-10 精排，交替先后。每版每题每个条件独立进程，首次使用空 SDK 缓存，随即同题热查，然后关闭 SDK，保留磁盘目录在同一进程重新开库，再查同一题两次。排除开库时间，保留系统页缓存。共 4,800 次。每对结果、分数、探测数、精排行数、HTTP 方法、对象、区间和下载量一致。

**1% 可见**　下表为旧版 → 新版，相同数值只列一次。请求、HTTP 响应体、进程读取量和总耗时列为平均值。两次进程采样取 Linux `/proc/self/io` 的 `rchar` 差值，包含页缓存命中与少量计数读取，不能据此推断物理磁盘流量。分区耗时取 `vec_part_io_us` 的中位数，计入查缓存和规划。峰值是工作进程截至该阶段的最高 RSS，包含此前各阶段。

| 维度 | 阶段 | 请求 | HTTP 字节 | 进程读取字节 | 分区 P50 ms | 平均 ms | 总 P50 ms | 峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 空缓存 | 130.79 | 58,128,189 | 1,332,464 | 661.310 → 679.574 | 1,360.76 → 1,358.72 | 1,331.62 → 1,334.48 | 125.71 → 125.87 |
| 1536 | 立即热查 | 3.00 | 2,231 | 107 | 0.462 → 0.243 | 62.93 → 68.92 | 57.15 → 55.24 | 126.09 → 126.24 |
| 1536 | 重开首查 | 35.87 | 260,539 | 57,737,159 | 30.816 → 32.091 | 431.42 → 425.16 | 377.05 → 381.10 | 126.18 → 126.91 |
| 1536 | 重开复查 | 3.00 | 2,231 | 22,044,934 → 108 | 12.418 → 0.238 | 74.85 → 72.57 | 66.80 → 56.46 | 127.07 → 126.93 |
| 1024 | 空缓存 | 126.41 | 32,787,600 | 687,350 | 578.543 → 576.083 | 1,177.00 → 1,169.96 | 1,117.14 → 1,093.14 | 95.17 → 95.59 |
| 1024 | 立即热查 | 3.00 | 2,230 | 107 | 0.418 → 0.232 | 65.91 → 58.35 | 56.38 → 55.37 | 95.74 → 96.16 |
| 1024 | 重开首查 | 36.00 | 198,792 | 32,633,742 | 16.784 → 16.605 | 373.95 → 381.08 | 357.59 → 356.62 | 96.78 → 98.00 |
| 1024 | 重开复查 | 3.00 | 2,230 | 11,726,120 → 108 | 6.764 → 0.218 | 71.47 → 67.00 | 61.53 → 55.63 | 97.66 → 98.02 |

重开首查仍需读取磁盘缓存。精排原始向量行仅放在进程块缓存，因而重开首查仍可能产生 Range。重开复查从[已有内存缓存](docs/COW_MANIFEST_DESIGN.md#partition-prefix-admission)取回可用前缀。两套数据各 100 道题的进程读取量都下降。内存缓存仍按原上限淘汰，放入前缀可能挤出其他块。本轮未覆盖容量不足、频繁重开或换题场景的命中率。

**常规对照**　空缓存及首次同题热查，含 20% 和无过滤组。峰值只计空缓存阶段。热查为 3 次 LIST、0 次 Range。

| 维度 | 可见 | 精排 Recall@10 | 冷查请求 | 冷查 MiB | 冷查均值 ms | 冷查 P95 ms | 热查均值 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 1% | 0.977 | 130.79 → 130.79 | 55.44 → 55.44 | 1360.76 → 1358.72 | 1719.83 → 1721.38 | 62.93 → 68.92 | 125.71 → 125.87 |
| 1536 | 20% | 0.949 | 100.68 → 100.68 | 25.43 → 25.43 | 1030.77 → 1024.15 | 1427.56 → 1385.86 | 73.00 → 77.58 | 89.29 → 88.32 |
| 1536 | 100% | 0.96 | 86.97 → 86.97 | 22.02 → 22.02 | 934.09 → 913.03 | 1317.88 → 1274.24 | 61.02 → 71.80 | 86.65 → 85.04 |
| 1024 | 1% | 0.998 | 126.41 → 126.41 | 31.27 → 31.27 | 1177.00 → 1169.96 | 1494.11 → 1504.18 | 65.91 → 58.35 | 95.17 → 95.59 |
| 1024 | 20% | 0.991 | 98.57 → 98.57 | 14.31 → 14.31 | 923.74 → 906.43 | 1199.63 → 1149.84 | 66.14 → 66.61 | 73.20 → 72.73 |
| 1024 | 100% | 0.964 | 68.87 → 68.87 | 8.43 → 8.43 | 672.31 → 688.26 | 858.16 → 952.50 | 64.18 → 62.59 | 65.17 → 66.05 |

两组重开复查的进程读取量平均减少 21.02 和 11.18 MiB，读取调用平均从 72.61 和 69.77 降为 2。复查峰值分别变化 −0.14 和 +0.36 MiB。额外开销集中在重开首查，中文维基该阶段耗时均值增加 7.13 ms，峰值增加 1.22 MiB。

没有触发前缀路径的 20% 和无过滤组也存在调度波动。中文维基无过滤冷查 P95 增加 94.34 ms，DBpedia 无过滤立即热查均值增加 10.78 ms。本项只确认 1% 组重开后复查的本地读取量和分区耗时有改善。

<a id="slice-64"></a>

## 64. Slice 64　按延迟和字节预算调度 Range

后续 [Slice-86](docs/REMOTE_RESULTS.md#slice-86) 在相同 4 路上限下对照固定及自适应策略，记录突发延迟、共享前台槽位、限流恢复和在途字节。下表保留 Slice-64 原有设置。

**对照**　沿用 [Slice 61](#slice-61) 的两套只读索引。以 `4118bbc` 为代码基线，在同一份新版 Python Release SDK 上依次对照 **固定 4 / 固定 8 / 固定 16 / 自适应上限 16**。四组按平衡顺序轮换。默认保持固定 4。自适应组另允许独立的 KRBQ 粗索引头与段元数据并行读取。各组均关闭额外正文间隙下载，避免合并策略掩盖并发变化。

**参数**　4 CPU、32 GiB，2 个 Tokio 线程，512 MiB 内存预算，块缓存 64 MiB，在途字节上限 64 MiB。每个维度取前 5 条未入库查询。BM25 用各条原文开头的词组，向量取原始 f32，混合同时使用两者并限制 `bucket < 20`。强一致 Top-10，向量精排，返回正文和属性，禁用访问计数。每题新进程、空 SDK 目录，计时含结果转换。同机 MinIO 直连和每个请求增加 20 ms 的代理各 120 次冷查，另跑 120 次无额外延迟的代理校准。相同输入逐次核对得分、排序和投影。P95 取最近秩，每模式仅 10 个样本，其 P95 即最大值。

| 条件与查询 | 每档次数 | P50 ms | P95 ms | SDK 峰值并发 |
|---|---:|---:|---:|---:|
| 直连 BM25 | 10 | 50.90 / 37.86 / 44.15 / 63.16 | 349.76 / 211.77 / 102.85 / 95.21 | 4 / 5 / 5 / 4 |
| 直连 向量 | 10 | 49.40 / 46.79 / 42.35 / 49.47 | 79.24 / 84.97 / 98.35 / 123.84 | 4 / 8 / 16 / 8 |
| 直连 过滤混合 | 10 | 60.94 / 66.95 / 59.29 / 69.71 | 88.08 / 113.07 / 87.10 / 147.80 | 4 / 8 / 16 / 8 |
| 直连 合并 | 30 | 52.63 / 52.47 / 47.04 / 57.55 | 136.18 / 179.18 / 98.35 / 123.84 | 4 / 8 / 16 / 8 |
| 代理 0 ms BM25 | 10 | 42.07 / 46.12 / 41.80 / 43.00 | 124.70 / 75.66 / 76.90 / 111.78 | 4 / 5 / 5 / 5 |
| 代理 0 ms 向量 | 10 | 76.25 / 56.79 / 55.93 / 64.65 | 210.21 / 94.07 / 249.44 / 159.02 | 4 / 8 / 16 / 16 |
| 代理 0 ms 过滤混合 | 10 | 72.31 / 73.44 / 80.24 / 79.20 | 281.20 / 125.34 / 167.97 / 122.30 | 4 / 8 / 16 / 8 |
| 代理 0 ms 合并 | 30 | 61.25 / 58.80 / 62.76 / 63.97 | 210.21 / 107.46 / 167.97 / 122.30 | 4 / 8 / 16 / 16 |
| 代理 20 ms BM25 | 10 | 387.34 / 294.73 / 352.37 / 320.25 | 642.63 / 599.14 / 457.42 / 708.16 | 4 / 5 / 5 / 5 |
| 代理 20 ms 向量 | 10 | 473.36 / 336.77 / 333.57 / 276.60 | 612.11 / 635.27 / 512.58 / 484.13 | 4 / 8 / 16 / 16 |
| 代理 20 ms 过滤混合 | 10 | 672.12 / 513.93 / 497.41 / 428.50 | 808.09 / 800.00 / 787.01 / 878.04 | 4 / 8 / 16 / 16 |
| 代理 20 ms 合并 | 30 | 467.49 / 393.05 / 341.44 / 304.88 | 775.71 / 764.10 / 770.70 / 708.16 | 4 / 8 / 16 / 16 |

**20 ms 请求轨迹**　均值按每次调用计算。下载含 LIST 响应体。并发与在途字节按每个 Range 到达代理到代理读完上游响应体的重叠区间核对。字节按请求的区间长度计。SDK 峰值及代理峰值的采样边界不同。

| 查询 | 平均请求 | 平均下载 B | Range 峰值并发 | 在途 Range 峰值 B |
|---|---:|---:|---:|---:|
| 代理 20 ms BM25 | 18.40 / 18.40 / 18.40 / 18.40 | 2,225,088 / 2,225,088 / 2,225,088 / 2,225,088 | 4 / 5 / 5 / 5 | 1,045,415 / 1,045,415 / 1,045,415 / 1,045,415 |
| 代理 20 ms 向量 | 42.70 / 42.70 / 42.70 / 42.70 | 2,769,036 / 2,769,036 / 2,769,036 / 2,769,036 | 4 / 8 / 16 / 16 | 1,045,415 / 1,045,415 / 1,045,415 / 1,045,415 |
| 代理 20 ms 过滤混合 | 59.70 / 59.70 / 59.70 / 59.70 | 3,857,917 / 3,857,917 / 3,857,917 / 3,857,917 | 4 / 8 / 16 / 16 | 1,045,415 / 1,045,415 / 1,045,415 / 1,045,415 |
| 代理 20 ms 合并 | 40.27 / 40.27 / 40.27 / 40.27 | 2,950,680 / 2,950,680 / 2,950,680 / 2,950,680 | 4 / 8 / 16 / 16 | 1,045,415 / 1,045,415 / 1,045,415 / 1,045,415 |

| 查询 | 元数据重叠均值 ms | 有重叠的查询数 | 进程峰值 RSS KiB |
|---|---:|---:|---:|
| 代理 20 ms BM25 | 0.00 / 0.00 / 0.00 / 0.00 | 0 / 0 / 0 / 0 | 51,612 / 51,224 / 50,932 / 52,044 |
| 代理 20 ms 向量 | 0.00 / 0.00 / 0.00 / 23.23 | 0 / 0 / 0 / 10 | 64,660 / 66,220 / 65,212 / 66,612 |
| 代理 20 ms 过滤混合 | 0.00 / 0.00 / 0.00 / 32.57 | 0 / 0 / 0 / 10 | 54,712 / 55,736 / 56,100 / 57,204 |
| 代理 20 ms 合并 | 0.00 / 0.00 / 0.00 / 18.60 | 0 / 0 / 0 / 20 | 64,660 / 66,220 / 65,212 / 66,612 |

**取舍**　相对于固定 4，20 ms 时合并 P50 下降 34.8%，固定 16 时为 341.44 ms，自适应为 304.88 ms。向量和过滤混合各 10 次均观测到两个独立头部读取重叠。请求次数和字节逐题一致，峰值 RSS 增加 1.91 MiB。直连合并 P50 上升 9.3%，20 ms 的 BM25 与过滤混合 P95 也有上升。保留固定 4 的默认值，建议对高延迟负载单独评估。

**故障验证**　代理对相同 Range 先返回 429、再返回 416。原生 S3 自适应模式下重试预算为 0 时线上只出现 429，预算为 1 时恰好两次请求、一次重试，416 终止。旧固定模式在引擎预算为 0 时仍有 SDK 内部重试，线上两次、引擎计一次。另以自动测试覆盖并发上限 1、小内存、在途字节不足、超时、取消和许可回收。

<a id="slice-65"></a>

## 65. Slice 65　大词典与内部多段

**对照**　以 `6898675` 与本次 Python Release SDK 分别读取 [Slice 60](#slice-60) 的五个原始 KSG2 对象。v1、v2 指索引的分词版本，箭头两侧的索引、分词版本与查询相同。每个对象取各自题集开头 5 题，轮换新旧顺序。每题新进程和空目录冷查一次，立即原样热查一次。逐题比对 ID、排名、BM25 得分与正文摘要，合计 100 次查询。

4 CPU、32 GiB，2 个 Tokio 线程，内存预算 512 MiB，并发 Range 固定 4。本地 MinIO 每个请求额外 20 ms。强一致 BM25 Top-10，返回正文与属性，关闭访问计数。耗时含 Python 结果转换。请求和下载为每题冷查均值，含 LIST 响应体。RSS 为进程至热查结束的最高 VmHWM。

| 对象 | 请求 | 下载 B | 冷查 P50 ms | 热查 P50 ms | 峰值 RSS MiB |
|---|---:|---:|---:|---:|---:|
| SciFact v2 | 19.8 → 19.8 | 1,576,325 → 1,576,325 | 298.66 → 285.37 | 27.77 → 27.70 | 42.02 → 42.12 |
| FiQA v2 | 36.2 → 32.8 | 2,574,389 → 2,413,826 | 880.62 → 414.62 | 38.42 → 28.28 | 50.77 → 50.66 |
| FiQA v1 | 49.2 → 49.2 | 3,503,479 → 3,503,479 | 622.16 → 681.96 | 27.33 → 28.01 | 52.70 → 52.90 |
| 中文维基 v2 | 81.2 → 143.2 | 40,143,502 → 8,781,249 | 1,826.05 → 1,694.57 | 30.89 → 40.27 | 110.83 → 77.04 |
| 中文维基 v1 | 99.8 → 167.8 | 35,647,035 → 9,953,646 | 1,896.93 → 2,291.64 | 30.14 → 42.92 | 106.66 → 82.45 |

**冷查流量拆分**　用每个对象的 KSG2、KSP2 目录和正文词典边界与实际 Range 逐一求交。按传输计入块对齐和重复读取，未列出的元数据、其他字段等仍计入下载总量。倒排含位置，回填列为 Tantivy 的 .fast 和 .store，另列 docs.kcol。

| 对象 | TermInfo B | FST B | 倒排 B | 回填 B | KCOL B |
|---|---:|---:|---:|---:|---:|
| SciFact v2 | 134,049 → 134,049 | 170,447 → 170,447 | 129,971 → 129,971 | 0 → 0 | 1,095,634 → 1,095,634 |
| FiQA v2 | 306,452 → 145,889 | 348,765 → 348,765 | 174,642 → 174,642 | 496,243 → 496,243 | 1,153,340 → 1,153,340 |
| FiQA v1 | 533,751 → 533,751 | 744,545 → 744,545 | 411,333 → 411,333 | 518,311 → 518,311 | 1,182,575 → 1,182,575 |
| 中文维基 v2 | 16,070,370 → 1,580,360 | 20,796,570 → 3,924,327 | 406,949 → 406,949 | 532,676 → 532,676 | 1,971,596 → 1,971,596 |
| 中文维基 v1 | 13,749,079 → 2,188,529 | 18,609,025 → 4,476,187 | 488,205 → 488,205 | 556,990 → 556,990 | 1,968,297 → 1,968,297 |

**整读检查**　逐题取同一大词典所有下载范围的并集。共 13 份超过 256 KiB 的正文 TermInfo，65 项旧版均覆盖整个存储区。新版最大覆盖比例取各对象内全部题目和大词典的最大值。

| 对象 | 内部段数 | TermInfo 大小 B | 大词典数 | 新版最大覆盖比例 |
|---|---:|---:|---:|---:|
| SciFact v2 | 1 | 126,374–126,374 | 0 | 无 |
| FiQA v2 | 1 | 306,452–306,452 | 1 | 57.2% |
| FiQA v1 | 3 | 171,166–184,115 | 0 | 无 |
| 中文维基 v2 | 10 | 51,351–3,751,547 | 6 | 9.5% |
| 中文维基 v1 | 13 | 162,947–3,064,733 | 6 | 12.5% |

**边界校验**　Rust 回归覆盖 小于、等于和超过 256 KiB 的原生词项信息表。混合大小词典与完整读取对照覆盖零命中、仅尾段命中、高频、短语、过滤及属性加权。对目录偏移、文档频率和倒排边界损坏检查错误返回。

**取舍**　大词典逐题都未整读。中文维基 v2、v1 的冷查总下载分别下降 78.1% 和 72.1%，峰值内存均下降。页读取增加了请求次数。v2 冷查 P50 降低 7.2%，v1 冷查 P50 增加 20.8%，二者热查也慢了约 9–13 ms。热查均仅一次 LIST，私有词典仍需在本地重建。FiQA v1 未减少流量。每组仅 5 题，耗时受抖动影响，收益主要体现在大词典的下载量上。

**开发过程**　初版逐词等待缺页时，同参数独立首轮的中文维基 v2 冷查 P50 从 1,839.32 增至 2,436.37 ms，v1 从 2,085.12 增至 3,248.42 ms。最终实现同时调度不同查询词的首个缺页和已知的冷词项目录。表内为修改后两版重新配对的测量，首轮另存。

<a id="slice-66"></a>

## 66. Slice 66　按资源预算并行构建索引

**主对照**　新版同一份 Release SDK，仅将后台 CPU 线程预算从 1 调到 4。箭头为 **新版 1 → 新版 4**，每轮各用新进程和空缓存，轮换执行顺序。计时覆盖强制全量整理、索引构建、上传发布和本地刷新。两轮均列出，变化按未舍入的中位数计算。按三种负载的墙钟中位数均下降这一标准，本轮达到目标。

| 负载 | 第一轮 s | 第二轮 s | 中位数 s | 耗时变化 | 加速比 |
|---|---:|---:|---:|---:|---:|
| 全文 | 5.396 → 4.790 | 4.228 → 4.651 | 4.812 → 4.720 | -1.9% | 1.019× |
| 向量 | 7.252 → 7.002 | 7.465 → 7.143 | 7.359 → 7.072 | -3.9% | 1.040× |
| 混合 | 9.015 → 8.745 | 9.096 → 8.911 | 9.055 → 8.828 | -2.5% | 1.026× |

**数据和参数**　公开 WikiSplit 训练集抽取 99,000 条，测试集留出 100 题，用 TF-IDF 与 SVD 生成 128 维向量。每种负载只写一次 WAL，各组复用逐对象校验过的相同输入。纯向量仍包含 SDK 必需的空正文索引。全文使用 `bilingual-bigram-v2`，向量使用 `ivf-rabitq-v1`。本地 MinIO 每个请求增加 20 ms，后台限速 32 MiB/s，最多 4 个并发 Range。

CPU 配额 4 核，内存上限 32 GiB，引擎预算 512 MiB，块缓存和写入器预算各 64 MiB。每次整理只建一个输出段，并发整理数 1，Tokio 和查询池各 2 个线程。线程档表示后台配置，Tantivy 自带的单写入线程仍在工作。正式 SDK 无插桩，未单独测量分词、训练与编码时间。

**同档版本对照**　下文箭头均为 **旧版 `ee3c864` → 新版**，负载旁数字为后台线程预算。墙钟、进程 CPU 和吞吐取两轮中位数。RSS 取 SDK 进程截至本次调用结束的最高值。临时空间为每 10 ms 采样缓存 `.tmp` 目录所得的最高已分配空间，可能低估瞬时峰值。两项峰值均取两轮最大值。

| 构建 · 线程 | 墙钟 s | 墙钟变化 | CPU s | 文档每秒 | RSS MiB | 临时 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 全文 · 1 | 4.849 → 4.812 | -0.8% | 2.600 → 2.613 | 20,423 → 20,882 | 173.0 → 171.8 | 36.4 → 36.9 |
| 全文 · 4 | 4.629 → 4.720 | +2.0% | 2.341 → 2.603 | 21,469 → 20,978 | 173.2 → 175.4 | 36.8 → 36.8 |
| 向量 · 1 | 7.385 → 7.359 | -0.4% | 3.289 → 3.339 | 13,408 → 13,457 | 133.2 → 135.1 | 172.8 → 172.7 |
| 向量 · 4 | 7.426 → 7.072 | -4.8% | 3.511 → 3.343 | 13,332 → 13,999 | 134.9 → 135.3 | 170.6 → 173.0 |
| 混合 · 1 | 9.691 → 9.055 | -6.6% | 5.381 → 4.849 | 10,224 → 10,933 | 195.2 → 191.3 | 200.7 → 201.5 |
| 混合 · 4 | 9.043 → 8.828 | -2.4% | 4.923 → 5.060 | 10,950 → 11,216 | 192.4 → 194.0 | 202.7 → 199.8 |

**构建流量和产物**　请求、下载、上传及成段大小取中位数。下载含 LIST 和错误响应体，上传含分片协议请求体，均不含 HTTP 头。内部段数取自每个 KSP2 的 Tantivy 元数据。向量召回以重读 f32 后用 f64 穷举余弦的前 10 名为参照。

| 构建 · 线程 | 请求 | 下载 MiB | 上传 MiB | KSEG MiB | 内部段数 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 全文 · 1 | 108.0 → 108.0 | 7.76 → 7.76 | 16.71 → 16.71 | 16.70 → 16.70 | 1 → 1 | — |
| 全文 · 4 | 108.0 → 108.0 | 7.76 → 7.76 | 16.71 → 16.71 | 16.70 → 16.70 | 1 → 1 | — |
| 向量 · 1 | 117.0 → 117.0 | 60.99 → 60.99 | 60.73 → 60.73 | 60.72 → 60.72 | 1 → 1 | 99.3% → 99.3% |
| 向量 · 4 | 117.0 → 117.0 | 60.99 → 60.99 | 60.73 → 60.73 | 60.72 → 60.72 | 1 → 1 | 99.3% → 99.3% |
| 混合 · 1 | 120.0 → 120.0 | 71.32 → 71.32 | 75.50 → 75.50 | 75.49 → 75.49 | 1 → 1 | 99.3% → 99.3% |
| 混合 · 4 | 120.0 → 120.0 | 71.32 → 71.32 | 75.50 → 75.50 | 75.49 → 75.49 | 1 → 1 | 99.3% → 99.3% |

**冷查**　每轮独立冷开第 1、50、100 题，强一致 Top-10，向量精排。每格每侧共 6 次。请求、Range 和下载按次取均值，耗时取中位数，RSS 取最大值。仅计查询调用区间内的流量与耗时。

| 构建 · 线程 · 查询 | 请求 | Range | 下载 B | 耗时 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|
| 全文 · 1 · BM25 | 57.0 → 57.0 | 54.0 → 54.0 | 2,678,415 → 2,678,409 | 582.55 → 589.10 | 53.9 → 54.4 |
| 全文 · 4 · BM25 | 57.0 → 57.0 | 54.0 → 54.0 | 2,678,416 → 2,678,412 | 597.19 → 586.53 | 54.0 → 54.4 |
| 向量 · 1 · 向量 | 60.7 → 60.7 | 57.7 → 57.7 | 1,601,054 → 1,601,054 | 518.55 → 506.05 | 47.1 → 47.5 |
| 向量 · 4 · 向量 | 60.7 → 60.7 | 57.7 → 57.7 | 1,601,054 → 1,601,054 | 528.22 → 527.92 | 47.4 → 47.5 |
| 混合 · 1 · BM25 | 60.0 → 60.0 | 57.0 → 57.0 | 2,683,119 → 2,683,101 | 581.14 → 605.84 | 54.1 → 54.7 |
| 混合 · 1 · 向量 | 70.7 → 70.7 | 67.7 → 67.7 | 1,986,183 → 1,986,183 | 584.96 → 578.45 | 49.3 → 49.5 |
| 混合 · 1 · 混合 | 114.7 → 114.7 | 111.7 → 111.7 | 3,907,597 → 3,907,579 | 978.42 → 982.02 | 55.7 → 55.6 |
| 混合 · 4 · BM25 | 60.0 → 60.0 | 57.0 → 57.0 | 2,683,108 → 2,683,119 | 629.84 → 623.92 | 54.6 → 54.7 |
| 混合 · 4 · 向量 | 70.7 → 70.7 | 67.7 → 67.7 | 1,986,183 → 1,986,183 | 577.70 → 585.75 | 49.8 → 49.7 |
| 混合 · 4 · 混合 | 114.7 → 114.7 | 111.7 → 111.7 | 3,907,585 → 3,907,597 | 944.60 → 952.17 | 55.9 → 55.6 |

**一致性**　24 次构建均扫描并比对全部 ID、正文和原始向量摘要。以新版单线程首轮为参照，逐项核对 4,000 份检索结果的 ID 顺序、分数位模式和正文摘要，另核对 120 份独立冷查。向量组还比对原始向量文件与索引文件摘要。此处仅测单机单段整理，未测并发多租户或跨机吞吐。

**解读**　新版四线程相对新版单线程的中位数均有小幅下降。全文第二轮四线程更慢，比旧版同档的中位数也高 2.0%，两轮波动大于差距。向量与混合两轮均有改善。保留默认值，不能据此推断长文、高维或大规模构建的提速比例。

**加载状态**　同一加载状态下，版本和线程预算都未改变结果。另将冷开与全表扫描后逐项对照，96 次单路结果相同，24 次混合查询均有差异，涉及相同的 3 题。旧版也能复现。不同加载路径的向量探测和交给 RRF 的候选宽度存在差异。表内对照按相同状态进行，跨状态差异留在 cold.csv 的 matches_scanned 列。

<a id="slice-67"></a>

## 67. Slice 67　离线批量导入

**对照范围**　以 `9fd178a` 为代码基线，在同一份启用 `experimental-routing` 的 Rust Release 程序内比较两种导入方式。表中箭头左侧为在线写 WAL 再压实，右侧为离线生成 KRUN 再发布。每个维度、每组各三轮配对，轮换先后顺序，共 24 个独立进程。每次使用新的本地 MinIO 前缀、空根与两条写入流，代理为每个请求增加 20 ms。

**输入**　沿用 Slice 61 公开数据。1024 维为 MariaDB 英文维基芬兰历史专题的 BGE-M3 向量，1536 维为 OpenAI Cookbook 冬奥维基段落的 text-embedding-3-small 向量。各自留出前 100 行，将剩余全部正文、原始 f32 向量及属性作为一次批量写入。按主键排序的中点设置一个离线切分点。

**资源限制**　两端均用 2 个 Tokio 线程、2 个查询 CPU 线程、2 个后台 CPU 线程。维护池覆盖所有计时阶段，一次允许一个任务，临时空间 1 GiB，读写各 1 GiB/s，关闭额外的后台限流。两种方式的排序缓冲总量都限定为 128 MiB。默认实验使用相同的缓冲总行数与总字节数，离线端允许同时处理两个主键范围。串行对照进一步统一单缓冲容量、并行度和输出 KRUN 数。KRUN 列按次取均值。

| 实验组与维度 | 导入行数 | 并行数 | 单缓冲行数上限 | 单缓冲 MiB | KRUN 数 |
|---|---:|---:|---:|---:|---:|
| 同总预算 1024 | 5,154 | 1 → 2 | 2,578 → 1,289 | 128 → 64 | 2.0 → 4.0 |
| 同总预算 1536 | 1,952 | 1 → 2 | 976 → 488 | 128 → 64 | 2.0 → 4.0 |
| 同项串行 1024 | 5,154 | 1 → 1 | 1,289 → 1,289 | 128 → 128 | 4.0 → 4.0 |
| 同项串行 1536 | 1,952 | 1 → 1 | 488 → 488 | 128 → 128 | 4.0 → 4.0 |

**端到端耗时和上传量**　从发起写入或准备导入开始，到最终发布确认结束。排除读取输入文件、建立空根和发布后的重开核验。P50 取三次中位数，P95 按最近秩取三次中的最大值。上传量为每次 PUT 请求体总量的均值。节省比例为在线值减离线值后除以在线值，负值表示开销增加。

| 实验组与维度 | P50 秒 | P50 节省 | P95 秒 | 上传 MiB | 上传节省 |
|---|---:|---:|---:|---:|---:|
| 同总预算 1024 | 7.633 → 5.863 | +23.18% | 7.754 → 6.117 | 66.534 → 33.261 | +50.01% |
| 同总预算 1536 | 4.400 → 3.749 | +14.80% | 4.438 → 4.512 | 29.676 → 14.807 | +50.10% |
| 同项串行 1024 | 7.767 → 6.398 | +17.62% | 8.005 → 6.639 | 66.535 → 33.261 | +50.01% |
| 同项串行 1536 | 4.629 → 4.344 | +6.16% | 4.668 → 4.577 | 29.667 → 14.807 | +50.09% |

**分阶段耗时**　各列为该阶段耗时的中位数，单位为毫秒。在线两列与离线三列分别对应各自完整流程。各阶段中位数相加可能与端到端中位数不同。

| 实验组与维度 | 在线写入 | 在线压实 | 离线准备 | 离线登记 | 离线发布 |
|---|---:|---:|---:|---:|---:|
| 同总预算 1024 | 3,125.5 | 4,507.3 | 2,034.5 | 1,269.2 | 2,432.3 |
| 同总预算 1536 | 1,692.3 | 2,484.0 | 949.4 | 1,070.1 | 1,573.7 |
| 同项串行 1024 | 3,128.7 | 4,708.6 | 2,608.8 | 1,305.9 | 2,459.8 |
| 同项串行 1536 | 1,726.5 | 2,874.9 | 1,505.8 | 1,201.1 | 1,650.2 |

**请求与下载**　按每次完整导入取均值。请求总数含 LIST 和 HEAD，GET 包含 Range。下载总量按全部响应体计算，另列与存储计数器和维护池核对的 GET 字节。流量均不含 HTTP 头。

| 实验组与维度 | 总请求 | PUT | GET | 总下载 MiB | GET 下载 MiB |
|---|---:|---:|---:|---:|---:|
| 同总预算 1024 | 52.0 → 73.0 | 6.0 → 7.0 | 32.0 → 48.0 | 199.663 → 133.094 | 199.634 → 133.047 |
| 同总预算 1536 | 52.0 → 73.0 | 6.0 → 7.0 | 32.0 → 48.0 | 89.118 → 59.281 | 89.089 → 59.234 |
| 同项串行 1024 | 58.0 → 73.0 | 8.0 → 7.0 | 36.0 → 48.0 | 199.665 → 133.094 | 199.634 → 133.047 |
| 同项串行 1536 | 58.0 → 73.0 | 8.0 → 7.0 | 36.0 → 48.0 | 89.102 → 59.281 | 89.071 → 59.234 |

**写入构成与峰值资源**　前三项为上传请求体的分类均值。暂存累计写入量取均值，临时空间峰值取维护池逻辑文件使用量的最大值，排除文件系统块对齐。RSS 为进程启动到最终发布后的最高 VmHWM，含输入装载，取三轮最大值。

| 实验组与维度 | WAL MiB | KRUN MiB | 根清单 B | 暂存写入 MiB | 临时峰值 MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| 同总预算 1024 | 33.280 → 0.000 | 33.252 → 33.253 | 2,237 → 8,064 | 85.77 → 85.77 | 85.77 → 85.77 | 344.32 → 280.19 |
| 同总预算 1536 | 14.866 → 0.000 | 14.808 → 14.800 | 2,227 → 8,022 | 39.22 → 39.22 | 39.22 → 39.22 | 200.07 → 130.91 |
| 同项串行 1024 | 33.280 → 0.000 | 33.252 → 33.253 | 2,401 → 8,064 | 85.77 → 85.77 | 85.77 → 45.61 | 300.47 → 294.39 |
| 同项串行 1536 | 14.866 → 0.000 | 14.800 → 14.800 | 2,388 → 8,025 | 39.22 → 39.22 | 39.22 → 19.72 | 179.79 → 130.38 |

**重开核验**　每次发布后在同一进程新建 S3 客户端，重放并逐条核对文档，点读首条、末条、缺失和重复主键。两组、两条路径和三轮的结果按维度逐项比较，包括全文和向量的 ID 顺序及 f32 得分位。表中斜线依次表示无过滤与 `bucket < 20`，桶号为入库行号从零开始对 100 取余。全文使用每套语料的一条固定词组，向量使用首条留出向量，重合数与该条件下的穷举余弦 Top-10 比较。每套只有一道向量题。

| 维度 | 每次文档数 | 核验次数 | 文档 CRC32 | 全文返回数 | 向量 Top-10 重合数 |
|---|---:|---:|---:|---:|---:|
| 1024 | 5,154 | 12 | `c77b68bf` | 10 / 10 | 10 / 10 |
| 1536 | 1,952 | 12 | `9e72316a` | 10 / 10 | 10 / 10 |

**结论**　同总预算下，1024 与 1536 维的中位时间分别下降 23.2% 和 14.8%，上传减少约一半，下载减少约三分之一。登记私有构建、回执核验和最终发布增加了元数据往返，每次请求从 52 增至 73，1536 维的最大耗时增加 1.7%。同项串行组的中位时间分别下降 17.6% 和 6.2%。本实验统一用维护池包裹两条路径的所有计时阶段，生产 API 自动应用该池的部分为准备阶段。

**首轮记录**　首版同总预算组的中位时间分别增加 0.05% 和 5.19%，未通过。复测版在已验收的输出与完整输入逐项一致时合并同一组 KRUN 的两次文件校验，复用行编码校验大小和覆盖，并在调用指定的上限内并行读取各范围。首轮另存，未与表内数据混合。这里的 KRUN 提供精确检索，尚未生成 KSEG 的全文或近似向量索引。
<a id="slice-68"></a>

## 68. Slice 68　RaBitQ 位宽与分区统计

**结论**　保留默认 4 位。1 位减少了纯索引体积和冷查下载，但精排 Recall@10 由 99.3% 降至 98.6%，近似召回也下降。1 位精排平均需要读取约两倍的原始行，冷查 P50 从 659.44 ms 增至 826.46 ms。此对照仅适用于 WikiSplit 128 维，不替代高维过滤实验。

**计量校正**　初始脚本把元数据下载估计为小于 16 KiB。实际清单为 20,642 与 20,648 B，代际文件 26 B。最终按对应对象的实际长度逐次核对，要求冷开只取两份元数据、驱逐后只取清单、热态零请求，所有状态均为零 Range。

**样本与真值**　从 WikiSplit 的训练集和测试集按步长 8 分别选取 99,000 条原句和 100 条未入库查询，两组正文无重叠。仅在训练集拟合 TF-IDF 和 TruncatedSVD，固定种子 39，归一化后保存为 128 维 float32。用 float64 累加穷举 9,900,000 对余弦相似度，按 ID 升序打破同分。结果适用于这组文本特征。

**同参对照**　同一 Release SDK 分别构建 4 位和 1 位单段索引。两段的 ID、正文、向量和属性相同，逐一核对 99,000 个向量的分区归属和反向映射。每次查询实际探测 315 个叶分区中的 29 个，开启精排时预算为 64 行，实际行数由误差界决定。

本地 MinIO 每个请求额外延迟 20 ms。并行处理 2 道题，每个进程使用 2 个 Tokio 线程，Range 并发上限 4，块缓存 64 MiB，内存预算 1024 MiB。四组按题轮换先后次序，每组每题用独立进程及空 SDK 缓存冷查，随后立即同题热查，合计 800 次。强一致 Top-10，返回正文和属性，隐藏向量并关闭访问记录。

**存储体积**　表内为实际字节数。纯索引取 `vec.idx`，无损向量取 `docs_vec.bin`。整段还包含正文、全文索引和目录等。1 位相对 4 位的纯索引体积变化为 -46.45%，整段体积变化为 -6.21%。

| 位宽 | 纯索引 B | 无损向量 B | 正文列 B | 整段 B | 纯索引占比 |
| --- | --- | --- | --- | --- | --- |
| 4 位 | 10,563,360 | 51,084,020 | 8,803,663 | 79,019,187 | 13.37% |
| 1 位 | 5,656,224 | 51,084,020 | 8,803,663 | 74,112,059 | 7.63% |

**召回与耗时**　每组独立对照相同的 Top-10 真值。逐题核对冷查与热查的 ID、排序、分数和投影。精排行数依次为每题冷查和热查的均值。耗时含 Python 结果转换，P50 取中位数，P95 取最近秩。RSS 取各组单进程的最高水位。

| 查询 | Recall@10 | 精排行数 | 冷查 P50 ms | 冷查 P95 ms | 热查 P50 ms | 热查 P95 ms | 峰值 RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 位近似 | 0.9310 | 0.00 / 0.00 | 475.10 | 591.34 | 45.72 | 67.58 | 50.70 |
| 1 位近似 | 0.6780 | 0.00 / 0.00 | 473.51 | 587.03 | 45.55 | 50.82 | 49.57 |
| 4 位精排 | 0.9930 | 31.22 / 31.22 | 659.44 | 760.21 | 45.77 | 75.33 | 50.88 |
| 1 位精排 | 0.9860 | 63.34 / 63.34 | 826.46 | 969.89 | 46.31 | 65.72 | 49.92 |

**每题流量**　请求和下载按题平均，含 LIST 响应体，不含 HTTP 头。Range 是冷查请求的子集。分区和精排两列只计冷查的专用读取，段尾探测、索引头、正文回填等仍计入冷查总量。

| 查询 | 冷查请求 | 冷查 Range | 冷查下载 B | 分区 B | 精排 B | 热查请求 | 热查下载 B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 位近似 | 45.62 | 38.62 | 2,067,432 | 649,976 | 0 | 3.00 | 2,197 |
| 1 位近似 | 44.74 | 37.74 | 1,503,330 | 260,303 | 0 | 3.00 | 2,197 |
| 4 位精排 | 75.54 | 68.54 | 2,091,970 | 649,976 | 20,265 | 3.00 | 2,197 |
| 1 位精排 | 104.03 | 97.03 | 1,553,745 | 260,303 | 44,380 | 3.00 | 2,197 |

**切换条件**　以下为 1 位相对 4 位的变化。各模式要求召回不降，且冷查和冷热合计的 HTTP 下载量、GET 下载量均下降。GET 含范围读取。两种模式均达到才满足整体切换条件。

| 模式 | 召回变化百分点 | 冷查总下载 | 冷查 GET 下载 | 冷热总下载 | 冷热 GET 下载 | 切换条件 |
| --- | --- | --- | --- | --- | --- | --- |
| 近似 | -25.30 | -27.29% | -28.50% | -27.26% | -28.50% | 未达到 |
| 精排 | -0.70 | -25.73% | -26.86% | -25.70% | -26.86% | 未达到 |

**分区统计**　每格依次为 4 位和 1 位。两份 KRBQ 索引头独立核实均为 315 个叶分区。各次 `table_stats` 均返回已知值，表内只计统计接口的存储调用，下载为 SDK 的 GET 响应字节。预热、建库和独立校验不计入。

| 读取状态 | vector_nlist | LIST | GET | Range | 下载 B |
| --- | --- | --- | --- | --- | --- |
| 首次冷开 | 315 / 315 | 5 / 5 | 2 / 2 | 0 / 0 | 20,668 / 20,674 |
| 懒加载 | 315 / 315 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 懒加载后卸载 | 315 / 315 | 4 / 4 | 1 / 1 | 0 / 0 | 20,642 / 20,648 |
| 完整加载 | 315 / 315 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 完整加载后卸载 | 315 / 315 | 4 / 4 | 1 / 1 | 0 / 0 | 20,642 / 20,648 |
| 新缓存重开 | 315 / 315 | 5 / 5 | 2 / 2 | 0 / 0 | 20,668 / 20,674 |

多段取可见主向量索引的最大叶分区数。缺失可验证分区元数据时，`vector_nlist_known` 为假。无分区索引时，计数为零且已知。

<a id="review-6"></a>

## Review-6　混合检索在冷开与全量扫描后的结果一致性

**对照**　对比 `14c7189` 与本次修复的 Python Release SDK。复用 Slice 66 的两份固定混合索引，各含一个整理后的段。每组使用 WikiSplit 测试集同一批 100 道留出题，输入为原句与 128 维 TF-IDF / SVD 向量。强一致 Top-10，开启向量精排，返回正文，关闭访问计数。每题冷开使用新进程与空缓存。扫描组每个版本每份索引完整分页读取一次，核对 ID、正文及向量摘要，再在同一进程依次查询。

**混合检索一致性**　每行在同版本、同索引内逐题比较冷开与扫描后结果。交集为两份前十名共有的 ID 个数。其余列按题计数，完全一致要求 ID 和顺序、融合分数、全文与向量分数的 f32 位模式及正文摘要全部相同。差异题和执行异常分开统计。

| 文档数 · 版本 | 平均交集 | 最小交集 | 集合相同 | 顺序相同 | 完全一致 | 有差异 | 异常 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 · 修复前 | 9.05 | 5 | 41 | 20 | 6 | 94 | 0 |
| 1,024 · 修复后 | 10.00 | 10 | 100 | 100 | 100 | 0 | 0 |
| 99,000 · 修复前 | 9.70 | 8 | 73 | 71 | 68 | 32 | 0 |
| 99,000 · 修复后 | 10.00 | 10 | 100 | 100 | 100 | 0 | 0 |

**混合检索开销**　箭头表示 **修复前 → 修复后**。本地 MinIO 每个 HTTP 请求额外延迟 20 ms，单客户端最多 4 个并发 Range。每题轮换两版启动顺序，同时最多 2 个进程。每格每侧 100 次查询。请求、Range、下载及精排行数取每题均值，下载含 LIST 响应体。P50 仅计查询调用，排除打开 SDK 和前置扫描。峰值 RSS 为 SDK 进程最高 VmHWM，扫描组含扫描期间的内存峰值。

| 文档数 · 状态 | 请求 | Range | 下载 B | P50 ms | RSS MiB | 精排行数 |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 · 冷开 | 30.65 → 27.12 | 27.65 → 24.12 | 338,287 → 617,527 | 332.12 → 312.01 | 38.3 → 38.7 | 31.71 → 128.00 |
| 1,024 · 扫描后 | 1.04 → 1.04 | 0.04 → 0.04 | 3,916 → 3,916 | 23.47 → 23.21 | 42.1 → 42.9 | 128.00 → 128.00 |
| 99,000 · 冷开 | 114.60 → 200.44 | 111.60 → 197.44 | 3,857,268 → 3,934,872 | 973.26 → 1,462.16 | 55.5 → 55.2 | 31.22 → 128.00 |
| 99,000 · 扫描后 | 3.82 → 3.82 | 2.82 → 2.82 | 197,769 → 197,769 | 34.49 → 33.32 | 145.4 → 145.8 | 128.00 → 128.00 |

**单路复核**　各取第 1、50、100 题。每项在相同状态下逐题比较修复前后的完整结果。下表为完全一致题数与抽测题数。

| 文档数 · 状态 | BM25 | 向量 |
|---|---:|---:|
| 1,024 · 冷开 | 3 / 3 | 3 / 3 |
| 1,024 · 扫描后 | 3 / 3 | 3 / 3 |
| 99,000 · 冷开 | 3 / 3 | 3 / 3 |
| 99,000 · 扫描后 | 3 / 3 | 3 / 3 |

共 848 次查询、4 次全量扫描。两组索引的代际、清单和段对象在实验前后长度与 ETag 一致。交集衡量同一查询在两种状态下的一致性，未使用相关性标注或重算全库近邻。

**结论**　两套索引逐题完全一致的数量由 74/200 增至 200/200。原先冷读在融合前按最终第 10 名截断精排，完整加载还会将无条件的可见性判断当作过滤而扩大探测。修复后两条路径都按融合分支的宽度选候选，向量分支较后位置仍可为全文命中文档贡献分数。

**代价**　99,000 条索引冷查的每题平均精排行数从 31.22 增至 128，平均请求增加 74.9%，下载增加 2.0%，P50 增加 50.2%。1,024 条索引的请求数下降，但下载增加 82.5%。修复保证同一读视图的两种加载方式结果一致，未验证真实业务相关性。后续减少精排读取时应继续逐题核对参与融合的完整候选顺序。
