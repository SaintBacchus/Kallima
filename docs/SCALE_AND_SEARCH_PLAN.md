# Kallima 下一阶段规划与 TrajectDB 对照

**执行规划**　基于 [Kallima 6b2cb96](https://github.com/SaintBacchus/Kallima/tree/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada) 和 [TrajectDB 6316bdf](https://github.com/future-agi/trajectdb/tree/6316bdf3d73cd36cf9a3c79daccea539f335533d)。下文分开标注复现结果、代码审查和待验证假设。实施进度见[路线图](ROADMAP.md)，未通过准入的项目保持未完成状态。

建议先修查询输入和计时，再用真实多段数据决定优化顺序。向量优先测试跨段并行和选择性缓存，全文优先测试多词 BM25 的跨段裁剪。大规模构建单独走流式导入和索引发布两步。保留嵌入式 SDK、不可变对象和根条件提交，小空间继续用现有单 Manifest 路径。

## 一、先修什么

### Review-8　P0　拒绝会产生非有限分数的查询参数

**本地已复现**　使用 Slice-63G 的 Python SDK，取公开 DBpedia 1536 维原件前两行入库，第三行向量与第一行标题做混合查询，Top-2。关闭自动压实和孤儿清理，分别查询 WAL 和强制全量压实后的同一批文档。每次只改变一个参数。

| 输入 | WAL | 压实后 |
|---|---|---|
| 正常输入 | 两条结果，分数有限 | 两条结果，分数有限 |
| `rrf_k=-1` | 两条融合分数均为 +∞ | 两条融合分数均为 +∞ |
| `vector_weight=NaN` | 两条融合分数均为 NaN | 两条融合分数均为 NaN |
| 主向量首元素改为 NaN | 两条向量分数均为 0 | 两条向量分数均为 NaN |

[主查询入口](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/engine.rs#L4333-L4342)已有[命名向量校验](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/engine.rs#L10380-L10397)。[融合公式](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/query/mod.rs#L126-L167)按 `k + rank` 作分母，首名从 1 开始。建议复用[路由查询约束](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/search.rs#L31-L44)，主查询向量各元素必须有限，RRF 的 k 和两项权重有限且非负。保留合法零值和命名向量原有权重规则。

**准入**　Rust 和 Python 的同步、异步、批量、历史查询按各入口契约返回参数错误，单条坏请求在读对象前失败。验证 ±∞、NaN、负数、零、极大有限值、纯向量与混合模式。合法输入逐路径对比改动前后结果，检查无非有限输出。这个两篇文档的实验只用于复现输入问题。

### Review-9　P1　修正远程精排的阶段计时

**代码与旧记录相互印证**　[阶段定义](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/observability/profile.rs#L37-L42)把精排和回填归入 Fetch。[当前汇总](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/engine.rs#L5351-L5362)把懒加载向量检索的整段耗时计入 Query，Fetch 只加回本地精排 CPU。重算 [63G](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/BENCHMARKS.md#slice-63g) 新版 600 次冷查，591 次 `fetch_phase_us < rerank_io_us`。DBpedia 无过滤两项中位数分别是 55.704 和 190.273 ms。

**准入**　串行路径将远程精排的 I/O 和 CPU 用时归到 Fetch，且只计一次。并行路径单列阶段墙钟时间与各任务累计工作量，用可控时钟验证任务重叠、取消、重试和纯本地路径。保留原始计数并注明口径切换。旧数据的端到端时间、HTTP 事件、字节和召回仍可使用，阶段占比需要重测。

### Review-10 和 Review-11　路由接口的两个静态发现

| 优先级 | 代码证据 | 在修复前先写失败用例 |
|---|---|---|
| P1 · Review-10 | [RoutedHits 契约](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/search.rs#L46-L63)中的 `posting_candidates`、`exact_fallbacks` 在[物化搜索](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/search.rs#L218-L244)和[精确回退](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/search.rs#L311-L327)中沿用初值 0。懒读路径已有部分计数。 | 按可见、去重、过滤后进入全局 BM25 的候选数统计，覆盖候选数大于 K、零命中和共享源。无向量索引或 ANN 不足的物理段只计一次，增量尾部不算物理段。计数修正后排序不变。 |
| P2 · Review-11 | [未命中的 Patch](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/validate.rs#L198-L207)可让整批操作为空。[begin_import](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed.rs#L262-L276)报空输入，[批量路径](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/bulk.rs#L37-L48)却在[建段时](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/storage/root_chain/streams/fold/workers/bulk.rs#L73-L75)报构建已过期，调用者可能误重试。 | 空根下整批 Patch 未命中时，两种离线入口统一报 `InvalidArgument`，不得写入对象。在线空操作保持原义。混合有效批次仍能发布，真实根冲突仍报前置条件失败。 |

这两项已补独立回归并修复。后续比较使用修正后的计数器，参见[实测记录](REMOTE_RESULTS.md)。

## 二、从 TrajectDB 借鉴什么

对照范围是公开源码、测试和基准记录。本轮没有运行对方引擎。

| 可借鉴的机制 | Kallima 的落点与限制 |
|---|---|
| [先查本地 Range 缓存，再合并未命中区间](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/nvme_cache_ring.rs#L799-L850)，[区分量化块与精排块预算](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/ivf_vector.rs#L716-L765) | [精排行](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/cache/lazy_rabitq.rs#L1654-L1690)已有内存复用，[共享块缓存](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/cache/block_cache.rs#L93-L170)按访问热度淘汰。先测不同块的命中、驱逐、等待和磁盘写入，确认互相挤占后再试可借用的分类预算。 |
| [低基数字段保留精确集合](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/columnar_seg.rs#L2786-L2806)，[查询规划先排除不可能命中的段](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/query/planner.rs#L948-L981) | 当前有 [KRBQ 分区过滤](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/cache/lazy_rabitq.rs#L970-L982)。对常用标量字段尝试在[段引用](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/storage/manifest.rs#L74-L100)旁维护有界摘要，在打开向量或倒排索引前裁剪。按序列化字节限制摘要，避免高基数撑大根。 |
| [多词 BM25 段上界](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/ct_text_index.rs#L17399-L17471)与[先搜高上界段](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/custom_tables.rs#L119513-L119605) | [现有全文快速路径](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/snapshot/lazy/text.rs#L166-L193)对可复用统计和单词项生效。先用全局语料统计安排多词访问顺序，再证明哪些段可以安全跳过。对方先取两个段的策略只作实验参数。 |
| [按 Parquet 行组切任务，分进程建段和恢复](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/benchmarks/searchbench/gcp_1b_load.py#L387-L490) | 沿用已有构建票据、代际、共享资源池和原子发布。恢复前校验输入版本、行组范围、构建配置、产物校验和及所有权。仅有同名文件不足以判定完成。 |
| [冷查直接断言对象 GET 与字节](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/tests/e2e_v113_ctidx_cold_object_store_bench.rs#L451-L465)和[固定种子故障测试](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/tests/dst_fault_injection.rs#L602-L619) | 在结果断言之外记录访问对象和区间。给请求丢回执、暂时失败、GC 与压实交错保留可重放操作序列。模拟故障与真实跨机故障分开验收。 |

**暂缓额外的 SQ8 精排层。** TrajectDB 的[多位宽路径](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/src/storage/ivf_vector.rs#L5772-L5790)会跳过 SQ8。Kallima 当前默认 4-bit，若要引入新的跳过条件，须独立验证分数界、额外存储及精排召回。保留精确向量和可重建的规范文档。

**两组外部结果的适用范围。** [Cohere 1M](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/benchmarks/ann/SCORECARD_COHERE_1M_GCP.md#L1-L21)有百万条 768 维向量与 1,000 道官方查询。采用 16 个 ARM64 vCPU、64 GiB 内存、预热索引、4 GiB 缓存预算，构建从向量已在内存中开始，SQL 端到端仅覆盖十万条。[SearchBench 1B](https://github.com/future-agi/trajectdb/blob/6316bdf3d73cd36cf9a3c79daccea539f335533d/benchmarks/searchbench/SCORECARD_1B_GCP_V3_FINAL.md#L3-L13)用的是 GCS 上的十亿条日志，该轮独立外部真值覆盖 0/92，依靠历史版本交叉核对。两组结果都不能证明 Kallima 在 20 ms MinIO 上的速度或十亿向量构建能力。

## 三、用历史请求检验缓存假设

[Slice-63G 原实验](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/BENCHMARKS.md#slice-63g)的 1% 组中，重开 SDK 后首查平均仍有 35.87 和 36.00 次 HTTP 请求，其中原始精排向量 Range 分别为 29.87 和 30.00 次。其余是元数据请求，行缓存不会消除这些请求。

**离线回放方法**　对新版两套数据、三种可见比例各取 100 道不同题。按题号串接每道题的 `reopen` 事件，每组从空缓存开始，每题只复用之前题目读过的区间。只统计 `docs_vec.bin` 原始浮点向量区，逐条检查 206、长度、行对齐、对象键和 ETag。用 LRU 模拟 4 或 32 MiB 净载荷容量，只有偏移和长度完全相同才算命中，按请求开始顺序更新缓存。

| 数据与可见比例 | 原始 Range 数 | 4 MiB 命中数 | 4 MiB 命中率 | 32 MiB 命中率 | 4 MiB 下可省下载 / 新写入 MiB |
|---|---:|---:|---:|---:|---:|
| DBpedia 1536 · 1% | 2,987 | 1,811 | 60.63% | 69.33% | 10.62 / 7.07 |
| DBpedia 1536 · 20% | 2,884 | 120 | 4.16% | 7.63% | 0.74 / 17.12 |
| DBpedia 1536 · 100% | 2,705 | 20 | 0.74% | 1.18% | 0.12 / 17.89 |
| 中文维基 1024 · 1% | 3,000 | 2,260 | 75.33% | 75.33% | 8.83 / 2.89 |
| 中文维基 1024 · 20% | 2,727 | 807 | 29.59% | 30.84% | 3.55 / 8.44 |
| 中文维基 1024 · 100% | 2,469 | 474 | 19.20% | 19.64% | 2.50 / 10.21 |

**结论**　固定 1% 可见集合时，每题平均有 18.11 和 22.60 个区间可复用。无过滤 DBpedia 为省约 0.12 MiB 需要写入约 17.89 MiB。优先测小预算、重复访问才写入，以及同题重开。另设变化过滤集合和多租户混跑，检验收益能否保留。

**边界**　原实验每题独立，跨题共享是本次模拟引入的假设。原请求已合并，这个模型没有拆分重叠行，没有模拟目录、校验、驱逐写放大、并发或本地 I/O 延迟。命中率的分母是原始向量 Range 数。表内为 100 题累计值，不能当作实测 HTTP 降幅或延迟收益。

## 四、开发与测试顺序

### 第一批　用现有数据就能开始

**Slice-69 · 真实多段查询基线**　保留之前的单段样本，增加强制 4 段、16 段和生产默认自动切段。记录实际段大小和段数，固定根与段指纹后再做版本对照。先跑普通 SDK，实验路由独立报告，不混算。

- 两套[原件和指纹](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/scripts/krbq_recall_input.py#L17-L25)各取前 99,000 条入库，后 100 题作主集，再用已有 900 题做确认集。后者已有历史结果，不当作新盲测。可见比例 100%、20%、1%，用相同掩码重算逐题 f32 穷举真值。复测未过滤主向量、命名向量、混合、删除、增量覆盖、TTL 与同分。
- 分开报告默认配置和历史 `adaptive_ivf_probes` 开关。[自适应条件](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/engine.rs#L4588-L4600)限单段等特定场景，多段不能假定启用。拆段还可能使[稀疏过滤转为精确直读](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/cache/lazy_rabitq.rs#L906-L935)。逐题记录每段探测、实际精排、精确直读、尾部扫描和全局归并。缺失的计数标为未知。
- **准入**　重现旧单段基线，DBpedia 自适应无过滤精排 Recall@10 ≥ 0.95，中文维基及过滤组保持[原准入](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/docs/COW_MANIFEST_DESIGN.md#probe-recall)。每种新布局报告独立召回、漏召回阶段、总候选放大、请求、下载、尾延迟与峰值。相同布局冷、热及重开结果一致。跨布局差异保留为发现，不能由切段收益推断调度收益。

**Slice-70 · 跨段向量查询受控并行**　[主向量和命名向量的懒读](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/engine.rs#L4621-L4734)逐段等待。按同一快照和可见性计算每段任务，对比 1、2、4 个活跃段。所有段共享每题 4 路 Range、在途字节和 CPU 预算。按稳定顺序归并，保留候选预算与精排规则。

- **准入**　同段逐题 Top-10 的 ID、分数、顺序、探测和精排行数与串行一致，远端请求和下载不增加。验证慢段、取消、错误、过期视图、预算不足回退及资源释放。默认切段与 16 段分别报告冷查 P95。只有满足下文性能门槛才调整默认并行度。

**Slice-71 · 对比精排行的本地缓存策略**　先测[共享内存缓存](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/cache/block_cache.rs#L93-L170)按块类型的命中、驱逐和锁等待，再独立对比不落盘、首次落盘、重复后落盘。复用已有缓存目录与总配额。键覆盖存储身份、不可变对象、代际与物理区间。缓存损坏时丢弃并回源，旁路、加密与清理策略保持一致。

- **准入**　同题、换题、变化过滤、跨进程重开及冷热租户竞争分别测。增加 1、8、32 客户端压力组，逐组固定总预算。验证旧代际、同名列、命名向量、配额耗尽、并发填充和崩溃恢复。1% 重开换题组要求原始向量 Range 下降至少 20% 且 P95 达标。无过滤若写多读少，保留旁路。内存分类配额和磁盘准入分两轮测。

**Slice-72 · 读段前的标量裁剪**　优先评估等值和 IN，先从低基数字段试做，有界精确集合超限后选择 Bloom 或缺省。可选摘要缺失、类型或比较语义不符时保留该段。即使旧段被排除，也要独立处理新段覆盖和墓碑。

- **准入**　对照全扫描，零误排。验证缺失值、空串、数组、否定、混合类型、过期、更新和新旧格式。确定不命中时对应段的索引及正文 GET 为零，区分根与目录请求。报告摘要字节、冷开时间、写入放大和低选择性负载退化。

**Slice-73 · 多词 BM25 按段上界调度**　复用 Slice-56 的全局统计和 Slice-57 的词频、长度信息。先试只排序，再试跳段。使用同一快照的 N、平均长度和各词 DF，按实际评分函数、词频上限、最短文档和字段权重求保守上界。先查高上界段，凑齐有效分支候选后，仅在上界严格小于分支第 K 名时跳过。相等分数仍需比较 ID。

- **准入**　对每个可裁剪段穷举验证上界覆盖实际最高分，处理浮点舍入。覆盖重复词、罕见词搭配高频词、并列、删除、增量和带过滤的查询。无法证明安全的短语、衰减、统计缺失与混合排序保留完整评分。用同批千万条公开文本对照，结果与分数逐题一致，分别记录倒排、长度、正文访问和回填时间。零命中不读正文，明确跳过的段不读倒排页。

### 第二批　验证百万向量和更大规模构建

[默认建段限制](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/compact/chunks.rs#L14-L32)为 25 万行及 256 MiB 逻辑输入，先触及的上限生效。仅按[每个稠密向量及槽位](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/compact/chunks.rs#L167-L174) `4 × dim + 4` 字节估算，1536、1024、768 维每段至多约 43,662、65,472、87,267 条。正文和属性会继续降低容量。99,000 条高维单段使用了实验构建配置。

| 任务 | 目标和验收条件 |
|---|---|
| **Slice-74 · 真实 1M 向量** | [现有百万测试](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-bench/src/bench_1m.rs#L240-L285)使用合成聚类。另取公开 VectorDBBench Cohere Medium 的 100 万条 768 维向量、1,000 道查询和官方近邻文件。先校验版本、许可、行号与距离语义，抽查官方真值，过滤组重算。先测生产多段从导入到可搜的总时间、Recall@10、资源、冷查和热查。保留独立组件实验，验证单段 500,000 与 500,001 条的[分层开关](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/index/vector/ivf_rabitq.rs#L51-L59)，同输入强制平铺与分层另作对照。 |
| **Slice-75 · 可恢复的流式导入** | [当前批量入口](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/crates/kallima-core/src/routed/bulk.rs#L6-L48)按整批保存输入与规范化状态。先限定空 v4 根和唯一 ID 的离线导入，按行组和稳定范围分配工作，遇到重复 ID 明确失败或沿用原有顺序语义。检查点绑定输入指纹、范围、配置及票据。重复执行、乱序完成、崩溃、过期票据、丢回执均不丢不重，失败无部分可见。固定并发和批宽放大输入，列出峰值 RSS 与临时盘，验证内存受批宽和在途工作约束。 |
| **Slice-76 · 让批量导入直接产出可检索索引** | [Slice-67 的 KRUN](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/BENCHMARKS.md#slice-67)支持精确检索，尚未生成 KSEG 全文和 ANN 索引。先全文、后向量，分别通过现有后端接口构建并校验。所有范围完整后一次根条件提交。验证缺段、重传、旧根读者与 GC 并发，根切换前后读者只能看到完整版本。与串行同布局核对文档、全局 BM25、向量精确真值、召回、回填和实际访问路径，防止全扫描被当成索引收益。 |
| **Slice-77 · 分档完成 Slice-54** | 从 1,000 万条真实全文和大量沉睡空间起步，依次独立验收 1 亿、10 亿档。全文、向量和混合负载各自标清真实规模。各档固定资源、工作集和缓存，预先登记延迟、临时盘和积压预算，测持续混写、冷恢复、拆合、故障接管及追平。达到[原准入](https://github.com/SaintBacchus/Kallima/blob/6b2cb96e5c1149eb3ea94d2bcc88daca7b133ada/docs/COW_MANIFEST_DESIGN.md#L391-L395)才勾选对应档。 |
| **Slice-78 · 补真实跨机验收** | 可在独立主机可用时提前开展。用独立故障域重测 Slice-45/46，记录主机失效、网络中断、过期提交、长写入与扩缩容。核对已确认写入、根可达集合、旧段搬迁字节、恢复时间、积压和前台 P99。保留本地多容器结果作对照。 |

**容量前置检查**　百万条 768 维仅原始 f32 就需 2.86 GiB，百万条 1536 维需 5.72 GiB，千万条 1536 维需 57.22 GiB。需另计输入、索引、临时文件、对象存储副本和双版本空间。当前工作区可用约 3.3 GiB，先补空间再跑百万级完整链路。未获取或未核验的新数据保留为待测，禁止重复拼接小集替代真实规模。

## 五、统一验证与停止条件

- **对照方法**　先由 `python3 scripts/dev.py` 识别资源，记录 cgroup、磁盘、构建档位与覆盖项。同一对照固定机器、代码基线、输入指纹、行序、查询、根、随机种子、过滤、缓存和预算。用本地 MinIO 每请求附加 20 ms，沿用 63G 的 8 客户端、每题最多 4 路 Range、强一致和 Top-10 精排。额外直连或并发组单列。构建变化时固定逻辑输入，单独列出物理布局差异。
- **分项测量**　空 SDK 缓存、同题热查、换题、保留磁盘重开、重开复查各自计时，保留操作系统页缓存并注明。单列开库和首次恢复。中继按方法、对象与 Range 记录实际请求和响应字节，包括 LIST 和重试。分别报端到端 P50/P95、召回、RSS、进程读取、缓存写入、CPU 和队列等待。持续负载再报 P99、吞吐和积压收敛。
- **建议性能门槛**　性能改动至少三轮交替先后，逐轮公布同条件配对结果。提前指定主场景。以每轮 P95 相对变化的中位数计，目标降低至少 10%，常规对照 P95 和峰值 RSS 退化均不超过 5%。同时满足每项正确性与资源要求。收益只在窄场景成立时保留显式开关。未达标则保留基线与反例，不扩大默认范围。这些阈值只用于本轮优化验收。
- **回归与故障**　基准原始记录、重算脚本与报告绑定提交。补 CI 显式编译 `experimental-routing` 的外部接口。用可控时钟与固定种子验证取消、限流、回执丢失、代际切换、压实与 GC 交错，失败可重放。实现里程碑执行 `python3 scripts/dev.py cargo test --workspace`、`python3 scripts/dev.py bench` 和相关专项测试。

**执行进展**　Review-8 到 Review-11 已修复。Slice-69 的多段基线显示 DBpedia 的 77 个遗漏近邻均位于没有读到的分区。[Slice-79](REMOTE_RESULTS.md#slice-79) 已验证跨段共享探测，主集与确认集达到 95% 召回。相对每段固定扩探，下载量下降，仍高于关闭扩探时的用量。[Slice-80](REMOTE_RESULTS.md#slice-80) 在相同探测预算下使用 2 位索引，将 DBpedia 主集冷查下载从 24.30 MiB 降至 14.56 MiB。精排召回保持 95.60%，关闭精排后召回下降。[Slice-81](REMOTE_RESULTS.md#slice-81) 在同一份 2 位索引上跨段共享精排，DBpedia 每题请求从 184.35 降至 143.80。热查 P95 仍超出退化预算。三项能力均需显式选择。[Slice-82](REMOTE_RESULTS.md#slice-82) 将 S3 探测页从 128 键提高到 256 键，DBpedia 主场景热查 P95 配对改善 30.79%，代价是每题多下载约 50 KiB 元数据。默认页长保持不变。[Slice-83](REMOTE_RESULTS.md#slice-83) 在相同 256 键页长下协商 gzip 并将 WAL 元数据精简为键名，两组主集同题热查均为一次 LIST，下载减少 97% 以上。延迟收益不稳定，需显式启用并验证目标端点。[Slice-84](REMOTE_RESULTS.md#slice-84) 对相同的查询向量及段视图复用一个共享精排候选窗口，仍需重新验证可见性和精排。DBpedia 热查 P95 六轮配对改善 29.53%，其他场景仍有尾延迟退化，默认关闭。其他优化的对照、准入失败和后续规模限制见[实测报告](REMOTE_RESULTS.md)。

<a id="slice-84-90"></a>

## Slice-84 至 90　从热查尾延迟到规模验收

保留 [Slice-83 的反例](REMOTE_RESULTS.md#slice-83)。下载量、请求数、延迟和资源分开验收。每次只改变待测变量，使用同一批公开输入、查询序列、物理索引和缓存起点。按机器实际规格分配资源，记录显式覆盖值。跨规模或跨机器结果单列。主场景至少三轮交替先后，按轮配对计算变化率，再取中位数。保留失败轮和回退成本，未达标的优化不扩大默认范围。

### Slice-84　强一致热查 P95

- 主场景为 DBpedia 1536 维 99,000 行、100 题，沿用 Slice-82 的 SDK、256 键探测页和 8 客户端。新进程冷查后立即同题热查。本地 MinIO 各请求额外等待 20 ms，2 位 IVF、共享探测与精排、余弦 Top-10、正文和属性投影相同。中文维基 1024 维、两库过滤场景为对照。
- 单独在 1 和 8 客户端下隔离普通、仅 gzip、仅 WAL 分组、分组加 gzip 四组。分离冷查干扰，记录 P50、P95、P99、进程 CPU、排队、LIST、解压和向量扫描耗时。切换题目及并发修改时检查是否误用旧候选。诊断样本不可替代主场景。
- 强读必须重新核对远端状态。未变更且完整单页时每题 1 LIST，热读下载不超过 2 KiB。排序、分数、精排行数和召回逐题一致。目标为相对 Slice-82 主场景热查 P95 降低至少 10%，其余场景 P95 及峰值 RSS 退化不超过 5%。完全相同的重复查询、换题和重开分别报告。命中计算缓存时单列复用次数，扫描计数只记录实际工作。

### Slice-85　冷查 Range 请求

沿用两库主集及过滤查询，按向量目录、分区、原向量、正文细分请求与过读。先评估跨字段相邻区间合并和批次等待，再选择实现。以 DBpedia 冷读总请求减少至少 15%、P95 降低至少 10% 为目标。下载与 RSS 增幅各不超过 5%。逐行验证返回数据和排序，检查短读、失败重试、取消及受限内存下的退化路径。

**执行结果**　[Slice-85 三组对照](REMOTE_RESULTS.md#slice-85)中，旧段只调整读端，DBpedia 请求减少 5.75%，冷查 P95 配对下降 4.12%，未达两项目标。使用同一批 WAL 另行重建，将相邻质心对应的分区放在一起，整体请求减少 28.80%，冷查 P95 配对下降 15.94%，下载和峰值 RSS 分别增加 1.68% 和 0.99%。重建结果单列。两项选项默认关闭，启用写入选项前先升级全部读者。

### Slice-86　受控自适应并发

以相同资源和硬上限下的固定并发为对照。覆盖低延迟、本地 20 ms 和注入抖动，记录 CPU、队列、在途字节、缓存命中及读写公平性。不得突破调用方并发、内存或流量上限。主负载 P95 改善至少 10%，低并发 P95 和 RSS 退化各不超过 5%。取消、限流或负载骤变后能回落，保留固定并发选项。

**执行结果**　[Slice-86 实测](REMOTE_RESULTS.md#slice-86)保持每查询 4 路硬上限。DBpedia 主集冷查 P95 配对下降 1.08%，中文维基上升 16.19%，未达到扩大默认范围的条件。保留固定并发默认值。自适应开关下增加持续首包延迟突升与前台满载时的退让，按限流事件隔离恢复计数。共享调度器的前台读写公平性单测及 MinIO 争用实验单列。

### Slice-87　百万级公开向量验证

接续 Slice-74，优先使用官方 Cohere Medium 百万档。归档输入指纹、去重规则、留出查询和精确真值。对比单段与自动多段、过滤与无过滤、同题与换题。报告构建吞吐、索引字节、恢复、请求及延迟分位。无过滤精排 Recall@10 目标至少 95%，过滤场景相对同条件基线损失不超过 1 个百分点。未取得正式输入时保留缺口，禁止复制小集填充。

**执行结果**　[Slice-87 三轮实测](REMOTE_RESULTS.md#slice-87)使用 GloVe Twitter 100 的 1,183,514 条入库记录。无过滤冷查单段与自动五段 Recall@10 分别为 82.0% 和 90.4%，均低于目标。两个过滤组的召回均无退化。保留默认探测与精排预算，后续需分别检查分区覆盖和候选截断。官方 Cohere Medium 仍缺输入。

### Slice-88　千万级混合负载

使用公开正文和可追溯的配套向量，记录模型、维度及生成成本。固定到达率连续混写至少一小时，覆盖查询、更新、删除、压实、回收与重启。以相同数据的只读对照及原调度混写为基准。抽样核对全文、向量及融合结果，写入回执零丢失，停写后积压可排空，记录前台 P95、P99、恢复峰值及写放大。

**执行结果**　[Slice-88 一小时混写](REMOTE_RESULTS.md#slice-88)每组 120 次读取，两个写入组共 120 条回执，重启及最终复核零丢失。各组有序结果一致，写入排空。原始 100 段只读共享，仅验证增量回收。固定与自适应混写的读 P95 分别为 22.01 和 22.37 秒。进程峰值超过 5 GiB，首次含向量点读和多段向量索引的下载量仍需控制。

### Slice-89　亿级并行构建

同一亿条输入下对比 1、2、4 个工作进程，分开报告固定总资源与逐机扩容。记录读取、建段、上传、发布和回收的耗时与吞吐。验证重试、租约丢失、重复任务及分裂期间有且仅有一次有效发布。目标为等规格双机吞吐至少为单机的 1.5 倍。单机多容器只验协议，不能据此认定跨机扩展达标。

**部分验证**　[Slice-89 容器协议](REMOTE_RESULTS.md#slice-89)的 1、2、4 路压实共使用 84 个独立容器，45 次根发布与幂等重放检查通过。样本仅为 16 条 WikiSplit 记录，工作进程与建库共享主机。尚未取得同一亿条的固定资源与多机扩容实测。

### Slice-90　十亿级验收

接续 Slice-54 与 Slice-78，固定单机内存预算，逐档实测千万、亿、十亿级公开数据。核验恢复、点读和查询均按需读取，无全量正文或向量驻留。在大小空间共存、持续写入、真实跨机接管及 GC 并发下，检查已确认写入、快照隔离、积压和尾延迟。记录目标资源上限及每档成本，超预算、仅模拟或按比例推算均不计为通过。

**部分验证**　[Slice-90 本机千万档](REMOTE_RESULTS.md#slice-90)按 Slice-77 预算复测，11 项通过，进程终止到空闲用时 19.01 秒。混写点读 P99 较历史无编译轮增加 117.69%。本轮仅覆盖全文、点读和接管。亿级与十亿级数据、真实跨机接管、含向量的按需读取和长期并发回收仍需验证。

### Slice-91　低维 IVF 漏召回与受限扩探

Slice-87 的首轮无过滤冷查单段漏掉 180 个真值，其中 155 个所在叶完全未读取。自动五段的对应数量为 96 和 92。优先扩大叶覆盖，分别核对层级目录选择与精排截断的影响。保留原始索引和默认配置。若实现可选倍率，限定低维、余弦、精排、无过滤、无覆盖写入的主向量读取，同时限制总段数、每段探测叶、单批请求、内存及精排行数。超预算明确拒绝，取消时停止后续批次。

沿用 Slice-87 的全部对象、留出题、过滤条件、三轮交替、8 个冷进程、强读和每请求 20 ms 的 MinIO 设置。在同一 Release SDK 上比较默认与 4 倍探测。无过滤的两种布局冷查和换题 Recall@10 均以 95% 为目标。要求同题冷热排序和分数一致，过滤组保持原返回，默认读与旧段兼容。记录原向量精排、访问叶、请求、下载、延迟及 RSS。若达标仍需单列网络代价，不能以召回收益替代延迟及资源门槛。默认不启用扩探。

**执行结果**　[Slice-91 同参对照](REMOTE_RESULTS.md#slice-91)中，自动五段 4 倍探测的冷查和换题召回为 98.4% 和 97.9%，单段 4 倍为 94.9% 和 93.8%，双布局主目标未通过。单段 8 倍补测为 97.8% 和 97.6%，同一题集上冷读请求从 122.67 增至 608.40。默认倍率保持 1。
