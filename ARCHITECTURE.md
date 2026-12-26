# Kallima Architecture Design

> **Kallima** — *Object-Storage-Native Serverless Hybrid Search & Agent Memory Engine*
>
> 取自枯叶蝶属名 *Kallima*：闲置时合翅归隐对象存储、零常驻内存；被唤醒时按需加载、毫秒级响应。

---

## 1. 项目定位与设计哲学

### 1.1 一句话定位

Kallima 是一个开源、**纯嵌入式（Embedded）**、对象存储原生的 Serverless 混合检索与 AI Agent 长期记忆引擎（架构形态对标 **SlateDB / LanceDB Embedded**，多租户冷热能力对标 **Turbopuffer**），面向**海量轻量级 Multi-tenant Namespace（十万～百万级租户 / Agent 隔离）**场景，提供 **Scale-to-Zero** 的极致存储与内存成本。

### 1.2 核心架构原则

1. **嵌入式库优先，零守护进程（Embedded-First, Zero Daemon）**
   - `kallima-core` 直接作为纯 Rust 库链接进宿主应用、AI Agent 运行时、未来 Python/TS SDK（`pyo3`/`napi-rs`）或本地 stdio MCP 工具中，**无需部署和维护独立的数据库 Server 进程**，消除序列化与网络跳数开销。
2. **对象存储是一等持久化存储（Object Storage as Primary Storage）**
   - 所有权威数据（编号不可变 Manifest、WAL、紧凑索引段）均直接持久化在 S3 兼容对象存储或本地目录中。
   - 宿主进程所在的本地 NVMe / 磁盘仅作为**无状态、可丢弃、可随时重建的 LRU 缓存**。
3. **默认 Scale-to-Zero（零常驻内存沉睡）**
   - 未被访问的 Namespace 不占用任何内存数据结构、文件句柄或后台线程。
   - 支持十万～百万级沉睡 Namespace 共存，进程常驻内存仅与**当前活跃（Hot）Namespace 数量**成正比，与总租户数解耦。
4. **无锁乐观并发，拒绝过度设计（Lock-Free OCC over Object Storage）**
   - 引擎内核**不引入**独立 Server、Raft、Etcd、分布式分片调度或集群协调器。
   - 仅依赖所有对象存储与本地文件系统 100% 通用的原子创建原语（`PutMode::Create` / `If-None-Match: *`）实现 WAL 顺序追加与编号 Manifest CAS，天然支持无状态多进程 / Serverless 函数安全共享同一对象存储桶。
5. **复用成熟组件，指标驱动选型，支持随时替换或手搓**
   - 存储抽象复用 `object_store`，全文与向量检索分别通过 **`FullTextBackend`** 与 **`VectorBackend`** SPI 保持严格解耦，v0.1 基于 Suite 1 的低配实测选用 `tantivy-split-v1` 和 `flat-sq8-v1`。开发基准按测试机有效资源选择档位，版本对比固定相同参数，详见 [基准规范](BENCHMARKS.md)。
6. **Agent 记忆原语一等公民与开源合规**
   - 原生支持 **BM25 + 向量检索 + 标量过滤 + RRF 融合排序 + Time-Decay 时间衰减 + TTL 自动遗忘**，以及 Namespace 级毫秒创建与彻底删除；Apache 2.0 协议，兼容 Local FS / MinIO / AWS S3 / Cloudflare R2 / OSS / COS / TOS。

### 1.3 明确的非目标（Non-Goals for v0.1）

为保障单人可维护性与工程收敛，Kallima v0.1 **明确不做**：

- 独立部署的重型网络数据库 Server 守护进程（v0.1 专注纯嵌入式 `kallima-core` 引擎库）；
- 跨 Namespace 的分布式 ACID 事务或 Join 查询；
- 内置多节点共识集群（Raft / Paxos / Gossip）；
- 面向 PB 级单表分析的 OLAP SQL 引擎或内置重型 Embedding 模型推理。

---

## 2. 系统总体架构

### 2.1 嵌入式分层架构图

```mermaid
flowchart TD
    Host["Host Application / AI Agent Runtime / Future Python-TS-MCP Bindings"] --> Engine["KallimaEngine (Embedded Rust API)"]

    subgraph Embedded["In-Process kallima-core (Stateless Compute + Local Ephemeral Cache)"]
        Engine --> NSManager["Namespace Manager (Single-Flight & Lifecycle)"]
        Engine --> QueryPipeline["Hybrid Query Pipeline (Filter + BM25 + Vector + RRF + Time-Decay + TTL)"]
        Engine --> Compactor["Bounded Compactor (Serial on 2C2G)"]

        NSManager --> HotCache["Hot Handle LRU (Read-Only Readers + In-Memory Delta)"]
        NSManager --> DiskCache["Local NVMe / Disk LRU Cache (Ephemeral)"]

        DiskCache --> FT["FullTextReader SPI (Default: tantivy-split-v1)"]
        DiskCache --> VecIdx["VectorReader SPI (Default: flat-sq8-v1)"]
    end

    Engine --> ObjStore["Layer 1 StorageClient (object_store + OpenDAL)"]
    Compactor --> ObjStore
    NSManager --> ObjStore

    ObjStore --> LocalFS["Local Filesystem / In-Memory (Zero-Dep Dev & Test)"]
    ObjStore --> S3["S3 / R2 / MinIO (If-None-Match: *)"]
    ObjStore --> OSS["Aliyun OSS / Tencent COS (x-oss-forbid-overwrite: true)"]
```

### 2.2 多实例扩展与故障恢复模型

- **单进程零运维内嵌**：宿主进程直接 `KallimaEngine::open(config)` 打开本地目录或远端对象存储桶即可读写。
- **多进程 / Serverless 扩展**：多个宿主实例（如按 `namespace_id` 哈希亲和路由的 Serverless Worker）可同时挂载同一对象存储桶。亲和路由最大化本地 NVMe 缓存命中率；即便多个实例短暂并发读写同一 Namespace，`PutMode::Create` 条件写也能严格保证 WAL 与 Manifest 线性化且零数据丢失。
- **无状态自愈**：宿主进程重启或漂移到新机器后，按需从对象存储冷拉取最新 Manifest + `.kseg` + 增量 WAL，在数十毫秒内恢复服务。

---

## 3. 对象存储物理布局

所有数据按 `namespace_id` 严格隔离在独立前缀下，确保租户隔离清晰、物理删除彻底。

### 3.1 对象路径规范（SlateDB 风格全不可变对象布局）

```text
<bucket_or_root>/
└── ns/
    └── <namespace_id>/
        ├── tombstone.json                  # 可选：Namespace 逻辑删除标记（快速拦截读写）
        ├── manifests/
        │   ├── 000000000000.json           # 编号不可变 Manifest（PutMode::Create 原子提交）
        │   └── 000000000001.json
        ├── wal/
        │   ├── 000000000001.wal            # 不可变 WAL 分片（PutMode::Create 原子追加）
        │   └── 000000000002.wal
        └── segments/
            ├── <seg_id_0>.kseg             # L1/L2 基线不可变自描述索引段
            ├── <seg_id_0>.000001.del       # Roaring 风格稀疏/稠密删除位图旁路文件（KDEL + CRC32）
            └── <seg_id_1>.kseg             # L0 轻量增量索引段（零基线重写）
```

> [!IMPORTANT]
> **为什么采用编号不可变 `manifests/{epoch:012}.json` + 双协议 `PutMode::Create` 适配？**
> 1. `object_store::LocalFileSystem` 不支持基于 ETag 的 `PutMode::Update`，因此采用 SlateDB 风格的编号不可变 Manifest（旧版本经宽限期延迟 GC 清理），全链路仅依赖原子创建原语 `PutMode::Create`。
> 2. **阿里云 OSS / 腾讯云 COS 关键协议差异**：阿里云 OSS 的 S3 兼容 `PutObject` 接口对标准 `If-None-Match: *` 返回 `400 NotImplemented`，而是通过原生头 `x-oss-forbid-overwrite: true`（要求 Bucket **关闭版本控制**，冲突返回 `409 FileAlreadyExists`）提供原子不覆盖写入。因此 Layer 1 默认集成 OpenDAL `services-oss` / `services-cos`（`storage-oss` feature，并对 `aliyuncs.com` / `myqcloud.com` Endpoint 自动升级），跨 LocalFS、S3/R2/MinIO、阿里云 OSS 与腾讯云 COS 实现 100% 一致的无锁 CAS 语义。

### 3.2 `manifests/{epoch:012}.json` 结构（v3，兼容 v1 / v2）

当前[清单格式](crates/kallima-core/src/storage/manifest.rs)为 v3。单个 Namespace 的读视图由同一代际内的最新清单和已提交、尚未压实的单流 WAL 共同决定。`segments` 按由旧到新排列，读取 v1 时将 `active_segment` 归一化至 `segments`。代际由存储层绑定，不从清单正文解析物理前缀。

Slice-34 在同一份 GET 响应体上先检查格式，再解码正文并核对空间和编号。顶层 `required_features` 是可省略的字符串数组。v1 至 v3 没有额外必需能力，写出时省略该字段。未知版本、非空的必需能力列表返回不可重试的 `KLM-1007`，字段类型错误或重复按损坏处理（`KLM-5001`）。读取时忽略其他未知可选字段，重新发布时不保证保留这些字段。影响可见性或回收语义的扩展必须声明为必需能力。

以下为省略可选字段的示例。

```json
{
  "schema_version": 3,
  "namespace_id": "agent_user_42",
  "epoch": 7,
  "compacted_wal_seq": 18,
  "segments": [
    {
      "seg_id": "01JFM8K2X9N4V7P3Q8R5T6W1YZ",
      "fulltext_engine": "tantivy-split-v1",
      "vector_engine": "flat-sq8-v1",
      "size_bytes": 1843200,
      "doc_count": 10000,
      "level": 1,
      "del_gen": 2,
      "deleted_count": 14
    },
    {
      "seg_id": "01JFM9A7B3C5D8E1F4G6H2J9KL",
      "fulltext_engine": "tantivy-split-v1",
      "vector_engine": "flat-sq8-v1",
      "size_bytes": 9216,
      "doc_count": 20,
      "level": 0,
      "del_gen": 0,
      "deleted_count": 0
    }
  ],
  "vector_dim": 1024,
  "distance_metric": "cosine",
  "compacted_setsum": [12894712984, 91827391823],
  "pending_gc": [],
  "created_at_ms": 1766000000000,
  "updated_at_ms": 1766012345678
}
```

- `epoch` 随清单提交递增。压实、快照固定和其他元数据变更通过 `PutMode::Create` 争用下一编号。普通写入以条件创建 WAL 提交，无需逐批发布清单。
- `segments`：多段分层 LSM 栈（默认 `max_segments = 4`、`tier_size_ratio = 4`）；当少量文档更新、局部 `Patch` 或删除时，旧基线段 `.kseg` **完全不重写**，仅为其递增不可变删除位图版本号 `del_gen`（`{seg_id}.{del_gen:06}.del`）并追加极小 L0 段，将写放大降低 `50×–750×`。
- `compacted_wal_seq` & `compacted_setsum`：已合并进 `segments` 的最大 WAL 序号与可交换校验和（借鉴 Chroma `wal3`）。
- `pending_gc` 记录被取代的段、位图、已合并的 WAL 和旧清单。超过 `delete_after_ms` 后仍需检查快照保护和提交状态，详见第 6.2 节。

### 3.3 WAL 对象格式（`wal/{seq:012}.wal`）

每次批量写入（Upsert、局部 Patch 或 Delete）生成一个不可变的 WAL 对象：

```text
+---------------------------------------------------------------+
| Magic: "KWAL" (4B) | Version: u16 (2B) | Flags: u16 (2B)      |
+---------------------------------------------------------------+
| Payload Len: u32 (4B) | CRC32C Checksum: u32 (4B)             |
+---------------------------------------------------------------+
| Payload (zstd-compressed or raw JSON/bincode WalBatch)        |
+---------------------------------------------------------------+
```

`WalBatch` 语义结构：

- `seq: u64`：单调递增序号（与文件名一致）。
- `written_at_ms: i64`：写入时间戳（毫秒）。
- `ops: Vec<WalOp>`：
  - `WalOp::Upsert { document: Document }`：包含 `id`, `text`, `vector`, `attributes`, `created_at_ms`, `updated_at_ms`, `expires_at_ms`。
  - `WalOp::Patch { patch: PatchDoc }`：保向量的轻量局部更新（仅修改属性/标签/文本/TTL，重放与 Compaction 时从最新未屏蔽段的 `docs_vec.bin` 无损继承原向量，零 Embedding 重算成本）。
  - `WalOp::Delete { id: String }`：按文档 ID 写入墓碑。

### 3.4 可按需 Range 读取的单对象索引段格式（`segments/{seg_id}.kseg` v2 `KSG2` + `docs.kcol`）

**为什么采用单对象索引容器（`.kseg v2`）而非传统 `tar.zst`？**
对象存储冷启动既要控制 **TTFB 与请求次数（RTT）**，又要避免在 `count` / `aggregate` / `scan` / `get` / 纯 BM25 等冷查询上白白下载几十 MB 的浮点向量。Slice 5 将 `.kseg` 升级为受 Parquet/Vortex 启发的 **`.kseg v2` (`KSG2`) 尾部索引容器**（并 100% 向后兼容历史 `.kseg v1` `tar.zst`）：

```text
<seg_id>.kseg (KSG2 v2 Indexed Container — 尾部 24B 固定 Trailer + JSON Footer)
├── [Entry 0] seg_meta.json   # 自描述段元数据（Raw，schema_version=2、engine_id、维度、度量）
├── [Entry 1] docs.kcol       # 面向检索的轻量列式存储（KCOL + Zstd）：
│                              #   - O(1) mmap 打开（零 JSON 行解析）
│                              #   - 字符串/多标签字典编码 + 稀疏/稠密倒排 Bitmap 索引（D <= 4096）
│                              #   - 数值列（I64/F64）按 256 行分块 ZoneMap 裁剪 + 独立 256 行文本分块
│                              #   - 原生支持列裁剪 scan、字典计数 aggregate 与混合类型 Mixed 兜底
├── [Entry 2] ft.idx          # 不透明全文索引单文件（Zstd/TarZstd，默认 tantivy-split-v1）
├── [Entry 3] vec.idx         # 不透明向量索引单文件（Zstd，默认 flat-sq8-v1 / ivf-sq8-v1）
├── [Entry 4] docs_vec.bin    # 无损原始 f32 向量二进制旁路文件（KDVC + Zstd(1)，按需懒加载）
├── Footer JSON               # 各 Entry 的精确字节偏移、压缩长度、编码与 CRC32 校验和，可选 docs_ranges 帧目录
└── Trailer (24B)             # "KSG2" | version=2 | footer_offset | footer_len | footer_crc32
```

> [!NOTE]
> **组件级懒加载与合并 HTTP `Range` 冷查询（`SegmentNeeds`）**：
> 1. **小段（`<= 64 KiB`）或全量混合查询（`SegmentNeeds::ALL`）**：单次整对象 `GET`（首次打开带代际标记的单段空间，通常为 `1 LIST + 3 GETs`，分别读取代际、Manifest 和段。缓存命中代际后可省去一次 GET）；
> 2. **大向量段（`> 64 KiB`）的按需局部冷查询**：直接利用 `Manifest` 中记录的 `size_bytes` 发起 1 次尾部 `4 KiB` 有界 `Range`（免 `HEAD`、跨 S3/OSS/COS/R2/LocalFS 100% 通用）解析 Footer，再将所需相邻 Entry（间隔 `<= 8 KiB`）合并为最少次数的有界 `Range GET` 并增量落盘缓存：
>    - 冷态 `count` / `aggregate` / 列裁剪 `scan` / `get(include_vectors=false)`：仅拉取 `Footer + docs.kcol`，直接经内置 Bitmap/ZoneMap 求值，**节省 `99.1%` 对象存储下行流量**（`10 KiB / 1,193 KiB`）；
>    - 冷态纯 `BM25` 先取文档元数据和需要的全文索引。带 `docs_ranges` 的段只补读最终命中的正文页。旧段仍取完整 `docs.kcol`，默认全文后端可将相邻的 `docs.kcol + ft.idx` 合并为单次 Range；
>    - 冷态带过滤量化向量检索（`rerank_exact=false`）：过滤直走 `docs.kcol` Bitmap/ZoneMap，跳过 `ft.idx` 与 `docs_vec.bin`，**节省 `77.6%` 流量**；
>    - 后续在同一热句柄上切换更重查询（如升级 BM25 -> Vector -> 无损 `f32` 重排）时，仅增量 Range 补齐缺失组件，绝不重复下载已缓存文件。

---

## 4. 写入、一致性与并发模型

### 4.1 无锁 Conditional Put WAL 写入流程

Kallima 不维护分布式锁服务，而是借助对象存储的 **Conditional Put (`PutMode::Create`: S3 `If-None-Match: *` / OSS `x-oss-forbid-overwrite: true`)** 实现乐观并发控制（OCC）：

```mermaid
sequenceDiagram
    participant Caller as Host App / Agent
    participant Engine as KallimaEngine
    participant Obj as Object Storage

    Caller->>Engine: engine.upsert(ns, docs)
    Engine->>Engine: Ensure Namespace Loaded (Single-Flight Hydrate if Dormant)
    Engine->>Engine: Acquire Local Per-NS Write Mutex
    Engine->>Obj: LIST generation, manifest epoch and WAL positions
    loop OCC Retry with Decorrelated Micro-Jitter (max 32 attempts)
        Engine->>Engine: next_seq = local_latest_seq + 1
        Engine->>Obj: PUT wal/{next_seq:012}.wal (PutMode::Create)
        opt Lost PUT response or 409 / 412
            Engine->>Obj: GET the same generation and WAL sequence
            Obj-->>Engine: Compare frame, append_id and checksum
        end
        alt Created or identical frame recovered
            Engine->>Obj: LIST and verify generation and WAL visibility
            break Position cannot be confirmed
                Engine-->>Caller: Concurrent modification or storage error
            end
            Engine->>Engine: Apply WalBatch to Local DeltaOverlay & Update latest_seq
            Engine-->>Caller: WriteResult { wal_seq, affected_count }
        else Verified different winner
            Obj-->>Engine: Conflict (Another writer committed next_seq)
            Engine->>Obj: Refresh log positions and GET missing WALs / Manifest
            Engine->>Engine: Replay Missing WALs into Local State
        else Cannot establish the outcome
            Engine-->>Caller: Error without advancing to another sequence
        end
    end
```

### 4.2 关键设计细节

1. **单节点内串行、跨节点 OCC 兜底**：
   - 同一计算节点内，每个活跃 Namespace 持有轻量级异步写锁（`tokio::sync::Mutex`），避免本机并发写入产生无谓的对象存储冲突；
   - 新追加的 WAL 在 CRC 保护的载荷内带有可选的 `append_id`，旧 WAL 仍可读取。一次条件创建的所有传输重试复用同一帧。响应丢失或条件冲突时回读原键，只有完整帧相同才能认领该次提交。冲突后未发现对象时可按原键和原帧再试一次。只有确认其他写者获胜才重新计算批次。调用方重新发起的独立请求拥有新的标识。
   - 每个写入批次会在条件创建前刷新远端水位、主向量维度和配额，创建后再检查代际和 WAL 可见性。若并发 GC 已经回收该序号，只有压缩水位与本批相同且累计 `Setsum` 匹配时才确认成功。结果无法确认时返回错误，调用方应先读取最新状态，再决定是否重试非幂等操作。
   - 初代空间通过条件创建 `ns/{ns}/generation` 选定唯一 ULID，旧版无标记空间和旧 WAL 保持可读。删除后按第 6.3 节的代际标记选择存储前缀。WAL 和分页令牌记录代际。同一操作的清单、段、位图、WAL 和本地缓存均绑定该操作最初读取的代际。发现代际不符的 WAL 时停止重放。
2. **异构微批合并（Group Commit，`[write].group_commit_ms`）**：
   - 当配置 `group_commit_ms > 0`（如 `5–20 ms`，默认 `0 ms` 直写）时，同一 Namespace 在窗口期内并发到达的 `upsert`、`patch` 与 `delete` 自动通过**按需派生、空队列自动退出的无常驻协程（Ephemeral Flusher，沉睡租户 0 协程/0 内存）**合并为单次对象存储 Conditional Put WAL（触发 `group_commit_max_ops` 默认 256 或 `group_commit_max_bytes` 默认 `1 MiB` 时提前刷盘），可将高频写入的对象存储 `PUT` 费用与 OCC 冲突降低 `10×–256×`；
   - **单调用方校验隔离与取消安全**：合并批内维护线性化状态叠层，单个异常请求（如 `DimensionMismatch`）仅向该调用方返回错误，绝不污染同批健康写入；单个调用方提前 cancel 亦不会阻塞同批其他等待者；`delete_namespace` 立即唤醒休眠中的 Flusher 快速失败。
3. **`DeltaOverlay` 堆内存精确计量与同步背压（Memory Backpressure）**：
   - `DeltaOverlay` 在每次 `Upsert` / `Patch`（含向量加载）/ `Delete` 上以 $O(1)$ 精确维护 `estimated_heap_bytes`（并在 `metrics().cache.delta_heap_bytes` 实时暴露）；
   - 在获取写锁前按估计大小触发同步压缩。获得锁并刷新后，仅对本批涉及的键模拟变更，在发送 WAL 前按净增加量预留内存。单租户上限 `max_delta_bytes_per_ns` 默认 `16 MiB`，全局上限 `max_total_delta_bytes` 默认 `64 MiB`。无法容纳的批次返回 `KLM-3002`。并发写入中的预留也占用全局额度，失败时自动释放。这里统计文档、边和删除标记的估计常驻字节，进程 RSS 还包括序列化缓冲、分配器和其他开销。
   - 热句柄、历史读句柄、Delta、已知大小的在途 I/O 和压缩构建预算均要求内存预留成功。热句柄和压缩构建使用估算值，未预知大小的整对象读取不会预先计入 I/O 预算。
4. **一致性级别（Query Consistency）**：
   - **`strong`（默认）** 在查询前核对代际、最新清单和 WAL 水位。原生 S3 使用单页 LIST 探测，[io.s3_head_page_keys](docs/COW_MANIFEST_DESIGN.md#s3-head-page) 默认 128，范围 1–1000。单页能容纳全部匹配键时，每次强读重新列出该页。提高上限可以减少往返，但会增加热读的元数据下载。若响应被截断，按代际分别读取 WAL、清单和控制对象。只有有序 S3 首次探测覆盖初始代控制键并已进入规范 WAL 前缀时，才能续读该页之后的 WAL。无论是否续读，都在 WAL 扫描完成后重新读取清单并核对控制对象。对按字典序返回的 S3，请求从 `ns/{ns}/g` 之后开始，覆盖 `g/`、`generation`、`incarnations/`、`manifests/`、`tombstone.json` 和 `wal/`。
   - [精简 S3 探测页](docs/COW_MANIFEST_DESIGN.md#compact-s3-head)由 `io.s3_compact_head` 显式开启。只有命名空间探测页请求 gzip。对初始代已有清单的热读，可用 `.wal` 分隔符按序号返回 WAL 键名，完整页仅用于证明没有更新。截断、歧义或变更仍走常规发现流程，写入确认与回放不使用分组结果。
   - 大空间的热刷新从本地水位附近读取，先查 WAL 再核对清单，避免在压缩回收前读到旧清单、回收后又漏读 WAL。代际、墓碑状态或清单版本变化时重新读取该代的完整日志位置。只在内存保留有界的扫描策略提示。较多的定向请求可以减少大前缀的分页和响应量，额外往返仍需按目标网络评估。
   - GC、孤儿扫描和完整性检查使用完整对象清单，不使用热刷新游标。快速校验（`verify_checksums=false`）读取清单，检查 WAL 序号、段与删除位图的引用和存在性。它不会下载这些数据对象，无法发现内容损坏。深度校验仍会读取数据并校验内容。
   - **`eventual`（低延迟模式）**：在可配置窗口（如 5 秒）内直接信任本地缓存执行查询，**零对象存储网络 RTT**，适合高频对话读取场景。
5. **崩溃恢复与幂等性**：
   - 写入 API 在条件创建成功或回读确认同一帧后，继续核验当前代际与 WAL 位置，确认可见性后才向客户端返回成功。
   - WAL 对象一旦写入即不可变，节点崩溃重启不会损坏已提交数据。

---

## 5. 冷热分离与本地磁盘 LRU 缓存

这是 Kallima 实现 **Scale-to-Zero** 的核心机制。

### 5.1 Namespace 生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> Dormant: Idle / New Namespace
    Dormant --> Hydrating: Incoming Request (Single-Flight)
    Hydrating --> Hot: Manifest + .kseg + WALs Ready
    Hydrating --> Dormant: Load Error / Not Found
    Hot --> Warm: Idle Timeout (Unload RAM Handles & mmap)
    Warm --> Hot: Incoming Request (Reopen Local Files, <2ms)
    Warm --> Evicting: Disk Cache High Watermark (LRU)
    Evicting --> Dormant: Remove Local Directory
    Hot --> Dormant: DELETE Namespace
    Warm --> Dormant: DELETE Namespace
```

### 5.2 四层状态定义与内存占用

| 状态 | 本地磁盘文件 | 进程内存占用 | 唤醒路径与典型延迟 |
| :--- | :--- | :--- | :--- |
| **Dormant（沉睡）** | 无 | **0 Bytes** | 对象存储 GET manifest + `.kseg` + WAL -> 解包 -> 打开（Local FS < 25ms，同区 S3/R2 约 50–150ms） |
| **Hydrating（唤醒中）** | 下载解包中 | 临时缓冲 | Single-Flight 合并并发请求，避免同一租户被重复拉取 |
| **Warm（温缓存）** | 保留在 NVMe | 仅极小元数据条目（< 200B） | 直接打开本地已解包 Tantivy/向量文件（< 2ms） |
| **Hot（热服务）** | 保留在 NVMe | 打开的 Tantivy Reader + 向量缓冲 | 内存直查（P99 < 5–15ms） |

### 5.3 防击穿与缓存淘汰策略

1. **Per-Namespace Single-Flight**：
   - 维护一个轻量的 `inflight_hydrations` 映射表（`HashMap<NamespaceId, Arc<Notify / OnceCell>>`）。当 100 个并发请求同时命中一个沉睡的 Namespace 时，只向对象存储发起 1 次拉取，其余 99 个请求挂起等待并共享结果。
2. **双维度容量治理与后台自动休眠**：
   - **Hot 句柄数上限**（`max_hot_namespaces`，2C2G 默认 64）+ **后台空闲收割协程**（`idle_unload_secs`，默认 45s，持有 `Weak<EngineInner>` 随引擎 `Drop` 自动退出）：超过阈值或空闲超时立即关闭 Reader 与 `mmap` 句柄，降级为 Warm 态（0 额外 FD、释放内存页）。
   - **本地磁盘缓存上限**（`max_disk_bytes`，默认 2 GiB）：按文件跟踪数据块和元数据。全文懒加载块成功原子落盘后按路径增量记账，按逻辑命名空间汇总各代目录，立即执行预算检查。优先淘汰冷数据块，再处理热空间中可以重新拉取的块。固定空间与在用的必要文件受保护，必要时会超过预算。并发等待同一块的读取者可以共享已取回的结果，即使该文件已被逐出。
3. **写路径的原子目录切换与并发刷新串行化**：
   - 下载并解包 `.kseg` 时始终先写入临时目录 `.tmp_{seg_id}_{nanos}`，全量边界与魔数校验通过后再 `rename` 原子就位；
   - Hot 态增量追赶（`refresh_if_needed`）慢路径与 `delete_namespace` 均串行获取单租户 `write_lock` 并检查原子 `deleted` 墓碑位，彻底消除读写交错导致的本地 `DeltaOverlay` 覆盖或僵尸句柄竞态。

---

## 6. 多段分层 LSM Compaction、删除位图与孤儿回收

为彻底消除大基线段在高频小批量更新/删除下的写放大与内存峰值，Kallima 采用**有界多段分层 LSM（Tiered LSM）+ Roaring 风格按段删除位图（`KDEL`）+ 崩溃孤儿扫描器**。

### 6.1 触发条件与几何分层策略

满足以下任一条件时调度单 Namespace Compaction（通过 `Semaphore(compaction.concurrency)` 限流，2C2G 默认为 `1`）：

- 未合并 WAL 文件数 `>= wal_count_threshold`（默认 `16`）；
- 未合并 WAL 总字节数 `>= wal_bytes_threshold`（默认 `4 MiB`）；
- 显式调用 `engine.compact(ns)`（分层合并）或 `engine.compact_full(ns)`（强制全量合并为单一干净 `.kseg`）。

**几何后缀选择规则（Suffix Split Selection）**：
设当前有序段栈为 `[S_0, ..., S_{k-1}]`（由旧到新），Compactor 自动寻找最大切分点 `split_idx`（优先最小化重写范围）：
1. 前缀段 `S_0..S_{split_idx}` 的引擎 ID 未变更且墓碑占比 `< 25%`（一旦某段被删除/覆盖超过 `25%`，自动纳入后缀物理重整回收空间）；
2. 合并后总段数 `<= max_segments`（默认 `4`，严格限制查询扇出上限）；
3. 相邻层存活文档数满足几何比例：`live(S_{split_idx - 1}) >= tier_size_ratio * live(merged_suffix)`（默认 `tier_size_ratio = 4`）。

### 6.2 原子 Compaction 协议（`KDEL` 删除位图 + 低内存后缀流式合并 + Manifest CAS）

1. **零反序列化前缀元数据打开**：对所有现有段仅打开 `mmap` 头索引 `MmapDocStore` 与当前 `DeletionBitmap`（未合并的前缀段 `0..split_idx` **绝不**把 `docs.jsonl` 或 `docs_vec.bin` 反序列化进堆内存）。
2. **连续性与可交换校验和（`Setsum`）门禁**：
   - 严格校验待合并 WAL 序号从 `compacted_wal_seq + 1` 起连续无断洞；遇到 `WalOp::Patch` 时仅按需 `mmap` 读取单条目标文档及原向量；
   - 当本地 Hot `DeltaOverlay` 已同步到 `target_seq` 时，交叉比对远端 WAL 累计 `Setsum` 与内存 `Setsum`。
3. **三类零/微写放大快路径**：
   - **纯 GC 快路径**：无新增数据变更、仅清理到期 `pending_gc` 时，`0` `.kseg`、`0` `.del` 上传；
   - **纯删除 / 纯 TTL 遮罩快路径**：当 WAL 仅包含删除或段内 `< 25%` 文档 TTL 过期时，**构建 `0` 个 `.kseg`**，仅上传几十字节的 `{seg_id}.{new_del_gen:06}.del` 位图（`KDEL` 魔数 + 16-bit 高低位稀疏 Array / 8 KiB Bitset 自动晋升 + CRC32）；
   - **增量 L0 刷盘**：小批量更新/写入仅将新文档打包为微型 L0 `.kseg`，同时更新旧段 `.del` 位图屏蔽被覆盖行；本地 Hot 句柄刷新时**原地复用未变基线段的 `Arc<OpenedSegment>`（零 `mmap` 抖动）**。
4. **编号 Manifest 原子 CAS 提交与失败自清理**：
   - 删除位图优先用本次提交的基准 epoch 编号。如果该编号已占用，或分支继承了更大的位图编号，则随机分配高位编号并条件创建。这样延迟清理的旧路径不会与后续版本的位图重合。
   - 仅有 WAL 时，首个元数据写入、压缩和孤儿清扫竞争同一份 epoch 1 清单。没有 WAL 的新空间仍可先创建 epoch 0 元数据。
   - 先上传新 `.del` 与新 `.kseg`，再以 `PutMode::Create` 抢占 `manifests/{epoch+1:012}.json`。每次提交携带唯一的 `commit_id`。若响应丢失，读回该版本并核对完整提交内容。内容吻合时视为成功，确认其他提交已占用该版本后才回滚本次上传。结果无法确认时保留产物供可达性扫描处理。
5. **宽限期延迟垃圾回收（Grace Period GC）与崩溃孤儿扫描（`sweep_orphans`）**：
   - 正常取代的旧 `.kseg`、旧 `.del`、旧 Manifest 与已合并 `.wal` 经 `pending_gc` 宽限期后物理删除；
   - 清单提交后再次 LIST 确认可见代际和最新 epoch，确认失败时不执行物理删除。GC 读取有效固定快照的清单失败时中止。恢复操作和预演都要求目标清单、段和位图仍在当前清单、待回收队列或有效固定快照的保护范围内。对象仍存在并不能证明它可以安全恢复。
   - 孤儿扫描用一次 LIST 取得候选和当前代际，再计算受保护对象。若有当代对象待删，先条件提交一份数据视图不变的新清单，保留上个版本并再次 LIST 确认。并发压缩和清扫只允许一个提交者获胜。若清扫先提交，压缩方可基于未删除的 WAL 重试。预演和空清扫均不发起写入。

**限流范围**　`max_qps` 和 `max_egress_bytes_per_min` 在单个引擎实例内分别按 1 秒和 60 秒滑动窗口执行。多进程部署需要在入口另做全局限流。计量 LRU 淘汰、账单导出不会重置活动窗口。每类窗口最多保留 `2 × usage_max_tracked_namespaces` 个租户，精度为毫秒。满载后先释放已过期的窗口。若无法为新的限流请求分配窗口，或已下载的字节因容量耗尽无法可靠归属，系统会保守拒绝无法安全计量的请求并返回 `KLM-3002`。

**分页与分支的一致性**　`ReadSnapshot` 记录读取位置，不会自动固定历史对象。重建视图时，若指定的 Manifest 或任一必需 WAL 已被回收，返回 `KLM-1006`，调用方应从第一页重新扫描。分支克隆检查源版本、连续 WAL 和源空间代际，在目标前缀独占创建 `tombstone.json`，直到全部产物和目标 Manifest 成功提交才解除隔离。若复制中断且无法确认提交结果，目标仍被隔离。确认该目标是废弃的分支后，可用 `delete_namespace` 清理并重新克隆。

### 6.3 命名空间删除与同名重建

1. `delete_namespace(ns)` 先确定待删除的代际，再通过条件创建 `ns/{ns}/incarnations/{n:020}` 原子切换到下一代。首次删除时 `n = 1`。同一代的多个删除请求争用同一个编号，物理回收只涉及更早的代际。清理前必须在对象列表中确认目标编号或更高的代际标记存在。S3 的 409 冲突可能发生在标记落盘之前，无法单独证明代际已经切换。
2. 初代仍使用原有 `ns/{ns}/` 布局。重建后，读写选择最大编号对应的 `ns/{ns}/g/{n:020}/` 子目录。清单里的相对键仍使用逻辑空间名，删除时按清单所属代际解析。新旧空间即使重复使用相同的 WAL 序号或 epoch 也不会访问同一个对象。
3. 清理后保留最新编号的控制对象。仅有控制对象的空间不会出现在 `list_namespaces` 中。迟到的旧请求可能在清理结束后留下不可见对象，可通过 `sweep_orphans(ns, min_age_secs)` 清理。不要手动删除最新代际标记。迁移和备份需要保留该标记。
4. 升级时先停止旧客户端的写入、压缩和清扫，再切换全部读写实例。旧客户端不了解重建后的布局，不能与新客户端混用。

### 6.4 未来扩展边界（P1 提案）

当前相邻清单可复用同一代际内未改动的段。`branch_namespace` 会将所需对象复制到目标空间，删除源空间不会使目标失去这些文件。普通 S3 复制接口也不保证共享底层块。

拟议的 [COW Manifest 与在线写入分片](docs/COW_MANIFEST_DESIGN.md) 将写入分区、存储段和构建进程分别扩展。低负载空间保留 v3 单流路径。分片空间在同一代际内共享历史段和封存 WAL，逻辑切换无需搬迁历史段，物理重写由后台按预算执行。每个读视图按物理段去重，回收依据所有受保护根的可达对象并集。

这一协议尚未上线。首次迁移必须封住旧 WAL 的直接追加路径。分片模式下，跨片批次与路由变更争用同一个根提交槽。前者可并行上传载荷，发布仍按 Namespace 串行排序。独立写入提交和跨空间共享都有额外的一致性要求。

---

## 7. 混合检索与 Agent 记忆原语

### 7.1 文档与记忆数据模型

```rust
pub struct Document {
    pub id: String,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    pub attributes: BTreeMap<String, AttrValue>, // String | I64 | F64 | Bool
    pub created_at_ms: i64,                      // 默认写入时间，支持显式指定历史记忆时间戳
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,              // TTL 绝对过期时间戳（None 表示永不过期）
}
```

### 7.2 混合检索执行流水线（含两阶段 `docs_vec.bin` 无损 `f32` 重排）

```mermaid
flowchart LR
    Req["Query Request (text, vector, filter, top_k, rerank_exact)"] --> PreFilter["1. TTL Gate (expires_at > now) + Scalar Filter"]
    PreFilter --> BM25["2a. Bilingual Bigram/Word BM25 (Top N)"]
    PreFilter --> Vec["2b. SIMD Quantized Vector Search (Stage-1 Oversample)"]
    Vec --> Rerank["2c. Zero-Alloc Lossless f32 Rerank (docs_vec.bin mmap + AVX2/NEON)"]
    BM25 --> RRF["3. Score-Calibrated RRF Fusion"]
    Rerank --> RRF
    RRF --> Decay["4. Time-Decay Rescoring (Optional Half-Life)"]
    Decay --> TopK["5. Final Sort, MmapDocStore Hydrate & Return Top-K"]
```

- **两阶段无损 `f32` 重排（`rerank_exact = true`，默认开启）**：
  - 对量化向量索引（`flat-sq8-v1`、`flat-f16-v1`、`ivf-sq8-v1`），Stage-1 放大召回 `max(candidate_k * 2, 128)` 条候选，Stage-2 直接通过 `MmapDocStore::score_doc_exact` 在已 `mmap` 的二进制无损 `docs_vec.bin`（`KDVC`）字节切片上以硬件 SIMD 单遍计算精确 IEEE-754 `f32` 相似度（零堆分配、零 JSON 解析）；
  - 既保留 SQ8/IVF 1/4 内存体积与亚毫秒级粗排速度，又消除跨段与 `DeltaOverlay` 的量化分差，将真实百炼 `text-embedding-v4` (`1024d`) 召回从 `0.962` 拉升至 **`1.0000`**（`max_f32_err = 1.79e-7`）。

### 7.3 标量过滤与 TTL 一致性

- **TTL 硬过滤**：无论是否已执行 Compaction，查询阶段**必定**强制过滤 `expires_at_ms.is_none() || expires_at_ms > now_ms`，保证“逻辑上立即遗忘，物理上由 Compaction 异步回收”。
- **支持的过滤算子**：
  - 比较：`Eq`, `Ne`, `Gt`, `Gte`, `Lt`, `Lte`, `In`, `Contains`, `ContainsAny`, `ContainsAll`
  - 逻辑组合：`And`, `Or`, `Not`
- **增量 `DeltaOverlay` 融合**：
  - 未被 Compaction 的增量 WAL 在本地内存中以轻量 `DeltaOverlay` 叠加在只读基础 Segment 之上；查询阶段自动跳过已被增量覆盖或删除的旧段文档 ID，并与增量层的实时双语 BM25 / SIMD 精确向量分数统一融合，保证写入、更新、删除毫秒级立即可见。

### 7.4 分数校准 RRF 融合排序（Score-Calibrated RRF）

当同时传入 `text` 与 `vector` 时，分别从双语 BM25（英文词干 + 中文停用字切分 Bigram，抑制单字高频噪声）与向量检索各召回 `candidate_k = max(top_k * 4, 64)` 条候选，并使用**分数置信度校准的 Reciprocal Rank Fusion (Score-Calibrated RRF)** 融合：

$$\text{score}_{\text{RRF}}(d) = \frac{w_{\text{bm25}} \cdot \gamma_{\text{bm25}}(d)}{k + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{vec}} \cdot \gamma_{\text{vec}}(d)}{k + \text{rank}_{\text{vec}}(d)}$$

KRBQ 参与多路融合时，Range 与 mmap 在同一读视图上使用相同的分区探测配置、可见性判断与候选排序。各段各向量空间在开启精排且存在无损向量时最多保留 `max(2 × candidate_k, 128)` 条近似候选，按原始 f32 行重排。关闭精排时最多保留 `candidate_k` 条近似候选。每路合并各段与增量后取前 `candidate_k` 条参与融合。以 Top-10 为例，向量第 45 名仍能为一篇全文命中文档贡献分数。分区覆盖和过滤会限制实际候选数，ANN 不保证穷举召回。单独查询一个向量空间时继续使用原有的自适应精排预算。

- 默认基础参数：$k = 60$，$w_{\text{bm25}} = 1.0$，$w_{\text{vec}} = 1.0$（支持请求级覆盖）。
- **为什么引入置信度校准因子 $\gamma$？**
  - 在跨语言检索（如英文提问检索中文记忆）或自然语言长句问询中，标准纯排名 RRF 会给“仅偶然撞上 1 个低区分度通用词的 BM25 第 1 名”赋予与“余弦相似度高达 `0.75` 的向量第 1 名”完全相同的权重；
  - 当 BM25 最高分处于弱单字/弱单词匹配区间且无显著首位领先优势时，$\gamma_{\text{bm25}}$ 自动下调（`0.38`），避免词面噪声压过跨语言语义匹配；而对精确工单号/错误码/多词短语命中保持 $\gamma_{\text{bm25}} = 1.0$；当向量余弦相似度较高（`>= 0.45`）时，$\gamma_{\text{vec}}$ 平滑增益至 `1.0–1.45`。在新加坡百炼 `text-embedding-v4` 双语真云评测中，该机制将混合检索 `Hit@1` 提升至 **`88.0%`**（`Recall@10 = 96.0%`），显著优于单路 BM25（`70.0%`）与单路向量（`72.0%`）。
- **单路退化**：
  - 仅传 `text`：直接返回 BM25 排序分数；
  - 仅传 `vector`：直接返回向量相似度分数（Cosine / Dot / L2）；
  - 二者均不传（纯过滤列举）：按 `updated_at_ms` 倒序返回满足 Filter 与 TTL 的文档。

### 7.5 时间衰减（Time-Decay）打分公式

Agent 长期记忆天然偏好近期事实，但不能让较早的高相关性核心记忆被彻底抹杀。Kallima 内置基于半衰期（Half-Life）的平滑指数衰减：

$$\text{decay}(\Delta t) = 2^{-\frac{\Delta t}{H}}$$

$$\text{score}_{\text{final}}(d) = \text{score}_{\text{base}}(d) - |\text{score}_{\text{base}}(d)| \cdot \alpha \cdot (1-\text{decay}(\Delta t))$$

对于非负分数，该公式等价于原来的乘性衰减。对负余弦、负点积和负平方距离，衰减会进一步降低得分，从而让相同相关度的新记忆优先。

其中：
- $\Delta t = \max(0, t_{\text{now}} - t_{\text{ref}})$，$t_{\text{ref}}$ 默认取 `updated_at_ms`（可配置为 `created_at_ms`）；
- $H$ 为半衰期（`half_life_secs`，例如 7 天 = `604800` 秒）；
- $\alpha \in [0, 1]$ 为时间衰减权重（`decay_weight`，默认 `0.0` 即不启用；推荐记忆场景设为 `0.3`–`0.5`，既提升近期记忆排序，又为历史高相关记忆保留保底权重 $1 - \alpha$）。

### 7.6 严格分层设计与可插拔索引 SPI（支持随时替换或自研内核）

为确保未来可以低成本切换全文/向量引擎（甚至按现实业务需求自研轻量专用索引），Kallima 在代码与持久化格式两个层面实行**严格分层，禁止底层具体实现类型向上层泄漏**：

```text
Layer 4: 嵌入式引擎门面与编排层 (engine / query / compact)
   │  对外暴露零网络依赖的 KallimaEngine Rust API；内部仅依赖下层 Trait
Layer 3: 生命周期与分层缓存层 (cache: Single-Flight / Hot LRU / Disk LRU)
   │  将 Segment 视为不透明产物，通过 EngineRegistry 工厂按 engine_id 打开
Layer 2: 可插拔索引 SPI 层 (index::spi)
   │  ├── FullTextBackend + FullTextReader  (Tantivy Split / SQLite FTS5 / 自研 BM25)
   │  └── VectorBackend   + VectorReader    (SIMD Flat / K-Means++ IVF-SQ8 / USearch / 自研 ANN)
Layer 1: 对象存储与持久化层 (storage: object_store / Numbered Manifest CAS / WAL / .kseg / KDEL)
Layer 0: 领域模型与基础契约层 (types / error / clock / config / simd: AVX2+FMA+F16C & NEON)
```

核心 SPI 契约分为**构建工厂（Backend）**与**只读查询句柄（Reader）**分离，强制将“建索引重内存路径”与“只读热服务轻内存路径”彻底隔离：

```rust
pub trait FullTextBackend: Send + Sync {
    /// 写入 seg_meta.json 的稳定引擎标识，如 "tantivy-split-v1" / "sqlite-fts5-v1"
    fn engine_id(&self) -> &'static str;
    /// 仅在受控 Compaction 阶段调用：将规范文档集构建为目标路径下的不透明索引产物
    fn build(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact, KallimaError>;
    /// 在冷/温唤醒阶段以只读方式打开产物，返回轻量查询句柄
    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>, KallimaError>;
}

pub trait FullTextReader: Send + Sync {
    fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>, KallimaError>;

    /// 返回满足标量过滤 + TTL 的文档集合，供 VectorReader 做前置过滤
    fn evaluate_filter(
        &self,
        filter: Option<&Filter>,
        now_ms: i64,
    ) -> Result<DocFilterSet, KallimaError>;
}

pub trait VectorBackend: Send + Sync {
    fn engine_id(&self) -> &'static str;
    fn build(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact, KallimaError>;
    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>, KallimaError>;
}

pub trait VectorReader: Send + Sync {
    fn dim(&self) -> usize;
    fn metric(&self) -> DistanceMetric;
    fn len(&self) -> usize;
    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<VectorHit>, KallimaError>;
}
```

- **零停机平滑切换机制（`EngineRegistry` + 自描述段元数据）**：
  - 每个 `.kseg` 内的 `seg_meta.json` 明确记录 `fulltext_engine` 与 `vector_engine` ID，并保留原始规范文档 `docs.jsonl` 与无损二进制向量边车 `docs_vec.bin`。
  - 更换或自研新引擎后，只需在 `EngineRegistry` 注册新 Backend 并将其设为默认写入引擎；历史旧段仍由旧 `engine_id` 只读打开，下一次 Compaction 时自动无损重建为新引擎格式。
- **Layer 0 零依赖硬件 SIMD 内核（`simd.rs`）与实测拍板的默认引擎**：
  - **运行时 CPU 指令集分发**：x86_64 自动检测 `AVX2 + FMA + F16C`（4 路展开 32 维/迭代 + 硬件 `_mm256_cvtph_ps` + `SQ8` 8-byte 严格加载 `_mm_loadl_epi64`），aarch64 自动启用 `NEON`，其他平台无缝退化至 4 路展开标量内核，无需特定 `-C target-cpu` 即可交付跨机可移植二进制/Wheel。
  - **全文默认：`tantivy-split-v1`**（单文件零解包 `mmap` Split，仅在 `compaction.concurrency = 1` 的 `build` 阶段瞬时使用 15 MiB `IndexWriter`，热服务仅持只读 `FullTextReader`）。
  - **向量默认：`flat-sq8-v1`**（1/4 体积，AVX2 下 `10k×768d` 全量 P99 仅 **`1.35 ms`**、`50k×768d` **`9.23 ms`**，配合默认两阶段 `docs_vec.bin` 无损重排实现 `0.99–1.00` Recall@10）。
  - **大租户 ANN：`ivf-sq8-v1`**（确定性 SIMD K-Means++ 质心初始化 + 空簇分裂 + 过滤态自适应扩展探测：`10k×768d` 构建 **`377 ms`**、无过滤 P99 **`0.41 ms`** / Recall `0.992`；`50k×768d` 构建 **`1.26 s`**、无过滤 P99 **`3.01 ms`** / Recall `0.972`，配合 `rerank_exact=true` 达 `0.99–1.00`）。

---

## 8. 嵌入式 API 与生态绑定设计

### 8.1 Rust 嵌入式核心 API（`KallimaEngine`，v0.1）

Namespace 在首次 `upsert` 时自动隐式创建（零预建表成本）：

```rust
let engine = KallimaEngine::open(EngineConfig::from_toml_file("config.toml")?).await?;

// 1. 批量写入带标量属性与 TTL 的 Agent 记忆
let write_res = engine
    .upsert(
        "agent_alice",
        vec![UpsertDoc {
            id: "mem_001".into(),
            text: Some("User prefers Rust and deploys on Cloudflare R2.".into()),
            vector: Some(vec![0.012, -0.044, 0.089]),
            attributes: BTreeMap::from([
                ("category".into(), AttrValue::String("preference".into())),
                ("importance".into(), AttrValue::I64(5)),
            ]),
            ttl_secs: Some(2_592_000),
            created_at_ms: None,
        }],
    )
    .await?;

// 2. 混合检索（BM25 + Vector + Filter + RRF + Time-Decay + TTL）
let query_res = engine
    .query(
        "agent_alice",
        QueryRequest {
            text: Some("Rust deployment preference".into()),
            vector: Some(vec![0.015, -0.040, 0.085]),
            top_k: 5,
            filter: Some(Filter::And(vec![
                Filter::Eq { field: "category".into(), value: AttrValue::String("preference".into()) },
                Filter::Gte { field: "importance".into(), value: AttrValue::I64(3) },
            ])),
            rrf: RrfConfig::default(),
            time_decay: Some(TimeDecayConfig { half_life_secs: 604_800.0, weight: 0.35 }),
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
        },
    )
    .await?;

// 3. 手动/按需 Compaction、空闲卸载与彻底物理删除
engine.compact("agent_alice").await?;
engine.evict_idle_hot_namespaces();
engine.delete_namespace("agent_alice").await?;
```

### 8.2 进程内 Python SDK（`kallima-py` / `import kallima`，已交付）与生态演进

因为 `kallima-core` 是零网络依赖的纯嵌入式引擎，所有生态入口均直接在宿主进程内嵌入：

- **进程内 Python SDK 与零拷贝 Arrow / DataFrame 生态桥接（`crates/kallima-py` + `python/kallima`）**：
  - 基于 `PyO3 + maturin` 直接将 `KallimaEngine` 编译为原生 CPython 扩展包（`pip install .`），零独立守护进程、零本地 HTTP 序列化开销；
  - 所有 Rust I/O 与索引计算均通过 `py.allow_threads` 释放 Python GIL，同时提供同步 API 与 `asyncio` 并发 API；
  - **高频数据与多租户原语全覆盖**：支持按 ID 直接点查 `get`、免重传原向量的局部属性/TTL 更新 `patch`（`WalOp::Patch` 配合 `docs_vec.bin` 无损向量保留）、`StringList` 多标签数组过滤（`$contains / $contains_any / $contains_all`）、`count` 与 `aggregate` 分组/展开计数、无状态游标列裁剪扫描 `scan` 以及零索引重建的 `branch_namespace` 沙盒克隆；
  - **零重型依赖的 Arrow C Data/Stream ABI（`arrow_c.rs`）与 `Py_buffer` 直读**：在无需向 Cargo 引入 `DataFusion` 或重型 `arrow-*` 依赖的前提下，直接实现标准 `PyCapsule("arrow_array_stream")`（`__arrow_c_stream__`，兼容 `Utf8View` / `LargeUtf8` / `List<Float32>` / 切片偏移）与 CPython 连续 `float32/float64` 矩阵直读，原生打通 **NumPy、Polars、PyArrow、Pandas 以及 DuckDB SQL 零拷贝分析查询**。
- **TypeScript SDK 与原生 MCP stdio 工具（Phase 2 演进）**：
  - 后续通过 `napi-rs` 提供 Node.js 原生扩展，并通过极薄的本地 stdio MCP 工具直接链接 `kallima-core` 挂载至 Claude / Cursor / IDE Agent。

---

## 9. Workspace 代码组织与配置模型

### 9.1 Cargo + Maturin Workspace 结构（纯嵌入式）

```text
Kallima/
├── Cargo.toml                  # Rust Workspace 根清单（含 2C2G 友好编译 profile）
├── pyproject.toml              # Maturin + PyO3 Python SDK 构建与 pytest 配置
├── AGENTS.md                   # 架构分层红线、测试机资源选择与 AI 协作工程规则
├── ARCHITECTURE.md             # 本文档
├── BENCHMARKS.md               # 指标体系、四层测试套与 Suite 1/3/4 实测记录
├── LICENSE                     # Apache 2.0
├── README.md                   # 项目介绍、Python & Rust 嵌入式快速上手与路线图
├── config.example.toml         # Local FS / OSS / S3 嵌入式配置模板（默认 2C2G 安全档）
├── python/
│   ├── kallima/                # Python 高层人体工学门面、类型桩 (__init__.pyi)、过滤 DSL 与 Embedder
│   └── tests/                  # Python SDK 单元、异步并发与真云 OSS+百炼端到端测试
└── crates/
    ├── kallima-core/           # 纯嵌入式引擎内核（零 HTTP 依赖）
    │   ├── Cargo.toml
    │   ├── src/
    │   │   ├── lib.rs
    │   │   ├── clock.rs        # Clock trait (SystemClock / ManualClock)
    │   │   ├── config.rs       # EngineConfig (含 cgroup v1/v2 auto_detect)、Runtime / Observability / Io v2 / QueryGuardrailsConfig
    │   │   ├── dtype.rs        # Layer 0 逻辑类型树 DType / ScalarValue / KleeneBool / TableId (零外部依赖)
    │   │   ├── error.rs        # 统一 KallimaError + 结构化 KLM-xxxx (含 KLM-3010 CircuitBreakerTripped) / ErrorEnvelope / Did-you-mean
    │   │   ├── simd.rs         # Layer 0 运行时硬件 SIMD 内核 (AVX2+FMA+F16C / NEON / 标量回退)
    │   │   ├── types.rs        # Document / AttrValue / Filter / DistanceMetric / 双语分词 / 正则 DFA 字节上限编译
    │   │   ├── runtime/        # 统一 5 池 MemoryManager (RAII+协作驱逐)、ExecutionContext、ES 式熔断器与单查询护栏 (guardrails.rs)、隔离线程池、cgroup 检测
    │   │   ├── observability/  # 64 桶 LogHistogram 滚动延迟热力图 (JSON/ASCII/HTML/Prometheus)、Query/Fetch QueryProfile、SlowQueryRing
    │   │   ├── storage/        # object_store + OpenDAL OSS/COS + IoScheduler v2 + Manifest CAS + WAL + .kseg v2 + KDEL + KCOL v1/v2 Layout Tree + HLL/MCV 列统计 (layout/stats.rs)
    │   │   ├── index/          # FullTextBackend & VectorBackend SPI + EngineRegistry
    │   │   ├── cache/          # Single-Flight + Hot Handle LRU + 分段防污染 SegmentedBlockCache + 块级 Disk LRU (Metadata高优保留) + DeltaOverlay
    │   │   ├── plan/           # 前端无关查询 IR (Expr/LogicalPlan/ReadSnapshot/ColumnBatch/__sys_*) + 三段式管线 (binder.rs / optimizer.rs / planner.rs & EXPLAIN [ANALYZE])
    │   │   ├── query/          # Score-Calibrated RRF 融合 + Time-Decay 打分
    │   │   ├── compact/        # 受控并发 WAL/Segment 合并、Setsum 校验与纯 GC 零放大快路径
    │   │   └── engine.rs       # KallimaEngine 嵌入式门面 (含 open_in_memory / ReadSnapshot / execute_plan / __sys_* / table_stats / explain / explain_scan)
    │   └── tests/              # Suite 2 正确性、OSS 线级协议仿真、并发 CAS Chaos、运行时韧性、KCOL v2/IR、熔断器/虚表与 HLL/代价规划器/EXPLAIN 测试
    ├── kallima-py/             # PyO3 原生进程内扩展模块 (kallima._kallima)
    └── kallima-bench/          # Suite 1 组件微基准、Suite 3 万租户压测与 Suite 4 百炼+OSS 真云评测
```

### 9.2 核心配置项（`config.example.toml` — 默认 2C2G 安全档位）

```toml
default_fulltext_engine = "tantivy-split-v1"
default_vector_engine = "flat-sq8-v1"  # 选择 ivf-rabitq-2bit-v1 建段前，先升级所有读端
shared_ivf_rerank = false  # 多个 2 位远程段共享原向量精排窗口
cluster_ivf_partitions = false  # 先升级所有读取方，再启用 2 位余弦 IVF 物理重排
reuse_ivf_window = false  # 每个引擎可选保留一个初筛窗口，同题仍刷新视图并精排
adaptive_ivf_probes = false  # 高维余弦 4 位和 2 位 FastScan 按质心分数扩探，多段共享最多 24 个额外分区

[storage]
# 支持 "local"、"oss"、"cos"、"s3" 或 "memory"
backend = "local"
local_root = "./data/object_store"

[cache]
dir = "./data/cache"
max_disk_bytes = 2147483648    # 2 GiB（2C2G 默认值；块级 Disk LRU + 15% 元数据高优保留区）
max_hot_namespaces = 64        # 2C2G 默认 64；大内存机器可调至 256–1024
idle_unload_secs = 45          # 空闲 45s 释放内存句柄回到 Warm 态
eventual_window_ms = 5000      # Eventual 一致性免 RTT 窗口
max_pinned_namespaces = 8      # `pin_namespace` 驻留上限（豁免 Hot LRU/空闲卸载/内存驱逐/Disk LRU）

[compaction]
concurrency = 1                # 2C2G 严格串行 Compaction，避免多 Writer 叠加 OOM
writer_memory_bytes = 15728640 # 单次索引构建内存预算（15 MiB）
wal_count_threshold = 16       # 累积 16 个 WAL 触发 Compaction
wal_bytes_threshold = 4194304  # 或累积 4 MiB WAL 触发 Compaction
gc_grace_period_secs = 300     # 旧段、旧 Manifest 与已合并 WAL 延迟清理宽限期

[io]
# Layer 1 IoScheduler v2：4 级优先级（Critical/Foreground/Prewarm/Background）、在途字节背压、后台令牌桶、Range 去重与对冲读
max_foreground_concurrency = 16   # 前台并发读 / 元数据调用上限
max_prewarm_concurrency = 4       # 预热 / 预取并发上限
max_background_concurrency = 2    # 后台并发 IO 上限（2C2G 安全档位，后台重 IO 永不饿死前台 P99）
max_parallel_ranges = 4           # 单次查询共享的并行 Range 上限，覆盖多段冷启动和批量预取
s3_coalesce_ranges = false  # S3 大段尾部探测和同批完整 IVF 分区的有限过读
range_coalesce_gap_bytes = 8192   # `.kseg v2` 相邻 Range 条目间隔 <= 8 KiB 时合并为单次请求
max_retries = 3                   # 瞬时 429/5xx/网络错误指数退避重试次数（0 关闭；绝不重试 OCC 冲突）
retry_base_ms = 25                # 退避基数（带抖动）
max_inflight_bytes = 67108864     # 在途对象存储载荷总字节上限（64 MiB）
max_bg_bytes_per_sec = 33554432   # 后台 Compaction/GC 带宽令牌桶上限（32 MiB/s；0 = 不限）
hedged_read_delay_ms = 0          # 可选对冲读延迟（毫秒；仅小包 <256 KiB Foreground Range GET 且配额 <=5%，0 = 关闭）

[scheduler]
# Layer 4 自治维护调度器：事件驱动脏租户集合（硬上限 4096，沉睡租户 0 扫描），默认关闭以保证确定性测试
auto_compact = false              # 按加权紧急度（WAL 数/字节、段数、墓碑率）后台自动 Compaction
tick_interval_ms = 500            # 调度器最小巡检间隔
auto_orphan_sweep = false         # 仅对本地触碰过的 Namespace 做预算受限的孤儿对象回收
orphan_sweep_interval_secs = 3600 # 同一 Namespace 两次孤儿扫描的最小间隔
max_orphan_list_per_min = 30      # 孤儿扫描每分钟 LIST 调用硬上限
tombstone_trigger_ratio = 0.25    # 墓碑率触发主动合并的阈值
jitter_max_ms = 250               # 后台维护随机抖动上限（防 Compaction 风暴）

[runtime]
# Slice 11 内核运行时底座：5 池统一内存预算、Query/Bg 物理隔离 CPU 线程池、防扫描污染缓存
memory_budget_bytes = 536870912      # 5 池全局堆内存上限（2C2G 默认 512 MiB；EngineConfig::auto_detect() 可按 cgroup 自动推导）
query_cpu_threads = 2                # 前台查询专用 OS 线程池
bg_cpu_threads = 1                   # 后台 Compaction/构建专用隔离 OS 线程池
max_query_cpu_queue = 256            # 前台查询 CPU 队列硬上限（过载快速拒绝）
block_cache_bytes = 67108864         # 分段防污染 SLRU（Probation 至少 25% / Protected 至多 75%）块缓存预算（64 MiB）
delta_soft_ratio = 0.75              # DeltaOverlay 渐进式软背压阈值（75% 唤醒异步合并 + 温和节流，100% 同步硬背压）
metadata_disk_reserve_ratio = 0.15   # 本地磁盘缓存中为高优 Metadata（footer/header/kcol）预留的保护比例

[observability]
slow_query_threshold_ms = 250        # 慢查询环记录阈值（ms）
max_slow_queries = 64                # 慢查询有界环形缓冲容量
heatmap_slot_secs = 10               # 延迟热力图每个时间列宽度（秒）
heatmap_slots = 60                   # 延迟热力图滚动列数（默认 60 列 = 最近 10 分钟）

[guardrails]
# Slice 13 ES 式分配前熔断器与单查询协作式资源护栏（触发 KLM-3010 CircuitBreakerTripped）
max_top_k = 10000                    # 分配候选堆前拦截超大 top_k
max_expanded_terms = 128             # Prefix / Fuzzy 词项展开上限（拦截在 BooleanQuery 构建前）
max_regex_dfa_bytes = 1048576        # 正则 DFA/NFA 编译字节上限（1 MiB）
max_multi_query_fanout = 32          # 多租户扇出查询上限
enforce_memory_headroom = true       # 分配前校验估算工作集不超过 MemoryManager 剩余空间
max_memory_per_query = 67108864      # 单查询工作集上限（64 MiB；RAII QueryMemoryGuard 零泄漏释放）
max_rows_to_read = 1000000           # 单查询扫描行数硬上限
max_bytes_to_read = 134217728        # 单查询对象存储/Range 下行字节上限（128 MiB）
max_result_rows = 100000             # 单查询结果物化行数上限
```

---

## 10. 可观测性、性能目标与工程风险应对

### 10.1 核心可观测指标、延迟热力图、熔断器、`__sys_*` 系统虚表与 `EXPLAIN [ANALYZE]`（Slice 8 / 11 / 13 / 14）

- **冷热与成本指标**：`hot_namespaces`、`warm_namespaces`、`disk_cache_bytes`、`cache_hits_{hot,warm,cold}`、`evictions_total`。
- **存储与一致性指标**：`storage_gets`、`storage_puts`、`storage_lists`、`conditional_conflicts`、`compactions_completed`、`ttl_purged_docs`。
- **IO 调度与自治维护指标（Slice 6 & Slice 11）**：`storage.retries`、`storage.bg_io_ops`、`storage.peak_parallel_ranges`、`storage.range_dedup_hits`（并发重复 Range 请求合并命中）、`storage.hedged_reads`（对冲读触发数）、`storage.bg_throttled_us`（后台令牌桶限速耗时）、`auto_compactions_triggered`、`auto_orphan_sweeps`、`pending_group_commit_writes`。
- **统一内存、隔离线程池与防污染缓存（Slice 11）**：`memory_stats()` 暴露 5 池（`delta_overlay` / `hot_readers` / `block_and_partition_cache` / `compaction_spill` / `inflight_io`）实时占用、峰值、驱逐与拒绝计数；`executor_stats()` 暴露 Query/Bg 两套隔离 OS 线程池的在途数、队列深度、完成数与队列内取消数；`block_cache_stats()` 暴露 Probation/Protected 命中、晋升、驱逐与 `bypass_cache` 旁路次数。
- **全链路 64 桶 `LogHistogram` 滚动延迟热力图与 ES 式 Query/Fetch `QueryProfile`（Slice 11）**：
  - 引擎零外部依赖内置 10 条 `10 µs .. 60 s` 对数分桶 60 列滚动延迟热力图（`query_e2e_{hot,warm,cold}`、`prepare_phase`、`query_phase`、`fetch_phase`、`storage_{fg,bg}`、`io_queue_wait`、`cpu_queue_wait`）；
  - 通过 `latency_heatmap(metric, format="json"|"ascii"|"html")` 零部署直接导出终端 Unicode 字符热力图或独立交互式深色 HTML 热力图；`render_prometheus_text()` 自动输出单调递增 `_bucket`/`_sum`/`_count`（直连 Grafana Heatmap 面板）及 5 池内存 Gauge；
  - 从 Slice-92 开始，`prepare_phase_us` 单列从引擎开始计时到取得一致读视图的墙钟时间，包括配额检查、快照解析、段打开和增量重放。`manifest_us` 与 `wal_replay_us` 是子项。不存在的空间只计准备，Top-0 不准备视图。慢查询表末尾追加相应列，Prometheus 公开 `kallima_prepare_phase_us`。旧 JSON 缺少字段时解码为 0，Rust 直接构造 `QueryProfile` 的调用方需补字段或使用默认值。
  - `total_us` 减去准备、查询、回填三段后，仍可能包含调度和收尾。并发任务的累加耗时、队列等待和网络区间与阶段可能重叠，不能再次相加。`peak_mem_bytes` 记录引擎观测值，进程 RSS 另测。直接 `get` 仍返回文档，外部核对使用独立调用窗口。
  - `QueryRequest.profile = true` 返回准备阶段、**Query Phase**（`filter_us`/`bm25_us`/`vec_coarse_us`/`vec_part_io_us`/`vec_fastscan_us`/`rrf_decay_us`）与 **Fetch Phase**（`rerank_io_us`/`rerank_cpu_us`/`doc_hydrate_us`/`snippet_us`）以及 `io_queue_wait_us`/`cpu_queue_wait_us`、分区裁剪与 IO 账单的完整 `QueryProfile`，超过 `slow_query_threshold_ms` 的慢查询自动归档至有界 `SlowQueryRing`（`slow_queries()`），全链路绑定 `tracing` Span 与 `trace_id`。
- **ES 式分配前熔断器、单查询护栏与 `__sys_*` 系统自省虚表（Slice 13）**：
  - `circuit_breaker_stats()` 按熔断器维度统计 `max_top_k`/`max_expanded_terms`/`regex_dfa_size`/`multi_query_fanout`/`memory_headroom`/`max_memory_per_query`/`max_rows_to_read`/`max_bytes_to_read`/`max_result_rows`/`max_execution_ms` 累计触发次数；所有熔断均返回结构化 `KLM-3010 CircuitBreakerTripped`（仅 `memory_headroom` 标记 `is_retriable() == true`），Python 侧映射为 `kallima.CircuitBreakerTrippedError`；
  - 内置 6 张只读系统自省虚表（`__sys_namespaces`、`__sys_segments`、`__sys_memory_pools`、`__sys_slow_queries`、`__sys_usage`、`__sys_heatmap`），全面支持 `LogicalPlan` / `Expr`（`Filter`、`ORDER BY`、`GROUP BY` + `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`、`Project`、`Limit`）、`scan` / `aggregate`，以及 Python `TableBatch` / `scan_arrow("__sys_*")` 零拷贝导出至 PyArrow / Polars / DuckDB SQL；所有写/删/变更操作强制拒绝，表名拼写错误提供 `"Did you mean '...'?"` 提示。
- **轻量列统计（HLL NDV + MCV）与 `EXPLAIN [ANALYZE]`（Slice 14）**：
  - `table_stats(ns)` 零远端段数据 IO 汇总跨多段 LSM 与 `DeltaOverlay` 的 10-bit HyperLogLog 基数估算、Top-16 MCV、`null_fraction` 与 `min/max`；
  - `explain(ns, req, analyze)` / `explain_scan(ns, req, analyze)` 及 Python `db.explain(..., analyze=...)` 运行 Binder → LogicalOptimizer → Cost-Guided PhysicalPlanner 三段式管线：`analyze = false` 零数据 IO 输出逻辑/物理计划树、估算行数/选择率与代价选定的向量访问策略；`analyze = true` 挂载 `QueryProfile` 并列渲染 `est_rows` vs `act_rows`、分阶段耗时与 `Execution Summary`。

### 10.2 阶段性压测目标

完整指标定义、`lite` 与 `full` 两档规格以及 Suite 1 实测数据详见 [BENCHMARKS.md](BENCHMARKS.md)。

| 场景指标 | 目标基线（`full` / 2C2G `lite`） |
| :--- | :--- |
| **沉睡 Namespace 常驻内存（RSS）** | `100k ns < 100 MiB`（2C2G `10k ns < 60 MiB`） |
| **Hot 命中混合查询延迟（10k docs / ns）** | `P99 < 15 ms`（2C2G `< 18 ms`） |
| **Warm 命中（磁盘已缓存，重新打开）延迟** | `P99 < 20 ms`（2C2G `< 25 ms`） |
| **Cold 唤醒延迟（Local FS 模式）** | `P99 < 30 ms`（2C2G `< 40 ms`） |
| **Cold 唤醒延迟（同区 S3 / R2 / MinIO，小段 < 5 MiB）** | `P99 < 150 ms`（2C2G 模拟 S3 `< 180 ms`） |
| **Namespace 创建 / 删除响应** | `< 5 ms`（自动创建 / tombstone 立即生效） |

### 10.3 已知工程边界与务实对策

| 潜在风险 | 应对策略 |
| :--- | :--- |
| **不同对象存储 / 本地文件系统的 CAS 兼容性差异** | 彻底规避 `PutMode::Update(ETag)` 兼容性陷阱，WAL 与编号不可变 Manifest（`manifests/{epoch:012}.json`）统一仅使用 100% 通用的 `PutMode::Create`（`If-None-Match: *`）。 |
| **高频单租户小包写入导致 WAL 对象过多** | 写路径支持批量 `upsert` + 达到阈值自动 Compaction，把碎片 WAL 快速收口为单一 `.kseg`。 |
| **超大单 Namespace（> 10 万条高维向量）扫描变慢** | 借助 `VectorBackend` SPI 与 `EngineRegistry`，按需启用 **`ivf-rabitq-v1`**（4-bit FastScan SIMD + 分区级 HTTP `Range` 冷查 + 流式外排构建）或 `ivf-sq8-v1` / `--features ann-usearch`，小租户继续享受 `flat-sq8-v1` 的零建图与前置过滤红利。 |
| **冷启动与 Compaction 并发清理产生 404** | 新段先写、新 `epoch` Manifest 后建、旧段/旧 Manifest/旧 WAL 经过 `pending_gc` 宽限期延迟 GC。 |

---

## 11. 演进路线图与 Phase 2–3 内核深化成果

### 11.1 已完成里程碑（Phase 1 v0.1 + Phase 2 Slices 1–10 + Phase 3A/3B/3C Slices 11–33）

- **Phase 1（v0.1）**：纯嵌入式 5 层 `kallima-core` 引擎、OpenDAL 原生 OSS/COS/S3 条件写 WAL + 编号 Manifest CAS、Single-Flight + Hot/Disk LRU + 后台空闲收割、Score-Calibrated RRF + Time-Decay + TTL、进程内 Python SDK（`kallima-py` + 零拷贝 Arrow C Stream / Polars / DuckDB）与 Suite 1–4 评测体系。
- **Slices 1–5（已完成并通过阿里云 `oss://kallima-sg` 真云验收）**：
  - **Slice 1**：`get` / 保向量 `patch` / `StringList` 多标签过滤 / `count` / `aggregate` / 游标 `scan` / 零重建 `branch_namespace` / 零拷贝 Arrow & DuckDB；
  - **Slice 2**：多段分层 LSM + `KDEL` 稀疏/稠密删除位图（写放大降低 `50×–750×`）+ 崩溃孤儿对象巡检 `sweep_orphans`；
  - **Slice 3**：无常驻协程异构 Group Commit 合并写 + `DeltaOverlay` 精确堆内存计量与同步背压；
  - **Slice 4**：Layer 0 运行时硬件 SIMD（`AVX2+FMA+F16C` / `NEON`）+ K-Means++ `ivf-sq8-v1` + `docs_vec.bin` 两阶段无损 `f32` 重排（真实百炼 `1024d` Recall@10 跃升至 `1.0000`）；
  - **Slice 5**：自研面向检索的列式存储 `docs.kcol`（字典 + 倒排 Bitmap + 256 行 ZoneMap）+ `.kseg v2`（`KSG2`）合并 HTTP `Range` 按需冷查询（阿里云 OSS 真云下行流量节省 **`99.0%–99.45%`**）。
- **Phase 2 内核深化 Slices 6–10（已全部完成，Rust 68 项测试 + Python 15 项 pytest + 阿里云 `oss://kallima-sg` 真云验收通过）**：
  - **Slice 6（后台自治维护 + Layer 1 异步 IO 调度器）**：`storage::io_scheduler` 前后台独立 `Semaphore` 池隔离、瞬时 `429/5xx/网络` 错误指数退避抖动重试（绝不吞掉 `AlreadyExists`/`PreconditionFailed`/`NotFound`）、`get_ranges_coalesced` 合并与 `buffer_unordered` 并发扇出；`compact::scheduler` 事件驱动脏租户加权紧急度自动异步 Compaction、受限频孤儿巡检（`max_orphan_list_per_min`，沉睡租户 0 扫描）与 `KallimaEngine::shutdown()` 协作式停机。
  - **Slice 7（高级中英全文检索 + 扩展过滤 DSL）**：`SegmentMeta.tokenizer_id` 记录可插拔分词器（默认零词典 `bilingual-bigram-v1`、`en-stem-v1`、可选 `tokenizer-jieba` `OnceLock` 全局单例 `jieba-v1`），支持短语查询（Phrase + slop）、前缀/模糊纠错（Prefix / Fuzzy Levenshtein）、多字段加权 BM25、UTF-8 高亮摘要（`query::snippet`），以及 `Exists`/`IsNull`/`Prefix`/`Regex` 过滤算子直走 `docs.kcol` 加速。
  - **Slice 8（多租户计量配额 + `fsck` + 可观测性）**：`Manifest.quota` 承载 Per-Namespace `max_docs`/`max_storage_bytes`/`max_wal_pending_bytes`/`max_qps`/`max_egress_bytes_per_min` 实现热态 O(1) 拦截；有界 LRU `UsageLedger` + `UsageSink` 回调精确归因单租户 OSS 下行流量；`verify_namespace`（`fsck`）校验 epoch 连续性、`Setsum`、CRC32、`.del` 与孤儿对象；零守护进程 `render_prometheus_text()` 导出与 Python SDK 绑定。
    - 实时读与历史读按当前治理策略共用同一引擎实例的限流窗口。计量 LRU 淘汰不会清空 QPS 或出口流量。每类窗口容量为计量表的两倍，满载时先回收过期窗口，无法安全计量时返回 `KLM-3002`。多个进程之间不共享速率计数。
  - **Slice 9（Time Travel 历史回溯 + 命名快照 + 细粒度 OCC + 可选 Schema）**：`Manifest v3` 承载 `retention_ms`、`pinned_snapshots`（纳入 Compactor GC 与 `fsck` 可达集保护，即便 `gc_grace_period_secs = 0` 亦绝不误删）与默认 Schemaless、可选零重写演进的 `NamespaceSchema`（支持严格类型校验、`I64 -> F64` 安全拓宽与旧段读时默认值投影）；独立有界只读 `SnapshotHandle` LRU 支持 `as_of(Epoch / TimestampMs / Tag)` 全路径历史查询与 O(1) 零重建 `restore_namespace`；支持单文档/Manifest 级乐观条件写（`WriteCondition::{IfManifestEpochEq, IfDocUpdatedAtEq}`）与 Python SDK `PreconditionFailedError`。
  - **Slice 10（百万级 `ivf-rabitq-v1` + 分区级 HTTP `Range` 冷查 + 流式外排构建）**：
    - Layer 0 新增零依赖确定性 2 轮 FWHT 正交旋转（`fwht_rotate_f32`，0 字节旋转矩阵）、AVX2 `vpshufb` / NEON `vqtbl1q_u8` 16 向量并行 FastScan LUT 内核（`rabitq4_lut_scan_block16`）与 1-bit `u64` `POPCNT` 内核（`rabitq1_dot_u64`）；
    - Layer 2 新增自描述分区可寻址 `KRBQ v1` 格式的 **`ivf-rabitq-v1`**（4-bit FastScan，100k×768d 无过滤 P99 **`2.03 ms`**、10% 过滤 **`3.15 ms`**，较 `ivf-sq8-v1` 快 **2.7×–3.6×**，体积减小 **29%**）与 **`ivf-rabitq-1bit-v1`**（32× 极简压缩，100k×768d 仅 `16.45 MiB`），并通过 `VectorBackend::build_streaming` 实现 3 遍有界内存流式外排构建（`512 KiB` 严格内存预算与全内存构建 **100% 逐字节等价**）；
    - Layer 3 新增 `cache::lazy_rabitq::LazyRabitqHandle`：大段 `.kseg v2` 中 `ivf-rabitq*` 的 `vec.idx` 与 `docs_vec.bin` 以 `EntryEncoding::Raw` 流式落盘，冷查询仅 Range 拉取 `[Header + f16 质心 + 分区目录]` + `nprobe` 命中分区（缓存在 `partitions/p_*.bin`）+ 经 RaBitQ 误差界裁剪（跳过 **98.4%–98.7%** 候选）后的 Top 随机行 `docs_vec.bin`（`10k × 512d` `22.77 MiB` 段冷查仅下载 **`0.86 MiB` / `3.78%`** 即达 **`Recall@10 = 1.0000`**；阿里云新加坡 `oss://kallima-sg` `1.5k × 1024d` `6.93 MiB` 段冷查仅下载 **`0.75 MiB` / `10.83%`**、耗时 `188.9 ms`、`Recall@10 = 1.000`）。
- **Phase 3 工业级通用数据内核深化（Slices 11–21，已全部交付，设计见 [`docs/SLICE_11_TO_21_DESIGN.md`](docs/SLICE_11_TO_21_DESIGN.md)）**：
  - **Slice 11（内核运行时底座 + 非功能韧性 + 延迟热力图，已交付）**：
    - `runtime::env` 纯 std Linux `cgroup v1/v2` 与 `/proc/meminfo` 容器资源自适应（`EngineConfig::auto_detect()`）；
    - `runtime::memory` 统一 5 池 `MemoryManager`（`DeltaOverlay` / `HotReaders` / `BlockAndPartitionCache` / `CompactionSpill` / `InflightIo`）+ RAII `MemoryReservation` + 协作驱逐阶梯（`BlockAndPartitionCache -> HotReaders -> ResourceExhausted`）+ 确定性 OOM 故障注入；
    - `cache::block_cache` Probation 至少 25% / Protected 至多 75% 分段防扫描污染 `SegmentedBlockCache`（支持 `scan`/`compact`/`fsck` `bypass_cache = true`）+ 块级本地 Disk LRU 与 15% 高优 Metadata 保留区（可独立驱逐 `partitions/p_*.bin` 而不误伤 `vec_header.bin`/`docs.kcol`）；
    - `storage::io_scheduler` v2：4 级优先级（`Critical`/`Foreground`/`Prewarm`/`Background`）、在途字节背压、后台带宽令牌桶（`max_bg_bytes_per_sec`）、取消安全 Range 级 Single-Flight 去重与可选小包对冲读（`<= 5%` 配额）；
    - `runtime::executor` 物理隔离 Query CPU Pool + Background CPU Pool（队列上限与队列内取消快速退出）+ `ExecutionContext` 截止时间/取消令牌（每 `2048` 项摊还零开销中断检查）+ `DeltaOverlay` 75% 软背压 / 100% 硬背压 + Compaction 抖动防风暴；
    - `observability` 零依赖 64 桶 `LogHistogram` 9 条滚动延迟热力图（Grafana Prometheus `_bucket` + 内置 JSON/ASCII/HTML）、ES 式 Query Phase / Fetch Phase `QueryProfile`、有界 `SlowQueryRing`、全链路 `tracing` Span 与 Python SDK 完整暴露。
  - **Slice 12（自研 `KCOL v2` 可扩展存储、前端无关查询 IR 与 DX 体验，已交付，零外部新增 crate 依赖）**：
    - Layer 0 新增纯 std `dtype.rs`：完整逻辑类型树 `DType`（`Null`/`Bool`/`I8..I64`/`U8..U64`/`F16..F64`/`Decimal{precision,scale}`/`Utf8`/`Binary`/`Date32`/`Timestamp{unit,tz}`/`List`/`FixedSizeList`/`Struct`/`Extension`，带 Arrow C ABI 格式串映射）、`TableId`（`"ns"` 与 `"catalog.ns"` 零破坏兼容）、严格 Kleene 三值逻辑 `KleeneBool` 与 `ScalarValue`（无损双向桥接 `AttrValue`、Checked 算术、规范 `NaN` 排末 / `NULLS LAST` 排序与唯一类型提升真值表 `common_supertype`）；
    - Layer 0 `error.rs` 升级为结构化 `KLM-1001..KLM-5001` 错误码、`ErrorEnvelope`、`is_retriable()` 分类与 DuckDB 风格 Damerau-Levenshtein `"Did you mean '...'?"` 拼写建议（贯通引擎、分词器、Schema 严格字段、Snapshot Tag 与列名查找）；
    - Layer 1 新增 100% 纯 Rust 自研 `storage::layout`（`KCOL v2`）：`LayoutRegistry` + `EncodingRegistry`（`plain-v1`/`bitpacked-v1`/`delta-bitpacked-v1`/`zstd-v1`/`raw-v1` 与 1% 采样自适应压缩）、可组合 `LayoutNode` 树（`Struct`/`Chunked`/`ZoneMap`/`Dict`/`InvertedBitmap`/`Flat`）、`min_reader_edition` 前向兼容门禁、临时文件原子 `rename` 写入、强制块级 CRC32 Verify-on-Read、`KcolVersionedReader`（`KCOL v1 -> v2` 100% 无缝兼容）与基于 `IoScheduler v2` 的异步远端 HTTP `Range` ZoneMap 剪枝 + Late Materialization；
    - Layer 4 新增极薄前端无关 `plan` 模块：`Expr` AST（`Expr::from_filter` 桥接 + Kleene 三值 `NULL` 求值）、`2,048` 行缓存友好 `ColumnBatch`（精确 16 字节 `InlineStringView` + `SelectionVector`）、`LogicalPlan`（`Scan`/`VectorSearch`/`FullTextSearch`/`GraphExpand`/`HybridFuse`/`Filter`/`Sort`/`Aggregate`/`Project`/`Limit` + `format_tree()`）、一等公民 `ReadSnapshot` 跨并发写/Compaction 一致性快照分页、`ORDER BY` 排序与 `SUM/AVG/MIN/MAX` 聚合、`KallimaEngine::open_in_memory()` / Python `kallima.open(":memory:")` 自动清理极简体验。
  - **Slice 13（ES 式分配前熔断器、单查询协作式护栏与 `__sys_*` 系统自省虚表，已交付，零外部新增 crate 依赖）**：
    - Layer 0 新增 `KLM-3010 CircuitBreakerTripped`（仅 `memory_headroom` 标记 `is_retriable() == true`）、`QueryGuardrailsConfig`（挂入 `EngineConfig` 2C2G 安全默认档）与单请求 `QueryGuardrailsOverride`、`compile_regex_with_limit` 正则 DFA/NFA 字节限制（区分语法错误 `KLM-1001` 与超限熔断 `KLM-3010`）；
    - Layer 1/2/3/4 全链路接入 `runtime::guardrails`（`CircuitBreakerRegistry` + `QueryGuardrailTracker` + RAII 零泄漏 `QueryMemoryGuard`）：覆盖分配前熔断（`max_top_k`、`max_expanded_terms` 贯通 Delta / Tantivy / SQLite 前缀与模糊展开、`regex_dfa_size`、`multi_query_fanout`、`memory_headroom`）与执行期协作护栏（`max_memory_per_query`、`max_rows_to_read`、`max_bytes_to_read` 接入 `StorageClient` Range/GET、`max_execution_ms`、`max_result_rows`），同步通过 `Box::pin` 优化 `query_inner`/`scan_inner`/`aggregate_inner` 异步栈帧；
    - Layer 4 新增 `plan::sys_tables` 只读系统自省虚表（`__sys_namespaces`、`__sys_segments`、`__sys_memory_pools`、`__sys_slow_queries`、`__sys_usage`、`__sys_heatmap`）及 `ColumnBatch::aggregate` 向量化聚合：统一通过 `LogicalPlan` / `Expr`、`scan` / `aggregate` 查询，全写/删/变更接口严格只读拦截，Python SDK 暴露 `CircuitBreakerTrippedError`、`TableBatch`、`sys_table(...)` 与 `scan_arrow("__sys_*")` 直通零拷贝 PyArrow / Polars / DuckDB SQL。
  - **Slice 14（轻量列统计 HLL NDV + MCV、代价引导物理规划器与 `EXPLAIN [ANALYZE]`，已交付，零外部新增 crate 依赖）**：
    - Layer 1 新增 `storage::layout::stats`：纯 Rust 10-bit `HyperLogLog10`（`m = 1024` 寄存器、Flajolet + LinearCounting、稀疏/紧凑 Base64 双格式序列化、O(1024) 跨段按位取大归并）、有界 Space-Saving `Top-16 MCV` + `null_fraction` + `min/max` 构建器 `ColumnStatsBuilder` 与全表归并容器 `TableStats`，同时内嵌至 `KCOL v1`（`docs.kcol`）与 `KCOL v2` Footer（零额外 RTT 随 Footer 拉取）；`KcolReader` 暴露精确 Bitmap 等值/包含计数与 ZoneMap 存活行上限 Oracle；
    - Layer 0/2/3/4 新增统一解析代价模型与三段式查询管线（`plan::binder`、`plan::optimizer`、`plan::planner`）：Stage 1 `Binder` 负责严格 Schema / `__sys_*` 列名解析与 `"Did you mean?"` 纠错、安全拓宽 `Cast` 插入与默认值投影；Stage 2 `LogicalOptimizer` 执行常量折叠（严守 Kleene 三值 `NULL`）、`IN` 列表排序去重/单元素收敛、谓词下推、投影裁剪与死分支消除（`LogicalPlan::Empty`）；Stage 3 `PhysicalPlanner` 结合 `ZoneMap` + 精确 Bitmap Oracle + HLL/MCV 在低/中/高选择率间代价切换 `ScalarIndexDirectRowRange` / `PartitionBloomPrunedVectorScan` / `VectorFastScanLateMaterializedPostFilter`，对多谓词 `AND` 按选择率×代价重排，并以 Layer 0 共享解析函数 `cost_guided_direct_row_cutoff` 彻底取代 `lazy_rabitq.rs` 与 `ivf_rabitq.rs` 中的 `<= 256` / `<= 512` 硬编码魔数；
    - Layer 4 门面与 Python SDK 新增 `table_stats`、`explain(ns, req, analyze)`、`explain_scan`（支持 `__sys_*`）以及 Python `db.explain(..., analyze=...)` / `db.aexplain(...)` / `db.table_stats(...)` / `db.atable_stats(...)`：`analyze = false` 零远端段数据 IO，`analyze = true` 挂载 `QueryProfile` 并列输出 `est_rows` vs `act_rows`、分阶段 µs 耗时与 `Execution Summary`。
  - **Slice 15（不可变 `ColumnId: u32`、`_overflow` 动态键防爆与在线安全 Schema 演进，已交付，Phase 3A 全面收官，零外部新增 crate 依赖）**：
    - Layer 0/1 新增持久化在 `Manifest.column_catalog` 的无冲突 `ColumnCatalog`（`next_column_id: u32`、`max_promoted_columns = 256`、`columns`、`dropped_columns`、`dropped_overflow_names`）：**铁律——WAL 永不分配 `ColumnId`**（继续按可读列名无锁并发写入，100% 保持多写者免协调）；`ColumnId` 仅在在线 DDL Manifest CAS 或 Compaction 期间单调分配，且被 `DROP` 的 `ColumnId` 永久退役绝不复用；超过 `256` 的长尾动态键自动打包至保留列 `_overflow`（`ColumnId = 0`）并完整支持全部 13 类 `Filter` 算子、投影与聚合；
    - Layer 1/3 `KCOL v1`（`docs.kcol`）、`KCOL v2`（`storage::layout`）、`.kseg v2` 与 `MmapDocStore` 物理列元数据全面绑定不可变 `ColumnId` 并向后兼容 Slice 15 之前的未标记旧段（`column_id == None`）；只读 `OpenedSegment` 句柄保持无状态不可变，由各读路径按当前或 `as_of` 历史 `Manifest.column_catalog` 零缓存失效动态投影；
    - Layer 4 `KallimaEngine` 与 Python SDK 新增在线零段重写 DDL（`add_column` / `rename_column` / `drop_column` / `get_column_catalog` 及 Python 同步/异步封装）：`rename_column` 与 `drop_column` 自动执行 WAL Seal Barrier 后单次 Manifest CAS 提交，全链路 6 条读路径（`query` 含 BM25/Vector 安全过滤回退、`get`、`count`、`aggregate`、`scan`、`table_stats`/`explain`）与 `as_of` Time Travel / `restore_namespace` / `branch_namespace` 严格按 epoch `ColumnId` 隔离，彻底杜绝 `RENAME` 或 `DROP+ADD` 同名异类型脏读串台。
  - **Slice 16（端到端 2C2G 全流式 Compaction、`KRBQ` 分区 Bloom 剪枝与 `warm`/`pin`/`multi_query`，已交付，零外部新增 crate 依赖）**：
    - Layer 1/2/4 彻底打通端到端流式 Compaction 管线：WAL 回放向量实时溢写 `wal_vecs.bin`、旧段向量经文件句柄 `SegmentDocsVecFileReader` 按需流式拷贝至 `docs_vec.bin`（`0` `docs_vec.bin` mmap 缺页污染 `RssFile`）；写完 `docs.kcol` 后立即释放 `Vec<Document>`，依托零堆 `KcolReader::open_sequential` 串行流式构建 `ft.idx`（`FullTextBackend::build_streaming_with_tokenizer`）与 `vec.idx`（`VectorBackend::build_streaming_with_summaries`），经恒定 `64 KiB` 缓冲流式打包/解包 `.kseg v2` 与 `5 MiB` 限速 Multipart 上传（失败自动 `abort()`，零损坏残留）；实测 `100k × 768d`（`348.7 MiB` `.kseg`）`compact_full` 峰值 **`VmHWM = 244.3 MiB < 256 MiB`**、稳态 `VmRSS = 90.0 MiB`；
    - Layer 2/3 新增 `KRBQ` Flag `1 << 3` 80B/分区 `KrbqPartitionSummary`（512-bit 2-hash Split-Block Bloom + `[min, max] created_at_ms`），物理列按 Slice 15 `#<col_id>` 哈希确保在线 `RENAME COLUMN` 免重建零假阴性，并完全向后兼容旧版 `KRBQ`；结合选择率感知双波探测，`1M × 768d` `1%` 过滤冷查 Recall@10 由 `0.830` 跃升至 **`1.0000`** 且在发起分区 Range GET 前即裁剪 **`85.4%`** 无关分区；
    - Layer 3/4 与 Python SDK 新增 `warm_namespace(ns, WarmMode::{MetadataOnly, VectorCoarse, Full})`（P2 `IoPriority::Prewarm` + Single-Flight 去重）、`pin_namespace`/`unpin_namespace`/`pinned_namespaces`（受 `CacheConfig::max_pinned_namespaces = 8` 限制、全面豁免 Hot LRU/空闲卸载/内存驱逐/Disk LRU 并反映于 `__sys_namespaces.pinned`）与有界并发 `multi_query`（`1..=16`、受 Slice 13 `multi_query_fanout` 熔断保护、确定性加权 RRF 融合与逐租户缓存档遥测）及完整 Python 同步/异步绑定。
  - **Slice 17（Agent 双时间轴记忆、原子 `supersede`、条件批量 DML 与 ACT-R 访问强化衰减，已交付，零外部新增 crate 依赖）**：
    - Layer 0/1 新增半开有效时间区间 `[valid_from_ms, valid_until_ms)`、`superseded_by` 与 `ValidityScope::{Current, AtMs(i64), All}`，与 Slice 9 事务时间 `as_of` 正交组合构成真 2D 双时间轴查询；`docs.kcol` 与 `KCOL v2` 可选内嵌 256 行 ZoneMap 加速双时间轴/ACT-R 区块（未使用时严格 **0 字节开销**，100% 向后兼容旧段）；
    - Layer 1/3/4 新增单条原子 `WalOp::Supersede`（单 WAL 原子失效旧事实并插入新事实、保留旧事实无损 `f32` 向量以支持历史 `AtMs` 向量召回）、防重复取代校验、`WriteCondition` 细粒度 OCC、跨 Compaction/冷重启持久化的 `Manifest.recent_idempotency_keys` 幂等去重，以及有序根到头血缘追踪 `lineage(ns, doc_id, consistency)`；
    - Layer 4 新增基于一致性 `ReadSnapshot` 的条件批量操作 `delete_where` / `patch_where`（执行 Slice 12 `Expr` 严格 Kleene 三值 `NULL` 安全求值、支持 `dry_run` / `validity` / `condition` / `limit <= 50,000` 防爆护栏、按 `1,000` 条分块提交 Conditional Put WAL 且 `patch_where` 完整保留向量）；
    - Layer 0/3/4 新增 ACT-R 访问与重要性强化衰减（$H_{\text{eff}} = H \cdot (1 + \beta \ln(1 + \text{access\_count})) \cdot (1 + \gamma \cdot \max(0, \text{importance}))$）：`QueryRequest::record_access` 走有界两阶段 `AccessBuffer`（单热租户上限 `4,096` 条、`pending` + `in_flight` + RAII `AccessFlushGuard` 防并发漏计/双计），**读热路径严格 `0` 次对象存储 PUT**，读后立即对后续查询/`get`/`scan` 可见，并随下次写入顺带 `WalOp::RecordAccess` 或 Compaction 持久化；全量同步/异步 Python SDK 完整暴露。
  - **Slice 18（零守护进程嵌入式图记忆 `edges.kcol` 与命名多向量空间，已交付，零外部新增 crate 依赖）**：
    - Layer 0/1 新增 `EdgeRecord`、`WalOp::{UpsertEdges, DeleteEdges}` 与自研列式 CSR 边表 [`storage::edges`](crates/kallima-core/src/storage/edges.rs)（`edges.kcol` / `KEDG v1`：排序实体与关系字典、Forward/Reverse CSR、可选双时间轴与 Minor L0 LSM 边墓碑区、全文件 CRC32 Verify-on-Read、原子 `.tmp`+`rename` 写入）；作为 `.kseg v2` 可选条目（未使用时严格 **`0 B`** 开销），Compaction 保护仅含活边的前缀段免被误删，Minor L0 保留必要边墓碑防旧段复活，`compact_full` 彻底回收墓碑；
    - Layer 0/1/3/4 新增异构命名多向量空间 `Document.named_vectors`（单 Namespace 最多 `MAX_NAMED_VECTOR_SPACES = 8` 个独立定长 `f32` 空间，持久化记录于 `Manifest.named_vector_dims` 与 `SegmentMeta.named_vector_spaces`，按空间独立打包 `vec.{space}.idx` + `docs_vec.{space}.bin`）：支持加权 `QueryRequest::multi_vectors` RRF 融合、流式离堆外排 Compaction 落盘以及跨 `patch`/`patch_where`/`supersede`/`branch_namespace`/`restore_namespace` 完整保留；冷查单命名空间经 `.kseg v2` HTTP `Range`（兼顾 `flat-sq8-v1` 与按空间懒加载 `ivf-rabitq-v1`）严格 **`0 B`** 下载其他命名空间、主向量、`ft.idx` 与 `edges.kcol`；
    - Layer 4 门面与 Python SDK 新增 `upsert_edges`/`delete_edges`/`expand_graph`（支持 1–2 跳 `Outgoing`/`Incoming`/`Both`、关系与权重过滤、环路安全、双时间轴 `ValidityScope` 与 `as_of` 快照）、`BM25 + Vector(s) + Graph` 三路/多路 Score-Calibrated RRF（`rrf_fuse_multi`，支持 `seed_from_hits` 自动从首阶段命中提取实体扩展）以及全量同步/异步 Python 绑定（`multi_vectors` 支持 `list[dict]` 与 `dict` 简写）。
  - **Slice 19（千万级冷查：`tantivy-split-v2` `Hotcache` + 两级 `KRBQ v2`/`AVX-512` + 分块 AEAD BYOK 加密，已交付，Phase 3B 全面收官，零外部新增 crate 依赖）**：
    - Layer 2/3 新增 Quickwit 式 [`tantivy_hotcache`](crates/kallima-core/src/index/fulltext/tantivy_hotcache.rs)（`engine_id = "tantivy-split-v2"` / `KSPL v2`）与零 `tantivy::` 泄漏的 Layer 3 [`cache::lazy_ft`](crates/kallima-core/src/cache/lazy_ft.rs)：构建期执行 `writer.garbage_collect_files()` 消除合并残留，通过 `RecordingDirectory` 分离记录必选冷开区与可选查询探针区并 zstd 压缩封装至 `KSP2` 尾部 `Hotcache`（50k 文档仅增 `50.5 KiB` / `+1.29%`），`.kseg v2` 中以 `EntryEncoding::Raw` 存储 `ft.idx`；冷查仅拉取 `ft_hotcache.bin` + 经 `SegmentedBlockCache` / 可独立驱逐 `ft_blocks/` 盘缓存 / Per-Block Single-Flight / `IoScheduler v2` 按需拉取 `16 KiB` 对齐块（实测 `2.07 MiB` `ft.idx` 冷查仅下载 **`4.69%`**、`Hotcache = 20.5 KiB`，与本地 mmap `tantivy-split-v1` 在中英/短语/前缀/模糊/加权/TTL 上逐位一致，二次查询 `0` 远端段 Range GET）；
    - Layer 0/2/3 新增两级分层聚类 **`KRBQ v2`**（`KRBQ_FLAG_HIERARCHICAL_L1 = 1 << 4`，`num_vecs > 500_000` 自动启用、突破 `nlist = 1024` 扩展至 `16,384`）：冷启动头部仅含 `<= 128` L1 超级质心与 L1 汇总 Bloom（`1M × 768d` 仅 **`95.0 KiB`**、`L1 = 45, L2 nlist = 2000`），按需 1 次合并 Range GET 拉取命中 L2 子质心块（缓存于 `SegmentedBlockCache` + `partitions/l2_g_*.bin`）再行叶分区裁剪与扫描；通过 `runtime::parallel_map_chunks` 实现与单线程 **100% 逐字节等价**的多核 Pass 2 编码（`1M × 768d` 4 核 `15 MiB` 预算构建 **`33.03 s`**、`VmHWM = 56.5 MiB`，首查冷下仅 **`17.31 MiB / 3,475 MiB` (`0.50%`)**、耗时 **`49.14 ms`**、`Recall@10 = 1.0000`），同步新增 x86_64 运行时 `AVX-512 VPOPCNTDQ` 1-bit `rabitq1_dot_u64` 内核与确定性局部分裂/合并辅助 `rebalance_krbq_partitions`；
    - Layer 1/4 新增纯 Rust 零外部依赖分段 AEAD BYOK 加密 [`storage::crypto`](crates/kallima-core/src/storage/crypto.rs)（`KENC v1`：NIST FIPS 197 AES-256 + x86_64 `AES-NI` 硬件加速 + 4-bit Shoup GHASH = AES-256-GCM，通过 NIST SP 800-38D KAT 13–16 校验）：`64 KiB` 独立认证块 + `(ns_id, obj_rel_key, block_idx, is_final)` 强绑定 AAD + Drop 易失清零，`StorageClient` 实现 O(1) 逻辑 Range 到密文块平移、流式 Multipart 分块加密与写/删头部缓存一致性失效，完整保留 `.kseg v2` HTTP `Range` 冷查（加密段冷 BM25 仅下载 **`17.56%`**）；暴露 `EncryptionConfig`、`set_tenant_key`（平滑密钥轮换）与 `revoke_tenant_key`（同步清空 DEK 缓存与热/温本地缓存实现瞬间租户级加密销毁）及全量同步/异步 Python SDK 绑定。
  - **Slice 20（零守护进程诊断运维工具 `kallima-cli`，已交付，零外部新增 crate 依赖）**：
    - Layer 0/4 新增纯 std URI 解析器 `StorageConfig::from_uri`（支持 `:memory:`、`local://` / 本地路径并自动识别 Rust `<dir>/ns/` 与 Python SDK `<dir>/objects/ns/` 目录布局、`oss://`、`s3://`、`cos://`）及严格零写入只读规划原语 `inspect_namespace`、`plan_sweep_orphans` / `plan_sweep_all_orphans`（复用精确可达集证明，dry-run 严格 0 次 `delete_key`）、`plan_compaction`、`plan_restore`；
    - 新增单静态二进制 crate [`crates/kallima-cli`](crates/kallima-cli/Cargo.toml)（编译产物 `target/release/kallima` 仅 **`24 MiB`**，仅复用 workspace 已有依赖）：强制覆盖禁用后台自治维护（`auto_compact = false`、`auto_orphan_sweep = false`、`wal_count_threshold = 0`）并自动清理临时缓存，覆盖全部 13 组子命令——运维与 HBase `hbck2` 式 `--dry-run` 安全预演（`namespaces`/`inspect`/`fsck [--deep|--fast] [--repair --dry-run]`/`sweep-orphans [--dry-run]`/`compact [--full] [--dry-run]`/`snapshots`/`restore [--dry-run]`）与实时性能 X 光（`query --profile`/`explain --analyze`/`heatmap --html`/`slow-queries`/`sys __sys_*`/`prometheus`），支持 `--config <toml>`、`KENC v1` BYOK（`--encryption-key-hex`/`--tenant-key`）、`--format table|json` 及确定性退出码（`0=OK`、`1=ERROR`、`2=USAGE`、`3=INTEGRITY_VIOLATION`）。
  - **Slice 21（ClickHouse 式声明式回归堡垒、SQLancer/OOM Fuzz、确定性 Failpoints、历史 Golden 兼容矩阵与公开标准横评，已交付，Phase 3 全面收官，零外部新增 crate 依赖）**：
    - Layer 1/3/4 新增编译期隔离的确定性故障注入 [`storage::fault_inject`](crates/kallima-core/src/storage/fault_inject.rs)（`#[cfg(any(test, feature = "failpoints"))]`，零全局锁、按 `StorageClient` 隔离，通过 `dev-dependencies` 仅在测试启用、正式版 `kallima-cli` 与 `kallima-py` 零开销编译消除）：覆盖 `WalPut`/`SegmentMultipartUpload`/`SegmentMultipartComplete`/`DelBitmapPut`/`ManifestCas`/`GcDelete`/`CacheAtomicRename`/`ReadGet`/`ReadRange` 9 大故障点与 `429`/`503`/`ENOSPC`/`AlreadyExists`/1-bit 静默翻转 7 类注入动作；
    - 新增永久只读历史二进制格式黄金兼容矩阵 [`tests/fixtures/golden/`](tests/fixtures/golden/)（12 套真实冻结二进制样本，总重仅 `328 KiB`：覆盖 `Manifest v1/v2/v3/v4_future`、`kseg v1/v2`、`KCOL v1/v2`、`KEDG v1`、`KRBQ v1/v2`、`KSPL v1/v2`、`KENC v1`）与守护测试 [`golden_compat_matrix.rs`](crates/kallima-core/tests/golden_compat_matrix.rs)，确保未来任何格式演进 100% 向前/向后安全兼容；
    - 新增 ClickHouse 风格声明式 `.ktest` + `.reference` 回归执行器 [`regression_runner.rs`](crates/kallima-core/tests/regression_runner.rs) 与 **`182`** 条分层回归套件 [`tests/regression/`](tests/regression/README.md)（`0_fast` `160` 条 + `1_matrix` `10` 套多引擎×多缓存档笛卡尔零分歧对比 + `2_chaos` `12` 套确定性故障/OOM 恢复，全量运行仅 **`30.28 s`**）；
    - 新增无外部依赖确定性 [`sqlancer_fuzz_and_oom.rs`](crates/kallima-core/tests/sqlancer_fuzz_and_oom.rs)：120 轮 SQLancer Kleene 三值逻辑恒等式与 ZoneMap/Bitmap/Bloom 零假阴性差分 Fuzz、写/Compaction/冷查全路径逐分配 `inject_oom_after(n)` OOM 扫荡（同步捕获并修复 `EngineInner::drop` 与 `sync_scheduler_after_compaction` 中 `DeltaOverlay` 外部统计清零缺陷，实证 **0 字节 `MemoryReservation` 泄漏与 0 FD 泄漏**）以及明文/`KENC v1` Multipart 中断零残片 + 1-bit 翻转 100% 捕获验证；
    - 新增公开标准横评脚本 [`benchmarks/public/`](benchmarks/public/README.md)（`bench_cohere_vector.py` 复现 `cohere-768d` `20k` 冷查下行 **`3.17%`**、`Recall@10 = 1.0000`；`bench_locomo_memory.py` 5 类 60 题 Agent 记忆消融实证 Kallima Full 达 **`Hit@5 = 96.7%`**、`MRR = 0.8603`、过时事实泄漏 **`0.0%`**，远胜纯向量 `56.7%` / `40.0%` 泄漏）。
  - **Slice 22（零守护进程 Agent 记忆 MCP Server `kallima mcp`、Fail-Open 生命周期 Hooks `kallima hook` 与 Antigravity/Claude Code/Codex 插件套件，已交付，零新增外部 crate 依赖）**：
    - 在 [`crates/kallima-cli`](crates/kallima-cli/Cargo.toml) 内置纯 Rust JSON-RPC 2.0 `stdio` MCP Server（[`mcp.rs`](crates/kallima-cli/src/mcp.rs) + [`memory.rs`](crates/kallima-cli/src/memory.rs)，仅复用 workspace 已有 `reqwest`/`ulid`/`tokio`，保持 `kallima-core` 零网络/模型依赖，静态二进制体积维持 **`24 MiB`**）：由宿主按需拉起、EOF 优雅停机、零常驻端口；提供 `10` 个高语义记忆工具（`memory_remember`/`memory_recall`/`memory_supersede`/`memory_lineage`/`memory_relate`/`memory_graph`/`memory_forget`/`memory_namespaces`/`memory_snapshot`/`memory_stats`）、MCP Resources/Prompts 与可选 Fail-Open OpenAI/百炼/Ollama Embedding 桥接（断网/超时自动降级至 `BM25 + edges.kcol Graph + Bi-Temporal + ACT-R`）；
    - 新增严格 Fail-Open 生命周期钩子 [`hooks.rs`](crates/kallima-cli/src/hooks.rs)（`kallima hook session-start|pre-invocation|stop`）：完整对齐 Antigravity protojson 契约，`PreInvocation` 严格门控 `invocationNum == 0` 并按会话去抖，`Stop` 仅读取受限 `64 KiB` transcript 尾部记录 30 天 TTL 轻量 episode 且永不阻塞回合结束；任何存储异常、损坏 URI、超时或非法 JSON 均内部捕获并返回精确 `{}` 与退出码 `0`（绝不破坏宿主主任务）；
    - 新增一键插件安装器 [`install.rs`](crates/kallima-cli/src/install.rs)（`kallima mcp install --target antigravity|claude|codex`）与便携模板 [`integrations/`](integrations/README.md)，并在本机真实 Antigravity 工作区完成端到端联调（MCP 冷启握手 **`7.10 ms`**、`SessionStart` **`16.62 ms`**、`PreInvocation` 召回 **`23.94 ms`**、去抖 **`10.94 ms`**、`Stop` **`16.76 ms`**、断连故障 Fail-Open **`6.99 ms`**）。

  - **Slice 23（查询级 Range 合并与受控并行预取）**
    - 冷开 `tantivy-split-v2` 时，拿到 KSG2 目录后可同时取 `docs.kcol` 和 KSP2 尾部。校验并发布 Hotcache 后，将探测中完整覆盖且含索引数据的 16 KiB 块复用到磁盘缓存。旧段可直接读取，默认引擎仍为 `tantivy-split-v1`。
    - [查询批次](crates/kallima-core/src/index/fulltext/query_ranges.rs)在同步查询线程上通过 Tantivy 的实际读取定位范围。对多个词先收集倒排块，短语再收集位置块。Top-K 确定后每 64 个候选收集一次压缩文档块。Hotcache 或 Tantivy 已返回的数据直接使用，缺页时仅在探测作用域内返回专用的延迟读取信号。读取完成后按原排名取回文档，真实错误向上传递。
    - 每批对齐、去重后最多 64 块（1 MiB），受 `io.max_inflight_bytes` 和查询可用内存约束。响应缓冲和块引用按两倍逻辑块大小预留，批次结束释放。超预算、绕过缓存或无法提前定位时沿用按需读取。缓存与在途去重沿用 [lazy_ft](crates/kallima-core/src/cache/lazy_ft.rs)，仅合并连续缺块，不跨空洞。启用 KENC 时实际下载量仍按密文范围计费。
    - [I/O 调度器](crates/kallima-core/src/storage/io_scheduler.rs)在 Range 去重后让同一执行上下文中的各段共享 `io.max_parallel_ranges`（默认 4），也限制对冲副本。全局优先级和在途字节配额继续生效。不同查询可独立使用各自的并行额度。

  - **Slice 24（按需读取 `docs.kcol` 正文）**
    - [KSG2 写入器](crates/kallima-core/src/storage/kseg/doc_ranges.rs)为 KCOL v1 中至少 4 个文本块且编码后正文合计至少 256 KiB 的新段生成可选的 `docs_ranges`。每个 Zstd 帧记录压缩长度、原始长度和压缩字节 CRC32。首帧覆盖头部、ID 和时间戳，中间每帧对应一个最多 256 行的文本块，末帧覆盖属性、有效期、ACT-R 和 KCOL 目录。顺序解压仍得到完整的原始文件，已有段无需迁移，重写时按同一规则判断。
    - [按需读取器](crates/kallima-core/src/cache/lazy_docs.rs)校验帧长度、覆盖范围及合并 CRC32。无图遍历的查询可先读首尾帧，缓存为独立的 `docs.kcol.meta`，仅在私有读视图内调整列偏移。所有属性仍随元数据读取。全局排名后每 64 条结果按段和正文页分组，过滤被覆盖、删除、过期或不在有效期的行。只合并连续缺页，按原顺序返回结果和摘要。
    - 正文批读沿用查询级并行上限，单批压缩字节目标取 1 MiB、在途字节上限和查询剩余内存的最小值。单页不可拆分，仍需通过内存预留。内存块缓存与磁盘 `docs_blocks/` 共用现有淘汰机制，磁盘页校验失败可重新下载。图查询、需要原文的写入和压缩会补齐完整文件。点查的行为见下文 Slice-93。没有帧目录的段继续整项读取。
    - 散布在不同页的 Top-K 会增加 Range 数和排名后的等待时间。下载量、请求数与耗时的取舍见 [MinIO 实测](BENCHMARKS.md#23-slice-24-docskcol-按需-range-读取)。

  - **Slice 25（S3 正文页自适应 Range 合并）**
    - [原生 S3 客户端](crates/kallima-core/src/storage/range_cost.rs)复用正常 Range GET，在 Kallima 的调度队列和重试退避之外分别测量响应头等待时间、响应体传输速度。只采纳成功、范围和长度匹配的响应，至少 32 KiB 才更新速度。每个客户端保存两项指数移动平均值，新样本权重为 1/4，启动时间和速度的单次样本分别封顶 500 ms、256 MiB/s。无需额外请求。SDK 内部重试与缓冲仍会影响估计。
    - [正文读取器](crates/kallima-core/src/cache/lazy_docs.rs)在每段每批内先归并连续缺页，再按空隙字节数从小到大选择合并边界。跳过跨越本批已命中缓存页的空隙。每轮可用请求数取查询与前台并发上限的较小值。只评估能减少整轮等待的方案，以节省的轮数乘以每轮启动时间（扣除 5 ms 余量），再减去两倍的额外传输时间。取预计收益最大的正值方案，收益相同时少传字节。
    - 同一次排名的所有段和 64 条结果窗口共享 `io.docs_range_overfetch_bytes`（默认 384 KiB，Python 同名参数）。先按最大正文帧乘以结果数保留必要的读取额度，额外下载不超过本批必需压缩字节的两倍，计入查询内存、1 MiB 批次和存储流量。只校验、解码和缓存实际命中页。配置为 0、样本不足、启动时间不超过 5 ms、绕过缓存、启用 KENC 或使用其他存储后端时不跨空隙。全文索引、元数据及磁盘格式沿用已有规则。
    - [MinIO 对比](BENCHMARKS.md#24-slice-25-s3-正文页自适应-range-合并)记录了 20 ms 延迟下的下载成本和耗时，以及低延迟、低带宽和紧预算下的行为。

  - **Slice 26（跨段并行正文回填）**
    - [排名后的回填阶段](crates/kallima-core/src/engine.rs)对每个最多 64 条结果的窗口记录待补正文的原始位置。已加载完整正文的段和增量写入保留原文。各段先查内存和磁盘缓存，对缺页按段内成本估算合并 Range，沿用整次排名共享的额外下载预算。不同对象的字节区间始终分开。
    - [正文读取器](crates/kallima-core/src/cache/lazy_docs.rs)按轮次调度各段的第一个、第二个及后续 Range。所有段共享同一批次的压缩字节和查询内存预留，并发度取 `io.max_parallel_ranges` 和 `io.max_foreground_concurrency` 的较小值。每次响应完成后只校验、解码和缓存所需的页，按排名位置写回。失败或取消时丢弃未完成的读取并释放预留，查询不会返回部分结果。
    - [多段 MinIO 对比](BENCHMARKS.md#25-slice-26-跨段并行正文回填)覆盖跨段命中、命中集中在一页、未命中、缓存复用及单路并发。此次并行化仅涉及排名后的正文读取，全文检索和元数据读取沿用原流程。

  - **Slice 27（跨段并行读取全文索引）**
    - [BM25 查询调度](crates/kallima-core/src/engine/bm25.rs)在异步协调阶段选出按需读取全文索引、且能在索引内完成过滤的段。至少两段符合条件时，按从新到旧的顺序分批提交到现有查询 CPU 池。批宽取 `runtime.query_cpu_threads`、`runtime.max_query_cpu_queue`、`io.max_parallel_ranges`、`io.max_foreground_concurrency` 的最小值，默认 2。查询线程无需等待同一线程池里的子任务。
    - 每个任务共享原查询上下文和 Range 额度，段内继续执行 KSP2 按需读取、预取和块缓存逻辑。索引候选数计入增量覆盖和段内删除，并以段行数为上限。用现有每条候选的内存估算预留查询额度，估算超过查询或全局剩余内存一半时回退串行。需要取回整段候选再做过滤的段、完整加载的索引和单路配置也沿用串行路径。
    - 每批全部结束后检查取消、超时和错误。队列满时保留已完成的结果，未提交的段交给后续串行搜索。[查询合并](crates/kallima-core/src/engine.rs)按原段序应用删除位图、新段遮蔽和增量覆盖，再参与排序和正文回填。`bm25_us` 与 `query_phase_us` 均计入跨段搜索的实际经过时间。详见[多段 MinIO 对比](BENCHMARKS.md#26-slice-27-跨段并行读取全文索引)。

  - **Slice 28（按查询词读取大词典）**
    - [KSP2 正文词典读取](crates/kallima-core/src/index/fulltext/sparse_terms.rs)对普通分词和短语查询按词项遍历 Tantivy 0.22 的 FST v2。先读取头部和根节点，按需向前读取子节点所在的 16 KiB 块。沿路径缺页时向前覆盖最多 64 KiB，按块对齐。相邻的词频及倒排位置表在不超过 256 KiB 且预算允许时与根节点合读。所有远程请求使用已有缓存、I/O 调度和查询限额。
    - 仅有一个 Tantivy 内部段、未设置过滤条件和字段加权且所有正文词都缺失时可提前返回空集。其他命中由查询私有的读取器使用原词编号和原始倒排数据执行 BM25、短语匹配、过滤和 TTL 检查。共享缓存只接收原始块。现有段无需重建。
    - 正文 FST 限 256 KiB 至 8 MiB，分词结果限 64 个词、合计 4,096 字节。为满足 Tantivy 的文件切片长度，查询仍需预留等长缓冲区、合读的词频表和构建时的 2 MiB 临时额度。超出范围、预算不足、多内部段、前缀及模糊查询沿用完整词典。v1 和本地完整索引读取逻辑不变。见 [MinIO 下载量与耗时对比](BENCHMARKS.md#27-slice-28-按查询词读取大词典)。

  - **Slice 29（FST 导航节点热缓存）**
    - [建段探测](crates/kallima-core/src/index/fulltext/term_hotcache.rs)复用 Slice 28 的正文 FST 适用范围。先保留头尾、根和一级分支，再按文档频率选出最多 32 个出现在多篇文档中的词，每条路径最多取前 64 字节，最后补充第二个字节之后不超过 24 个节点的单分支短链。文档频率来自建段时的一次词典遍历，无需查询日志。节点预算为 8 KiB，合并相邻区间后保留最多 192 段 FST 切片，另存字段的 16 字节尾部。
    - [KSP2 打包](crates/kallima-core/src/index/fulltext/tantivy_hotcache.rs)按文件名和偏移写入原始 KHOT v1 切片。若 JSON 目录、压缩后的热缓存和尾标合计超过 32 KiB，舍弃新增切片并保留原有缓存。无需修改存储格式或客户端配置。新建及重新合并的段可以获得这些切片，既有段继续按原计划读取。
    - [查词](crates/kallima-core/src/index/fulltext/sparse_terms.rs)按节点检查完整覆盖，部分片段不会使整块被视为已缓存。缺少节点时仍通过原有 Range 调度读取。缓存中的导航路径能确认所有正文词缺失且允许提前返回时，跳过词频及倒排位置表的下载。命中时仍使用原始词编号和 Tantivy 评分。详见 [MinIO 对比](BENCHMARKS.md#28-slice-29-fst-导航节点热缓存)。
  - **Slice 30（段尾与文档元数据合读）**
    - [KSG2 写入](crates/kallima-core/src/storage/kseg.rs)对带 `docs_ranges` 和全文索引、没有向量和边的段按 `seg_meta.json → ft.idx → docs.kcol → 目录 → 24 B 尾标` 排列。正文页仍夹在两帧元数据之间。Manifest v3 的 `SegmentRef.docs_tail_bytes` 可选，表示从最后一帧起到段末的明文字节数。写入与读取都限制为 1 MiB 和段大小 1/4 的较小值。KSG2 和 KCOL 版本不变，旧读端仍按目录中的名称与偏移寻址。Rust 端手写 `SegmentRef` 字面量时，未知长度填 `None`。
    - [冷启动](crates/kallima-core/src/cache/mod.rs)在需要文档元数据且本地缺失时按提示读取段尾，以实际尾标、目录校验和帧表为准。缺少提示或预算不足时仍可按原路径探测，短尾提示也能防止补目录时读入末页正文。[元数据读取](crates/kallima-core/src/cache/lazy_docs.rs)复用后帧已有字节，遇到部分覆盖只补缺失部分。完整覆盖后，若前帧紧邻本次必读的 KSP2 尾部或完整全文索引，合成一个不跨间隙的 Range。合读上限 1 MiB，受在途字节、内存和查询限额约束。
    - 每帧仍按原始边界验证 CRC32 和 Zstd 长度。KSP2 打开包保留校验、缺失前缀补读及完整块缓存。各读取继续经过 StorageClient，复用限流、计量和 KENC 明文偏移转换。既有段无需迁移，新布局在新建段或重新合并后生效。详见 [MinIO 实测](BENCHMARKS.md#29-slice-30-段尾与文档元数据合读)。
  - **Slice 31（按命中词读取 TermInfo）**
    - [建段](crates/kallima-core/src/index/fulltext/term_hotcache.rs)复用 Slice 29 的正文 FST 探测。在 `tantivy-split-v2` 的单段词典上，若 TermInfoStore 不超过 256 KiB，则尝试在 KHOT v1 中保留原始块目录。优先选取至多 32 个高文档频率词对应的块，再考虑至多 32 条已完成的短路径。按块去重，热块原始字节不超过 8 KiB，连目录不超过 16 KiB。若压缩后的 KSP2 打开包超出 32 KiB 探测范围，先去掉新增的 TermInfo 提示，再按原策略处理 FST 导航片段。
    - [块目录校验](crates/kallima-core/src/index/fulltext/term_info.rs)限定于 Tantivy 0.22 的布局。每 256 个词一组，核对词数、目录长度、逐块偏移、位宽、末块条数和总长度。目录中包含各组首词的完整信息。其他命中词复用完整的热块，剩余缺块取覆盖它们的最小连续区间，沿用 16 KiB 对齐读取、缓存与查询预算。多词之间可能包含未命中的块，避免为每个词单独请求。
    - [查询私有词典](crates/kallima-core/src/index/fulltext/sparse_terms.rs)只暴露命中词的原始编号。Tantivy 按这些编号解释词频、倒排表及位置偏移，继续使用原始评分和过滤逻辑。缺少完整目录、旧段或预算不足时保留原读法。存储格式和外部 API 保持兼容，已有段在重新合并后获得新提示。详见 [MinIO 对比](BENCHMARKS.md#30-slice-31-按命中词读取-terminfo)。

  - **Slice 32（缓存短倒排表）**
    - [建段时选择倒排表](crates/kallima-core/src/index/fulltext/term_hotcache.rs)。对能生成 TermInfo 目录的单段 v2 正文词典，复用前两轮选出的至多 32 个高文档频率词和 32 个短路径词。仅考虑长度在 1 B 至 4 KiB 之间的完整倒排表，优先选短表，同长度时优先选文档频率高的词。按物理起点去重，每段新增倒排数据最多 8 KiB。
    - [独立记录读取范围](crates/kallima-core/src/index/fulltext/tantivy_hotcache.rs)。在段打开和常规探测完成后，用 Tantivy 的 `WithFreqs` 读取选中的倒排表，取得 `.idx` 文件中的实际范围。只有文件、条数、边界、顺序和长度校验通过时才复制原始片段。相邻列表之间的空隙不计入缓存。压缩后的完整打开包超出 32 KiB 时，依次舍弃倒排表、TermInfo 和 FST 导航提示。
    - 维持 KSP2 与 KHOT v1 格式。普通查询和批量预取先查完整缓存片段，未覆盖的部分仍由原有的 16 KiB 对齐块路径处理。短语查询所需的 `.pos` 仍按需读取。Slice 31 读端已经可以利用新片段，旧段无需迁移，新建段或重新合并后获得这项优化。详见 [MinIO 实测](BENCHMARKS.md#31-slice-32-缓存短倒排表)。

  - **Slice 33（从快速字段读取命中文档 ID）**
    - [建段](crates/kallima-core/src/index/fulltext/tantivy_hotcache.rs)保留原有的 4 KiB 小文件规则。仅有一份 `.fast` 文件且原始长度不超过 64 KiB 时，尝试用整个文件替换其元数据片段。计算实际的 KHOT 压缩长度、JSON 和尾标总长。若超过 32 KiB 探测预算，先恢复原有的元数据片段，再按原规则处理倒排表和词典提示。KSP2 和 KHOT v1 格式保持不变。
    - [惰性 v2 读端](crates/kallima-core/src/index/fulltext/tantivy_backend.rs)只在单个 Tantivy 段的 `.fast` 由一份完整热片段覆盖时打开 `doc_id` 字符串列。校验字段未分词、行数与段相符且每行恰有一个值。BM25 排名完成后，用 Tantivy 的段内文档号查出词典序号，再解码原始 ID。建段、合并和字典排序都可能改变顺序，此处不依赖 `docs.kcol` 行号。
    - 单段至多 8 个候选命中时直接查词典。超过 8 个时按词典序号排列候选，顺序读取词典至最后一个所需序号，再把 ID 填回原排名，避免逐次解码同一前缀压缩块。临时排序空间计入查询内存预算。
    - 缺少完整列、排序预算不足或任一命中无法解码时，按原排名整体回退至 `.store` 批量读取。旧段中已完整缓存的小文件可直接受益，其他段可在新建或重新合并后获得完整缓存。正文仍按排名从 `docs.kcol` 按页回填。详见 [MinIO 实测](BENCHMARKS.md#32-slice-33-从快速字段读取命中文档-id)。

  - **Slice 34（格式兼容与单流对照）**
    - 存储读入、冲突胜者确认、恢复、清扫与完整性检查统一验证清单格式。压实回收前检查到期历史清单。发现不支持的受保护清单时停止相关操作，不回退到更早的版本。
    - 常规单流引擎读写复用已验证的清单，不增加路由对象或请求。直接调用底层 WAL 追加、清单提交和空间删除接口时需校验现有头。具体测量见 [MinIO 对照](BENCHMARKS.md#slice-34)。

  - **Slice 35（稳定哈希与不可变目录）**
    - [实验目录](crates/kallima-core/src/storage/routing.rs)将原始 UTF-8 ID 映射到 64 位哈希空间，以有序半开区间路由。拆合时仅重写受影响的叶页并返回新根。旧根可独立读回。详见[格式约定](docs/COW_MANIFEST_DESIGN.md#31-小空间保持原路径)和 [MinIO 实测](BENCHMARKS.md#slice-35)。
    - 仅单元测试和显式 Cargo 特性 `experimental-routing` 编译此模块。默认引擎仍使用 v3 单流协议。根发布、跨片写入和回收隔离分阶段验收。

  - **Slice 36（编号根提交与检查点）**
    - [实验根日志](crates/kallima-core/src/storage/root_chain.rs)用编号条件创建发布完整路由视图。有效链从当前头验证至检查点。提交结果依据活动槽内的原始字节判定，头推进后丢弃旧证明重查。
    - 证据不足时返回不可自动重试的 `KLM-4005`，持原提案可在重启后查证。物理删除由 Slice 40 的独立清扫流程执行。详见 [MinIO 故障验证](BENCHMARKS.md#slice-36)。

  - **Slice 37（固定路由的多 WAL 合批）**
    - [实验写入端](crates/kallima-core/src/routed.rs)在同一固定根上检查条件与幂等键，将分区载荷并行上传后统一提交。读者按已验证的清单重放，校验 CRC、集合校验和、各流水位和批内位置。[MinIO 实测](BENCHMARKS.md#slice-37)覆盖部分上传、重试和跨片生效。
    - 仅在隔离前缀使用。当前按全量重放验收，未对生产引擎开启多流写入。
  - **Slice 38（跨流读快照）**
    - [实验读视图](crates/kallima-core/src/routed/snapshot.rs)固定根、路由、每条流的水位和读时间。按完整 ID 覆盖后过滤 TTL 与有效期，点查、计数和默认 ID 分页共用可见集合。
    - 冷续页只重放原根的前缀，游标不延长保留期。[MinIO 实测](BENCHMARKS.md#slice-38)记录跨片修改前后的读视图和过期错误。
  - **Slice 39（共享段查询与归并）**
    - [实验查询计划](crates/kallima-core/src/routed/search.rs)合并相同 KSEG 与位图的引用。已打开的段提供索引加速，读快照仍由完整 WAL 重放确定。仅复用与快照行完全相同的版本，其余可见行走精确路径。
    - 在可见行上统一计算 BM25。余弦向量按段前置过滤，候选以原始 f32 重算，分支全局排序后融合。聚合直接投影快照行。[实测](BENCHMARKS.md#slice-39)区分建计划、热查询与远端读取。
  - **Slice 40（可达性 GC 与发布隔离）**
    - [保护登记](crates/kallima-core/src/storage/root_chain/guards.rs)记录原提交身份、保留窗口和任务尝试。命名读快照同时保存读时刻。普通游标不登记保护。
    - [清扫](crates/kallima-core/src/storage/root_chain/gc.rs)先按代际标记，使用与写者相同的下一根槽隔离候选，再次检查保护并集和对象身份后才执行删除。可在部分删除后冷启动接管。[MinIO 故障实验](BENCHMARKS.md#slice-40)覆盖提交竞争、宽限期和回收。
  - **Slice 41（受隔离的 v3 首次升级）**
    - [升级协议](crates/kallima-core/src/storage/root_chain/upgrade.rs)以准备记录冻结旧目录，用同一 WAL 槽上的条件创建排序在途写入与封存。控制帧不占用户序号。新根保留源清单、段、位图和未压实尾部。
    - [回放](crates/kallima-core/src/routed/legacy.rs)从压实基线恢复文档、向量和写条件，再重放旧尾部与分区流。[MinIO 验证](BENCHMARKS.md#slice-41)包含丢失回执与重启。默认 SDK 不启动升级。
  - **Slice 42（手动在线拆分与归并）**
    - [手动切换](crates/kallima-core/src/storage/root_chain/topology.rs)通过一次根提交同时保存原路由的最后完整批次和新目录。新分区使用新编号，未变更范围保留原流及本地水位。旧快照和封存批次继续保护其路由页。
    - [MinIO 验证](BENCHMARKS.md#slice-42)按角色区分前台读写、路由切换和一次性准备。实验仍重放历史 WAL，尚未启用自动切换。
  - **Slice 43（有界归并与完整批次发布）**
    - [有序输入](crates/kallima-core/src/compact/merge.rs)用 K 路归并选出最新可见 ID。[分段](crates/kallima-core/src/compact/chunks.rs)按行数和逻辑输入字节封口，所有输出一次提交。默认每段 25 万行、256 MiB。新 `KRBQ v3` 仅在 ID 字节偏移超出 u32 时使用。
    - [分区流整理](crates/kallima-core/src/storage/root_chain/streams/fold.rs)按完整根水位替换已提交批次，保留删除标记。旧根和快照仍保护其全部输入。[故障与实测](BENCHMARKS.md#slice-43)区分 v3 KSEG 和 v4 的有序操作文件。
  - **Slice 44（后台预算与背压）**
    - [共享预算池](crates/kallima-core/src/storage/root_chain/budget.rs)按通知处理一个命名空间。限制同时运行的整理任务，每空间最多一项，读写分别限速，临时归并文件按实际写入预留字节。默认 SDK 不启动后台分片整理。
    - [同参数实验](BENCHMARKS.md#slice-44)核对拆合时磁盘额度不足的退让、恢复后继续追加及第二轮清空积压。
  - **Slice 45（并行范围任务，本机验证）**
    - [构建协议](crates/kallima-core/src/storage/root_chain/streams/fold/workers.rs)将输入、ID 范围、接管令牌和验收结果绑定到根。离线导入一次发布。已有分区日志可在前台继续追加时整理，通过保留截点之后的完整批次接回新根。
    - [MinIO 故障验证](BENCHMARKS.md#slice-45)覆盖同一台机器上的独立进程和隔离容器。本次按本地多容器模拟验收，真实跨机压实留作后续验证。
  - **Slice 46（自动拆合，本机验证）**
    - [实验控制器](crates/kallima-core/src/storage/root_chain/adaptive.rs)只为活跃 v4 空间统计已提交的写入次数和字节数。宿主负责合并各写者的完整窗口并报告资源压力。拆分要求连续可用的同一切点，合并要求相邻合计负载持续较低。冷却、热点偏斜、根饱和与积压都会抑制切换。
    - 自动切换复用后台配额、不可变目录页与根条件提交。默认引擎和 SDK 保持原样。[千万条对照](BENCHMARKS.md#slice-46)单独核算路由、v3 升级与完整重放的成本。
  - **Slice 47（只读惰性快照）**
    - [LazySnapshot](crates/kallima-core/src/routed/snapshot/lazy.rs) 冷开只读 v4 根链、目录及升级证据。点读前后证明原根仍有效，按 ID 保留胜出记录，旧段逐个探测，命中后按需回填正文。同步快照、写入和 GC 的校验语义保持不变。
    - [千万条对照](BENCHMARKS.md#slice-47)区分快照就绪、首次点读和全量校验。旧段定位、增量验证及扫描的边界见[后续规划](docs/COW_MANIFEST_DESIGN.md#lazy-roadmap)。

  - **Slice 48（持久化主键索引）**
    - [主键索引](crates/kallima-core/src/storage/root_chain/points.rs)将旧段和 KRUN 分层定位。旁路文件通过条件根提交发布，继承可达性保护与隔离回收。重写 KRUN 使对应索引失效，封存的旧段索引可继续复用。
    - [单条和批量点查](docs/COW_MANIFEST_DESIGN.md#point-index)按需读取目录、过滤器、精确 ID 页及胜出行。可分帧的标量 KCOL 直接按正文块回填。[同参测量](BENCHMARKS.md#slice-48)分别统计冷开、命中、未命中和一次性构建。

  - **Slice 49（增量写入）**
    - [条件写](crates/kallima-core/src/routed/working_set.rs)读取同一根中数据变更及条件检查引用的原始版本，按用户顺序维护局部状态。跨片替换同时处理新旧 ID。已发布的索引允许跳过无关历史段。
    - 设置 `max_docs` 时随 WAL 水位提交[精确存活计数与近期到期时间](crates/kallima-core/src/routed/live.rs)。超过已知范围时按元数据和有序增量重算。[千万条对照](BENCHMARKS.md#slice-49)分开记录准备、提交和冷开销。

  - **Slice 50（WAL 与 KRUN 增量验证）**
    - v4 写者可调用 `enable_incremental_validation()`。通过 `root_log()` 与压实和切换共享[最近一次检查的文件身份](docs/COW_MANIFEST_DESIGN.md#proof-reuse)。仅在强一致 LIST 和可靠 ETag 的对象存储上使用。原有根格式和默认严格验证保持不变。
    - 每轮重新检查代际、根链、路由和完整水位。可能命中的 WAL 批次仍读取全部分片。冷绑定、显式恢复、全量回放和 GC 不使用缓存跳过数据检查。[逐阶段验证](BENCHMARKS.md#slice-50)包含 LIST 开销。

  - **Slice 51（按 ID 流式扫描）**
    - v4 惰性快照提供 [scan、count、page 和冷续页](crates/kallima-core/src/routed/snapshot/lazy/scan.rs)。顺序遍历主键页，在每个窗口内按对象合并相邻 Range，恢复 ID 顺序。无索引的旧层外排行位置。与已排序的补丁、归并文件和分区 WAL 归并，最后判定可见性。
    - [单属性分组](crates/kallima-core/src/routed/snapshot/lazy/aggregate.rs)可逐组输出计数和可选求和。高基数超出驻留预算时按输入次序外排，组间再按计数和键排序。详见[资源界限](docs/COW_MANIFEST_DESIGN.md#lazy-scan)与[千万行实测](BENCHMARKS.md#slice-51)。

  - **Slice 52（对象存储上的分区全文查询）**
    - 通过 [主键文件中的精确正文词数](docs/COW_MANIFEST_DESIGN.md#routed-bm25)和可选的原始词频 SPI，在单根上聚合跨段文档频率和平均文长。先判定可见性与过滤，再统一排名。旧段和分区尾部使用相同的短语频率定义。
    - `LazySnapshot::search_text` 支持正文标准查询与短语。调用方使用同根批量点读回填。未建倒排的增量和可见性元数据仍有扫描成本，[逐请求测量](BENCHMARKS.md#slice-52)区分正文帧、索引、元数据和候选。

  - **Slice 53（分区向量检索与精排）**
    - [单根向量查询与混合检索](docs/COW_MANIFEST_DESIGN.md#routed-vector)共用历史所有权和增量遮罩。KRBQ 按候选分区取数，按空间的 KDVC 槽位取回原始向量。与增量行统一按余弦分数和 ID 排序后，再按全局分支排名融合。
    - 稀疏直读和未建分区索引的精确扫描单列次数与行数。[同一向量集对照](BENCHMARKS.md#slice-53)核对 Recall@10、跨段候选、原始向量下载和连续查询开销。

  - **Slice 55（减少分区全文的远程读取）**
    - [正文倒排遍历](crates/kallima-core/src/index/fulltext/tantivy_backend/postings.rs)按内部段分别检查 FST。共享读取器不持有裁剪的词典，未命中的内部段不会被批量预取重新打开。原有 KSEG、KSP2、KPI 和根格式保持兼容。
    - [同快照内复用未命中段的语料统计](docs/COW_MANIFEST_DESIGN.md#sparse-body)，重新计算增量可见性、全局 BM25 与排名。见[冷、热查询逐项对照](BENCHMARKS.md#slice-55)。Slice 54 的多档规模验收仍独立进行。

  - **Slice 56（跨段词项裁剪与全局语料统计）**
    - [带词项目录的 KPI](docs/COW_MANIFEST_DESIGN.md#text-pruning)按组聚合各段 Bloom 块，按段和全局保存非空文档数与精确词数。新根要求 `text_pruning_v1`，沿用不可变对象和根发布流程。
    - [路由全文查询](crates/kallima-core/src/routed/snapshot/lazy/text.rs)先检查覆盖、有效期和增量遮罩，再裁剪确定缺词的段。可能命中的段仍查原倒排，过滤或可见性发生变化时保留逐行判定。见[千万条同参实测](BENCHMARKS.md#slice-56)。

  - **Slice 57（高频单词项与 Top-K 提前终止）**
    - [同词频、同正文长度的分组](docs/COW_MANIFEST_DESIGN.md#text-impacts)按完整文档频率评分。分支 K 不超过 16 时只读取可能进入结果的 ID 页，边界同分组全部参与比较。未收录的词、过滤、可见性变化和可见增量继续走原有查询。
    - 新页仅随 KPI 发布，要求 `text_impacts_v1`。旧根仍按原格式读取，普通重建不会自动提升旧根所需的读取版本。见[千万条全量评分对照](BENCHMARKS.md#slice-57)。

  - **Slice 58（批量正文回填）**
    - [批量主键读取](docs/COW_MANIFEST_DESIGN.md#batch-hydration)按树层分组定位，按物理顺序合并连续投影和正文帧，分段并行读取。合并后的每个页和帧均独立校验，保留输入顺序、重复和缺失位置。
    - 同一次迁移根复核复用布局验证已读的根，保留两次独立的代际与头部检查。无需重建索引。见[同一根上的分阶段对照](BENCHMARKS.md#slice-58)。

  - **Slice 59（压实按页读取正文）**
    - [旧段归并](crates/kallima-core/src/compact/chunks.rs)先按主键和存活属性统计列类型，跳过 KCOL 正文。第二遍按胜出的段与物理行号取值。每个合并任务最多保留 16 个读者的当前页，合计目标上限 8 MiB。超大页单独使用，切换读者或构建索引前释放，最终输出开始构建前释放所有输入页。
    - [全文构建](docs/COW_MANIFEST_DESIGN.md#kcol-build)从暂存 KCOL 顺序读取，每页最多 256 行。投影仍使用原列目录和时间字段。KSP2 按 Tantivy 已提交的段选择索引组件，避免将清理中的旧文件打包。共享读者、随机点读和磁盘格式不变。见[千万行压实对照](BENCHMARKS.md#slice-59)。

  - **Slice 60（分词版本与旧段迁移）**
    - `bilingual-bigram-v2` 对连续中日韩文字保留所有相邻双字词，孤立字符用单字，英文保留否定词 not。`en-stem-v2` 额外对纯 ASCII 字母词按 Snowball 英文规则提取词干。两个 v1 ID 和缺省解码不变。Python 包提供可选的 `tokenizer-jieba` 功能。
    - 常规路径按段分词及高亮，增量沿用引擎配置。含 v2 段的清单要求 `tokenizer_v2`，旧客户端不能错误地按 v1 重开。先升级所有客户端再用 `compact_full` 切换。原快照仍按原清单读取。回退也需要用新版程序按旧 ID 重新压实。
    - 实验路由将统一的 v2 ID 写入升级准备记录、封印和派生统计，声明 `routed_tokenizer_v2`。迁移前先在常规路径统一分词版本，再重建词长、词项裁剪和提前终止索引。混合版本和不支持的 ID 拒绝路由全文操作，仍可点读。全新路由根和没有持久化段的升级维持双语 v1。参见[准入标准](docs/COW_MANIFEST_DESIGN.md#tokenizer-upgrade)和[分组实测](BENCHMARKS.md#slice-60)。

  - **Slice 61（精排向量行缓存）**
    - [常规懒加载与分区检索](docs/COW_MANIFEST_DESIGN.md#rerank-cache)共享分段块缓存。物理段对象键含代际，KDVC 行使用绝对字节区间，主向量、命名向量和不同代际互不串读。仅对至少 64 维且容量足够的原始行查缓存。命中时用本次查询和距离度量重新评分。
    - 先检查整列范围，再合并未命中的行。校验响应长度、行边界和有限值后整批允许写入，逐行争取预算。绕过模式可读已有行，不提升也不写入。并发填充保留已有条目，首次并发请求可能重复下载。见[两种维度的冷、热和驱逐对照](BENCHMARKS.md#slice-61)。

  - **Slice 62（向量扫描与候选选择）**
    - [懒加载的标量过滤与时间窗口](docs/COW_MANIFEST_DESIGN.md#vector-cpu)保留 KCOL 行号位图，叠加删除和新版本遮罩。无过滤且时间窗口覆盖全部行时，仅检查探测行的跨段和增量覆盖。段无删除且没有更新来源时可跳过该检查。探测量和直读阈值仍按原策略决定。
    - 近似候选按估算分和物理槽号选取固定预算的前缀，再排序。常规自适应精排保留误差上界可能入选的候选，按第 K 大下界裁剪。沿用已有分区、行缓存和精排预算。见[零 HTTP 查询对照](BENCHMARKS.md#slice-62)。

  - **Slice 63B（高维向量自适应探测）**
    - 顶层 `shared_ivf_rerank = true` 或 Python `kallima.open(..., shared_ivf_rerank=True)` 启用[跨段共享精排](docs/COW_MANIFEST_DESIGN.md#shared-ivf-rerank)。仅对符合条件的 2 位高维余弦查询生效。各段先对可见行估分，合并候选后再按段读取原始向量。该选项默认关闭。Rust 完整构造 `EngineConfig` 时需补充此字段。
    - [冷查 Range 合并](docs/COW_MANIFEST_DESIGN.md#cluster-ivf)有两个独立选项。读取侧 `io.s3_coalesce_ranges` 在同一对象内预算额外的间隙字节，继续使用现有调度、重试、内存和取消机制。构建侧 `cluster_ivf_partitions` 将相近质心对应的载荷按物理地址聚集，目录仍按逻辑 ID 寻址。只有带 `0x20` 标记的 KRBQ v1 才允许非单调分区偏移。读取前须按物理地址校验完整覆盖。旧版读者会拒绝该标记。
    - 顶层 `reuse_ivf_window = true` 或 Python `reuse_ivf_window=True` 可为共享精排保留[一个候选窗口](docs/COW_MANIFEST_DESIGN.md#reuse-ivf-window)。每次查询仍按原一致性级别刷新。校验完整有序段视图及当前可见性，命中后继续原向量打分与正文回填。预算计入 HotReaders。Rust 完整构造 `EngineConfig` 或 `QueryProfile` 时需补齐新增字段。
    - 顶层 `adaptive_ivf_probes = true` 或 Python `kallima.open(..., adaptive_ivf_probes=True)` 允许默认 4-bit IVF 后端对[符合条件的单段查询](docs/COW_MANIFEST_DESIGN.md#adaptive-ivf)扩大探测范围。mmap 和 Range 共用分区选择逻辑。该选项与 `io.adaptive_ranges` 独立，旧配置默认关闭。完整构造 Rust `EngineConfig` 时需补充该字段。
    - [DBpedia 冷查对照](BENCHMARKS.md#slice-63b)显示精排召回提高，但远程流量也明显增加。切换开关无需重建索引。

  - **Slice 63C（低可见比例的分区读取）**
    - [过滤查询](docs/COW_MANIFEST_DESIGN.md#sparse-ivf)可使用 KRBQ v1 末尾的反向位置表合并两轮分区预取，按真实槽号复核可见块。部分前缀独立缓存，完整分区和 ID 表格式不变。下载后的合并响应按物理顺序拆分和释放，结果仍按粗排顺序打分。见[冷、热查对照](BENCHMARKS.md#slice-63c)。

  - **Slice 63D（冷查元数据）**
    - 初始代的有序 S3 LIST 可按最后一个实际 WAL 键续读。KSG2 段尾只补全缺失的 footer 前缀，再校验完整 CRC32。固定并发和自适应并发均可在额度充足时重叠读取文档元数据与向量头。见[一致性条件](docs/COW_MANIFEST_DESIGN.md#cold-query-metadata)和[冷查对照](BENCHMARKS.md#slice-63d)。

  - **Slice 63E（远程精排候选选择）**
    - 主向量普通远程精排先求全体候选的第 K 大下界，按原比较器选择保底行，再保留其余上界达标的行。预算只用于截取最后的有序前缀。精排行的顺序、Range 和最终分数保持一致。见[等价条件](docs/COW_MANIFEST_DESIGN.md#remote-rerank-selection)和[实测](BENCHMARKS.md#slice-63e)。
  - **Slice 63F（高维向量头首读）**
    - 以主向量分区数和段尾元数据为[有限长度的读取提示](docs/COW_MANIFEST_DESIGN.md#vector-prefix-probe)。索引头和目录校验决定真实长度及缓存内容。详见[冷、热查询对照](BENCHMARKS.md#slice-63f)。
  - **Slice 63G（重开后的分区前缀缓存）**
    - 先查内存再查磁盘。磁盘上的可用前缀按[同一准入规则](docs/COW_MANIFEST_DESIGN.md#partition-prefix-admission)进入分段块缓存。扩大筛选范围仍可提升为完整分区。见[重开对照](BENCHMARKS.md#slice-63g)。
  - **Slice 64（Range 并发与串行依赖）**
    - [调度器](docs/COW_MANIFEST_DESIGN.md#range-scheduling)默认固定并发 4。设置 `io.adaptive_ranges = true` 后，按已观测启动延迟选择 4、8 或 16 路，始终受 `max_parallel_ranges`、全局优先级、内存和在途字节限制。Python 可用 `kallima.open(..., adaptive_ranges=True, max_parallel_ranges=16)`。旧配置文件沿用默认值。Rust 完整列出 `IoConfig` 字段时需补充新开关。
    - 同一查询的跨段、预取和竞速请求共享额度。限流后降低新增请求的并发，取消或超时释放占用。原生 S3 自适应 Range 复用凭据，交由调度器统一重试。超出字节上限的自适应 Range 按物理区间串读，核对文件长度和版本标识。其他对象操作仍按原有规则调度。
    - 段尾解析后，在预算允许时同时读取独立的向量头和段内元数据。见[直连与 20 ms 冷查对照](BENCHMARKS.md#slice-64)。

  - **Slice 65（大词典与内部多段）**
    - [按词查询](crates/kallima-core/src/index/fulltext/sparse_terms.rs)在同一查询私有的 Searcher 内逐个处理内部段，保留原词频、字段长度、文档地址和跨段 BM25 统计。无匹配的内部段保留空映射，属性仍可独立命中。投影不会写入共享 Reader。
    - 正文 TermInfo 超过 256 KiB 时先校验块目录，再按命中词的序号读取包含对应 256 词分组的 16 KiB 页。正文 FST 与 TermInfo 各限 8 MiB，目录限 1 MiB。远端只取需要的页，本地仍按等长缓冲区预留内存。小词典继续复用 KHOT 提示与原合读策略。继续支持完整读取和旧格式，无需重建索引。
    - 预算不足或不支持投影时走原完整路径。字段越界、目录损坏或命中词解码异常时返回错误。见[逐词典 Range 核对](BENCHMARKS.md#slice-65)。

  - **Slice 66（写入器、训练和编码的线程预算）**
    - [单次构建](crates/kallima-core/src/index/spi.rs)取后台 CPU 线程和容器可用 CPU 的较小值，除以配置的同时压实数量，向下取整并限制为 1 到 32。全文、主向量及各命名向量按阶段复用。默认后台线程数不变。Rust SPI 直调也检查容器限制。
    - Tantivy 保留一个原生写入器并按输入顺序提交，保持同分排序稳定。至少三个线程额度且内存允许时并行构造文档和分词。为原生写入器至少预留 15 MiB，暂存按文档估算字节，最多 2,048 行、16 MiB、预算四分之一及扣除原生下限后的余额。大文档和小预算沿用逐条路径。
    - IVF RaBitQ 在 Lloyd 迭代并行选择最近中心，按原顺序归约，按内存和维度决定并行编码批次。工作线程不足时调用方继续处理尚未派发的部分。同步任务持有临时目录和压实许可，直到写入结束。写入器预算不包含训练样本矩阵、映射文件或第三方引擎的全部内存。见[全文、向量和混合构建对照](BENCHMARKS.md#slice-66)。

  - **Slice 67（实验路由的离线批量导入）**
    - 仅在 `experimental-routing` 特性开启、已初始化的空 v4 根上使用。Rust 通过 `RoutedWriter::prepare_bulk_import` 按输入顺序归一化重复 ID、替换、条件、Patch 及删除。分界点按 ID 严格升序，等于分界点的 ID 归右侧。按范围在共享执行器与维护预算下生成不可变 KRUN。
    - [登记和发布](crates/kallima-core/src/storage/root_chain/streams/fold/workers/bulk.rs)复用离线构建协议。调用者在登记前持久保存 `prepared.ticket()`，再用 `RootLog::register_bulk_import` 登记私有构建及回执。期间读者仍见空表，在线写入按已有离线规则拒绝。只有最后 `publish_build` 的条件提交一次性使整批可见。抢先的在线写入、代际变更或 GC 隔离可使未登记的输出失效。已登记任务可凭原票据接管。发布回执丢失可按最近一次构建核对，后续新构建覆盖回执后，过期票据不能证明前次发布失败。
    - 准备阶段使用调用者的 MaintenancePool，登记读取沿用并发上限。登记和发布本身不会自动继承准备阶段的后台限速。只有输入与全部已验收输出逐项一致、且没有待处理 WAL 时才共享一次文件校验。共享文件损坏时需凭票据取消构建并从原始输入重建。
    - 在线 WAL 路径不变。该入口构建可供精确检索的 KRUN，未生成 Tantivy 或 ANN 索引。归一化期间仍需容纳批次与主键状态，单批规模受内存约束。见[同总预算和串行对照](BENCHMARKS.md#slice-67)。

  - **Slice 68（RaBitQ 位宽与分区统计）**
    - [向量分区数](docs/COW_MANIFEST_DESIGN.md#rabitq-observability)统计当前可见的主向量索引的最大叶分区数。没有主向量 IVF 索引时 `vector_nlist = 0`、`vector_nlist_known = true`。任一参与统计的段缺少可信计数时返回 0 和 false，避免用其余段的最大值低估分区数。命名向量独立于该统计。
    - 新段从实际 KRBQ、KIVF 固定头读取计数，写入 `SegmentRef.vector_nlist`。旧清单的缺省字段反序列化为 `None`，本地已缓存的索引头或打开的 Reader 可补足信息。统计不为计数下载完整索引。Rust 完整结构体字面量需补新字段。Python 统计保留原整数并增加布尔项。见[同分区同探测下的位宽实测](BENCHMARKS.md#slice-68)。

  - **Slice 93（嵌入式按 ID 读取正文）**
    - [get 和 get_at](crates/kallima-core/src/engine.rs) 在同一份读视图中处理 WAL、删除位图、TTL 与覆盖写。先确定命中的段和行号，再按段分组。可寻址的 KCOL 只读取命中正文帧，合并连续缺页，重复 ID 保留请求顺序。没有可靠文本尾探提示时，点查先读精确的 24 B KSG2 尾标和目录，防止短目录探测误取最后一个向量列。
    - 元数据仍包含各段全部 ID 和标量。读取部分 KCOL 时，校验 ID 的 UTF-8 和严格递增顺序。有序段在映射列上二分查找，无须逐条复制 ID。乱序或重复 ID 仍建哈希表，保留最后行优先的语义。空间级路由索引另见 Slice-48。原始点查不打开 ANN，显式要求向量时只访问命中段缺失的主向量与具名列。同一读者共享首次加载，使用该视图的物理代际和不可变段路径，取消或失败后可重试。命中内存增量的行直接投影。
    - 无帧目录的 KCOL 需整项读取，旧容器可整段回退，Patch、Supersede 等依赖原行的重放仍可能补齐完整文件。加密读取在物理层按加密块对齐。持久化格式与 SDK 签名保持不变。

  - **Slice 94（点查按槽位读取无损向量）**
    - [Raw KDVC 读取器](crates/kallima-core/src/cache/doc_store/point_vectors.rs) 在原读视图内按物理行去重，首次读取 20 B 头和每个缺失槽的 4 B 编号。逐列校验版本、行数、向量数、维度、大小和目标槽。允许稀疏列的空槽和物理顺序置换。再次按槽号取原始 f32 行，两个阶段均只合并相邻区间，最后按请求位置还原重复 ID。
    - 主列与每个具名列分别合并同一读者上的并发填充。单波最多 256 行，目标 1 MiB，超大行单独申请。每列最多保留 256 个已校验槽号。行以物理对象和绝对范围为键，使用共享内存块缓存，包括低维点查。每行按至少 256 B 计入缓存容量，限制小行条目数。无额外磁盘小文件。已在本地的完整列继续 mmap。
    - RaBitQ 小段或带有正文尾探提示的小段，点查不再按 64 KiB 门槛整取。其他无提示的压缩小段保留整段校验。压缩的 KDVC 仍在命中后整列校验并加载。Raw 旧格式只有整列 CRC，局部读取可检测短读、形状错误、命中槽冲突和非有限值，无法识别所有有限值位翻转或未读取区域中的损坏。需要重放旧文档的操作仍可要求完整列。格式和 SDK 保持兼容。

  - **Slice 95（本地无损列与 ANN 按需打开）**
    - 读视图升级、跨版本复用与历史快照按当前请求选择 ANN 的打开方式。已有本地 KDVC 或重放需要补齐 KDVC 时，仍可独立按分区读取 Raw KRBQ。已有完整索引、显式完整预热、依赖完整投影及不支持 Range 的后端保留原路径。
    - [本地精排与候选窗口](crates/kallima-core/src/cache/lazy_rabitq/local.rs)使用对应后端的探测预算。本地无损列可以提供稀疏和置换的槽位表。普通单分支沿用完整读者的候选上限、首轮命中比例及后续逐叶停止条件，层次索引需要完整的二级目录才能复现全局叶排序。融合和显式低维扩探各自保留原预算。小过滤集需要估计分排序时按每槽 8 B 的位置表确定要读取的叶。该位置表访问未单独缓存。
    - 符合布局约束的主列用清单叶数、段目录中的维度和行数估算 KRBQ 前缀，读取后仍以实际头部验证，短读按缺口补齐。微小索引按 80 B 固定头起读，另读偏移表复核单调性和尾界。稀疏请求无需整取索引。全探测可读遍分区，召回与延迟需按负载分别计量。
    - 全文或向量检索打开读者时为有序 KCOL 元数据构建分块 Bloom 过滤器，每四行共用一个 64 位字。跨段覆盖检查遇到阴性可直接排除该段，阳性仍核对完整 ID。点读和重开点读不会触发建表。乱序与重复 ID 继续使用原主键表。
    - SLRU 允许新块占用 Protected 暂未使用的容量，重复命中后再晋升。Protected 仍至多占总预算的 75%，冷块不能驱逐热块。未命中填充、旁路和统一内存压力驱逐仍受原有总额约束。

  - **Slice 96（读者、传输与构建内存预留）**
    - 各引擎独立管理内存。多个引擎使用同一 StorageClient 时，共享传输并发、流量限制和物理请求统计。各自保留自己的内存管理器、观测和在途去重表，避免后打开的引擎接管已有读者的预算。
    - 读视图和段读者负责常驻结构、可访问映射、目录与槽表。文件映射按文件长度向上取整到 4 KiB 预留。顺序及局部 KCOL 均可复用严格递增主键列，检索时再建过滤器。乱序和重复 ID 保留主键表。Unix 上仅在同一物理代际、管理器、设备、inode 及长度一致时复用升级前的无损向量映射。其他系统保留独立映射与预留。
    - 物理读取的并发许可在传输结束时归还。响应内存由 Bytes 的所有者持有，直到最后一份切片释放。完整 GET 用同次响应提供的长度准入。合并区间含过读，分块装配、密文、解压页与多块全文拼接单独计费。SLRU 内部读取共享同一笔预留，淘汰后仍由使用者持有。查询限额与全局限额分别约束同一批数据。
    - 共享 KCOL 元数据的填充缓冲只向引擎预留，读者打开后再按映射持有。扫描主键列表和按查询使用的正文解压缓冲同时受查询和引擎预算约束。若整页展开超过剩余查询额度，按流解压，仅读出命中行，跳过其他行时仍消费并校验完整帧。连压缩响应或必要缓冲都放不下时返回资源错误。
    - 暂存文件按发送批次预留后再读入，取消不会提前归还仍由阻塞读取持有的额度。提交后由对象后端长期持有的内容不占传输额度。压实 CPU 任务持有构建预算，按批次动态堆、槽表和写入阶段调整。输入过滤摘要加载失败时阻止发布。
    - 引擎计费既包括尚未驻留的映射，又无法覆盖所有进程开销。第三方后端内部工作区、分配器、单行物化、部分嵌套属性和内存对象存储已提交的内容仍可能产生差额。独立读取工具未接入引擎时不使用该预算。验收分别记录引擎峰值、进程高水位及同一采样时刻的匿名和文件页。

### 11.2 后续演进（Phase 4 生态与 P1 按需进阶）

- **P1 大空间扩展**按[实施顺序](docs/ROADMAP.md#cow-roadmap)补充独立主机间并行构建、故障接管与自动拆合的验证。[验证计划](BENCHMARKS.md#cow-validation)分别约束切换和后台整理的 I/O。
- **Phase 4（生态与发布）**：TypeScript（`napi-rs`）绑定、Python Agent 框架（LangGraph / Mem0）薄适配层、Web Playground 与多平台 PyPI / crates.io / GitHub Release 自动化发布流水线。
- **P1 按需进阶（待真实业务规模驱动）**：多维聚集排序键（`cluster_by` / Z-Order）、稀疏向量 / `limit.per` / N-gram 正则索引、夜间重度长稳回归与 `1M+` 真云基准流水线、可选轻量查询前端（DSL / SQL）。



  - **Slice 97（磁盘配额与跨进程重开）**
    - 以规范化后的本地缓存根为单位共享一个磁盘账本。同一进程中的引擎必须使用相同上限，跨进程通过 `.kallima-cache.lock` 排他使用同一根。其他进程可用单独的本地缓存根并共用远端对象。最后一份文件租约也参与锁的生命周期。正常销毁时主动解锁，避免并发子进程在执行新程序前短暂持有继承的文件描述符，影响立即重开。
    - `cache.max_disk_bytes` 限制正式文件的逻辑字节，包含新增文件的预留。构建及下载暂存可使用剩余空间，另有至多 `min(配额 / 4, 128 MiB)` 的临时额度。512 MiB 配置对应最多 640 MiB 含暂存。文件系统块取整、目录、非引擎文件及存储后端本身另计。达到逻辑上限之前仍可能收到操作系统的空间不足错误。
    - 段文件、列和按需块写入前申请额度。暂存文件由独立目录持有，校验成功后重命名并转入正式账本。写失败、取消与冲突释放未使用的额度。清理失败的暂存继续计费，后续申请时重试。可选缓存块放不下时可以直接返回已读内容，必要文件放不下时返回 `ResourceExhausted(disk_cache)`，阻止发布残缺读者和压实结果。
    - 读者保护仍在使用的文件。独立正文、全文或向量块只在读取期间钉住。整包旧段和目录式索引按完整归档淘汰，防止只删子文件留下错误命中。重开时扫描正式文件，回收可识别的 `.tmp` 残留，保留其他目录内容。监控使用 `disk_cache_bytes`、`disk_reserved_bytes`、`disk_peak_bytes`、`disk_rejections` 和 `disk_recovered_temps`。

  - **Slice 98（流式压实与原子发布）**
    - 压实先固定基准根、物理代际、连续 WAL 范围和可见时刻，再对存量段和回放结果按 ID 归并。第一遍确定存活行和列提升，第二遍按相同顺序生成受行数和输入字节双重约束的输出。默认每段最多 25 万行、256 MiB。手动 `compact_bounded` 按参数切分，单行超限在提交前拒绝。未排序的旧输入保留外部排序路径。
    - 可定位的 KCOL 复用点读元数据，在独立窗口中逐页校验和解压正文。至多 128 个游标合计保留 96 MiB。达到上限时先丢弃同一页两种表示里较大的一份，保留解压页或可重新解压的原始窗口。仍然放不下才淘汰整个读者。单个超大页可以临时独占游标缓存，切换输入或进入建段前释放，仍受引擎内存约束。无损主向量和具名向量按物理槽取数，槽表与向量窗口分别按列数分摊，最多四路并行。Raw 本地副本和完整顺序覆盖的远端列核验整列 CRC。旧的稀疏 Range 没有逐行 CRC，旧压缩入口可能需要反复传输整列。
    - WAL 重放逐批限制解压和操作数组，按键给最新文档、继承正文、删除、边和访问量计费。向量落盘后仅保留定位信息。输入元数据、待合并键、图边和临时文件仍随工作集增长，超出引擎或磁盘配额会在发布前返回资源错误。分批输出不能保证任意长的 WAL 或任意多输入段都可放入预算。
    - 每次只交付一个封好的 KSEG，上传成功后释放该批暂存，再继续归并。只保留唯一输出用于可选预热。全部上传完成后仅创建一个新根，先前的根继续对旧读者可见。回收宽限期从发布尝试前计算，不扣除构建耗时。明确冲突只清理本次已确认创建的产物，提交结果未知则交由可达性检查和孤儿回收处理。进程中断后从已提交根重试，未实现从某个分片断点续建。
    - 带访问增量的提交单独完成根发布和确认。调用方在等待回执时取消，不能让已确认写入的访问量回到待刷队列。若持久化写入和回读都无法确认，仍属于结果未知。成功提交后的本地预热失败写入警告，只释放同代、过时、未钉住且无使用者或待刷增量的热句柄。下一次强读重新检查远端根。

  - **Slice 99（按不可变视图汇总向量导航）**
    - 完整压实按向量空间收集大于 32 KiB 的 Raw KRBQ 粗导航前缀，保留原始字节及各段入口的偏移、长度和 CRC。平面索引包含质心和分区目录，层级索引只含一级导航，二级目录仍按需读。至少两段有合格入口才为该空间写入 KNAV。所有空间合计最多 16 MiB，最多 4,096 段。加密、部分改写或预算不足时可省略。
    - KNAV 放在末段 KSG2 的原有入口与页脚之间，原入口偏移不变，不新增独立对象。Manifest 的可选 `navigation` 给出宿主段序号、空间、版本、区间和 CRC。旧读者可忽略，新读者可打开无提示的旧根。Rust 直接构造 Manifest 的调用方需补字段或用 `Manifest::new_empty`。根改写后清除失效提示，快照沿用自身的不可变视图。
    - 请求按需打开向量索引时，只有至少两段且不少于一半的段需要该空间的冷前缀，才在本轮视图加载中共享一次读取。校验物理代际、版本、压实水位、距离、维度和有序段身份，再与每个实际段的页脚核对。短读、校验失败或目录不适用时退回原入口。取消、超时和熔断仍向上传递。前缀沿用段缓存的填充锁、磁盘预留和原子安装。
    - 该路径只合并导航请求。可见性检查、探测顺序、候选数和精排规则不变。目录会增加写入量，读段尾时也可能重复下载一部分目录。按目录与总请求分别衡量收益。

  - **Slice 100（可选的跨段探测）**
    - Rust、TOML 和 Python 的 `global_ivf_probes` 默认关闭。开启后仅在 `low_dim_ivf_probe_multiplier = 4`、2 到 8 个合格的扁平 KRBQ v1 段、主列低维 2 位余弦、无过滤且有原始向量精排时尝试。沿用 256 维、Top-32、每波 48 叶上限。旧配置按关闭处理，Rust 直接构造完整 `EngineConfig` 的调用方需补字段。第三方向量读者新增的可选 SPI 方法默认不参与。
    - 原有 4 倍预算通过内存准入后才计划。逐段通过 KCOL 校验行可见性和严格有序且互不重叠的主键范围。增量、删除、受限时间窗口、混合检索、非有限分数、空尾波或任一不支持的读者均不使用全局裁剪。重复读取与冷热切换不改变阈值，局部的缓存命中和异步完成顺序均不参加选叶。
    - 每段保留前三波。以原上限和实际非空分区数截断第四波，按质心分数合并剩余有序列表，选其总数的一半并向上取整。分数按 `f32::total_cmp` 降序，相同分数时按段序从新到旧，再按叶号升序。取足后，各段队首及后续叶在此顺序中均不能超过最后一项。mmap 和 Range 执行相同的分段前缀，保留原精排上限。该停止条件只保证质心排序与穷举一致，未访问叶中的原始向量仍可能进入真实 Top-K。应针对目标数据核验召回后再开启。

  - **Slice 101（固定选叶后的物理读取顺序）**
    - 只在 `global_ivf_probes` 已产生完整的分段探测上限，且启用 `s3_coalesce_ranges`、未加密、采用默认合并间隙时生效。保留原 KRBQ 目录、反向映射、KDVC 槽号及磁盘格式。新旧读者共用段，关闭任一选项即可停用物理重排。单段、分层索引、过滤和动态扩探沿用原分组。
    - 先按质心选择每段前缀，再把前缀内的叶按载荷偏移原地排序。每个叶携带自己的打分参数，按原波宽获取和扫描。只合并同一对象内缺失的区间，仍受间隙、内存、在途和并行额度控制。预算偏紧时在发出请求前保留原顺序。一次仍只保留一波的响应。已发请求的短读、取消和失败沿用现有错误处理。
    - 近似候选按估分和原始槽号形成全序。每轮截断时已被 M 行压过的候选，加入更多行后仍不可能进入全局前 M。最终的有序候选、槽位到文档的映射和原始精排行不变。此变换依赖固定的探测集合和有界的候选前缀，不能套用于根据中途命中数决定后续探测的查询。
