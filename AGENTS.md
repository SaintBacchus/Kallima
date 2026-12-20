# Kallima Engineering Rules & AI Collaboration Guide (`AGENTS.md`)

> 本文件是 Kallima 仓库的机器可读工程宪法，约束单人开发者与 AI 协作过程中的架构分层、资源红线、验证护栏与迭代节奏。
> 详细架构与指标基线分别见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [BENCHMARKS.md](BENCHMARKS.md)；贡献流程、评审清单与工程宪章见 [CONTRIBUTING.md](CONTRIBUTING.md)，兼容性承诺见 [docs/STABILITY.md](docs/STABILITY.md)，测试体系见 [docs/TESTING.md](docs/TESTING.md)。

---

## 1. 不可妥协的架构红线（Hard Invariants）

1. **纯嵌入式 5 层架构，零实现泄漏（Embedded-First，对标 SlateDB / LanceDB Embedded）**：
   - `Layer 0` (`types`, `error`, `clock`, `config`)：纯领域模型、确定性时钟与统一 `KallimaError`，**禁止**依赖任何存储或索引第三方库。
   - `Layer 1` (`storage`)：对象存储抽象、编号不可变 Manifest CAS（`manifests/{epoch:012}.json`）、Conditional Put WAL、`.kseg` 容器。
   - `Layer 2` (`index::spi` & `index::{fulltext, vector}`)：通过 `FullTextBackend`/`FullTextReader` 与 `VectorBackend`/`VectorReader` 暴露能力，通过 `EngineRegistry` 按 `engine_id` 注册与打开。**严禁**将 `tantivy::*`、`rusqlite::*`、`usearch::*` 等具体类型暴露到 `index/` 模块之外。
   - `Layer 3` (`cache`)：Single-Flight、Hot Handle LRU、Local Disk LRU，将索引产物视为不透明路径，只经 `EngineRegistry` 打开。
   - `Layer 4` (`query`, `compact`, `engine`)：混合检索（RRF + Time-Decay + TTL）、Compaction 与嵌入式引擎门面 `KallimaEngine`（零 HTTP / 网络服务依赖；未来 Python / TS / MCP 绑定直接进程内调用此门面）。
2. **所有底层引擎必须支持随时替换或自研**：
   - 任何全文或向量实现都必须封装为独立文件 + 可选 Cargo feature，且在 `seg_meta.json` 记录 `engine_id`（参考 Vortex 自描述 Layout + Registry 设计）。
   - 持久化段保留原始规范文档，确保更换或手搓新引擎时可经 Compaction 零停机无损重建。
3. **读写内存路径严格分离**：
   - 绝不为活跃或沉睡 Namespace 常驻重型 `IndexWriter`（如 Tantivy Writer 最小堆 15 MiB）。
   - Hot Namespace 仅持有只读 Reader 句柄；重内存索引构建仅在并发受限的 `Backend::build` 中瞬时执行并立刻释放。
4. **v0.1 拒绝过度设计**：
   - 严禁引入独立网络 Server 守护进程、Raft、Etcd、分布式分片调度或集群协调器；坚持无状态纯嵌入式库 + 对象存储原生 `PutMode::Create`（`If-None-Match: *`）乐观并发（参考 SlateDB 与 Chroma `wal3`）。

---

## 2. 2C2G 低配环境红线（2C2G First）

所有编译、单元测试与默认基准（`--profile lite`）必须能在 **2 vCPU / 2 GiB RAM** 机器上稳定运行且无 OOM：

- **编译约束**：使用 `CARGO_BUILD_JOBS=2`，dev profile 保持 `debug = "line-tables-only"`，release 默认 `lto = false`、`codegen-units = 4`，避免链接器内存峰值超过 `1.4 GiB`。
- **运行约束**：默认配置 `max_hot_namespaces = 64`、`compaction.concurrency = 1`、`writer_memory_bytes = 15 MiB`、`max_disk_bytes = 2 GiB`。
- **测试夹具纪律**：生成 1 万～10 万级 Namespace 测试数据时必须流式写入并立刻释放内存，严禁全量常驻堆内存。

---

## 3. Harness First 与验证哲学（参考 Chroma / SlateDB / Vortex）

1. **系统写两遍——一遍功能，一遍验证**：
   - 任何新后端接入或手搓实现，必须先通过 `index::tests` 的**全后端等价性单测**（TTL 边界、标量全算子、中英双语 BM25、向量前置过滤）与 `kallima-bench`（相对于精确 `f32` Oracle 的 `Recall@10`）。
   - 任何持久化/GC 改动，必须补齐确定性故障注入或并发冲突单测（模拟 `AlreadyExists` / ETag 冲突 / 强制清理缓存冷启动恢复），并在 WAL/GC 路径引入轻量集合校验和（如可交换校验和）防止误删可达数据。
2. **禁止时间脆弱测试**：核心时间逻辑（TTL、Time-Decay、空闲卸载）统一通过注入时钟或显式 `now_ms` 测试，禁止在单测中依赖 `thread::sleep`。
3. **单文件小步切片**：每个新功能控制在可独立编译、独立回归的垂直切片（约 300–600 行），避免一次性引入数千行未经验证的巨型变更。

---

## 4. 代码规范与提交前检查清单

- **错误处理**：库代码（`kallima-core`）禁止在正常路径上使用 `.unwrap()` / `.expect()`；第三方错误统一映射为 `KallimaError::Backend { engine, message }`。
- **零拷贝优先**：只读热路径优先使用 `mmap` / 切片引用，避免在查询热路径上全量反序列化或克隆向量矩阵。
- **注释与文档**：保持已有注释与文档完整性；变更架构契约或默认组件选型时，同步更新 `ARCHITECTURE.md` / `BENCHMARKS.md`。
- **机械化红线闸门**：每次提交前先运行 `scripts/policy.sh`（后端类型不泄漏出 `index/`、Layer 0 纯净、禁止 `thread::sleep`、库代码 `unwrap/expect` 只减不增、版本一致）。新增红线应优先落地为该脚本中的检查。
- **磁盘格式契约**：任何 Manifest / WAL / `.kseg` / `.del` / `docs.kcol` 变更必须遵守 [docs/STABILITY.md](docs/STABILITY.md) §3（向后可读、未知版本拒绝、附加索引为 advisory、损坏输入测试）。
- **每次关键里程碑必跑命令**：
  ```bash
  scripts/policy.sh
  CARGO_BUILD_JOBS=2 cargo test --workspace
  CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite
  ```
- **对抗式自审（关键持久化/并发代码合并前）**：
  - 逐一检查：崩溃点是否会留下半成品文件？ETag/Conditional Put 冲突是否安全重试且零丢数据？旧段 GC 是否存在并发 404 窗口？本地缓存与 FD 句柄是否存在泄漏？
