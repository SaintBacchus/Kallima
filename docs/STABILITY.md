# Stability & Compatibility Contracts

> 本页定义 Kallima 对外的兼容承诺，区分长期承诺、演进中接口与内部实现。当前版本 `0.x`：Tier 1 的承诺自 `1.0` 起按 SemVer 严格生效；`0.x` 期间破坏性变更必须在 [CHANGELOG.md](../CHANGELOG.md) 中以 **Breaking** 标出迁移方式。

## 1. 产品不变量（每个 `1.x` 版本都保持）

1. **纯嵌入式，零守护进程**：能力只通过进程内库（Rust `KallimaEngine`、Python `kallima`）暴露，不引入网络 Server / Raft / 协调器。
2. **对象存储是权威，本地磁盘只是可丢弃缓存**：删除本地缓存目录永远不会丢数据，只会变慢。
3. **沉睡租户零常驻内存**：常驻内存只与 Hot Namespace 数量相关。
4. **仅依赖原子创建原语**：并发安全建立在 `PutMode::Create`（`If-None-Match: *` / `x-oss-forbid-overwrite`）上，不要求锁服务。
5. **引擎可替换**：任何段通过 `seg_meta.json` 的 `engine_id` 自描述；原始规范文档始终保留，可经 Compaction 无损重建。

## 2. 稳定性分级

| Tier | 覆盖面 | 承诺（`1.x`） |
| --- | --- | --- |
| **Tier 1 · Stable** | Python `kallima.open` 及 `upsert / patch / delete / get / count / aggregate / scan / query / branch_namespace / compact / sweep_orphans` 的参数名与语义；Rust `KallimaEngine` 的上述同名方法及 `EngineConfig`、`QueryRequest`、`Filter`、`UpsertDoc`、`KallimaError` 变体名；过滤 DSL 算子（`$in / $contains / $gte` …）；`config.toml` 键名；对象存储路径布局 `ns/<id>/{manifests,wal,segments}/`；Manifest / WAL / `.kseg` / `.del` 的**读取兼容性** | 严格向后兼容：次版本只可新增可选字段、算子、错误变体。移除需至少一个次版本的弃用期，并等到 `2.0` |
| **Tier 2 · Provisional** | `UsageLedger` / `NamespaceQuota` / `fsck` / Prometheus 文本导出、`Embedder` 适配器、`__arrow_c_stream__` 互操作细节、`kallima-bench` 命令行参数与输出 | 倾向平滑演进；签名可在次版本调整，需在发布说明中注明后再升级为 Tier 1 |
| **Tier 3 · Internal** | `index::spi` 内部 trait 细节、`docs_vec.bin` / `docs.kcol` 的**写入**布局优化、缓存目录结构、`EngineRegistry` 内部 id（`flat-sq8-v1` 等的实现细节）、未标记 `pub` 的一切 | 无兼容承诺；缓存目录可在任何版本改变并被重建 |

## 3. 磁盘格式演进规则

| 产物 | 版本标识 | 规则 |
| --- | --- | --- |
| `manifests/{epoch:012}.json` | `schema_version`（当前 2） | 新版本必须能读旧版本（已有 v1 `active_segment` → v2 `segments` 自动归一化）。未知更高版本：**拒绝打开并返回稳定错误**，绝不尝试"尽力解析"后写回 |
| `wal/{seq:012}.wal` | 魔数 `KWAL` + `u16 version` + CRC32C | 同上；WAL 重放遇到未知 `WalOp` 必须失败而不是跳过 |
| `segments/*.kseg` | 尾部 Trailer `KSG2`；历史 v1 为 `tar.zst` | 读取同时支持 v1/v2；写入仅用最新版；Compaction 可将旧格式无损重写为新格式 |
| `*.del` | `KDEL` + CRC32 | 同上 |
| `docs.kcol` | `KCOL` + version | 附加的跳块/索引结构（位图、ZoneMap、未来的 Bloom）必须是 **advisory**：校验和或大小不匹配时降级为全扫，结果必须不变 |

**跨版本硬规则**

- 同一对象存储桶中允许**新旧版本进程短暂共存**：新版本不得写出旧版本无法安全拒绝的格式；旧版本遇到不认识的版本必须拒绝而非损坏数据。
- 变更任何格式时必须同时提供：向后读取测试、未知版本拒绝测试、损坏输入（截断 / 位翻转 / 恶意长度）测试。

## 4. 配置与接口演进规则

- **请求与配置严格校验（`1.0` 目标）**：`config.toml` 及配置结构对未知键使用 `deny_unknown_fields`——拼写错误必须报错而不是静默生效；应用自定义设置放在 `[custom.<name>]` 下。**现状**：尚未启用，属于 `1.0` 前的待办（见 §6）。
- **响应宽松解析**：客户端必须忽略响应 / 指标 JSON 中的未知字段；已有字段名与类型在 `1.x` 内不变。
- **字节单位**：配置中同时接受十进制 SI（`KB/MB/GB` = 10³/10⁶/10⁹）与二进制 IEC（`KiB/MiB/GiB` = 2¹⁰/2²⁰/2³⁰），**不得把 `MB` 当作 `MiB`**；内部默认值与文档一律使用 IEC。
- **错误契约**：每个 `KallimaError` 变体有稳定的机器可读码 `code()`（`KLM-Exxxx`，千位表示 `ErrorKind`：`1` 非法输入、`2` 不存在、`3` 冲突、`4` 配额、`5` 已关闭、`6` 数据损坏、`7` 存储、`8` 资源池耗尽、`9` 取消/超时）、粗粒度 `kind()` 与 `is_retryable()`。**码只增不改、永不复用**；`ErrorKind` 只追加变体。Python 侧异常均继承 `kallima.KallimaError`（`RuntimeError` 子类，`InvalidArgument` / `DimensionMismatch` 为兼容保持 `ValueError`），并带 `.code` 与 `.retryable` 属性。人类可读消息不属于契约。
- **指标契约**：Prometheus 导出的核心指标名属于 Tier 2，升级 Tier 1 前需经历至少一个次版本。

## 5. 弃用流程

1. 在代码中以 `#[deprecated]` / Python `DeprecationWarning` 标记，并写明替代项。
2. CHANGELOG 的 `Deprecated` 小节记录首次弃用的版本。
3. 至少保留一个完整次版本；Tier 1 接口仅在下一个主版本移除。

## 6. 通往 `1.0` 的差距清单（诚实记录）

以下规则是**目标契约**，当前代码尚未全部机械化强制；每项落地后在此勾掉并写入 CHANGELOG：

- [ ] 配置结构启用 `deny_unknown_fields` 并新增 `[custom.<name>]` 逃生口。
- [ ] Manifest / WAL / `.kseg` / `.del` / `docs.kcol` 遇到未知更高版本时返回稳定错误（并有测试）。
- [x] 各二进制容器的截断 / 位翻转 / 恶意长度对抗式测试（`crates/kallima-core/tests/corrupt_formats.rs`，见 [TESTING.md](TESTING.md) §5）。
- [ ] 保存各历史格式版本的 golden 样本，覆盖向后读取。
- [ ] 统一字节单位解析器（区分 `MB` 与 `MiB`）。
- [x] 稳定错误码 `KLM-Exxxx` + `ErrorKind` + `is_retryable()` 并有唯一性 / 区段 / 重试契约测试（`error.rs`、`tests/inspect_and_error_codes.rs`）；Python 异常层级已映射（`.code` / `.retryable`）。
- [x] Python 异常层级与 `.code` / `.retryable` 的端到端 pytest（`python/tests/test_errors_and_inspect.py`）。
