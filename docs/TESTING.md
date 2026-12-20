# Testing

> Kallima 的验证哲学："系统写两遍——一遍功能，一遍验证"。核心做法是**用一个简单、显然正确的参照实现（Oracle）对比所有执行模式**：任何只在冷启动、Delta 叠层、Compaction 之后、并发冲突或对象存储故障下才出现的 bug，都会表现为"模式之间的差异"。

## 1. 分层

| 层 | 位置 | 覆盖 |
| --- | --- | --- |
| Unit | `crates/kallima-core/src/**` 内联 `#[cfg(test)]` | 私有不变量：位图运算、WAL 编解码、限流窗口、IO 重试分类 |
| Behavior / Integration | `crates/kallima-core/tests/*.rs` | 经公共 `KallimaEngine` 观察到的结果与错误 |
| Oracle / Differential | `tests/stateful_oracle.rs`、`index::tests`、`kallima-bench` | 对照精确 `f32` / 朴素过滤实现 |
| Chaos / Fault injection | `tests/chaos_and_oss.rs`、`tests/lsm_and_orphan_gc.rs` | `AlreadyExists` / ETag 冲突 / 缓存清空冷启动 / 孤儿对象 GC |
| SDK | `python/tests/` | Python 行为与 Arrow / NumPy / Polars / DuckDB 零拷贝互操作 |
| Benchmarks | `crates/kallima-bench` | Suite 1 组件、Suite 3 Scale-to-Zero、Suite 4 真实云 |

测试文件与职责对照：

| 文件 | 契约 |
| --- | --- |
| `embedded_correctness.rs` | 基本 CRUD / 混合检索 / TTL / Time-Decay 正确性 |
| `advanced_fulltext_and_filters.rs` | Phrase / Prefix / Fuzzy / 多字段加权 / 标量全算子 |
| `columnar_and_range_cold.rs` | `docs.kcol` 与 HTTP Range 冷查询的结果与流量上界 |
| `lsm_and_orphan_gc.rs` | 分层 LSM、删除位图、孤儿 GC 不误删可达数据 |
| `group_commit_and_backpressure.rs` | 微批合并的调用方隔离、取消安全、`DeltaOverlay` 背压 |
| `scheduler_and_io.rs` | 前后台 IO 隔离、瞬时错误重试、Range 合并 |
| `simd_ivf_and_rerank.rs` | SIMD 内核与标量等价、IVF `Recall@10`、无损重排 |
| `governance_and_fsck.rs` | 配额 / 计量 / `fsck`，限流使用 `ManualClock` |
| `chaos_and_oss.rs` | 冲突重试零丢数据、冷启动恢复、OSS 协议差异 |
| `stateful_oracle.rs` | 随机操作序列下引擎与内存 Oracle 逐步一致（`KALLIMA_TEST_SEED` 可重放） |
| `inspect_and_error_codes.rs` | `inspect_namespace` 仅用 1 LIST + 1 GET（断言下载字节 < 段大小）、WAL-only 命名空间可检视；`KallimaError` 的 `code()` / `kind()` / `is_retryable()` 契约 |
| `corrupt_formats.rs` | WAL / KDEL / `.kseg v2` / `docs.kcol` 的截断、位翻转、恶意长度、解压炸弹：绝不 panic、绝不无界分配 |

## 2. 模式矩阵（同一语义必须结果一致）

任何新查询 / 过滤 / 排序语义，至少在下表的相关组合上得到相同结果（Oracle 为准）：

| 维度 | 取值 |
| --- | --- |
| 存储 | 内存、LocalFS、对象存储（OSS/S3 冒烟） |
| 缓存温度 | 冷（无本地文件）、温（磁盘缓存）、热（Hot Handle） |
| 数据位置 | 仅 Delta、仅 L0、多段 LSM、Compaction 之后 |
| 删除 | 无删除、`del_gen > 0`、TTL 已过期 |
| 段格式 | `.kseg v1`、`.kseg v2` |
| 向量引擎 | `flat-sq8-v1`、`ivf-sq8-v1`（含 `rerank_exact` 开/关） |
| 并发 | 单写者、多写者 OCC 冲突、Group Commit 开/关 |

## 3. 确定性与禁区

- **禁止 `thread::sleep`**：时间一律通过注入的 `Clock` / `ManualClock` 或显式 `now_ms`；由 `scripts/policy.sh` 机械检查。
- **禁止依赖随机性不可复现**：随机序列测试必须固定 seed，失败时打印 seed 与操作序列以便重放。
- **测试夹具流式生成**：1 万～10 万级 Namespace 数据流式写入后立即释放，禁止全量常驻堆内存。
- **凭据与快照**：测试输出不得包含 AccessKey / API Key / 预签名 URL。

## 4. 回放失败用例

`stateful_oracle` 每次运行都会打印 `KALLIMA_TEST_SEED=<seed>`（默认 `20261219`），失败后用同一 seed 重放：

```bash
KALLIMA_TEST_SEED=<seed> CARGO_BUILD_JOBS=2 cargo test -p kallima-core --test stateful_oracle -- --nocapture
```

## 5. 对抗式格式测试（新增格式必备）

对每个二进制容器（`.kseg`、`docs.kcol`、`.kdel`、WAL）都应有：

1. **截断**：在每个字节边界截断，必须返回 `KallimaError::CorruptArtifact`（或等价稳定错误），不得 panic、不得越界读、不得分配超过文件大小的内存。
2. **位翻转**：Footer、Trailer、长度字段、偏移字段逐位翻转，校验和必须拦截或安全降级；读取路径对**未被校验和覆盖**的区域必须是 *total* 的（越界返回错误或有界的空值，绝不 panic、绝不按损坏的长度分配/循环）。
3. **恶意长度**：长度/计数字段设为 `u32::MAX` / `u64::MAX`，必须在分配前拒绝。
4. **向后读取**：保留各历史版本的小型固定样本（golden files），新版本必须能读。

## 6. 验证基础设施待办（按收益排序）

已完成：
- ~~对抗式损坏测试~~：`tests/corrupt_formats.rs`（WAL / KDEL / `.kseg v2` / `docs.kcol`，含 WAL zstd 解压炸弹）。首次运行即发现并修复了 `docs.kcol` 读取路径上的越界 panic 与无界分配（见 CHANGELOG）。
- ~~`stateful_oracle` seed 重放~~：`KALLIMA_TEST_SEED`。

待办：
1. 为上述容器接入 `cargo-fuzz` 目标（独立 `fuzz/` workspace，不进主 CI 关键路径），覆盖 `corrupt_formats.rs` 的结构化变异无法触达的组合。
2. 在 `kallima-bench` 增加 `--save-baseline` / `--compare-baseline`，对 `Recall@10`、P99、冷启动流量设置回退阈值（需同时超过百分比阈值与 3×MAD 噪声带才判失败）。
3. 提交各历史格式版本的 golden 样本用于向后读取测试。
4. 为 `docs.kcol` 的 chunk / 列增加逐块 CRC32（advisory）：目前 `.kseg` 的逐 Entry CRC32 已能拦截传输/落盘位翻转（`corrupt_formats` 实测 0 漏过），但已解包的本地 `docs.kcol` 缓存在静默位腐烂时只保证"不 panic、结果有界"，不保证报错。
