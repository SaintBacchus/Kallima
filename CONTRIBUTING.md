# Contributing to Kallima

> 与 [AGENTS.md](AGENTS.md)（机器可读红线）配套的人类/AI 协作者操作手册。架构见 [ARCHITECTURE.md](ARCHITECTURE.md)，指标基线见 [BENCHMARKS.md](BENCHMARKS.md)，对外兼容承诺见 [docs/STABILITY.md](docs/STABILITY.md)，测试体系见 [docs/TESTING.md](docs/TESTING.md)。

## 1. 开发环境（2C2G 友好）

```bash
export CARGO_BUILD_JOBS=2          # 避免链接器内存峰值 OOM
cargo build --workspace
pip install maturin pytest         # 仅在改动 kallima-py 时需要
```

## 2. 验证闸门（Verification Gates）

任何 PR / 里程碑在合入前必须依次通过；**"能编译"不是完成标准**。

| # | 命令 | 保护的契约 |
| --- | --- | --- |
| 1 | `scripts/policy.sh` | AGENTS.md 机械化红线：后端类型不泄漏出 `index/`、Layer 0 纯净、禁止 `thread::sleep` 测试、库代码 `unwrap/expect` 只减不增且 `lib.rs` 保留 `deny(unwrap_used, expect_used)`、Rust/Python 版本一致 |
| 2 | `cargo fmt --all -- --check` 与 `cargo clippy --workspace --all-targets -- -D warnings` | 风格与静态检查（二者均为 CI 硬闸门。`kallima-core` 库代码另由 `#![deny(clippy::unwrap_used, clippy::expect_used)]` 强制"正常路径不 panic"，测试代码豁免；工作区共享 lint 集中在根 `Cargo.toml` 的 `[workspace.lints]`，新增 `allow` 必须写明理由） |
| 3 | `CARGO_BUILD_JOBS=2 cargo test --workspace` | 单测 / Oracle / 故障注入 / 并发冲突 |
| 4 | `CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --profile lite` | 全后端 `Recall@10`、P99 不回退 |
| 5 | `CARGO_BUILD_JOBS=2 cargo run --release -p kallima-bench -- --suite scale --namespaces 500` | Scale-to-Zero：沉睡租户 0 常驻内存（快速冒烟，约 30 秒；完整 10k 见 BENCHMARKS.md。注意：沉睡后进程 RSS 含分配器残留，约 0.19 MiB/租户，“0 常驻”指无活跃句柄与稳定的 FD 数） |
| 6 | `maturin build --release && pytest -v`（仅改动 Python 绑定时） | SDK 行为与 Arrow 互操作 |

`cargo deny check`（见 [deny.toml](deny.toml)）在引入或升级依赖时必须通过。

### 对象存储互操作（可选，需凭据）

`--suite oss-smoke` / `--suite real-cloud` 需要 `KALLIMA_OSS_*` 与 `DASHSCOPE_API_KEY`；**Bucket 必须关闭版本控制**。凭据仅经环境变量传入，禁止写入仓库、日志或测试快照。

## 3. 评审清单（Review Checklist）

先评审设计，再解读基准数字。

1. **入口与不变量**：公共入口在哪？每条不变量由哪段代码、哪个类型或哪个测试强制？
2. **单一实现**：一个概念只允许一份实现（例如过滤语义只在 `Filter` 求值器一处定义，`docs.kcol` 加速路径必须与其等价）。
3. **用类型编码必需步骤**：调用方不可能漏掉某一步而静默得到错误结果（如先 Manifest CAS 再 GC）。
4. **前置拒绝不兼容输入**：不认识的 `schema_version` / `engine_id` / 魔数 / 校验和，必须在执行前以稳定的 `KallimaError` 变体拒绝；内存吃紧时先背压/同步 Compaction，再返回资源错误。
5. **区分"已证明的上界"与"估计值"**：缓存命中率、预计流量节省必须标注来源（实测 / 估算）。
6. **常量要有名字和出处**：解释 `64 KiB`、`4096`、`256` 等阈值的由来（基准编号或论文/系统）。
7. **文档与提交信息只写可验证事实**，并附带被测 revision（`git rev-parse --short HEAD`）。
8. **对抗式自审**（持久化 / 并发 / GC 改动必做，见 AGENTS.md §4）：崩溃点是否留下半成品？ETag/Conditional Put 冲突是否安全重试且零丢数据？旧段 GC 是否存在 404 窗口？缓存与 FD 是否泄漏？

## 4. 工程宪章（Engineering Charter）与机械化闸门

| 支柱 | 标准 | 机械化闸门 |
| --- | --- | --- |
| 1. 分层边界 | 5 层单向依赖；具体索引引擎只存在于 `index/` | `scripts/policy.sh`（检查 1、2） |
| 2. 类型化错误 | 第三方错误统一映射为 `KallimaError::Backend { engine, message }`；库代码正常路径禁止 `unwrap/expect` | `scripts/policy.sh`（检查 4，棘轮基线） + clippy |
| 3. 确定性时间 | TTL / Time-Decay / 空闲卸载 / 限流窗口一律走注入 `Clock` 或显式 `now_ms` | `scripts/policy.sh`（检查 3） |
| 4. 资源治理 | 一切缓存、Delta、冷拉缓冲都有上限与背压；2C2G 默认值不得悄悄放大 | `config.example.toml` 默认值评审 + Suite 3 基准 |
| 5. 格式可演进 | 磁盘格式带魔数/版本/校验和；新版本向后兼容读取旧版本 | [docs/STABILITY.md](docs/STABILITY.md) + 格式损坏测试 |
| 6. 引擎可替换 | 新后端必须通过全后端等价性单测与 Oracle `Recall@10` | `index::tests` + `kallima-bench` |
| 7. 零静默抑制 | 警告在源头修复；确需 `#[allow]` 必须写明理由 | clippy `-D warnings` |
| 8. 多模式验证 | 同一语义在 内存 / LocalFS / OSS、冷 / 温 / 热、有 / 无 Delta 下结果一致 | `tests/stateful_oracle.rs`、`tests/chaos_and_oss.rs` |
| 9. 文档同步 | 架构契约或默认选型变更，必须同步 ARCHITECTURE.md / BENCHMARKS.md / CHANGELOG.md | PR 模板勾选项 |

新增机械化规则时，先在 `scripts/policy.sh` 中落地，再把条目补进本表。

## 5. 小步切片与测试放置

- 每个功能控制在约 300–600 行、可独立编译与回归的垂直切片。
- 集成 / 行为 / 故障注入测试放在 `crates/<crate>/tests/`；`src/` 内联 `#[cfg(test)]` 仅用于无法经公共接口观察的私有不变量。
- 测试分层与各用例职责见 [docs/TESTING.md](docs/TESTING.md)。

## 6. 文档与变更日志

- 描述**可观察的结果、错误语义与资源归属**；用仓库相对路径链接文件。
- 用户可见变更写入 [CHANGELOG.md](CHANGELOG.md) 的 `Unreleased`：按调用方影响分组；性能条目必须写明负载、数据规模、profile 与 revision；破坏性变更必须写明调用方需要如何迁移。开发过程中的中间修复折叠进最终特性描述。
- 内部工具链变更写在 PR 描述里，不进 CHANGELOG。

## 7. 提交与 PR 规范

- 标题格式：`type: imperative summary` 或 `type(scope): imperative summary`，`type` 取自 [.github/semantic.yml](.github/semantic.yml)，如 `fix(storage): retry manifest CAS on 412`。
- 正文解释 **why**；PR 描述按 [模板](.github/PULL_REQUEST_TEMPLATE.md) 填写观察到的变化、动机与已执行的检查。
- 性能 PR：写明对比方法、profile（`lite`/`full`）、数据规模、基线 revision 与被测机制。
- 行为修复 PR：给出输入与期望输出，并附回归测试。

## 8. 发布流程

1. 同步修改 `Cargo.toml` 的 `[workspace.package].version` 与 `pyproject.toml` 的 `project.version`（`scripts/policy.sh` 会校验一致）。
2. 将 CHANGELOG 的 `Unreleased` 改为 `## [x.y.z] - YYYY-MM-DD` 并新开空的 `Unreleased`。
3. 打 tag `v<version>`；CI 发布前校验 tag 与两处版本一致。
4. **永远不要从 PyPI 删除已发布文件**（文件名一经删除永久不可复用）；演练上传一律使用开发版本号（如 `0.2.0.dev0`）。
