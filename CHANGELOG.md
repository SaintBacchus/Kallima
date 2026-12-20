# Changelog

格式遵循 [Keep a Changelog](https://keepachangelog.com/)，版本遵循 [SemVer](https://semver.org/)（`0.x` 期间破坏性变更必须标注 **Breaking** 与迁移方式，见 [docs/STABILITY.md](docs/STABILITY.md)）。

编写规则见 [CONTRIBUTING.md §6](CONTRIBUTING.md)：按调用方影响分组；性能条目写明负载、规模、profile 与 revision；中间修复折叠进最终特性描述。

## [Unreleased]

### Added
- 工程治理：`CONTRIBUTING.md`（验证闸门 / 评审清单 / 工程宪章）、`docs/STABILITY.md`（稳定性分级与磁盘格式演进规则）、`docs/TESTING.md`（Oracle 与模式矩阵）、`scripts/policy.sh`（AGENTS.md 红线机械化检查）、`scripts/demo-30s.sh`、`tests/corrupt_formats.rs`、`deny.toml`、GitHub CI / PR / Issue 模板。

- `KallimaEngine::inspect_namespace`（Python：`db.inspect_namespace(ns)`）：只读布局快照（Manifest epoch、各段文档数/删除数/大小/引擎、待回放 WAL、待 GC 对象、配额），**1 次 LIST + 1 次 GET**，不水合命名空间、不下载段体；WAL-only 命名空间同样可检视。
- 稳定错误契约：`KallimaError::code()`（`KLM-Exxxx`）、`kind()`（`ErrorKind`）、`is_retryable()`；Python 异常层级 `KallimaError` → `QuotaExceededError` / `NamespaceNotFoundError` / `ConflictError` / `CorruptArtifactError` / `EngineClosedError` / `StorageError` / `ResourceExhaustedError` / `DeadlineExceededError`，均带 `.code` 与 `.retryable`。
- 机械化 lint：`kallima-core` 库代码 `#![deny(clippy::unwrap_used, clippy::expect_used)]`（测试豁免）；根 `Cargo.toml` 新增 `[workspace.lints]`。

### Fixed
- `deny.toml` 经本地 `cargo deny check licenses bans sources` 验证：补充 `CDLA-Permissive-2.0`（webpki-roots）、`allow-wildcard-paths`，`kallima-py` / `kallima-bench` 标记 `publish = false`；漏洞公告检查（advisories）拆为独立的非阻断 CI 任务。
- clippy 基线清零（58 处既有告警：`needless_borrow`、`type_complexity`、`needless_range_loop`、`if_same_then_else` 等），`cargo clippy --workspace --all-targets -- -D warnings` 与 `cargo fmt --check` 成为 CI 硬闸门；纯格式化提交独立于逻辑改动。
- 去抖：`test_usage_ledger_tracks_per_ns_egress_and_bounded_lru` 的严格 `>` 断言在 12 文档的微型段上约 40% 概率失败（基线同样如此），改为带容差的下界断言。
- `docs.kcol` 读取路径在损坏/恶意输入下的稳健性（由新增的 `corrupt_formats` 对抗式测试发现）：未被校验和覆盖的 chunk 与列区域中，损坏的偏移曾导致越界切片 panic，损坏的 `StringList` 行偏移曾导致近 40 亿次空转循环与数 GB 分配。现在所有读取与切片均为 total 操作，行范围被限制在已校验的 `total_tags` 内，倒排 posting 的 `count` 不再被信任。
- WAL：带 zstd 标志的帧在 CRC 通过后原先会无上限解压；现在解压后大小上限为 128 MiB，超限返回 `CorruptArtifact`。

### Changed
- `stateful_oracle` 支持 `KALLIMA_TEST_SEED` 重放，并在每次运行时打印 seed。

## [0.1.0] - Phase 1 / Phase 2 Slices 1–8

### Added
- Slice 8：多租户配额（Manifest 持久化）、有界 `UsageLedger`、`fsck` / `verify_namespace`、零守护进程 Prometheus 文本导出。
- Slice 7：高级中英双语全文（Phrase/slop、Prefix、Fuzzy、多字段加权、UTF-8 snippet、可插拔分词 + Jieba）与 `Exists/IsNull/Prefix/Regex` 的 kcol 加速过滤。
- Slice 6：异步 IO 调度器（前后台隔离、瞬时错误重试、Range 合并）、自治维护调度器、优雅关闭。
- Slice 5：`docs.kcol` 检索原生迷你列存与 `.kseg v2` HTTP Range 局部冷查询。
- Slice 4：AVX2/NEON SIMD、K-Means++ `ivf-sq8-v1`、`docs_vec.bin` 两阶段无损重排。
- Slice 3：Group Commit 与 `DeltaOverlay` 内存背压。
- Slice 2：多段分层 LSM、`KDEL` 删除位图、崩溃孤儿 GC。
- Slice 1：Patch / branch_namespace 等原语、状态机 Oracle 测试、零拷贝 Arrow / DataFrame / DuckDB 桥。
- v0.1：纯嵌入式 `kallima-core`、Local/Memory/S3 与阿里云 OSS / 腾讯云 COS 原子条件写、WAL + 编号 Manifest CAS、进程内 Python SDK、`kallima-bench`。
