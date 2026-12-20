## Summary

描述可观察的行为变化与动机；有 issue 请链接。

## Verification

列出实际执行的检查（见 CONTRIBUTING.md §2）。
- 查询/过滤类修复：给出输入与期望输出，并说明新增的回归测试。
- 性能类变更：给出对比方法、profile（lite/full）、数据规模、基线 revision 与被测机制。
- 持久化 / 并发 / GC 类变更：给出对抗式自审结论（崩溃半成品、ETag 冲突重试、GC 404 窗口、缓存/FD 泄漏）。

## Checklist

- [ ] `scripts/policy.sh`、`cargo fmt`、`cargo clippy -D warnings`、`cargo test --workspace` 通过
- [ ] 架构契约 / 默认选型 / 磁盘格式变更已同步 ARCHITECTURE.md、BENCHMARKS.md、docs/STABILITY.md
- [ ] 用户可见变更已写入 CHANGELOG.md `Unreleased`
- [ ] 2C2G 默认值（`max_hot_namespaces`、`writer_memory_bytes`、`max_disk_bytes` 等）未被悄悄放大
