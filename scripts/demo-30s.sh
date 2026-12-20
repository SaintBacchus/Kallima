#!/usr/bin/env bash
# 30 秒本地自证：沉睡租户 0 常驻内存 + 全后端 Recall@10。无需任何云凭据，2C2G 可跑。
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
NS=${1:-500}
echo "== Demo A: ${NS} 个隔离 Namespace（Scale-to-Zero：常驻内存应与总租户数解耦）"
cargo run --release -q -p kallima-bench -- --suite scale --profile lite --namespaces "$NS"
echo
echo "== Demo B: 全文/向量后端相对精确 f32 Oracle 的 Recall@10 与延迟"
cargo run --release -q -p kallima-bench -- --profile lite
