#!/usr/bin/env python3
"""Kallima PR Code-Admission Guardrail Checker (enforces AGENTS.md Hard Invariants).

Checks:
1. Layer 0 purity: no storage/index/network crate imports in Layer 0 files.
2. Zero third-party index type leaks (`tantivy::`, `rusqlite::`, `usearch::`) outside `index/`.
3. Zero `.unwrap()` / `.expect()` in non-test production code of `crates/kallima-core/src/`.
4. Zero `std::thread::sleep` in `crates/kallima-core` tests (deterministic clock discipline).
5. Pure embedded invariant: no HTTP server / daemon framework deps in `crates/kallima-core/Cargo.toml`.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE_SRC = ROOT / "crates" / "kallima-core" / "src"
CORE_TESTS = ROOT / "crates" / "kallima-core" / "tests"
CORE_CARGO = ROOT / "crates" / "kallima-core" / "Cargo.toml"


def strip_cfg_test_sections(source: str) -> list[tuple[int, str]]:
    """Return `(line_no, line)` pairs excluding `#[cfg(test)]` items/modules."""
    lines = source.splitlines()
    kept: list[tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("#[cfg(test)]"):
            # Skip attributes + following block (`mod tests { ... }` or `fn ... { ... }`).
            depth = 0
            saw_brace = False
            i += 1
            while i < n:
                line = lines[i]
                # Naive brace tracking skipping line comments is sufficient for Rust test modules.
                code = line.split("//", 1)[0]
                for ch in code:
                    if ch == "{":
                        depth += 1
                        saw_brace = True
                    elif ch == "}":
                        depth -= 1
                i += 1
                if saw_brace and depth <= 0:
                    break
                if not saw_brace and code.strip().endswith(";"):
                    break
            continue
        kept.append((i + 1, lines[i]))
        i += 1
    return kept


def check_layer0_purity(errors: list[str]) -> None:
    layer0_files = ["types.rs", "dtype.rs", "error.rs", "clock.rs", "config.rs", "simd.rs"]
    forbidden = re.compile(r"\b(tantivy|rusqlite|usearch|object_store|opendal|tokio)::")
    for rel in layer0_files:
        path = CORE_SRC / rel
        if not path.exists():
            continue
        for lineno, line in strip_cfg_test_sections(path.read_text(encoding="utf-8")):
            code = line.split("//", 1)[0]
            if forbidden.search(code):
                errors.append(
                    f"[Layer0 Purity] {path.relative_to(ROOT)}:{lineno}: forbidden dependency usage: {line.strip()}"
                )


def check_index_leakage(errors: list[str]) -> None:
    forbidden = re.compile(r"\b(tantivy|rusqlite|usearch)::")
    for path in sorted(CORE_SRC.rglob("*.rs")):
        rel = path.relative_to(CORE_SRC)
        if rel.parts and rel.parts[0] == "index":
            continue
        for lineno, line in strip_cfg_test_sections(path.read_text(encoding="utf-8")):
            code = line.split("//", 1)[0]
            if forbidden.search(code):
                errors.append(
                    f"[Index Leak] {path.relative_to(ROOT)}:{lineno}: third-party index type leaked outside index/: {line.strip()}"
                )


def check_no_prod_unwrap(errors: list[str]) -> None:
    pattern = re.compile(r"\.(unwrap|expect)\s*\(")
    for path in sorted(CORE_SRC.rglob("*.rs")):
        for lineno, line in strip_cfg_test_sections(path.read_text(encoding="utf-8")):
            code = line.split("//", 1)[0]
            if pattern.search(code):
                errors.append(
                    f"[No Prod Unwrap] {path.relative_to(ROOT)}:{lineno}: avoid .unwrap()/.expect() in kallima-core/src: {line.strip()}"
                )


def check_no_thread_sleep_in_tests(errors: list[str]) -> None:
    pattern = re.compile(r"\bthread::sleep\s*\(")
    for directory in (CORE_SRC, CORE_TESTS):
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*.rs")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                code = line.split("//", 1)[0]
                if pattern.search(code):
                    errors.append(
                        f"[No Flaky Sleep] {path.relative_to(ROOT)}:{lineno}: use ManualClock instead of thread::sleep: {line.strip()}"
                    )


def check_embedded_cargo_deps(errors: list[str]) -> None:
    forbidden_deps = {"axum", "actix-web", "warp", "tonic", "rocket", "openraft", "raft"}
    in_deps = False
    for lineno, line in enumerate(CORE_CARGO.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("["):
            in_deps = stripped in ("[dependencies]", "[workspace.dependencies]")
            continue
        if in_deps and "=" in stripped and not stripped.startswith("#"):
            dep = stripped.split("=", 1)[0].strip()
            if dep in forbidden_deps:
                errors.append(
                    f"[Embedded First] crates/kallima-core/Cargo.toml:{lineno}: forbidden daemon/HTTP dep `{dep}`"
                )


def check_no_adhoc_spawns(errors: list[str]) -> None:
    """Ensure all CPU-bound thread creation & offload routes through `runtime/executor.rs`."""
    thread_pat = re.compile(r"\bstd::thread::(spawn|Builder)\b")
    blocking_pat = re.compile(r"\bspawn_blocking\s*\(")
    for path in sorted(CORE_SRC.rglob("*.rs")):
        rel_str = path.relative_to(CORE_SRC).as_posix()
        for lineno, line in strip_cfg_test_sections(path.read_text(encoding="utf-8")):
            code = line.split("//", 1)[0]
            if rel_str != "runtime/executor.rs" and thread_pat.search(code):
                errors.append(
                    f"[Executor Isolation] {path.relative_to(ROOT)}:{lineno}: route threads through RuntimeExecutor: {line.strip()}"
                )
            if blocking_pat.search(code):
                errors.append(
                    f"[Executor Isolation] {path.relative_to(ROOT)}:{lineno}: use RuntimeExecutor::spawn_query_cpu/spawn_bg_cpu instead of spawn_blocking: {line.strip()}"
                )


def main() -> int:
    errors: list[str] = []
    check_layer0_purity(errors)
    check_index_leakage(errors)
    check_no_prod_unwrap(errors)
    check_no_thread_sleep_in_tests(errors)
    check_embedded_cargo_deps(errors)
    check_no_adhoc_spawns(errors)

    if errors:
        print("Kallima invariant check FAILED:\n", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("All Kallima AGENTS.md architecture & safety invariants PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
