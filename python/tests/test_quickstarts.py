"""Run the public Python examples verbatim in isolated working directories."""

from pathlib import Path

import pytest


README = Path(__file__).resolve().parents[2] / "README.md"


def _run_example(index: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    section = README.read_text(encoding="utf-8").split("## Python SDK Quickstart", 1)[1]
    examples = section.split("## Embedded Rust Quickstart", 1)[0].split("```python\n")[1:]
    source = examples[index].split("```", 1)[0]
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(source, str(README), "exec"), namespace)
    return namespace


def test_python_quickstart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example = _run_example(0, tmp_path, monkeypatch)
    assert [h.id for h in example["hits"]] == ["mem_001"]
    assert [h.id for h in example["old_hits"]] == ["mem_001"]
    assert example["fsck"]["healthy"]
    assert example["prom_text"]
    assert example["db"].closed


def test_arrow_quickstart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for package in ("duckdb", "numpy", "polars", "pyarrow"):
        pytest.importorskip(package)
    example = _run_example(1, tmp_path, monkeypatch)
    assert example["result"].affected_count == 3
    assert example["df"].height == 2
    assert example["rows"] == [("coffee", 2, 5.0)]
    assert example["db"].closed
