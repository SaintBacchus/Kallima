"""Stable error contract (`.code` / `.retryable`, exception hierarchy) and `inspect_namespace`."""

from __future__ import annotations

from pathlib import Path

import pytest
import kallima


def _doc(i: int) -> dict:
    return {"id": f"d{i}", "text": f"inspectable doc {i}", "vector": [0.1, 0.2, 0.3, 0.4]}


def test_exception_hierarchy_is_rooted_at_kallima_error() -> None:
    for cls in (
        kallima.QuotaExceededError,
        kallima.NamespaceNotFoundError,
        kallima.ConflictError,
        kallima.CorruptArtifactError,
        kallima.EngineClosedError,
        kallima.StorageError,
    ):
        assert issubclass(cls, kallima.KallimaError)
    # Backward compatibility: pre-existing `except RuntimeError` handlers keep working.
    assert issubclass(kallima.KallimaError, RuntimeError)
    assert issubclass(kallima.QuotaExceededError, RuntimeError)


def test_quota_error_carries_code_and_retryable(tmp_path: Path) -> None:
    db = kallima.open(tmp_path / "db", gc_grace_period_secs=0)
    try:
        db.set_quota("q", max_docs=1)
        db.upsert("q", [_doc(0)])
        with pytest.raises(kallima.QuotaExceededError) as ei:
            db.upsert("q", [_doc(1), _doc(2)])
        assert ei.value.code == "KLM-E4001"
        assert ei.value.retryable is False
    finally:
        db.close()


def test_invalid_argument_stays_value_error_with_code(tmp_path: Path) -> None:
    db = kallima.open(tmp_path / "db")
    try:
        with pytest.raises(ValueError) as ei:
            db.inspect_namespace("../escape")
        assert ei.value.code == "KLM-E1001"
        assert ei.value.retryable is False
    finally:
        db.close()


def test_engine_closed_error(tmp_path: Path) -> None:
    db = kallima.open(tmp_path / "db")
    db.upsert("c", [_doc(0)])
    db.close()
    with pytest.raises(kallima.EngineClosedError) as ei:
        db.upsert("c", [_doc(1)])
    assert ei.value.code == "KLM-E5001"


def test_inspect_namespace_layout(tmp_path: Path) -> None:
    db = kallima.open(tmp_path / "db", gc_grace_period_secs=0)
    try:
        assert db.inspect_namespace("ghost") is None
        db.upsert("ns", [_doc(i) for i in range(5)])
        before = db.inspect_namespace("ns")
        assert before is not None
        assert before["segments"] == []
        assert before["pending_wal_count"] >= 1
        assert before["manifest_epoch"] is None

        db.compact("ns", force_full=True)
        after = db.inspect_namespace("ns")
        assert after is not None
        assert len(after["segments"]) == 1
        assert after["live_docs"] == 5
        assert after["pending_wal_count"] == 0
        assert after["segments"][0]["doc_count"] == 5
    finally:
        db.close()
