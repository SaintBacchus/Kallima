"""Run against both the standard wheel and --features tokenizer-jieba."""
from pathlib import Path

import pytest

import kallima


def test_v2_phrase_migration_and_old_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "store"
    with kallima.open(root, cache_dir=tmp_path / "old") as db:
        db.upsert("docs", [{"id": "d", "text": "中国人民 not active activation"}])
        db.compact("docs", force_full=True)
        snap = db.open_read_snapshot("docs")
    with kallima.open(root, cache_dir=tmp_path / "new", default_tokenizer="en-stem-v2") as db:
        assert not db.query("docs", text="中国").results
        db.compact("docs", force_full=True)
        assert db.query("docs", text="中国人民", fulltext_mode="phrase").results[0].id == "d"
        assert db.query("docs", text="activate").results[0].id == "d"
        assert not db.query("docs", text="中国", as_of=snap).results


def test_python_tokenizer_features(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="unsupported engine.*tokenizer"):
        kallima.open(tmp_path / "bad", default_tokenizer="unknown-tokenizer")
    try:
        db = kallima.open(tmp_path / "word", default_tokenizer="jieba-v1")
    except RuntimeError as exc:
        assert "jieba-v1" in str(exc) and "tokenizer-jieba" in str(exc)
        return
    with db:
        db.upsert("docs", [{"id": "d", "text": "上海是一个城市"}])
        db.compact("docs", force_full=True)
        assert db.query("docs", text="上海").results[0].id == "d"
