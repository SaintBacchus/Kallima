import asyncio
from pathlib import Path

import kallima
import pytest


def test_bounded_compaction_and_full_merge(tmp_path: Path) -> None:
    with kallima.open(tmp_path) as db:
        rows = [{"id": f"r{i}", "text": f"common word {i}", "vector": [1.0, float(i)]}
                for i in range(5)]
        db.upsert("docs", rows)
        for n, size in ((0, 4096), (1, 0), (1 << 31, 4096), (5, 1 << 32)):
            with pytest.raises(ValueError, match="segment limits"):
                db.compact_bounded("docs", max_rows=n, max_bytes=size)
        split = db.compact_bounded("docs", max_rows=2, max_bytes=1 << 20)
        assert split.performed and split.segments_after == 3 and split.live_docs == 5
    with kallima.open(tmp_path) as db:
        docs = db.get("docs", [r["id"] for r in rows], include_vectors=True)
        assert {d.id: (d.text, d.vector) for d in docs} == {
            r["id"]: (r["text"], r["vector"]) for r in rows
        }
        merged = asyncio.run(db.acompact_bounded("docs", max_rows=5, max_bytes=1 << 20))
        assert merged.performed and merged.segments_after == 1 and merged.live_docs == 5
        assert db.count("docs") == 5
