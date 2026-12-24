"""Keep invalid hybrid scores out of WAL, compacted and snapshot results."""
import asyncio
import math

import pytest

import kallima


def test_query_score_validation(tmp_path):
    with kallima.open(tmp_path / "db", cache_dir=tmp_path / "cache", auto_compact=False) as db:
        db.upsert("docs", [{"id": "a", "text": "garden", "vector": [1., 0.]}])
        valid = dict(text="garden", vector=[1., 0.], mode="hybrid")
        for state in ("wal", "compacted", "snapshot"):
            if state == "compacted":
                db.compact("docs", force_full=True)
            if state == "snapshot":
                valid["as_of"] = db.open_read_snapshot("docs")
            for arg in ("rrf_k", "vector_weight", "bm25_weight"):
                for bad in (-1., math.inf, -math.inf, math.nan):
                    with pytest.raises(ValueError, match="RRF"):
                        db.query("docs", **valid, **{arg: bad})
                hit = db.query("docs", **valid, **{arg: 0.}).results[0]
                assert hit.id == "a" and math.isfinite(hit.score)
            for bad in (math.nan, math.inf, -math.inf, 3e38):
                with pytest.raises(ValueError, match="vector"):
                    db.query("docs", **(valid | {"vector": [bad, 0.]}))
                with pytest.raises(ValueError, match="vector"):
                    db.query("docs", mode="vector", vector=[bad, 0.])
        with pytest.raises(ValueError, match="vector"):
            asyncio.run(db.aquery("docs", vector=[math.nan, 0.]))
        with pytest.raises(ValueError, match="vector"):
            db.multi_query(["docs"], vector=[0., math.inf])
        with pytest.raises(ValueError, match="RRF"):
            asyncio.run(db.amulti_query(["docs"], text="garden", vector_weight=-1.))
