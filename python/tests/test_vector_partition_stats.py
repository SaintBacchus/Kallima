"""The public stats dictionary retains an integer count and exposes its validity."""

import pytest

import kallima


@pytest.mark.parametrize(
    "engine,expected",
    [("ivf-rabitq-v1", 1), ("ivf-rabitq-2bit-v1", 1), ("ivf-rabitq-1bit-v1", 1), ("flat-sq8-v1", 0)],
)
def test_vector_nlist_survives_cold_reopen(tmp_path, engine, expected):
    root = str(tmp_path / "objects")
    with kallima.open(root, cache_dir=tmp_path / "writer", vector_engine=engine) as client:
        client.upsert("index", [{"id": "a", "vector": [1.0, 0.5]}])
        client.compact("index")
        hot = client.table_stats("index")
        assert hot["vector_nlist_known"] is True
        assert hot["vector_nlist"] == expected

    with kallima.open(root, cache_dir=tmp_path / "reader") as client:
        before = client.metrics()["storage"]
        cold = client.table_stats("index")
        after = client.metrics()["storage"]
        assert after["range_gets"] == before["range_gets"]
        assert cold["vector_nlist_known"] is True
        assert type(cold["vector_nlist"]) is int
        assert cold["vector_nlist"] == expected
