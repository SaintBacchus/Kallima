from __future__ import annotations

from array import array
from pathlib import Path

import pytest
import kallima


def test_slice1_get_patch_multitag_count_aggregate_scan_and_branch(tmp_path: Path) -> None:
    db = kallima.open(tmp_path / "slice1_db", gc_grace_period_secs=0)

    # 1. Zero-copy CPython buffer protocol (`array('f')` / `memoryview`) + columnar attributes + StringList tags
    flat_vecs = array(
        "f",
        [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.7, 0.7, 0.0, 0.0,
        ],
    )
    wr = db.upsert_columns(
        "agent_mem",
        ids=["d1", "d2", "d3", "d4"],
        texts=[
            "Rust object storage engine 对象存储引擎",
            "Python zero-copy Arrow DataFrame 零拷贝数据框",
            "Ephemeral scratchpad note",
            "Hybrid BM25 and vector RRF fusion 混合检索",
        ],
        vectors=memoryview(flat_vecs),
        attributes={
            "category": ["infra", "sdk", "draft", "infra"],
            "importance": [5, 4, 1, 5],
            "verified": [True, True, False, True],
            "tags": [
                ["rust", "oss", "serverless"],
                ["python", "arrow", "polars"],
                ["temp"],
                ["rust", "hybrid", "arrow"],
            ],
            "note": ["keep", "remove_me", "draft", "keep"],
        },
    )
    assert wr.affected_count == 4

    # 2. Multi-tag filter operators ($contains, $contains_any, $contains_all)
    assert db.count("agent_mem") == 4
    assert db.count("agent_mem", filter={"tags": {"$contains": "rust"}}) == 2
    assert db.count("agent_mem", filter={"tags": {"$contains_any": ["polars", "oss"]}}) == 2
    assert db.count("agent_mem", filter={"tags": {"$contains_all": ["rust", "arrow"]}}) == 1

    # 3. Vector-preserving partial `patch` (updates attrs/tags without re-sending vector!)
    pr = db.patch(
        "agent_mem",
        [
            {
                "id": "d2",
                "set": {"importance": 5, "tags": ["python", "arrow", "duckdb"]},
                "unset": ["note"],
            },
            {
                "id": "non_existent_doc",
                "set": {"importance": 99},
            },
        ],
    )
    assert pr.affected_count == 1

    # Compact into `.kseg` + `docs_vec.bin` and reopen cold to prove vector survived `patch` + `compact`!
    db.compact("agent_mem")
    db_cold = kallima.open(tmp_path / "slice1_db", cache_dir=tmp_path / "cold_cache")

    fetched = db_cold.get("agent_mem", ["d2", "missing", "d1"], include_vectors=True)
    assert [d.id for d in fetched] == ["d2", "d1"]
    assert fetched[0].vector == [0.0, 1.0, 0.0, 0.0]
    assert fetched[0].attributes["importance"] == 5
    assert fetched[0].attributes["tags"] == ["python", "arrow", "duckdb"]
    assert "note" not in fetched[0].attributes

    # Vector query must still find patched `d2` via its preserved original vector!
    vhits = db_cold.query(
        "agent_mem",
        vector=[0.0, 1.0, 0.0, 0.0],
        filter={"tags": {"$contains": "duckdb"}},
        top_k=2,
    )
    assert len(vhits) == 1 and vhits[0].id == "d2"

    # 4. Turbopuffer-style grouped `aggregate` (both scalar group_by and unwound tag facets)
    agg_cat = db_cold.aggregate("agent_mem", group_by="category")
    assert agg_cat.total_matched == 4
    cat_counts = {g["key"]["category"]: g["count"] for g in agg_cat.groups}
    assert cat_counts == {"infra": 2, "sdk": 1, "draft": 1}

    agg_tags = db_cold.aggregate(
        "agent_mem",
        filter={"verified": True},
        group_by="tags",
        unwind_list=True,
    )
    assert agg_tags.total_matched == 3
    tag_counts = {g["key"]["tags"]: g["count"] for g in agg_tags.groups}
    assert tag_counts["arrow"] == 2
    assert tag_counts["rust"] == 2
    assert tag_counts["duckdb"] == 1
    assert "temp" not in tag_counts

    # 5. Paginated keyset `scan` + column projection
    seen_ids: list[str] = []
    cursor: str | None = None
    while True:
        page = db_cold.scan(
            "agent_mem",
            after_id=cursor,
            limit=2,
            include_text=False,
            columns=["category"],
        )
        for doc in page.documents:
            assert doc.text is None
            assert list(doc.attributes.keys()) == ["category"]
            seen_ids.append(doc.id)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert seen_ids == ["d1", "d2", "d3", "d4"]

    # 6. Zero-copy Arrow C Stream (`__arrow_c_stream__`) multi-batch self-roundtrip!
    stream = db_cold.scan_arrow("agent_mem", batch_size=2, include_vectors=True)
    wr_arrow = db_cold.upsert_df("arrow_roundtrip_ns", stream)
    assert wr_arrow.affected_count == 4
    cloned_docs = db_cold.get("arrow_roundtrip_ns", ["d1", "d2", "d3", "d4"], include_vectors=True)
    orig_docs = db_cold.get("agent_mem", ["d1", "d2", "d3", "d4"], include_vectors=True)
    for c, o in zip(cloned_docs, orig_docs):
        assert c.id == o.id
        assert c.text == o.text
        assert c.vector == o.vector
        assert c.attributes == o.attributes

    # 7. Instant zero-rebuild `branch_namespace` surviving parent deletion
    br = db_cold.branch_namespace("agent_mem", "agent_mem_sandbox")
    assert br.copied_segment_id is not None
    db_cold.delete_namespace("agent_mem")
    assert db_cold.count("agent_mem_sandbox") == 4
    sandbox_d2 = db_cold.get("agent_mem_sandbox", ["d2"], include_vectors=True)[0]
    assert sandbox_d2.vector == [0.0, 1.0, 0.0, 0.0]


def test_numpy_pyarrow_polars_and_duckdb_zero_copy_interop(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    duckdb = pytest.importorskip("duckdb")

    db = kallima.open(tmp_path / "df_interop_db")

    # 1. Ingest a Polars DataFrame (Polars 1.x uses Arrow Utf8View 'vu' + List(Float32) + List(String))
    pl_df = pl.DataFrame(
        {
            "id": ["p0", "p1", "p2", "p3", "p4"],
            "text": [
                "Skip sliced row 0",
                "Alice prefers dark mode and Rust CLI tools",
                "Bob runs DuckDB analytics over S3 Parquet",
                "Carol deploys serverless agents on Aliyun OSS",
                "Dave writes Polars pipelines in Python",
            ],
            "vector": [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.8, 0.6, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            "category": ["skip", "pref", "analytics", "infra", "analytics"],
            "importance": [1, 5, 4, 5, 3],
            "verified": [False, True, True, True, False],
            "tags": [
                ["skip"],
                ["rust", "cli"],
                ["duckdb", "s3"],
                ["oss", "serverless"],
                ["polars", "python"],
            ],
        }
    )
    # Test sliced DataFrame (`offset > 0` in ArrowArray!) to verify non-zero Arrow buffer offset safety!
    sliced_pl = pl_df.slice(1, 4)
    wr = db.upsert_df("df_ns", sliced_pl)
    assert wr.affected_count == 4

    # 2. Also ingest a 2D NumPy float32 matrix directly via `upsert_columns`
    np_vecs = np.array([[0.5, 0.5, 0.5, 0.5], [0.1, 0.9, 0.0, 0.0]], dtype=np.float32)
    db.upsert_columns(
        "df_ns",
        ids=["n1", "n2"],
        texts=["NumPy float32 batch row 1", "NumPy float32 batch row 2"],
        vectors=np_vecs,
        attributes={
            "category": ["infra", "analytics"],
            "importance": [4, 5],
            "verified": [True, True],
            "tags": [["numpy", "rust"], ["numpy", "duckdb"]],
        },
    )
    db.compact("df_ns")

    # 3. Validate exported PyArrow Table passes PyArrow's strictest C++ buffer/alignment validation!
    pa_tbl = db.to_arrow("df_ns", include_vectors=True)
    pa_tbl.validate(full=True)
    assert pa_tbl.num_rows == 6

    # 4. Export directly to Polars DataFrame (both from scan_arrow and from QueryResponse!)
    out_pl = db.to_polars("df_ns", filter={"verified": True}, columns=["category", "importance", "tags"])
    assert out_pl.height == 5
    assert set(out_pl["id"].to_list()) == {"p1", "p2", "p3", "n1", "n2"}

    hits = db.query("df_ns", text="DuckDB analytics", vector=[0.0, 1.0, 0.0, 0.0], top_k=3)
    hits_pl = hits.to_polars()
    assert hits_pl.height == 3
    assert hits_pl["id"][0] == "p2"

    # 5. Zero-copy DuckDB SQL directly over `db.scan_arrow(...)` AND directly over `QueryResponse`!
    rel = db.scan_arrow("df_ns", filter={"verified": True}, batch_size=2)
    sql_rows = duckdb.sql(
        """
        SELECT category, COUNT(*) AS cnt, ROUND(AVG(importance), 2) AS avg_imp
        FROM rel
        GROUP BY category
        ORDER BY cnt DESC, category ASC
        """
    ).fetchall()
    assert sql_rows == [("analytics", 2, 4.5), ("infra", 2, 4.5), ("pref", 1, 5.0)]

    hit_rows = duckdb.sql("SELECT id, category FROM hits WHERE importance >= 4 ORDER BY score DESC").fetchall()
    assert hit_rows[0] == ("p2", "analytics")
