from __future__ import annotations

from array import array
import json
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


def test_multi_segment_lsm_deletion_bitmaps_and_orphan_sweeper_python_sdk(tmp_path):
    db_root = tmp_path / "lsm_db"
    db = kallima.open(
        db_root,
        wal_count_threshold=0,
        gc_grace_period_secs=0,
        max_segments=4,
        tier_size_ratio=4,
    )

    # 1. Build 100-doc base segment S_0
    base_docs = [
        {
            "id": f"m_{i:03d}",
            "text": f"base memory {i} kallima lsm",
            "vector": [1.0, 0.0, 0.0, 0.0],
            "attributes": {"tier": "base", "idx": i},
        }
        for i in range(100)
    ]
    db.upsert("py_lsm", base_docs)
    r0 = db.compact("py_lsm")
    assert r0.segments_after == 1
    assert r0.live_docs == 100

    # 2. Small update (2 docs) -> L0 segment S_1 + `.del` bitmap on S_0 (write amplification < 25%)!
    db.upsert(
        "py_lsm",
        [
            {
                "id": "m_000",
                "text": "updated memory 000 in L0",
                "vector": [0.0, 1.0, 0.0, 0.0],
                "attributes": {"tier": "l0", "idx": 0},
            },
            {
                "id": "m_100",
                "text": "inserted memory 100 in L0",
                "vector": [0.0, 1.0, 0.0, 0.0],
                "attributes": {"tier": "l0", "idx": 100},
            },
        ],
    )
    r1 = db.compact("py_lsm")
    assert r1.segments_after == 2
    assert r1.updated_del_bitmaps == 1
    assert r1.merged_segments == 0
    assert r1.live_docs == 101

    # 3. Pure delete (3 docs in 100-doc S_0 -> 4% < 25% tombstones) -> ZERO `.kseg` built!
    db.delete("py_lsm", ["m_001", "m_002", "m_003"])
    r2 = db.compact("py_lsm")
    assert r2.merged_segments == 0
    assert r2.updated_del_bitmaps == 1
    assert r2.written_bytes < 256
    assert r2.live_docs == 98

    # 4. Branch multi-segment + `.del` namespace, then force major compaction (`force_full=True`)
    br = db.branch_namespace("py_lsm", "py_lsm_branch")
    assert br.copied_segment_count == 2
    assert db.count("py_lsm_branch") == 98

    r_full = db.compact("py_lsm", force_full=True)
    assert r_full.segments_after == 1
    assert r_full.live_docs == 98

    # 5. Simulate a crashed compactor leaving an orphan `.kseg` and sweep it via `sweep_all_orphans`!
    seg_dir = db_root / "objects" / "ns" / "py_lsm" / "segments"
    orphan_file = seg_dir / "01JORPHANPYTHONTEST000000.kseg"
    orphan_file.write_bytes(b"X" * 2048)
    assert orphan_file.exists()

    sweep = db.sweep_all_orphans(min_age_secs=0)
    assert sweep.namespaces_scanned == 2
    assert sweep.orphan_objects_deleted == 1
    assert sweep.orphan_bytes_reclaimed == 2048
    assert not orphan_file.exists()
    assert db.count("py_lsm") == 98


def test_group_commit_coalescing_and_delta_backpressure_python_sdk(tmp_path):
    import asyncio

    # 1. Group Commit: 20 concurrent asyncio `aupsert` calls coalesce into <= 3 WAL PUTs!
    db = kallima.open(
        tmp_path / "gc_py",
        wal_count_threshold=0,
        gc_grace_period_secs=0,
        group_commit_ms=25,
        group_commit_max_ops=64,
    )

    async def _run_burst():
        tasks = [
            db.aupsert(
                "py_gc",
                [
                    {
                        "id": f"gc_{i:02d}",
                        "text": f"python group commit doc {i}",
                        "vector": [1.0, 0.0, 0.0, 0.0],
                    }
                ],
            )
            for i in range(20)
        ]
        return await asyncio.gather(*tasks)

    results = asyncio.run(_run_burst())
    assert len(results) == 20
    assert db.count("py_gc") == 20
    m = db.metrics()
    assert m["storage"]["puts"] <= 4
    assert m["group_commit_batches"] >= 1
    assert m["group_commit_coalesced_requests"] == 20

    # 2. DeltaOverlay Backpressure: strict 10 KiB per-namespace cap auto-compacts synchronously!
    db_bp = kallima.open(
        tmp_path / "bp_py",
        wal_count_threshold=0,
        wal_bytes_threshold=0,
        gc_grace_period_secs=0,
        max_delta_bytes_per_ns=10 * 1024,
        max_total_delta_bytes=0,
    )
    # One batch fits below the 75% soft threshold. Two batches exceed
    # 10 KiB on vector data alone, so the hard stall cannot race an
    # earlier background compaction.
    for r in range(8):
        batch = [
            {
                "id": f"bp_{r}_{j}",
                "text": f"backpressure doc {r} {j}",
                "vector": [0.1] * 216,
            }
            for j in range(6)
        ]
        db_bp.upsert("py_bp", batch)
        mb = db_bp.metrics()
        assert 5 * 1024 < mb["cache"]["delta_heap_bytes"] <= 10 * 1024 * 3 // 4
        assert mb["backpressure_stalls"] == r
        assert mb["compactions_completed"] == r

    assert db_bp.count("py_bp") == 48


def test_simd_ivf_and_lossless_rerank_python_sdk(tmp_path):
    import math
    import random

    rng = random.Random(20260404)
    dim = 128

    def _norm(v):
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v] if n > 0 else v

    centers = [_norm([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(8)]
    sigma = 0.65 / math.sqrt(dim)

    docs = []
    vec_map = {}
    for i in range(300):
        c = centers[i % len(centers)]
        v = _norm([c[d] + sigma * rng.gauss(0, 1) for d in range(dim)])
        doc_id = f"vec_{i:04d}"
        vec_map[doc_id] = v
        docs.append(
            {
                "id": doc_id,
                "text": f"clustered semantic document {i}",
                "vector": v,
                "attributes": {"bucket": i % 4},
            }
        )

    for engine in ("flat-sq8-v1", "ivf-sq8-v1"):
        db = kallima.open(
            tmp_path / f"rerank_{engine}",
            vector_engine=engine,
            wal_count_threshold=0,
            gc_grace_period_secs=0,
        )
        isa = db.metrics()["simd_isa"]
        assert isa in (
            "avx512+vpopcntdq+avx2+fma+f16c",
            "avx512+vpopcntdq+avx2+fma",
            "avx512+vpopcntdq",
            "avx2+fma+f16c",
            "avx2+fma",
            "neon",
            "scalar",
        )

        db.upsert("ns_vec", docs)
        db.compact("ns_vec")

        q = _norm([centers[0][d] + (0.75 / math.sqrt(dim)) * rng.gauss(0, 1) for d in range(dim)])
        resp_exact = db.query("ns_vec", vector=q, top_k=10, rerank_exact=True)
        resp_raw = db.query("ns_vec", vector=q, top_k=10, rerank_exact=False)
        assert len(resp_exact.results) == 10
        assert len(resp_raw.results) == 10

        # Exact lossless f32 cosine scores must match within 1e-4
        for hit in resp_exact.results:
            exact_cos = sum(a * b for a, b in zip(q, vec_map[hit.id]))
            assert abs(hit.vector_score - exact_cos) < 1e-4

        # Ground truth top-10 recall must be >= 0.9 with lossless rerank
        oracle = sorted(
            ((doc_id, sum(a * b for a, b in zip(q, v))) for doc_id, v in vec_map.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )[:10]
        oracle_ids = {doc_id for doc_id, _ in oracle}
        got_ids = {h.id for h in resp_exact.results}
        assert len(oracle_ids & got_ids) >= 9


def test_columnar_kcol_and_kseg_v2_range_cold_query_python_sdk(tmp_path):
    import duckdb
    import numpy as np

    store_dir = tmp_path / "kcol_store"
    rng = np.random.default_rng(20260501)
    n, dim = 400, 512
    vecs = rng.standard_normal((n, dim), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    cats = ["infra", "memory", "agent", "storage"]
    tags_pool = ["rust", "s3", "kcol", "simd", "vip"]

    writer = kallima.open(
        store_dir,
        cache_dir=tmp_path / "writer_cache",
        wal_count_threshold=0,
        gc_grace_period_secs=0,
    )
    writer.upsert_columns(
        "py_kcol",
        ids=[f"k_{i:04d}" for i in range(n)],
        texts=[f"python columnar kseg v2 doc #{i}" for i in range(n)],
        vectors=vecs,
        attributes=[
            {
                "category": cats[i % len(cats)],
                "priority": i % 40,
                "tags": [tags_pool[i % len(tags_pool)], tags_pool[(i + 2) % len(tags_pool)]],
            }
            for i in range(n)
        ],
    )
    rep = writer.compact("py_kcol")
    assert rep.performed
    seg_bytes = rep.segment_size_bytes
    assert seg_bytes > 500 * 1024

    # Open a brand-new cold client with empty local cache -> run count, aggregate, Polars & DuckDB SQL!
    cold = kallima.open(
        store_dir,
        cache_dir=tmp_path / "cold_cache",
        wal_count_threshold=0,
        gc_grace_period_secs=0,
    )
    assert cold.count("py_kcol", filter={"category": "infra", "priority": {"$gte": 20}}) == 50

    agg_cat = cold.aggregate("py_kcol", group_by=["category"])
    assert agg_cat.total_matched == n
    assert len(agg_cat.groups) == 4
    assert all(g["count"] == 100 for g in agg_cat.groups)

    agg_tags = cold.aggregate("py_kcol", group_by=["tags"], unwind_list=True)
    assert agg_tags.total_matched == n
    assert len(agg_tags.groups) == 5

    df = cold.to_polars(
        "py_kcol",
        filter={"tags": {"$contains": "vip"}},
        include_text=False,
        include_vectors=False,
        columns=["category", "priority"],
    )
    assert len(df) == 160
    assert "category" in df.columns and "priority" in df.columns

    rel = cold.scan_arrow("py_kcol", include_text=False, include_vectors=False)
    duck_rows = duckdb.sql("SELECT COUNT(*) FROM rel").fetchall()
    assert duck_rows[0][0] == n

    st = cold.metrics()["storage"]
    assert st["range_gets"] >= 2
    assert 1 <= st["peak_parallel_ranges"] <= st["range_gets"]
    assert st["bytes_downloaded"] < seg_bytes * 0.15


def test_live_oss_python_sdk_slices_1_to_5_if_env_present(tmp_path):
    """Live Aliyun OSS E2E for Python SDK: Polars + DuckDB + HTTP Range Cold + Patch + L0 LSM + Branch."""
    import os
    import time
    import duckdb
    import numpy as np

    bucket = os.environ.get("KALLIMA_OSS_BUCKET")
    region = os.environ.get("KALLIMA_OSS_REGION")
    if not bucket or not region or not os.environ.get("KALLIMA_OSS_ACCESS_KEY_ID"):
        pytest.skip("KALLIMA_OSS_* env vars not set; skipping live OSS Python Slices 1-5 E2E")

    uri = f"oss://{bucket}/py_sdk_slices_ci"
    tag = int(time.time() * 1000)
    ns = f"py_oss_s5_{tag}"
    branch_ns = f"py_oss_s5_br_{tag}"

    rng = np.random.default_rng(20260519)
    n, dim = 300, 512
    vecs = rng.standard_normal((n, dim), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    cats = ["infra", "memory", "agent"]
    tags_pool = ["rust", "oss", "kcol", "simd", "vip"]

    writer = kallima.open(
        uri,
        region=region,
        cache_dir=tmp_path / "oss_writer_cache",
        wal_count_threshold=0,
        gc_grace_period_secs=0,
    )
    try:
        writer.upsert_columns(
            ns,
            ids=[f"p_{i:04d}" for i in range(n)],
            texts=[f"live aliyun oss python kcol doc {i}" for i in range(n)],
            vectors=vecs,
            attributes=[
                {
                    "category": cats[i % len(cats)],
                    "priority": i % 30,
                    "tags": [tags_pool[i % len(tags_pool)], tags_pool[(i + 2) % len(tags_pool)]],
                }
                for i in range(n)
            ],
        )
        rep = writer.compact(ns)
        assert rep.performed
        seg_bytes = rep.segment_size_bytes
        assert seg_bytes > 500 * 1024

        # Cold Python client: count + aggregate + Polars + DuckDB SQL over live Aliyun OSS Range GETs!
        cold = kallima.open(
            uri,
            region=region,
            cache_dir=tmp_path / "oss_cold_cache",
            wal_count_threshold=0,
            gc_grace_period_secs=0,
        )
        assert cold.count(ns, filter={"category": "infra", "priority": {"$gte": 15}}) == 50
        agg = cold.aggregate(ns, group_by=["tags"], unwind_list=True)
        assert agg.total_matched == n and len(agg.groups) == 5

        df = cold.to_polars(
            ns,
            filter={"tags": {"$contains": "vip"}},
            include_text=False,
            include_vectors=False,
            columns=["category", "priority"],
        )
        assert len(df) == 120

        rel = cold.scan_arrow(ns, include_text=False, include_vectors=False)
        rows = duckdb.sql(
            "SELECT category, COUNT(*) AS cnt FROM rel GROUP BY category ORDER BY category"
        ).fetchall()
        assert rows == [("agent", 100), ("infra", 100), ("memory", 100)]

        st = cold.metrics()["storage"]
        assert st["range_gets"] >= 2
        assert st["bytes_downloaded"] < seg_bytes * 0.10, (
            f"Expected <10% OSS egress for Python cold analytics, got {st['bytes_downloaded']} / {seg_bytes}"
        )

        # Exact Stage-2 f32 rerank vector query on the same Hot handle (upgrades via Range GET of docs_vec.bin)
        q_resp = cold.query(ns, vector=vecs[42].tolist(), top_k=3, rerank_exact=True)
        assert q_resp[0].id == "p_0042"
        assert abs(q_resp[0].vector_score - 1.0) < 1e-4

        # Patch (vector-preserving) + L0 Tiered LSM + branch_namespace on live OSS
        writer.patch(ns, [{"id": "p_0042", "set_attributes": {"vip_patched": True}}])
        rep_l0 = writer.compact(ns)
        assert rep_l0.segments_after == 2 and rep_l0.merged_segments == 0
        assert rep_l0.updated_del_bitmaps == 1

        br = writer.branch_namespace(ns, branch_ns)
        assert br.copied_segment_count == 2
        assert writer.count(branch_ns, filter={"vip_patched": True}) == 1
    finally:
        try:
            writer.delete_namespace(ns)
        finally:
            writer.delete_namespace(branch_ns)


@pytest.fixture
def recorded_ivf_configs(monkeypatch):
    native = kallima._NativeEngine
    configs = []

    class RecordingEngine:
        @staticmethod
        def open_from_json(config, threads):
            configs.append(json.loads(config))
            return native.open_from_json(config, threads)

    monkeypatch.setattr(kallima, "_NativeEngine", RecordingEngine)
    return configs


def test_global_ivf_probes_require_explicit_boolean_opt_in(recorded_ivf_configs):
    with kallima.open(":memory:", low_dim_ivf_probe_multiplier=4):
        pass
    with kallima.open(":memory:", low_dim_ivf_probe_multiplier=4, global_ivf_probes=True):
        pass
    with kallima.open(":memory:", global_ivf_probes=True):
        pass
    default, enabled, ordinary = recorded_ivf_configs
    assert default["global_ivf_probes"] is False
    assert enabled["global_ivf_probes"] is True
    assert enabled["low_dim_ivf_probe_multiplier"] == 4
    assert enabled["adaptive_ivf_probes"] is False
    assert ordinary["global_ivf_probes"] is True
    assert ordinary["low_dim_ivf_probe_multiplier"] == 1
    for invalid in (0, 1, 1.0, "false", "true", None):
        with pytest.raises(ValueError, match="global_ivf_probes"):
            kallima.open(":memory:", global_ivf_probes=invalid)
    assert len(recorded_ivf_configs) == 3


def test_adaptive_ivf_probes_are_independent_of_range_scheduling(recorded_ivf_configs):
    configs = recorded_ivf_configs
    with kallima.open(":memory:", adaptive_ranges=True):
        pass
    with kallima.open(":memory:", adaptive_ivf_probes=True):
        pass
    with kallima.open(
        ":memory:",
        lazy_vector_concurrency=4,
        low_dim_ivf_probe_multiplier=8,
        max_parallel_ranges=2,
        s3_head_page_keys=256,
        s3_compact_head=True,
        s3_coalesce_ranges=True,
        cluster_ivf_partitions=True,
        shared_ivf_rerank=True,
        reuse_ivf_window=True,
    ):
        pass
    assert [c["low_dim_ivf_probe_multiplier"] for c in configs] == [1, 1, 8]
    for invalid in (-1, 0, 9, True, 2.0, "2"):
        with pytest.raises(ValueError, match="low_dim_ivf_probe_multiplier"):
            kallima.open(":memory:", low_dim_ivf_probe_multiplier=invalid)
    assert [c["lazy_vector_concurrency"] for c in configs] == [1, 1, 4]
    assert configs[-1]["io"]["max_parallel_ranges"] == 2
    assert [c["cluster_ivf_partitions"] for c in configs] == [False, False, True]
    assert [c["io"]["s3_coalesce_ranges"] for c in configs] == [False, False, True]
    assert [c["reuse_ivf_window"] for c in configs] == [False, False, True]
    assert [c["io"]["s3_compact_head"] for c in configs] == [False, False, True]
    assert [c["io"]["s3_head_page_keys"] for c in configs] == [128, 128, 256]
    assert [(c["adaptive_ivf_probes"], c["io"]["adaptive_ranges"]) for c in configs] == [
        (False, True),
        (True, False),
        (False, False),
    ]
    for invalid in (0, 3, 8, True, 2.5):
        with pytest.raises(ValueError, match="lazy_vector_concurrency"):
            kallima.open(":memory:", lazy_vector_concurrency=invalid)


def test_s3_head_page_keys_bounds():
    for size in (1, 1000):
        with kallima.open(":memory:", s3_head_page_keys=size):
            pass
    for invalid in (-1, 0, 1001, True, 128.0):
        with pytest.raises(ValueError, match="s3_head_page_keys"):
            kallima.open(":memory:", s3_head_page_keys=invalid)


def test_slice6_scheduler_knobs_close_and_context_manager_python_sdk(tmp_path):
    with kallima.open(
        str(tmp_path / "db"),
        auto_compact=True,
        auto_orphan_sweep=True,
        tick_interval_ms=100,
        max_parallel_ranges=2,
        adaptive_ranges=True,
        docs_range_overfetch_bytes=0,
        io_max_retries=1,
    ) as db:
        db.upsert("ns", [{"id": "a", "text": "hello scheduler", "vector": [0.1, 0.2, 0.3, 0.4]}])
        m = db.metrics()
        for key in ("auto_compactions_triggered", "auto_orphan_sweeps", "io_retries"):
            assert key in m
        assert "retries" in m["storage"] and "bg_io_ops" in m["storage"]
        assert not db.closed
    assert db.closed
    db.close()  # idempotent
    with pytest.raises(Exception):
        db.upsert("ns", [{"id": "b", "text": "late", "vector": [0.1, 0.2, 0.3, 0.4]}])
    with pytest.raises(ValueError):
        kallima.open(":memory:", docs_range_overfetch_bytes=-1)


def test_slice7_advanced_fulltext_snippets_and_filters_python_sdk(tmp_path):
    with kallima.open(str(tmp_path / "s7_db")) as db:
        db.upsert(
            "s7",
            [
                {
                    "id": "d1",
                    "text": "Kallima is a serverless object storage engine for AI agents.",
                    "attributes": {
                        "title": "Architecture Guide",
                        "category": "infra-storage",
                        "code": "ERR-4041",
                        "tags": ["rust-core", "oss"],
                    },
                },
                {
                    "id": "d2",
                    "text": "General background note on caching and latency.",
                    "attributes": {
                        "title": "Kallima Vector Engine Deep Dive",
                        "category": "guide-perf",
                        "tags": ["vector"],
                    },
                },
                {
                    "id": "d3",
                    "text": "枯叶蝶是高性能分布式存储引擎，支持对象存储冷热分离。",
                    "attributes": {
                        "title": "中文检索设计",
                        "category": "infra-zh",
                        "code": "ZH-2026",
                        "tags": ["中文检索"],
                    },
                },
            ],
        )

        for stage in ("delta", "compacted"):
            if stage == "compacted":
                db.compact("s7", force_full=True)

            # Phrase mode
            ph = db.query("s7", text="object storage", fulltext_mode="phrase", phrase_slop=0)
            assert [r.id for r in ph] == ["d1"], stage

            # Fuzzy typo recovery ("kalima" -> "kallima")
            fz = db.query("s7", text="kalima", fulltext_mode="fuzzy", fuzzy_distance=1)
            assert "d1" in [r.id for r in fz], stage

            # Multi-field boost + snippets
            bs = db.query(
                "s7",
                text="vector engine",
                field_boosts={"title": 5.0},
                include_snippets=True,
                snippet_max_chars=100,
            )
            assert bs[0].id == "d2", stage
            assert bs[0].snippet is not None and "<em>Vector</em>" in bs[0].snippet

            # Chinese snippet merge
            zh = db.query("s7", text="分布式存储引擎", include_snippets=True)
            assert zh[0].id == "d3"
            assert zh[0].snippet is not None and "<em>分布式存储引擎</em>" in zh[0].snippet

            # Extended Filter DSL: $exists, $is_null, $prefix, $regex
            assert db.count("s7", filter={"code": {"$exists": True}}) == 2
            assert db.count("s7", filter={"code": {"$exists": False}}) == 1
            assert db.count("s7", filter={"code": {"$is_null": True}}) == 1
            assert db.count("s7", filter={"category": {"$prefix": "infra-"}}) == 2
            assert db.count("s7", filter={"tags": {"$prefix": "rust-"}}) == 1
            assert db.count("s7", filter={"code": {"$regex": r"^ERR-\d{4}$"}}) == 1

            # Invalid regex raises ValueError
            with pytest.raises(ValueError):
                db.count("s7", filter={"code": {"$regex": "[bad"}})


def test_slice8_quotas_usage_fsck_and_prometheus_python_sdk(tmp_path):
    with kallima.open(str(tmp_path / "s8_db")) as db:
        ep = db.set_quota("tenant_py", max_docs=2)
        assert ep == 0
        q = db.get_quota("tenant_py")
        assert q is not None and q["max_docs"] == 2

        db.upsert(
            "tenant_py",
            [
                {"id": "d1", "text": "alpha governance", "vector": [1.0, 0.0, 0.0, 0.0]},
                {"id": "d2", "text": "beta governance", "vector": [0.0, 1.0, 0.0, 0.0]},
            ],
        )
        with pytest.raises(kallima.QuotaExceededError):
            db.upsert(
                "tenant_py",
                [{"id": "d3", "text": "overflow", "vector": [0.0, 0.0, 1.0, 0.0]}],
            )

        db.compact("tenant_py", force_full=True)
        res = db.query("tenant_py", text="alpha")
        assert len(res) == 1

        usage = db.namespace_usage("tenant_py")
        assert usage is not None
        assert usage["write_ops"] >= 2
        assert usage["read_queries"] >= 1
        assert len(db.all_active_usage()) >= 1

        fsck = db.verify_namespace("tenant_py")
        assert fsck["healthy"] is True
        assert fsck["checked_segments"] == 1
        assert fsck["issues"] == []

        prom = db.prometheus_metrics()
        assert "# HELP kallima_quota_rejections_total" in prom
        assert "kallima_quota_rejections_total 1" in prom


def test_slice9_time_travel_restore_occ_and_schema_python_sdk(tmp_path):
    with kallima.open(str(tmp_path / "s9_db"), gc_grace_period_secs=0, wal_count_threshold=0) as db:
        db.upsert(
            "tt",
            [
                {
                    "id": "d1",
                    "text": "initial baseline architecture",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"score": 5, "owner": "alice"},
                },
                {
                    "id": "d2",
                    "text": "secondary storage node",
                    "vector": [0.0, 1.0, 0.0, 0.0],
                    "attributes": {"score": 3, "owner": "bob"},
                },
            ],
        )
        c1 = db.compact("tt", force_full=True)
        pin = db.pin_snapshot("tt", "v1")
        assert pin["name"] == "v1"
        assert pin["epoch"] == c1.new_epoch

        # Mutate & compact_full (aggressive gc_grace_period_secs=0 must NOT delete pinned v1!)
        db.delete("tt", ["d1"])
        db.upsert(
            "tt",
            [
                {
                    "id": "d3",
                    "text": "mutated v2 memory",
                    "vector": [0.0, 0.0, 1.0, 0.0],
                    "attributes": {"score": 9, "owner": "carol"},
                }
            ],
        )
        db.compact("tt", force_full=True)
        assert db.count("tt") == 2
        assert db.count("tt", as_of="v1") == 2

        q_v1 = db.query("tt", text="baseline architecture", as_of="v1")
        assert len(q_v1) == 1 and q_v1[0].id == "d1"

        snaps = db.list_snapshots("tt")
        assert any(s["epoch"] == pin["epoch"] and "v1" in s["pinned_names"] for s in snaps)

        # Zero-rebuild restore back to "v1"
        restored = db.restore("tt", "v1")
        assert restored["live_docs"] == 2
        assert db.count("tt") == 2
        got_d1 = db.get("tt", ["d1"])
        assert len(got_d1) == 1 and got_d1[0].id == "d1"

        # Conditional OCC patch: matching updated_at_ms succeeds; stale timestamp raises PreconditionFailedError
        ts = got_d1[0].updated_at_ms
        db.patch("tt", [{"id": "d1", "set": {"owner": "alice_v2"}}], if_updated_at_ms=ts)
        with pytest.raises(kallima.PreconditionFailedError):
            db.patch("tt", [{"id": "d1", "set": {"owner": "stale_loser"}}], if_updated_at_ms=ts)
        assert db.get("tt", ["d1"])[0].attributes["owner"] == "alice_v2"

        # Optional Strict Schema + zero-rewrite default value projection + I64->F64 widening
        db.set_schema(
            "tt",
            {
                "mode": "strict",
                "fields": {
                    "owner": {"type": "string", "nullable": False, "default": "unknown"},
                    "score": {"type": "f64", "nullable": False, "default": 1.0},
                    "tier": {"type": "string", "nullable": True, "default": "silver"},
                },
            },
        )
        schema = db.get_schema("tt")
        assert schema is not None and schema["mode"] == "strict"

        # Legacy segment doc receives default_value & widening with 0 rewrite
        d2_doc = db.get("tt", ["d2"])[0]
        assert d2_doc.attributes["tier"] == "silver"
        assert isinstance(d2_doc.attributes["score"], float) and d2_doc.attributes["score"] == 3.0

        # Unknown field or wrong type rejected with ValueError
        with pytest.raises(ValueError):
            db.upsert("tt", [{"id": "bad", "text": "x", "attributes": {"unknown": 1}}])
        with pytest.raises(ValueError):
            db.upsert("tt", [{"id": "bad2", "text": "x", "attributes": {"score": "not_float"}}])

        # Safe I64 -> F64 widening accepted on write
        db.upsert(
            "tt",
            [{"id": "d4", "text": "strict ok", "vector": [0.0, 0.0, 0.0, 1.0], "attributes": {"owner": "dan", "score": 7}}],
        )
        d4_doc = db.get("tt", ["d4"])[0]
        assert isinstance(d4_doc.attributes["score"], float) and d4_doc.attributes["score"] == 7.0
        assert d4_doc.attributes["tier"] == "silver"

        # Unpin & GC cleanly
        assert db.unpin_snapshot("tt", "v1") is True
        db.compact("tt")
        assert db.verify_namespace("tt")["healthy"] is True


def test_slice10_ivf_rabitq_and_partition_range_python_sdk(tmp_path):
    """End-to-end Slice 10 Python SDK test: ivf-rabitq-v1 + partition-level Range cold search."""
    import numpy as np

    rng = np.random.default_rng(20261010)
    n_docs = 600
    dim = 512
    centers = rng.normal(size=(12, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vecs = np.zeros((n_docs, dim), dtype=np.float32)
    for i in range(n_docs):
        v = centers[i % 12] + (0.65 / np.sqrt(dim)) * rng.normal(size=dim).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs[i] = v

    store = tmp_path / "store"
    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_w"),
        vector_engine="ivf-rabitq-v1",
        gc_grace_period_secs=0,
    ) as db_w:
        db_w.upsert(
            "rabitq_py",
            [
                {
                    "id": f"d_{i:04d}",
                    "text": f"rabitq python doc {i}",
                    "vector": vecs[i].tolist(),
                    "attributes": {"cluster": i % 12},
                }
                for i in range(n_docs)
            ],
        )
        rep = db_w.compact("rabitq_py", force_full=True)
        seg_size = rep.segment_size_bytes
        assert seg_size > 1_000_000

    q = vecs[17].copy()
    exact_scores = vecs @ q
    top_exact = np.argsort(-exact_scores)[:10]
    gt_ids = {f"d_{int(idx):04d}" for idx in top_exact}

    # Fresh cold client: partition-level Range + random-row docs_vec.bin rerank
    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_cold"),
        vector_engine="ivf-rabitq-v1",
        gc_grace_period_secs=0,
    ) as db_c:
        res = db_c.query("rabitq_py", vector=q.tolist(), top_k=10, rerank_exact=True)
        assert len(res) == 10
        assert res[0].id == "d_0017"
        assert abs(res[0].vector_score - 1.0) < 1e-5
        hit_ids = {h.id for h in res}
        assert len(hit_ids & gt_ids) >= 9
        dl = db_c.metrics()["storage"]["bytes_downloaded"]
        assert dl < seg_size * 0.45, f"expected cold Range savings, got {dl} / {seg_size}"
        assert db_c.verify_namespace("rabitq_py")["healthy"] is True


def test_slice11_runtime_memory_profile_and_heatmap_python_sdk(tmp_path):
    """End-to-end Slice 11 Python SDK test: Query/Fetch profile, unified memory pools,
    isolated executor pools, block cache stats, slow query ring, heatmaps (JSON/ASCII/HTML),
    and Prometheus histogram buckets."""
    store = tmp_path / "store_s11"
    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_s11"),
        vector_engine="ivf-rabitq-v1",
        memory_budget_bytes=128 * 1024 * 1024,
        block_cache_bytes=16 * 1024 * 1024,
        slow_query_threshold_ms=0,
        gc_grace_period_secs=0,
    ) as db:
        docs = [
            {
                "id": f"s11_{i:03d}",
                "text": f"kernel runtime heatmap observability memory pool doc {i}",
                "vector": [1.0 if j == (i % 16) else 0.05 for j in range(16)],
                "attributes": {"tier": "hot" if i % 2 == 0 else "cold", "rank": i},
            }
            for i in range(48)
        ]
        db.upsert("obs_ns", docs)
        db.compact("obs_ns", force_full=True)

        # Query with profile=True (ES-style Query Phase vs Fetch Phase breakdown)
        qvec = [1.0 if j == 0 else 0.05 for j in range(16)]
        resp = db.query(
            "obs_ns",
            text="heatmap memory pool",
            vector=qvec,
            top_k=5,
            include_snippets=True,
            profile=True,
            timeout_ms=5000,
        )
        assert len(resp) == 5
        prof = resp.profile
        assert prof is not None
        assert prof["namespace"] == "obs_ns"
        assert isinstance(prof["trace_id"], str) and len(prof["trace_id"]) >= 16
        assert prof["result_count"] == 5
        assert prof["total_us"] >= (
            prof["prepare_phase_us"] + prof["query_phase_us"] + prof["fetch_phase_us"]
        )
        for key in (
            "manifest_us",
            "wal_replay_us",
            "filter_us",
            "bm25_us",
            "vec_coarse_us",
            "vec_part_io_us",
            "vec_fastscan_us",
            "rrf_decay_us",
            "rerank_io_us",
            "rerank_cpu_us",
            "doc_hydrate_us",
            "snippet_us",
            "io_queue_wait_us",
            "cpu_queue_wait_us",
        ):
            assert key in prof

        # Query without profile=True keeps profile as None
        resp_plain = db.query("obs_ns", text="heatmap", top_k=3)
        assert resp_plain.profile is None

        # Unified MemoryManager stats (5 pools + budget)
        mem = db.memory_stats()
        assert mem["budget_bytes"] == 128 * 1024 * 1024
        assert len(mem["pools"]) == 5
        pool_names = {p["pool"] for p in mem["pools"]}
        assert pool_names == {
            "delta_overlay",
            "hot_readers",
            "block_and_partition_cache",
            "compaction_spill",
            "inflight_io",
        }

        # Isolated Query/Background CPU executor stats
        ex = db.executor_stats()
        assert ex["query_threads"] >= 1
        assert ex["bg_threads"] >= 1
        assert ex["query_completed"] >= 2
        assert ex["bg_completed"] >= 1

        # Scan-resistant SegmentedBlockCache stats
        bc = db.block_cache_stats()
        assert bc["capacity_bytes"] == 16 * 1024 * 1024

        # Slow query ring (threshold = 0 ms records all executed queries)
        slow = db.slow_queries()
        assert len(slow) >= 2
        assert any(s["namespace"] == "obs_ns" for s in slow)

        # Rolling Latency Heatmaps: 9 standard series + JSON / ASCII / HTML export
        series = db.heatmap_metrics()
        for expected in (
            "query_e2e_hot",
            "query_e2e_warm",
            "query_e2e_cold",
            "query_phase",
            "fetch_phase",
            "storage_fg",
            "storage_bg",
            "io_queue_wait",
            "cpu_queue_wait",
        ):
            assert expected in series

        hm_json = db.latency_heatmap("query_e2e_hot", format="json")
        assert isinstance(hm_json, dict)
        assert hm_json["metric"] == "query_e2e_hot"
        assert hm_json["total_count"] >= 1
        assert len(hm_json["bounds_us"]) == 64

        hm_ascii = db.latency_heatmap("query_e2e_hot", format="ascii")
        assert isinstance(hm_ascii, str)
        assert "query_e2e_hot" in hm_ascii and "p99=" in hm_ascii

        hm_html = db.latency_heatmap("query_e2e_hot", format="html")
        assert isinstance(hm_html, str)
        assert "<!doctype html>" in hm_html.lower() and "<canvas" in hm_html

        with pytest.raises(ValueError):
            db.latency_heatmap("does_not_exist", format="json")

        # Prometheus text includes unified memory pool gauges and monotonic histogram buckets
        prom = db.prometheus_metrics()
        assert "kallima_memory_budget_bytes" in prom
        assert 'kallima_memory_pool_bytes{pool="hot_readers"}' in prom
        assert 'kallima_query_e2e_us_bucket{tier="hot"' in prom
        assert 'le="+Inf"' in prom

        # Error classes are exported on kallima top-level module
        assert issubclass(kallima.ResourceExhaustedError, RuntimeError)
        assert issubclass(kallima.DeadlineExceededError, RuntimeError)


def test_slice12_memory_uri_sort_metrics_snapshot_and_error_codes_python_sdk():
    """End-to-end Slice 12 Python SDK test: kallima.open(':memory:'), scan(order_by=..., snapshot=...),
    aggregate(metrics=[Count/Sum/Avg/Min/Max]), and structured KLM-xxxx + 'Did you mean?' errors."""
    with kallima.open(":memory:") as db:
        db.upsert(
            "analytics",
            [
                {"id": "a1", "text": "one", "attributes": {"grp": "eng", "amount": 10, "score": 5.0}},
                {"id": "a2", "text": "two", "attributes": {"grp": "eng", "amount": 30, "score": 5.0}},
                {"id": "a3", "text": "three", "attributes": {"grp": "eng"}},  # NULL amount & score
                {"id": "a4", "text": "four", "attributes": {"grp": "ops", "amount": 12.5, "score": 99.0}},
                {"id": "a5", "text": "five", "attributes": {"grp": "ops", "amount": 7.5, "score": 20.0}},
            ],
        )
        db.compact("analytics")

        # 1. ORDER BY descending + NULLS LAST + deterministic doc_id tie-break (a1 before a2)
        sorted_scan = db.scan("analytics", order_by=[("score", "desc")])
        assert [d.id for d in sorted_scan.documents] == ["a4", "a5", "a1", "a2", "a3"]
        assert sorted_scan.snapshot is not None

        # 2. Consistent multi-page ReadSnapshot pagination across concurrent writes & compaction!
        p1 = db.scan("analytics", limit=2)
        snap = p1.snapshot
        assert snap is not None and p1.next_cursor is not None
        # Concurrent write + delete + compaction while paginating
        db.upsert("analytics", [{"id": "a6", "text": "concurrent", "attributes": {"grp": "new", "amount": 999}}])
        db.delete("analytics", ["a4"])
        db.compact("analytics")

        seen = [d.id for d in p1.documents]
        cur = p1.next_cursor
        while cur is not None:
            pg = db.scan("analytics", after_id=cur, limit=2, snapshot=snap)
            seen.extend(d.id for d in pg.documents)
            cur = pg.next_cursor
        assert seen == ["a1", "a2", "a3", "a4", "a5"]

        # 3. SQL SUM / AVG / MIN / MAX / COUNT metrics via aggregate()
        agg = db.aggregate(
            "analytics",
            group_by="grp",
            metrics=[
                {"op": "count"},
                {"op": "sum", "field": "amount"},
                {"op": "avg", "field": "amount"},
                {"op": "min", "field": "amount"},
                {"op": "max", "field": "amount"},
            ],
        )
        by_grp = {g["key"]["grp"]: g for g in agg.groups}
        assert by_grp["eng"]["count"] == 3
        assert by_grp["eng"]["metrics"]["sum_amount"] == 40
        assert by_grp["eng"]["metrics"]["avg_amount"] == 20.0
        assert by_grp["eng"]["metrics"]["min_amount"] == 10
        assert by_grp["eng"]["metrics"]["max_amount"] == 30
        assert by_grp["ops"]["metrics"]["sum_amount"] == 7.5
        assert by_grp["new"]["metrics"]["sum_amount"] == 999

        # 4. Structured KLM-xxxx error code + DuckDB-style 'Did you mean?' on typo!
        db.pin_snapshot("analytics", "prod_v1")
        with pytest.raises(ValueError) as exc_info:
            db.query("analytics", text="one", as_of="prdo_v1")
        msg = str(exc_info.value)
        assert "KLM-1001" in msg
        assert "Did you mean 'prod_v1'?" in msg


def test_slice13_guardrails_circuit_breakers_and_sys_tables_arrow_duckdb_python_sdk():
    """End-to-end Slice 13 Python SDK test: ES-style CircuitBreakerTrippedError, per-query
    guardrail overrides, all 6 __sys_* virtual tables, and zero-copy Arrow/Polars/DuckDB SQL."""
    import duckdb

    assert issubclass(kallima.CircuitBreakerTrippedError, RuntimeError)

    with kallima.open(
        ":memory:",
        slow_query_threshold_ms=0,
        guardrails={
            "max_top_k": 8,
            "max_expanded_terms": 4,
            "max_regex_dfa_bytes": 2048,
            "max_multi_query_fanout": 3,
        },
    ) as db:
        docs = [
            {
                "id": f"d{i:02d}",
                "text": f"prefix{i:02d} k{chr(ord('a') + i)}zz shared_token",
                "vector": [1.0, float(i) * 0.05, 0.0, 0.0],
                "attributes": {"category": f"cat_{i % 4}", "score": i * 10},
            }
            for i in range(12)
        ]
        db.upsert("ns_hot", docs)

        # 1. Pre-allocation circuit breakers
        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_topk:
            db.query("ns_hot", text="shared_token", top_k=20)
        assert "KLM-3010" in str(e_topk.value)
        assert "max_top_k" in str(e_topk.value)

        # Per-request guardrail override loosens max_top_k
        relaxed = db.query(
            "ns_hot",
            text="shared_token",
            top_k=12,
            guardrails={"max_top_k": 16},
        )
        assert len(relaxed) == 12

        # Regex DFA size breaker vs syntax error
        huge_regex = "(a|b|c|d){200}(e|f|g|h){200}"
        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_rx:
            db.query(
                "ns_hot",
                text="shared_token",
                top_k=5,
                filter={"category": {"$regex": huge_regex}},
            )
        assert "KLM-3010" in str(e_rx.value)
        assert "regex_dfa_size" in str(e_rx.value)
        with pytest.raises(ValueError):
            db.query(
                "ns_hot",
                text="shared_token",
                top_k=5,
                filter={"category": {"$regex": "[bad"}},
            )

        # Expanded terms breaker (Prefix on delta AND compacted segment)
        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_exp_delta:
            db.query("ns_hot", text="prefix", fulltext_mode="prefix", top_k=5)
        assert "KLM-3010" in str(e_exp_delta.value)

        db.compact("ns_hot", force_full=True)
        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_exp_seg:
            db.query("ns_hot", text="prefix", fulltext_mode="prefix", top_k=5)
        assert "KLM-3010" in str(e_exp_seg.value)

        # Fanout breaker + override
        db.check_multi_query_fanout(3)
        with pytest.raises(kallima.CircuitBreakerTrippedError):
            db.check_multi_query_fanout(10)
        db.check_multi_query_fanout(10, guardrails={"max_multi_query_fanout": 16})

        # Cooperative guardrails on scan & aggregate (max_rows_to_read & max_result_rows)
        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_rows:
            db.scan("ns_hot", limit=12, guardrails={"max_rows_to_read": 5})
        assert "max_rows_to_read" in str(e_rows.value)

        with pytest.raises(kallima.CircuitBreakerTrippedError) as e_res:
            db.aggregate(
                "ns_hot",
                group_by="category",
                guardrails={"max_result_rows": 2},
            )
        assert "max_result_rows" in str(e_res.value)

        cb_stats = db.circuit_breaker_stats()
        assert cb_stats["top_k_trips"] == 1
        assert cb_stats["regex_dfa_trips"] == 1
        assert cb_stats["expanded_terms_trips"] == 2
        assert cb_stats["fanout_trips"] == 1
        assert cb_stats["rows_read_trips"] == 1
        assert cb_stats["result_rows_trips"] == 1
        assert cb_stats["trips_total"] >= 7

        # 2. Populate a second namespace + quota + query so all 6 __sys_* tables have rich rows
        db.set_quota("ns_hot", max_docs=500, max_qps=200)
        db.upsert("ns_second", [{"id": "s1", "text": "second namespace", "vector": [0.0, 1.0, 0.0, 0.0]}])
        db.compact("ns_second", force_full=True)
        db.query("ns_hot", text="shared_token", vector=[1.0, 0.0, 0.0, 0.0], top_k=5, profile=True)

        assert db.sys_tables() == [
            "__sys_namespaces",
            "__sys_segments",
            "__sys_memory_pools",
            "__sys_slow_queries",
            "__sys_usage",
            "__sys_heatmap",
        ]

        # Query __sys_namespaces with filter + order_by + columns + zero-copy Arrow/Polars/DuckDB!
        ns_tbl = db.sys_table(
            "__sys_namespaces",
            order_by=[("namespace", "asc")],
            columns=["namespace", "state", "live_docs"],
        )
        assert isinstance(ns_tbl, kallima.TableBatch)
        assert len(ns_tbl) == 2
        assert ns_tbl.columns == ["namespace", "state", "live_docs"]
        ns_dicts = ns_tbl.to_dicts()
        assert [r["namespace"] for r in ns_dicts] == ["ns_hot", "ns_second"]
        assert ns_dicts[0]["live_docs"] == 12

        # Direct DuckDB SQL over TableBatch via __arrow_c_stream__!
        duck_ns = duckdb.sql(
            "SELECT namespace, live_docs FROM ns_tbl WHERE live_docs > 5 ORDER BY live_docs DESC"
        ).fetchall()
        assert duck_ns == [("ns_hot", 12)]

        # Polars & PyArrow export directly from TableBatch & db.to_polars("__sys_*")
        seg_tbl = db.sys_table("__sys_segments", filter={"namespace": "ns_hot"})
        pa_seg = seg_tbl.to_arrow()
        assert pa_seg.num_rows == 1
        assert pa_seg.column("kcol_edition").to_pylist() == [1]
        assert pa_seg.column("fulltext_engine").to_pylist() == ["tantivy-split-v1"]

        pl_pools = db.to_polars("__sys_memory_pools")
        assert len(pl_pools) >= 4
        assert "pool" in pl_pools.columns and "current_bytes" in pl_pools.columns

        sq_tbl = db.sys_table("__sys_slow_queries", order_by=[("total_us", "desc")], limit=5)
        assert sq_tbl.num_rows >= 1
        assert "prepare_phase_us" in sq_tbl.columns
        assert "query_phase_us" in sq_tbl.columns and "fetch_phase_us" in sq_tbl.columns

        usage_tbl = db.sys_table("__sys_usage", filter={"namespace": "ns_hot"})
        assert usage_tbl.num_rows == 1
        usage_duck = duckdb.sql(
            "SELECT namespace, quota_max_docs, read_queries FROM usage_tbl"
        ).fetchall()
        assert usage_duck[0][0] == "ns_hot"
        assert usage_duck[0][1] == 500
        assert usage_duck[0][2] >= 1

        hm_tbl = db.sys_table("__sys_heatmap")
        assert hm_tbl.num_rows >= 1
        hm_summary = duckdb.sql(
            "SELECT metric, SUM(count) AS samples FROM hm_tbl GROUP BY metric"
        ).fetchall()
        assert len(hm_summary) >= 1 and hm_summary[0][1] >= 1

        # Transparent scan & aggregate on __sys_*
        agg_ns = db.aggregate(
            "__sys_namespaces",
            group_by="state",
            metrics=[{"op": "count"}, {"op": "sum", "field": "live_docs"}],
        )
        assert agg_ns.total_matched == 2

        # Typo suggestion + read-only rejection
        with pytest.raises(ValueError) as e_typo:
            db.sys_table("__sys_mem_pools")
        assert "KLM-1001" in str(e_typo.value)
        assert "Did you mean '__sys_memory_pools'?" in str(e_typo.value)

        with pytest.raises(ValueError) as e_ro:
            db.upsert("__sys_namespaces", [{"id": "x", "text": "nope"}])
        assert "read-only system virtual table" in str(e_ro.value)

        with pytest.raises(ValueError):
            db.delete("__sys_segments", ["x"])
        with pytest.raises(ValueError):
            db.delete_namespace("__sys_usage")


def test_slice14_stats_planner_and_explain_python_sdk(tmp_path):
    import asyncio
    import math

    db = kallima.open(
        tmp_path / "slice14_py",
        vector_engine="ivf-rabitq-v1",
        wal_count_threshold=0,
        gc_grace_period_secs=0,
    )
    dim = 16

    def _vec(i: int) -> list[float]:
        v = [0.0] * dim
        v[i % dim] = 1.0
        v[(i * 5 + 1) % dim] += 0.5
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    docs = []
    for i in range(600):
        tier = "rare_gem" if i < 4 else ("mid" if i < 80 else "common")
        docs.append(
            {
                "id": f"p_{i:04d}",
                "text": f"python planner doc {i} in {tier}",
                "vector": _vec(i),
                "attributes": {
                    "tier": tier,
                    "rank": i,
                    "uid": f"u_{i:04d}",
                },
            }
        )
    db.upsert("py_plan", docs)
    db.compact("py_plan", force_full=True)

    # Warm namespace so Hot table_stats & explain(analyze=False) do 0 remote storage GETs.
    db.query("py_plan", vector=_vec(0), top_k=5)
    m_before = db.metrics()

    stats = db.table_stats("py_plan")
    assert stats["total_rows"] == 600
    assert stats["segment_count"] == 1
    assert stats["stats_source"] == "hot_kcol_footer"
    assert "tier" in stats["columns"]
    assert "uid" in stats["columns"]

    # Low selectivity (~0.67%) -> scalar_index_direct_row_range
    exp_low = db.explain(
        "py_plan",
        vector=_vec(1),
        top_k=5,
        filter={"tier": "rare_gem"},
        analyze=False,
    )
    assert exp_low["analyze"] is False
    assert exp_low["table_rows"] == 600
    assert exp_low["chosen_vector_strategy"] == "scalar_index_direct_row_range"
    assert exp_low.get("actual_rows") is None
    assert exp_low.get("profile") is None
    assert "ScalarIndexDirectRowRange" in exp_low["physical_plan_text"]

    # High selectivity (~86%) -> vector_fast_scan_late_materialized_post_filter
    exp_high = db.explain(
        "py_plan",
        vector=_vec(100),
        top_k=10,
        filter={"tier": "common"},
        analyze=False,
    )
    assert exp_high["chosen_vector_strategy"] == "vector_fast_scan_late_materialized_post_filter"
    assert exp_high["estimated_selectivity"] > 0.80

    # Zero storage IO for Hot explain(analyze=False) + table_stats
    m_after = db.metrics()
    assert m_after["storage"]["gets"] == m_before["storage"]["gets"]
    assert m_after["storage"]["range_gets"] == m_before["storage"]["range_gets"]

    # EXPLAIN ANALYZE executes query with profile & renders Execution Summary + act_rows
    exp_ana = db.explain(
        "py_plan",
        text="rare_gem",
        vector=_vec(1),
        top_k=4,
        filter={"tier": "rare_gem"},
        analyze=True,
    )
    assert exp_ana["analyze"] is True
    assert exp_ana["actual_rows"] == 4
    assert exp_ana["profile"] is not None
    assert "act_rows=" in exp_ana["physical_plan_text"]
    assert "Execution Summary:" in exp_ana["physical_plan_text"]

    # Async wrappers `aexplain` and `atable_stats`
    async def _run_async():
        st = await db.atable_stats("py_plan")
        ex = await db.aexplain(
            "py_plan",
            vector=_vec(1),
            top_k=5,
            filter={"tier": "rare_gem"},
            analyze=False,
        )
        return st, ex

    a_stats, a_exp = asyncio.run(_run_async())
    assert a_stats["total_rows"] == 600
    assert a_exp["physical_plan_text"] == exp_low["physical_plan_text"]


def test_slice15_column_id_and_schema_evolution_python_sdk(tmp_path):
    """End-to-end Slice 15 Python SDK test: immutable ColumnId catalog, online RENAME COLUMN,
    online DROP + ADD same column name with different type (zero bleed-through), Time Travel,
    cold reopen, and async DDL wrappers."""
    import asyncio

    store = tmp_path / "store_s15"
    with kallima.open(str(store), cache_dir=str(tmp_path / "cache_a"), gc_grace_period_secs=600) as db:
        db.upsert(
            "evo_py",
            [
                {
                    "id": "d1",
                    "text": "schema evolution immutable column id",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"score": 100, "owner": "alice"},
                },
                {
                    "id": "d2",
                    "text": "zero rewrite online ddl",
                    "vector": [0.0, 1.0, 0.0, 0.0],
                    "attributes": {"score": 200, "owner": "bob"},
                },
            ],
        )
        db.compact("evo_py", force_full=True)
        db.pin_snapshot("evo_py", "v1_base")

        cat1 = db.column_catalog("evo_py")
        score_id = cat1["columns"]["score"]["id"]
        owner_id = cat1["columns"]["owner"]["id"]
        assert score_id >= 1 and owner_id >= 1 and score_id != owner_id

        # 1. Online RENAME: owner -> author (zero rewrite, same ColumnId!)
        ep_ren = db.rename_column("evo_py", "owner", "author")
        assert ep_ren >= 2
        cat2 = db.column_catalog("evo_py")
        assert "owner" not in cat2["columns"]
        assert cat2["columns"]["author"]["id"] == owner_id
        assert db.count("evo_py", filter={"author": "alice"}) == 1
        assert db.count("evo_py", filter={"owner": "alice"}) == 0

        # 2. Online DROP score (I64) + ADD score (string, default="pending") -> zero bleed-through!
        db.drop_column("evo_py", "score")
        db.add_column("evo_py", "score", "string", default_value="pending")
        cat3 = db.column_catalog("evo_py")
        new_score_id = cat3["columns"]["score"]["id"]
        assert new_score_id > score_id
        assert str(score_id) in cat3["dropped_columns"]

        db.upsert(
            "evo_py",
            [
                {
                    "id": "d3",
                    "text": "post ddl string score",
                    "vector": [0.0, 0.0, 1.0, 0.0],
                    "attributes": {"score": "A+", "author": "carol"},
                }
            ],
        )
        db.compact("evo_py")

        docs = db.get("evo_py", ["d1", "d2", "d3"])
        assert docs[0].attributes["score"] == "pending"
        assert docs[0].attributes["author"] == "alice"
        assert docs[2].attributes["score"] == "A+"
        assert db.count("evo_py", filter={"score": 100}) == 0
        assert db.count("evo_py", filter={"score": "A+"}) == 1

        # Async wrappers
        async def _run_async():
            ep = await db.aadd_column("evo_py", "note", "string", default_value="none")
            await db.arename_column("evo_py", "note", "memo")
            cat = await db.acolumn_catalog("evo_py")
            await db.adrop_column("evo_py", "memo")
            return ep, cat

        ep_a, cat_a = asyncio.run(_run_async())
        assert ep_a > 0
        assert "memo" in cat_a["columns"]

    # 3. Cold reopen + Time Travel `as_of="v1_base"` still sees original `score=100` & `owner="alice"`!
    with kallima.open(str(store), cache_dir=str(tmp_path / "cache_b"), gc_grace_period_secs=600) as db2:
        d1_latest = db2.get("evo_py", ["d1"])[0]
        assert d1_latest.attributes["score"] == "pending"
        assert d1_latest.attributes["author"] == "alice"

        d1_v1 = db2.get("evo_py", ["d1"], as_of="v1_base")[0]
        assert d1_v1.attributes["score"] == 100
        assert d1_v1.attributes["owner"] == "alice"
        assert "author" not in d1_v1.attributes
        assert db2.verify_namespace("evo_py")["healthy"] is True


def test_slice16_streaming_bloom_warm_pin_and_multi_query_python_sdk(tmp_path):
    """End-to-end Slice 16 Python SDK test: KRBQ Flag 1<<3 Bloom pruning, warm_namespace modes,
    pin_namespace/unpin_namespace/pinned_namespaces + cap enforcement, weighted multi_query
    fan-out with per-target filter + guardrail breaker, and async wrappers."""
    import asyncio

    store = tmp_path / "store_s16"
    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_write"),
        vector_engine="ivf-rabitq-v1",
        max_pinned_namespaces=2,
        guardrails={"max_multi_query_fanout": 4},
    ) as writer:
        writer.upsert(
            "s16_a",
            [
                {
                    "id": "a1",
                    "text": "serverless memory hybrid search",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"tenant": "acme", "tier": "vip"},
                },
                {
                    "id": "a2",
                    "text": "serverless memory archive",
                    "vector": [0.95, 0.05, 0.0, 0.0],
                    "attributes": {"tenant": "other", "tier": "std"},
                },
            ],
        )
        writer.compact("s16_a", force_full=True)

        writer.upsert(
            "s16_b",
            [
                {
                    "id": "b1",
                    "text": "serverless memory hybrid search",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"tenant": "beta"},
                }
            ],
        )
        writer.compact("s16_b", force_full=True)

        writer.upsert(
            "s16_c",
            [
                {
                    "id": "c1",
                    "text": "serverless memory hybrid search",
                    "vector": [0.9, 0.1, 0.0, 0.0],
                    "attributes": {"tenant": "gamma"},
                }
            ],
        )
        writer.compact("s16_c", force_full=True)

    # Fresh cold client testing warm, pin, and multi_query
    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_cold"),
        vector_engine="ivf-rabitq-v1",
        max_hot_namespaces=2,
        max_pinned_namespaces=2,
        guardrails={"max_multi_query_fanout": 4},
    ) as db:
        w = db.warm_namespace("s16_a", mode="vector_coarse")
        assert w["namespace"] == "s16_a"
        assert w["mode"] == "vector_coarse"
        assert w["cache_status"] == "cold"
        assert w["live_docs"] == 2

        assert db.pin_namespace("s16_a") is True
        assert db.pin_namespace("s16_a") is False  # idempotent
        assert db.pin_namespace("s16_b") is True
        assert db.pinned_namespaces() == ["s16_a", "s16_b"]

        with pytest.raises(kallima.QuotaExceededError):
            db.pin_namespace("s16_c")

        # Weighted multi_query: s16_b weight 3.0 outranks s16_a weight 1.0, per-target filter isolates a1
        mq = db.multi_query(
            [
                {"namespace": "s16_a", "weight": 1.0, "filter": {"tenant": "acme"}},
                {"namespace": "s16_b", "weight": 3.0},
                "s16_c",
                "s16_missing",
            ],
            text="serverless memory hybrid search",
            vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
            skip_missing=True,
        )
        assert mq["results"][0]["namespace"] == "s16_b"
        assert mq["results"][0]["doc"]["id"] == "b1"
        assert len(mq["per_namespace"]) == 4
        assert mq["per_namespace"][0]["hits_returned"] == 1
        assert mq["per_namespace"][3]["skipped"] is True

        # Circuit breaker trips on fan-out > override limit
        with pytest.raises(kallima.CircuitBreakerTrippedError):
            db.multi_query(
                ["s16_a", "s16_b", "s16_c"],
                text="serverless",
                guardrails={"max_multi_query_fanout": 2},
            )

        assert db.unpin_namespace("s16_b") is True
        assert db.pinned_namespaces() == ["s16_a"]

        # Async wrappers
        async def _run_async():
            wr = await db.awarm_namespace("s16_c", mode="full")
            p = await db.apin_namespace("s16_c")
            res = await db.amulti_query(["s16_a", "s16_c"], text="serverless", top_k=3)
            up = await db.aunpin_namespace("s16_c")
            return wr, p, res, up

        wr, p, res, up = asyncio.run(_run_async())
        assert wr["mode"] == "full"
        assert p is True and up is True
        assert len(res["results"]) >= 2


def test_slice17_bitemporal_supersede_bulk_dml_and_actr_python_sdk(tmp_path):
    """End-to-end Slice 17 Python SDK test: Bi-Temporal validity, atomic supersede + durable
    idempotency + lineage, conditioned bulk delete_where/patch_where (Kleene NULL safety),
    and ACT-R access-reinforced decay with 0 OSS PUTs on read (sync + async)."""
    import asyncio
    import time

    store = tmp_path / "store_s17"
    now_ms = int(time.time() * 1000)
    t_past = now_ms - 3_600_000
    t_cutover = now_ms - 1_800_000
    t_future = now_ms + 3_600_000

    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "cache_w"),
        gc_grace_period_secs=0,
        wal_count_threshold=0,
    ) as db:
        # 1. Bi-temporal upsert + atomic supersede + durable idempotency + lineage
        db.upsert(
            "agent_mem",
            [
                {
                    "id": "city_v1",
                    "text": "Alice lives in Beijing",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"topic": "location"},
                    "valid_from_ms": t_past,
                    "importance": 1.0,
                },
                {
                    "id": "future_plan",
                    "text": "Alice plans to visit Mars",
                    "vector": [0.0, 0.0, 0.0, 1.0],
                    "attributes": {"topic": "location"},
                    "valid_from_ms": t_future,
                },
            ],
        )

        sup1 = db.supersede(
            "agent_mem",
            "city_v1",
            {
                "id": "city_v2",
                "text": "Alice moved to Shanghai",
                "vector": [0.0, 1.0, 0.0, 0.0],
                "attributes": {"topic": "location"},
                "importance": 1.5,
            },
            effective_at_ms=t_cutover,
            idempotency_key="py-idem-shanghai",
        )
        assert sup1["deduplicated"] is False
        assert sup1["old_id"] == "city_v1"
        assert sup1["new_id"] == "city_v2"

        # Double-supersede rejected with PreconditionFailedError
        with pytest.raises(kallima.PreconditionFailedError):
            db.supersede(
                "agent_mem",
                "city_v1",
                {"id": "city_conflict", "text": "conflict"},
            )

        # Idempotent retry deduplicates cleanly
        sup_dup = db.supersede(
            "agent_mem",
            "city_v1",
            {"id": "city_v2", "text": "Alice moved to Shanghai"},
            effective_at_ms=t_cutover,
            idempotency_key="py-idem-shanghai",
        )
        assert sup_dup["deduplicated"] is True
        assert sup_dup["new_id"] == "city_v2"

        # Current query returns ONLY city_v2 (city_v1 superseded, future_plan not yet valid)
        q_cur = db.query("agent_mem", text="Alice", top_k=10)
        assert [h.id for h in q_cur] == ["city_v2"]
        assert q_cur[0].valid_from_ms == t_cutover
        assert q_cur[0].importance == pytest.approx(1.5)

        # Historical AtMs vector search recovers superseded city_v1 with lossless vector cosine ~1.0!
        q_hist = db.query(
            "agent_mem",
            vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
            rerank_exact=True,
            validity=t_past + 1000,
        )
        assert [h.id for h in q_hist] == ["city_v1"]
        assert q_hist[0].vector_score == pytest.approx(1.0, abs=1e-4)
        assert q_hist[0].superseded_by == "city_v2"
        assert q_hist[0].valid_until_ms == t_cutover

        # ValidityScope "all" on scan & aggregate sees all 3 alive versions
        assert len(db.scan("agent_mem", validity="all").documents) == 3
        assert db.aggregate("agent_mem", validity="all").total_matched == 3

        # Lineage chain returns ordered [city_v1 -> city_v2] with native Python attribute dicts
        lin = db.lineage("agent_mem", "city_v1")
        assert [e["doc"]["id"] for e in lin["entries"]] == ["city_v1", "city_v2"]
        assert lin["entries"][0]["is_head"] is False
        assert lin["entries"][1]["is_head"] is True
        assert lin["entries"][0]["doc"]["attributes"] == {"topic": "location"}

        # 2. Conditioned Bulk DML: patch_where (preserves vectors!) & delete_where (Kleene NULL safe!)
        db.upsert(
            "bulk_py",
            [
                {"id": "b1", "text": "low", "vector": [1.0, 0.0, 0.0, 0.0], "attributes": {"score": 10, "stage": "draft"}},
                {"id": "b2", "text": "high", "vector": [0.0, 1.0, 0.0, 0.0], "attributes": {"score": 90, "stage": "draft"}},
                {"id": "b_null", "text": "no score", "vector": [0.0, 0.0, 1.0, 0.0], "attributes": {"stage": "draft"}},
            ],
        )
        db.compact("bulk_py", force_full=True)

        p_rep = db.patch_where(
            "bulk_py",
            filter={"stage": "draft"},
            attributes={"stage": "live"},
            importance=2.0,
        )
        assert p_rep["matched"] == 3 and p_rep["mutated"] == 3
        b2 = db.get("bulk_py", ["b2"], include_vectors=True)[0]
        assert b2.attributes["stage"] == "live"
        assert b2.importance == pytest.approx(2.0)
        assert b2.vector == pytest.approx([0.0, 1.0, 0.0, 0.0])

        # Dry run + Kleene NULL safe delete_where: score < 50 matches ONLY b1 (NOT b_null!)
        d_dry = db.delete_where("bulk_py", filter={"score": {"$lt": 50}}, dry_run=True)
        assert d_dry["matched"] == 1 and d_dry["mutated"] == 0 and d_dry["dry_run_ids"] == ["b1"]

        d_rep = db.delete_where("bulk_py", filter={"score": {"$lt": 50}})
        assert d_rep["matched"] == 1 and d_rep["mutated"] == 1
        assert [d.id for d in db.scan("bulk_py").documents] == ["b2", "b_null"]

        # 3. ACT-R Access-Reinforced Decay + strict 0 OSS PUTs on read
        db.upsert(
            "actr_py",
            [
                {
                    "id": "old_hot",
                    "text": "kubernetes ingress tls certificate renewal runbook",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"slot": "old"},
                    "created_at_ms": now_ms - 7_200_000,
                    "importance": 1.5,
                },
                {
                    "id": "new_cold",
                    "text": "kubernetes ingress tls certificate renewal runbook",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "attributes": {"slot": "new"},
                    "created_at_ms": now_ms - 3_600_000,
                    "importance": 0.0,
                },
            ],
        )
        db.compact("actr_py", force_full=True)

        puts_before = db.metrics()["storage"]["puts"]
        for _ in range(5):
            db.query("actr_py", text="kubernetes ingress", filter={"slot": "old"}, record_access=True)
        assert db.metrics()["storage"]["puts"] == puts_before

        actr_hits = db.query(
            "actr_py",
            text="kubernetes ingress",
            vector=[1.0, 0.0, 0.0, 0.0],
            top_k=2,
            time_decay_half_life_secs=3600.0,
            time_decay_weight=0.9,
            time_decay_access_boost_beta=1.5,
            time_decay_importance_boost_gamma=1.0,
        )
        assert actr_hits[0].id == "old_hot"
        assert actr_hits[0].access_count == 5

        db.compact("agent_mem", force_full=True)
        db.compact("actr_py", force_full=True)

        # Async wrappers smoke test
        async def _run_async():
            sup3 = await db.asupersede(
                "agent_mem",
                "city_v2",
                {"id": "city_v3", "text": "Alice moved to Tokyo", "vector": [0.0, 0.0, 1.0, 0.0]},
            )
            chain = await db.alineage("agent_mem", "city_v3")
            pr = await db.apatch_where("bulk_py", filter={"stage": "live"}, attributes={"audited": True})
            dr = await db.adelete_where("bulk_py", filter={"score": {"$gte": 80}}, dry_run=True)
            return sup3, chain, pr, dr

        sup3, chain, pr, dr = asyncio.run(_run_async())
        assert sup3["new_id"] == "city_v3"
        assert [e["doc"]["id"] for e in chain["entries"]] == ["city_v1", "city_v2", "city_v3"]
        assert pr["mutated"] == 2
        assert dr["matched"] == 1 and dr["dry_run"] is True

    # Cold restart verifies durable idempotency_key + durable ACT-R access_count!
    with kallima.open(str(store), cache_dir=str(tmp_path / "cache_cold")) as cold_db:
        dedup = cold_db.supersede(
            "agent_mem",
            "city_v1",
            {"id": "city_v2", "text": "Alice moved to Shanghai"},
            idempotency_key="py-idem-shanghai",
        )
        assert dedup["deduplicated"] is True
        old_hot = cold_db.get("actr_py", ["old_hot"])[0]
        assert old_hot.access_count == 5
        assert old_hot.importance == pytest.approx(1.5)


def test_slice18_graph_memory_and_named_multivector_python_sdk(tmp_path):
    import asyncio

    store = tmp_path / "s18_store"
    with kallima.open(str(store), gc_grace_period_secs=0, wal_count_threshold=999) as db:
        # 1. Upsert documents with primary + heterogeneous named_vectors ("title" 4d, "body" 8d)
        db.upsert(
            "s18_ns",
            [
                {
                    "id": "m_seed",
                    "text": "kubernetes cluster autoscaler architecture",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "named_vectors": {
                        "title": [1.0, 0.0, 0.0, 0.0],
                        "body": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                    "attributes": {"entity": "svc_autoscaler", "tier": "prod"},
                },
                {
                    "id": "m_body_match",
                    "text": "opaque memo 4421",
                    "vector": [0.0, 0.0, 1.0, 0.0],
                    "named_vectors": {
                        "title": [0.0, 1.0, 0.0, 0.0],
                        "body": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                    "attributes": {"tier": "prod"},
                },
                {
                    "id": "m_hop2",
                    "text": "secondary downstream service runbook",
                    "vector": [0.0, 0.0, 0.0, 1.0],
                    "named_vectors": {
                        "title": [0.0, 0.0, 1.0, 0.0],
                        "body": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                    "attributes": {"tier": "prod"},
                },
            ],
        )

        # Verify Document.named_vectors exposed on get(include_vectors=True)
        got = db.get("s18_ns", ["m_seed"], include_vectors=True)
        assert len(got) == 1
        assert got[0].named_vectors["title"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
        assert len(got[0].named_vectors["body"]) == 8

        # 2. Named Multi-Vector queries (both list[dict] and dict shorthand)
        mv_title = db.query(
            "s18_ns",
            multi_vectors=[
                {"name": "title", "vector": [1.0, 0.0, 0.0, 0.0], "weight": 4.0},
                {"name": "body", "vector": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "weight": 0.5},
            ],
            top_k=2,
            include_vectors=True,
        )
        assert mv_title[0].id == "m_seed"
        assert len(mv_title[0].named_vectors["body"]) == 8

        mv_body = db.query(
            "s18_ns",
            multi_vectors={"body": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            top_k=2,
        )
        assert mv_body[0].id == "m_body_match"

        # 3. Embedded CSR Graph Memory: upsert_edges + expand_graph + Tri-Branch RRF
        w_e = db.upsert_edges(
            "s18_ns",
            [
                {
                    "id": "edge_1",
                    "src": "svc_autoscaler",
                    "rel": "depends_on",
                    "dst": "svc_memo",
                    "doc_id": "m_body_match",
                    "weight": 1.0,
                },
                {
                    "id": "edge_2",
                    "src": "svc_memo",
                    "rel": "triggers",
                    "dst": "svc_runbook",
                    "doc_id": "m_hop2",
                    "weight": 0.8,
                },
            ],
        )
        assert w_e.affected_count == 2

        db.compact("s18_ns", force_full=True)

        exp = db.expand_graph(
            "s18_ns",
            {
                "seed_entities": ["svc_autoscaler"],
                "direction": "outgoing",
                "hops": 2,
                "hop_decay": 0.5,
            },
        )
        assert [h["doc_id"] for h in exp["doc_hits"]] == ["m_body_match", "m_hop2"]

        tri = db.query(
            "s18_ns",
            text="kubernetes autoscaler",
            vector=[1.0, 0.0, 0.0, 0.0],
            graph={
                "seed_from_hits": True,
                "seed_entity_field": "entity",
                "hops": 2,
                "weight": 1.5,
            },
            top_k=5,
        )
        tri_by_id = {h.id: h for h in tri}
        assert "m_body_match" in tri_by_id
        assert tri_by_id["m_body_match"].graph_score is not None
        assert tri_by_id["m_body_match"].graph_score > 0.0
        assert "m_hop2" in tri_by_id

        # Async wrappers smoke test (aupsert_edges, aexpand_graph, aquery, adelete_edges)
        async def _run_async():
            await db.aupsert_edges(
                "s18_ns",
                [
                    {
                        "id": "edge_tmp",
                        "src": "svc_autoscaler",
                        "rel": "tmp_rel",
                        "dst": "svc_runbook",
                        "doc_id": "m_hop2",
                        "weight": 0.9,
                    }
                ],
            )
            ex = await db.aexpand_graph(
                "s18_ns",
                {"seed_entities": ["svc_autoscaler"], "relations": ["tmp_rel"], "hops": 1},
            )
            aq = await db.aquery(
                "s18_ns",
                multi_vectors={"title": [0.0, 0.0, 1.0, 0.0]},
                top_k=1,
            )
            await db.adelete_edges("s18_ns", ["edge_tmp"])
            ex_after = await db.aexpand_graph(
                "s18_ns",
                {"seed_entities": ["svc_autoscaler"], "relations": ["tmp_rel"], "hops": 1},
            )
            return ex, aq, ex_after

        ex, aq, ex_after = asyncio.run(_run_async())
        assert [h["doc_id"] for h in ex["doc_hits"]] == ["m_hop2"]
        assert aq[0].id == "m_hop2"
        assert ex_after["doc_hits"] == []

        db.compact("s18_ns", force_full=True)

    # Cold reopen confirms durable edges.kcol + named_vectors after full compaction
    with kallima.open(str(store), cache_dir=str(tmp_path / "s18_cold_cache")) as cold_db:
        c_exp = cold_db.expand_graph(
            "s18_ns",
            {"seed_entities": ["svc_autoscaler"], "hops": 2},
        )
        assert [h["doc_id"] for h in c_exp["doc_hits"]] == ["m_body_match", "m_hop2"]
        c_mv = cold_db.query(
            "s18_ns",
            multi_vectors={"body": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            top_k=1,
        )
        assert c_mv[0].id == "m_body_match"


def test_slice19_hotcache_and_byok_crypto_python_sdk(tmp_path):
    """End-to-end Slice 19 Python SDK test: tantivy-split-v2 Hotcache + KENC v1 BYOK & crypto-shredding."""
    import asyncio

    store = tmp_path / "s19_store"
    master_hex = "11" * 32
    tenant_a_hex = "aa" * 32
    tenant_b_hex = "bb" * 32
    secret_a = "SLICE19_BYOK_SECRET_ALPHA_8842"
    secret_b = "SLICE19_BYOK_SECRET_BETA_3319"

    with kallima.open(
        str(store),
        cache_dir=str(tmp_path / "s19_wcache"),
        fulltext_engine="tantivy-split-v2",
        vector_engine="ivf-rabitq-v1",
        encryption_master_key_hex=master_hex,
        encryption_key_id="master-v1",
        wal_count_threshold=0,
    ) as db:
        assert db.set_tenant_key("tenant_a", "kek-a-v1", tenant_a_hex) == 1
        assert db.set_tenant_key("tenant_b", "kek-b-v1", tenant_b_hex) == 1

        db.upsert(
            "tenant_a",
            [
                {
                    "id": f"a_{i:03d}",
                    "text": f"encrypted hotcache doc {i} {secret_a if i == 5 else 'normal payload'}",
                    "vector": [1.0 if i == 5 else 0.0, 0.0 if i == 5 else 1.0, 0.0, 0.0],
                }
                for i in range(40)
            ],
        )
        db.compact("tenant_a", force_full=True)

        db.upsert(
            "tenant_b",
            [
                {
                    "id": "b_001",
                    "text": f"isolated tenant beta {secret_b}",
                    "vector": [0.0, 0.0, 1.0, 0.0],
                }
            ],
        )
        db.compact("tenant_b", force_full=True)

        # Verify on-disk object files begin with KENC magic and leak 0 plaintext!
        obj_root = store / "objects" / "ns" / "tenant_a"
        obj_files = [p for p in obj_root.rglob("*") if p.is_file()]
        assert len(obj_files) >= 2
        for p in obj_files:
            raw = p.read_bytes()
            assert raw.startswith(b"KENC"), f"expected KENC magic in {p}"
            assert secret_a.encode() not in raw, f"plaintext secret leaked in {p}"

        # Query encrypted `tantivy-split-v2` + `ivf-rabitq-v1`
        res_a = db.query("tenant_a", text=secret_a, top_k=5)
        assert len(res_a) == 1 and res_a[0].id == "a_005"

        # Key rotation + async wrapper check
        ver2 = asyncio.run(db.aset_tenant_key("tenant_a", "kek-a-v2", "22" * 32))
        assert ver2 == 2
        db.upsert(
            "tenant_a",
            [{"id": "a_new", "text": "post rotation entry", "vector": [0.0, 0.0, 0.0, 1.0]}],
        )
        assert len(db.get("tenant_a", ["a_005", "a_new"])) == 2

        # Instant crypto-shredding of tenant_a leaves tenant_b completely intact!
        assert db.revoke_tenant_key("tenant_a") is True
        with pytest.raises(RuntimeError):
            db.query("tenant_a", text=secret_a, top_k=5)

        res_b = db.query("tenant_b", text=secret_b, top_k=5)
        assert len(res_b) == 1 and res_b[0].id == "b_001"


@pytest.mark.parametrize("compact", [False, True])
def test_arrow_sparse_schema_ttl_and_consistent_pages(compact: bool) -> None:
    pa = pytest.importorskip("pyarrow")
    with kallima.open(":memory:") as db:
        db.upsert("src", [
            {"id": "a", "text": "before", "attributes": {"price": 2}, "ttl_secs": 3600},
            {"id": "b", "text": "after", "attributes": {"price": 2.5, "city": "Paris", "rank": 3}},
        ])
        if compact:
            db.compact("src")
        expected = db.to_arrow("src", batch_size=2)
        small = db.to_arrow("src", batch_size=1)
        assert small.equals(expected)
        assert small.column("city").to_pylist() == [None, "Paris"]
        assert small.column("price").to_pylist() == [2.0, 2.5]
        ranks = db.to_arrow("src", batch_size=1, columns=["rank"]).column("rank")
        assert ranks.to_pylist() == [None, 3]

        db.upsert_df("dst", db.scan_arrow("src", batch_size=1))
        deadline = db.get("src", ["a"])[0].expires_at_ms
        assert deadline is not None
        assert db.get("dst", ["a"])[0].expires_at_ms == deadline
        db.upsert_df("dst", pa.table({"id": ["past"], "expires_at_ms": [1], "ttl_secs": [3600]}))
        assert not db.get("dst", ["past"])

        reader = pa.RecordBatchReader.from_stream(db.scan_arrow("src", batch_size=1))
        assert reader.read_next_batch().column("id").to_pylist() == ["a"]
        db.delete("src", ["b"])
        db.upsert("src", [{"id": "c", "text": "new"}])
        assert reader.read_all().column("id").to_pylist() == ["b"]


def test_arrow_chunked_import_reports_only_confirmed_writes() -> None:
    pa = pytest.importorskip("pyarrow")
    with kallima.open(":memory:") as db:
        bad = pa.table({"id": ["a", "b", "c", None]})
        with pytest.raises(ValueError, match="null document"):
            db.upsert_df("atomic", bad.to_reader(max_chunksize=2))
        assert "atomic" not in db.list_namespaces()
        with pytest.raises(ValueError, match="null document") as error:
            db.upsert_df("parts", bad.to_reader(max_chunksize=1), chunk_size=2)
        assert error.value.committed_rows == 2
        assert error.value.last_wal_seq is not None
        assert [d.id for d in db.scan("parts").documents] == ["a", "b"]
        good = pa.table({"id": ["a", "b", "c", "d", "e"]})
        result = db.upsert_df("full", good, chunk_size=2)
        assert result.affected_count == 5
        assert db.count("full") == 5
        with pytest.raises(ValueError, match="positive"):
            db.upsert_df("full", good, chunk_size=0)


def test_arrow_atomic_import_has_a_byte_limit() -> None:
    pa = pytest.importorskip("pyarrow")
    with kallima.open(":memory:") as db:
        batch = pa.record_batch({"id": ["a"], "text": ["a" * (1024 * 1024)]})
        reader = pa.RecordBatchReader.from_batches(batch.schema, [batch] * 17)
        with pytest.raises(ValueError, match="16 MiB"):
            db.upsert_df("atomic", reader)
        assert "atomic" not in db.list_namespaces()


def test_expired_scan_token_has_a_typed_error(tmp_path: Path) -> None:
    with kallima.open(tmp_path / "expiry", gc_grace_period_secs=0) as db:
        db.upsert("ns", [{"id": "a"}, {"id": "b"}])
        page = db.scan("ns", limit=1)
        assert page.snapshot["generation"]
        db.compact("ns")
        with pytest.raises(kallima.SnapshotExpiredError, match="KLM-1006"):
            db.scan("ns", limit=1, after_id=page.next_cursor, snapshot=page.snapshot)
        assert db.count("ns") == 2
