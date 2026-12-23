from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import pytest
import kallima


def dummy_embedder(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for t in texts:
        tl = t.lower()
        if "coffee" in tl or "拿铁" in tl or "燕麦" in tl:
            out.append([1.0, 0.0, 0.0, 0.0])
        elif "rust" in tl or "存储" in tl:
            out.append([0.0, 1.0, 0.0, 0.0])
        else:
            out.append([0.0, 0.0, 1.0, 0.0])
    return out


def test_local_zero_config_hybrid_filter_dsl_and_compaction(tmp_path: Path) -> None:
    db_dir = tmp_path / "local_db"
    db = kallima.open(db_dir, embedder=dummy_embedder, gc_grace_period_secs=0)

    wr = db.upsert(
        "agent_alice",
        [
            {
                "id": "m_coffee",
                "text": "Alice orders oat milk cortado 爱丽丝早上喝燕麦奶拿铁",
                "attributes": {
                    "category": "preference",
                    "importance": 5,
                    "confidence": 0.95,
                    "verified": True,
                },
            },
            {
                "id": "m_rust",
                "text": "Kallima uses object storage 对象存储无锁并发",
                "attributes": {
                    "category": "engineering",
                    "importance": 4,
                    "confidence": 0.90,
                    "verified": True,
                },
            },
            {
                "id": "m_noise",
                "text": "Temporary draft note",
                "attributes": {
                    "category": "draft",
                    "importance": 1,
                    "confidence": 0.20,
                    "verified": False,
                },
            },
        ],
    )
    assert wr.wal_seq == 1
    assert wr.affected_count == 3

    # 1. Dict filter DSL ($gte, bool equality, $in, $not)
    hits = db.query(
        "agent_alice",
        text="What coffee does Alice drink?",
        filter={
            "category": {"$in": ["preference", "engineering"]},
            "importance": {"$gte": 4},
            "verified": True,
            "$not": {"category": "draft"},
        },
        top_k=5,
    )
    assert len(hits) == 2
    assert hits[0].id == "m_coffee"
    assert hits[0].attributes["verified"] is True
    assert hits[0].attributes["importance"] == 5

    # 2. Compact to `.kseg` + lossless `docs_vec.bin` and verify cold reopen
    rep = db.compact("agent_alice")
    assert rep.performed is True
    assert rep.live_docs == 3

    db_cold = kallima.open(
        db_dir,
        cache_dir=tmp_path / "fresh_cold_cache",
        embedder=dummy_embedder,
    )
    cold_hits = db_cold.query(
        "agent_alice",
        text="燕麦奶拿铁",
        include_vectors=True,
        top_k=2,
    )
    assert cold_hits.cache_status == "cold"
    assert cold_hits[0].id == "m_coffee"
    assert cold_hits[0].vector == [1.0, 0.0, 0.0, 0.0]

    # 3. Scale-to-Zero unload + Warm reopen + delete + delete_namespace
    unloaded = db_cold.unload_all_hot()
    assert unloaded == 1
    assert db_cold.metrics()["cache"]["hot_namespaces"] == 0

    warm_hits = db_cold.query("agent_alice", text="燕麦奶拿铁", mode="bm25")
    assert warm_hits.cache_status == "warm"
    assert warm_hits[0].id == "m_coffee"

    db_cold.delete("agent_alice", ["m_noise"])
    all_after_del = db_cold.query("agent_alice", top_k=10)
    assert {h.id for h in all_after_del.results} == {"m_coffee", "m_rust"}

    assert "agent_alice" in db_cold.list_namespaces()
    purged = db_cold.delete_namespace("agent_alice")
    assert purged >= 1
    assert "agent_alice" not in db_cold.list_namespaces()


def test_asyncio_concurrent_queries(tmp_path: Path) -> None:
    async def _run() -> None:
        db = kallima.open("memory://", cache_dir=tmp_path / "mem_cache", embedder=dummy_embedder)
        await db.aupsert(
            "async_ns",
            [
                {"id": f"d_{i}", "text": f"Rust storage memory item {i}", "attributes": {"idx": i}}
                for i in range(10)
            ],
        )
        await db.acompact("async_ns")
        resps = await asyncio.gather(
            *(
                db.aquery("async_ns", text="Rust storage", consistency="eventual", top_k=3)
                for _ in range(16)
            )
        )
        assert all(len(r) == 3 for r in resps)

    asyncio.run(_run())


def test_embedder_budget_guardrail_blocks_overspend() -> None:
    emb = kallima.BailianEmbedder(
        api_key="sk-dummy-never-called",
        max_budget_rmb=0.0000001,
    )
    with pytest.raises(RuntimeError, match="budget cap exceeded"):
        emb.embed(["This long sentence must trip the budget pre-check before any HTTP call." * 20])


def test_live_oss_and_bailian_python_sdk_e2e(tmp_path: Path) -> None:
    """Runs live Aliyun OSS + Bailian text-embedding-v4 (~45 tokens, < ¥0.00003) when credentials exist."""
    ak = os.environ.get("KALLIMA_OSS_ACCESS_KEY_ID")
    dash_key = os.environ.get("DASHSCOPE_API_KEY")
    if not ak or not dash_key:
        pytest.skip("KALLIMA_OSS_ACCESS_KEY_ID or DASHSCOPE_API_KEY not set")

    bucket = os.environ.get("KALLIMA_OSS_BUCKET", "kallima-sg")
    region = os.environ.get("KALLIMA_OSS_REGION", "oss-ap-southeast-1")
    ns = f"py_e2e_{uuid.uuid4().hex[:12]}"

    embedder = kallima.BailianEmbedder(
        model="text-embedding-v4",
        dimensions=1024,
        region="intl",
        max_budget_rmb=0.05,
    )

    db_writer = kallima.open(
        f"oss://{bucket}/py_sdk_ci",
        region=region,
        cache_dir=tmp_path / "oss_writer_cache",
        gc_grace_period_secs=0,
        embedder=embedder,
    )
    try:
        # Pure text dicts — vectors are generated automatically via Bailian text-embedding-v4!
        db_writer.upsert(
            ns,
            [
                {
                    "id": "coffee_pref",
                    "text": "爱丽丝每天早上九点站会前只喝燕麦奶短笛咖啡，严禁乳制品过敏原。",
                    "attributes": {"category": "preference", "importance": 5},
                },
                {
                    "id": "oss_rule",
                    "text": "阿里云对象存储必须保持版本控制关闭才能让防覆盖原子写入生效。",
                    "attributes": {"category": "infra", "importance": 5},
                },
            ],
        )
        rep = db_writer.compact(ns)
        assert rep.performed and rep.live_docs == 2

        # Cold start on a brand-new client & empty cache dir, querying in English against Chinese memories!
        db_cold = kallima.open(
            f"oss://{bucket}/py_sdk_ci",
            region=region,
            cache_dir=tmp_path / "oss_cold_cache",
            embedder=embedder,
        )
        resp = db_cold.query(
            ns,
            text="What coffee does Alice drink before the morning standup?",
            top_k=2,
        )
        assert resp.cache_status == "cold"
        assert resp[0].id == "coffee_pref"
        assert embedder.total_tokens < 200
        assert embedder.estimated_cost_rmb < 0.001
    finally:
        db_writer.delete_namespace(ns)


def test_embedder_credentials_stay_with_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("unexpected HTTP"))
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    assert kallima.OpenAIEmbedder().api_key == "openai-test"
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        kallima.BailianEmbedder().embed(["test"])

    monkeypatch.setenv("DASHSCOPE_API_KEY", "bailian-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert kallima.BailianEmbedder().api_key == "bailian-test"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        kallima.OpenAIEmbedder().embed(["test"])

    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    for cls in (kallima.OpenAIEmbedder, kallima.BailianEmbedder):
        custom = "https://custom.example/v1"
        with pytest.raises(ValueError, match="api_key"):
            cls(base_url=custom).embed(["test"])
        assert cls(base_url=custom, api_key="explicit-test").api_key == "explicit-test"
