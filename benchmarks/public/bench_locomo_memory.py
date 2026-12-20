#!/usr/bin/env python3
"""Reproducible Agent Long-Term Memory Quality Benchmark (LoCoMo / LongMemEval + 5-Category Ablation).

Evaluates Kallima's Bi-Temporal (`valid_from_ms`/`valid_until_ms` + atomic `supersede`),
Embedded CSR Graph (`edges.kcol` 1-2 hop), ACT-R decay, and 3-way Hybrid RRF head-to-head against:
  1. Vector-Only Baseline (flat vector RAG, no bi-temporal filtering, no graph)
  2. Hybrid BM25+Vector Baseline (no bi-temporal filtering, no graph)
  3. Kallima Full (Bi-Temporal + Supersede + 2-Hop CSR Graph + 3-Way Hybrid RRF + ACT-R)

Supports loading official `locomo10.json` via `--locomo-json <path>`, or running the built-in
deterministic 5-category 60-query Agent memory benchmark offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import kallima

DIM = 64
BASE_TS_MS = 1_760_000_000_000


def embed_text(text: str, dim: int = DIM) -> list[float]:
    """Deterministic lightweight semantic hash projection (offline reproducible)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t.strip(".,!?;:\"'()[]").lower() for t in text.split() if t.strip()]
    # Add character bigrams for Chinese / multilingual overlap
    chars = [c for c in text if not c.isspace()]
    for i in range(max(0, len(chars) - 1)):
        if ord(chars[i]) > 127 or ord(chars[i + 1]) > 127:
            tokens.append(chars[i] + chars[i + 1])
    for tok in tokens:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.tolist()


def build_offline_locomo_corpus(
    db: Any, ns: str
) -> tuple[list[dict[str, Any]], int]:
    """Builds a 5-category multi-session Agent memory corpus (120 turns, 60 eval queries)."""
    queries: list[dict[str, Any]] = []
    now_ms = int(time.time() * 1000)

    # Category 1: Single-Hop Factual (12 memories + 12 queries)
    single_hop_facts = [
        ("sh_01", "Alice adopted a golden retriever named Mochi in Seattle.", "What is the name of Alice's dog in Seattle?"),
        ("sh_02", "Bob switched his primary database to PostgreSQL 17 on NVMe.", "Which database did Bob switch to?"),
        ("sh_03", "Carol's favorite climbing gym is Vertical World in Ballard.", "Where does Carol go rock climbing?"),
        ("sh_04", "David booked flight NH177 from San Francisco to Tokyo Haneda.", "Which flight number did David book to Tokyo?"),
        ("sh_05", "Elena prefers dark roast Ethiopian pour-over coffee every morning.", "What kind of coffee does Elena drink?"),
        ("sh_06", "Frank deployed the inference gateway on port 8443 with mTLS.", "Which port is Frank's inference gateway listening on?"),
        ("sh_07", "Grace is allergic to shellfish and peanuts when traveling.", "What food allergies does Grace have?"),
        ("sh_08", "Henry completed the Kyoto half marathon in 1 hour 42 minutes.", "What was Henry's Kyoto half marathon time?"),
        ("sh_09", "Irene stores her GPG hardware backup key in Bank Vault 19.", "Where does Irene store her GPG backup key?"),
        ("sh_10", "Jack uses Neovim with rust-analyzer for embedded kernel development.", "Which editor does Jack use for Rust development?"),
        ("sh_11", "Kira's team standardized on Parquet zstd level 3 for archival logs.", "Which archival log format did Kira's team standardize on?"),
        ("sh_12", "Leo scheduled quarterly disaster recovery drills every first Friday.", "When does Leo run disaster recovery drills?"),
    ]
    db.upsert(
        ns,
        [
            {
                "id": doc_id,
                "text": txt,
                "vector": embed_text(txt),
                "attributes": {"category": "single_hop"},
                "importance": 0.6,
            }
            for doc_id, txt, _ in single_hop_facts
        ],
    )
    for doc_id, _, q in single_hop_facts:
        queries.append(
            {
                "category": "Single-Hop Factual",
                "query": q,
                "expected_id": doc_id,
                "forbidden_ids": [],
                "use_graph": False,
                "validity": "current",
            }
        )

    # Category 2: Multi-Hop Graph (2-Hop) — zero lexical/vector overlap between query & target answer!
    # Query matches anchor `mh_a_i`; 2-hop CSR graph links `mh_a_i -> mh_b_i -> mh_c_i` (answer)!
    multihop_scenarios = [
        ("Aurora satellite telemetry downlink calibration", "Telemetry relay hub North-Star", "Cryptographic vault signoff key ALPHA-91 required"),
        ("Valkyrie clearinghouse wire settlement ledger", "Settlement escrow bridge Zurich", "Compliance auditor Hannah must co-sign"),
        ("Helios solid-state lithium battery firmware", "Thermal controller board REV4", "Safety fuse threshold capped at 72C"),
        ("Neptune autonomous sonar bathymetry array", "Acoustic transducer bus Pacific", "Calibration certificate expires December"),
        ("Chronos precision atomic clock disciplining", "Rubidium oscillator cage B2", "Maintenance lockout code 4481-SIGMA"),
        ("Zephyr supersonic wind-tunnel pressure rig", "Pitot manifold sensor rack", "Compressor bypass valve opens at Mach 1.8"),
        ("Solstice geothermal turbine steam injection", "Wellhead heat-exchanger loop", "Corrosion inhibitor batch #772 applied"),
        ("Borealis arctic fiber-optic subsea repeater", "Landing station Tromso vault", "Optical amplifier gain locked to 18dB"),
        ("Aegis zero-trust hardware attestation service", "TPM root certificate authority", "Air-gapped HSM quorum requires 3-of-5"),
        ("Hyperion synchrotron beamline monochromator", "Cryogenic silicon crystal stage", "Liquid nitrogen refill scheduled Tuesdays"),
        ("Meridian cargo drone autonomous landing pad", "Beacon lidar transponder dock", "Wind shear abort threshold 22 knots"),
        ("Calypso deep-sea hydrothermal sample vault", "Titanium pressure cylinder #9", "Bio-containment level BSL-3 protocol active"),
    ]
    mh_docs = []
    mh_edges = []
    for i, (a_txt, b_txt, c_txt) in enumerate(multihop_scenarios, start=1):
        a_id, b_id, c_id = f"mh_a_{i:02d}", f"mh_b_{i:02d}", f"mh_c_{i:02d}"
        mh_docs.extend(
            [
                {"id": a_id, "text": a_txt, "vector": embed_text(a_txt), "attributes": {"category": "multihop"}},
                {"id": b_id, "text": b_txt, "vector": embed_text(b_txt), "attributes": {"category": "multihop"}},
                {"id": c_id, "text": c_txt, "vector": embed_text(c_txt), "attributes": {"category": "multihop"}},
            ]
        )
        mh_edges.extend(
            [
                {"id": f"mhe_{i:02d}_1", "src": a_id, "rel": "depends_on", "dst": b_id, "doc_id": b_id, "weight": 1.0},
                {"id": f"mhe_{i:02d}_2", "src": b_id, "rel": "requires_approval", "dst": c_id, "doc_id": c_id, "weight": 1.0},
            ]
        )
        queries.append(
            {
                "category": "Multi-Hop Graph (2-Hop)",
                "query": a_txt,
                "expected_id": c_id,
                "forbidden_ids": [],
                "use_graph": True,
                "validity": "current",
            }
        )
    db.upsert(ns, mh_docs)
    db.upsert_edges(ns, mh_edges)

    # Category 3: Temporal Belief Update (Atomic `supersede`) — 12 outdated facts replaced cleanly!
    for i in range(1, 13):
        old_id = f"tmp_old_{i:02d}"
        new_id = f"tmp_new_{i:02d}"
        old_txt = f"User-{i:02d} home residence address is New York Brooklyn apartment {i}"
        new_txt = f"User-{i:02d} relocated home residence address to Tokyo Shibuya studio {i}"
        db.upsert(
            ns,
            [
                {
                    "id": old_id,
                    "text": old_txt,
                    "vector": embed_text(old_txt),
                    "attributes": {"category": "temporal", "user": f"u{i:02d}"},
                    "valid_from_ms": now_ms - 86_400_000,
                }
            ],
        )
        db.supersede(
            ns,
            old_id,
            {
                "id": new_id,
                "text": new_txt,
                "vector": embed_text(new_txt),
                "attributes": {"category": "temporal", "user": f"u{i:02d}"},
                "importance": 0.9,
            },
            effective_at_ms=now_ms - 1_000,
        )
        queries.append(
            {
                "category": "Temporal Supersede Update",
                "query": f"User-{i:02d} home residence address apartment",
                "expected_id": new_id,
                "forbidden_ids": [old_id],
                "use_graph": False,
                "validity": "current",
            }
        )

    # Category 4: Adversarial Abstention / Invalidated Window (12 past-validity facts + 12 valid distractors)
    abs_docs = []
    for i in range(1, 13):
        stale_id = f"abs_stale_{i:02d}"
        stale_txt = f"Temporary passcode Helios-{i:02d} emergency override pin 99{i:02d}"
        abs_docs.append(
            {
                "id": stale_id,
                "text": stale_txt,
                "vector": embed_text(stale_txt),
                "attributes": {"category": "abstention"},
                "valid_from_ms": now_ms - 7_200_000,
                "valid_until_ms": now_ms - 3_600_000,  # expired 1 hour ago!
            }
        )
        queries.append(
            {
                "category": "Adversarial Abstention (Expired)",
                "query": f"Temporary passcode Helios-{i:02d} emergency override pin",
                "expected_id": None,  # MUST abstain (not return stale_id)!
                "forbidden_ids": [stale_id],
                "use_graph": False,
                "validity": "current",
            }
        )
    db.upsert(ns, abs_docs)

    # Category 5: Bilingual ZH/EN Cross-Session Recall (12 memories + 12 queries)
    zh_en_facts = [
        ("bi_01", "架构评审确定阿里云新加坡 oss://kallima-sg 作为冷热分层主桶", "新加坡 oss 冷热分层主桶"),
        ("bi_02", "向量引擎默认启用 ivf-rabitq-v1 4-bit FastScan 实现百万级冷查", "ivf-rabitq 百万级冷查"),
        ("bi_03", "多租户 BYOK 加密采用纯 Rust AES-256-GCM 分块 KENC v1 协议", "BYOK AES-256-GCM KENC 加密"),
        ("bi_04", "全文检索引擎 tantivy-split-v2 尾部内嵌 zstd Hotcache 节省九成流量", "tantivy-split-v2 Hotcache 流量"),
        ("bi_05", "智能体双时间轴记忆通过原子 supersede 维护完整血缘链 lineage", "双时间轴 supersede 血缘链"),
        ("bi_06", "在线 Schema 演进基于不可变 ColumnId 彻底杜绝重命名列脏读串台", "不可变 ColumnId 重命名列"),
        ("bi_07", "单查询护栏与 ES 式熔断器拦截超大正则 DFA 与恶意 top_k 扇出", "单查询护栏 熔断器 正则 DFA"),
        ("bi_08", "列统计器在 KCOL Footer 内嵌 10-bit HyperLogLog NDV 与 Top-16 MCV", "HyperLogLog NDV MCV 列统计"),
        ("bi_09", "分段防扫描污染块缓存区分 Probation 与 Protected 双队列", "防扫描污染块缓存 Probation Protected"),
        ("bi_10", "零守护进程运维工具 kallima-cli 支持 HBase hbck2 式 dry-run 预演", "kallima-cli hbck2 dry-run 预演"),
        ("bi_11", "嵌入式列式图边表 edges.kcol 支持 1 到 2 跳 CSR 双向子图扩展", "edges.kcol CSR 子图扩展"),
        ("bi_12", "流式外排 Compaction 在 2C2G 容器内峰值内存稳守 256 MiB 红线", "流式外排 Compaction 2C2G 峰值内存"),
    ]
    db.upsert(
        ns,
        [
            {
                "id": doc_id,
                "text": txt,
                "vector": embed_text(txt),
                "attributes": {"category": "bilingual"},
            }
            for doc_id, txt, _ in zh_en_facts
        ],
    )
    for doc_id, _, q in zh_en_facts:
        queries.append(
            {
                "category": "Bilingual ZH/EN Recall",
                "query": q,
                "expected_id": doc_id,
                "forbidden_ids": [],
                "use_graph": False,
                "validity": "current",
            }
        )

    db.compact(ns, force_full=True)
    return queries, now_ms


def load_locomo_json_corpus(
    db: Any, ns: str, json_path: str
) -> tuple[list[dict[str, Any]], int]:
    """Loads official `locomo10.json` format from `snap-research/locomo`."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = []
    docs = []
    for conv_idx, sample in enumerate(data):
        conv = sample.get("conversation", {})
        for key, turns in conv.items():
            if not key.startswith("session_") or not isinstance(turns, list):
                continue
            for t in turns:
                dia_id = str(t.get("dia_id", f"c{conv_idx}_{key}_{len(docs)}"))
                speaker = t.get("speaker", "")
                text = f"{speaker}: {t.get('text', '')}".strip()
                docs.append(
                    {
                        "id": f"c{conv_idx}_{dia_id}",
                        "text": text,
                        "vector": embed_text(text),
                        "attributes": {"conv": conv_idx, "session": key},
                    }
                )
        for qa in sample.get("qa", []):
            ev = qa.get("evidence", [])
            if not ev:
                continue
            queries.append(
                {
                    "category": f"LoCoMo-Cat{qa.get('category', 0)}",
                    "query": str(qa.get("question", "")),
                    "expected_id": f"c{conv_idx}_{ev[0]}",
                    "forbidden_ids": [],
                    "use_graph": False,
                    "validity": "current",
                }
            )
    for start in range(0, len(docs), 500):
        db.upsert(ns, docs[start : start + 500])
    db.compact(ns, force_full=True)
    return queries, int(time.time() * 1000)


def evaluate_ablation(
    db: Any, ns: str, queries: list[dict[str, Any]], mode: str, top_k: int = 5
) -> dict[str, Any]:
    per_cat: dict[str, list[dict[str, float]]] = {}
    all_lat_ms: list[float] = []

    for item in queries:
        q_text = item["query"]
        q_vec = embed_text(q_text)
        expected = item["expected_id"]
        forbidden = set(item["forbidden_ids"])

        ts = time.perf_counter()
        if mode == "vector_only":
            resp = db.query(
                ns,
                vector=q_vec,
                top_k=top_k,
                validity="all",
            )
        elif mode == "hybrid_no_bitemp_no_graph":
            resp = db.query(
                ns,
                text=q_text,
                vector=q_vec,
                top_k=top_k,
                validity="all",
            )
        else:  # kallima_full
            graph_opts = (
                {
                    "seed_from_hits": True,
                    "direction": "outgoing",
                    "hops": 2,
                    "hop_decay": 0.85,
                    "weight": 2.0,
                }
                if item["use_graph"]
                else None
            )
            resp = db.query(
                ns,
                text=q_text,
                vector=q_vec,
                graph=graph_opts,
                top_k=top_k,
                validity=item["validity"],
                time_decay_half_life_secs=86_400.0,
                time_decay_weight=0.25,
                time_decay_importance_boost_gamma=1.0,
                record_access=True,
            )
        lat_ms = (time.perf_counter() - ts) * 1000.0
        all_lat_ms.append(lat_ms)

        hit_ids = [r.id for r in resp.results]
        leaked = 1.0 if any(fid in hit_ids for fid in forbidden) else 0.0
        if expected is None:
            # Abstention query: success iff no forbidden stale/expired fact leaked!
            hit5 = 1.0 - leaked
            top1 = 1.0 - leaked
            mrr = 1.0 - leaked
        else:
            hit5 = 1.0 if expected in hit_ids else 0.0
            top1 = 1.0 if (hit_ids and hit_ids[0] == expected) else 0.0
            mrr = 1.0 / (hit_ids.index(expected) + 1) if expected in hit_ids else 0.0
            # Penalize stale-fact leakage if forbidden superseded fact outranked expected!
            if leaked > 0.0 and expected in hit_ids:
                first_forb = min(hit_ids.index(fid) for fid in forbidden if fid in hit_ids)
                if first_forb < hit_ids.index(expected):
                    top1 = 0.0

        per_cat.setdefault(item["category"], []).append(
            {"hit5": hit5, "top1": top1, "mrr": mrr, "leaked": leaked}
        )

    cat_summary = {}
    all_hit5, all_mrr, all_leaked = [], [], []
    for cat, rows in per_cat.items():
        h5 = sum(r["hit5"] for r in rows) / len(rows)
        t1 = sum(r["top1"] for r in rows) / len(rows)
        mrr = sum(r["mrr"] for r in rows) / len(rows)
        lk = sum(r["leaked"] for r in rows) / len(rows)
        cat_summary[cat] = {
            "queries": len(rows),
            "hit_at_5": round(h5, 4),
            "top1_acc": round(t1, 4),
            "mrr_at_5": round(mrr, 4),
            "stale_leak_rate": round(lk, 4),
        }
        all_hit5.extend(r["hit5"] for r in rows)
        all_mrr.extend(r["mrr"] for r in rows)
        all_leaked.extend(r["leaked"] for r in rows)

    return {
        "mode": mode,
        "overall_hit_at_5": round(sum(all_hit5) / max(1, len(all_hit5)), 4),
        "overall_mrr_at_5": round(sum(all_mrr) / max(1, len(all_mrr)), 4),
        "overall_stale_leak_rate": round(sum(all_leaked) / max(1, len(all_leaked)), 4),
        "p50_ms": round(float(np.percentile(all_lat_ms, 50)), 2),
        "p99_ms": round(float(np.percentile(all_lat_ms, 99)), 2),
        "by_category": cat_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kallima Agent Long-Term Memory Quality Benchmark (LoCoMo / 5-Category Ablation)"
    )
    parser.add_argument("--locomo-json", type=str, default=None, help="Path to official locomo10.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="kallima_locomo_bench_"))
    try:
        db = kallima.open(
            str(work / "store"),
            cache_dir=str(work / "cache"),
            fulltext_engine="tantivy-split-v2",
            vector_engine="flat-sq8-v1",
            wal_count_threshold=0,
            wal_bytes_threshold=0,
            auto_compact=False,
            auto_orphan_sweep=False,
        )
        ns = "agent_memory"
        if args.locomo_json:
            queries, _ = load_locomo_json_corpus(db, ns, args.locomo_json)
            dataset_name = f"LoCoMo ({args.locomo_json}, {len(queries)} queries)"
        else:
            queries, _ = build_offline_locomo_corpus(db, ns)
            dataset_name = f"LoCoMo-Style 5-Category Suite ({len(queries)} queries)"

        ablations = [
            ("Vector-Only Baseline", "vector_only"),
            ("Hybrid BM25+Vector Baseline", "hybrid_no_bitemp_no_graph"),
            ("Kallima Full (Bi-Temp+Graph+RRF+ACT-R)", "kallima_full"),
        ]
        reports = []
        for label, mode in ablations:
            rep = evaluate_ablation(db, ns, queries, mode, top_k=args.top_k)
            rep["label"] = label
            reports.append(rep)
        db.close()

        print(f"\n### Agent Long-Term Memory Benchmark — {dataset_name}\n")
        print("| System / Ablation | Overall Hit@5 | Overall MRR@5 | Stale/Expired Leak | P50 / P99 (ms) |")
        print("| :--- | ---: | ---: | ---: | ---: |")
        for r in reports:
            print(
                f"| {r['label']} | {r['overall_hit_at_5']*100:.1f}% | {r['overall_mrr_at_5']:.4f} | "
                f"{r['overall_stale_leak_rate']*100:.1f}% | {r['p50_ms']:.2f} / {r['p99_ms']:.2f} |"
            )

        print("\n#### Per-Category Breakdown (Hit@5 / Stale Leak)\n")
        cats = list(reports[0]["by_category"].keys())
        header = "| Category | " + " | ".join(r["label"] for r in reports) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in reports) + " |"
        print(header)
        print(sep)
        for c in cats:
            vals = " | ".join(
                f"{r['by_category'][c]['hit_at_5']*100:.1f}% (leak {r['by_category'][c]['stale_leak_rate']*100:.0f}%)"
                for r in reports
            )
            print(f"| {c} | {vals} |")

        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps({"dataset": dataset_name, "reports": reports}, indent=2),
                encoding="utf-8",
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
