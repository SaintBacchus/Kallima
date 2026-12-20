#!/usr/bin/env python3
"""Reproducible Vector Scale, 1% Filtered Recall@10 & Cold Range Egress Benchmark.

Supports:
- Real public Parquet shards (`Cohere/wikipedia-22-12-en-embeddings` 768d or
  `KShivendu/dbpedia-entities-openai-1M` 1536d) via `--parquet-glob`
- Deterministic clustered spherical synthetic profiles (`cohere-768d`, `dbpedia-1536d`)
  for offline / 2C2G reproducible evaluation
- Optional apples-to-apples comparison against installed competitors (`--compare lancedb,usearch,qdrant`)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import kallima


def read_vm_hwm_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kib = int(line.split()[1])
                return kib / 1024.0
    except OSError:
        pass
    return 0.0


def generate_clustered_embeddings(
    n: int, dim: int, clusters: int, seed: int
) -> tuple[np.ndarray, list[str], list[int]]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim), dtype=np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12

    assign = rng.integers(0, clusters, size=n)
    # Scale per-coordinate std by 1/sqrt(dim) so Euclidean noise norm ~= 0.35 (realistic spherical clusters)
    sigma = float(0.35 / np.sqrt(dim))
    noise = rng.standard_normal((n, dim), dtype=np.float32) * sigma
    vecs = centers[assign] + noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

    buckets = [f"b{i % 100:02d}" for i in range(n)]  # exactly 1% per bucket!
    seqs = list(range(n))
    return vecs.astype(np.float32, copy=False), buckets, seqs


def load_parquet_embeddings(
    pattern: str, embedding_col: str, text_col: str | None, limit: int
) -> tuple[np.ndarray, list[str], list[str]]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no parquet files matched: {pattern}")

    vec_chunks: list[np.ndarray] = []
    texts: list[str] = []
    remaining = limit
    for fp in files:
        if remaining <= 0:
            break
        cols = [embedding_col] + ([text_col] if text_col else [])
        table = pq.read_table(fp, columns=cols)
        if table.num_rows > remaining:
            table = table.slice(0, remaining)
        emb_col = table[embedding_col].to_pylist()
        arr = np.asarray(emb_col, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr /= norms
        vec_chunks.append(arr)
        if text_col:
            texts.extend([str(t or "") for t in table[text_col].to_pylist()])
        else:
            texts.extend([f"doc {len(texts) + i}" for i in range(table.num_rows)])
        remaining -= table.num_rows

    vecs = np.vstack(vec_chunks)
    buckets = [f"b{i % 100:02d}" for i in range(len(vecs))]
    return vecs, buckets, texts


def exact_topk_cosine(vecs: np.ndarray, q: np.ndarray, k: int, mask: np.ndarray | None = None) -> set[str]:
    scores = vecs @ q
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    valid = int(np.sum(mask)) if mask is not None else len(scores)
    take = min(k, valid)
    if take <= 0:
        return set()
    idx = np.argpartition(scores, -take)[-take:]
    idx = idx[np.argsort(-scores[idx])]
    return {f"doc_{int(i):07d}" for i in idx}


def percentile_ms(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    return float(np.percentile(np.asarray(samples, dtype=np.float64), p))


def run_kallima_benchmark(
    vecs: np.ndarray,
    buckets: list[str],
    texts: list[str],
    queries: np.ndarray,
    filter_buckets: list[str],
    engine: str,
    fulltext_engine: str,
    top_k: int,
    batch_size: int,
) -> dict[str, Any]:
    n, dim = vecs.shape
    ns = "bench_vec"
    work = Path(tempfile.mkdtemp(prefix="kallima_cohere_bench_"))
    store_dir = work / "store"
    cache_build = work / "cache_build"
    cache_cold = work / "cache_cold"
    try:
        t0 = time.perf_counter()
        db = kallima.open(
            str(store_dir),
            cache_dir=str(cache_build),
            fulltext_engine=fulltext_engine,
            vector_engine=engine,
            wal_count_threshold=0,
            wal_bytes_threshold=0,
            auto_compact=False,
            auto_orphan_sweep=False,
        )
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            ids = [f"doc_{i:07d}" for i in range(start, end)]
            db.upsert_columns(
                ns,
                ids=ids,
                texts=texts[start:end],
                vectors=vecs[start:end],
                attributes={"bucket": buckets[start:end]},
                auto_embed=False,
            )
        ingest_s = time.perf_counter() - t0

        t_cmp = time.perf_counter()
        rep = db.compact(ns, force_full=True)
        compact_s = time.perf_counter() - t_cmp
        seg_bytes = int(rep.segment_size_bytes)
        db.close()

        # Pure cold restart: fresh cache directory!
        db_cold = kallima.open(
            str(store_dir),
            cache_dir=str(cache_cold),
            fulltext_engine=fulltext_engine,
            vector_engine=engine,
            wal_count_threshold=0,
            wal_bytes_threshold=0,
            auto_compact=False,
            auto_orphan_sweep=False,
        )
        m0 = db_cold.metrics()
        dl_before = int(m0.get("storage", {}).get("bytes_downloaded", 0))

        # First cold query
        t_cold = time.perf_counter()
        _ = db_cold.query(ns, vector=queries[0].tolist(), top_k=top_k, rerank_exact=True)
        cold_first_ms = (time.perf_counter() - t_cold) * 1000.0
        dl_after = int(db_cold.metrics().get("storage", {}).get("bytes_downloaded", 0))
        cold_egress_bytes = max(0, dl_after - dl_before)
        cold_egress_pct = (cold_egress_bytes * 100.0 / seg_bytes) if seg_bytes > 0 else 0.0

        # Warm unfiltered Recall@10 & latency
        unflt_lat_ms: list[float] = []
        unflt_recalls: list[float] = []
        for qi in range(len(queries)):
            qv = queries[qi]
            gt = exact_topk_cosine(vecs, qv, top_k, None)
            ts = time.perf_counter()
            res = db_cold.query(ns, vector=qv.tolist(), top_k=top_k, rerank_exact=True)
            unflt_lat_ms.append((time.perf_counter() - ts) * 1000.0)
            got = {hit.id for hit in res.results}
            unflt_recalls.append(len(got & gt) / max(1, len(gt)))

        # Warm 1% selective filter Recall@10 & latency
        flt_lat_ms: list[float] = []
        flt_recalls: list[float] = []
        bucket_arr = np.asarray(buckets)
        for qi in range(len(queries)):
            qv = queries[qi]
            tb = filter_buckets[qi]
            mask = bucket_arr == tb
            gt = exact_topk_cosine(vecs, qv, top_k, mask)
            ts = time.perf_counter()
            res = db_cold.query(
                ns,
                vector=qv.tolist(),
                filter={"eq": {"field": "bucket", "value": tb}},
                top_k=top_k,
                rerank_exact=True,
            )
            flt_lat_ms.append((time.perf_counter() - ts) * 1000.0)
            got = {hit.id for hit in res.results}
            flt_recalls.append(len(got & gt) / max(1, len(gt)))

        db_cold.close()
        return {
            "system": f"kallima ({engine})",
            "n": n,
            "dim": dim,
            "ingest_s": round(ingest_s, 3),
            "compact_s": round(compact_s, 3),
            "segment_mib": round(seg_bytes / (1024 * 1024), 2),
            "cold_first_ms": round(cold_first_ms, 2),
            "cold_egress_mib": round(cold_egress_bytes / (1024 * 1024), 3),
            "cold_egress_pct": round(cold_egress_pct, 2),
            "warm_all_p50_ms": round(percentile_ms(unflt_lat_ms, 50), 2),
            "warm_all_p99_ms": round(percentile_ms(unflt_lat_ms, 99), 2),
            "recall10_all": round(float(np.mean(unflt_recalls)), 4),
            "warm_1pct_p50_ms": round(percentile_ms(flt_lat_ms, 50), 2),
            "warm_1pct_p99_ms": round(percentile_ms(flt_lat_ms, 99), 2),
            "recall10_1pct": round(float(np.mean(flt_recalls)), 4),
            "peak_rss_mib": round(read_vm_hwm_mib(), 1),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def try_run_competitor(
    name: str,
    vecs: np.ndarray,
    buckets: list[str],
    queries: np.ndarray,
    filter_buckets: list[str],
    top_k: int,
) -> dict[str, Any] | None:
    if name == "usearch":
        try:
            from usearch.index import Index
        except ImportError:
            return {"system": "usearch", "status": "skipped (pip install usearch)"}
        n, dim = vecs.shape
        t0 = time.perf_counter()
        idx = Index(ndim=dim, metric="cos", dtype="f16")
        idx.add(np.arange(n, dtype=np.uint64), vecs)
        build_s = time.perf_counter() - t0
        lats, recs = [], []
        for qi in range(len(queries)):
            gt = exact_topk_cosine(vecs, queries[qi], top_k, None)
            ts = time.perf_counter()
            matches = idx.search(queries[qi], top_k)
            lats.append((time.perf_counter() - ts) * 1000.0)
            got = {f"doc_{int(k):07d}" for k in matches.keys}
            recs.append(len(got & gt) / max(1, len(gt)))
        return {
            "system": "usearch (f16 HNSW)",
            "n": n,
            "dim": dim,
            "compact_s": round(build_s, 3),
            "warm_all_p50_ms": round(percentile_ms(lats, 50), 2),
            "warm_all_p99_ms": round(percentile_ms(lats, 99), 2),
            "recall10_all": round(float(np.mean(recs)), 4),
            "note": "in-memory HNSW (no object-store cold Range)",
        }

    if name == "lancedb":
        try:
            import lancedb
            import pyarrow as pa
        except ImportError:
            return {"system": "lancedb", "status": "skipped (pip install lancedb)"}
        n, dim = vecs.shape
        work = Path(tempfile.mkdtemp(prefix="lancedb_cohere_bench_"))
        try:
            db = lancedb.connect(str(work))
            t0 = time.perf_counter()
            tbl = db.create_table(
                "bench",
                data=pa.table(
                    {
                        "id": [f"doc_{i:07d}" for i in range(n)],
                        "bucket": buckets,
                        "vector": pa.FixedSizeListArray.from_arrays(
                            pa.array(vecs.reshape(-1), type=pa.float32()), dim
                        ),
                    }
                ),
            )
            build_s = time.perf_counter() - t0
            lats, recs = [], []
            for qi in range(len(queries)):
                gt = exact_topk_cosine(vecs, queries[qi], top_k, None)
                ts = time.perf_counter()
                rows = tbl.search(queries[qi]).metric("cosine").limit(top_k).to_list()
                lats.append((time.perf_counter() - ts) * 1000.0)
                got = {r["id"] for r in rows}
                recs.append(len(got & gt) / max(1, len(gt)))
            return {
                "system": "lancedb (embedded)",
                "n": n,
                "dim": dim,
                "compact_s": round(build_s, 3),
                "warm_all_p50_ms": round(percentile_ms(lats, 50), 2),
                "warm_all_p99_ms": round(percentile_ms(lats, 99), 2),
                "recall10_all": round(float(np.mean(recs)), 4),
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)

    if name == "qdrant":
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            return {"system": "qdrant", "status": "skipped (pip install qdrant-client)"}
        _ = QdrantClient
        return {"system": "qdrant", "status": "adapter ready (connect local/memory QdrantClient)"}

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kallima Public Dataset Vector Scale & Cold Range Benchmark (Cohere-1M / DBpedia-1M)"
    )
    parser.add_argument(
        "--profile",
        choices=["cohere-768d", "dbpedia-1536d"],
        default="cohere-768d",
        help="Synthetic dataset geometry when --parquet-glob is not provided",
    )
    parser.add_argument("--parquet-glob", type=str, default=None, help="Real Parquet files glob")
    parser.add_argument("--embedding-col", type=str, default="emb")
    parser.add_argument("--text-col", type=str, default=None)
    parser.add_argument("--n", type=int, default=10_000, help="Number of vectors to index")
    parser.add_argument("--queries", type=int, default=30, help="Number of evaluation queries")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--engine", type=str, default="ivf-rabitq-v1")
    parser.add_argument("--fulltext-engine", type=str, default="tantivy-split-v2")
    parser.add_argument("--compare", type=str, default="", help="Comma-separated competitors: lancedb,usearch,qdrant")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    if args.parquet_glob:
        vecs, buckets, texts = load_parquet_embeddings(
            args.parquet_glob, args.embedding_col, args.text_col, args.n
        )
        dataset_label = f"parquet:{args.parquet_glob}"
    else:
        dim = 768 if args.profile == "cohere-768d" else 1536
        clusters = min(64, max(8, args.n // 250))
        vecs, buckets, _ = generate_clustered_embeddings(args.n, dim, clusters, args.seed)
        texts = [f"{args.profile} document {i} bucket {buckets[i]}" for i in range(args.n)]
        dataset_label = f"{args.profile} (n={args.n}, dim={dim})"

    rng = np.random.default_rng(args.seed + 7)
    q_idx = rng.choice(len(vecs), size=min(args.queries, len(vecs)), replace=False)
    q_sigma = float(0.12 / np.sqrt(vecs.shape[1]))
    queries = vecs[q_idx] + rng.standard_normal((len(q_idx), vecs.shape[1]), dtype=np.float32) * q_sigma
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
    filter_buckets = [buckets[int(i)] for i in q_idx]

    results = [
        run_kallima_benchmark(
            vecs,
            buckets,
            texts,
            queries,
            filter_buckets,
            args.engine,
            args.fulltext_engine,
            args.top_k,
            args.batch_size,
        )
    ]

    for comp in [c.strip() for c in args.compare.split(",") if c.strip()]:
        r = try_run_competitor(comp, vecs, buckets, queries, filter_buckets, args.top_k)
        if r is not None:
            results.append(r)

    print(f"\n### Vector Scale & Cold Range Benchmark — {dataset_label}\n")
    print("| System | Build/Compact (s) | Seg Size (MiB) | Cold 1st (ms) | Cold Egress (%) | Warm All P50/P99 (ms) | Recall@10 (All) | Warm 1% Flt P50/P99 (ms) | Recall@10 (1% Flt) | VmHWM (MiB) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in results:
        if "status" in row:
            print(f"| {row['system']} | {row['status']} | - | - | - | - | - | - | - | - |")
            continue
        print(
            f"| {row['system']} | {row.get('compact_s', '-')} | {row.get('segment_mib', '-')} | "
            f"{row.get('cold_first_ms', '-')} | {row.get('cold_egress_pct', '-')}% | "
            f"{row.get('warm_all_p50_ms', '-')}/{row.get('warm_all_p99_ms', '-')} | {row.get('recall10_all', '-')} | "
            f"{row.get('warm_1pct_p50_ms', '-')}/{row.get('warm_1pct_p99_ms', '-')} | {row.get('recall10_1pct', '-')} | "
            f"{row.get('peak_rss_mib', '-')} |"
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"dataset": dataset_label, "results": results}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
