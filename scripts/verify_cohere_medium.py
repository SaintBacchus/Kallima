"""Validate VectorDBBench Cohere Medium, ID mapping and cosine neighbors in one pass.

The input files are the official shuffle_train.parquet, test.parquet and
neighbors.parquet. This tool never downloads input or creates substitute rows.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

N, Q, DIM = 1_000_000, 1_000, 768


def column(file, allowed):
    choices = [name for name in allowed if name in file.schema_arrow.names]
    if len(choices) != 1:
        raise ValueError(f"expected one of {allowed}, found {choices}")
    return choices[0]


def blocks(file, dim=DIM):
    ident = column(file, ["id", "doc_id", "idx"])
    vec = column(file, ["emb", "embedding", "vector", "vec"])
    for batch in file.iter_batches(2048, columns=[ident, vec]):
        ids = batch.column(ident).to_numpy(zero_copy_only=False)
        if ids.dtype.kind not in "iu":
            raise ValueError("expected integer IDs")
        values = batch.column(vec)
        if values.null_count:
            raise ValueError("null vector")
        flat = values.flatten().to_numpy(zero_copy_only=False)
        if len(flat) != len(ids) * dim or (
            hasattr(values, "value_lengths") and
            not np.all(values.value_lengths().to_numpy() == dim)
        ):
            raise ValueError("unexpected vector dimension")
        x = np.asarray(flat, dtype=np.float32).reshape(len(ids), dim)
        norms = np.linalg.norm(x, axis=1)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("invalid cosine input")
        yield ids, x / norms[:, None]


def verify(root, samples, n=N, q=Q, dim=DIM):
    files = {}
    hashes = {}
    for name, rows in (("shuffle_train", n), ("test", q), ("neighbors", q)):
        path = root / (name + ".parquet")
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                checksum.update(chunk)
        hashes[name] = checksum.hexdigest()
        file = files[name] = pq.ParquetFile(path)
        if file.metadata.num_rows != rows:
            raise ValueError(f"{name} expected {rows} rows")
    if not 1 <= samples <= q:
        raise ValueError("invalid oracle sample count")
    queries = {int(i): x for ids, vectors in blocks(files["test"], dim)
               for i, x in zip(ids, vectors, strict=True)}
    if len(queries) != q:
        raise ValueError("duplicate query ID")
    neighbors = files["neighbors"]
    key = column(neighbors, ["id", "query_id", "idx"])
    field = column(neighbors, ["neighbors_id", "neighbors", "ids", "gt"])
    gold = {}
    for row in neighbors.read(columns=[key, field]).to_pylist():
        if type(row[key]) is not int or not isinstance(row[field], list):
            raise ValueError("expected integer query ID and list of neighbor IDs")
        top10 = row[field][:10]
        if not all(type(i) is int and -(1 << 63) <= i < 1 << 63 for i in top10):
            raise ValueError("expected signed 64-bit neighbor IDs")
        gold[row[key]] = top10
    if set(gold) != set(queries) or any(len(set(row)) != 10 for row in gold.values()):
        raise ValueError("invalid query mapping or incomplete Top-10")
    keys = sorted(queries)
    selected = [keys[i] for i in np.linspace(0, q-1, samples, dtype=int)]
    targets = np.stack([queries[i] for i in selected])
    top = [[] for _ in selected]
    # One array of external IDs instead of a resident matrix or Python set of 1M keys.
    all_ids = np.empty(n, np.int64)
    offset = 0
    for ids, vectors in blocks(files["shuffle_train"], dim):
        if ids.max() > np.iinfo(np.int64).max:
            raise ValueError("training ID exceeds i64")
        all_ids[offset:offset+len(ids)] = ids
        offset += len(ids)
        for j, scores in enumerate(targets @ vectors.T):
            best = np.lexsort((ids, -scores))[:10]
            top[j] = sorted(top[j]+[(-float(scores[k]), int(ids[k])) for k in best])[:10]
    all_ids.sort()
    if offset != n or np.any(all_ids[:-1] == all_ids[1:]):
        raise ValueError("training ID mismatch")
    want = np.array(list(gold.values()), dtype=np.int64)
    if not np.all(np.isin(want, all_ids, kind="sort")):
        raise ValueError("unknown neighbor ID")
    for key, result in zip(selected, top, strict=True):
        if {i for _, i in result} != set(gold[key]):
            raise ValueError(f"official neighbors differ at query {key}, check ID mapping and ties")
    return dict(rows=n, queries=q, dimensions=dim, exact_checks=selected, sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.samples), indent=2))
