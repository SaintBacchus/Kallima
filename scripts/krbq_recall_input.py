"""Prepare a verified single-segment Slice-63A replay from Issue #2 (NumPy and PyArrow)."""

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile
import zlib

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pyarrow.parquet as pq


TRAIN, QUERIES, LEAVES = 99_000, 1_000, 315
# https://github.com/SaintBacchus/Kallima/issues/2#issuecomment-8033212372
DIMENSIONS = {
    "bdf2a814a52f7ceef3ed3815267c4d59ed4b081e97546728d784447460304e54": 1024,
    "a73739a1e1e41446a407295404d26ceb05aa4f6a1c97e9cd214537eab3219107": 1536,
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def extract(blob, manifest, dim, output):
    check(len(manifest["segments"]) == 1, "expected one segment")
    ref = manifest["segments"][0]
    check(ref["size_bytes"] == len(blob) and ref["doc_count"] == TRAIN
          and not ref.get("deleted_count") and not ref.get("del_gen")
          and ref.get("vector_nlist", LEAVES) == LEAVES, "unexpected manifest")
    magic, version, pos, size, crc = struct.unpack_from("<4sIQII", blob, len(blob) - 24)
    check((magic, version) == (b"KSG2", 2) and pos + size + 24 == len(blob)
          and zlib.crc32(blob[pos:-24]) == crc, "invalid KSG2 footer")
    footer = json.loads(blob[pos:-24])
    meta = footer["meta"]
    check(meta["seg_id"] == ref["seg_id"] and meta["doc_count"] == meta["vector_count"] == TRAIN
          and meta["vector_dim"] == dim and meta["distance_metric"].lower() == "cosine"
          and meta["vector_engine"] == ref["vector_engine"] == "ivf-rabitq-v1", "segment mismatch")
    names = set()
    end = 0
    for entry in sorted(footer["entries"], key=lambda item: item["offset"]):
        name, start, length = entry["name"], entry["offset"], entry["compressed_len"]
        check(name not in names and end <= start <= start + length <= pos, "bad entry directory")
        names.add(name)
        end = start + length
        with memoryview(blob)[start:end] as data:
            check(zlib.crc32(data) == entry["crc32"], f"bad CRC for {name}")
            if name in ("vec.idx", "docs_vec.bin"):
                check(entry["encoding"] == "raw" and entry["raw_len"] == length, "expected raw")
                (output / name).write_bytes(data)
    check({"vec.idx", "docs_vec.bin", "docs.kcol"} <= names, "missing KSG2 entry")


def physical_ids(idx, dim):
    h = struct.unpack_from("<4sHBBIIIIQQQQQQII", idx)
    check(h[:5] == (b"KRBQ", 1, 4, 1, dim) and h[6:8] == (TRAIN, LEAVES)
          and h[-2] == 15 and h[5] == 1 << (dim - 1).bit_length(), "bad KRBQ header")
    directory, cursor, table = h[11:14]
    tail = table + 4 * (TRAIN + 1)
    offsets = np.frombuffer(idx[table:tail], dtype="<u4").tolist()
    check(len(offsets) == TRAIN + 1 and offsets[0] == 0 and tail + offsets[-1] + 8 * TRAIN == len(idx)
          and all(x < y for x, y in zip(offsets, offsets[1:])), "bad ID table")
    reverse = np.frombuffer(idx[-8 * TRAIN:], dtype="<u4").reshape(TRAIN, 2)
    count = 0
    for pid in range(LEAVES):
        start, size, n = struct.unpack_from("<QII", idx, directory + 16 * pid)
        check(start == cursor and start + size <= table and
              size == n * 16 + ((n + 15) // 16) * 8 * h[5], "bad leaf directory")
        slots = np.frombuffer(idx[start:start + 4 * n], dtype="<u4")
        check(np.all(slots < TRAIN) and np.all(reverse[slots, 0] == pid)
              and np.array_equal(reverse[slots, 1], np.arange(n)), "bad reverse slot mapping")
        count += n
        cursor += size
    check(count == TRAIN and cursor == table, "incomplete index")
    return [idx[tail+x:tail+y].decode() for x, y in zip(offsets, offsets[1:])]


def unit(vectors):
    norms = np.sqrt(np.sum(vectors * vectors, axis=1, dtype=np.float32))
    check(np.isfinite(norms).all() and (norms > 0).all(), "invalid embedding")
    return vectors / norms[:, None]


def verify_source(file, output, dim, ids, train):
    pq_file = pq.ParquetFile(file)
    check(pq_file.metadata.num_rows == TRAIN + QUERIES, "unexpected source size")
    slots = {name: slot for slot, name in enumerate(ids)}
    check(len(slots) == TRAIN, "duplicate segment ID")
    path = output / "docs_vec.bin"
    with path.open("rb") as f:
        check(struct.unpack("<4sIIII", f.read(20)) == (b"KDVC", 1, dim, TRAIN, TRAIN)
              and np.array_equal(np.fromfile(f, dtype="<i4", count=TRAIN), np.arange(TRAIN))
              and path.stat().st_size == 20 + 4 * TRAIN * (1 + dim), "invalid KDVC layout")
    raw = np.memmap(path, "<f4", "r", offset=20 + 4 * TRAIN, shape=(TRAIN, dim))
    queries = np.empty((QUERIES, dim), dtype="<f4")
    slot_by_row = np.empty(TRAIN, dtype=np.int64)
    seen_ids, seen_vectors = set(), set()
    row = 0
    for batch in pq_file.iter_batches(batch_size=512, columns=["_id", "emb"], use_threads=False):
        emb = batch.column("emb")
        check(emb.null_count == 0 and np.all(emb.value_lengths().to_numpy() == dim), "bad dimension")
        vectors = emb.flatten().to_numpy().reshape(batch.num_rows, dim).astype("<f4", copy=False)
        count = min(max(TRAIN - row, 0), batch.num_rows)
        names = list(map(str, batch.column("_id").to_pylist()))
        for i, name in enumerate(names):
            check(name not in seen_ids, "duplicate ID or query leak")
            seen_ids.add(name)
            digest = hashlib.sha256(vectors[i]).digest()
            check(i < count or digest not in seen_vectors, "duplicate query vector or training leak")
            seen_vectors.add(digest)
        if count:
            batch_slots = [slots[name] for name in names[:count]]
            check(raw[batch_slots].tobytes() == vectors[:count].tobytes(), "KDVC vector mismatch")
            slot_by_row[row:row+count] = batch_slots
            train[row:row+count] = unit(vectors[:count])
        if count < batch.num_rows:
            queries[row+count-TRAIN:row+batch.num_rows-TRAIN] = vectors[count:]
        row += batch.num_rows
    check(row == TRAIN + QUERIES, "missing source rows")
    return slot_by_row, queries


def write_queries(output, train, queries, ids, slots):
    # True ranking is computed inside each visible set, with ID ordering for equal scores.
    rank = np.empty(TRAIN, dtype=np.int64)
    rank[sorted(range(TRAIN), key=lambda row: ids[slots[row]])] = np.arange(TRAIN)
    rows = np.arange(TRAIN)
    masks = (rows, rows[rows % 10 < 2], rows[rows % 100 == 0])
    with (output / "queries.jsonl").open("w", encoding="utf-8") as out:
        for start in range(0, QUERIES, 100):
            scores = unit(queries[start:start+100]) @ train.T
            check(np.isfinite(scores).all(), "non-finite cosine")
            for index, scores_row in enumerate(scores, start):
                truth = []
                for mask in masks:
                    order = np.lexsort((rank[mask], -scores_row[mask]))[:10]
                    truth.append(slots[mask[order]].tolist())
                record = dict(index=index, vector=queries[index].tolist(), truth=truth)
                print(json.dumps(record, separators=(",", ":")), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "manifest", "segment", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    check(not args.output.exists(), "choose a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_bytes())
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch, args.parquet.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
        dim = DIMENSIONS.get(digest.hexdigest())
        check(dim is not None, "expected an original Parquet file from Issue #2")
        src.seek(0)
        out = Path(scratch) / "replay"
        out.mkdir()
        with args.segment.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
            extract(blob, manifest, dim, out)
        with (out / "vec.idx").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as idx:
            ids = physical_ids(idx, dim)
        train = np.memmap(Path(scratch) / "unit.f32", "<f4", "w+", shape=(TRAIN, dim))
        slots, queries = verify_source(src, out, dim, ids, train)
        meta = dict(ids=ids, rows=np.argsort(slots).tolist())
        if manifest.get("column_catalog"):
            meta["column_catalog"] = manifest["column_catalog"]
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        write_queries(out, train, queries, ids, slots)
        del train
        out.rename(args.output)


if __name__ == "__main__":
    main()
