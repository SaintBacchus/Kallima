"""Reconcile a 10M local-KDVC, cold-ANN trial from its archived relay logs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import sys

if __package__:
    from .attribution import attribute
    from .run import digest, require
    from .verify import CLASSES, partition, read
else:
    from attribution import attribute
    from run import digest, require
    from verify import CLASSES, partition, read

MATRIX = "dfc465421d082a5fa23d393c79db916e39960d112e69b715fe9748b944ac0455"
INPUTS = "5cdef377080757d623afcb59d4a79e558aedf0961e430e5e3605277e3f6a6698"
CORPUS = "169c10d4bcd75f5fe7d55e721fe9fd7970a40080801056290517a5e38459c51d"
SIZE = 13_200_020
N = 10_000_000
CASES = {"pv": ["point", "vector", "point"], "ph": ["point", "hybrid"]}
QUERY = {"point": 0, "vector": 2, "hybrid": 3}
PARTS = ("ann_header", "ann_centroids", "ann_directory", "ann_leaves", "ann_ids")
PROFILE = ("candidates_stage1", "reranked_exact", "partitions_probed", "partitions_fetched",
           "partitions_cache_hit", "ivf_base_gap_bytes", "ivf_extra_gap_bytes", "range_peak_inflight",
           "range_peak_bytes", "total_us", "prepare_phase_us", "query_phase_us", "fetch_phase_us",
           "rerank_cpu_us", "rerank_io_us", "cpu_queue_wait_us", "io_queue_wait_us")


def schedule(trial):
    for group in CASES:
        for arm in (("after", "before") if trial == 2 else ("before", "after")):
            yield group, arm


def path_for(key):
    require(re.fullmatch(r"ns/docs/segments/[0-9A-Z]{26}\.kseg", key), "wrong segment path")
    return f"ns/docs/seg_{Path(key).stem}/docs_vec.bin"


def full_coverage(intervals, entries):
    """Several small requests can also download the whole index."""
    full = 0
    for key, spans in intervals.items():
        cursor, end = entries[key]["entries"]["vec.idx"]
        for lo, hi in sorted(spans):
            if lo > cursor:
                break
            cursor = max(cursor, hi)
        full += cursor == end
    return full


def ann(events, entries, cumulative):
    charges = dict.fromkeys(PARTS, 0)
    spans = defaultdict(list)
    for event in events:
        if not event["alias"] or not event["size"]:
            continue
        key = event["key"]
        edges = entries[key]["krbq_edges"]
        start = int(event["span"][6:].split("-")[0]) if event["span"] else 0
        end = start + event["size"]
        if start >= edges[-1] or end <= edges[0]:
            continue
        interval = (max(start, edges[0]), min(end, edges[-1]))
        spans[key].append(interval)
        cumulative[key].append(interval)
        for name, lo, hi in zip(PARTS, edges[:-1], edges[1:], strict=True):
            charges[name] += max(0, min(end, hi) - max(start, lo))
    return dict(ann_segments=len(spans), full_segments=full_coverage(spans, entries),
                ann_requests=sum(map(len, spans.values())), **charges)


def unpack(data):
    vec = struct.unpack("<32f", bytes.fromhex(data))
    require(all(map(math.isfinite, vec)), "invalid f32 values")
    return vec


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


def check_result(op, query, cfg, vectors):
    hits = op["hits"]
    source = f'd{query["source"]:012d}'
    require(op["query_id"] == source, "wrong question")
    if op["kind"] == "point":
        require(hits == [{"id": source, "text": sha256(query["text"].encode()).hexdigest(),
                         "vector": cfg["query_vectors"][source]}], "point result")
        return
    require(len(hits) == len({h["id"] for h in hits}) == 10, "ranked cardinality")
    require(all(a["score"] >= b["score"] for a, b in zip(hits, hits[1:])), "ranking order")
    q = unpack(cfg["query_vectors"][source])
    for h in hits:
        require(re.fullmatch(r"d\d{12}", h["id"]) and int(h["id"][1:]) < N and
                len(bytes.fromhex(h["text"])) == 32 and math.isfinite(h["score"]), "bad hit")
        s = h["vector_score"]
        if s is not None:
            v = unpack(vectors[h["id"]])
            require(abs(dot(q, v)/math.sqrt(dot(q, q)*dot(v, v))-s) < 4e-5, "wrong cosine")
        else:
            require(op["kind"] == "hybrid" and h["bm25_score"] is not None, "missing score")


def verify(root, rounds=3):
    case = read(root/"case.json")
    for k, v in read(Path(__file__).with_name("settings.json")).items():
        require(v == case[k], "settings drift")
    require(case["sdk"]["before"] != case["sdk"]["after"], "identical SDKs")
    for file in ("entry-map.json", "layout.json", "template.json", "inputs.json"):
        require(digest(root/file) == case["files"][file], ("changed evidence", file))
    entries, layout, template, queries = [read(root/f) for f in
                                        ("entry-map.json", "layout.json", "template.json", "inputs.json")]
    require(case["files"]["inputs.json"] == INPUTS and layout["embeddings_sha256"] == MATRIX and
            layout["corpus_sha256"] == CORPUS and layout["rows"] == N and
            layout["objects"].keys() == entries.keys() and len(entries) == 100 and
            {o["shard"] for o in entries.values()} == set(range(100)), "input drift")
    require(template.keys() == {path_for(k) for k in entries}, "incomplete KDVC inventory")
    for path, obj in entries.items():
        dv = template[path_for(path)]
        require(dv["size"] == SIZE and dv["etag"] == layout["objects"][path]["etag"].strip('"')
                and len(bytes.fromhex(dv["sha256"])) == 32, "wrong sidecar")
        edges = obj["krbq_edges"]
        require(len(edges) == 6 and list(sorted(set(edges))) == edges
                and [edges[0], edges[-1]] == obj["entries"]["vec.idx"]
                and all(obj[k] == layout["objects"][path][k] for k in ("size", "shard", "sha256")),
                "wrong KRBQ intervals")
    rows, reference, cursor = [], {}, 0
    for trial in range(1, rounds+1):
        for group, arm in schedule(trial):
            cumulative = defaultdict(list)
            passes = [(group, CASES[group])]
            if group == "pv":
                passes.append(("reopen", ["point"]))
            for name, ops in passes:
                stem = f"r{trial}-{name}-{arm}"
                log = read(root/(stem+".json"))
                require(log["sdk"] == case["sdk"][arm] and
                        log["initial_kdvc"] == case["files"]["template.json"], ("cache or SDK", stem))
                require(log["initial_others"] == 0 if name != "reopen" else log["initial_others"] > 0,
                        ("wrong cache state", stem))
                wire = [json.loads(line) for line in (root/(stem+".wire")).read_text().splitlines()]
                expected = [(i, k, r) for i, k in enumerate(ops) for r in (False, True)]
                for ((op, events), (i, kind, repeat)) in zip(partition(log["samples"], wire), expected, strict=True):
                    ctx = stem, i, repeat
                    require(op["start_ns"] >= cursor and op["kind"] == kind and op["repeat"] is repeat,
                            ("trial order", ctx))
                    cursor = op["end_ns"]
                    query = queries["queries"][QUERY[kind]]
                    check_result(op, query, case, log["vectors"])
                    p = op["profile"]
                    fingerprint = (op["hits"], p and (p["candidates_stage1"], p["reranked_exact"]))
                    require(fingerprint == reference.setdefault(kind, fingerprint), ("changed answers or counts", ctx))
                    stats = attribute(events, entries)
                    methods = Counter(stats["methods"])
                    sizes = {k: stats["by_class"].get(k, 0) for k in CLASSES}
                    a = ann(events, entries, cumulative)
                    require(methods["LIST"] == 1 and sum(sizes.values()) == stats["download"] and
                            sum(a[k] for k in PARTS) == sizes["vec.idx"], ("accounting", ctx))
                    require(not sum(sizes[k] for k in ("kdvc_slots", "kdvc_header", "kdvc_raw")),
                            ("unexpected remote KDVC", ctx))
                    if kind == "point":
                        require(p is None and not a["ann_requests"] and not sizes["ft.idx"]
                                and (not repeat or stats["requests"] == 1), ("point I/O", ctx))
                    else:
                        require(p["cache_status"] in ("cold", "warm", "hot") and p["result_count"] == 10 and
                                0 < p["reranked_exact"] <= p["candidates_stage1"], ("profile", ctx))
                        if not repeat:
                            require(a["ann_segments"] == 100 and a["ann_leaves"] > 0, ("ANN cold coverage", ctx))
                            if arm == "before":
                                require(a["full_segments"] == 100, ("eager baseline not reproduced", ctx))
                    if arm == "after":
                        require(full_coverage(cumulative, entries) == 0 and not op["local_indices"],
                                ("candidate loaded complete index", ctx))
                    wall = (op["end_ns"] - op["start_ns"]) // 1000
                    stage = {k: p[k] if p else None for k in PROFILE}
                    residual = None
                    if p:
                        residual = p["total_us"] - sum(p[k+"_phase_us"] for k in ("query", "fetch", "prepare"))
                        require(0 <= residual <= p["total_us"] <= wall, ("profile overlap", ctx))
                    after = op["after"]
                    mem = after["kib"]
                    rows.append(dict(trial=trial, group=name, arm=arm, step=i, kind=kind, repeat=int(repeat),
                                     cache=p["cache_status"] if p else "", requests=stats["requests"],
                                     download=stats["download"], wall_us=wall, residual_us=residual,
                                     cpu_us=(after["cpu_ns"]-op["before"]["cpu_ns"])//1000,
                                     http_union_us=stats["http_union_ns"]//1000, hwm_kib=mem["VmHWM"],
                                     rss_kib=mem["VmRSS"], anon_kib=mem["RssAnon"], file_kib=mem["RssFile"],
                                     logical=after["logical"], allocated=after["allocated"],
                                     engine_peak=op["memory"]["peak_bytes"], engine_used=op["memory"]["used_bytes"],
                                     local_indices=op["local_indices"],
                                     **{k: methods[k] for k in ("GET", "RANGE", "LIST", "HEAD")},
                                     **stage, **sizes, **a))
    return rows


def emit(rows):
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true",
                        help="only replay the first matched round of the rejected trial")
    args = parser.parse_args()
    emit(verify(args.root, rounds=1 if args.pilot else 3))
