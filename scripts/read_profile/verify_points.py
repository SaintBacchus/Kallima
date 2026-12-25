"""Reconcile the Slice-93/94 point-read evidence without contacting an object store."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

if __package__:
    from .attribution import attribute
    from .run import digest, require
    from .verify import CLASSES, partition, read
else:
    from attribution import attribute
    from run import digest, require
    from verify import CLASSES, partition, read

PROFILE = Path(__file__).resolve().parent
MATRIX_SHA256 = "dfc465421d082a5fa23d393c79db916e39960d112e69b715fe9748b944ac0455"
N = 10_000_000
INPUTS = {"first": [0], "last": [N-1], "missing": [N],
          "batch": [500, 99, 300, N, 200, 0, 500, 99, 25_600, N-1, 100]}
ROWS = sorted({i for case in INPUTS.values() for i in case if i < N})
CORPUS_SHA256 = "169c10d4bcd75f5fe7d55e721fe9fd7970a40080801056290517a5e38459c51d"


def key(i):
    return f"d{i:012d}"


def expected(w, op, vectors):
    return [dict(w["docs"][key(i)], **({} if vectors else {"vector": None}))
            for i in INPUTS[op] if i < N]


def plan(stage):
    # Each tuple gives its own cold process and cache, except reopen (same disk).
    for trial in (1, 2, 3):
        arms = ("after", "before") if trial == 2 else ("before", "after")
        for vectors in (True, False):
            for group, ops in [("hit", ["first", "last"]), ("miss", ["missing", "batch"])]:
                for arm in arms:
                    yield trial, vectors, group, arm, ops
            if stage == 94 and vectors:
                # A separate after-only control starts from exactly the same two misses as batch.
                yield trial, vectors, "serial", "after", ["missing", "batch"]


def stem(trial, vectors, group, arm):
    return f"r{trial}-v{int(vectors)}-{group}-{arm}"


def ranges(events, entries, op):
    """Recover every payload span by intersecting the wire with original physical coordinates."""
    target = {i for i in INPUTS[op] if i < N}
    required_pages, required_rows = set(), set()
    actual_pages, actual_rows, vec_segments = [], [], set()
    metadata, actual_metadata = set(), []
    for path, obj in entries.items():
        frames = obj["docs_frame_edges"]
        for i in target:
            if i % 100 != obj["shard"]:
                continue
            row = i // 100
            page = row // 256
            required_pages.add((path, frames[page+1], frames[page+2]))
            base, slots, data, _ = obj["kdvc_edges"]
            require(slots == base+20 and data == slots+400_000, "unexpected slot layout")
            metadata.add((path, base, slots))
            metadata.add((path, slots+4*row, slots+4*row+4))
            lo = data+row*128
            required_rows.add((path, lo, lo+128))
    for event in events:
        if not event["alias"] or not event["size"]:
            continue
        path = event["key"]
        start = int(event["span"][6:].split("-")[0]) if event["span"] else 0
        end = start+event["size"]
        obj = entries[path]
        edges = obj["docs_frame_edges"]
        dv, _, data, stop = obj["kdvc_edges"]
        if start < stop and end > dv:
            vec_segments.add(path)
        for a, b, dest in [(edges[1], edges[-2], actual_pages),
                           (dv, data, actual_metadata), (data, stop, actual_rows)]:
            if start < b and end > a:
                dest.append((path, max(a, start), min(b, end)))
    return required_pages, required_rows, actual_pages, actual_rows, vec_segments, metadata, actual_metadata


def exact(goal, got):
    def normalize(spans):
        merged = []
        for path, lo, hi in sorted(spans):
            if merged and merged[-1][0] == path and merged[-1][2] == lo:
                merged[-1] = path, merged[-1][1], hi
            else:
                merged.append((path, lo, hi))
        return merged
    return normalize(goal) == normalize(got)


def verify(folder, stage):
    case = read(folder/"case.json")
    for f, h in case["files"].items():
        path = (folder/f).resolve()
        require(path.is_relative_to(folder.resolve()) and digest(path) == h, ("evidence drift", f))
    require(case["inputs"] == INPUTS and case["stage"] == stage, "wrong protocol")
    require(case["sdk"]["before"] != case["sdk"]["after"], "identical SDKs")
    require(all(case[k] == v for k, v in read(PROFILE/"settings.json").items()), "configuration drift")
    layout, entries, w, corpus = [read(folder/(f+".json")) for f in ("layout", "entry-map", "witness", "corpus")]
    require(len(entries) == len(layout["objects"]) == layout["shard_count"] == 100 and layout["rows"] == N
            and set(o["shard"] for o in entries.values()) == set(range(100)), "fixture size")
    for path, obj in entries.items():
        segment = layout["objects"][path]
        require(all(segment[k] == obj[k] for k in ("shard", "size", "sha256"))
                and segment["rows"] == 100_000 and len(obj["docs_frame_edges"]) == 394
                and obj["kdvc_edges"][3]-obj["kdvc_edges"][2] == 128*100_000, "wrong physical map")
    require(w["matrix"] == MATRIX_SHA256 == layout["embeddings_sha256"] and set(w["docs"]) == {key(i) for i in ROWS}
            and digest(folder/"corpus.json") == CORPUS_SHA256 == w["corpus"] == layout["corpus_sha256"]
            and w["shards"] == {str(i%100): corpus["files"][i%100]["sha256"] for i in ROWS}, "source")
    for name, doc in w["docs"].items():
        require(name == doc["id"] and len(bytes.fromhex(doc["vector"])) == 128 and
                len(bytes.fromhex(doc["text"])) == 32, "witness shape")
    rows = []
    cursor = 0
    for trial, vectors, group, arm, ops in plan(stage):
        passes = [(group, ops)]
        if group == "hit" and vectors:
            passes.append(("reopen", ["first"]))
        for label, queries in passes:
            name = stem(trial, vectors, label, arm)
            log = read(folder/(name+".json"))
            require(log["sdk"] == case["sdk"][arm], "SDK mismatch")
            wire = [json.loads(s) for s in (folder/(name+".wire")).read_text().splitlines()]
            schedule = [(op, repeat) for op in queries for repeat in (False, True)]
            for ((sample, events), (op, repeat)) in zip(partition(log["samples"], wire), schedule, strict=True):
                state = ("hot" if repeat else "reopen" if label == "reopen" else
                         "cold" if op == queries[0] else "switch")
                calls = len(INPUTS[op]) if label == "serial" and op == "batch" else 1
                ctx = name, op, state
                require(sample["start_ns"] >= cursor and sample["requested"] == list(map(key, INPUTS[op]))
                        and sample["op"] == op and sample["vectors"] == vectors and sample["repeat"] == repeat
                        and sample["calls"] == calls, ("schedule", ctx))
                cursor = sample["end_ns"]
                require(sample["result"] == expected(w, op, vectors), ("order/text/vector", ctx))
                if state == "cold":
                    require(sample["before"]["logical"] == 0, ("dirty cold cache", ctx))
                stats = attribute(events, entries)
                methods = Counter(stats["methods"])
                require(methods["LIST"] == calls, ("strong read", ctx))
                if repeat:
                    require(stats["requests"] == calls, ("hot reads should only LIST", ctx, methods))
                sizes = {k: stats["by_class"].get(k, 0) for k in CLASSES}
                require(sum(sizes.values()) == stats["download"], ("accounting", ctx))
                pages, raw, got_pages, got_raw, vec_segments, meta, got_meta = ranges(events, entries, op)
                if arm == "after":
                    require(not sizes["ft.idx"] and not sizes["vec.idx"], ("unrequested index", ctx))
                    # Reopen can retain either set of disk pages. All other starts have disjoint hit pages.
                    if state != "reopen":
                        require(exact([] if repeat else pages, got_pages), ("wrong KCOL frame(s)", ctx))
                    else:
                        require(not got_pages or exact(pages, got_pages), ("reopen KCOL", ctx))
                    valid = {p for p, _, _ in raw} if vectors else set()
                    require(vec_segments <= valid, ("unexpected KDVC request", ctx, vec_segments-valid))
                    if stage == 94:
                        require(exact(meta if vectors and not repeat else [], got_meta),
                                ("wrong KDVC header or slots", ctx))
                    if stage == 94 and vectors and state not in ("reopen", "hot"):
                        require(exact(raw, got_raw), ("wrong KDVC rows", ctx))
                        if op == "batch" and label != "serial":
                            require(len(got_raw) < len(raw), ("no adjacent merge", ctx))
                    if stage == 94 and state == "reopen":
                        require(not got_raw or exact(raw, got_raw), ("reopen KDVC", ctx))
                after = sample["after"]
                rss = after["kib"]
                row = dict(trial=trial, arm=arm, group=label, vectors=int(vectors), op=op, state=state,
                           requests=stats["requests"], download=stats["download"],
                           wall_us=(sample["end_ns"]-sample["start_ns"])//1000,
                           http_union_us=stats["http_union_ns"]//1000,
                           hwm_kib=rss["VmHWM"], rss_kib=rss["VmRSS"], anon_kib=rss["RssAnon"],
                           file_kib=rss["RssFile"], logical=after["logical"], allocated=after["allocated"],
                           engine_peak=sample["memory"]["peak_bytes"], engine_used=sample["memory"]["used_bytes"],
                           body_ranges=len(got_pages), kdvc_ranges=len(got_raw),
                           target_pages=len(pages), target_rows=len(raw) if vectors else 0,
                           **{k: methods[k] for k in ("GET", "RANGE", "LIST", "HEAD")}, **sizes)
                rows.append(row)
    if stage == 94:
        for trial in (1, 2, 3):
            pair = [r for r in rows if r["arm"] == "after" and r["trial"] == trial and
                    r["op"] == "batch" and r["vectors"] and r["state"] == "switch"]
            batch, serial = pair
            require(batch["requests"] <= serial["requests"] and batch["RANGE"] <= serial["RANGE"]
                    and batch["kdvc_ranges"] < serial["kdvc_ranges"], ("serial control", trial))
    return rows


def compatibility(formal):
    folder = formal.parent / "compat"
    sdks = read(formal/"case.json")["sdk"]
    answer = read(formal/"witness.json")["docs"][key(0)]
    rows = []
    for kind in ("small", "patch"):
        for arm in ("before", "after"):
            name = kind + "-" + arm
            info = read(folder/(name+".json"))
            events = [json.loads(s) for s in (folder/(name+".wire")).read_text().splitlines()]
            want = dict(answer, **({"vector": None} if kind == "small" else {}))
            require(info["ans"] == want and info["sdk"] == sdks[arm]
                    and info["replay"] == ("confirmed" if kind == "patch" else None), name)
            require(events and all(info["start"] <= e["start_ns"] <= e["end_ns"] <= info["end"]
                    and e["end_ns"]-e["start_ns"] >= 20_000_000 and e["status"] in (200, 206)
                    and e["method"] in ("LIST", "GET", "HEAD", "RANGE")
                    and not e["uploaded"] for e in events), name)
            segs = [e for e in events if e["key"].endswith(".kseg")]
            wal = [e for e in events if "/wal/" in e["key"]]
            require(segs and (kind == "patch") == bool(wal), name)
            rows.append(dict(case=kind, arm=arm, requests=len(events), download=sum(e["size"] for e in events),
                             wall_us=(info["end"]-info["start"])//1000, segment_requests=len(segs),
                             segment_bytes=sum(e["size"] for e in segs), wal_requests=len(wal),
                             wal_bytes=sum(e["size"] for e in wal)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=int, choices=(93, 94))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compat", action="store_true")
    args = parser.parse_args()
    records = verify(args.folder, args.stage)
    if args.compat:
        records = compatibility(args.folder)
    writer = csv.DictWriter(sys.stdout, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
