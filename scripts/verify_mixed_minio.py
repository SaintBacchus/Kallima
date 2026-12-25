"""Recompute the 10M mixed-load tables from an extracted Kallima MinIO run.

The driver checks actual vectors against the 32-D matrix and acknowledged
writes against the SDK at runtime. Here we independently check their logs,
source text digests, manifest audit and HTTP intervals without the index.
"""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

ARMS = ("readonly", "fixed", "adaptive")
KINDS = ("point", "bm25", "vector", "hybrid")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def make_schedule(short):
    if short:
        kinds = KINDS + ("point", "vector")
        arrivals = [(9*i, "read", k, i) for i, k in enumerate(kinds)]
        edits = (1, 9, 32, 41)
        starts = (15,)
        wait = 35
    else:
        arrivals = [(30*i, "read", KINDS[i % 4], i) for i in range(120)]
        edits = range(10, 3600, 60)
        starts = range(480, 3600, 600)
        wait = 60
    for i, t in enumerate(edits):
        arrivals.append((t, "write", "delete" if i % 2 else "upsert", i))
    for i, t in enumerate(starts):
        arrivals.append((t, "maintenance", "compact", i))
        arrivals.append((t + wait, "maintenance", "gc", i))
    return sorted(arrivals)


def wire_stats(path, layout, readonly):
    counts = Counter()
    for event in records(path):
        kind, key = event["method"], event["key"]
        require(event["end_ns"] - event["start_ns"] >= 20_000_000, "delay below 20 ms")
        require(kind in ("RANGE", "LIST", "GET", "HEAD", "PUT", "DELETE"), "method")
        require(key.startswith("ns/docs/") and ".." not in key.split("/"), "outside namespace")
        require(event["alias"] == (key in layout["objects"]), "wrong physical source")
        if event["alias"]:
            require(kind in ("RANGE", "HEAD", "GET") and event["status"] in (200, 206), "seed I/O")
            if kind == "RANGE":
                lo, hi = map(int, event["span"].removeprefix("bytes=").split("-"))
                require(0 <= lo <= hi < layout["objects"][key]["size"], "out of bounds")
                require(hi+1-lo == event["size"] and event["status"] == 206, "short read")
        require(not readonly or kind not in ("PUT", "DELETE"), "read-only write")
        counts[kind] += 1
        counts["requests"] += 1
        counts["download"] += event["size"]
        counts["upload"] += event["uploaded"]
        counts["http_errors"] += int(event["status"] >= 400)
    require(counts["LIST"] and counts["RANGE"], "empty wire capture")
    return counts


def check_reads(samples, edits, inputs, digests):
    result = {}
    changes = {r["id"]: r for r in edits}
    for r in samples:
        index = r["i"]
        hits = r["ids"]
        require(1 <= len(hits) <= 10 and len(set(hits)) == len(hits), "invalid results")
        if r["kind"] == "point":
            require(hits == [f"d{inputs['queries'][index]['source']:012d}"], "wrong point result")
        else:
            profile = r["profile"]
            require(profile["range_peak_inflight"] <= 4, "concurrency")
            require(profile["range_peak_bytes"] <= 64 << 20, "inflight bytes")
            scores = r["scores"]
            require(len(scores) == len(hits) and all(map(math.isfinite, scores)), "scores")
            require(scores == sorted(scores, reverse=True), "ranking")
            for key, h in zip(hits, r["text_hashes"], strict=True):
                possible = {digests[key]}
                change = changes.get(key)
                if change and change["start"] <= r["end"]:
                    if change["end"] <= r["start"]:
                        possible.clear()
                    if change["kind"] == "upsert":
                        replacement = inputs["updates"][change["i"]]["text"]
                        possible.add(sha256(replacement.encode()).hexdigest())
                require(h in possible, f"stale text at query {index} for {key}")
        result[index] = (hits, r.get("text_hashes"), r.get("scores"))
    return result


def percentiles(name, tasks):
    times = sorted((r["end"]-r["scheduled"])*1000 for r in tasks)
    runtime = sorted((r["end"]-r["start"])*1000 for r in tasks)
    def rank(values, p):
        return round(values[math.ceil(len(values)*p/100)-1], 4)
    return dict(kind=name, n=len(tasks), p50_ms=rank(times, 50), p95_ms=rank(times, 95),
                p99_ms=rank(times, 99), service_p95_ms=rank(runtime, 95),
                max_wait_ms=round(max((r["start"]-r["scheduled"])*1000 for r in tasks), 4))


def arm_result(folder, arm, layout, meta, roots, digests, resources):
    readonly = arm == "readonly"
    events = list(records(folder/f"{arm}.jsonl"))
    require(events[0]["kind"] == "config" and events[-1]["kind"] == "done", "incomplete run")
    require(not any("failure" in r for r in events), "failed operation")
    config = events[0]["settings"]
    require(config["adaptive_ranges"] == (arm == "adaptive"), "scheduler")
    require(config["max_parallel_ranges"] == 4, "range limit")
    tasks = [r for r in events if "scheduled" in r and r["i"] >= 0]
    expected = [(at, k, i) for at, lane, k, i in meta["schedule"] if not readonly or lane == "read"]
    require(sorted((r["scheduled"], r["kind"], r["i"]) for r in tasks) == sorted(expected), "schedule")
    require(all(r["end"] >= r["start"] >= r["scheduled"] for r in tasks), "noncausal time")
    drains = [r for r in events if r["kind"] == "drain"]
    images = [r for r in events if r["kind"] in ("config", "restart")]
    restored, = [r for r in events if r["kind"] == "recovered"]
    require([r["half"] for r in drains] == [0, 1] and drains[1]["t"] >= meta["seconds"], "drain")
    require(len(images) == 2 and images[1]["kind"] == "restart", "process replacement")
    for image in images:
        require(image["settings"] == config and image["start"] == meta["start"], "process settings")
        require(image["guardrails"] == {"max_bytes_to_read": 1 << 30, "max_rows_to_read": 2_000_000},
                "query budget")
    require(meta["seconds"]/2 <= drains[0]["t"] <= images[1]["image_time"] <= restored["t"], "restart")
    edits = sorted((r for r in tasks if "receipt" in r), key=lambda r: r["i"])
    root = roots[arm]
    for key, obj in layout["objects"].items():
        require(root["live"][key] == obj["etag"].strip('"'), "missing live seed")
    if readonly:
        require(not edits and root["manifest_sha256"] == layout["manifest_sha256"], "changed snapshot")
    else:
        require(len(edits) == len(meta["inputs"]["updates"]), "receipt count")
        for i, edit in enumerate(edits):
            require(edit["receipt"] == dict(wal_seq=i+1, namespace="docs", affected_count=1), "receipt")
            require(edit["id"] == f"d{meta['inputs']['updates'][i]['target']:012d}", "wrong mutation")
        confirmed = [r["confirmed"] for r in events if r["kind"] == "audit"]
        require(confirmed == [len(edits)//2, len(edits)], "receipt replay")
        final, = [r["report"] for r in events if r.get("i") == -1 and r["kind"] == "compact"]
        require(final["compacted_wal_seq"] == root["compacted"] == len(edits), "WAL backlog")
        require(final["live_docs"] == layout["rows"] - len(edits)//2, "document count")
    samples = [r for r in tasks if r["kind"] in KINDS]
    result = check_reads(samples, edits, meta["inputs"], digests)
    details = []
    for group in ("read", *KINDS, "upsert", "delete", "compact", "gc"):
        chosen = samples if group == "read" else [r for r in tasks if r["kind"] == group]
        if chosen:
            details.append(dict(arm=arm, **percentiles(group, chosen)))
    intervals = [(r["scheduled"], 1) for r in tasks] + [(r["end"], -1) for r in tasks]
    backlog = high = 0
    for _, n in sorted(intervals):
        backlog += n
        high = max(high, backlog)
    require(backlog == 0 and max(r["end"] for r in tasks) <= drains[1]["t"], "outstanding arrivals")
    counts = wire_stats(folder/f"{arm}.wire", layout, readonly)
    inputs = sum(r["input_bytes"] for r in edits)
    summary = dict(arm=arm, seconds=meta["seconds"], reads=len(samples), edits=len(edits), peak_pending=high,
                   drain_s=drains[-1]["t"]-meta["seconds"], recover_s=restored["t"]-drains[0]["t"],
                   recover_mib=restored["rss_kib"]/1024, done_s=events[-1]["t"],
                   peak_mib=max(r.get("rss_kib", 0) for r in events)/1024,
                   sampled_cache_mib=max(int(s[arm+"_disk"]) for s in resources)/2**20,
                   **{k: counts[k] for k in ("requests", "download", "upload", "LIST", "GET", "RANGE",
                                              "HEAD", "PUT", "DELETE", "http_errors")},
                   input_bytes=inputs, amplification=counts["upload"]/inputs if inputs else None,
                   epoch=root["epoch"], pending_gc=root["pending"], live_segments=len(root["live"]))
    return summary, details, {k: v for k, v in config.items() if k != "adaptive_ranges"}, result


def verify(folder, short):
    layout_bytes = folder.with_name(folder.name+"-layout.json").read_bytes()
    layout = json.loads(layout_bytes)
    meta = json.loads((folder/"run.json").read_bytes())
    require(meta["layout_sha256"] == sha256(layout_bytes).hexdigest(), "wrong layout")
    require(layout["rows"] == 10_000_000 and len(layout["objects"]) == 100, "wrong scale")
    require(meta["seconds"] == (60 if short else 3600), "duration")
    require(sorted(map(tuple, meta["schedule"])) == make_schedule(short), "arrival pattern")
    require((folder/"complete").is_file(), "unfinished")
    if not short:
        inputs = json.dumps(meta["inputs"], ensure_ascii=False, sort_keys=True).encode()
        require(sha256(inputs).hexdigest() == "5cdef377080757d623afcb59d4a79e558aedf0961e430e5e3605277e3f6a6698",
                "unrecognized inputs")
    with (folder/"resources.csv").open() as f:
        resources = list(csv.DictReader(f))
    roots = json.loads((folder/"root_checks.json").read_bytes())
    digests = json.loads((folder/"text_checks.json").read_bytes())
    totals, details, settings, results = [], [], [], {}
    for arm in ARMS:
        total, detail, config, samples = arm_result(folder, arm, layout, meta, roots, digests, resources)
        totals.append(total)
        details.extend(detail)
        settings.append(config)
        results[arm] = samples
    require(settings[0] == settings[1] == settings[2], "unequal engine settings")
    for arm in ("readonly", "fixed"):
        drift = [i for i, v in results[arm].items() if results["adaptive"][i] != v]
        print(arm, "vs adaptive ordered ID, text or score differences", len(drift), drift[:10])
    for name, table in [("slice88.csv", totals), ("slice88_latency.csv", details)]:
        with (folder/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print((folder/name).read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true", help="expect the one-minute preflight")
    args = parser.parse_args()
    verify(args.folder, args.smoke)
