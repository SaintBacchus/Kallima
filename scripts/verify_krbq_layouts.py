"""Verify and summarize the per-query JSON captures from the multi-segment MinIO harness.

Run with one or more directories containing run.json, layout.json, complete.json and
<question>-<visibility>.json.gz files. Include several trials together to validate
the ordered hits and check that parallel arms never add HTTP requests or bytes.
Identical HTTP request multisets are reported separately, including cache effects.
Uses only the standard library. Timing sample quantiles use nearest rank.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys


PHASES = ("cold", "hot", "reopen", "repeat")
COUNTERS = ("partitions_probed", "candidates_stage1", "reranked_exact")


def require(value, why):
    if not value:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def read_wire(record, layout):
    """Validate actual bodies, including LIST bytes omitted by SDK storage metrics."""
    requests = Counter()
    lengths = Counter()
    ranges = []
    for e in record["events"]:
        method, size = e["method"], e["received"]
        require(e["phase"] == record["phase"] and
                record["start_ns"] <= e["start_ns"] <= e["stop_ns"] <= record["stop_ns"]
                and e["stop_ns"] - e["start_ns"] >= 20_000_000 and e["delay_ms"] == 20,
                "request outside phase or missing 20 ms delay")
        require(method in ("RANGE", "GET", "HEAD", "LIST") and size >= 0
                and e["status"] == (206 if method == "RANGE" else 200), "HTTP status")
        requests[method] += 1
        lengths[method] += size
        if method == "LIST":
            continue
        key = "ns/docs/" + e["key"]
        total, etag = layout["objects"][key]
        require(e["etag"] == etag and layout["files"][key][0] == total, "object changed")
        if method == "RANGE":
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", e["content_range"])
            require(match and key in layout["segments"], "unexpected Range object")
            lo, hi, length = map(int, match.groups())
            require(length == total and 0 <= lo <= hi < total and size == hi-lo+1
                    and (e["range"] == f"bytes={lo}-{hi}" or
                         (e["range"] == f"bytes={lo}-" and hi+1 == total)), "Range mismatch")
            ranges.extend(((e["start_ns"], 1), (e["stop_ns"], -1)))
        elif method == "HEAD":
            require(size == 0, "HEAD body")
        else:
            require(key not in layout["segments"] and size == total, "full segment GET or short read")
            if e["key"].startswith("manifests/"):
                require(e["manifest_sha256"] == layout["manifest_sha256"], "manifest changed")
    stats = record["stats"]
    require(not any(stats[x] for x in ("puts", "deletes", "retries"))
            and stats["gets"] == requests["GET"] + requests["RANGE"]
            and stats["range_gets"] == requests["RANGE"] and stats["lists"] == requests["LIST"]
            and stats["bytes_downloaded"] == lengths["GET"] + lengths["RANGE"], "SDK/HTTP mismatch")
    active = peak = 0
    for _, change in sorted(ranges):
        active += change
        peak = max(active, peak)
    require(peak <= 4, "more than four simultaneous Range requests")
    return dict(requests=sum(requests.values()), ranges=requests["RANGE"], lists=requests["LIST"],
                body_bytes=sum(lengths.values()), list_bytes=lengths["LIST"], peak_ranges=peak)


def validate_hits(item, record):
    hits = record["results"]
    truth = dict(zip(item["truth"]["ids"], item["truth"]["scores"], strict=True))
    require(len(hits) == len({h[0] for h in hits}) == len(truth) == 10, "wrong Top-10")
    require(all(math.isfinite(s) for s in truth.values()) and
            sorted(hits, key=lambda h: (-h[4], h[0])) == hits, "invalid truth or hit order")
    v = item["visibility"]
    for doc, b, b100, score, total in hits:
        require(0 <= b100 < 100 and b100 % 10 == b and
                (v == 100 or (v == 20 and b < 2) or (v == 1 and b100 == 0)), "ineligible hit")
        require(math.isfinite(score) and math.isfinite(total) and
                (doc not in truth or abs(score-truth[doc]) < 3e-5), "invalid score")
    return sum(h[0] in truth for h in hits) / 10


def summarize(rows):
    times = sorted(r["ms"] for r in rows)
    result = {k:fmean(r[k] for r in rows) for k in rows[0]
              if k not in ("peak_ranges", "rss_mib") and all(r[k] is not None for r in rows)}
    for key in ("peak_ranges", "rss_mib"):
        result[key] = max(r[key] for r in rows)
    result.update(n=len(rows), p50_ms=times[math.ceil(0.50*len(rows))-1],
                  p95_ms=times[math.ceil(0.95*len(rows))-1])
    return result


def verify(folder, refs, paired):
    run = load(folder/"run.json")
    layout = load(folder/"layout.json")
    settings = run["settings"]
    require(run["workers"] == 8 and run["delay_ms"] == 20 and settings["max_parallel_ranges"] == 4
            and run["consistency"] == "strong" and run["rerank_exact"]
            and run["include_attributes"] and not run["record_access"], "different benchmark protocol")
    require(sum(s["rows"] for s in layout["segments"].values()) == 99_000, "incorrect training count")
    require(load(folder/"complete.json")["records"] ==
            run["n"]*len(run["visibility"])*len(PHASES), "incomplete run")
    width = settings.get("lazy_vector_concurrency", 1)
    if paired:
        require(folder.name == f"c{width}" and run["arms"] == [1, 2, 4],
                f"invalid paired run {folder}")
        shared = {k:v for k,v in settings.items() if k != "lazy_vector_concurrency"}
        contract = (layout, shared, run["sdk"], run["n"], run["start"], run["visibility"], run["rotation"])
        require(contract == refs.setdefault(folder.parent, contract), f"different inputs or SDK {folder}")
    groups = defaultdict(list)
    for q in range(run["start"], run["start"]+run["n"]):
        for v in run["visibility"]:
            path = folder/f"{q:04}-{v}.json.gz"
            with gzip.open(path) as f:
                item = json.load(f)
            require((item["q"], item["visibility"]) == (q, v), f"misplaced file {path}")
            if "arms" in run:
                arms = run["arms"]
                offset = (q+run["visibility"].index(v)+run["rotation"]) % len(arms)
                require(item["arm_order"] == arms[offset:]+arms[:offset], "incorrect rotation")
            records = item["records"]
            require([r["phase"] for r in records] == list(PHASES), f"missing phase {path}")
            cold = None
            for r in records:
                try:
                    values = read_wire(r, layout)
                    recall = validate_hits(item, r)
                except (ValueError, KeyError) as err:
                    raise ValueError(f"{path} {r['phase']} {err}") from err
                counts = {k:r["profile"][k] for k in COUNTERS}
                signature = (item["query_id"], item["truth"], r["results_sha256"], r["results"], counts)
                if cold is None:
                    cold = signature
                require(signature == cold, f"cold/hot/reopen difference {path}")
                if paired:
                    require("lazy_vector_concurrency" in settings, "paired mode needs explicit concurrency")
                    key = (folder.parent, layout["manifest_sha256"], run["sdk"]["binary"],
                           settings["adaptive_ivf_probes"], q, v, r["phase"])
                    events = sorted((e["method"], e["key"], e.get("range"), e["received"])
                                    for e in r["events"])
                    if width == 1:
                        refs[key] = signature, events, values["body_bytes"]
                    require(key in refs, f"missing serial reference {path}")
                    old, wire, size = refs[key]
                    require(signature == old, f"paired results or candidate counts differ {path}")
                    require(len(events) <= len(wire) and values["body_bytes"] <= size,
                            f"paired HTTP requests or bytes increased {path}")
                    values["identical_http"] = int(events == wire)
                io = r.get("delta", r)
                values.update(counts, recall10=recall, ms=(r["stop_ns"]-r["start_ns"])/1e6,
                              rss_mib=r["rss_kib"]/1024, rchar=io["rchar"], cpu_ms=io.get("cpu_ms"),
                              wchar=io.get("wchar"), open_ms=r.get("open_ns", 0)/1e6 if "open_ns" in r else None,
                              io_wait_us=r["profile"]["io_queue_wait_us"],
                              cpu_wait_us=r["profile"]["cpu_queue_wait_us"])
                groups[v, r["phase"]].append(values)
    for (v, phase), rows in groups.items():
        yield dict(run=folder.as_posix(), dim=layout["dim"], layout=layout["layout"],
                   segments=len(layout["segments"]), adaptive=settings["adaptive_ivf_probes"],
                   concurrency=width, visibility=v, phase=phase, **summarize(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--paired", action="store_true", help="compare sibling c1, c2, c4 directories")
    args = p.parse_args()
    if args.paired:
        for parent in {folder.parent for folder in args.runs}:
            require({folder.name for folder in args.runs if folder.parent == parent} == {"c1", "c2", "c4"},
                    f"expected c1, c2 and c4 for {parent}")
        args.runs.sort()
    refs = {}
    rows = [row for folder in args.runs for row in verify(folder, refs, args.paired)]
    columns = dict.fromkeys(key for row in rows for key in row)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
