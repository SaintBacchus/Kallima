"""Offline reconciliation for Slice-97. Only Python's standard library is required."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .attribution import attribute, intervals
    from .run import digest, require
    from .verify import CLASSES, partition, read
    from .verify_ann import CORPUS, INPUTS, MATRIX, N, SIZE, check_result, emit, path_for, unpack
else:
    from attribution import attribute, intervals
    from run import digest, require
    from verify import CLASSES, partition, read
    from verify_ann import CORPUS, INPUTS, MATRIX, N, SIZE, check_result, emit, path_for, unpack

COLD, STAGED = 24, 12
POLL_MS, CRASH = 25, 97
LIVE, TOTAL = 512 << 20, 640 << 20
PHASES = ("fresh", "reopen")
PEAKS = ("managed", "managed_allocated", "managed_files", "staging", "staging_allocated",
         "staging_files", "logical", "allocated", "files", "dir_allocated")


def order(trial):
    return ("after", "before") if trial == 2 else ("before", "after")


def schedule():
    return [(i, k, r) for i, k in enumerate(("point", "bm25")) for r in (False, True)]


def initial_files(entries):
    keys = sorted(entries, key=lambda k: entries[k]["shard"])
    folder = Path(keys[0]).stem
    require(re.fullmatch("[0-7][0-9A-HJKMNP-TV-Z]{25}", folder), "ULID")
    result = {path_for(k).replace("ns/docs/", "ns/cold/"): k for k in keys[:COLD]}
    for k in keys[COLD:COLD+STAGED]:
        path_for(k)
        result[f".tmp/compact_{folder}/{Path(k).stem}/docs_vec.bin"] = k
    return result


def totals(files):
    t = {name+s: 0 for name in ("managed","staging","other") for s in ("", "_allocated", "_files")}
    t.update(cold_files=0, footers=0, kcol_metadata=0)
    for name, n, alloc, *_ in files:
        if name.startswith(".tmp/") or ".tmp." in name or "/.tmp_" in name:
            group = "staging"
        elif name.startswith("ns/"):
            group = "managed"
            t["cold_files"] += name.startswith("ns/cold/")
            t["footers"] += name.endswith("/kseg_v2_footer.json")
            t["kcol_metadata"] += name.endswith("/docs.kcol.meta")
        else:
            group = "other"
        t[group] += n
        t[group+"_allocated"] += alloc
        t[group+"_files"] += 1
    for key, suffix in (("logical",""),("allocated","_allocated"),("files","_files")):
        t[key] = sum(t[g+suffix] for g in ("managed","staging","other"))
    return t


def fixture(root):
    case = read(root/"case.json")
    for k, value in read(Path(__file__).with_name("settings.json")).items():
        require(case[k] == value, "settings changed")
    require(case["sdk"]["before"] != case["sdk"]["after"] and case["poll_ms"] == POLL_MS
            and case["settings"]["max_disk_bytes"] == LIVE, "SDKs or budget")
    for name in ("entry-map.json", "layout.json", "inputs.json", "template.json"):
        require(digest(root/name) == case["files"][name], ("modified evidence", name))
    layout, entries, seed = (read(root/f) for f in ("layout.json","entry-map.json","template.json"))
    require(case["files"]["inputs.json"] == INPUTS and layout["embeddings_sha256"] == MATRIX
            and layout["corpus_sha256"] == CORPUS and layout["rows"] == N
            and layout["objects"].keys() == entries.keys() and len(entries) == 100
            and {o["shard"] for o in entries.values()} == set(range(100)), "fixture")
    for path, obj in entries.items():
        require(all(layout["objects"][path][k] == obj[k] for k in ("size","shard","sha256")), "identity")
        intervals(obj)
    require(seed.keys() == initial_files(entries).keys(), "seed inventory")
    for name, key in initial_files(entries).items():
        lo, hi = entries[key]["entries"]["docs_vec.bin"]
        r = seed[name]
        require(r["bytes"] == hi-lo == SIZE and r["key"] == key
                and r["etag"] == layout["objects"][key]["etag"].strip('"')
                and len(bytes.fromhex(r["sha256"])) == 32, "template drift")
    queries = read(root/"inputs.json")["queries"][:2]
    unpack(case["query_vectors"][f'd{queries[0]["source"]:012d}'])
    return case, entries, queries, seed


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def validate(snap, detailed=False):
    require(snap["start_ns"] <= snap["end_ns"] and all(type(v) is int and v >= 0 for k,v in snap.items()
            if k != "inventory"), "invalid disk measurement")
    for key, suffix in (("logical",""),("allocated","_allocated"),("files","_files")):
        require(snap[key] == sum(snap[name+suffix] for name in ("managed","staging","other")), "group totals")
    require(snap["allocated"] % 512 == 0 and snap["cold_files"] <= COLD, "allocated bytes")
    if detailed:
        files = snap["inventory"]
        require(len(files) == len({r[0] for r in files}) == len({tuple(r[3:5]) for r in files})
                and all(len(r) == 6 and r[2]%512 == 0 and min(r[1:]) >= 0 for r in files)
                and not snap["races"] and all(snap[k] == v for k,v in totals(files).items()), "boundary inventory")


def identity(snap):
    # Delayed allocation can change st_blocks without changing the underlying file.
    return {r[0]: (r[1],*r[3:]) for r in snap["inventory"]}


def answers(op, q, case):
    if op["kind"] == "point":
        require(op["profile"] is None, "point profile")
        check_result(op, q, case, {})
        return op["hits"]
    hits, profile = op["hits"], op["profile"]
    require(op["query_id"] == f'd{q["source"]:012d}' and profile["result_count"] == len(hits)
            == len({h["id"] for h in hits}) == 10
            and all(re.fullmatch(r"d\d{12}", h["id"]) and int(h["id"][1:]) < N
                    and len(bytes.fromhex(h["text"])) == 32 and math.isfinite(h["score"])
                    and math.isfinite(h["bm25_score"]) for h in hits)
            and all(x["score"] >= y["score"] for x,y in zip(hits, hits[1:])), "BM25 answer")
    return hits, profile["candidates_stage1"], profile["reranked_exact"]


def reconcile(root, trial, phase, arm, fixture_data, reference, previous, diagnose):
    case, entries, queries, seed = fixture_data
    stem = f"r{trial}-{phase}-{arm}"
    log = read(root/(stem+".json"))
    fresh = phase == PHASES[0]
    require((log["trial"],log["phase"],log["arm"],log["sdk"],log["exitcode"])
            == (trial,phase,arm,case["sdk"][arm],CRASH if fresh else 0), ("identity",stem))
    first, opened, exited = log["before_open"], log["opened"], log["exited"]
    ops = log["samples"]
    bounds = [opened] + [op["after"] for op in ops]
    disks = [first]+[s["disk"] for s in bounds]+[exited]
    polls = lines(root/(stem+".poll"))
    require(polls and all(x["end_ns"] <= y["start_ns"] for x,y in zip(polls,polls[1:])), "poll schedule")
    for snap in disks:
        validate(snap, True)
    for snap in polls:
        validate(snap)
    all_disk = disks + polls
    require(len({s["root_ino"] for s in all_disk}) == 1 and first["end_ns"] <= log["start_ns"]
            <= log["start_ns"]+log["open_ns"] <= opened["disk"]["start_ns"]
            and disks[-2]["end_ns"] <= log["end_ns"] <= exited["start_ns"], ("cache root or clock",stem))
    if fresh:
        require(first["cold_files"] == COLD and first["staging_files"] == STAGED
                and first["logical"] == (COLD+STAGED)*SIZE < LIVE and first["allocated"] <= LIVE
                and {f[0]: f[1] for f in first["inventory"]} == {k:SIZE for k in seed}
                and read(root/f"r{trial}-seed-{arm}.json") == {p:r["sha256"] for p,r in seed.items()},
                "seed mismatch")
    else:
        require(previous["pid"] != log["pid"] and previous["exited"]["end_ns"] < first["start_ns"]
                and previous["exited"]["root_ino"] == first["root_ino"]
                and identity(previous["exited"]) == identity(first), "cache not retained across processes")

    failures = []
    def gate(ok, why):
        if not ok:
            failures.append(why)
    peak = {f"process_peak_{k}":max(s[k] for s in all_disk) for k in PEAKS}
    gate(peak["process_peak_managed"] <= LIVE, "managed files >512 MiB")
    gate(peak["process_peak_logical"] <= TOTAL, "combined disk >640 MiB")
    gate(not any(s["deleted_maps"] for s in bounds), "mapped cache file unlinked")
    gate(not any(s["staging_files"] for s in disks[1:]), "staging not reclaimed")
    gate(not any(s["other"] for s in disks), "unclassified disk payload")
    high = []
    for edge in bounds:
        m, d = edge["metrics"]["cache"], edge["disk"]
        gate(m["disk_cache_bytes"] == d["managed"], "disk ledger differs from files")
        gate(m.get("disk_reserved_bytes",0) == 0, "leaked reservation")
        if "disk_peak_bytes" in m:
            high.append(m["disk_peak_bytes"])
        memory = edge["memory"]
        require(memory["used_bytes"] <= memory["peak_bytes"] <= memory["budget_bytes"]
                == case["settings"]["memory_budget_bytes"], "memory limit")
    if arm == "after" or high:
        gate(len(high) == len(bounds) and high == sorted(high) and max(high,default=0) <= TOTAL
             and all(peak >= s["disk"]["managed"] for peak,s in zip(high,bounds)),
             "missing or inconsistent ledger high-water mark")
        gate(all(s["metrics"]["cache"].get("disk_reserved_bytes") == 0 for s in bounds),
             "missing or live disk reservation")
        gate(opened["metrics"]["cache"].get("disk_recovered_temps") == int(fresh),
             "wrong count of recovered staging trees")
    init = opened["disk"]
    if fresh:
        retained = identity(init)
        gate(init["cold_files"] == COLD and 0 < disks[2]["cold_files"] < COLD
             and all(retained.get(k) == v for k,v in identity(first).items() if k.startswith("ns/cold/")),
             "no selective eviction under pressure")
    else:
        retained = identity(init)
        gate(all(retained.get(k) == v for k,v in identity(first).items() if k.startswith("ns/docs/")),
             "active cache removed at reopen")
    gate(disks[-2]["footers"] == disks[-2]["kcol_metadata"] == 100, "missing reusable metadata")
    if failures:
        print(stem, sorted(set(failures)), file=sys.stderr)
        require(arm == "before" or diagnose, ("candidate gate failure", stem, failures))
    rows = []
    parts = partition(ops, lines(root/(stem+".wire")))
    for ((op, events),(index,kind,repeat)), prior in zip(zip(parts,schedule(),strict=True), bounds[:-1],strict=True):
        ctx = stem,kind,repeat
        after = op["after"]
        disk, cache = after["disk"], after["metrics"]["cache"]
        require((op["kind"],op["repeat"]) == (kind,repeat)
                and prior["disk"]["end_ns"] <= op["start_ns"] < op["end_ns"] <= disk["start_ns"], ctx)
        answer = answers(op, queries[index], case)
        require(reference.setdefault(kind, answer) == answer, ("answers changed",ctx))
        traffic = attribute(events, entries)
        methods = Counter(traffic["methods"])
        size = {k: traffic["by_class"].get(k,0) for k in CLASSES}
        delta = {k:v-prior["metrics"]["storage"][k] for k,v in after["metrics"]["storage"].items()}
        require(sum(size.values()) == traffic["download"] and methods["LIST"] == delta["lists"] == 1
                and delta["range_gets"] == methods["RANGE"] and delta["gets"] == methods["GET"]+methods["RANGE"]
                and delta["bytes_downloaded"] == sum(e["size"] for e in events if e["method"] != "LIST")
                and delta["puts"] == delta["deletes"] == delta["retries"] == 0, ("wire",ctx))
        if kind == "point":
            require(not size["vec.idx"] and not size["ft.idx"] and
                    (not repeat or traffic["requests"] == 1), ("point amplification",ctx))
            if not fresh and arm == "after":
                require(not (size["docs_header"] or size["docs_footer"] or size["footer"]), "cold reopen")
        p = op["profile"] or {}
        wall = (op["end_ns"]-op["start_ns"])//1000
        selected = [s for s in polls if op["start_ns"] <= s["start_ns"] <= s["end_ns"] <= op["end_ns"]]
        require(wall < 1_000_000 or selected, ("no long operation samples",ctx))
        observed = [prior["disk"], *selected, disk]
        status = [v for v in ("cold","warm","hot") if cache["hits_"+v] > prior["metrics"]["cache"]["hits_"+v]]
        k = after["kib"]
        row = dict(trial=trial, phase=phase, arm=arm, kind=kind, repeat=int(repeat), pid=log["pid"],
                   cache=p.get("cache_status",status[0] if len(status)==1 else ""),
                   requests=traffic["requests"], download=traffic["download"], wall_us=wall,
                   cpu_us=op["cpu_ns"]//1000, open_us=log["open_ns"]//1000,
                   http_union_us=traffic["http_union_ns"]//1000, plan_sha256=traffic["plan_sha256"],
                   rss_kib=k["VmRSS"], hwm_kib=k["VmHWM"], anon_kib=k["RssAnon"], file_kib=k["RssFile"],
                   engine_peak=after["memory"]["peak_bytes"], retries=delta["retries"],
                   disk_evictions=cache["disk_block_evictions"]-prior["metrics"]["cache"]["disk_block_evictions"],
                   ledger=cache["disk_cache_bytes"], ledger_peak=cache.get("disk_peak_bytes"),
                   disk_rejections=cache.get("disk_rejections"), recovered=cache.get("disk_recovered_temps"),
                   cold_files=disk["cold_files"], violations="|".join(sorted(set(failures))),
                   samples=len(selected), poll_races=sum(s["races"] for s in polls),
                   initial_staging=first["staging"], open_staging=init["staging"], open_managed=init["managed"],
                   open_files=init["files"], close_files=exited["files"],
                   max_scan_us=max(s["end_ns"]-s["start_ns"] for s in polls)//1000,
                   max_poll_gap_us=max((y["start_ns"]-x["start_ns"] for x,y in zip(polls,polls[1:])),default=0)//1000,
                   **{n:disk[n] for n in PEAKS}, **{"peak_"+n:max(s[n] for s in observed) for n in PEAKS}, **peak,
                   **{n:methods[n] for n in ("LIST","GET","HEAD","RANGE")}, **size,
                   **{n:p.get(n) for n in ("range_peak_inflight","range_peak_bytes","cpu_queue_wait_us",
                                          "io_queue_wait_us","prepare_phase_us","query_phase_us","fetch_phase_us")})
        rows.append(row)
    return rows, log


def verify(root, rounds=3, diagnose=False):
    data = fixture(root)
    result, reference, cursor = [], {}, 0
    for trial in range(1, rounds+1):
        previous = {}
        for phase in PHASES:
            pair = {arm:reconcile(root, trial, phase, arm, data, reference, previous.get(arm), diagnose)
                    for arm in order(trial)}
            previous = {arm:item[1] for arm,item in pair.items()}
            a,b = previous.values()
            require(a["pid"] != b["pid"] and cursor < min(a["start_ns"],b["start_ns"])
                    and a["samples"][0]["start_ns"] < b["samples"][0]["start_ns"] < a["samples"][-1]["end_ns"],
                    ("pair order",trial,phase))
            cursor = max(a["exited"]["end_ns"],b["exited"]["end_ns"])
            for old,new in zip(pair["before"][0],pair["after"][0],strict=True):
                for row in old,new:
                    row.update(same_plan=int(old["plan_sha256"]==new["plan_sha256"]),
                               requests_delta=new["requests"]-old["requests"],
                               download_delta=new["download"]-old["download"])
                    result.append(row)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--diagnose",action="store_true")
    args=p.parse_args()
    emit(verify(args.root,diagnose=args.diagnose))
