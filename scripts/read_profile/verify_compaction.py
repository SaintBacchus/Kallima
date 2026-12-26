"""Offline replay and admission checks for an archived Slice-98 run. stdlib only."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

GEN = "ns/docs/generation"
BASE = "ns/docs/manifests/000000000000.json"
NEXT = "ns/docs/manifests/000000000001.json"
METHODS = ("LIST","GET","RANGE","HEAD","START","PART","COMPLETE","PUT","ABORT","DELETE")


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as f:
        return [json.loads(line) for line in f]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def key(rec):
    return "ns/docs/segments/"+rec["seg_id"]+".kseg"


def verify_reads(events, segments, *, alias):
    sizes = {key(segment): segment["size_bytes"] for segment in segments}
    for event in events:
        if event["method"] not in {"GET", "RANGE"}:
            continue
        name = event["key"]
        if not name.endswith(".kseg"):
            check(not event["alias"], "unexpected control alias")
            continue
        check(name in sizes and event["alias"] == alias, "cross-view segment read")
        if event["method"] == "RANGE":
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", event["span"])
            check(match and event["status"] == 206, "invalid range response")
            lo, hi = map(int, match.groups())
            check(0 <= lo <= hi < sizes[name] and hi - lo + 1 == event["size"], "range extent")
        else:
            check(event["size"] == sizes[name], "segment length")


def verify_reopen(path, points, published, log):
    reopened = read(path/"reopen/sdk.json")
    reads = lines(path/"reopen/http.jsonl")
    check(reopened["prefix"] == log["prefix"] and reopened["sdk"] == log["sdk"]
          and reopened["pid"] != log["pid"] and reopened["open_ns"] > log["exit_ns"]
          and not reopened["before"]["files"], "expected independent cold reopen")
    check(reopened["read_ids"] == [p["id"] for p in points] + ["d000010000000"]
          and reopened["hits"] == points, "point content or missing ID")
    check(all(not e["alias"] and e["method"] in {"LIST", "GET", "HEAD", "RANGE"}
              and e["dispatch_ns"] - e["delay_ns"] >= 20_000_000 for e in reads)
          and any(e["method"] == "LIST" for e in reads)
          and any(e["key"] == NEXT and e["method"] == "GET" for e in reads)
          and any(e["key"].endswith(".kseg") and e["method"] in {"GET", "RANGE"}
                  for e in reads), "reopen HTTP")
    verify_reads(reads, published["segments"], alias=False)


def summarize(root, case, source, k, trial, arm):
    path = root/f"k{k}-r{trial}-{arm}"
    log = read(path/"sdk.json")
    base = root/f"root-{k}.json"
    original = read(base)
    check((log["k"],log["trial"],log["arm"]) == (k,trial,arm) and log["sdk"] == case["sdk"][arm]
          and log["root"] == sha256(base.read_bytes()).hexdigest() and len(original["segments"]) == k,
          "identity or input drift")
    check(all(source[i]["seg"] == rec["seg_id"] and source[i]["bytes"] == rec["size_bytes"]
              for i,rec in enumerate(original["segments"])), "input segment mismatch")
    polls = lines(path/"poll.jsonl")
    opened, closed = log["opened"], log["closed"]
    start, end = log["start_ns"], log["end_ns"]
    check(log["open_ns"] <= opened["disk"]["end_ns"] <= start < end <= closed["disk"]["start_ns"]
          and closed["disk"]["end_ns"] <= log["exit_ns"] <= log["exited"]["start_ns"], "clock")
    during = [s for s in polls if start <= s["start_ns"] <= s["end_ns"] <= end]
    check(during, "no disk polling")
    events = lines(path/"http.jsonl")
    active = [e for e in events if start <= e["start_ns"] <= e["end_ns"] <= end]
    check(all(start <= e["start_ns"] <= e["end_ns"] <= end or e["end_ns"] <= start
              or e["start_ns"] >= end for e in events),
          "HTTP crossed operation boundary")
    verify_reads(events, original["segments"], alias=True)
    count = Counter(e["method"] for e in active)
    check(set(count) <= set(METHODS) and count["LIST"] >= 1, "method or no LIST")
    check(all(e["start_ns"] <= e["delay_ns"] <= e["dispatch_ns"]-20_000_000 <= e["end_ns"]-20_000_000
              and (200 <= e["status"] < 300 or e["status"] == 404 and e["method"] == "HEAD")
              and (not e["alias"] or e["verb"] in {"HEAD","GET"}) for e in events), "unexpected HTTP")
    storage = {k:v-opened["metrics"]["storage"][k] for k,v in closed["metrics"]["storage"].items()}
    check(storage["retries"] == 0 and storage["gets"] == count["GET"]+count["RANGE"]
          and storage["range_gets"] == count["RANGE"]
          and storage["bytes_downloaded"] == sum(e["size"] for e in active if e["method"] in ("GET","RANGE")),
          "HTTP data GET mismatch")
    points = sorted((t,v) for e in active for t,v in [(e["start_ns"],1),(e["end_ns"],-1)])
    inflight = peak = occupied = 0
    last = start
    for t,v in points:
        if inflight:
            occupied += t-last
        last = t
        inflight += v
        peak = max(peak,inflight)
    check(inflight == 0, "invalid overlap")
    snaps = [log["before"], opened["disk"], *polls, closed["disk"], log["exited"]]
    check(len({s["root_ino"] for s in snaps}) == 1 and log["before"]["logical"] == 0,
          "cache roots")
    disk = {n:max(s[n] for s in snaps) for n in ("managed","managed_allocated","staging",
                                                 "staging_allocated","logical","allocated","dir_allocated")}
    cache = closed["metrics"]["cache"]
    metrics = closed["memory"]
    rss = max([closed["kib"]["VmHWM"]]+[s["kib"].get("VmHWM",0) for s in polls])
    mem = {n:max([closed["kib"][n]]+[s["kib"].get(n,0) for s in during]) for n in ("RssAnon","RssFile")}
    failures = []
    if disk["managed"] > 512 << 20 or disk["logical"] > 640 << 20:
        failures.append("physical")
    if (cache.get("disk_peak_bytes",1 << 40) > 640 << 20 or cache.get("disk_reserved_bytes") != 0
            or cache["disk_cache_bytes"] != closed["disk"]["managed"]):
        failures.append("disk_ledger")
    if (closed["deleted_maps"] or closed["disk"]["staging_files"] or log["exited"]["staging_files"]
            or closed["disk"]["other"]):
        failures.append("cleanup")
    if not (metrics["used_bytes"] <= metrics["peak_bytes"] <= metrics["budget_bytes"] == 3 << 30
            and rss <= 3584*1024):
        failures.append("memory")
    size_in = sum(rec["bytes"] for rec in source[:k])
    report = log.get("report")
    root_put = [e for e in active if e["key"] == NEXT and e["method"] == "PUT"]
    written = n = 0
    if report:
        published = read(path/"published.json")
        verify_reopen(path, read(root/f"points-{k}.json"), published, log)
        out = read(path/"output.json")
        check(all(0 < proof["rows"] <= case["limits"]["max_rows"] for proof in out),
              "output row limit")
        if arm == "after":
            check(max(s["bundles"] for s in during) <= 1, "simultaneous sealed bundles")
        oracle = read(root/f"oracle-{k}.json")
        check(set(oracle) == {"docs","vectors","ids"} and all(len(bytes.fromhex(h)) == 32 for h in oracle.values())
              and read(path/"ordered.json") == oracle, "canonical docs, postings, slots or vector order changed")
        check(published["epoch"] == 1 and published["compacted_setsum"] == original["compacted_setsum"]
              and published["compacted_wal_seq"] == 0
              and {x["rel_key"] for x in published["pending_gc"]} == {BASE, *map(key,original["segments"])},
              "published root or grace references")
        n = sum(r["rows"] for r in out)
        written = sum(r["bytes"] for r in out)
        check(n == k*100_000 == report["live_docs"] and written == report["written_bytes"]
              == report["segment_size_bytes"] and report["performed"] and report["new_epoch"] == 1
              and len(out) == report["segments_after"] == len(published["segments"])
              and report["merged_segments"] == report["segments_before"] == k
              and report["ttl_purged_docs"] == report["compacted_wal_seq"] == report["gc_deleted_objects"] == 0,
              "report mismatch")
        check(all(sum(rec[f] for rec in out) == sum(rec[f] for rec in source[:k])
                  for f in ("rows","dfs","tokens")), "global postings totals")
        check(len(root_put) == 1 and root_put[0]["create"] and root_put[0]["uploaded"]
              == (path/"published.json").stat().st_size and not count["ABORT"]+count["DELETE"], "root CAS")
        objects = {key(ref):rec for ref,rec in zip(published["segments"],out,strict=True)}
        check(len(objects) == len(out) and set(objects) ==
              {e["key"] for e in active if e["method"] in ("PUT","COMPLETE") and e["key"] != NEXT},
              "output inventory")
        check(all(proof["seg"] == rec["seg_id"] and proof["rows"] == rec["doc_count"]
                  and proof["bytes"] == rec["size_bytes"] for proof,rec in zip(out,published["segments"],strict=True))
              and not set(objects).intersection(map(key,original["segments"])), "unchanged or wrong output")
        for obj, proof in objects.items():
            writes = [e for e in active if e["key"] == obj and e["method"] in ("PUT","START","PART","COMPLETE")]
            check(writes and all(e["end_ns"] <= root_put[0]["start_ns"] for e in writes)
                  and sum(e["uploaded"] for e in writes if e["method"] in ("PUT","PART")) == proof["bytes"],
                  "upload commit boundary or length")
            if len(writes) > 1:
                parts = sorted(e["part"] for e in writes if e["method"] == "PART")
                check(writes[0]["method"] == "START" and writes[-1]["method"] == "COMPLETE"
                      and parts == list(range(1,len(writes)-1)), "multipart ordering")
    else:
        check(not root_put and set(read(path/"unpublished.json")["keys"]) == {GEN, BASE},
              "failed full compaction left visible outputs")
        if (arm != "before" or k <= 2 or log["failure"].get("code") != "KLM-3002"
                or log["failure"]["pool"] not in {"disk_cache","compaction_backend_disk","compaction_disk"}):
            failures.append("unpublished")
    wall = (end-start)/1e9
    return dict(trial=trial, arm=arm, rows=k*100_000, success=int(bool(report)),
                segments_after=report["segments_after"] if report else "",
                failure_pool=log.get("failure",{}).get("pool",""), requests=len(active),
                outside=len(events)-len(active), downloaded=sum(e["size"] for e in active),
                uploaded=sum(e["uploaded"] for e in active), segment_bytes_in=size_in,
                segment_bytes_out=written, write_amplification=written/size_in if report else "",
                wall_ms=wall*1000, cpu_ms=log["cpu_ns"]/1e6, rows_per_s=n/wall if report else "",
                rss_kib=rss, anon_kib=mem["RssAnon"], file_kib=mem["RssFile"], engine_peak=metrics["peak_bytes"],
                http_peak=peak, http_union_ms=occupied/1e6, retries=storage["retries"],
                throttle_us=storage.get("bg_throttled_us"), ledger_peak=cache.get("disk_peak_bytes"),
                bundles_peak=max(s["bundles"] for s in during), bundle_peak=max(s["bundle_bytes"] for s in during),
                work_files_peak=max(s["work_files"] for s in during),
                poll_count=len(during), poll_races=sum(s["races"] for s in during), **disk,
                **{name:count[name] for name in METHODS}, violations="|".join(failures))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--diagnose", action="store_true")
    a = p.parse_args()
    case, source = read(a.root/"case.json"), read(a.root/"source.json")
    layout = read(a.root/"seed-layout.json")
    settings_file = a.root/"settings.json"
    check(sha256(settings_file.read_bytes()).hexdigest() ==
          "6e380b25e8a6913209858572b42d9b6900ac5909a1a613ef335994d11e268aff"
          and all(case[k] == v for k,v in read(settings_file).items()), "settings drift")
    check(len(source) == max(case["sizes"]) and all(
          layout["objects"]["ns/docs/segments/"+o["seg"]+".kseg"]["sha256"] == o["sha256"]
          for o in source), "input identity")
    check(case["limits"] == {"max_rows":100_000,"max_bytes":128 << 20}
          and len(set(case["sdk"].values())) == 2 and case["settings"]["max_disk_bytes"] == 512 << 20
          and case["settings"]["max_parallel_ranges"] == 4 and case["settings"]["block_cache_bytes"] == 96 << 20,
          "parameter drift")
    if not a.diagnose:
        check(case["rounds"] == 3 and case["sizes"] == [2,10,100], "incomplete matrix")
        check(sha256((a.root/"root-100.json").read_bytes()).hexdigest() == layout["manifest_sha256"] ==
              "0facd9dc30c5756ad252b6daa5bddd8920956b0955cbbc121236d8238d2cadb7",
              "full root drift")
    table = []
    previous_end = 0
    for k in case["sizes"]:
        for t in range(1,case["rounds"]+1):
            for arm in (("after","before") if t == 2 else ("before","after")):
                row = summarize(a.root, case, source, k,t,arm)
                log = read(a.root/f"k{k}-r{t}-{arm}"/"sdk.json")
                check(previous_end < log["open_ns"], "overlap or order")
                previous_end = log["exit_ns"]
                table.append(row)
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if not a.diagnose:
        check(not any(r["violations"] for r in table), "admission failure")


if __name__ == "__main__":
    main()
