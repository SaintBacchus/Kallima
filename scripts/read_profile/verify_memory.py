"""Reconcile Slice-96 HTTP, engine reservations, sampled process pages and answers offline."""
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
    from .verify_ann import CORPUS, INPUTS, MATRIX, N, PROFILE, check_result, dot, emit, unpack
else:
    from attribution import attribute, intervals
    from run import digest, require
    from verify import CLASSES, partition, read
    from verify_ann import CORPUS, INPUTS, MATRIX, N, PROFILE, check_result, dot, emit, unpack

KINDS = ("point", "bm25", "vector", "hybrid")
POOLS = ("delta_overlay", "hot_readers", "block_and_partition_cache", "compaction_spill", "inflight_io")
SHORT = ("delta", "reader", "block", "build", "io")
POLL_MS = 50
BUDGET = 3 << 30
RSS_LIMIT_KIB = 3584 << 10


def order(trial):
    return ("after", "before") if trial == 2 else ("before", "after")


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def fixture(root):
    case = read(root/"case.json")
    for k, v in read(Path(__file__).with_name("settings.json")).items():
        require(v == case[k], "settings changed")
    require(case["sdk"]["before"] != case["sdk"]["after"] and case["poll_ms"] == POLL_MS
            and case["settings"]["memory_budget_bytes"] == BUDGET, "wrong SDK or budget")
    for name in ("entry-map.json", "layout.json", "inputs.json"):
        require(digest(root/name) == case["files"][name], ("evidence changed", name))
    layout = read(root/"layout.json")
    entries = read(root/"entry-map.json")
    queries = read(root/"inputs.json")["queries"][:4]
    require(case["files"]["inputs.json"] == INPUTS and layout["embeddings_sha256"] == MATRIX
            and layout["corpus_sha256"] == CORPUS and layout["rows"] == N
            and layout["objects"].keys() == entries.keys() and len(entries) == 100
            and {obj["shard"] for obj in entries.values()} == set(range(100)), "different fixture")
    for path, obj in entries.items():
        require(all(obj[k] == layout["objects"][path][k] for k in ("shard", "size", "sha256")),
                "different segment")
        intervals(obj)
    q = unpack(case["query_vectors"][f'd{queries[2]["source"]:012d}'])
    truth = case["truth"]
    require(len(truth) == len({r["id"] for r in truth}) == 10 and
            sorted(truth, key=lambda r: (-r["cosine"], r["id"])) == truth, "oracle order")
    for r in truth:
        v = unpack(r["vector"])
        require(abs(dot(q, v)/math.sqrt(dot(q, q)*dot(v, v))-r["cosine"]) < 1e-10, "oracle cosine")
    return case, entries, queries


def pools(memory):
    p = {r["pool"]: r for r in memory["pools"]}
    require(set(p) == set(POOLS) and len(p) == len(memory["pools"]), "missing or duplicate pool")
    require(0 <= memory["used_bytes"] <= memory["peak_bytes"] <= memory["budget_bytes"] == BUDGET,
            "global memory exceeded")
    require(sum(r["current_bytes"] for r in p.values()) == memory["used_bytes"]
            and sum(r["rejections"] for r in p.values()) == memory["total_rejections"]
            and all(0 <= r["current_bytes"] <= r["peak_bytes"] <= memory["peak_bytes"]
                    for r in p.values()), "inconsistent boundary accounting")
    return p


def memory_row(before, after, samples):
    a, b = before["memory"], after["memory"]
    first, last = pools(a), pools(b)
    require(a["peak_bytes"] <= b["peak_bytes"] and a["total_rejections"] <= b["total_rejections"],
            "counter reset")
    info = {}
    for name, alias in zip(POOLS, SHORT, strict=True):
        x, y = first[name], last[name]
        require(x["reservations"] <= y["reservations"] and x["peak_bytes"] <= y["peak_bytes"],
                "pool counter reset")
        info[alias+"_end"] = y["current_bytes"]
        info[alias+"_peak"] = y["peak_bytes"]
        info[alias+"_reservations"] = y["reservations"]-x["reservations"]
        info[alias+"_rejections"] = y["rejections"]-x["rejections"]
    for snap in (before, after):
        snap["used"] = snap["memory"]["used_bytes"]
        snap["pools"] = {r["pool"]: r["current_bytes"] for r in snap["memory"]["pools"]}
    snapshots = [before, *samples, after]
    for s in snapshots:
        k = s["kib"]
        require(0 <= s["used"] <= b["peak_bytes"] and set(s["pools"]) == set(POOLS)
                and all(0 <= n <= BUDGET for n in s["pools"].values())
                and k["VmRSS"] == k["RssAnon"] + k["RssFile"] + k["RssShmem"]
                and 0 < k["VmRSS"] <= k["VmHWM"] and s["start_ns"] <= s["end_ns"], "sample bounds")
    top = max(snapshots, key=lambda s: s["kib"]["VmRSS"])
    peak = top["kib"]
    end = after["kib"]
    return dict(
        engine_start=a["used_bytes"], engine_used=b["used_bytes"], engine_peak=b["peak_bytes"],
        rejections=b["total_rejections"]-a["total_rejections"],
        evictions=b["total_evictions"]-a["total_evictions"], samples=len(samples),
        hwm_kib=end["VmHWM"], rss_kib=end["VmRSS"], anon_kib=end["RssAnon"],
        file_kib=end["RssFile"], shmem_kib=end["RssShmem"], mapped_kib=after["mapped_kib"],
        resident_kib=after["resident_kib"], gap_end=end["VmRSS"]*1024-b["used_bytes"],
        sampled_rss_kib=peak["VmRSS"], anon_at_rss_kib=peak["RssAnon"], file_at_rss_kib=peak["RssFile"],
        shmem_at_rss_kib=peak["RssShmem"], charged_at_rss=top["used"],
        gap_at_rss=peak["VmRSS"]*1024-top["used"], sampled_engine=max(s["used"] for s in snapshots),
        sampled_io=max(s["pools"]["inflight_io"] for s in snapshots),
        sampled_reader=max(s["pools"]["hot_readers"] for s in snapshots),
        sampled_gap_max=max(s["kib"]["VmRSS"]*1024-s["used"] for s in snapshots),
        max_sample_span_us=max(s["end_ns"]-s["start_ns"] for s in snapshots)//1000,
        max_counter_skew=max(abs(s["used"]-sum(s["pools"].values())) for s in snapshots),
        **info)


def check_answers(op, query, case, log):
    if op["kind"] == "bm25":
        hits = op["hits"]
        require(op["query_id"] == f'd{query["source"]:012d}' and len(hits) == len({h["id"] for h in hits}) == 10
                and all(re.fullmatch(r"d\d{12}", h["id"]) and int(h["id"][1:]) < N
                        and len(bytes.fromhex(h["text"])) == 32 and math.isfinite(h["score"])
                        and h["bm25_score"] is not None for h in hits)
                and all(a["score"] >= b["score"] for a, b in zip(hits, hits[1:])), "BM25 ranking")
    else:
        check_result(op, query, case, log["vectors"])
    if op["kind"] == "vector":
        return len({r["id"] for r in case["truth"]} & {h["id"] for h in op["hits"]}) / 10
    return None


def diagnostics(log, parts, entries):
    (rejected, empty), (concurrent, events) = parts
    require(not empty and rejected["limit"] == 1 and "KLM-3010" in rejected["error"]
            and "max_memory_per_query" in rejected["error"]
            and rejected["after"]["query_memory_trips"] == rejected["before"]["query_memory_trips"]+1,
            "missing preflight rejection")
    pools(rejected["memory"])
    calls = concurrent["calls"]
    require(len(calls) == 2 and concurrent["start_ns"] <= min(c["start_ns"] for c in calls)
            and max(c["start_ns"] for c in calls) < min(c["end_ns"] for c in calls)
            and max(c["end_ns"] for c in calls) <= concurrent["end_ns"]
            and all(c["hits"] == log["samples"][0]["hits"] for c in calls), "concurrent recovery")
    pools(concurrent["memory"])
    traffic = attribute(events, entries)
    require(traffic["methods"]["LIST"] == 2, "concurrent strong reads")
    final = log["final"]
    p = pools(final["memory"])
    blocks = final["blocks"]
    held = blocks["probation_bytes"] + blocks["protected_bytes"]
    require(final["metrics"]["cache"]["hot_namespaces"] == 0 and final["memory"]["used_bytes"] == held
            and p["block_and_partition_cache"]["current_bytes"] == held, "unexpected live memory after unload")
    return dict(breaker_checks=1, recovery_calls=2, recovery_requests=traffic["requests"],
                recovery_download=traffic["download"], unloaded=log["unloaded"], retained_blocks=held,
                process_hwm_kib=final["kib"]["VmHWM"])


def trial_arm(root, trial, arm, case, entries, queries, reference):
    stem = f"r{trial}-{arm}"
    log = read(root/(stem+".json"))
    init = log["initial"]
    require(log["trial"] == trial and log["arm"] == arm and log["sdk"] == case["sdk"][arm]
            and init["logical"] == init["allocated"] == 0, ("SDK or initial cache", stem))
    pools(init["memory"])
    polls = lines(root/(stem+".poll"))
    require(polls and all(a["end_ns"] <= b["start_ns"] for a, b in zip(polls, polls[1:])), "poll times")
    ops = [(i, k, r) for i, k in enumerate(KINDS) for r in (False, True)]
    windows = log["samples"] + [log["rejected"], log["concurrent"]]
    parts = list(partition(windows, lines(root/(stem+".wire"))))
    debug = diagnostics(log, parts[-2:], entries)
    rows = []
    prior = init
    for ((op, events), (i, kind, repeat)) in zip(parts[:-2], ops, strict=True):
        ctx = stem, kind, repeat
        require(op["kind"] == kind and op["repeat"] is repeat
                and prior["end_ns"] <= op["before"]["start_ns"] <= op["before"]["end_ns"] <= op["start_ns"]
                and op["end_ns"] <= op["after"]["start_ns"], ("schedule", ctx))
        recall = check_answers(op, queries[i], case, log)
        profile = op["profile"]
        fp = (op["hits"], profile and (profile["candidates_stage1"], profile["reranked_exact"]))
        require(reference.setdefault(kind, fp) == fp, ("answers or candidate counts changed", ctx))
        wall = (op["end_ns"]-op["start_ns"])//1000
        after = op["after"]
        samples = [s for s in polls if op["start_ns"] <= s["start_ns"] <= s["end_ns"] <= op["end_ns"]]
        require(wall < 1_000_000 or samples, ("no samples in long operation", ctx))
        charged = memory_row(op["before"], after, samples)
        stats = attribute(events, entries)
        methods = Counter(stats["methods"])
        sizes = {k: stats["by_class"].get(k, 0) for k in CLASSES}
        storage = {k: n-prior["metrics"]["storage"][k] for k, n in after["metrics"]["storage"].items()}
        require(sum(sizes.values()) == stats["download"] and methods["LIST"] == storage["lists"] == 1
                and storage["range_gets"] == methods["RANGE"]
                and storage["gets"] == methods["GET"] + methods["RANGE"]
                and storage["bytes_downloaded"] == sum(e["size"] for e in events if e["method"] != "LIST")
                and storage["retries"] == storage["puts"] == storage["deletes"] == 0, ("wire totals", ctx))
        cache = after["metrics"]["cache"]
        hit = [k for k in ("cold", "warm", "hot") if cache["hits_"+k] > prior["metrics"]["cache"]["hits_"+k]]
        status = hit[0] if len(hit) == 1 else ""
        residual = None
        if kind == "point":
            require(profile is None, ("unexpected point profile", ctx))
        else:
            status = profile["cache_status"]
            require(status in ("cold", "warm", "hot") and profile["result_count"] == 10, ("profile", ctx))
            if kind in ("vector", "hybrid"):
                require(0 < profile["reranked_exact"] <= profile["candidates_stage1"], ("no rerank", ctx))
            residual = profile["total_us"]-sum(profile[k+"_phase_us"] for k in ("prepare", "query", "fetch"))
            require(0 <= residual <= profile["total_us"] <= wall, ("overlapping phases", ctx))
        stage = {k: profile[k] if profile else None for k in PROFILE}
        row = dict(trial=trial, group="sequence", step=i, arm=arm, kind=kind, repeat=int(repeat),
                   cache=status, recall10=recall,
                   requests=stats["requests"], download=stats["download"], plan_sha256=stats["plan_sha256"],
                   wall_us=wall, cpu_us=op["cpu_ns"]//1000, http_union_us=stats["http_union_ns"]//1000,
                   logical=after["logical"], allocated=after["allocated"], residual_us=residual,
                   retries=storage["retries"], dedup=storage["range_dedup_hits"],
                   peak_parallel=after["metrics"]["storage"]["peak_parallel_ranges"],
                   profile_peak=profile.get("peak_mem_bytes") if profile else None,
                   hot_evictions=cache["hot_evictions"]-prior["metrics"]["cache"]["hot_evictions"],
                   breaker_trips=after["breakers"]["trips_total"]-prior["breakers"]["trips_total"],
                   query_memory_trips=after["breakers"]["query_memory_trips"]-prior["breakers"]["query_memory_trips"],
                   headroom_trips=after["breakers"]["memory_headroom_trips"]-prior["breakers"]["memory_headroom_trips"],
                   baseline_rss_kib=init["kib"]["VmRSS"], baseline_used=init["memory"]["used_bytes"],
                   **{k: methods[k] for k in ("GET", "RANGE", "LIST", "HEAD")}, **stage, **sizes, **charged)
        row.update(debug if kind == "hybrid" and repeat else dict.fromkeys(debug))
        plan = Counter((e["method"], e["key"], e["span"], e["status"]) for e in events)
        rows.append((row, plan))
        prior = after
    log["peak_kib"] = max(debug["process_hwm_kib"], max(s["kib"]["VmHWM"] for s in polls),
                          max(r["hwm_kib"] for r, _ in rows))
    rows[-1][0]["process_hwm_kib"] = log["peak_kib"]
    return rows, log


def verify(root, rounds=3, strict_plan=False, diagnose=False):
    case, entries, queries = fixture(root)
    rows, reference, cursor = [], {}, 0
    for trial in range(1, rounds+1):
        pair = {arm: trial_arm(root, trial, arm, case, entries, queries, reference) for arm in order(trial)}
        a, b = [v[1] for v in pair.values()]
        require(a["pid"] != b["pid"] and cursor < a["samples"][0]["start_ns"] < b["samples"][0]["start_ns"]
                < a["samples"][-1]["end_ns"], ("paired schedule", trial))
        cursor = max(a["concurrent"]["end_ns"], b["concurrent"]["end_ns"])
        for (old, p), (new, q) in zip(pair["before"][0], pair["after"][0], strict=True):
            same = p == q
            require(same == (old["plan_sha256"] == new["plan_sha256"]), "plan digest")
            if not same:
                why = ("different physical requests", trial, old["kind"], old["repeat"], old["cache"], new["cache"])
                print(why, file=sys.stderr)
                require(not strict_plan, why)
            for row in (old, new):
                row.update(same_plan=int(same), before_only=(p-q).total(), after_only=(q-p).total(),
                           request_delta=new["requests"]-old["requests"],
                           download_delta=new["download"]-old["download"])
                rows.append(row)
        peak = pair["after"][1]["peak_kib"]
        require(diagnose or peak <= RSS_LIMIT_KIB, ("3.5 GiB process limit", trial, peak))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--strict-plan", action="store_true", help="also reject any physical read change")
    parser.add_argument("--diagnose", action="store_true", help="show rows even if candidate RSS exceeds 3.5 GiB")
    a = parser.parse_args()
    rows = verify(a.root, strict_plan=a.strict_plan, diagnose=a.diagnose)
    emit(rows)
