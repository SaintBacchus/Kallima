"""Offline reconciliation for run.py. Requires only the standard library."""
import argparse
import csv
import json
from pathlib import Path
import sys

if __package__:
    from .attribution import attribute, require
    from .run import digest
else:
    from attribution import attribute, require
    from run import digest

CLASSES = ("control", "footer", "seg_meta.json", "docs_header", "docs_body", "docs_footer",
           "ft.idx", "vec.idx", "kdvc_header", "kdvc_slots", "kdvc_raw")


def read(path):
    return json.loads(path.read_bytes())


def partition(samples, wire):
    """Reject overlap and unclaimed traffic, including unexpected background requests."""
    cursor = 0
    used = 0
    for op in samples:
        start, end = op["start_ns"], op["end_ns"]
        require(cursor <= start < end, "overlapping operation windows")
        selected = [e for e in wire if start <= e["start_ns"] <= e["end_ns"] <= end]
        used += len(selected)
        cursor = end
        yield op, selected
    require(used == len(wire), "unassigned HTTP events")


def reconcile(folder, entries, group, arm, ops, sdk):
    stem = folder / (group + "-" + arm)
    logs = read(stem.with_suffix(".json"))
    require(logs["sdk_sha256"] == sdk and logs["samples"][0]["before"]["logical"] == 0,
            "wrong SDK or populated cache")
    wire = [json.loads(row) for row in stem.with_suffix(".wire").read_text().splitlines()]
    schedule = [(i, k, r) for i, k in ops for r in (False, True)]
    rows = []
    for ((op, events), key) in zip(partition(logs["samples"], wire), schedule, strict=True):
        require((op["index"], op["kind"], op["repeat"]) == key, "schedule")
        stats = attribute(events, entries)
        require(stats["methods"].get("LIST") == 1, "strong read")
        profile = op["profile"]
        row = dict(group=group, arm=arm, kind=key[1], repeat=int(key[2]),
                   requests=stats["requests"], download=stats["download"],
                   wall_us=(op["end_ns"] - op["start_ns"]) // 1000,
                   http_union_us=stats["http_union_ns"] // 1000,
                   hwm_kib=op["after"]["kib"]["VmHWM"], rss_kib=op["after"]["kib"]["VmRSS"],
                   allocated=op["after"]["allocated"], logical=op["after"]["logical"],
                   cpu_us=(op["after"]["cpu_ns"] - op["before"]["cpu_ns"]) // 1000,
                   engine_peak=op["memory"]["peak_bytes"], engine_used=op["memory"]["used_bytes"],
                   anon_kib=op["after"]["kib"]["RssAnon"], file_kib=op["after"]["kib"]["RssFile"])
        row.update({name: stats["by_class"].get(name, 0) for name in CLASSES})
        require(sum(row[k] for k in CLASSES) == row["download"], "unreported response bytes")
        if key[1] != "point":
            require(("prepare_phase_us" in profile) == (arm == "after"), "wrong SDK")
            require(profile["result_count"] == len(op["result"]["ids"]) == 10, "result count")
            for k in ("total_us", "prepare_phase_us", "query_phase_us", "fetch_phase_us"):
                row[k] = profile.get(k)
            row["residual_us"] = (profile["total_us"] - profile.get("prepare_phase_us", 0)
                                  - profile["query_phase_us"] - profile["fetch_phase_us"])
            require(0 <= row["residual_us"] <= profile["total_us"] <= row["wall_us"], "phase overlap")
        if key[2]:
            require(rows[-1][2] == op["result"], "cold and hot disagree")
        rows.append((row, stats["plan_sha256"], op["result"]))
    return rows


def verify(folder, layout_file, map_file):
    case = read(folder / "case.json")
    require(case["map_sha256"] == digest(map_file) and case["layout_sha256"] == digest(layout_file),
            "wrong layout or entry map")
    for k, value in read(Path(__file__).with_name("settings.json")).items():
        require(case[k] == value, "settings drift")
    require(case["sdk_hashes"]["before"] != case["sdk_hashes"]["after"], "identical SDKs")
    entries = read(map_file)
    layout = read(layout_file)
    require(layout["rows"] == 10_000_000 and layout["arms"]["readonly"] == case["prefix"]
            and len(entries) == 100 and entries.keys() == layout["objects"].keys(), "wrong fixture")
    for key, obj in entries.items():
        require(all(obj[k] == layout["objects"][key][k] for k in ("size", "sha256")), "map identity")
    ops = [[i, k] for i, k in enumerate(("point", "bm25", "vector", "hybrid"))]
    groups = {"sequence": ops, **{op[1]: [op] for op in ops[1:]}}
    require(groups == case["groups"], "missing case")
    rows = []
    for group, plan in groups.items():
        pair = [reconcile(folder, entries, group, arm, plan, case["sdk_hashes"][arm])
                for arm in ("before", "after")]
        for a, b in zip(*pair, strict=True):
            require(a[2] == b[2], (group, a[0]["kind"], "result changed"))
            require(a[1] == b[1], (group, a[0]["kind"], "physical reads changed"))
            rows.extend([a[0], b[0]])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "layout", "entry_map"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    records = verify(args.folder, args.layout, args.entry_map)
    writer = csv.DictWriter(sys.stdout, list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
