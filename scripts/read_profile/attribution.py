"""Account for a serial operation's relay88 requests against the immutable KSG2 map."""
from collections import Counter
from hashlib import sha256
import json
import re


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def intervals(obj):
    """Validate the physical partition once per touched segment. All ends are exclusive."""
    entries = obj["entries"]
    require(set(entries) == {"docs.kcol", "docs_vec.bin", "seg_meta.json", "vec.idx", "ft.idx"},
            "unexpected segment entries")
    result = []
    cursor = 0
    for name, (lo, hi) in sorted(entries.items(), key=lambda item: item[1][0]):
        require(cursor == lo < hi, "unmapped or overlapping entry")
        cursor = hi
        if name == "docs.kcol":
            edges = obj["docs_frame_edges"]
            require(len(edges) >= 4 and edges[0] == lo and edges[-1] == hi
                    and all(a < b for a, b in zip(edges, edges[1:])), "invalid KCOL frames")
            result.extend([(lo, edges[1], "docs_header"), (edges[1], edges[-2], "docs_body"),
                           (edges[-2], hi, "docs_footer")])
        elif name == "docs_vec.bin":
            start, slots, raw, stop = obj["kdvc_edges"]
            require(start == lo and slots == lo + 20 and slots < raw < hi == stop, "invalid KDVC")
            result.extend([(lo, slots, "kdvc_header"), (slots, raw, "kdvc_slots"),
                           (raw, hi, "kdvc_raw")])
        else:
            result.append((lo, hi, name))
    require(cursor == obj["footer_start"] < obj["size"], "invalid footer")
    return result + [(cursor, obj["size"], "footer")]


def attribute(events, entry_map):
    """Count wire bytes including duplicate reads. Only wall time merges overlapping intervals."""
    methods, by_class = Counter(), Counter()
    spans, plan, segments = [], [], {}
    download = 0
    for event in events:
        method, key, span = event["method"], event["key"], event["span"]
        size, status = event["size"], event["status"]
        start, end = event["start_ns"], event["end_ns"]
        require(all(type(n) is int and n >= 0 for n in (size, start, end))
                and end - start >= 20_000_000, "invalid length or delay below 20 ms")
        require(method in ("GET", "RANGE", "HEAD", "LIST") and event["uploaded"] == 0,
                "unexpected write")
        require(status == (206 if method == "RANGE" else 200), "unexpected response")
        require((method == "HEAD") == (size == 0), "unexpected response length")
        require(event["alias"] is (key in entry_map), "unexpected source")
        require(method == "RANGE" or span is None, "unexpected Range header")
        spans.append((start, end))
        plan.append((method, key, span, status))
        download += size
        methods[method] += 1
        if key not in entry_map:
            # This seed has an empty WAL, epoch zero and no mutable segment overlays.
            require((method == "LIST" and key == "ns/docs/")
                    or (method in ("GET", "HEAD") and key in
                        ("ns/docs/generation", "ns/docs/manifests/000000000000.json")),
                    "unmapped control or segment")
            if size:
                by_class["control"] += size
            continue
        require(method != "LIST", "LIST on segment")
        if method == "HEAD":
            continue
        obj = entry_map[key]
        if key not in segments:
            segments[key] = intervals(obj)
        lo, hi = 0, obj["size"]
        if method == "RANGE":
            match = re.fullmatch(r"bytes=([0-9]+)-([0-9]*)", span or "")
            require(match, "invalid Range")
            lo = int(match[1])
            if match[2]:
                hi = int(match[2]) + 1
        require(0 <= lo < hi <= obj["size"] and hi-lo == size, "invalid segment extent")
        for a, b, label in segments[key]:
            length = min(b, hi) - max(a, lo)
            if length > 0:
                by_class[label] += length
    require(sum(by_class.values()) == download, "byte accounting mismatch")
    union = cursor = 0
    for start, end in sorted(spans):
        union += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    digest = sha256(json.dumps(sorted(plan), separators=(",", ":")).encode()).hexdigest()
    return dict(requests=len(plan), download=download, http_union_ns=union,
                by_class=dict(by_class), methods=dict(methods), plan_sha256=digest)
