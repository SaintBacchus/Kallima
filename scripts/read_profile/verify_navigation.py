"""Compare Slice-99 wire requests without importing code from the evidence bundle."""

import argparse
import gzip
import json
import struct
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def request(key, offset, length):
    return key, "RANGE", f"bytes={offset}-{offset + length - 1}", length


def replacement(read):
    """Derive the exact five v1 prefixes and replacement from the physical root."""
    layout = json.loads(read("formal/auto/layout.json"))
    root = json.loads(read("nav-proof/auto/manifest.json"))
    refs = root["navigation"]
    check(len(root["segments"]) == 5 and len(refs) == 1, "unexpected layout")
    old = Counter()
    keys = []
    for segment in root["segments"]:
        key = f"ns/docs/segments/{segment['seg_id']}.kseg"
        keys.append(key)
        proof = layout["segment_proofs"][key]
        entry = proof["entries"]["vec.idx"]
        header = struct.unpack("<4sHBBIIIIQQQQQQII", bytes.fromhex(proof["header"]))
        check(header[:2] == (b"KRBQ", 1) and entry["encoding"] == "raw", key)
        # Flat KRBQ stores all coarse navigation before the first payload.
        old[request(key, entry["offset"], header[12])] += 1
    ref = refs[0]
    new = Counter([request(keys[ref["host"]], ref["offset"], ref["len"])])
    check(ref["len"] - sum(k[-1] * n for k, n in old.items()) == 664, ref)
    return old, new


def trial(read, arm, factor, rnd, visible, q, version, pilot):
    folder = "pilot" if pilot else "results"
    name = f"formal/{version}/{factor}/{arm}/{folder}/r{rnd}-v{visible}-q{q}.json"
    row = json.loads(read(name))
    trace = read(name + ".gz")
    check(sha256(trace).hexdigest() == row["wire_sha256"], name)
    check(row["root"] == sha256(read(f"formal/{arm}/layout.json")).hexdigest(), name)
    check((row["arm"], row["factor"], row["round"], row["vis"], row["q"], row["version"])
          == (arm, factor, rnd, visible, q, version), name)
    wire = json.loads(gzip.decompress(trace))
    check([p["phase"] for p in row["phases"]] == ["cold", "hot", "switch"], name)
    total = 0
    for p in row["phases"]:
        bag = Counter()
        for event in wire:
            if p["start_ns"] <= event["start_ns"] <= event["end_ns"] <= p["end_ns"]:
                method = event["method"]
                check(event["status"] == (206 if method == "RANGE" else 200), event)
                check(event["end_ns"] - event["start_ns"] >= 20_000_000, event)
                bag[event["key"], method, event["span"], event["size"]] += 1
        count = sum(bag.values())
        check(count == p["requests"] and count > 0, name)
        check(sum(k[-1] * n for k, n in bag.items()) == p["body_bytes"], name)
        if p["phase"] == "hot":
            check(count == 1 and next(iter(bag))[1] == "LIST", name)
        total += count
        profile = p["profile"]
        work = [profile[x] for x in ("partitions_probed", "candidates_stage1", "reranked_exact")]
        yield (p["phase"], p["q"], p["ids"], p["scores"], work), bag
    check(total == len(wire), name)


def verify(read, pilot):
    old, new = replacement(read)
    pairs = replaced = 0
    rounds = [1] if pilot else [1, 2, 3]
    for arm, factor, rnd, visible in product(("auto", "single"), (1, 4), rounds, (100, 20, 1)):
        for q in range(0, 1 if pilot else 100, 1 if visible == 100 else 11):
            key = arm, factor, rnd, visible, q
            a, b = (trial(read, *key, v, pilot) for v in ("before", "after"))
            for (result, before), (actual, after) in zip(a, b, strict=True):
                check(result == actual, ("different result or work", key, result[0]))
                if arm == "auto" and result[0] == "cold":
                    check(before - after == old and after - before == new,
                          ("unexpected replacement", key, before - after, after - before))
                    replaced += 1
                else:
                    check(before == after, ("unexpected wire delta", key, result[0]))
                pairs += 1
    print(f"{pairs} phase pairs verified, {replaced} cold five-to-one replacements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="ZIP archive or extracted directory")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.evidence.is_dir():
        verify(lambda name: (args.evidence / name).read_bytes(), args.pilot)
    else:
        with ZipFile(args.evidence) as archive:
            verify(archive.read, args.pilot)
