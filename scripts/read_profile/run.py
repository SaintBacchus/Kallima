"""Paired 10M read diagnostics. Requires the verified Slice-88 read-only overlay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def resources(cache):
    status = Path("/proc/self/status").read_text().splitlines()
    stats = {s.split(":")[0]: int(s.split()[1]) for s in status
             if s.startswith(("VmHWM:", "VmRSS:", "RssAnon:", "RssFile:"))}
    files = [p.stat() for p in cache.rglob("*") if p.is_file()]
    return dict(kib=stats, allocated=sum(s.st_blocks * 512 for s in files),
                logical=sum(s.st_size for s in files), cpu_ns=time.process_time_ns())


def worker():
    import kallima
    import numpy as np

    config = json.load(sys.stdin)
    cache = Path(config["cache"])
    matrix = np.load(config["matrix"], mmap_mode="r")
    sdk = next(Path(kallima.__file__).parent.glob("_kallima*.so"))
    require(sdk.is_relative_to(config["sdk"]), "unexpected SDK path")
    log = dict(sdk_sha256=digest(sdk), samples=[])
    start = time.monotonic_ns()
    db = kallima.open("s3://kallima-local/" + config["prefix"], cache_dir=str(cache),
                      access_key_id=os.environ["FT_USER"], region="us-east-1",
                      secret_access_key=Path(os.environ["FT_SECRET_FILE"]).read_text().strip(),
                      endpoint=f'http://127.0.0.1:{config["port"]}', allow_http=True,
                      **config["settings"])
    log["open_ns"] = time.monotonic_ns() - start
    try:
        for index, kind in config["ops"]:
            q = config["queries"][index]
            row = q["source"]
            vector = matrix[row].tolist()
            ident = f"d{row:012d}"
            for repeat in (False, True):
                before = resources(cache)
                start = time.monotonic_ns()
                if kind == "point":
                    docs = db.get("docs", [ident], include_vectors=True)
                    end = time.monotonic_ns()
                    require(len(docs) == 1 and docs[0].id == ident and docs[0].text == q["text"]
                            and np.array_equal(docs[0].vector, vector), "point mismatch")
                    ids, scores, profile = [ident], [], None
                else:
                    response = db.query(
                        "docs", text=q["term"] if kind != "vector" else None, mode=kind,
                        vector=vector if kind != "bm25" else None, top_k=10, rerank_exact=True,
                        consistency="strong", record_access=False, guardrails=config["guardrails"],
                        time_decay_weight=0.0, include_vectors=False, profile=True)
                    end = time.monotonic_ns()
                    docs = response.results
                    ids = [h.id for h in docs]
                    scores = [h.score for h in docs]
                    profile = response.to_dict()["profile"]
                    require(len(set(ids)) == len(docs) == 10 and scores == sorted(scores, reverse=True)
                            and all(h.text for h in docs), "invalid ranking")
                    if kind == "vector":
                        for h in docs:
                            other = matrix[int(h.id[1:])]
                            cosine = float(matrix[row] @ other / (np.linalg.norm(matrix[row]) * np.linalg.norm(other)))
                            require(abs(cosine - h.vector_score) < 4e-5, "vector score")
                result = dict(ids=ids, scores=scores, texts=[sha256(h.text.encode()).hexdigest() for h in docs])
                log["samples"].append(dict(index=index, kind=kind, repeat=repeat, start_ns=start,
                                           end_ns=end, before=before, after=resources(cache),
                                           result=result, profile=profile, memory=db.memory_stats()))
    finally:
        db.close()
    print(json.dumps(log, allow_nan=False))


def main():
    from relay88 import relay
    parser = argparse.ArgumentParser()
    for key in ("before", "after", "fixture", "layout", "settings", "out", "cache"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    layout = json.loads(args.layout.read_bytes())
    matrix = args.fixture / "embeddings.npy"
    require(layout["rows"] == 10_000_000 and digest(matrix) == layout["embeddings_sha256"], "matrix")
    settings = json.loads(args.settings.read_bytes())
    queries = json.loads((args.fixture / "inputs.json").read_bytes())["queries"][:4]
    ops = list(enumerate(("point", "bm25", "vector", "hybrid")))
    groups = {"sequence": ops, **{kind: [(i, kind)] for i, kind in ops[1:]}}
    hashes = {name: digest(next((getattr(args, name) / "kallima").glob("_kallima*.so")))
              for name in ("before", "after")}
    require(hashes["before"] != hashes["after"], "identical SDKs")
    case = dict(**settings, sdk_hashes=hashes, prefix=layout["arms"]["readonly"], queries=queries, groups=groups,
                layout_sha256=digest(args.layout), map_sha256=digest(args.fixture / "entry-map.json"))
    (args.out / "case.json").write_text(json.dumps(case, sort_keys=True))

    def run(arm):
        stem = args.out / (name + "-" + arm)
        sdk = str(getattr(args, arm).resolve())
        env = dict(os.environ, PYTHONPATH=sdk + os.pathsep + os.environ["PYTHONPATH"])
        with tempfile.TemporaryDirectory(dir=args.cache) as cache, relay(
                layout, "readonly", stem.with_suffix(".wire")) as server:
            cfg = dict(case, sdk=sdk, cache=cache, matrix=str(matrix.resolve()),
                       ops=plan, port=server.server_port)
            proc = subprocess.run([sys.executable, "-B", __file__, "worker"], env=env, check=True,
                                  text=True, input=json.dumps(cfg), stdout=subprocess.PIPE)
            stem.with_suffix(".json").write_text(proc.stdout)
            require(not server.errors, server.errors)
            print(name, arm, time.monotonic(), flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, plan in groups.items():
            list(pool.map(run, ("before", "after")))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        main()
