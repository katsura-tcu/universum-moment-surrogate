"""Shared one-worker-per-core scheduling and immutable manifests for D2."""
import multiprocessing as mp
import os
import json
from pathlib import Path
import traceback
from time import time_ns
import d2 as d


def checks():
    for name in ("check_grad", "check_values"):
        res = d.read(d.HERE / (name + ".json"))
        if not res["ok"]:
            raise RuntimeError(f"Failed {name}")
        for src, sha in res["meta"]["hashes"].items():
            if d.sha(Path(src).read_bytes()) != sha:
                raise RuntimeError(f"Stale {name}: {src}")


def metadata(*scripts):
    meta = d.metadata(*scripts)
    # threadpoolctl enumeration order depends on OS library mapping, not on settings.
    meta["pools"].sort(key=lambda pool: pool["filepath"])
    return meta


def manifest(root, scripts, settings):
    d.expected()
    checks()
    meta = metadata("jobs.py", *scripts)
    payload = dict(settings=settings, meta=meta)
    fingerprint = d.sha(json.dumps(payload, sort_keys=True).encode())
    path = root / "manifest.json"
    if path.exists():
        previous = d.read(path)
        if previous["fingerprint"] != fingerprint or previous["payload"] != json.loads(json.dumps(payload)):
            raise RuntimeError(f"Manifest mismatch at {root}. Keep these results and investigate.")
    else:
        d.store(path, dict(start=d.stamp(), fingerprint=fingerprint, payload=payload))
    return fingerprint


def init_worker(cores):
    d.pin(cores.get())


def guarded(arg):
    fn, job, root = arg
    try:
        return fn(*job)
    except Exception:
        detail = dict(job=[str(a) for a in job], traceback=traceback.format_exc(), time=d.stamp())
        d.store(root / "failures" / f"{time_ns()}-{os.getpid()}.json", detail)
        raise


def run(fn, jobs, root, workers, prior=0):
    cpus = d.cpu_list()
    if not 1 <= workers <= 16:
        raise ValueError("workers must be 1..16")
    n = min(len(jobs), workers, len(cpus))
    total = len(jobs)+prior
    print(f"resume={prior} pending={len(jobs)} total={total} workers={n}", flush=True)
    if not jobs:
        return
    d.mn.load(d.mn.DEFAULT_ROOT)  # Read-only shared IDX arrays before fork.
    args = [(fn, job, root) for job in jobs]
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    for cpu in cpus[:n]:
        queue.put(cpu)
    with ctx.Pool(n, initializer=init_worker, initargs=(queue,)) as pool:
        for done, (name, summary) in enumerate(pool.imap_unordered(guarded, args, chunksize=1), prior+1):
            print(f"HUB_PROGRESS {done}/{total} {name}", flush=True)
            print(summary, flush=True)

