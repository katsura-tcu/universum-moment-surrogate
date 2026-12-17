"""Standalone D2 timing and calibration. Use on an otherwise idle host."""
import argparse
import os
from statistics import median
from time import perf_counter_ns as tick
import d2 as d
from d2 import np
import jobs
from run_main import parse

WARM, WIDTH, BLOCKS = 20, 200, 5
PATH = d.HERE / "timing_v2.json"


def solo():
    cpus = d.cpu_list()
    d.pin(4 if 4 in cpus else cpus[0])


def summary(ns):
    return dict(median_ms=median(ns)/1e6, min_ms=min(ns)/1e6, max_ms=max(ns)/1e6)


def block(t, n):
    aux = 0
    start = tick()
    for _ in range(n):
        t.supervised()
        if t.method != "SUP":
            a = tick()
            t.auxiliary()
            aux += tick()-a
    return dict(total_ns=tick()-start, aux_ns=aux if t.method != "SUP" else None)


def train_clock(x, y, draw, init, k, method, budget=None):
    """Count setup and complete updates. Exclude copying the last accepted iterate and scoring."""
    s = tick()
    tr = d.Training(x, y, draw, init, k, method, "timing" if budget is None else "train")
    elapsed = setup = tick()-s
    accepted = d.mn.Model(*(a.copy() for a in d.weights(tr.model).values()))
    source = tuple(d.weights(tr.model).values())
    dest = tuple(d.weights(accepted).values())
    n, rejected = 0, None
    reason = None
    if budget is not None and setup > budget:
        reason = "setup exceeds budget"
    else:
        while budget is not None or n < d.STEPS:
            t = tick()
            tr.supervised()
            if method != "SUP":
                tr.auxiliary()
            step = tick()-t
            if budget is not None and elapsed + step > budget:
                rejected = step
                if not n:
                    reason = "first complete step exceeds remaining budget"
                break
            elapsed += step
            n += 1
            for a, b in zip(dest, source):
                np.copyto(a, b)
    wall = tick()-s
    return accepted, dict(steps=n, setup_ns=setup, accepted_total_ns=elapsed, rejected_step_ns=rejected,
                          budget_ns=budget, wall_including_backup_ns=wall, missing=reason, seed=tr.seed)


def fixed_calibration(x, y, k):
    """One window = median wall time for 200 FP64 iid MC50 estimators including summation."""
    model = d.load_model(d.TRIAL/f"{k}-CF-2000.npz")
    c, R = d.factors(x, y, k, fp64=True)
    seed = d.stream("timing_fixed", 7, 1, k, "MC50")
    rng = np.random.default_rng(seed)
    times = []
    for n in (WARM, *([WIDTH]*BLOCKS)):
        total = np.zeros_like(d.flat(d.weights(model).values()))
        loss = 0.
        begin = tick()
        for _ in range(n):
            l, g = d.eq3(model, d.sample(rng, c, R, 50))
            total += d.flat(g)
            loss += l
        times.append(tick()-begin)
        if not np.isfinite(total).all() or not np.isfinite(loss):
            raise FloatingPointError(k)
    return dict(warm_ns=times[0], block_ns=times[1:], window_ns=median(times[1:]), seed=seed)


def verify():
    result = d.read(PATH)
    if not result["complete"] or result["cpu"] != sorted(os.sched_getaffinity(0)):
        raise RuntimeError("Incomplete calibration or CPU differs")
    for file, sha in result["meta"]["hashes"].items():
        if d.sha(d.Path(file).read_bytes()) != sha:
            raise RuntimeError(f"Timing source mismatch: {file}")
    if result["meta"] != jobs.metadata("run_timing.py", "run_main.py", "jobs.py", "pilot_cdf.py"):
        raise RuntimeError("Timing environment changed")
    return result


def measure():
    solo()
    jobs.checks()
    if PATH.exists():
        print("Already fixed", PATH, verify()["end"])
        return
    x, y, *_ = d.data(7)
    out = dict(start=d.stamp(), load=os.getloadavg(), cpu=sorted(os.sched_getaffinity(0)),
               meta=jobs.metadata("run_timing.py", "run_main.py", "jobs.py", "pilot_cdf.py"),
               warm=WARM, width=WIDTH, blocks=BLOCKS, draw=7, init=1, cells={}, order=[],
               calibration={}, fixed={})
    trainers = {}
    start = tick()
    for cell in d.CELLS:
        k, tag = parse(cell)
        s = tick()
        t = trainers[cell] = d.Training(x, y, 7, 1, k, tag, "timing")
        setup = tick()-s
        out["cells"][cell] = dict(setup_ns=setup, seed=t.seed, warm=block(t, WARM), raw=[])
    for b in range(BLOCKS):
        order = d.CELLS[b:] + d.CELLS[:b]
        out["order"].append(order)
        for cell in order:
            out["cells"][cell]["raw"].append(block(trainers[cell], WIDTH))
        print(f"timing block {b+1}/{BLOCKS}", flush=True)
    for cell, r in out["cells"].items():
        for label in ("aux", "total"):
            r[label] = None if cell == "SUP" and label == "aux" else summary(
                [a[label+"_ns"]/WIDTH for a in r["raw"]])
        print(cell, r["aux"], r["total"])
    for k in "PF":
        _, cal = train_clock(x, y, 7, 1, k, "MC50")
        out["calibration"][k] = cal
        out["fixed"][k] = fixed_calibration(x, y, k)
        print(k, "4000 training ns", cal["accepted_total_ns"], "fixed window ns", out["fixed"][k]["window_ns"])
    out.update(complete=True, end=d.stamp(), end_load=os.getloadavg(), total_s=(tick()-start)/1e9)
    d.store(PATH, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true", required=True)
    p.parse_args()
    measure()
