"""Fixed-update experiments. Explicit --pilot vs --full. Never reuse pilot as a main run."""
import argparse
import os
from functools import lru_cache
import d2 as d
from d2 import mn, np, now, f
import jobs
import pilot_cdf


def key(draw, init, cell):
    return f"d{draw:02d}_i{init}_{cell}"


def parse(cell):
    return ("P", "SUP") if cell == "SUP" else tuple(cell.split("-", 1))


def settings(full):
    return dict(full=full, draws=d.DRAWS if full else (7,), inits=d.INITS if full else (1,),
                cells=d.CELLS, points=d.POINTS, snaps=d.SNAPS, diag=d.DIAG,
                sizes=d.SIZES, common_n=d.COMMON_N, seed=d.ROOT_SEED, lr=mn.LR)


def all_keys(full):
    s = settings(full)
    return [(draw, init, cell) for cell in s["cells"] for draw in s["draws"] for init in s["inits"]]


@lru_cache(maxsize=40)
def identity(draw, init):
    ids = mn.split_ids(mn.DEFAULT_ROOT, draw)
    order = mn.pix_orders(d.N, d.STEPS, np.random.default_rng(init+40))
    return dict(train=d.digest(ids[d.N]), val=d.digest(ids["validation"]),
                initial=d.whash(mn.initialize(init)), order=d.digest(order))


def init_value(train, x, y, draw, init):
    m, k, tag = train.model, train.k, train.method
    if tag == "SUP":
        return None
    if tag in d.ANALYTIC:
        return d.ANALYTIC[tag](m, train.law, gradients=False)
    rng = np.random.default_rng(d.stream("init_eval", draw, init, k, tag))
    c, R = d.factors(x, y, k, tag.endswith("PCA")) if tag == "MC50" else (train.c, train.R)
    return d.eq3(m, d.sample(rng, c, R, d.SIZES[tag], tag.startswith("RQMC")), False)


def train_one(root, fingerprint, full, draw, init, cell):
    x, y, xv, yv, xt, yt = d.data(draw)
    k, tag = parse(cell)
    name = key(draw, init, cell)
    start = d.stamp()
    s = now()
    t = d.Training(x, y, draw, init, k, tag, monitor=True)
    setup_s = now()-s
    hashed = identity(draw, init)
    if d.whash(t.model) != hashed["initial"] or d.digest(t.order) != hashed["order"]:
        raise RuntimeError("Initial weights or supervised order changed")
    panels = "PF" if tag == "SUP" else k
    laws = {p: d.factors(x, y, p, fp64=True) for p in panels}
    curve, snaps = [], {}
    capture = draw in d.DIAG or not full

    def record(step, before, after):
        val = t.model.measure(xv, yv)
        common = {}
        for p, (c, R) in laws.items():
            rng = np.random.default_rng(d.stream("common", draw, init, p, "SUP", step))
            pixels = d.sample(rng, c, R, d.COMMON_N)
            common[p] = d.eq3(t.model, pixels, False)
        correct = len(yv)-val["errors"]
        curve.append(dict(step=step, val_ce=val["loss"], val_correct=correct, val_acc=correct/len(yv),
                          update_loss=before, aux_loss=after, common_eq3=common))
        if capture and step in d.SNAPS:
            snaps.update({f"s{step}_{p}": a.copy() for p, a in d.weights(t.model).items()})

    record(0, None, init_value(t, x, y, draw, init))
    update_s = 0.
    for step in range(1, d.STEPS+1):
        measure = step in d.POINTS
        tick = now()
        t.supervised()
        if not full and tag == "HC":
            pilot_cdf.count(t.model, t.law, t.counts)
        pre, post = t.auxiliary(measure)
        update_s += now()-tick
        if measure:
            record(step, pre, post)
    train_s = now()-s
    correct = len(yt) - t.model.measure(xt, yt)["errors"]
    old = d.expected().get((draw, init, k, tag))
    final = d.whash(t.model)
    if old is not None and old != correct:
        raise ValueError(f"{name}: historical mismatch {correct} vs {old}, weight sha256={final}")
    if not all(np.isfinite(a).all() for a in d.weights(t.model).values()):
        raise FloatingPointError(name)
    snap_hash = None
    if capture:
        path = root / "weights" / (name+".npz")
        d.store(path, snaps)
        snap_hash = d.sha(path.read_bytes())
    row = dict(name=name, draw=draw, init=init, cell=cell, fingerprint=fingerprint, start=start,
               cpu=sorted(os.sched_getaffinity(0)), setup_s=setup_s, updates_monitored_s=update_s,
               train_curves_s=train_s, with_test_and_snapshots_s=now()-s, identity=hashed,
               final_sha256=final, weights_sha256=snap_hash, aux_seed=t.seed, counts=t.counts,
               factor_sha256=d.digest(t.R) if hasattr(t, "R") else None, curve=curve,
               correct=correct, count=len(yt), expected=old, end=d.stamp(), complete=True)
    d.store(root / "runs" / (name+".json"), row)
    return name, f"{name} {train_s:.5f}s test={correct}/10000 prior={old} counts={t.counts}"


def validate(root, fingerprint, full, draw, init, cell):
    name = key(draw, init, cell)
    path = root / "runs" / (name+".json")
    if not path.exists():
        return None
    r = d.read(path)
    k, tag = parse(cell)
    old = d.expected().get((draw, init, k, tag))
    if (not r["complete"] or (r["name"], r["draw"], r["init"], r["cell"]) != (name, draw, init, cell)
            or r["fingerprint"] != fingerprint or r["identity"] != identity(draw, init)
            or r["count"] != 10000 or not 0 <= r["correct"] <= 10000
            or old != r["expected"] or (old is not None and r["correct"] != old)
            or [v["step"] for v in r["curve"]] != list(d.POINTS)):
        raise ValueError(f"Inconsistent result {path}")
    for v in r["curve"]:
        if (v["val_acc"] != v["val_correct"]/5000 or not 0 <= v["val_acc"] <= 1
                or set(v["common_eq3"]) != set("PF" if tag == "SUP" else k)
                or (v["aux_loss"] is None) != (tag == "SUP")
                or (v["update_loss"] is None) != (tag == "SUP" or v["step"] == 0)
                or not np.isfinite([v["val_ce"], *v["common_eq3"].values(),
                                    v["aux_loss"] or 0, v["update_loss"] or 0]).all()):
            raise ValueError(f"Bad curve {path}")
    if draw in d.DIAG or not full:
        snap = root / "weights" / (name+".npz")
        if r["weights_sha256"] != d.sha(snap.read_bytes()):
            raise ValueError(f"Inconsistent weights {snap}")
        with np.load(snap, allow_pickle=False) as z:
            if set(z.files) != {f"s{n}_{p}" for n in d.SNAPS for p in f.PARAMS}:
                raise ValueError(snap)
            for step, h in [(0, r["identity"]["initial"]), (d.STEPS, r["final_sha256"])]:
                if d.whash(mn.Model(*(z[f"s{step}_{p}"] for p in f.PARAMS))) != h:
                    raise ValueError((step, snap))
    return r


def audit(root, fingerprint, full):
    records = [validate(root, fingerprint, full, *a) for a in all_keys(full)]
    if None in records or len(list((root/"runs").glob("*.json"))) != len(records):
        raise ValueError(f"Missing or unexpected records at {root}")
    grouped = {(r["draw"], r["init"], r["cell"]): r for r in records}
    for draw, init, cell in grouped:
        if cell == "SUP":
            continue
        r = grouped[draw, init, cell]
        base = grouped[draw, init, "SUP"]
        k, tag = parse(cell)
        if (r["curve"][0]["common_eq3"][k] != base["curve"][0]["common_eq3"][k]
                or r["curve"][0]["val_ce"] != base["curve"][0]["val_ce"]):
            raise ValueError("Common evaluation mismatch")
        if tag == "RQMC64" and r["factor_sha256"] != grouped[draw, init, k+"-MC64"]["factor_sha256"]:
            raise ValueError("Mismatched factors")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--full", action="store_true")
    g.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    wall = now()
    full = args.full
    root = d.HERE / ("main" if full else "pilot_v2")
    keys = all_keys(full)
    if args.dry_run:
        print(root, len(keys), "jobs", sum(a[0] in d.DIAG or not full for a in keys), "weight files")
        return
    fingerprint = jobs.manifest(root, ["run_main.py", "pilot_cdf.py"], settings(full))
    pending = [a for a in keys if validate(root, fingerprint, full, *a) is None]
    pending.sort(key=lambda a: ("RQMC" not in a[-1], "HC" not in a[-1], a[-1][0] != "F"))
    jobs.run(train_one, [(root, fingerprint, full, *a) for a in pending], root, args.workers,
             len(keys)-len(pending))
    rows = audit(root, fingerprint, full)
    result = dict(started=len(pending), total=len(rows), verified_old=sum(r["expected"] is not None for r in rows),
                  sum_train_curves_s=sum(r["train_curves_s"] for r in rows), wall_s=now()-wall,
                  workers_requested=args.workers, end=d.stamp(), fingerprint=fingerprint)
    print(result)
    if pending or not (root/"summary.json").exists():
        d.store(root/"summary.json", result)


if __name__ == "__main__":
    main()
