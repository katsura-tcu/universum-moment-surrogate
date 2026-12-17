"""Same-weight diagnosis. --pilot uses D1 CF midpoint; --full needs the complete main set.
Run --budget separately on the timing CPU, after the ordinary diagnostics.
"""
import argparse
from time import perf_counter_ns as tick
import d2 as d
from d2 import np, f, now
import jobs
import run_main
import run_timing

REPS, BS, WINDOWS = 200, 1000, 5
SAMPLE_METHODS = ("MC50", "MC64", "RQMC64")


def cases(full):
    if not full:
        return [(7, 1, k, "CF", 2000) for k in "PF"]
    return [(draw, init, k, path, step) for k in "FP" for draw in d.DIAG for init in d.INITS
            for path in ("MC50", "CF") for step in d.SNAPS if step != 0 or path == "MC50"]


def key(case):
    draw, init, k, path, step = case
    return run_main.key(draw, init, k+"-"+path) + f"_s{step}"


def load(case, full):
    draw, init, k, path, step = case
    x, y, *_ = d.data(draw)
    if full:
        name = run_main.key(draw, init, k+"-"+path)
        model = d.load_model(d.HERE/"main"/"weights"/(name+".npz"), step)
    else:
        model = d.load_model(d.TRIAL/f"{k}-CF-2000.npz")
    law = f.gaussian(x, y, k)
    return model, law, d.factors(x, y, k, fp64=True, law=law)


def seed(domain, case, method="SUP", window=0):
    draw, init, k, path, step = case
    return d.stream(domain, draw, init, k, method, d.METHODS.index(path), step, window)


def reference(model, factor, case, full):
    """Block means with online, coordinate-wise Welford standard errors."""
    blocks = 1000 if full else 100
    init = seed("reference" if full else "pilot_ref", case)
    rng = np.random.default_rng(init)
    ls = []
    avg = np.zeros_like(d.flat(d.weights(model).values()))
    m2 = np.zeros_like(avg)
    start = now()
    for b in range(1, blocks+1):
        value, grad = d.eq3(model, d.sample(rng, *factor, BS))
        ls.append(value)
        a = d.flat(grad)
        delta = a-avg
        avg += delta/b
        m2 += delta*(a-avg)
    se = np.sqrt(np.maximum(m2, 0.) / (blocks * (blocks-1)))
    loss = float(np.mean(ls))
    if not np.isfinite(avg).all() or not np.isfinite(se).all() or not np.isfinite(loss):
        raise FloatingPointError(case)
    info = dict(loss=loss, loss_se=np.std(ls, ddof=1)/np.sqrt(blocks), gnorm=np.linalg.norm(avg),
                g_se_l2=np.linalg.norm(se), seconds=now()-start, n=BS*blocks, block_size=BS,
                blocks=blocks, block_losses=ls, seed=init)
    return info, avg, se


def errors(loss, g, ref, ref_g):
    a, b = np.linalg.norm(g), np.linalg.norm(ref_g)
    delta = np.linalg.norm(g-ref_g)
    return dict(loss=loss, signed=loss-ref, absolute=abs(loss-ref), gnorm=a, l2=delta,
                relative=delta/b if b else None, cosine=np.dot(g, ref_g)/(a*b) if a and b else None)


def summarize(rows):
    out = {}
    for name in ("loss", "signed", "absolute", "gnorm", "l2", "relative", "cosine"):
        values = [r[name] for r in rows if r.get(name) is not None]
        n = len(values)
        sd = float(np.std(values, ddof=1)) if n > 1 else None
        out[name] = dict(n=n, mean=float(np.mean(values)) if n else None, sd=sd,
                         se=sd/np.sqrt(n) if sd is not None else None)
    return out


def diagnose(root, fingerprint, case, full):
    name = key(case)
    model, law, factor = load(case, full)
    before = d.whash(model)
    start = now()
    ref, ref_g, gse = reference(model, factor, case, full)
    out = dict(name=name, case=case, fingerprint=fingerprint, weight_sha256=before,
               reference=ref, methods={})
    for tag, fn in d.ANALYTIC.items():
        value, grad = fn(model, law)
        row = errors(value, d.flat(grad), ref["loss"], ref_g)
        out["methods"][tag] = dict(summary=summarize([row]), raw=[row])
    for tag in SAMPLE_METHODS:
        s = seed("replicate" if full else "pilot_rep", case, tag)
        rng = np.random.default_rng(s)
        rows = []
        for _ in range(REPS):
            pixels = d.sample(rng, *factor, d.SIZES[tag], tag == "RQMC64")
            value, grad = d.eq3(model, pixels)
            rows.append(errors(value, d.flat(grad), ref["loss"], ref_g))
        out["methods"][tag] = dict(seed=s, batch_size=d.SIZES[tag], summary=summarize(rows), raw=rows)
    if d.whash(model) != before:
        raise RuntimeError("Weight mutation")
    vec = root/"vectors"/(name+".npz")
    d.store(vec, dict(gradient=ref_g, coordinate_se=gse))
    out.update(seconds=now()-start, vectors_sha256=d.sha(vec.read_bytes()), end=d.stamp(), complete=True)
    d.store(root/"runs"/(name+".json"), out)
    return name, (f"{name} {out['seconds']:.3f}s loss={ref['loss']:.8g} se={ref['loss_se']:.3g} "
                  f"gradient={ref['gnorm']:.8g} se_l2={ref['g_se_l2']:.3g}")


def window(model, factor, case, tag, idx, ns, ref, ref_g, full):
    # Separate streams for pilot, fixed wall-time diagnostics and single-batch diagnostics.
    s = seed("fixed_budget", case, tag, idx) + [int(full)]
    rng = np.random.default_rng(s)
    n = elapsed = 0
    total_g = np.zeros_like(ref_g)
    total_loss = 0.
    start = tick()
    while True:
        batch = d.sample(rng, *factor, d.SIZES[tag], tag == "RQMC64")
        loss, g = d.eq3(model, batch)
        next_loss, next_g = total_loss+loss, total_g+d.flat(g)
        stop = tick()-start
        if stop > ns:
            break
        n += 1
        elapsed = stop
        total_loss, total_g = next_loss, next_g
    row = dict(seed=s, batches=n, samples=n*d.SIZES[tag], accepted_ns=elapsed, first_excess_ns=stop,
               missing=None if n else "no complete batch within budget")
    if n:
        row.update(errors(total_loss/n, total_g/n, ref, ref_g))
    return row


def budgeted(root, fingerprint, case, full, base, ns):
    name = key(case)
    model, _, factor = load(case, full)
    prior = d.read(base/"runs"/(name+".json"))
    if prior["weight_sha256"] != d.whash(model):
        raise ValueError(name)
    with np.load(base/"vectors"/(name+".npz"), allow_pickle=False) as z:
        ref_g = z["gradient"]
    ref = prior["reference"]["loss"]
    raw = {tag: [] for tag in SAMPLE_METHODS}
    for idx in range(WINDOWS):
        j = idx % len(raw)
        for tag in SAMPLE_METHODS[j:] + SAMPLE_METHODS[:j]:
            raw[tag].append(window(model, factor, case, tag, idx, ns, ref, ref_g, full))
    results = {tag: dict(raw=rows, summary=summarize(rows)) for tag, rows in raw.items()}
    d.store(root/"runs"/(name+".json"), dict(name=name, case=case, fingerprint=fingerprint,
            weight_sha256=d.whash(model), methods=results, window_ns=ns, complete=True, end=d.stamp()))
    return name, str({tag: [v["batches"] for v in rows] for tag, rows in raw.items()})


def done(root, fingerprint, case, full, budget):
    name = key(case)
    path = root/"runs"/(name+".json")
    if not path.exists():
        return False
    r = d.read(path)
    if (not r["complete"] or r["fingerprint"] != fingerprint or tuple(r["case"]) != case
            or r["name"] != name):
        raise ValueError(name)
    for tag in SAMPLE_METHODS:
        if len(r["methods"][tag]["raw"]) != (WINDOWS if budget else REPS):
            raise ValueError((name, tag))
    if not budget:
        vec = root/"vectors"/(name+".npz")
        if (r["vectors_sha256"] != d.sha(vec.read_bytes())
                or r["reference"]["n"] != (1000000 if full else 100000)
                or any(len(r["methods"][tag]["raw"]) != 1 for tag in d.ANALYTIC)):
            raise ValueError(name)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--full", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 17))
    p.add_argument("--budget", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.budget and a.workers not in (None, 1):
        p.error("--budget requires serial measurement")
    full = a.full
    base = d.HERE / ("diag" if full else "pilot_diag")
    keys = cases(full)
    if a.dry_run:
        print(len(keys), "distinct cases", 1000000 if full else 100000, "reference samples per case",
              WINDOWS if a.budget else REPS, "windows" if a.budget else "repetitions per sampler")
        return
    if a.budget:
        run_timing.solo()
    if full:
        folder = d.HERE/"main"
        if not (folder/"manifest.json").exists():
            raise RuntimeError("Run run_main.py --full first")
        mid = jobs.manifest(folder, ["run_main.py", "pilot_cdf.py"], run_main.settings(True))
        recs = run_main.audit(folder, mid, True)
        hashes = {r["name"]: r["weights_sha256"] for r in recs if r["weights_sha256"]}
    else:
        hashes = {k: d.sha((d.TRIAL/f"{k}-CF-2000.npz").read_bytes()) for k in "PF"}
    settings = dict(full=full, hashes=hashes, cases=keys, reps=REPS, block_size=BS)
    scripts = ["run_diag.py", "run_main.py", "pilot_cdf.py"]
    if a.budget and not (base/"manifest.json").exists():
        raise RuntimeError("Run the same command without --budget first")
    fid = jobs.manifest(base, scripts, settings)
    missing = [case for case in keys if not done(base, fid, case, full, False)]
    if not a.budget:
        jobs.run(diagnose, [(base, fid, case, full) for case in missing], base, a.workers or 16,
                 len(keys)-len(missing))
        if any(not done(base, fid, case, full, False) for case in keys):
            raise RuntimeError("Incomplete diagnostics")
        return
    if missing:
        raise RuntimeError("Complete fixed-weight diagnostics before --budget")
    timing = run_timing.verify()
    root = base.with_name(base.name+"_budget")
    fid = jobs.manifest(root, scripts+["run_timing.py"], dict(parent=fid, windows=WINDOWS,
                        timing_sha256=d.sha(run_timing.PATH.read_bytes())))
    missing = [case for case in keys if not done(root, fid, case, full, True)]
    print("pending", len(missing))
    for j, case in enumerate(missing, len(keys)-len(missing)+1):
        ns = timing["fixed"][case[2]]["window_ns"]
        name, text = jobs.guarded((budgeted, (root, fid, case, full, base, ns), root))
        print(f"HUB_PROGRESS {j}/{len(keys)} {name}", text, flush=True)


if __name__ == "__main__":
    main()
