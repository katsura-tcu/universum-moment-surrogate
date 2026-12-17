"""Independent serial wall-clock comparison. Calibration is immutable in timing_v2.json."""
import argparse
import d2 as d
import jobs
from run_timing import solo, verify, train_clock, PATH


def conditions(full):
    # Rotate methods across paired draw/init groups to distribute slow CPU drift.
    cells = [(k, tag) for k in "PF" for tag in d.METHODS if k == "F" or not tag.endswith("PCA")]
    for draw in (d.DRAWS if full else (7,)):
        for init in (d.INITS if full else (1,)):
            j = (2*(draw-7)+init-1) % len(cells)
            for k, tag in cells[j:]+cells[:j]:
                yield draw, init, k, tag


def validate(row, fingerprint, key, ns):
    if row["fingerprint"] != fingerprint or row["key"] != key or row["budget_ns"] != ns:
        raise ValueError(key)
    if row["missing"]:
        if row["steps"] != 0 or row["correct"] is not None:
            raise ValueError(key)
        return
    if not (row["steps"] > 0 and 0 <= row["correct"] <= 10000 and
            row["accepted_total_ns"] <= ns < row["accepted_total_ns"] + row["rejected_step_ns"]):
        raise ValueError(key)


def one(root, key, fingerprint, ns, draw, init, k, tag):
    x, y, _, _, xt, yt = d.data(draw)
    name = root/"runs"/(key+".json")
    model, row = train_clock(x, y, draw, init, k, tag, ns)
    if not all(d.np.isfinite(a).all() for a in d.weights(model).values()):
        raise FloatingPointError(key)
    correct = None if row["missing"] else len(yt)-model.measure(xt, yt)["errors"]
    row.update(fingerprint=fingerprint, key=key, draw=draw, init=init, panel=k, method=tag,
               correct=correct, count=len(yt), end=d.stamp(), final_sha256=d.whash(model))
    validate(row, fingerprint, key, ns)
    d.store(name, row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    keys = list(conditions(args.full))
    root = d.HERE / ("budget" if args.full else "pilot_budget")
    if args.dry_run:
        print(root, len(keys), "serial jobs")
        return
    solo()
    timing = verify()
    fingerprint = jobs.manifest(root, ["run_timing.py", "run_main.py", "run_budget.py", "pilot_cdf.py"],
                                dict(full=args.full, timing_sha256=d.sha(PATH.read_bytes()), keys=keys))
    done, pending = 0, []
    for draw, init, k, tag in keys:
        key = f"d{draw:02d}_i{init}_{k}-{tag}"
        ns = timing["calibration"][k]["accepted_total_ns"]
        path = root / "runs" / (key+".json")
        if path.exists():
            validate(d.read(path), fingerprint, key, ns)
            done += 1
        else:
            pending.append((root, key, fingerprint, ns, draw, init, k, tag))
    print(f"resume={done} pending={len(pending)}")
    for job in pending:
        row = jobs.guarded((one, job, root))
        done += 1
        print(f"HUB_PROGRESS {done}/{len(keys)} {row['key']}", flush=True)
        print(row["steps"], row["accepted_total_ns"]/1e9, row["correct"], row["missing"], flush=True)


if __name__ == "__main__":
    main()
