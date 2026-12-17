"""Compute draw-level paired endpoint contrasts and pointwise means after the run audit."""
import argparse
import csv
import itertools
from collections import defaultdict
import d2 as d
import jobs
import run_main
import run_budget
from scipy.stats import t

CONTRASTS = (("CF", "MC50"), ("HC", "CF"), ("RQMC64", "MC64"))


def interval(values):
    n = len(values)
    mean = float(d.np.mean(values)) if n else None
    if n < 2:
        return dict(n=n, mean=mean, lower=None, upper=None)
    delta = float(t.ppf(.975, n-1)*d.np.std(values, ddof=1)/d.np.sqrt(n))
    return dict(n=n, mean=mean, lower=mean-delta, upper=mean+delta)


def dataset(full, budget):
    if budget:
        root = d.HERE/("budget" if full else "pilot_budget")
        keys = list(run_budget.conditions(full))
        manifest = d.read(root/"manifest.json")
        timing = d.read(run_budget.PATH)
        if d.sha(run_budget.PATH.read_bytes()) != manifest["payload"]["settings"]["timing_sha256"]:
            raise ValueError("Budget calibration changed")
        records = {}
        for draw, init, k, tag in keys:
            key = f"d{draw:02d}_i{init}_{k}-{tag}"
            r = d.read(root/"runs"/(key+".json"))
            run_budget.validate(r, manifest["fingerprint"], key, timing["calibration"][k]["accepted_total_ns"])
            records[draw, init, k, tag] = r
        if len(list((root/"runs").glob("*.json"))) != len(keys):
            raise ValueError("Unexpected budget records")
    else:
        root = d.HERE / ("main" if full else "pilot_v2")
        manifest = d.read(root/"manifest.json")
        rows = run_main.audit(root, manifest["fingerprint"], full)
        records = {}
        for r in rows:
            k, tag = run_main.parse(r["cell"])
            for panel in ("PF" if tag == "SUP" else k):
                records[r["draw"], r["init"], panel, tag] = r
    for path, sha in manifest["payload"]["meta"]["hashes"].items():
        if d.sha(d.Path(path).read_bytes()) != sha:
            raise RuntimeError("Changed input "+path)
    return root, records


def summarize(records, full, budget):
    """An incomplete draw does not supply a one-init estimate when two were planned."""
    draws = d.DRAWS if full else (7,)
    inits = d.INITS if full else (1,)
    out = defaultdict(list)
    for k in "PF":
        methods = list(d.METHODS if k == "F" else d.METHODS[:-1])
        for m in methods:
            runs = {(dr, i): records[dr, i, k, m] for dr, i in itertools.product(draws, inits)}
            valid = [dr for dr in draws if all(runs[dr, i]["correct"] is not None for i in inits)]
            for dr in draws:
                for i in inits:
                    r = runs[dr, i]
                    out["individuals"].append(dict(draw=dr, init=i, panel=k, method=m, correct=r["correct"],
                        count=r["count"], missing=r.get("missing"), steps=r.get("steps", d.STEPS),
                        accepted_s=r["accepted_total_ns"]/1e9 if budget else None))
            vals = [sum(runs[dr, i]["correct"] for i in inits)*100/(10000*len(inits)) for dr in valid]
            out["accuracy"].append(dict(panel=k, method=m, unit="percent", missing=len(draws)-len(valid),
                                        **interval(vals)))
            if budget:
                continue
            for j, step in enumerate(d.POINTS):
                for label in ("val_ce", "val_acc", "aux_loss", "update_loss", "common_eq3"):
                    values = []
                    for dr in valid:
                        cells = [runs[dr, i]["curve"][j][label] for i in inits]
                        if label == "common_eq3":
                            cells = [v[k] for v in cells]
                        if all(v is not None for v in cells):
                            values.append(sum(cells)/len(cells))
                    applicable = not ((m == "SUP" and label.endswith("_loss"))
                                      or (step == 0 and label == "update_loss"))
                    out["curves"].append(dict(panel=k, method=m, step=step, metric=label, applicable=applicable,
                                missing=len(draws)-len(values) if applicable else None, **interval(values)))
        for a, b in CONTRASTS:
            paired = []
            for dr in draws:
                diff = []
                for i in inits:
                    left, right = (records[dr, i, k, m]["correct"] for m in (a, b))
                    if None not in (left, right):
                        diff.append(left-right)
                pp = sum(diff)*100/(10000*len(inits)) if len(diff) == len(inits) else None
                out["draw_differences"].append(dict(panel=k, left=a, right=b, draw=dr, pp=pp))
                if pp is not None:
                    paired.append(pp)
            stats = interval(paired)
            legacy = a == "CF" and not budget
            inside = None
            if legacy and stats["n"] >= 2:
                inside = stats["lower"] > -.2 and stats["upper"] < .2
            out["contrasts"].append(dict(panel=k, left=a, right=b, unit="pp",
                scope="original contrast" if legacy else "exploratory contrast added in the revision",
                missing=len(draws)-len(paired), inside_open_02=inside, **stats))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    p.add_argument("--budget", action="store_true")
    args = p.parse_args()
    root, records = dataset(args.full, args.budget)
    tables = summarize(records, args.full, args.budget)
    for label, rows in tables.items():
        with (root/(label+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(label, len(rows))


if __name__ == "__main__":
    main()
