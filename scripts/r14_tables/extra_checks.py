"""Remaining recomputations quoted in the revision-candidates report. Released
logs only: no new training and no new tests. Intervals follow Section 4.3 of
the manuscript (seed means within draw, 95% Student t across draw means).

Usage: python extra_checks.py <repo_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(sys.argv[1])
RES = REPO / "results"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)


def ci(by_draw):
    x = np.asarray(by_draw, dtype=float)
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def contrast(df, arm_col, left, right):
    a = df[df[arm_col] == left].set_index(["draw", "seed"]).test_correct
    b = df[df[arm_col] == right].set_index(["draw", "seed"]).test_correct
    d = (a - b).dropna() * 0.01
    assert len(d) == len(a) == len(b), (left, right)
    m, lo, hi = ci(d.groupby(level="draw").mean())
    return dict(mean=m, lo=lo, hi=hi, wins=int((d > 0).sum()), losses=int((d < 0).sum()), pairs=len(d))


# Tuned-baseline confirmation
print("## Tuned-baseline confirmation (20 draws x 5 seeds, sampled noise only)")
p = pd.read_csv(RES / "mnist/pixbase/results.csv")
rows = []
for n in [100, 1000]:
    pn = p[p.n == n]
    for base in ["plain", "base"]:
        ref = pn[pn.condition == base]
        for law in ["G", "P", "F"]:
            arm = pn[pn.condition == f"{base}-{law}"]
            r = contrast(pn, "condition", f"{base}-{law}", base)
            rows.append(dict(n=n, baseline=base, law=law, base_acc=ref.test_correct.mean() * 0.01,
                             aux_acc=arm.test_correct.mean() * 0.01,
                             sup_steps=int(arm.real_steps.iloc[0]), aux_steps=int(arm.aux_steps.iloc[0]),
                             allocation=arm.allocation.iloc[0], **r))
    r = contrast(pn, "condition", "base", "plain")
    rows.append(dict(n=n, baseline="tuned minus plain", law="-", **r))
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ------------------------------- independent-pixel controls (existing contrasts)
print("\n## E minus P and P* minus P (sampled noise, MNIST NumPy)")
c = pd.read_csv(RES / "mnist/univ/comparisons.csv")
print(c[(c.left == "E") & (c.right == "P")][["n", "mean", "lo", "hi", "wins", "pairs"]].round(4).to_string(index=False))
u = pd.read_csv(RES / "mnist/univ/results.csv")
for n in [100, 1000]:
    print("Pstar-P", n, {k: round(v, 4) for k, v in contrast(u[u.n == n], "condition", "Pstar", "P").items()})

# -------------------------------------- sample-moment CNN (six draws x 3 seeds)
print("\n## sample-moment CNN, eight conditions")
r = pd.read_csv(RES / "bridge/formula/results.csv")
rows = []
for ds in ["Fashion-MNIST", "CIFAR-10"]:
    for n in [1000, 5000]:
        x = r[(r.dataset == ds) & (r.n == n) & (r.model == "M2")]
        for law, (ns, fs) in {"Standard": ("original", "sample-original-full"), "P": ("P", "sample-P-full")}.items():
            gs, gf, gap = contrast(x, "arm", ns, "base"), contrast(x, "arm", fs, "base"), contrast(x, "arm", fs, ns)
            rows.append(dict(dataset=ds, n=n, law=law, base_acc=x[x.arm == "base"].test_correct.mean() * 0.01,
                             sampled_gain=gs["mean"], sg_lo=gs["lo"], sg_hi=gs["hi"],
                             formula_gain=gf["mean"], fg_lo=gf["lo"], fg_hi=gf["hi"],
                             gap=gap["mean"], gap_lo=gap["lo"], gap_hi=gap["hi"]))
T = pd.DataFrame(rows)
T["same_sign"] = np.sign(T.sampled_gain) == np.sign(T.formula_gain)
T["inside_0.2"] = (T.gap_lo > -0.2) & (T.gap_hi < 0.2)
T["excl_0"] = (T.gap_lo > 0) | (T.gap_hi < 0)
print(T.round(3).to_string(index=False))
print("same sign", int(T.same_sign.sum()), "| inside 0.2:", int(T["inside_0.2"].sum()),
      "| excludes 0:", int(T.excl_0.sum()))

# ---------------------------- fixed-weight loss and gradient at NB endpoints, F
print("\n## NB full-covariance endpoints, n=1000: loss gaps and gradient errors by draw")
e = pd.read_csv(REPO / "numerical_simulation/analysis/endpoint_comparison.csv")
z = e[(e.trajectory == "NB") & (e.law == "F") & (e.n == 1000)]
print(z[["draw", "AD", "AB", "CD"]].assign(BC=z.AD - z.AB - z.CD).round(6).to_string(index=False))
print("means:", z[["AD", "AB", "CD"]].mean().round(4).to_dict(), "BC", round((z.AD - z.AB - z.CD).mean(), 4))
g = pd.read_csv(REPO / "numerical_simulation/analysis/gradient_points.csv")
z = g[(g.trajectory == "NB") & (g.law == "F") & (g.n == 1000) & (g.phase == 100) & (g.layer == "all")]
print(z.pivot(index="draw", columns="method", values=["cosine", "norm_ratio", "relative_l2"]).round(4).to_string())
