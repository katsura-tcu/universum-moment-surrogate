"""Recompute baseline accuracy, gains and surrogate-minus-sampled gaps from the
released integer test counts. No new training and no new tests: paired
differences, seed means within draw, two-sided 95% Student t interval across
draw means (the convention of the manuscript, Section 4.3).

Usage: python gain_tables.py <results_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def draw_ci(diff_pp_by_draw):
    """Mean and 95% t interval of draw means (pp)."""
    x = np.asarray(diff_pp_by_draw, dtype=float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return m, m - h, m + h, n


def paired(df, key_cols, arm_col, left, right, value="correct"):
    """Paired left-minus-right in pp. Pairs on key_cols + draw + seed."""
    idx = key_cols + ["draw", "seed"]
    a = df[df[arm_col] == left].set_index(idx)[value]
    b = df[df[arm_col] == right].set_index(idx)[value]
    assert a.index.is_unique and b.index.is_unique, (left, right)
    d = (a - b).dropna() * 0.01
    assert len(d) == len(a) == len(b), (left, right, len(d), len(a), len(b))
    return d


def summarize(d):
    """d: Series indexed by (..., draw, seed) in pp for one condition."""
    by_draw = d.groupby(level="draw").mean()
    m, lo, hi, n = draw_ci(by_draw.values)
    wins = int((d > 0).sum())
    losses = int((d < 0).sum())
    return dict(mean=m, lo=lo, hi=hi, draws=n, pairs=len(d), wins=wins, losses=losses)


def acc_mean(df, arm_col, arm, value="correct"):
    s = df[df[arm_col] == arm][value]
    return s.mean() * 0.01


rows = []

# ---------------------------------------------------------------- MNIST NumPy
f = pd.read_csv(RES / "mnist/univ_formula/individuals.csv")
for n in [100, 300, 1000, 3000, 10000]:
    fn = f[f.n == n]
    base = acc_mean(fn, "panel", "plain")
    for law in ["G", "M", "S", "P", "F", "W", "B", "PW"]:
        ns, fs = f"noise:{law}", f"F2c:{law}"
        gs = summarize(paired(fn, [], "panel", ns, "plain"))
        gf = summarize(paired(fn, [], "panel", fs, "plain"))
        gap = summarize(paired(fn, [], "panel", fs, ns))
        rows.append(dict(study="MNIST NumPy plain (20x2)", dataset="MNIST", n=n, law=law,
                         base_acc=base,
                         sampled_acc=acc_mean(fn, "panel", ns),
                         surrogate_acc=acc_mean(fn, "panel", fs),
                         sampled_gain=gs["mean"], sampled_lo=gs["lo"], sampled_hi=gs["hi"],
                         sampled_wins=gs["wins"], sampled_losses=gs["losses"],
                         surrogate_gain=gf["mean"], surrogate_lo=gf["lo"], surrogate_hi=gf["hi"],
                         surrogate_wins=gf["wins"], surrogate_losses=gf["losses"],
                         gap=gap["mean"], gap_lo=gap["lo"], gap_hi=gap["hi"],
                         draws=gap["draws"], pairs=gap["pairs"]))

# ------------------------------------------------- cross-dataset FC (PyTorch)
b = pd.read_csv(RES / "bridge/formula_more/new_individuals.csv")
b["correct"] = b["test_correct"]
assert (b.status == "ok").all()
LAWS = {"Standard": ("original", "dense-original-full"), "P": ("P", "dense-P-full")}
for ds in ["MNIST", "Fashion-MNIST", "CIFAR-10"]:
    for n in [1000, 5000]:
        bn = b[(b.dataset == ds) & (b.n == n) & (b.model == "M1")]
        base = acc_mean(bn, "arm", "base")
        for law, (ns, fs) in LAWS.items():
            gs = summarize(paired(bn, [], "arm", ns, "base"))
            gf = summarize(paired(bn, [], "arm", fs, "base"))
            gap = summarize(paired(bn, [], "arm", fs, ns))
            rows.append(dict(study="Cross-dataset FC confirmation (18x3)", dataset=ds, n=n, law=law,
                             base_acc=base,
                             sampled_acc=acc_mean(bn, "arm", ns),
                             surrogate_acc=acc_mean(bn, "arm", fs),
                             sampled_gain=gs["mean"], sampled_lo=gs["lo"], sampled_hi=gs["hi"],
                             sampled_wins=gs["wins"], sampled_losses=gs["losses"],
                             surrogate_gain=gf["mean"], surrogate_lo=gf["lo"], surrogate_hi=gf["hi"],
                             surrogate_wins=gf["wins"], surrogate_losses=gf["losses"],
                             gap=gap["mean"], gap_lo=gap["lo"], gap_hi=gap["hi"],
                             draws=gap["draws"], pairs=gap["pairs"]))

T = pd.DataFrame(rows)
T["same_sign"] = np.sign(T.sampled_gain) == np.sign(T.surrogate_gain)
T["gap_ci_in_0.2"] = (T.gap_lo > -0.2) & (T.gap_hi < 0.2)
T["gap_ci_excl_0"] = (T.gap_lo > 0) | (T.gap_hi < 0)
T["err_red_sampled_pct"] = 100 * T.sampled_gain / (100 - T.base_acc)
T["err_red_surrogate_pct"] = 100 * T.surrogate_gain / (100 - T.base_acc)
T.to_csv(OUT / "gain_gap_table.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
show = ["dataset", "n", "law", "base_acc", "sampled_gain", "sampled_lo", "sampled_hi",
        "surrogate_gain", "surrogate_lo", "surrogate_hi", "gap", "gap_lo", "gap_hi",
        "same_sign", "gap_ci_in_0.2", "gap_ci_excl_0"]
for study, g in T.groupby("study", sort=False):
    print("\n##", study)
    print(g[show].to_string(index=False))

print("\n## counts")
m = T[T.study.str.startswith("MNIST NumPy")]
ind = m[m.law.isin(["G", "M", "S", "P"])]
print("independent 20 cells: max |gap| =", ind.gap.abs().max(),
      "| inside 0.2:", int(ind["gap_ci_in_0.2"].sum()),
      "| CI excludes 0:", int(ind["gap_ci_excl_0"].sum()),
      "| max |CI endpoint| =", max(ind.gap_lo.abs().max(), ind.gap_hi.abs().max()))
for law in ["F", "W", "B", "PW"]:
    c = m[m.law == law]
    print(law, "| inside 0.2:", int(c["gap_ci_in_0.2"].sum()), "/", len(c),
          "| gap range:", c.gap.min(), c.gap.max(), "| same sign:", int(c.same_sign.sum()))
x = T[T.study.str.startswith("Cross")]
print("cross-dataset 12: same sign", int(x.same_sign.sum()), "| inside 0.2:", int(x["gap_ci_in_0.2"].sum()),
      "| max |gap| =", x.gap.abs().max(), "| CI excludes 0:", int(x["gap_ci_excl_0"].sum()))

# ------------------------------------------------------ ablations (Table 3)
print("\n## ablations, P, MNIST NumPy")
ab = []
for n in [100, 300, 1000]:
    fn = f[f.n == n]
    for arm in ["out_only:P", "hid_only:P", "pos_only:P", "spread_only:P", "first_only:P", "last_only:P",
                "F2c:P", "noise:P"]:
        s = summarize(paired(fn, [], "panel", arm, "plain"))
        ab.append(dict(n=n, arm=arm, **s))
for arm in ["out_only:G", "hid_only:G", "pos_only:G", "spread_only:G", "out_only:F", "hid_only:F",
            "pos_only:F", "spread_only:F"]:
    fn = f[f.n == 1000]
    s = summarize(paired(fn, [], "panel", arm, "plain"))
    ab.append(dict(n=1000, arm=arm, **s))
A = pd.DataFrame(ab)
A.to_csv(OUT / "ablation_table.csv", index=False)
print(A.to_string(index=False))

# -------------------------------------- W versus PW, B versus P (sampled noise)
print("\n## sampled-noise law contrasts (MNIST NumPy)")
lc = []
for n in [100, 300, 1000, 3000, 10000]:
    fn = f[f.n == n]
    for l, r in [("noise:PW", "noise:W"), ("noise:W", "noise:F"), ("noise:B", "noise:P"),
                 ("noise:PW", "noise:P"), ("F2c:PW", "F2c:W")]:
        s = summarize(paired(fn, [], "panel", l, r))
        lc.append(dict(n=n, left=l, right=r, **s))
L = pd.DataFrame(lc)
L.to_csv(OUT / "law_contrasts.csv", index=False)
print(L.to_string(index=False))
