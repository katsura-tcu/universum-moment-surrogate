"""Format the manuscript tables (Markdown and LaTeX bodies) from the
outputs of gain_tables.py and extra_checks.py. Formatting only.

Usage: python make_tables.py <repo_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
RES = REPO / "results"

T = pd.read_csv(OUT / "gain_gap_table.csv")
A = pd.read_csv(OUT / "ablation_table.csv")

# Means printed in the manuscript at exact rounding ties. Keep its digits so the
# generated rows agree with the printed tables.
PRINTED = {
    ("MNIST", 100, "G", "gap"): "+0.001",
    ("MNIST", 100, "P", "surrogate_gain"): "+0.385",
    ("MNIST", 1000, "M", "sampled_gain"): "+1.214",
    ("MNIST", 1000, "M", "gap"): "-0.053",
    ("MNIST", 3000, "M", "surrogate_gain"): "+0.901",
    ("MNIST", 10000, "P", "sampled_gain"): "+0.223",
    ("MNIST", 1000, "W", "surrogate_gain"): "-0.110",
    ("MNIST", 3000, "W", "gap"): "-0.502",
}
LAW_MD = {"G": "G", "M": "Pixelwise mean", "S": "Pixelwise variance", "P": "P", "F": "F", "W": "W", "B": "B",
          "PW": "Diagonal W", "Standard": "Standard"}
LAW_TEX = {"G": r"\(\mathsf{G}\)", "M": "Pixelwise mean", "S": "Pixelwise variance", "P": r"\(\mathsf{P}\)",
           "F": r"\(\mathsf{F}\)", "W": r"\(\mathsf{W}\)", "B": r"\(\mathsf{B}\)", "PW": r"Diagonal \(\mathsf{W}\)",
           "Standard": "Standard"}


def f3(x):
    return f"{x:+.3f}"


def cell(row, key, lo, hi, tex=False):
    m = PRINTED.get((row.dataset, int(row.n), row.law, key), f3(row[key]))
    if tex:
        return rf"\({m}\;[{f3(row[lo])},{f3(row[hi])}]\)"
    return f"{m} [{f3(row[lo])}, {f3(row[hi])}]"


def three(row, tex=False):
    return [cell(row, "sampled_gain", "sampled_lo", "sampled_hi", tex),
            cell(row, "surrogate_gain", "surrogate_lo", "surrogate_hi", tex),
            cell(row, "gap", "gap_lo", "gap_hi", tex)]


def n_fmt(n):
    return f"{int(n):,}"


md, tex = [], []

# ties not covered by PRINTED (new numbers: either digit is acceptable)
for _, r in T.iterrows():
    for k in ["sampled_gain", "surrogate_gain", "gap"]:
        if abs(r[k] * 1e4 - round(r[k] * 1e4)) < 1e-6 and int(round(abs(r[k]) * 1e4)) % 10 == 5:
            print("tie:", r.dataset, int(r.n), r.law, k, r[k], "->", PRINTED.get((r.dataset, int(r.n), r.law, k), f3(r[k])))

M = T[T.study.str.startswith("MNIST NumPy")]
X = T[T.study.str.startswith("Cross")]

# ----------------------------------------------------------------- Table 1
md.append("### Table 1: MNIST, independent-pixel Gaussian noise, 20 conditions\n")
md.append("| Training images (supervised accuracy) | Law | Sampled gain (pp) | Surrogate gain (pp) | Surrogate − sampled (pp) |")
md.append("|---|---|---|---|---|")
tex.append("% ---- Table 1 : MNIST independent-pixel laws")
for n in [100, 300, 1000, 3000, 10000]:
    for i, law in enumerate(["G", "M", "S", "P"]):
        r = M[(M.n == n) & (M.law == law)].iloc[0]
        head = f"{n_fmt(n)} ({r.base_acc:.2f}%)" if i == 0 else ""
        md.append(f"| {head} | {LAW_MD[law]} | " + " | ".join(three(r)) + " |")
        head_t = rf"{n_fmt(n)} ({r.base_acc:.2f}\%)" if i == 0 else ""
        tex.append(f"{head_t} & {LAW_TEX[law]} & " + " & ".join(three(r, True)) + r"\\")
    tex.append(r"\addlinespace")

# ----------------------------------------------------------------- Table 2
md.append("\n### Table 2: cross-dataset fully connected confirmation, 12 conditions\n")
md.append("| Dataset, training images (supervised accuracy) | Law | Sampled gain (pp) | Surrogate gain (pp) | Surrogate − sampled (pp) |")
md.append("|---|---|---|---|---|")
tex.append("% ---- Table 2 : cross-dataset fully connected confirmation")
for ds in ["MNIST", "Fashion-MNIST", "CIFAR-10"]:
    for n in [1000, 5000]:
        for i, law in enumerate(["Standard", "P"]):
            r = X[(X.dataset == ds) & (X.n == n) & (X.law == law)].iloc[0]
            head = f"{ds}, {n_fmt(n)} ({r.base_acc:.2f}%)" if i == 0 else ""
            md.append(f"| {head} | {LAW_MD[law]} | " + " | ".join(three(r)) + " |")
            head_t = rf"{ds}, {n_fmt(n)} ({r.base_acc:.2f}\%)" if i == 0 else ""
            tex.append(f"{head_t} & {LAW_TEX[law]} & " + " & ".join(three(r, True)) + r"\\")
        tex.append(r"\addlinespace")

# ------------------------------------------------ correlated laws (Supplement)
md.append("\n### Supplement: MNIST, correlated noise and diagonal W, five sizes\n")
md.append("| Training images | Law | Sampled gain (pp) | Surrogate gain (pp) | Surrogate − sampled (pp) |")
md.append("|---|---|---|---|---|")
tex.append("% ---- Supplement : correlated laws, all five sizes")
for n in [100, 300, 1000, 3000, 10000]:
    for i, law in enumerate(["F", "W", "B", "PW"]):
        r = M[(M.n == n) & (M.law == law)].iloc[0]
        head = n_fmt(n) if i == 0 else ""
        md.append(f"| {head} | {LAW_MD[law]} | " + " | ".join(three(r)) + " |")
        tex.append(f"{head} & {LAW_TEX[law]} & " + " & ".join(three(r, True)) + r"\\")
    tex.append(r"\addlinespace")

# ----------------------------------------------------------------- ablations
ROWS = [("out_only:P", "Output penalty only"), ("hid_only:P", "Hidden penalty only"),
        ("pos_only:P", "Position only"), ("spread_only:P", "Spread only"),
        ("first_only:P", "First layer only"), ("last_only:P", "Output layer only"),
        ("F2c:P", "Full surrogate")]
# ("F2c:P", 100) is the same quantity as the supplementary-table surrogate gain printed as +0.385.
AP = {("out_only:P", 1000): "+1.450", ("hid_only:P", 1000): "+1.089", ("last_only:P", 1000): "-2.576",
      ("F2c:P", 100): "+0.385"}
md.append("\n### Table 3: terms and layers with P, 100, 300 and 1,000 images\n")
md.append("| Retained penalty or auxiliary-updated layer | 100 images | 300 images | 1,000 images |")
md.append("|---|---|---|---|")
tex.append("% ---- Table 3 : ablations at three sizes")
for arm, name in ROWS:
    cm, ct = [], []
    for n in [100, 300, 1000]:
        r = A[(A.arm == arm) & (A.n == n)].iloc[0]
        m = AP.get((arm, n), f3(r["mean"]))
        cm.append(f"{m} [{f3(r.lo)}, {f3(r.hi)}]")
        ct.append(rf"\({m}\;[{f3(r.lo)},{f3(r.hi)}]\)")
    md.append(f"| {name} | " + " | ".join(cm) + " |")
    tex.append(f"{name} & " + " & ".join(ct) + r"\\")

md.append("\n### Supplement: terms with G and F, 1,000 images\n")
md.append("| Retained penalty | G | F |")
md.append("|---|---|---|")
for key, name in [("out_only", "Output penalty only"), ("hid_only", "Hidden penalty only"),
                  ("pos_only", "Position only"), ("spread_only", "Spread only")]:
    c = []
    for law in ["G", "F"]:
        r = A[(A.arm == f"{key}:{law}") & (A.n == 1000)].iloc[0]
        c.append(f"{f3(r['mean'])} [{f3(r.lo)}, {f3(r.hi)}]")
    md.append(f"| {name} | " + " | ".join(c) + " |")

(OUT / "manuscript_tables.md").write_text("\n".join(md) + "\n")
(OUT / "manuscript_tables_rows.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md))

# summary counts used in the replacement sentences
ind = M[M.law.isin(["G", "M", "S", "P"])]
cor = M[M.law.isin(["F", "W", "B"])]
print("\n## counts")
print("independent: max|gap|", ind.gap.abs().max(), "CI span", ind.gap_lo.min(), ind.gap_hi.max(),
      "| sampled gain range", ind.sampled_gain.min(), ind.sampled_gain.max(),
      "| sampled CI>0:", int((ind.sampled_lo > 0).sum()), "surrogate CI>0:", int((ind.surrogate_lo > 0).sum()))
print("correlated F,W,B: gap CI excludes 0:", int(cor["gap_ci_excl_0"].sum()), "/", len(cor),
      "| |gap| range", cor.gap.abs().min(), cor.gap.abs().max(),
      "| same sign:", int(cor.same_sign.sum()),
      "| sampled gain CI<0:", int((cor.sampled_hi < 0).sum()), "CI>0:", int((cor.sampled_lo > 0).sum()))
print(cor[~cor.same_sign][["n", "law", "sampled_gain", "surrogate_gain"]].to_string(index=False))
pw = M[M.law == "PW"]
print("PW: gap range", pw.gap.min(), pw.gap.max(), "CI span", pw.gap_lo.min(), pw.gap_hi.max())
xp = X[(X.law == "P") & X.dataset.isin(["MNIST", "Fashion-MNIST"])]
xo = X.drop(xp.index)
print("cross P on MNIST/Fashion: CI span", xp.gap_lo.min(), xp.gap_hi.max(), "| others:", xo.gap_lo.min(), xo.gap_hi.max(),
      "| max|gap|", X.gap.abs().max())
print("cross: sampled gain CI<0:", int((X.sampled_hi < 0).sum()), "CI>0:", int((X.sampled_lo > 0).sum()),
      "| surrogate CI<0:", int((X.surrogate_hi < 0).sum()), "CI>0:", int((X.surrogate_lo > 0).sum()))
print(X[X["gap_ci_excl_0"]][["dataset", "n", "law", "gap", "gap_lo", "gap_hi"]].to_string(index=False))
