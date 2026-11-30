"""Rebuild the numerical inputs to each plotted panel from paired runs or measurements."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import univ_out as out


def table(path):
    return pd.read_csv(ROOT / "results" / (path + ".csv"))


def interval(draws):
    mean = draws.mean()
    half = t.ppf(.975, len(draws)-1) * draws.std(ddof=1) / np.sqrt(len(draws))
    return [mean, mean-half, mean+half]


def paired(data, **criteria):
    subset = data
    for column, value in criteria.items():
        subset = subset[subset[column]==value]
    series = subset.set_index(["draw","seed"]).test_correct.sort_index()
    assert series.index.is_unique and len(series)
    return series


def match(values, row, fields):
    np.testing.assert_allclose(values, [row[k] for k in fields.split()], rtol=0, atol=3e-12)


def contrast(a, b):
    assert a.index.equals(b.index)
    return interval((a-b).groupby(level="draw").mean() / 100)


b = "bridge/formula_more/"
full = pd.concat([table(b+"historical_individuals"),table(b+"new_individuals")])
points = table(b+"condition_summary").query('method == "dense"')
assert len(points)==24
for _, r in points.iterrows():
    subset = full if r.scope=="combined" else full[full.draw>=7]
    keys = dict(dataset=r.dataset,n=r.n,model="M1")
    formula = paired(subset,arm=f"dense-{r.kind}-full",**keys)
    noise = paired(subset,arm=r.kind,**keys)
    values = contrast(formula,noise)
    match(values,r,"difference_pp difference_lo difference_hi")
    assert r.equivalent == (values[1]>-.2 and values[2]<.2)
print("PASS: Figure 1, 24 direct comparisons")

b = "mnist/univ_cond/"
full = table(b+"individuals")
points = table(b+"comparisons").query('n == 1000 and strength == 1 and arm == "position"')
points = points[~points.cell.str.contains(r"\+")]
assert len(points)==28
for _, r in points.iterrows():
    subset = full[(full.cell==r.cell) & (full.n==1000) & (full.strength==1) & (full.draw>=7)]
    match(contrast(paired(subset,arm="position"),paired(subset,arm="base")),r,"mean lo hi")
print("PASS: Figure 2, 28 factor entries")

b = "mnist/univ_out/"
full = table(b+"individuals").rename(columns={"correct":"test_correct"})
points = table(b+"comparisons").query('family in ["D3","D4"]')
assert len(points)==26
for _,r in points.iterrows():
    keys = dict(n=r.n,kind=r.kind)
    match(contrast(paired(full,method=r.left,**keys),paired(full,method=r.right,**keys)),r,"effect_pp ci_low_pp ci_high_pp")
cfg = json.loads((ROOT/"configs/mnist/univ_out/config.json").read_text())
grads = [r for r in out.parsed_table(out.OUT,"gradients") if r["samples"]==200000]
selected = [dict(r,n=0,kind="all") for r in grads if r["trajectory"]==r["stage"]]
paths = ["n","kind","trajectory","phase","layer","stage"]
summary = out.draw_summary(selected, paths, ["cosine"], median=True)
reference = table(b+"gradient_summary").set_index(paths)
assert len(summary)==36
for r in summary:
    match([r[k] for k in ("cosine","cosine_low","cosine_high")],reference.loc[tuple(r[k] for k in paths)],"cosine cosine_low cosine_high")
points = out.rank_points(grads, out.parsed_table(out.OUT,"individuals"), cfg, trajectories=("NB","own"))
keys = ["n","kind","draw","contrast","trajectory","layer"]
reference = table(b+"rank_points").set_index(keys)
assert len(points)==768
for r in points:
    match([r["cosine_gain"],r["accuracy_gain_pp"]],reference.loc[tuple(r[k] for k in keys)],"cosine_gain accuracy_gain_pp")
keys = ["contrast","trajectory","layer","metric"]
reference = table(b+"rank_correlations").set_index(keys)
for r in out.rank_summary(points):
    match([r["rho"],r["rho_low"],r["rho_high"]],reference.loc[tuple(r[k] for k in keys)],"rho rho_low rho_high")
print("PASS: Figure 3, 26 accuracy intervals, 36 gradient medians and 768 rank points")

b = "bridge/cnn_next/"
full = table(b+"individuals")
points = table(b+"comparisons").query('n == 1000')
for _,r in points.iterrows():
    a = paired(full,n=r.n,condition=r.left_condition,arm=r.left_arm)
    z = paired(full,n=r.n,condition=r.right_condition,arm=r.right_arm)
    match(contrast(a,z),r,"mean_pp lower95 upper95")
for name, fields, select, measure in [
    ("layers","condition weights path stage layer statistic group",
     'condition == "P" and weights == "noise" and path == "propagated" and stage in ["legacy","all_pair"] and statistic == "covariance" and group == "diagnostic_pairs"', "relative_rmse"),
    ("fixed_weights","condition weights stage",'weights == "noise"',"penalty_ratio"),
]:
    keys = fields.split()
    raw = table(b+name).query(select)
    reference = table(b+name+"_summary").query("measurement == @measure").set_index(keys)
    for key, group in raw.groupby(keys):
        match(interval(group.groupby("draw")[measure].mean()),reference.loc[key],"mean lower95 upper95")
print("PASS: Figure 4, paired position/retraining intervals, layer errors and penalty ratios")
