"""Render the four manuscript figures from the archived fixed-weight measurements."""
import csv
import json
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER.parent
CONFIG = json.loads((PAPER / "config.json").read_text())
os.environ.setdefault("MPLCONFIGDIR", str(PAPER / ".tools" / "mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 3,
                     "axes.edgecolor": "#8a979c", "text.color": "#182a34", "axes.labelcolor": "#253d49",
                     "legend.frameon": False, "xtick.labelsize": 8, "ytick.labelsize": 8})
COLORS = ["#254e70", "#b24a1e", "#007d71", "#845583", "#575757"]


def rows(path, **filters):
    with (DATA / path).open() as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k, v in filters.items())]


def save(fig, name, subdir=""):
    directory = PAPER / "figures" / subdir
    directory.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"numsim_{name}.{ext}", dpi=CONFIG["png_dpi"],
                    bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def spread():
    data = rows("analysis/shape_points.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.65, 2.65), sharex=True, layout="constrained")
    for ax, gap, title in zip(axes, ["A_D", "B_C", "C_D"], ["Total", "Quadratic expansion", "Logit shape"]):
        for law, color, marker in zip("GPFWB", COLORS, ["o", "s", "^", "D", "v"]):
            pts = [r for r in data if r["law"] == law]
            size = [9 if float(r["kurtosis"]) < 10 else 25 if float(r["kurtosis"]) < 40 else 48 for r in pts]
            ax.scatter([float(r["spread"]) for r in pts], [float(r["abs_"+gap]) for r in pts],
                       s=size, marker=marker, facecolor="none", edgecolor=color, linewidth=.7, alpha=.78)
        ax.set(xscale="log", yscale="log", title=title,
               xlabel=r"Spread $\mathrm{tr}(JV)$", ylabel=f"|{gap.replace('_',' − ')}| (nat)")
        ax.grid(True, which="major", alpha=.16)
    handles = [Line2D([], [], color=c, marker=m, linestyle="", markerfacecolor="none", label=l)
               for l, c, m in zip("GPFWB", COLORS, ["o", "s", "^", "D", "v"])]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, columnspacing=1.6)
    save(fig, "spread")


TRAJECTORIES = ("NB", "F2c")
GAPS = ("AB", "BC", "CD", "AD")
GAP_LABELS = ("A−B", "B−C", "C−D", "A−D")


def endpoint_table():
    cfg = CONFIG["endpoint"]
    data = rows("exp5_grad/losses.csv", kind=cfg["law"], n=cfg["n"], phase=100, component="total",
                model_seed=cfg["model_seed"], N=cfg["N"])
    table = []
    for traj in TRAJECTORIES:
        for method in GAPS:
            group = [r for r in data if r["trajectory"] == traj and r["method"] == method
                     and int(r["draw"]) in cfg["draws"] and int(r["noise_seed"]) ==
                     100000 + 1000*int(r["draw"]) + 10*cfg["model_seed"] + cfg["n"]]
            group.sort(key=lambda r: int(r["draw"]))
            assert len(group) == len(cfg["draws"])
            keys = ("n", "kind", "trajectory", "phase", "draw", "N", "noise_seed", "method", "loss", "mc_se")
            table.extend({key: r[key] for key in keys} for r in group)
            mean = np.mean([float(r["loss"]) for r in group])
            # Each draw uses a distinct real-image stream and Gaussian scramble.
            se = np.linalg.norm([float(r["mc_se"]) for r in group]) / len(group)
            table.append({**table[-1], "draw": "mean", "noise_seed": "", "loss": mean, "mc_se": se})
    with (PAPER / "endpoint_gaps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    return table


def endpoint_alternative(table, shared):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.38), sharey=shared, layout="constrained")
    for ax, traj, title in zip(axes, TRAJECTORIES, ("Sampled-noise weights (NB)", "Surrogate weights (F2c)")):
        ax.axhline(0, color=".48", lw=.75)
        for x, gap in enumerate(GAPS):
            group = [r for r in table if r["trajectory"] == traj and r["method"] == gap]
            draws, mean = group[:-1], group[-1]
            for dx, r in zip(np.linspace(-.15, .15, len(draws)), draws):
                ax.errorbar(x + dx, float(r["loss"]), yerr=float(r["mc_se"]), color=COLORS[0],
                            fmt="D" if r["draw"] == "10" else "o", ms=3, alpha=.8, lw=.7)
            ax.hlines(mean["loss"], x-.24, x+.24, color=".12", lw=1.4)
        ax.set(title=title, xticks=range(4), xticklabels=GAP_LABELS)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Signed loss gap (nat)")
    if not shared:
        axes[1].set_ylabel("Signed loss gap (nat)")
    scale = "shared" if shared else "separate"
    save(fig, f"endpoints_{scale}", subdir="alt")


def endpoints():
    table = endpoint_table()
    for shared in (False, True):
        endpoint_alternative(table, shared)

    cfg = CONFIG["trajectory"]
    stages = rows(cfg["source"], n=CONFIG["endpoint"]["n"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.65, 2.7), sharey=True,
                                      layout="constrained", width_ratios=(1.18, 1))
    laws = {"F": ("-", 2), "W": ("--", 1), "B": ("-.", 1), "P": (":", 1)}
    for j, traj in enumerate(TRAJECTORIES):
        color = COLORS[j]
        marker = ("o", "s")[j]
        face = ("white", color)[j]
        for law in cfg["laws"]:
            group = sorted((r for r in stages if r["trajectory"] == traj and r["law"] == law),
                           key=lambda r: int(r["phase"]))
            phases = [int(r["phase"]) for r in group]
            assert phases == cfg["phases"]
            style, width = laws[law]
            focus = law == CONFIG["endpoint"]["law"]
            left.errorbar(phases, [float(r["AD"]) for r in group], yerr=[float(r["AD_mc_se"]) for r in group],
                          color=color, ls=style, lw=width, marker=marker if focus else None, ms=4,
                          mfc=face, alpha=1 if focus else .82, zorder=4 if focus else 2)
            if focus:
                total, = [r for r in table if (r["trajectory"], r["method"], r["draw"]) == (traj, "AD", "mean")]
                for column, key in (("AD", "loss"), ("AD_mc_se", "mc_se")):
                    np.testing.assert_allclose(float(group[-1][column]), total[key], rtol=1e-10, atol=1e-14)
        means = [r for r in table if r["trajectory"] == traj and r["draw"] == "mean"]
        assert [r["method"] for r in means] == list(GAPS)
        right.bar(np.arange(4) + (j-.5)*.34, [r["loss"] for r in means], width=.31,
                  facecolor=face, edgecolor=color, lw=1.1, zorder=3,
                  yerr=[r["mc_se"] for r in means], error_kw={"ecolor": color, "lw": .7, "capsize": 2})
    left.set(xticks=cfg["phases"], xlabel="Training completed (%)", ylabel="Signed loss gap (nat)",
             title="(a) Total gap (A−D)")
    right.set(xticks=range(4), xticklabels=GAP_LABELS, title="(b) Endpoint gaps (law F)")
    for ax in (left, right):
        ax.grid(axis="y", alpha=.18)
        ax.axhline(0, color=".48", lw=.8)
    handles = [Line2D([], [], ls="", color=color, marker=m, ms=5, mfc=face, label=traj)
               for traj, color, m, face in zip(TRAJECTORIES, COLORS, ("o", "s"), ("white", COLORS[1]))]
    handles.extend(Line2D([], [], color=".24", ls=style, lw=width, label=law)
                   for law, (style, width) in laws.items())
    fig.legend(handles=handles, loc="outside lower center", ncols=6, columnspacing=1.2, fontsize=8)
    save(fig, "endpoints")


def gradients():
    data = rows("analysis/gradient_stages.csv", phase=100, layer="all")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.48), layout="constrained")
    for ax, metric, title in zip(axes, ["cosine","norm_ratio"], ["Gradient direction", "Gradient magnitude"]):
        for j, traj in enumerate(["NB","F2c"]):
            pts = sorted([r for r in data if r["trajectory"]==traj and r["method"] in ("A","B","C")],
                         key=lambda r:r["method"])
            val, low, high = [np.array([float(r[metric+"_"+field]) for r in pts]) for field in ("median","q1","q3")]
            ax.errorbar(np.arange(3)+(j-.5)*.14, val, yerr=[val-low,high-val], fmt=["o-","s--"][j],
                        capsize=3, ms=4, lw=1.2, color=COLORS[j], label=traj)
        ax.set(xticks=range(3),xticklabels=list("ABC"),xlim=(-.25,2.25),title=title,
               ylabel="Cosine with sampled gradient" if metric=="cosine" else "Norm / sampled norm")
        ax.axhline(1, lw=.7, color=".55")
        ax.grid(axis="y",alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig,"gradients")


def cnn():
    cfg=CONFIG["cnn"]
    data=rows("exp4_cnn/local.csv",run="high",law=cfg["input"],weights=cfg["weights"],
              n=cfg["N"],seed=cfg["mc_seed"],draw=cfg["draw"])
    fig,axes=plt.subplots(1,2,figsize=(6.65,2.85),sharey=True, layout="constrained")
    series = [[("legacy","formula_vs_gaussian","Baseline"),("pair_rule","formula_vs_gaussian","Corrected"),
               ("gaussian","mc_noise","Gaussian MC noise")],
              [("legacy","formula_vs_real","Baseline"),("pair_rule","formula_vs_real","Corrected"),
               ("gaussian","gaussian_vs_real","Gaussian resample")]]
    for ax, curves, title in zip(axes,series,["Against Gaussian resamples","Against observed activations"]):
        for j,(method,comparison,label) in enumerate(curves):
            metric = "selected_pairs_real_scale" if comparison in ("mc_noise","formula_vs_gaussian") else "selected_pairs_rel"
            pts = sorted([r for r in data if (r["method"],r["comparison"],r["metric"])==(method,comparison,metric)],
                         key=lambda r:int(r["layer"]))
            assert len(pts)==4
            ax.errorbar(np.arange(1,5)+(j-1)*.06,[float(r["value"]) for r in pts],
                        yerr=[float(r["mc_se"]) for r in pts],fmt=["o-","s--","^:"][j],ms=4,lw=1.1,
                        capsize=2,color=COLORS[j],label=label)
        ax.set(yscale="log",xticks=range(1,5),xlabel="Convolutional layer",title=title)
        ax.grid(axis="y",alpha=.18)
        ax.legend(loc="upper left",fontsize=7.5)
    axes[0].set_ylabel("Relative covariance error")
    save(fig,"cnn_local")


if __name__ == "__main__":
    spread()
    endpoints()
    gradients()
    cnn()
