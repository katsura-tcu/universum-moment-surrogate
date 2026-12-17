"""Typeset unsmoothed curves from the audited pointwise estimates, without reading test scores."""
import csv
from pathlib import Path
import os
import argparse

ROOT = Path(__file__).resolve().parent
os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / "d3_mpl"),
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator, FixedLocator, FuncFormatter
import numpy as np

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": .52,
                     "axes.edgecolor": "#58616b", "text.color": "#151d29",
                     "xtick.color": "#273442", "ytick.color": "#273442",
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9,
                     "pdf.fonttype": 42, "path.simplify": False, "lines.scale_dashes": False,
                     "axes.spines.top": False, "axes.spines.right": False})
STYLE = {
    "SUP": ("#242830", "-", "s"),
    "MC50": ("#0079b3", (0, (6.5, 2)), "o"),
    "CF": ("#b84216", (0, (1, 1.4)), "^"),
    "HC": ("#01745c", (0, (5, 1.5, 1, 1.5)), "D"),
    "MC64": ("#723c91", (0, (2.5, 1.7)), "v"),
    "RQMC64": ("#a06100", (0, (6, 1.5, 1, 1.5, 1, 1.5)), "P"),
    "RQMC64-PCA": ("#ba427a", (0, (8, 2, 3, 2)), "X"),
}
STEPS = [0, 1, 10, 50, *range(100, 4001, 100)]
TITLES = ("P   Independent pixels", "F   Full covariance")
BASENAMES = {"A": "rev1_figA_curves", "B": "rev1_figB_auxloss"}


def estimates():
    table = {}
    with (ROOT / "main/curves.csv").open() as fp:
        for r in csv.DictReader(fp):
            if r["applicable"] == "False":
                assert not r["mean"] and r["n"] == "0"
                continue
            assert r["n"] == "20" and r["missing"] == "0"
            key = r["panel"], r["metric"], r["method"]
            table.setdefault(key, []).append([int(r["step"]), *(float(r[t]) for t in ("mean","lower","upper"))])
    for (_, metric, _), rows in table.items():
        assert [r[0] for r in rows] == STEPS[int(metric == "update_loss"):]
        assert np.isfinite(rows).all()
    return table


def linespec(tag):
    color, style, marker = STYLE[tag]
    return dict(color=color, linestyle=style, marker=marker, markersize=3.2, markeredgewidth=.78,
                markerfacecolor="white", lw=1.18 if tag == "SUP" else 1., dash_capstyle="butt")


def decorate(fig, axes, title_y, legend_y):
    # Arrange the two rows so matched families are adjacent.
    tags = ["SUP", "MC50", "CF", "HC", "MC64", "RQMC64", "RQMC64-PCA"]
    fig.legend(handles=[Line2D([], [], label=tag, **linespec(tag)) for tag in tags],
               ncol=4, loc="upper center", bbox_to_anchor=(.515, legend_y), fontsize=8.35,
               handlelength=3.25, handletextpad=.55, columnspacing=1.45,
               frameon=False, borderaxespad=0, labelspacing=.58)
    for col, label in enumerate(TITLES):
        pos = axes[0, col].get_position()
        fig.text((pos.x0+pos.x1)/2, title_y, label, fontsize=10.3, weight="bold", ha="center")
        fig.add_artist(Line2D([pos.x0, pos.x1], [title_y-.011]*2,
                       transform=fig.transFigure, lw=.75, color="#657483"))


def draw(ax, table, p, metric, start, stop, *, only_sup=False, log=False, root_x=False, short=False):
    if root_x:
        ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), np.square))
    if log:
        ax.set_yscale("log")
    extent = []
    for j, tag in enumerate(STYLE):
        if tag.endswith("PCA") and p == "P":
            continue
        if metric in ("update_loss", "common_eq3") and ((tag == "SUP") != only_sup):
            continue
        a = np.array(table[p, metric, tag])
        x, mu, lo, hi = a[(a[:,0] >= start) & (a[:,0] <= stop)].T
        if metric == "val_acc":
            mu, lo, hi = 100*mu, 100*lo, 100*hi
        if log:
            assert lo.min() > 0
        extent.extend([lo.min(), hi.max()])
        ax.fill_between(x, lo, hi, color=STYLE[tag][0], alpha=.115 if tag != "SUP" else .16,
                        linewidth=0, zorder=1)
        spec = linespec(tag)
        ax.plot(x, mu, **{**spec, "marker":""}, zorder=3 if tag in ("CF", "HC") else 2)
        # Stagger symbols at observed steps, above all lines, with no x/y jitter.
        mark = slice(j+1, None, 8) if len(x)>10 else [j+1]
        ax.plot(x[mark], mu[mark], **{**spec, "linestyle":"none"}, zorder=4, clip_on=False)
    ax.set_xlim(start,stop)
    ax.grid(axis="y", color="#d5dbe0", lw=.46)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.7, width=.55, pad=2.6)
    if root_x:
        ticks = [0, 100, 400, 1000, 2000, 3000, 4000]
    elif start == 0:
        ticks = [0,100,200,300,400]
    else:
        ticks = [400,1000,2000,3000,4000]
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    if log:
        low, high = min(extent)*.85, max(extent)*1.17
        ax.set_ylim(low, high)
        ax.yaxis.set_major_locator(FixedLocator([v for v in (.003,.01,.03,.1,.3,1) if low < v < high]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        pad = (max(extent)-min(extent)) * .075
        ax.set_ylim(min(extent)-pad,max(extent)+pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if short else 6, steps=[1,2,2.5,5,10]))
    return ax.get_ylim()


def align(axes):
    bounds = [a.get_ylim() for a in axes]
    for a in axes:
        a.set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))


def figure_a(table):
    fig, axes = plt.subplots(4,2, figsize=(6.85,7.73),
                             gridspec_kw=dict(height_ratios=[.72,1.25,.72,1.25]))
    fig.subplots_adjust(left=.103, right=.974, bottom=.071, top=.837, hspace=.49, wspace=.225)
    decorate(fig, axes, .898, .995)
    for row, metric in enumerate(("val_ce","val_ce","val_acc","val_acc")):
        early = row%2 == 0
        for col, p in enumerate("PF"):
            ax = axes[row,col]
            draw(ax, table, p, metric, *( (0,400) if early else (400,4000) ), short=early)
        if row != 1:
            align(axes[row])
    for i, text in [(0,"Validation cross-entropy (nat)"), (2,"Validation accuracy (%)")]:
        fig.text(.535, axes[i,0].get_position().y1+.018, text, ha="center", weight="bold", fontsize=9.4)
    fig.text(.535,.012,"Supervised updates",fontsize=9.2,ha="center")
    return fig


def figure_b(table):
    fig, axes = plt.subplots(3,2,figsize=(6.85,7.15), gridspec_kw=dict(height_ratios=[1,1,.54]))
    fig.subplots_adjust(left=.108, right=.973, bottom=.081, top=.823, hspace=.535, wspace=.237)
    decorate(fig, axes, .891, .995)
    labels = ("Objective at the auxiliary gradient step (nat)",
              "Common evaluation of Eq. (3) after the update (nat)",
              "Common evaluation of Eq. (3) for SUP (nat)")
    for row, title in enumerate(labels):
        for col, p in enumerate("PF"):
            ax = axes[row,col]
            draw(ax, table, p, "update_loss" if row==0 else "common_eq3", 0, 4000,
                 only_sup=row==2, log=(col==0 and row<2), root_x=True, short=row==2)
        fig.text(.536,axes[row,0].get_position().y1+.019,title,weight="bold",ha="center",fontsize=9.25)
    fig.text(.536,.014,"Supervised updates (square-root scale)",fontsize=9.2,ha="center")
    return fig


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--figure", choices=["A","B","both"], default="both")
    sel = arg.parse_args().figure
    table = estimates()
    figs = "AB" if sel=="both" else sel
    for n, letter in enumerate(figs,1):
        fig = (figure_a if letter=="A" else figure_b)(table)
        for fmt in ("pdf","png"):
            fig.savefig(ROOT/(BASENAMES[letter]+"."+fmt), dpi=360, facecolor="white",
                        metadata={"Title": "MNIST validation curves" if letter=="A" else "MNIST auxiliary objectives"})
        plt.close(fig)
        print(f"HUB_PROGRESS {n}/{len(figs)} Figure {letter} (PDF and PNG)",flush=True)

