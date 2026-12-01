"""Summarize the archived CSV measurements and draw the two paper figures."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(table):
    with (ROOT / (table+".csv")).open() as f:
        return list(csv.DictReader(f))


def primary(row):
    return int(row["N"]) == 1000000 and int(row["noise_seed"]) < 10000000


def make_report():
    g = [r for r in read("gradients") if primary(r) and r["component"]=="total" and r["trajectory"]=="NB"]
    l = [r for r in read("losses") if primary(r) and r["component"]=="total" and r["trajectory"]=="NB"]
    colors = ["#2166ac","#c65d18","#18816c"]
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig, axes = plt.subplots(2,4,figsize=(10.2,5.3),sharex=True,sharey="row",layout="constrained")
    for col,kind in enumerate("FWBP"):
        for row,layer in enumerate(("first","output")):
            ax = axes[row,col]
            for pair,color,marker in zip(("AD","BD","CD"),colors,("o","s","^")):
                x = [0,25,50,100]
                ys = [np.array([float(r["cosine"]) for r in g if r["kind"]==kind and r["layer"]==layer
                         and r["pair"]==pair and int(r["phase"])==p]) for p in x]
                ax.plot(x,[np.median(v) for v in ys],color=color,marker=marker,markersize=4,label=pair[0])
                ax.fill_between(x,[np.percentile(v,25) for v in ys],[np.percentile(v,75) for v in ys],
                                color=color,alpha=.10)
            ax.set_xticks([0,25,50,100])
            ax.grid(axis="y",alpha=.2)
            if row==0:
                ax.set_title("Noise law "+kind)
            else:
                ax.set_xlabel("Training completed (%)")
            if col==0:
                ax.set_ylabel(("First layer" if row==0 else "Output layer")+"\nCosine with D")
    axes[0,0].legend(frameon=False,loc="lower left",ncol=3,handlelength=1)
    save(fig,"cosine_by_stage")
    fig,axes = plt.subplots(1,3,figsize=(9.7,3.35),sharex=True,sharey=True,layout="constrained")
    def key(r):
        return tuple(r[k] for k in ("n","kind","draw","phase"))
    losses = {(key(r),r["method"]):abs(float(r["loss"])) for r in l}
    for ax,pair in zip(axes,("AD","BD","CD")):
        for kind,color,marker in zip("FWBP",["#23639b","#da8531","#8c398c","#178377"],["o","s","^","D"]):
            rows = [r for r in g if r["kind"]==kind and r["layer"]=="all" and r["pair"]==pair]
            ax.scatter([losses[key(r),pair] for r in rows],[float(r["relative_l2"]) for r in rows],
                       s=14,color=color,alpha=.68,marker=marker,label=kind)
        ax.set_title(pair[0]+" versus D")
        ax.set(xscale="log",yscale="log",xlabel="Absolute loss difference (nat)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Relative gradient L2 error")
    axes[-1].legend(title="Noise law",frameon=False)
    save(fig,"loss_vs_gradient")


def save(fig,name):
    for suffix in ("png","pdf"):
        fig.savefig(ROOT/"figures"/(name+"."+suffix),dpi=300,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    make_report()
