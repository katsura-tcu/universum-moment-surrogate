"""Render the manuscript figures 2-5 (spread, endpoints, gradients, CNN pairs) from the saved
fixed-weight simulation outputs and run logs.

Usage: python figures_src/render_r14_figures.py [output_dir]   (default: figures/)"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "numerical_simulation"
RESULTS = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#254e70", "#b24a1e"
COLORS = [BLUE, ORANGE, "#007d71", "#845583", "#575757"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.titlesize":10,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#819098",
    "legend.frameon":False, "xtick.labelsize":8, "ytick.labelsize":8, "pdf.fonttype":42})


def read(source, **selectors):
    with source.open() as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k,v in selectors.items())]


def numbers(rows, field):
    return np.array([float(r[field]) for r in rows])


def save(fig, name, revision="r14d"):
    fig.savefig(OUT / (revision+"_"+name+".pdf"),bbox_inches="tight",pad_inches=.04,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def spread():
    data = read(SIM / "analysis/shape_points.csv")
    assert len(data) == 158
    fig,ax=plt.subplots(figsize=(4.7,2.45),layout="constrained")
    for law,color,marker in zip("GPFWB",COLORS,"os^Dv"):
        group=[r for r in data if r["law"]==law]
        sizes=[9 if float(r["kurtosis"])<10 else 25 if float(r["kurtosis"])<40 else 48 for r in group]
        ax.scatter(numbers(group,"spread"),numbers(group,"abs_A_D"),s=sizes,marker=marker,
                   facecolor="none",edgecolor=color,linewidth=.75,alpha=.8,label=law)
    ax.set(xscale="log",yscale="log",xlabel=r"Curvature-weighted spread $\mathrm{tr}(JV)$",
           ylabel=r"Absolute loss gap (nat)")
    ax.grid(alpha=.16)
    ax.legend(ncols=5,loc="lower center",bbox_to_anchor=(.5,1),handletextpad=.25,columnspacing=1)
    save(fig,"spread","r14e")


def endpoints():
    data=read(SIM / "analysis/trajectory_means.csv",n=1000)
    fig,ax=plt.subplots(figsize=(5.0,2.35),layout="constrained")
    styles={"F":"-", "W":"--", "B":"-.", "P":":"}
    for j,traj in enumerate(("NB","F2c")):
        for law,style in styles.items():
            pts=sorted((r for r in data if (r["law"],r["trajectory"])==(law,traj)),key=lambda r:int(r["phase"]))
            assert [int(r["phase"]) for r in pts]==[0,25,50,100]
            ax.errorbar(numbers(pts,"phase"),numbers(pts,"AD"),yerr=numbers(pts,"AD_mc_se"),
                        color=COLORS[j],linestyle=style,lw=1.8 if law=="F" else 1,
                        marker=("o","s")[j] if law=="F" else None,ms=4,mfc=("white",ORANGE)[j])
    ax.axhline(0,lw=.65,color=".6",zorder=0)
    ax.set(xticks=[0,25,50,100],xlabel="Training completed (%)",ylabel="Surrogate minus sampled loss (nat)")
    handles=[Line2D([],[],color=COLORS[i],marker=m,ls="",label=t) for i,(t,m) in enumerate([("Sampled","o"),("Surrogate","s")])]
    handles.extend(Line2D([],[],ls=style,color=".25",label=law) for law,style in styles.items())
    ax.legend(handles=handles,ncols=6,loc="lower center",bbox_to_anchor=(.5,1),columnspacing=.8,handlelength=1.6)
    ax.grid(axis="y",alpha=.16)
    save(fig,"endpoints","r14e")


def gradients():
    rows=read(SIM / "analysis/gradient_stages.csv",phase=100,layer="all",method="A")
    pts=[next(r for r in rows if r["trajectory"]==t) for t in ("NB","F2c")]
    assert len(pts)==len(rows)==2
    fig,axes=plt.subplots(1,2,figsize=(5.9,2.25),layout="constrained")
    for ax,metric,title in zip(axes,("cosine","norm_ratio"),("Cosine with sampled gradient","Norm / sampled norm")):
        for j,r in enumerate(pts):
            median=float(r[metric+"_median"])
            ax.errorbar(j,median,yerr=[[median-float(r[metric+"_q1"])],[float(r[metric+"_q3"])-median]],
                        fmt=("o","s")[j],color=COLORS[j],capsize=4)
        ax.axhline(1,color=".55",lw=.7)
        ax.set(xticks=[0,1],xticklabels=["Sampled","Surrogate"],xlim=(-.45,1.45),xlabel="Training trajectory",ylabel=title)
        ax.grid(axis="y",alpha=.18)
    save(fig,"gradients","r14e")


def cnn():
    rows=read(SIM / "exp4_cnn/local.csv",run="high",law="P",weights="P",n=1280000,seed=827392,draw=1,
              metric="selected_pairs_rel")
    fig,ax=plt.subplots(figsize=(4.8,2.45),layout="constrained")
    for (method,comparison,label),color,style in zip(
            [("legacy","formula_vs_real","First-order formula"),("gaussian","gaussian_vs_real","Gaussian resamples")],
            [BLUE,COLORS[2]],["o-","^:"]):
        pts=sorted((r for r in rows if (r["method"],r["comparison"])==(method,comparison)),key=lambda r:int(r["layer"]))
        assert len(pts)==4
        ax.errorbar(numbers(pts,"layer"),numbers(pts,"value"),yerr=numbers(pts,"mc_se"),
                    fmt=style,color=color,ms=4,lw=1.2,capsize=2,label=label)
    ax.set(xticks=range(1,5),xlabel="Convolutional layer",yscale="log",ylabel="Relative covariance error")
    ax.legend(loc="best")
    ax.grid(axis="y",alpha=.18)
    save(fig,"cnn")


if __name__=="__main__":
    for plot in (spread,endpoints,gradients,cnn):
        plot()
        print(plot.__name__, "OK")
