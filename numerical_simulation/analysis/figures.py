"""Figures for the fixed-weight secondary analyses."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent/"figures"
COLORS = dict(F="#2365a1", W="#00917c", B="#c24d1a", P="#8c53a0", G="#535353")
METHODS = dict(A="#244f80", B="#c66a12", C="#00856b")
plt.rcParams.update({"font.size":9,"axes.titlesize":10,"legend.fontsize":8,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                     "savefig.dpi":240})


def finish(fig, name):
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"{name}.{ext}",bbox_inches="tight")
    plt.close(fig)


def law_handles(laws):
    return [Line2D([],[],marker="o",ls="",color=COLORS[l],label=l) for l in laws]


def gradient_figure(stages):
    fig, axs = plt.subplots(2,2,figsize=(7.2,5.4),sharex=True,sharey=True,layout="constrained")
    for col, trajectory in enumerate(["NB","F2c"]):
        for row,(metric,title) in enumerate([("direction","Direction term"),("magnitude","Magnitude term")]):
            ax = axs[row,col]
            data = stages[(stages.trajectory==trajectory)&(stages.layer=="all")]
            for (method,color),marker,ls in zip(METHODS.items(),["o","s","^"],["-","--",":"]):
                b = data[data.method==method].sort_values("phase")
                ax.fill_between(b.phase,b[metric+"_q1"],b[metric+"_q3"],color=color,alpha=.09,lw=0)
                ax.plot(b.phase,b[metric+"_median"],marker=marker,ls=ls,color=color,label=method,ms=4)
            ax.set_yscale("log")
            ax.grid(axis="y",alpha=.18)
            if col==0:
                ax.set_ylabel(title)
            if row==0:
                ax.set_title(trajectory+" trajectory")
            else:
                ax.set_xlabel("Training progress (%)")
                ax.set_xticks([0,25,50,100])
    axs[0,0].legend(ncols=3,loc="lower right",frameon=False)
    finish(fig,"gradient_terms")


def shape_figure(s):
    fig, axs = plt.subplots(2,3,figsize=(9.0,5.5),sharey=True,layout="constrained")
    for col,(err,title) in enumerate(zip(["abs_A_D","abs_B_C","abs_C_D"],["Total discrepancy","Quadratic approximation","Logit shape"])):
        for row,(x,xlabel) in enumerate([("spread",r"Logit spread, tr($JV$)"),("kurtosis","Mean absolute excess kurtosis")]):
            ax = axs[row,col]
            for law,b in s.groupby("law"):
                sizes = np.select([b["kurtosis"]<1,b["kurtosis"]<10],[12,25],default=45) if row==0 else 19
                ax.scatter(b[x],b[err],s=sizes,alpha=.69,c=COLORS[law],lw=.25,edgecolors="white")
            ax.set(xscale="log",yscale="log",xlabel=xlabel)
            if row==0:
                ax.set_title(f"{title}\n|{err[4]} − {err[6]}|")
            if col==0:
                ax.set_ylabel("Absolute loss error (nat)")
            ax.grid(alpha=.16)
    sizes = [Line2D([],[],marker="o",ls="",color="#555",ms=np.sqrt(size),label=label)
             for size,label in [(12,"<1"),(25,"1–<10"),(45,"≥10")]]
    fig.legend(handles=law_handles("GPFWB")+sizes,loc="outside lower center",ncols=8,
               title="Noise law (color)     /     Mean absolute excess kurtosis (top-row marker size)",frameon=False)
    finish(fig,"spread_and_kurtosis")


def trajectory_figure(means):
    fig, axs = plt.subplots(4,4,figsize=(10.6,8.4),sharex=True,sharey="row",layout="constrained")
    for col,(n,t) in enumerate([(100,"NB"),(100,"F2c"),(1000,"NB"),(1000,"F2c")]):
        b = means[(means.n==n)&(means.trajectory==t)]
        for row,(y,label) in enumerate([("AD","A − D (nat)"),("AB","A − B (nat)"),("CD","C − D (nat)"),("cosine","Cosine (A, D)")]):
            ax = axs[row,col]
            for law,d in b.groupby("law"):
                ax.errorbar(d.phase,d[y],yerr=d[y+"_mc_se"],color=COLORS[law],marker="o",ms=3,lw=1.2,capsize=1.8)
            if y!="cosine":
                ax.set_yscale("symlog",linthresh=.001)
                ax.axhline(0,color="#999",lw=.6)
            if row==0:
                ax.set_title(f"n = {n:,}  ·  {t}")
            if row==3:
                ax.set_xlabel("Training progress (%)")
            if col==0:
                ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.2)
            ax.set_xticks([0,25,50,100])
    fig.legend(handles=law_handles("FWBP"),loc="outside lower center",ncols=4,title="Noise law",frameon=False)
    finish(fig,"training_trajectories")


def accuracy_figure(data):
    fig, axs = plt.subplots(1,2,figsize=(8.0,3.9),sharey=True,layout="constrained")
    for ax,x,se,label in zip(axs,["A_B","cos_gain_AB_all"],["A_B_se","cos_gain_AB_mc_se_all"],
                             ["Endpoint loss A − B (nat)","Endpoint cosine gain, B − A"]):
        if x=="A_B":
            ax.set_xscale("symlog",linthresh=.001)
        for (law,n),b in data.groupby(["law","n"]):
            ax.errorbar(b[x],b.D2_pp,xerr=b[se],ls="",marker="o" if n==100 else "^",color=COLORS[law],
                        alpha=.83,ms=5,lw=.8,capsize=1.5)
        ax.axhline(0,color="#888",lw=.65)
        ax.set_xlabel(label)
        ax.grid(alpha=.17)
    axs[0].set_ylabel("Accuracy difference, F2c − F3 (pp)")
    handles = law_handles("FWBP")+ [Line2D([],[],marker=mark,ls="",color="#333",label=f"n = {n}") for n,mark in [(100,"o"),(1000,"^")]]
    fig.legend(handles=handles,loc="outside lower center",ncols=6,frameon=False)
    finish(fig,"accuracy_by_draw")


def render(stages,shape,means,accuracy):
    gradient_figure(stages)
    shape_figure(shape)
    trajectory_figure(means)
    accuracy_figure(accuracy)
