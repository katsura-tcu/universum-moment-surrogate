from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DIFFS = ["A_B","B_C","C_D"]
COLORS = ["#1b6980","#c75c24","#6f519a"]
LABELS = ["A − B","B − C","C − D"]


def style():
    plt.rcParams.update({"font.size":9,"figure.dpi":130,"savefig.dpi":300,
                         "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def save(fig,folder,name):
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/"figures"/(name+"."+ext),bbox_inches="tight")
    plt.close(fig)


def render():
    style()
    x = pd.read_csv(HERE/"endpoints.csv")
    fig,axes=plt.subplots(2,2,figsize=(8,5.8),sharex=True)
    for ax,((n,t),s) in zip(axes.flat,x.groupby(["n","trajectory"])):
        for j,(key,color,label) in enumerate(zip(DIFFS,COLORS,LABELS)):
            for i,k in enumerate("FWBP"):
                y=s[s.law==k][key]
                ax.scatter(i+(j-1)*.18+np.linspace(-.04,.04,len(y)),y,s=10,color=color,alpha=.65,
                           label=label if i==0 else None)
                ax.plot([i+(j-1)*.18-.07,i+(j-1)*.18+.07],[y.mean()]*2,color=color,lw=2)
        ax.axhline(0,color="0.5",lw=.6)
        ax.set(title=f"n = {n}  ·  {t}",xticks=range(4),xticklabels=list("FWBP"),
               ylabel="Signed loss gap (nat)")
    axes[0,0].legend(frameon=False,fontsize=7)
    save(fig,HERE,"endpoint_gaps")
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),sharey=True)
    for ax,(n,s) in zip(axes,x.groupby("n")):
        for i,k in enumerate("FWBP"):
            y=s[s.law==k][list("ABCD")].mean()
            ax.plot(list("ABCD"),y,marker="o",ms=3,label=k)
        ax.set(title=f"n = {n}",xlabel="Loss estimator",ylabel="Mean auxiliary loss (nat)")
    axes[-1].legend(title="Input law",frameon=False)
    save(fig,HERE,"loss_levels")


if __name__ == "__main__":
    render()
