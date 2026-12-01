from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp2_fc_decomp"))
from matplotlib.ticker import NullFormatter
from report import COLORS, DIFFS, LABELS, np, pd, plt, save, style


def render():
    style()
    x=pd.read_csv(HERE/"stages.csv")
    nb=x[x.trajectory=="NB"]
    fig,axes=plt.subplots(2,4,figsize=(11,5.3),sharex=True)
    for row,(n,by_n) in enumerate(nb.groupby("n")):
        for ax,k in zip(axes[row],"FWBP"):
            s=by_n[by_n.law==k]
            for key,col,label in zip(DIFFS,COLORS,LABELS):
                for _,draw in s.groupby("draw"):
                    ax.plot(draw.phase,draw[key],color=col,alpha=.25,lw=.8)
                means=s.groupby("phase")[key].mean()
                ax.plot(means.index,means,marker=".",color=col,label=label)
            ax.axhline(0,color="0.5",lw=.6)
            ax.set_title(f"{k}, n = {n}")
            ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,2))
    axes[0,0].legend(fontsize=7,frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Training completed (%)")
    for ax in axes[:,0]:
        ax.set_ylabel("Signed gap (nat)")
    save(fig,HERE,"training_gaps")
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for k,s in x.groupby("law"):
        for ax,y,label in zip(axes,["abs_A_D","abs_C_D"],["|A − D| (nat)","|C − D| (nat)"]):
            ax.scatter(s.cov_frob_rel,s[y],s=15,label=k,alpha=.65)
            ax.set(xscale="log",yscale="log",xlabel="Relative hidden covariance error",ylabel=label)
    for ax in axes:
        ax.set_xticks([.03,.1,.3,.6],["0.03","0.1","0.3","0.6"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[-1].legend(title="Input law",frameon=False,ncol=2)
    save(fig,HERE,"covariance_vs_loss")
    h=pd.read_csv(HERE/"histograms.csv")
    q=pd.read_csv(HERE/"quantiles.csv")
    for var,xlabel in [("difference","Logit difference (0 − 1)"),("marginal","Class 0 logit")]:
        fig,axes=plt.subplots(2,3,figsize=(9,5.2))
        for col,(phase,s) in enumerate(h[h.variable==var].groupby("phase")):
            ax=axes[0,col]
            for name,part in s.groupby("distribution"):
                ax.stairs(part.density,np.r_[part.lo.values,part.hi.values[-1]],label=name)
            ax.set(title=f"{phase}% trained",xlabel=xlabel,ylabel="Density")
            ax=axes[1,col]
            v=q[(q.phase==phase)&(q.variable==var)]
            ax.plot(v.gaussian,v.real,".",ms=3,color=COLORS[0])
            lim=[min(v.gaussian.min(),v.real.min()),max(v.gaussian.max(),v.real.max())]
            ax.plot(lim,lim,color="0.5",ls="--",lw=1)
            ax.set(xlabel="Matched Gaussian quantile",ylabel="Observed quantile")
        axes[0,0].legend(frameon=False)
        save(fig,HERE,"logit_"+var)
    fig,axes=plt.subplots(1,3,figsize=(9.3,3))
    z=x[x.source=="univ_formula"]
    for k,s in z.groupby("law"):
        for ax,key,lbl in zip(axes,["abs_A_D","mean_abs_skew","mean_abs_kurt"],
                              ["|A − D| (nat)","Mean |skewness|","Mean |excess kurtosis|"]):
            avg=s.groupby("phase")[key].mean()
            ax.plot(avg.index,avg,marker="o",ms=4,label=k)
            ax.set(xlabel="Training completed (%)",ylabel=lbl)
    axes[0].set_yscale("log")
    axes[-1].legend(frameon=False)
    save(fig,HERE,"formula_trajectories")


if __name__=="__main__":
    render()
