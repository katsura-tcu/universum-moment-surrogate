from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp2_fc_decomp"))
from report import COLORS, DIFFS, LABELS, np, pd, plt, save, style


def render():
    style()
    x=pd.read_csv(HERE/"losses.csv").query("N==1000000 and mc_seed==90817").copy()
    m=pd.read_csv(HERE/"moments.csv").query("N==1000000 and mc_seed==90817 and stat=='cov' and i==0 and j==1")
    z=x[x.groups.str.contains("rhos")].merge(m,on=["setting","N","mc_seed"]).sort_values("rho")
    fig,ax=plt.subplots(figsize=(5,3.5))
    ax.plot(z.rho,z.F2c,color=COLORS[1],ls="--",label="First-order covariance")
    ax.errorbar(z.rho,z.measured,yerr=2*z.mc_se,fmt="o-",ms=4,color=COLORS[0],label="Monte Carlo (±2 SE)")
    ax.axhline(0,color=".65",lw=.6)
    ax.set(xlabel="Input correlation ρ",ylabel="Post-ReLU covariance")
    ax.legend(frameon=False)
    save(fig,HERE,"relu_covariance")
    fig,axes=plt.subplots(2,4,figsize=(11,5.8))
    for ax,(group,key,title) in zip(axes.flat,[("means","mx","Input mean (first coordinate)"),
            ("variances","vx","First-coordinate variance"),("rhos","rho","Input correlation"),
            ("angles","angle","Weight angle (degrees)"),("biases","setting","Hidden bias pair"),
            ("scales","scale","Output weight scale"),("widths","H","Hidden width")]):
        s=x[x.groups.str.contains(group)].sort_values(key)
        pos=np.arange(len(s))
        for j,(v,c,l) in enumerate(zip(DIFFS,COLORS,LABELS)):
            ax.errorbar(pos+(j-1)*.17,s[v],yerr=2*s[v+"_se"],fmt="o",capsize=1,ms=3,color=c,label=l)
        ax.axhline(0,color=".55",lw=.7)
        ticks=[f"{v:g}" for v in s[key]] if group!="biases" else [f"({a:g},{b:g})" for a,b in zip(s.b0,s.b1)]
        ax.set(xticks=pos,xticklabels=ticks,xlabel=title,ylabel="Signed gap (nat)")
        ax.tick_params(axis="x",labelrotation=45 if len(s)>5 or group=="biases" else 0,labelsize=7)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles,labels,loc="center",frameon=False)
    save(fig,HERE,"condition_gaps")
    g=x[x.groups.str.contains("grid")].copy()
    g["bias"]=[f"({a:g}, {b:g})" for a,b in zip(g.b0,g.b1)]
    fig,axes=plt.subplots(2,2,figsize=(8.6,5.8),sharex=True)
    for ax,key,label in zip(axes.flat,DIFFS+["A_D"],LABELS+["A − D"]):
        p=g.pivot(index="bias",columns="rho",values=key)
        bound=np.abs(p.values).max()
        im=ax.imshow(p,cmap="RdBu_r",vmin=-bound,vmax=bound,aspect="auto")
        ax.set(yticks=range(len(p)),yticklabels=p.index,xticks=range(len(p.columns)),
               xticklabels=[f"{v:g}" for v in p.columns],title=label,ylabel="Hidden biases")
        ax.tick_params(axis="x",rotation=45,labelsize=7)
        fig.colorbar(im,ax=ax,shrink=.8,label="Gap (nat)")
    for ax in axes[-1]:
        ax.set_xlabel("Input correlation ρ")
    save(fig,HERE,"correlation_bias_grid")


if __name__=="__main__":
    render()
