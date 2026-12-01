"""Match independent estimates to published rows and audit reproducibility."""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["MPLCONFIGDIR"] = str(HERE / ".runtime")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CFG = json.loads((HERE / "config.json").read_text())
REF_SEED, REPL_SEED = CFG["seeds"]
DIRS = ["exp1_toy","exp2_fc_decomp","exp3_stages","exp4_cnn","exp5_grad"]


def source(i,file):
    return pd.read_csv(ROOT / DIRS[i-1] / (file+".csv"))


def only(df):
    assert len(df)==1
    return df.iloc[0]


def results():
    data = pd.read_csv(HERE/"measurements.csv")
    blocks = pd.read_csv(HERE/"blocks.csv")
    four = data[data.case.str.startswith("F2c")].groupby(["N","seed","metric"]).value.mean()
    block_means = blocks[blocks.case.str.startswith("F2c")].groupby(["N","seed","metric","block"]).value.mean()
    four_se = block_means.groupby(["N","seed","metric"]).std()/math.sqrt(CFG["blocks"])
    aggregate = pd.concat([four,four_se.rename("mc_se")],axis=1).reset_index().assign(case="F2c_mean",task="fc")
    data = pd.concat([data,aggregate],ignore_index=True)
    reference = []
    def add(i, case, metric, value, se, n):
        reference.append(dict(exp=i,case=case,metric=metric,published=value,published_se=se,published_N=n))
    def add_loss(i,case,s,metrics):
        for m in metrics:
            add(i,case,m,s[m],s[m+"_se"],int(s.N))
    toy = source(1,"losses").query("N==1000000 and mc_seed==90817 and mx==0 and my==0 and vx==1 and vy==1 and b0==.2 and b1==-.35 and scale==1 and angle==90 and H==2")
    pairs = source(1,"moments").query("N==1000000 and mc_seed==90817 and stat=='cov' and i==0 and j==1")
    for rho in CFG["toy"]["rho"]:
        s = only(toy[toy.rho==rho])
        case = f"toy_{rho}"
        if rho==0.6:
            add_loss(1,case,s,["A_B","B_C","C_D"])
        else:
            row = only(pairs[pairs.setting==s.setting])
            add(1,case,"basic_cov",row.F2c,0,int(row.N))
            add(1,case,"cov",row.measured,row.mc_se,int(row.N))
    fc = source(2,"endpoints").query("n==1000 and law=='F' and phase==100 and init==1")
    add_loss(2,"NB_d10",only(fc.query("trajectory=='NB' and draw==10")),["A","B","C","D","A_B","B_C","C_D","A_D"])
    f2c = fc.query("trajectory=='F2c'")
    assert set(f2c.draw)=={7,8,9,10}
    for m in ("A_B","C_D"):
        add(2,"F2c_mean",m,f2c[m].mean(),f2c[m+"_se"].mean(),100000)
    add_loss(3,"grad",only(source(3,"stages").query(
        "n==100 and law=='B' and trajectory=='NB' and phase==50 and draw==7 and init==1")),["D","C_D"])
    cnn = source(4,"local").query("run=='high' and draw==1 and law=='P' and weights=='P' and layer==4 and metric=='selected_pairs_rel'")
    for key,method in [("gaussian","gaussian"),("pair","pair_rule"),("basic","legacy")]:
        row = only(cnn[(cnn.method==method)&cnn.comparison.str.endswith("vs_real")])
        add(4,"cnn",key,row.value,row.mc_se,int(row.n))
    grad = source(5,"gradients").query("n==100 and kind=='B' and trajectory=='NB' and phase==50 and draw==7 and model_seed==1 and N==1000000 and noise_seed==107110 and layer=='all' and component=='total'")
    for m in "ABC":
        row = only(grad[grad.pair==m+"D"])
        for key,col in [("cos","cosine"),("ratio","norm_ratio")]:
            add(5,"grad",key+"_"+m,row[col],row[col+"_mc_se"],int(row.N))
    table = pd.DataFrame(reference).merge(data,on=["case","metric"],validate="one_to_many")
    assert len(table)==len(reference)*4
    table["difference"] = table.value-table.published
    table["combined_se"] = np.hypot(table.published_se,table.mc_se)
    table["verdict"] = np.where(table.difference.abs() <= 3*table.combined_se+1e-9,"一致","不一致")
    table.to_csv(HERE/"comparisons.csv",index=False)
    primary = table[table.N.eq(table.groupby(["case","metric"]).N.transform("max")) & table.seed.eq(REF_SEED)].copy()
    # Secondary same-N comparison uses the original primary 128k row for each method.
    small = table[(table.exp==4)&(table.N==CFG["cnn"]["N"][0])].copy()
    rows = source(4,"local").query("run=='primary' and draw==1 and law=='P' and weights=='P' and layer==4 and metric=='selected_pairs_rel'")
    for metric,method in [("gaussian","gaussian"),("pair","pair_rule"),("basic","legacy")]:
        r = only(rows[(rows.method==method)&rows.comparison.str.endswith("vs_real")])
        small.loc[small.metric==metric,["published","published_se","published_N"]] = [r.value,r.mc_se,r.n]
    small["difference"] = small.value-small.published
    small["combined_se"] = np.hypot(small.published_se,small.mc_se)
    small["verdict"] = np.where(small.difference.abs() <= 3*small.combined_se+1e-9,"一致","不一致")
    small.to_csv(HERE/"cnn_same_n.csv",index=False)
    return table,primary


def audit():
    checks = []
    def claim(i,q,x,y,t=1e-12):
        checks.append(dict(exp=i,quantity=q,recomputed=x,published=y,difference=x-y,tolerance=t))
    for i,file,counts in [(1,"losses",33),(2,"endpoints",47),(3,"stages",99)]:
        d = source(i,file)
        if i==1:
            d=d.query("N==1000000 and mc_seed==90817")
        gaps = np.column_stack([d.A-d.B,d.B-d.C,d.C-d.D])
        claim(i,"cancellation_count",int(np.sum(np.abs(gaps).sum(1)-abs(d.A-d.D)>1e-12)),counts)
        claim(i,"telescoping_max_abs_error",np.max(abs(gaps.sum(1)-(d.A-d.D))),0)
        if i==2:
            claim(i,"F3_further_from_D_count",int(((d.F3-d.D).abs()>(d.A-d.D).abs()+1e-12).sum()),5)
        if i==3:
            nb=d[d.trajectory=="NB"]
            claim(i,"NB_spearman",nb.cov_frob_rel.corr(nb.abs_A_D,method="spearman"),.520,.0005)
    g=source(5,"step_comparison").query("N==1000000 and noise_seed<10000000 and layer=='all'")
    for t,targets in [("NB",[58,70,10]),("F2c",[19,57,0])]:
        s=g[g.trajectory==t]
        a,b=s.shape_loss_margin>0,s.moment_gradient_margin>0
        for key,val,target in zip(["loss_shape","gradient_moment","both"],[a.sum(),b.sum(),(a&b).sum()],targets):
            claim(5,t+"_"+key,val,target)
    a=pd.read_csv(ROOT / "reference/bridge/cnn_next/precision_activity.csv")
    x=only(a.query("condition=='P' and weights=='noise' and draw==1 and seed==1 and samples==8192000"))
    claim(4,"archived_never_joint_pairs",x.never_joint_pairs,7253)
    df=pd.DataFrame(checks)
    df.to_csv(HERE/"claim_audit.csv",index=False)
    assert (df.difference.abs()<=df.tolerance).all()
    keys = [
        (["real_seeds","gaussian_seed_offset"],["convergence_N","gaussian_N"],["baseline","output_rows","rhos","grid"]),
        (["real_seeds","gaussian_seed_offset","init"],["real_N","gaussian_N","convergence_N"],["ns","kinds","trajectories","draws","phases"]),
        (["real_seeds","gaussian_seed_offset","init"],["real_N","gaussian_N","convergence_N"],["ns","kinds","draws","phases","formula_pairs"]),
        (["seed_rule","independent_seed","gaussian_seed_rule","weight_seed"],["primary_n","high_n","gaussian_n"],["network","conditions","primary_draws","resets"]),
        (["base_seed_rule","real_block_seed_rule","epsilon_seed_rule","model_seed","replicate_offsets"],["primary_N","convergence_N","epsilon_nodes_per_block_by_N"],["laws","trajectories","draws","phases_percent","representative"])]
    records=[]
    for folder,(s,n,c) in zip(DIRS,keys):
        obj=json.loads((ROOT/folder/"config.json").read_text())
        row=dict(experiment=folder)
        for k,fields in [("seed",s),("N",n),("conditions",c)]:
            row[k]=json.dumps({f:obj[f] for f in fields},ensure_ascii=False)
        records.append(row)
    pd.DataFrame(records).to_csv(HERE/"config_audit.csv",index=False)


def figure(table):
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.15),layout="constrained")
    for ax,(case,metric,ylabel) in zip(axes,[
        ("NB_d10","A_D","Net loss gap A − D (nat)"),("grad","cos_A","Cosine of A and D gradients"),
        ("cnn","gaussian","Relative selected-pair error")]):
        d=table[(table.case==case)&(table.metric==metric)]
        x=np.arange(2)
        for i,(seed,s) in enumerate(d.groupby("seed")):
            s=s.sort_values("N")
            ax.errorbar(x+(i-.5)*.065,s.value,yerr=s.mc_se,marker=["o","s"][i],capsize=3,
                        label=f"Seed {seed}",color=["#12677b","#bb582b"][i],lw=1.4)
        origin=d.iloc[0]
        ax.axhspan(origin.published-origin.published_se,origin.published+origin.published_se,color="0.7",alpha=.25)
        ax.axhline(origin.published,color="0.3",ls="--",lw=1,label="Published estimate")
        ax.set(xticks=x,xticklabels=[f"{n:,}" for n in sorted(d.N.unique())],xlabel="Real noise samples",ylabel=ylabel)
    axes[0].legend(frameon=False,fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(HERE/"figures"/("convergence."+ext),dpi=300)
    plt.close(fig)


if __name__=="__main__":
    table,primary=results()
    audit()
    figure(table)
    print(primary[["exp","case","metric","published","published_se","value","mc_se","difference","verdict"]].to_string(index=False,float_format="%.7f"))
