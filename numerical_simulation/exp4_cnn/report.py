"""Validate the completed experiment and write tables and publication figures."""
import argparse
import copy
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".runtime")
import experiment as exp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

TABLES = ("local","propagated","shape","loss","gradient")
CASE = ["run","draw","law","weights","n","seed"]
METRIC = ["table","method","reset","layer","comparison","metric"]
COLORS = ["#293e62","#bf5d20","#178279","#873f65"]
LABELS = {"legacy":"Basic","top_pair":"Layer 4 pairs","all_pair":"All-layer pairs"}


def load_tables():
    timing = pd.read_csv(ROOT/"timing.csv")
    assert len(timing)==27 and not timing.duplicated(CASE).any()
    for tag,count in {"pilot":1,"primary":6,"optional":18,"independent":1,"high":1}.items():
        assert (timing.run==tag).sum()==count
    assert timing.peak_reserved_bytes.max() <= exp.CFG["gpu_allocator_limit_bytes"]
    all_data = []
    for t in TABLES:
        data = pd.read_csv(ROOT/(t+".csv")).assign(table=t)
        assert not data.duplicated(CASE+METRIC).any(), t
        assert len(data[CASE].drop_duplicates())==27, t
        assert np.isfinite(data[["value","mc_se"]]).all().all(), t
        assert (data.mc_se>=0).all()
        all_data.append(data)
    data = pd.concat(all_data,ignore_index=True)
    # A reset after layer 4 has identical suffixes for the three variants.
    r4 = data.query("reset==4 and table=='loss'")
    assert r4.groupby(CASE+["comparison","metric"]).value.nunique().max()==1
    residual = r4.query("comparison=='minus_reference' and metric=='hidden'")
    relative = data.query("table=='loss' and method=='reference' and metric=='hidden'")[CASE+["value"]]
    paired = residual.merge(relative,on=CASE,suffixes=("_error","_real"))
    assert (paired.value_error.abs()/paired.value_real).max() < 2e-5
    validity = pd.read_csv(ROOT/"validity.csv")
    assert len(validity)==27*24
    assert pd.read_csv(ROOT/"agreement.csv").max_abs.max()<exp.CFG["agreement_tolerance_abs"]
    return data


def stream_check():
    """Compare our sampler/aggregation to FP64 legacy routines on the same input bits."""
    exp.setup()
    p = exp.CFG["pilot"]
    net,law = exp.load(p["draw"],p["law"],p["weight"])
    acc, raw = exp.stream(copy.deepcopy(net).float(),law,p["n"],p["seed"])
    obs = {k:s.finish() for k,s in acc[0].items()}
    center, var = law
    gen = exp.rng(p["seed"])
    halves = [{},{}]
    g = torch.zeros_like(raw[0][1])
    loss = g.new_zeros(())
    n = p["n"]
    for start in range(0,n,exp.BATCH):
        x = exp.cnn.noise_chunk(center,var.sqrt(),exp.BATCH,gen)
        states = exp.cnn.layer_forward(net,x.double())
        for key, values in states.items():
            exp.cnn.aggregate_layer(halves[int(start>=n//2)],key,values)
        z,h = states["logits"],states["pool"]
        val = exp.cnn.bridge.aux_loss(z,h,"noise-sep")
        g.add_(exp.old.flat_grad(val,net).detach(),alpha=exp.BATCH/n)
        loss += (val.detach()-math.log(10))*(exp.BATCH/n)
    results = []
    def compare(key,metric,actual,ref,tolerance):
        rel = float((actual-ref).norm()/ref.norm())
        results.append(dict(component=key,metric=metric,relative_difference=rel,tolerance=tolerance))
        assert rel<tolerance,(key,metric,rel)
    for key,(m,c,*_) in obs.items():
        expected = exp.cnn.finalize_layer(halves[0][key],halves[1][key],n)
        compare(key,"mean",m,expected["mean"],1e-5)
        compare(key,"covariance",c,expected["cov"],1e-5)
        if key.startswith("pre"):
            compare(key,"gate",obs[key][2],expected["gate"],2e-5)
    compare("network","total_excess",raw[0][0].sum(),loss,1e-5)
    compare("network","gradient",raw[0][1],g,2e-4)
    pd.DataFrame(results).to_csv(ROOT/"stream_check.csv",index=False)


def summarize(data):
    main = data[data.run.isin(["primary","optional"])]
    summaries = []
    for label,mask in [("matched_1to3",main.run=="primary"),
                       ("matched_1to6",main.weights==main.law),("base_1to6",main.weights=="base")]:
        group = main[mask].groupby(["law"]+METRIC)
        out = group.agg(value=("value","mean"), draw_sd=("value","std"), draws=("value","size"),
                        mc_se=("mc_se",lambda x:np.linalg.norm(x)/len(x))).reset_index()
        summaries.append(out.assign(cohort=label))
    pd.concat(summaries).to_csv(ROOT/"summary.csv",index=False)
    target = data.query("weights=='P' and draw==1 and run in ['primary','high','independent']")
    wide = target.pivot(index=METRIC,columns="run",values=["value","mc_se"])
    wide.columns = [f"{run}_{kind}" for kind,run in wide.columns]
    wide["high_minus_primary"] = wide.high_value-wide.primary_value
    wide["independent_minus_primary"] = wide.independent_value-wide.primary_value
    wide.reset_index().to_csv(ROOT/"convergence.csv",index=False)


def archive(data):
    folder = exp.cnn.OUT
    match = data[data.run.isin(["primary","optional","high","independent"])].copy()
    match["arch_weights"] = np.where(match.weights==match.law,"noise","base")
    keys = ["draw","law","arch_weights","method"]
    fixed = pd.read_csv(folder/"fixed_weights.csv").rename(columns={
        "condition":"law","stage":"method","weights":"arch_weights","samples":"arch_n"})
    pairs = []
    for t,metric,method,field in [("loss","total_excess","model","estimated_excess"),
                                  ("loss","total_excess","reference","observed_excess"),
                                  ("gradient","cosine","model","gradient_cosine")]:
        m = match[(match.table==t)&(match.metric==metric)&(match.layer==0)&(match.reset==0)]
        if t=="loss":
            m = m[m.comparison=="value"]
        if method=="reference":
            m = m[m.method=="reference"].copy()
            old = fixed[fixed.method=="legacy"].assign(method="reference")
        else:
            m = m[m.method!="reference"]
            old = fixed
        merged = m.merge(old[keys+["arch_n",field]],on=keys,validate="many_to_one").rename(columns={field:"arch_value"})
        pairs.append(merged.assign(source="fixed_weights.csv"))
    m = match[(match.table=="local")&(match.comparison=="formula_vs_real")&
              (match.metric=="selected_pairs_rel")&(match.method.isin(["legacy","pair_rule"]))]
    for fname in ["layers.csv","precision_layers.csv"]:
        old = pd.read_csv(folder/fname)
        old = old[(old.path=="local_relu")&(old.group=="diagnostic_pairs")&
                  (old.statistic=="covariance")].rename(columns={"condition":"law","stage":"method",
                  "weights":"arch_weights","relative_rmse":"arch_value","samples":"arch_n"})
        old["layer"] = old.layer.str[-1].astype(int)
        oldkeys = keys+["layer"]
        merged = m.merge(old[oldkeys+["arch_n","arch_value"]],on=oldkeys)
        pairs.append(merged.assign(source=fname))
    out = pd.concat(pairs)
    out["new_minus_archived"] = out.value-out.arch_value
    out[CASE+METRIC+["value","mc_se","source","arch_n","arch_value",
                      "new_minus_archived"]].to_csv(ROOT/"archive_comparison.csv",index=False)
    precise = out.query("source=='fixed_weights.csv' and table=='loss' and method!='reference'")
    assert precise.new_minus_archived.abs().max()<1e-9


def figures(data):
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"savefig.dpi":300,"axes.axisbelow":True})
    high = data[data.run=="high"]
    def series(ax, table, method, comp, metric, color, label, offset=0, by="layer"):
        rows = high[(high.table==table)&(high.method==method)&(high.comparison==comp)&(high.metric==metric)]
        if by=="reset":
            rows = rows[rows.layer==0]
        rows = rows.sort_values(by)
        ax.errorbar(rows[by]+offset,rows.value,yerr=rows.mc_se,color=color,fmt="o-",lw=1.4,
                    ms=4,capsize=2,label=label)
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(ROOT/"figures"/f"{name}.{ext}",bbox_inches="tight")
        plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(9,3.55),layout="constrained")
    for ax,comp,title in zip(axes,["formula_vs_gaussian","formula_vs_real"],
                             ["Against Gaussian resampling","Against network activations"]):
        for j,(method,label) in enumerate([("legacy","Basic"),("pair_rule","Pair correction")]):
            series(ax,"local",method,comp,"selected_pairs_real_scale",COLORS[j],label,(j-.5)*.06)
        if comp=="formula_vs_real":
            series(ax,"local","gaussian","gaussian_vs_real","selected_pairs_rel",COLORS[2],
                   "Gaussian vs. network",.08)
        noise = "gaussian" if comp=="formula_vs_gaussian" else "real"
        series(ax,"local",noise,"mc_noise","selected_pairs_real_scale","#777777","MC noise norm",-.08)
        ax.set(title=title,xlabel="ReLU layer",xticks=range(1,5),yscale="log",ylim=(.001,2))
        ax.grid(axis="y",alpha=.23)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Selected covariance error / observed norm")
    save(fig,"local_covariance")
    fig,axes = plt.subplots(1,2,figsize=(9,3.55),layout="constrained")
    for j,(method,label) in enumerate(LABELS.items()):
        series(axes[0],"loss",method,"minus_reference","total_excess",COLORS[j],label,(j-1)*.04,by="reset")
        series(axes[1],"gradient",method,"vs_real","relative_l2",COLORS[j],label,(j-1)*.04,by="reset")
    axes[0].axhline(0,lw=.7,color="#666666")
    axes[0].ticklabel_format(axis="y",style="sci",scilimits=(-3,-3),useMathText=True)
    axes[0].set_ylabel("Total loss minus sampled loss")
    axes[1].set_ylabel("Downstream gradient relative error")
    for ax in axes:
        ax.set(xticks=range(5),xticklabels=["None","1","2","3","4"],xlabel="Last measured ReLU layer")
        ax.grid(axis="y",alpha=.23)
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,"resets")
    fig,axes = plt.subplots(1,2,figsize=(8.6,3.35),layout="constrained")
    for ax,metric,label in zip(axes,["skewness","excess_kurtosis"],["Skewness","Excess kurtosis"]):
        d = high[(high.table=="shape")&(high.comparison==metric)].pivot(index="layer",columns="metric",values="value")
        ax.fill_between(d.index,d.q05,d.q95,color=COLORS[2],alpha=.14,label="5th–95th percentiles")
        ax.fill_between(d.index,d.q25,d.q75,color=COLORS[2],alpha=.32,label="Interquartile range")
        ax.plot(d.index,d.q50,color=COLORS[0],marker="o",ms=4,label="Unit median")
        ax.axhline(0,lw=.65,color="#555555")
        ax.set(xticks=range(1,5),xlabel="Preactivation layer",ylabel=label)
        ax.grid(axis="y",alpha=.2)
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,"non_gaussianity")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reproduce",action="store_true")
    args = p.parse_args()
    if args.reproduce:
        subprocess.run([sys.executable,"-B",str(ROOT/"experiment.py"),"all"],check=True)
    data = load_tables()
    stream_check()
    summarize(data)
    archive(data)
    figures(data)
    print(f"Validated {len(data)} measurements across 27 runs; 3 PNG/PDF figure pairs.")


if __name__=="__main__":
    main()
