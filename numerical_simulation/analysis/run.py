"""Reproduce the four secondary analyses from the registered sources."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["MPLCONFIGDIR"] = str(HERE/".mplcache")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import replay

C = json.loads((HERE/"config.json").read_text())
E2, E3, E5 = (ROOT/name for name in ("exp2_fc_decomp","exp3_stages","exp5_grad"))
ACC = ROOT.parent / "results/mnist"
KEY = ["trajectory","law","n","phase","draw","init"]
ID = KEY + ["N","noise_seed"]
GROUP = KEY[:4]
ERR = ["abs_A_D","abs_B_C","abs_C_D"]


def save(df, name):
    df.to_csv(HERE/(name+".csv"), index=False)


def primary(df):
    seed = 100000 + 1000*df.draw + 10*df.init + df.n
    return df[(df.N==C["exp5_N"]) & (df.noise_seed==seed)].copy()


def gradients():
    g = pd.read_csv(E5/"gradients.csv").rename(columns={"kind":"law","model_seed":"init"})
    g = g[(g.component==C["gradient_component"]) & g.pair.isin(["AD","BD","CD"])].copy()
    g["method"] = g.pair.str[0]
    # Only marginal source SEs are archived. Propagate the one-dimensional
    # magnitude SE and sum the absolute marginal sensitivities for direction.
    r = torch.tensor(g.norm_ratio.values,requires_grad=True)
    c = torch.tensor(g.cosine.values,requires_grad=True)
    magnitude, direction = (r-1).square(), 2*r*(1-c)
    dr, = torch.autograd.grad(magnitude.sum(),r)
    slope_r,slope_c = torch.autograd.grad(direction.sum(),(r,c))
    g["magnitude"] = magnitude.detach().numpy()
    g["direction"] = direction.detach().numpy()
    g["magnitude_mc_se_linear"] = dr.abs().numpy()*g.norm_ratio_mc_se
    g["direction_mc_se_linear_upper"] = slope_r.abs().numpy()*g.norm_ratio_mc_se + slope_c.abs().numpy()*g.cosine_mc_se
    np.testing.assert_allclose(g.magnitude+g.direction,g.relative_l2**2,atol=4e-15,rtol=0)
    cols = ID+["layer","method","cosine","norm_ratio","relative_l2","magnitude","direction","cosine_mc_se",
              "norm_ratio_mc_se","relative_l2_mc_se","magnitude_mc_se_linear","direction_mc_se_linear_upper"]
    g = g[cols].sort_values(ID+["layer","method"])
    for label in ["magnitude","direction"]:
        successor = g.groupby(ID+["layer"])[label].shift(-1).fillna(0)
        g[label+"_reduction"] = g[label] - successor
        se = label+("_mc_se_linear" if label=="magnitude" else "_mc_se_linear_upper")
        g[label+"_reduction_mc_se_linear_upper"] = g[se] + g.groupby(ID+["layer"])[se].shift(-1).fillna(0)
    return g


def quantiles(data, keys, values):
    grouped = data.groupby(keys)[values]
    q = grouped.quantile([.25,.5,.75]).unstack()
    q.columns = [label+"_"+{.25:"q1",.5:"median",.75:"q3"}[p] for label,p in q.columns]
    return q.assign(points=grouped.size()).reset_index()


def shape_data():
    cols = KEY+["source","N","Ng","mc_seed","B_out_spr","B_out_spr_se","D"]+ERR+[k+"_se" for k in ERR]
    stage = pd.read_csv(E3/"stages.csv",usecols=cols+["mean_abs_kurt","mean_abs_kurt_se"])
    end = pd.read_csv(E2/"endpoints.csv",usecols=cols)
    data = pd.concat([stage.assign(dataset="exp3"),end.assign(dataset="exp2")],ignore_index=True)
    assert len(stage)==114 and len(end)==64
    assert (data.N==C["shape_N"]).all() and (data.mc_seed==C["shape_seed"]).all()
    # A weight snapshot may occur under multiple archive names or trajectories.
    keep = {}
    rows = []
    for row in data.itertuples(index=False):
        model = replay.model_for(row)
        digest = replay.weight_id(model)
        key = (row.n,row.law,row.draw,row.init,row.phase,digest)
        label = f"{row.dataset}/{row.source}/{row.trajectory}"
        if key in keep:
            item = keep[key]
            np.testing.assert_allclose([row.abs_A_D,row.abs_B_C,row.abs_C_D,2*row.B_out_spr],
                                       [item[k] for k in ERR+["spread"]],atol=1e-12,rtol=0)
            item["memberships"] += "|"+label
            continue
        item = {k:getattr(row,k) for k in KEY+["source","N","Ng","mc_seed"]+ERR+[k+"_se" for k in ERR]}
        kurt, se = row.mean_abs_kurt,row.mean_abs_kurt_se
        if pd.isna(kurt):
            kurt, se = replay.shape_real(row, model, C)
        item.update(weights_sha256=digest,memberships=label,spread=2*row.B_out_spr,spread_mc_se=2*row.B_out_spr_se,
                    kurtosis=kurt,kurtosis_mc_se=se,kurtosis_source="exp3" if row.dataset=="exp3" else "real_pixel_replay")
        keep[key] = item
        rows.append(item)
    return pd.DataFrame(rows)


def rho(x,y):
    return spearmanr(x,y).statistic if min(x.nunique(),y.nunique())>1 else np.nan


def shape_stats(s):
    lo, hi = s.spread.quantile([.25,.75])
    s["spread_band"] = np.select([s.spread<=lo,s.spread>=hi],["low","high"],default="middle")
    cutoff = s.groupby("spread_band")["kurtosis"].transform("median")
    s["kurtosis_half_in_band"] = np.where(s["kurtosis"]<=cutoff,"lower","upper")
    sets = [("all",s)] + [(f"law_{k}",v) for k,v in s.groupby("law")]
    sets += [(f"spread_{k}",v) for k,v in s.groupby("spread_band")]
    sets += [(f"spread_{k}_kurt_{j}",v) for (k,j),v in s.groupby(["spread_band","kurtosis_half_in_band"])]
    # Match all three laws on exactly the checkpoints common to the old archive.
    old = s[s.memberships.str.contains("exp3/univ_formula/F2c")]
    for phase, group in old.groupby("phase"):
        sets.extend((f"old_phase{phase}_{k}",v) for k,v in group.groupby("law"))
    result = []
    for subset, frame in sets:
        for err in ERR:
            result.append(dict(subset=subset,error=err,points=len(frame),spread_median=frame.spread.median(),
                        spread_min=frame.spread.min(),spread_max=frame.spread.max(),kurtosis_median=frame["kurtosis"].median(),
                        error_median=frame[err].median(),error_max=frame[err].max(),
                        rho_spread=rho(frame.spread,frame[err]),rho_kurtosis=rho(frame["kurtosis"],frame[err])))
    return pd.DataFrame(result)


def trajectories(g):
    losses = pd.read_csv(E5/"losses.csv").rename(columns={"kind":"law","model_seed":"init"})
    loss = primary(losses[losses.component=="total"])
    wide = loss.pivot(index=ID,columns="method",values="loss")
    for pair in ["AD","AB","CD"]:
        np.testing.assert_allclose(wide[pair],wide[pair[0]]-wide[pair[1]],atol=1e-14)
    gaps = wide[["AD","AB","CD"]].join(loss.pivot(index=ID,columns="method",values="mc_se")[["AD","AB","CD"]].add_suffix("_mc_se")).reset_index()
    grad = g[(g.method=="A") & (g.layer=="all")]
    points = gaps.merge(grad[ID+["cosine","cosine_mc_se"]],on=ID,validate="one_to_one")
    assert len(points)==256 and (points.groupby(GROUP).size()==4).all()
    measures = ["AD","AB","CD","cosine"]
    group = points.groupby(GROUP)
    means = group[measures].mean()
    for metric in measures:
        means[metric+"_draw_sd"] = group[metric].std()
        means[metric+"_mc_se"] = group[metric+"_mc_se"].agg(lambda x: np.linalg.norm(x)/len(x))
    end = pd.read_csv(E2/"endpoints.csv")
    cross = points.query("phase==100").merge(end[KEY+["A_D","A_D_se","A_B","A_B_se","C_D","C_D_se"]],on=KEY,validate="one_to_one")
    assert len(cross)==64
    for pair in ["AD","AB","CD"]:
        col = "_".join(pair)
        cross[pair+"_exp5_minus_exp2"] = cross[pair]-cross[col]
        cross[pair+"_combined_mc_se"] = np.hypot(cross[pair+"_mc_se"],cross[col+"_se"])
    return points,means.assign(draws=group.size()).reset_index(),cross


def accuracy(points, g):
    cols = ["n","law","draw","init"]
    def read(folder,filename):
        x = pd.read_csv((ROOT / "reference/mnist" if filename == "paired_differences.csv" else ACC) / folder / filename).rename(columns={"kind":"law","seed":"init"})
        return x[x.n.isin(C["training_n"]) & x.draw.isin(C["draws"]) & (x.init==C["init"])]

    def counts(folder):
        x = read(folder,"individuals.csv")
        x = x[x.method.isin(["F2c","F3"])]
        np.testing.assert_allclose(100*x.correct/x["count"],x.accuracy_pct,atol=1e-12)
        p = x.pivot(index=cols,columns="method",values="accuracy_pct")
        return p.assign(D2_pp=(p.F2c-p.F3).round(8)).reset_index()

    out = counts("univ_out")
    dense = counts("univ_dense")
    delta = read("univ_dense","paired_differences.csv")[cols+["D2_pp"]]
    common = out.merge(dense,on=cols,validate="one_to_one").merge(delta,on=cols,validate="one_to_one")
    for k in ["D2_pp_x","D2_pp_y"]:
        np.testing.assert_allclose(common[k],common.D2_pp,atol=1e-12)
    # Out has D3 and D4, no D2: verify D3=F3-NB where that paired table exists.
    d3 = read("univ_out","paired_differences.csv")
    nb = read("univ_out","individuals.csv").query("method=='NB'")
    ck = out.merge(nb[cols+["accuracy_pct"]],on=cols).merge(d3[cols+["D3_pp"]],on=cols)
    np.testing.assert_allclose(ck.F3-ck.accuracy_pct,ck.D3_pp,atol=1e-12)
    end = points.query("phase==100 and trajectory=='F2c'")
    data = end[cols+["A_B","A_B_se","AB","AB_mc_se"]].merge(out,on=cols,validate="one_to_one")
    data["dense_D2_available"] = pd.MultiIndex.from_frame(data[cols]).isin(pd.MultiIndex.from_frame(delta[cols]))
    steps = pd.read_csv(E5/"step_comparison.csv").rename(columns={"kind":"law","model_seed":"init"})
    steps = primary(steps.query("trajectory=='F2c' and phase==100"))
    for layer, block in steps.groupby("layer"):
        b = block[cols+["cos_gain_AB","cos_gain_AB_mc_se"]].rename(columns=lambda x:x+"_"+layer if x.startswith("cos_gain") else x)
        data = data.merge(b,on=cols,validate="one_to_one")
        z = g.query("trajectory=='F2c' and phase==100 and layer==@layer").pivot(index=cols,columns="method",values="cosine")
        np.testing.assert_allclose((z.B-z.A).sort_index(),data.set_index(cols)["cos_gain_AB_"+layer].sort_index(),atol=1e-14)
    assert len(data)==32 and len(common)==len(ck)==28
    xs = ["A_B"] + ["cos_gain_AB_"+k for k in C["gradient_layers"]]
    group = data.groupby(["n","law"])
    means = group[["D2_pp"]+xs].mean().assign(draws=group.size()).reset_index()
    means["A_B_mc_se_upper"] = group.A_B_se.mean().values
    for k in C["gradient_layers"]:
        means["cos_gain_AB_mc_se_"+k] = group["cos_gain_AB_mc_se_"+k].agg(lambda x:np.linalg.norm(x)/len(x)).values
    sets = [("pooled_draw_condition", data),("condition_means", means)]
    sets += [(f"n{n}_{l}",b) for (n,l),b in group]
    stats = [dict(subset=k, predictor=x, points=len(b), spearman=rho(b[x],b.D2_pp))
             for k,b in sets for x in xs]
    return data,means,pd.DataFrame(stats)


def smoke():
    old = pd.read_csv(E3/"convergence.csv")
    p = C["shape_smoke_point"]
    ref = old[(old.n==p[0])&(old.law==p[1])&(old.trajectory==p[2])&(old.draw==p[3])&
              (old.init==p[4])&(old.phase==p[5])&(old.N==C["shape_smoke_N"])&(old.mc_seed==C["shape_seed"])].iloc[0]
    k,se = replay.shape_real(ref,replay.model_for(ref),C,smoke=True)
    np.testing.assert_allclose([k,se],[ref.mean_abs_kurt,ref.mean_abs_kurt_se],atol=1e-10)
    g = gradients()
    rep = primary(g).query("n==100 and law=='B' and draw==7 and trajectory=='NB' and phase==50 and layer=='all' and method=='A'").iloc[0]
    np.testing.assert_allclose(rep.cosine,.915295,atol=5e-7)
    print(f"Smoke OK: mean absolute excess kurtosis {k:.9f}, SE {se:.9f}, cosine {rep.cosine:.9f}",flush=True)


def main(smoke_only):
    replay.m.setup(C)
    smoke()
    if smoke_only:
        return
    g = gradients()
    conv = replay.gradient_replay(C,g)
    save(conv,"gradient_convergence")
    gp = primary(g)
    assert len(gp)==256*3*3
    save(gp,"gradient_points")
    metrics = ["cosine","norm_ratio","magnitude","direction","magnitude_reduction","direction_reduction"]
    save(quantiles(gp,GROUP+["layer","method"],metrics),"gradient_cells")
    stage = quantiles(gp,["trajectory","phase","layer","method"],metrics)
    save(stage,"gradient_stages")
    shape = shape_data()
    summary = shape_stats(shape)
    save(shape,"shape_points")
    save(summary,"shape_summary")
    conv2 = pd.read_csv(E3/"convergence.csv",usecols=KEY+["N","Ng","mc_seed","B_out_spr","B_out_spr_se",
                        "mean_abs_kurt","mean_abs_kurt_se"]+ERR+[e+"_se" for e in ERR])
    conv2 = conv2.assign(spread=2*conv2.B_out_spr,spread_mc_se=2*conv2.B_out_spr_se)
    save(conv2[KEY+["N","Ng","mc_seed","spread","spread_mc_se","mean_abs_kurt","mean_abs_kurt_se"]+ERR+[e+"_se" for e in ERR]],"shape_convergence")
    points,means,cross = trajectories(gp)
    for df,name in [(points,"trajectory_points"),(means,"trajectory_means"),(cross,"endpoint_comparison")]:
        save(df,name)
    data,acc,stats = accuracy(cross,gp)
    for df,name in [(data,"accuracy_draws"),(acc,"accuracy_means"),(stats,"accuracy_spearman")]:
        save(df,name)
    import figures
    figures.render(stage,shape,means,data)
    from verify import verify
    verify()
    peak = torch.cuda.max_memory_reserved()
    assert peak<C["gpu_allocator_limit_bytes"]
    print(f"PASS: {len(gp)} gradient estimates; {len(shape)} unique shape points; {len(points)} trajectory points; {len(data)} accuracy pairs; peak CUDA reserved {peak} bytes.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
