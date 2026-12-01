"""Track decomposition and logit differences across saved training phases."""
import itertools
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp2_fc_decomp"))
from measure import evaluate, np, sem, setup, write


def summarize_pairs(r,full,blocks,pairs):
    key = {k:r[k] for k in ["n","law","trajectory","draw","init","phase","source","N","Ng","mc_seed"]}
    for j,(a,b) in enumerate(zip(*np.triu_indices(10,1))):
        pairs.append(key|dict(class_i=a,class_j=b,skew=full["skew"][j],
                    skew_se=sem([v["skew"][j] for v in blocks]),excess_kurt=full["kurt"][j],
                    excess_kurt_se=sem([v["kurt"][j] for v in blocks])))
    for stat in ["skew","kurt"]:
        r["mean_abs_"+stat]=abs(full[stat]).mean()
        r["mean_abs_"+stat+"_se"]=sem([abs(bb[stat]).mean() for bb in blocks])
    return key


def run():
    cfg = json.loads((HERE/"config.json").read_text())
    setup(cfg)
    p = cfg["convergence_points"][0]
    smoke,_ = evaluate(p,cfg,cfg["smoke_N"],cfg["primary_seed"],check=True,ng=cfg["smoke_N"])
    assert abs(smoke["F3_B"])<6*smoke["B_se"]
    write(HERE,"smoke",[smoke])
    rows, pairs, hist, qq, conv = [],[],[],[],[]
    conv_pairs=[]
    for p,n,seed in itertools.product(cfg["convergence_points"],cfg["convergence_N"],cfg["real_seeds"]):
        src = "univ_out" if p[2]=="NB" else "univ_formula"
        r,(full,blocks,*_) = evaluate(p,cfg,n,seed,src,"stages")
        summarize_pairs(r,full,blocks,conv_pairs)
        conv.append(r)
    write(HERE,"convergence",conv)
    write(HERE,"convergence_pairs",conv_pairs)
    jobs = [(n,k,"NB",d,cfg["init"],phase,"univ_out") for n,k,d,phase in
            itertools.product(cfg["ns"],cfg["kinds"],cfg["draws"],cfg["phases"])]
    jobs += [(cfg["formula_n"],k,"F2c",d,i,phase,"univ_formula") for k,(d,i),phase in
             itertools.product(cfg["formula_kinds"],cfg["formula_pairs"],cfg["formula_phases"])]
    for n,k,t,d,i,phase,src in jobs:
        p=(n,k,t,d,i,phase)
        r,(full,blocks,_,samples,gauss) = evaluate(p,cfg,cfg["real_N"],cfg["primary_seed"],src,"stages")
        key=summarize_pairs(r,full,blocks,pairs)
        rows.append(r)
        hp=cfg["hist_points"]
        if (n,k,d,i,t)==(hp["n"],hp["kind"],hp["draw"],hp["init"],"NB") and phase in hp["phases"]:
            a,b=hp["pair"]
            projections = [
                ("difference",b,samples[:,a]-samples[:,b],gauss[:,a]-gauss[:,b]),
                ("marginal",None,samples[:,a],gauss[:,a]),
            ]
            for variable,second,real,matched in projections:
                edges=np.linspace(min(real.min(),matched.min()),max(real.max(),matched.max()),51)
                for name,values in (("real",real),("gaussian",matched)):
                    density,_=np.histogram(values,bins=edges,density=True)
                    density_se=sem([np.histogram(part,bins=edges,density=True)[0]
                                    for part in np.array_split(values,cfg["blocks"])])
                    for lo,hi,v,se in zip(edges[:-1],edges[1:],density,density_se):
                        hist.append(key|dict(variable=variable,class_i=a,class_j=second,distribution=name,lo=lo,hi=hi,density=v,density_se=se,
                                             sample_count=len(values)))
                probs=np.linspace(.005,.995,99)
                qse=[sem([np.quantile(block,probs) for block in np.array_split(sample,cfg["blocks"])])
                     for sample in (real,matched)]
                for j,q in enumerate(probs):
                    qq.append(key|dict(variable=variable,class_i=a,class_j=second,probability=q,real=np.quantile(real,q),
                                       gaussian=np.quantile(matched,q),real_se=qse[0][j],gaussian_se=qse[1][j],
                                       sample_count=len(real)))
        if len(rows)%20==0:
            print("Stages",len(rows),flush=True)
    for name,data in [("stages",rows),("pairs",pairs),("histograms",hist),("quantiles",qq)]:
        write(HERE,name,data)
    from stage_figures import render
    render()


if __name__=="__main__":
    run()
