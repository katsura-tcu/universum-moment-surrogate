"""Run all registered toy settings and save moments and empirical distributions."""
import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp2_fc_decomp"))
from measure import f, measure, mn, np, sem, setup, write


def settings(c):
    base = c["baseline"]
    configs = {}
    def add(label,**kwargs):
        design = base|kwargs
        key = json.dumps(design,sort_keys=True)
        if key not in configs:
            configs[key] = [design, []]
        configs[key][1].append(label)
    add("base")
    for field,group in [("input_mean","means"),("input_variance","variances"),("rho","rhos"),
                        ("angle_deg","angles"),("bias","biases"),("output_scale","scales"),("H","widths")]:
        for v in c[group]:
            add(group,**{field:v})
    for rho,bias in itertools.product(c["rhos"],c["biases"]):
        add("grid",rho=rho,bias=bias)
    return list(configs.values())


def build(c,d):
    h = d["H"]
    angles = [0,np.deg2rad(d["angle_deg"])]+[2*np.pi*(j+.25)/h for j in range(2,h)]
    w1 = np.array([np.cos(angles),np.sin(angles)])
    w2 = np.resize(np.array(c["output_rows"]),(h,3))*d["output_scale"]*np.sqrt(2/h)
    model = mn.Model(w1,np.resize(d["bias"],h),w2,np.array(c["output_bias"]))
    var = np.array(d["input_variance"])
    corr = np.array([[1,d["rho"]],[d["rho"],1]])
    cov = corr*np.sqrt(np.outer(var,var))
    return model, f.Gaussian(np.array(d["input_mean"]),cov), np.linalg.cholesky(cov).T


def distributions(key,samples,nblocks):
    ii,jj = np.triu_indices(samples.shape[1],1)
    data = np.column_stack([samples,samples[:,ii]-samples[:,jj]])
    names = [f"z{j}" for j in range(samples.shape[1])]+[f"z{i}-z{j}" for i,j in zip(ii,jj)]
    probs = [.01,.05,.25,.50,.75,.95,.99]
    qs = np.quantile(data,probs,axis=0)
    se = sem(np.array([np.quantile(b,probs,axis=0) for b in np.array_split(data,nblocks)]))
    return [key|dict(variable=name,quantile=q,value=qs[i,j],mc_se=se[i,j],sample_count=len(samples))
            for i,q in enumerate(probs) for j,name in enumerate(names)]


def run(mode):
    cfg = json.loads((HERE/"config.json").read_text())
    setup(cfg)
    base = build(cfg,cfg["baseline"])
    smoke,*_ = measure(*base,cfg["smoke_N"],cfg["smoke_N"],cfg,cfg["primary_seed"],"toy",True)
    assert abs(smoke["F3_B"]) < 6*smoke["B_se"]
    write(HERE,"smoke",[smoke])
    if mode == "smoke":
        return
    rows,moments,dist = [],[],[]
    for idx,(d,groups) in enumerate(settings(cfg)):
        model,law,factor = build(cfg,d)
        for n,seed in itertools.product(cfg["convergence_N"],cfg["real_seeds"]):
            key = dict(setting=idx,N=n,Ng=n,mc_seed=seed)
            row,full,blocks,ref,samples,_ = measure(model,law,factor,n,n,cfg,seed,"toy")
            rows.append(key|dict(groups="|".join(groups),mx=d["input_mean"][0],my=d["input_mean"][1],
                vx=d["input_variance"][0],vy=d["input_variance"][1],rho=d["rho"],angle=d["angle_deg"],
                b0=d["bias"][0],b1=d["bias"][1],scale=d["output_scale"],H=d["H"])|row)
            for k in ["pm","pc","avg","cov","gate","zm","zv","skew","kurt"]:
                err = sem([b[k] for b in blocks])
                for index in np.ndindex(full[k].shape):
                    if len(index)==2 and index[0]>index[1]:
                        continue
                    i,j = (np.array(np.triu_indices(3,1)).T[index[0]] if k in ("skew","kurt")
                           else (index[0],index[-1]))
                    moments.append(key|dict(stat=k,i=i,j=j,measured=full[k][index],mc_se=err[index],
                                       F2c=ref[k][index] if k in ref else ""))
            dist.extend(distributions(key,samples,cfg["blocks"]))
        if idx%10==0:
            print("Toy setting",idx,flush=True)
    write(HERE,"losses",rows)
    write(HERE,"moments",moments)
    write(HERE,"distributions",dist)
    from toy_figures import render
    render()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["all","smoke"],default="all")
    run(p.parse_args().mode)
