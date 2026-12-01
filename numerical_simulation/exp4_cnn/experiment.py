"""Fixed-weight CIFAR-10 CNN noise experiments. Run with -B to protect source trees."""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent))
from simulation_inputs import asset, fixed_file, law_path, load_net
cache = ROOT / ".runtime"
cache.mkdir(exist_ok=True)
environment = {k: str(cache) for k in ("TMPDIR", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME",
                                       "TORCHINDUCTOR_CACHE_DIR")}
os.environ.update(environment)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
import bridge_formula as old
import bridge_cnn_next as cnn
os.environ.update(environment)
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits

DEV = torch.device("cuda")
BLOCKS = CFG["independent_blocks"]
BATCH = CFG["chunk"]
METHODS = CFG["methods"]


def setup():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_allocator_limit_bytes"] /
                                              torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load(draw, law, weights):
    m, v = torch.load(law_path(1000, "P", draw), weights_only=True)
    if law == "original":
        m, v = torch.zeros_like(m), torch.ones_like(v)
    net = load_net(SimpleNamespace(shape=m.shape, device=DEV), draw, law,
                       "base" if weights == "base" else "noise")
    return net, (m.to(DEV), v.to(DEV))


def rng(seed):
    return torch.Generator(device=DEV).manual_seed(seed)


def gradvec(loss, params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])


def suffix(net, law, basis, refine, shapes, reset=0, observed=None):
    """Propagate the suffix using exactly the existing conv, ReLU and pool operators."""
    mean, variance = law
    cov = None
    mean = mean[None]
    if reset:
        mean, cov = observed[f"relu{reset}"][:2]
        mean = mean.reshape(1, *shapes[f"relu{reset}"])
    trace = {}
    for i in range(reset + 1, 5):
        layer = net.convs[i-1]
        pre = layer(mean)
        shape = shapes[f"pre{i}"]
        prec = cnn.convolve_cov(layer, cov, variance, basis, mean.shape[1:], shape)
        trace[f"pre{i}"] = (pre.flatten(), prec)
        mean, cov = cnn.rectify_layer(pre.flatten(), prec, shape, i in refine)
        trace[f"relu{i}"] = (mean, cov)
        mean = mean.reshape_as(pre)
    hm, hc = cnn.pool_moments(mean, cov, shapes["relu4"])
    trace["pool"] = hm, hc
    trace["logits"] = net.head(hm), net.head.weight @ hc @ net.head.weight.T
    p, s = old.readout_terms(net.head, hm, hc)
    hidden = hm.var(correction=0) + hc.diagonal().mean() - hc.mean()
    return trace, p + s, hidden


def write_rows(name, rows, keys):
    """Replace a complete case in the output table, retaining other runs."""
    path = ROOT / (name + ".csv")
    existing = []
    if path.exists():
        with path.open() as f:
            existing = [r for r in csv.DictReader(f) if any(r[k] != str(rows[0][k]) for k in keys)]
    tmp = cache / (name + ".csv")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(existing)
        w.writerows(rows)
    tmp.replace(path)


@torch.no_grad()
def agreement(net, law, shapes, basis):
    rows = []
    def check(method, component, difference):
        val = float(difference.abs().max())
        rows.append(dict(method=method, component=component, max_abs=val))
        assert val < CFG["agreement_tolerance_abs"], rows[-1]
    for method, refine in METHODS.items():
        ref = {}
        target = sum(cnn.propagate(net, law, basis, refine, ref))
        trace, loss, hidden = suffix(net, law, basis, refine, shapes)
        for key, (m, c) in ref.items():
            check(method, key + "_mean", m-trace[key][0])
            check(method, key + "_cov", c-trace[key][1])
        check(method, "propagate_loss", loss-target)
        if method == "legacy":
            check(method, "conv_penalty", loss-old.conv_penalty(net, law, basis))
        with fixed_file("pen-"+method, 1, "P", "noise").open() as f:
            archived = float(next(csv.DictReader(f))["estimated_excess"])
        check(method, "archived_excess", loss-math.log(10)-archived)
    # Recompute selected-pair local metrics from archived measured tensors.
    with np.load(asset("cnn/reference/local-pairs-1-P-noise.npz")) as truth, fixed_file("local", 1, "P", "noise").open() as f:
        for r in csv.DictReader(f):
            if r["group"] != "diagnostic_pairs" or r["statistic"] != "covariance":
                continue
            post = r["layer"]
            i = post[-1]
            a, b = cnn.pair_indices(shapes[post], DEV)
            mean = torch.from_numpy(truth["mean"+i]).to(DEV)
            # A selected output pair uses only its input covariance and both marginal variances.
            cov = torch.from_numpy(truth["variance"+i]).to(DEV).diag()
            cov[a,b] = cov[b,a] = torch.from_numpy(truth["pre_pairs"+i]).to(DEV)
            pc = cnn.rectify_layer(mean, cov, shapes[post], r["stage"]=="pair_rule")[1]
            rc = torch.from_numpy(truth["post_pairs"+i]).to(DEV)
            check(r["stage"], post+"_archived_local_pairs",
                  (pc[a,b]-rc).norm()/rc.norm()-float(r["relative_rmse"]))
    write_rows("agreement", rows, [])
    print("agreement max", max(r["max_abs"] for r in rows), flush=True)


class MomentSums:
    def __init__(self, anchor, high=False):
        self.anchor = anchor
        d = anchor.numel()
        self.n = 0
        self.s = torch.zeros(d, device=DEV, dtype=torch.double)
        self.g = self.s.new_zeros(d, d)
        self.gate = self.s.clone()
        self.high = high
        if high:
            self.s3, self.s4 = self.s.clone(), self.s.clone()

    def add(self, x):
        u = x.detach() - self.anchor
        self.s += u.sum(0, dtype=torch.double)
        self.g += u.T @ u
        self.gate += (x.detach()>0).sum(0)
        self.n += x.shape[0]
        if self.high:
            sq = u.square()
            self.s3 += (sq*u).sum(0, dtype=torch.double)
            self.s4 += sq.square().sum(0, dtype=torch.double)

    def pair_totals(self, pairs):
        a,b = pairs
        return self.n, self.s.clone(), self.g[a,b]

    def pair_noise(self, first, pairs):
        # Half-difference divided by two estimates the MC noise norm at full N.
        a,b = pairs
        h, s, g = first
        assert self.n==2*h
        m1, m2 = s/h, (self.s-s)/h
        c1 = g/h-m1[a]*m1[b]
        c2 = (self.g[a,b]-g)/h-m2[a]*m2[b]
        return (c1-c2).norm()/2

    def merge(self, b):
        for k in ("s", "g", "gate", "s3", "s4"):
            if hasattr(self, k):
                getattr(self, k).add_(getattr(b, k))
        self.n += b.n

    def finish(self):
        u = self.s/self.n
        m = self.anchor.double()+u
        cov = self.g/self.n-u.outer(u)
        gate = self.gate/self.n
        if not self.high:
            return m, cov, gate
        raw2 = self.g.diagonal()/self.n
        raw3 = self.s3/self.n
        var = cov.diagonal()
        ok = var>0
        third = raw3 - 3*u*raw2 + 2*u.pow(3)
        fourth = self.s4/self.n - 4*u*raw3 + 6*u.square()*raw2-3*u.pow(4)
        return m, cov, gate, third[ok]/var[ok].pow(1.5), fourth[ok]/var[ok].square()-3


def stream(net, law, n, seed):
    center, variance = law
    sd = variance.sqrt()
    def images(gen):
        return cnn.noise_chunk(center, sd, BATCH, gen)
    with torch.no_grad():
        pilot = cnn.layer_forward(net, images(rng(seed + CFG["rough_center_seed_offset"])))
        anchors = {k:x.mean(0) for k,x in pilot.items()}
    gen = rng(seed)
    parts = []
    raw = []
    params = list(net.parameters())
    shapes, _ = cnn.layout(net,center.shape)
    pairs = {f"relu{i}":cnn.pair_indices(shapes[f"relu{i}"],DEV) for i in range(1,5)}
    for block in range(BLOCKS):
        acc = {k:MomentSums(m,k.startswith("pre")) for k,m in anchors.items()}
        stats = torch.zeros(2, device=DEV, dtype=torch.double)
        grad = stats.new_zeros(sum(p.numel() for p in params))
        for batch in range(1,1+n//(BLOCKS*BATCH)):
            states = cnn.layer_forward(net, images(gen))
            for key, x in states.items():
                acc[key].add(x)
            if 2*batch*BATCH==n//BLOCKS:
                for k,indices in pairs.items():
                    acc[k].first = acc[k].pair_totals(indices)
            ce = cnn.uniform_ce(states["logits"].double()).mean()
            hid = states["pool"].double().var(1, correction=0).mean()
            grad += gradvec(ce+hid, params).detach().double()
            stats += torch.stack([ce.detach()-math.log(10), hid.detach()])
        parts.append(acc)
        raw.append((stats/(n//(BLOCKS*BATCH)), grad/(n//(BLOCKS*BATCH))))
    merged = {k:MomentSums(m,k.startswith("pre")) for k,m in anchors.items()}
    for j, part in enumerate(parts,1):
        for k, b in part.items():
            merged[k].merge(b)
            if 2*j==BLOCKS and k in pairs:
                merged[k].first = merged[k].pair_totals(pairs[k])
    assert all(b.n==n for b in merged.values())
    meanraw = tuple(torch.stack(vals).mean(0) for vals in zip(*raw))
    return [merged, *parts], [meanraw,*raw]


@torch.no_grad()
def gaussian(net, obs, shapes, i, n, seed):
    """Layer 4 has more preactivation coordinates than affine inputs."""
    pm, cov = obs[f"pre{i}"][:2]
    if i < 4:
        factor = torch.linalg.cholesky(cov)
    else:
        prev = obs["relu3"][1]
        active = prev.diagonal()>0
        reduced = torch.linalg.cholesky(prev[active][:,active])
        factor = prev.new_zeros(prev.size(0), reduced.size(1))
        factor[active] = reduced
        # Apply the saved affine map once to each factor direction (without bias).
        layer = net.convs[3]
        factor = torch.nn.functional.conv2d(factor.T.reshape(-1,*shapes["relu3"]),
                    layer.weight, stride=layer.stride, padding=layer.padding).flatten(1).T
    defect = float((factor @ factor.T-cov).norm()/cov.norm())
    assert defect < 2e-5, (i, defect)
    mean = pm.float()
    ft = factor.T.float().contiguous()
    gen = rng(seed)
    # Use fitted marginal ReLU means as rough centers for the Gaussian sample.
    anchor = old.relu_moments(pm, cov.diagonal())[0].float()
    acc = MomentSums(anchor)
    pairs = cnn.pair_indices(shapes[f"relu{i}"],DEV)
    for batch in range(1,1+n//BATCH):
        z = torch.randn(BATCH, ft.size(0), generator=gen, device=DEV)
        acc.add((mean + z @ ft).relu())
        if 2*batch*BATCH==n:
            first = acc.pair_totals(pairs)
    assert acc.n==n
    return acc.finish(), defect, acc.pair_noise(first,pairs)


def metrics(pred, ref, pairs):
    m,c,g = pred[:3]
    rm,rc,rg = ref[:3]
    a,b = pairs
    def rel(x,y):
        return float((x-y).norm()/y.norm())
    return {"mean_rel":rel(m,rm), "variance_rel":rel(c.diagonal(),rc.diagonal()),
            "covariance_rel":rel(c,rc), "selected_pairs_rel":rel(c[a,b],rc[a,b]),
            "gate_rmse":float((g-rg).square().mean().sqrt())}


def audit(c):
    s = (c+c.T)*.5
    with threadpool_limits(limits=4):
        eig = eigvalsh(s.cpu().numpy(),check_finite=False,driver="evd")
    d = c.diagonal()
    tol = 64*len(d)*np.finfo(float).eps
    ix,jx = torch.triu_indices(len(d),len(d),1,device=DEV)
    valid = (d[ix]>0)&(d[jx]>0)
    rho = s[ix[valid],jx[valid]].abs()/(d[ix[valid]]*d[jx[valid]]).sqrt()
    scale = max(abs(eig[0]),abs(eig[-1]))
    return dict(dim=len(d), positive_variance_pairs=rho.numel(),
                negative_variances=int((d<0).sum()), min_variance=float(d.min()),
                negative_variances_tol=int((d < -tol*scale).sum()),
                correlation_gt_one=int((rho>1).sum()), correlation_gt_one_tol=int((rho>1+tol).sum()),
                abs_rho_max=float(rho.max()), negative_eigenvalues=int((eig<0).sum()),
                negative_eigenvalues_tol=int((eig < -tol*scale).sum()), eigen_min=eig[0],
                eigen_tol=tol*scale, asymmetry_max=float((c-c.T).abs().max()))


def evaluate(net, law, basis, shapes, sums, raw, n, seed, block, audit_cache):
    obs = {k:b.finish() for k,b in sums.items()}
    values = {}
    def put(table, method, reset, layer, comparison, data):
        for k, val in data.items():
            values[table,method,reset,layer,comparison,k] = float(val)
    pairs = {i:cnn.pair_indices(shapes[f"relu{i}"],DEV) for i in range(1,5)}
    for i in range(1,5):
        pre, post = obs[f"pre{i}"], obs[f"relu{i}"]
        pm, pc, gate, skew, kurt = pre
        gauss, defect, gauss_noise = gaussian(net, obs, shapes, i, n, seed + 10000000+100000*i+1000*block)
        true = (*post[:2],gate)
        put("local","gaussian",0,i,"gaussian_vs_real",metrics(gauss,true,pairs[i]))
        a,b = pairs[i]
        observed_norm = post[1][a,b].norm()
        rsum = sums[f"relu{i}"]
        put("local","real",0,i,"mc_noise",{"selected_pairs_real_scale":rsum.pair_noise(rsum.first,pairs[i])/observed_norm})
        put("local","gaussian",0,i,"mc_noise",{"selected_pairs_real_scale":gauss_noise/observed_norm})
        put("local","gaussian",0,i,"sampling_factor",{"covariance_rel_defect":defect})
        with torch.no_grad():
            g = old.relu_moments(pm,pc.diagonal())[2]
            for method,refine in [("legacy",False),("pair_rule",True)]:
                m,c = cnn.rectify_layer(pm,pc,shapes[f"relu{i}"],refine)
                pred = (m,c,g)
                for label,ref in [("formula_vs_real",true),("formula_vs_gaussian",gauss)]:
                    local = metrics(pred,ref,pairs[i])
                    local["selected_pairs_real_scale"] = ((c-ref[1])[a,b]).norm()/observed_norm
                    put("local",method,0,i,label,local)
            for comparison in ("formula_vs_real","formula_vs_gaussian"):
                for metric in ("selected_pairs_rel","covariance_rel","selected_pairs_real_scale"):
                    key = (0,i,comparison,metric)
                    gain = values[("local","legacy",*key)]-values[("local","pair_rule",*key)]
                    put("local","legacy_minus_pair",0,i,comparison,{metric:gain})
            for name,x in [("skewness",skew),("excess_kurtosis",kurt)]:
                q = CFG["shape_quantiles"]
                qv = x.quantile(x.new_tensor(q)).tolist()
                put("shape","real",0,i,name,{**{f"q{round(100*v):02}":t for v,t in zip(q,qv)},
                                             "defined_units":x.numel()})
    stats, real_grad = raw
    ce,hid = map(float,stats)
    put("loss","reference",0,0,"value",dict(output_excess=ce,hidden=hid,total_excess=ce+hid))
    groups = [[*conv.parameters()] for conv in net.convs]+[[*net.head.parameters()]]
    sizes = [sum(p.numel() for p in params) for params in groups]
    offsets = np.cumsum([0]+sizes)
    calculated = {}
    for method, refine in METHODS.items():
        for reset in CFG["resets"]:
            suffix_key = (reset,tuple(i for i in refine if i>reset))
            if suffix_key not in calculated:
                trace, loss, hidden = suffix(net,law,basis,refine,shapes,reset,obs)
                params = [p for group in groups[reset:] for p in group]
                grad = gradvec(loss,params).detach()
                summary = float(loss.detach())-math.log(10)
                hv = float(hidden.detach())
                calculated[suffix_key] = ({k:(m.detach(),c.detach()) for k,(m,c) in trace.items()},
                                           grad,summary,hv)
            trace,grad,total,hv = calculated[suffix_key]
            out = total-hv
            put("loss",method,reset,0,"value",dict(output_excess=out,hidden=hv,total_excess=total))
            put("loss",method,reset,0,"minus_reference",dict(output_excess=out-ce,hidden=hv-hid,
                                                             total_excess=total-ce-hid))
            for j in [0,*range(reset+1,6)]:
                start = offsets[reset] if j==0 else offsets[j-1]
                end = offsets[-1] if j==0 else offsets[j]
                a = grad[start-offsets[reset]:end-offsets[reset]]
                b = real_grad[start:end]
                if not b.norm():
                    continue
                put("gradient",method,reset,j,"vs_real",dict(relative_l2=(a-b).norm()/b.norm(),
                    cosine=torch.nn.functional.cosine_similarity(a,b,dim=0),
                    norm_ratio=a.norm()/b.norm(),real_norm=b.norm(),estimated_norm=a.norm()))
            for i in range(reset+1,5):
                for label in ("pre","relu"):
                    k = f"{label}{i}"
                    if block==0 and reset==0:
                        audit_key = (k,tuple(x for x in refine if x<i or (x==i and label=="relu")))
                        if audit_key not in audit_cache:
                            audit_cache[audit_key] = audit(trace[k][1])
                    m,c = trace[k]
                    pm,pc = trace[f"pre{i}"]
                    g = old.relu_moments(pm,pc.diagonal())[2]
                    tested = metrics((m,c,g),(*obs[k][:2],obs[f"pre{i}"][2]),pairs[i])
                    put("propagated",method,reset,i,label+"_vs_real",tested)
    return values


def case(tag, draw, lawname, weights, n, seed):
    assert n%(BATCH*BLOCKS)==0
    start = time.monotonic()
    net, law = load(draw,lawname,weights)
    dl = tuple(x.double() for x in law)
    shapes, _ = cnn.layout(net,law[0].shape)
    basis = old.conv_identity(net,law[0].shape)
    if tag=="pilot":
        agreement(net,dl,shapes,basis)
    print("start", tag,draw,lawname,weights,n,flush=True)
    import copy
    parts, raw = stream(copy.deepcopy(net).float(), law, n, seed)
    audit_cache, results = {}, []
    meta = dict(run=tag,draw=draw,law=lawname,weights=weights,n=n,seed=seed)
    for b in range(BLOCKS+1):
        results.append(evaluate(net,dl,basis,shapes,parts[b],raw[b],n if b==0 else n//BLOCKS,
                                seed,b,audit_cache))
        parts[b] = None
    tables = defaultdict(list)
    for key, val in results[0].items():
        table,method,reset,i,comparison,metric = key
        trials = [r.get(key, float("nan")) for r in results[1:]]
        tables[table].append(dict(**meta,method=method,reset=reset,layer=i,comparison=comparison,
                                 metric=metric,value=val,mc_se=np.std(trials,ddof=1)/math.sqrt(BLOCKS)))
    for method, refine in METHODS.items():
        for i in range(1,5):
            for pos in ("pre","relu"):
                k = f"{pos}{i}"
                ids = tuple(x for x in refine if x<i or (x==i and pos=="relu"))
                tables["validity"].append(dict(**meta,method=method,layer=k,**audit_cache[k,ids]))
    keys = ["run","draw","law","weights","n","seed"]
    for table, rows in tables.items():
        write_rows(table, rows, keys)
    seconds = time.monotonic()-start
    write_rows("timing",[dict(**meta,seconds=seconds,
               peak_reserved_bytes=torch.cuda.max_memory_reserved())],keys)
    print("done",tag,draw,lawname,weights,n,round(seconds,1),flush=True)
    return seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","production","all"])
    arg = parser.parse_args()
    setup()
    if arg.mode in ("pilot","all"):
        p = CFG["pilot"]
        case("pilot",p["draw"],p["law"],p["weight"],p["n"],p["seed"])
    if arg.mode=="pilot":
        return
    assert (ROOT/"agreement.csv").is_file() and (ROOT/"timing.csv").is_file()
    jobs = [("primary",1,"P","P",CFG["primary_n"],827392),
            ("high",1,"P","P",CFG["high_n"],827392),
            ("independent",1,"P","P",CFG["primary_n"],CFG["independent_seed"])]
    for d in CFG["primary_draws"]+CFG["optional_matched_draws"]:
        for law in ("P","original"):
            if (d,law)!=(1,"P"):
                jobs.append(("primary" if d in CFG["primary_draws"] else "optional",d,law,law,
                             CFG["primary_n"],827391+d))
    for d in CFG["optional_base_draws"]:
        for law in ("P","original"):
            jobs.append(("optional",d,law,"base",CFG["primary_n"],827391+d))
    start = time.monotonic()
    times = []
    for job in jobs:
        if times and time.monotonic()-start+1.3*statistics.median(times)*(job[4]/CFG["primary_n"])+60 > CFG["time_budget_s"]:
            print("time budget reached before",job,flush=True)
            break
        duration = case(*job)
        times.append(duration*CFG["primary_n"]/job[4])


if __name__ == "__main__":
    main()
