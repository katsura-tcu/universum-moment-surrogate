"""Independent streaming estimators. Only original training/archive modules are imported."""
import csv
import json
import math
import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = json.loads((HERE / "config.json").read_text())
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from simulation_inputs import hidden_loss, law_path, load_net, output_loss, saved_models
CACHE = HERE / ".runtime"
CACHE.mkdir(exist_ok=True)
CACHE_ENV = {k: str(CACHE) for k in ("TMPDIR","MPLCONFIGDIR","CUDA_CACHE_PATH","XDG_CACHE_HOME","TORCHINDUCTOR_CACHE_DIR")}
os.environ.update(CACHE_ENV)
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
import univ_out as archive
if visible is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
import digits
import numpy as np
import torch
import bridge_cnn_next as bridge
import bridge_formula as base
from torch.utils.checkpoint import checkpoint
from threadpoolctl import threadpool_limits

os.environ.update(CACHE_ENV)
F64 = torch.float64
DEVICE = CFG["device"]
K = CFG["blocks"]
CHECKS = []


def tensor(x, dtype=F64):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def rng(seed, experiment, draw, block, chunk, stream):
    key = np.random.SeedSequence([seed, experiment, draw, block, chunk, stream]).generate_state(1, dtype=np.uint64)
    return torch.Generator(device=DEVICE).manual_seed(int(key[0]))


def rand(shape, gen, dtype):
    return torch.randn(shape, generator=gen, dtype=dtype, device=DEVICE)


def check(case, name, error, limit):
    CHECKS.append(dict(case=case, test=name, error=float(error), tolerance=limit))
    if error > limit or not np.isfinite(error):
        raise ValueError(CHECKS[-1])


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fc_data(task, draw, trajectory, rho):
    c = CFG[task]
    if task == "toy":
        model = digits.Model(*(np.array(c[k], dtype=float) for k in ("matrix","bias","output","output_bias")))
        law = archive.f.Gaussian(np.array(c["input_mean"]), np.array([[1.,rho],[rho,1.]]))
        factor = np.linalg.cholesky(law.matrix).T
    else:
        x,y = archive.dense.train_inputs(c["size"], draw)
        x = x.astype(float)
        law = archive.f.gaussian(x,y,c["law"])
        factor = law.matrix if law.factored else (x - law.center) / math.sqrt(len(x))
        model, = saved_models(c["size"], c["law"], trajectory, draw, c["init"], [c["phase"]])
    params = tuple(tensor(getattr(model,k)).requires_grad_(task=="grad") for k in ("W1","b1","W2","b2"))
    return model, law, tensor(law.center), tensor(factor), params


def ce(z):
    return (z - z.mean(-1, keepdim=True)).logsumexp(-1) - math.log(z.shape[-1])


def quadratic(mu, cov, w, b):
    mean_z, var_z = mu @ w + b, w.T @ cov @ w
    p = mean_z.softmax(0)
    hidden = mu.var(correction=0) + cov.diagonal().mean() - cov.mean()
    second = (p @ var_z.diagonal() - p @ var_z @ p) / 2
    return ce(mean_z) + second + hidden, hidden, mean_z, var_z


def gradvector(loss, params):
    return torch.cat([a.flatten() for a in torch.autograd.grad(loss, params, retain_graph=True)]).detach()


def fc(case, task, draw, trajectory, rho, N, seed, pilot):
    c = CFG[task]
    model, law, center, factor, params = fc_data(task,draw,trajectory,rho)
    w1,b1,w2,b2 = params
    projected = factor @ w1
    pre_cov = projected.T @ projected
    mu,var,gate = base.relu_moments(center @ w1 + b1, pre_cov.diagonal())
    basic_cov = gate[:,None] * pre_cov * gate[None,:]
    basic_cov = basic_cov + torch.diag(var - basic_cov.diagonal())
    A = quadratic(mu,basic_cov,w2,b2)[0]
    anchor = mu.detach()
    dim = len(mu)
    need_grad = task == "grad"
    if pilot:
        expected, g = archive.f.formula(model,law)
        check(case, "analytic_A", abs(float(A.detach())-expected), CFG["pilot"]["tolerance_formula_loss"])
        if need_grad:
            target = torch.cat([tensor(x).flatten() for x in g])
            check(case,"analytic_gradient_relative",float((gradvector(A,params)-target).norm()/target.norm()),
                  CFG["pilot"]["tolerance_formula_gradient_relative"])

    def evaluate(fun, *args):
        if need_grad:
            return checkpoint(fun,*args,use_reentrant=False,preserve_rng_state=False)
        return fun(*args)

    f32, m32 = factor.float(), center.float()
    def pixels(w1,b1,w2,b2, *, size, block, part):
        gen = rng(seed,c["experiment"],draw,block,part,0)
        images = m32 + rand((size,len(f32)),gen,torch.float32) @ f32
        h = (images @ w1.float() + b1.float()).relu().double()
        z = h @ w2 + b2
        residual = h - anchor
        direct = (ce(z) + h.var(dim=1,correction=0)).sum()
        return torch.cat((residual.sum(0), (residual.T @ residual).flatten(), direct[None]))

    nblock = N // K
    chunks = list(range(0,nblock,c["chunk"]))
    summaries = []
    for block in range(K):
        parts = [evaluate(partial(pixels,size=min(c["chunk"],nblock-start),block=block,part=j),*params)
                 for j,start in enumerate(chunks)]
        summaries.append(sum(parts)/nblock)

    if pilot:
        size = min(nblock,c["chunk"])
        gen = rng(seed,c["experiment"],draw,0,0,0)
        xx = (m32 + rand((size,len(f32)),gen,torch.float32) @ f32).cpu().numpy().astype(float)
        hh = np.maximum(xx @ model.W1+model.b1,0)
        zz = hh @ model.W2+model.b2
        expected = hidden_loss(hh)+output_loss(zz)-math.log(zz.shape[1])
        measured = pixels(*params,size=size,block=0,part=0)[-1].detach().item()/size
        check(case, "same_pixel_direct_D",abs(expected-measured),CFG["pilot"]["tolerance_direct_loss"])

    def gaussian(mu_z, root, *, size, block, part):
        gen = rng(seed,c["experiment"],draw,block,part,1)
        base_eps = rand((size//2,root.shape[0]),gen,F64)
        delta = base_eps @ root
        return (ce(mu_z+delta)+ce(mu_z-delta)).sum()

    ga = gradvector(A,params) if need_grad else None
    def metrics(s, blocks):
        dm = s[:dim]
        cov = s[dim:-1].reshape(dim,dim) - torch.outer(dm,dm)
        B,hidden,mean_z,V = quadratic(anchor+dm,cov,w2,b2)
        # Two-dimensional toy logits live in a plane. Draw in hidden coordinates there.
        root = torch.linalg.cholesky(cov).T @ w2 if task=="toy" else torch.linalg.cholesky(V).T
        gs = [evaluate(partial(gaussian,size=min(c["chunk"],nblock-start),block=b,part=j),mean_z,root)
              for b in blocks for j,start in enumerate(chunks)]
        C = hidden + sum(gs)/(len(blocks)*nblock)
        D = s[-1]
        if need_grad:
            gd = gradvector(D,params)
            out = dict(D=D,C_D=C-D)
            for name,g in zip("ABC",(ga,gradvector(B,params),gradvector(C,params))):
                out["cos_"+name] = (g @ gd) / (g.norm()*gd.norm())
                out["ratio_"+name] = g.norm()/gd.norm()
        elif task=="toy" and rho!=0.6:
            out = dict(cov=cov[0,1],basic_cov=basic_cov[0,1])
        else:
            out = dict(A=A,B=B,C=C,D=D,A_B=A-B,B_C=B-C,C_D=C-D,A_D=A-D)
        return {k:float(v.detach()) for k,v in out.items()}

    pooled = metrics(torch.stack(summaries).mean(0),range(K))
    blocks = [metrics(s,[b]) for b,s in enumerate(summaries)]
    return pooled, blocks


def cnn(case,N,seed,pilot):
    c = CFG["cnn"]
    draw = c["draw"]
    m,v = torch.load(law_path(c["size"],c["law"],draw),weights_only=True)
    net = load_net(SimpleNamespace(shape=m.shape,device=DEVICE),draw,c["weight"],"noise").float()
    m,sd = m.to(DEVICE).float(),v.to(DEVICE).float().sqrt()
    shape = c["shape"]
    # An index grid gives exactly one copy of each unordered selected pair.
    grid = np.arange(np.prod(shape)).reshape(shape)
    pairs = [(grid[a].ravel(),grid[b].ravel()) for a in range(shape[0]) for b in range(a)]
    pairs.extend([(grid[:,:,:-1].ravel(),grid[:,:,1:].ravel()),(grid[:,:-1].ravel(),grid[:,1:].ravel())])
    i,j = (tensor(np.concatenate(k),torch.long) for k in zip(*pairs))
    assert len(i)==c["selected_pairs"]
    nblock = N//K
    chunks = list(range(0,nblock,c["chunk"]))
    def forward(b,p,size,stream):
        gen = rng(seed,c["experiment"],draw,b,p,stream)
        x = m + sd * rand((size,*m.shape),gen,torch.float32)
        for conv in net.convs[:-1]:
            x = conv(x).relu()
        return net.convs[-1](x).flatten(1).double()

    def moment(x,anchor):
        y = x - anchor
        return y.sum(0), y.T @ y

    pilot_pre = forward(0,0,c["pilot_n"],2)
    anchor,post_anchor = pilot_pre.mean(0),pilot_pre.relu().mean(0)
    def summarize(b):
        stats = None
        for p,start in enumerate(chunks):
            pre = forward(b,p,min(c["chunk"],nblock-start),0)
            obs = (*moment(pre,anchor),*moment(pre.relu(),post_anchor))
            stats = list(obs) if stats is None else [a+v for a,v in zip(stats,obs)]
        return [v/nblock for v in stats]

    def metrics(stats,blocks):
        pre,pre_gram,post,post_gram = stats
        cv = pre_gram - pre[:,None]*pre
        real = post_gram[i,j] - post[i]*post[j]
        mean = pre + anchor
        vs = cv.diagonal().sqrt()
        t = mean/vs
        gate = torch.special.ndtr(t)
        base_pairs = gate[i]*gate[j]*cv[i,j]
        scale = vs[i]*vs[j]
        corrected = base_pairs + bridge.pair_correction(t[i],t[j],cv[i,j]/scale,scale)
        if pilot:
            old = bridge.rectify_layer(mean,cv,tuple(shape),True)[1][i,j]
            check(case, "selected_pair_formula",float((old-corrected).abs().max()),CFG["pilot"]["tolerance_cnn_pair_abs"])
        # Empirical layer-four covariance is singular. Use its PSD square root in float64.
        eig,Q = torch.linalg.eigh(cv)
        assert eig.min() >= -1e-12*eig.abs().max()
        root = eig.clamp_min(0).sqrt()[:,None]*Q.T
        gs = gc = 0
        for b in blocks:
            for p,start in enumerate(chunks):
                size = min(c["chunk"],nblock-start)
                eps = rand((size,len(mean)),rng(seed,c["experiment"],draw,b,p,1),F64)
                dh = (mean+eps @ root).relu()-post_anchor
                gs = gs + dh.sum(0)
                gc = gc + (dh.T @ dh)[i,j]
        total = len(blocks)*nblock
        gpair = gc/total - gs[i]*gs[j]/total**2
        return {name:float((val-real).norm()/real.norm()) for name,val in
                (("gaussian",gpair),("pair",corrected),("basic",base_pairs))}
    with torch.no_grad():
        blocks = [summarize(b) for b in range(K)]
        pooled = metrics([torch.stack(s).mean(0) for s in zip(*blocks)],range(K))
        per_block = [metrics(stats,[b]) for b,stats in enumerate(blocks)]
    return pooled,per_block


def run(pilot):
    results,parts = [],[]
    for task in ("toy","fc","grad","cnn"):
        c = CFG[task]
        if task=="toy":
            cases = [(f"toy_{rho}",0,"",rho) for rho in c["rho"]]
        elif task=="fc":
            cases = [(f"{t}_d{d}",d,t,0) for t,draws in c["draws"].items() for d in draws]
        else:
            cases = [(task,c["draw"],c.get("trajectory",""),0)]
        for case,draw,tr,rho in cases:
            for seed in [CFG["pilot"]["seed"]] if pilot else CFG["seeds"]:
                sizes = [CFG["pilot"]["N_cnn" if task=="cnn" else "N_fc_toy_grad"]] if pilot else c["N"]
                for N in sizes:
                    estimate,blocks = cnn(case,N,seed,pilot) if task=="cnn" else fc(case,task,draw,tr,rho,N,seed,pilot)
                    for key,value in estimate.items():
                        values = [r[key] for r in blocks]
                        meta = dict(task=task,case=case,N=N,seed=seed,metric=key)
                        results.append(meta|dict(value=value,mc_se=np.std(values,ddof=1)/math.sqrt(K)))
                        parts.extend(meta|dict(block=b,value=v) for b,v in enumerate(values))
                    print(case,N,seed,flush=True)
    if pilot:
        write("pilot_checks",CHECKS)
    else:
        write("measurements",results)
        write("blocks",parts)
    print("Peak reserved bytes",torch.cuda.max_memory_reserved(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(CFG["allocator_cap_bytes"]/torch.cuda.get_device_properties(0).total_memory)
    with threadpool_limits(limits=1):
        run(True)
        if "--pilot" not in sys.argv:
            run(False)
