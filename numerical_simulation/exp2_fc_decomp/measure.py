"""Shared streaming estimator for the three fixed-weight experiments."""
import csv
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation_inputs import hidden_loss, input_stats, output_loss, saved_models
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
import univ_out as archive
from univ_out import dense, f, mn, theory
if visible is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
import numpy as np
import torch
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


def setup(cfg):
    threadpool_limits(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        cfg["gpu_allocator_limit_bytes"] / torch.cuda.get_device_properties(0).total_memory)
    torch.set_float32_matmul_precision("highest")


def write(folder, name, rows):
    if not rows:
        return
    with (folder / (name + ".csv")).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gpu(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device="cuda")


@lru_cache(maxsize=12)
def input_law(n, kind, draw):
    x, y = dense.train_inputs(n, draw)
    law = f.gaussian(x, y, kind)
    center, cm = input_stats(x, y).noise(kind)
    materialized = law.matrix.T @ law.matrix if law.factored else law.matrix
    np.testing.assert_allclose(center, law.center, atol=1e-12)
    np.testing.assert_allclose(cm, materialized, atol=1e-12)
    if kind == "F":
        factor = (x - law.center) / np.sqrt(n)
    elif kind in ("W", "B"):
        _, factor = mn.univ_class_moments(x, y, kind)
    else:
        factor = np.sqrt(law.matrix)
    checked = factor.astype(float)
    generated = checked.T @ checked if factor.ndim == 2 else checked**2
    np.testing.assert_allclose(generated, cm, atol=1e-8, rtol=1e-6)
    return law, factor


def checkpoint(n, kind, trajectory, draw, init, phase, source):
    return saved_models(n, kind, trajectory, draw, init, [phase], source)[0]


def terms(avg, cov, model):
    w = model.W2.astype(float)
    z = avg @ w + model.b2
    v = w.T @ cov @ w
    p = softmax(z)
    return dict(out_pos=logsumexp(z-z.mean())-math.log(len(z)),
                out_spr=(p @ v.diagonal()-p @ v @ p)/2,
                hid_pos=avg.var(), hid_spr=cov.diagonal().mean()-cov.mean())


def excess(z):
    z = z.double()
    return torch.logsumexp(z - z.mean(1, keepdim=True), 1) - math.log(z.shape[1])


def sqrt_cov(cov):
    eig, vec = np.linalg.eigh((cov+cov.T)/2)
    assert eig.min() >= -1e-9 * max(1, eig.max()), eig.min()
    return (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T


def stream_real(model, law, factor, n, cfg, rng, origins, diagnostic, check):
    """Accumulate about fixed marginal means; remove empirical residual means afterwards."""
    w1, b1, w2, b2 = (gpu(getattr(model, k)) for k in f.PARAMS)
    center, factor = gpu(law.center), gpu(factor)
    pre0, a0, z0 = map(gpu, origins)
    ii, jj = map(gpu_index, np.triu_indices(len(b2), 1))
    blocks, samples = [], []
    for block in range(cfg["blocks"]):
        sums = {}
        count = n // cfg["blocks"]
        retained = cfg["distribution_prefix"] // cfg["blocks"]
        for start in range(0, count, cfg["chunk"]):
            size = min(cfg["chunk"], count-start)
            xi = torch.randn(size, factor.shape[0], device="cuda", generator=rng)
            x = center + (xi @ factor if factor.ndim == 2 else xi * factor)
            pre = x @ w1 + b1
            a = pre.relu()
            z = a @ w2 + b2
            hidden = a.double().var(1, correction=0)
            loss = excess(z)
            if check and block == start == 0:
                xn = x[:256].cpu().numpy().astype(float)
                an = np.maximum(xn @ model.W1 + model.b1, 0)
                zn = an @ model.W2 + model.b2
                np.testing.assert_allclose(z[:256].cpu(), zn, atol=4e-5, rtol=1e-5)
                np.testing.assert_allclose(hidden[:256].mean().item(), hidden_loss(an), atol=2e-6)
                np.testing.assert_allclose(loss[:256].mean().item()+math.log(len(b2)),
                                           output_loss(zn), atol=2e-6)
            da, dz = a-a0, z.double()-z0.double()
            items = dict(a=da.sum(0,dtype=torch.float64), aa=(da.T @ da).double(),
                         z=dz.sum(0), zz=dz.T @ dz, hidden=hidden.sum(), ce=loss.sum())
            if diagnostic:
                dp = (dz[:, ii] - dz[:, jj])
                for power in range(1,5):
                    items[f"p{power}"] = dp.pow(power).sum(0)
                if retained:
                    take = min(retained,size)
                    samples.append(z[:take].cpu().numpy().copy())
                    retained -= take
            if diagnostic == "toy":
                dh = pre-pre0
                items.update(pre=dh.sum(0,dtype=torch.float64), pp=(dh.T @ dh).double(),
                             open=(pre>0).sum(0,dtype=torch.float64))
            for key, value in items.items():
                if key in sums:
                    sums[key] += value
                else:
                    sums[key] = value
        blocks.append({key: value.cpu().numpy()/count for key,value in sums.items()})
    return blocks, np.concatenate(samples) if samples else None


def gpu_index(x):
    return gpu(x, torch.long)


def unpack(b, origins):
    # Origins were cast to float32 before subtracting on GPU.
    pre0,a0,z0 = (np.asarray(x, dtype=np.float32).astype(float) for x in origins)
    data = dict(avg=a0+b["a"], cov=b["aa"]-np.outer(b["a"],b["a"]),
                zm=z0+b["z"], zv=b["zz"]-np.outer(b["z"],b["z"]),
                hidden=b["hidden"], ce=b["ce"])
    if "pre" in b:
        data.update(pm=pre0+b["pre"], pc=b["pp"]-np.outer(b["pre"],b["pre"]), gate=b["open"])
    if "p1" in b:
        m,q,t,u = (b[f"p{i}"] for i in range(1,5))
        var = (q-m**2).clip(1e-30)
        data.update(skew=(t-3*m*q+2*m**3)/var**1.5,
                    kurt=(u-4*m*t+6*m**2*q-3*m**4)/var**2-3)
    return data


def stream_gaussian(full, blocks, ng, cfg, seed, diagnostic):
    """Paired block evaluations for SEs. Main C always uses the pooled sample moments."""
    rng = torch.Generator(device="cuda").manual_seed(seed+cfg["gaussian_seed_offset"])
    m, root = gpu(full["zm"],torch.float64), gpu(sqrt_cov(full["zv"]),torch.float64)
    estimates, block_values, samples = [], [], []
    for b in blocks:
        bm, br = gpu(b["zm"],torch.float64), gpu(sqrt_cov(b["zv"]),torch.float64)
        combined = torch.zeros(2, device="cuda", dtype=torch.float64)
        size = ng // len(blocks)
        retained = cfg["distribution_prefix"] // len(blocks)
        for start in range(0,size,cfg["gaussian_chunk"]):
            k = min(size-start,cfg["gaussian_chunk"])
            normal = torch.randn(k,len(m),device="cuda",generator=rng,dtype=torch.float64)
            z = m + normal @ root
            combined[0] += excess(z).sum()
            combined[1] += excess(bm + normal @ br).sum()
            if diagnostic and retained:
                take = min(k,retained)
                samples.append(z[:take].cpu().numpy())
                retained -= take
        v, bv = combined.cpu().numpy()/size
        estimates.append(v)
        block_values.append(bv)
    return np.mean(estimates), block_values, np.concatenate(samples) if samples else None


def statistics(b, gauss, model, analytic, f2c, f3):
    B = terms(b["avg"],b["cov"],model)
    A = terms(analytic.mean,analytic.cov,model)
    C = dict(B, out_spr=gauss-B["out_pos"])
    D = dict(B, out_spr=b["ce"]-B["out_pos"], hid_spr=b["hidden"]-B["hid_pos"])
    row = {}
    for label, part in [("A",A),("B",B),("C",C),("D",D)]:
        row.update({f"{label}_{k}":v for k,v in part.items()})
        row.update({label:sum(part.values()),label+"_position":part["hid_pos"]+part["out_pos"],
                    label+"_spread":part["hid_spr"]+part["out_spr"],
                    label+"_hidden":part["hid_pos"]+part["hid_spr"]})
    row.update(A=f2c,D=b["ce"]+b["hidden"],F3=f3,
               mean_only=sum(terms(b["avg"],analytic.cov,model).values()),
               cov_only=sum(terms(analytic.mean,b["cov"],model).values()),
               raw_ce=b["ce"]+math.log(model.W2.shape[1]),
               gaussian_ce=gauss+math.log(model.W2.shape[1]),direct_hidden=b["hidden"],
               hidden_identity_residual=row["B_hidden"]-b["hidden"],
               cov_frob_rel=np.linalg.norm(analytic.cov-b["cov"])/np.linalg.norm(b["cov"]))
    for l,r in [("A","B"),("B","C"),("C","D"),("A","D"),("F3","B"),("F3","D")]:
        key=l+"_"+r
        row[key]=row[l]-row[r]
        row["abs_"+key]=abs(row[key])
        if l in "ABCD":
            for component in B:
                delta=row[l+"_"+component]-row[r+"_"+component]
                row[key+"_"+component]=delta
                row["abs_"+key+"_"+component]=abs(delta)
    for replacement in ("mean_only","cov_only"):
        for other in ("A","B"):
            key = replacement+"_"+other
            row[key] = row[replacement]-row[other]
            row["abs_"+key] = abs(row[key])
    row["sum_abs"]=sum(row["abs_"+k] for k in ("A_B","B_C","C_D"))
    row["cancel_amount"]=row["sum_abs"]-row["abs_A_D"]
    return row


def sem(x):
    return np.std(x,axis=0,ddof=1)/np.sqrt(len(x))


@torch.inference_mode()
def measure(model, law, factor, n, ng, cfg, seed, diagnostic="", check=False):
    assert n % cfg["blocks"] == ng % cfg["blocks"] == 0
    w = model.W1.astype(float)
    left, right = law.project(w)
    pre0 = law.center @ w + model.b1
    pre_cov = left.T @ right
    analytic = theory.relu_moments(pre0,pre_cov,stage=2)
    z0 = analytic.mean @ model.W2 + model.b2
    origins = pre0, analytic.mean, z0
    f2c = f.formula(model,law,gradients=False)
    f3 = dense.stage3(model,law,gradients=False)
    formula_resid = sum(terms(analytic.mean,analytic.cov,model).values())-f2c
    assert abs(formula_resid)<1e-10
    generator = torch.Generator(device="cuda").manual_seed(seed)
    partial, samples = stream_real(model,law,factor,n,cfg,generator,origins,diagnostic,check)
    full = unpack({k:np.mean([b[k] for b in partial],axis=0) for k in partial[0]},origins)
    blocks = [unpack(b,origins) for b in partial]
    gauss, gb, gsamples = stream_gaussian(full,blocks,ng,cfg,seed,diagnostic)
    row = statistics(full,gauss,model,analytic,f2c,f3)
    br = [statistics(b,g,model,analytic,f2c,f3) for b,g in zip(blocks,gb)]
    row.update({k+"_se":sem([r[k] for r in br]) for k in list(row)})
    row["A_se"] = row["F3_se"] = 0.
    row["formula_component_residual"] = formula_resid
    row["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
    assert abs(row["hidden_identity_residual"])<2e-6
    assert row["peak_cuda_reserved_bytes"] < cfg["gpu_allocator_limit_bytes"]
    w2 = model.W2.astype(float)
    np.testing.assert_allclose(full["zm"],full["avg"]@w2+model.b2,atol=2e-6)
    np.testing.assert_allclose(full["zv"],w2.T@full["cov"]@w2,atol=3e-6,rtol=2e-4)
    reference=dict(pm=pre0,pc=pre_cov,avg=analytic.mean,cov=analytic.cov,gate=analytic.gate,
                   zm=z0,zv=w2.T@analytic.cov@w2)
    return row,full,blocks,reference,samples,gsamples


def evaluate(point, cfg, N, seed, source="univ_out", diagnostic="", check=False, ng=None):
    n,kind,trajectory,draw,init,phase = point
    model = checkpoint(*point, source)
    law, factor = input_law(n,kind,draw)
    ng = cfg["gaussian_N"] if ng is None else ng
    row,*details = measure(model,law,factor,N,ng,cfg,seed,diagnostic,check)
    key = dict(n=n,law=kind,trajectory=trajectory,draw=draw,init=init,phase=phase,source=source,
               N=N,Ng=ng,mc_seed=seed)
    return key|row,details
