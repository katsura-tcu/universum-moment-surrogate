"""Stream literal pixel images twice; differentiate each data-dependent moment loss."""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from simulation_inputs import saved_models
os.environ["MPLCONFIGDIR"] = str(HERE / ".mplcache")
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
import univ_out as old
if visible is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

K = CFG["blocks"]
D = "cuda"
F64 = torch.float64
PAIRS = ("AD", "BD", "CD", "AB", "BC")
# Convention for tensor rows: A-out, A-hidden, B-out, B-hidden,
# C-out, C-hidden (same hidden estimator), D-out, D-hidden.
COMPONENTS = ("out", "hidden", "total")
LAYERS = ("first", "output", "all")


def tensor(a, dtype=torch.float32):
    return torch.as_tensor(a, dtype=dtype, device=D)


def flat(parts):
    return torch.cat([g.reshape(-1) for g in parts])


def grad(loss, params, keep=False):
    result = torch.autograd.grad(loss, params, retain_graph=keep, allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g for p, g in zip(params, result))


def uniform_ce(z):
    return torch.logsumexp(z, dim=-1) - z.mean(dim=-1) - math.log(z.shape[-1])


@lru_cache(maxsize=4)
def population(n, kind, draw):
    x, y = old.dense.train_inputs(n, draw)
    law = old.f.gaussian(x, y, kind)
    schedule = old.mn.UnivSchedule(x, y, kind, 1)
    factor = schedule.std if kind == "P" else schedule.factor
    return law, tensor(schedule.mean), tensor(factor)


def pixels(center, factor, seed, count, chunk):
    rng = torch.Generator(device=D).manual_seed(seed)
    for start in range(0, count, chunk):
        size = min(count - start, chunk)
        e = torch.randn((size, len(factor)), generator=rng, device=D)
        yield center + (e * factor if factor.ndim == 1 else e @ factor)


@lru_cache(maxsize=2)
def nodes(seed, count):
    sobol = qmc.Sobol(10, scramble=True, seed=seed)
    normals = ndtri(sobol.random_base2(int(math.log2(count)) - 1))
    return tensor(np.concatenate([normals, -normals]), F64)


def chunk_moments(hidden, anchor):
    offset = hidden - anchor
    return offset.mean(0, dtype=F64), (offset.T @ offset).double() / len(hidden)


def small_losses(offset_mean, second, anchor, w, b, eps):
    mean = offset_mean + anchor
    cov = second - torch.outer(offset_mean, offset_mean)
    z = mean @ w + b
    v = w.T @ cov @ w
    p = z.softmax(0)
    quadratic = uniform_ce(z) + (p @ v.diag() - p @ v @ p) / 2
    gaussian = uniform_ce(z + eps @ torch.linalg.cholesky((v + v.T) / 2).T).mean()
    hidden = mean.var(correction=0) + cov.diag().mean() - cov.mean()
    return quadratic, gaussian, hidden


def sensitivities(stat, anchor, params, block_ids, seeds, eps_size):
    # Fixed nodes in each scramble. Average values and gradients, release each graph.
    leaves = [t.detach().double().requires_grad_() for t in (*stat, *params[2:])]
    values = torch.zeros(3, device=D, dtype=F64)
    grads = [[torch.zeros_like(p) for p in leaves] for _ in range(3)]
    for bid in block_ids:
        eps = nodes(29112026 + seeds[bid], eps_size)
        losses = small_losses(*leaves[:2], anchor.double(), *leaves[2:], eps)
        for j, loss in enumerate(losses):
            if j != 1 and bid != block_ids[0]:
                continue
            scale = 1 / len(block_ids) if j == 1 else 1.
            values[j] += loss.detach() * scale
            for dest, val in zip(grads[j], grad(loss, leaves, keep=(j != 2))):
                dest.add_(val, alpha=scale)
    return values, grads


def sample_measure(model, pop, count, seed, direct=False):
    _, center, factor = pop
    pars = tuple(tensor(getattr(model, key)).requires_grad_() for key in old.f.PARAMS)
    width1 = pars[0].numel() + pars[1].numel()
    width = sum(p.numel() for p in pars)
    block_n = count // K
    chunk = CFG["smoke_chunk"] if direct else CFG["max_chunk"]
    seeds = [seed + 100003 * i for i in range(K)]
    eps_size = CFG["epsilon_nodes_per_block_by_N"][str(count)]
    with torch.no_grad():
        anchor_x = next(pixels(center, factor, seeds[0], block_n, chunk))
        anchor = (anchor_x @ pars[0] + pars[1]).relu().mean(0)
        all_stats = []
        for s in seeds:
            accum = [torch.zeros_like(anchor, dtype=F64),
                     torch.zeros((len(anchor), len(anchor)), device=D, dtype=F64)]
            for x in pixels(center, factor, s, block_n, chunk):
                h = (x @ pars[0] + pars[1]).relu()
                for a, m in zip(accum, chunk_moments(h, anchor)):
                    a.add_(m, alpha=len(x) / block_n)
            all_stats.append(accum)
    pooled = [torch.stack(col).mean(0) for col in zip(*all_stats)]
    vglob, gglob = sensitivities(pooled, anchor, pars, list(range(K)), seeds, eps_size)
    # Rows: B/C/H from moments, directly evaluated D-out/D-hidden.
    gb = torch.zeros((K, 5, width), dtype=F64, device=D)
    gg = torch.zeros_like(gb[0])
    vb = torch.zeros((K, 5), dtype=F64, device=D)
    for i, s in enumerate(seeds):
        vl, gl = sensitivities(all_stats[i], anchor, pars, [i], seeds, eps_size)
        vb[i, :3] = vl
        for j in range(3):
            gb[i, j, width1:] = flat(gl[j][2:])
        for x in pixels(center, factor, s, block_n, chunk):
            h = (x @ pars[0] + pars[1]).relu()
            z = h @ pars[2] + pars[3]
            dlosses = (uniform_ce(z.double()).mean(), h.double().var(dim=1, correction=0).mean())
            weight = len(x) / block_n
            for j, loss in enumerate(dlosses, 3):
                gb[i, j].add_(flat(grad(loss, pars, True)), alpha=weight)
                vb[i, j] += loss.detach() * weight
            # Use VJP on the measured first and centered second moments.
            moments = chunk_moments(h, anchor)
            for dest, gs, scale in ((gg, gglob, weight/K), (gb[i], gl, weight)):
                for j in range(3):
                    vjp = torch.autograd.grad(moments, pars[:2], grad_outputs=gs[j][:2],
                                              retain_graph=(gs is gglob or j < 2))
                    dest[j, :width1].add_(flat(vjp), alpha=scale)
    vg = torch.cat([vglob, vb[:, 3:].mean(0)])
    gg[3:] = gb[:, 3:].mean(0)
    for j in range(3):
        gg[j, width1:] = flat(gglob[j][2:])
    tests = []
    if direct:
        # Independent one-graph, same literal pixels/nodes; use the usual direct sample covariance.
        xx = torch.cat([x for s in seeds for x in pixels(center, factor, s, block_n, chunk)])
        h = (xx @ pars[0] + pars[1]).relu().double()
        z = h @ pars[2].double() + pars[3].double()
        mu = z.mean(0)
        cv = (z - mu).T @ (z - mu) / count
        p = mu.softmax(0)
        eb = torch.cat([nodes(29112026 + s, eps_size) for s in seeds])
        objectives = (uniform_ce(mu) + (p @ cv.diag() - p @ cv @ p)/2,
                      uniform_ce(mu + eb @ torch.linalg.cholesky(cv).T).mean(),
                      h.var(1, correction=0).mean(), uniform_ce(z).mean())
        original = old.SampleAccumulator([model])
        original.add(xx.cpu().numpy())
        for layer, sl, ref in zip(LAYERS, (slice(None,width1),slice(width1,None)), original.gradient(0)):
            our = gg[3:,sl].sum(0).cpu().numpy()
            tests.append(dict(test="same_pixels_legacy_D", quantity=layer,
                              observed=np.linalg.norm(our-ref)/np.linalg.norm(ref), limit=1e-5))
        for j, (label, objective) in enumerate(zip(("B_out","C_out","B_hidden","D_out"), objectives)):
            truth = flat(grad(objective, pars, True)).double()
            for layer, sl in (("first", slice(None, width1)), ("output", slice(width1, None))):
                diff = (gg[j, sl] - truth[sl]).norm().item()
                norm = truth[sl].norm().item()
                tests.append(dict(test="direct_autograd", quantity=label+"_"+layer,
                                  observed=diff/max(norm, 1e-30), limit=0.0001))
            tests.append(dict(test="direct_value", quantity=label, observed=abs(float(objective.detach()-vg[j])), limit=1e-6))
    return vg.cpu().numpy(), gg.cpu().numpy(), vb.cpu().numpy(), gb.cpu().numpy(), width1, tests


def traditional(model, law):
    values, grads = [], []
    for typ in ("out_only", "hid_only"):
        v, g = old.f.formula(model, law, typ)
        values.append(v)
        grads.append(np.concatenate([a.ravel() for a in g]))
    return np.array(values), np.stack(grads)


def assemble(a, obs):
    return np.concatenate([a, obs[[0,2,1,2,3,4]]], axis=0)


def statistics(v, g, first):
    vals = v.reshape(4,2)
    gs = g.reshape(4,2,-1)
    lr, gr = {}, {}
    for component, val, vec in zip(COMPONENTS, (vals[:,0],vals[:,1],vals.sum(1)),
                                   (gs[:,0],gs[:,1],gs.sum(1))):
        for i, m in enumerate("ABCD"):
            lr[component, m] = val[i]
        for pair in PAIRS:
            i, j = ["ABCD".index(m) for m in pair]
            lr[component, pair] = val[i]-val[j]
        for layer, sl in zip(LAYERS, (slice(None,first),slice(first,None),slice(None))):
            vectors = vec[:,sl]
            norms = np.linalg.norm(vectors, axis=1)
            for pair in PAIRS:
                i, j = ["ABCD".index(m) for m in pair]
                diff = np.linalg.norm(vectors[i]-vectors[j])
                cosine = np.dot(vectors[i], vectors[j])/(norms[i]*norms[j]) if norms[i]*norms[j] else np.nan
                gr[component,layer,pair] = np.array([np.clip(cosine,-1,1),
                    diff/norms[j] if norms[j] else np.nan, norms[i]/norms[j] if norms[j] else np.nan,
                    diff/norms[3] if norms[3] else np.nan, diff, norms[i], norms[j]])
    return lr, gr


def point(n, kind, draw, phase, trajectory, count, offset, direct=False):
    seed = 100000 + 1000*draw + 10*CFG["model_seed"] + n + offset
    model, = saved_models(n,kind,trajectory,draw,CFG["model_seed"],[phase])
    pop = population(n,kind,draw)
    av, ag = traditional(model,pop[0])
    v,g, bv,bg, first,tests = sample_measure(model,pop,count,seed,direct)
    full = statistics(assemble(av,v), assemble(ag,g), first)
    bv = bv - bv.mean(0)
    bg = bg - bg.mean(0)
    jack = [statistics(assemble(av,v-bv[i]/(K-1)),assemble(ag,g-bg[i]/(K-1)),first) for i in range(K)]
    ids = dict(n=n,kind=kind,draw=draw,model_seed=1,phase=phase,trajectory=trajectory,N=count,noise_seed=seed)
    losses, gradients = [], []
    for keys, value in full[0].items():
        se = np.std([rep[0][keys] for rep in jack]) * math.sqrt(K-1)
        comp, method = keys
        losses.append(dict(**ids,component=comp,method=method,loss=value,mc_se=se,
                           loss_with_ce_constant=value + (math.log(10) if comp!="hidden" and len(method)==1 else 0)))
    names = ("cosine","relative_l2","norm_ratio","l2_over_D","abs_l2","estimate_norm","reference_norm")
    for keys, values in full[1].items():
        se = np.std([rep[1][keys] for rep in jack],axis=0) * math.sqrt(K-1)
        comp,layer,pair = keys
        row = dict(**ids,component=comp,layer=layer,pair=pair)
        for key,val,err in zip(names,values,se):
            row[key] = val if np.isfinite(val) else ""
            row[key+"_mc_se"] = err if np.isfinite(err) else ""
        gradients.append(row)
    def contrasts(metrics, layer):
        lr,gr = metrics
        ab,bc,cd = (gr["total",layer,p] for p in ("AB","BC","CD"))
        ca,cb,cc = (gr["total",layer,p][0] for p in ("AD","BD","CD"))
        return np.array([abs(lr["total","CD"])-max(abs(lr["total","AB"]),abs(lr["total","BC"])),
                         ab[3]-max(bc[3],cd[3]), cb-ca, cc-cb])

    steps = []
    for layer in LAYERS:
        cols = ("shape_loss_margin","moment_gradient_margin","cos_gain_AB","cos_gain_BC")
        row = dict(**ids,layer=layer)
        val = contrasts(full,layer)
        se = np.std([contrasts(rep,layer) for rep in jack],axis=0) * math.sqrt(K-1)
        for name, estimate, error in zip(cols,val,se):
            row[name] = estimate
            row[name+"_mc_se"] = error
        steps.append(row)
    return losses, gradients, steps, tests


def write(name, rows, append=False):
    file = HERE / (name + ".csv")
    header = not append or not file.exists()
    with file.open("a" if append else "w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def archive_rows():
    with (old.OUT/"gradients.csv").open() as f:
        return {(int(r["n"]),r["kind"],int(r["draw"]),int(r["phase"]),r["trajectory"],r["stage"],r["layer"]):r
                for r in csv.DictReader(f) if r["seed"]=="1" and r["samples"]==str(CFG["legacy_smoke_images"])}


def smoke():
    r = CFG["representative"]
    _,_,_,tests = point(**r, count=CFG["smoke_N"],offset=0,direct=True)
    model, = saved_models(100,"B","NB",7,1,[50])
    x,y = old.dense.train_inputs(100,7)
    schedule = old.mn.UnivSchedule(x,y,"B",107110)
    accumulator = old.SampleAccumulator([model])
    for _ in range(CFG["legacy_smoke_images"]//1000):
        accumulator.add(schedule.noise(schedule.source,1000))
    law = population(100,"B",7)[0]
    archive = archive_rows()
    for method, fn in (("F2c",old.f.formula),("F3",old.dense.stage3),("F4",old.stage4)):
        estimate = old.layer_vectors(fn(model,law)[1])
        for j,layer in enumerate(LAYERS[:2]):
            prev = archive[100,"B",7,50,"NB",method,layer]
            got = old.alignment(estimate[j], accumulator.gradient(0)[j])
            for q in ("cosine","norm_ratio"):
                tests.append(dict(test="legacy_200k_replay",quantity=f"{method}_{layer}_{q}",
                                  observed=abs(float(prev[q])-got[q]),limit=1e-7))
    write("validation",tests)
    if any(t["observed"] > t["limit"] for t in tests):
        raise ValueError(tests)
    print("Small-N autograd and legacy replay passed.", flush=True)


def run():
    smoke()
    start = time.monotonic()
    r = CFG["representative"]
    template = tuple(r[k] for k in ("n","kind","draw","phase","trajectory"))
    tasks = [(*template,N,off) for N in CFG["convergence_N"] for off in CFG["replicate_offsets"]]
    tasks.extend((n,k,d,p,t,CFG["primary_N"],0) for t,d,n,k,p in itertools.product(
        CFG["trajectories"],CFG["draws"],CFG["training_sizes"],CFG["laws"],CFG["phases_percent"]))
    old_data = archive_rows()
    initial = {}
    first = True
    for i,(n,k,d,p,t,N,off) in enumerate(dict.fromkeys(tasks)):
        if time.monotonic()-start >= CFG["time_budget_seconds"]:
            break
        # Phase 0 is identical by design. Verify arrays before copying an NB point.
        if t=="F2c" and p==0:
            models=[saved_models(n,k,path,d,1,[0])[0] for path in ("NB","F2c")]
            assert all(np.array_equal(getattr(models[0],field),getattr(models[1],field)) for field in old.f.PARAMS)
            lrows,grows,steps = [[dict(row,trajectory=t) for row in tab] for tab in initial[n,k,d]]
        else:
            lrows,grows,steps,_ = point(n,k,d,p,t,N,off)
        if t=="NB" and p==0:
            initial[n,k,d] = lrows,grows,steps
        comparisons = []
        for row in grows:
            if row["component"]!="total" or row["layer"]=="all" or row["pair"] not in ("AD","BD","CD"):
                continue
            method = {"AD":"F2c","BD":"F3","CD":"F4"}[row["pair"]]
            legacy = old_data[n,k,d,p,t,method,row["layer"]]
            c = {col:row[col] for col in ("n","kind","draw","model_seed","phase","trajectory","N","noise_seed","layer","pair")}
            for metric in ("cosine","norm_ratio"):
                c[metric] = row[metric]
                c[metric+"_mc_se"] = row[metric+"_mc_se"]
                c["archive_"+metric] = float(legacy[metric])
                c["delta_"+metric] = row[metric]-c["archive_"+metric]
            comparisons.append(c)
        for file,rows in (("losses",lrows),("gradients",grows),("step_comparison",steps),("archive_comparison",comparisons)):
            write(file,rows,append=not first)
        first=False
        print(f"{i+1}: {n} {k} d{d} {p}% {t} N={N} +{off}; {time.monotonic()-start:.1f}s",flush=True)
    print("Peak CUDA reserved bytes",torch.cuda.max_memory_reserved(),flush=True)
    from report import make_report
    make_report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_allocator_cap_bytes"]/torch.cuda.get_device_properties(0).total_memory)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        (smoke if args.smoke else run)()
