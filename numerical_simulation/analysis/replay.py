"""Small supplements to the saved summaries using the original real-noise streams."""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp2_fc_decomp"))
import measure as m


def load_module(alias, path):
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_for(row):
    return m.checkpoint(row.n, row.law, row.trajectory, row.draw, row.init, row.phase, row.source)


def weight_id(model):
    h = hashlib.sha256()
    for name in m.f.PARAMS:
        h.update(getattr(model, name).astype('<f4').tobytes())
    return h.hexdigest()


def shape_real(row, model, cfg, smoke=False):
    """Match exp3 block layout and center before accumulating powers in float64."""
    law, factor = m.input_law(row.n, row.law, row.draw)
    w = model.W1.astype(float)
    left, right = law.project(w)
    pre = law.center @ w + model.b1
    mean = m.theory.relu_moments(pre, left.T @ right, stage=2).mean
    origins = (pre, mean, mean @ model.W2 + model.b2)
    rng = m.torch.Generator(device="cuda").manual_seed(int(row.mc_seed))
    settings = dict(blocks=cfg["shape_blocks"], chunk=cfg["real_chunk"], distribution_prefix=0)
    with m.torch.inference_mode():
        raw, _ = m.stream_real(model, law, factor, row.N, settings, rng, origins, "stages", smoke)
    full = m.unpack({k: np.mean([b[k] for b in raw], axis=0) for k in raw[0]}, origins)
    blocks = [m.unpack(b, origins) for b in raw]
    p = softmax(full["zm"])
    trace = p @ full["zv"].diagonal() - p @ full["zv"] @ p
    np.testing.assert_allclose(trace, 2*row.B_out_spr, atol=2e-7, rtol=2e-5)
    np.testing.assert_allclose(full["hidden"] + full["ce"], row.D, atol=2e-10)
    return np.abs(full["kurt"]).mean(), m.sem([np.abs(b["kurt"]).mean() for b in blocks])


def gradient_replay(cfg, source):
    """Compute paired SEs for the new terms, only on the registered checkpoint."""
    exp = load_module("a2_exp5", ROOT / "exp5_grad/run.py")
    os.environ["MPLCONFIGDIR"] = str(HERE / ".mplcache")
    p = cfg["gradient_replay"]
    model, = exp.saved_models(p["n"], p["law"], p["trajectory"], p["draw"], p["init"], [p["phase"]])
    pop = exp.population(p["n"], p["law"], p["draw"])
    _, analytic = exp.traditional(model, pop[0])

    def terms(obs, width):
        g = exp.assemble(analytic, obs).reshape(4, 2, -1).sum(axis=1)
        out = {}
        for layer, s in zip(exp.LAYERS, (slice(None,width), slice(width,None), slice(None))):
            values = g[:, s]
            norms = np.linalg.norm(values, axis=1)
            r = norms/norms[-1]
            c = np.clip(values @ values[-1]/(norms*norms[-1]), -1, 1)
            both = np.stack([(r-1)**2, 2*r*(1-c)], axis=1)
            both[-1] = 0
            for i, method in enumerate("ABC"):
                out[layer,method] = np.r_[c[i], r[i], both[i], both[i]-both[i+1]]
        return out

    rows = []
    for N in p["Ns"]:
        for seed in p["seeds"]:
            _, obs, _, block, first, _ = exp.sample_measure(model, pop, N, seed)
            estimates = terms(obs, first)
            reps = [terms(obs - b/(exp.K-1), first) for b in block-block.mean(0)]
            for (layer, method), values in estimates.items():
                errors = np.std([r[layer,method] for r in reps], axis=0)*np.sqrt(exp.K-1)
                row = {k:v for k,v in p.items() if k not in ["Ns","seeds"]}
                row.update(N=N,noise_seed=seed,layer=layer,method=method)
                for label, val, se in zip(["cosine","norm_ratio","magnitude","direction","magnitude_reduction","direction_reduction"],values,errors):
                    row[label], row[label+"_mc_se"] = val, se
                ref = source[(source.N==N)&(source.noise_seed==seed)&(source.layer==layer)&(source.method==method)&
                             (source.trajectory==p["trajectory"])&(source.phase==p["phase"])&(source.law==p["law"])]
                assert len(ref)==1
                np.testing.assert_allclose(values[:2],ref.iloc[0][["cosine","norm_ratio"]].to_numpy(float),atol=2e-7)
                np.testing.assert_allclose(errors[:2],ref.iloc[0][["cosine_mc_se","norm_ratio_mc_se"]].to_numpy(float),atol=2e-7)
                rows.append(row)
    return pd.DataFrame(rows)
