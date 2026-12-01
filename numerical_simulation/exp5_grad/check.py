"""Audit the complete registered grid, paired contrasts, undefined metrics and figures."""
from itertools import product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parent
cfg = json.loads((root / "config.json").read_text())
base_cols = ["n","kind","draw","phase","trajectory","N","noise_seed"]
grid = set()
for n,k,d,p,t in product(cfg["training_sizes"],cfg["laws"],cfg["draws"],cfg["phases_percent"],cfg["trajectories"]):
    grid.add((n,k,d,p,t,cfg["primary_N"],100010+1000*d+n))
rep = cfg["representative"]
for N,off in product(cfg["convergence_N"],cfg["replicate_offsets"]):
    grid.add((rep["n"],rep["kind"],rep["draw"],rep["phase"],rep["trajectory"],N,100010+1000*rep["draw"]+rep["n"]+off))
tables = {}
for name,keys,size in (("losses",["component","method"],27),("gradients",["component","layer","pair"],45),
                       ("archive_comparison",["layer","pair"],6),("step_comparison",["layer"],3)):
    table = pd.read_csv(root/(name+".csv"))
    assert set(table[base_cols].itertuples(index=False,name=None)) == grid
    assert len(table)==len(grid)*size and not table.duplicated(base_cols+keys).any()
    assert table.model_seed.eq(cfg["model_seed"]).all()
    tables[name] = table
    print(name, len(table))

l = tables["losses"]
assert np.isfinite(l[["loss","mc_se","loss_with_ce_constant"]]).all().all() and (l.mc_se>=0).all()
lw = l.pivot(index=base_cols+["component"],columns="method",values="loss")
for a,b in ("AD","BD","CD","AB","BC"):
    np.testing.assert_allclose(lw[a]-lw[b],lw[a+b],rtol=0,atol=2e-12)
assert np.max(abs(lw.xs("hidden",level="component").BD))<1e-6
assert np.max(abs(lw.xs("hidden",level="component").BC))<1e-15

g = tables["gradients"]
assert (g.abs_l2>=0).all() and (g.abs_l2_mc_se>=0).all()
undefined = g.component.eq("hidden") & g.layer.eq("output")
for col in ("cosine","relative_l2","norm_ratio","l2_over_D"):
    assert (g[col].isna()==undefined).all()
    assert (g[col+"_mc_se"].isna()==undefined).all()
    assert g.loc[~undefined,col+"_mc_se"].ge(0).all()
g = g[~undefined]
np.testing.assert_allclose(g.relative_l2*g.reference_norm,g.abs_l2,atol=1e-13)
assert g.cosine.between(-1,1).all()
hidden = g.query('component=="hidden" and layer=="all" and pair=="BD"')
assert hidden.relative_l2.max()<1e-5
steps = tables["step_comparison"].set_index(base_cols+["layer"]).sort_index()
gw = g.query('component=="total"').pivot(index=base_cols+["layer"],columns="pair",values="l2_over_D").sort_index()
np.testing.assert_allclose(steps.moment_gradient_margin,gw.AB-gw[["BC","CD"]].max(axis=1),atol=1e-13)
validation = pd.read_csv(root/"validation.csv")
assert validation.observed.le(validation.limit).all()
for name in ("cosine_by_stage","loss_vs_gradient"):
    Image.open(root/"figures"/(name+".png")).verify()
    assert (root/"figures"/(name+".pdf")).read_bytes().startswith(b"%PDF")
print(f"Verified {len(grid)} grid/replicate cells, {len(validation)} numerical checks and four figure files.")
