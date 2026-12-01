"""Read-only integrity and duplicate checks on the secondary analysis."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(HERE/f"{name}.csv")


def verify():
    g = read("gradient_points")
    ids = ["trajectory","law","n","phase","draw","layer","method"]
    expected = set(product(["NB","F2c"],"FWBP",[100,1000],[0,25,50,100],range(7,11),["all","first","output"],"ABC"))
    assert set(g[ids].itertuples(index=False,name=None)) == expected and len(expected)==len(g)
    order = ids[:-1]
    s = g.groupby(order).agg({"magnitude_reduction":"sum","direction_reduction":"sum"})
    a = g[g.method=="A"].set_index(order).sort_index()
    np.testing.assert_allclose(s.to_numpy(),a[["magnitude","direction"]],atol=2e-15)
    c = read("gradient_cells")
    assert len(c)==len(g)//4 and (c.points==4).all()
    assert (c.cosine_q1<=c.cosine_median).all() and (c.cosine_median<=c.cosine_q3).all()
    rep = read("gradient_convergence")
    assert len(rep)==36 and (rep.filter(like="_mc_se")>=0).all().all()

    p = read("shape_points")
    assert not p.duplicated(["weights_sha256","n","law","draw","init","phase"]).any()
    memberships = p.memberships.str.split("|",regex=False).explode()
    assert memberships.str.startswith("exp3/").sum()==114 and memberships.str.startswith("exp2/").sum()==64
    assert np.isfinite(p[["abs_A_D","abs_B_C","abs_C_D","spread","kurtosis"]]).all().all()
    for k in ["abs_A_D","abs_B_C","abs_C_D","spread","kurtosis"]:
        assert (p[k]>0).all()
    pairs = pd.read_csv(HERE.parent/"exp3_stages"/"pairs.csv")
    by = ["n","law","draw","init","phase","trajectory"]
    pair_means = pairs.assign(value=pairs.excess_kurt.abs()).groupby(by).value.mean()
    merged = p[p.kurtosis_source=="exp3"].join(pair_means,on=by)
    np.testing.assert_allclose(merged["kurtosis"],merged.value,atol=1e-12)

    t = read("trajectory_points").query("phase==0")
    cols = ["AD","AB","CD","cosine"]
    nb = t[t.trajectory=="NB"].set_index(["n","law","draw"]).sort_index()
    f2 = t[t.trajectory=="F2c"].set_index(["n","law","draw"]).sort_index()
    np.testing.assert_array_equal(nb[cols],f2[cols])
    acc = read("accuracy_draws")
    assert len(acc)==32 and (acc.groupby(["n","law"]).size()==4).all()
    np.testing.assert_allclose(acc.D2_pp,acc.F2c-acc.F3,atol=1e-12)
    ranks = acc[["D2_pp","A_B","cos_gain_AB_all"]].rank().corr()
    archive = read("accuracy_spearman").query("subset=='pooled_draw_condition'").set_index("predictor")
    for x in ["A_B","cos_gain_AB_all"]:
        np.testing.assert_allclose(ranks.loc["D2_pp",x],archive.loc[x,"spearman"])
    for name in ["gradient_terms","spread_and_kurtosis","training_trajectories","accuracy_by_draw"]:
        with Image.open(HERE/"figures"/(name+".png")) as im:
            assert min(im.size)>700
            im.verify()
        pdf = (HERE/"figures"/(name+".pdf")).read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    print("Verified design, telescoping reductions, archived pair kurtosis, shared initial weights, paired accuracy, ranks and four PNG/PDF pairs.")


if __name__=="__main__":
    verify()
