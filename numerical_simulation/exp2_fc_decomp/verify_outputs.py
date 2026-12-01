"""Read-only audit of the three sibling experiments after their run scripts finish."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOY, FC, STAGES = [ROOT / p for p in ("exp1_toy","exp2_fc_decomp","exp3_stages")]


def coverage(frame, columns, expected):
    got = list(frame[columns].itertuples(index=False,name=None))
    assert len(set(got)) == len(got) and set(got) == set(expected), columns


def losses(frame):
    for label in "ABCD":
        parts = [f"{label}_{k}" for k in ("out_pos","out_spr","hid_pos","hid_spr")]
        np.testing.assert_allclose(frame[label],frame[parts].sum(axis=1),atol=1e-12,rtol=1e-12)
    for key in ("A_B","B_C","C_D","A_D","F3_B"):
        l,r=key.split("_")
        np.testing.assert_allclose(frame[key],frame[l]-frame[r],atol=1e-12)
        np.testing.assert_allclose(frame["abs_"+key],abs(frame[key]),atol=1e-12)
    np.testing.assert_allclose(frame.A_D,frame.A_B+frame.B_C+frame.C_D,atol=1e-12)
    se=frame.filter(regex="_se$")
    assert np.isfinite(se.to_numpy()).all() and se.min().min()>=0
    assert frame.peak_cuda_reserved_bytes.max()<=4_500_000_000


def main():
    toy=pd.read_csv(TOY/"losses.csv")
    fc=pd.read_csv(FC/"endpoints.csv")
    stage=pd.read_csv(STAGES/"stages.csv")
    cfg=json.loads((TOY/"config.json").read_text())
    coverage(toy,["setting","N","mc_seed"],itertools.product(range(50),cfg["convergence_N"],cfg["real_seeds"]))
    grid=toy[toy.groups.str.contains("grid")].query("N==1000000 and mc_seed==90817")
    coverage(grid,["rho","b0","b1"],[(r,*b) for r,b in itertools.product(cfg["rhos"],cfg["biases"])])
    coverage(fc,["n","law","trajectory","draw"],itertools.product([100,1000],"FWBP",["NB","F2c"],range(7,11)))
    nb=stage[stage.source=="univ_out"]
    old=stage[stage.source=="univ_formula"]
    coverage(nb,["n","law","draw","phase"],itertools.product([100,1000],"FWBP",[7,8],[0,10,25,50,75,100]))
    coverage(old,["law","draw","init","phase"],[(k,d,i,p) for k,(d,i),p in
             itertools.product("GPF",[(7,1),(8,2)],[0,50,100])])
    for data in [toy,fc,stage]:
        losses(data)
    common=nb.query("phase==100").merge(fc.query("trajectory=='NB'"),on=["n","law","draw","init","N","mc_seed"])
    assert len(common)==16
    for label in ["A","B","C","D","A_B","B_C","C_D","cov_frob_rel"]:
        np.testing.assert_allclose(common[label+"_x"],common[label+"_y"],rtol=0,atol=1e-12)
    for folder in (FC,STAGES):
        c=pd.read_csv(folder/"convergence.csv")
        coverage(c,["law","N","mc_seed"],itertools.product(c.law.unique(),cfg["convergence_N"],cfg["real_seeds"]))
        assert len(c)==18
        losses(c)
    archive=pd.read_csv(FC/"archive_comparison.csv")
    assert len(archive)==4 and np.isfinite(archive.signed_sum).all()
    for folder,count in [(TOY,3),(FC,2),(STAGES,5)]:
        files=list((folder/"figures").glob("*.png"))
        assert len(files)==count
        for image in files:
            with Image.open(image) as im:
                assert min(im.size)>=700
                im.verify()
            pdf=image.with_suffix(".pdf").read_bytes()
            assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    for file,count in [(STAGES/"pairs.csv",114*45),(STAGES/"convergence_pairs.csv",18*45),
                       (STAGES/"quantiles.csv",2*3*99),(STAGES/"histograms.csv",2*3*2*50),
                       (TOY/"distributions.csv",450*6*7)]:
        assert len(pd.read_csv(file))==count
    moments=pd.read_csv(TOY/"moments.csv")
    assert moments.measured.notna().all() and moments.mc_se.notna().all()
    cov=moments.query("stat=='cov'").groupby(["setting","N","mc_seed"]).size().sort_index()
    h=toy.set_index(["setting","N","mc_seed"]).H.sort_index()
    np.testing.assert_array_equal(cov,(h*(h+1))//2)
    print("PASS: 450 toy estimates, 64 FC endpoints, 114 stages, 36 convergence rows,")
    print("4 F4 comparisons, 16 independently run matching endpoints, 10 PNG/PDF pairs.")
    print("All loss identities, finite block SEs and registered sampling grids verified.")


if __name__=="__main__":
    main()
