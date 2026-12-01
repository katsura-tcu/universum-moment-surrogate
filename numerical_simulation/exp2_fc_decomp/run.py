"""MNIST endpoint measurements, smoke check, convergence and archive comparison."""
import argparse
import itertools
import json
from pathlib import Path
from measure import archive, evaluate, setup, write

HERE = Path(__file__).resolve().parent


def smoke(cfg):
    rows = []
    for p in cfg["convergence_points"]:
        r,_ = evaluate(p,cfg,cfg["smoke_N"],cfg["primary_seed"],check=True,ng=cfg["smoke_N"])
        rows.append(r)
        print(p, r["formula_component_residual"],r["hidden_identity_residual"],r["F3_B"],r["B_se"], flush=True)
        assert abs(r["F3_B"])<6*r["B_se"]
    write(HERE,"smoke",rows)


def run(mode):
    cfg = json.loads((HERE/"config.json").read_text())
    setup(cfg)
    smoke(cfg)
    if mode == "smoke":
        return
    conv = []
    for p,N,seed in itertools.product(cfg["convergence_points"],cfg["convergence_N"],cfg["real_seeds"]):
        conv.append(evaluate(p,cfg,N,seed)[0])
    write(HERE,"convergence",conv)
    rows = []
    for n,k,t,d in itertools.product(cfg["ns"],cfg["kinds"],cfg["trajectories"],cfg["draws"]):
        rows.append(evaluate((n,k,t,d,cfg["init"],100),cfg,cfg["real_N"],cfg["primary_seed"])[0])
        if len(rows)%16 == 0:
            print("Endpoints",len(rows),flush=True)
    write(HERE,"endpoints",rows)
    old = archive.read_csv(archive.OUT/"logit_decomposition.csv")
    comparison = []
    for p in cfg["archive_points"]:
        row,_ = evaluate(p,cfg,cfg["archive_N"],cfg["primary_seed"])
        n,k,t,d,i,phase = p
        (match,) = [r for r in old if (int(r["n"]),r["kind"],r["trajectory"],int(r["draw"]),
                       int(r["seed"]),int(r["phase"])) == (n,k,t,d,i,phase)]
        row.update(archive_shape_gap=float(match["shape_gap"]),archive_se=float(match["shape_mc_se"]),
                   archive_N=int(match["samples"]))
        row["signed_sum"] = row["C_D"]+row["archive_shape_gap"]
        row["combined_se"] = (row["C_D_se"]**2+row["archive_se"]**2)**0.5
        comparison.append(row)
    write(HERE,"archive_comparison",comparison)
    from report import render
    render()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["smoke","all"],default="all")
    run(parser.parse_args().mode)
