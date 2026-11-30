"""Check released run endpoints, seed lists and the validation choices in Table 3."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def rows(path):
    with (ROOT / path).open() as stream:
        return list(csv.DictReader(stream))

seeds = rows("configs/training_draws.csv")
assert [int(r["draw"]) for r in seeds] == list(range(1, 27))
for r in seeds:
    d = int(r["draw"])
    assert int(r["validation_seed"]) == 1730
    assert int(r["sample_seed"]) == 1729 + 100*(d-1)
    assert int(r["nested_100_seed"]) == int(r["sample_seed"]) + 2
b1 = rows("results/bridge/formula_more/seeds.csv")
assert {(int(r["draw"]), int(r["init_seed"])) for r in b1} == {(d,s) for d in range(7,25) for s in (1,2,3)}
for r in b1:
    d, s = int(r["draw"]), int(r["init_seed"])
    assert int(r["sample_seed"]) == int(seeds[d-1]["sample_seed"])
    assert int(r["order_seed"]) == 31000+100*d+s and int(r["noise_seed"]) == 41000+100*d+s

total = 0
for log in rows("configs/run_logs.csv"):
    data = rows("results/" + log["file"])
    assert len(data) == int(log["rows"]), log
    for r in data:
        assert 1 <= int(r["draw"]) <= len(seeds)
        denominator = int(r.get("count", r.get("test_count", r.get("test_n", 10000))))
        assert denominator == 10000
        correct = int(r.get("test_correct", r.get("correct", r.get("current_correct", -1))))
        assert 0 <= correct <= denominator
        if "errors" in r: assert int(r["errors"]) + correct == denominator
        if "acc" in r: assert abs(float(r["acc"])*denominator - correct)<1e-8
    total += len(data)
print(f"PASS: {total} endpoint records, integer range/denominator and draw seeds")

groups = defaultdict(list)
for r in rows("results/mnist/regbase/results.csv"):
    groups[r["n"], r["base"], r["aux"]].append(r)
def validation_rank(key):
    sample = groups[key]
    assert {(int(r["draw"]),int(r["seed"])) for r in sample} == {(d,s) for d in range(1,7) for s in range(1,6)}
    return sum(int(r["validation_errors"]) for r in sample), math.fsum(float(r["validation_loss"]) for r in sample), key
for n, base, period, amount in [("100","wd0.03_do0.4",20,160),("1000","ls0.4",1,1)]:
    best = min((k for k in groups if k[0]==n and k[2]=="none"), key=validation_rank)
    assert best[1] == base
    picked = min((k for k in groups if k[:2]==(n,base) and k[2]!="none"), key=validation_rank)
    assert picked[2] == f"gauss_mnist-p{period}-q{amount}"

cfg = json.loads((ROOT / "configs/bridge/main/config.json").read_text())
paper = {
    "MNIST": [(.1,.0005),(.03,.0005),(.1,0),(.03,0)],
    "Fashion-MNIST": [(.03,0),(.01,.0005),(.1,.0005),(.03,0)],
    "CIFAR-10": [(.01,.0005),(.01,.0005),(.03,.0005),(.01,.0005)],
}
grid = rows("results/bridge/main/validation_grid.csv")
assert len(grid) == 144 and sum(not r["val_correct"] for r in grid)==8
for dataset, settings in paper.items():
    for (model,n), target in zip([("M1",1000),("M1",5000),("M2",1000),("M2",5000)], settings, strict=True):
        scores = {}
        for lr, wd in cfg["grid"]:
            pair = [r for r in grid if (r["dataset"],r["model"],int(r["n"]),float(r["lr"]),float(r["wd"]))
                    == (dataset,model,n,lr,wd)]
            assert len(pair)==2 and {r["draw"] for r in pair}=={"1","2"}
            if all(r["val_correct"] for r in pair):
                scores[lr,wd] = sum(int(r["val_correct"]) for r in pair)
        selected = cfg["selected"][f"{dataset}/{model}/{n}"]
        assert max(scores,key=scores.get) == target == (selected["lr"],selected["wd"])
        print(dataset, model, n, *target)
print("PASS: both NumPy validation selections and all 12 PyTorch settings")

# Historical precision projections used the sample SD of six draw means.
from statistics import stdev, mean
from scipy.stats import t
hist = rows("results/bridge/formula_more/historical_individuals.csv")
plan = rows("results/bridge/formula_more/precision_plan.csv")
assert len(plan) == 12
for r in plan:
    key = r["dataset"], r["n"]
    values = {(x["arm"],int(x["draw"]),int(x["seed"])): int(x["test_correct"]) for x in hist
              if (x["dataset"],x["n"]) == key and x["model"] == "M1"}
    law = r["kind"]
    draw_means = [mean((values["dense-"+law+"-full",d,s] - values[law,d,s])/100 for s in (1,2,3))
                  for d in range(1,7)]
    sd = stdev(draw_means)
    assert abs(sd-float(r["sd_pp"])) < 1e-12
    size = int(r["estimated_total"])
    assert t.ppf(.975,size-1)*sd/math.sqrt(size) <= .1
    assert size == 2 or t.ppf(.975,size-2)*sd/math.sqrt(size-1) > .1
print("PASS: B1 precision projections from the six historical draws")
