"""Recompute all paired accuracy results in the revision release. No training data."""
import csv
import math
import os
import sys
from pathlib import Path
from itertools import product
from statistics import stdev
from scipy.stats import t

if not __debug__:
    raise RuntimeError("Run without -O")
repo=Path(os.environ["REPRO"])
archive=Path(__file__).resolve().parents[2]/"results/revision/experiments"
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else archive
methods=("SUP","MC50","CF","HC","MC64","RQMC64")
cells=list(product("PF",methods))+[("F","RQMC64-PCA")]
pairs=list(product(range(7,27),(1,2)))
def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))
def estimate(nums):
    assert set(nums)==set(pairs)
    ds=[nums[d,1]+nums[d,2] for d in range(7,27)]
    mean=sum(ds)/4000
    radius=stdev(ds)*float(t.ppf(.975,19))/(200*math.sqrt(20))
    return mean,mean-radius,mean+radius
def test(triple,r):
    assert int(r["n"])==20 and int(r["missing"])==0
    for value,col in zip(triple,("mean","lower","upper"),strict=True):
        assert abs(float(r[col])-value)<1e-11,(r,col,value)

old={}
for r in rows(repo/"results/mnist/univ_formula/individuals.csv"):
    if r["n"]=="1000" and r["panel"] in ("plain","noise:P","noise:F","F2c:P","F2c:F"):
        k=r["panel"],int(r["draw"]),int(r["seed"])
        assert k not in old and int(r["count"])==10000==int(r["errors"])+int(r["correct"])
        old[k]=int(r["correct"])
assert len(old)==200
for mode in ("main","budget"):
    base=root/mode
    data={cell:{} for cell in cells}
    for r in rows(base/"individuals.csv"):
        cell=r["panel"],r["method"]
        k=int(r["draw"]),int(r["init"])
        assert k not in data[cell] and k in pairs and not r["missing"]
        assert int(r["count"])==10000 and 0<=int(r["correct"])<=10000
        data[cell][k]=int(r["correct"])
    assert all(set(x)==set(pairs) for x in data.values())
    if mode=="main":
        assert data["P","SUP"]==data["F","SUP"]
        for (l,m),points in data.items():
            if m in ("SUP","MC50","CF"):
                panel={"SUP":"plain","MC50":"noise:"+l,"CF":"F2c:"+l}[m]
                for pair,v in points.items():
                    assert v==old[panel,*pair],(panel,pair,v)
        print("PASS 200 distinct historical counts, with SUP reused across laws")
    def effect(l,a,b):
        return estimate({k:data[l,a][k]-data[l,b][k] for k in pairs})
    accuracy=rows(base/"accuracy.csv")
    assert len(accuracy)==13 and {(r["panel"],r["method"]) for r in accuracy}==set(cells)
    for r in accuracy:
        test(estimate(data[r["panel"],r["method"]]),r)
    for file,targets in (("gains",[(l,m,"SUP") for l,m in cells]),
                         ("contrasts",[(l,a,b) for l in "PF" for a,b in (("CF","MC50"),("HC","CF"),("RQMC64","MC64"))])):
        results=rows(base/(file+".csv"))
        assert len(results)==len(targets)
        assert {(r["panel"],r["left"],r["right"]) for r in results}==set(targets)
        for r in results:
            l,a,b=r["panel"],r["left"],r["right"]
            z=effect(l,a,b)
            test(z,r)
            if file=="contrasts":
                if mode=="main" and a=="CF":
                    assert str(z[1]>-.2 and z[2]<.2)==r["inside_open_02"]
                else:
                    assert not r.get("inside_open_02")
                print(mode,l,a,"minus",b,"pp"," ".join(f"{v:+.6f}" for v in z))
    print("PASS",mode,"13 accuracy intervals, 13 gains, 6 contrasts")
