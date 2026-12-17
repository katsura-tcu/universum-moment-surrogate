"""Recompute displayed D3 tables from JSON/NPZ and old integer logs, without importing D2/D3 code."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
import numpy as np
from scipy.special import betaincinv

ROOT = Path(__file__).resolve().parents[2]/"results/revision/experiments"
REPO = Path(os.environ["REPRO"]).resolve()
RAWDIR = Path(os.environ["REVISION_RAW"]).resolve()
if not __debug__:
    raise RuntimeError("Run without -O")
# Verify the shipped subset and archived data digests separately from machine-specific manifest paths.
def inputs_match(hashes):
    for name,expected in hashes.items():
        if name.startswith("REPO/"):
            if sha(REPO/name[5:]) != expected:
                return False
    return True

D = range(7,27)
I = (1,2)
GROUPS = ("SUP","MC50","CF","HC","MC64","RQMC64")
SNAPS = (0,400,1000,2000,3000,4000)
STEPS = (0,1,10,50,*range(100,4001,100))
RAW = {}
HASHES = {}
TABLES = {}
NCELLS = NROWS = NTABLES = 0
MD = (ROOT/"d3_results.md").read_text()
for match in re.finditer(r"<!-- table (\w+) -->\n((?:\|[^\n]*\|\n)+)",MD):
    name, body = match.groups()
    assert name not in TABLES
    rows = [s[1:-1].split("|") for s in body.splitlines()]
    assert all(len(r)==len(rows[0]) for r in rows)
    TABLES[name]=rows[2:]
assert len(TABLES)==MD.count("<!-- table ")==len(re.findall(r"^\|---\|",MD,re.M))


def data(path):
    return json.loads((ROOT/path).read_bytes())


def csvrows(path):
    with (ROOT/path).open() as fp:
        return list(csv.DictReader(fp))


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def close(value,target,tol=2e-12):
    assert math.isclose(float(value),float(target),rel_tol=tol,abs_tol=tol), (value,target)


def display(value,target,key):
    global NCELLS
    if target is None:
        assert value=="—", (key,value)
    elif isinstance(target,str):
        assert value==target, (key,value,target)
    else:
        if not isinstance(target,tuple):
            target = (target,)
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?",value)
        assert len(nums)==len(target), (key,value,target)
        for s,ref in zip(nums,target):
            unit = 10**(-len(s.split(".")[-1])) if "." in s else 1
            assert abs(float(s)-ref) <= .50000001*unit + 1e-12, (key,s,ref)
            NCELLS+=1


def check(key,expected):
    global NTABLES,NROWS
    actual = TABLES.pop(key)
    assert len(actual)==len(expected),(key,len(actual),len(expected))
    for idx,(values,truth) in enumerate(zip(actual,expected,strict=True)):
        for j,(cell,ref) in enumerate(zip(values,truth,strict=True)):
            display(cell,ref,(key,idx,j))
    NROWS += len(expected)
    NTABLES+=1
    print("PASS markdown",key,len(actual),"rows")


def ci(values):
    # Invert the central Student t interval via the incomplete beta function.
    n=len(values)
    if n==0:
        return [0,None,None,None]
    avg = fmean(values)
    if n==1:
        return [1,avg,None,None]
    u = betaincinv((n-1)/2,.5,.05)
    tcrit = math.sqrt((n-1)*(1-u)/u)
    half = tcrit*stdev(values)/math.sqrt(n)
    return [n,avg,avg-half,avg+half]


def compare_record(r,values):
    for key,v in zip(("n","mean","lower","upper"),values):
        if v is None:
            assert r[key]==""
        else:
            close(r[key],v)


def methods(p):
    return GROUPS+(("RQMC64-PCA",) if p=="F" else ())


def audit_main():
    manifest=data("main/manifest.json")
    meta=manifest["payload"]["meta"]
    assert inputs_match(meta["hashes"])
    assert all(pool["num_threads"]==1 for pool in meta["pools"])
    design={(int(r["draw"]),int(r["init"])):r for r in csvrows("design_20261215.csv")}
    assert set(design)==set(product(D,I))
    assert {d for (d,i),r in design.items() if r["diagnostic"]=="1"}=={9,12,13,16}
    old={}
    src=next(name for name in meta["hashes"] if name.endswith("/individuals.csv"))
    for r in csvrows(REPO/src.removeprefix("REPO/")):
        key = int(r["draw"]),int(r["seed"]),r["kind"],r["method"]
        if key[:2] in design and r["n"]=="1000" and key[2] in ("P","F") and key[3] in ("plain","noise","F2c"):
            assert key not in old and int(r["correct"])+int(r["errors"])==10000 and r["real_steps"]=="4000"
            old[key] = int(r["correct"])
    assert len(old)==240
    history = {r["name"]:r for r in csvrows("main/old_check.csv")}
    assert len(history)==200
    seen=set()
    for path in sorted((RAWDIR/"main/runs").glob("*.json")):
        r=data(path)
        d,i,cell = r["draw"],r["init"],r["cell"]
        assert r["name"]==path.stem==f"d{d:02d}_i{i}_{cell}" and r["complete"] and r["count"]==10000
        assert r["fingerprint"]==manifest["fingerprint"] and type(r["correct"]) is int
        assert r["identity"]["val"]==design[d,i]["validation_id_sha256"]
        assert tuple(v["step"] for v in r["curve"])==STEPS
        if d in (9,12,13,16):
            snap=RAWDIR/"main/weights"/(r["name"]+".npz")
            assert sha(snap)==r["weights_sha256"]
            with np.load(snap,allow_pickle=False) as z:
                for n in SNAPS:
                    arrays=[z[f"s{n}_{s}"] for s in ("W1","b1","W2","b2")]
                    assert sum(x.size for x in arrays)==76330
                    hashes=hashlib.sha256(b"".join(x.astype(float).tobytes() for x in arrays)).hexdigest()
                    HASHES[d,i,cell,n]=hashes
        else:
            assert r["weights_sha256"] is None
        for p in ("PF" if cell=="SUP" else cell[0]):
            m = "SUP" if cell=="SUP" else cell[2:]
            assert (p,m,d,i) not in RAW
            RAW[p,m,d,i]=r
            if m in ("SUP","MC50","CF"):
                before=old[d,i,p,{"SUP":"plain","MC50":"noise","CF":"F2c"}[m]]
                h=history[r["name"]]
                assert before==r["correct"]==r["expected"]==int(h["old"])==int(h["correct"])
                assert int(h["difference"])==0
                seen.add(r["name"])
    assert len(RAW)==520 and seen==set(history) and len(HASHES)==576
    assert not list((RAWDIR/"main/failures").glob("*.json"))
    for p in "PF":
        for d,i in product(D,I):
            for m in methods(p):
                r=RAW[p,m,d,i]
                base=RAW[p,"SUP",d,i]
                assert r["identity"]==base["identity"]
                assert r["curve"][0]["common_eq3"][p]==base["curve"][0]["common_eq3"][p]
            assert RAW[p,"MC64",d,i]["factor_sha256"]==RAW[p,"RQMC64",d,i]["factor_sha256"]
    print("PASS 480 runs, 96 x 6 snapshots, 240 old rows including shared SUP, 200 distinct integers")


def curves():
    count=0
    entries=csvrows("main/curves.csv")
    keys=set()
    for r in entries:
        p,m,step,field=r["panel"],r["method"],int(r["step"]),r["metric"]
        j=STEPS.index(step)
        keys.add((p,m,step,field))
        grouped=[]
        for d in D:
            vals=[]
            for i in I:
                a=RAW[p,m,d,i]["curve"][j]
                assert a["val_correct"] / 5000 == a["val_acc"]
                x = a[field][p] if field=="common_eq3" else a[field]
                if x is not None:
                    vals.append(x)
                else:
                    assert (field=="update_loss" and (step==0 or m=="SUP")) or (field=="aux_loss" and m=="SUP")
            if vals:
                assert len(vals)==2
                grouped.append(fmean(vals))
        assert len(grouped) in (0,20)
        assert r["applicable"]==str(bool(grouped)) and r["missing"]==("0" if grouped else "")
        compare_record(r,ci(grouped))
        count+=bool(grouped)
    assert len(entries)==len(keys)==13*44*5
    print("PASS curves",count,"applicable means/intervals,",len(entries)-count,"structural blanks")


def endpoints(folder,lookup):
    budget = folder == "budget"
    def stat(panel,left,right=None,source=lookup):
        samples=[]
        for d in D:
            pairs=[]
            for i in I:
                a=source[panel,left,d,i]["correct"]
                b=0 if not right else source[panel,right,d,i]["correct"]
                if a is not None and b is not None:
                    pairs.append((a-b)/100)
            if len(pairs)==2:
                samples.append(fmean(pairs))
        return ci(samples)
    accuracy, extra, contrasts, pca = [], [], [], []
    groups = {(p,m) for p in "PF" for m in methods(p)}
    comparisons = set()
    for p in "PF":
        for m in methods(p):
            line=[p,m,*stat(p,m),*stat(p,m,"SUP")]
            (pca if m.endswith("PCA") else accuracy).append(line)
        for a,b in (("CF","MC50"),("HC","CF"),("RQMC64","MC64")):
            val=stat(p,a,b)
            prior=folder=="main" and a=="CF"
            comparisons.add((p,a,b))
            label = ("yes" if val[2]>-.2 and val[3]<.2 else "no") if prior else None
            tail = stat(p,a,b,RAW)[1:] if budget else [label]
            contrasts.append([p,a+"−"+b,*val,"original" if prior else "exploratory",*tail])
        if not budget:
            extra.append([p,"HC−MC50",*stat(p,"HC","MC50")])
    if extra:
        check(folder+"_extra",extra)
    for suffix, expected in [("accuracy",accuracy),("contrasts",contrasts),("pca",pca)]:
        check(folder+"_"+suffix,expected)
    targets = {"accuracy":groups, "gains":{(p,m,"SUP") for p,m in groups}, "contrasts":comparisons}
    if not budget:
        targets["supplement"] = {(p,"HC","MC50") for p in "PF"}
    for name,expected in targets.items():
        rows=csvrows(folder+"/"+name+".csv")
        columns = ("panel","method") if name=="accuracy" else ("panel","left","right")
        assert len(rows)==len(expected) and {tuple(r[k] for k in columns) for r in rows}==expected
        for r in rows:
            values=stat(r["panel"],r.get("method") or r["left"],r.get("right"))
            compare_record(r,values)
            assert int(r["missing"])==len(D)-values[0]
            if name=="contrasts":
                prior=folder=="main" and r["left"]=="CF"
                assert r["scope"]==("original contrast" if prior else "exploratory contrast added in the revision")
                assert r["inside_open_02"]==(str(-.2<values[2]<=values[3]<.2) if prior else "")
    gains_file = "gain_draws" if budget else "gain_draws_and_supplement"
    for name,pairs in (("draw_differences",comparisons),(gains_file,targets["gains"]|targets.get("supplement",set()))):
        rows=csvrows(folder+"/"+name+".csv")
        expected = {(*pair,d) for pair in pairs for d in D}
        assert len(rows)==len(expected) and {(r["panel"],r["left"],r["right"],int(r["draw"])) for r in rows}==expected
        for r in rows:
            p,d=r["panel"],int(r["draw"])
            a=[lookup[p,r["left"],d,i]["correct"] for i in I]
            b=[lookup[p,r["right"],d,i]["correct"] for i in I]
            if None in a+b:
                assert r["pp"]==""
            else:
                close(r["pp"],(sum(a)-sum(b))/200)
    print("PASS",folder,"unrounded accuracy, gains, contrasts and draw differences")


REFS={}
def diagnostic(folder):
    timed=folder=="diag_budget"
    groups=defaultdict(list)
    values=defaultdict(list)
    lens=defaultdict(list)
    expected={(d,i,p,path,s) for d,i,p,path,s in
              product([9,12,13,16],I,"PF",("MC50","CF"),SNAPS) if s!=0 or path=="MC50"}
    methods=("MC50","MC64","RQMC64") if timed else ("CF","HC","MC50","MC64","RQMC64")
    metrics=("signed","absolute","l2","relative","cosine")
    cases=0
    nrep=0
    seeds=set()
    manifest=data(folder+"/manifest.json")
    assert not list((RAWDIR/folder/"failures").glob("*.json"))
    if timed:
        assert manifest["payload"]["settings"]["timing_sha256"]=="25074470322ae58574959de263a981b2c29eb9c1bd600806319ef4eb83beb752"
        assert sha("timing_v2.json")=="32878e30e6ad2a35471fd20c226d263caa9e1773bc4e3bb7f6a2090dfaa85e3f"
    for path in sorted((RAWDIR/folder/"runs").glob("*.json")):
        r=data(path)
        case=tuple(r["case"])
        expected.remove(case)
        d,i,p,tr,s=case
        assert path.stem==r["name"]==f"d{d:02d}_i{i}_{p}-{tr}_s{s}"
        assert r["weight_sha256"]==HASHES[d,i,p+"-"+tr,s]
        assert r["complete"] and r["fingerprint"]==manifest["fingerprint"]
        if not s:
            assert HASHES[d,i,p+"-MC50",s]==HASHES[d,i,p+"-CF",s]
        if timed:
            assert r["window_ns"]==dict(P=114652742,F=285038020)[p]
            ref,loss_se,gnorm,gse=REFS[case]
        else:
            info=r["reference"]
            assert (info["n"],info["block_size"],info["blocks"])==(1000000,1000,1000)
            assert len(info["block_losses"])==1000
            ref=fmean(info["block_losses"])
            loss_se=stdev(info["block_losses"])/math.sqrt(1000)
            zpath=RAWDIR/folder/"vectors"/(path.stem+".npz")
            assert sha(zpath)==r["vectors_sha256"]
            with np.load(zpath,allow_pickle=False) as z:
                grad,se=z["gradient"],z["coordinate_se"]
                assert grad.shape==se.shape==(76330,) and (se>=0).all()
                gnorm=np.sqrt(np.square(grad).sum()).item()
                gse=np.sqrt(np.square(se).sum()).item()
            vals=(ref,loss_se,gnorm,gse)
            for a,b in zip(vals,("loss","loss_se","gnorm","g_se_l2")):
                close(a,info[b])
            REFS[case]=vals
            groups[p,s].append(vals)
            seed=tuple(info["seed"])
            assert seed not in seeds
            seeds.add(seed)
        assert set(r["methods"])==set(methods)
        for m,item in r["methods"].items():
            raw=item["raw"]
            assert len(raw)==(5 if timed else 1 if m in ("CF","HC") else 200)
            errors=[]
            if not timed and m not in ("CF","HC"):
                seed=tuple(item["seed"])
                assert seed not in seeds
                seeds.add(seed)
            for a in raw:
                if timed:
                    seed=tuple(a["seed"])
                    assert seed not in seeds
                    seeds.add(seed)
                    assert a["accepted_ns"]<=r["window_ns"]<a["first_excess_ns"]
                    assert a["samples"]==a["batches"]*(50 if m=="MC50" else 64)
                    if a["missing"]:
                        assert a["batches"]==0
                        continue
                    assert a["batches"]>0
                    lens[p,s,m].append((a["accepted_ns"]/1e6,a["batches"],a["samples"]))
                nrep+=1
                diff=a["loss"]-ref
                length=a["gnorm"]
                assert gnorm>0 and length>0 and abs(a["cosine"])<=1+1e-13
                # The raw logs retain norms and angles, not each replicate's 76,330-vector.
                l2=math.sqrt(max(0, length**2+gnorm**2-2*gnorm*length*a["cosine"]))
                cos=(length**2+gnorm**2-a["l2"]**2)/(2*gnorm*length)
                vals=(diff,abs(diff),l2,l2/gnorm,cos)
                for key,v in zip(metrics,vals):
                    close(v,a[key],2e-10)
                errors.append(vals)
            avgs=tuple(map(fmean,zip(*errors)))
            for key,v in zip(metrics,avgs):
                close(v,item["summary"][key]["mean"],2e-10)
            values[p,s,m].append((tr if s else "shared",avgs))
        cases+=1
        if cases%22==0:
            print(f"HUB_PROGRESS {cases}/176 Verify {folder}",flush=True)
    assert not expected and cases==176
    if not timed:
        lines=[]
        for p,s in product("PF",SNAPS):
            g=groups[p,s]
            assert len(g)==(16 if s else 8)
            lines.append([p,s,len(g),*map(fmean,zip(*g))])
        check("references",lines)
    for p in "PF":
        lines=[]
        for s,m in product(SNAPS,methods):
            parts=[v for _,v in values[p,s,m]]
            assert len(parts)==(16 if s else 8)
            line=[p,s,m]
            if timed:
                times,counts,points=zip(*lens[p,s,m])
                line += [fmean(times),fmean(counts),fmean(points),(min(points),max(points))]
            else:
                line += [1 if m in ("CF","HC") else 200]
            line.extend(map(fmean,zip(*parts)))
            lines.append(line)
        check(folder+"_"+p,lines)
    for table in ("by_step","by_trajectory_step"):
        items=csvrows(folder+"/"+table+".csv")
        assert len(items)==(12 if table=="by_step" else 22)*len(methods)
        for r in items:
            k=(r["panel"],int(r["step"]),r["method"])
            vecs=[v for tr,v in values[k] if r["trajectory"] in ("both",tr)]
            assert int(r["weights"])==len(vecs)
            for key,v in zip(metrics,map(fmean,zip(*vecs))):
                close(float(r[key]),v,2e-10)
    print("PASS",folder,cases,"cases,",nrep,"estimates or windows,",len(seeds),"distinct streams")


def timing():
    x=data("d3_timing.json")
    old=data("timing_v2.json")
    assert x["meta"]==old["meta"] and x["cpu"]==old["cpu"]==[4]
    assert [x[k] for k in ("warm","width","blocks","draw","init")]==[20,200,5,7,1]
    assert all(r["num_threads"]==1 for r in x["meta"]["pools"])
    assert [old["calibration"][p]["accepted_total_ns"] for p in "PF"]==[2134719361,3359799978]
    assert [old["fixed"][p]["window_ns"] for p in "PF"]==[114652742,285038020]
    assert len(x["cells"])==12 and len(x["order"])==5
    costs,totals=[],[]
    for j,order in enumerate(x["order"]):
        assert order==x["order"][0][j:]+x["order"][0][:j]
    for cell,record in x["cells"].items():
        p,m=("P","SUP") if cell=="SUP" else cell.split("-",1)
        raw=record["raw"]
        assert len(raw)==5
        line=[cell,record["setup_ns"]/1e6]
        for key in ("aux_ns","total_ns"):
            if m=="SUP" and key=="aux_ns":
                assert all(z[key] is None for z in raw)
                line.append(None)
            else:
                block=sorted(r[key] / 200000000 for r in raw)
                line.append((block[2],block[0],block[4]))
        costs.append(line)
        totals.append([cell,sum(z["total_ns"] for z in raw)/1e9,
                       record["setup_ns"]/1e9+block[2]*4,
                       *[fmean(RAW[p,m,d,i][k] for d,i in product(D,I))
                         for k in ("updates_monitored_s","train_curves_s")]])
    check("costs",costs)
    check("totals",totals)
    print("PASS solo timing, rotated 5 x 200 updates per condition and immutable D2 budgets")


def training_budget():
    runs={}
    paths=sorted((RAWDIR/"budget/runs").glob("*.json"))
    if paths:
        manifest=data("budget/manifest.json")
        assert manifest["payload"]["settings"]["timing_sha256"]=="25074470322ae58574959de263a981b2c29eb9c1bd600806319ef4eb83beb752"
        assert sha("timing_v2.json")=="32878e30e6ad2a35471fd20c226d263caa9e1773bc4e3bb7f6a2090dfaa85e3f"
        assert inputs_match(manifest["payload"]["meta"]["hashes"])
        keys=[(p,m,d,i) for d,i,p,m in manifest["payload"]["settings"]["keys"]]
        assert len(keys)==520 and set(keys)==set(RAW)
        cells = [(p,m) for p in "PF" for m in methods(p)]
        for j,(d,i) in enumerate(product(D,I)):
            for k in range(13):
                assert keys[13*j+k]==(*cells[(j+k)%13],d,i)
    for path in paths:
        r=data(path)
        d,i,p,m=r["draw"],r["init"],r["panel"],r["method"]
        assert path.stem==f"d{d:02d}_i{i}_{p}-{m}"==r["key"]
        assert r["fingerprint"]==manifest["fingerprint"] and (p,m,d,i) in RAW
        assert r["budget_ns"]==dict(P=2134719361,F=3359799978)[p]
        assert r["count"]==10000 and re.fullmatch("[a-f0-9]{64}",r["final_sha256"])
        expected_seed = None
        if m=="MC50":
            expected_seed = i + (20 if p=="P" else 120)
        elif m in ("MC64","RQMC64","RQMC64-PCA"):
            expected_seed = [20261215,0,d,i,"PF".index(p),methods(p).index(m)]
        assert r["seed"]==expected_seed, r["key"]
        if r["missing"]:
            assert r["steps"]==0 and r["correct"] is None
        else:
            t=r["accepted_total_ns"]
            assert r["steps"]>0 and t<=r["budget_ns"]<t+r["rejected_step_ns"]
            assert r["setup_ns"]<t and t+r["rejected_step_ns"]<=r["wall_including_backup_ns"]
            assert type(r["correct"]) is int and 0<=r["correct"]<=10000
        runs[p,m,d,i]=r
    if paths:
        assert set(keys[:len(paths)])==set(runs) and len(paths)==len(runs)
        assert not list((RAWDIR/"budget/failures").glob("*.json"))
        status=csvrows("budget/d3_run_status.csv")
        assert len(status)==520
        for key,entry in zip(keys,status,strict=True):
            p,m,d,i=key
            assert (entry["panel"],entry["method"],int(entry["draw"]),int(entry["init"]))==key
            assert entry["key"]==f"d{d:02d}_i{i}_{p}-{m}"
            r=runs.get(key,{})
            assert entry["status"]==("pending" if not r else "missing" if r["missing"] else "complete")
            for field in list(entry)[6:]:
                assert entry[field]==("" if r.get(field) is None else str(r[field])),(key,field)
        print("PASS timed run keys, calibration and cutoff checks. Missing results:",
              sum(bool(r["missing"]) for r in runs.values()))
    if len(runs)<520:
        assert f"Saved {len(runs)}/520" in MD
        print(f"INCOMPLETE {len(runs)}/520 timed runs. All saved cutoffs checked. No comparison.")
        return
    assert set(runs)==set(RAW)
    individuals = csvrows("budget/individuals.csv")
    assert len(individuals)==len(runs)
    seen=set()
    for row in individuals:
        key=(row["panel"],row["method"],int(row["draw"]),int(row["init"]))
        r=runs[key]
        assert key not in seen
        seen.add(key)
        for field in ("correct","count","steps","missing"):
            assert row[field]==("" if r[field] is None else str(r[field])),(key,field)
        close(row["accepted_s"],r["accepted_total_ns"]/1e9)
    print("PASS 520 timed individuals, rotation, seeds and accepted seconds")
    endpoints("budget",runs)
    costs=[]
    cost_rows=csvrows("budget/costs.csv")
    by_group={(r["panel"],r["method"]):r for r in cost_rows}
    assert len(by_group)==len(cost_rows)==13
    for p in "PF":
        for m in methods(p):
            vals=[runs[p,m,d,i] for d,i in product(D,I) if not runs[p,m,d,i]["missing"]]
            rec=by_group[p,m]
            assert int(rec["n"])==len(vals) and int(rec["missing"])==40-len(vals)
            row=[p,m,len(vals)]
            for k,col,unit in (("steps","steps",1),("accepted_total_ns","accepted_total_s",10**9),
                               ("wall_including_backup_ns","wall_including_backup_s",10**9)):
                a=[z[k] for z in vals]
                stats=[sum(a)/(unit*len(a)),min(a)/unit,max(a)/unit] if a else [None]*3
                for label,value in zip(("mean","min","max"),stats):
                    saved=rec[col+"_"+label]
                    if value is None:
                        assert saved==""
                    else:
                        close(saved,value)
                row += stats[:1] if k=="wall_including_backup_ns" else stats
            costs.append(row)
    check("budget_costs",costs)
    print("PASS unrounded timed costs for 13 groups, means and ranges")


def progress_logs():
    for task,planned in (("main",480),("diag",176),("diag_budget",176),("budget",520)):
        log=ROOT/f"d3_{task}.log"
        if not log.exists():
            assert task!="budget" or not (ROOT/"budget/manifest.json").exists()
            continue
        keys=re.findall(rf"^HUB_PROGRESS (\d+)/{planned} (\S+)",log.read_text(),re.M)
        stored={p.stem for p in (RAWDIR/task/"runs").glob("*.json")}
        logged={v for _,v in keys}
        assert len(keys)==len(logged) and logged==stored,task
        if task=="budget":
            order=[r["key"] for r in csvrows("budget/d3_run_status.csv") if r["status"]!="pending"]
            assert [key for _,key in keys]==order
        assert [int(n) for n,k in keys]==list(range(1,len(keys)+1))
        print("PASS HUB_PROGRESS vs JSON",task,len(keys))


if __name__=="__main__":
    manifest=csvrows(ROOT.parent/"large_files.csv")
    assert len(manifest)==1624
    for row in manifest:
        file=RAWDIR/row["path"]
        assert file.stat().st_size==int(row["bytes"]) and sha(file)==row["sha256"],file
    print("PASS all 1624 raw assets. Source and dataset hashes are listed separately.")
    audit_main()
    endpoints("main",RAW)
    print("HUB_PROGRESS 1/5 Integer and endpoint verification",flush=True)
    curves()
    print("HUB_PROGRESS 2/5 Curve verification",flush=True)
    if "references" in TABLES:
        diagnostic("diag")
    print("HUB_PROGRESS 3/5 Fixed-weight verification status",flush=True)
    if "costs" in TABLES:
        timing()
    print("HUB_PROGRESS 4/5 Timing verification status",flush=True)
    if "diag_budget_P" in TABLES:
        diagnostic("diag_budget")
    training_budget()
    progress_logs()
    assert not TABLES,sorted(TABLES)
    print("HUB_PROGRESS 5/5 Markdown verification",flush=True)
    print(f"PASS all {NTABLES} tables, {NROWS} rows, {NCELLS} displayed numbers.")

