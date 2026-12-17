"""Build D3 tables after summarize.py and diag_tables.py. Never pool an incomplete run."""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from summarize import interval

import os
ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("REVISION_RAW",ROOT)).resolve()
if not __debug__:
    raise RuntimeError("Run without -O")
METHODS = ("SUP", "MC50", "CF", "HC", "MC64", "RQMC64", "RQMC64-PCA")
SAMPLERS = ("MC50", "MC64", "RQMC64")
SNAPS = (0, 400, 1000, 2000, 3000, 4000)
METRICS = ("signed", "absolute", "l2", "relative", "cosine")
DOC = []


def get(path):
    return json.loads(((RAW if "/runs/" in str(path) else ROOT) / path).read_text())


def budget_status():
    """List scheduled keys and recorded costs without estimating a partial contrast."""
    if not (ROOT/"budget/manifest.json").exists():
        return
    data = []
    for d,i,p,m in get("budget/manifest.json")["payload"]["settings"]["keys"]:
        key = f"d{d:02d}_i{i}_{p}-{m}"
        src = RAW/"budget/runs"/(key+".json")
        r = get(src) if src.exists() else {}
        status = "pending" if not r else "missing" if r["missing"] else "complete"
        record = dict(key=key,draw=d,init=i,panel=p,method=m,status=status)
        for field in ("steps","budget_ns","setup_ns","accepted_total_ns","rejected_step_ns",
                      "wall_including_backup_ns","correct","count","missing"):
            record[field] = r.get(field)
        data.append(record)
    assert len(data)==520
    save("budget/d3_run_status.csv",data)


def rows(path):
    with (ROOT / path).open() as fp:
        return list(csv.DictReader(fp))


def save(path, records):
    fp = io.StringIO(newline="")
    w = csv.DictWriter(fp, list(records[0]))
    w.writeheader()
    w.writerows(records)
    dest = ROOT / path
    payload = fp.getvalue().encode()
    if not dest.exists() or dest.read_bytes() != payload:
        dest.write_bytes(payload)


def say(s):
    DOC.append(s.strip()+"\n")


def table(key, labels, entries):
    body = [f"<!-- table {key} -->", "|"+labels+"|", "|"+"---|"*(labels.count("|")+1)]
    assert entries
    for row in entries:
        assert len(row)==labels.count("|")+1, (key, row)
        body.append("|"+"|".join(str(v) for v in row)+"|")
    say("\n".join(body))


def f(x, p=5, signed=False):
    if x in (None, ""):
        return "—"
    return format(float(x), ("+" if signed else "")+f".{p}f")


def triplet(r, signed=True):
    return [f(r[key],signed=signed) for key in ("mean","lower","upper")]


def legacy():
    meta = get("main/manifest.json")["payload"]["meta"]
    src = next(p for p in meta["hashes"] if p.endswith("/individuals.csv"))
    if src.startswith("REPO/"):
        src=Path(os.environ["REPRO"])/src[5:]
    aliases = {"plain":"SUP","noise":"MC50","F2c":"CF"}
    unique = {}
    n = 0
    for r in rows(src):
        k = r["kind"]
        if not (r["n"]=="1000" and k in ("P","F") and r["method"] in aliases
                and 7<=int(r["draw"])<=26 and r["seed"] in ("1","2")):
            continue
        assert r["real_steps"]=="4000" and r["count"]=="10000"
        tag = aliases[r["method"]]
        name = f'd{int(r["draw"]):02d}_i{r["seed"]}_'+("SUP" if tag=="SUP" else k+"-"+tag)
        new = get("main/runs/"+name+".json")
        a, b = new["correct"], int(r["correct"])
        record = dict(name=name,draw=new["draw"],init=new["init"],cell=new["cell"],
                      correct=a,old=b,difference=a-b)
        if name in unique:
            assert tag=="SUP" and unique[name]==record
        unique[name] = record
        n+=1
    checks = [unique[key] for key in sorted(unique)]
    save("main/old_check.csv", checks)
    bad = [v for v in checks if v["difference"]]
    assert n==240 and len(checks)==200 and not bad, bad
    print("HUB_PROGRESS 200/200 Legacy endpoint counts matched", flush=True)


def endpoints(folder):
    budget = folder=="budget"
    acc = rows(folder+"/accuracy.csv")
    data = rows(folder+"/individuals.csv")
    cts = rows(folder+"/contrasts.csv")
    assert len(data)==520 and len(acc)==13 and len(cts)==6
    vals = {(r["panel"],r["method"],int(r["draw"]),int(r["init"])):
            (int(r["correct"]) if r["correct"]!="" else None) for r in data}
    assert len(vals)==520
    gains, pairs, supp, stats = [], [], [], {}
    for panel in "PF":
        methods = METHODS if panel=="F" else METHODS[:-1]
        comparisons = [(m,"SUP") for m in methods]
        if not budget:
            comparisons.append(("HC","MC50"))
        for left, right in comparisons:
            by_draw = []
            for d in range(7,27):
                counts = [[vals[panel,m,d,i] for m in (left,right)] for i in (1,2)]
                ok = all(None not in pair for pair in counts)
                delta = sum(a-b for a,b in counts)*100/20000 if ok else None
                if ok:
                    by_draw.append(delta)
                pairs.append(dict(panel=panel,left=left,right=right,draw=d,pp=delta))
            rec = dict(panel=panel,left=left,right=right,missing=20-len(by_draw),**interval(by_draw))
            (gains if right=="SUP" else supp).append(rec)
            stats[panel,left,right] = rec
    pair_file = "gain_draws" if budget else "gain_draws_and_supplement"
    save(f"{folder}/{pair_file}.csv",pairs)
    save(folder+"/gains.csv",gains)
    if supp:
        save(folder+"/supplement.csv",supp)
    header = "Law|Method|n|Accuracy %|Lower|Upper|n vs SUP|Gain pp|Lower|Upper"
    ordinary, pca = [], []
    for r in acc:
        p,m = r["panel"], r["method"]
        g = stats[p,m,"SUP"]
        line = [p,m,r["n"],*triplet(r,False),g["n"],*triplet(g)]
        (pca if m.endswith("PCA") else ordinary).append(line)
    table(folder+"_accuracy",header,ordinary)
    if budget:
        fixed = {(r["panel"],r["left"],r["right"]):r for r in rows("main/contrasts.csv")}
    lines = []
    for r in cts:
        p,a,b = r["panel"],r["left"],r["right"]
        stats[p,a,b] = r
        legacy_pair = not budget and (a,b)==("CF","MC50")
        assert bool(r["inside_open_02"]) == legacy_pair
        label = {"True":"yes","False":"no","":"—"}[r["inside_open_02"]]
        line = [p,a+"−"+b,r["n"],*triplet(r),"original" if legacy_pair else "exploratory"]
        lines.append(line + (triplet(fixed[p,a,b]) if budget else [label]))
    columns = ("Equal time difference pp|Lower|Upper|Status|4,000 step difference pp|Lower|Upper" if budget
               else "Difference pp|Lower|Upper|Status|Inside margin")
    table(folder+"_contrasts","Law|Contrast|n|"+columns,lines)
    if not budget:
        table(folder+"_extra","Law|Contrast|n|Difference pp|Lower|Upper",
              [[r["panel"],"HC−MC50",r["n"],*triplet(r)] for r in supp])
    table(folder+"_pca",header,pca)
    if budget:
        costs, display = [], []
        for r in acc:
            p,m = r["panel"],r["method"]
            recs = [get(f'budget/runs/d{d:02d}_i{i}_{p}-{m}.json') for d in range(7,27) for i in (1,2)]
            valid = [v for v in recs if not v["missing"]]
            t = dict(panel=p,method=m,n=len(valid),missing=len(recs)-len(valid))
            for key, column, scale in (("steps","steps",1),("accepted_total_ns","accepted_total_s",1e9),
                                       ("wall_including_backup_ns","wall_including_backup_s",1e9)):
                values = [v[key]/scale for v in valid]
                for name,fn in [("mean",fmean),("min",min),("max",max)]:
                    t[column+"_"+name]=fn(values) if values else None
            costs.append(t)
            display.append([p,m,t["n"],f(t["steps_mean"],3),f(t["steps_min"],0),f(t["steps_max"],0),
                            *[f(t["accepted_total_s_"+s],6) for s in ("mean","min","max")],
                            f(t["wall_including_backup_s_mean"],6)])
        save("budget/costs.csv", costs)
        table("budget_costs","Law|Method|Runs|Mean steps|Min|Max|Mean accepted s|Min|Max|Mean s with backup",display)
    return stats




def diagnostics(budget=False):
    folder = "diag_budget" if budget else "diag"
    methods = SAMPLERS if budget else ("CF","HC",*SAMPLERS)
    items = rows(folder+"/diagnostics.csv")
    assert len(items)==176*len(methods)
    timed = {}
    if budget:
        for name in sorted((RAW/folder/"runs").glob("*.json")):
            raw = get(name)
            d,i,k,tr,step = raw["case"]
            for m,info in raw["methods"].items():
                timed[str(d),str(i),k,tr if step else "shared",str(step),m] = info["raw"]

    def aggregate(k,step,tr,m,part):
        assert len(part)==(16 if step and tr=="both" else 8)
        reps = 5 if budget else 200 if m in SAMPLERS else 1
        assert all(int(r["attempts"])==reps and int(r["ref_n"])==1000000
                   and int(r["ref_blocks"])==1000 for r in part)
        out = dict(panel=k,step=step,trajectory=tr,method=m,weights=len(part),attempts_per_weight=reps,
                   missing=sum(int(r["missing"]) for r in part),ref_n=1000000,ref_blocks=1000)
        for field in ("ref_loss","ref_loss_se","ref_gnorm","ref_g_se_l2"):
            out[field] = fmean(float(r[field]) for r in part)
        for metric in METRICS:
            v = [float(r[metric+"_mean"]) for r in part if r[metric+"_mean"]]
            out[metric] = fmean(v) if v else None
            out[metric+"_n"] = sum(int(r[metric+"_n"]) for r in part)
        if budget:
            raw = [z for r in part for z in timed[tuple(r[x] for x in
                   ("draw","init","panel","trajectory","step","method"))] if not z["missing"]]
            out.update(samples_min=min(z["samples"] for z in raw),samples_max=max(z["samples"] for z in raw),
                       samples_mean=fmean(z["samples"] for z in raw),batches_mean=fmean(z["batches"] for z in raw),
                       accepted_mean_ms=fmean(z["accepted_ns"] for z in raw)/1e6)
        return out

    combined, separate = [], []
    for p in "PF":
        for step in SNAPS:
            for method in methods:
                selected = [r for r in items if (r["panel"],int(r["step"]),r["method"])==(p,step,method)]
                combined.append(aggregate(p,step,"both" if step else "shared",method,selected))
                for path in (["MC50","CF"] if step else ["shared"]):
                    separate.append(aggregate(p,step,path,method,[r for r in selected if r["trajectory"]==path]))
    save(folder+"/by_step.csv",combined)
    save(folder+"/by_trajectory_step.csv",separate)
    if not budget:
        table("references","Law|Step|Weight sets|Reference loss nat|Loss SE|Reference gradient L2|L2 of SE",
              [[r["panel"],r["step"],r["weights"],*[f(r[k],8) for k in
                   ("ref_loss","ref_loss_se","ref_gnorm","ref_g_se_l2")]] for r in combined if r["method"]=="CF"])
    for p in "PF":
        records = []
        for r in combined:
            if r["panel"]!=p:
                continue
            line = [p,r["step"],r["method"]]
            if budget:
                line.extend([f(r["accepted_mean_ms"],3),f(r["batches_mean"],2),f(r["samples_mean"],1),
                             f'[{r["samples_min"]}, {r["samples_max"]}]'])
            else:
                line.append(r["attempts_per_weight"])
            line.extend(f(r[k],7,k=="signed") for k in METRICS)
            records.append(line)
        columns = "Window ms|Batches|Inputs|Range" if budget else "Repeats"
        table(folder+"_"+p,"Law|Step|Method|"+columns+"|Δ nat|Absolute difference nat|Difference L2|Relative L2|cos",records)
    return {(r["panel"],r["step"],r["method"]):r for r in combined}


def timing():
    data = get("d3_timing.json")
    assert len(data["cpu"])==1 and data["complete"] and (data["width"],data["blocks"],data["warm"])==(200,5,20)
    meta = data["meta"]
    assert all(pool["num_threads"]==1 for pool in meta["pools"])
    costs, lines, totals = [], [], []
    groups = defaultdict(list)
    for src in sorted((RAW/"main/runs").glob("*.json")):
        r = get(src)
        groups[r["cell"]].append(r)
    for cell,item in data["cells"].items():
        t = dict(cell=cell,setup_ms=item["setup_ns"]/1e6)
        line = [cell,f(t["setup_ms"],4)]
        for field in ["aux","total"]:
            val = item[field]
            for name in ["median_ms","min_ms","max_ms"]:
                t[field+"_"+name] = val[name] if val else None
            line.append(f(val["median_ms"],4)+" ["+f(val["min_ms"],4)+", "+f(val["max_ms"],4)+"]" if val else "—")
        t["measured_1000_s"] = sum(b["total_ns"] for b in item["raw"])/1e9
        t["estimated_4000_s"] = (t["setup_ms"] + 4000*t["total_median_ms"])/1000
        assert len(groups[cell])==40
        for quantity in ["updates_monitored_s","train_curves_s"]:
            t[quantity] = fmean(r[quantity] for r in groups[cell])
        costs.append(t)
        lines.append(line)
        totals.append([cell,*[f(t[name],5) for name in
                              ("measured_1000_s","estimated_4000_s","updates_monitored_s","train_curves_s")]])
    table("costs","Method|Setup ms|Auxiliary ms per step|Total ms per step",lines)
    table("totals","Method|Single run 1,000 steps measured s|Single run 4,000 steps scaled s|Parallel 4,000 steps s|Parallel with curves s",totals)
    save("main/costs.csv",costs)
    return {r["cell"]:r for r in costs}


if __name__=="__main__":
    legacy()
    endpoints("main")
    diagnostics(False)
    timing()
    budget_status()
    endpoints("budget")
    diagnostics(True)
    assert len(DOC)==15
    (ROOT/"d3_results.md").write_text("# Numerical results\n\n"+"\n".join(DOC))
    print("Generated 15 tables")
