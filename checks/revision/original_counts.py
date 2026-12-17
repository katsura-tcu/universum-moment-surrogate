"""Original integer-endpoint audit. No project code or stored group estimates imported."""
import csv, hashlib, json, math, os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from scipy.stats import t

REPO=Path(os.environ["REPRO"]).resolve()
SIZES = (100,300,1000,3000,10000)
DATA = ("MNIST","Fashion-MNIST","CIFAR-10")
LAWS = ("G","M","S","P","F","W","B","PW")
DR = range(7,27)
PILOT, NEW = range(1,7),range(7,25)
SMALL = ("out_only","hid_only","pos_only","spread_only","first_only","last_only")
FILES = dict(form="mnist/univ_formula/individuals",supp="mnist/univ_formula/supplement_individuals",
             dense="mnist/univ_dense/individuals",laws="mnist/univ/results",pix="mnist/pixbase/results",
             pilot="bridge/formula_more/historical_individuals",confirm="bridge/formula_more/new_individuals",
             bridge="bridge/formula/results",factor="mnist/univ_cond/individuals")
sources = {k:"results/"+v+".csv" for k,v in FILES.items()}
sources["pool"] = sources["pilot"]+" | "+sources["confirm"]
def src(*keys):
    return " | ".join(dict.fromkeys(x for key in keys for x in sources[key].split(" | ")))

def issue(kind,key,info):
    issues.append((kind,*key,info))

def register(group,law,n,method,draws=DR,inits=2):
    key = group,law,n,method
    if key in design:
        raise ValueError(key)
    design[key]=set(product(draws,range(1,inits+1)))

def load(group,law,n,method,d,i,row,path):
    key=(group,law,n,method)
    idx=d,i
    if key not in design or idx not in design[key]:
        issue("outside design",key+idx,path)
        return
    if idx in seen[key]:
        issue("duplicate",key+idx,f"{seen[key][idx]} | {path}")
        return
    seen[key][idx]=path
    try:
        value=int(str(row.get("correct",row.get("test_correct"))))
        assert 0<=value<=10000 and int(row.get("count",row.get("test_count")))==10000
        assert "errors" not in row or int(row["errors"])+value==10000
        assert row.get("status","ok")=="ok" and not row.get("missing") and row.get("complete",True)
        assert "acc" not in row or abs(float(row["acc"])*10000-value)<1e-8
    except (ValueError,TypeError,AssertionError):
        issue("integer/denominator/state",key+idx,path)
        return
    values[key][idx]=value
    meta[key][idx]=row

def panel(s):
    m,_,law=s.partition(":")
    return law or "-",m

def read():
    for n in SIZES:
        register("form","-",n,"plain")
        for law in LAWS:
            for m in ("noise","F2c"):
                register("form",law,n,m)
        for law in "GPF":
            register("form",law,n,"F2q")
        if n<=1000:
            for m in SMALL+("stage1",):
                register("form","P",n,m)
        for law in ("E","P","PW","W","F","B","plain"):
            register("laws",law,n,"sample" if law!="plain" else "plain")
        if n in (100,1000):
            register("laws","Pstar",n,"sample")
            for m in ("plain","base"):
                for law in ("-","P","F","G"):
                    register("pix",law,n,m,inits=5)
        if n<=3000:
            for law in ("FWBP" if n==1000 else "FWB"):
                for m in ("noise","F2c","F3","NB","plain"):
                    register("dense",law,n,m)
                if n in (100,1000):
                    register("dense",law,n,"NBq")
                if law=="B" or n==100:
                    register("dense",law,n,"NB100")
    for law in "GF":
        for m in SMALL[:4]:
            register("form",law,1000,m)
    for law in "MS":
        for m in SMALL[2:4]:
            register("supp",law,1000,m)
    for cell in ("N_standardize","N_lr","N_momentum"):
        for m in ("base","position"):
            register("factor/"+cell,"P",1000,m)
    for dataset in DATA:
        for n in (1000,5000):
            for model in ("M1","M2"):
                if model=="M2" and dataset=="MNIST":
                    continue
                for study,draws in (("pilot",PILOT),("confirm",NEW),("bridge",PILOT)):
                    if model=="M2" and study!="bridge" and not (
                            study=="pilot" and dataset=="CIFAR-10" and n==1000):
                        continue
                    group=f"{study}/{model}/{dataset}"
                    register(group,"-",n,"base",draws,3)
                    for l in ("original","P"):
                        register(group,l,n,"noise",draws,3)
                        prefix="dense" if model=="M1" else "conv_closed" if study=="pilot" else "sample"
                        register(group,l,n,prefix+"-full",draws,3)
                        if study=="bridge" and l=="P":
                            for term in ("position","spread","head","feature"):
                                register(group,l,n,prefix+"-"+term,draws,3)
    for name in FILES:
        with (REPO/sources[name]).open() as f:
            for line,row in enumerate(csv.DictReader(f),2):
                g=name
                n,d,i=(int(row[k]) for k in ("n","draw","seed"))
                if g in ("form","supp"):
                    l,m=panel(row["panel"])
                elif g=="dense":
                    l,m=row["kind"],row["method"]
                elif g=="laws":
                    l=row["condition"]
                    m="plain" if l=="plain" else "sample"
                elif g=="pix":
                    m,_,l=row["condition"].partition("-")
                    l=l or "-"
                elif g=="factor":
                    g+="/"+row["cell"]
                    l,m="P",row["arm"]
                    if row["strength"]!="1.0" or (g,l,n,m) not in design:
                        continue
                else:
                    g+="/"+row.get("model","M1")+"/"+row["dataset"]
                    a=row["arm"]
                    if a=="base":
                        l,m="-",a
                    elif a in ("original","P"):
                        l,m=a,"noise"
                    else:
                        bits=a.split("-")
                        l,m=bits[1],"-".join(bits[:1]+bits[2:])
                    if name=="bridge" and (g,l,n,m) not in design:
                        continue  # only M1 and eight M2 sample-moment conditions
                load(g,l,n,m,d,i,row,sources[name]+":"+str(line))
def compare(left,right,*,identical=False,fields=()):
    a,b=values[left],values[right]
    for idx in sorted(set(a)^set(b)):
        issue("missing comparator",left+idx,str(right))
    for idx in a.keys()&b.keys():
        if identical and a[idx]!=b[idx]:
            issue("reused count differs",left+idx,str((right,a[idx],b[idx])))
        for k in fields:
            if meta[left][idx][k]!=meta[right][idx][k]:
                issue("pair settings differ",left+idx,str((right,k)))

def checks():
    for key,ids in design.items():
        g,l,n,m=key
        for idx in sorted(ids-values[key].keys()):
            issue("missing",key+idx,src(g.split("/")[0]))
        if g in ("form","supp"):
            compare(key,("form","-",n,"plain"),fields=("real_steps",))
        elif g=="dense":
            compare(key,(g,l,n,"plain"),fields=("real_steps",))
            if m in ("plain","noise","F2c"):
                compare(key,("form","-" if m=="plain" else l,n,m),identical=True)
        elif g=="laws":
            compare(key,(g,"P",n,"sample"),fields=("real_steps",))
            if l in LAWS:
                compare(key,("form",l,n,"noise"),identical=True)
        elif g=="pix":
            compare(key,(g,"-",n,m),fields=("real_steps",))
        elif g.startswith("factor/"):
            compare(key,(g,l,n,"base"),fields=("draw_sha256","checked_step"))
        else:
            compare(key,(g,"-",n,"base"),fields=("lr","wd"))
            if g.startswith("pilot/") and (g.replace("pilot/","bridge/"),l,n,m) in design:
                compare(key,(g.replace("pilot/","bridge/"),l,n,m),identical=True)
    print("Integer records:",sum(map(len,values.values())),len(design),"groups, issues:",len(issues))
    if issues:
        raise ValueError(issues[:20])
    for (g,l,n,m),arr in list(values.items()):
        if g.startswith("confirm/"):
            pilot=values[g.replace("confirm/","pilot/"),l,n,m]
            assert not (arr.keys()&pilot.keys())
            values[g.replace("confirm/","pool/"),l,n,m]=pilot|arr

def vec(a,b=None):
    """Integer draw totals and # initializations. Alignment by key before summation."""
    left=values[a]
    right=values[b] if b is not None else None
    if not left or (right is not None and left.keys()!=right.keys()):
        raise ValueError((a,b,"unpaired"))
    by=defaultdict(list)
    for (d,i),x in sorted(left.items()):
        by[d].append(x-right[d,i] if right is not None else x)
    k,={len(v) for v in by.values()}
    return [sum(v) for v in by.values()],k

def ci(a,b=None):
    totals,k=vec(a,b)
    nd=len(totals)
    mu=sum(totals)/(100*k*nd)
    half=stdev(totals)*float(t.ppf(.975,nd-1))/(100*k*math.sqrt(nd))
    return mu,mu-half,mu+half

def equiv(x):
    return x[1]>-.2 and x[2]<.2

def flips(pair):
    # Dynamic programming over exact integer totals, including zero draws and ties.
    y,_=vec(*pair)
    cnt={0:1}
    for v in y:
        nxt=Counter()
        for z,w in cnt.items():
            nxt[z+v]+=w
            nxt[z-v]+=w
        cnt=nxt
    assert sum(cnt.values())==2**len(y)
    return sum(w for z,w in cnt.items() if abs(z)>=abs(sum(y)))/2**len(y)

def holm(pairs):
    p={key:flips(ab) for key,ab in pairs.items()}
    peak=0
    adjusted={}
    for j,key in enumerate(sorted(p,key=p.get)):
        peak=min(1,max(peak,p[key]*(len(p)-j)))
        adjusted[key]=peak
    return adjusted

issues=[]
values=defaultdict(dict)
design={}
seen=defaultdict(dict)
meta=defaultdict(dict)
def plain(n,l):
    return ("form","-",n,"plain"),("form",l,n,"noise"),("form",l,n,"F2c")

def torch_keys(study,ds,n,l,model="M1"):
    g=study+"/"+model+"/"+ds
    m="dense" if model=="M1" else "sample" if study=="bridge" else "conv_closed"
    return (g,"-",n,"base"),(g,l,n,"noise"),(g,l,n,m+"-full")

def triple(keys):
    b,a,c=keys
    return ci(a,b),ci(c,b),ci(c,a)

def ab(n,law,m):
    return ("supp" if law in ("M","S") else "form",law,n,m)

def ablation(n,law,m):
    return ci(ab(n,law,m),plain(n,law)[0])

def law_diff(l,r,n):
    return ci(("laws",l,n,"sample"),("laws",r,n,"sample"))

def margin():
    item="supp/tab:equivalence-summary"
    direct={(n,l):plain(n,l)[2:0:-1] for n in SIZES for l in "GMSPF"}
    adjusted=holm(direct)
    families=defaultdict(list)
    condition=[]
    def add(name,cond,keys,log):
        gain1,gain2,gap=triple(keys)
        same=gain1[0]*gain2[0]>0
        totals,k=vec(*keys[2:0:-1])
        sign="/".join("+" if x[0]>0 else "-" if x[0]<0 else "0" for x in (gain1,gain2))
        families[name].append((equiv(gap),same))
        condition.append((name,cond,len(totals),k,gain1[0],gain2[0],*gap,equiv(gap),same,sign,
                          adjusted.get((keys[1][2],keys[1][1]),"") if log=="form" else "",src(log)))
    for n in SIZES:
        for l in LAWS:
            add("plain" if l in "GMSP" else l,f"{n}/{l}",plain(n,l),"form")
    for s in ("pilot","confirm","pool"):
        for ds,n,l in product(DATA,(1000,5000),("original","P")):
            add(s,f"{ds}/{n}/{l}",torch_keys(s,ds,n,l),s)
    for ds,n,l in product(DATA[1:],(1000,5000),("original","P")):
        add("CNNsample",f"{ds}/{n}/{l}",torch_keys("bridge",ds,n,l,"M2"),"bridge")
    for l in ("original","P"):
        add("CNNclosed",l,torch_keys("pilot","CIFAR-10",1000,l,"M2"),"pilot")
    for g in ("confirm","pool"):
        families[g+"+CNN"]=families[g]+families["CNNclosed"]
    for l in ("E","Pstar"):
        for n in (SIZES if l=="E" else (100,1000)):
            x=law_diff(l,"P",n)
            families[l].append((equiv(x),None))
            condition.append((l,n,20,2,"","",*x,equiv(x),"","","",src("laws")))
    for n,l in [(100,x) for x in "FWB"]+[(n,"B") for n in (300,1000,3000)]:
        x=ci(("dense",l,n,"NB100"),("dense",l,n,"NB"))
        families["large"].append((equiv(x),None))
        condition.append(("large",f"{n}/{l}",20,2,"","",*x,equiv(x),"","","",src("dense")))
    return families,condition

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    read()
    checks()
    groups,observed=margin()
    target=Path(__file__).resolve().parents[2]/"results/revision/original_conditions.csv"
    with target.open() as f:
        table=csv.reader(f)
        header=next(table)
        for row,reference in zip(observed,table,strict=True):
            for col,x,s in zip(header,row,reference,strict=True):
                if isinstance(x,float):
                    assert abs(x-float(s))<1e-11,(row[:2],col,x,s)
                else:
                    assert str(x)==s,(row[:2],col,x,s)
    print("PASS",len(observed),"original comparison rows")
    for key,group in groups.items():
        signs=sum(b for _,b in group) if group[0][1] is not None else None
        print(key,"equivalent",sum(a for a,_ in group),"/",len(group),"same sign",signs)
    x,y,z=triple(plain(1000,"P"))
    print("P1000 MC50 and CF gains, paired difference with limits, percent retained",x,y,z,100*y[0]/x[0])
    for method in SMALL+("F2c",):
        for n in SIZES[:3]:
            print("tab:mechanism",method,n,*ablation(n,"P",method))
    for l in "FW":
        for m in ("noise","NB","F2c"):
            print("S10",l,m,*ci(("dense",l,1000,m),("dense",l,1000,"plain")))
