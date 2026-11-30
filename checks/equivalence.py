"""Recompute the paired MNIST and bridge comparisons in Section 5 and Appendix B."""
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import csv, json, sys
import numpy as np
from scipy.stats import t

PA=Path(__file__).resolve().parents[1]
RESULTS=PA/'results'
records=json.loads((PA/'checks/equivalence_targets.json').read_text())
counts=Counter()
failures=[]
def require(ok,message):
    counts['assertions']+=1
    if not ok: failures.append(str(message))
def close(a,b,key,tol=2e-11):
    require(np.allclose(a,b,atol=tol,rtol=0),f'{key}: {a} != {b}')
@lru_cache(None)
def rows(name):
    with (RESULTS/name).open() as f: return list(csv.DictReader(f))
def select(name,**where):
    return [r for r in rows(name) if all(r[k]==str(v) for k,v in where.items())]
def vector(spec):
    selected=[r for r in select(spec['file'],**spec['where'])
              if spec['draw_min']<=int(r['draw'])<=spec['draw_max']]
    keys=[(int(r['draw']),int(r['seed'])) for r in selected]
    require(len(keys)==len(set(keys)),f'duplicate pair: {spec}')
    for r in selected:
        for c in ('count','test_count'):
            if c in r: require(int(r[c])==10000,f'nonstandard denominator: {spec}')
    return {key:int(r[spec['col']])*spec['weight'] for key,r in zip(keys,selected)}
def contrast(terms):
    parts=[vector(s) for s in terms]
    require(all(set(p)==set(parts[0]) for p in parts),'pair keys differ')
    return {key:sum(p[key] for p in parts) for key in sorted(parts[0])}
def means(v,scale=.01):
    groups=defaultdict(list)
    for (draw,seed),value in v.items(): groups[draw].append(value)
    return np.array([np.mean(groups[d])*scale for d in sorted(groups)])
def interval(v,scale=.01):
    x=means(v,scale)
    m=float(x.mean())
    h=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return np.array([m,m-h,m+h])
def equivalent(v):
    _,lo,hi=interval(v)
    return bool(lo>-.2 and hi<.2)
def direction(v):
    _,lo,hi=interval(v)
    return int(lo>0)-int(hi<0)
def signflip(v):
    ds=defaultdict(int)
    for (d,s),x in v.items(): ds[d]+=x
    vals=np.array([0],dtype=np.int64)
    for x in ds.values(): vals=np.concatenate((vals+x,vals-x))
    return float(np.mean(np.abs(vals)>=abs(sum(ds.values()))))
def holm(ps):
    ps=np.asarray(ps,float)
    order=np.argsort(ps,kind='stable')
    result=np.zeros(len(ps))
    result[order]=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    return result
def term(name,where,col='errors',weight=-1,draw_min=7,draw_max=26):
    return dict(file=name,where=where,col=col,weight=weight,draw_min=draw_min,draw_max=draw_max)
def pair(name,where,left,right,col='errors',arm='condition',dmin=7,dmax=26):
    sign=-1 if col=='errors' else 1
    return contrast([term(name,dict(where,**{arm:left}),col,sign,dmin,dmax),
                     term(name,dict(where,**{arm:right}),col,-sign,dmin,dmax)])
def add(*vectors):
    require(all(set(v)==set(vectors[0]) for v in vectors),'cross-contrast keys differ')
    return {k:sum(v[k] for v in vectors) for k in vectors[0]}
def negate(v): return {k:-x for k,x in v.items()}
def published_close(values,expected,key):
    for a,s in zip(values,expected):
        # Compare at the source's precision; ties may be displayed differently
        # by the original floating-point reduction. Never re-round manuscript text.
        tol=.5*10**(-len(s.split('.')[1]))+3e-12
        require(abs(a-float(s))<=tol,f'{key}: computed {a:.15g}, published {s}')

vectors={}
for rec in records:
    key=rec['key']
    v=contrast(rec['terms']); vectors[key]=v
    expected={(d,s) for d in range(rec['terms'][0]['draw_min'],rec['terms'][0]['draw_max']+1)
              for s in range(1,rec['seeds']+1)}
    require(set(v)==expected,f'{key}: draw/initialization coverage')
    require(len(means(v))==rec['draws'],key+': number of draws')
    stats=interval(v)
    if "--values" in sys.argv: print(key, *stats)
    published_close(stats[:len(rec['printed'])],rec['printed'],key)
    if 'wins' in rec: require(sum(x>0 for x in v.values())==rec['wins'],key+': wins')
    counts['source_linked_records']+=1
    counts['source_linked_numbers']+=len(rec['printed'])
    counts['intervals' if len(rec['printed'])==3 else 'point_gains']+=1
# Introductory Holm decisions. G: reanalysis families i/v, with their other
# archived exact p-values retained. All four displayed G p-values are recomputed.
for rec in records:
    if not rec['key'].startswith('confirm-') or not rec['key'].endswith('-G'): continue
    h=rec['holm']; fam=select(h['file'],family=h['family'])
    p=signflip(vectors[rec['key']])
    idx=[i for i,r in enumerate(fam) if r['n']==rec['terms'][0]['where']['n'] and
         r['endpoint']=='最終' and r['comparison']==h['comparison']]
    require(len(idx)==1,rec['key']+': unique Holm source')
    i=idx[0]
    close(p,float(fam[i]['signflip_p']),rec['key']+': exact sign flip')
    ps=[float(r['signflip_p']) for r in fam]; ps[i]=p
    adj=holm(ps)[i]
    close(adj,float(fam[i]['holm_p']),rec['key']+': Holm')
    require(adj<.05 and direction(vectors[rec['key']])==1,rec['key']+': Increase')
    counts['holm_target_checks']+=1

ps=[]; pkeys=[]
for n in (100,1000):
    for c in ('orig-hi','orig-lo','orig-mean','pix-full'):
        ps.append(signflip(pair('mnist/why2/results.csv',dict(n=n),c,'plain')))
        pkeys.append((n,c))
adjusted=holm(ps)
for n in (100,1000):
    key=f'confirm-{n}-plain-P'; idx=pkeys.index((n,'pix-full'))
    rec=next(r for r in records if r['key']==key)
    require(f'{adjusted[idx]:.5g}'==rec['holm']['value'],key+': published Holm p')
    require((adjusted[idx]<.05)==(n==1000),key+': Holm decision')
    counts['holm_target_checks']+=1
pix=select('mnist/pixbase/comparisons.csv',endpoint='final',family='A')
adj=holm([signflip(pair('mnist/pixbase/results.csv',dict(n=r['n']),r['left'],r['right'])) for r in pix])
for i,r in enumerate(pix): close(adj[i],float(r['holm']), 'pixel follow-up family A')
for n in (100,1000):
    i=next(i for i,r in enumerate(pix) if r['n']==str(n) and r['left']=='base-P')
    require(adj[i]<.05 and direction(vectors[f'confirm-{n}-tuned-P'])==(-1 if n==100 else 1),'tuned P decision')
    counts['holm_target_checks']+=1
direct=[]; directkeys=[]
for n in (100,1000):
    for l,r in [('orig-hi','orig-lo'),('pix-full','aux'),('hi','pix-full'),('lo','pix-full'),('orig-mean','mean')]:
        direct.append(signflip(pair('mnist/why2/results.csv',dict(n=n),l,r)));directkeys.append((n,l,r))
adj=holm(direct)[directkeys.index((1000,'hi','pix-full'))]
require(f'{adj:.5g}'=='0.058701','leading-subspace restriction Holm p')

# Registered dose family: the degenerate 100-image comparison retains its slot.
dose=[]; dosemaps=[]
for n in (100,1000):
    best='p20-q640' if n==100 else 'p100-q400'
    for l,r in [('p20-q1','none'),(best,'none'),(best,'p20-q1'),('p20-q640',best),('p1-q1','p20-q20')]:
        dose.append(signflip(pair('mnist/dose/results.csv',dict(n=n),l,r)));dosemaps.append((n,l,r))
adj=holm(dose)
for n,l,r in [(100,'p20-q1','none'),(1000,'p20-q1','none'),(1000,'p20-q640','p100-q400')]:
    require(adj[dosemaps.index((n,l,r))]<.05,'dose Holm decision')

# Recompute all 25 tests in the original direct-comparison Holm family.
family = rows("mnist/univ_formula/comparisons.csv")
require(len(family) == 25, "primary family includes five laws and five sizes")
raw = []
for r in family:
    v = pair("mnist/univ_formula/individuals.csv", dict(n=r["n"]), r["left"], r["right"], arm="panel")
    raw.append(signflip(v))
    close(interval(v), [float(r[k]) for k in ("effect_pp", "ci_low_pp", "ci_high_pp")], "formula family")
    require(equivalent(v) == (r["within_margin"] == "True"), "formula equivalence")
close(raw, [float(r["raw_p"]) for r in family], "primary sign flips")
close(holm(raw), [float(r["holm_p"]) for r in family], "primary Holm family")

# Twenty primary cells plus the distinct empirical, pool-fit, and covariance controls.
require(sum(equivalent(vectors[f't4-{n}-{law}']) for n in (100,300,1000,3000,10000) for law in 'GMSP')==20,'20/20 equivalence')
for law,want in [('PW',5),('F',0),('W',0),('B',1)]:
    vs=[pair('mnist/univ_formula/individuals.csv',dict(n=n),'F2c:'+law,'noise:'+law,arm='panel') for n in (100,300,1000,3000,10000)]
    require(sum(map(equivalent,vs))==want,law+': equivalence count')
    counts['supplementary_control_intervals']+=len(vs)
for law,ns,want in [('E',(100,300,1000,3000,10000),5),('Pstar',(100,1000),2)]:
    vs=[pair('mnist/univ/results.csv',dict(n=n),law,'P') for n in ns]
    require(sum(map(equivalent,vs))==want,law+': equivalence count')
    counts['supplementary_control_intervals']+=len(vs)

# Existing replay files are compared as integer records, without rerunning training.
replay=[r for r in rows('mnist/univ_formula/regenerated.csv') if r['version']!='plain']
require(len(replay)==3360,'formula replay count')
orig={(r['n'],r['panel'],r['draw'],r['seed']):int(r['errors']) for r in rows('mnist/univ_formula/individuals.csv')}
for r in replay:
    key=(r['n'],r['version']+':'+r['kind'],r['draw'],r['seed'])
    require(int(r['errors'])==int(r['initial_run_errors'])==orig[key],'formula replay '+str(key))
require(json.loads((PA/'configs/mnist/univ_formula/regeneration.json').read_text())['all_errors_identical'],'original replay summary')
counts['integer_replays']=len(replay)

# B1: regenerate gains and direct differences for all three draw scopes.
b1summary={}
for scope,dmin,dmax in [('old',1,6),('new',7,24),('combined',1,24)]:
    summary=Counter()
    for dataset in ('MNIST','Fashion-MNIST','CIFAR-10'):
        for n in (1000,5000):
            for law in ('original','P'):
                byarm={}
                for arm in ('base',law,'dense-'+law+'-full'):
                    selected=[]
                    for f in ('historical_individuals.csv','new_individuals.csv'):
                        selected += [r for r in select('bridge/formula_more/'+f,dataset=dataset,model='M1',n=n,arm=arm) if dmin<=int(r['draw'])<=dmax]
                    byarm[arm]={(int(r['draw']),int(r['seed'])):int(r['test_correct']) for r in selected}
                    require(len(selected)==len(byarm[arm])==(dmax-dmin+1)*3,'B1 draw coverage')
                noise=add(byarm[law],negate(byarm['base']))
                form=add(byarm['dense-'+law+'-full'],negate(byarm['base']))
                diff=add(form,negate(noise))
                summary['sign']+=np.sign(sum(noise.values()))==np.sign(sum(form.values()))
                eq=equivalent(diff);summary['equivalence']+=eq
                summary['non_eq_direction']+=not eq and direction(diff)!=0
                summary['non_eq_unresolved']+=not eq and direction(diff)==0
                if scope=='new' and law=='P':
                    expected_sign=1 if dataset=='MNIST' and n==1000 else -1
                    require(np.sign(sum(form.values()))==np.sign(sum(noise.values()))==expected_sign,'B1 P gains sign')
                for v,l,r in [(noise,law,'base'),(form,'dense-'+law+'-full','base'),(diff,'dense-'+law+'-full',law)]:
                    counts['b1_scope_intervals']+=1
                    if scope!='old':
                        hit=select('bridge/formula_more/comparisons.csv',scope=scope,dataset=dataset,model='M1',n=n,left=l,right=r)
                        require(len(hit)==1,'B1 archived comparison')
                        close(interval(v),[float(hit[0][k]) for k in ('mean_pp','lower95','upper95')],'B1 saved interval')
    b1summary[scope]=dict(summary)
require(b1summary=={
 'old':{'sign':11,'equivalence':2,'non_eq_direction':0,'non_eq_unresolved':10},
 'new':{'sign':12,'equivalence':4,'non_eq_direction':2,'non_eq_unresolved':6},
 'combined':{'sign':11,'equivalence':6,'non_eq_direction':0,'non_eq_unresolved':6}},'B1 counts '+str(b1summary))

# Supplementary center predictions, with all six family p-values reaggregated.
supp=rows('mnist/univ_formula/individuals.csv')+rows('mnist/univ_formula/supplement_individuals.csv')
def supppanel(panel):
    return {(int(r['draw']),int(r['seed'])):-int(r['errors']) for r in supp if r['n']=='1000' and r['panel']==panel}
spr=rows('mnist/univ_formula/supplement_comparisons.csv')
vs=[add(supppanel(r['left']),negate(supppanel(r['right']))) for r in spr]
adj=holm([signflip(v) for v in vs])
for v,p,r in zip(vs,adj,spr):
    close(interval(v),[float(r[k]) for k in ('effect_pp','ci_low_pp','ci_high_pp')],'spread family interval')
    close(p,float(r['holm_p']),'spread family Holm')
require(direction(vectors['center-M'])==1 and equivalent(vectors['center-S']),'center predictions')
counts['center_family_intervals']=len(vs)

# A2 p-values test gains against zero, not changes in gains.
factors=['standardize','lr','momentum','decay','updates','weights','biases','pool','draw_rule','order','real_math','penalty_math','noise_rng']
ps=[]
for f in factors:
    x=means(vectors['a2-1000-N-'+f])
    ps.append(float(2*t.sf(abs(x.mean()/(x.std(ddof=1)/np.sqrt(len(x)))),len(x)-1)))
adj=np.minimum(1,np.array(ps)*13)
for f,pprint,fmt in [('standardize','0.00000269','.3g'),('momentum','0.000478','.3g'),('lr','0.281','.3g')]:
    require(float(format(adj[factors.index(f)],fmt))==float(pprint),'A2 adjusted '+f)
require(f'{ps[factors.index("lr")]:.4f}'=='0.0216','A2 unadjusted rate p')
counts['bonferroni_tests']=13
require(all(sum(vectors['a2-100-N-'+f].values())<=0 for f in factors),'A2 small NumPy signs')

def a2gain(cell,col='test_correct',strength='1.0'):
    return contrast([term('mnist/univ_cond/individuals.csv',dict(n=1000,cell=cell,arm=a,strength=s),col,w)
                     for a,s,w in [('position',strength,1),('base','1.0',-1)]])
ranks=[]
for f in factors[:-1]:
    vals=[abs(np.mean(means(add(a2gain(side+'_'+f,'val_correct'),negate(a2gain(side,'val_correct'))),.02))) for side in ('N','T')]
    ranks.append((f,max(vals)))
ranked=[x[0] for x in sorted(ranks,key=lambda x:-x[1])]
registration=json.loads((PA/'configs/mnist/univ_cond/followup_registration.json').read_text())
require(ranked==registration['ranked_factors'],'validation-only follow-up ranking')
for f,expected in [('standardize',1),('momentum',-1)]:
    def bias(cell):
        return np.mean([float(r['mean_act_sd']) for r in select('mnist/univ_cond/individuals.csv',n=1000,cell=cell,arm='base',strength='1.0')])
    require(np.sign(bias('N_'+f)-bias('N'))==expected,'mean activation dispersion '+f)
ep=select('mnist/univ_cond/endpoint_pairs.csv',cell='N')
require(len(ep)==200 and all(r['current_correct']==r['historical_correct'] for r in ep),'NumPy endpoint integers')
epgpu=select('mnist/univ_cond/endpoint_investigation_pairs.csv',backend='native_gpu_tf32')
require(len(epgpu)==54 and all(r['test_correct']==r['historical_correct'] for r in epgpu),'original GPU replay integers')
require(interval(vectors['a2-endpoint'])[0]>.200,'PyTorch spread endpoint tolerance violation')
counts['endpoint_integer_checks']=len(ep)+len(epgpu)

if failures:
    print('\n'.join('FAIL: '+x for x in failures))
    print(f'FAIL: {len(failures)} mismatches; {dict(counts)}')
    sys.exit(1)
print('PASS: Section 5 and Appendix B; no numerical mismatches.')
print(json.dumps(dict(counts),ensure_ascii=False,sort_keys=True))
print('B1 scopes:',b1summary)
print('A2 Bonferroni:',{f:float(adj[factors.index(f)]) for f in ('standardize','momentum','lr')})
