"""Recompute the registered predictions and cross-setting comparisons in Section 7."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
import sys
import numpy as np
from scipy.stats import t

P = Path(__file__).resolve().parents[1]
R = P / 'results'
FAIL = []
COUNT = Counter()
METRICS = {}
INPUTS = set()


def check(ok, message):
    COUNT['assertions'] += 1
    if not ok:
        FAIL.append(str(message))


def near(a, b, name, tol=2e-11):
    check(np.allclose(a, b, atol=tol, rtol=0), f'{name}: {a} != {b}')


@lru_cache(None)
def rows(file):
    INPUTS.add(file)
    with (R/file).open() as f:
        return list(csv.DictReader(f))


def select(file, **where):
    return [r for r in rows(file) if all(r[k] == str(v) for k, v in where.items())]


def config(file):
    INPUTS.add(file)
    return json.loads((P/'configs'/file).read_text())


def vector(file, where, draws=None, seeds=None):
    found = select(file, **where)
    out = {}
    for r in found:
        k = (int(r['draw']), int(r['seed']))
        check(k not in out, f'duplicate {file} {where} {k}')
        if 'errors' in r:
            value = -int(r['errors'])
        elif 'test_correct' in r:
            value = int(r['test_correct'])
        else:
            # Older bridge CSVs store accuracy fractions, on the same 10,000
            # test images. Recover their integer lattice, not rounded pp.
            a = float(r['acc'])*10000
            value = round(a)
            near(a, value, f'integer accuracy lattice {file} {k}', 1e-8)
        for col in ('count', 'test_count', 'test_n'):
            if col in r:
                check(int(r[col]) == 10000, f'test denominator {file}')
        out[k] = value
    check(bool(out), f'empty {file} {where}')
    if draws is not None:
        check(set(out) == {(d, s) for d in draws for s in seeds},
              f'draw/initialization coverage {file} {where}')
    return out


def subtract(a, b):
    check(a.keys() == b.keys(), 'paired identifiers differ')
    return {k: a[k]-b[k] for k in a}


def pair(file, where, left, right, arm='condition', draws=range(7, 27), seeds=(1, 2)):
    return subtract(vector(file, dict(where, **{arm:left}), draws, seeds),
                    vector(file, dict(where, **{arm:right}), draws, seeds))


def draw_means(v):
    group = defaultdict(list)
    for (d, s), x in v.items():
        group[d].append(x)
    return np.array([np.mean(group[d]) for d in sorted(group)])


def ci(x):
    m = float(np.mean(x))
    h = float(t.ppf(.975, len(x)-1)*np.std(x, ddof=1)/np.sqrt(len(x)))
    return np.array([m, m-h, m+h])


def stat(v):
    return ci(draw_means(v)*.01)


def eq(v):
    _, lo, hi = stat(v)
    return bool(lo > -.2 and hi < .2)


def direction(v):
    _, lo, hi = stat(v)
    return int(lo > 0)-int(hi < 0)


def flip(v):
    group = defaultdict(int)
    for (d, s), x in v.items():
        group[d] += x
    a = np.array([0], dtype=np.int64)
    for x in group.values():
        a = np.concatenate((a+x, a-x))
    return float(np.mean(np.abs(a) >= abs(sum(group.values()))))


def holm(ps):
    ps = np.array(ps)
    ix = np.argsort(ps, kind='stable')
    out = np.zeros(len(ps))
    out[ix] = np.minimum(1, np.maximum.accumulate(ps[ix]*np.arange(len(ps), 0, -1)))
    return out


def record(name, v, raw):
    METRICS[name] = dict(computed=stat(v).tolist(), pairs=len(v), draws=len(draw_means(v)),
                         equivalent=eq(v), direction=direction(v), raw=raw)
    COUNT['recomputed_accuracy_intervals'] += 1
    return v



targets = json.loads((P/'checks/discussion_targets.json').read_text())
def published(name):
    for value, printed in zip(METRICS[name]['computed'], targets[name], strict=True):
        tol = .5 * 10**(-len(printed.split('.')[1])) + 3e-12
        check(abs(value-float(printed)) <= tol, name)
SIZE = (100, 300, 1000, 3000, 10000)
MN = 'mnist/univ/results.csv'

# The full registered MNIST family: intervals, exact sign flips and Holm.
fam = select('mnist/univ/comparisons.csv', endpoint='final', family='A', metric='test_accuracy')
check(len(fam) == 30, 'registered MNIST family size')
vv = []
for row in fam:
    n = int(row['n']); left = row['left']; right = row['right']
    v = pair(MN, dict(n=n), left, right)
    record(f'MN-{n}-{left}-{right}', v, f'{MN}: n={n}, {left}-{right}')
    near(stat(v), [float(row[c]) for c in ('mean', 'lo', 'hi')], 'MN saved interval')
    near(flip(v), float(row['p']), 'MN exact sign flip')
    vv.append(v)
adj = holm([flip(v) for v in vv])
decisions = {}
for row, v, p in zip(fam, vv, adj):
    near(p, float(row['holm']), 'MN Holm')
    decisions[int(row['n']), row['left'], row['right']] = direction(v) if p < .05 else 0
check(sum(eq(v) for row, v in zip(fam, vv) if row['left']=='E') == 5, 'E/P 5/5')
check([decisions[n, 'W', 'F'] for n in SIZE] == [1, 1, -1, -1, 1], 'W/F size-dependent signs')
check([decisions[n, 'B', 'P'] for n in SIZE] == [-1]*5, 'B/P negative 5/5')
check([decisions[n, 'W', 'P'] for n in SIZE] == [-1]*5, 'W/P negative 5/5')
check([decisions[n, 'PW', 'P'] for n in SIZE] == [1, -1, -1, -1, 1], 'PW/P 2 positive, 3 negative')
check({decisions[n, 'B', 'plain'] for n in SIZE} == {-1, 1}, 'B/P is not B/base')
for n in SIZE:
    v = record(f'WPW-{n}', pair(MN, dict(n=n), 'W', 'PW'), f'{MN}: n={n}, W-PW')
    check(stat(v)[0] < 0, 'descriptive W/PW ordering')
for n in (100, 1000):
    v = record(f'Pstar-{n}', pair(MN, dict(n=n), 'Pstar', 'P'), f'{MN}: n={n}, Pstar-P')
    check(eq(v), 'Pstar/P 2/2')

# Registration labels are checked against saved plans, not inferred from results.
cfg = config('mnist/univ/config.json')
for n in SIZE:
    for a, b, prediction in [('E','P','equivalent'), ('W','F','>0'), ('B','P','<0'), ('PW','P','>=0')]:
        check(cfg['predictions'][f'A/{n}/{a}/{b}'] == prediction, 'registered prediction')
    check(not any(k.endswith(f'/{n}/W/PW') for k in cfg['predictions']), 'W/PW remains descriptive')
for n in (100, 1000):
    check(cfg['predictions'][f'D/{n}/Pstar/P'] == 'open', 'Pstar exploratory')

# Supplementary spread family: reproduce all six tests so the Holm denominator stays fixed.
sf = 'mnist/univ_formula/supplement_individuals.csv'
ff = 'mnist/univ_formula/individuals.csv'
def panel(name):
    file = sf if name in ('spread_only:M', 'spread_only:S', 'pos_only:M', 'pos_only:S') else ff
    return vector(file, dict(n=1000, panel=name), range(7, 27), (1, 2))
spr = rows('mnist/univ_formula/supplement_comparisons.csv')
sv = [subtract(panel(r['left']), panel(r['right'])) for r in spr]
sa = holm([flip(v) for v in sv])
for i, (r, v, p) in enumerate(zip(spr, sv, sa)):
    record(f'spread-{i}', v, f'{sf} + {ff}: {r["left"]}-{r["right"]}')
    near(stat(v), [float(r[c]) for c in ('effect_pp','ci_low_pp','ci_high_pp')], 'spread saved interval')
    near(p, float(r['holm_p']), 'spread Holm')
check(direction(sv[0]) == 1 and sa[0] < .05 and eq(sv[1]), 'two spread predictions')
published('spread-0')
published('spread-1')
supp = config('mnist/univ_formula/config.json')['supplement']
check(supp['status']=='additional prospective family after original study', 'follow-up status')
check([x[2] for x in supp['plan']['comparisons']] == ['>0','equivalent']+['open']*4, 'two predictions and four open contrasts')
check(supp['plan']['n']==1000, 'spread training size')

# Older bridge data: all means reconstructed from the per-run accuracy lattice.
def bridge(ds, model, n, arm):
    where = dict(dataset=ds, model=model, n=n)
    if arm in ('base', 'original'):
        file='bridge/main/results.csv';where['condition']='base' if arm=='base' else 'noise-sep'
    else:
        file='bridge/pix/results.csv';where.update(arm=arm, condition='noise-sep', stage='fit')
    return vector(file, where, range(1,7), (1,2,3))


for n in (1000, 5000):
    v = pair('bridge/univ/linear.csv', dict(dataset='CIFAR-10', model='linear', n=n),
             'P','ridge','arm',range(1,7),(0,))
    record(f'ridge-{n}', v, f'bridge/univ/linear.csv: CIFAR-10/{n}/P-ridge')
    published(f'ridge-{n}')
    v = subtract(bridge('CIFAR-10','M2',n,'P'),bridge('CIFAR-10','M2',n,'base'))
    record(f'CNN-P-{n}', v, f'bridge/pix/results.csv P - bridge/main/results.csv base: CIFAR-10/M2/{n}')
    published(f'CNN-P-{n}')
    check(direction(v) < 0, 'negative CNN P interval')
for arm, index in [('F',0),('original',1)]:
    v = subtract(bridge('CIFAR-10','M2',5000,arm),bridge('CIFAR-10','M2',5000,'base'))
    record('CNN-'+arm, v, f'bridge/pix or main results.csv: CIFAR-10/M2/5000/{arm}-base')
    published('CNN-'+arm)
    archived = select('bridge/univ/comparisons.csv', setting='standard', dataset='CIFAR-10', model='M2', n=5000, left=arm, right='base')
    check(len(archived)==1, 'unique bridge contrast')
    near(flip(v), float(archived[0]['raw_p']), 'earlier bridge raw p')
    # A subset of the original family gives a lower bound on the Holm p.
    # That lower bound already fails the direction threshold; the exact
    # full-family displayed value is separately read from the original report.
    family = [subtract(bridge(ds,m,5000,a),bridge(ds,m,5000,'base'))
              for ds in ('CIFAR-10','Fashion-MNIST') for m in ('M1','M2','M3','M4') for a in ('original','P','F')]
    subset_adjusted = holm([flip(x) for x in family])
    ix = [('CIFAR-10',m,a) for m in ('M1','M2','M3','M4') for a in ('original','P','F')].index(('CIFAR-10','M2',arm))
    check(subset_adjusted[ix] >= .05 and float(archived[0]['holm_p']) == 1, 'earlier Holm rule not passed')

agree = 0
for n in (1000, 5000):
    frac = {}
    for ds in ('CIFAR-10','Fashion-MNIST'):
        rr = select('bridge/univ/data_stats.csv', dataset=ds, n=n)
        check(len(rr)==6 and {int(r['draw']) for r in rr}==set(range(1,7)),
              'six complete input-statistic draws')
        frac[ds] = np.mean([float(r['between_fraction']) for r in rr])
    check(frac['Fashion-MNIST'] > frac['CIFAR-10'], 'between-class fraction order')
    for m in ('M1','M2','M3','M4'):
        g={}
        for ds in frac:
            v=subtract(bridge(ds,m,n,'F'),bridge(ds,m,n,'base'))
            record(f'between-{ds}-{m}-{n}',v,f'bridge/pix F - main base: {ds}/{m}/{n}')
            g[ds]=stat(v)[0]
        agree += g['Fashion-MNIST'] < g['CIFAR-10']
check(agree == 1, 'between-class variance prediction 1/8')
bcfg=config('bridge/univ/config.json')
check('Higher between-class trace fraction predicts a more negative F-base gain at matched model/size' in bcfg['predictions'], 'registered variance-fraction hypothesis')

# Main equivalence, with independent recalculation of each cell.
main_eq=0
for n in SIZE:
    for law in 'GMSP':
        v=pair(ff,dict(n=n),'F2c:'+law,'noise:'+law,'panel')
        record(f'F2c-{n}-{law}',v,f'{ff}: n={n}, F2c:{law}-noise:{law}')
        main_eq+=eq(v)
check(main_eq==20,'20/20 MNIST equivalence')
b1eq=[]
for ds in ('MNIST','Fashion-MNIST','CIFAR-10'):
    for n in (1000,5000):
        for law in ('original','P'):
            file='bridge/formula_more/new_individuals.csv'
            w=dict(dataset=ds,model='M1',n=n)
            v=pair(file,w,'dense-'+law+'-full',law,'arm',range(7,25),(1,2,3))
            record(f'B1-{ds}-{n}-{law}',v,f'{file}: {ds}/{n}/dense-{law}-full - {law}')
            if eq(v):b1eq.append((ds,n,law))
            if ds=='CIFAR-10' and n==1000:
                a,lo,hi=stat(v)
                check(direction(v)!=0 and not eq(v) and (lo<-.2<hi or lo<.2<hi), 'CIFAR boundary overlaps')
            if law=='P':
                for arm in (law,'dense-'+law+'-full'):
                    gain=pair(file,w,arm,'base','arm',range(7,25),(1,2,3))
                    record(f'B1-gain-{ds}-{n}-{arm}',gain,f'{file}: {ds}/{n}/{arm}-base')
                    check(np.sign(stat(gain)[0])==(1 if ds=='MNIST' and n==1000 else -1), 'B1 gain sign')
check(b1eq==[(ds,n,'P') for ds in ('MNIST','Fashion-MNIST') for n in (1000,5000)], 'new-draw 4/12 exact scope')

# Registered correlated-noise path and Stage 4: do not replace direction with sign alone.
ocfg=config('mnist/univ_out/config.json')
cells=[tuple(x) for x in ocfg['cells']]
check(len(cells)==13,'13 correlated cells')
dv={}
for n,k in cells:
    for name,l,r in [('D0','F2c','noise'),('D2','F2c','F3'),('D3','F3','NB'),('delta','F4','F3')]:
        file='mnist/univ_out/individuals.csv' if name=='delta' else 'mnist/univ_dense/individuals.csv'
        v=pair(file,dict(n=n,kind=k),l,r,'method')
        record(f'{name}-{n}-{k}',v,f'{file}: {n}/{k}/{l}-{r}');dv[n,k,name]=v
check(sum(eq(dv[n,k,'delta']) for n,k in cells)==13,'Stage 4/3 13/13')
for name in ('D2','D3'):
    adj=holm([flip(dv[n,k,name]) for n,k in cells])
    same=sum(direction(dv[n,k,name])!=0 and p<.05 and
             np.sign(stat(dv[n,k,name])[0])==np.sign(stat(dv[n,k,'D0'])[0])
             for (n,k),p in zip(cells,adj))
    check(same==12,name+' same-direction 12/13')

# Conditional prose: recompute factor decisions and CNN interventions too.
factors=['standardize','lr','momentum','decay','updates','weights','biases','pool','draw_rule','order','real_math','penalty_math','noise_rng']
ps=[]
for f in factors:
    file='mnist/univ_cond/individuals.csv'
    v=pair(file,dict(n=1000,cell='N_'+f,strength='1.0'),'position','base','arm')
    record('factor-'+f,v,f'{file}: N_{f}, n=1000, strength=1, position-base')
    x=draw_means(v)*.01
    ps.append(float(2*t.sf(abs(x.mean()/(x.std(ddof=1)/np.sqrt(len(x)))),len(x)-1)))
adj=np.minimum(1,np.array(ps)*len(factors))
check(len(ps)==13 and adj[0]<.05 and adj[2]<.05 and ps[1]<.05<=adj[1], 'factor correction scope')
cf='bridge/cnn_next/individuals.csv'
for n,law in [(1000,'P'),(5000,'P'),(1000,'zero_center')]:
    v=pair(cf,dict(n=n,condition=law),'population','base','arm',range(1,7),(1,2,3))
    record(f'CNN-position-{n}-{law}',v,f'{cf}: {n}/{law}/population-base')
    check(direction(v)<0,'negative corrected position gain remains')
for law in ('P','original'):
    for arm in ('top_pair','all_pair'):
        v=pair(cf,dict(n=1000,condition=law),arm,'noise','arm',range(1,7),(1,2,3))
        record(f'CNN-pair-{law}-{arm}',v,f'{cf}: {law}/{arm}-noise')
        check(not eq(v), 'corrected CNN not equivalent')
        delta=pair(cf,dict(n=1000,condition=law),arm,'legacy','arm',range(1,7),(1,2,3))
        record(f'CNN-improvement-{law}-{arm}',delta,f'{cf}: {law}/{arm}-legacy')
        check(direction(delta)==0,'CNN accuracy improvement not established')
        file='bridge/cnn_next/fixed_weights.csv'
        before=select(file,n=1000,condition=law,weights='noise',stage='legacy')
        after=select(file,n=1000,condition=law,weights='noise',stage=arm)
        check({(int(r['draw']),int(r['seed'])) for r in before}=={(d,1) for d in range(1,7)}, 'fixed-weight diagnostic scope')
        check({(r['draw'],r['seed']) for r in before}=={(r['draw'],r['seed']) for r in after},'fixed-weight paired identifiers')
        for col in ('penalty_ratio','gradient_cosine'):
            a=np.mean([float(r[col]) for r in after]);b=np.mean([float(r[col]) for r in before])
            check(a>b and (a<1 if col=='penalty_ratio' else True),'fixed-weight improvement')
            COUNT['recomputed_fixed_weight_comparisons']+=1
rank={}
for layer in range(1,5):
    rr=select('bridge/cnn_next/layers.csv',weights='noise',path='local_relu',stage='legacy',layer='relu'+str(layer),statistic='covariance',group='diagnostic_pairs')
    check(len(rr)==12,'both laws and six draws in layer ranking')
    rank[layer]=np.mean([float(r['relative_rmse']) for r in rr])
check(max(rank,key=rank.get)==4,'fourth layer selection')


if FAIL:
    raise SystemExit("\n".join(FAIL))
if "--values" in sys.argv:
    for name, row in METRICS.items(): print(name, *row["computed"])
print("PASS: registered predictions, 1/8 variance orderings, 4/12 new-draw equivalence, CNN layer ranking", dict(COUNT))
