"""Reconstruct the accuracy decomposition and fixed-weight diagnostics in Section 6."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS, FACTS = {}, {}
targets = json.loads((ROOT / "checks/limits_targets.json").read_text())

def check(ok, label):
    if not ok: raise ValueError(label)

def frame(rel):
    return pd.read_csv(RESULTS / rel)

def select(f, **kw):
    for k, v in kw.items():
        f = f.loc[f[k] == v]
    assert len(f), kw
    return f


def interval(draw_values):
    x = np.asarray(draw_values, dtype=float)
    assert x.ndim == 1 and len(x) > 1 and np.isfinite(x).all()
    m = x.mean()
    e = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.array([m, m-e, m+e])


def series(f, field, **kw):
    g = select(f, **kw)
    s = g.set_index(['draw', 'seed'])[field].sort_index()
    assert s.index.is_unique
    if field in ('correct', 'test_correct'):
        count = 'test_count' if 'test_count' in g else 'count'
        assert (g[count] == 10000).all() and np.equal(s, np.round(s)).all()
    return s, g


def difference(f, left, right, **kw):
    field = 'correct' if 'correct' in f else 'test_correct'
    a, ga = series(f, field, **(kw | left))
    b, gb = series(f, field, **(kw | right))
    assert a.index.equals(b.index), (kw, left, right)
    return a-b, pd.concat([ga, gb])



def add_metric(key, values, count_delta=None):
    item = {"values": np.asarray(values).tolist()}
    if count_delta is not None:
        item["equivalent"] = bool(values[1] > -.2 and values[2] < .2)
    METRICS[key] = item
    return item

def accuracy(key, f, left, right, **kw):
    delta, _ = difference(f, left, right, **kw)
    add_metric(key, interval(delta.groupby(level="draw").mean()/100), delta)
    return delta

def exact_signflip(delta):
    counts = delta.groupby(level='draw').sum().to_numpy(dtype=np.int64)
    totals = np.array([0], dtype=np.int64)
    for v in counts:
        totals = np.concatenate([totals+v, totals-v])
    return np.count_nonzero(np.abs(totals) >= abs(counts.sum()))/len(totals)


def family(keys, deltas):
    ps = np.array([exact_signflip(deltas[k]) for k in keys])
    order = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(ps[order]*np.arange(len(ps), 0, -1)))
    for i, p in zip(order, adjusted):
        m = METRICS[keys[i]]
        m['p_exact'] = float(ps[i]); m['p_holm'] = float(p)
        _, lo, hi = m['values']
        m['direction'] = bool((lo > 0 or hi < 0) and p < .05)



def fact(key, value, description):
    FACTS[key] = value
    return value

dense = frame('mnist/univ_dense/individuals.csv')
out = frame('mnist/univ_out/individuals.csv')
formula = frame('mnist/univ_formula/individuals.csv')
cnn = frame('bridge/cnn_next/individuals.csv')
bridge = frame('bridge/formula/results.csv')
hist = frame('bridge/formula_more/historical_individuals.csv')
new = frame('bridge/formula_more/new_individuals.csv')
cfg = json.loads((ROOT / 'configs/mnist/univ_out/config.json').read_text())
cells = [(n, law) for n, law in cfg['cells']]
draws, seeds = (cfg['draws'], cfg['seeds'])
contrasts = {'D0': ('F2c', 'noise'), 'D1': ('NB', 'noise'), 'D2': ('F2c', 'F3'), 'D3': ('F3', 'NB'), 'R4': ('F4', 'NB'), 'F4-F3': ('F4', 'F3')}
raw_deltas = {}
for n, law in cells:
    for tag, (left, right) in contrasts.items():
        key = f'{tag}:{law}:{n}'
        raw_deltas[key] = accuracy(key, out, {'method': left}, {'method': right}, n=n, kind=law)
    a, b, c, d = [raw_deltas[f'{tag}:{law}:{n}'] for tag in ('D0', 'D1', 'D2', 'D3')]
    check((a == b + c + d).all(), f'integer identity D0=D1+D3+D2: {law}/{n}, 40 pairs')
    for method in ('F2c', 'F3', 'NB', 'noise', 'plain'):
        g = select(out, n=n, kind=law, method=method)
        old = select(dense, n=n, method=method)
        old = old[old.kind == law]
        assert len(old) == 40, (method, n, law)
        check(g.set_index(['draw', 'seed']).correct.sort_index().equals(old.set_index(['draw', 'seed']).correct.sort_index()), f'archive reuse {method}/{law}/{n}')
for tag in contrasts:
    keys = [f'{tag}:{law}:{n}' for n, law in cells]
    family(keys, raw_deltas)
fact('primary_cells', len(cells), 'unique registered cells and endpoint keys')
fact('primary_draws', len(draws), 'unique draw IDs in all primary endpoint contrasts')
fact('primary_seeds', len(seeds), 'unique initialization IDs in all primary endpoint contrasts')
fact('identity_pairs', sum((len(raw_deltas[f'D0:{law}:{n}']) for n, law in cells)), 'integer identities above')
for tag in ('D1', 'D2', 'D3', 'R4'):
    same = opposite = 0
    for n, law in cells:
        m, d0 = (METRICS[f'{tag}:{law}:{n}'], METRICS[f'D0:{law}:{n}'])
        if m['direction']:
            if m['values'][0] * d0['values'][0] > 0:
                same += 1
            else:
                opposite += 1
    fact(tag + '_same', same, 'unrounded t interval and independently enumerated Holm sign-flip family')
    fact(tag + '_opposite', opposite, 'same rule')
for tag in ('D3', 'R4', 'F4-F3'):
    fact(tag + '_equiv', sum((METRICS[f'{tag}:{law}:{n}']['equivalent'] for n, law in cells)), 'strict containment of unrounded 95% t interval in (-0.2,+0.2) pp')
fact('R4_smaller', sum((abs(METRICS[f'R4:{l}:{n}']['values'][0]) < abs(METRICS[f'D3:{l}:{n}']['values'][0]) for n, l in cells)), 'unrounded absolute means')
new_equiv = [(n, l) for n, l in cells if METRICS[f'R4:{l}:{n}']['equivalent'] and (not METRICS[f'D3:{l}:{n}']['equivalent'])]
check(new_equiv == [(1000, 'B')], 'new equivalence only B/1000')
for law in ('F', 'W', 'B'):
    for n in sorted(formula.n.unique()):
        accuracy(f'original:{law}:{n}', formula, {'panel': 'F2c:' + law}, {'panel': 'noise:' + law}, n=n)
    fact('original_equiv_' + law, sum((METRICS[f'original:{law}:{n}']['equivalent'] for n in sorted(formula.n.unique()))), 'all five original training sizes')
for method, label in [('noise', 'ノイズ50枚'), ('NB', 'ノイズ500枚'), ('F3', '式・段階3'), ('F2c', '式・段階2')]:
    for i, law in enumerate(('F', 'W')):
        accuracy(f'gain:{method}:{law}', out, {'method': method}, {'method': 'plain'}, n=1000, kind=law)
accuracy('gain:F4:F', out, {'method': 'F4'}, {'method': 'plain'}, n=1000, kind='F')
large_cells = sorted(set(zip(select(dense, method='NB100').n, select(dense, method='NB100').kind)))
for n, law in large_cells:
    accuracy(f'large:{law}:{n}', dense, {'method': 'NB100'}, {'method': 'NB'}, n=n, kind=law)
fact('large_cells', len(large_cells), 'unique NB100 cells')
fact('large_equiv', sum((METRICS[f'large:{l}:{n}']['equivalent'] for n, l in large_cells)), 'unrounded intervals')
ablation_settings = [('NumPy', 'MNIST', 1000), ('FC', 'MNIST', 1000), ('FC', 'Fashion-MNIST', 5000), ('FC', 'CIFAR-10', 5000), ('CNN', 'CIFAR-10', 1000), ('CNN', 'CIFAR-10', 5000)]
for group, parts in [('a', ('position', 'spread')), ('b', ('feature', 'head'))]:
    eligible = ablation_settings if group == 'a' else ablation_settings[:4] + ablation_settings[5:]
    for i, (model, dataset, n) in enumerate(eligible):
        for col, part in enumerate(parts):
            if model == 'NumPy':
                arm = {'position': 'pos_only:P', 'spread': 'spread_only:P', 'feature': 'first_only:P', 'head': 'last_only:P'}[part]
                accuracy(f'ablation:{group}{i}:{col}', formula, {'panel': arm}, {'panel': 'plain'}, n=n)
            else:
                arm = ('dense' if model == 'FC' else 'sample') + '-P-' + part
                accuracy(f'ablation:{group}{i}:{col}', bridge, {'arm': arm}, {'arm': 'base'}, model='M1' if model == 'FC' else 'M2', dataset=dataset, n=n)

def count_bridge(f, keys, name):
    signed, equiv = (0, 0)
    for dataset, model, n, law, arm in keys:
        common = dict(dataset=dataset, model=model, n=n)
        k = f'{name}:{dataset}:{model}:{n}:{law}'
        accuracy(k, f, {'arm': arm}, {'arm': law}, **common)
        a, _ = difference(f, {'arm': arm}, {'arm': 'base'}, **common)
        b, _ = difference(f, {'arm': law}, {'arm': 'base'}, **common)
        signed += int(a.sum() * b.sum() > 0)
        equiv += METRICS[k]['equivalent']
    return (signed, equiv)
fc_keys = [(d, 'M1', n, l, 'dense-' + l + '-full') for d in ['MNIST', 'Fashion-MNIST', 'CIFAR-10'] for n in [1000, 5000] for l in ['original', 'P']]
conv_keys = [('CIFAR-10', 'M2', 1000, l, 'conv_closed-' + l + '-full') for l in ['original', 'P']]
sample_keys = [(d, 'M2', n, l, 'sample-' + l + '-full') for d in ['Fashion-MNIST', 'CIFAR-10'] for n in [1000, 5000] for l in ['original', 'P']]
ss, se = count_bridge(bridge, sample_keys, 'sample')
cs, ce = count_bridge(hist, conv_keys, 'closed_cnn')
for name, f in [('new', new), ('pooled', pd.concat([hist[hist.model == 'M1'], new]))]:
    fs, fe = count_bridge(f, fc_keys, name)
    fact(name + '_closed_sign', fs + cs, 'FC ' + name + ' draws plus same two historical CNN conditions')
    fact(name + '_closed_equiv', fe + ce, 'unrounded paired intervals')
fact('sample_sign', ss, 'eight historical sample-moment CNN comparisons')
fact('sample_equiv', se, 'unrounded paired intervals')
check([k for k in METRICS if k.startswith('sample:') and METRICS[k]['equivalent']] == ['sample:Fashion-MNIST:M2:5000:P'], 'sample-moment equivalent cell')
for condition, n, label in [('P', 1000, 'P'), ('P', 5000, 'P'), ('zero_center', 1000, '中心 0'), ('zero_var', 1000, '分散 0')]:
    for i, arm in enumerate(['sample', 'population']):
        accuracy(f'position:{condition}:{n}:{arm}', cnn, {'arm': arm}, {'arm': 'base'}, n=n, condition=condition)
for condition, arm, tag, idx in [('zero_center', 'population', 'center-pop', 0), ('zero_center', 'sample', 'center-sample', 0), ('zero_var', 'population', 'var-pop', 1)]:
    accuracy(tag, cnn, {'condition': condition}, {'condition': 'P'}, n=1000, arm=arm)
for condition in ['P', 'original']:
    for arm, lab in [('legacy', '既存式'), ('top_pair', '最大ずれ層の対補正'), ('all_pair', '全層の対補正')]:
        accuracy(f'retrain:{condition}:{arm}', cnn, {'arm': arm}, {'arm': 'noise'}, n=1000, condition=condition)
accuracy('retrain:all-legacy', cnn, {'arm': 'all_pair'}, {'arm': 'legacy'}, n=1000, condition='P')
check(all((not m['equivalent'] for k, m in METRICS.items() if k.startswith('retrain:') and k != 'retrain:all-legacy')), 'no CNN variant equivalent to noise before rounding')
fixed = frame('bridge/cnn_next/fixed_weights.csv')
layers = frame('bridge/cnn_next/layers.csv')
precision = frame('bridge/cnn_next/precision_layers.csv')
leak = frame('bridge/cnn_next/leakage.csv')
for condition in ['P', 'original']:
    for stage, lab in [('legacy', '既存式'), ('top_pair', '最大ずれ層の対補正'), ('all_pair', '全層の対補正')]:
        f = select(fixed, condition=condition, stage=stage, weights='noise')
        ratio = f.estimated_excess / f.observed_excess
        check(np.allclose(ratio, f.penalty_ratio, rtol=0, atol=1e-14), 'ratio from saved losses ' + condition + stage)
        add_metric(f'ratio:{condition}:{stage}', interval(ratio))
    f = select(fixed, condition=condition, weights='noise')
    a = select(f, stage='all_pair').set_index('draw')
    b = select(f, stage='legacy').set_index('draw')
    add_metric('ratio-change:' + condition, interval(abs(a.penalty_ratio - 1) - abs(b.penalty_ratio - 1)))
    add_metric('cosine-change:' + condition, interval(a.gradient_cosine - b.gradient_cosine))
    for stage in ['top_pair', 'all_pair']:
        g = select(f, stage=stage)
        check(g.gradient_cosine.mean() > b.gradient_cosine.mean(), f'mean cosine increase {condition}/{stage}')
    f = select(fixed, condition=condition, weights='base')
    check(select(f, stage='all_pair').gradient_cosine.mean() < select(f, stage='legacy').gradient_cosine.mean(), 'base-trained weights decrease cosine ' + condition)
ranking = select(layers, path='local_relu', stage='legacy', weights='noise', statistic='covariance', group='diagnostic_pairs')
rank = ranking.groupby('layer').relative_rmse.mean().sort_values(ascending=False).index.tolist()
check(rank == ['relu4', 'relu2', 'relu3', 'relu1'], 'independent layer ranking')
for stage, col in [('legacy', 1), ('pair_rule', 2)]:
    f = select(layers, path='local_relu', stage=stage, weights='noise', condition='P', layer='relu1', statistic='covariance', group='diagnostic_pairs')
    check(np.allclose(f.rmse / f.observed_rms, f.relative_rmse, rtol=0, atol=1e-14), 'local error normalization ' + stage)
    add_metric('local1:' + stage, interval(100 * f.rmse / f.observed_rms))
f = select(precision, path='local_relu', stage='legacy', weights='noise', condition='P', layer='relu4', statistic='covariance', group='diagnostic_pairs', samples=8192000)
add_metric('rare:half', interval(100 * f.split_rmse / f.observed_rms))
for stage, col in [('legacy', 0), ('pair_rule', 1)]:
    g = select(precision, path='local_relu', stage=stage, weights='noise', condition='P', layer='relu4', statistic='covariance', group='diagnostic_pairs', samples=8192000)
    add_metric('rare:' + stage, interval(100 * g.rmse / g.observed_rms))
f = select(leak, n=1000, condition='P', weights='population_e100', batch=3200, estimator='corrected')
add_metric('contamination', interval(100 * f.estimated_leak / f.reference_excess))
logits = frame('mnist/univ_out/logit_decomposition.csv')
sg = logits.raw_ce - logits.matched_gaussian_ce
mg = logits.matched_gaussian_ce - logits.formula_gaussian_ce
check(np.allclose(sg, logits.shape_gap, rtol=0, atol=1e-14), 'all shape gaps recomputed from saved CE')
check(np.allclose(mg, logits.moment_gap, rtol=0, atol=1e-14), 'all moment gaps recomputed from saved CE')
check(np.allclose(sg + mg, logits.raw_ce - logits.formula_gaussian_ce, rtol=0, atol=1e-14), 'all logit gap identities')
logits['shape_abs'] = abs(sg)
logits['moment_abs'] = abs(mg)
f = select(logits, trajectory='F4', phase=100)
main = f[f.n.isin([100, 1000])]
check(set(zip(main.n, main.kind)) == {(n, l) for n, l in cfg['diagnostic_cells']}, 'eight endpoint diagnostic cells')
check(main.groupby(['n', 'kind', 'draw']).size().eq(2).all() and main.draw.nunique() == 12, 'endpoint main draws and seeds')
for field, col, key in [('shape_abs', 0, 'shape'), ('moment_abs', 1, 'moment')]:
    vals = main.groupby('draw')[field].mean()
    add_metric(key, interval(vals))
for n, l in cells:
    g = select(f, n=n, kind=l)
    check(g.draw.nunique() == (12 if n in (100, 1000) else 2), f'logit diagnostic draw count {l}/{n}')
    check(g.groupby('draw').size().eq(2).all(), f'logit seed count {l}/{n}')
    ci = interval((g.shape_abs - g.moment_abs).groupby(g.draw).mean())
    check(ci[1] > 0, f'positive lower endpoint |shape|-|moment| {l}/{n}')
fact('logit_records', len(logits), 'all saved individual diagnostic rows')
grads = frame('mnist/univ_out/gradients.csv')
g = select(grads, samples=200000)
integrated = {}
groupcols = ['n', 'kind', 'draw', 'seed', 'trajectory', 'layer', 'stage']
for k, group in g.groupby(groupcols):
    group = group.sort_values('phase')
    assert group.phase.tolist() == [0, 10, 25, 50, 75, 100]
    x = group.phase.to_numpy() / 100
    y = group.cosine.to_numpy()
    integrated[k] = np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2)
diagcells = sorted(((int(n), l) for n, l in cfg['diagnostic_cells']))
diagd = cfg['diagnostic_draws']
arrs = {}
for before, after in [('F2c', 'F3'), ('F3', 'F4')]:
    for trajectory in ['NB', 'own']:
        for layer in ['first', 'output']:
            X = np.zeros((len(diagd), len(diagcells)))
            Y = X.copy()
            for di, d in enumerate(diagd):
                for ci, (n, l) in enumerate(diagcells):
                    ta, tb = (before, after) if trajectory == 'own' else ('NB', 'NB')
                    X[di, ci] = np.mean([integrated[n, l, d, s, tb, layer, after] - integrated[n, l, d, s, ta, layer, before] for s in seeds])
                    delta, _ = difference(out, {'method': after}, {'method': before}, n=n, kind=l)
                    Y[di, ci] = delta.loc[d].mean() / 100
            arrs[after, trajectory, layer] = (X, Y)
            if trajectory == 'NB':
                add_metric(f'gradient:{after}:{layer}', interval(X.mean(axis=1)))
for trajectory, layer, key, col in [('NB', 'first', 'rank:first', 0), ('NB', 'output', 'rank:output', 1), ('own', 'output', 'rank:own', 2)]:
    X, Y = arrs['F4', trajectory, layer]
    ids = np.random.default_rng(41129).integers(len(diagd), size=(5000, len(diagd)))
    a = stats.rankdata(X[ids].reshape(5000, -1), axis=1)
    b = stats.rankdata(Y[ids].reshape(5000, -1), axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    r = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    value = [stats.spearmanr(X.ravel(), Y.ravel()).statistic, *np.quantile(r, [0.025, 0.975])]
    add_metric(key, value)
fact('rank_points', X.size, 'eight cells by twelve draw identifiers')

for name, expected in targets.items():
    row = METRICS[name]
    for column in ("equivalent", "direction"):
        if column in expected: check(row[column] == expected[column], f"{name} {column}")
    if expected["display"]:
        for value, text in zip(row["values"], expected["display"], strict=True):
            digits = len(text.split(".")[1]) if "." in text else 0
            check(abs(value - float(text.replace("−", "-"))) <= .5 * 10**(-digits) + 3e-12, name)
    if "--values" in sys.argv: print(name, *row["values"])
check(FACTS == {'primary_cells': 13, 'primary_draws': 20, 'primary_seeds': 2, 'identity_pairs': 520, 'D1_same': 0, 'D1_opposite': 3, 'D2_same': 12, 'D2_opposite': 0, 'D3_same': 12, 'D3_opposite': 0, 'R4_same': 12, 'R4_opposite': 0, 'D3_equiv': 4, 'R4_equiv': 5, 'F4-F3_equiv': 13, 'R4_smaller': 7, 'original_equiv_F': 0, 'original_equiv_W': 0, 'original_equiv_B': 1, 'large_cells': 6, 'large_equiv': 5, 'new_closed_sign': 14, 'new_closed_equiv': 4, 'pooled_closed_sign': 13, 'pooled_closed_equiv': 6, 'sample_sign': 6, 'sample_equiv': 1, 'logit_records': 4656, 'rank_points': 96}, "design and decision totals")
print("PASS:", len(targets), "reported comparisons, 520 integer identities, 96 cell-draw rank points", FACTS)
