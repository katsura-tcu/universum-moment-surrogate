"""R14f Table S16. Read historical records only. No imports of numsim code."""
import json
from math import hypot, sqrt
import re
import statistics
import sys
from time import perf_counter
from common import HERE, REPRO, read, save, compare, checkrow

NUM = REPRO/'numerical_simulation'
D = NUM/'verify'
TEX = HERE/'s16_display.txt'
CONFIG = json.loads((D/'config.json').read_text())
CASES = {
    'NB_d10': ('fc', 'A_D', 'Loss gap', 'MNIST 1000 F NB d10/i1 endpoint'),
    'grad': ('grad', 'cos_A', 'Gradient cosine', 'MNIST 100 B NB d7/i1 50% all four blocks'),
    'cnn': ('cnn', 'gaussian', 'CNN, Gaussian error', 'CIFAR-10 M2 P/P d1/i1 layer 4 8704 pairs'),
}
SOURCES = {
    'NB_d10': 'exp2_fc_decomp/endpoints.csv',
    'grad': 'exp5_grad/gradients.csv',
    'cnn': 'exp4_cnn/local.csv',
}
FC_SHARED = 'draws; laws and saved weights of univ_out; bridge_formula.relu_moments of the original experiment'
METHODS = {
    'NB_d10': ('separate PyTorch second-order term; direct CE and hidden variance', FC_SHARED),
    'grad': ('direct automatic differentiation; cos(A,D) over all parameters', FC_SHARED),
    'cnn': ('separate pair enumeration; eigendecomposition of preactivations; local resampling',
            'bridge_cnn_next.law_path/load_net (pair_correction for another measure only)'),
}


# The v1.1.0 records store these two labels in Japanese.
STORED_VERDICTS = {'\u4e00\u81f4': 'match', '\u4e0d\u4e00\u81f4': 'mismatch'}


def select(table, **keys):
    return [row for row in table if all(row[k]==str(v) for k,v in keys.items())]


def one(table, **keys):
    rows = select(table, **keys)
    if len(rows)!=1:
        raise ValueError((keys, len(rows)))
    return rows[0]


def verify(a,b):
    if not compare(float(a),float(b))[2]:
        raise ValueError((a,b))


def reference_values():
    """Read the precise reference estimates and their reported SEs at source."""
    loss = one(read(NUM/SOURCES['NB_d10']), n=1000, law='F', draw=10, init=1, phase=100,
               trajectory='NB', N=100000, mc_seed=90817)
    verify(float(loss['A'])-float(loss['D']),loss['A_D'])
    grad = one(read(NUM/SOURCES['grad']), n=100, kind='B', draw=7, model_seed=1,
               phase=50, trajectory='NB', N=1000000, noise_seed=107110,
               component='total', layer='all', pair='AD')
    refs = {
        ('NB_d10','A_D','main'): (100000,90817,float(loss['A_D']),float(loss['A_D_se'])),
        ('grad','cos_A','main'): (1000000,107110,float(grad['cosine']),float(grad['cosine_mc_se'])),
    }
    local = read(NUM/SOURCES['cnn'])
    for group,run,n in [('main','high',1280000),('same_N','primary',128000)]:
        for key,method in [('gaussian','gaussian'),('basic','legacy'),('pair','pair_rule')]:
            row = one(local, run=run, draw=1, law='P', weights='P', n=n, seed=827392,
                      method=method, reset=0, layer=4, metric='selected_pairs_rel',
                      comparison=('gaussian' if key=='gaussian' else 'formula')+'_vs_real')
            refs['cnn',key,group] = (n,827392,float(row['value']),float(row['mc_se']))
    return refs


def prose(refs, tex):
    # The loss estimate in the prose is a different evaluation at the same weights.
    key = dict(n=1000,kind='F',trajectory='NB',phase=100,draw=10,N=1000000,noise_seed=111010)
    endpoint = one(read(NUM/'paper/endpoint_gaps.csv'), **key, method='AD')
    records = select(read(NUM/'exp5_grad/losses.csv'), **key, model_seed=1,component='total')
    loss = one(records,method='AD')
    verify(float(one(records,method='A')['loss'])-float(one(records,method='D')['loss']),loss['loss'])
    for field in ('loss','mc_se'):
        verify(loss[field],endpoint[field])
    text_refs = dict(NB_d10=(1000000,111010,float(loss['loss']),float(loss['mc_se'])),
                     grad=refs['grad','cos_A','main'],cnn=refs['cnn','gaussian','main'])
    patterns = {
        'NB_d10':r'original estimate \\\(([-.\d]+)\\\)',
        'grad':r'original full-gradient cosine at this checkpoint was (\d+\.\d+)',
        'cnn':r'original large-sample estimate was\s*\\\(([\d.]+)\\pm([\d.]+)\\\)'
    }
    rows = []
    for case, (n,seed,value,se) in text_refs.items():
        match = re.search(patterns[case],tex)
        tokens = match.groups()
        ok = all(rounded(x,t) for x,t in zip([value,se],tokens))
        rows.append(dict(case=case,tex_line=1+tex[:match.start()].count('\n'),
                         tex_value=tokens[0],tex_se=tokens[1] if len(tokens)>1 else '',
                         value=value,mc_se=se,N=n,seed=seed,display_match=ok,
                         same_as_report_reference=text_refs[case]==refs[case,CASES[case][1],'main'],
                         source=('exp5_grad/losses.csv + paper/endpoint_gaps.csv'
                                 if case=='NB_d10' else SOURCES[case])))
    return rows


def rounded(number, token):
    return format(number,'.'+str(len(token.split('.')[1]))+'f')==token


def parse_table(tex):
    sub = tex.split(r'\label{tab:sim-seeds}',1)[1].split(r'\end{table}',1)[0]
    if 'Small, seed 90818 & Large, same seed & Large, seed 90819' not in sub:
        raise ValueError('Check TeX column mapping')
    cells = {}
    for case,(task,metric,label,_) in CASES.items():
        line, = [s for s in sub.splitlines() if s.startswith(label+' &')]
        tokens = re.findall(r'\$([-.\d]+)\s*\\pm\s*([\d.]+)\$',line)
        lo,hi = CONFIG[task]['N']
        for (n,seed),pair in zip([(lo,90818),(hi,90818),(hi,90819)],tokens,strict=True):
            cells[case,metric,n,seed] = pair
    return cells


def audit():
    if CONFIG['blocks']!=8 or CONFIG['seeds']!=[90818,90819]:
        raise ValueError('Unexpected design')
    tex = TEX.read_text()
    cells = parse_table(tex)
    refs = reference_values()
    notes = prose(refs,tex)
    measurements = read(D/'measurements.csv')
    blocks = read(D/'blocks.csv')
    comparisons = read(D/'comparisons.csv')
    same = read(D/'cnn_same_n.csv')
    rows = []
    for (case,metric,group),(ref_n,ref_seed,ref,se) in refs.items():
        task = CASES[case][0]
        sizes = CONFIG[task]['N']
        for n in (sizes if group=='main' else sizes[:1]):
            for seed in CONFIG['seeds']:
                key = dict(case=case,metric=metric,task=task,N=n,seed=seed)
                data = one(measurements,**key)
                stored = one(comparisons if group=='main' else same,**key)
                stored['verdict'] = STORED_VERDICTS.get(stored['verdict'],stored['verdict'])
                parts = select(blocks,**key)
                if sorted(int(b['block']) for b in parts)!=list(range(8)):
                    raise ValueError(key)
                values = [float(b['value']) for b in parts]
                estimate = float(data['value'])
                # Non-linear statistics are pooled, NOT means of 8 scalar estimates.
                block_mean = statistics.mean(values)
                block_se = statistics.stdev(values)/sqrt(8)
                if case=='NB_d10':
                    verify(block_mean,estimate)
                    for row in [data,*parts]:
                        lookup = measurements if row is data else blocks
                        cond = {k:v for k,v in key.items() if k!='metric'}
                        if row is not data:
                            cond['block'] = row['block']
                        a,d = [float(one(lookup, metric=m, **cond)['value']) for m in 'AD']
                        verify(a-d, row['value'])
                difference = estimate-ref
                combined = hypot(se,block_se)
                limit = 3*combined+1e-9
                verdict = 'match' if abs(difference)<=limit else 'mismatch'
                expected = dict(published_N=ref_n,published=ref,published_se=se,value=estimate,
                                mc_se=block_se,difference=difference,combined_se=combined)
                ok = all(compare(x,float(stored[k]))[2] for k,x in expected.items())
                ok &= verdict==stored['verdict'] and compare(block_se,float(data['mc_se']))[2]
                tokens = cells.get((case,metric,n,seed)) if group=='main' else None
                display = (rounded(estimate,tokens[0]) and rounded(block_se,tokens[1])) if tokens else ''
                rows.append(dict(**key,group=group,source=SOURCES[case],ref_N=ref_n,
                    ref_seed=ref_seed,ref_value=ref,ref_se=se,value=estimate,block_mean=block_mean,
                    se_from_8_blocks=block_se,stored_se=data['mc_se'],
                    se_abs_error=abs(float(data['mc_se'])-block_se),difference=difference,
                    combined_se=combined,limit=limit,abs_in_combined_se=abs(difference)/combined,
                    original_verdict=stored['verdict'],recomputed_verdict=verdict,record_match=ok,
                    tex_value=tokens[0] if tokens else '',tex_se=tokens[1] if tokens else '',
                    display_match=display))
    if len(rows)!=26 or sum(r['display_match']!='' for r in rows)!=9:
        raise ValueError('Incomplete comparison grid')
    return rows,notes


def main():
    start = perf_counter()
    rows, notes = audit()
    save('s16_records.csv',rows)
    save('s16_prose.csv',notes)
    summary = []
    for case,(task,metric,label,inputs) in CASES.items():
        primary = [r for r in rows if r['case']==case and r['metric']==metric and r['group']=='main']
        printed = [r for r in primary if r['display_match']!='']
        status = (all(r['record_match'] for r in primary) and
                  all(r['display_match'] for r in printed) and one(notes,case=case)['display_match'])
        large = [r for r in primary if r['N']==max(CONFIG[task]['N'])]
        count = sum(r['recomputed_verdict']=='match' for r in large)
        note = (f"displayed cells matched {sum(r['display_match'] for r in printed)}/3, large-sample archived rule {count}/2, "
                f"large-sample maximum {max(r['abs_in_combined_se'] for r in large):.4f} combined SE, "
                f"largest SE recalculation difference {max(r['se_abs_error'] for r in primary):.3g}")
        if case=='cnn':
            note += '. Small sample 90819 vs high missed the archived rule (outside the table)'
        result = 'records match' if status else 'records differ'
        print(case,result,note)
        summary.append(checkrow('S16-'+case,label+' against archived record',*METHODS[case],
            inputs+' N='+str(CONFIG[task]['N']),'90818/90819 (shared prefix within seed)',note,
            'displayed and archived values; archived rule |difference|≤3×hypot(SE)+1e-9',result,
            's16_records.csv; s16_prose.csv'))
    save('s16_summary.csv',summary)
    for r in rows:
        if r['recomputed_verdict']=='mismatch':
            print('historical discrepancy',r['metric'],r['group'],r['N'],r['seed'],r['abs_in_combined_se'])
    print(f"{len(rows)} record checks, {len(notes)} prose checks, {perf_counter()-start:.3f}s")
    return int(any(not r['record_match'] for r in rows) or any(r['Outcome']!='records match' for r in summary))


if __name__=='__main__':
    sys.exit(main())
