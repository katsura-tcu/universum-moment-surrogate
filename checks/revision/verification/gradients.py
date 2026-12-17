"""Directional checks of production F2c and the MC50 update in float64."""
import json
import sys
from time import perf_counter
import numpy as np
from common import (REPRO, checkrow, compare, digest, metadata, mn, model, prod,
                    save, verdict)
from reference import tiny, matrix, sampled

STEPS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def inputs():
    theta, c, x, laws = tiny()
    for key, M in laws.items():
        yield 'tiny', key, theta, prod.Gaussian(c, M.diagonal() if key=='P' else M), x, {}
    ids = mn.split_ids(mn.DEFAULT_ROOT, 7)
    hashes = json.loads((REPRO/'configs/mnist/draw_hashes.json').read_text())
    draw = digest(np.sort(ids[1000]).astype('<i8'))
    val = digest(ids['validation'].astype('<i8'))
    if (draw, val) != (hashes['image_set_sha256']['1000/d7'], hashes['validation_id_sha256']):
        raise ValueError('MNIST split identity mismatch')
    X, labels = prod.training_set(1000, 7)
    net = mn.initialize(1)
    theta = {k:getattr(net,k).T.astype(np.float64) for k in prod.PARAMS}
    dimensions = (theta['W1'].shape, theta['W2'].shape, X.shape)
    if dimensions != ((96,784),(10,96),(1000,784)):
        raise ValueError(dimensions)
    for key in ('P','F'):
        law = prod.gaussian(X, labels, key)
        yield 'MNIST', key, theta, law, X-law.center, dict(
            draw=7, init=1, sorted_ids_sha256=draw, validation_sha256=val,
            images_sha256=digest(X), labels_sha256=digest(labels))


def sample_gradient(theta, X):
    # Use the actual archived step on a disposable copy, with an exact double
    # precision uniform target. No approximation of float32 SGD by differencing.
    net = model(theta)
    K = theta['b2'].size
    mn.regularized_step(net, X, np.full((len(X), K), 1./K), 'both')
    return {k:(theta[k]-getattr(net,k).T)/mn.LR for k in prod.PARAMS}


def evaluate(theta, law, M, X, method):
    if method == 'CF':
        obs = matrix(theta, law.center, M)
        return prod.formula(model(theta),law,'F2c',gradients=False), obs['loss'], obs
    value, signs = sampled(theta, X)
    return value, value, dict(signs=signs)


def spread_paths(theta, base, dg, dJ):
    """Diagnostic only: isolate two terms of the spread derivative at the base."""
    H = len(dg)
    Q = np.eye(H) - np.ones((H,H))/H
    # Gate dependence of (8) only: (7) supplies the diagonal independently.
    dC = base['Sigma'] * (np.outer(dg, base['g']) + np.outer(base['g'], dg))
    np.fill_diagonal(dC, 0.)
    w = theta['W2']
    via_gate = np.trace(Q @ dC @ Q)/H + .5*np.trace(base['J'] @ w @ dC @ w.T)
    via_J = .5*np.trace(dJ @ base['V'])
    return via_gate, via_J


def check_block(test_id, theta, key, v, law, M, X, method, grad, base):
    gtv = float(np.sum(grad[key]*v))
    rows = []
    for h in STEPS:
        endpoints = [evaluate(dict(theta, **{key:theta[key]+sign*h*v}), law, M, X, method)
                     for sign in (1, -1)]
        (up, ru, pu), (down, rd, pd) = endpoints
        fd = (up-down)/(2*h)
        fd_ref = (ru-rd)/(2*h)
        error, tol, ok = compare(gtv, fd, True)
        extra_error, _, extra_ok = compare(gtv, fd_ref, True)
        changes = 0
        gate, curvature, min_sd = '', '', ''
        via_gate, via_J, locations = '', '', ''
        if method=='CF':
            dg = (pu['g']-pd['g'])/(2*h)
            dJ = (pu['J']-pd['J'])/(2*h)
            gate, curvature = np.max(abs(dg)), np.max(abs(dJ))
            via_gate, via_J = spread_paths(theta, base, dg, dJ)
            min_sd = min(float(obj['s'].min()) for obj in (base, pu, pd))
            smooth = min_sd > 0
        else:
            crosses = ((pu['signs']!=pd['signs']) | (pu['signs']==0) |
                       (pd['signs']==0) | (base['signs']==0))
            changes = int(np.count_nonzero(crosses))
            locations = ' '.join(f'{i}:{j}' for i,j in np.argwhere(crosses))
            smooth = changes==0
        rows.append(dict(id=test_id, block=key, h=h, direction_norm=np.linalg.norm(v),
                         g_dot_v=gtv, L_plus=up, L_minus=down, central=fd,
                         abs_error=error, tolerance=tol, sign_crossings_or_zero=changes,
                         min_sd=min_sd, smooth=smooth, within_tolerance=ok, eligible=smooth and ok,
                         ref_central=fd_ref, ref_abs_error=extra_error,
                         ref_within_tolerance=extra_ok, max_abs_gate_derivative=gate,
                         max_abs_J_derivative=curvature, via_gate_eq8=via_gate,
                         via_curvature=via_J, crossing_unit_sample=locations))
    return rows


def adjacent(rows, ref=False):
    choices = []
    for left,right in zip(rows, rows[1:]):
        if not left['smooth'] or not right['smooth']:
            continue
        prefix = 'ref_' if ref else ''
        ok = all(r[prefix+'within_tolerance'] for r in (left,right))
        err = max(r[prefix+'abs_error'] for r in (left,right))
        choices.append((not ok,err,left['h'],right['h']))
    if not choices:
        return 'undecided', '', '', ''
    fail, err, h1, h2 = min(choices)
    return verdict(not fail), h1, h2, err


def main():
    start = perf_counter()
    rows, blocks, summary, details = [], [], [], {}
    for size,key,theta,law,residual,info in inputs():
        rng = np.random.default_rng(4788232)
        directions = {}
        for block, value in theta.items():
            v = rng.normal(size=value.shape)
            directions[block] = v/np.linalg.norm(v)
        rng = np.random.default_rng(4788233)
        if key=='P':
            M = np.diag(law.matrix)
            X = law.center + rng.normal(size=(50,len(M))) * np.sqrt(law.matrix)
        else:
            M = law.matrix
            X = law.center + rng.normal(size=(50,len(residual))) @ (residual / np.sqrt(len(residual)))
        X.setflags(write=False)
        details[size+'-'+key] = dict(**info, c_sha256=digest(law.center),
            M_sha256=digest(M), fixed_mc50_sha256=digest(X), dtype=str(X.dtype),
            theta_sha256={k:digest(a) for k,a in theta.items()},
            directions_sha256={k:digest(a) for k,a in directions.items()})
        for method in ('CF','MC50'):
            test_id = '-'.join(('GRAD',size,key,method))
            if method=='CF':
                loss, grads = prod.formula(model(theta), law, 'F2c')
                grad = dict(zip(prod.PARAMS, [a.T for a in grads], strict=True))
            else:
                grad = sample_gradient(theta, X)
                loss = sampled(theta,X)[0]
            if not all(a.dtype==np.float64 for a in [X, M, *theta.values(), *grad.values()]):
                raise TypeError('float64 required')
            _, ref_loss, base = evaluate(theta,law,M,X,method)
            info_rows = []
            for label,v in directions.items():
                part = check_block(test_id,theta,label,v,law,M,X,method,grad,base)
                rows.extend(part)
                status,h1,h2,err = adjacent(part)
                alt,_,_,alt_err = adjacent(part,ref=True)
                info_rows.append(dict(id=test_id,block=label,loss=loss,reference_loss=ref_loss,
                    best_h1=h1,best_h2=h2,max_abs_in_pair=err,verdict=status,
                    eligible_steps=sum(r['eligible'] for r in part),
                    nonsmooth_steps=sum(not r['smooth'] for r in part),
                    reference_pair_error=alt_err, reference_verdict=alt))
            blocks.extend(info_rows)
            result = ('fail' if any(b['verdict']=='fail' for b in info_rows) else
                      'undecided' if any(b['verdict']=='undecided' for b in info_rows) else 'pass')
            largest = max((b['max_abs_in_pair'] for b in info_rows if b['max_abs_in_pair']!=''), default=float('nan'))
            excluded = sum(b['nonsmooth_steps'] for b in info_rows)
            worst = max((r['abs_error'] for r in rows if r['id']==test_id and r['smooth']),
                        default=float('nan'))
            note = (f'largest difference over smooth steps={worst:.6g}, largest difference in best adjacent pair={largest:.6g}, '
                    f'nonsmooth steps excluded={excluded}/20')
            seed = ('4788231' if size=='tiny' else '1730/2329/init1') + ', v=4788232'
            if method=='MC50':
                seed += ', X=4788233'
            summary.append(checkrow(test_id,'directional derivatives of four blocks '+method,
                'central differences of training code and of separate matrix calculation' if method=='CF' else 'central differences of Eqs. (1)–(3) with 50 fixed samples',
                'CF code values; inputs; weights' if method=='CF' else 'fixed samples and weights; gradient from Model.step update/LR',
                ('4→3→2 ' if size=='tiny' else '784→96→10 MNIST 1000 d7 initial weights ')+key,
                seed,note,'two adjacent smooth steps per block 1e-7+1e-5×maxabs',result,
                'gradient_blocks.csv; gradient_steps.csv; gradient_inputs.json'))
            print(test_id,result,note)
    save('gradient_steps.csv',rows)
    save('gradient_blocks.csv',blocks)
    save('gradient_summary.csv',summary)
    metadata('gradient_inputs.json',details)
    print(f'{len(blocks)} blocks, {len(rows)} comparisons, {perf_counter()-start:.3f}s')
    return int(any(b['verdict']!='pass' or b['reference_verdict']!='pass' for b in blocks))


if __name__=='__main__':
    sys.exit(main())
