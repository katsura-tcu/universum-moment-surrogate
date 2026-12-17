"""Compare R14f §3 with the actual F2c contractions, without modifying src/."""
from itertools import combinations
import sys
from time import perf_counter
import numpy as np
from reference import tiny, matrix, marginal, pair
from common import model, prod, compare, save, metadata, checkrow, verdict


def observe(net, law):
    # Inspect the return frame only. No substitution of production operations.
    vals = {}
    def on_return(frame, event, arg):
        if event == 'return' and frame.f_code is prod.formula.__code__:
            vals.update(frame.f_locals)
    previous = sys.getprofile()
    try:
        sys.setprofile(on_return)
        value = prod.formula(net, law, 'F2c', gradients=False)
    finally:
        sys.setprofile(previous)
    return value, vals


def action(theta, law, direction):
    # For readout (u,-u) the centered first direction is 2*p[1]*u.
    probe = model(dict(theta, W2=np.stack([direction, -direction]), b2=np.zeros(2)))
    _, obs = observe(probe, law)
    return obs['ca_l'][:, 0] / (2 * obs['p'][1])


def production(theta, law):
    net = model(theta)
    loss, obs = observe(net, law)
    p = obs['p']
    H, K = net.W2.shape
    # No dense hidden covariance, output covariance or Hessian is stored in F2c.
    C = np.column_stack([action(theta, law, u) for u in np.eye(H)])
    V = net.W2.T @ np.column_stack([action(theta, law, u) for u in net.W2.T])
    T = np.eye(K) - p[:, None]
    J = T @ np.diag(obs['coeff'][:K]) @ T.T
    return dict(mu=obs['mu'], Sigma=obs['left'].T @ obs['base'], s=obs['sd'],
                g=obs['gate'], a=obs['avg'], var=obs['var'], C=C, z=obs['logits'],
                V=V, p=p, J=J,
                pos=prod.formula(net, law, 'pos_only', gradients=False),
                spr=prod.formula(net, law, 'spread_only', gradients=False),
                loss=loss, CL=obs['ca_l'])


def components(rows, case, key, name, expected, actual, source):
    x, y = np.asarray(expected), np.asarray(actual)
    if x.shape != y.shape:
        raise ValueError((case, name, x.shape, y.shape))
    for idx in np.ndindex(x.shape):
        err, limit, ok = compare(x[idx], y[idx])
        rows.append(dict(id=key, case=case, quantity=name, index=':'.join(map(str, idx)),
                         reference=x[idx], compared=y[idx], source=source,
                         abs_error=err, tolerance=limit, passed=ok))


def zero_slope(theta, m, d, i, j, rho):
    # Realize specified marginal h statistics with a 3x4 identity embedding.
    S = np.diag(np.r_[d*d, 1.])
    S[i,j] = S[j,i] = rho*d[i]*d[j]
    probe = dict(theta, W1=np.eye(3,4), b1=m)
    return action(probe, prod.Gaussian(np.zeros(4), S), np.eye(3)[j])[i]


def integrate(case, theta, ref, actual, rows, pairs):
    m, d = ref['mu'], ref['s']
    moments = np.array([marginal(x, y) for x, y in zip(m, d)])
    for j, name in enumerate(('a', 'var')):
        for source, data in [('matrix', ref), ('F2c', actual)]:
            components(rows, case, 'INT-'+case, name, moments[:,j], data[name], source)
    for i, j in combinations(range(3), 2):
        scale = d[i]*d[j]
        rho = ref['Sigma'][i,j]/scale
        def cov(r):
            return pair(m[i], d[i], m[j], d[j], r, moments[i,0]*moments[j,0])
        h = 1e-4
        plus, minus = cov(h), cov(-h)
        slope_rho = (plus-minus)/(2*h)
        slope = slope_rho/scale
        theory = ref['g'][i]*ref['g'][j]
        f2c = (zero_slope(theta,m,d,i,j,h)-zero_slope(theta,m,d,i,j,-h))/(2*h*scale)
        err, tol, ok = compare(theory, slope, True)
        err2, tol2, ok2 = compare(theory, f2c)
        linear, truth = ref['C'][i,j], cov(rho)
        pairs.append(dict(id='SLOPE-'+case, case=case, i=i, j=j, sd_product=scale,
                          step=h, cov_plus=plus, cov_minus=minus, dC_drho_integral=slope_rho,
                          dC_drho_expected=theory*scale, dC_dSigma_integral=slope,
                          gate_product=theory, dC_dSigma_F2c=f2c, abs_error=err,
                          tolerance=tol, impl_slope_abs_error=err2, impl_tolerance=tol2,
                          passed=ok and ok2, rho=rho, C_F2c=actual['C'][i,j], C_linear=linear,
                          impl_abs_error=abs(actual['C'][i,j]-linear), C_integral=truth,
                          approximation_linear_minus_integral=linear-truth))


def main():
    start = perf_counter()
    theta, c, _, laws = tiny()
    metadata('small_inputs.json', {k:v.tolist() for k,v in {**theta, 'c':c, **laws}.items()})
    rows, pairs, summary = [], [], []
    sources = dict(Sigma='left.T @ base', C='F2c probes', V='F2c probes + W2',
                   J='weighted centering from p,coeff', pos='pos_only', spr='spread_only',
                   CL='ca_l (original readout)', loss='F2c return')
    for case in ('P','F','zero','cusp'):
        th, center, M = theta, c, laws.get(case, np.zeros((4,4)))
        edge = case in ('zero','cusp')
        if edge:
            center = np.zeros(4)
            th = dict(theta, b1=np.array([-.4, .3, 0. if case=='cusp' else .2]))
        ref = matrix(th, center, M)
        actual = production(th, prod.Gaussian(center, M.diagonal() if case=='P' else M))
        # Validate the unaltered readout's actual CL directly, as well as probing C.
        w = th['W2'].T
        ref['CL'] = ref['C'] @ np.column_stack([w-(w@ref['p'])[:,None], np.ones(len(w))])
        key = ('EDGE-' if edge else 'EQ-') + case
        for name, value in ref.items():
            components(rows, case, key, name, value, actual[name], sources.get(name, 'F2c local'))
        if not edge:
            integrate(case, th, ref, actual, rows, pairs)
        for label in ([key] if edge else [key, 'INT-'+case, 'SLOPE-'+case, 'APPROX-'+case]):
            items = [r for r in rows+pairs if r['id']==label]
            error = max((r['abs_error'] for r in items), default=0.)
            result = verdict(all(r['passed'] for r in items))
            rule = 'every component 1e-11 + 1e-10 × maxabs'
            method, purpose = 'matrix calculation of Eqs. (5)–(13) in reference.py', 'compare with CF training code'
            evidence = 'components.csv'
            note = f'max abs={error:.6g}'
            if edge:
                purpose = 'zero variance and gate convention (values only)'
            elif label.startswith('INT'):
                purpose, method = 'marginal means and variances', 'one-dimensional integrals vs matrix calculation and training code'
            elif label.startswith(('SLOPE','APPROX')):
                evidence = 'pairs.csv'
                selected = [r for r in pairs if r['case']==case]
                if label.startswith('SLOPE'):
                    purpose = 'dC/dΣ in Eq. (8) at ρ=0'
                    method = 'central differences of double integrals and CF code vs g_i g_j'
                    rule = 'integral 1e-7+1e-5×maxabs, code 1e-11+1e-10×maxabs'
                    note += f", F2c={max(r['impl_slope_abs_error'] for r in selected):.6g}"
                else:
                    purpose, method = 'approximation error of Eq. (8) at finite correlation', 'linear formula vs double integral'
                    result, rule = 'recorded only', 'no pass rule'
                    note = f"max abs={max(abs(r['approximation_linear_minus_integral']) for r in selected):.6g}"
            summary.append(checkrow(label,purpose,method,'same inputs and weights; NumPy (SciPy for integrals)',
                                    '4→3→2 '+case,4788231,note,rule,result,evidence))
            print(label, result, note)
    save('components.csv', rows)
    save('pairs.csv', pairs)
    save('equation_summary.csv', summary)
    print(f'{len(rows)} components, {len(pairs)} pairs, {perf_counter()-start:.3f}s')
    return int(any(not r['passed'] for r in rows+pairs))


if __name__ == '__main__':
    sys.exit(main())
