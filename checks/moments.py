"""Check the Section 3 equations on small CPU examples. Run with Python -B."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import integrate, special

import univ_dense as dense
import univ_formula as formula


def phi(t):
    return np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)


def pair_product(mu, sd, t, sigma, i, j):
    scale = sd[i] * sd[j]
    rho = np.clip(sigma[i, j] / scale, -1., 1.)
    q = np.sqrt((1 - rho) * (1 + rho))
    ti, tj = t[i], t[j]
    if q > 0:
        # Conditional-normal integral for Phi_2, independent of the production Owen-T routine.
        joint = integrate.quad(lambda x: phi(x) * special.ndtr((tj - rho*x) / q),
                               -np.inf, ti, epsabs=1e-13, epsrel=1e-13)[0]
        di, dj = (ti - rho*tj) / q, (tj - rho*ti) / q
        pi, pj = special.ndtr(di), special.ndtr(dj)
        edge = scale * q * phi(ti) * phi(dj)
    else:
        gi, gj = special.ndtr(ti), special.ndtr(tj)
        joint = min(gi, gj) if rho > 0 else max(gi + gj - 1, 0.)
        pi, pj = np.heaviside([ti - rho*tj, tj - rho*ti], 0.5)
        edge = 0.
    return ((mu[i]*mu[j] + sigma[i, j])*joint + mu[i]*sd[j]*phi(tj)*pi
            + mu[j]*sd[i]*phi(ti)*pj + edge)


def hidden_moments(mu, sigma, stage):
    sd = np.sqrt(sigma.diagonal())
    t = np.divide(mu, sd, out=np.zeros_like(mu), where=sd > 0)
    gate = np.where(sd > 0, special.ndtr(t), mu > 0)
    avg = mu * gate + sd * phi(t)
    var = (mu**2 + sd**2) * gate + mu * sd * phi(t) - avg**2
    cov = sigma * np.outer(gate, gate)
    np.fill_diagonal(cov, var)
    if stage == 3:
        for i, j in zip(*np.triu_indices(len(mu), 1)):
            if sd[i] * sd[j] > 0:
                product = pair_product(mu, sd, t, sigma, i, j)
                cov[i, j] = cov[j, i] = product - avg[i]*avg[j]
    return avg, cov


def uniform_excess(z):
    return special.logsumexp(z, axis=-1) - z.mean(axis=-1) - np.log(z.shape[-1])


def manuscript(params, center, matrix, stage):
    w1, b1, w2, b2 = params
    avg, cov = hidden_moments(w1 @ center + b1, w1 @ matrix @ w1.T, stage)
    zbar, v = w2 @ avg + b2, w2 @ cov @ w2.T
    p = special.softmax(zbar)
    j = np.diag(p) - np.outer(p, p)
    h = len(avg)
    q = np.eye(h) - np.ones((h, h)) / h
    pos = uniform_excess(zbar) + np.linalg.norm(q @ avg)**2 / h
    spread = np.trace(j @ v) / 2 + np.trace(q @ cov @ q) / h
    return pos + spread


def check_implementation(params, law, matrix, finite_differences):
    w1, b1, w2, b2 = params
    model = dense.mn.Model(w1.T.copy(), b1.copy(), w2.T.copy(), b2.copy())
    mu, sigma = w1 @ law.center + b1, w1 @ matrix @ w1.T
    for stage, kernel in [(2, formula.formula), (3, dense.stage3)]:
        avg, cov = hidden_moments(mu, sigma, stage)
        reference = dense.theory.relu_moments(mu, sigma, stage=stage)
        np.testing.assert_allclose(avg, reference.mean, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(cov, reference.cov, atol=2e-13, rtol=2e-13)
        expected = manuscript(params, law.center, matrix, stage)
        value, gradients = kernel(model, law)
        np.testing.assert_allclose(value, expected, atol=2e-13, rtol=2e-13)
        msg = (f"  stage {stage}: max |dC|={np.max(np.abs(cov-reference.cov)):.3g}, "
               f"|dF|={abs(value-expected):.3g}")
        if finite_differences:
            errors = []
            step = 1e-5
            for param, derivative in zip(params, gradients):
                for ix in np.ndindex(param.shape):
                    saved = param[ix]
                    param[ix] = saved + step
                    plus = manuscript(params, law.center, matrix, stage)
                    param[ix] = saved - step
                    minus = manuscript(params, law.center, matrix, stage)
                    param[ix] = saved
                    errors.append(abs((plus-minus)/(2*step) - derivative.T[ix]))
            np.testing.assert_array_less(max(errors), 5e-8)
            msg += f", max |dgrad|={max(errors):.3g}"
        print(msg)


def check_sampling(params, center, matrix, rng, independent_units):
    w1, b1, w2, b2 = params
    mu, sigma = w1 @ center + b1, w1 @ matrix @ w1.T
    avg, cov = hidden_moments(mu, sigma, 3)
    zbar = w2 @ avg + b2
    p = special.softmax(zbar)
    j = np.diag(p) - np.outer(p, p)
    f2, f3 = [manuscript(params, center, matrix, r) for r in (2, 3)]
    # Independent blocks estimate sampling error for each tested moment and loss.
    blocks, size = 32, 4096
    statistics = []
    for _ in range(blocks):
        x = rng.multivariate_normal(center, matrix, size=size)
        a = np.maximum(x @ w1.T + b1, 0.)
        z = a @ w2.T + b2
        da, dz = a - avg, z - zbar
        hidden = a.var(axis=1)
        taylor = uniform_excess(zbar) + dz @ (p - 1/len(p)) + ((dz @ j)*dz).sum(1)/2
        statistics.append(np.r_[a.mean(0), (da.T @ da / size).ravel(),
                                (taylor + hidden).mean(), (uniform_excess(z) + hidden).mean()])
    mean = np.mean(statistics, axis=0)
    se = np.std(statistics, axis=0, ddof=1) / np.sqrt(blocks)
    target = np.r_[avg, cov.ravel(), f3]
    zscores = np.abs(mean[:-1] - target) / se[:-1]
    np.testing.assert_array_less(np.max(zscores), 6.)
    if independent_units:
        np.testing.assert_allclose(f2, f3, atol=2e-13, rtol=2e-13)
    print(f"  MC n={blocks*size}, max |z| (mean, cov, F3 Taylor loss)={zscores.max():.3f}")
    empirical_cov = mean[len(avg):-2].reshape(cov.shape)
    cov2 = hidden_moments(mu, sigma, 2)[1]
    print(f"  MC max |cov error|: F2c={np.max(np.abs(cov2-empirical_cov)):.6f}, "
          f"F3={np.max(np.abs(cov-empirical_cov)):.6f}")
    print(f"  F2c={f2:.9f}, F3={f3:.9f}, MC Taylor={mean[-2]:.9f} (SE {se[-2]:.3g}), "
          f"MC true loss={mean[-1]:.9f} (SE {se[-1]:.3g})")


def main():
    rng = np.random.default_rng(73031)
    center = rng.normal(scale=.25, size=3)
    b1, b2 = rng.normal(scale=.2, size=3), rng.normal(scale=.1, size=3)
    w2 = rng.normal(scale=.3, size=(3, 3))
    diag = np.array([.6, 1.2, 1.5])
    factor = rng.normal(scale=.4, size=(3, 3))
    dense_cov = factor.T @ factor + np.eye(3)*.3
    for name, w1, matrix, law_matrix in [
        ("diagonal M, independent preactivations", np.diag([.7, -.8, 1.1]), np.diag(diag), diag),
        ("dense M, correlated preactivations", rng.normal(size=(3, 3)), dense_cov, dense_cov),
    ]:
        print(name)
        params = (w1, b1, w2, b2)
        check_implementation(params, formula.Gaussian(center, law_matrix), matrix, True)
        check_sampling(params, center, matrix, rng, independent_units=(law_matrix.ndim == 1))
    print("singular case: perfect positive/negative correlation and constant units")
    w1 = np.array([[1.], [1.], [-1.], [0.], [0.], [0.]])
    params = (w1, np.array([.2, .2, .3, -.4, 0., .4]), rng.normal(size=(3, 6)), b2)
    check_implementation(params, formula.Gaussian(np.zeros(1), np.ones(1)), np.eye(1), False)
    print("PASS")


if __name__ == "__main__":
    main()
