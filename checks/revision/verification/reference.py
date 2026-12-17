"""R14f §3 in column-vector notation. No experiment/reproduction imports."""
from math import erfc, exp, pi, sqrt
import numpy as np
from scipy.integrate import quad


def tiny():
    rng = np.random.default_rng(4788231)
    theta = dict(W1=rng.normal(0, .5, (3, 4)), b1=rng.normal(0, .25, 3),
                 W2=rng.normal(0, .6, (2, 3)), b2=rng.normal(0, .25, 2))
    c = rng.normal(0, .4, 4)
    # A finite centered population defines both input laws with divisor N.
    x = rng.normal(size=(12, 4))
    x -= x.mean(axis=0)
    full = x.T @ x / len(x)
    return theta, c, x, dict(P=np.diag(full.diagonal()), F=full)


def density(u):
    return exp(-.5 * u * u) / sqrt(2 * pi)


def matrix(theta, c, M):
    W1, b1, W2, b2 = (theta[k] for k in ('W1', 'b1', 'W2', 'b2'))
    K, H = W2.shape
    mu = W1 @ c + b1                                      # (5)
    Sigma = W1 @ M @ W1.T
    s = np.sqrt(np.diag(Sigma))
    g, a, var = (np.zeros(H) for _ in range(3))
    for i, (m, d) in enumerate(zip(mu, s)):
        if d == 0:
            g[i], a[i], var[i] = float(m > 0), max(m, 0), 0
            continue
        t = m / d
        g[i] = erfc(-t / sqrt(2)) / 2
        a[i] = m * g[i] + d * density(t)                   # (6)
        var[i] = (m*m+d*d)*g[i] + m*d*density(t) - a[i]**2  # (7)
    C = np.diag(g) @ Sigma @ np.diag(g)                   # (8)
    np.fill_diagonal(C, var)
    z, V = W2 @ a + b2, W2 @ C @ W2.T                    # (9)
    p = np.exp(z - np.max(z))
    p /= p.sum()
    J = np.diag(p) - np.outer(p, p)                       # (10)
    Q = np.eye(H) - np.ones((H, H)) / H
    pos = -np.log(p).mean() - np.log(K) + np.linalg.norm(Q @ a)**2 / H
    spr = np.trace(J @ V) / 2 + np.trace(Q @ C @ Q) / H
    return dict(mu=mu, Sigma=Sigma, s=s, g=g, a=a, var=var, C=C, z=z, V=V,
                p=p, J=J, pos=pos, spr=spr, loss=pos+spr)  # (11)–(13)


def sampled(theta, X):
    """(1)–(3), one fixed sample per row. Also return the ReLU signs."""
    h = theta['W1'] @ X.T + theta['b1'][:, None]
    a = np.maximum(h, 0)
    z = theta['W2'] @ a + theta['b2'][:, None]
    ce = np.logaddexp.reduce(z, axis=0) - z.mean(axis=0)
    return (ce - np.log(len(z)) + a.var(axis=0)).mean(), np.sign(h)


def integral(f, lower):
    return quad(f, lower, np.inf, epsabs=2e-13, epsrel=2e-13, limit=180)[0]


def marginal(m, s):
    # Integrate only over the active half-line, including its Gaussian mass.
    first, second = [integral(lambda u: (m+s*u)**n * density(u), -m/s)
                     for n in (1, 2)]
    return first, second - first**2


def pair(m, s, n, t, rho, mean_product):
    """Integrate over two independent N(0,1) variables; no moment formula."""
    scale = t * sqrt(1 - rho*rho)

    def outer(u):
        shift = n + t*rho*u
        inner = integral(lambda v: (shift + scale*v)*density(v), -shift/scale)
        return (m + s*u) * density(u) * inner

    return integral(outer, -m/s) - mean_product
