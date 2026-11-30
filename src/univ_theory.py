"""Frozen MNIST experiment: input and ReLU feature-space Universum models."""
from dataclasses import dataclass
import numpy as np
from scipy import special


PARAMS = ("W1", "b1", "W2", "b2")


def phi(x):
    return np.exp(-0.5 * np.square(x)) / np.sqrt(2 * np.pi)


def bivariate_cdf(a, b, rho):
    """Standard bivariate Gaussian lower CDF, deterministic Owen-T evaluation."""
    a, b, r = np.broadcast_arrays(a, b, np.clip(rho, -1., 1.))
    pa, pb = special.ndtr(a), special.ndtr(b)
    out = np.empty_like(r, dtype=float)
    pos, neg = r >= 1., r <= -1.
    out[pos] = np.minimum(pa[pos], pb[pos])
    out[neg] = np.maximum(0., pa[neg] + pb[neg] - 1.)
    interior = ~(pos | neg)
    zero = interior & ((a == 0) | (b == 0))
    q = np.sqrt((1 - r) * (1 + r))
    # At a zero threshold use the continuous limit rather than divide by zero.
    other = np.where(a[zero] == 0, b[zero], a[zero])
    out[zero] = 0.5 * special.ndtr(other) + special.owens_t(other, r[zero] / q[zero])
    mask = interior & ~zero
    h, k, u, v = a[mask], b[mask], r[mask], q[mask]
    out[mask] = ((pa[mask] + pb[mask]) / 2
                 - special.owens_t(h, (k / h - u) / v)
                 - special.owens_t(k, (h / k - u) / v)
                 - 0.5 * (np.signbit(h) != np.signbit(k)))
    return np.clip(out, np.maximum(0., pa + pb - 1.), np.minimum(pa, pb))


def univariate(mu, sd):
    z = np.divide(mu, sd, out=np.zeros_like(mu), where=sd > 0)
    gate = np.where(sd > 0, special.ndtr(z), mu > 0)
    density = np.where(sd > 0, phi(z), 0.)
    avg = mu * gate + sd * density
    var = np.maximum((mu**2 + sd**2) * gate + mu * sd * density - avg**2, 0.)
    return z, gate, density, avg, var


def cond_gate(t, q):
    val = np.divide(t, q, out=np.zeros_like(t), where=q > 0)
    return np.where(q > 0, special.ndtr(val), np.where(np.abs(t) < 1e-13, 0.5, t > 0))


@dataclass
class ReluMoments:
    mean: np.ndarray
    cov: np.ndarray
    gate: np.ndarray
    sd: np.ndarray
    z: np.ndarray
    density: np.ndarray
    # Price's theorem for the exact stage uses joint gates, E[gate_i a_j],
    # and E[a_j | h_i=0]. These matrices are optional for feature-space fits.
    joint: np.ndarray | None = None
    truncated: np.ndarray | None = None
    boundary: np.ndarray | None = None


def relu_moments(mu, sigma, stage=3, derivatives=False):
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    sd = np.sqrt(np.maximum(sigma.diagonal(), 0.))
    z, gate, density, avg, var = univariate(mu, sd)
    if stage == 1:
        hard = (mu > 0).astype(float)
        return ReluMoments(mu.clip(min=0), sigma * np.outer(hard, hard), hard, sd, z, density)
    if stage == 2:
        c = sigma * np.outer(gate, gate)
        np.fill_diagonal(c, var)
        return ReluMoments(avg, c, gate, sd, z, density)
    if stage != 3:
        raise ValueError(stage)
    i, j = np.triu_indices(len(mu), 1)
    valid = (sd[i] > 0) & (sd[j] > 0)
    i, j = i[valid], j[valid]
    scale = sd[i] * sd[j]
    r = np.clip(sigma[i,j] / scale, -1., 1.)
    q = np.sqrt((1 - r) * (1 + r))
    h, k = z[i], z[j]
    joint = bivariate_cdf(h, k, r)
    ti, tj = h - r*k, k - r*h
    gi, gj = cond_gate(ti, q), cond_gate(tj, q)
    tj_std = np.divide(tj, q, out=np.zeros_like(tj), where=q > 0)
    edge = q * density[i] * phi(tj_std)
    second = ((mu[i]*mu[j] + sigma[i,j]) * joint + mu[i]*sd[j]*density[j]*gi
              + mu[j]*sd[i]*density[i]*gj + scale * edge)
    c = np.diag(var)
    c[i,j] = c[j,i] = second - avg[i]*avg[j]
    result = ReluMoments(avg, c, gate, sd, z, density)
    if derivatives:
        result.joint = np.outer(gate, gate)
        result.joint[i,j] = result.joint[j,i] = joint
        np.fill_diagonal(result.joint, gate)
        trunc = np.outer(gate, avg)
        trunc[i,j] = mu[j]*joint + sd[j]*(density[j]*gi + r*density[i]*gj)
        trunc[j,i] = mu[i]*joint + sd[i]*(density[i]*gj + r*density[j]*gi)
        np.fill_diagonal(trunc, avg)
        result.truncated = trunc
        boundary = np.broadcast_to(avg, c.shape).copy()
        boundary[i,j] = sd[j] * (tj*gj + q*phi(tj_std))
        ti_std = np.divide(ti, q, out=np.zeros_like(ti), where=q > 0)
        boundary[j,i] = sd[i] * (ti*gi + q*phi(ti_std))
        np.fill_diagonal(boundary, 0.)
        result.boundary = boundary
    return result
