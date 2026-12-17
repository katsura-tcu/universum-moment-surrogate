"""Audit the probability-bound clipping from the frozen Owen-T code on the pilot only."""
import d2 as d
from d2 import np, special, theory


def count(model, law, stats):
    mu, cov = d.geometry(model, law)
    sd = np.sqrt(np.maximum(cov.diagonal(), 0.))
    z = theory.univariate(mu, sd)[0]
    i, j = np.triu_indices(len(sd), 1)
    scale = sd[i]*sd[j]
    r = np.divide(cov[i, j], scale, out=np.zeros_like(scale), where=scale > 0)
    keep = (scale > 0) & (abs(r) < 1)
    h, k, r = z[i[keep]], z[j[keep]], r[keep]
    q = np.sqrt((1-r)*(1+r))
    ph, pk = special.ndtr(h), special.ndtr(k)
    zero = (h == 0) | (k == 0)
    raw = np.empty_like(h)
    other = np.where(h[zero] == 0, k[zero], h[zero])
    raw[zero] = .5 * special.ndtr(other) + special.owens_t(other, r[zero]/q[zero])
    ix = ~zero
    a, b, u, v = h[ix], k[ix], r[ix], q[ix]
    raw[ix] = ((ph[ix] + pk[ix])/2 - special.owens_t(a, (b/a-u)/v)
               - special.owens_t(b, (a/b-u)/v) - .5*(np.signbit(a) != np.signbit(b)))
    clipped = np.clip(raw, np.maximum(0., ph+pk-1.), np.minimum(ph, pk))
    delta = abs(raw-clipped)
    stats["cdf_inside"] = stats.get("cdf_inside", 0) + len(r)
    stats["cdf_adjusted"] = stats.get("cdf_adjusted", 0) + int(np.count_nonzero(delta))
    stats["cdf_change_max"] = max(stats.get("cdf_change_max", 0.), float(delta.max(initial=0.)))
    stats["cdf_zero_threshold"] = stats.get("cdf_zero_threshold", 0) + int(zero.sum())
