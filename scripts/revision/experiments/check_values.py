"""Value and sampler checks. Uses one draw and the D1 midpoint only."""
import d2 as d
from d2 import np, f, mn, theory
from scipy.integrate import quad

TOL = 1e-12
B = 1000


def check_matrix(mu, sigma):
    hc = theory.relu_moments(mu, sigma, 3, True)
    cf = theory.relu_moments(mu, sigma, 2)
    diag = theory.univariate(mu, np.sqrt(np.maximum(0., sigma.diagonal())))[-1]
    out = dict(sym_abs=float(abs(hc.cov-hc.cov.T).max()), diag_abs=float(abs(hc.cov.diagonal()-diag).max()),
               mean_CF_abs=float(abs(hc.mean-cf.mean).max()), eig_min=float(np.linalg.eigvalsh(hc.cov)[0]))
    out["ok"] = (max(out["sym_abs"], out["diag_abs"], out["mean_CF_abs"]) <= TOL
                 and out["eig_min"] >= -TOL and all(np.isfinite(a).all() for a in vars(hc).values()))
    return out, hc, cf


def edge_cases():
    # Compare selected noncentral pairs to direct 1-D integration of the conditional mean.
    mu = np.array([.25, -.42])
    pairs = []
    for sign in [-1, 1]:
        for gap in [1e-8, 1e-12, 0.]:
            rho = sign*(1.-gap)
            q = np.sqrt((1-rho)*(1+rho))
            info, hc, _ = check_matrix(mu, np.array([[1., rho], [rho, 1.]]))

            def integrand(z):
                m = mu[1]+rho*z
                a = max(m, 0.) if q == 0 else m*d.special.ndtr(m/q) + q*theory.phi(m/q)
                return (mu[0]+z)*a*theory.phi(z)

            lo = -mu[0]
            pts = sorted({p for s in (-10, 0, 10)
                          if lo < (p := -mu[1]/rho+s*q) < 12})
            v, err = quad(integrand, lo, 12., points=pts, epsabs=1e-13, epsrel=1e-13)
            cov = v - hc.mean.prod()
            discrepancy = float(abs(cov - hc.cov[0, 1]))
            zero = theory.relu_moments(np.zeros(2), np.array([[1., rho], [rho, 1.]]))
            kernel = (q + (np.pi-np.arccos(rho))*rho - 1)/(2*np.pi)
            err0 = float(abs(kernel - zero.cov[0, 1]))
            pairs.append(dict(rho=rho, cov=hc.cov[0, 1], quad=cov, quad_se_bound=err,
                              abs_diff=discrepancy, zero_mean_kernel_err=err0, check=info,
                              ok=info["ok"] and max(discrepancy, err0) < TOL))
    means = np.array([-1.5, 0., .75, .1, -.8, 1.2])
    info, hc, _ = check_matrix(means, np.diag([0., 0., 0., 1., .7, 2.]))
    off = float(abs(hc.cov - np.diag(hc.cov.diagonal())).max())
    det = float(abs(hc.cov[:3]).max())
    ok = (info["ok"] and max(off, det) <= TOL and hc.gate[:3].tolist() == [0, 0, 1]
          and np.array_equal(hc.mean[:3], np.maximum(means[:3], 0)))
    return dict(cases=pairs, independence=info, independent_max_abs=off,
                constant_cov_max_abs=det, constant_gates=hc.gate[:3].tolist(),
                ok=ok and all(r["ok"] for r in pairs))


def factor_check(x, y, law, k, pca):
    c, R = d.factors(x, y, k, pca)
    fp = R.astype(float)
    M = law.matrix
    est = fp*fp if fp.ndim == 1 else fp.T@fp
    rel = float(np.linalg.norm(est-M)/np.linalg.norm(M))
    rank = int(np.count_nonzero(M) if k == "P" else np.linalg.matrix_rank(M))
    method = "RQMC64-PCA" if pca else "RQMC64"
    sampler = d.Training(x, y, 7, 1, k, method)
    same = np.array_equal(R, sampler.R)
    if pca:
        eig = np.sum(fp**2, axis=1)
        same &= bool(np.max(np.diff(eig)) < 1e-10)
    else:
        comparator = d.Training(x, y, 7, 1, k, "MC64")
        same &= np.array_equal(R, comparator.R) and np.array_equal(c, comparator.c)
    key = d.stream("value", 7, 1, k, method)
    rng = np.random.default_rng(key)
    counts = dict(components=0, u0=0, u1=0)
    one = d.sample(rng, c, R, 64, True, counts)
    two = d.sample(rng, c, R, 64, True, counts)
    replay = np.random.default_rng(key)
    repeatable = all(np.array_equal(a, d.sample(replay, c, R, 64, True)) for a in (one, two))
    changed = not np.array_equal(one, two)
    return dict(shape=R.shape, rank=rank, factor_sha256=d.digest(R), rel_fro=rel, max_abs=abs(est-M).max(),
                center_max_abs=float(abs(c-law.center).max()), matched=same, seed=key, endpoints=counts,
                batches=[d.digest(one), d.digest(two)], repeatable=repeatable, changed=changed,
                ok=same and rel < 1e-6 and changed and repeatable and np.isfinite(one).all().item())


def compare(x, y, k):
    t = d.now()
    law = f.gaussian(x, y, k)
    m = d.load_model(d.TRIAL / f"{k}-CF-2000.npz")
    mu, sigma = d.geometry(m, law)
    info, hc, cf = check_matrix(mu, sigma)
    c, R = d.factors(x, y, k, fp64=True, law=law)
    seed = d.stream("value", 7, 1, k)
    rng = np.random.default_rng(seed)
    sample_sum = np.zeros_like(mu)
    cross = np.zeros_like(sigma)
    for _ in range(B):
        pixels = d.sample(rng, c, R, 1000)
        a = np.maximum(pixels @ m.W1 + m.b1, 0.)
        sample_sum += a.sum(axis=0)
        cross += a.T @ a
    n = B*1000
    ref = (cross-np.outer(sample_sum, sample_sum)/n)/(n-1)
    mask = ~np.eye(len(mu), dtype=bool)
    errors = {}
    for tag, r in [("CF", cf), ("HC", hc)]:
        diff = r.cov-ref
        errors[tag] = dict(fro=np.linalg.norm(diff), rel_fro=np.linalg.norm(diff)/np.linalg.norm(ref),
                           off_fro=np.linalg.norm(diff[mask]), off_rel=np.linalg.norm(diff[mask])/np.linalg.norm(ref[mask]))
    d.store(d.HERE/f"cov_{k}.npz", dict(reference=ref, CF=cf.cov, HC=hc.cov, mu=mu, sigma=sigma))
    return dict(n=n, seed=seed, weight_hash=d.whash(m), matrix=info, errors=errors, seconds=d.now()-t,
                ok=info["ok"] and bool(np.isfinite(ref).all()))


def main():
    d.pin(d.cpu_list()[0])
    out = dict(start=d.stamp(), meta=d.metadata("check_values.py"), tol=TOL, edges=edge_cases(),
               factors={}, covariance={})
    endpoints = np.array([0., 2.**-30, .5, 1-2.**-30, 1.])
    z = d.invnorm(endpoints)
    out["endpoint_test"] = dict(adjusted=endpoints.tolist(), normal=z.tolist(),
        ok=bool(np.isfinite(z).all() and np.array_equal(endpoints, [2.**-31, 2.**-30, .5, 1-2.**-30, 1-2.**-31])))
    print("edges", out["edges"]["ok"], out["endpoint_test"])
    x, y, *_ = d.data(7)
    for k in "PF":
        law = f.gaussian(x, y, k)
        for pca in ([False, True] if k == "F" else [False]):
            label = k + ("-PCA" if pca else "")
            row = out["factors"][label] = factor_check(x, y, law, k, pca)
            print(label, row["rel_fro"], row["ok"])
    for k in "PF":
        row = out["covariance"][k] = compare(x, y, k)
        print(k, row)
    out.update(end=d.stamp(), ok=all(r["ok"] for r in [out["edges"], out["endpoint_test"],
               *out["factors"].values(), *out["covariance"].values()]))
    d.store(d.HERE/"check_values.json", out)
    if not out["ok"]:
        raise SystemExit("Value check failed")


if __name__ == "__main__":
    main()
