"""HC derivative acceptance check. A failed direction makes the whole run fail."""
import d2 as d
from d2 import np, f, dense, mn, theory, special

HS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def value(m, law, stage=3):
    """Explicit dense readout Hessian and hidden centering matrix, shared ReLU moments."""
    mu, sigma = d.geometry(m, law)
    r = theory.relu_moments(mu, sigma, stage=stage)
    h, k = m.W2.shape
    z = r.mean @ m.W2 + m.b2
    p = special.softmax(z)
    H = np.diag(p) - np.outer(p, p)
    C = m.W2.T @ r.cov @ m.W2
    P = np.eye(h) - np.ones((h, h))/h
    hidden = (r.mean @ P @ r.mean + np.trace(P @ r.cov)) / h
    return float(special.logsumexp(z) - z.mean() - np.log(k) + .5*np.trace(H @ C) + hidden)


def directions(a, rng, small, p, law):
    if small:
        for j in range(a.size):
            v = np.zeros_like(a)
            v.flat[j] = 1.
            yield str(j), v
    else:
        for j in range(4):
            v = rng.standard_normal(a.shape)
            yield f"unit-{j}", v / np.linalg.norm(v)
    if p == "W1":
        v = rng.standard_normal(a.shape)
        c = law.center
        v -= np.outer(c, c @ v)/(c @ c)
        v /= np.linalg.norm(v)
        assert np.linalg.norm(c @ v) < 1e-13
        yield "projected-covariance-only", v


def check(model, law, small, rng):
    before = d.whash(model)
    hc, grads = dense.stage3(model, law)
    assert all(a.dtype == np.float64 for a in grads)
    delta = [abs(hc-value(model, law)), abs(f.formula(model, law, gradients=False)-value(model, law, 2))]
    rows = []
    for p, grad in zip(f.PARAMS, grads):
        a = getattr(model, p)
        assert a.dtype == np.float64
        for direction, v in directions(a, rng, small, p, law):
            derivative = float(np.sum(grad*v))
            points = []
            for h in HS:
                try:
                    setattr(model, p, a+h*v)
                    plus = value(model, law)
                    setattr(model, p, a-h*v)
                    minus = value(model, law)
                finally:
                    setattr(model, p, a)
                fd = (plus-minus)/(2*h)
                err = abs(derivative-fd)
                tol = 1e-7 + 1e-5*max(abs(fd), abs(derivative))
                points.append(dict(h=h, fd=fd, error=err, tolerance=tol, ok=err <= tol))
            pairs = [(a1["h"], a2["h"]) for a1, a2 in zip(points, points[1:]) if a1["ok"] and a2["ok"]]
            rows.append(dict(p=p, direction=direction, analytic=derivative, steps=points,
                             adjacent=pairs, ok=bool(pairs)))
    assert before == d.whash(model)
    return dict(weights=before, loss=hc, abs_readout_delta_HC_CF=delta, rows=rows,
                max_error_by_h=[max(r["steps"][j]["error"] for r in rows) for j in range(len(HS))],
                ok=all(row["ok"] for row in rows) and max(delta) < 1e-12)


def main():
    d.pin(d.cpu_list()[0])
    seed = 2026121503
    rng = np.random.default_rng(seed)
    x0 = rng.normal(.2, .65, (23, 4))
    m0 = mn.Model(*(rng.normal(0, .5, shape) for shape in [(4, 3), (3,), (3, 2), (2,)]))
    x, y, *_ = d.data(7)
    result = dict(start=d.stamp(), seed=seed, h=HS, meta=d.metadata("check_grad.py"), cases={})
    for k in "PF":
        for small in (True, False):
            tag = k + ("-small" if small else "-D1")
            model = m0 if small else d.load_model(d.TRIAL/f"{k}-CF-2000.npz")
            law = f.gaussian(x0 if small else x, None if small else y, k)
            row = check(model, law, small, rng)
            print(tag, len(row["rows"]), row["ok"], row["max_error_by_h"], row["abs_readout_delta_HC_CF"])
            result["cases"][tag] = row
    result.update(end=d.stamp(), ok=all(v["ok"] for v in result["cases"].values()))
    d.store(d.HERE/"check_grad.json", result)
    if not result["ok"]:
        raise SystemExit("HC NOT validated")


if __name__ == "__main__":
    main()
