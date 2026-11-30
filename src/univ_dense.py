"""Paired MNIST Universum experiment with exact Gaussian ReLU moments."""
import itertools
from functools import lru_cache
import numpy as np
from scipy import special
import mnist_run as mn
import univ_formula as f
import univ_theory as theory


P1 = [(n, k) for n in (100, 1000) for k in "FWB"] + [(1000, "P")]


P2 = [(n, k) for n in (300, 3000) for k in "FWB"]


B0 = mn.BATCH


@lru_cache(maxsize=3)
def train_inputs(n, draw):
    x, y, _, _ = mn.load(mn.DEFAULT_ROOT)
    ids = mn.split_ids(mn.DEFAULT_ROOT, draw, mn.PIX_EXTRA_SIZES if n in mn.PIX_EXTRA_SIZES else ())[n]
    return x[ids], y[ids]


def stage3(model, law, gradients=True):
    """Price's theorem applied to the exact first and second ReLU moments.

    A is twice the derivative with respect to the central hidden covariance.
    Replacing C by E[aa.T] - E[a]E[a].T leaves slope v for the first moment.
    The diagonal of the preactivation Hessian includes the ReLU boundary term.
    """
    w = np.asarray(model.W1, dtype=float)
    vout = np.asarray(model.W2, dtype=float)
    h, k = vout.shape
    left, base = law.project(w)
    sigma = left.T @ base
    mu = law.center @ w + model.b1
    m = theory.relu_moments(mu, (sigma + sigma.T) * .5, stage=3, derivatives=gradients)
    a, c = m.mean, m.cov
    z = a @ vout + model.b2
    p = special.softmax(z)
    wc = vout - (vout @ p)[:, None]
    cwc = c @ wc
    vk = np.einsum("ij,ij->j", wc, cwc)
    trace = p @ vk
    value = (special.logsumexp(z - z.mean()) - np.log(k) + .5 * trace
             + a.var() + c.diagonal().mean() - c.mean())
    if not gradients:
        return float(value)
    dz = p - 1/k + .5 * p * (vk - trace)
    dw2 = np.outer(a, dz) + cwc * p
    A = (wc * p) @ wc.T - 2 / h**2
    A.flat[::h+1] += 2 / h
    v = vout @ dz + 2/h * (a - a.mean()) - A @ a
    slope = np.einsum("ij,ij->i", A, m.truncated) + v * m.gate
    pdf0 = np.divide(m.density, m.sd, out=np.zeros(h), where=m.sd > 0)
    curv = A * m.joint
    np.fill_diagonal(curv, A.diagonal()*m.gate + pdf0*(v + np.einsum("ij,ij->i", A, m.boundary)))
    dw1 = np.outer(law.center, slope) + law.pullback(base @ curv)
    return float(value), (dw1, slope, dw2, dz)


def output_delta(model, hidden, quadratic):
    logits = hidden @ model.W2 + model.b2
    if quadratic:
        return mn.centered_features(logits) / logits.size
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return (prob - np.float32(1 / logits.shape[1])) / len(hidden)


def activation_gradient(model, hidden, dz):
    dh = dz @ model.W2.T
    dh += 2 * mn.centered_features(hidden) / hidden.size
    dh *= hidden > 0
    return dh


def pixel_gradient(model, x, quadratic=False):
    h = np.maximum(x @ model.W1 + model.b1, 0)
    dz = output_delta(model, h, quadratic)
    dh = activation_gradient(model, h, dz)
    return x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)


def factor_gradient(model, center, factor, z, quadratic=False):
    # For x = center + z R, associate both matrix products in the low-rank
    # coordinates. The same iid normal coefficients give the same sample SGD
    # gradient in real arithmetic. Never average several distinct SGD updates.
    h = np.maximum(z @ (factor @ model.W1) + (center @ model.W1 + model.b1), 0)
    dz = output_delta(model, h, quadratic)
    dh = activation_gradient(model, h, dz)
    db1 = dh.sum(0)
    dw1 = factor.T @ (z.T @ dh) + np.outer(center, db1)
    return dw1, db1, h.T @ dz, dz.sum(0)


def apply_gradient(model, gradients):
    for name, derivative in zip(f.PARAMS, gradients):
        getattr(model, name)[:] -= mn.LR * derivative


def coefficients(schedule, count):
    rng = schedule.weights_rng if schedule.kind == "F" else schedule.univ_rng
    return rng.standard_normal((count, len(schedule.factor)), dtype=np.float32)


def noise_updates(schedule, steps, batch, quadratic=False):
    if batch == B0 and not quadratic:
        # Preserve the archived block packing, rounding and update order.
        for x in mn.pix_batches(schedule, steps):
            yield lambda model, x=x: model.step(x, mn.UNIFORM, "both")
        return
    for _ in range(steps):
        if schedule.kind in "FWB" and len(schedule.factor) <= 100:
            z = coefficients(schedule, batch)
            yield lambda model, z=z: apply_gradient(
                model, factor_gradient(model, schedule.mean, schedule.factor, z, quadratic))
        else:
            x = schedule.noise(schedule.source, batch)
            if quadratic:
                yield lambda model, x=x: apply_gradient(model, pixel_gradient(model, x, True))
            else:
                yield lambda model, x=x: model.step(x, mn.UNIFORM[:1], "both")


def step_stream(n, kind, method, draw, seed, steps):
    x, y = train_inputs(n, draw)
    targets = mn.ONE_HOT[y]
    if method in ("F2c", "F3"):
        law = f.gaussian(x, y, kind)
        def formula_update(model):
            if method == "F3":
                apply_gradient(model, stage3(model, law)[1])
            else:
                f.aux_step(model, law, "F2c")
        updates = itertools.repeat(formula_update, steps)
    else:
        size = {"noise": B0, "NB": 10*B0, "NB100": 100*B0, "NBq": 10*B0}[method]
        updates = noise_updates(mn.UnivSchedule(x, y, kind, seed), steps, size, method == "NBq")
    order = mn.pix_orders(n, steps, np.random.default_rng(seed + 40))
    for ix, update in zip(order, updates, strict=True):
        yield x[ix], targets[ix], update


def pixel_step(model, x, quadratic):
    if not quadratic:
        model.step(x,mn.UNIFORM[:1],"both")
        return
    # The same arithmetic as digits.Model.step, changing only the output
    # delta to mnist_run.univ_sample_step's out_quad and retaining hidden loss.
    h = np.maximum(x @ model.W1 + model.b1, 0)
    dz = mn.centered_features(h @ model.W2 + model.b2) / (len(x)*len(model.b2))
    dh = dz @ model.W2.T
    dh += 2 * mn.centered_features(h) / h.size
    dh *= h > 0
    model.W2 -= mn.LR * h.T @ dz
    model.b2 -= mn.LR * dz.sum(axis=0)
    model.W1 -= mn.LR * x.T @ dh
    model.b1 -= mn.LR * dh.sum(axis=0)


def large_pixel_step(model,schedule,buffer):
    """Literal float32 operations of PixelSchedule.noise and Model.step, reusing temporaries."""
    z = coefficients(schedule,len(buffer))
    np.matmul(z,schedule.factor,out=buffer)
    buffer += schedule.mean
    h = buffer @ model.W1
    h += model.b1
    np.maximum(h,0,out=h)
    dz = h @ model.W2
    dz += model.b2
    dz -= dz.max(axis=1,keepdims=True)
    np.exp(dz,out=dz)
    dz /= dz.sum(axis=1,keepdims=True)
    dz -= mn.UNIFORM[:1]
    dz /= len(h)
    dh = dz @ model.W2.T
    hidden_term = mn.centered_features(h)
    hidden_term *= 2
    hidden_term /= h.size
    dh += hidden_term
    dh *= h > 0
    # Match (LR * h.T) @ dz and (LR * x.T) @ dh, including where float32 rounds.
    h *= mn.LR
    model.W2 -= h.T @ dz
    model.b2 -= dz.sum(axis=0) * mn.LR
    buffer *= mn.LR
    model.W1 -= buffer.T @ dh
    model.b1 -= dh.sum(axis=0) * mn.LR
