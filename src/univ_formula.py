"""Train MNIST networks with a deterministic Gaussian/ReLU auxiliary gradient."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import special
import univ_theory as theory
import mnist_run as ref


ROOT = Path(__file__).resolve().parents[1]


PARAMS = theory.PARAMS


VARIANTS = ("out_only", "hid_only", "pos_only", "spread_only", "stage1", "first_only", "last_only")


@dataclass
class Gaussian:
    center: np.ndarray
    # Diagonal entries, a full covariance matrix, or a factor R with covariance R.T @ R.
    matrix: np.ndarray
    factored: bool = False

    def project(self, w):
        if self.factored:
            base = self.matrix @ w
            return base, base
        mw = self.matrix[:, None] * w if self.matrix.ndim == 1 else self.matrix @ w
        return w, mw

    def pullback(self, grad):
        return self.matrix.T @ grad if self.factored else grad


def gaussian(train, labels, kind):
    x = np.asarray(train, dtype=np.float64)
    mean = x.mean(0)
    if kind in ("G", "S"):
        center = np.full_like(mean, mean.mean())
    else:
        center = mean
    if kind in ("G", "M"):
        return Gaussian(center, np.full_like(mean, x.var()))
    if kind in ("S", "P"):
        return Gaussian(center, x.var(0))
    if kind == "F":
        residual = x - mean
    elif kind in ("W", "B", "PW"):
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        class_mean = np.stack([x[inverse == j].mean(0) for j in range(len(counts))])
        if kind == "B":
            return Gaussian(center, (class_mean - mean) * np.sqrt(counts / len(x))[:, None], True)
        residual = x - class_mean[inverse]
        if kind == "PW":
            return Gaussian(center, np.einsum("dh,dh->h", residual, residual) / len(x))
    else:
        raise ValueError(kind)
    factor = residual / np.sqrt(len(x))
    if len(x) < x.shape[1]:
        return Gaussian(center, factor, True)
    return Gaussian(center, factor.T @ factor)


def formula(model, noise, version="F2c", gradients=True):
    """Value and gradient in the snapshot's (input, hidden) weight convention.

    The covariance sensitivity 2*dR/dCa is a diagonal plus at most K+1 outer
    products. Contract these readout directions before doing pixel-space work.
    This is algebraically the full stage-2 covariance including its exact diagonal.
    """
    if version not in ("F2c", "F2q", *VARIANTS):
        raise ValueError(version)
    w1 = np.asarray(model.W1, dtype=np.float64)
    w2 = np.asarray(model.W2, dtype=np.float64)
    h, k = w2.shape
    left, base = noise.project(w1)
    mu = noise.center @ w1 + model.b1
    variance = np.maximum(np.einsum("ij,ij->j", left, base), 0.)
    sd = np.sqrt(variance)
    if version == "stage1":
        gate = (mu > 0.).astype(float)
        avg, var = np.maximum(mu, 0.), variance * gate
    else:
        t, gate, density, avg, var = theory.univariate(mu, sd)
    logits = avg @ w2 + model.b2
    quadratic = version == "F2q"
    use_out, use_hid = version != "hid_only", version != "out_only"
    position, spread = version != "spread_only", version != "pos_only"
    p = np.full(k, 1/k) if quadratic else special.softmax(logits)
    centered_z = logits - logits.mean()
    dz = np.zeros(k)
    value = 0.
    if position and use_out:
        if quadratic:
            value += centered_z @ centered_z / (2*k)
            dz += centered_z / k
        else:
            value += special.logsumexp(centered_z) - np.log(k)
            dz += p - 1/k
    if position and use_hid:
        value += avg.var()

    # A = L diag(coeff) L.T + 2 I/H (the last term only for hidden spread).
    # Separately keep the diagonal replacement in Ca = G Sigma G + diag(extra).
    if spread:
        directions, weights = [], []
        if use_out:
            directions.append(w2 - (w2 @ p)[:, None])
            weights.append(p)
        if use_hid:
            directions.append(np.ones((h, 1)))
            weights.append(np.array([-2/h**2]))
        L = np.concatenate(directions, axis=1)
        coeff = np.concatenate(weights)
        gated = gate[:, None] * L
        projected = base @ gated
        sigma_gated = left.T @ projected
        extra = var - gate**2 * variance
        ca_l = gate[:, None] * sigma_gated + extra[:, None] * L
        per_dir = np.einsum("ij,ij->j", L, ca_l)
        value += .5 * (coeff @ per_dir)
        if use_hid:
            value += var.mean()
        if use_out and not quadratic:
            # Third derivative of logsumexp contracted with Sigma_z.
            dz += .5 * p * (per_dir[:k] - p @ per_dir[:k])
    if not gradients:
        return float(value)

    dw2 = np.outer(avg, dz)
    if spread and use_out:
        dw2 += ca_l[:, :k] * p
    if version == "last_only":
        return float(value), (None, None, dw2, dz)
    u = w2 @ dz
    if position and use_hid:
        u += (2/h) * (avg - avg.mean())
    slope = u * gate
    if version != "stage1":
        pdf0 = np.divide(density, sd, out=np.zeros(h), where=sd > 0)
    if spread:
        lr_diag = (L * L) @ coeff
        diag_a = lr_diag + (2/h if use_hid else 0.)
        if version == "stage1":
            curv_diag = diag_a * gate**2
        else:
            # Off-diagonal terms depend on each unit's opening probability.
            r = (sigma_gated * L) @ coeff - variance * gate * lr_diag
            slope += diag_a * avg * (1 - gate) + r * pdf0
            gate_curv = np.divide(-t * pdf0, sd, out=np.zeros(h), where=sd > 0)
            curv_diag = u * pdf0 + diag_a * (gate - avg * pdf0) + r * gate_curv
        cov_grad = (projected * coeff) @ gated.T
        cov_grad += base * (curv_diag - lr_diag * gate**2)
    else:
        cov_grad = base * (u * pdf0)
    dw1 = noise.pullback(cov_grad) + np.outer(noise.center, slope)
    if version == "first_only":
        return float(value), (dw1, slope, None, None)
    return float(value), (dw1, slope, dw2, dz)


def aux_step(model, noise, version):
    _, grads = formula(model, noise, version)
    for param, grad in zip(PARAMS, grads):
        if grad is not None:
            getattr(model, param)[:] -= .08 * grad


@lru_cache(maxsize=2)
def training_set(n, draw):
    x, y, _, _ = ref.load(ref.DEFAULT_ROOT)
    ids = ref.split_ids(ref.DEFAULT_ROOT, draw, ref.PIX_EXTRA_SIZES if n in ref.PIX_EXTRA_SIZES else ())[n]
    return x[ids], y[ids]


def train(n, kind, version, draw, seed, steps=None, capture=(), callback=None):
    x, labels = training_set(n, draw)
    targets = ref.ONE_HOT[labels]
    model = ref.initialize(seed)
    law = None if version == "plain" else gaussian(x, labels, kind)
    steps = ref.PIX_STEPS[n] if steps is None else steps
    order = ref.pix_orders(n, steps, np.random.default_rng(seed + 40))
    snapshots = {}

    def capture_at(index):
        for phase in capture:
            if index == steps*phase//100:
                snapshots.update({f"{name}_{phase}": getattr(model, name).copy() for name in PARAMS})

    if capture:
        capture_at(0)
    for step, ix in enumerate(order, 1):
        ref.regularized_step(model, x[ix], targets[ix], "digits")
        if law is not None:
            aux_step(model, law, version)
        if capture:
            capture_at(step)
        if callback is not None:
            callback(step)
    return model, snapshots
