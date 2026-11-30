"""Digits experiment. All matrix products and reductions follow the pilot float32 path."""
from dataclasses import dataclass
import numpy as np


BATCH = 50


BLOCK = 1000


LR = .08


ONE_HOT = np.eye(10, dtype="float32")


UNIFORM = np.full((BATCH, 10), .1, dtype="float32")


def swap_tiles(images):
    """Swap four tile pairs on the trailing H,W axes (NumPy array or torch tensor)."""
    if images.ndim < 2:
        raise ValueError("H and W are required")
    h, w = images.shape[-2:]
    if min(h, w) <= 0 or h % 4 or w % 4:
        raise ValueError("H and W must be positive multiples of four")
    dy, dx = h // 4, w // 4
    result = images.copy() if isinstance(images, np.ndarray) else images.clone()
    for iy, oy in ((1, 0), (2, 3)):
        for ix, ox in ((1, 0), (2, 3)):
            inside = (..., slice(iy*dy, (iy+1)*dy), slice(ix*dx, (ix+1)*dx))
            outside = (..., slice(oy*dy, (oy+1)*dy), slice(ox*dx, (ox+1)*dx))
            result[inside], result[outside] = images[outside], images[inside]
    return result


def centered_features(h):
    return h - h.mean(axis=1, keepdims=True)


@dataclass
class Model:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    @classmethod
    def initialize(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, np.sqrt(2/64), (64, 96)).astype("float32"),
                   np.zeros(96, dtype="float32"),
                   rng.normal(0, np.sqrt(2/96), (96, 10)).astype("float32"),
                   np.zeros(10, dtype="float32"))

    def forward(self, x):
        h = np.maximum(x @ self.W1 + self.b1, 0)
        logits = h @ self.W2 + self.b2
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return h, p

    def step(self, x, target, loss):
        h, p = self.forward(x)
        dz = (p - target) / len(x)
        if loss == "hidden":
            dz.fill(0)
        dh = dz @ self.W2.T
        if loss in ("hidden", "both"):
            dh += 2 * centered_features(h) / h.size
        dh *= h > 0
        if loss != "hidden":
            # Keep the pilot's left-to-right (.08 * h.T) @ dz order.
            self.W2 -= LR * h.T @ dz
            self.b2 -= LR * dz.sum(axis=0)
        self.W1 -= LR * x.T @ dh
        self.b1 -= LR * dh.sum(axis=0)

    def measure(self, x, y):
        _, p = self.forward(x)
        assigned_p = p[np.arange(len(y)), y]
        return dict(loss=float(-np.log(np.maximum(assigned_p, 1e-30)).mean()),
                    errors=int((p.argmax(axis=1) != y).sum()), count=len(y))
