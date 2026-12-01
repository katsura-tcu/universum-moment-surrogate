"""Read the release checkpoints and the original diagnostics used for validation."""
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parent / "src"))
from digits import centered_features


@lru_cache(maxsize=1)
def checksums():
    with (SIM / "inputs.csv").open() as stream:
        return {row["path"]: row["sha256"] for row in csv.DictReader(stream)}


@lru_cache(maxsize=128)
def asset(name):
    root = Path(os.environ.get("UNIVERSUM_SIM_INPUTS", SIM.parent / "outputs/fixed-weight-inputs"))
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run numerical_simulation/fetch_inputs.py first.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums()[name]:
            raise ValueError(f"Checksum mismatch for {name}")
    return path


def saved_models(n, kind, method, draw, seed, phases, source="univ_out"):
    import mnist_run as mn
    from univ_formula import PARAMS
    path = asset(f"mnist/{source}/n{n}_{kind}_{method}_d{draw}_i{seed}.npz")
    with np.load(path, allow_pickle=False) as data:
        return [mn.Model(*(data[f"{key}_{phase}"] for key in PARAMS)) for phase in phases]


def law_path(n, name, draw):
    return asset(f"cnn/laws/{n}-{name}-{draw}.pt")


def load_net(bank, draw, name, state):
    import torch
    from bridge_formula import network
    net = network("M2", bank.shape, 1, bank.device)
    weight = name if state == "noise" else "base"
    net.load_state_dict(torch.load(asset(f"cnn/weights/fixed-{draw}-{weight}.pt"),
                                   map_location="cpu", weights_only=True))
    return net.double().eval()


def fixed_file(topic, draw, name, state):
    return SIM / "reference/bridge/cnn_next/fixed" / f"{topic}-{draw}-{name}-{state}.csv"


def hidden_loss(h):
    return (centered_features(h)**2).mean(axis=1).mean()


def output_loss(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return (np.log(np.exp(shifted).sum(axis=1)) - shifted.mean(axis=1)).mean()


@dataclass
class InputStats:
    mean: np.ndarray
    total: np.ndarray
    between: np.ndarray
    global_var: float

    def noise(self, kind):
        mean = np.full_like(self.mean, self.mean.mean()) if kind in ("G", "S") else self.mean
        if kind in ("G", "M"):
            cov = np.full_like(self.mean, self.global_var)
        elif kind in ("S", "P"):
            cov = self.total.diagonal()
        elif kind == "F":
            cov = self.total
        elif kind == "B":
            cov = self.between
        elif kind == "W":
            cov = self.total - self.between
        elif kind == "PW":
            cov = (self.total.diagonal() - self.between.diagonal()).clip(min=0)
        else:
            raise ValueError(kind)
        return mean, cov


def input_stats(x, y):
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(0)
    centered = x - mean
    total = centered.T @ centered / len(x)
    classes, counts = np.unique(y, return_counts=True)
    diffs = np.stack([centered[y == k].mean(0) for k in classes])
    between = (diffs.T * (counts / len(x))) @ diffs
    return InputStats(mean, total, between, float(total.diagonal().mean() + mean.var()))
