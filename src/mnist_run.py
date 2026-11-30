"""MNIST (28×28) rerun of the digits protocol. Network 784→96→10 with the update steps of digits.Model."""
import os
import gzip
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from digits import BATCH
from digits import BLOCK
from digits import LR
from digits import ONE_HOT
from digits import UNIFORM
from digits import Model
from digits import centered_features
from digits import np
from digits import swap_tiles
from sklearn.model_selection import train_test_split


DEFAULT_ROOT = Path(os.environ.get("UNIVERSUM_DATA", Path(__file__).resolve().parents[1] / "data")) / "MNIST/raw"


FILES = dict(train_x="train-images-idx3-ubyte.gz", train_y="train-labels-idx1-ubyte.gz",
             test_x="t10k-images-idx3-ubyte.gz", test_y="t10k-labels-idx1-ubyte.gz")


SIDE, PIXELS, HIDDEN = 28, 784, 96


CYCLES = {100: 200, 1000: 100}


VALIDATION = 5000


COLORED = dict(pink=1., brown=2., blue=-1.)  # amplitude ∝ frequency ** -exponent


SHAPED = (*COLORED, "spectrum")


GAUSSIAN = ("gauss", "gauss_mnist")


STACK = ("stack_white_pink", "stack_pink_white", "stack_white_white", "stack_pink_pink")


def frequency_cell(arrangement):
    match = re.fullmatch(r"p([1-9][0-9]*)-q([1-9][0-9]*)", arrangement)
    return tuple(map(int, match.groups())) if match else None


def read_idx(path):
    # torchvision may retain only the extracted IDX files.
    stream = gzip.open(path) if path.exists() else path.with_suffix("").open("rb")
    with stream as handle:
        raw = handle.read()
    dims = raw[3]
    shape = np.frombuffer(raw, ">i4", dims, 4)
    return np.frombuffer(raw, np.uint8, offset=4 + 4*dims).reshape(shape)


@lru_cache(maxsize=1)
def load(root):
    arrays = {name: read_idx(Path(root) / file) for name, file in FILES.items()}
    return (arrays["train_x"].reshape(-1, PIXELS).astype("float32") / 255, arrays["train_y"].astype(np.int64),
            arrays["test_x"].reshape(-1, PIXELS).astype("float32") / 255, arrays["test_y"].astype(np.int64))


@lru_cache(maxsize=None)
def split_ids(root, draw, extra_sizes=()):
    """Keep the fixed validation and nested 100/1000 draws; optionally stratify other sizes from the same pool."""
    labels = load(root)[1]
    pool, val = train_test_split(np.arange(len(labels)), test_size=VALIDATION, stratify=labels,
                                 random_state=1730)
    base = 1729 + 100*(draw - 1)
    large, _ = train_test_split(pool, train_size=1000, stratify=labels[pool], random_state=base)
    small, _ = train_test_split(large, train_size=100, stratify=labels[large], random_state=base + 2)
    ids = {100: small, 1000: large, "validation": val}
    for size in extra_sizes:
        if size not in ids:
            ids[size], _ = train_test_split(pool, train_size=size, stratify=labels[pool], random_state=base)
    return ids


def swapped(x):
    return swap_tiles(x.reshape(-1, SIDE, SIDE)).reshape(-1, PIXELS)


def white(rng, n):
    return rng.uniform(size=(n, PIXELS)).astype("float32")


def gaussian_parameters(train_x):
    return {"gauss": (0.5, 1 / np.sqrt(12)),
            "gauss_mnist": (float(train_x.mean(dtype=np.float64)), float(train_x.std(dtype=np.float64)))}


def gaussian(rng, n, parameters):
    return rng.normal(*parameters, size=(n, PIXELS)).astype("float32")


def amplitude(kind, train_x):
    """Amplitude spectrum of a non-white noise: a power of spatial frequency or the training-image mean."""
    if kind == "spectrum":
        result = np.abs(np.fft.fft2(train_x.reshape(-1, SIDE, SIDE))).mean(axis=0)
    else:
        f = np.fft.fftfreq(SIDE)
        f = np.hypot(*np.meshgrid(f, f, indexing="ij"))
        f[0, 0] = 1
        result = f ** -COLORED[kind]
    result[0, 0] = 0
    return result


def shaped(rng, n, amp):
    """Gaussian field with the given spectrum. Per-image ranks keep the uniform [0,1) pixel values of white()."""
    field = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, SIDE, SIDE))) * amp).real.reshape(n, PIXELS)
    ranks = field.argsort(axis=1).argsort(axis=1)
    return ((ranks + rng.uniform(size=ranks.shape)) / PIXELS).astype("float32")


def initialize(seed):
    rng = np.random.default_rng(seed)
    return Model(rng.normal(0, np.sqrt(2/PIXELS), (PIXELS, HIDDEN)).astype("float32"),
                 np.zeros(HIDDEN, dtype="float32"),
                 rng.normal(0, np.sqrt(2/HIDDEN), (HIDDEN, 10)).astype("float32"),
                 np.zeros(10, dtype="float32"))


class Schedule:
    """Same generators and ordering rules as digits.Schedule."""

    def __init__(self, train_x, source, seed):
        self.source = source
        self.aux_rng = np.random.default_rng(seed + 20)
        self.pos_rng = np.random.default_rng(seed + 40)
        if source in ("mixed", "swap"):
            self.bank = swapped(train_x)
        self.parts = source.split("_")[1:] if source in (*STACK, "split_white_pink") else [source]
        self.amps = {k: amplitude(k, train_x) for k in set(self.parts) if k in SHAPED}
        if source in GAUSSIAN:
            self.parameters = gaussian_parameters(train_x)[source]
        self.presentations = np.tile(np.arange(len(train_x)), BLOCK // len(train_x))

    def noise(self, kind, n):
        if kind == "white":
            return white(self.aux_rng, n)
        if kind in GAUSSIAN:
            return gaussian(self.aux_rng, n, self.parameters)
        return shaped(self.aux_rng, n, self.amps[kind])

    def cycle(self, single_noise_count=BLOCK):
        order = self.pos_rng.permutation(self.presentations)
        rng = self.aux_rng
        if self.source == "none":
            auxiliary = None
        elif self.source == "mixed":
            noise = white(rng, BLOCK // 2)
            auxiliary = np.concatenate((noise, self.bank[rng.permutation(order)[:BLOCK // 2]]))
        elif self.source == "swap":
            auxiliary = self.bank[rng.permutation(order)]
        elif len(self.parts) == 1:
            auxiliary = self.noise(self.source, single_noise_count)
        else:
            count = BLOCK // 2 if self.source.startswith("split_") else BLOCK
            auxiliary = np.concatenate([self.noise(k, count) for k in self.parts])
        return order, auxiliary


def batch_order(arrangement, aux_count):
    """Yield (is_digit, start offset). Both orders index the same complete cycle arrays."""
    for i in range(0, BLOCK, BATCH):
        yield True, i
        if arrangement == "interleaved":
            for offset in range(i, aux_count, BLOCK):
                yield False, offset
    if arrangement == "block":
        for i in range(0, aux_count, BATCH):
            yield False, i


def frequency_order(p, q, cycle):
    """Index this cycle's arrays. Count digit steps continuously across cycles."""
    steps = BLOCK // BATCH
    elapsed = (cycle - 1) * steps
    offset = 0
    for step in range(1, steps + 1):
        yield True, (step - 1) * BATCH
        if (elapsed + step) % p == 0:
            for _ in range(q):
                yield False, offset
                offset += BATCH


def frequency_batches(schedule, p, q, cycle):
    # Draw consecutive blocks from the same RNG. A chunk can span multiple noise bursts.
    steps = BLOCK // BATCH
    remaining = (cycle * steps // p - (cycle - 1) * steps // p) * q
    chunk = None
    for real, i in frequency_order(p, q, cycle):
        if real:
            yield i, None
        else:
            offset = i % BLOCK
            if offset == 0:
                count = min(remaining, steps)
                chunk = schedule.noise(schedule.source, count * BATCH)
                remaining -= count
            yield i, chunk[offset:offset+BATCH]


def cycle_batches(schedule, arrangement, cycle):
    cell = frequency_cell(arrangement)
    if cell:
        order = schedule.pos_rng.permutation(schedule.presentations)
        return order, frequency_batches(schedule, *cell, cycle)
    order, auxiliary = schedule.cycle()
    batches = batch_order(arrangement, 0 if auxiliary is None else len(auxiliary))
    return order, ((i, None if real else auxiliary[i:i+BATCH]) for real, i in batches)


@dataclass(frozen=True)
class Reg:
    wd: float = 0.
    ls: float = 0.
    do: float = 0.
    length: int = 1

    @property
    def name(self):
        terms = [f"{k}{v:g}" for k, v in (("wd", self.wd), ("ls", self.ls), ("do", self.do)) if v]
        return "_".join(terms) if terms else ("plain" if self.length == 1 else "plain2x")


def regularized_step(model, x, target, loss, decay=0., dropout=0., rng=None):
    """SGD on the two weight matrices (biases exempt). Masks are inverted dropout."""
    decay = decay if loss == "digits" else 0.
    if decay:
        shrink1, shrink2 = (LR * decay) * model.W1, (LR * decay) * model.W2
    if dropout:
        h = np.maximum(x @ model.W1 + model.b1, 0)
        mask = (rng.random(h.shape, dtype=np.float32) >= dropout).astype(np.float32) / (1 - dropout)
        hidden = h * mask
        logits = hidden @ model.W2 + model.b2
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        dz = (prob - target) / len(x)
        dh = dz @ model.W2.T
        if loss == "both":
            dh += 2 * centered_features(hidden) / hidden.size
        dh *= mask * (h > 0)
        model.W2 -= LR * hidden.T @ dz
        model.b2 -= LR * dz.sum(axis=0)
        model.W1 -= LR * x.T @ dh
        model.b1 -= LR * dh.sum(axis=0)
    else:
        model.step(x, target, loss)
    if decay:
        model.W1 -= shrink1
        model.W2 -= shrink2


@lru_cache(maxsize=1)
def reg_validation(root):
    x, y, _, _ = load(root)
    idx = split_ids(root, 1)["validation"]
    return x[idx], y[idx]


def mixed_step(model, x, targets, noise, reg, loss, weight, rng_pos, rng_aux):
    """One SGD step; both minibatch means and weight decay evaluated at the same weights."""
    inputs = np.concatenate((x, noise))
    h = np.maximum(inputs @ model.W1 + model.b1, 0)
    features = h
    if reg.do:
        mask = np.concatenate([rng.random((len(batch), h.shape[1]), dtype=np.float32)
                               for rng, batch in ((rng_pos, x), (rng_aux, noise))]) >= reg.do
        mask = mask.astype(np.float32) / (1 - reg.do)
        features = h * mask
    logits = features @ model.W2 + model.b2
    dz = np.exp(logits - logits.max(axis=1, keepdims=True))
    dz /= dz.sum(axis=1, keepdims=True)
    dz[:len(x)] = (dz[:len(x)] - targets) / len(x)
    dz[len(x):] = (dz[len(x):] - .1) * (weight / len(noise))
    dh = dz @ model.W2.T
    if loss == "both":
        aux_h = features[len(x):]
        dh[len(x):] += (2 * weight / aux_h.size) * centered_features(aux_h)
    if reg.do:
        dh *= mask
    dh *= h > 0
    for w, grad in ((model.W1, inputs.T @ dh), (model.W2, features.T @ dz)):
        if reg.wd:
            grad += reg.wd * w
        w -= LR * grad
    model.b1 -= LR * dh.sum(axis=0)
    model.b2 -= LR * dz.sum(axis=0)


def reg_fit(root, n, draw, seed, reg, aux, cycles, early_stop=True, *,
            arrangement=None, loss="both", mix_weight=None, weights_path=None):
    x, y, test_x, test_y = load(root)
    idx = split_ids(root, draw)[n]
    train, labels = x[idx], y[idx]
    val = reg_validation(root)
    source, p, q = aux
    arrangement = arrangement or (f"p{p}-q{q}" if p else "ordinary")
    schedule, model = Schedule(train, source, seed), initialize(seed)
    targets = ONE_HOT[labels]
    if reg.ls:
        targets = (1 - reg.ls) * targets + reg.ls / targets.shape[1]
    rng_pos, rng_aux = np.random.default_rng(seed + 60), np.random.default_rng(seed + 80)
    best_loss, best_model = float("inf"), None
    for cycle in range(1, cycles + 1):
        if mix_weight is not None:
            order, noise = schedule.cycle()
            pos_x, pos_y = train[order], targets[order]
            for i in range(0, BLOCK, BATCH):
                span = slice(i, i+BATCH)
                mixed_step(model, pos_x[span], pos_y[span], noise[span], reg, loss,
                           mix_weight, rng_pos, rng_aux)
        else:
            order, batches = cycle_batches(schedule, arrangement, cycle)
            pos_x, pos_y = train[order], targets[order]
            for i, batch in batches:
                if batch is None:
                    regularized_step(model, pos_x[i:i+BATCH], pos_y[i:i+BATCH], "digits", reg.wd, reg.do, rng_pos)
                else:
                    regularized_step(model, batch, UNIFORM, loss, dropout=reg.do, rng=rng_aux)
        if early_stop or cycle == cycles:
            validation = model.measure(*val)
            if early_stop and validation["loss"] < best_loss:
                best_cycle, best_loss, best_errors = cycle, validation["loss"], validation["errors"]
                best_model = Model(*(w.copy() for w in vars(model).values()))
    final = model.measure(test_x, test_y)
    record = dict(errors=final["errors"], loss=final["loss"], count=final["count"],
                  accuracy=1-final["errors"]/final["count"], validation_errors=validation["errors"],
                  validation_loss=validation["loss"], validation_accuracy=1-validation["errors"]/len(val[1]))
    if early_stop:
        early = best_model.measure(test_x, test_y)
        record.update(early_cycle=best_cycle, early_validation_loss=best_loss, early_validation_errors=best_errors,
                      early_errors=early["errors"], early_loss=early["loss"], early_accuracy=1-early["errors"]/early["count"])
    if weights_path is not None:
        tmp = weights_path.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.savez(handle, **vars(model), run_id=weights_path.stem, errors=record["errors"])
        tmp.replace(weights_path)
    return record


WHY_LEVELS = (90, 95, 99, 99.9, 100)


WHY2_TRAIN = ("orig-hi", "orig-lo", "orig-mean", "pix-full")


WHY_AUX = ("aux", "mean", "hi", "lo", *WHY2_TRAIN)


@dataclass
class WhySpace:
    # Columns are right singular vectors. The network stores W1 transposed to the notation in the report.
    span: np.ndarray
    ranks: dict

    def basis(self, level):
        return self.span[:, :self.ranks[level]]


def why_decompose(train):
    x = np.asarray(train, dtype=np.float64)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int((s > s[0] * max(x.shape) * np.finfo(x.dtype).eps).sum())
    energy = np.cumsum(s[:rank] ** 2)
    ranks = {k: int(np.searchsorted(energy, energy[-1] * (k/100)) + 1) for k in WHY_LEVELS[:-1]}
    return WhySpace(np.ascontiguousarray(vt[:rank].T), {**ranks, 100: rank})


@lru_cache(maxsize=None)
def why_space(root, n, draw):
    return why_decompose(load(root)[0][split_ids(root, draw)[n]])


def why_epsilon_part(epsilon, basis, part):
    hi = (epsilon @ basis) @ basis.T
    return hi if part == "hi" else epsilon - hi


class WhySchedule(Schedule):
    """Use confirm's independent order and noise RNGs for all input interventions."""

    def __init__(self, train, kind, seed, basis):
        super().__init__(train, kind, seed)
        if kind.startswith("orig-"):
            mu, self.std = gaussian_parameters(train)["gauss_mnist"]
            self.mean = np.full(train.shape[1], mu, dtype=np.float32)
        else:
            self.mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
            self.std = train.std(axis=0, dtype=np.float64)
        self.basis = basis

    def noise(self, kind, n):
        if kind in ("mean", "orig-mean"):
            return np.broadcast_to(self.mean, (n, self.mean.size)).copy()
        eps = (self.aux_rng.standard_normal((n, self.mean.size)) * self.std).astype(np.float32)
        if kind == "pix-full":
            return self.mean + eps
        return self.mean + why_epsilon_part(eps, self.basis, kind.removeprefix("orig-"))


def why_activity_step(model, x, target, coefficient):
    """One SGD step on digit CE + coefficient * mean(ReLU), over images and hidden units."""
    h, prob = model.forward(x)
    dz = (prob - target) / len(x)
    dh = (dz @ model.W2.T + coefficient / h.size) * (h > 0)
    model.W2 -= LR * h.T @ dz
    model.b2 -= LR * dz.sum(axis=0)
    model.W1 -= LR * x.T @ dh
    model.b1 -= LR * dh.sum(axis=0)


def why_project(w, basis):
    return (basis @ (basis.T @ w)).astype(w.dtype)


def why_fit(root, n, draw, seed, kind, p, q, *, coefficient=0., cycles=None, early=False):
    """Validation-only fits never evaluate test inputs. Reduced coordinates implement projected SGD."""
    x, y, _, _ = load(root)
    idx = split_ids(root, draw)[n]
    train, targets = x[idx], ONE_HOT[y[idx]]
    val_x, val_y = reg_validation(root)
    model = initialize(seed)
    cycles = cycles if cycles is not None else CYCLES[n] * (1 + q//p if kind == "long" else 1)
    basis = None
    if kind in ("hi", "lo", "orig-hi", "orig-lo", "proj99"):
        basis = np.ascontiguousarray(why_space(root, n, draw).basis(99), dtype=np.float32)
    if kind in WHY_AUX and kind != "aux":
        schedule = WhySchedule(train, kind, seed, basis)
    else:
        schedule = Schedule(train, "gauss_mnist" if kind == "aux" else "none", seed)
    arrangement = f"p{p}-q{q}" if kind in WHY_AUX else "ordinary"
    if kind == "proj99":
        # W1 = Q @ theta and dL/dtheta = Q.T @ dL/dW1 at every step.
        model.W1 = basis.T @ model.W1
        train, val_x = train @ basis, val_x @ basis
    elif kind == "init-span":
        model.W1 = why_project(model.W1, why_space(root, n, draw).span)
    best, best_record = None, {}
    for cycle in range(1, cycles + 1):
        order, batches = cycle_batches(schedule, arrangement, cycle)
        pos, labels = train[order], targets[order]
        for i, noise in batches:
            if noise is not None:
                model.step(noise, UNIFORM, "both")
            elif coefficient:
                why_activity_step(model, pos[i:i+BATCH], labels[i:i+BATCH], coefficient)
            else:
                model.step(pos[i:i+BATCH], labels[i:i+BATCH], "digits")
        if early or cycle == cycles:
            val = model.measure(val_x, val_y)
            if early and (best is None or val["loss"] < best_record["early_validation_loss"]):
                best = Model(*(w.copy() for w in vars(model).values()))
                best_record = dict(early_cycle=cycle, early_validation_errors=val["errors"],
                                   early_validation_loss=val["loss"])
    if kind == "proj99":
        model.W1 = basis @ model.W1
        if early:
            best.W1 = basis @ best.W1
    return model, best, dict(cycles=cycles, validation_errors=val["errors"],
                             validation_loss=val["loss"], **best_record)


def why_projected_errors(model, test, y, basis):
    projected = Model(why_project(model.W1, basis), model.b1, model.W2, model.b2)
    return projected.measure(test, y)["errors"]


PIX_STEPS = {100: 4000, 300: 4000, 1000: 4000, 3000: 6000, 10000: 20000}


PIX_EXTRA_SIZES = (300, 3000, 10000)


class PixelSchedule(Schedule):
    """One draw's Gaussian input, using the two legacy generators without changing their rounding."""

    def __init__(self, train, kind, seed):
        super().__init__(train, "gauss_mnist" if kind == "G" else kind, seed)
        self.kind = kind
        self.pixels = train.shape[1]
        if kind in ("M", "S", "P", "F"):
            m = train.mean(axis=0, dtype=np.float64)
            self.mean = m.astype(np.float32)
            if kind == "F":
                self.factor = np.ascontiguousarray((train - m) / np.sqrt(len(train)), dtype=np.float32)
                self.weights_rng = np.random.default_rng(seed + 120)
            else:
                self.std = train.std(axis=None if kind == "M" else 0, dtype=np.float64)
                if kind == "S":
                    self.mean = np.float32(train.mean(dtype=np.float64))

    def noise(self, kind, count):
        if self.kind == "F":
            weights = self.weights_rng.standard_normal((count, len(self.factor)), dtype=np.float32)
            return self.mean + weights @ self.factor
        if self.kind == "G":
            return super().noise("gauss_mnist", count)
        if self.kind not in ("M", "S", "P"):
            raise ValueError(f"no auxiliary input for {self.kind}")
        z = self.aux_rng.standard_normal((count, self.pixels))
        return self.mean + (z * self.std).astype(np.float32)


def pix_orders(n, steps, rng):
    # Legacy blocks permute 1,000 presentations. Other sizes traverse complete shuffled epochs.
    population = np.tile(np.arange(n), BLOCK // n) if n in CYCLES else np.arange(n)
    count = steps * BATCH
    copies = (count + len(population) - 1) // len(population)
    return np.concatenate([rng.permutation(population) for _ in range(copies)])[:count].reshape(steps, BATCH)


def pix_batches(schedule, steps):
    # Chunk shape does not depend on evaluation times or on the real-image stream.
    for start in range(0, steps, BLOCK // BATCH):
        count = min(BLOCK // BATCH, steps - start)
        noise = schedule.noise(schedule.source, count * BATCH)
        yield from noise.reshape(count, BATCH, -1)


def pix_fit(root, cell, draw, seed, curves):
    x, labels, xt, yt = load(root)
    n, steps, p, q = (cell[k] for k in ("n", "real_steps", "p", "q"))
    ids = split_ids(root, draw, PIX_EXTRA_SIZES if n in PIX_EXTRA_SIZES else ())[n]
    train, targets = x[ids], ONE_HOT[labels[ids]]
    if cell["ls"]:
        targets = (1 - cell["ls"]) * targets + cell["ls"] / targets.shape[1]
    model = initialize(seed)
    schedule = PixelSchedule(train, cell["input"], seed)
    batches = pix_batches(schedule, steps // p * q if p else 0)
    rng_pos, rng_aux = np.random.default_rng(seed + 60), np.random.default_rng(seed + 80)
    val = reg_validation(root)
    history, best, early = [], None, {}
    for step, ix in enumerate(pix_orders(n, steps, schedule.pos_rng), 1):
        regularized_step(model, train[ix], targets[ix], "digits", cell["wd"], cell["dropout"], rng_pos)
        if p and step % p == 0:
            for _ in range(q):
                regularized_step(model, next(batches), UNIFORM, "both", dropout=cell["dropout"], rng=rng_aux)
        if step % cell["eval_every"] == 0:
            v = model.measure(*val)
            if curves:
                test = model.measure(xt, yt)
                history.append(dict(point=len(history)+1, real_steps=step, validation_loss=v["loss"],
                                    validation_errors=v["errors"], errors=test["errors"]))
            if not early or v["loss"] < early["early_validation_loss"]:
                early = dict(early_step=step, early_validation_loss=v["loss"], early_validation_errors=v["errors"])
                if curves:
                    early["early_errors"] = test["errors"]
                else:
                    best = Model(*(w.copy() for w in vars(model).values()))
    if not curves:
        test = model.measure(xt, yt)
        early["early_errors"] = best.measure(xt, yt)["errors"]
    return model, dict(count=test["count"], errors=test["errors"], validation_errors=v["errors"],
                       validation_loss=v["loss"], **early), history


def univ_eigenfactor(cov):
    """Rows of the factor satisfy factor.T @ factor = covariance (up to roundoff)."""
    values, vectors = np.linalg.eigh(cov)
    if values[0] < -1e-10 * max(1., values[-1]):
        raise ValueError("indefinite input covariance")
    return np.ascontiguousarray(np.sqrt(values.clip(min=0))[:, None] * vectors.T, dtype=np.float32)


def univ_class_moments(train, labels, kind):
    mean = train.mean(0, dtype=np.float64)
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    centers = np.stack([train[labels == k].mean(0, dtype=np.float64) for k in classes])
    if kind == "B":
        factor = np.sqrt(counts / len(train))[:, None] * (centers - mean)
    else:
        within = train - centers[inverse]
        if kind == "PW":
            factor = np.sqrt(np.einsum("ij,ij->j", within, within) / len(train))
        elif kind == "W":
            if len(train) > train.shape[1]:
                factor = univ_eigenfactor(within.T @ within / len(train))
            else:
                factor = within / np.sqrt(len(train))
        else:
            raise ValueError(f"unknown class covariance: {kind}")
    return mean.astype(np.float32), np.ascontiguousarray(factor, dtype=np.float32)


@lru_cache(maxsize=1)
def univ_population(root):
    train = load(root)[0]
    include = np.ones(len(train), dtype=bool)
    include[split_ids(root, 1)["validation"]] = False
    ids = np.flatnonzero(include)
    mean = train[ids].mean(0, dtype=np.float64)
    cov = np.zeros((len(mean), len(mean)), dtype=np.float64)
    for start in range(0, len(ids), 1000):
        centered = train[ids[start:start + 1000]] - mean
        cov += centered.T @ centered
    cov /= len(ids)
    return mean.astype(np.float32), np.sqrt(cov.diagonal()), univ_eigenfactor(cov)


class UnivSchedule(PixelSchedule):
    offsets = {"W": 220, "B": 320, "E": 420, "PW": 520, "Fstar": 620}

    def __init__(self, train, labels, kind, seed, population=None):
        super().__init__(train, kind, seed)
        if kind in self.offsets:
            self.univ_rng = np.random.default_rng(seed + self.offsets[kind])
        if kind in ("W", "B", "PW"):
            self.mean, self.factor = univ_class_moments(train, labels, kind)
        elif kind == "E":
            self.train = train
            self.columns = np.arange(self.pixels)
        elif kind in ("Pstar", "Fstar"):
            self.mean, self.std, self.factor = population

    def noise(self, kind, count):
        if self.kind in ("W", "B", "Fstar"):
            w = self.univ_rng.standard_normal((count, len(self.factor)), dtype=np.float32)
            return self.mean + w @ self.factor
        if self.kind == "E":
            rows = self.univ_rng.integers(len(self.train), size=(count, self.pixels), dtype=np.int32)
            return self.train[rows, self.columns]
        if self.kind == "PW":
            z = self.univ_rng.standard_normal((count, self.pixels), dtype=np.float32)
            return self.mean + z * self.factor
        if self.kind == "Pstar":
            z = self.aux_rng.standard_normal((count, self.pixels))
            return self.mean + (z * self.std).astype(np.float32)
        return super().noise(kind, count)


def univ_moments(train, kind):
    """Covariance is a diagonal vector/scalar, except for the optional full F."""
    center = train.mean(0, dtype=np.float64)
    if kind in ("G", "S"):
        center.fill(train.mean(dtype=np.float64))
    if kind == "F":
        xc = train - center
        cov = xc.T @ xc / len(train)
    elif kind in ("G", "M", "S", "P"):
        cov = train.var(axis=None if kind in ("G", "M") else 0, dtype=np.float64)
    else:
        raise ValueError(f"no analytic moments for {kind}")
    return center.astype(np.float32), cov.astype(np.float32)


def univ_lin1(model, center, cov, hidden=False):
    """Value and gradients for R1_out (+ R1_hid). We store weight matrices transposed."""
    w1, w2 = model.W1, model.W2
    activation = np.maximum(center @ w1 + model.b1, 0)
    active = activation > 0
    logits = activation @ w2 + model.b2
    z = logits - logits.mean()
    classes = len(z)
    head = active[:, None] * (w2 - w2.mean(1, keepdims=True))
    jac = w1 @ head

    def apply_cov(matrix):
        if np.ndim(cov) == 2:
            return cov @ matrix
        return cov.reshape(-1, 1) * matrix

    weighted = apply_cov(jac)
    value = (z @ z + np.sum(jac * weighted)) / (2 * classes)
    dz = z / classes
    da = head @ dz
    gw2 = np.outer(activation, dz) + active[:, None] * (w1.T @ weighted) / classes
    gw1 = (weighted @ head.T) / classes
    if hidden:
        width = len(activation)
        ac = activation - activation.mean()
        tangent = centered_features(w1 * active)
        weighted_hidden = apply_cov(tangent)
        value += (ac @ ac + np.sum(tangent * weighted_hidden)) / width
        da += (2 / width) * ac * active
        gw1 += (2 / width) * centered_features(weighted_hidden) * active
    gw1 += np.outer(center, da)
    return value, (gw1, da, gw2, dz)


@dataclass
class LinearSoftmax:
    weights: np.ndarray
    bias: np.ndarray

    @classmethod
    def initialize(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, np.sqrt(2 / PIXELS), (PIXELS, 10)).astype(np.float32),
                   np.zeros(10, dtype=np.float32))

    def forward(self, x):
        logits = x @ self.weights + self.bias
        prob = np.exp(logits - logits.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        return x, prob

    measure = Model.measure

    def step(self, x, target, loss):
        _, prob = self.forward(x)
        dz = (prob - target) / len(x)
        self.weights -= LR * x.T @ dz
        self.bias -= LR * dz.sum(0)


def univ_sample_step(model, x, objective):
    losses = {"both": "both", "out_ce": "output", "hid": "hidden"}
    if objective in losses:
        model.step(x, UNIFORM, losses[objective])
        return
    if objective == "out_quad":
        h = np.maximum(x @ model.W1 + model.b1, 0)
        logits = h @ model.W2 + model.b2
        dz = centered_features(logits) / logits.size
    elif objective in ("first_only", "last_only"):
        h, p = model.forward(x)
        dz = (p - UNIFORM) / len(x)
    else:
        raise ValueError(f"unknown sampled objective: {objective}")
    if objective != "last_only":
        dh = dz @ model.W2.T
        if objective == "first_only":
            dh += 2 * centered_features(h) / h.size
        dh *= h > 0
        model.W1 -= LR * x.T @ dh
        model.b1 -= LR * dh.sum(0)
    if objective != "first_only":
        model.W2 -= LR * h.T @ dz
        model.b2 -= LR * dz.sum(0)


def univ_analytic_step(model, moments, objective):
    _, gradients = univ_lin1(model, *moments, hidden=objective == "both_lin1")
    for weight, gradient in zip((model.W1, model.b1, model.W2, model.b2), gradients):
        weight -= LR * gradient


def univ_fit(root, cell, draw, seed):
    x, y, test, test_y = load(root)
    n, steps, kind, objective = (cell[k] for k in ("n", "real_steps", "input", "objective"))
    ids = split_ids(root, draw, PIX_EXTRA_SIZES if n in PIX_EXTRA_SIZES else ())[n]
    train, labels = x[ids], y[ids]
    targets = ONE_HOT[labels]
    model = LinearSoftmax.initialize(seed) if cell["model"] == "linear" else initialize(seed)
    validation = reg_validation(root)
    analytic = objective in ("out_lin1", "both_lin1")
    if analytic:
        moments = univ_moments(train, kind)
    elif kind != "none":
        population = univ_population(root) if kind in ("Pstar", "Fstar") else None
        batches = pix_batches(UnivSchedule(train, labels, kind, seed, population), steps)
    history = []
    order = pix_orders(n, steps, np.random.default_rng(seed + 40))
    for step, ix in enumerate(order, 1):
        model.step(train[ix], targets[ix], "digits")
        if analytic:
            univ_analytic_step(model, moments, objective)
        elif kind != "none":
            univ_sample_step(model, next(batches), objective)
        if step % cell["eval_every"] == 0:
            valid = model.measure(*validation)
            measured = model.measure(test, test_y)
            history.append(dict(point=len(history) + 1, real_steps=step, errors=measured["errors"],
                                validation_errors=valid["errors"], validation_loss=valid["loss"]))
    best = min(history, key=lambda h: h["validation_loss"])
    metrics = dict(count=measured["count"], errors=measured["errors"], validation_errors=valid["errors"],
                   validation_loss=valid["loss"], early_step=best["real_steps"], early_errors=best["errors"],
                   early_validation_loss=best["validation_loss"], early_validation_errors=best["validation_errors"])
    return metrics, history
