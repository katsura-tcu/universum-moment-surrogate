"""D2. Shared data, optimizers, random streams and FP64 fixed-weight evaluation."""
import os
import sys
from pathlib import Path
from functools import lru_cache
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
from time import perf_counter as now

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ["REPRO"]).resolve()
SRC = REPO / "src"
LOG = REPO / "results/mnist/univ_dense/individuals.csv"
SPLITS = REPO / "configs/mnist/draw_hashes.json"
COMMIT = "bca124516e671e8ad9fb5b1fdfa4aae703c281dd"
TRIAL = HERE.parent / "trial"
sys.dont_write_bytecode = True
os.environ.setdefault("UNIVERSUM_DATA", str(REPO/"data"))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(SRC))
import univ_dense as dense
from univ_dense import mn, np, f, theory
import scipy
import sklearn
import threadpoolctl
from scipy import special
from scipy.stats import qmc

N, STEPS = 1000, 4000
DRAWS, INITS = tuple(range(7, 27)), (1, 2)
DIAG = (9, 12, 13, 16)
POINTS = (0, 1, 10, 50, *range(100, 4001, 100))
SNAPS = (0, 400, 1000, 2000, 3000, 4000)
METHODS = ("SUP", "MC50", "CF", "HC", "MC64", "RQMC64", "RQMC64-PCA")
CELLS = ("SUP",) + tuple(k+"-"+m for k in "PF" for m in METHODS[1:-1]) + ("F-RQMC64-PCA",)
DOMAINS = ("train", "init_eval", "common", "reference", "replicate", "timing",
           "timing_fixed", "fixed_budget", "value", "pilot_ref", "pilot_rep")
COMMON_N = 1000
ROOT_SEED = 20261215
SIZES = {"MC50": 50, "MC64": 64, "RQMC64": 64, "RQMC64-PCA": 64}
ANALYTIC = {"CF": f.formula, "HC": dense.stage3}
assert mn.LR == .08 and mn.BATCH == 50 and mn.BLOCK == 1000
assert sorted(np.random.default_rng(ROOT_SEED).choice(DRAWS, 4, replace=False)) == list(DIAG)


def stamp():
    return datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(a):
    return sha(a.tobytes())


def weights(model):
    return {p: getattr(model, p) for p in f.PARAMS}


def whash(model):
    return sha(b"".join(a.tobytes() for a in weights(model).values()))


def read(path):
    return json.loads(path.read_text())


def store(path, obj):
    """Publish completed files inside experiments only. A partial file isn't a result."""
    path = path.resolve()
    if HERE not in path.parents:
        raise ValueError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if path.suffix == ".npz":
        with tmp.open("wb") as handle:
            np.savez(handle, **obj)
    else:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def threads():
    pools = threadpoolctl.threadpool_info()
    if not pools or any(t["num_threads"] != 1 for t in pools):
        raise RuntimeError(pools)
    return pools


def cpu_list():
    cpus = {}
    for n in sorted(os.sched_getaffinity(0)):
        p = Path(f"/sys/devices/system/cpu/cpu{n}/topology")
        key = (p/"thread_siblings_list").read_text().strip() if p.exists() else n
        cpus.setdefault(key, n)
    return list(cpus.values())[:16]


def pin(cpu):
    os.sched_setaffinity(0, {cpu})
    threads()


def metadata(*scripts):
    paths = [SRC / (p+".py") for p in ("univ_dense", "univ_formula", "univ_theory", "mnist_run", "digits")]
    paths += [LOG, SPLITS, *(mn.DEFAULT_ROOT / p for p in mn.FILES.values()), HERE/"d2.py",
              *(HERE/p for p in scripts)]
    hashes = {str(p): sha(p.read_bytes()) for p in paths}
    for item in (TRIAL/"sources.sha256").read_text().splitlines():
        expected, name = item.split("  ", 1)
        prefix, rel = name.split("/", 1)
        actual = str((REPO if prefix=="REPO" else Path(os.environ["UNIVERSUM_DATA"])) / rel)
        if actual not in hashes or hashes[actual] != expected:
            raise ValueError(f"D1 hash mismatch: {name}")
    return dict(commit=COMMIT, hashes=hashes, python=sys.version, numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, pools=threads(),
                cpu=next(r.split(":")[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                         if r.startswith("model name")))


@lru_cache(maxsize=2)
def data(draw):
    if draw not in DRAWS:
        raise ValueError(draw)
    x, y, xt, yt = mn.load(mn.DEFAULT_ROOT)
    ids = mn.split_ids(mn.DEFAULT_ROOT, draw)
    i, j = ids[N], ids["validation"]
    check = read(SPLITS)
    if (len(i) != N or len(j) != 5000 or len(yt) != 10000 or np.intersect1d(i, j).size
            or digest(np.sort(i)) != check["image_set_sha256"][f"{N}/d{draw}"]
            or digest(j) != check["validation_id_sha256"]):
        raise ValueError(f"Split mismatch for draw {draw}")
    return x[i], y[i], x[j], y[j], xt, yt


@lru_cache(maxsize=1)
def expected():
    table = {}
    tags = {"plain": "SUP", "noise": "MC50", "F2c": "CF"}
    with LOG.open() as src:
        for r in csv.DictReader(src):
            d, i, k = int(r["draw"]), int(r["seed"]), r["kind"]
            if (int(r["n"]) != N or d not in DRAWS or i not in INITS or
                    k not in ("P", "F") or r["method"] not in tags):
                continue
            key = (d, i, k, tags[r["method"]])
            n = int(r["correct"])
            if (key in table or int(r["real_steps"]) != STEPS or int(r["count"]) != 10000
                    or n + int(r["errors"]) != 10000):
                raise ValueError(key)
            table[key] = n
    if len(table) != 240 or any(table[d, i, "P", "SUP"] != table[d, i, "F", "SUP"]
                                for d in DRAWS for i in INITS):
        raise ValueError("Unexpected historical key set")
    return table


def stream(domain, draw, init, k, method="SUP", *suffix):
    return [ROOT_SEED, DOMAINS.index(domain), draw, init, "PF".index(k), METHODS.index(method), *suffix]


def factors(x, y, k, pca=False, fp64=False, law=None):
    """Row-vector R=A.T. Use the legacy training arithmetic, or the same layout in FP64."""
    if pca and k != "F":
        raise ValueError("PCA is F only")
    if fp64 or pca:
        if law is None:
            law = f.gaussian(x, y, k)
        c = law.center
        if pca:
            if not fp64:
                return c.astype("f"), np.ascontiguousarray(mn.univ_eigenfactor(law.matrix)[::-1])
            ev, vec = np.linalg.eigh(law.matrix)
            if ev[0] < -1e-10 * max(1., ev[-1]):
                raise ValueError("indefinite covariance")
            R = (np.sqrt(ev.clip(min=0))[:, None] * vec.T)[::-1].copy()
        else:
            R = np.sqrt(law.matrix) if k == "P" else (x-c)/np.sqrt(len(x))
        return c, R
    schedule = mn.UnivSchedule(x, y, k, 1)
    return schedule.mean, schedule.std if k == "P" else schedule.factor


def invnorm(u, counts=None):
    if counts is not None:
        counts["components"] += u.size
        counts["u0"] += int(np.count_nonzero(u == 0))
        counts["u1"] += int(np.count_nonzero(u == 1))
    # Only 0 and 1 can fall outside this interval on the 30-bit grid.
    np.clip(u, 2.**-31, 1-2.**-31, out=u)
    return special.ndtri(u)


def sample(rng, c, R, n, sobol=False, counts=None):
    if sobol:
        if n != 64:
            raise ValueError(n)
        # A new child stream is spawned by SciPy from rng on every construction.
        engine = qmc.Sobol(d=len(R), scramble=True, bits=30, rng=rng)
        z = invnorm(engine.random_base2(m=6), counts)
    else:
        z = rng.standard_normal((n, len(R)))
    if R.ndim == 1:
        return c + (z * R).astype(c.dtype, copy=False)
    return c + z.astype(c.dtype, copy=False) @ R


def eq3(model, x, grad=True):
    """D1 reference.py convention: uniform CE minus log K, plus per-example hidden variance."""
    h = np.maximum(x @ model.W1 + model.b1, 0.)
    z = h @ model.W2 + model.b2
    k = z.shape[1]
    centered = h - h.mean(axis=1, keepdims=True)
    norm = special.logsumexp(z, axis=1, keepdims=True)
    value = float((norm[:, 0] - z.mean(axis=1)).mean() - np.log(k) + (centered*centered).mean())
    if not grad:
        return value
    dz = (np.exp(z-norm) - 1./k) / len(x)
    dh = (dz @ model.W2.T + (2./h.size)*centered) * (h > 0)
    return value, (x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0))


def flat(g):
    return np.concatenate([v.ravel() for v in g])


def load_model(path, step=None):
    prefix = "" if step is None else f"s{step}_"
    with np.load(path, allow_pickle=False) as src:
        return mn.Model(*(src[prefix+p].astype(float) for p in f.PARAMS))


def geometry(model, law):
    w = model.W1.astype(float, copy=False)
    left, base = law.project(w)
    sigma = left.T @ base
    return law.center @ w + model.b1, (sigma + sigma.T) * .5


def frequencies(model, law, counts):
    """Mirror the raw entries fed to theory.relu_moments in dense.stage3."""
    mu, sigma = geometry(model, law)
    v = sigma.diagonal()
    sd = np.sqrt(np.maximum(v, 0.))
    i, j = np.triu_indices(len(sd), 1)
    denom = sd[i]*sd[j]
    ok = denom > 0
    r = sigma[i[ok], j[ok]] / denom[ok]
    _, gate, density, avg, _ = theory.univariate(mu, sd)
    raw = (mu**2 + sd**2)*gate + mu*sd*density - avg**2
    counts["units"] += len(sd)
    counts["zero_sd"] += int((sd == 0).sum())
    counts["negative_variance"] += int((v < 0).sum())
    counts["negative_relu_variance"] += int((raw < 0).sum())
    counts["pairs"] += len(i)
    counts["zero_pairs"] += int((~ok).sum())
    counts["rho_near_plus"] += int((r >= 1-1e-10).sum())
    counts["rho_near_minus"] += int((r <= -1+1e-10).sum())
    counts["rho_clipped"] += int((abs(r) > 1).sum())
    counts["rho_exact_or_beyond"] += int((abs(r) >= 1).sum())


class Training:
    """One cell. Unlimited 4000-step chunks for elapsed-time runs, preserving the common prefix."""
    def __init__(self, x, y, draw, init, k, method, domain="train", monitor=False):
        self.x, self.targets = x, mn.ONE_HOT[y]
        self.model = mn.initialize(init)
        self.method, self.k = method, k
        self.order_rng = np.random.default_rng(init+40)
        self.order = mn.pix_orders(N, STEPS, self.order_rng)
        self.n = 0
        self.counts = None
        self.seed = None
        if method in ANALYTIC:
            self.law = f.gaussian(x, y, k)
            if monitor and method == "HC":
                self.counts = dict.fromkeys(("units", "zero_sd", "negative_variance",
                    "negative_relu_variance", "pairs", "zero_pairs", "rho_near_plus",
                    "rho_near_minus", "rho_clipped", "rho_exact_or_beyond"), 0)
        elif method == "MC50":
            # Timing-only probes get separate noise. Budget comparisons replay the training prefix.
            legacy = init if domain == "train" else 900000 + init
            self.seed = legacy + (20 if k == "P" else 120)
            self.schedule = mn.UnivSchedule(x, y, k, legacy)
            self.batches = mn.pix_batches(self.schedule, STEPS)
        elif method in SIZES:
            self.seed = stream(domain, draw, init, k, method)
            self.rng = np.random.default_rng(self.seed)
            self.c, self.R = factors(x, y, k, method.endswith("PCA"))
            if monitor and method.startswith("RQMC"):
                self.counts = dict(components=0, u0=0, u1=0)
        elif method != "SUP":
            raise ValueError(method)

    def supervised(self):
        if self.n and self.n % STEPS == 0:
            self.order = mn.pix_orders(N, STEPS, self.order_rng)
            if self.method == "MC50":
                self.batches = mn.pix_batches(self.schedule, STEPS)
        ix = self.order[self.n % STEPS]
        self.model.step(self.x[ix], self.targets[ix], "digits")
        self.n += 1

    def auxiliary(self, record=False):
        """Return the objective at the gradient point AND after the step on the same batch."""
        m, tag = self.model, self.method
        if tag == "SUP":
            return None, None
        if tag in ANALYTIC:
            if self.counts is not None:
                frequencies(m, self.law, self.counts)
            before, g = ANALYTIC[tag](m, self.law)
            dense.apply_gradient(m, g)
            return before, ANALYTIC[tag](m, self.law, gradients=False) if record else None
        if tag == "MC50":
            batch = next(self.batches)
        else:
            batch = sample(self.rng, self.c, self.R, 64, tag.startswith("RQMC"), self.counts)
        before = eq3(m, batch, False) if record else None
        m.step(batch, mn.UNIFORM if tag == "MC50" else mn.UNIFORM[:1], "both")
        return before, eq3(m, batch, False) if record else None

