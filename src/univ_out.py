"""MNIST stage 4: deterministic Gaussian-logit CE and paired trajectory diagnostics."""
from collections import defaultdict
import csv
import itertools
import os
from functools import lru_cache
import numpy as np
from scipy import linalg
from scipy import special
from scipy import stats
import univ_dense as dense
from univ_dense import f
from univ_dense import mn
from univ_dense import theory


OUT = f.ROOT / "results/mnist/univ_out"


CELLS = tuple(sorted(dense.P1 + dense.P2, key=lambda pair: (pair[0], "FWBP".index(pair[1]))))


PHASES = (0, 10, 25, 50, 75, 100)


LAYERS = ("first", "output")


POWER = 11


FINE_POWER = 16


SOBOL_SEED = 29112026


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=12)
def nodes(dim, power=POWER):
    """Equal-weight antithetic, covariance-matched Sobol normal points."""
    unit = stats.qmc.Sobol(dim, scramble=True, seed=SOBOL_SEED).random_base2(power - 1)
    half = special.ndtri(unit)
    chol = np.linalg.cholesky(half.T @ half / len(half))
    white = linalg.solve_triangular(chol, half.T, lower=True, check_finite=False).T
    return np.ascontiguousarray(np.concatenate((white, -white)))


@lru_cache(maxsize=10)
def contrasts(k):
    # Orthogonal coordinates perpendicular to the common-logit direction.
    return np.ascontiguousarray(linalg.helmert(k).T)


def normal_geometry(mean, cov):
    basis = contrasts(len(mean))
    small = basis.T @ cov @ basis
    values, vectors = np.linalg.eigh((small + small.T) * .5)
    tolerance = 64 * np.finfo(float).eps * max(1., np.linalg.norm(cov, ord="fro"))
    if values[0] < -tolerance:
        raise ValueError(f"Indefinite logit covariance: {values[0]}")
    roots = np.sqrt(np.maximum(values, 0.))
    root = (vectors * roots) @ vectors.T
    return basis, roots, vectors, root


def probabilities(logits):
    top = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - top)
    total = ex.sum(axis=1, keepdims=True)
    ce = (top + np.log(total)).ravel() - logits.mean(axis=1)
    return ce, ex / total


def gaussian_ce(mean, cov, power=POWER, gradients=True):
    """Uniform-target CE (including log K) and its exact finite-rule adjoints.

    For the principal square root R the adjoint solves R X + X R = sym(dL/dR).
    At a null-null block we use the Gaussian boundary derivative E[Hessian]/2.
    On a fixed-rank stratum this block does not enter tangent derivatives.
    """
    mean, cov = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float)
    basis, roots, vectors, root = normal_geometry(mean, cov)
    white = nodes(len(roots), power)
    logits = (mean @ basis + white @ root) @ basis.T
    ce, p = probabilities(logits)
    value = float(ce.mean())
    if not gradients:
        return value
    pm = p.mean(0)
    dm = pm - 1 / len(mean)
    droot = white.T @ (p @ basis) / len(white)
    rotated = vectors.T @ ((droot + droot.T) * .5) @ vectors
    denom = roots[:, None] + roots
    ds = np.divide(rotated, denom, out=np.zeros_like(rotated), where=denom > 0)
    if np.any(denom == 0):
        null = denom == 0
        hess = np.diag(pm) - p.T @ p / len(p)
        axes = basis @ vectors
        ds[null] = (.5 * axes.T @ hess @ axes)[null]
    axes = basis @ vectors
    dcov = axes @ ds @ axes.T
    return value, dm, (dcov + dcov.T) * .5


def moments(model, law, derivatives=True):
    w = model.W1.astype(float, copy=False)
    v = model.W2.astype(float, copy=False)
    left, base = law.project(w)
    sigma = left.T @ base
    relu = theory.relu_moments(law.center @ w + model.b1, (sigma + sigma.T) * .5,
                               stage=3, derivatives=derivatives)
    cv = relu.cov @ v
    return relu.mean @ v + model.b2, v.T @ cv, relu, base, cv


def pullback(model, law, relu, base, cv, dm, ds, hidden):
    """Pull a Gaussian CE adjoint through the same exact ReLU moments as stage 3."""
    v = model.W2.astype(float, copy=False)
    a = relu.mean
    h = len(a)
    dw2 = np.outer(a, dm) + 2 * cv @ ds
    A = 2 * (v @ ds) @ v.T
    da = v @ dm
    if hidden:
        A -= 2 / h**2
        A.flat[::h + 1] += 2 / h
        da += (2 / h) * (a - a.mean())
    slope_mean = da - A @ a
    slope = np.einsum("ij,ij->i", A, relu.truncated) + slope_mean * relu.gate
    pdf0 = np.divide(relu.density, relu.sd, out=np.zeros(h), where=relu.sd > 0)
    curv = A * relu.joint
    np.fill_diagonal(curv, A.diagonal() * relu.gate
                     + pdf0 * (slope_mean + np.einsum("ij,ij->i", A, relu.boundary)))
    return np.outer(law.center, slope) + law.pullback(base @ curv), slope, dw2, dm


def stage4(model, law, gradients=True, power=POWER):
    m, s, relu, base, cv = moments(model, law, gradients)
    hidden = relu.mean.var() + relu.cov.diagonal().mean() - relu.cov.mean()
    if not gradients:
        return float(gaussian_ce(m, s, power, False) - np.log(len(m)) + hidden)
    ce, dm, ds = gaussian_ce(m, s, power)
    return float(ce - np.log(len(m)) + hidden), pullback(model, law, relu, base, cv, dm, ds, True)


def trajectory(n, kind, method, draw, seed):
    x, y = dense.train_inputs(n, draw)
    steps = mn.PIX_STEPS[n]
    if method in ("F3", "F2c"):
        yield from dense.step_stream(n, kind, method, draw, seed, steps)
        return
    if method == "F4":
        law = f.gaussian(x, y, kind)

        def update(model):
            dense.apply_gradient(model, stage4(model, law)[1])
    elif method == "NB":
        schedule = mn.UnivSchedule(x, y, kind, seed)

        def update(model):
            dense.pixel_step(model, schedule.noise(schedule.source, 500), False)
    else:
        raise ValueError(method)
    targets = mn.ONE_HOT[y]
    for ix in mn.pix_orders(n, steps, np.random.default_rng(seed + 40)):
        yield x[ix], targets[ix], update


def layer_vectors(parts):
    return tuple(np.r_[parts[i].ravel(), parts[i+1]] for i in (0, 2))


def norm(x):
    return float(np.linalg.norm(x))


def alignment(estimate, reference):
    ng, nt = norm(estimate), norm(reference)
    if min(ng, nt) <= 0:
        raise ValueError("Undefined direction for zero layer gradient")
    cosine = float(estimate @ reference / (ng * nt))
    return dict(cosine=cosine, norm_ratio=ng / nt, formula_norm=ng, mc_norm=nt)


class SampleAccumulator:
    """Share each literal noise image across fixed models; accumulate in float64."""

    def __init__(self, models):
        self.w = np.concatenate([m.W1 for m in models], axis=1).astype(float)
        self.b = np.concatenate([m.b1 for m in models]).astype(float)
        self.v = np.stack([m.W2 for m in models]).astype(float)
        self.c = np.stack([m.b2 for m in models]).astype(float)
        self.total = 0
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros(self.v.shape[:2])
        self.dv = np.zeros_like(self.v)
        self.dc = np.zeros_like(self.c)
        self.block_ce, self.block_mean, self.block_second = [], [], []

    def add(self, images):
        images = np.asarray(images, dtype=float)
        count = len(images)
        size, width, classes = self.v.shape
        hidden = images @ self.w
        hidden += self.b
        np.maximum(hidden, 0, out=hidden)
        h = hidden.reshape(count, size, width).transpose(1, 0, 2)
        z = h @ self.v + self.c[:, None, :]
        ce, p = probabilities(z.reshape(-1, classes))
        dz = p.reshape(size, count, classes) - 1 / classes
        dh = dz @ self.v.transpose(0, 2, 1)
        dh += (2 / width) * (h - h.mean(axis=2, keepdims=True))
        dh *= h > 0
        merged = np.ascontiguousarray(dh.transpose(1, 0, 2)).reshape(count, -1)
        self.dw += images.T @ merged
        self.db += dh.sum(axis=1)
        self.dv += h.transpose(0, 2, 1) @ dz
        self.dc += dz.sum(axis=1)
        self.block_ce.append(ce.reshape(size, count).mean(axis=1))
        self.block_mean.append(z.mean(axis=1))
        self.block_second.append(z.transpose(0, 2, 1) @ z / count)
        self.total += count

    def gradient(self, j):
        h = self.db.shape[1]
        parts = self.dw[:, j*h:(j+1)*h], self.db[j], self.dv[j], self.dc[j]
        return tuple(g / self.total for g in layer_vectors(parts))


def empirical_decomposition(block_ce, block_mean, block_second, m, s):
    """Separate shape and moment terms on the same sample; delta-method block SEs."""
    emp_m = block_mean.mean(0)
    raw_second = block_second.mean(0)
    emp_s = raw_second - np.outer(emp_m, emp_m)
    matched, grad_m, grad_s = gaussian_ce(emp_m, emp_s, FINE_POWER)
    analytic = gaussian_ce(m, s, FINE_POWER, False)
    train_ce = gaussian_ce(m, s, POWER, False)
    raw = float(block_ce.mean())
    dev = (block_mean - emp_m) @ (grad_m - 2 * grad_s @ emp_m)
    dev += np.einsum("bij,ij->b", block_second - raw_second, grad_s)
    p = special.softmax(m)
    ce3 = special.logsumexp(m) - m.mean() + .5 * (p @ s.diagonal() - p @ s @ p)
    return dict(raw_ce=raw, matched_gaussian_ce=matched, formula_gaussian_ce=analytic,
                training_gaussian_ce=train_ce, taylor_ce=float(ce3),
                shape_gap=raw - matched, moment_gap=matched - analytic,
                raw_minus_formula_gaussian=raw - analytic, train_minus_fine=train_ce - analytic,
                shape_mc_se=float(stats.sem(block_ce - dev)), moment_mc_se=float(stats.sem(dev)),
                raw_mc_se=float(stats.sem(block_ce)), mean_l2=norm(emp_m-m),
                mean_rmse=norm(emp_m-m) / np.sqrt(len(m)), mean_reference_l2=norm(m),
                cov_frob=norm(emp_s-s), cov_reference_frob=norm(s), cov_relative=norm(emp_s-s) / norm(s),
                mean_relative=norm(emp_m-m)/max(norm(m), 1e-15)), (emp_m, emp_s)


def parsed_table(folder, name):
    def parse(s):
        if s in ("True", "False"):
            return s == "True"
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s
    return [{k:parse(v) for k,v in r.items()} for r in read_csv(folder / (name + ".csv"))]


def lookup(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate keys {keys}")
    return result


def number(v, digits=3, signed=False):
    return format(v, ("+" if signed else "")+"."+str(digits)+"f").replace("-", "−")


def interval(r, name, digits=3, signed=False, scale=1):
    v, lo, hi = (r[key]*scale for key in (name,name+"_low",name+"_high"))
    return f"{number(v,digits,signed)}［{number(lo,digits,signed)}, {number(hi,digits,signed)}］"


def make_figure(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font = os.environ.get("UNIVERSUM_FONT", font_manager.FontProperties(fname=font_manager.findfont("Noto Sans CJK JP")).get_name())
    plt.rcParams.update({"font.family": font, "font.size": 14, "axes.titlesize": 17,
                         "axes.labelsize": 14, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.unicode_minus": True, "legend.frameon": False})
    comp = lookup(parsed_table(tables,"comparisons"), ("n","kind","family"))
    ranks = lookup(parsed_table(tables,"rank_correlations"), ("contrast","trajectory","layer","metric"))
    gradients = lookup(parsed_table(tables,"gradient_summary"), ("n","kind","trajectory","phase","layer","stage"))
    points = parsed_table(tables,"rank_points")
    fig = plt.figure(figsize=(19.2,17.8), layout="constrained")
    grid = fig.add_gridspec(4,3,width_ratios=[1.18,1,1],wspace=.07,hspace=.10)
    ax = fig.add_subplot(grid[:2,0])
    ax.axvspan(-.2,.2,color="#e7edee",label="同等幅 ±0.2 pp")
    ax.axvline(0,color="#747a80",lw=1)
    y = np.arange(len(CELLS))
    for name, offset, color, shape, label in (("D3",-.16,"#845583","o","段階3 − 500枚ノイズ"),
                                     ("D4",.16,"#077873","s","段階4 − 500枚ノイズ")):
        records = [comp[n,k,name] for n,k in CELLS]
        v, lo, hi = (np.array([r[a] for r in records]) for a in ("effect_pp","ci_low_pp","ci_high_pp"))
        ax.errorbar(v, y+offset, xerr=(v-lo,hi-v), fmt=shape, color=color, lw=1.9, ms=6,
                    capsize=3, label=label)
    ax.set_yticks(y, [f"{k}　{n:,}枚" for n,k in CELLS])
    ax.set_ylim(len(y)-.5,-1.65)
    ax.grid(axis="x", alpha=.17)
    ax.set_xlabel("最終正答率の対応差（pp）")
    ax.set_title("500枚ノイズ学習との差", loc="left", pad=12)
    ax.text(.02,.982,"20抽出の平均と95%区間",transform=ax.transAxes,va="top",fontsize=13)
    ax.legend(loc="lower right",fontsize=12)
    colors = {"F":"#176287","W":"#c46022","B":"#79497c","P":"#228561"}
    for i, layer in enumerate(LAYERS):
        ax = fig.add_subplot(grid[i+2,0])
        for method,color,style,marker,label in (("F2c","#505860",":","^","段階2"),
                ("F3","#845583","--","o","段階3"),("F4","#077873","-","s","段階4")):
            series = [gradients[0,"all",method,p,layer,method] for p in PHASES]
            mid, low, high = ([r[name] for r in series] for name in ("cosine","cosine_low","cosine_high"))
            ax.fill_between(PHASES,low,high,color=color,alpha=.12,linewidth=0)
            ax.plot(PHASES,mid,color=color,ls=style,marker=marker,ms=6,lw=1.7,label=label)
        ax.set_xticks(PHASES)
        ax.set_xlabel("学習の進み（%）")
        ax.set_ylabel("真の勾配との余弦")
        ax.set_title("各式自身の軌道上の余弦　"+("第1層" if i == 0 else "出力層"),loc="left",pad=9)
        ax.grid(alpha=.16)
        ax.legend(fontsize=12,ncols=3,loc="best")
    for (t,trajectory_), (i,layer) in itertools.product(enumerate(("NB","own")),enumerate(LAYERS)):
        for j, (contrast, title) in enumerate((("F3-F2c","段階3 − 段階2"),("F4-F3","段階4 − 段階3"))):
            ax = fig.add_subplot(grid[2*t+i,j+1])
            bucket = [r for r in points if (r["contrast"],r["trajectory"],r["layer"]) == (contrast,trajectory_,layer)]
            for n,k in ((n,k) for n in (100,1000) for k in "FWBP"):
                group = [r for r in bucket if (r["n"],r["kind"]) == (n,k)]
                ax.scatter([r["cosine_gain"] for r in group], [r["accuracy_gain_pp"] for r in group],
                           s=34, marker="o" if n==100 else "^", color=colors[k],alpha=.76,
                           edgecolors="white",linewidths=.35)
            ax.axhline(0,color="#989da0",lw=.85)
            ax.axvline(0,color="#989da0",lw=.85)
            ax.grid(alpha=.14)
            ax.set_title(f"{'第1層' if i==0 else '出力層'}　{title}",loc="left",pad=8)
            rho = ranks[contrast,trajectory_,layer,"cosine_gain"]
            ax.text(.03,.97,"ρ = "+interval(rho,"rho",2),transform=ax.transAxes,va="top",fontsize=12,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=2))
            ax.set_xlabel(("500枚ノイズ軌道上" if trajectory_=="NB" else "各式自身の軌道上")+"の余弦改善量")
            ax.set_ylabel("最終正答率の差（pp）")
    handles = [Line2D([],[],marker="o",color=color,ls="none",label=label,ms=8)
               for (k,color),label in zip(colors.items(),("F 全共分散","W クラス内","B クラス間","P 画素独立"))]
    handles += [Line2D([],[],marker=m,color="#505860",ls="none",ms=8,label=f"{n}枚")
                for m,n in (("o","100"),("^","1,000"))]
    fig.legend(handles=handles,loc="outside lower center",ncols=6,fontsize=13)
    return fig


def trajectory_models(n, kind, method, draw, seed, phases):
    """Recreate the requested checkpoints in memory along the archived SGD stream."""
    model = mn.initialize(seed)
    steps = mn.PIX_STEPS[n]
    at = {steps * phase // 100 for phase in phases}
    saved = []
    def capture():
        saved.append(mn.Model(*(getattr(model, key).copy() for key in f.PARAMS)))
    if 0 in at:
        capture()
    for index, (real, labels, update) in enumerate(trajectory(n, kind, method, draw, seed), 1):
        model.step(real, labels, "digits")
        update(model)
        if index in at:
            capture()
    return saved

PATHS = ("NB", "F2c", "F3", "F4")
STAGES = PATHS[1:]
MC_SIZES = (100_000, 200_000)

def diagnose(n, kind, draw, seed):
    x, y = dense.train_inputs(n, draw)
    law = f.gaussian(x, y, kind)
    methods, phases, models = [], [], []
    for method in PATHS:
        active = PHASES if method == PATHS[0] else PHASES[1:]
        models.extend(trajectory_models(n, kind, method, draw, seed, active))
        methods.extend([method] * len(active))
        phases.extend(active)
    formulas = []
    logit_moments = []
    for model in models:
        formulas.append([layer_vectors(g) for g in (f.formula(model, law)[1],
                         dense.stage3(model, law)[1], stage4(model, law)[1])])
        logit_moments.append(moments(model, law, False)[:2])
    noise_seed = 100_000 + 1000 * draw + 10 * seed + n
    schedule = mn.UnivSchedule(x, y, kind, noise_seed)
    acc = SampleAccumulator(models)
    counts = (*MC_SIZES, 400_000) if draw in (7, 8) and seed == 1 else MC_SIZES
    previous, diagnostics, geometry, vectors = {}, [], [], []
    key = dict(n=n, kind=kind, draw=draw, seed=seed)
    for total in counts:
        while acc.total < total:
            acc.add(schedule.noise(schedule.source, 1000))
        for j, (method, phase) in enumerate(zip(methods, phases)):
            truth = acc.gradient(j)
            m, s = logit_moments[j]
            flags = PATHS if phase == 0 else (method,)
            for h, layer in enumerate(LAYERS):
                old = previous.get((j, h))
                change = (dict(mc_previous_cosine=alignment(old, truth[h])["cosine"],
                               mc_relative_change=norm(old-truth[h])/norm(truth[h]))
                          if old is not None else dict(mc_previous_cosine=None, mc_relative_change=None))
                for stage, grads in zip(STAGES, formulas[j]):
                    a = alignment(grads[h], truth[h])
                    diagnostics.extend(dict(**key, trajectory=tr, phase=phase, layer=layer, stage=stage,
                                            samples=total, noise_seed=noise_seed, **a, **change) for tr in flags)
                previous[j, h] = truth[h]
            if total == MC_SIZES[-1]:
                numbers, (emp_m, emp_s) = empirical_decomposition(
                    np.asarray(acc.block_ce)[:, j], np.asarray(acc.block_mean)[:, j],
                    np.asarray(acc.block_second)[:, j], m, s)
                geometry.extend(dict(**key, trajectory=tr, phase=phase, samples=total, **numbers) for tr in flags)
                vectors.append(dict(trajectory="shared" if phase == 0 else method, phase=phase,
                                    m=m.tolist(), S=s.tolist(), empirical_m=emp_m.tolist(), empirical_S=emp_s.tolist()))
    return {"gradients": diagnostics, "logit_decomposition": geometry}


def extra_moments(n, k, d, seed):
    models = trajectory_models(n, k, "F4", d, seed, (50, 100))
    x, y = dense.train_inputs(n, d)
    law = f.gaussian(x, y, k)
    schedule = mn.UnivSchedule(x, y, k, 100_000 + 1000*d + 10*seed + n)
    weights = [[getattr(m, nm).astype(float) for nm in f.PARAMS] for m in models]
    blocks = [[], []]
    for _ in range(MC_SIZES[-1] // 1000):
        images = schedule.noise(schedule.source, 1000).astype(float)
        for j, (w, b, v, c) in enumerate(weights):
            z = np.maximum(images @ w + b, 0.) @ v + c
            ce, _ = probabilities(z)
            blocks[j].append((ce.mean(), z.mean(0), z.T @ z / len(z)))
    rows, vectors = [], []
    for model, phase, series in zip(models, (50, 100), blocks):
        m, s = moments(model, law, False)[:2]
        ce, first, second = (np.asarray(part) for part in zip(*series))
        numbers, (em, es) = empirical_decomposition(ce, first, second, m, s)
        rows.append(dict(n=n, kind=k, draw=d, seed=seed, trajectory="F4", phase=phase,
                         samples=MC_SIZES[-1], **numbers))
        vectors.append(dict(phase=phase, m=m.tolist(), S=s.tolist(), empirical_m=em.tolist(),
                            empirical_S=es.tolist()))
    return {"logit_decomposition": rows}


def group_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


@lru_cache(maxsize=30)
def t_factor(draws):
    return float(stats.t.ppf(.975, draws - 1)) / np.sqrt(draws)


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("A draw-level interval needs at least two finite observations")
    center = float(v.mean())
    half = float(t_factor(len(v)) * v.std(ddof=1))
    return center, center-half, center+half


def store_interval(row, name, values):
    val, lo, hi = values
    row[name], row[name+"_low"], row[name+"_high"] = float(val), float(lo), float(hi)


BOOT = 5000


@lru_cache(maxsize=30)
def bootstrap_indices(n):
    return np.random.default_rng(41129).integers(n, size=(BOOT, n))


def draw_summary(rows, groups, columns, median=False):
    out = []
    for key, bucket in group_rows(rows, groups).items():
        by_draw = group_rows(bucket, ("draw",))
        ids = sorted(by_draw)
        x = np.asarray([[[r[c] for c in columns] for r in by_draw[d]] for d in ids], dtype=float)
        result = dict(zip(groups, key), draws=len(ids), observations=len(bucket))
        for j, name in enumerate(columns):
            values = x[:, :, j]
            if median:
                samples = values[bootstrap_indices(len(ids))]
                bs = np.median(samples.reshape(BOOT,-1), axis=1)
                ci = (np.median(values), *np.quantile(bs, [.025, .975]))
            else:
                ci = mean_ci(values.mean(axis=1))
            store_interval(result, name, ci)
        out.append(result)
    return out


def also_pooled(rows):
    return list(rows) + [dict(r, n=0, kind="all") for r in rows]


def rank_points(gradients, individuals, cfg, trajectories=(*PATHS, "own")):
    score = {(r["n"],r["kind"],r["draw"],r["seed"],r["method"]): r["errors"] for r in individuals}
    fixed = {}
    keys = ("n","kind","draw","seed","trajectory","layer","stage")
    for key, group in group_rows(gradients, keys).items():
        group.sort(key=lambda r: r["phase"])
        if [r["phase"] for r in group] != list(PHASES):
            raise ValueError(f"Missing phase {key}")
        # Trapezoidal weights use fractions of the actual number of updates.
        t = np.array(PHASES) / 100
        cos = np.array([r["cosine"] for r in group])
        norm_closeness = -np.abs(np.log([r["norm_ratio"] for r in group]))
        fixed[key] = np.array([np.trapezoid(cos,t), np.trapezoid(norm_closeness,t)])
    rows = []
    for n, k in cfg["diagnostic_cells"]:
        for draw, (before, after), layer, trajectory_ in itertools.product(
                cfg["diagnostic_draws"], zip(STAGES, STAGES[1:]), LAYERS, trajectories):
            deltas, acc = [], []
            for seed in cfg["seeds"]:
                head = n, k, draw, seed
                path_a, path_b = (after, before) if trajectory_ == "own" else (trajectory_, trajectory_)
                deltas.append(fixed[(*head, path_a, layer, after)] - fixed[(*head, path_b, layer, before)])
                acc.append(score[(*head,before)] - score[(*head,after)])
            cos, size = np.mean(deltas,axis=0)
            rows.append(dict(n=n, kind=k, draw=draw, contrast=after+"-"+before, trajectory=trajectory_,
                             layer=layer, cosine_gain=float(cos), norm_closeness_gain=float(size),
                             accuracy_gain_pp=sum(acc)/(100*len(acc))))
    return rows


def spearman_rows(x, y):
    a, b = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    denom = np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))
    return np.divide((a*b).sum(axis=-1), denom, out=np.full(denom.shape, np.nan), where=denom > 0)


def rank_summary(rows):
    result = []
    keys = ("contrast", "trajectory", "layer")
    for group, bucket in group_rows(rows, keys).items():
        by_draw = group_rows(bucket, ("draw",))
        ordered = [sorted(by_draw[d], key=lambda r:(r["n"],r["kind"])) for d in sorted(by_draw)]
        y = np.array([[r["accuracy_gain_pp"] for r in pair] for pair in ordered])
        for name in ("cosine_gain", "norm_closeness_gain"):
            x = np.array([[r[name] for r in pair] for pair in ordered])
            rho = float(stats.spearmanr(x.ravel(), y.ravel()).statistic)
            bs = []
            for ids in np.array_split(bootstrap_indices(len(ordered)), 25):
                bs.extend(spearman_rows(x[ids].reshape(len(ids),-1), y[ids].reshape(len(ids),-1)))
            interval = np.nanquantile(bs,[.025,.975])
            result.append(dict(zip(keys,group), metric=name, draws=len(ordered), cells=y.shape[1],
                               points=y.size, rho=rho, rho_low=interval[0], rho_high=interval[1],
                               valid_bootstrap=int(np.isfinite(bs).sum())))
    return result
