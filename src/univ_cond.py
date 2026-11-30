"""Paired MNIST setting changes. All training updates use NumPy on CPU."""
import csv
import hashlib
import itertools
import math
import os
import time
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import special
from sklearn.model_selection import train_test_split
import bridge_run as bridge
import mnist_run as mn
import torch
import univ_formula as formula


ROOT = Path(__file__).resolve().parents[1]


OUT = ROOT / "results/mnist/univ_cond"


PARAMS = formula.PARAMS


VERSIONS = dict(position="pos_only", spread="spread_only", full="F2c")


@dataclass(frozen=True)
class Setting:
    standardize: bool = False
    lr: float = .08
    momentum: float = 0.
    decay: float = 0.
    updates: str = "numpy"
    weights: str = "numpy"
    biases: str = "numpy"
    pool: str = "numpy"
    draw_rule: str = "numpy"
    order: str = "numpy"
    real_math: str = "numpy"
    penalty_math: str = "numpy"
    noise_rng: str = "numpy"


N = Setting()


T = Setting(True, .1, .9, .0005, *("bridge",) * 9)


FACTORS = tuple(asdict(N))


FACTOR_ROWS = [
    ("standardize", "入力標準化", "画素を255で割る", "検証を除く55,000枚のチャンネル平均・標準偏差で標準化", "mnist_run.load / bridge_run.Bank.norm"),
    ("lr", "学習率", "0.08", "0.1", "digits.LR / bridge/formula/config.json: MNIST M1 1000"),
    ("momentum", "モメンタム", "0", "0.9、原画と補助の速度は独立、初速0", "digits.Model.step / bridge_run.make_optimizer, bridge_formula.training_loop"),
    ("decay", "重み減衰", "0", "0.0005、原画更新時に両行列・両バイアス", "mnist_run.regularized_step / bridge_run.make_optimizer"),
    ("updates", "更新回数", "原画4,000回（1,000枚で200周）", "100周（1,000枚で2,000回、100枚へ外挿すると200回）", "mnist_run.PIX_STEPS / bridge_run.EPOCHS"),
    ("weights", "初期重み", "He正規、標準偏差√(2/fan-in)、NumPy PCG64", "Linear既定の一様乱数 ±1/√fan-in、Torch CPU", "mnist_run.initialize / bridge_formula.network"),
    ("biases", "初期バイアス", "両層0", "両層ともLinear既定の一様乱数 ±1/√fan-in", "mnist_run.initialize / bridge_run.Network"),
    ("pool", "検証の分け方", "5,000枚をクラス比に比例・sklearn、残りはその抽出順", "各クラス500枚・NumPy、残りは元画像番号順", "mnist_run.split_ids / bridge_run.Bank"),
    ("draw_rule", "訓練抽出法", "sklearn層化、元のクラス比・100枚は1,000枚の部分集合", "各クラス同数を非復元抽出後に並べ替え、100枚は直接抽出", "mnist_run.split_ids / bridge_run.balanced"),
    ("order", "原画の並び順", "PCG64、初期値+40、1,000提示ごとに置換", "torch.randperm、31000+100×抽出+初期値、毎周置換", "mnist_run.pix_orders / bridge_formula.training_loop"),
    ("real_math", "標本勾配の演算順", "原画・ノイズの行列積の前に学習率を乗算", "行列積の後、SGDで学習率を乗算", "digits.Model.step / bridge_run.train_step"),
    ("penalty_math", "式の数値精度", "Pの統計と式・勾配はfloat64、更新先float32", "Pの統計・式・勾配はfloat32、標準偏差を二乗して式に渡す", "univ_formula.gaussian, formula / bridge_formula.fitted_inputs, dense_penalty"),
    ("noise_rng", "ノイズの乱数", "PCG64、初期値+20、倍精度標本を丸める", "Torch、41000+100×抽出+初期値、単精度。原報はCUDA、本実験はCPU", "mnist_run.PixelSchedule / bridge_run.MatchedNoise.fill"),
]


LABEL = {r[0]: r[1] for r in FACTOR_ROWS}


def switch(start, end, factors):
    return replace(start, **{k: getattr(end, k) for k in factors})


def settings():
    conditions = {"N": N, "T": T}
    for side, start, end in (("N", N, T), ("T", T, N)):
        for k in FACTORS:
            conditions[f"{side}_{k}"] = switch(start, end, [k])
    return conditions


def nsteps(setting, n):
    return mn.PIX_STEPS[n] if setting.updates == "numpy" else bridge.EPOCHS * n // mn.BATCH


@lru_cache(maxsize=2)
def split_pool(method):
    labels = mn.load(mn.DEFAULT_ROOT)[1]
    all_ids = np.arange(len(labels))
    if method == "numpy":
        return tuple(train_test_split(all_ids, test_size=5000, stratify=labels, random_state=1730))
    val = bridge.balanced(labels, 5000, 1730)
    return np.setdiff1d(all_ids, val), val


@lru_cache(maxsize=256)
def train_ids(n, draw, pool_method, draw_rule):
    labels = mn.load(mn.DEFAULT_ROOT)[1]
    pool, _ = split_pool(pool_method)
    seed = 1729 + 100 * (draw - 1)
    if draw_rule == "bridge":
        return bridge.balanced(labels, n, seed, pool)
    large, _ = train_test_split(pool, train_size=1000, stratify=labels[pool], random_state=seed)
    if n == 1000:
        return large
    small, _ = train_test_split(large, train_size=n, stratify=labels[large], random_state=seed + 2)
    return small


@lru_cache(maxsize=2)
def raw_bytes(test=False):
    key = "test_x" if test else "train_x"
    return mn.read_idx(Path(mn.DEFAULT_ROOT) / mn.FILES[key]).reshape(-1, mn.PIXELS)


@lru_cache(maxsize=2)
def normalization(method):
    raw = raw_bytes()
    pool, _ = split_pool(method)
    total = square = 0.
    for ids in np.array_split(pool, 100):
        block = raw[ids].astype(np.float64)
        total += block.sum()
        square += np.square(block).sum()
    count = len(pool) * raw.shape[1]
    mean = total / count
    return np.float32(mean), np.float32(np.sqrt(square / count - mean**2))


@lru_cache(maxsize=6)
def pixels(standardize, pool, test=False):
    if not standardize:
        return mn.load(mn.DEFAULT_ROOT)[2 if test else 0]
    mean, sd = normalization(pool)
    x = raw_bytes(test).astype(np.float32)
    x -= mean
    x /= sd
    return x


@lru_cache(maxsize=8)
def torch_initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = bridge.Network("M1", (1, 28, 28))
    return tuple(v.detach().numpy().copy(order="C") for layer in (net.linear, net.head)
                 for v in (layer.weight.T, layer.bias))


def initialize(setting, seed):
    model = mn.initialize(seed)
    if setting.weights == "bridge" or setting.biases == "bridge":
        for name, initial in zip(PARAMS, torch_initial(seed), strict=True):
            if (setting.weights if name.startswith("W") else setting.biases) == "bridge":
                getattr(model, name)[:] = initial
    return model


@lru_cache(maxsize=12)
def orders(n, steps, method, draw, seed):
    if method == "numpy":
        return mn.pix_orders(n, steps, np.random.default_rng(seed + 40))
    rng = bridge.generator(31000 + 100 * draw + seed)
    epochs = math.ceil(steps * mn.BATCH / n)
    order = np.concatenate([torch.randperm(n, generator=rng).numpy() for _ in range(epochs)])
    return order[:steps * mn.BATCH].reshape(steps, mn.BATCH)


def fitted(x, precision):
    if precision == "numpy":
        return formula.gaussian(x, None, "P")
    # Match float32 var_mean and its intervening square root. No training in Torch.
    variance, center = torch.var_mean(torch.from_numpy(x), dim=0, correction=0)
    return formula.Gaussian(center.numpy(), variance.sqrt().square().numpy())


def single_formula(model, law, arm):
    """Stage-2 loss and analytic adjoints, low-rank contraction in float32."""
    w, v = model.W1, model.W2
    h, k = v.shape
    mw = law.matrix[:, None] * w
    var = np.einsum("ij,ij->j", w, mw)
    mu = law.center @ w + model.b1
    sd = np.sqrt(var)
    t = np.divide(mu, sd, out=np.zeros_like(mu), where=sd > 0)
    gate = np.where(sd > 0, special.ndtr(t), mu > 0)
    shut = np.where(sd > 0, special.ndtr(-t), mu <= 0)
    density = np.where(sd > 0, np.exp(-.5 * t*t) * np.float32(1 / math.sqrt(2*math.pi)), 0)
    avg = mu * gate + sd * density
    rect_var = var * gate + avg * (mu * shut - sd * density)
    z = avg @ v + model.b2
    p = special.softmax(z)
    position, spread = arm != "spread", arm != "position"
    dz = p - 1/k if position else np.zeros_like(p)
    value = special.logsumexp(z - z.mean()) - np.float32(math.log(k)) + avg.var() if position else 0.
    if spread:
        directions = np.column_stack((v - (v @ p)[:, None], np.ones(h, np.float32)))
        coeff = np.append(p, np.float32(-2/h**2))
        gated = gate[:, None] * directions
        projected = mw @ gated
        sigma_gated = w.T @ projected
        ca_l = gate[:, None] * sigma_gated + (rect_var - gate**2 * var)[:, None] * directions
        per_direction = np.einsum("ij,ij->j", directions, ca_l)
        value += .5 * (coeff @ per_direction) + rect_var.mean()
        dz = dz + .5 * p * (per_direction[:k] - p @ per_direction[:k])
    dw2 = np.outer(avg, dz)
    u = v @ dz
    if position:
        u += (2/h) * (avg - avg.mean())
    pdf0 = np.divide(density, sd, out=np.zeros_like(sd), where=sd > 0)
    slope = u * gate
    if spread:
        dw2 += ca_l[:, :k] * p
        diagonal = (directions * directions) @ coeff
        diag_all = diagonal + 2/h
        r = (sigma_gated * directions) @ coeff - var * gate * diagonal
        slope += diag_all * avg * shut + r * pdf0
        dgate = np.divide(-t * pdf0, sd, out=np.zeros_like(sd), where=sd > 0)
        curvature = u * pdf0 + diag_all * (gate - avg * pdf0) + r * dgate
        cov_gradient = (projected * coeff) @ gated.T + mw * (curvature - diagonal * gate**2)
    else:
        cov_gradient = mw * (u * pdf0)
    return float(value), (cov_gradient + np.outer(law.center, slope), slope, dw2, dz)


def penalty(model, law, arm, precision):
    if precision == "numpy":
        return formula.formula(model, law, VERSIONS[arm])
    return single_formula(model, law, arm)


class Optimizer:
    """Stores velocities per stream. Decay is applied only by the real optimizer."""
    def __init__(self, model, setting, decay):
        self.params = tuple(getattr(model, k) for k in PARAMS)
        self.lr, self.momentum, self.decay = setting.lr, setting.momentum, decay
        self.velocity = tuple(np.zeros_like(w) for w in self.params) if self.momentum else ()

    def step(self, grads, prescaled=False):
        lr = 1. if prescaled else self.lr
        decay = self.decay * (self.lr if prescaled else 1.)
        for j, (param, grad) in enumerate(zip(self.params, grads, strict=True)):
            if decay:
                grad = grad + decay * param
            if self.momentum:
                buf = self.velocity[j]
                buf *= self.momentum
                buf += grad
                grad = buf
            param -= lr * grad


def sample_step(model, x, targets, aux, optimizer, setting, strength=1.):
    h, p = model.forward(x)
    dz = (p - targets) / len(x)
    dh = dz @ model.W2.T
    if aux:
        dh += 2 * mn.centered_features(h) / h.size
    dh *= h > 0
    if setting.real_math == "numpy":
        scale = setting.lr * strength
        grads = (scale * x.T @ dh, scale * dh.sum(0), scale * h.T @ dz, scale * dz.sum(0))
        optimizer.step(grads, prescaled=True)
    else:
        grads = (x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0))
        optimizer.step(grads if strength == 1 else tuple(strength * g for g in grads))


def noise_stream(x, setting, draw, seed, steps):
    if setting.noise_rng == "numpy":
        yield from mn.pix_batches(mn.PixelSchedule(x, "P", seed), steps)
    else:
        rng = bridge.generator(41000 + 100*draw + seed)
        matched = bridge.MatchedNoise(torch.from_numpy(x), "P")
        block = torch.empty_like(torch.from_numpy(x))
        for _ in range(math.ceil(steps * mn.BATCH / len(x))):
            matched.fill(block, rng)
            yield from block.numpy().reshape(-1, mn.BATCH, x.shape[1])


def train_arrays(setting, arm, x, labels, draw, seed, steps, strength=1.):
    model = initialize(setting, seed)
    real = Optimizer(model, setting, setting.decay)
    aux = Optimizer(model, setting, 0.) if arm != "base" else None
    law = fitted(x, setting.penalty_math) if arm in VERSIONS else None
    noise = noise_stream(x, setting, draw, seed, steps) if arm == "noise" else None
    targets = mn.ONE_HOT[labels]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for step, ix in enumerate(orders(len(x), steps, setting.order, draw, seed), 1):
            sample_step(model, x[ix], targets[ix], False, real, setting)
            if arm == "noise":
                sample_step(model, next(noise), mn.UNIFORM, True, aux, setting, strength)
            elif law is not None:
                _, grads = penalty(model, law, arm, setting.penalty_math)
                aux.step(grads if strength == 1. else tuple(strength * g for g in grads))
            if (step % 50 == 0 or step == steps) and not all(np.isfinite(p).all() for p in real.params):
                return model, step, False
    return model, steps, True


def measure(model, x, y):
    # Never interpret argmax of invalid logits as a correct classification.
    h = np.maximum(x @ model.W1 + model.b1, 0)
    z = h @ model.W2 + model.b2
    if not np.isfinite(z).all():
        return None
    return int((z.argmax(1) == y).sum())


def diagnostics(model, x):
    law = fitted(x, "numpy")
    w = model.W1.astype(float)
    mu = law.center @ w + model.b1
    sd = np.sqrt(np.einsum("i,ij,ij->j", law.matrix, w, w))
    avg = formula.theory.univariate(mu, sd)[3]
    z = avg @ model.W2 + model.b2
    return dict(b1_rms=float(np.sqrt(np.mean(model.b1.astype(float)**2))),
                mean_act_sd=float(avg.std()), output_position=float(special.logsumexp(z-z.mean()) - math.log(10)))


def fit(task):
    cell, setting, n, draw, seed, arm, strength = task
    start = time.perf_counter()
    _, labels, _, ty = mn.load(mn.DEFAULT_ROOT)
    ids = train_ids(n, draw, setting.pool, setting.draw_rule)
    pool, val = split_pool(setting.pool)
    data = pixels(setting.standardize, setting.pool)
    x, y = data[ids], labels[ids]
    steps = nsteps(setting, n)
    model, completed, ok = train_arrays(setting, arm, x, y, draw, seed, steps, strength)
    row = dict(cell=cell, n=n, draw=draw, seed=seed, arm=arm, strength=strength,
               steps=steps, checked_step=completed, status="nonfinite", train_correct=None,
               val_correct=None, test_correct=None, count=10000, val_count=len(val),
               b1_rms=None, mean_act_sd=None, output_position=None,
               draw_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
    if ok:
        train = measure(model, x, y)
        validation = measure(model, data[val], labels[val])
        test = measure(model, pixels(setting.standardize, setting.pool, True), ty)
        if None not in (train, validation, test):
            row.update(status="low_train" if train/n <= .20 else "ok", train_correct=train,
                       val_correct=validation, test_correct=test, **diagnostics(model, x))
    row["seconds"] = time.perf_counter() - start
    return row


def read_csv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def secondary_cells(ranked):
    cells = {}
    for side, start, end in (("N", N, T), ("T", T, N)):
        for k in (2, 3):
            for group in itertools.combinations(ranked[:3], k):
                cells[f"{side}_" + "+".join(group)] = switch(start, end, group)
    return cells


def plot_summary(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker
    from matplotlib.lines import Line2D
    import warnings
    family = os.environ.get("UNIVERSUM_FONT", font_manager.FontProperties(fname=font_manager.findfont("Noto Sans CJK JP")).get_name())
    plt.rcParams.update({"font.family":family,"font.size":14,"axes.labelsize":15,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False})
    data = {r["cell"]:r for r in tables["comparisons.csv"] if r["n"]==1000
            and r["strength"]==1 and r["arm"]=="position"}
    factors = ["", *FACTORS]
    legend = [Line2D([],[],marker="o",ms=8,linestyle="",color="#354251",label="95%区間がゼロを除く"),
              Line2D([],[],marker="o",ms=8,linestyle="",color="#354251",mfc="white",label="95%区間がゼロを含む")]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing from font")
        fig, axes = plt.subplots(1,2,figsize=(13.6,8.5),sharey=True)
        fig.subplots_adjust(left=.22,right=.97,bottom=.17,top=.83,wspace=.10)
        fig.text(.045,.962,"位置の項だけで正答率が変わる条件",fontsize=23,weight="bold",color="#152b40")
        fig.text(.045,.91,"MNIST・訓練1,000枚・20抽出　　点は平均利得、横線は95%区間です。左右で横軸の範囲が異なります。",fontsize=14)
        for ax, side, title, color in zip(axes,"NT",("NumPy 設定から一つ変える","PyTorch 設定から一つ戻す"),
                                          ("#006c80","#a34719"),strict=True):
            extremes = [0.]
            ax.set_title(title,fontsize=17,weight="bold",color=color,pad=12)
            ax.axhspan(-.46,.46,color="#e7edf1",zorder=0)
            ax.axvline(0,color="#455361",lw=1.3,ls="--")
            for j,k in enumerate(factors):
                r = data[side if not k else side+"_"+k]
                if r["mean"] is None:
                    ax.text(.02,j,"非有限",transform=ax.get_yaxis_transform(),va="center",color=color)
                    continue
                m,lo,hi = r["mean"],r["lo"],r["hi"]
                extremes.extend((lo,hi))
                ax.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt="o",color=color,elinewidth=1.7,
                            capsize=3.6,ms=7.5,mec=color,mew=1.7,mfc=color if lo>0 or hi<0 else "white")
            ax.tick_params(axis="y",length=0,pad=8)
            ax.grid(axis="y",alpha=.17)
            ax.set_axisbelow(True)
            ax.set_xlabel("補助なしに対する利得（pp）",labelpad=10)
            low,high = min(extremes),max(extremes)
            span = max(high-low,.1)
            ticks = ticker.MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]).tick_values(low-.04*span,high+.04*span)
            ax.set_xticks(ticks)
            ax.set_xlim(ticks[0]-.015*span,ticks[-1]+.015*span)
        axes[0].set_yticks(np.arange(len(factors)),["各端の基準",*[LABEL[k] for k in FACTORS]])
        axes[0].set_ylim(len(factors)-.45,-.65)
        fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.59,.025),frameon=False,ncol=2,fontsize=13)
        return fig
