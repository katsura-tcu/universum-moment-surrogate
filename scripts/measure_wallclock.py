"""Wall-clock measurements for Section 3.7. Run with the experiment venv and -B."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from itertools import repeat
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "src"
PROCFS = Path(os.environ.get("PROCFS_ROOT", Path(Path.cwd().anchor) / "proc"))
sys.path.insert(0, str(SOURCE))
sys.dont_write_bytecode = True
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
os.environ.update(dict.fromkeys(THREADS, "1"))
ORIGINAL_GPU = os.environ.get("CUDA_VISIBLE_DEVICES")
N, DRAW, SEED = 1000, 7, 1
WARM, COUNT, REPS = 20, 200, 5
METHODS = ("noise50", "noise500", "stage2", "stage3", "stage4")
CELLS = [f"{law}/{method}" for method in METHODS for law in "PF"]
SCOPES = ("prepared_gradient", "aux_update", "training_step")
DEFINITIONS = {
    "prepared_gradient": "Fixed initial model and prepared noise batch or fitted law. "
        "Sampled arms call the experiment's pixel_gradient (gradient only); closed forms "
        "return objective and gradients. Excludes sampling, parameter writes and supervised work.",
    "aux_update": "Within training: production auxiliary update, including fresh sample "
        "generation and both layers' SGD writes. Excludes supervised work and one-time setup.",
    "training_step": "Elapsed loop time for gathering the labeled batch, supervised SGD, "
        "and the auxiliary update, including fresh noise. Order generation, initialization, "
        "fitting, Stage 4 cache construction and scoring are outside the clock.",
}


def timestamp():
    return datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds")


def describe(values):
    mid = median(values)
    return dict(median=mid, min=min(values), max=max(values),
                relative_span=(max(values) - min(values)) / mid)


def pin_cpu():
    topology = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    cores = {}
    for line in topology.splitlines():
        if not line.startswith("#"):
            cpu, core, socket = map(int, line.split(","))
            cores.setdefault((socket, core), []).append(cpu)

    def counters():
        stats = {}
        for line in (PROCFS / "stat").read_text().splitlines():
            name, *fields = line.split()
            if name.startswith("cpu") and name[3:].isdigit():
                ticks = list(map(int, fields[:8]))
                stats[int(name[3:])] = (sum(ticks), sum(ticks[3:5]))
        return stats

    a = counters()
    time.sleep(1)
    b = counters()
    busy = {i: 1 - (b[i][1] - idle) / max(1, b[i][0] - total)
            for i, (total, idle) in a.items()}
    allowed = os.sched_getaffinity(0)
    candidates = [(sum(busy[i] for i in siblings), busy[cpu], cpu, siblings)
                  for siblings in cores.values() for cpu in siblings if cpu in allowed]
    _, _, cpu, siblings = min(candidates)
    os.sched_setaffinity(0, {cpu})
    return dict(cpu=cpu, siblings=siblings, original_affinity=sorted(allowed),
                physical_cores=len(cores), logical_cpus=len(busy), busy_fraction_1s=busy)


def cnn_worker():
    # Use an isolated process for the CUDA benchmark and its thread settings.
    import bridge_formula as bridge
    import torch

    if not torch.cuda.is_available():
        return dict(skipped="CUDA unavailable to the archived CUDA-graph benchmark")
    bridge.configure()
    device = torch.device("cuda")
    methods = ("sample", "conv_closed")
    raw = {m: [] for m in methods}
    for rep in range(REPS):
        for m in (methods if rep % 2 == 0 else methods[::-1]):
            seconds = bridge.cost_benchmark(m, "M2", (3, 32, 32), "full", "P", device)
            raw[m].append(seconds * 1000)
    return dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                cuda=torch.version.cuda, unit="ms/pair",
                definition="bridge_formula.cost_benchmark: static supervised and auxiliary "
                "forward/backward on synthetic CIFAR-10-shaped inputs. Full sample-moment "
                "(50 images) or baseline closed-form propagation, no optimizer or sampling "
                "in timed graph. Each outer value is the original median of three synchronized "
                "blocks of 80 (sample) or 15 (closed) graph replays.",
                raw=raw, summary={m: describe(v) for m, v in raw.items()})


if __name__ == "__main__" and sys.argv[1:] == ["--cnn-worker"]:
    print(json.dumps(cnn_worker()))
    sys.exit(0)

import univ_out as out
from univ_out import dense, f, mn, np
import scipy
from threadpoolctl import threadpool_info

KERNELS = {"stage2": f.formula, "stage3": dense.stage3, "stage4": out.stage4}
BATCHES = {"noise50": 50, "noise500": 500}


def once(function, *args):
    start = clock()
    result = function(*args)
    return result, (clock() - start) / 1e6


def setup(x, y):
    laws, samples, times = {}, {}, {}
    for law in "PF":
        laws[law], times[f"closed_fit_{law}"] = once(f.gaussian, x, y, law)
        schedule, times[f"sampler_init_{law}"] = once(mn.UnivSchedule, x, y, law, SEED)
        # Match the first archived block for 50 and the per-update draw for 500.
        samples[law, "noise50"] = next(mn.pix_batches(schedule, WARM)).copy()
        schedule = mn.UnivSchedule(x, y, law, SEED)
        samples[law, "noise500"] = schedule.noise(schedule.source, 500)
    _, times["stage4_contrast_basis"] = once(out.contrasts, 10)
    # Match both arguments of gaussian_ce's cached call, including power.
    _, times["stage4_sobol_nodes"] = once(out.nodes, 9, out.POWER)
    return laws, samples, times


def update_stream(method, law, x, y, kind, count):
    if method in BATCHES:
        sampler = mn.UnivSchedule(x, y, kind, SEED)
        return dense.noise_updates(sampler, count, BATCHES[method])
    if method == "stage2":
        return repeat(lambda model: f.aux_step(model, law, "F2c"), count)
    kernel = KERNELS[method]
    return repeat(lambda model: dense.apply_gradient(model, kernel(model, law)[1]), count)


def train_block(model, x, target, order, updates):
    aux_ns = 0
    start = clock()
    for ix in order:
        model.step(x[ix], target[ix], "digits")
        tick = clock()
        next(updates)(model)
        aux_ns += clock() - tick
    return aux_ns, clock() - start


def measure_cell(cell, x, y, target, order, laws, samples):
    kind, method = cell.split("/")
    model = mn.initialize(SEED)
    if method in BATCHES:
        grad = partial(dense.pixel_gradient, model, samples[kind, method])
    else:
        grad = partial(KERNELS[method], model, laws[kind])
    for _ in range(WARM):
        grad()
    tick = clock()
    for _ in range(COUNT):
        grad()
    kernel_ns = clock() - tick

    updates = update_stream(method, laws[kind], x, y, kind, len(order))
    train_block(model, x, target, order[:WARM], updates)
    aux_ns, total_ns = train_block(model, x, target, order[WARM:], updates)
    assert all(np.isfinite(getattr(model, p)).all() for p in f.PARAMS)
    return dict(zip(SCOPES, (kernel_ns, aux_ns, total_ns), strict=True))


def summaries(repetitions, cells):
    return {cell: {scope: describe([row[cell][scope] / (COUNT * 1e6) for row in repetitions])
                   for scope in SCOPES} for cell in cells}


def series(cells, offset, args):
    raw, orders = [], []
    for rep in range(REPS):
        shift = (rep + offset) % len(cells)
        order = cells[shift:] + cells[:shift]
        orders.append(order)
        raw.append({cell: measure_cell(cell, *args) for cell in order})
        print(f"Block {rep + 1}/{REPS} ({len(cells)} cells) complete", flush=True)
    return dict(orders=orders, raw_block_ns=raw, ms_per_update=summaries(raw, cells))


def archived_stream(kind, method, count):
    if method == "stage4":
        return out.trajectory(N, kind, "F4", DRAW, SEED)
    label = {"stage2": "F2c", "stage3": "F3", "noise50": "noise", "noise500": "NB"}[method]
    return dense.step_stream(N, kind, label, DRAW, SEED, count)


def check_trajectory(args):
    x, y, targets, order, laws, _ = args
    for cell in CELLS:
        kind, method = cell.split("/")
        measured, ref = mn.initialize(SEED), mn.initialize(SEED)
        updates = update_stream(method, laws[kind], x, y, kind, WARM)
        train_block(measured, x, targets, order[:WARM], updates)
        stream = archived_stream(kind, method, WARM)
        for _ in range(WARM):
            real, target, update = next(stream)
            ref.step(real, target, "digits")
            update(ref)
        for name in f.PARAMS:
            np.testing.assert_array_equal(getattr(ref, name), getattr(measured, name))


def run_full(cells, deadline, summary):
    total = mn.PIX_STEPS[N]
    forecast = sum(summary[c]["training_step"]["max"] for c in cells) * total / 1000
    if time.monotonic() + 1.5 * forecast + 10 >= deadline:
        return dict(skipped="Projected duration exceeds the remaining budget",
                    projected_seconds=forecast)
    elapsed = {}
    for cell in cells:
        kind, method = cell.split("/")
        tick = clock()
        model = mn.initialize(SEED)
        steps = 0
        for real, target, update in archived_stream(kind, method, total):
            model.step(real, target, "digits")
            update(model)
            steps += 1
            if steps % 100 == 0 and time.monotonic() >= deadline - 5:
                return dict(stopped_at=[cell, steps], wall_ns=elapsed)
        elapsed[cell] = clock() - tick
        assert steps == total and all(np.isfinite(getattr(model, p)).all() for p in f.PARAMS)
        print(f"{cell} {total} steps: {elapsed[cell] / 1e9:.2f} s", flush=True)
    return dict(steps=total, repetitions=1, wall_ns=elapsed,
                definition="Archived training loop including model, ordering and per-draw "
                "law/sampler initialization; MNIST loaded and process-wide Stage 4 cache "
                "already populated. No evaluation, logging or checkpoint I/O in timed loop.")


def main():
    started = time.monotonic()
    deadline = started + 900
    stamp = timestamp()
    affinity = pin_cpu()
    load_before = os.getloadavg()
    cpu = next(line.split(":", 1)[1].strip() for line in (PROCFS / "cpuinfo").read_text()
               .splitlines() if line.startswith("model name"))
    pools = threadpool_info()
    assert pools and all(p["num_threads"] == 1 for p in pools)
    x, y = dense.train_inputs(N, DRAW)
    targets = mn.ONE_HOT[y]
    assert x.shape == (N, 784) and mn.BATCH == 50 and mn.LR == 0.08
    order = mn.pix_orders(N, COUNT + WARM, np.random.default_rng(SEED + 40))
    laws, samples, timing = setup(x, y)
    args = (x, y, targets, order, laws, samples)
    check_trajectory(args)
    primary = series(CELLS, 0, args)
    summary = primary["ms_per_update"].copy()
    flagged = [c for c in CELLS if any(v["relative_span"] > .20 for v in summary[c].values())]
    retry = series(flagged, 1, args) if flagged else None
    if retry:
        summary.update(retry["ms_per_update"])
    full = run_full(CELLS, deadline, summary)
    cpu_end, cpu_load = timestamp(), os.getloadavg()
    available = min(295, deadline - time.monotonic() - 5)
    cnn = dict(skipped="Insufficient remaining time for GPU benchmark")
    if available > 30:
        env = dict(os.environ, CUDA_CACHE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1")
        if ORIGINAL_GPU is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ORIGINAL_GPU
        try:
            proc = subprocess.run([sys.executable, "-B", __file__, "--cnn-worker"],
                                  capture_output=True, text=True, timeout=available, env=env)
            if proc.returncode == 0:
                cnn = json.loads(proc.stdout)
            else:
                cnn = dict(skipped="GPU benchmark failed", detail=proc.stderr[-2000:])
        except subprocess.TimeoutExpired:
            cnn = dict(skipped="GPU benchmark exceeded remaining time")
    end, load_after = timestamp(), os.getloadavg()
    host = dict(cpu=cpu, numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                affinity=affinity, threads={v: os.environ[v] for v in THREADS},
                threadpools=pools, started_jst=stamp, cpu_finished_jst=cpu_end, finished_jst=end,
                loadavg_before=load_before, loadavg_after_cpu=cpu_load, loadavg_after=load_after,
                elapsed_seconds=time.monotonic()-started)
    data = dict(environment=host, train_n=N, draw=DRAW, initialization_seed=SEED,
                shape=[784, 96, 10], labeled_batch=mn.BATCH, learning_rate=mn.LR,
                precision="float32 parameters, labeled and noise arrays; native float64 "
                "closed-form calculations and fitted statistics; P sampling draws float64 "
                "normals and F sampling draws float32 coefficients as in production.",
                warmup=WARM, updates_per_block=COUNT, repetitions=REPS, definitions=DEFINITIONS,
                supervised_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                trajectory_check="20 paired steps: all four parameter arrays matched exactly "
                "for each condition against the archived training stream.",
                setup_ms=timing, primary=primary, retry=retry, retry_cells=flagged,
                selected_ms_per_update=summary, full_training=full, cnn=cnn)
    dest = Path(os.environ.get("UNIVERSUM_OUTPUT", HERE.parent / "outputs")) / "timing"
    dest.mkdir(parents=True, exist_ok=True)
    data["environment"].pop("threadpools")
    (dest / "wallclock_results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(dest / "wallclock_results.json")


if __name__ == "__main__":
    main()
