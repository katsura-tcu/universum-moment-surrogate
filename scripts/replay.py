"""Replay archived training designs. Write one fresh result per row to standard output."""
import argparse
import csv
import itertools
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import mnist_run as mn
import univ_formula as formula
import univ_dense as dense
import univ_out as out

STUDIES = {
    "grid": "bridge/main/validation_grid",
    "selection": "mnist/regbase/results",
    "confirmation": "mnist/confirm/results",
    "dose": "mnist/dose/results",
    "subspace": "mnist/why/results",
    "projections": "mnist/why2/results",
    "pixel-baselines": "mnist/pixbase/results",
    "pixel-sweep": "mnist/pixsweep/results",
    "laws": "mnist/univ/results",
    "formula": "mnist/univ_formula/individuals",
    "spread": "mnist/univ_formula/supplement_individuals",
    "correlated": "mnist/univ_dense/individuals",
    "stage4": "mnist/univ_out/individuals",
    "factors": "mnist/univ_cond/individuals",
    "bridge": "bridge/formula/results",
    "new-draws": "bridge/formula_more/new_individuals",
    "cnn": "bridge/cnn_next/individuals",
    "architecture": "bridge/main/results",
    "pixel-bridge": "bridge/pix/results",
    "linear": "bridge/univ/linear",
    "input-stats": "bridge/univ/data_stats",
}


def score(model):
    _, _, x, labels = mn.load(mn.DEFAULT_ROOT)
    return len(labels) - model.measure(x, labels)["errors"]


def numpy_formula(row, steps=None):
    n, draw, seed = (int(row[k]) for k in ("n", "draw", "seed"))
    method, _, kind = row.get("panel", "").partition(":")
    method = row.get("method", method)
    kind = row.get("kind", kind) or "P"
    if steps is not None and steps > mn.PIX_STEPS[n]:
        raise ValueError("Requested epochs exceed the archived training budget")
    steps = steps or mn.PIX_STEPS[n]
    if method in ("F3", "F4", "NB"):
        stream = out.trajectory(n, kind, method, draw, seed)
    elif method == "noise":
        stream = dense.step_stream(n, kind, method, draw, seed, steps)
    elif method in ("NB100", "NBq"):
        x, y = dense.train_inputs(n, draw)
        sampler = mn.UnivSchedule(x, y, kind, seed)
        model = mn.initialize(seed)
        targets = mn.ONE_HOT[y]
        buffer = mn.np.empty((5000, x.shape[1]), dtype="float32") if method == "NB100" else None
        for ix in mn.pix_orders(n, steps, sampler.pos_rng):
            model.step(x[ix], targets[ix], "digits")
            if buffer is None:
                dense.pixel_step(model, sampler.noise(sampler.source, 500), True)
            else:
                dense.large_pixel_step(model, sampler, buffer)
        return score(model)
    else:
        model, _ = formula.train(n, kind, method, draw, seed, steps=steps)
        return score(model)
    model = mn.initialize(seed)
    for x, y, update in itertools.islice(stream, steps):
        model.step(x, y, "digits")
        update(model)
    return score(model)


@lru_cache(maxsize=1)
def bank(dataset, device):
    import torch
    import bridge_run as bridge
    return bridge.Bank(dataset, torch.device(device))


def torch_run(study, row, device):
    import bridge_run as bridge
    import bridge_formula as bf
    import bridge_cnn_next as cnn

    dataset = row.get("dataset", "CIFAR-10")
    model = row.get("model", "M2")
    n, draw, seed = (int(row[k]) for k in ("n", "draw", "seed"))
    data = bank(dataset, device)
    if (draw, n) not in data.samples:
        data.samples.clear()
    arm = row.get("arm", row.get("condition"))
    if study == "input-stats":
        return bridge.input_statistics(*data.sample(draw, n), data.mean, data.sd)
    if study == "linear":
        cfg = json.loads((ROOT / "configs/bridge/univ/config.json").read_text())
        fits = bridge.run_linear(data, draw, n, cfg)["linear"]
        return next(r["test_correct"] for r in fits if r["arm"] == arm)
    lr, wd = float(row["lr"]), float(row["wd"])
    net = bf.network(model, data.shape, seed, data.device)
    x, y = data.sample(draw, n)
    if study == "grid":
        import torch
        bridge.train(net, x, y, "base", lr, wd, draw, seed)
        if any(not torch.isfinite(param).all() for param in net.parameters()):
            return {"val_correct": None, "val_count": 5000, "status": "nonfinite_validation"}
        return {"val_correct": round(bridge.accuracy(net, data.val)["acc"]*5000), "val_count": 5000}
    if study in ("architecture", "pixel-bridge"):
        bridge.train(net, x, y, row["condition"], lr, wd, draw, seed,
                     noise_kind=row.get("arm", "original"))
    elif study == "cnn":
        kind = row["condition"]
        assigned = row["identity"] or arm
        archived = cnn.historical_arm(kind, assigned)
        if archived in ("base", "P", "original"):
            net = bf.reference_train(data, "M2", n, draw, seed, archived, lr, wd)
        elif archived:
            method, law, part = archived.split("-")
            bf.training_loop(net, x, y, method, law, part, lr, wd, draw, seed)
        else:
            rank = json.loads((ROOT / "configs/bridge/cnn_next/layer_ranking.json").read_text())["order"]
            refine = rank[:1] if arm == "top_pair" else rank if arm == "all_pair" else ()
            # The bounded-memory epoch stream reproduces the large CUDA noise bank.
            streamed = device == "cuda" and assigned in ("population", "large_sample") and kind != "zero_var"
            cnn.train_net(net, x, y, kind, assigned, draw, seed, refine=refine, streamed=streamed)
    elif arm in ("base", "original", "P"):
        net = bf.reference_train(data, model, n, draw, seed, arm, lr, wd)
    else:
        method, kind, part = arm.split("-")[:3]
        if study == "bridge":
            method, kind, part = (row[k] for k in ("method", "kind", "part"))
        bf.training_loop(net, x, y, method, kind, part, lr, wd, draw, seed,
                         noise_batch=int(row.get("noise_batch", 50)) or 50)
    return round(bridge.accuracy(net, data.test)["acc"] * len(data.test[1]))


def run(study, row, epochs, device):
    n, draw, seed = (int(row[k]) for k in ("n", "draw", "seed"))
    if study in ("formula", "spread", "correlated", "stage4"):
        return numpy_formula(row, n * epochs // mn.BATCH if epochs else None)
    if study == "factors":
        import univ_cond as cond
        name = row["cell"]
        setting = cond.settings().get(name)
        if setting is None:
            side, factors = name.split("_", 1)
            start, end = (cond.N, cond.T) if side == "N" else (cond.T, cond.N)
            setting = cond.switch(start, end, factors.split("+"))
        return cond.fit((name, setting, n, draw, seed, row["arm"], float(row["strength"])))["test_correct"]
    if study in ("selection", "confirmation", "dose"):
        reg = mn.Reg(*(float(row[k]) for k in ("wd", "ls", "dropout")))
        aux = row["source"], int(row["p"]), int(row["q"])
        metrics = mn.reg_fit(mn.DEFAULT_ROOT, n, draw, seed, reg, aux, int(row["cycles"]),
                             arrangement=row.get("arrangement"), loss=row.get("loss_type", "both"),
                             mix_weight=float(row["mix_weight"]) if row.get("mix_weight") else None)
        return metrics["count"] - metrics["errors"]
    if study in ("subspace", "projections"):
        p, q = (20, 160) if n == 100 else (1, 1)
        model, _, _ = mn.why_fit(mn.DEFAULT_ROOT, n, draw, seed, row["condition"], p, q,
                                 coefficient=float(row.get("coefficient") or 0))
        _, _, xt, yt = mn.load(mn.DEFAULT_ROOT)
        post = mn.why_projected_errors(model, xt, yt, mn.why_space(mn.DEFAULT_ROOT, n, draw).span)
        return {"test_correct": score(model), "test_count": len(yt), "post_correct": len(yt)-post}
    if study in ("pixel-baselines", "pixel-sweep", "laws"):
        cell = dict(row, n=n, real_steps=int(row["real_steps"]), eval_every=int(row["eval_every"]))
        if study == "laws":
            metrics, _ = mn.univ_fit(mn.DEFAULT_ROOT, cell, draw, seed)
        else:
            cell.update(p=int(row["p"]), q=int(row["q"]), **{k:float(row[k]) for k in ("wd","ls","dropout")})
            _, metrics, _ = mn.pix_fit(mn.DEFAULT_ROOT, cell, draw, seed, curves=False)
        return metrics["count"] - metrics["errors"]
    return torch_run(study, row, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE")
    parser.add_argument("--limit", type=int, help="Run the first N matching designs")
    parser.add_argument("--epochs", type=int, help="Shorten a NumPy formula run to N passes of labeled presentations")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="PyTorch backend")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or (args.epochs is not None and args.epochs < 1):
        parser.error("limit and epochs must be positive")
    if args.epochs and args.study not in ("formula", "spread", "correlated", "stage4"):
        parser.error("--epochs applies to the fixed-budget NumPy formula studies")
    if STUDIES[args.study].startswith("bridge/"):
        import bridge_formula
        bridge_formula.configure()
    with (ROOT / "results" / (STUDIES[args.study] + ".csv")).open() as stream:
        reader = csv.DictReader(stream)
        filters = {}
        for criterion in args.where:
            field, sep, value = criterion.partition("=")
            if not sep or field not in reader.fieldnames:
                parser.error(f"Invalid filter {criterion}. Fields: {reader.fieldnames}")
            filters[field] = value
        rows = (r for r in reader if all(r[k] == v for k,v in filters.items()))
        count = 0
        for row in itertools.islice(rows, args.limit):
            correct = run(args.study, row, args.epochs, args.device)
            if correct is None:
                raise ValueError("nonfinite evaluation")
            design = {k:row[k] for k in ("n","draw","seed","dataset","model","condition","cell","base","aux","panel","arm","method","kind","strength","lr","wd") if k in row}
            metrics = correct if isinstance(correct, dict) else {"test_correct": int(correct), "test_count": 10000}
            print(json.dumps(dict(study=args.study, **design, epochs_override=args.epochs, **metrics)), flush=True)
            count += 1
        if not count:
            parser.error("No design matches the filters")


if __name__ == "__main__":
    main()
