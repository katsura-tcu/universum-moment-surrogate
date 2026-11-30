"""Recompute fixed-weight measurements, including their training trajectories."""
import argparse
import csv
from pathlib import Path
from replay import ROOT, bank
import univ_out as out


def cnn_measurements(study, draw, law, state):
    import bridge_cnn_next as cnn
    import bridge_formula as bf
    import torch
    import json
    bf.configure()
    data = bank("CIFAR-10", "cuda")
    x, y = data.sample(draw, 1000)
    center, var = (v.double() for v in cnn.distribution(x, law))
    if study == "leakage":
        net = bf.network("M2", data.shape, 1, data.device)
        cnn.train_net(net, x, y, law, "population", draw, 1, streamed=True)
        # The original endpoint leakage probe used CPU FP64 and its own iid stream.
        net = net.cpu().double().eval()
        center, sd = center.cpu(), var.cpu().sqrt()
        rng = cnn.bridge.generator(935701 + draw)
        with torch.no_grad():
            batches = [net(cnn.noise_chunk(center, sd, cnn.MC_CHUNK, rng))
                       for _ in range(cnn.MC_N // cnn.MC_CHUNK)]
            zs, hs = zip(*batches)
            rows = cnn.position_audit(torch.cat(zs), torch.cat(hs))
        meta = dict(n=1000, condition=law, weights="population_e100", draw=draw, seed=1, samples=cnn.MC_N)
        return {"leakage": [dict(meta, **row) for row in rows]}
    if state == "initial":
        net = bf.network("M2", data.shape, 1, data.device)
    else:
        net = bf.reference_train(data, "M2", 1000, draw, 1, law if state == "noise" else "base", .03, .0005)
    net = net.double().eval()
    rank = json.loads((ROOT / "configs/bridge/cnn_next/layer_ranking.json").read_text())["order"]
    if study == "precision":
        return cnn.precision(net, center, var, draw, law, (128000,512000,2048000,8192000), rank)
    moments = center, var
    shapes, edges = cnn.layout(net, center.shape)
    truth, grads, losses, z, h = cnn.empirical(net, moments, draw)
    layers, _ = cnn.local_rows(net, truth, shapes, edges)
    penalties = []
    for stage, selected in (("legacy", ()), ("top_pair", rank[:1]), ("all_pair", rank)):
        rows, pen = cnn.fixed_evaluation(net, moments, truth, grads, losses, stage, selected, shapes, edges)
        layers.extend(rows)
        penalties.append(pen)
    meta = dict(n=1000, condition=law, weights=state, draw=draw, seed=1, samples=cnn.MC_N)
    return {"layers": [dict(meta, **row) for row in layers],
            "fixed_weights": [dict(meta, **row) for row in penalties]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("trajectory","logits","fixed","precision","leakage"))
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--law", default="P")
    parser.add_argument("--draw", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--state", choices=("initial","base","noise"), default="noise")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diagnostics")
    args = parser.parse_args()
    if args.study in ("trajectory","logits"):
        draw = args.draw if args.draw is not None else 7
        function = out.diagnose if args.study == "trajectory" else out.extra_moments
        result = function(args.n, args.law, draw, args.seed)
    else:
        draw = args.draw if args.draw is not None else 1
        if args.n != 1000 or args.seed != 1 or args.law not in ("P","original"):
            parser.error("CNN fixed-weight measurements use 1000 images, seed 1 and P or original")
        if args.study in ("leakage","precision") and args.state != "noise":
            parser.error("--state only varies for fixed")
        result = cnn_measurements(args.study, draw, args.law, args.state)
    directory = args.output / f"{args.study}-{args.n}-{args.law}-{draw}-{args.seed}-{args.state}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        path = directory / (name + ".csv")
        with path.open("w", newline="") as stream:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)
        print(path, len(rows))


if __name__ == "__main__":
    main()
