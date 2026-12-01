"""Replay one registered MNIST endpoint across sample sizes and independent streams."""
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "config.json").read_text())
EXPERIMENT = HERE / PLAN["experiment"]
sys.path.insert(0, str(EXPERIMENT))
from measure import evaluate, setup


def main():
    config = json.loads((EXPERIMENT / "config.json").read_text())
    point = PLAN["point"]
    with (EXPERIMENT / "convergence.csv").open() as stream:
        reference = {(int(row["N"]), int(row["mc_seed"])): row for row in csv.DictReader(stream)
                     if [int(row["n"]), row["law"], row["trajectory"], int(row["draw"]),
                         int(row["init"]), int(row["phase"])] == point}
    setup(config)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["n", "law", "trajectory", "draw", "init", "phase", "N", "Ng", "mc_seed",
                     "metric", "replay", "mc_se", "archived", "archived_se", "difference", "limit"])
    for size in PLAN["sample_sizes"]:
        for seed in PLAN["mc_seeds"]:
            row, _ = evaluate(point, config, size, seed)
            old = reference[size, seed]
            for metric in PLAN["metrics"]:
                se = metric + "_se"
                delta = row[metric] - float(old[metric])
                limit = 3 * math.hypot(row[se], float(old[se])) + 1e-9
                writer.writerow([*point, size, row["Ng"], seed, metric, row[metric], row[se],
                                 old[metric], old[se], delta, limit])
                if not abs(delta) <= limit:
                    raise ValueError(f"Replay mismatch for {size}, {seed}, {metric}: {delta}")


if __name__ == "__main__":
    main()
