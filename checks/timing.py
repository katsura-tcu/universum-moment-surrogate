"""Check the published timings against the raw repetition totals, without NumPy."""

import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
METHODS = ("noise50", "noise500", "stage2", "stage3", "stage4")
SCOPES = ("prepared_gradient", "aux_update", "training_step")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def displayed(value):
    return format(value, "#.3g").removesuffix(".")


def check():
    data = json.loads((HERE.parent / "results/timing/wallclock_results.json").read_text())
    host = data["environment"]
    n, warm, reps = (data[k] for k in ("updates_per_block", "warmup", "repetitions"))
    cells = {f"{law}/{method}" for law in "PF" for method in METHODS}
    require(n >= 200 and warm >= 20 and reps >= 5, "insufficient blocks or warm-up")
    require(set(data["selected_ms_per_update"]) == cells, "missing condition")
    require((n, warm, reps) == (200, 20, 5), "timing design")
    require(all(int(v) == 1 for v in host["threads"].values()), "thread count")
    flagged = set()
    for name in ("primary", "retry"):
        run = data[name]
        expected = cells if name == "primary" else flagged
        if not expected:
            require(run is None, "unexpected retest")
            continue
        require(run is not None and len(run["raw_block_ns"]) == reps, "missing repetitions")
        require(len(run["orders"]) == reps and
                (len(expected) == 1 or len(set(o[0] for o in run["orders"])) > 1),
                "missing interleaving")
        for order, row in zip(run["orders"], run["raw_block_ns"], strict=True):
            require(list(row) == order and set(order) == expected, "invalid block order")
        for cell in expected:
            for scope in SCOPES:
                values = [row[cell][scope] / (n * 1e6) for row in run["raw_block_ns"]]
                require(all(math.isfinite(v) and v > 0 for v in values), "invalid elapsed time")
                low, mid, high = min(values), median(values), max(values)
                stats = dict(min=low, median=mid, max=high, relative_span=(high-low)/mid)
                require(run["ms_per_update"][cell][scope] == stats,
                        f"raw times differ from {name}/{cell}/{scope} summary")
                if name == "primary" and stats["relative_span"] > .2:
                    flagged.add(cell)
    require(set(data["retry_cells"]) == flagged, "incorrect retest selection")
    for law in "PF":
        entries = []
        for method in METHODS:
            cell = f"{law}/{method}"
            run = data["retry" if cell in flagged else "primary"]
            stats = run["ms_per_update"][cell]
            require(stats == data["selected_ms_per_update"][cell], f"incorrect series for {cell}")
            aux = stats["aux_update"]
            entries.append(tuple(displayed(aux[k]) for k in ("median", "min", "max")))
        expected = {
            "P": [("0.439","0.437","0.464"),("4.04","4.04","4.27"),("0.357","0.357","0.386"),("1.37","1.37","1.47"),("1.55","1.54","1.71")],
            "F": [("0.769","0.747","0.775"),("7.24","7.16","7.42"),("1.42","1.41","1.42"),("2.43","2.42","2.58"),("2.75","2.60","2.76")],
        }
        require(entries == expected[law], f"{law} auxiliary-update medians/ranges")
        print(law, entries)
    for method, target in [("sample", "0.575"), ("conv_closed", "4.19")]:
        value = displayed(median(data["cnn"]["raw"][method]))
        require(value == target, f"CNN {method} median")
    print("PASS: all 10 CPU timing ranges and both GPU medians")
if __name__ == "__main__":
    try:
        check()
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        sys.exit(f"FAIL: {exc}")
