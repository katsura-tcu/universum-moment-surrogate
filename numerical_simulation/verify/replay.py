"""Run original entry points as subprocesses in private writable output mounts."""
import csv
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = json.loads((HERE / "config.json").read_text())
OUTPUTS = {
    "exp1_toy": ["smoke"], "exp2_fc_decomp": ["smoke"],
    "exp3_stages": ["smoke", "stages", "pairs", "convergence", "convergence_pairs", "quantiles", "histograms"],
    "exp4_cnn": ["agreement", "local", "propagated", "shape", "loss", "gradient", "validity"],
    "exp5_grad": ["validation"],
}


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def compare(name, src, out, label):
    before, after = read(src / (label + ".csv")), read(out / (label + ".csv"))
    if name == "exp4_cnn" and "run" in before[0]:
        before = [r for r in before if r["run"] == "pilot"]
    assert len(before) == len(after) and len(after) > 0, label
    worst = changes = cells = 0
    for a, b in zip(before, after, strict=True):
        assert a.keys() == b.keys()
        for k, v in a.items():
            if k == "peak_cuda_reserved_bytes":
                continue
            cells += 1
            if b[k] != v:
                delta = abs(float(v) - float(b[k]))
                assert math.isfinite(delta)
                worst = max(worst, delta)
                changes += delta > 1e-9 + 1e-10 * abs(float(v))
    return dict(experiment=name, table=label, rows=len(after), cells=cells,
                max_abs_difference=worst, outside_tolerance=changes, exit_code=0)


def main():
    reports = []
    for name, outputs in OUTPUTS.items():
        src = ROOT / name
        out = HERE / ".runtime" / name
        out.mkdir(exist_ok=True, parents=True)
        (out / "figures").mkdir(exist_ok=True)
        for path in [*src.glob("*.py"), src / "config.json"]:
            shutil.copyfile(path, out / path.name)
        if name == "exp4_cnn":
            path = out / "config.json"
            cfg = json.loads(path.read_text())
            cfg["gpu_allocator_limit_bytes"] = CFG["allocator_cap_bytes"]
            path.write_text(json.dumps(cfg))
        entry = shlex.split(CFG["replays"][name])
        # Only this private copy can be written. Original source dependencies are read-only.
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
               "--bind", str(HERE), str(HERE), "--bind", str(out), str(src),
               "--chdir", str(ROOT), sys.executable, "-B", str(src / entry[0]), *entry[1:]]
        env = os.environ.copy()
        for k in ["TMPDIR","MPLCONFIGDIR","CUDA_CACHE_PATH","XDG_CACHE_HOME","TORCHINDUCTOR_CACHE_DIR"]:
            env[k] = str(HERE / ".runtime")
        env.update(OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(cmd, env=env, check=True)
        for label in outputs:
            reports.append(compare(name, src, out, label))
        print(name, "finished", flush=True)
    with (HERE / "replays.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    assert all(r["outside_tolerance"] == 0 for r in reports)


if __name__ == "__main__":
    main()
