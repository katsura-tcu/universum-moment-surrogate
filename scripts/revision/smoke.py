"""Offline endpoint replay. Supply the local repository root as the argument."""
import csv, json, os, subprocess, sys, time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
with (root / "results/mnist/univ_formula/individuals.csv").open() as file:
    rows = [x for x in csv.DictReader(file) if (x["n"], x["draw"], x["seed"]) == ("1000","7","1")]
start = time.perf_counter()
for panel in ("plain","noise:P","noise:F","F2c:P","F2c:F"):
    expected, = [x for x in rows if x["panel"] == panel]
    command = [sys.executable, "-B", str(root/"scripts/replay.py"), "formula",
               "--where","n=1000","--where","draw=7","--where","seed=1","--where",f"panel={panel}"]
    t = time.perf_counter()
    run = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    result = json.loads(run.stdout)
    ok = (result["panel"] == panel and result["epochs_override"] is None and
          all(result[k] == expected[k] for k in ("n","draw","seed")) and
          result["test_correct"] == int(expected["correct"]) and
          result["test_count"] == int(expected["count"]) == 10000 and int(expected["real_steps"]) == 4000)
    print(json.dumps(dict(**result, expected=int(expected["correct"]), exit=run.returncode,
                          elapsed_s=round(time.perf_counter()-t,3), match=ok)), flush=True)
    if not ok:
        raise ValueError(panel)
print(json.dumps({"matches":5,"elapsed_s":round(time.perf_counter()-start,3)}))
