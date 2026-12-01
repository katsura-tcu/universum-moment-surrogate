"""One-command replay of pilot, independent measurements, original entries and report."""
import os
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
env = os.environ.copy()
env.update(OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
if __name__ == "__main__":
    start = time.monotonic()
    for name in ("independent.py", "replay.py", "report.py"):
        subprocess.run([sys.executable, "-B", str(here/name)], env=env, check=True)
    print(f"Completed in {time.monotonic()-start:.1f} seconds.")
