#!/usr/bin/env bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONOPTIMIZE=0
for check in setup moments timing equivalence limits discussion figures; do
    "${PYTHON:-python3}" -B "$here/$check.py" "$@"
done
echo "PASS: all seven checks"
