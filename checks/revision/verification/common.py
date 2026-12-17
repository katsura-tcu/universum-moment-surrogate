"""Local read-only production imports, result writers and frozen tolerances."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPRO = Path(os.environ['REPRO']).resolve()
os.environ.setdefault('UNIVERSUM_DATA', str(REPRO / 'data'))
sys.path.insert(0, str(REPRO / 'src'))
import numpy as np
import mnist_run as mn
import univ_formula as prod


def model(theta):
    return mn.Model(*(theta[k].T.copy() for k in prod.PARAMS))


def compare(a, b, derivative=False):
    atol, rtol = (1e-7, 1e-5) if derivative else (1e-11, 1e-10)
    err = abs(a - b)
    limit = atol + rtol * max(abs(a), abs(b))
    return float(err), float(limit), bool(np.isfinite(err) and err <= limit)


def save(name, rows):
    with (HERE / name).open('w', newline='', encoding='utf8') as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(path):
    with (HERE / path).open(newline='', encoding='utf8') as fp:
        return list(csv.DictReader(fp))


def digest(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def metadata(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def checkrow(key, purpose, ref, shared, inputs, seed, errors, rule, status, evidence):
    return dict(zip(('Check ID', 'Purpose', 'Reference method', 'Shared with training code', 'Input', 'seed', 'Error', 'Criterion',
                     'Outcome', 'Evidence', 'Checked by', 'Changes'),
                    (key, purpose, ref, shared, inputs, seed, errors, rule, status, evidence,
                     'Automated check (Codex)', 'none'), strict=True))


def verdict(ok):
    return 'pass' if ok else 'fail'
