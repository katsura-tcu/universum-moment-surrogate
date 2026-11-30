"""Verify MNIST training and validation image identities after fetching the data."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mnist_run as mn
import numpy as np

def digest(ids):
    return hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()

hashes = json.loads((ROOT / "configs/mnist/draw_hashes.json").read_text())
for label, expected in hashes["image_set_sha256"].items():
    n, draw = label.split("/d")
    ids = mn.split_ids(mn.DEFAULT_ROOT, int(draw), mn.PIX_EXTRA_SIZES)
    actual = digest(np.sort(ids[int(n)]))
    if actual != expected or digest(ids["validation"]) != hashes["validation_id_sha256"]:
        raise ValueError(f"Split identity mismatch for {label}")
print(f"PASS: {len(hashes['image_set_sha256'])} MNIST draw/size hashes and the fixed validation split")
