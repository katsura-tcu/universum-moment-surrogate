"""Plot the first six MNIST images and sampled inputs from one study draw."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

import mnist_run as mn


N, DRAW, SEED, EXAMPLES = 1000, 7, 1, 6
LAWS = {
    "G": "Pooled",
    "P": "Pixelwise",
    "F": "Full",
    "W": "Within-class",
    "B": "Between-class",
}


def sample_rows(raw_dir):
    images, labels, _, _ = mn.load(raw_dir)
    ids = mn.split_ids(raw_dir, DRAW)[N]
    train, targets = images[ids], labels[ids]
    rows = [("MNIST digits", train[:EXAMPLES])]
    for law, name in LAWS.items():
        if law in ("W", "B"):
            schedule = mn.UnivSchedule(train, targets, law, SEED)
        else:
            schedule = mn.PixelSchedule(train, law, SEED)
        # The archived runs generate a whole block before yielding batches of 50.
        first_batch = next(mn.pix_batches(schedule, mn.PIX_STEPS[N]))
        rows.append((f"{law}   {name}", first_batch[:EXAMPLES]))
    print("MNIST training IDs:", *ids[:EXAMPLES], " digit labels:", *targets[:EXAMPLES])
    return rows


def plot(rows, output_dir):
    plt.rcParams.update({"font.family": os.environ.get("UNIVERSUM_FONT", "Noto Sans CJK JP"), "font.size": 9,
                         "text.color": "#182a34", "pdf.fonttype": 3})
    tile, gap, left, pad = 0.46, 0.045, 1.18, 0.045  # inches
    width = left + EXAMPLES * tile + (EXAMPLES - 1) * gap + pad
    height = len(rows) * tile + (len(rows) - 1) * gap + 2 * pad
    fig = plt.figure(figsize=(width, height), facecolor="white")
    for index, (label, samples) in enumerate(rows):
        bottom = height - pad - tile - index * (tile + gap)
        fig.text((left - 0.10) / width, (bottom + tile / 2) / height, label,
                 ha="right", va="center")
        for col, sample in enumerate(samples):
            x = left + col * (tile + gap)
            ax = fig.add_axes((x / width, bottom / height, tile / width, tile / height))
            ax.imshow(sample.reshape(mn.SIDE, mn.SIDE), cmap="gray",
                      vmin=0, vmax=1, interpolation="none")
            ax.set_axis_off()
        print(label, hashlib.sha256(samples.tobytes()).hexdigest())
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "noise_examples_en.pdf", metadata={"CreationDate": None})
    fig.savefig(output_dir / "noise_examples_en.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist-root", type=Path, default=Path(mn.DEFAULT_ROOT))
    parser.add_argument("--output-dir", type=Path, default=REPO / "figures")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        plot(sample_rows(args.mnist_root), args.output_dir)
