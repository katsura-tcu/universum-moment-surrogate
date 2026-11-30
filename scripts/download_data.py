"""Download official train and test splits to the shared torchvision data directory."""
import argparse
import os
from pathlib import Path
from torchvision.datasets import CIFAR10, FashionMNIST, MNIST

datasets = {"MNIST": MNIST, "Fashion-MNIST": FashionMNIST, "CIFAR-10": CIFAR10}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("datasets", nargs="*", metavar="DATASET")
args = parser.parse_args()
root = Path(os.environ.get("UNIVERSUM_DATA", Path(__file__).resolve().parents[1] / "data"))
for name in args.datasets or datasets:
    if name not in datasets:
        parser.error(f"Unknown dataset {name}. Choose from {list(datasets)}")
    for train in (True, False):
        data = datasets[name](root=root, train=train, download=True)
        print(name, "train" if train else "test", len(data))
