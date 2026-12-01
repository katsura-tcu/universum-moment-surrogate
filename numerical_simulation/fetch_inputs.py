"""Fetch the tagged release asset, or install a local copy, and verify its contents."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
REPOSITORY = "katsura-tcu/universum-moment-surrogate"
TAG = "v1.1.0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, manifest):
    for name, row in manifest.items():
        path = root / name
        if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            raise ValueError(f"Invalid size or digest for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="install an existing tar.gz offline")
    args = parser.parse_args()
    destination = Path(os.environ.get("UNIVERSUM_SIM_INPUTS", HERE.parent / "outputs/fixed-weight-inputs")).resolve()
    expected, filename = (HERE / "SHA256SUMS").read_text().split()
    with (HERE / "inputs.csv").open() as stream:
        manifest = {row["path"]: row for row in csv.DictReader(stream)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        if args.archive or not destination.exists():
            archive = args.archive
            if archive is None:
                subprocess.run(["gh", "release", "download", TAG, "--repo", REPOSITORY,
                                "--pattern", filename, "--dir", str(work)], check=True)
                archive = work / filename
            if digest(archive) != expected:
                raise ValueError(f"Archive SHA-256 mismatch for {archive}")
        if destination.exists():
            verify(destination, manifest)
        else:
            staging = work / "inputs"
            seen = set()
            with tarfile.open(archive, "r|gz") as bundle:
                for member in bundle:
                    name = member.name
                    if (name not in manifest or name in seen or not member.isfile()
                            or member.size != int(manifest[name]["bytes"])):
                        raise ValueError(f"Unexpected archive member {name}")
                    path = staging / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as output, bundle.extractfile(member) as source:
                        shutil.copyfileobj(source, output)
                    seen.add(name)
            if seen != manifest.keys():
                raise ValueError("The archive is missing expected members")
            verify(staging, manifest)
            staging.rename(destination)
    print(f"Verified {len(manifest)} inputs in {destination}")


if __name__ == "__main__":
    main()
