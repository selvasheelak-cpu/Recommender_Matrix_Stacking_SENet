from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def copy_local(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"Copied dataset to: {destination}")
    print(f"SHA256: {sha256(destination)}")


def kaggle_download(dataset_or_competition: str, destination: Path) -> None:
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle CLI was not found. Install/configure Kaggle or use --source."
        )
    destination.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", dataset_or_competition,
           "-p", str(destination), "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Acquire a local or Kaggle-hosted Amazon review dataset."
    )
    p.add_argument("--source", type=Path, help="Existing local dataset file.")
    p.add_argument("--destination", type=Path, default=Path("amazon_reviews.csv"))
    p.add_argument("--kaggle-dataset", type=str, default=None,
                   help="Kaggle dataset slug, e.g. owner/dataset.")
    args = p.parse_args()

    if args.source:
        copy_local(args.source, args.destination)
    elif args.kaggle_dataset:
        kaggle_download(args.kaggle_dataset, args.destination.parent)
    else:
        p.error("Provide either --source or --kaggle-dataset.")


if __name__ == "__main__":
    main()
