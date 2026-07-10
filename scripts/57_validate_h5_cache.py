#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def validate_dataset(dataset: h5py.Dataset) -> None:
    if dataset.size == 0:
        return
    index = tuple(-1 for _ in dataset.shape)
    dataset[index]


def validate_file(path: Path) -> None:
    with h5py.File(path, "r") as handle:
        datasets = []

        def collect(_name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append(obj)

        handle.visititems(collect)
        for dataset in datasets:
            validate_dataset(dataset)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate H5 cache structure and dataset tails.")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()

    files = []
    for root in args.roots:
        if root.is_file() and root.suffix == ".h5":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.h5")))

    failures = []
    for path in files:
        try:
            validate_file(path)
            print(f"OK {path}")
        except Exception as exc:
            failures.append((path, exc))
            print(f"BAD {path}: {type(exc).__name__}: {exc}")

    print(f"checked={len(files)} failed={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
