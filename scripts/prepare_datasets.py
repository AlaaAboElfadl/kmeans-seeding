#!/usr/bin/env python3
"""
Download, preprocess, and serialize benchmark datasets to binary (.bin) format
for fast I/O-free benchmarking in C++.

Binary layout (little-endian):
    uint32 n
    uint32 d
    float64[n * d] (row-major)
"""

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_covtype, fetch_openml


def save_bin(path: Path, X: np.ndarray) -> None:
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, d))
        f.write(X.tobytes())
    mb = path.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved {path.name}: n={n:,}, d={d} ({mb:.2f} MiB)")


def standardize(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64, copy=False)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    return (X - mean) / std


def make_synthetic(n: int, d: int, true_k: int, mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if mode == "separated":
        spread, sigma = 60.0, 1.0
        weights = np.ones(true_k) / true_k
    elif mode == "overlapping":
        spread, sigma = 8.0, 3.5
        weights = np.ones(true_k) / true_k
    elif mode == "imbalanced":
        spread, sigma = 80.0, 1.0
        w = 1.0 / (np.arange(1, true_k + 1) ** 1.5)
        weights = w / w.sum()
    else:
        raise ValueError(f"Unknown synthetic mode: {mode}")

    centers = rng.uniform(-spread, spread, size=(true_k, d))
    choices = np.empty(n, dtype=np.int64)
    choices[:true_k] = np.arange(true_k)
    choices[true_k:] = rng.choice(true_k, size=n - true_k, p=weights)
    X = centers[choices] + rng.normal(0.0, sigma, size=(n, d))
    return X


def prepare_pendigits(data_dir: Path) -> None:
    out = data_dir / "uci_pendigits.bin"
    if out.exists():
        print(f"[SKIP] {out.name} already exists")
        return
    print("Downloading UCI PenDigits from OpenML...")
    ds = fetch_openml(name="pendigits", version=1, as_frame=False, parser="auto")
    save_bin(out, standardize(ds.data))


def prepare_letter(data_dir: Path) -> None:
    out = data_dir / "uci_letter.bin"
    if out.exists():
        print(f"[SKIP] {out.name} already exists")
        return
    print("Downloading UCI Letter Recognition from OpenML...")
    ds = fetch_openml(name="letter", version=1, as_frame=False, parser="auto")
    save_bin(out, standardize(ds.data))


def prepare_shuttle(data_dir: Path) -> None:
    out = data_dir / "uci_shuttle.bin"
    if out.exists():
        print(f"[SKIP] {out.name} already exists")
        return
    print("Downloading UCI Shuttle from OpenML...")
    ds = fetch_openml(name="shuttle", version=1, as_frame=False, parser="auto")
    save_bin(out, standardize(ds.data))


def prepare_covertype(data_dir: Path) -> None:
    out_sub = data_dir / "uci_covertype_100k.bin"
    out_full = data_dir / "uci_covertype_full.bin"
    if out_sub.exists() and out_full.exists():
        print(f"[SKIP] Covertype datasets already exist")
        return
    print("Downloading UCI Covertype via scikit-learn...")
    X, _ = fetch_covtype(return_X_y=True)
    X = standardize(X)
    save_bin(out_full, X)
    rng = np.random.default_rng(42)
    idx = rng.choice(X.shape[0], size=100_000, replace=False)
    save_bin(out_sub, X[idx])


def prepare_mnist(data_dir: Path) -> None:
    out = data_dir / "mnist_784.bin"
    if out.exists():
        print(f"[SKIP] {out.name} already exists")
        return
    print("Downloading MNIST (70,000 x 784) from OpenML...")
    ds = fetch_openml(name="mnist_784", version=1, as_frame=False, parser="auto")
    X = ds.data.astype(np.float64) / 255.0
    save_bin(out, X)


def prepare_synthetic_suite(data_dir: Path) -> None:
    specs = [
        ("synth_separated.bin", 30_000, 16, 25, "separated", 1001),
        ("synth_overlapping.bin", 30_000, 16, 25, "overlapping", 1002),
        ("synth_imbalanced.bin", 30_000, 16, 25, "imbalanced", 1003),
    ]
    for fname, n, d, tk, mode, seed in specs:
        out = data_dir / fname
        if out.exists():
            print(f"[SKIP] {out.name} already exists")
            continue
        X = make_synthetic(n, d, tk, mode, seed)
        save_bin(out, X)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare k-means benchmark datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--suite",
        choices=["synthetic", "quick", "all"],
        default="quick",
        help="synthetic: only synthetic; quick: synthetic + pendigits + shuttle; all: + letter, covertype, mnist",
    )
    args = parser.parse_args()

    prepare_synthetic_suite(args.data_dir)
    if args.suite in ("quick", "all"):
        prepare_pendigits(args.data_dir)
        prepare_shuttle(args.data_dir)
    if args.suite == "all":
        prepare_letter(args.data_dir)
        prepare_covertype(args.data_dir)
        prepare_mnist(args.data_dir)

    print("Dataset preparation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
