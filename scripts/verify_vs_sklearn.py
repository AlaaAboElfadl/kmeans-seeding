#!/usr/bin/env python3
"""
Cross-checks our C++ Lloyd's (standard & Elkan) implementation against
scikit-learn's KMeans using the EXACT same initial centers.
"""

import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def load_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(), dtype=np.float64).reshape((n, d))
    return arr.copy()


def save_bin(path: Path, X: np.ndarray) -> None:
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, d))
        f.write(X.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, required=True, help="Path to kmeans_bench executable")
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    centers_true = rng.uniform(-30, 30, size=(12, 10))
    labels_true = rng.integers(0, 12, size=2500)
    X = centers_true[labels_true] + rng.normal(0, 1.5, size=(2500, 10))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ds_path = tmp / "verify_ds.bin"
        init_path = tmp / "init_centers.bin"
        final_path = tmp / "final_centers.bin"
        save_bin(ds_path, X)

        for lloyd_variant in ("standard", "elkan"):
            cmd = [
                str(args.bin),
                "--dataset", str(ds_path),
                "--algo", "kmeans++",
                "--lloyd", lloyd_variant,
                "--k", "12",
                "--seed", "42",
                "--repeats", "1",
                "--warmup", "0",
                "--tol", "0.0",
                "--max-iter", "300",
                "--dump-init", str(init_path),
                "--dump-final", str(final_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln]
            header = lines[0].split(",")
            vals = lines[1].split(",")
            row = dict(zip(header, vals))
            cpp_sse = float(row["final_sse"])

            init_centers = load_bin(init_path)
            sk_algo = "lloyd" if lloyd_variant == "standard" else "elkan"
            km = KMeans(
                n_clusters=12,
                init=init_centers,
                n_init=1,
                max_iter=300,
                tol=0.0,
                algorithm=sk_algo,
            )
            km.fit(X)
            sk_sse = float(km.inertia_)

            rel_diff = abs(cpp_sse - sk_sse) / max(sk_sse, 1e-12)
            print(
                f"[{lloyd_variant:8s}] C++ SSE = {cpp_sse:.8f} | "
                f"sklearn SSE = {sk_sse:.8f} | rel_diff = {rel_diff:.3e}"
            )
            assert rel_diff < 1e-9, f"Mismatch between C++ ({lloyd_variant}) and scikit-learn!"

    print("\n[PASS] C++ Standard Lloyd & Elkan match scikit-learn to < 1e-9 relative error!")


if __name__ == "__main__":
    main()
