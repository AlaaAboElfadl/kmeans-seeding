#!/usr/bin/env python3
"""
Master experiment runner for the k-means Seeding Study.
Runs:
  1. Tuning protocol (k-means|| r, l on training datasets ONLY)
  2. Main comparison across held-out datasets & multiple k values
     (including Equal-Time-Budget Multi-Start Random & mlpack C++ baseline)
  3. Scaling study (varying n and varying k for log-log plots)
  4. Ablation study (Standard vs Elkan Lloyd, OpenMP thread scaling)
"""

import argparse
import csv
import io
import json
import os
import platform
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def load_binary_dataset(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(), dtype=np.float64).reshape((n, d))
    return np.ascontiguousarray(arr)


def run_sklearn_baseline(
    ds_path: Path, k: int, repeats: int, algorithm: str, seed_start: int = 42
) -> pd.DataFrame:
    """
    Runs scikit-learn's compiled Cython/C++ KMeans (greedy k-means++ + Lloyd/Elkan)
    with single-thread fairness, warm-up, and identical seeds, excluding I/O.
    """
    X = load_binary_dataset(ds_path)
    n, d = X.shape
    ds_name = ds_path.stem

    # Warm-up run (limit OpenMP/BLAS to 1 thread for fair single-core baseline)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=300, tol=1e-6,
               algorithm=algorithm, random_state=seed_start + 99991).fit(X)

        rows = []
        for r in range(repeats):
            seed = seed_start + r
            t0 = time.perf_counter()
            km = KMeans(
                n_clusters=k, init="k-means++", n_init=1, max_iter=300, tol=1e-6,
                algorithm=algorithm, random_state=seed,
            )
            km.fit(X)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rows.append({
                "dataset": ds_name,
                "algorithm": f"sklearn_kpp_{algorithm}",
                "lloyd_variant": f"sklearn_{algorithm}",
                "n": n,
                "d": d,
                "k": k,
                "seed": seed,
                "threads": 1,
                "rounds": 0,
                "oversampling": 0.0,
                "seeding_time_ms": 0.0,
                "lloyd_time_ms": 0.0,
                "total_time_ms": elapsed_ms,
                "initial_sse": 0.0,
                "final_sse": float(km.inertia_),
                "iterations": int(km.n_iter_),
                "seeding_dist_evals": 0,
                "lloyd_dist_evals": 0,
                "total_dist_evals": 0,
                "num_candidates": k,
                "peak_memory_kb": 0,
            })
    return pd.DataFrame(rows)


def run_bench(bin_path: Path, args_list: list[str]) -> pd.DataFrame:
    cmd = [str(bin_path)] + args_list
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{proc.stderr}")
    return pd.read_csv(io.StringIO(proc.stdout))


def collect_metadata(bin_path: Path) -> dict:
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "binary": str(bin_path),
    }
    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["git_commit"] = git_rev
    except Exception:
        meta["git_commit"] = "not-a-git-repo"
    return meta


def run_tuning(bin_path: Path, data_dir: Path, out_dir: Path, repeats: int, threads: int) -> tuple[int, float]:
    print("\n=== [1/4] Parameter Tuning for k-means|| (Training Split Only) ===")
    train_datasets = [
        ("synth_imbalanced.bin", [25]),
        ("uci_pendigits.bin", [20]),
    ]
    frames = []
    for fname, ks in train_datasets:
        ds_path = data_dir / fname
        if not ds_path.exists():
            continue
        for k in ks:
            for r in (2, 5, 8):
                for ov in (0.5, 1.0, 2.0):
                    df = run_bench(bin_path, [
                        "--dataset", str(ds_path),
                        "--algo", "kmeans_parallel",
                        "--k", str(k),
                        "--rounds", str(r),
                        "--oversampling", str(ov),
                        "--threads", str(threads),
                        "--repeats", str(repeats),
                        "--warmup", "1",
                        "--seed", "100",
                    ])
                    frames.append(df)

    if not frames:
        print("No training datasets found; using default (r=5, l=2.0*k).")
        return 5, 2.0

    tuning_df = pd.concat(frames, ignore_index=True)
    tuning_df.to_csv(out_dir / "tuning_results.csv", index=False)

    # Select (r, l) minimizing median normalized SSE while staying fast
    summary = (
        tuning_df.groupby(["dataset", "rounds", "oversampling"])
        .agg(med_sse=("final_sse", "median"), med_time=("total_time_ms", "median"))
        .reset_index()
    )
    # Normalize SSE per dataset to best observed median
    best_per_ds = summary.groupby("dataset")["med_sse"].transform("min")
    summary["rel_sse"] = summary["med_sse"] / best_per_ds
    agg = (
        summary.groupby(["rounds", "oversampling"])
        .agg(mean_rel_sse=("rel_sse", "mean"), mean_time=("med_time", "mean"))
        .reset_index()
        .sort_values(["mean_rel_sse", "mean_time"])
    )
    print(agg.to_string(index=False))
    best_r = int(agg.iloc[0]["rounds"])
    best_ov = float(agg.iloc[0]["oversampling"])
    print(f"--> Selected tuned k-means|| params: r={best_r}, oversampling={best_ov}*k")
    return best_r, best_ov


def run_main_comparison(
    bin_path: Path,
    data_dir: Path,
    out_dir: Path,
    repeats: int,
    threads: int,
    tuned_r: int,
    tuned_ov: float,
    quick: bool,
    include_mlpack: bool,
) -> None:
    print("\n=== [2/4] Main Comparison (Held-Out Benchmarks) ===")
    if quick:
        held_out = [
            ("synth_separated.bin", [10, 25]),
            ("synth_overlapping.bin", [10, 25]),
            ("uci_shuttle.bin", [10, 25]),
        ]
    else:
        held_out = [
            ("synth_separated.bin", [10, 25, 50]),
            ("synth_overlapping.bin", [10, 25, 50]),
            ("uci_shuttle.bin", [10, 25, 50]),
            ("uci_letter.bin", [10, 26, 50]),
            ("uci_covertype_100k.bin", [10, 25, 50, 100]),
            ("mnist_784.bin", [10, 25]),
        ]

    frames = []
    for fname, ks in held_out:
        ds_path = data_dir / fname
        if not ds_path.exists():
            print(f"[SKIP] Missing {fname}")
            continue
        for k in ks:
            print(f"  Running {fname} (k={k})...", flush=True)
            # Core algorithms (single-threaded fair baseline + parallel k-means||)
            configs = [
                ("random", ["--algo", "random", "--threads", "1"]),
                ("kmeans++", ["--algo", "kmeans++", "--threads", "1"]),
                ("greedy_kmeans++", ["--algo", "greedy_kmeans++", "--threads", "1"]),
                ("kmeans_parallel_1t", [
                    "--algo", "kmeans_parallel", "--threads", "1",
                    "--rounds", str(tuned_r), "--oversampling", str(tuned_ov),
                ]),
                (f"kmeans_parallel_{threads}t", [
                    "--algo", "kmeans_parallel", "--threads", str(threads),
                    "--rounds", str(tuned_r), "--oversampling", str(tuned_ov),
                ]),
            ]
            if include_mlpack:
                configs.append(("mlpack_kpp_lloyd", ["--algo", "mlpack_kpp_lloyd"]))
                configs.append(("mlpack_fixed_kpp_lloyd", ["--algo", "mlpack_fixed_kpp_lloyd"]))
                configs.append(("mlpack_fixed_kpp_elkan", ["--algo", "mlpack_fixed_kpp_elkan"]))

            kpp_median_ms = None
            for label, extra in configs:
                df = run_bench(bin_path, [
                    "--dataset", str(ds_path),
                    "--k", str(k),
                    "--repeats", str(repeats),
                    "--warmup", "1",
                    "--seed", "42",
                ] + extra)
                df["algorithm"] = label
                frames.append(df)
                if label == "kmeans++":
                    kpp_median_ms = float(df["total_time_ms"].median())

            # Established compiled Cython/C++ reference baseline: scikit-learn (greedy k-means++)
            frames.append(run_sklearn_baseline(ds_path, k, repeats, "lloyd", seed_start=42))
            frames.append(run_sklearn_baseline(ds_path, k, repeats, "elkan", seed_start=42))

            # Equal-Time-Budget Multi-Start Random matching k-means++ median total time
            if kpp_median_ms is not None:
                df_mr = run_bench(bin_path, [
                    "--dataset", str(ds_path),
                    "--algo", "multi_random",
                    "--k", str(k),
                    "--budget-ms", f"{kpp_median_ms:.4f}",
                    "--repeats", str(repeats),
                    "--warmup", "1",
                    "--seed", "42",
                ])
                df_mr["algorithm"] = "multi_random_eq_time"
                frames.append(df_mr)

            # Incremental checkpoint after each (dataset, k) instance
            pd.concat(frames, ignore_index=True).to_csv(out_dir / "main_results.csv", index=False)

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out_dir / "main_results.csv", index=False)
        print(f"[OK] Wrote {out_dir / 'main_results.csv'}")


def run_scaling(
    bin_path: Path, out_dir: Path, repeats: int, threads: int, tuned_r: int, tuned_ov: float, quick: bool
) -> None:
    print("\n=== [3/4] Scaling Study (n-scaling and k-scaling for Log-Log Plots) ===")
    n_values = [2_000, 5_000, 10_000, 25_000, 50_000] if quick else [2_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]
    k_values = [10, 25, 50, 100] if quick else [10, 25, 50, 100, 200, 400]

    frames = []
    # A) Scaling with n (fixed d=16, k=30)
    for n in n_values:
        for label, extra in [
            ("random", ["--algo", "random", "--threads", "1"]),
            ("kmeans++", ["--algo", "kmeans++", "--threads", "1"]),
            ("kmeans_parallel_1t", ["--algo", "kmeans_parallel", "--threads", "1", "--rounds", str(tuned_r), "--oversampling", str(tuned_ov)]),
            (f"kmeans_parallel_{threads}t", ["--algo", "kmeans_parallel", "--threads", str(threads), "--rounds", str(tuned_r), "--oversampling", str(tuned_ov)]),
        ]:
            df = run_bench(bin_path, [
                "--synthetic", "imbalanced", "--n", str(n), "--d", "16", "--true-k", "30",
                "--k", "30", "--repeats", str(repeats), "--warmup", "1", "--seed", "42",
            ] + extra)
            df["algorithm"] = label
            df["sweep"] = "scale_n"
            frames.append(df)

    # B) Scaling with k (fixed n=20000, d=16)
    fixed_n = 15_000 if quick else 30_000
    for k in k_values:
        for label, extra in [
            ("random", ["--algo", "random", "--threads", "1"]),
            ("kmeans++", ["--algo", "kmeans++", "--threads", "1"]),
            ("greedy_kmeans++", ["--algo", "greedy_kmeans++", "--threads", "1"]),
            ("kmeans_parallel_1t", ["--algo", "kmeans_parallel", "--threads", "1", "--rounds", str(tuned_r), "--oversampling", str(tuned_ov)]),
            (f"kmeans_parallel_{threads}t", ["--algo", "kmeans_parallel", "--threads", str(threads), "--rounds", str(tuned_r), "--oversampling", str(tuned_ov)]),
        ]:
            df = run_bench(bin_path, [
                "--synthetic", "imbalanced", "--n", str(fixed_n), "--d", "16", "--true-k", str(k),
                "--k", str(k), "--repeats", str(repeats), "--warmup", "1", "--seed", "42",
            ] + extra)
            df["algorithm"] = label
            df["sweep"] = "scale_k"
            frames.append(df)

    pd.concat(frames, ignore_index=True).to_csv(out_dir / "scaling_results.csv", index=False)
    print(f"[OK] Wrote {out_dir / 'scaling_results.csv'}")


def run_ablations(
    bin_path: Path, data_dir: Path, out_dir: Path, repeats: int, max_threads: int, tuned_r: int, tuned_ov: float
) -> None:
    print("\n=== [4/4] Ablation Study (Lloyd Standard vs Elkan + OpenMP Thread Scaling) ===")
    frames = []
    ds_path = data_dir / "uci_shuttle.bin"
    base_input = ["--dataset", str(ds_path)] if ds_path.exists() else [
        "--synthetic", "imbalanced", "--n", "30000", "--d", "16", "--true-k", "50"
    ]

    # Ablation 1: Standard Lloyd vs Elkan Lloyd
    for lloyd_var in ("standard", "elkan"):
        for algo in ("random", "kmeans++", "greedy_kmeans++", "kmeans_parallel"):
            extra = ["--rounds", str(tuned_r), "--oversampling", str(tuned_ov)] if algo == "kmeans_parallel" else []
            df = run_bench(bin_path, base_input + [
                "--algo", algo, "--lloyd", lloyd_var, "--k", "50",
                "--threads", "1", "--repeats", str(repeats), "--warmup", "1", "--seed", "42",
            ] + extra)
            df["ablation"] = "lloyd_variant"
            frames.append(df)

    # Ablation 2: OpenMP thread scaling (1, 2, 4, 6) for k-means++ vs k-means||
    thread_counts = sorted(set([t for t in (1, 2, 4, max_threads) if t <= max_threads]))
    for t in thread_counts:
        for algo in ("kmeans++", "kmeans_parallel"):
            extra = ["--rounds", str(tuned_r), "--oversampling", str(tuned_ov)] if algo == "kmeans_parallel" else []
            df = run_bench(bin_path, base_input + [
                "--algo", algo, "--lloyd", "standard", "--k", "100",
                "--threads", str(t), "--repeats", str(repeats), "--warmup", "1", "--seed", "42",
            ] + extra)
            df["ablation"] = "thread_scaling"
            frames.append(df)

    pd.concat(frames, ignore_index=True).to_csv(out_dir / "ablation_results.csv", index=False)
    print(f"[OK] Wrote {out_dir / 'ablation_results.csv'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run k-means seeding experimental suite.")
    parser.add_argument("--bin", type=Path, default=Path("build/kmeans_bench.exe"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test run (5 repeats, smaller suite)")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-mlpack", action="store_true")
    args = parser.parse_args()

    repeats = args.repeats if args.repeats is not None else (5 if args.quick else 15)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = collect_metadata(args.bin)
    meta["quick_mode"] = args.quick
    meta["repeats"] = repeats
    meta["threads"] = args.threads
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    best_r, best_ov = run_tuning(args.bin, args.data_dir, args.out_dir, repeats=repeats, threads=args.threads)
    run_main_comparison(
        args.bin, args.data_dir, args.out_dir, repeats=repeats, threads=args.threads,
        tuned_r=best_r, tuned_ov=best_ov, quick=args.quick, include_mlpack=not args.no_mlpack,
    )
    run_scaling(args.bin, args.out_dir, repeats=repeats, threads=args.threads, tuned_r=best_r, tuned_ov=best_ov, quick=args.quick)
    run_ablations(args.bin, args.data_dir, args.out_dir, repeats=repeats, max_threads=args.threads, tuned_r=best_r, tuned_ov=best_ov)

    print("\nAll experiments finished cleanly!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
