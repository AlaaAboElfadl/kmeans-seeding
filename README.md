# k-means Seeding Algorithms: Experimental Study (C++)

Experimental algorithmics study evaluating **Random (Forgy)**, **k-means++**, **Greedy k-means++**, **k-means|| (Scalable k-means++, single-thread & OpenMP)**, **Equal-Time Multi-Start Random**, and **mlpack** C++ baselines across UCI, MNIST, and synthetic Gaussian benchmarks.

## Research Question
> *Is k-means++ worth its seeding cost over uniform random seeding and scalable k-means||, when evaluated by final clustering cost (SSE), Lloyd iterations, distance evaluations, and total wall-clock runtime across diverse real and synthetic datasets?*

## Project Structure
- `include/` & `src/`: C++17 implementations (`dataset`, `metrics` with AVX2+FMA SIMD, `parallel` OpenMP/`std::thread` backend, `seeding`, `lloyd` Standard & Elkan, `baseline_mlpack` stock & bug-fixed, CLI `kmeans_bench`)
- `tests/test_correctness.cpp`: Unit + statistical correctness suite (including D(x)^2 sampling verification & Elkan equivalence)
- `scripts/prepare_datasets.py`: Downloads UCI/MNIST benchmarks and generates synthetic datasets in fast binary format
- `scripts/verify_vs_sklearn.py`: Cross-checks C++ Lloyd & Elkan against `scikit-learn` on identical initial centers
- `scripts/run_experiments.py`: Runs tuning, main comparison (including `mlpack` & `scikit-learn` baselines), scaling sweeps, and ablations
- `scripts/analyze_results.py`: Computes medians/IQR, Wilcoxon signed-rank tests (instance-level & seed-level), Dolan–Moré performance profiles, LaTeX tables, and PDF/PNG figures
- `paper/`: Complete LIPIcs LaTeX manuscript (`main.tex` + `references.bib`) ready for Overleaf
- `presentation/`: 10-minute team slide deck (`.pptx`) and speaker notes split across 5 members

## Quick Start (Windows + MSYS2 UCRT64)

### One-Command Full Reproduction
```powershell
# Quick smoke test (builds, verifies correctness + vs scikit-learn, downloads quick datasets, runs experiments, generates tables & plots)
.\scripts\reproduce_all.ps1 -Quick

# Full paper benchmark suite (+ Letter, Covertype, MNIST)
.\scripts\reproduce_all.ps1
```

### Step-by-Step Commands

### 1. Build (Release with `-O3 -march=native` + OpenMP + mlpack)
```powershell
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 2. Run Correctness Tests
```powershell
.\build\test_correctness.exe
python scripts/verify_vs_sklearn.py --bin .\build\kmeans_bench.exe
```

### 3. Prepare Datasets & Run Experiments
```powershell
# Quick smoke test (synthetic + UCI PenDigits + UCI Shuttle)
python scripts/prepare_datasets.py --suite quick
python scripts/run_experiments.py --quick --bin .\build\kmeans_bench.exe
python scripts/analyze_results.py

# Full paper benchmark suite (+ Letter, Covertype 100k/Full, MNIST 70k x 784)
python scripts/prepare_datasets.py --suite all
python scripts/run_experiments.py --bin .\build\kmeans_bench.exe
python scripts/analyze_results.py
```
