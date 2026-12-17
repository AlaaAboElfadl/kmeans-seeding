# One-command build and verification script for Windows (MSYS2 UCRT64)
$ErrorActionPreference = "Stop"
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "=== [1/3] Building Release Binary (-O3 -march=native) ===" -ForegroundColor Cyan
if ((Get-Command cmake -ErrorAction SilentlyContinue) -and (Get-Command ninja -ErrorAction SilentlyContinue)) {
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    cmake --build build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "CMake/Ninja not found; building directly with g++ (-O3 -march=native -pthread)..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path "build" | Out-Null
    g++ -std=c++17 -O3 -march=native -DNDEBUG -pthread -Wall -Wextra -Iinclude src/dataset.cpp src/seeding.cpp src/lloyd.cpp src/baseline_mlpack.cpp src/main.cpp -o build/kmeans_bench.exe -lpsapi
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    g++ -std=c++17 -O3 -march=native -DNDEBUG -pthread -Wall -Wextra -Iinclude src/dataset.cpp src/seeding.cpp src/lloyd.cpp src/baseline_mlpack.cpp tests/test_correctness.cpp -o build/test_correctness.exe -lpsapi
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n=== [2/3] Running C++ Correctness Suite ===" -ForegroundColor Cyan
.\build\test_correctness.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [3/3] Cross-Checking Lloyd & Elkan vs. scikit-learn ===" -ForegroundColor Cyan
python scripts/verify_vs_sklearn.py --bin .\build\kmeans_bench.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nAll build and verification checks PASSED!" -ForegroundColor Green
