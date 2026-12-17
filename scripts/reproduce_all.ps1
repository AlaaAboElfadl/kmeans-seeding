# One-command full reproduction script (build -> verify -> datasets -> experiments -> tables & plots)
param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

& "$PSScriptRoot\build_and_test.ps1"

$suite = if ($Quick) { "quick" } else { "all" }
Write-Host "`n=== Preparing Datasets ($suite) ===" -ForegroundColor Cyan
python scripts/prepare_datasets.py --suite $suite
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Running Experiments ===" -ForegroundColor Cyan
if ($Quick) {
    python scripts/run_experiments.py --quick --bin .\build\kmeans_bench.exe
} else {
    python scripts/run_experiments.py --bin .\build\kmeans_bench.exe
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Generating Statistical Analysis, LaTeX Tables & Figures ===" -ForegroundColor Cyan
python scripts/analyze_results.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nReproduction complete! Check results/tables and results/figures." -ForegroundColor Green
