$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "==> unit tests"
python -m unittest discover -s tests -t .

Write-Host "==> full pipeline (train -> calibrate -> evaluate)"
python run.py run --config configs/default.json --out results

Write-Host "==> done: results/summary.md"
