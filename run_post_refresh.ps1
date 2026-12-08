$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project virtual environment Python not found: $Python"
}

Write-Host "Running up to three research iterations on the frozen development cache..."
& $Python run_evolver.py --iterations 3 --sleep-sec 30 --use-cache --leverage 1.0
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
