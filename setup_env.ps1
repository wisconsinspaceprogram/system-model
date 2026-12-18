# Creates this package's own Python environment in .venv (no other folder needed).
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1
# Then run with  .venv\Scripts\python.exe run_gui.py
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# rocketcea currently requires Python 3.12; prefer the py launcher to pick it.
$exe = $null
$pre = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 -c "pass" 2>$null
    if ($LASTEXITCODE -eq 0) { $exe = "py"; $pre = @("-3.12") }
}
if (-not $exe) {
    $ver = & python --version 2>&1
    if ("$ver" -notmatch "Python 3\.12") { throw "Python 3.12 not found (found: $ver). Install it from python.org." }
    $exe = "python"
}

if (-not (Test-Path .venv\Scripts\python.exe)) {
    Write-Host "Creating .venv with $exe $pre ..."
    & $exe @pre -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Write-Host "`nDone. Run:  .venv\Scripts\python.exe run_gui.py"
