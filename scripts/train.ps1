# Train and evaluate one or more variants from PowerShell, via Git Bash.
#
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 regb
#
# Settings below are defaults; set $env:NAME beforehand to override any of them.
param([string[]]$Variants = @("regb"))

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) { throw "Git Bash not found at $bash" }

$defaults = @{
    REPO = "D:/git/soil-informed-diffusion/~/UnCRtainTS"; DATA_DIR = "D:/data/SEN12MSCRTS"; REGION = "america"
    EPOCHS = "150"; BATCH_SIZE = "16"; PATCH = "128"; NUM_WORKERS = "4"; EVAL_SAMPLES = "4"; EVAL_STEPS = "25"
}
foreach ($k in $defaults.Keys) {
    if (-not (Test-Path "Env:$k")) { Set-Item "Env:$k" $defaults[$k] }
}

Set-Location $root
foreach ($v in $Variants) {
    Write-Host "=== variant $v ===" -ForegroundColor Cyan
    $env:VARIANT = $v
    & $bash "$root/scripts/train.sh"
    if ($LASTEXITCODE -ne 0) { throw "variant $v failed (exit $LASTEXITCODE)" }
}
