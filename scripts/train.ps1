# Train and evaluate one or more variants from PowerShell, via Git Bash.
#
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 regb
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 regb -Region america,africa,asiaEast -NoAblation
#   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 regb -Region europa -NoAblation `
#       -FinetuneFrom diffusion/runs/regb_terrain_america-africa-asiaEast/best.pt
#
# -Region       one region or a comma-separated list (default america)
# -FinetuneFrom start from these weights instead of from scratch (path relative to the repo is fine)
# -NoAblation   skip the second run without terrain, which doubles the training time
# Settings below are defaults; set $env:NAME beforehand to override any of them.
param([string[]]$Variants = @("regb"), [string[]]$Region = @(), [string]$FinetuneFrom = "",
      [switch]$NoAblation)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) { throw "Git Bash not found at $bash" }

if ($Region.Count) { $env:REGION = ($Region -join ",") }
if ($NoAblation) { $env:ABLATION = "0" }
if ($FinetuneFrom) {
    $ft = if ([System.IO.Path]::IsPathRooted($FinetuneFrom)) { $FinetuneFrom } else { Join-Path $root $FinetuneFrom }
    if (-not (Test-Path $ft)) { throw "checkpoint not found: $ft" }
    $env:FINETUNE_FROM = (Resolve-Path $ft).Path -replace '\\', '/'
}

$defaults = @{
    REPO = "D:/git/soil-informed-diffusion/~/UnCRtainTS"; DATA_DIR = "D:/data/SEN12MSCRTS"; REGION = "america"
    EPOCHS = "150"; BATCH_SIZE = "16"; PATCH = "128"; NUM_WORKERS = "4"; EVAL_SAMPLES = "4"; EVAL_STEPS = "25"
}
foreach ($k in $defaults.Keys) {
    if (-not (Test-Path "Env:$k")) { Set-Item "Env:$k" $defaults[$k] }
}

Set-Location $root
Write-Host "region: $env:REGION  epochs: $env:EPOCHS  ablation: $(if ($env:ABLATION -eq '0') {'off'} else {'on'})" -ForegroundColor Cyan
if ($env:FINETUNE_FROM) { Write-Host "fine-tuning from $env:FINETUNE_FROM" -ForegroundColor Cyan }
foreach ($v in $Variants) {
    Write-Host "=== variant $v ===" -ForegroundColor Cyan
    $env:VARIANT = $v
    & $bash "$root/scripts/train.sh"
    if ($LASTEXITCODE -ne 0) { throw "variant $v failed (exit $LASTEXITCODE)" }
}
