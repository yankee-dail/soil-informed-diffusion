# Evaluate trained checkpoints on the test split of several regions (from the patch caches), next to
# the least_cloudy baseline, and print the comparison table. No training.
#
#   powershell -ExecutionPolicy Bypass -File scripts\eval_regions.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\eval_regions.ps1 -Runs regb_terrain_america-africa-asiaEast -SkipBaseline
#
# -Region        comma-separated regions (default america,africa,asiaEast)
# -Runs          run folders under diffusion\runs to evaluate (their best.pt)
# -SkipBaseline  reuse results_diffusion\least_cloudy_<tag>.json instead of recomputing it
# -Gate          coverage gate (0 = off, the unbiased setting)
param([string]$Region = "america,africa,asiaEast",
      [string[]]$Runs = @("regb_terrain_america-africa-asiaEast", "mixb_terrain_america-africa-asiaEast"),
      [switch]$SkipBaseline, [string]$Gate = "0")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$repo = "D:/git/soil-informed-diffusion/~/UnCRtainTS"
$data = "D:/data/SEN12MSCRTS"
$tag = "_" + ($Region -replace ",", "-")
$results = Join-Path $root "results_diffusion"
$log = Join-Path $root "logs\eval_regions.log"

# keep Windows awake while this runs (sleep during evaluation has crashed CUDA before)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED (decimal: PowerShell 5.1 reads 0x80000003 as a negative Int32)
[void][W.P]::SetThreadExecutionState([uint32]2147483651)

Set-Location (Join-Path $root "diffusion")
$common = @("--repo", $repo, "--root2", $data, "--region", $Region, "--cloud_masks", "cloud_cloudshadow_mask",
            "--batch_size", "8", "--cache_dir", "../patch_cache")

function Run-Eval([string[]]$extra) {
    & $py ../sen12mscrts/eval_sen12mscrts.py @common @extra 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed (exit $LASTEXITCODE), see $log" }
}

try {
    $jsons = @()
    $base = Join-Path $results "least_cloudy$tag.json"
    if (-not ($SkipBaseline -and (Test-Path $base))) {
        Write-Host "=== least_cloudy ===" -ForegroundColor Cyan
        Run-Eval @("--model", "least_cloudy", "--out", $base)
    }
    $jsons += $base

    foreach ($r in $Runs) {
        $ck = Join-Path $root "diffusion\runs\$r\best.pt"
        if (-not (Test-Path $ck)) { throw "checkpoint not found: $ck" }
        Write-Host "=== $r (gate $Gate) ===" -ForegroundColor Cyan
        $env:PYTHONPATH = "."; $env:DIFF_CKPT = $ck -replace '\\', '/'; $env:DIFF_STEPS = "25"
        $env:DIFF_SAMPLES = "4"; $env:DIFF_GATE = $Gate; $env:DIFF_TERRAIN = "terrain_cache"
        $name = if ($Gate -eq "0") { "$r.json" } else { "${r}_gate$Gate.json" }
        $out = Join-Path $results $name
        Run-Eval @("--model", "my_adapter:predict", "--out", $out)
        $jsons += $out
    }

    Write-Host "=== compare ===" -ForegroundColor Cyan
    & $py (Join-Path $root "sen12mscrts\compare.py") @jsons | Tee-Object -FilePath (Join-Path $results "compare$tag.txt")
}
finally {
    [void][W.P]::SetThreadExecutionState([uint32]2147483648)
}
