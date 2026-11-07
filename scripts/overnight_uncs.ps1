# Overnight: keep Windows awake, wait for the UnCRtainTS-correction training (uncs) to finish, evaluate
# it under the official protocol, then stay awake until the test-split download has finished too.
#   powershell -ExecutionPolicy Bypass -File scripts\overnight_uncs.ps1
$ErrorActionPreference = "Continue"
$root = "D:\git\soil-informed-diffusion"
$log = "$root\logs\overnight_uncs.log"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Tee-Object -FilePath $log -Append }
function Running($pattern) {
    @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like $pattern }).Count -gt 0
}

Say "waiting for the uncs training to finish"
while (Running "*train.py*uncs_terrain*") { Start-Sleep -Seconds 60 }
$ck = "$root\diffusion\runs\uncs_terrain_america-africa-asiaEast\best.pt"
if (Test-Path $ck) {
    Say "training done; evaluating"
    $bash = "C:\Program Files\Git\bin\bash.exe"
    & $bash -lc "cd /d/git/soil-informed-diffusion/diffusion && bash ../scripts/eval_uncs.sh" *>> $log
    Say "evaluation finished (exit $LASTEXITCODE)"
} else { Say "no best.pt: training did not finish; see logs\uncs_terrain_america-africa-asiaEast.log" }

Say "waiting for the test-split download to finish"
while (Running "*run_training.sh*" -or (Running "*curl*dataserv*")) { Start-Sleep -Seconds 120 }
Say "download finished; letting Windows sleep again"
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
