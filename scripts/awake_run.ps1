# Keep Windows from idle-sleeping while a bash command runs:  awake_run.ps1 "<bash -lc command>"
param([string]$cmd)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
& "C:\Program Files\Git\bin\bash.exe" -lc $cmd
$code = $LASTEXITCODE
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
exit $code
