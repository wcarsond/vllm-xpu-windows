# reaper.ps1 - kill harness pythons that declared themselves finished.
# Convention: a harness child writes its results, then appends its PID to
# reap-queue.txt (one per line) and attempts os._exit. On this box, engine
# processes wedge in the GPU driver at exit (survive unelevated kills), so
# this runs as a HIGHEST-privilege scheduled task, where termination lands
# (the same authority Task Manager has). It only ever touches PIDs that
# self-reported done AND are python.exe - nothing else is eligible.
$queue = "C:\Users\claude\scripts\vllm-xpu-windows\server\reap-queue.txt"
$log = "C:\Users\claude\scripts\vllm-xpu-windows\server\reaper.log"
if (-not (Test-Path $queue)) { exit 0 }
$pids = Get-Content $queue -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+$' } | Select-Object -Unique
if (-not $pids) { exit 0 }
$remaining = @()
foreach ($p in $pids) {
    $proc = Get-Process -Id ([int]$p) -ErrorAction SilentlyContinue
    if ($null -eq $proc) {
        Add-Content $log "$(Get-Date -Format s) pid $p already gone"
        continue
    }
    if ($proc.ProcessName -ne "python") {
        Add-Content $log "$(Get-Date -Format s) pid $p is $($proc.ProcessName), not python - skipped, dropped from queue"
        continue
    }
    & taskkill /F /T /PID $p 2>&1 | Out-Null
    Start-Sleep -Milliseconds 500
    if (Get-Process -Id ([int]$p) -ErrorAction SilentlyContinue) {
        Add-Content $log "$(Get-Date -Format s) pid $p SURVIVED elevated kill - kept in queue"
        $remaining += $p
    } else {
        Add-Content $log "$(Get-Date -Format s) pid $p reaped"
    }
}
Set-Content $queue ($remaining -join "`n")
