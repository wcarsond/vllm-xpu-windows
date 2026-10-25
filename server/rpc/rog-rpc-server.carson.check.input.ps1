# rpc-server.carson.check.input.ps1 - check the his-tree worker on loopback
# port 47962 before it takes 47000: proto 7 in its banner, auth on, the keyed
# his-tree client sees the 3070, a keyless client is refused, and the b11886
# (proto 8) client cannot talk to it.
$bin = 'C:\Users\claude\llama.cpp-carson-rog\build-cuda\bin\Release'
$out = "$PSScriptRoot\rpc-server.carson.check.output.txt"
$cuda = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
$env:PATH = "$cuda\bin;$env:PATH"
$key = "$env:USERPROFILE\.rpc-gate\key"
$w = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot\rpc-server.carson.input.ps1",
    '-Port', '47962', '-Bind', '127.0.0.1')
Start-Sleep -Seconds 6
& {
    "== $(Get-Date -Format s) worker banner"
    Get-Content "$PSScriptRoot\rpc-server.carson.output.log" | Select-String 'Starting|endpoint|auth|CUDA0:|transport'
    "== his-tree client WITH key (expect RPC0)"
    $env:GGML_RPC_KEY_FILE = $key
    & "$bin\llama-server.exe" --rpc 127.0.0.1:47962 --list-devices 2>&1 | ForEach-Object { "$_" } | Select-String 'RPC0|auth|mismatch'
    Remove-Item Env:GGML_RPC_KEY_FILE
    "== his-tree client WITHOUT key (expect no RPC0)"
    & "$bin\llama-server.exe" --rpc 127.0.0.1:47962 --list-devices 2>&1 | ForEach-Object { "$_" } | Select-String 'RPC0|auth|crashed|malformed' | Select-Object -First 2
    "== b11886 (proto 8) client WITH key (expect a version refusal)"
    $env:GGML_RPC_KEY_FILE = $key
    & "$PSScriptRoot\b11886-auth\bin\llama-server.exe" --rpc 127.0.0.1:47962 --list-devices 2>&1 | ForEach-Object { "$_" } | Select-String 'RPC0|version|mismatch|HELLO' | Select-Object -First 2
    Remove-Item Env:GGML_RPC_KEY_FILE
} *>&1 | Tee-Object $out
Get-CimInstance Win32_Process -Filter "Name='ggml-rpc-server.exe'" | Where-Object { $_.CommandLine -match '47962' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Confirm:$false }
Stop-Process $w -ErrorAction SilentlyContinue -Confirm:$false
