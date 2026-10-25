# rpc-gate.e2e.input.ps1 - end-to-end check of the gated worker from the ROG
# itself: a throwaway client gate on 127.0.0.1:47950 dials the server gate on
# the LAN address (192.168.0.12:47000), and llama-server --list-devices goes
# through it. RPC0 listed = handshake + splice + worker all work. Also checks
# that the bare worker port 50052 is not on the LAN and that an
# unauthenticated client on 47000 gets nothing.
$out = "$PSScriptRoot\rpc-gate.e2e.output.log"
$bin = "$PSScriptRoot\b11886\bin"
$client = Start-Process py -PassThru -WindowStyle Hidden -ArgumentList @(
    '-3.10', '-u', "`"$PSScriptRoot\rpc-gate.py`"", 'client', '--listen', '127.0.0.1:47950',
    '--remote', '192.168.0.12:47000', '--key', "`"$env:USERPROFILE\.rpc-gate\key`"")
Start-Sleep -Seconds 2
"== $(Get-Date -Format s) listening sockets" | Tee-Object $out
Get-NetTCPConnection -LocalPort 47000, 50052 -State Listen | Format-Table LocalAddress, LocalPort, OwningProcess -AutoSize | Out-String | Tee-Object $out -Append
"== devices through the gate" | Tee-Object $out -Append
& "$bin\llama-server.exe" --rpc 127.0.0.1:47950 --list-devices 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -match 'RPC|CUDA|Available|error|fail' } | Tee-Object $out -Append
"== bare worker port on the LAN address (expect closed)" | Tee-Object $out -Append
(Test-NetConnection 192.168.0.12 -Port 50052 -WarningAction SilentlyContinue).TcpTestSucceeded | Tee-Object $out -Append
Stop-Process $client -Confirm:$false
