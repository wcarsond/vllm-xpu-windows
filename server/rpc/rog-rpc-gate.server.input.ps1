# rpc-gate.server.input.ps1 - the ROG's LAN face for the RPC worker:
# TCP 47000 on all interfaces (firewall still limits it to the big PC),
# authenticated connections are spliced to ggml-rpc-server on 127.0.0.1:50052.
py -3.10 -u "$PSScriptRoot\rpc-gate.py" server --listen 0.0.0.0:47000 `
    --upstream 127.0.0.1:50052 --key "$env:USERPROFILE\.rpc-gate\key" *>&1 |
    Tee-Object "$PSScriptRoot\rpc-gate.server.output.log" -Append
