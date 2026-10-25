# rpc-server.local.input.ps1 - the 3070 worker behind rpc-gate: bound to
# 127.0.0.1:50052 only, so the LAN can reach it solely through the gate on
# 47000 (rpc-gate.server.input.ps1). Same device and cache as
# rpc-server.input.ps1, which exposed it directly.
& "$PSScriptRoot\b11886\bin\ggml-rpc-server.exe" -H 127.0.0.1 -p 50052 -d CUDA0 -c *>&1 |
    Tee-Object "$PSScriptRoot\rpc-server.local.output.log"
