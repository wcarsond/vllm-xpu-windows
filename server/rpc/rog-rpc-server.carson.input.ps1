# rpc-server.carson.input.ps1 - the 3070 worker built from Carson's own tree
# (vk-allreduce-fa @ 4fcdeee + rpcauth, RPC proto 7.0.0), so the big PC's
# his-tree host and this worker match op for op. Keyed like the b11886 one;
# the firewall rule still limits 47000 to the big PC. -Port lets a check run
# on a spare loopback port before this takes over 47000.
param([int] $Port = 47000, [string] $Bind = '0.0.0.0')
$cuda = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
$env:PATH = "$cuda\bin;$env:PATH"
$env:GGML_RPC_KEY_FILE = "$env:USERPROFILE\.rpc-gate\key"
& 'C:\Users\claude\llama.cpp-carson-rog\build-cuda\bin\Release\ggml-rpc-server.exe' -H $Bind -p $Port -d CUDA0 -c *>&1 |
    Tee-Object "$PSScriptRoot\rpc-server.carson.output.log"
