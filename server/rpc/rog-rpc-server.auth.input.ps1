# rpc-server.auth.input.ps1 - the 3070 worker with authentication built into
# llama.cpp's RPC (rpcauth.patch, patched ggml-rpc.dll in b11886-auth\bin):
# straight on 0.0.0.0:47000, no gate process, no extra hop. Every connection
# must prove the shared key before HELLO; the firewall rule still limits the
# port to the big PC. The key file is the one rpc-gate.keygen made.
$env:GGML_RPC_KEY_FILE = "$env:USERPROFILE\.rpc-gate\key"
& "$PSScriptRoot\b11886-auth\bin\ggml-rpc-server.exe" -H 0.0.0.0 -p 47000 -d CUDA0 -c *>&1 |
    Tee-Object "$PSScriptRoot\rpc-server.auth.output.log"
