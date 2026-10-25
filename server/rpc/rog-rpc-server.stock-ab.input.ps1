# rpc-server.stock-ab.input.ps1 - TEMPORARY stock worker for the A/B against
# the patched one: official b11886 ggml-rpc.dll, no key, on 0.0.0.0:9876 (the
# spare port in the big-PC-only firewall rule). Runs beside
# rpc-server.auth.input.ps1 (patched, keyed, 47000) so the big PC can alternate
# rounds and settle whether the patch or the reseated cable made the split
# faster. Unauthenticated: stop it when the A/B is done.
& "$PSScriptRoot\b11886\bin\ggml-rpc-server.exe" -H 0.0.0.0 -p 9876 -d CUDA0 -c *>&1 |
    Tee-Object "$PSScriptRoot\rpc-server.stock-ab.output.log"
