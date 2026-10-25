# rpc-server.input.ps1 - the ROG as an RPC worker for the big PC.
# Exposes only the RTX 3070 (CUDA0, not the CPU device) on TCP 47000 to the
# LAN; the firewall rule 'claude-link from big PC (TCP 47000)' limits who can
# reach it to 192.168.0.21. -c keeps a local cache of tensors the host sends,
# so a second load of the same model skips most of the network copy.
# ggml-rpc-server has no authentication: stop it (Ctrl+C / End Task) when
# the test is over rather than leaving it listening.
& "$PSScriptRoot\b11886\bin\ggml-rpc-server.exe" -H 0.0.0.0 -p 47000 -d CUDA0 -c *>&1 |
    Tee-Object "$PSScriptRoot\rpc-server.output.log"
