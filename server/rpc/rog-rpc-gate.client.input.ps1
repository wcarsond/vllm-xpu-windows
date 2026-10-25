# rpc-gate.client.input.ps1 - for the BIG PC: copy this file and rpc-gate.py
# into one folder there, pull the key from the ROG to %USERPROFILE%\.rpc-gate\key,
# run this, then point llama-server at the local end:  --rpc 127.0.0.1:47000
# Each connection llama-server opens is authenticated to the ROG's gate
# (192.168.0.12:47000) before any RPC byte crosses the LAN.
python -u "$PSScriptRoot\rpc-gate.py" client --listen 127.0.0.1:47000 `
    --remote 192.168.0.12:47000 --key "$env:USERPROFILE\.rpc-gate\key" *>&1 |
    Tee-Object "$PSScriptRoot\rpc-gate.client.output.log" -Append
