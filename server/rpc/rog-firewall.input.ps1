# firewall.input.ps1 - open the ROG to the big PC for the RPC test (run elevated).
# TCP 47000 = ggml-rpc-server (the 3070 as a worker), TCP 9876 = the raw-TCP
# link between the two Claude sessions. Only 192.168.0.21 (the big PC) may
# connect; -Profile Any because Windows classes the ROG's Ethernet as Public.
# Safe to run again: an existing rule with this name is left as it is.
$name = 'big PC link (TCP 47000, 9876)'
$log = "$PSScriptRoot\firewall.output.log"
if (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue) {
    "$(Get-Date -Format s) rule '$name' already present, unchanged" | Tee-Object $log -Append
} else {
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP `
        -LocalPort 47000, 9876 -RemoteAddress 192.168.0.21 -Action Allow -Profile Any | Out-Null
    "$(Get-Date -Format s) added rule '$name'" | Tee-Object $log -Append
}
