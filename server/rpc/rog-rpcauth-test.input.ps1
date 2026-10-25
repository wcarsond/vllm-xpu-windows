# rpcauth-test.input.ps1 - the patched ggml-rpc.dll (shared-key auth) against
# every pairing that matters, on loopback port 47960 with throwaway keys:
# who gets in, who is refused, how fast a refusal is, and whether a bad key
# file stops the server. The release folder b11886\bin is left untouched; the
# patched DLL goes into a copy at b11886-auth\bin.
$here = $PSScriptRoot
$stock = "$here\b11886\bin"
$auth = "$here\b11886-auth\bin"
$log = "$here\rpcauth-test.output.log"
$keys = Join-Path $env:TEMP 'rpcauth-test-keys'
$port = 47960

if (-not (Test-Path $auth)) {
    New-Item -ItemType Directory -Force $auth | Out-Null
    Copy-Item "$stock\*" $auth -Recurse
}
Copy-Item 'C:\Users\claude\llama.cpp-rpcauth\build-rpc\bin\Release\ggml-rpc.dll' "$auth\ggml-rpc.dll" -Force
Remove-Item $keys -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $keys | Out-Null
py -3.10 "$here\rpc-gate.py" keygen --key "$keys\good.key" | Out-Null
py -3.10 "$here\rpc-gate.py" keygen --key "$keys\other.key" | Out-Null
Set-Content "$keys\broken.key" 'not-a-key' -Encoding ascii
"== $(Get-Date -Format s) rpcauth test, patched dll $((Get-Item "$auth\ggml-rpc.dll").Length) bytes" | Tee-Object $log

function Start-Worker([string] $keyFile, [string] $tag) {
    if ($keyFile) { $env:GGML_RPC_KEY_FILE = $keyFile } else { Remove-Item Env:GGML_RPC_KEY_FILE -ErrorAction SilentlyContinue }
    $p = Start-Process "$auth\ggml-rpc-server.exe" -PassThru -WindowStyle Hidden `
        -ArgumentList '-H', '127.0.0.1', '-p', $port, '-d', 'CUDA0' `
        -RedirectStandardError "$keys\server-$tag.err" -RedirectStandardOutput "$keys\server-$tag.out"
    Remove-Item Env:GGML_RPC_KEY_FILE -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4
    return $p
}

function Test-Client([string] $name, [string] $bin, [string] $keyFile, [bool] $expectIn) {
    if ($keyFile) { $env:GGML_RPC_KEY_FILE = $keyFile } else { Remove-Item Env:GGML_RPC_KEY_FILE -ErrorAction SilentlyContinue }
    $t0 = Get-Date
    $out = & "$bin\llama-server.exe" --rpc "127.0.0.1:$port" --list-devices 2>&1 | ForEach-Object { "$_" }
    $secs = ((Get-Date) - $t0).TotalSeconds
    Remove-Item Env:GGML_RPC_KEY_FILE -ErrorAction SilentlyContinue
    $inside = [bool]($out -match "RPC0: 127\.0\.0\.1:$port")
    $verdict = if ($inside -eq $expectIn) { 'PASS' } else { 'FAIL' }
    $why = ($out | Where-Object { $_ -match 'RPC auth|authentication|RPC0|handshake|mismatch' } | Select-Object -First 2) -join ' | '
    "{0}  {1,-48} got in: {2,-5} ({3:N1} s)  {4}" -f $verdict, $name, $inside, $secs, $why | Tee-Object $log -Append
}

"-- worker WITH key" | Tee-Object $log -Append
$w = Start-Worker "$keys\good.key" 'keyed'
Test-Client 'patched client, same key'          $auth "$keys\good.key"  $true
Test-Client 'patched client, no key'            $auth ''                $false
Test-Client 'patched client, different key'     $auth "$keys\other.key" $false
Test-Client 'official b11886 client (no patch)' $stock ''               $false
Test-Client 'patched client, same key (again)'  $auth "$keys\good.key"  $true
Stop-Process $w -Confirm:$false; Start-Sleep -Seconds 1
"   worker log:" | Tee-Object $log -Append
Get-Content "$keys\server-keyed.err", "$keys\server-keyed.out" |
    Where-Object { $_ -match 'auth|Accepted|closed|failed' } | ForEach-Object { "     $_" } | Tee-Object $log -Append

"-- worker WITHOUT key" | Tee-Object $log -Append
$w = Start-Worker '' 'open'
Test-Client 'patched client, with key'          $auth "$keys\good.key"  $false
Test-Client 'patched client, no key (old way)'  $auth ''                $true
Stop-Process $w -Confirm:$false; Start-Sleep -Seconds 1

"-- worker with a BROKEN key file" | Tee-Object $log -Append
$w = Start-Worker "$keys\broken.key" 'broken'
$alive = -not $w.HasExited
"{0}  worker refuses to start: exited = {1}" -f $(if (-not $alive) { 'PASS' } else { 'FAIL' }), (-not $alive) | Tee-Object $log -Append
Get-Content "$keys\server-broken.err", "$keys\server-broken.out" |
    Where-Object { $_ -match 'auth|KEY_FILE' } | ForEach-Object { "     $_" } | Tee-Object $log -Append
if ($alive) { Stop-Process $w -Confirm:$false }
Remove-Item $keys -Recurse -Force
"RPCAUTH TEST DONE" | Tee-Object $log -Append
