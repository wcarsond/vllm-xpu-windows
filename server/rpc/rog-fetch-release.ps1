# fetch-release.ps1 - download llama.cpp release assets for one tag, check
# each against the sha256 digest GitHub publishes, and unzip them all into
# one folder named for the tag. Downloads are untrusted until the digest
# matches; a mismatch stops before anything is unzipped.
param(
    [Parameter(Mandatory)] [string] $Tag,
    [Parameter(Mandatory)] [string[]] $Assets,
    [Parameter(Mandatory)] [string] $Dest
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$Tag"
"release $Tag  commit $($release.target_commitish)  published $($release.published_at)"
$zips = Join-Path $Dest 'zips'
$bin = Join-Path $Dest 'bin'
New-Item -ItemType Directory -Force $zips, $bin | Out-Null

foreach ($name in $Assets) {
    $asset = $release.assets | Where-Object name -eq $name
    if (-not $asset) { throw "asset $name not in release $Tag" }
    $file = Join-Path $zips $name
    $t0 = Get-Date
    Invoke-WebRequest $asset.browser_download_url -OutFile $file
    $secs = ((Get-Date) - $t0).TotalSeconds
    $hash = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    $want = "$($asset.digest)" -replace '^sha256:', ''
    if (-not $want) { throw "$name has no published digest; not unzipping" }
    if ($hash -ne $want) { throw "$name sha256 $hash does not match published $want" }
    "{0}  {1:N0} MB in {2:N0} s  sha256 ok" -f $name, ($asset.size / 1MB), $secs
}
foreach ($name in $Assets) {
    Expand-Archive (Join-Path $zips $name) -DestinationPath $bin -Force
}
"unzipped to $bin"
foreach ($exe in 'rpc-server.exe', 'llama-server.exe', 'llama-cli.exe', 'ggml-cuda.dll', 'cudart64_12.dll', 'cublas64_12.dll') {
    $hit = Get-ChildItem $bin -Recurse -Filter $exe | Select-Object -First 1
    "  {0,-18} {1}" -f $exe, $(if ($hit) { $hit.FullName } else { 'MISSING' })
}
