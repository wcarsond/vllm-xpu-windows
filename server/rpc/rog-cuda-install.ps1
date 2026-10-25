# cuda-install.ps1 - CUDA toolkit components on the ROG, never the driver.
# Two steps so the elevated part is as small as possible:
#   fetch   (normal user) download NVIDIA's network installer, check it against
#           NVIDIA's published md5 and its Authenticode signature
#   install (elevated)    run it silently with an explicit component list that
#           leaves out Display.Driver, so the installed driver is untouched
param(
    [Parameter(Mandatory)] [ValidateSet('fetch', 'install')] [string] $Step,
    [Parameter(Mandatory)] [string] $Version,
    [Parameter(Mandatory)] [string] $InstallerName,
    [string[]] $Components = @()
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dl = Join-Path $PSScriptRoot 'downloads'
$exe = Join-Path $dl $InstallerName
$base = "https://developer.download.nvidia.com/compute/cuda/$Version"

if ($Step -eq 'fetch') {
    New-Item -ItemType Directory -Force $dl | Out-Null
    Invoke-WebRequest "$base/network_installers/$InstallerName" -OutFile $exe
    $sums = (Invoke-WebRequest "$base/docs/sidebar/md5sum.txt" -UseBasicParsing).Content
    $line = ($sums -split "`n") | Where-Object { $_ -match [regex]::Escape($InstallerName) }
    if (-not $line) { throw "$InstallerName not listed in NVIDIA's md5sum.txt" }
    $want = ($line.Trim() -split '\s+')[0].ToLower()
    $have = (Get-FileHash $exe -Algorithm MD5).Hash.ToLower()
    if ($have -ne $want) { throw "md5 $have does not match NVIDIA's $want" }
    $sig = Get-AuthenticodeSignature $exe
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'NVIDIA') {
        throw "signature not valid NVIDIA: $($sig.Status) $($sig.SignerCertificate.Subject)"
    }
    "{0}: {1:N1} MB, md5 ok ({2}), signed by {3}" -f $InstallerName, ((Get-Item $exe).Length / 1MB), $have,
        ($sig.SignerCertificate.Subject -replace ',.*$', '')
}
else {
    if ($Components -contains 'Display.Driver') { throw 'refusing: Display.Driver must not be installed' }
    if (-not $Components) { throw 'refusing: an empty list makes the installer take everything, driver included' }
    "installing: $($Components -join ' ')"
    $p = Start-Process $exe -ArgumentList (@('-s') + $Components) -Wait -PassThru
    "installer exit code $($p.ExitCode)"
}
