# vs2019-integration.input.ps1 - finish the CUDA 12.4 install for VS2019 Build
# Tools (run elevated). NVIDIA's silent visual_studio_integration component did
# not reach the Build Tools-only install, so CMake's VS generator cannot find
# the CUDA toolset. Copy the toolkit's own MSBuild extension files into
# BuildCustomizations; existing files are left alone.
$from = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\extras\visual_studio_integration\MSBuildExtensions'
$to = 'C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\MSBuild\Microsoft\VC\v160\BuildCustomizations'
$log = "$PSScriptRoot\vs2019-integration.output.log"
"== $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
Get-ChildItem $from -File | ForEach-Object {
    $dest = Join-Path $to $_.Name
    if (Test-Path $dest) { "kept existing $($_.Name)" } else { Copy-Item $_.FullName $dest; "copied $($_.Name)" }
} | Out-File $log -Append -Encoding utf8
