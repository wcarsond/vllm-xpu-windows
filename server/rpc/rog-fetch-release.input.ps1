# fetch-release.input.ps1 - the ROG's half of the first RPC pipeline test:
# stock llama.cpp b11886, CUDA 12.4 build (the 581.95 driver tops out at
# CUDA 13.0, so not the 13.4 build) plus its CUDA runtime. The big PC
# fetches the same tag's win-vulkan-x64 zip; RPC needs both ends on one tag.
& "$PSScriptRoot\fetch-release.ps1" -Tag 'b11886' -Dest "$PSScriptRoot\b11886" -Assets @(
    'llama-b11886-bin-win-cuda-12.4-x64.zip',
    'cudart-llama-bin-win-cuda-12.4-x64.zip'
) *>&1 | Tee-Object "$PSScriptRoot\fetch-release.output.log"
