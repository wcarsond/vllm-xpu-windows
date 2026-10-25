# cuda-install.input.ps1 - CUDA 12.4.1 toolkit on the ROG for building Carson's
# llama.cpp tree (RPC v7 worker, ggml-cuda, sm_86) with VS2019 Build Tools.
# Carson approved the install on 2026-10-25. 12.4 matches the official llama.cpp
# CUDA release and supports VS2019; the 581.95 driver (CUDA 13.0) runs it.
# Run as-is for the fetch; the install step is launched elevated (UAC prompt).
$v = '12.4.1'
$exe = 'cuda_12.4.1_windows_network.exe'
$parts = @('nvcc_12.4', 'cudart_12.4', 'cublas_12.4', 'cublas_dev_12.4', 'thrust_12.4',
           'nvrtc_12.4', 'nvrtc_dev_12.4', 'visual_studio_integration_12.4')
$log = "$PSScriptRoot\cuda-install.output.log"
"== $(Get-Date -Format s) fetch" | Tee-Object $log -Append
& "$PSScriptRoot\cuda-install.ps1" -Step fetch -Version $v -InstallerName $exe *>&1 | Tee-Object $log -Append
if ($?) {
    "== $(Get-Date -Format s) install (elevated)" | Tee-Object $log -Append
    $elevated = "-NoProfile -ExecutionPolicy Bypass -Command `"& '$PSScriptRoot\cuda-install.ps1' -Step install " +
            "-Version $v -InstallerName $exe -Components $($parts -join ',') *>&1 | " +
            "Tee-Object '$log' -Append`""
    Start-Process powershell -Verb RunAs -Wait -ArgumentList $elevated
    "== $(Get-Date -Format s) after install" | Tee-Object $log -Append
    $nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe'
    if (Test-Path $nvcc) { & $nvcc --version *>&1 | Tee-Object $log -Append } else { "nvcc not found at $nvcc" | Tee-Object $log -Append }
    nvidia-smi --query-gpu=driver_version --format=csv,noheader *>&1 | ForEach-Object { "driver after install: $_" } | Tee-Object $log -Append
}
