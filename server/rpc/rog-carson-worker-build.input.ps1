# carson-worker-build.input.ps1 - the ROG's RPC worker from Carson's own tree
# (vk-allreduce-fa @ 4fcdeee, RPC proto 7.0.0) + rpcauth, so both ends of the
# convergence run come from one tree and the op numbering matches by
# construction. Clone: C:\Users\claude\llama.cpp-carson-rog (upstream clone +
# his bundle). CUDA 12.4 + VS2019 Build Tools, sm_86 only, -j 4 to keep the
# air-cooled i7 out of its high-80s band. Builds only the worker and
# llama-server (for a local check); his Vulkan work is not compiled here.
$src = 'C:\Users\claude\llama.cpp-carson-rog'
$build = "$src\build-cuda"
$log = "$PSScriptRoot\carson-worker-build.output.log"
# shells started before the toolkit install never saw CUDA_PATH; take it from the machine
$env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
"== $(Get-Date -Format s) $(git -C $src log -1 --format='%h %s')  CUDA_PATH=$env:CUDA_PATH" | Tee-Object $log
Remove-Item $build -Recurse -Force -ErrorAction SilentlyContinue
cmake -S $src -B $build -G 'Visual Studio 16 2019' -A x64 -T "cuda=$env:CUDA_PATH" `
    "-DCUDAToolkit_ROOT=$env:CUDA_PATH" `
    -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=OFF `
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF *>&1 |
    Tee-Object $log -Append
$t0 = Get-Date
cmake --build $build --config Release --target ggml-rpc-server llama-server -j 4 *>&1 |
    Tee-Object $log -Append
"== build took $([int]((Get-Date) - $t0).TotalMinutes) min" | Tee-Object $log -Append
Get-ChildItem "$build\bin\Release" -Filter '*.exe' -ErrorAction SilentlyContinue |
    Where-Object Name -match 'rpc|llama-server' | ForEach-Object { "built: $($_.FullName)" } |
    Tee-Object $log -Append
