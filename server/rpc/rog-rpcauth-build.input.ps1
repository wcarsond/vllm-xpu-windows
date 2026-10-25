# rpcauth-build.input.ps1 - build ggml-rpc.dll with shared-key auth (the
# "gateless" gate) from llama.cpp b11886 + rpcauth.patch, on the ROG.
# Only the ggml-rpc backend DLL is built: the official release loads each
# backend as a DLL, so this one file drops into both the CUDA release here and
# the Vulkan release on the big PC. CPU-only toolchain (VS 2019 Build Tools),
# -j 4 to keep the air-cooled i7 out of its high-80s boost band.
$src = 'C:\Users\claude\llama.cpp-rpcauth'
$build = "$src\build-rpc"
$log = "$PSScriptRoot\rpcauth-build.output.log"

git -C $src add -N ggml/src/ggml-rpc/auth.cpp ggml/src/ggml-rpc/auth.h
git -C $src diff | Out-File -Encoding ascii "$PSScriptRoot\rpcauth.patch"
"patch: $((Get-Content "$PSScriptRoot\rpcauth.patch" | Measure-Object -Line).Lines) lines -> rpcauth.patch" | Tee-Object $log

cmake -S $src -B $build -G 'Visual Studio 16 2019' -A x64 `
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_RPC=ON -DGGML_NATIVE=OFF `
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF *>&1 | Tee-Object $log -Append
cmake --build $build --config Release --target ggml-rpc -j 4 *>&1 | Tee-Object $log -Append
Get-ChildItem $build -Recurse -Filter 'ggml-rpc.dll' | Select-Object FullName, Length, LastWriteTime |
    Format-List | Out-String | Tee-Object $log -Append
