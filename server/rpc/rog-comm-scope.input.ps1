# comm-scope.input.ps1 - facts for scoping the Vulkan comm port (Carson's
# vk-allreduce-fa onto current upstream): did the comm interface or the meta
# backend's use of it change between his base and b11886, and what guards does
# his ggml_backend_vk_comm_init have against foreign backends. Read-only.
$repo = 'C:\Users\claude\llama.cpp-carson-rog'
$base = '2145525a'
$out = "$PSScriptRoot\comm-scope.output.txt"
& {
    "== comm typedefs: $base vs b11886 (empty = unchanged)"
    git -C $repo diff $base b11886 -- ggml/include/ggml-backend.h | Select-String 'comm' | ForEach-Object { $_.Line }
    "== meta backend: changes in comm/allreduce use, $base -> b11886"
    git -C $repo diff $base b11886 -- ggml/src/ggml-backend-meta.cpp |
        Select-String '^[+-].*(comm_|allreduce|AllReduce|reduce_steps|fallback)' | ForEach-Object { $_.Line } | Select-Object -First 30
    "== upstream commits touching meta since $base"
    git -C $repo log --format='%h %ad %s' --date=short "$base..b11886" -- ggml/src/ggml-backend-meta.cpp
    "== upstream commits touching ggml-vulkan.cpp since $base (count)"
    git -C $repo rev-list --count "$base..b11886" -- ggml/src/ggml-vulkan/ggml-vulkan.cpp
    "== Carson's ggml_backend_vk_comm_init"
    $src = git -C $repo show vk-allreduce-fa:ggml/src/ggml-vulkan/ggml-vulkan.cpp
    $i = ($src | Select-String -Pattern 'static void \* ggml_backend_vk_comm_init' | Select-Object -First 1).LineNumber
    $src[($i - 1)..($i + 40)]
    "== Carson's changes to meta (what his series touches there)"
    git -C $repo diff $base vk-allreduce-fa -- ggml/src/ggml-backend-meta.cpp | Select-String '^[+-][^+-]' | ForEach-Object { $_.Line } | Select-Object -First 40
} *>&1 | Tee-Object $out
