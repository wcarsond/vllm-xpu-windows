@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set CC=cl
set "PATH=C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
if not defined VLLM_GGUF_PLUGIN_PATH set "VLLM_GGUF_PLUGIN_PATH=C:\Users\claude\scripts\vllm-xpu-windows\.deps\vllm-gguf-plugin"
set "PYTHONPATH=C:\Users\claude\scripts\vllm-xpu-windows\probe\deepseek_v41;%VLLM_GGUF_PLUGIN_PATH%;D:\agent-wt\q12h-moe\gguf-py;C:\Users\claude\scripts\vllm-xpu-windows;C:\Users\claude\scripts\vllm-xpu-windows\src\vllm-035;C:\Users\claude\scripts\vllm-xpu-windows\.venv312-035\Lib\site-packages"
set "TRITON_INTEL_DEVICE_EXTENSIONS=cl_intel_subgroup_matrix_multiply_accumulate cl_intel_subgroup_2d_block_io cl_intel_bfloat16_conversions"
if not defined DEEPSEEK_PAGED_GGUF set "DEEPSEEK_PAGED_GGUF=M:\models-b60\DeepSeek-V4.1-Flash-1214-Q4_K_M\DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf"
if not defined DEEPSEEK_PAGED_CONFIG set "DEEPSEEK_PAGED_CONFIG=M:\models-b60\DeepSeek-V4.1-Flash-1214-Q4_K_M\hf-config"
if not defined DEEPSEEK_KV_SNAPSHOT set "DEEPSEEK_KV_SNAPSHOT=M:\models-b60\DeepSeek-V4.1-Flash-1214-Q4_K_M\kv-prefix-cache.pt"
set "DEEPSEEK_EXPERT_BACKEND=triton"
if not defined DEEPSEEK_3WAY_MANIFEST set "DEEPSEEK_3WAY_MANIFEST=C:\models-stripe\deepseek-v41\manifest_3way.json"
if not defined DEEPSEEK_ROG_ENDPOINT set "DEEPSEEK_ROG_ENDPOINT=10.10.10.2:50055"
if not defined DEEPSEEK_ROG_KEY_FILE set "DEEPSEEK_ROG_KEY_FILE=C:\models-stripe\deepseek-v41\rog_rpc.key"
if not defined DEEPSEEK_DSPARK_DIR set "DEEPSEEK_DSPARK_DIR=D:\models\DeepSeek-V4.1-Flash-1214-MTP"
set "DEEPSEEK_VRAM_CACHE_BYTES=38654705664"
set "DEEPSEEK_MIN_COMMIT_BYTES=1073741824"
set "DEEPSEEK_MIN_PHYSICAL_BYTES=2147483648"
set "DEEPSEEK_MAX_READ_BYTES=268435456"
set "DEEPSEEK_RAM_LRU_BYTES=0"
set "DEEPSEEK_MIN_VRAM_FREE_BYTES=3221225472"
set "DEEPSEEK_EXPERT_CURSORS=4"
set "DEEPSEEK_LOOKAHEAD_PREFETCH=1"
set "OMP_NUM_THREADS=8"
set "VLLM_ENABLE_V1_MULTIPROCESSING=0"
set "VLLM_NO_USAGE_STATS=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
"C:\Users\claude\scripts\vllm-xpu-windows\.venv312\Scripts\python.exe" -u "C:\Users\claude\scripts\vllm-xpu-windows\probe\deepseek_v41\serve_deepseek_v41.py" %*
exit /b %errorlevel%
