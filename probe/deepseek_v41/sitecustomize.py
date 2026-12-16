import os

if os.environ.get("DEEPSEEK_PAGED_GGUF"):
    import deepseek_vllm_xpu

    deepseek_vllm_xpu.register()
