"""Paged, delayed mHC mixing for the DeepSeek V4.1 XPU prototype."""

import math
from typing import Literal

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch
from vllm_gguf_plugin.ops import ggml_dequantize


def mhc_pre_delayed(
    pager: BoundedGGUFReader,
    layer: int,
    branch: Literal["attn", "ffn"],
    residual: torch.Tensor,
    previous_mix: torch.Tensor | None,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
    norm_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        layer < 0
        or branch not in ("attn", "ffn")
        or residual.device.type != "xpu"
        or residual.dtype not in (torch.bfloat16, torch.float32)
        or residual.ndim != 3
        or residual.shape[:2] != (1, 4)
        or min_device_free_bytes < 0
        or (
            previous_mix is not None
            and (
                previous_mix.device != residual.device
                or previous_mix.dtype != torch.float32
                or previous_mix.shape != (1, 4)
            )
        )
    ):
        raise ValueError("Invalid delayed mHC inputs")
    fields = pager.reader.fields
    epsilon = float(fields["deepseek41.attention.layer_norm_rms_epsilon"].contents())
    hc_epsilon = float(fields["deepseek41.hyper_connection.epsilon"].contents())
    iterations = int(fields["deepseek41.hyper_connection.sinkhorn_iterations"].contents())
    if (
        not math.isfinite(epsilon)
        or not math.isfinite(hc_epsilon)
        or epsilon <= 0
        or hc_epsilon <= 0
        or iterations <= 0
    ):
        raise ValueError("Invalid mHC metadata")
    prefix = f"blk.{layer}.hc_{branch}_"
    tensor = pager.tensors[prefix + "fn.weight"]
    width = residual.shape[-1] * 4
    if (
        tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K
        or tuple(tensor.shape) != (width, 24)
    ):
        raise ValueError("Invalid mHC projection dimensions or quantization")
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None and residual.device.index == vram_cache.primary_device:
        cached = vram_cache.get_mhc(layer, branch)
        if cached is not None:
            fn_cached, scale_dev, base_dev = cached
            with torch.xpu.device(residual.device.index):
                fn = (
                    fn_cached
                    if fn_cached.dtype == torch.float32
                    else ggml_dequantize(fn_cached, tensor.tensor_type, 24, width, torch.float32)
                )
                if getattr(pager, "expert_backend", "auto") == "triton":
                    from deepseek_triton_moe_fast import fast_mhc_pre_delayed

                    return fast_mhc_pre_delayed(
                        residual, fn, scale_dev, base_dev,
                        epsilon, hc_epsilon, hc_epsilon, 2.0, iterations,
                        pre_mix=previous_mix, norm_weight=norm_weight, norm_eps=epsilon,
                    )
                p, c, h, n = mhc_pre_delayed_torch(
                    residual, fn, scale_dev, base_dev,
                    epsilon, hc_epsilon, hc_epsilon, 2.0, iterations, pre_mix=previous_mix,
                )
                if norm_weight is not None:
                    from deepseek_xpu_attention import _normalize

                    h = _normalize(h, norm_weight, epsilon)
                return p, c, h, n
    packed = pager.read_matrix_rows(prefix + "fn.weight", 0, 24)
    scale = torch.from_numpy(pager.read_f32_tensor(prefix + "scale.weight"))
    base = torch.from_numpy(pager.read_f32_tensor(prefix + "base.weight"))
    if scale.shape != (3,) or base.shape != (24,):
        raise ValueError("Invalid mHC scale or bias dimensions")
    with torch.xpu.device(residual.device.index):
        free, _ = torch.xpu.mem_get_info(residual.device.index)
        if free < min_device_free_bytes + packed.nbytes + 24 * width * 4:
            raise MemoryError("Insufficient XPU memory headroom for mHC weights")
        fn = ggml_dequantize(
            torch.from_numpy(packed).to(residual.device),
            tensor.tensor_type, 24, width, torch.float32,
        )
        p, c, h, n = mhc_pre_delayed_torch(
            residual, fn, scale.to(residual.device), base.to(residual.device),
            epsilon, hc_epsilon, hc_epsilon, 2.0, iterations, pre_mix=previous_mix,
        )
        if norm_weight is not None:
            from deepseek_xpu_attention import _normalize

            h = _normalize(h, norm_weight, epsilon)
        return p, c, h, n


def mhc_pre_delayed_multi(
    pager: BoundedGGUFReader,
    layer: int,
    branch: Literal["attn", "ffn"],
    residuals_m: torch.Tensor,
    previous_mixes_m: torch.Tensor | None,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
    norm_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched [M, 4, H] delayed mHC pre-mixing + Sinkhorn + RMSNorm across M tokens."""
    fields = pager.reader.fields
    epsilon = float(fields["deepseek41.attention.layer_norm_rms_epsilon"].contents())
    hc_epsilon = float(fields["deepseek41.hyper_connection.epsilon"].contents())
    iterations = int(fields["deepseek41.hyper_connection.sinkhorn_iterations"].contents())
    prefix = f"blk.{layer}.hc_{branch}_"
    tensor = pager.tensors[prefix + "fn.weight"]
    width = residuals_m.shape[-1] * 4
    vram_cache = getattr(pager, "vram_cache", None)
    with torch.xpu.device(residuals_m.device.index):
        cached = (
            vram_cache.get_mhc(layer, branch)
            if vram_cache is not None and residuals_m.device.index == vram_cache.primary_device
            else None
        )
        if cached is not None:
            fn_cached, scale_dev, base_dev = cached
            fn = (
                fn_cached
                if fn_cached.dtype == torch.float32
                else ggml_dequantize(fn_cached, tensor.tensor_type, 24, width, torch.float32)
            )
        else:
            packed = pager.read_matrix_rows(prefix + "fn.weight", 0, 24)
            scale_dev = torch.from_numpy(pager.read_f32_tensor(prefix + "scale.weight")).to(residuals_m.device)
            base_dev = torch.from_numpy(pager.read_f32_tensor(prefix + "base.weight")).to(residuals_m.device)
            fn = ggml_dequantize(
                torch.from_numpy(packed).to(residuals_m.device),
                tensor.tensor_type, 24, width, torch.float32,
            )
        p, c, h, n = mhc_pre_delayed_torch(
            residuals_m, fn, scale_dev, base_dev,
            epsilon, hc_epsilon, hc_epsilon, 2.0, iterations, pre_mix=previous_mixes_m,
        )
        if norm_weight is not None:
            from deepseek_xpu_attention import _normalize

            h = _normalize(h, norm_weight, epsilon)
        return p, c, h, n
