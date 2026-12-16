"""Bounded token embeddings and output projection for the V4.1 prototype."""

import math
from operator import index

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import _normalize
from deepseek_xpu_linear import paged_matvec
from vllm_gguf_plugin.ops import ggml_dequantize


def embed_token(
    pager: BoundedGGUFReader, token: int, device: torch.device | str,
    *, dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if isinstance(token, bool):
        raise TypeError("Token ID must be an integer")
    token = index(token)
    device = torch.device(device)
    tensor = pager.tensors["token_embd.weight"]
    if (
        device.type != "xpu"
        or device.index is None
        or dtype not in (torch.bfloat16, torch.float32)
        or tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K
        or token < 0
        or token >= tensor.data.shape[0]
    ):
        raise ValueError("Invalid token embedding request")
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None and device.index == vram_cache.primary_device:
        resident = vram_cache.get_dense_matrix("token_embd.weight")
        if resident is not None:
            with torch.xpu.device(device.index):
                emb = ggml_dequantize(
                    resident[token : token + 1],
                    tensor.tensor_type,
                    1,
                    int(tensor.shape[0]),
                    dtype,
                )
                return emb.unsqueeze(1).repeat(1, 4, 1)
    row = pager.read_matrix_rows("token_embd.weight", token, 1)
    embedding = torch.from_numpy(gguf.dequantize(row, tensor.tensor_type))
    with torch.xpu.device(device.index):
        return embedding.to(device=device, dtype=dtype).unsqueeze(1).repeat(1, 4, 1)


def embed_tokens_multi(
    pager: BoundedGGUFReader,
    tokens: list[int],
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    device = torch.device(device)
    m_rows = len(tokens)
    if m_rows == 1:
        return embed_token(pager, tokens[0], device, dtype=dtype)
    tensor = pager.tensors["token_embd.weight"]
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None and device.index == vram_cache.primary_device:
        resident = vram_cache.get_dense_matrix("token_embd.weight")
        if resident is not None:
            with torch.xpu.device(device.index):
                tok_t = torch.tensor(tokens, dtype=torch.int64, device=device)
                emb = ggml_dequantize(
                    resident.index_select(0, tok_t),
                    tensor.tensor_type,
                    m_rows,
                    int(tensor.shape[0]),
                    dtype,
                )
                return emb.unsqueeze(1).repeat(1, 4, 1)
    return torch.cat([embed_token(pager, t, device, dtype=dtype) for t in tokens], dim=0)


def output_hidden(
    pager: BoundedGGUFReader,
    residual: torch.Tensor,
    final_mix: torch.Tensor,
) -> torch.Tensor:
    if (
        residual.device.type != "xpu"
        or residual.device.index is None
        or residual.dtype not in (torch.bfloat16, torch.float32)
        or residual.ndim != 3
        or residual.shape[:2] != (1, 4)
        or final_mix.device != residual.device
        or final_mix.dtype != torch.float32
        or final_mix.shape != (1, 4)
    ):
        raise ValueError("Invalid final decoder state")
    epsilon = float(
        pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
    )
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid output normalization epsilon")
    read_f32_xpu = getattr(pager, "read_f32_xpu", None)
    weight = (
        read_f32_xpu("output_norm.weight", residual.device)
        if read_f32_xpu is not None
        else torch.from_numpy(pager.read_f32_tensor("output_norm.weight")).to(residual.device)
    )
    with torch.xpu.device(residual.device.index):
        if getattr(pager, "expert_backend", "auto") == "triton":
            from deepseek_triton_moe_fast import fast_mhc_output_norm

            return fast_mhc_output_norm(residual, final_mix, weight, epsilon)
        hidden = (final_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
        return _normalize(hidden, weight, epsilon)


def output_hidden_multi(
    pager: BoundedGGUFReader,
    residuals_m: torch.Tensor,
    final_mixes_m: torch.Tensor,
) -> torch.Tensor:
    epsilon = float(
        pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
    )
    read_f32_xpu = getattr(pager, "read_f32_xpu", None)
    weight = (
        read_f32_xpu("output_norm.weight", residuals_m.device)
        if read_f32_xpu is not None
        else torch.from_numpy(pager.read_f32_tensor("output_norm.weight")).to(residuals_m.device)
    )
    with torch.xpu.device(residuals_m.device.index):
        hidden = (final_mixes_m.unsqueeze(-1) * residuals_m.float()).sum(dim=1).to(residuals_m.dtype)
        return _normalize(hidden, weight, epsilon)


def output_logits(
    pager: BoundedGGUFReader,
    residual: torch.Tensor,
    final_mix: torch.Tensor,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    if min_device_free_bytes < 0:
        raise ValueError("Invalid output projection memory limit")
    hidden = output_hidden(pager, residual, final_mix)
    return paged_matvec(pager, "output.weight", hidden, min_device_free_bytes)
