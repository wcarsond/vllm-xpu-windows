"""Single-token DeepSeek V4.1 decoder-layer experiment."""

from typing import Callable, Sequence

import torch
import vllm.model_executor.layers.mhc
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import PagedAttention, _normalize
from deepseek_xpu_engram import engram_forward
from deepseek_xpu_mhc import mhc_pre_delayed
from deepseek_xpu_moe import moe_forward


def decoder_layer(
    pager: BoundedGGUFReader,
    layer: int,
    position: int,
    residual: torch.Tensor,
    previous_mix: torch.Tensor | None,
    attention: PagedAttention,
    *,
    engram_rows: Sequence[int] | None = None,
    compressed: torch.Tensor | None = None,
    selected: torch.Tensor | None = None,
    resolve_compressed: Callable[
        [torch.Tensor, torch.Tensor], tuple[torch.Tensor | None, torch.Tensor | None]
    ] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one layer and commit its window cache only after the MoE succeeds."""
    if (
        attention.pager is not pager
        or attention.layer != layer
        or attention.next_position != position
        or residual.device != attention.device
        or residual.dtype != attention.dtype
        or residual.ndim != 3
        or residual.shape[:2] != (1, 4)
    ):
        raise ValueError("Invalid decoder layer state")
    has_engram = f"blk.{layer}.engram_kv.weight" in pager.tensors
    if has_engram != (engram_rows is not None):
        raise ValueError("Engram row IDs are required exactly for Engram layers")
    epsilon = float(
        pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
    )
    with torch.xpu.device(attention.device.index):
        if engram_rows is not None:
            residual = engram_forward(
                pager, layer, engram_rows, residual,
                min_device_free_bytes=attention.min_device_free_bytes,
            )
        post, comb, hidden, next_mix = mhc_pre_delayed(
            pager, layer, "attn", residual, previous_mix,
            min_device_free_bytes=attention.min_device_free_bytes,
        )
        read_f32_xpu = getattr(pager, "read_f32_xpu", None)
        weight = (
            read_f32_xpu(f"blk.{layer}.attn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.attn_norm.weight")).to(attention.device)
        )
        hidden = _normalize(hidden, weight, epsilon)
        output, cache_row = attention.prepare(
            position, hidden, compressed=compressed, selected=selected,
            resolve_compressed=resolve_compressed,
        )
        residual = (
            mhc_post_torch(output, residual, post, comb)
            if residual.dtype == torch.float32
            else torch.ops._xpu_C.mhc_post(output, residual, post, comb)
        )
        post, comb, hidden, next_mix = mhc_pre_delayed(
            pager, layer, "ffn", residual, next_mix,
            min_device_free_bytes=attention.min_device_free_bytes,
        )
        weight = (
            read_f32_xpu(f"blk.{layer}.ffn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.ffn_norm.weight")).to(attention.device)
        )
        hidden = _normalize(hidden, weight, epsilon)
        output = moe_forward(
            pager, layer, hidden, min_device_free_bytes=attention.min_device_free_bytes
        )
        residual = (
            mhc_post_torch(output, residual, post, comb)
            if residual.dtype == torch.float32
            else torch.ops._xpu_C.mhc_post(output, residual, post, comb)
        )
        attention.commit(position, cache_row)
        return residual, next_mix
