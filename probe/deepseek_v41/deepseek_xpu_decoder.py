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
        read_f32_xpu = getattr(pager, "read_f32_xpu", None)
        attn_w = (
            read_f32_xpu(f"blk.{layer}.attn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.attn_norm.weight")).to(attention.device)
        )
        post, comb, hidden, next_mix = mhc_pre_delayed(
            pager, layer, "attn", residual, previous_mix,
            min_device_free_bytes=attention.min_device_free_bytes,
            norm_weight=attn_w,
        )
        output, cache_row = attention.prepare(
            position, hidden, compressed=compressed, selected=selected,
            resolve_compressed=resolve_compressed,
        )
        residual = (
            mhc_post_torch(output, residual, post, comb)
            if residual.dtype == torch.float32
            else torch.ops._xpu_C.mhc_post(output, residual, post, comb)
        )
        ffn_w = (
            read_f32_xpu(f"blk.{layer}.ffn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.ffn_norm.weight")).to(attention.device)
        )
        post, comb, hidden, next_mix = mhc_pre_delayed(
            pager, layer, "ffn", residual, next_mix,
            min_device_free_bytes=attention.min_device_free_bytes,
            norm_weight=ffn_w,
        )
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


def decoder_layer_multi_batched(
    pager: BoundedGGUFReader,
    layer: int,
    start_pos: int,
    residuals_m: torch.Tensor,
    previous_mixes_m: torch.Tensor | None,
    attention: PagedAttention,
    *,
    engram_rows_per_tok: list[Sequence[int]] | None = None,
    resolve_compressed_multi: Callable[
        [torch.Tensor, torch.Tensor], list[tuple[torch.Tensor | None, torch.Tensor | None]]
    ] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fully vectorized [M, 4, H] decoder layer for large prefill batches (M > 8)."""
    from deepseek_xpu_engram import engram_forward_multi
    from deepseek_xpu_mhc import mhc_pre_delayed_multi
    from deepseek_xpu_moe import moe_forward_multi

    with torch.xpu.device(attention.device.index):
        if engram_rows_per_tok is not None:
            residuals_m = engram_forward_multi(
                pager, layer, engram_rows_per_tok, residuals_m,
                min_device_free_bytes=attention.min_device_free_bytes,
            )
        read_f32_xpu = getattr(pager, "read_f32_xpu", None)
        attn_w = (
            read_f32_xpu(f"blk.{layer}.attn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.attn_norm.weight")).to(attention.device)
        )
        post_a, comb_a, h_a, mix_mid = mhc_pre_delayed_multi(
            pager, layer, "attn", residuals_m, previous_mixes_m,
            min_device_free_bytes=attention.min_device_free_bytes,
            norm_weight=attn_w,
        )
        attn_out_m = attention.prepare_and_commit_multi(
            start_pos, h_a, resolve_compressed_multi=resolve_compressed_multi
        )
        residuals_m = (
            mhc_post_torch(attn_out_m, residuals_m, post_a, comb_a)
            if residuals_m.dtype == torch.float32
            else torch.ops._xpu_C.mhc_post(attn_out_m, residuals_m, post_a, comb_a)
        )

        ffn_w = (
            read_f32_xpu(f"blk.{layer}.ffn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.ffn_norm.weight")).to(attention.device)
        )
        post_f, comb_f, h_f, next_mix_m = mhc_pre_delayed_multi(
            pager, layer, "ffn", residuals_m, mix_mid,
            min_device_free_bytes=attention.min_device_free_bytes,
            norm_weight=ffn_w,
        )
        moe_out_m = moe_forward_multi(
            pager, layer, h_f,
            min_device_free_bytes=attention.min_device_free_bytes,
        )
        residuals_m = (
            mhc_post_torch(moe_out_m, residuals_m, post_f, comb_f)
            if residuals_m.dtype == torch.float32
            else torch.ops._xpu_C.mhc_post(moe_out_m, residuals_m, post_f, comb_f)
        )
        return residuals_m, next_mix_m


def decoder_layer_multi(
    pager: BoundedGGUFReader,
    layer: int,
    start_pos: int,
    residuals: list[torch.Tensor],
    previous_mixes: list[torch.Tensor | None],
    attention: PagedAttention,
    *,
    engram_rows_per_tok: list[Sequence[int]] | None = None,
    resolve_compressed_multi: Callable[
        [torch.Tensor, torch.Tensor], list[tuple[torch.Tensor | None, torch.Tensor | None]]
    ] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Batched M <= 4 decoder layer running QKV, Out_A/B, Router, and 3-Card MoE in M-wide tiles."""
    from deepseek_xpu_moe import moe_forward_multi

    m_rows = len(residuals)
    with torch.xpu.device(attention.device.index):
        if engram_rows_per_tok is not None:
            residuals = [
                engram_forward(
                    pager, layer, engram_rows_per_tok[i], residuals[i],
                    min_device_free_bytes=attention.min_device_free_bytes,
                )
                for i in range(m_rows)
            ]
        read_f32_xpu = getattr(pager, "read_f32_xpu", None)
        attn_w = (
            read_f32_xpu(f"blk.{layer}.attn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.attn_norm.weight")).to(attention.device)
        )
        posts_a, combs_a, h_a, mixes_mid = [], [], [], []
        for i in range(m_rows):
            p, c, h, nm = mhc_pre_delayed(
                pager, layer, "attn", residuals[i], previous_mixes[i],
                min_device_free_bytes=attention.min_device_free_bytes,
                norm_weight=attn_w,
            )
            posts_a.append(p); combs_a.append(c); h_a.append(h); mixes_mid.append(nm)

        attn_out_m = attention.prepare_and_commit_multi(
            start_pos, torch.cat(h_a, dim=0), resolve_compressed_multi=resolve_compressed_multi
        )
        for i in range(m_rows):
            o_i = attn_out_m[i : i + 1]
            residuals[i] = (
                mhc_post_torch(o_i, residuals[i], posts_a[i], combs_a[i])
                if residuals[i].dtype == torch.float32
                else torch.ops._xpu_C.mhc_post(o_i, residuals[i], posts_a[i], combs_a[i])
            )

        ffn_w = (
            read_f32_xpu(f"blk.{layer}.ffn_norm.weight", attention.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.ffn_norm.weight")).to(attention.device)
        )
        posts_f, combs_f, h_f, next_mixes = [], [], [], []
        for i in range(m_rows):
            p, c, h, nm = mhc_pre_delayed(
                pager, layer, "ffn", residuals[i], mixes_mid[i],
                min_device_free_bytes=attention.min_device_free_bytes,
                norm_weight=ffn_w,
            )
            posts_f.append(p); combs_f.append(c); h_f.append(h); next_mixes.append(nm)

        moe_out_m = moe_forward_multi(
            pager, layer, torch.cat(h_f, dim=0),
            min_device_free_bytes=attention.min_device_free_bytes,
        )
        for i in range(m_rows):
            o_i = moe_out_m[i : i + 1]
            residuals[i] = (
                mhc_post_torch(o_i, residuals[i], posts_f[i], combs_f[i])
                if residuals[i].dtype == torch.float32
                else torch.ops._xpu_C.mhc_post(o_i, residuals[i], posts_f[i], combs_f[i])
            )
        return residuals, next_mixes
