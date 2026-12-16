"""Paged DeepSeek V4.1 single-token attention projections."""

import math
from contextlib import nullcontext
from operator import index
from typing import Callable

import torch

from deepseek_gguf_attention import AttentionLayout
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_triton_moe_fast import (
    fast_apply_rotary_qkv,
    fast_apply_rotary_qkv_multi,
    fast_gather_mla_history,
    fast_ggml_moe_a8_triton,
    fast_ggml_mul_mat_vec_a8,
    fast_indexer_scores,
    fast_rms_norm,
    fast_split_qkv_rmsnorm,
)
from deepseek_xpu_block_cache import BlockWindowCache, RingWindowCache
from deepseek_xpu_linear import paged_matvec
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
from vllm.model_executor.layers.rotary_embedding.common import (
    yarn_find_correction_range,
    yarn_linear_ramp_mask,
)
from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface
from vllm_gguf_plugin.ops import get_triton_moe_block_m


def _cached_scalars(reader) -> dict[str, int | float]:
    cached = getattr(reader, "_cached_attn_scalars", None)
    if cached is None:
        f = reader.fields
        cached = {
            "heads": int(f["deepseek41.attention.head_count"].contents()),
            "eps": float(f["deepseek41.attention.layer_norm_rms_epsilon"].contents()),
            "rope_dim": int(f["deepseek41.rope.dimension_count"].contents()),
            "ctx_len": int(f["deepseek41.context_length"].contents()),
            "groups": int(f["deepseek41.attention.output_group_count"].contents()),
            "rank": int(f["deepseek41.attention.output_lora_rank"].contents()),
        }
        try:
            setattr(reader, "_cached_attn_scalars", cached)
        except AttributeError:
            pass
    return cached


def _cached_layout(reader) -> AttentionLayout:
    cached = getattr(reader, "_cached_attention_layout", None)
    if cached is None:
        cached = AttentionLayout.from_reader(reader)
        try:
            setattr(reader, "_cached_attention_layout", cached)
        except AttributeError:
            pass
    return cached


def _f32_on_device(pager: BoundedGGUFReader, name: str, device: torch.device) -> torch.Tensor:
    read_f32_xpu = getattr(pager, "read_f32_xpu", None)
    if read_f32_xpu is not None:
        return read_f32_xpu(name, device)
    return torch.from_numpy(pager.read_f32_tensor(name)).to(device)


def _normalize(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    if weight.shape != x.shape[1:]:
        raise ValueError("Norm dimensions do not match projection")
    if (
        x.device.type == "xpu"
        and x.ndim == 2
        and x.shape[0] == 1
        and weight.device == x.device
        and weight.dtype == torch.float32
        and x.is_contiguous()
    ):
        from deepseek_triton_moe_fast import fast_rms_norm

        return fast_rms_norm(x, weight, epsilon)
    x_float = x.float()
    return (
        x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + epsilon)
        * weight
    ).to(x.dtype)


def project_qkv(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized query latent, query and KV before rotary embedding."""
    if (
        inputs.device.type != "xpu"
        or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inputs.ndim != 2
        or inputs.shape[0] != 1
        or layer < 0
        or min_device_free_bytes < 0
    ):
        raise ValueError("Expected one floating-point XPU token and a valid layer")

    layout = _cached_layout(pager.reader)
    if layer >= len(layout.ratios):
        raise ValueError("Attention layer is outside the checkpoint")
    sc = _cached_scalars(pager.reader)
    heads = int(sc["heads"])
    epsilon = float(sc["eps"])
    if heads <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid attention metadata")

    with torch.xpu.device(inputs.device.index):
        prefix = f"blk.{layer}."
        q_norm = _f32_on_device(pager, prefix + "attn_q_a_norm.weight", inputs.device)
        kv_norm = _f32_on_device(pager, prefix + "attn_kv_a_norm.weight", inputs.device)
        vram_cache = getattr(pager, "vram_cache", None)
        fused_qkv = (
            vram_cache.get_dense_matrix(prefix + "_fused_q_a_kv.weight")
            if vram_cache is not None and inputs.device.index == vram_cache.primary_device
            else None
        )
        if fused_qkv is not None:
            qa_t = pager.tensors[prefix + "attn_q_a.weight"]
            qa_rows = qa_t.data.shape[0]
            total_rows = fused_qkv.shape[0]
            pager.ensure_device_free(
                inputs.device.index, min_device_free_bytes + total_rows * inputs.element_size()
            )
            both = fast_ggml_mul_mat_vec_a8(fused_qkv, inputs, qa_t.tensor_type, total_rows)
            q_latent, kv = fast_split_qkv_rmsnorm(both, q_norm, kv_norm, qa_rows, epsilon)
        else:
            q_latent = paged_matvec(
                pager, prefix + "attn_q_a.weight", inputs, min_device_free_bytes
            )
            kv = paged_matvec(
                pager, prefix + "attn_kv.weight", inputs, min_device_free_bytes
            )
            q_latent = _normalize(q_latent, q_norm, epsilon)
            kv = _normalize(kv, kv_norm, epsilon)
        q = paged_matvec(
            pager, prefix + "attn_q_b.weight", q_latent, min_device_free_bytes
        )
        if q.shape[1] != heads * kv.shape[1]:
            raise ValueError("Query and KV head dimensions do not match metadata")
        return q_latent, q.reshape(1, heads, kv.shape[1]), kv.unsqueeze(1)


def _get_rotary_table_or_vec(
    reader,
    compressed: bool,
    rotary_dim: int,
    position: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (cos_buf, sin_buf, elem_offset) with ZERO per-call slice-view allocations."""
    cache = getattr(reader, "_rotary_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(reader, "_rotary_cache", cache)
        except AttributeError:
            pass

    fields = reader.fields

    def metadata(name: str):
        return fields["deepseek41." + name].contents()

    freq_key = ("inv_freq", compressed, rotary_dim)
    inv_freq = cache.get(freq_key)
    if inv_freq is None:
        base = float(
            metadata("attention.compress_rope_freq_base" if compressed else "rope.freq_base")
        )
        if not math.isfinite(base) or base <= 1:
            raise ValueError("Invalid rotary frequency base")
        exponent = torch.arange(0, rotary_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / torch.pow(base, exponent / rotary_dim)
        if compressed:
            if metadata("rope.scaling.type") != "yarn":
                raise ValueError("Unsupported compressed rotary scaling")
            factor = float(metadata("rope.scaling.factor"))
            original_context = int(metadata("rope.scaling.original_context_length"))
            beta_fast = float(metadata("rope.scaling.yarn_beta_fast"))
            beta_slow = float(metadata("rope.scaling.yarn_beta_slow"))
            if (
                not math.isfinite(factor)
                or factor <= 0
                or original_context <= 0
                or not math.isfinite(beta_fast)
                or not math.isfinite(beta_slow)
                or beta_fast <= 0
                or beta_slow <= 0
            ):
                raise ValueError("Invalid YaRN metadata")
            low, high = yarn_find_correction_range(
                beta_fast, beta_slow, rotary_dim, base, original_context
            )
            mask = 1 - yarn_linear_ramp_mask(
                low, high, rotary_dim // 2, dtype=torch.float32
            )
            inv_freq = inv_freq / factor * (1 - mask) + inv_freq * mask
        cache[freq_key] = inv_freq.cpu()
        inv_freq = cache[freq_key]

    if device.type == "cpu":
        angle = inv_freq.cpu() * position
        return angle.cos(), angle.sin(), 0

    context_length = int(metadata("context_length"))
    table_len = min(context_length, 65536)
    if position < table_len:
        tbl_key = ("table", compressed, rotary_dim, device.type, device.index, table_len)
        tbl = cache.get(tbl_key)
        if tbl is None:
            positions = torch.arange(table_len, dtype=torch.float32, device="cpu").unsqueeze(1)
            angles = positions * inv_freq.cpu().unsqueeze(0)
            tbl = (angles.cos().contiguous().to(device), angles.sin().contiguous().to(device))
            cache[tbl_key] = tbl
        return tbl[0], tbl[1], position * (rotary_dim // 2)

    dev_freq_key = ("dev_freq", compressed, rotary_dim, device.type, device.index)
    dev_freq = cache.get(dev_freq_key)
    if dev_freq is None:
        dev_freq = inv_freq.to(device)
        cache[dev_freq_key] = dev_freq
    angle = dev_freq * float(position)
    return angle.cos(), angle.sin(), 0


def apply_rotary_multi(
    pager: BoundedGGUFReader,
    layer: int,
    positions_1d: torch.Tensor,
    q_m: torch.Tensor,
    kv_m: torch.Tensor | None = None,
    *,
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """1-launch batched V4.1 interleaved RoPE across M tokens."""
    layout = _cached_layout(pager.reader)
    sc = _cached_scalars(pager.reader)
    rotary_dim = int(sc["rope_dim"])
    compressed = layout.ratios[layer] != 0
    # Ensure _rotary_cache["inv_freq"] & ["dev_freq"] are populated
    _get_rotary_table_or_vec(pager.reader, compressed, rotary_dim, 100000, q_m.device)
    cache = getattr(pager.reader, "_rotary_cache")
    dev_freq = cache[("dev_freq", compressed, rotary_dim, q_m.device.type, q_m.device.index)]
    with torch.xpu.device(q_m.device.index):
        angles = positions_1d.to(dtype=torch.float32, device=q_m.device)[:, None] * dev_freq[None, :]
        cos_m = angles.cos()
        sin_m = angles.sin()
        if (rotary_dim // 2) in (16, 32, 64, 128) and getattr(pager, "expert_backend", "auto") == "triton":
            return fast_apply_rotary_qkv_multi(q_m, kv_m, cos_m, sin_m, rotary_dim, inverse=inverse)
        if inverse:
            sin_m = -sin_m
        cos_b = cos_m[:, None, :]
        sin_b = sin_m[:, None, :]

        def _rot(x: torch.Tensor) -> torch.Tensor:
            pairs = x[..., -rotary_dim:].float().reshape(*x.shape[:-1], -1, 2)
            even, odd = pairs.unbind(-1)
            rotated = torch.stack((even * cos_b - odd * sin_b, odd * cos_b + even * sin_b), dim=-1).reshape(
                *x.shape[:-1], rotary_dim
            )
            return torch.cat((x[..., :-rotary_dim], rotated.to(x.dtype)), dim=-1)

        return _rot(q_m), (_rot(kv_m) if kv_m is not None else None)


def apply_rotary(
    pager: BoundedGGUFReader,
    layer: int,
    position: int,
    q: torch.Tensor,
    kv: torch.Tensor | None = None,
    *,
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply V4.1 interleaved RoPE to the last dimensions of Q and optional KV."""
    if isinstance(layer, bool) or isinstance(position, bool):
        raise TypeError("Layer and position must be integers")
    layer, position = index(layer), index(position)
    layout = _cached_layout(pager.reader)
    if (
        layer < 0
        or layer >= len(layout.ratios)
        or position < 0
        or q.device.type not in ("cpu", "xpu")
        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or q.ndim != 3
        or q.shape[0] != 1
        or (
            kv is not None
            and (
                q.device != kv.device
                or q.dtype != kv.dtype
                or kv.ndim != 3
                or kv.shape[:2] != (1, 1)
                or q.shape[-1] != kv.shape[-1]
            )
        )
    ):
        raise ValueError("Invalid rotary embedding inputs")
    sc = _cached_scalars(pager.reader)
    rotary_dim = int(sc["rope_dim"])
    context_length = int(sc["ctx_len"])
    if rotary_dim <= 0 or rotary_dim % 2 or rotary_dim > q.shape[-1]:
        raise ValueError("Invalid rotary dimension")
    if position >= context_length:
        raise ValueError("Position exceeds the checkpoint context length")
    compressed = layout.ratios[layer] != 0

    device_context = (
        torch.xpu.device(q.device.index) if q.device.type == "xpu" else nullcontext()
    )
    with device_context:
        cos_b, sin_b, pos_off = _get_rotary_table_or_vec(
            pager.reader, compressed, rotary_dim, position, q.device
        )
        if (
            q.device.type == "xpu"
            and getattr(pager, "expert_backend", "auto") == "triton"
            and (rotary_dim // 2) in (16, 32, 64, 128)
        ):
            return fast_apply_rotary_qkv(
                q, kv, cos_b, sin_b, rotary_dim, pos_offset=pos_off, inverse=inverse
            )
        half = rotary_dim // 2
        cos = cos_b.view(-1)[pos_off : pos_off + half]
        sin = sin_b.view(-1)[pos_off : pos_off + half]
        if inverse:
            sin = -sin

        def rotate(x: torch.Tensor) -> torch.Tensor:
            pairs = x[..., -rotary_dim:].float().reshape(*x.shape[:-1], -1, 2)
            even, odd = pairs.unbind(-1)
            rotated = torch.stack(
                (even * cos - odd * sin, odd * cos + even * sin), dim=-1
            ).reshape(*x.shape[:-1], rotary_dim)
            return torch.cat((x[..., :-rotary_dim], rotated.to(x.dtype)), dim=-1)

        return rotate(q), (rotate(kv) if kv is not None else None)


def attention_output(
    pager: BoundedGGUFReader,
    layer: int,
    position: int,
    attention: torch.Tensor,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Inverse-rotate and apply the grouped V4.1 output projections."""
    sc = _cached_scalars(pager.reader)
    heads = int(sc["heads"])
    groups = int(sc["groups"])
    rank = int(sc["rank"])
    if (
        attention.device.type != "xpu"
        or attention.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or attention.ndim != 3
        or attention.shape[0] != 1
        or heads <= 0
        or groups <= 0
        or rank <= 0
        or attention.shape[1] != heads
        or heads % groups
        or min_device_free_bytes < 0
    ):
        raise ValueError("Invalid grouped attention output")
    prefix = f"blk.{layer}."
    with torch.xpu.device(attention.device.index):
        rotated, _ = apply_rotary(
            pager, layer, position, attention, None, inverse=True
        )
        inputs = rotated.reshape(groups, -1)
        name = prefix + "attn_output_a.weight"
        weight = pager.tensors[name]
        if int(weight.shape[0]) != inputs.shape[1] or int(weight.shape[1]) != groups * rank:
            raise ValueError("Grouped attention projection dimensions do not match")
        vram_cache = getattr(pager, "vram_cache", None)
        resident = (
            vram_cache.get_dense_matrix(name)
            if vram_cache is not None and attention.device.index == vram_cache.primary_device
            else None
        )
        if resident is not None and getattr(pager, "expert_backend", "auto") == "triton":
            align_cache = getattr(pager, "_attn_group_align", None)
            if align_cache is None:
                align_cache = {}
                setattr(pager, "_attn_group_align", align_cache)
            block_m = get_triton_moe_block_m(weight.tensor_type)
            align_key = (attention.device.index, groups, block_m)
            aligned = align_cache.get(align_key)
            if aligned is None:
                local = torch.arange(
                    groups, dtype=torch.int32, device=attention.device
                ).reshape(groups, 1)
                aligned = moe_align_block_size(local, block_m, groups)
                align_cache[align_key] = aligned
            sorted_ids, aligned_eids, padded = aligned
            w_grouped = resident.reshape(groups, rank, resident.shape[1])
            grouped_out = fast_ggml_moe_a8_triton(
                inputs, w_grouped, sorted_ids, aligned_eids, padded,
                weight.tensor_type, rank, 1, groups,
            ).reshape(1, groups * rank)
            return paged_matvec(
                pager, prefix + "attn_output_b.weight",
                grouped_out, min_device_free_bytes,
            )
        projected = [
            paged_matvec(
                pager, name, inputs[group : group + 1], min_device_free_bytes,
                row_start=group * rank, row_count=rank,
            )
            for group in range(groups)
        ]
        return paged_matvec(
            pager, prefix + "attn_output_b.weight",
            torch.cat(projected, dim=1), min_device_free_bytes,
        )


class PagedAttention:
    """Single-sequence eager V4.1 attention with externally selected compressed rows."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        layer: int,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        min_device_free_bytes: int = 512 * 1024**2,
        block_cache: BlockWindowCache | RingWindowCache | None = None,
    ) -> None:
        layout = AttentionLayout.from_reader(pager.reader)
        device = torch.device(device)
        if (
            layer < 0
            or layer >= len(layout.ratios)
            or device.type != "xpu"
            or device.index is None
            or dtype not in (torch.bfloat16, torch.float32)
            or min_device_free_bytes < 0
        ):
            raise ValueError("A valid layer and explicit XPU device are required")
        window = int(pager.reader.fields["deepseek41.attention.sliding_window"].contents())
        if window <= 0:
            raise ValueError("Invalid attention window")
        if block_cache is not None and (
            block_cache.blocks.device != device
            or block_cache.blocks.dtype != dtype
            or block_cache.window != window
        ):
            raise ValueError("Block cache does not match attention configuration")
        sink = torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.attn_sinks.weight"))
        heads = int(pager.reader.fields["deepseek41.attention.head_count"].contents())
        if sink.shape != (heads,):
            raise ValueError("Attention sink dimensions do not match")
        with torch.xpu.device(device.index):
            free, _ = torch.xpu.mem_get_info(device.index)
            cache_bytes = 0 if block_cache is not None else window * 512 * torch.empty((), dtype=dtype).element_size()
            if free < min_device_free_bytes + cache_bytes + sink.numel() * 4:
                raise MemoryError("Insufficient XPU memory headroom for attention cache")
            self.cache = (
                torch.empty((window, 1, 512), dtype=dtype, device=device)
                if block_cache is None else block_cache
            )
            self.sink = sink.to(device)
        self.pager = pager
        self.layer = layer
        self.ratio = layout.ratios[layer]
        self.device = device
        self.dtype = dtype
        self.window = window
        self.top_k = int(pager.reader.fields["deepseek41.attention.indexer.top_k"].contents())
        if self.top_k <= 0:
            raise ValueError("Invalid attention indexer top-k")
        self.min_device_free_bytes = min_device_free_bytes
        self.next_position = 0

    def prepare(
        self,
        position: int,
        inputs: torch.Tensor,
        *,
        compressed: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
        resolve_compressed: Callable[
            [torch.Tensor, torch.Tensor], tuple[torch.Tensor | None, torch.Tensor | None]
        ] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(position, bool):
            raise TypeError("Position must be an integer")
        position = index(position)
        if (
            position != self.next_position
            or inputs.device != self.device
            or inputs.dtype != self.dtype
            or inputs.ndim != 2
            or inputs.shape[0] != 1
        ):
            raise ValueError("Expected the next position and one token on the cache device")
        if resolve_compressed is not None and (compressed is not None or selected is not None):
            raise ValueError("Use either a compressed cache resolver or explicit rows")
        with torch.xpu.device(self.device.index):
            latent, query, kv = project_qkv(
                self.pager, self.layer, inputs,
                min_device_free_bytes=self.min_device_free_bytes,
            )
            if resolve_compressed is not None:
                compressed, selected = resolve_compressed(inputs, latent)
            visible = (position + 1) // self.ratio if self.ratio else 0
            if visible:
                if (
                    compressed is None
                    or selected is None
                    or compressed.device != self.device
                    or compressed.dtype != self.dtype
                    or compressed.shape != (visible, 1, 512)
                    or selected.device != self.device
                    or selected.dtype != torch.int64
                    or selected.ndim != 1
                    or selected.numel() != min(self.top_k, visible)
                ):
                    raise ValueError("Invalid visible compressed cache or selection")
                if resolve_compressed is None:
                    selected_ids = selected.cpu().tolist()
                    if (
                        len(set(selected_ids)) != len(selected_ids)
                        or min(selected_ids) < 0
                        or max(selected_ids) >= visible
                    ):
                        raise ValueError("Compressed selection contains invalid row indices")
            elif compressed is not None or selected is not None:
                raise ValueError("Compressed rows are not visible at this position")
            query, kv = apply_rotary(self.pager, self.layer, position, query, kv)
            slot = position % self.window
            if (
                isinstance(self.cache, (BlockWindowCache, RingWindowCache))
                and self.device.type == "xpu"
                and getattr(self.pager, "expert_backend", "auto") == "triton"
                and self.cache.blocks.stride(0) == self.cache.blocks.shape[1] * self.cache.blocks.stride(1)
            ):
                from deepseek_triton_moe_fast import fast_gather_mla_history

                if isinstance(self.cache, RingWindowCache):
                    win_idx = self.cache.win_indices(position)
                else:
                    self.cache._slot(position)
                    start_w = max(0, position - self.window + 1)
                    win_idx = (
                        self.cache._flat_positions[start_w:position]
                        if (start_w < position and self.cache._flat_positions is not None)
                        else None
                    )
                history = fast_gather_mla_history(
                    self.cache.blocks, win_idx, kv, compressed, selected
                )
            else:
                if isinstance(self.cache, (BlockWindowCache, RingWindowCache)):
                    history = self.cache.history(position, kv)
                elif position < self.window:
                    history = torch.cat((self.cache[:position], kv), dim=0)
                else:
                    history = torch.cat((self.cache[slot + 1 :], self.cache[:slot], kv), dim=0)
                if compressed is not None and selected is not None:
                    history = torch.cat((history, compressed.index_select(0, selected)), dim=0)
            if self.dtype == torch.float32:
                scores = query[0] @ history[:, 0].T * (512**-0.5)
                probabilities = torch.softmax(
                    torch.cat((scores, self.sink[:, None]), dim=1), dim=1
                )[:, :-1]
                result = (probabilities @ history[:, 0]).unsqueeze(0)
            else:
                h_len = history.shape[0]
                idx_cache = getattr(self.pager, "_mla_indices_cache", None)
                if idx_cache is None:
                    idx_cache = {}
                    setattr(self.pager, "_mla_indices_cache", idx_cache)
                idx_key = (self.device.index, h_len)
                indices = idx_cache.get(idx_key)
                if indices is None:
                    padded = (h_len + 15) // 16 * 16
                    indices = torch.full((1, 1, padded), -1, dtype=torch.int32, device=self.device)
                    indices[0, 0, :h_len] = torch.arange(
                        h_len, dtype=torch.int32, device=self.device
                    )
                    idx_cache[idx_key] = indices
                result, _, _ = triton_bf16_mla_sparse_interface(
                    query, history, indices, 512**-0.5,
                    d_v=512, block_dpe=0, attn_sink=self.sink,
                )
            output = attention_output(
                self.pager, self.layer, position, result.to(inputs.dtype),
                min_device_free_bytes=self.min_device_free_bytes,
            )
            return output, kv

    def commit(self, position: int, kv: torch.Tensor) -> None:
        if (
            position != self.next_position
            or kv.device != self.device
            or kv.dtype != self.dtype
            or kv.shape != (1, 1, 512)
        ):
            raise ValueError("Invalid attention cache commit")
        with torch.xpu.device(self.device.index):
            if isinstance(self.cache, (BlockWindowCache, RingWindowCache)):
                self.cache.commit(position, kv)
            else:
                slot = position % self.window
                self.cache[slot].copy_(kv[0])
            self.next_position += 1

    def rewind(self, new_position: int) -> None:
        if new_position < 0 or new_position > self.next_position:
            raise ValueError("Invalid attention rewind position")
        self.next_position = new_position

    def append(
        self,
        position: int,
        inputs: torch.Tensor,
        *,
        compressed: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output, kv = self.prepare(
            position, inputs, compressed=compressed, selected=selected
        )
        self.commit(position, kv)
        return output

    def prepare_and_commit_multi(
        self,
        start_pos: int,
        inputs_m: torch.Tensor,
        *,
        resolve_compressed_multi: Callable[
            [torch.Tensor, torch.Tensor], list[tuple[torch.Tensor | None, torch.Tensor | None]]
        ] | None = None,
    ) -> torch.Tensor:
        """Batched M <= 4 causal MLA: 1x QKV GEMM + 1x Q_B GEMM + 1x grouped Out_A + 1x Out_B GEMM."""
        from deepseek_triton_moe_fast import pack_multi_tok_moe_tables_cpu
        import numpy as np

        m_rows = inputs_m.shape[0]
        if start_pos != self.next_position:
            raise ValueError("Expected next_position at start of multi-token attention")
        sc = _cached_scalars(self.pager.reader)
        heads = int(sc["heads"])
        groups = int(sc["groups"])
        rank = int(sc["rank"])
        eps = float(sc["eps"])
        prefix = f"blk.{self.layer}."
        vram_cache = getattr(self.pager, "vram_cache", None)
        if vram_cache is None or self.device.index != vram_cache.primary_device or self.dtype != torch.bfloat16:
            outs = []
            comp_list = None
            for m_i in range(m_rows):
                if resolve_compressed_multi is not None and comp_list is None:
                    # Fallback single-token loop via single-row project_qkv
                    ql_all, q_all, kv_all = [], [], []
                    for j in range(m_rows):
                        ql1, q1, kv1 = project_qkv(self.pager, self.layer, inputs_m[j : j + 1], min_device_free_bytes=self.min_device_free_bytes)
                        ql_all.append(ql1); q_all.append(q1); kv_all.append(kv1)
                    comp_list = resolve_compressed_multi(inputs_m, torch.cat(ql_all, dim=0))
                cp, sl = comp_list[m_i] if comp_list is not None else (None, None)
                o1, kv1 = self.prepare(start_pos + m_i, inputs_m[m_i : m_i + 1], compressed=cp, selected=sl)
                self.commit(start_pos + m_i, kv1)
                outs.append(o1)
            return torch.cat(outs, dim=0)

        with torch.xpu.device(self.device.index):
            q_norm = _f32_on_device(self.pager, prefix + "attn_q_a_norm.weight", self.device)
            kv_norm = _f32_on_device(self.pager, prefix + "attn_kv_a_norm.weight", self.device)
            fused_qkv = vram_cache.get_dense_matrix(prefix + "_fused_q_a_kv.weight")
            w_qb = vram_cache.get_dense_matrix(prefix + "attn_q_b.weight")
            w_oa = vram_cache.get_dense_matrix(prefix + "attn_output_a.weight")
            w_ob = vram_cache.get_dense_matrix(prefix + "attn_output_b.weight")
            assert fused_qkv is not None and w_qb is not None and w_oa is not None and w_ob is not None

            qa_t = self.pager.tensors[prefix + "attn_q_a.weight"]
            qb_t = self.pager.tensors[prefix + "attn_q_b.weight"]
            oa_t = self.pager.tensors[prefix + "attn_output_a.weight"]
            ob_t = self.pager.tensors[prefix + "attn_output_b.weight"]
            qa_rows = qa_t.data.shape[0]

            # 1) Single BM=4 QKV GEMM + 1-launch split+RMSNorm + single BM=4 Q_B GEMM for all M tokens!
            both_m = fast_ggml_mul_mat_vec_a8(fused_qkv, inputs_m, qa_t.tensor_type, fused_qkv.shape[0])
            qlat_m, kv_m = fast_split_qkv_rmsnorm(both_m, q_norm, kv_norm, qa_rows, eps)
            q_m = fast_ggml_mul_mat_vec_a8(w_qb, qlat_m, qb_t.tensor_type, w_qb.shape[0])

            comp_pairs = (
                resolve_compressed_multi(inputs_m, qlat_m)
                if resolve_compressed_multi is not None
                else [(None, None)] * m_rows
            )

            # 2) Fast 1-launch batched MLA when m_rows > 8 on RingWindowCache; step-by-step for M<=8 decode!
            if m_rows > 8 and isinstance(self.cache, RingWindowCache):
                self.cache._slot(start_pos + m_rows - 1)
                pos_vec = torch.arange(start_pos, start_pos + m_rows, dtype=torch.int64, device=self.device)
                q_rot_m, kv_rot_m = apply_rotary_multi(
                    self.pager, self.layer, pos_vec,
                    q_m.view(m_rows, heads, 512), kv_m.view(m_rows, 1, 512),
                )
                assert kv_rot_m is not None
                win_idx_0 = self.cache.win_indices(start_pos)
                p_len = 0 if win_idx_0 is None else win_idx_0.numel()
                prior_kv = (
                    self.cache.blocks[0].index_select(0, win_idx_0)
                    if win_idx_0 is not None
                    else kv_rot_m[:0]
                )
                base_p = start_pos - p_len
                pos_i32 = pos_vec.to(torch.int32)
                w_start_vec = torch.clamp(pos_i32 - self.window + 1, min=0)
                w_len_vec = pos_i32 - w_start_vec + 1

                last_comp = comp_pairs[-1][0]
                if last_comp is None:
                    kv_pool = torch.cat((prior_kv, kv_rot_m), dim=0)
                    padded_k = (int(min(start_pos + m_rows, self.window)) + 15) // 16 * 16
                    cols = torch.arange(padded_k, dtype=torch.int32, device=self.device)[None, :]
                    idx_tail = torch.where(
                        cols < w_len_vec[:, None],
                        (w_start_vec - base_p)[:, None] + cols,
                        -1,
                    ).unsqueeze(1)
                else:
                    kv_pool = torch.cat((prior_kv, kv_rot_m, last_comp), dim=0)
                    comp_offset = p_len + m_rows
                    c_lens = [0 if s is None else s.numel() for _, s in comp_pairs]
                    max_c = max(1, max(c_lens))
                    c_len_vec = torch.tensor(c_lens, dtype=torch.int32, device=self.device)
                    comp_mat = torch.zeros((m_rows, max_c), dtype=torch.int32, device=self.device)
                    # Batch-copy contiguous runs with equal length (99% of prefill has c_len == top_k!)
                    run_i = 0
                    while run_i < m_rows:
                        cl = c_lens[run_i]
                        if cl == 0:
                            run_i += 1
                            continue
                        run_end = run_i + 1
                        while run_end < m_rows and c_lens[run_end] == cl:
                            run_end += 1
                        stacked = torch.stack(
                            [comp_pairs[k][1] for k in range(run_i, run_end)], dim=0  # type: ignore[misc]
                        ).to(torch.int32)
                        comp_mat[run_i:run_end, :cl] = stacked
                        run_i = run_end
                    tot_len_vec = w_len_vec + c_len_vec
                    padded_k = (self.window + max_c + 15) // 16 * 16
                    cols = torch.arange(padded_k, dtype=torch.int32, device=self.device)[None, :]
                    c_gidx = (cols - w_len_vec[:, None]).clamp(0, max_c - 1).to(torch.int64)
                    c_vals = comp_offset + torch.gather(comp_mat, 1, c_gidx)
                    w_vals = (w_start_vec - base_p)[:, None] + cols
                    idx_tail = torch.where(
                        cols < w_len_vec[:, None],
                        w_vals,
                        torch.where(cols < tot_len_vec[:, None], c_vals, -1),
                    ).unsqueeze(1)

                attn_m, _, _ = triton_bf16_mla_sparse_interface(
                    q_rot_m, kv_pool, idx_tail, 512**-0.5, d_v=512, block_dpe=0, attn_sink=self.sink
                )
                del q_m, q_rot_m, kv_pool, idx_tail
                rot_m, _ = apply_rotary_multi(
                    self.pager, self.layer, pos_vec, attn_m.to(inputs_m.dtype), None, inverse=True
                )
                del attn_m
                tail_n = min(m_rows, self.cache.ring_cap)
                tail_slots = pos_vec[m_rows - tail_n :] % self.cache.ring_cap
                self.cache.blocks[0].index_copy_(0, tail_slots, kv_rot_m[m_rows - tail_n :])
                del kv_rot_m
                self.next_position += m_rows
                rot_2d = rot_m.reshape(m_rows * groups, -1)
            else:
                rot_outs: list[torch.Tensor] = []
                idx_cache = getattr(self.pager, "_mla_indices_cache", None)
                if idx_cache is None:
                    idx_cache = {}
                    setattr(self.pager, "_mla_indices_cache", idx_cache)
                use_fast_hist = (
                    isinstance(self.cache, (BlockWindowCache, RingWindowCache))
                    and self.cache.blocks.stride(0) == self.cache.blocks.shape[1] * self.cache.blocks.stride(1)
                )
                for m_i in range(m_rows):
                    pos = start_pos + m_i
                    q_1 = q_m[m_i : m_i + 1].view(1, heads, 512)
                    kv_1 = kv_m[m_i : m_i + 1].view(1, 1, 512)
                    q_r, kv_r = apply_rotary(self.pager, self.layer, pos, q_1, kv_1)
                    assert kv_r is not None
                    comp_m, sel_m = comp_pairs[m_i]
                    if use_fast_hist:
                        if isinstance(self.cache, RingWindowCache):
                            win_idx = self.cache.win_indices(pos)
                        else:
                            assert isinstance(self.cache, BlockWindowCache)
                            self.cache._slot(pos)
                            start_w = max(0, pos - self.window + 1)
                            win_idx = (
                                self.cache._flat_positions[start_w:pos]
                                if (start_w < pos and self.cache._flat_positions is not None)
                                else None
                            )
                        history = fast_gather_mla_history(self.cache.blocks, win_idx, kv_r, comp_m, sel_m)
                    else:
                        slot = pos % self.window
                        if isinstance(self.cache, (BlockWindowCache, RingWindowCache)):
                            history = self.cache.history(pos, kv_r)
                        elif pos < self.window:
                            history = torch.cat((self.cache[:pos], kv_r), dim=0)
                        else:
                            history = torch.cat((self.cache[slot + 1 :], self.cache[:slot], kv_r), dim=0)
                        if comp_m is not None and sel_m is not None:
                            history = torch.cat((history, comp_m.index_select(0, sel_m)), dim=0)

                    h_len = history.shape[0]
                    idx_key = (self.device.index, h_len)
                    indices = idx_cache.get(idx_key)
                    if indices is None:
                        padded = (h_len + 15) // 16 * 16
                        indices = torch.full((1, 1, padded), -1, dtype=torch.int32, device=self.device)
                        indices[0, 0, :h_len] = torch.arange(h_len, dtype=torch.int32, device=self.device)
                        idx_cache[idx_key] = indices
                    attn_1, _, _ = triton_bf16_mla_sparse_interface(
                        q_r, history, indices, 512**-0.5, d_v=512, block_dpe=0, attn_sink=self.sink
                    )
                    rot_1, _ = apply_rotary(self.pager, self.layer, pos, attn_1.to(inputs_m.dtype), None, inverse=True)
                    rot_outs.append(rot_1)
                    self.commit(pos, kv_r)
                rot_2d = torch.cat(rot_outs, dim=0).reshape(m_rows * groups, -1)

            # 3) Grouped Out_A (BM=32 when M>=32, BM=4 when M<32) + Out_B GEMM!
            out_a_bm = 32 if m_rows >= 32 else 4
            align_cache = getattr(self.pager, "_attn_multi_group_align", None)
            if align_cache is None:
                align_cache = {}
                setattr(self.pager, "_attn_multi_group_align", align_cache)
            mg_key = (self.device.index, m_rows, groups, out_a_bm)
            mg_tbl = align_cache.get(mg_key)
            if mg_tbl is None:
                max_blks = ((m_rows + out_a_bm - 1) // out_a_bm) * groups
                s_np = np.zeros((max_blks * out_a_bm,), dtype=np.int32)
                e_np = np.zeros((max_blks,), dtype=np.int32)
                nb = pack_multi_tok_moe_tables_cpu(
                    [list(range(groups)) for _ in range(m_rows)], groups, s_np, e_np, block_m=out_a_bm
                )
                mg_tbl = (
                    torch.from_numpy(s_np[: nb * out_a_bm]).to(self.device),
                    torch.from_numpy(e_np[:nb]).to(self.device),
                    torch.tensor([nb * out_a_bm], dtype=torch.int32, device=self.device),
                )
                align_cache[mg_key] = mg_tbl
            s_tbl, e_tbl, p_tbl = mg_tbl
            w_grouped = w_oa.reshape(groups, rank, w_oa.shape[1])
            go_m = fast_ggml_moe_a8_triton(
                rot_2d, w_grouped, s_tbl, e_tbl, p_tbl,
                oa_t.tensor_type, rank, 1, m_rows * groups, block_m=out_a_bm,
            ).reshape(m_rows, groups * rank)
            return fast_ggml_mul_mat_vec_a8(w_ob, go_m, ob_t.tensor_type, w_ob.shape[0])


def _dense_proj_multi(
    pager: BoundedGGUFReader,
    name: str,
    inputs_m: torch.Tensor,
    min_device_free_bytes: int,
) -> torch.Tensor:
    m_rows = inputs_m.shape[0]
    if m_rows == 1:
        return paged_matvec(pager, name, inputs_m, min_device_free_bytes)
    t = pager.tensors[name]
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None and inputs_m.device.index == vram_cache.primary_device:
        resident = vram_cache.get_dense_matrix(name)
        if resident is not None:
            return fast_ggml_mul_mat_vec_a8(resident, inputs_m, t.tensor_type, resident.shape[0])
    if int(t.tensor_type) == 0:
        w_f32 = _f32_on_device(pager, name, inputs_m.device)
        out = inputs_m.float() @ w_f32.T
        return out if inputs_m.dtype == torch.float32 else out.to(inputs_m.dtype)
    return torch.cat(
        [paged_matvec(pager, name, inputs_m[i : i + 1], min_device_free_bytes) for i in range(m_rows)],
        dim=0,
    )


def select_compressed(
    pager: BoundedGGUFReader,
    layer: int,
    position: int,
    hidden: torch.Tensor,
    query_latent: torch.Tensor,
    keys: torch.Tensor,
    *,
    candidate_blocks: torch.Tensor | None = None,
    min_device_free_bytes: int = 512 * 1024**2,
    trusted_candidates: bool = False,
    preprojected: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select visible compressed rows at an index-source layer."""
    if isinstance(layer, bool) or isinstance(position, bool):
        raise TypeError("Layer and position must be integers")
    layer, position = index(layer), index(position)
    layout = _cached_layout(pager.reader)
    if (
        layer < 0
        or layer >= len(layout.ratios)
        or layout.index_sources[layer] != layer
        or position < 0
        or hidden.device.type != "xpu"
        or hidden.dtype not in (torch.bfloat16, torch.float32)
        or hidden.ndim != 2
        or hidden.shape[0] != 1
        or query_latent.device != hidden.device
        or query_latent.dtype != hidden.dtype
        or query_latent.ndim != 2
        or query_latent.shape[0] != 1
        or keys.device != hidden.device
        or keys.dtype != hidden.dtype
        or keys.ndim != 3
        or keys.shape[1] != 1
        or keys.shape[0] == 0
        or keys.shape[0] > (position + 1) // layout.ratios[layer]
        or min_device_free_bytes < 0
    ):
        raise ValueError("Invalid compressed-indexer inputs")
    fields = pager.reader.fields
    heads = int(fields["deepseek41.attention.indexer.head_count"].contents())
    width = int(fields["deepseek41.attention.indexer.key_length"].contents())
    top_k = int(fields["deepseek41.attention.indexer.top_k"].contents())
    if heads <= 0 or width <= 0 or top_k <= 0 or keys.shape[2] != width:
        raise ValueError("Invalid compressed-indexer metadata")
    source = layout.candidate_source
    needs_candidates = source is not None and layer > source
    if needs_candidates != (candidate_blocks is not None):
        raise ValueError("Candidate blocks are required only after the candidate source")
    block_size = layout.candidate_block_size
    if candidate_blocks is not None:
        if (
            block_size is None
            or candidate_blocks.device != hidden.device
            or candidate_blocks.dtype != torch.int64
            or candidate_blocks.ndim != 1
            or candidate_blocks.numel() == 0
        ):
            raise ValueError("Invalid compressed-indexer candidate blocks")
    score_bytes = keys.shape[0] * 4
    chunk_size = min(keys.shape[0], 8192)
    temporary_bytes = chunk_size * (width + heads) * 4
    if score_bytes > pager.max_read_bytes or temporary_bytes > pager.max_read_bytes:
        raise MemoryError("Compressed-indexer scoring exceeds max_read_bytes")

    with torch.xpu.device(hidden.device.index):
        if not trusted_candidates and candidate_blocks is not None and (
            torch.any(candidate_blocks < 0).item()
            or torch.any(
                candidate_blocks >= (keys.shape[0] + block_size - 1) // block_size
            ).item()
        ):
            raise ValueError("Invalid compressed-indexer candidate blocks")
        ensure_free = getattr(pager, "ensure_device_free", None)
        if ensure_free is not None:
            ensure_free(hidden.device.index, min_device_free_bytes + score_bytes + temporary_bytes)
        else:
            free, _ = torch.xpu.mem_get_info(hidden.device.index)
            if free < min_device_free_bytes + score_bytes + temporary_bytes:
                raise MemoryError("Insufficient XPU memory headroom for compressed indexer")
        prefix = f"blk.{layer}."
        if preprojected is not None:
            query, weights = preprojected
        else:
            query = paged_matvec(
                pager, prefix + "indexer.attn_q_b.weight",
                query_latent, min_device_free_bytes,
            )
            weights = paged_matvec(
                pager, prefix + "indexer.proj.weight", hidden, min_device_free_bytes,
            )
        if query.shape[1] != heads * width or weights.shape[1] != heads:
            raise ValueError("Compressed-indexer projection dimensions do not match")
        query = query.reshape(1, heads, width)
        query, _ = apply_rotary(pager, layer, position, query, None)
        inv_scale = (heads * width) ** -0.5
        use_fast_idx = (
            getattr(pager, "expert_backend", "auto") == "triton"
            and keys.shape[0] <= 1048576
            and heads in (16, 32, 64, 128)
            and width in (64, 128, 256)
        )
        if use_fast_idx:
            from deepseek_triton_moe_fast import fast_indexer_scores

            use_cand_in_kernel = (
                source != layer and candidate_blocks is not None and trusted_candidates
            )
            scores = fast_indexer_scores(
                query,
                weights,
                keys,
                inv_scale,
                candidate_blocks=candidate_blocks if use_cand_in_kernel else None,
                block_size=block_size or 1,
            )
        else:
            use_cand_in_kernel = False
            weighted = weights.float().reshape(heads, 1) * inv_scale
            scores = torch.empty(keys.shape[0], dtype=torch.float32, device=hidden.device)
            for start in range(0, keys.shape[0], chunk_size):
                part = keys[start : start + chunk_size, 0].float()
                logits = torch.relu(query[0].float() @ part.T)
                scores[start : start + part.shape[0]] = (logits * weighted).sum(dim=0)

        selected_blocks = None
        if source == layer:
            assert block_size is not None and layout.candidate_top_k_blocks is not None
            block_count = (keys.shape[0] + block_size - 1) // block_size
            padded = torch.full(
                (block_count * block_size,), -torch.inf,
                dtype=torch.float32, device=hidden.device,
            )
            padded[: scores.numel()] = scores
            block_scores = padded.reshape(block_count, block_size).max(dim=1).values
            block_scores[-1] += 1e30
            selected_blocks = torch.topk(
                block_scores, min(layout.candidate_top_k_blocks, block_count)
            ).indices
        elif candidate_blocks is not None and not use_cand_in_kernel:
            assert block_size is not None
            permitted = torch.zeros(
                (keys.shape[0] + block_size - 1) // block_size,
                dtype=torch.bool, device=hidden.device,
            )
            permitted[candidate_blocks] = True
            mask = permitted.repeat_interleave(block_size)[: keys.shape[0]]
            scores.masked_fill_(~mask, -torch.inf)
            if not trusted_candidates and mask.sum().item() < min(top_k, keys.shape[0]):
                raise ValueError("Candidate blocks do not contain enough compressed rows")
        selected = torch.topk(scores, min(top_k, keys.shape[0])).indices
        return selected, selected_blocks


class CompressedKV:
    """Single-sequence, in-order compressed-KV source prototype."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        layer: int,
        *,
        min_device_free_bytes: int = 512 * 1024**2,
    ) -> None:
        layout = AttentionLayout.from_reader(pager.reader)
        if (
            layer < 0
            or layer >= len(layout.ratios)
            or layout.kv_sources[layer] != layer
            or min_device_free_bytes < 0
        ):
            raise ValueError("A valid compressed-KV source layer is required")
        self.pager = pager
        self.layer = layer
        self.ratio = layout.ratios[layer]
        self.min_device_free_bytes = min_device_free_bytes
        self.next_position = 0
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None
        self.pending_dtype: torch.dtype | None = None
        self._even_pending: dict[int, tuple[torch.Tensor, torch.Tensor, torch.dtype]] = {}

    def rewind(self, new_position: int) -> None:
        if new_position < 0 or new_position > self.next_position:
            raise ValueError("Invalid compressed-KV rewind position")
        for k in [p for p in self._even_pending if p >= new_position]:
            del self._even_pending[k]
        if self.ratio == 2 and (new_position % 2 == 1):
            saved = self._even_pending.get(new_position - 1)
            if saved is None:
                raise RuntimeError(f"Missing saved even pending state at {new_position - 1}")
            self.pending = (saved[0], saved[1])
            self.pending_dtype = saved[2]
        else:
            self.pending = None
            self.pending_dtype = None
        self.next_position = new_position

    def append(
        self, position: int, inputs: torch.Tensor
    ) -> tuple[int, torch.Tensor, torch.Tensor] | None:
        if isinstance(position, bool):
            raise TypeError("Position must be an integer")
        position = index(position)
        if (
            position != self.next_position
            or inputs.device.type != "xpu"
            or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or inputs.ndim != 2
            or inputs.shape[0] != 1
        ):
            raise ValueError("Expected the next position and one floating-point XPU token")
        if self.pending is not None and (
            self.pending[0].device != inputs.device
            or self.pending_dtype != inputs.dtype
        ):
            raise ValueError("Pending compression state must remain on the same device")
        pager, layer = self.pager, self.layer
        prefix = f"blk.{layer}."
        epsilon = float(
            pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
        )
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid attention normalization epsilon")
        with torch.xpu.device(inputs.device.index):
            projection_input = inputs.float()
            latent = paged_matvec(
                pager, prefix + "attn_compressor_kv.weight",
                projection_input, self.min_device_free_bytes,
            )
            if self.ratio == 2:
                score = paged_matvec(
                    pager, prefix + "attn_compressor_gate.weight",
                    projection_input, self.min_device_free_bytes,
                )
                if score.shape != latent.shape:
                    raise ValueError("Compressor gate dimensions do not match")
                if self.pending is None:
                    self.pending = (latent, score)
                    self.pending_dtype = inputs.dtype
                    self._even_pending[position] = (latent, score, inputs.dtype)
                    if len(self._even_pending) > 16:
                        oldest = min(self._even_pending)
                        del self._even_pending[oldest]
                    self.next_position += 1
                    return None
                old_latent, old_score = self.pending
                scores = torch.stack((old_score.float(), score.float()))
                latents = torch.stack((old_latent.float(), latent.float()))
                latent = (latents * torch.softmax(scores, dim=0)).sum(dim=0)
            norm = _f32_on_device(pager, prefix + "attn_compressor_norm.weight", inputs.device)
            latent = _normalize(latent, norm, epsilon).to(inputs.dtype)
            index_key = paged_matvec(
                pager, prefix + "indexer.attn_k.weight",
                latent, self.min_device_free_bytes,
            )
            index_norm = _f32_on_device(pager, prefix + "indexer.k_norm.weight", inputs.device)
            index_key = _normalize(index_key, index_norm, epsilon)
            start = position + 1 - self.ratio
            latent, _ = apply_rotary(
                pager, layer, start, latent.unsqueeze(1), None
            )
            index_key, _ = apply_rotary(
                pager, layer, start, index_key.unsqueeze(1), None
            )
            self.pending = None
            self.pending_dtype = None
            self.next_position += 1
            return start, latent, index_key

    def append_multi_tensors(
        self, start_pos: int, inputs_m: torch.Tensor
    ) -> tuple[list[int], torch.Tensor | None, torch.Tensor | None]:
        """Vectorized [M, H] compressed-KV + indexer-key projection & RoPE."""
        m_rows = inputs_m.shape[0]
        if m_rows == 1:
            one = self.append(start_pos, inputs_m)
            if one is None:
                return [], None, None
            return [start_pos], one[1], one[2]
        if start_pos != self.next_position:
            raise ValueError("Expected next_position at start of append_multi")
        pager, layer = self.pager, self.layer
        prefix = f"blk.{layer}."
        epsilon = float(_cached_scalars(pager.reader)["eps"])
        with torch.xpu.device(inputs_m.device.index):
            proj_in = inputs_m.float()
            lat_all = _dense_proj_multi(
                pager, prefix + "attn_compressor_kv.weight", proj_in, self.min_device_free_bytes
            )
            norm = _f32_on_device(pager, prefix + "attn_compressor_norm.weight", inputs_m.device)
            index_norm = _f32_on_device(pager, prefix + "indexer.k_norm.weight", inputs_m.device)

            if self.ratio == 1:
                emit_pos = list(range(start_pos, start_pos + m_rows))
                rot_pos = torch.arange(start_pos, start_pos + m_rows, dtype=torch.int64, device=inputs_m.device)
                lat_cat = _normalize(lat_all, norm, epsilon).to(inputs_m.dtype)
                self.next_position += m_rows
            else:
                sc_all = _dense_proj_multi(
                    pager, prefix + "attn_compressor_gate.weight", proj_in, self.min_device_free_bytes
                )
                cur_i = 0
                emit_pos = []
                lead_lat: torch.Tensor | None = None
                if self.pending is not None:
                    old_lat, old_sc = self.pending
                    scores0 = torch.stack((old_sc.float(), sc_all[0:1].float()))
                    lats0 = torch.stack((old_lat.float(), lat_all[0:1].float()))
                    lead_lat = (lats0 * torch.softmax(scores0, dim=0)).sum(dim=0)
                    emit_pos.append(start_pos)
                    self.pending = None
                    self.pending_dtype = None
                    cur_i = 1

                rem = m_rows - cur_i
                n_pairs = rem // 2
                mid_lats: torch.Tensor | None = None
                if n_pairs > 0:
                    p_end = cur_i + n_pairs * 2
                    l_pair = lat_all[cur_i:p_end].float().view(n_pairs, 2, -1)
                    s_pair = sc_all[cur_i:p_end].float().view(n_pairs, 2, -1)
                    mid_lats = (l_pair * torch.softmax(s_pair, dim=1)).sum(dim=1)
                    # Record last 8 even positions for speculative rewind safety
                    keep_from = max(0, n_pairs - 8)
                    for p_idx in range(keep_from, n_pairs):
                        ev_i = cur_i + p_idx * 2
                        ev_pos = start_pos + ev_i
                        self._even_pending[ev_pos] = (
                            lat_all[ev_i : ev_i + 1], sc_all[ev_i : ev_i + 1], inputs_m.dtype
                        )
                    while len(self._even_pending) > 16:
                        del self._even_pending[min(self._even_pending)]
                    emit_pos.extend(start_pos + cur_i + 2 * k + 1 for k in range(n_pairs))
                    cur_i = p_end

                if cur_i < m_rows:
                    ev_pos = start_pos + cur_i
                    l_last = lat_all[cur_i : cur_i + 1]
                    s_last = sc_all[cur_i : cur_i + 1]
                    self.pending = (l_last, s_last)
                    self.pending_dtype = inputs_m.dtype
                    self._even_pending[ev_pos] = (l_last, s_last, inputs_m.dtype)
                    while len(self._even_pending) > 16:
                        del self._even_pending[min(self._even_pending)]

                self.next_position += m_rows
                parts = [t for t in (lead_lat, mid_lats) if t is not None]
                if not parts:
                    return [], None, None
                raw_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                lat_cat = _normalize(raw_cat, norm, epsilon).to(inputs_m.dtype)
                rot_pos = torch.tensor(
                    [p + 1 - self.ratio for p in emit_pos], dtype=torch.int64, device=inputs_m.device
                )

            ik_cat = _dense_proj_multi(
                pager, prefix + "indexer.attn_k.weight", lat_cat, self.min_device_free_bytes
            )
            ik_norm = _normalize(ik_cat, index_norm, epsilon)
            l_rot_all, _ = apply_rotary_multi(pager, layer, rot_pos, lat_cat.unsqueeze(1), None)
            k_rot_all, _ = apply_rotary_multi(pager, layer, rot_pos, ik_norm.unsqueeze(1), None)
            return emit_pos, l_rot_all, k_rot_all

    def append_multi(
        self, start_pos: int, inputs_m: torch.Tensor
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        emit_pos, l_rot, k_rot = self.append_multi_tensors(start_pos, inputs_m)
        if not emit_pos or l_rot is None or k_rot is None:
            return []
        return [(p, l_rot[i : i + 1], k_rot[i : i + 1]) for i, p in enumerate(emit_pos)]
