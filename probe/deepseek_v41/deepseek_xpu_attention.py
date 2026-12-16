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
    fast_gather_mla_history,
    fast_ggml_moe_a8_triton,
    fast_ggml_mul_mat_vec_a8,
    fast_indexer_scores,
    fast_rms_norm,
    fast_split_qkv_rmsnorm,
)
from deepseek_xpu_block_cache import BlockWindowCache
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
        cache[freq_key] = inv_freq

    if device.type == "cpu":
        angle = inv_freq * position
        return angle.cos(), angle.sin(), 0

    context_length = int(metadata("context_length"))
    table_len = min(context_length, 4096)
    if position < table_len:
        tbl_key = ("table", compressed, rotary_dim, device.type, device.index, table_len)
        tbl = cache.get(tbl_key)
        if tbl is None:
            positions = torch.arange(table_len, dtype=torch.float32).unsqueeze(1)
            angles = positions * inv_freq.unsqueeze(0)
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
        block_cache: BlockWindowCache | None = None,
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
                isinstance(self.cache, BlockWindowCache)
                and self.device.type == "xpu"
                and getattr(self.pager, "expert_backend", "auto") == "triton"
                and self.cache.blocks.stride(0) == self.cache.blocks.shape[1] * self.cache.blocks.stride(1)
            ):
                from deepseek_triton_moe_fast import fast_gather_mla_history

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
                if isinstance(self.cache, BlockWindowCache):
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
            if isinstance(self.cache, BlockWindowCache):
                self.cache.commit(position, kv)
            else:
                slot = position % self.window
                self.cache[slot].copy_(kv[0])
            self.next_position += 1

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
            and keys.shape[0] <= 8192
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
