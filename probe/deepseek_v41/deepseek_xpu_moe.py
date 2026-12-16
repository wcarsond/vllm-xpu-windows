"""Experimental one-token DeepSeek V4.1 MoE with dual/tri-XPU expert paging."""

import os

import torch
import torch.nn.functional as F

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_experts import routed_experts_three_devices, routed_experts_two_devices
from deepseek_xpu_linear import paged_matvec


def _cached_router_tensors(
    pager: BoundedGGUFReader, layer: int
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    cache = getattr(pager, "_router_torch_cache", None)
    vram_cache = getattr(pager, "vram_cache", None)
    gate_name = f"blk.{layer}.ffn_gate_inp.weight"
    bias_name = f"blk.{layer}.exp_probs_b.bias"
    if vram_cache is not None and gate_name in vram_cache.f32_cpu and bias_name in vram_cache.f32_cpu:
        if cache is None:
            cache = {}
            setattr(pager, "_router_torch_cache", cache)
        entry = cache.get(layer)
        if entry is None:
            g = torch.from_numpy(vram_cache.f32_cpu[gate_name])
            b = torch.from_numpy(vram_cache.f32_cpu[bias_name])
            if (
                g.ndim != 2
                or b.shape != (g.shape[0],)
                or g.shape[0] < 6
                or not torch.isfinite(g).all().item()
                or not torch.isfinite(b).all().item()
            ):
                raise ValueError("Invalid DeepSeek router dimensions or weights")
            entry = (g, b)
            cache[layer] = entry
        return entry[0], entry[1], True
    read_f32 = getattr(pager, "read_f32_shared", pager.read_f32_tensor)
    gate = torch.from_numpy(read_f32(gate_name))
    bias = torch.from_numpy(read_f32(bias_name))
    return gate, bias, False


def route_token(
    pager: BoundedGGUFReader, layer: int, inputs: torch.Tensor
) -> tuple[list[int], list[float]]:
    if inputs.device.type != "cpu" or inputs.ndim != 2 or inputs.shape[0] != 1:
        raise ValueError("Router expects one token on CPU")
    if not torch.isfinite(inputs).all().item():
        raise ValueError("Router inputs must be finite")
    gate, bias, prevalidated = _cached_router_tensors(pager, layer)
    if gate.ndim != 2 or gate.shape[1] != inputs.shape[1] or bias.shape != (gate.shape[0],):
        raise ValueError("Invalid DeepSeek router dimensions")
    scores = F.softplus(F.linear(inputs.float(), gate)).sqrt()
    if not prevalidated and (scores.shape[1] < 6 or not torch.isfinite(scores).all().item()):
        raise ValueError("Invalid DeepSeek router scores")
    ids = (scores + bias).topk(6, dim=-1).indices
    weights = scores.gather(1, ids)
    total = weights.sum(dim=-1, keepdim=True)
    if total.item() <= 0 or (not prevalidated and not torch.isfinite(bias).all().item()):
        raise ValueError("Invalid DeepSeek router bias or normalization")
    weights = weights / total * 1.5
    return ids[0].tolist(), weights[0].tolist()


def _cached_router_xpu(
    pager: BoundedGGUFReader, layer: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is None or dev.type != "xpu" or dev.index != vram_cache.primary_device:
        return None
    gate_name = f"blk.{layer}.ffn_gate_inp.weight"
    bias_name = f"blk.{layer}.exp_probs_b.bias"
    if gate_name not in vram_cache.f32_cpu or bias_name not in vram_cache.f32_cpu:
        return None
    rcache = getattr(pager, "_router_xpu_cache", None)
    if rcache is None:
        rcache = {}
        setattr(pager, "_router_xpu_cache", rcache)
    key = (dev.index, layer)
    entry = rcache.get(key)
    if entry is None:
        with torch.xpu.device(dev.index):
            g_dev = torch.from_numpy(vram_cache.f32_cpu[gate_name]).to(dev)
            gt_dev = g_dev.t().contiguous()
            b_dev = torch.from_numpy(vram_cache.f32_cpu[bias_name]).to(dev)
        entry = (g_dev, b_dev, gt_dev)
        rcache[key] = entry
    return entry


def moe_forward(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    if (
        inputs.device.type not in ("cpu", "xpu")
        or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inputs.ndim != 2
        or inputs.shape[0] != 1
    ):
        raise ValueError("MoE expects one floating-point token")
    shard_tier = getattr(pager, "shard_tier", None)
    lookahead_on = os.environ.get("DEEPSEEK_LOOKAHEAD_PREFETCH", "1") != "0"
    has_next = f"blk.{layer + 1}.ffn_gate_inp.weight" in pager.tensors
    if (
        shard_tier is not None
        and inputs.device.type == "xpu"
        and getattr(pager, "expert_backend", "auto") == "triton"
    ):
        xpu_rb = _cached_router_xpu(pager, layer, inputs.device)
        if xpu_rb is not None:
            from deepseek_triton_moe_fast import fast_route_token_xpu

            expert_ids, weights, pinned_host = fast_route_token_xpu(
                inputs, xpu_rb[0], xpu_rb[1], gate_t_xpu=xpu_rb[2], copy_host=True
            )
            assert pinned_host is not None
            do_spec = lookahead_on and has_next and shard_tier.should_speculate()
            next_ids = None
            if do_spec:
                next_rb = _cached_router_xpu(pager, layer + 1, inputs.device)
                if next_rb is not None:
                    next_ids, _, _ = fast_route_token_xpu(
                        inputs, next_rb[0], next_rb[1], gate_t_xpu=next_rb[2]
                    )
            if next_ids is not None or not shard_tier.try_fast_prepare(layer, expert_ids):
                shard_tier.prepare(layer, expert_ids, next_expert_ids=next_ids)
            return routed_experts_three_devices(
                pager,
                layer,
                inputs,
                expert_ids,
                weights,
                next_layer=(layer + 1) if next_ids is not None else -1,
                next_expert_ids=next_ids,
                include_shexp=True,
                precomputed_host_inputs=pinned_host,
                min_device_free_bytes=min_device_free_bytes,
            ).to(device=inputs.device, dtype=inputs.dtype)

    host_inputs = inputs.cpu()
    expert_ids, weights = route_token(pager, layer, host_inputs)
    if shard_tier is not None:
        do_spec = lookahead_on and has_next and shard_tier.should_speculate()
        next_ids = route_token(pager, layer + 1, host_inputs)[0] if do_spec else None
        shard_tier.prepare(layer, expert_ids, next_expert_ids=next_ids)
        return routed_experts_three_devices(
            pager,
            layer,
            inputs,
            expert_ids,
            weights,
            next_layer=(layer + 1) if next_ids is not None else -1,
            next_expert_ids=next_ids,
            include_shexp=True,
            precomputed_host_inputs=host_inputs,
            min_device_free_bytes=min_device_free_bytes,
        ).to(device=inputs.device, dtype=inputs.dtype)

    if pager.expert_pool is not None:
        if hasattr(pager.expert_pool, "bank_views") and lookahead_on and has_next:
            next_ids, _ = route_token(pager, layer + 1, host_inputs)
            pager.expert_pool.prepare(layer, expert_ids, next_expert_ids=next_ids)
        else:
            pager.expert_pool.prepare(layer, expert_ids)
    routed = routed_experts_two_devices(
        pager, layer, host_inputs, expert_ids, weights,
        min_device_free_bytes=min_device_free_bytes,
    )
    with torch.xpu.device(0):
        x = host_inputs.to("xpu:0")
        gate = paged_matvec(
            pager, f"blk.{layer}.ffn_gate_shexp.weight", x, min_device_free_bytes
        )
        up = paged_matvec(
            pager, f"blk.{layer}.ffn_up_shexp.weight", x, min_device_free_bytes
        )
        active = F.silu(gate.clamp(max=10)) * up.clamp(min=-10, max=10)
        shared = paged_matvec(
            pager, f"blk.{layer}.ffn_down_shexp.weight", active, min_device_free_bytes
        ).cpu()
    return (routed.float() + shared.float()).to(device=inputs.device, dtype=inputs.dtype)


def moe_forward_multi(
    pager: BoundedGGUFReader,
    layer: int,
    inputs_m: torch.Tensor,
    *,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Batched M <= 4 MoE forward across B65, B60, and ROG B60."""
    m_rows = inputs_m.shape[0]
    if m_rows == 1:
        return moe_forward(pager, layer, inputs_m, min_device_free_bytes=min_device_free_bytes)
    shard_tier = getattr(pager, "shard_tier", None)
    xpu_rb = _cached_router_xpu(pager, layer, inputs_m.device) if shard_tier is not None else None
    if (
        shard_tier is not None
        and xpu_rb is not None
        and inputs_m.device.type == "xpu"
        and getattr(pager, "expert_backend", "auto") == "triton"
        and m_rows <= 8192
    ):
        from deepseek_triton_moe_fast import fast_route_tokens_multi_xpu
        from deepseek_xpu_experts import routed_experts_multi_three_devices

        all_ids, all_wts, pinned_m = fast_route_tokens_multi_xpu(
            inputs_m, xpu_rb[0], xpu_rb[1], xpu_rb[2], copy_host=True
        )
        assert pinned_m is not None
        if m_rows <= 16:
            unique_all = list(dict.fromkeys(e for r in all_ids for e in r))
            if not shard_tier.try_fast_prepare(layer, unique_all):
                shard_tier.prepare(layer, unique_all, next_expert_ids=None)
        else:
            shard_tier._wait_inflight()
        return routed_experts_multi_three_devices(
            pager,
            layer,
            inputs_m,
            all_ids,
            all_wts,
            precomputed_host_inputs=pinned_m,
            min_device_free_bytes=min_device_free_bytes,
        )
    return torch.cat(
        [moe_forward(pager, layer, inputs_m[i : i + 1], min_device_free_bytes=min_device_free_bytes) for i in range(m_rows)],
        dim=0,
    )
