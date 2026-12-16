"""Experimental one-token DeepSeek V4.1 MoE with dual-XPU expert paging."""

import torch
import torch.nn.functional as F

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_experts import routed_experts_two_devices
from deepseek_xpu_linear import paged_matvec


def route_token(
    pager: BoundedGGUFReader, layer: int, inputs: torch.Tensor
) -> tuple[list[int], list[float]]:
    if inputs.device.type != "cpu" or inputs.ndim != 2 or inputs.shape[0] != 1:
        raise ValueError("Router expects one token on CPU")
    if not torch.isfinite(inputs).all().item():
        raise ValueError("Router inputs must be finite")
    read_f32 = getattr(pager, "read_f32_shared", pager.read_f32_tensor)
    gate = torch.from_numpy(read_f32(f"blk.{layer}.ffn_gate_inp.weight"))
    bias = torch.from_numpy(read_f32(f"blk.{layer}.exp_probs_b.bias"))
    if gate.ndim != 2 or gate.shape[1] != inputs.shape[1] or bias.shape != (gate.shape[0],):
        raise ValueError("Invalid DeepSeek router dimensions")
    scores = F.softplus(F.linear(inputs.float(), gate)).sqrt()
    if scores.shape[1] < 6 or not torch.isfinite(scores).all().item():
        raise ValueError("Invalid DeepSeek router scores")
    ids = (scores + bias).topk(6, dim=-1).indices
    weights = scores.gather(1, ids)
    total = weights.sum(dim=-1, keepdim=True)
    if total.item() <= 0 or not torch.isfinite(bias).all().item():
        raise ValueError("Invalid DeepSeek router bias or normalization")
    weights = weights / total * 1.5
    return ids[0].tolist(), weights[0].tolist()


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
    host_inputs = inputs.cpu()
    expert_ids, weights = route_token(pager, layer, host_inputs)
    if pager.expert_pool is not None:
        import os as _os

        if (
            hasattr(pager.expert_pool, "bank_views")
            and _os.environ.get("DEEPSEEK_LOOKAHEAD_PREFETCH", "1") != "0"
            and f"blk.{layer + 1}.ffn_gate_inp.weight" in pager.tensors
        ):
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
