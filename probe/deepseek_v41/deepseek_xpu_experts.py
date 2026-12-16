"""Experimental, bounded single-token DeepSeek GGUF routed-expert execution."""

import math
from concurrent.futures import ThreadPoolExecutor
from operator import index
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from deepseek_gguf_paging import BoundedGGUFReader
from vllm_gguf_plugin.ops import get_triton_moe_block_m, ggml_moe_a8_vec
from vllm_gguf_plugin.triton.fused_moe.interface import ggml_moe_a8_triton


def _expert_matmul(backend, inputs, weights, local_id, quant_type, rows):
    if backend == "triton":
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

        sorted_ids, expert_ids, padded = moe_align_block_size(
            local_id, get_triton_moe_block_m(quant_type), 1
        )
        return ggml_moe_a8_triton(
            inputs, weights, sorted_ids, expert_ids, padded,
            quant_type, rows, 1, 1,
        )
    if backend == "auto":
        return ggml_moe_a8_vec(inputs, weights, local_id, 1, quant_type, rows, 1)
    raise ValueError(f"Unsupported expert backend: {backend}")


def _projection(
    pager: BoundedGGUFReader,
    name: str,
    expert_id: int,
    inputs: torch.Tensor,
    min_device_free_bytes: int,
    host_buffer: np.ndarray | None,
    device_buffer: torch.Tensor | None,
    local_id: torch.Tensor,
) -> torch.Tensor:
    tensor = pager.tensors[name]
    if int(tensor.shape[0]) != inputs.shape[1]:
        raise ValueError(f"{name} input dimension mismatch")
    shape = (1, *tensor.data.shape[1:])
    packed_bytes = tensor.data[0].nbytes
    layer = int(name.split(".")[1])
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None:
        resident = vram_cache.get_expert_projection(
            layer, name, expert_id, inputs.device.index
        )
        if resident is not None:
            required = resident.shape[1] * inputs.element_size()
            free, _ = torch.xpu.mem_get_info(inputs.device.index)
            if free < min_device_free_bytes + required:
                raise MemoryError("Insufficient XPU memory headroom for expert")
            result = _expert_matmul(
                pager.expert_backend,
                inputs,
                resident,
                local_id,
                tensor.tensor_type,
                resident.shape[1],
            )
            return result.reshape(1, -1)

    packed = None
    if pager.expert_pool is not None:
        packed = pager.expert_pool.get(layer, name, expert_id)
    if packed is None:
        if host_buffer is None:
            raise RuntimeError("Missing host staging buffer for cold expert projection")
        packed = host_buffer[:packed_bytes].reshape(shape)
        pager.read_experts_into(name, [expert_id], packed)
    required = packed.shape[1] * inputs.element_size()
    free, _ = torch.xpu.mem_get_info(inputs.device.index)
    if free < min_device_free_bytes + required:
        raise MemoryError("Insufficient XPU memory headroom for expert")
    if device_buffer is None:
        raise RuntimeError("Missing XPU staging buffer for cold expert projection")
    weights = device_buffer[:packed_bytes].reshape(shape)
    weights.copy_(torch.from_numpy(packed))
    result = _expert_matmul(
        pager.expert_backend, inputs, weights, local_id, tensor.tensor_type, packed.shape[1]
    )
    torch.xpu.synchronize(inputs.device)
    return result.reshape(1, -1)


def _get_triton_moe_state(pager: BoundedGGUFReader, device: torch.device):
    cache = getattr(pager, "_triton_moe_state", None)
    if cache is None:
        cache = {}
        setattr(pager, "_triton_moe_state", cache)
    dev_idx = device.index
    state = cache.get(dev_idx)
    if state is None:
        max_parts = {
            part: max(
                tensor.data[0].nbytes
                for name, tensor in pager.tensors.items()
                if name.startswith("blk.") and name.endswith(f".ffn_{part}_exps.weight")
            )
            for part in ("gate", "up", "down")
        }
        dev_bufs = {
            part: torch.empty(6 * nbytes, dtype=torch.uint8, device=device)
            for part, nbytes in max_parts.items()
        }
        host_buf = np.empty(max(max_parts.values()), dtype=np.uint8)
        state = {"dev_bufs": dev_bufs, "host_buf": host_buf, "align": {}}
        cache[dev_idx] = state
    return state


def _routed_experts_triton_batched(
    pager: BoundedGGUFReader,
    layer: int,
    names: dict[str, str],
    ids: list[int],
    weights: list[float],
    inputs: torch.Tensor,
    swiglu_limit: float,
    min_device_free_bytes: int,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    slots = len(ids)
    dev_idx = inputs.device.index
    vram_cache = getattr(pager, "vram_cache", None)
    state = _get_triton_moe_state(pager, inputs.device)
    dev_bufs = state["dev_bufs"]
    host_buf = state["host_buf"]
    align_cache = state["align"]

    free, _ = torch.xpu.mem_get_info(dev_idx)
    if free < min_device_free_bytes:
        raise MemoryError("Insufficient XPU memory headroom for batched experts")

    def launch_part(part: str, x: torch.Tensor, top_k: int) -> torch.Tensor:
        from deepseek_triton_moe_fast import fast_ggml_moe_a8_triton

        name = names[part]
        tensor = pager.tensors[name]
        if int(tensor.shape[0]) != x.shape[1]:
            raise ValueError(f"{name} input dimension mismatch")
        one_bytes = tensor.data[0].nbytes
        shape = (slots, *tensor.data.shape[1:])
        one_shape = (1, *tensor.data.shape[1:])
        weights_dev = dev_bufs[part][: slots * one_bytes].reshape(shape)
        get_tensor = getattr(pager.expert_pool, "get_tensor", None) if pager.expert_pool is not None else None
        for idx, eid in enumerate(ids):
            resident = (
                vram_cache.get_expert_projection(layer, name, eid, dev_idx)
                if vram_cache is not None
                else None
            )
            if resident is not None:
                weights_dev[idx : idx + 1].copy_(resident)
                continue
            if get_tensor is not None:
                pinned_t = get_tensor(layer, name, eid)
                if pinned_t is not None:
                    weights_dev[idx : idx + 1].copy_(pinned_t, non_blocking=pinned_t.is_pinned())
                    continue
            packed = (
                pager.expert_pool.get(layer, name, eid)
                if pager.expert_pool is not None
                else None
            )
            if packed is None:
                packed = host_buf[:one_bytes].reshape(one_shape)
                pager.read_experts_into(name, [eid], packed)
            weights_dev[idx : idx + 1].copy_(torch.from_numpy(packed))

        block_m = get_triton_moe_block_m(tensor.tensor_type)
        align_key = (slots, top_k, block_m)
        aligned = align_cache.get(align_key)
        if aligned is None:
            local = torch.arange(slots, dtype=torch.int32, device=inputs.device).reshape(-1, top_k)
            aligned = moe_align_block_size(local, block_m, slots)
            align_cache[align_key] = aligned
        sorted_ids, aligned_eids, padded = aligned
        return fast_ggml_moe_a8_triton(
            x, weights_dev, sorted_ids, aligned_eids, padded,
            tensor.tensor_type, shape[1], top_k, x.shape[0],
        )

    gate = launch_part("gate", inputs, slots)
    up = launch_part("up", inputs, slots)
    active = F.silu(gate.clamp(max=swiglu_limit)) * up.clamp(
        min=-swiglu_limit, max=swiglu_limit
    )
    down = launch_part("down", active, 1)
    w_vec = torch.tensor(weights, dtype=torch.float32, device=inputs.device).unsqueeze(1)
    output = (down.float() * w_vec).sum(dim=0, keepdim=True)
    torch.xpu.synchronize(inputs.device)
    return output


def _routed_experts(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    expert_ids: Sequence[int],
    routing_weights: Sequence[float],
    *,
    swiglu_limit: float = 10.0,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    if inputs.device.type != "xpu" or inputs.dtype not in (
        torch.float16, torch.bfloat16, torch.float32
    ):
        raise ValueError("Inputs must be floating point on XPU")
    if inputs.ndim != 2 or inputs.shape[0] != 1:
        raise ValueError("Only one token is supported")
    if layer < 0 or not 1 <= len(expert_ids) <= 6 or len(expert_ids) != len(routing_weights):
        raise ValueError("Expected one to six expert IDs and matching weights")
    if not math.isfinite(swiglu_limit) or swiglu_limit <= 0 or min_device_free_bytes < 0:
        raise ValueError("Invalid activation or device memory limit")
    names = {p: f"blk.{layer}.ffn_{p}_exps.weight" for p in ("gate", "up", "down")}
    count = pager.tensors[names["gate"]].data.shape[0]
    ids = []
    for expert_id in expert_ids:
        if isinstance(expert_id, bool):
            raise TypeError("Boolean expert IDs are not supported")
        expert_id = index(expert_id)
        if not 0 <= expert_id < count:
            raise IndexError(f"Expert {expert_id} outside [0, {count})")
        ids.append(expert_id)
    weights = [float(weight) for weight in routing_weights]
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Routing weights must be finite and nonnegative")
    if pager.expert_backend == "triton":
        with torch.xpu.device(inputs.device.index):
            return _routed_experts_triton_batched(
                pager, layer, names, ids, weights, inputs, swiglu_limit, min_device_free_bytes
            )
    vram_cache = getattr(pager, "vram_cache", None)
    all_resident = vram_cache is not None and all(
        vram_cache.expert_device(layer, eid) == inputs.device.index for eid in ids
    )
    with torch.xpu.device(inputs.device.index):
        host_buffer: np.ndarray | None = None
        device_buffer: torch.Tensor | None = None
        if not all_resident:
            staging_bytes = max(pager.tensors[name].data[0].nbytes for name in names.values())
            pager._check_budget(staging_bytes)
            free, _ = torch.xpu.mem_get_info(inputs.device.index)
            if free < min_device_free_bytes + staging_bytes:
                raise MemoryError("Insufficient XPU memory headroom for expert staging")
            host_buffer = np.empty(staging_bytes, dtype=np.uint8)
            device_buffer = torch.empty(staging_bytes, dtype=torch.uint8, device=inputs.device)
        local_id = torch.zeros((1, 1), dtype=torch.int32, device=inputs.device)
        output = torch.zeros_like(inputs, dtype=torch.float32)
        for expert_id, weight in zip(ids, weights):
            gate = _projection(pager, names["gate"], expert_id, inputs, min_device_free_bytes,
                               host_buffer, device_buffer, local_id)
            up = _projection(pager, names["up"], expert_id, inputs, min_device_free_bytes,
                             host_buffer, device_buffer, local_id)
            active = F.silu(gate.clamp(max=swiglu_limit)) * up.clamp(
                min=-swiglu_limit, max=swiglu_limit
            )
            down = _projection(pager, names["down"], expert_id, active, min_device_free_bytes,
                               host_buffer, device_buffer, local_id)
            output.add_(down.float(), alpha=weight)
        torch.xpu.synchronize(inputs.device)
        return output


def routed_experts(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    expert_ids: Sequence[int],
    routing_weights: Sequence[float],
    *,
    swiglu_limit: float = 10.0,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    return _routed_experts(
        pager, layer, inputs, expert_ids, routing_weights,
        swiglu_limit=swiglu_limit, min_device_free_bytes=min_device_free_bytes,
    ).to(inputs.dtype)


def routed_experts_two_devices(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    expert_ids: Sequence[int],
    routing_weights: Sequence[float],
    *,
    swiglu_limit: float = 10.0,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Split one token's routed experts between XPU 0 and 1, reducing on CPU."""
    if torch.xpu.device_count() < 2:
        raise RuntimeError("Two XPU devices are required")
    if (
        inputs.device.type not in ("cpu", "xpu")
        or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inputs.ndim != 2
        or inputs.shape[0] != 1
        or not 2 <= len(expert_ids) <= 6
        or len(expert_ids) != len(routing_weights)
    ):
        raise ValueError("Expected one token and two to six expert IDs and weights")
    host_inputs = inputs.cpu()
    vram_cache = getattr(pager, "vram_cache", None)
    if vram_cache is not None and vram_cache.experts_xpu:
        rank_ids: list[list[int]] = [[], []]
        rank_weights: list[list[float]] = [[], []]
        cold: list[tuple[int, float]] = []
        for eid, weight in zip(expert_ids, routing_weights):
            dev = vram_cache.expert_device(layer, index(eid))
            if dev in (0, 1):
                rank_ids[dev].append(eid)
                rank_weights[dev].append(weight)
            else:
                cold.append((eid, weight))
        for eid, weight in cold:
            target = 0 if len(rank_ids[0]) <= len(rank_ids[1]) else 1
            rank_ids[target].append(eid)
            rank_weights[target].append(weight)
    else:
        rank_ids = [list(expert_ids[0::2]), list(expert_ids[1::2])]
        rank_weights = [list(routing_weights[0::2]), list(routing_weights[1::2])]

    def run(rank: int) -> torch.Tensor:
        with torch.xpu.device(rank):
            return _routed_experts(
                pager, layer, host_inputs.to(f"xpu:{rank}"),
                rank_ids[rank], rank_weights[rank],
                swiglu_limit=swiglu_limit,
                min_device_free_bytes=min_device_free_bytes,
            ).cpu()

    active_ranks = [r for r in (0, 1) if rank_ids[r]]
    if len(active_ranks) == 1:
        total = run(active_ranks[0])
        return total.to(device=inputs.device, dtype=inputs.dtype)

    get_exec = getattr(pager, "get_device_executor", None)
    if get_exec is not None:
        executor = get_exec(2)
        futures = [executor.submit(run, rank) for rank in (0, 1)]
        partials = [future.result() for future in futures]
    else:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(run, rank) for rank in (0, 1)]
            partials = [future.result() for future in futures]
    return (partials[0] + partials[1]).to(device=inputs.device, dtype=inputs.dtype)
