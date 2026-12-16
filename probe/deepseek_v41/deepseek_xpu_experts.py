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
            part: torch.empty(7 * nbytes, dtype=torch.uint8, device=device)
            for part, nbytes in max_parts.items()
        }
        dev_bufs["gate_up"] = torch.empty(
            7 * (max_parts["gate"] + max_parts["up"]), dtype=torch.uint8, device=device
        )
        ew_pin = torch.empty((14,), dtype=torch.int32, device="cpu", pin_memory=True)
        ew_dev = torch.empty((14,), dtype=torch.int32, device=device)
        e_pin = ew_pin[:7]
        w_pin = ew_pin[7:].view(torch.float32).view(7, 1)
        e_dev = ew_dev[:7]
        w_dev = ew_dev[7:].view(torch.float32).view(7, 1)
        host_buf = np.empty(max(max_parts.values()), dtype=np.uint8)
        state = {
            "dev_bufs": dev_bufs,
            "ew_pin": ew_pin,
            "ew_dev": ew_dev,
            "w_pin": w_pin,
            "w_np": w_pin.numpy(),
            "w_dev": w_dev,
            "e_pin": e_pin,
            "e_np": e_pin.numpy(),
            "e_dev": e_dev,
            "host_buf": host_buf,
            "align": {},
        }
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
    *,
    include_shexp: bool = False,
    out_dtype: torch.dtype = torch.float32,
    sync: bool = True,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    slots = len(ids)
    dev_idx = inputs.device.index
    vram_cache = getattr(pager, "vram_cache", None)
    state = _get_triton_moe_state(pager, inputs.device)
    dev_bufs = state["dev_bufs"]
    w_pin = state["w_pin"]
    w_np = state["w_np"]
    w_dev = state["w_dev"]
    host_buf = state["host_buf"]
    align_cache = state["align"]

    ensure_free = getattr(pager, "ensure_device_free", None)
    if ensure_free is not None:
        ensure_free(dev_idx, min_device_free_bytes)
    else:
        free, _ = torch.xpu.mem_get_info(dev_idx)
        if free < min_device_free_bytes:
            raise MemoryError("Insufficient XPU memory headroom for batched experts")

    shard_tier = getattr(pager, "shard_tier", None)
    if (
        shard_tier is not None
        and dev_idx in shard_tier.local_shards
        and all((eid % shard_tier.num_shards) == dev_idx for eid in ids)
    ):
        from deepseek_triton_moe_fast import (
            build_exact_1tok_moe_tables,
            fast_clamped_swiglu_split,
            fast_ggml_moe_a8_triton,
            fast_weighted_expert_sum,
        )

        gt = pager.tensors[names["gate"]]
        ut = pager.tensors[names["up"]]
        dt = pager.tensors[names["down"]]
        if int(gt.shape[0]) != inputs.shape[1]:
            raise ValueError(f"{names['gate']} input dimension mismatch")

        # Fast zero-copy in-place slab execution (0 weight copies on VRAM hits & shexp!)
        inplace = shard_tier.resolve_inplace_slots(
            dev_idx, layer, ids, include_shexp=include_shexp
        )
        if inplace is not None:
            gu_slab, dn_slab, slot_indices = inplace
            total_slots = len(slot_indices)
            e_pin = state["e_pin"]
            e_np = state["e_np"]
            e_dev = state["e_dev"]
            for s_i, sl_val in enumerate(slot_indices):
                e_np[s_i] = sl_val
            base_w = 0
            if include_shexp:
                w_np[0, 0] = 1.0
                base_w = 1
            for k_i, w_val in enumerate(weights):
                w_np[base_w + k_i, 0] = w_val
            state["ew_dev"].copy_(state["ew_pin"], non_blocking=True)

            exact_key = ("exact1", total_slots)
            exact_tbl = align_cache.get(exact_key)
            if exact_tbl is None:
                exact_tbl = build_exact_1tok_moe_tables(total_slots, inputs.device)
                align_cache[exact_key] = exact_tbl
            s_tbl, _unused_e, p_tbl = exact_tbl

            g_rows = gt.data.shape[1]
            u_rows = ut.data.shape[1]
            gu_out = fast_ggml_moe_a8_triton(
                inputs, gu_slab, s_tbl, e_dev[:total_slots], p_tbl,
                gt.tensor_type, g_rows + u_rows, total_slots, 1,
            )
            active = fast_clamped_swiglu_split(gu_out, swiglu_limit)
            down = fast_ggml_moe_a8_triton(
                active, dn_slab, s_tbl, e_dev[:total_slots], p_tbl,
                dt.tensor_type, dn_slab.shape[1], 1, total_slots,
            )
            output = fast_weighted_expert_sum(down, w_dev[:total_slots, 0], out_dtype)
            if sync:
                torch.xpu.synchronize(inputs.device)
            return output

        sh_gate = vram_cache.get_dense_matrix(f"blk.{layer}.ffn_gate_shexp.weight") if (include_shexp and vram_cache is not None) else None
        sh_up = vram_cache.get_dense_matrix(f"blk.{layer}.ffn_up_shexp.weight") if (include_shexp and vram_cache is not None) else None
        sh_down = vram_cache.get_dense_matrix(f"blk.{layer}.ffn_down_shexp.weight") if (include_shexp and vram_cache is not None) else None
        fuse_sh = sh_gate is not None and sh_up is not None and sh_down is not None
        total_slots = slots + (1 if fuse_sh else 0)

        g_rows, g_rb = gt.data.shape[1], gt.data.shape[2]
        u_rows = ut.data.shape[1]
        gu_bytes = gt.data[0].nbytes + ut.data[0].nbytes
        w_gu = dev_bufs["gate_up"][: total_slots * gu_bytes].reshape(
            total_slots, g_rows + u_rows, g_rb
        )
        wd = dev_bufs["down"][: total_slots * dt.data[0].nbytes].reshape(total_slots, *dt.data.shape[1:])

        base_idx = 0
        if fuse_sh:
            assert sh_gate is not None and sh_up is not None and sh_down is not None
            w_gu[0, :g_rows].copy_(sh_gate, non_blocking=True)
            w_gu[0, g_rows:].copy_(sh_up, non_blocking=True)
            wd[0].copy_(sh_down, non_blocking=True)
            w_np[0, 0] = 1.0
            base_idx = 1

        if slots > 0:
            shard_tier.load_batch_onto_device(
                dev_idx, layer, ids, w_gu[base_idx:, :g_rows], w_gu[base_idx:, g_rows:], wd[base_idx:]
            )
            for k_i, w_val in enumerate(weights):
                w_np[base_idx + k_i, 0] = w_val

        w_dev[:total_slots].copy_(w_pin[:total_slots], non_blocking=True)

        exact_key = ("exact1", total_slots)
        exact_tbl = align_cache.get(exact_key)
        if exact_tbl is None:
            exact_tbl = build_exact_1tok_moe_tables(total_slots, inputs.device)
            align_cache[exact_key] = exact_tbl
        s_tbl, e_tbl, p_tbl = exact_tbl

        gu_out = fast_ggml_moe_a8_triton(
            inputs, w_gu, s_tbl, e_tbl, p_tbl, gt.tensor_type, g_rows + u_rows, total_slots, 1
        )
        active = fast_clamped_swiglu_split(gu_out, swiglu_limit)
        down = fast_ggml_moe_a8_triton(
            active, wd, s_tbl, e_tbl, p_tbl, dt.tensor_type, wd.shape[1], 1, total_slots
        )
        output = fast_weighted_expert_sum(down, w_dev[:total_slots, 0], out_dtype)
        if sync:
            torch.xpu.synchronize(inputs.device)
        return output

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
    for k_i, w_val in enumerate(weights):
        w_np[k_i, 0] = w_val
    w_dev[:slots].copy_(w_pin[:slots], non_blocking=True)
    output = (down.float() * w_dev[:slots]).sum(dim=0, keepdim=True)
    if sync:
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


def routed_experts_three_devices(
    pager: BoundedGGUFReader,
    layer: int,
    inputs: torch.Tensor,
    expert_ids: Sequence[int],
    routing_weights: Sequence[float],
    *,
    next_layer: int = -1,
    next_expert_ids: Sequence[int] | None = None,
    include_shexp: bool = False,
    precomputed_host_inputs: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Execute 6 routed experts (+ optional shexp) in parallel across B65, B60, and ROG B60."""
    if torch.xpu.device_count() < 2:
        raise RuntimeError("Two local XPU devices are required for 3-card dispatch")
    if (
        inputs.device.type not in ("cpu", "xpu")
        or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inputs.ndim != 2
        or inputs.shape[0] != 1
        or not 2 <= len(expert_ids) <= 6
        or len(expert_ids) != len(routing_weights)
    ):
        raise ValueError("Expected one token and two to six expert IDs and weights")

    host_inputs = precomputed_host_inputs if precomputed_host_inputs is not None else inputs.cpu()
    rog_client = getattr(pager, "rog_client", None)
    rank_ids: list[list[int]] = [[], [], []]
    rank_weights: list[list[float]] = [[], [], []]
    for eid, weight in zip(expert_ids, routing_weights):
        ei = index(eid)
        s = ei % 3
        if s == 2 and rog_client is None:
            s = 0 if len(rank_ids[0]) <= len(rank_ids[1]) else 1
        rank_ids[s].append(ei)
        rank_weights[s].append(float(weight))

    next_rog_eids: list[int] | None = None
    if rog_client is not None and next_expert_ids and next_layer >= 0:
        next_rog_eids = [index(neid) for neid in next_expert_ids if index(neid) % 3 == 2]

    # Write 10 KiB request frame straight into kernel TCP send buffer (~10us, zero threads!)
    rog_k = -1
    if rog_client is not None and (rank_ids[2] or next_rog_eids):
        rog_k = rog_client.send_async(
            layer,
            rank_ids[2],
            rank_weights[2],
            host_inputs,
            next_layer=next_layer,
            next_eids=next_rog_eids,
        )

    names = {p: f"blk.{layer}.ffn_{p}_exps.weight" for p in ("gate", "up", "down")}
    shard_tier = getattr(pager, "shard_tier", None)
    vram_cache = getattr(pager, "vram_cache", None)
    use_fast_triton = (
        pager.expert_backend == "triton"
        and shard_tier is not None
    )

    out0_dev: torch.Tensor | None = None
    out1_dev: torch.Tensor | None = None
    ev1: torch.xpu.Event | None = None

    ext_pin_pair = getattr(pager, "_ext_reduce_pin_bf16", None)
    h_dim = host_inputs.shape[1]
    if inputs.device == torch.device("xpu:0") and inputs.dtype == torch.bfloat16 and (
        ext_pin_pair is None or ext_pin_pair[0].shape[1] != h_dim
    ):
        ext_pin = torch.empty((2, h_dim), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        ext_dev = torch.empty((2, h_dim), dtype=torch.bfloat16, device="xpu:0")
        ev_obj = torch.xpu.Event()
        rog_mv = memoryview(ext_pin[1].view(torch.uint16).numpy()).cast("B")
        ext_pin_pair = (ext_pin, ext_dev, ev_obj, rog_mv)
        setattr(pager, "_ext_reduce_pin_bf16", ext_pin_pair)

    if use_fast_triton:
        assert shard_tier is not None
        has_sh0 = (0, layer) in shard_tier.shexp_slots
        has_sh1 = (1, layer) in shard_tier.shexp_slots
        sh_ready = include_shexp and (has_sh0 or has_sh1)
        if sh_ready and has_sh0 and has_sh1:
            # Prefer B65 (zero PCIe H2D/D2H!) unless B65 has strictly more routed experts than B60!
            sh_on_0 = (not rank_ids[1]) or (len(rank_ids[0]) <= len(rank_ids[1]))
            sh_on_1 = not sh_on_0
        else:
            sh_on_0 = sh_ready and has_sh0
            sh_on_1 = sh_ready and has_sh1 and not sh_on_0

        b60_dtype = torch.bfloat16 if ext_pin_pair is not None else torch.float32
        # Enqueue B60 (xpu:1) FIRST + async 10 KiB BF16 pinned D2H copy!
        if rank_ids[1] or sh_on_1:
            with torch.xpu.device(1):
                x1 = host_inputs.to("xpu:1", non_blocking=host_inputs.is_pinned())
                out1_dev = _routed_experts_triton_batched(
                    pager, layer, names, rank_ids[1], rank_weights[1], x1,
                    swiglu_limit, min_device_free_bytes,
                    include_shexp=sh_on_1, out_dtype=b60_dtype, sync=False,
                )
                if ext_pin_pair is not None:
                    ext_pin_pair[0][0].copy_(out1_dev[0], non_blocking=True)
                    ev1 = ext_pin_pair[2]
                    ev1.record()

        if rank_ids[0] or sh_on_0:
            with torch.xpu.device(0):
                x0 = inputs if inputs.device == torch.device("xpu:0") else host_inputs.to("xpu:0", non_blocking=False)
                out0_dev = _routed_experts_triton_batched(
                    pager, layer, names, rank_ids[0], rank_weights[0], x0,
                    swiglu_limit, min_device_free_bytes,
                    include_shexp=sh_on_0, out_dtype=inputs.dtype, sync=False,
                )
        elif include_shexp and not sh_ready:
            from deepseek_xpu_linear import paged_matvec

            with torch.xpu.device(0):
                x0 = host_inputs.to("xpu:0")
                g_sh = paged_matvec(pager, f"blk.{layer}.ffn_gate_shexp.weight", x0, min_device_free_bytes)
                u_sh = paged_matvec(pager, f"blk.{layer}.ffn_up_shexp.weight", x0, min_device_free_bytes)
                a_sh = F.silu(g_sh.clamp(max=swiglu_limit)) * u_sh.clamp(min=-swiglu_limit, max=swiglu_limit)
                out0_dev = paged_matvec(pager, f"blk.{layer}.ffn_down_shexp.weight", a_sh, min_device_free_bytes).float()
    else:
        if rank_ids[0] or include_shexp:
            with torch.xpu.device(0):
                x0 = host_inputs.to("xpu:0")
                out0_dev = torch.zeros((1, host_inputs.shape[1]), dtype=torch.float32, device="xpu:0")
                if include_shexp:
                    from deepseek_xpu_linear import paged_matvec

                    g_sh = paged_matvec(pager, f"blk.{layer}.ffn_gate_shexp.weight", x0, min_device_free_bytes)
                    u_sh = paged_matvec(pager, f"blk.{layer}.ffn_up_shexp.weight", x0, min_device_free_bytes)
                    a_sh = F.silu(g_sh.clamp(max=swiglu_limit)) * u_sh.clamp(min=-swiglu_limit, max=swiglu_limit)
                    out0_dev.add_(paged_matvec(pager, f"blk.{layer}.ffn_down_shexp.weight", a_sh, min_device_free_bytes).float())
                if rank_ids[0]:
                    out0_dev.add_(
                        _routed_experts(
                            pager, layer, x0, rank_ids[0], rank_weights[0],
                            swiglu_limit=swiglu_limit, min_device_free_bytes=min_device_free_bytes,
                        )
                    )
        if rank_ids[1]:
            with torch.xpu.device(1):
                out1_dev = _routed_experts(
                    pager, layer, host_inputs.to("xpu:1"), rank_ids[1], rank_weights[1],
                    swiglu_limit=swiglu_limit, min_device_free_bytes=min_device_free_bytes,
                )

    # Zero-CPU-cast pinned BF16 DMA + 1-launch GPU reduction on xpu:0!
    if inputs.device == torch.device("xpu:0") and ext_pin_pair is not None:
        from deepseek_triton_moe_fast import fast_reduce_3card_moe

        ext_pin, ext_dev, _, rog_mv = ext_pin_pair
        has_2 = rog_client.recv_into_mv(rog_k, rog_mv) if (rog_k >= 0 and rog_client is not None) else False
        has_1 = False
        if ev1 is not None:
            ev1.synchronize()
            has_1 = True
        elif out1_dev is not None:
            with torch.xpu.device(1):
                ext_pin[0].copy_(out1_dev[0].to(torch.bfloat16), non_blocking=False)
            has_1 = True
        with torch.xpu.device(0):
            if has_1 and has_2:
                ext_dev.copy_(ext_pin, non_blocking=True)
            elif has_1:
                ext_dev[0].copy_(ext_pin[0], non_blocking=True)
            elif has_2:
                ext_dev[1].copy_(ext_pin[1], non_blocking=True)
            if out0_dev is None and not has_1 and not has_2:
                return torch.zeros((1, h_dim), dtype=inputs.dtype, device="xpu:0")
            return fast_reduce_3card_moe(out0_dev, ext_dev, has_1, has_2, inputs.dtype)

    acc = torch.zeros((1, host_inputs.shape[1]), dtype=torch.float32)
    if out0_dev is not None:
        with torch.xpu.device(0):
            acc.add_(out0_dev.cpu())
    if out1_dev is not None:
        with torch.xpu.device(1):
            acc.add_(out1_dev.cpu())
    if rog_k >= 0 and rog_client is not None:
        acc.add_(rog_client.recv_async(rog_k))
    return acc.to(device=inputs.device, dtype=inputs.dtype)


def _get_multi_moe_state(pager: BoundedGGUFReader, device: torch.device):
    cache = getattr(pager, "_multi_triton_moe_state", None)
    if cache is None:
        cache = {}
        setattr(pager, "_multi_triton_moe_state", cache)
    dev_idx = device.index
    st = cache.get(dev_idx)
    if st is None:
        # Pack [s_int32 (8192) | e_int32 (2048) | w_f32 (4096) | p_int32 (1)] for M <= 512
        pack_pin = torch.empty((16384,), dtype=torch.int32, device="cpu", pin_memory=True)
        pack_dev = torch.empty((16384,), dtype=torch.int32, device=device)
        st = {
            "pack_pin": pack_pin,
            "pack_dev": pack_dev,
            "s_np": pack_pin[:8192].numpy(),
            "e_np": pack_pin[8192:10240].numpy(),
            "w_np": pack_pin[10240:14336].view(torch.float32).numpy(),
            "p_np": pack_pin[14336:14337].numpy(),
            "s_dev": pack_dev[:8192],
            "e_dev": pack_dev[8192:10240],
            "w_dev": pack_dev[10240:14336].view(torch.float32),
            "p_dev": pack_dev[14336:14337],
        }
        cache[dev_idx] = st
    return st


def _routed_experts_multi_triton_inplace(
    pager: BoundedGGUFReader,
    layer: int,
    names: dict[str, str],
    per_tok_ids: list[list[int]],
    per_tok_weights: list[list[float]],
    inputs_m: torch.Tensor,
    swiglu_limit: float,
    min_device_free_bytes: int,
    *,
    include_shexp: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    from deepseek_triton_moe_fast import (
        fast_clamped_swiglu_split,
        fast_ggml_moe_a8_triton,
        fast_weighted_expert_sum_multi,
        pack_multi_tok_moe_tables_cpu,
    )

    m_rows = inputs_m.shape[0]
    dev_idx = inputs_m.device.index
    pager.ensure_device_free(dev_idx, min_device_free_bytes)
    shard_tier = pager.shard_tier
    assert shard_tier is not None

    unique_eids = list(dict.fromkeys(e for row in per_tok_ids for e in row))
    inplace = shard_tier.resolve_inplace_slots(
        dev_idx, layer, unique_eids, include_shexp=include_shexp
    )
    if inplace is None:
        raise RuntimeError(f"Expected zero-copy slab on xpu:{dev_idx} layer {layer}")
    gu_slab, dn_slab, resolved_slots = inplace

    base_u = 0
    sh_slot = -1
    if include_shexp:
        sh_slot = resolved_slots[0]
        base_u = 1
    slot_map = {eid: resolved_slots[base_u + i] for i, eid in enumerate(unique_eids)}

    per_tok_slots: list[list[int]] = []
    per_tok_w: list[list[float]] = []
    for m_i in range(m_rows):
        sl_m = [sh_slot] if include_shexp else []
        wt_m = [1.0] if include_shexp else []
        for eid, wv in zip(per_tok_ids[m_i], per_tok_weights[m_i]):
            sl_m.append(slot_map[eid])
            wt_m.append(wv)
        per_tok_slots.append(sl_m)
        per_tok_w.append(wt_m)

    k_max = max(len(s) for s in per_tok_slots)
    if k_max == 0:
        return torch.zeros((m_rows, inputs_m.shape[1]), dtype=out_dtype, device=inputs_m.device)

    st = _get_multi_moe_state(pager, inputs_m.device)
    nb = pack_multi_tok_moe_tables_cpu(per_tok_slots, k_max, st["s_np"], st["e_np"])
    st["p_np"][0] = nb * 4
    w_flat = st["w_np"][: m_rows * k_max]
    w_flat.fill(0.0)
    for m_i, wt_m in enumerate(per_tok_w):
        b_off = m_i * k_max
        for k_i, wv in enumerate(wt_m):
            w_flat[b_off + k_i] = wv

    st["pack_dev"].copy_(st["pack_pin"], non_blocking=True)
    gt = pager.tensors[names["gate"]]
    ut = pager.tensors[names["up"]]
    dt = pager.tensors[names["down"]]
    g_rows = gt.data.shape[1]
    u_rows = ut.data.shape[1]
    s_dev = st["s_dev"][: nb * 4]
    e_dev = st["e_dev"][:nb]
    p_dev = st["p_dev"]
    w_dev = st["w_dev"][: m_rows * k_max].view(m_rows, k_max)

    gu_out = fast_ggml_moe_a8_triton(
        inputs_m, gu_slab, s_dev, e_dev, p_dev, gt.tensor_type, g_rows + u_rows, k_max, m_rows
    )
    act = fast_clamped_swiglu_split(gu_out, swiglu_limit)
    down = fast_ggml_moe_a8_triton(
        act, dn_slab, s_dev, e_dev, p_dev, dt.tensor_type, dn_slab.shape[1], 1, m_rows * k_max
    )
    return fast_weighted_expert_sum_multi(down, w_dev, m_rows, k_max, out_dtype)


def routed_experts_multi_three_devices(
    pager: BoundedGGUFReader,
    layer: int,
    inputs_m: torch.Tensor,
    all_expert_ids: list[list[int]],
    all_weights: list[list[float]],
    *,
    precomputed_host_inputs: torch.Tensor,
    swiglu_limit: float = 10.0,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Execute M <= 4 tokens' 6 routed experts + shexp across B65, B60, and ROG in ONE pass!"""
    from deepseek_triton_moe_fast import fast_reduce_3card_moe_multi

    m_rows, h_dim = inputs_m.shape
    rog_client = getattr(pager, "rog_client", None)
    shard_tier = pager.shard_tier
    assert shard_tier is not None

    r_ids: list[list[list[int]]] = [[[] for _ in range(m_rows)] for _ in range(3)]
    r_wts: list[list[list[float]]] = [[[] for _ in range(m_rows)] for _ in range(3)]
    extra_gguf_s0: dict[int, list[tuple[int, float]]] = {}

    offload_s2: set[int] = set()

    for m_i in range(m_rows):
        for eid, wv in zip(all_expert_ids[m_i], all_weights[m_i]):
            s = eid % 3
            if s == 2 and rog_client is None:
                s = 0 if len(r_ids[0][m_i]) <= len(r_ids[1][m_i]) else 1
            elif s == 2 and eid in offload_s2:
                lst = extra_gguf_s0.get(eid)
                if lst is None:
                    extra_gguf_s0[eid] = [(m_i, wv)]
                else:
                    lst.append((m_i, wv))
                continue
            r_ids[s][m_i].append(eid)
            r_wts[s][m_i].append(wv)

    rog_m = -1
    if rog_client is not None and any(r_ids[2]):
        rog_m = rog_client.send_multi_async(layer, r_ids[2], r_wts[2], precomputed_host_inputs)

    names = {p: f"blk.{layer}.ffn_{p}_exps.weight" for p in ("gate", "up", "down")}
    multi_pin_cache = getattr(pager, "_ext_multi_reduce_pin", None)
    if multi_pin_cache is None or multi_pin_cache[0].shape[1] != h_dim or multi_pin_cache[0].shape[0] < 16384:
        # Pre-allocate flat [2 * 8192, H] so [B60 (m_rows, H) | ROG (m_rows, H)] copies in 1 H2D DMA!
        m_pin = torch.empty((16384, h_dim), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        m_dev = torch.empty((16384, h_dim), dtype=torch.bfloat16, device="xpu:0")
        with torch.xpu.device(1):
            ev_m1 = torch.xpu.Event()
        multi_pin_cache = (m_pin, m_dev, ev_m1)
        setattr(pager, "_ext_multi_reduce_pin", multi_pin_cache)
    m_pin, m_dev, ev_m1 = multi_pin_cache

    u0 = len(set(e for r in r_ids[0] for e in r))
    u1 = len(set(e for r in r_ids[1] for e in r))
    sh_on_0 = (u1 == 0) or (u0 <= u1)
    sh_on_1 = not sh_on_0

    if m_rows > 16:
        from concurrent.futures import ThreadPoolExecutor

        dev_pool = getattr(pager, "_prefill_dev_pool", None)
        if dev_pool is None:
            dev_pool = ThreadPoolExecutor(max_workers=2)
            setattr(pager, "_prefill_dev_pool", dev_pool)

        def _run_s1() -> bool:
            if not (u1 > 0 or sh_on_1):
                return False
            with torch.inference_mode(), torch.xpu.device(1):
                x1_w = precomputed_host_inputs.to("xpu:1", non_blocking=False)
                o1_w = shard_tier.execute_shard_wave_prefill(
                    1, layer, r_ids[1], r_wts[1], x1_w,
                    include_shexp=sh_on_1, swiglu_limit=swiglu_limit, out_dtype=torch.bfloat16,
                )
                m_pin[:m_rows].copy_(o1_w, non_blocking=False)
            return True

        def _run_s0() -> torch.Tensor | None:
            if not (u0 > 0 or sh_on_0 or extra_gguf_s0):
                return None
            with torch.inference_mode():
                return shard_tier.execute_shard_wave_prefill(
                    0, layer, r_ids[0], r_wts[0], inputs_m,
                    include_shexp=sh_on_0, swiglu_limit=swiglu_limit, out_dtype=inputs_m.dtype,
                    extra_gguf_pairs=extra_gguf_s0 or None,
                )

        fut1 = dev_pool.submit(_run_s1)
        fut0 = dev_pool.submit(_run_s0)
        rog_slice_mv = memoryview(m_pin[m_rows : 2 * m_rows].view(torch.uint16).numpy()).cast("B")
        has_2 = (
            rog_client.recv_multi_into_mv(rog_m, rog_slice_mv)
            if (rog_m > 0 and rog_client is not None)
            else False
        )
        has_1 = fut1.result()
        out0_dev = fut0.result()
        with torch.xpu.device(0):
            if has_1 and has_2:
                m_dev[: 2 * m_rows].copy_(m_pin[: 2 * m_rows], non_blocking=True)
            elif has_1:
                m_dev[:m_rows].copy_(m_pin[:m_rows], non_blocking=True)
            elif has_2:
                m_dev[m_rows : 2 * m_rows].copy_(m_pin[m_rows : 2 * m_rows], non_blocking=True)
            ext_sub = m_dev[: 2 * m_rows].view(2, m_rows, h_dim)
            return fast_reduce_3card_moe_multi(out0_dev, ext_sub, has_1, has_2, inputs_m.dtype)

    out0_dev: torch.Tensor | None = None
    has_1 = False
    if u1 > 0 or sh_on_1:
        with torch.xpu.device(1):
            x1 = precomputed_host_inputs.to("xpu:1", non_blocking=precomputed_host_inputs.is_pinned())
            out1_dev = _routed_experts_multi_triton_inplace(
                pager, layer, names, r_ids[1], r_wts[1], x1,
                swiglu_limit, min_device_free_bytes,
                include_shexp=sh_on_1, out_dtype=torch.bfloat16,
            )
            m_pin[:m_rows].copy_(out1_dev, non_blocking=True)
            ev_m1.record()
            has_1 = True

    if u0 > 0 or sh_on_0:
        with torch.xpu.device(0):
            out0_dev = _routed_experts_multi_triton_inplace(
                pager, layer, names, r_ids[0], r_wts[0], inputs_m,
                swiglu_limit, min_device_free_bytes,
                include_shexp=sh_on_0, out_dtype=inputs_m.dtype,
            )

    rog_slice_mv = memoryview(m_pin[m_rows : 2 * m_rows].view(torch.uint16).numpy()).cast("B")
    has_2 = rog_client.recv_multi_into_mv(rog_m, rog_slice_mv) if (rog_m > 0 and rog_client is not None) else False
    if has_1:
        ev_m1.synchronize()

    with torch.xpu.device(0):
        if has_1 and has_2:
            m_dev[: 2 * m_rows].copy_(m_pin[: 2 * m_rows], non_blocking=True)
        elif has_1:
            m_dev[:m_rows].copy_(m_pin[:m_rows], non_blocking=True)
        elif has_2:
            m_dev[m_rows : 2 * m_rows].copy_(m_pin[m_rows : 2 * m_rows], non_blocking=True)
        ext_sub = m_dev[: 2 * m_rows].view(2, m_rows, h_dim)
        return fast_reduce_3card_moe_multi(out0_dev, ext_sub, has_1, has_2, inputs_m.dtype)
