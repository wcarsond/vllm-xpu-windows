"""Experimental bounded GGUF Engram lookup on XPU."""

import math
from typing import Sequence

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_linear import paged_matvec
from vllm_gguf_plugin.ops import ggml_dequantize


def lookup_engram(
    pager: BoundedGGUFReader,
    row_ids: Sequence[int],
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    device = torch.device(device)
    if (
        device.type != "xpu"
        or dtype not in (torch.bfloat16, torch.float32)
        or min_device_free_bytes < 0
    ):
        raise ValueError("An XPU device and nonnegative memory floor are required")
    tensor = pager.tensors["per_layer_token_embd.weight"]
    if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K:
        raise ValueError(f"Unsupported Engram quantization: {tensor.tensor_type}")
    width = int(tensor.shape[0])
    block_values, block_bytes = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    if width <= 0 or width % block_values or tensor.data.shape[1] != (
        width // block_values * block_bytes
    ):
        raise ValueError("Unexpected Engram row width")
    required = len(row_ids) * (tensor.data.shape[1] + width * torch.empty((), dtype=dtype).element_size())
    if required > pager.max_read_bytes:
        raise MemoryError("Engram lookup exceeds max_read_bytes")
    device_id = device.index if device.index is not None else torch.xpu.current_device()
    with torch.xpu.device(device_id):
        ensure_free = getattr(pager, "ensure_device_free", None)
        if ensure_free is not None:
            ensure_free(device_id, min_device_free_bytes + required)
        else:
            free, _ = torch.xpu.mem_get_info(device_id)
            if free < min_device_free_bytes + required:
                raise MemoryError("Insufficient XPU memory headroom")
        packed = pager.read_engram_rows(row_ids)
        if len(packed) == 0:
            return torch.empty(
                (0, width), dtype=dtype, device=torch.device("xpu", device_id)
            )
        return ggml_dequantize(
            torch.from_numpy(packed).to(torch.device("xpu", device_id)),
            tensor.tensor_type,
            len(packed),
            width,
            dtype,
        )


def engram_forward(
    pager: BoundedGGUFReader,
    layer: int,
    row_ids: Sequence[int],
    hidden: torch.Tensor,
    *,
    rms_epsilon: float = 1e-20,
    min_device_free_bytes: int = 512 * 1024**2,
) -> torch.Tensor:
    """Apply one GGUF Engram layer to one XPU token's four residual streams."""
    if (
        hidden.device.type != "xpu"
        or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or hidden.ndim != 3
        or hidden.shape[0] != 1
        or hidden.shape[1] != 4
        or not math.isfinite(rms_epsilon)
        or rms_epsilon <= 0
        or min_device_free_bytes < 0
    ):
        raise ValueError("Expected one floating-point XPU token with four residual streams")
    with torch.xpu.device(hidden.device.index):
        rows = lookup_engram(
            pager, row_ids, hidden.device,
            dtype=torch.float32 if hidden.dtype == torch.float32 else torch.bfloat16,
            min_device_free_bytes=min_device_free_bytes,
        ).reshape(1, -1)
        kv = paged_matvec(
            pager, f"blk.{layer}.engram_kv.weight", rows, min_device_free_bytes
        ).float()
        width = hidden.shape[-1]
        if kv.shape[1] != 5 * width:
            raise ValueError("Engram projection output dimension mismatch")
        key = kv[:, : 4 * width].reshape(1, 4, width)
        value = kv[:, 4 * width :].reshape(1, 1, width)
        read_f32_xpu = getattr(pager, "read_f32_xpu", None)
        combined_gate = (
            read_f32_xpu(f"blk.{layer}.engram_gate.weight", hidden.device)
            if read_f32_xpu is not None
            else torch.from_numpy(pager.read_f32_tensor(f"blk.{layer}.engram_gate.weight")).to(hidden.device)
        )
        if combined_gate.shape != (4, width):
            raise ValueError("Engram gate weight dimension mismatch")
        x = hidden.float()
        norm_x = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_epsilon)
        norm_key = torch.rsqrt(key.square().mean(dim=-1, keepdim=True) + rms_epsilon)
        dot = (x * key * combined_gate).sum(dim=-1, keepdim=True)
        dot = dot * norm_x * norm_key / width**0.5
        magnitude = dot.abs().clamp(min=1e-6).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
        return (x + value * gate).to(hidden.dtype)
