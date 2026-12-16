"""Bounded GGUF matrix-vector execution on XPU."""

import numpy as np
import torch
from operator import index

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_triton_moe_fast import fast_ggml_mul_mat_vec_a8 as ggml_mul_mat_vec_a8


def paged_matvec(
    pager: BoundedGGUFReader,
    name: str,
    inputs: torch.Tensor,
    min_device_free_bytes: int,
    *,
    row_start: int = 0,
    row_count: int | None = None,
) -> torch.Tensor:
    tensor = pager.tensors[name]
    if (
        inputs.device.type != "xpu"
        or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inputs.ndim != 2
        or inputs.shape[0] != 1
        or int(tensor.shape[0]) != inputs.shape[1]
        or min_device_free_bytes < 0
    ):
        raise ValueError("Invalid XPU matrix-vector input")
    with torch.xpu.device(inputs.device.index):
        matrix_rows, row_bytes = tensor.data.shape
        if matrix_rows == 0 or row_bytes == 0:
            raise ValueError("Empty projection matrix")
        if isinstance(row_start, bool) or isinstance(row_count, bool):
            raise TypeError("Projection row range must use integers")
        row_start = index(row_start)
        total_rows = matrix_rows - row_start if row_count is None else index(row_count)
        if (
            row_start < 0
            or total_rows <= 0
            or row_start > matrix_rows
            or total_rows > matrix_rows - row_start
        ):
            raise ValueError("Projection row range is out of bounds")
        output_bytes = total_rows * inputs.element_size()
        if output_bytes > pager.max_read_bytes:
            raise MemoryError("Projection output exceeds max_read_bytes")
        vram_cache = getattr(pager, "vram_cache", None)
        if vram_cache is not None and inputs.device.index == vram_cache.primary_device:
            resident = vram_cache.get_dense_matrix(name)
            if resident is not None:
                free, _ = torch.xpu.mem_get_info(inputs.device.index)
                if free < min_device_free_bytes + output_bytes:
                    raise MemoryError("Insufficient XPU memory headroom for projection")
                weights = resident[row_start : row_start + total_rows]
                return ggml_mul_mat_vec_a8(
                    weights, inputs, tensor.tensor_type, total_rows
                )
        chunk_rows = pager.max_read_bytes // row_bytes
        if chunk_rows == 0:
            raise MemoryError("A projection row exceeds max_read_bytes")
        chunk_rows = min(chunk_rows, total_rows)
        chunk_bytes = chunk_rows * row_bytes
        pager._check_budget(chunk_bytes)
        free, _ = torch.xpu.mem_get_info(inputs.device.index)
        if free < (
            min_device_free_bytes
            + output_bytes
            + chunk_bytes
            + chunk_rows * inputs.element_size()
        ):
            raise MemoryError("Insufficient XPU memory headroom for projection staging")
        host_buffer = np.empty((chunk_rows, row_bytes), dtype=np.uint8)
        device_buffer = torch.empty(
            (chunk_rows, row_bytes), dtype=torch.uint8, device=inputs.device
        )
        output = torch.empty((1, total_rows), dtype=inputs.dtype, device=inputs.device)
        for start in range(0, total_rows, chunk_rows):
            count = min(chunk_rows, total_rows - start)
            packed = host_buffer[:count]
            pager.read_matrix_rows_into(name, row_start + start, packed)
            required = count * inputs.element_size()
            free, _ = torch.xpu.mem_get_info(inputs.device.index)
            if free < min_device_free_bytes + required:
                raise MemoryError("Insufficient XPU memory headroom for projection")
            weights = device_buffer[:count]
            weights.copy_(torch.from_numpy(packed))
            output[:, start : start + count] = ggml_mul_mat_vec_a8(
                weights, inputs, tensor.tensor_type, count
            )
            torch.xpu.synchronize(inputs.device)
        return output
