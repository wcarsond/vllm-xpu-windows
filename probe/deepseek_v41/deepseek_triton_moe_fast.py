"""Redundancy-free hoisted Triton Q4_K and Q6_K MoE & GEMM kernels for XPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from vllm_gguf_plugin.ops import ggml_mul_mat_vec_a8
from vllm_gguf_plugin.triton.fused_moe.interface import ggml_moe_a8_triton
from vllm_gguf_plugin.triton.fused_moe.k_quant.q4_k import q4_k_moe_kernel
from vllm_gguf_plugin.triton.fused_moe.k_quant.q6_k import q6_k_moe_kernel
from vllm_gguf_plugin.triton.fused_moe.utils import run_triton_fused_moe_kernel
from vllm_gguf_plugin.triton.gemm.k_quant.q4_k import q4_k_gemm_kernel
from vllm_gguf_plugin.triton.gemm.k_quant.q6_k import q6_k_gemm_kernel
from vllm_gguf_plugin.triton.gemm.utils import (
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    _validate_args as _validate_gemm_args,
)


def fast_ggml_moe_a8_triton(
    X: torch.Tensor,
    W: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    quant_type: int,
    row: int,
    top_k: int,
    tokens: int,
) -> torch.Tensor:
    qtype = int(quant_type)
    if X.device.type == "xpu" and tokens <= 8:
        if qtype == GGML_TYPE_Q4_K:
            return run_triton_fused_moe_kernel(
                q4_k_moe_kernel,
                W,
                X,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                row,
                top_k,
                tokens,
                GGML_TYPE_Q4_K,
                block_n=32,
                num_warps=2,
                num_stages=2,
            )
        if qtype == GGML_TYPE_Q6_K:
            return run_triton_fused_moe_kernel(
                q6_k_moe_kernel,
                W,
                X,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                row,
                top_k,
                tokens,
                GGML_TYPE_Q6_K,
                block_n=16,
                num_warps=1,
                num_stages=2,
            )
    return ggml_moe_a8_triton(
        X, W, sorted_token_ids, expert_ids, num_tokens_post_padded,
        quant_type, row, top_k, tokens,
    )


def _launch_tuned_gemm(
    kernel,
    W: torch.Tensor,
    X: torch.Tensor,
    row: int,
    qtype: int,
    block_m: int,
    block_n: int,
    num_warps: int,
) -> torch.Tensor:
    W_c, X_2d, X_shape, num_k_blocks = _validate_gemm_args(W, X, row, qtype)
    Y_2d = torch.empty((X_2d.shape[0], row), device=X.device, dtype=X.dtype)
    grid = (triton.cdiv(X_2d.shape[0], block_m), triton.cdiv(row, block_n))
    kernel[grid](
        X_2d,
        W_c,
        Y_2d,
        X_2d.shape[0],
        row,
        num_k_blocks,
        X_2d.stride(0),
        X_2d.stride(1),
        W_c.stride(0),
        Y_2d.stride(0),
        Y_2d.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K_BLOCKS=4,
        num_warps=num_warps,
        num_stages=2,
    )
    if len(X_shape) == 2:
        return Y_2d
    return Y_2d.view(*X_shape[:-1], row)


def fast_ggml_mul_mat_vec_a8(
    W: torch.Tensor,
    X: torch.Tensor,
    quant_type: int,
    row: int,
) -> torch.Tensor:
    qtype = int(quant_type)
    m_rows = X.numel() // max(1, X.shape[-1])
    if X.device.type == "xpu" and m_rows <= 4:
        if qtype == GGML_TYPE_Q4_K:
            return _launch_tuned_gemm(
                q4_k_gemm_kernel, W, X, row, GGML_TYPE_Q4_K, block_m=4, block_n=32, num_warps=2
            )
        if qtype == GGML_TYPE_Q6_K:
            return _launch_tuned_gemm(
                q6_k_gemm_kernel, W, X, row, GGML_TYPE_Q6_K, block_m=4, block_n=16, num_warps=1
            )
    return ggml_mul_mat_vec_a8(W, X, quant_type, row)
