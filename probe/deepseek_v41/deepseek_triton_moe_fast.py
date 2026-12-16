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


def _launch_moe_direct(
    W: torch.Tensor,
    X: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    quant_type: int,
    row: int,
    top_k: int,
    tokens: int,
) -> torch.Tensor:
    """Zero-fill-free direct Xe2 Triton MoE launcher when every valid row has expert >= 0."""
    qtype = int(quant_type)
    num_valid = tokens * top_k
    out = torch.empty((num_valid, row), device=X.device, dtype=X.dtype)
    if qtype == GGML_TYPE_Q4_K:
        block_n, nw, bbytes, ker = 16, (2 if tokens >= 8 else 1), 144, q4_k_moe_kernel
    else:
        block_n, nw, bbytes, ker = 16, (2 if top_k >= 2 else 1), 210, q6_k_moe_kernel
    num_k_blocks = W.shape[2] // bbytes
    grid = (expert_ids.shape[0], triton.cdiv(row, block_n))
    ker[grid](
        X,
        W,
        out,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_valid,
        top_k,
        row,
        num_k_blocks,
        X.stride(0),
        X.stride(1),
        W.stride(0),
        W.stride(1),
        W.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=4,
        BLOCK_N=block_n,
        BLOCK_K_BLOCKS=4,
        num_warps=nw,
        num_stages=2,
    )
    return out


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
    if (
        X.device.type == "xpu"
        and tokens <= 8
        and qtype in (GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
        and X.is_contiguous()
        and W.is_contiguous()
    ):
        return _launch_moe_direct(
            W, X, sorted_token_ids, expert_ids, num_tokens_post_padded,
            qtype, row, top_k, tokens,
        )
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
            nw = 1 if row >= 16384 else 2
            return _launch_tuned_gemm(
                q4_k_gemm_kernel, W, X, row, GGML_TYPE_Q4_K, block_m=4, block_n=16, num_warps=nw
            )
        if qtype == GGML_TYPE_Q6_K:
            nw = 1 if row >= 32768 else 2
            return _launch_tuned_gemm(
                q6_k_gemm_kernel, W, X, row, GGML_TYPE_Q6_K, block_m=4, block_n=16, num_warps=nw
            )
    return ggml_mul_mat_vec_a8(W, X, quant_type, row)


@triton.jit
def _mhc_part1_kernel(
    res_ptr,
    fn_ptr,
    pre_mix_ptr,
    partials_ptr,
    layer_in_ptr,
    H: tl.constexpr,
    HAS_PRE_MIX: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H

    r0 = tl.load(res_ptr + 0 * H + cols, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(res_ptr + 1 * H + cols, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(res_ptr + 2 * H + cols, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(res_ptr + 3 * H + cols, mask=mask, other=0.0).to(tl.float32)

    if HAS_PRE_MIX:
        p0 = tl.load(pre_mix_ptr + 0).to(tl.float32)
        p1 = tl.load(pre_mix_ptr + 1).to(tl.float32)
        p2 = tl.load(pre_mix_ptr + 2).to(tl.float32)
        p3 = tl.load(pre_mix_ptr + 3).to(tl.float32)
        collapsed = p0 * r0 + p1 * r1 + p2 * r2 + p3 * r3
    else:
        collapsed = r0
    c_typed = collapsed.to(layer_in_ptr.dtype.element_ty)
    tl.store(layer_in_ptr + cols, c_typed, mask=mask)
    c_f32 = c_typed.to(tl.float32)

    sq = tl.sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, axis=0)
    csq = tl.sum(c_f32 * c_f32, axis=0)
    out_base = partials_ptr + pid * 26
    tl.store(out_base + 24, sq)
    tl.store(out_base + 25, csq)

    width = 4 * H
    for row in range(24):
        f_row = fn_ptr + row * width
        w0 = tl.load(f_row + 0 * H + cols, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(f_row + 1 * H + cols, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(f_row + 2 * H + cols, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(f_row + 3 * H + cols, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3, axis=0)
        tl.store(out_base + row, dot)


@triton.jit
def _mhc_sinkhorn_kernel(
    partials_ptr,
    scale_ptr,
    base_ptr,
    post_ptr,
    comb_ptr,
    next_pre_ptr,
    layer_in_ptr,
    norm_w_ptr,
    norm_out_ptr,
    num_valid_splits,
    H,
    inv_width,
    inv_h,
    rms_eps,
    norm_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    HAS_NORM: tl.constexpr,
    RBLOCK_H: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 1:
        if HAS_NORM:
            sp_1d = tl.arange(0, NUM_SPLITS)
            csq_v = tl.load(partials_ptr + sp_1d * 26 + 25, mask=(sp_1d < num_valid_splits), other=0.0)
            rstd_h = tl.math.rsqrt(tl.sum(csq_v, axis=0) * inv_h + norm_eps)
            hc = tl.arange(0, RBLOCK_H)
            hm = hc < H
            xin = tl.load(layer_in_ptr + hc, mask=hm, other=0.0).to(tl.float32)
            nw = tl.load(norm_w_ptr + hc, mask=hm, other=0.0).to(tl.float32)
            tl.store(norm_out_ptr + hc, (xin * rstd_h * nw).to(norm_out_ptr.dtype.element_ty), mask=hm)
        return

    sp_1d = tl.arange(0, NUM_SPLITS)
    sp_mask = sp_1d < num_valid_splits
    splits = sp_1d[:, None]
    cols24 = tl.arange(0, 32)[None, :]
    m24 = (splits < num_valid_splits) & (cols24 < 24)
    dots = tl.load(partials_ptr + splits * 26 + cols24, mask=m24, other=0.0)
    mixes = tl.sum(dots, axis=0)

    sq_splits = tl.load(partials_ptr + sp_1d * 26 + 24, mask=sp_mask, other=0.0)
    total_sq = tl.sum(sq_splits, axis=0)
    rstd = tl.math.rsqrt(total_sq * inv_width + rms_eps)
    mixes = mixes * rstd

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    idx4 = tl.arange(0, 4)
    c32 = tl.arange(0, 32)
    m_pre_vals = tl.sum(
        tl.where(c32[None, :] == idx4[:, None], mixes[None, :], 0.0), axis=1
    )
    m_post_vals = tl.sum(
        tl.where(c32[None, :] == (idx4[:, None] + 4), mixes[None, :], 0.0), axis=1
    )
    b_pre = tl.load(base_ptr + idx4)
    b_post = tl.load(base_ptr + 4 + idx4)

    pre = tl.sigmoid(m_pre_vals * s0 + b_pre) + hc_pre_eps
    post = tl.sigmoid(m_post_vals * s1 + b_post) * hc_post_mult
    tl.store(next_pre_ptr + idx4, pre)
    tl.store(post_ptr + idx4, post)

    idx16 = tl.arange(0, 16)
    m_comb_flat = tl.sum(
        tl.where(c32[None, :] == (idx16[:, None] + 8), mixes[None, :], 0.0), axis=1
    )
    b_comb_flat = tl.load(base_ptr + 8 + idx16)
    comb = tl.reshape(m_comb_flat * s2 + b_comb_flat, (4, 4))

    row_max = tl.max(comb, axis=1)[:, None]
    exp_c = tl.exp(comb - row_max)
    comb = exp_c / tl.sum(exp_c, axis=1)[:, None] + hc_sinkhorn_eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_sinkhorn_eps)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_sinkhorn_eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_sinkhorn_eps)

    tl.store(comb_ptr + idx16, tl.reshape(comb, (16,)))


_MHC_SCRATCH: dict[int, torch.Tensor] = {}


def fast_mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-launch fused Triton mhc_pre_delayed + optional RMSNorm (zero zero_() / zero extra norm!)."""
    assert residual.shape[:2] == (1, 4) and fn.shape == (24, 4 * residual.shape[2])
    hidden = residual.shape[2]
    block_h = 256
    num_splits = triton.cdiv(hidden, block_h)
    pow2_splits = triton.next_power_of_2(num_splits)
    dev_idx = residual.device.index or 0
    partials = _MHC_SCRATCH.get(dev_idx)
    if partials is None or partials.shape[0] < pow2_splits or partials.shape[1] < 26:
        partials = torch.empty((pow2_splits, 26), dtype=torch.float32, device=residual.device)
        _MHC_SCRATCH[dev_idx] = partials

    res_c = residual.contiguous()
    layer_in = torch.empty((1, hidden), dtype=residual.dtype, device=residual.device)
    has_norm = norm_weight is not None
    norm_out = torch.empty((1, hidden), dtype=residual.dtype, device=residual.device) if has_norm else layer_in
    post = torch.empty((1, 4, 1), dtype=torch.float32, device=residual.device)
    comb = torch.empty((1, 4, 4), dtype=torch.float32, device=residual.device)
    next_pre = torch.empty((1, 4), dtype=torch.float32, device=residual.device)

    _mhc_part1_kernel[(num_splits,)](
        res_c,
        fn,
        res_c if pre_mix is None else pre_mix,
        partials,
        layer_in,
        H=hidden,
        HAS_PRE_MIX=(pre_mix is not None),
        BLOCK_H=block_h,
        num_warps=4,
    )
    rblock_h = triton.next_power_of_2(hidden)
    _mhc_sinkhorn_kernel[(2 if has_norm else 1,)](
        partials,
        hc_scale,
        hc_base,
        post,
        comb,
        next_pre,
        layer_in,
        hc_scale if not has_norm else norm_weight,
        norm_out,
        num_splits,
        hidden,
        1.0 / float(4 * hidden),
        1.0 / float(hidden),
        rms_eps,
        norm_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        HAS_NORM=has_norm,
        RBLOCK_H=rblock_h,
        NUM_SPLITS=pow2_splits,
        SINKHORN_ITERS=sinkhorn_repeat,
        num_warps=8 if has_norm else 1,
    )
    return post, comb, (norm_out if has_norm else layer_in), next_pre


@triton.jit
def _rms_norm_f32w_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    D,
    inv_d,
    eps,
    RBLOCK: tl.constexpr,
):
    cols = tl.arange(0, RBLOCK)
    mask = cols < D
    x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
    out = (x * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + cols, out, mask=mask)


def fast_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Single-launch Triton RMSNorm for [1, D] XPU activation + FP32 weight."""
    d = x.shape[-1]
    out = torch.empty_like(x)
    rblock = triton.next_power_of_2(d)
    nw = 1 if rblock <= 512 else (4 if rblock <= 2048 else 8)
    _rms_norm_f32w_kernel[(1,)](
        x, weight, out, d, 1.0 / float(d), epsilon, RBLOCK=rblock, num_warps=nw
    )
    return out


@triton.jit
def _split_qkv_rmsnorm_kernel(
    both_ptr,
    qw_ptr,
    kvw_ptr,
    q_out_ptr,
    kv_out_ptr,
    qa_dim,
    kv_dim,
    inv_qa,
    inv_kv,
    eps,
    QBLOCK: tl.constexpr,
    KVBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        cq = tl.arange(0, QBLOCK)
        mq = cq < qa_dim
        xq = tl.load(both_ptr + cq, mask=mq, other=0.0).to(tl.float32)
        wq = tl.load(qw_ptr + cq, mask=mq, other=0.0).to(tl.float32)
        rq = tl.math.rsqrt(tl.sum(xq * xq, axis=0) * inv_qa + eps)
        tl.store(q_out_ptr + cq, (xq * rq * wq).to(q_out_ptr.dtype.element_ty), mask=mq)
    else:
        ck = tl.arange(0, KVBLOCK)
        mk = ck < kv_dim
        xk = tl.load(both_ptr + qa_dim + ck, mask=mk, other=0.0).to(tl.float32)
        wk = tl.load(kvw_ptr + ck, mask=mk, other=0.0).to(tl.float32)
        rk = tl.math.rsqrt(tl.sum(xk * xk, axis=0) * inv_kv + eps)
        tl.store(kv_out_ptr + ck, (xk * rk * wk).to(kv_out_ptr.dtype.element_ty), mask=mk)


def fast_split_qkv_rmsnorm(
    both: torch.Tensor,
    q_norm: torch.Tensor,
    kv_norm: torch.Tensor,
    qa_rows: int,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch split + RMSNorm for concatenated [1, qa_rows + kv_rows] QKV GEMV."""
    kv_rows = both.shape[1] - qa_rows
    q_out = torch.empty((1, qa_rows), dtype=both.dtype, device=both.device)
    kv_out = torch.empty((1, kv_rows), dtype=both.dtype, device=both.device)
    _split_qkv_rmsnorm_kernel[(2,)](
        both,
        q_norm,
        kv_norm,
        q_out,
        kv_out,
        qa_rows,
        kv_rows,
        1.0 / float(qa_rows),
        1.0 / float(kv_rows),
        epsilon,
        QBLOCK=triton.next_power_of_2(qa_rows),
        KVBLOCK=triton.next_power_of_2(kv_rows),
        num_warps=4,
    )
    return q_out, kv_out


@triton.jit
def _interleaved_rope_qkv_kernel(
    q_ptr,
    kv_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    kv_out_ptr,
    q_heads,
    pos_offset,
    HAS_KV: tl.constexpr,
    INVERSE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if HAS_KV:
        is_q = pid < q_heads
        row_idx = pid if is_q else (pid - q_heads)
        src_base = (q_ptr + row_idx * HEAD_DIM) if is_q else (kv_ptr + row_idx * HEAD_DIM)
        dst_base = (q_out_ptr + row_idx * HEAD_DIM) if is_q else (kv_out_ptr + row_idx * HEAD_DIM)
    else:
        src_base = q_ptr + pid * HEAD_DIM
        dst_base = q_out_ptr + pid * HEAD_DIM

    if NOPE_DIM > 0:
        nc = tl.arange(0, NOPE_BLOCK)
        nm = nc < NOPE_DIM
        nope_vals = tl.load(src_base + nc, mask=nm, other=0.0)
        tl.store(dst_base + nc, nope_vals, mask=nm)

    rc = tl.arange(0, HALF_ROPE)
    cos = tl.load(cos_ptr + pos_offset + rc).to(tl.float32)
    sin = tl.load(sin_ptr + pos_offset + rc).to(tl.float32)
    if INVERSE:
        sin = -sin

    even = tl.load(src_base + NOPE_DIM + 2 * rc).to(tl.float32)
    odd = tl.load(src_base + NOPE_DIM + 2 * rc + 1).to(tl.float32)
    r_even = (even * cos - odd * sin).to(q_out_ptr.dtype.element_ty)
    r_odd = (odd * cos + even * sin).to(q_out_ptr.dtype.element_ty)
    tl.store(dst_base + NOPE_DIM + 2 * rc, r_even)
    tl.store(dst_base + NOPE_DIM + 2 * rc + 1, r_odd)


def fast_apply_rotary_qkv(
    q: torch.Tensor,
    kv: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    *,
    pos_offset: int = 0,
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-launch fused Triton interleaved RoPE for Q [1, Hq, D] and optional KV [1, Hkv, D]."""
    q_c = q.contiguous()
    q_out = torch.empty_like(q_c)
    q_heads = q_c.shape[1]
    has_kv = kv is not None
    if has_kv and kv is not None:
        kv_c = kv.contiguous()
        kv_out = torch.empty_like(kv_c)
        kv_heads = kv_c.shape[1]
    else:
        kv_c = q_c
        kv_out = q_out
        kv_heads = 0
    head_dim = q_c.shape[2]
    nope_dim = head_dim - rotary_dim
    nope_block = triton.next_power_of_2(max(1, nope_dim))
    _interleaved_rope_qkv_kernel[(q_heads + kv_heads,)](
        q_c,
        kv_c,
        cos,
        sin,
        q_out,
        kv_out,
        q_heads,
        pos_offset,
        HAS_KV=has_kv,
        INVERSE=inverse,
        HEAD_DIM=head_dim,
        NOPE_DIM=nope_dim,
        HALF_ROPE=rotary_dim // 2,
        NOPE_BLOCK=nope_block,
        num_warps=2,
    )
    return q_out, (kv_out if has_kv else None)


@triton.jit
def _gather_mla_history_kernel(
    blocks_flat_ptr,
    stride_blk_row,
    win_idx_ptr,
    cur_kv_ptr,
    comp_ptr,
    stride_comp_row,
    sel_idx_ptr,
    out_ptr,
    win_len,
    comp_len,
    HAS_WIN: tl.constexpr,
    HAS_COMP: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, D)
    if row < win_len:
        if HAS_WIN:
            src_slot = tl.load(win_idx_ptr + row).to(tl.int64)
            vals = tl.load(blocks_flat_ptr + src_slot * stride_blk_row + cols)
        else:
            vals = tl.zeros((D,), dtype=out_ptr.dtype.element_ty)
    elif row == win_len:
        vals = tl.load(cur_kv_ptr + cols)
    else:
        if HAS_COMP:
            c_idx = tl.load(sel_idx_ptr + (row - win_len - 1)).to(tl.int64)
            vals = tl.load(comp_ptr + c_idx * stride_comp_row + cols)
        else:
            vals = tl.zeros((D,), dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + row.to(tl.int64) * D + cols, vals)


def fast_gather_mla_history(
    blocks_4d: torch.Tensor,
    win_flat_idx: torch.Tensor | None,
    current_kv: torch.Tensor,
    compressed: torch.Tensor | None,
    selected: torch.Tensor | None,
) -> torch.Tensor:
    """1-launch strided gather of [past_window, current_kv, compressed[selected]] into [total, 1, 512]."""
    has_win = win_flat_idx is not None and win_flat_idx.numel() > 0
    win_len = win_flat_idx.numel() if (has_win and win_flat_idx is not None) else 0
    has_comp = compressed is not None and selected is not None and selected.numel() > 0
    comp_len = selected.numel() if (has_comp and selected is not None) else 0
    total = win_len + 1 + comp_len
    out = torch.empty((total, 1, 512), dtype=current_kv.dtype, device=current_kv.device)
    blk_row_stride = blocks_4d.stride(1)
    comp_row_stride = compressed.stride(0) if (has_comp and compressed is not None) else 512
    _gather_mla_history_kernel[(total,)](
        blocks_4d,
        blk_row_stride,
        current_kv if not has_win else win_flat_idx,
        current_kv,
        current_kv if not has_comp else compressed,
        comp_row_stride,
        current_kv if not has_comp else selected,
        out,
        win_len,
        comp_len,
        HAS_WIN=has_win,
        HAS_COMP=has_comp,
        D=512,
        num_warps=4,
    )
    return out


@triton.jit
def _clamped_swiglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    total_elems,
    limit,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total_elems
    g = tl.minimum(tl.load(gate_ptr + offs, mask=m, other=0.0).to(tl.float32), limit)
    u = tl.maximum(
        tl.minimum(tl.load(up_ptr + offs, mask=m, other=0.0).to(tl.float32), limit),
        -limit,
    )
    sig = tl.sigmoid(g)
    res = (g * sig * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=m)


@triton.jit
def _clamped_swiglu_split_kernel(
    gu_ptr,
    out_ptr,
    stride_gu_row,
    H: tl.constexpr,
    limit,
    BLOCK_H: tl.constexpr,
):
    slot = tl.program_id(0)
    pid_h = tl.program_id(1)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    row_base = gu_ptr + slot * stride_gu_row
    g = tl.minimum(tl.load(row_base + cols, mask=m, other=0.0).to(tl.float32), limit)
    u = tl.maximum(
        tl.minimum(tl.load(row_base + H + cols, mask=m, other=0.0).to(tl.float32), limit),
        -limit,
    )
    sig = tl.sigmoid(g)
    res = (g * sig * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + slot * H + cols, res, mask=m)


def fast_clamped_swiglu_split(
    gate_up: torch.Tensor, limit: float = 10.0
) -> torch.Tensor:
    """Fused clamped SwiGLU directly from stacked [slots, 2*H] gate_up output (zero copy!)."""
    slots, two_h = gate_up.shape
    h = two_h // 2
    out = torch.empty((slots, h), dtype=gate_up.dtype, device=gate_up.device)
    block_h = 512
    _clamped_swiglu_split_kernel[(slots, triton.cdiv(h, block_h))](
        gate_up, out, gate_up.stride(0), H=h, limit=float(limit), BLOCK_H=block_h, num_warps=4
    )
    return out


def build_exact_1tok_moe_tables(
    slots: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact minimal (sorted_token_ids, expert_ids, padded) with ZERO dummy -1 blocks."""
    s_list: list[int] = []
    for i in range(slots):
        s_list.extend((i, slots, slots, slots))
    sorted_ids = torch.tensor(s_list, dtype=torch.int32, device=device)
    expert_ids = torch.arange(slots, dtype=torch.int32, device=device)
    padded = torch.tensor([4 * slots], dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, padded


@triton.jit
def _weighted_expert_sum_kernel(
    down_ptr,
    w_ptr,
    out_ptr,
    H: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for s in tl.static_range(0, SLOTS):
        w = tl.load(w_ptr + s).to(tl.float32)
        d = tl.load(down_ptr + s * H + cols, mask=m, other=0.0).to(tl.float32)
        acc += w * d
    tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty), mask=m)


def fast_weighted_expert_sum(
    down: torch.Tensor, weights_1d: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Single-launch Triton weighted sum across [SLOTS, H] replacing 3 eager kernels."""
    slots, h = down.shape
    out = torch.empty((1, h), dtype=out_dtype, device=down.device)
    block_h = 512
    _weighted_expert_sum_kernel[(triton.cdiv(h, block_h),)](
        down, weights_1d, out, H=h, SLOTS=slots, BLOCK_H=block_h, num_warps=4
    )
    return out


@triton.jit
def _deepseek_router_scores_kernel(
    x_ptr,
    gate_ptr,
    bias_ptr,
    scores_out_ptr,
    biased_out_ptr,
    N_EXP: tl.constexpr,
    H: tl.constexpr,
    ROWS_PER_WG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_WG + tl.arange(0, ROWS_PER_WG)
    rm = rows < N_EXP
    acc = tl.zeros((ROWS_PER_WG,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_H):
        cols = k0 + tl.arange(0, BLOCK_H)
        cm = cols < H
        xv = tl.load(x_ptr + cols, mask=cm, other=0.0).to(tl.float32)[None, :]
        gv = tl.load(
            gate_ptr + rows[:, None] * H + cols[None, :],
            mask=rm[:, None] & cm[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(gv * xv, axis=1)
    sp = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc)))
    sc = tl.sqrt(sp)
    b = tl.load(bias_ptr + rows, mask=rm, other=0.0).to(tl.float32)
    tl.store(scores_out_ptr + rows, sc, mask=rm)
    tl.store(biased_out_ptr + rows, sc + b, mask=rm)


@triton.jit
def _deepseek_router_top6_kernel(
    scores_ptr,
    biased_ptr,
    packed_out_ptr,
    x_u16_ptr,
    x_out_u16_ptr,
    H,
    COPY_X: tl.constexpr,
    RBLOCK_H: tl.constexpr,
    N_EXP: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 1:
        if COPY_X:
            hc = tl.arange(0, RBLOCK_H)
            hm = hc < H
            xv = tl.load(x_u16_ptr + hc, mask=hm, other=0)
            tl.store(x_out_u16_ptr + hc, xv, mask=hm)
        return

    offs = tl.arange(0, BLOCK_E)
    m = offs < N_EXP
    sc = tl.load(scores_ptr + offs, mask=m, other=0.0).to(tl.float32)
    bi = tl.load(biased_ptr + offs, mask=m, other=-1e30).to(tl.float32)

    w0 = 0.0; w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0
    for k in tl.static_range(0, 6):
        best_i = tl.argmax(bi, axis=0)
        best_s = tl.sum(tl.where(offs == best_i, sc, 0.0), axis=0)
        bi = tl.where(offs == best_i, -1e30, bi)
        tl.store(packed_out_ptr + k, best_i.to(tl.float32))
        if k == 0:
            w0 = best_s
        elif k == 1:
            w1 = best_s
        elif k == 2:
            w2 = best_s
        elif k == 3:
            w3 = best_s
        elif k == 4:
            w4 = best_s
        else:
            w5 = best_s

    inv_sum = 1.5 / (w0 + w1 + w2 + w3 + w4 + w5)
    tl.store(packed_out_ptr + 6, w0 * inv_sum)
    tl.store(packed_out_ptr + 7, w1 * inv_sum)
    tl.store(packed_out_ptr + 8, w2 * inv_sum)
    tl.store(packed_out_ptr + 9, w3 * inv_sum)
    tl.store(packed_out_ptr + 10, w4 * inv_sum)
    tl.store(packed_out_ptr + 11, w5 * inv_sum)


@triton.jit
def _deepseek_router_logits_top6_kernel(
    logits_ptr,
    bias_ptr,
    packed_out_ptr,
    x_u16_ptr,
    x_out_u16_ptr,
    H,
    COPY_X: tl.constexpr,
    RBLOCK_H: tl.constexpr,
    N_EXP: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 1:
        if COPY_X:
            hc = tl.arange(0, RBLOCK_H)
            hm = hc < H
            xv = tl.load(x_u16_ptr + hc, mask=hm, other=0)
            tl.store(x_out_u16_ptr + hc, xv, mask=hm)
        return

    offs = tl.arange(0, BLOCK_E)
    m = offs < N_EXP
    lg = tl.load(logits_ptr + offs, mask=m, other=-1e30).to(tl.float32)
    sp = tl.where(lg > 20.0, lg, tl.log(1.0 + tl.exp(lg)))
    sc = tl.where(m, tl.sqrt(sp), 0.0)
    b = tl.load(bias_ptr + offs, mask=m, other=0.0).to(tl.float32)
    bi = tl.where(m, sc + b, -1e30)

    w0 = 0.0; w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0
    for k in tl.static_range(0, 6):
        best_i = tl.argmax(bi, axis=0)
        best_s = tl.sum(tl.where(offs == best_i, sc, 0.0), axis=0)
        bi = tl.where(offs == best_i, -1e30, bi)
        tl.store(packed_out_ptr + k, best_i.to(tl.float32))
        if k == 0:
            w0 = best_s
        elif k == 1:
            w1 = best_s
        elif k == 2:
            w2 = best_s
        elif k == 3:
            w3 = best_s
        elif k == 4:
            w4 = best_s
        else:
            w5 = best_s

    inv_sum = 1.5 / (w0 + w1 + w2 + w3 + w4 + w5)
    tl.store(packed_out_ptr + 6, w0 * inv_sum)
    tl.store(packed_out_ptr + 7, w1 * inv_sum)
    tl.store(packed_out_ptr + 8, w2 * inv_sum)
    tl.store(packed_out_ptr + 9, w3 * inv_sum)
    tl.store(packed_out_ptr + 10, w4 * inv_sum)
    tl.store(packed_out_ptr + 11, w5 * inv_sum)


_ROUTER_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}


def fast_route_token_xpu(
    x_xpu: torch.Tensor,
    gate_xpu: torch.Tensor,
    bias_xpu: torch.Tensor,
    *,
    gate_t_xpu: torch.Tensor | None = None,
    copy_host: bool = False,
) -> tuple[list[int], list[float], torch.Tensor | None]:
    """oneDNN torch.mm + 1-launch top6 XPU router + single combined D2H copy of [top6 | x_xpu]."""
    n_exp, h = gate_xpu.shape
    dev_idx = x_xpu.device.index or 0
    elem_b = x_xpu.element_size()
    total_b = 48 + h * elem_b
    key = (dev_idx, n_exp)
    bufs = _ROUTER_SCRATCH.get(key)
    if bufs is None or bufs[2].numel() != total_b or bufs[4].dtype != x_xpu.dtype:
        combo_dev = torch.empty((total_b,), dtype=torch.uint8, device=x_xpu.device)
        combo_pin = torch.empty((total_b,), dtype=torch.uint8, device="cpu", pin_memory=True)
        x_pin_view = combo_pin[48:].view(x_xpu.dtype).view(1, h)
        bufs = (
            torch.empty((n_exp,), dtype=torch.float32, device=x_xpu.device),
            torch.empty((n_exp,), dtype=torch.float32, device=x_xpu.device),
            combo_dev,
            combo_pin,
            x_pin_view,
        )
        _ROUTER_SCRATCH[key] = bufs
    scores, biased, combo_dev, combo_pin, x_pin_view = bufs
    packed_dev = combo_dev[:48].view(torch.float32)
    can_fuse_copy = copy_host and elem_b == 2 and x_xpu.is_contiguous()
    if copy_host and not can_fuse_copy:
        x_pin_view.copy_(x_xpu, non_blocking=True)
    x_u16 = x_xpu.view(torch.uint16) if can_fuse_copy else combo_dev[:2].view(torch.uint16)
    x_out_u16 = combo_dev[48:].view(torch.uint16) if can_fuse_copy else combo_dev[:2].view(torch.uint16)

    if gate_t_xpu is not None:
        xf = x_xpu if x_xpu.dtype == torch.float32 else x_xpu.float()
        logits = torch.mm(xf, gate_t_xpu)
        _deepseek_router_logits_top6_kernel[(2 if can_fuse_copy else 1,)](
            logits,
            bias_xpu,
            packed_dev,
            x_u16,
            x_out_u16,
            h,
            COPY_X=can_fuse_copy,
            RBLOCK_H=triton.next_power_of_2(h),
            N_EXP=n_exp,
            BLOCK_E=triton.next_power_of_2(n_exp),
            num_warps=4 if can_fuse_copy else 2,
        )
    else:
        rows_per_wg = 8
        _deepseek_router_scores_kernel[(triton.cdiv(n_exp, rows_per_wg),)](
            x_xpu,
            gate_xpu,
            bias_xpu,
            scores,
            biased,
            N_EXP=n_exp,
            H=h,
            ROWS_PER_WG=rows_per_wg,
            BLOCK_H=512,
            num_warps=4,
        )
        _deepseek_router_top6_kernel[(2 if can_fuse_copy else 1,)](
            scores,
            biased,
            packed_dev,
            x_u16,
            x_out_u16,
            h,
            COPY_X=can_fuse_copy,
            RBLOCK_H=triton.next_power_of_2(h),
            N_EXP=n_exp,
            BLOCK_E=triton.next_power_of_2(n_exp),
            num_warps=4 if can_fuse_copy else 2,
        )
    if can_fuse_copy:
        combo_pin.copy_(combo_dev, non_blocking=False)
    else:
        combo_pin[:48].copy_(combo_dev[:48], non_blocking=False)
    vals = combo_pin[:48].view(torch.float32).tolist()
    return [int(v) for v in vals[:6]], [float(v) for v in vals[6:]], (x_pin_view if copy_host else None)


@triton.jit
def _reduce_3card_moe_kernel(
    out0_ptr,
    ext_ptr,
    dst_ptr,
    H,
    HAS_0: tl.constexpr,
    HAS_1: tl.constexpr,
    HAS_2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if HAS_0:
        acc += tl.load(out0_ptr + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_1:
        acc += tl.load(ext_ptr + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_2:
        acc += tl.load(ext_ptr + H + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(dst_ptr + cols, acc.to(dst_ptr.dtype.element_ty), mask=m)


def fast_reduce_3card_moe(
    out0_dev: torch.Tensor | None,
    ext_dev_2row: torch.Tensor,
    has_1: bool,
    has_2: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """1-launch FP32-accumulated reduction of (out0_dev, B60_bf16, ROG_bf16) -> [1, H] out_dtype."""
    h = ext_dev_2row.shape[1]
    has_0 = out0_dev is not None
    if has_0 and out0_dev is not None and not has_1 and not has_2 and out0_dev.dtype == out_dtype:
        return out0_dev
    dst = (
        out0_dev
        if (has_0 and out0_dev is not None and out0_dev.dtype == out_dtype)
        else torch.empty((1, h), dtype=out_dtype, device=ext_dev_2row.device)
    )
    block_h = 512
    _reduce_3card_moe_kernel[(triton.cdiv(h, block_h),)](
        ext_dev_2row if not has_0 else out0_dev,
        ext_dev_2row,
        dst,
        h,
        HAS_0=has_0,
        HAS_1=has_1,
        HAS_2=has_2,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return dst


@triton.jit
def _mhc_output_norm_kernel(
    res_ptr,
    mix_ptr,
    norm_w_ptr,
    out_ptr,
    H,
    inv_h,
    eps,
    RBLOCK: tl.constexpr,
):
    cols = tl.arange(0, RBLOCK)
    m = cols < H
    m0 = tl.load(mix_ptr + 0).to(tl.float32)
    m1 = tl.load(mix_ptr + 1).to(tl.float32)
    m2 = tl.load(mix_ptr + 2).to(tl.float32)
    m3 = tl.load(mix_ptr + 3).to(tl.float32)
    r0 = tl.load(res_ptr + 0 * H + cols, mask=m, other=0.0).to(tl.float32)
    r1 = tl.load(res_ptr + 1 * H + cols, mask=m, other=0.0).to(tl.float32)
    r2 = tl.load(res_ptr + 2 * H + cols, mask=m, other=0.0).to(tl.float32)
    r3 = tl.load(res_ptr + 3 * H + cols, mask=m, other=0.0).to(tl.float32)
    hid_t = (m0 * r0 + m1 * r1 + m2 * r2 + m3 * r3).to(out_ptr.dtype.element_ty)
    hid_f = hid_t.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(hid_f * hid_f, axis=0) * inv_h + eps)
    nw = tl.load(norm_w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + cols, (hid_f * rstd * nw).to(out_ptr.dtype.element_ty), mask=m)


def fast_mhc_output_norm(
    residual: torch.Tensor,
    final_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """1-launch collapse of [1, 4, H] residual + RMSNorm for output_hidden."""
    res_c = residual.contiguous()
    h = res_c.shape[2]
    out = torch.empty((1, h), dtype=residual.dtype, device=residual.device)
    _mhc_output_norm_kernel[(1,)](
        res_c,
        final_mix,
        norm_weight,
        out,
        h,
        1.0 / float(h),
        epsilon,
        RBLOCK=triton.next_power_of_2(h),
        num_warps=8,
    )
    return out


@triton.jit
def _indexer_scores_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    stride_k_row,
    cand_ptr,
    scores_out_ptr,
    V,
    scale,
    block_size,
    num_cands,
    HAS_CANDS: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    v_idx = tl.program_id(0)
    if v_idx >= V:
        return
    if HAS_CANDS:
        blk_id = v_idx // block_size
        c_offs = tl.arange(0, CAND_BLOCK)
        c_mask = c_offs < num_cands
        c_vals = tl.load(cand_ptr + c_offs, mask=c_mask, other=-1)
        allowed = tl.sum((c_vals == blk_id).to(tl.int32), axis=0) > 0
        if not allowed:
            tl.store(scores_out_ptr + v_idx, -float("inf"))
            return

    w_cols = tl.arange(0, WIDTH)
    kv = tl.load(k_ptr + v_idx.to(tl.int64) * stride_k_row + w_cols).to(tl.float32)
    h_rows = tl.arange(0, HEADS)
    qv = tl.load(q_ptr + h_rows[:, None] * WIDTH + w_cols[None, :]).to(tl.float32)
    dots = tl.maximum(tl.sum(qv * kv[None, :], axis=1), 0.0)
    wv = tl.load(w_ptr + h_rows).to(tl.float32) * scale
    tl.store(scores_out_ptr + v_idx, tl.sum(dots * wv, axis=0))


def fast_indexer_scores(
    query_3d: torch.Tensor,
    weights_2d: torch.Tensor,
    keys_3d: torch.Tensor,
    scale: float,
    candidate_blocks: torch.Tensor | None = None,
    block_size: int = 1,
) -> torch.Tensor:
    """Single-launch strided indexer scoring + optional candidate block masking."""
    q_c = query_3d[0].contiguous()
    w_c = weights_2d.contiguous()
    v_len = keys_3d.shape[0]
    heads, width = q_c.shape
    scores = torch.empty((v_len,), dtype=torch.float32, device=query_3d.device)
    has_cands = candidate_blocks is not None
    num_cands = candidate_blocks.numel() if (has_cands and candidate_blocks is not None) else 0
    cand_blk = triton.next_power_of_2(max(1, num_cands))
    _indexer_scores_kernel[(v_len,)](
        q_c,
        w_c,
        keys_3d,
        keys_3d.stride(0),
        q_c if not has_cands else candidate_blocks,
        scores,
        v_len,
        float(scale),
        int(block_size or 1),
        num_cands,
        HAS_CANDS=has_cands,
        CAND_BLOCK=cand_blk,
        HEADS=heads,
        WIDTH=width,
        num_warps=4,
    )
    return scores
