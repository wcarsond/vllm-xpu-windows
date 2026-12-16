"""Verify one complete paged decoder layer against an independent CPU calculation."""

import sys
from unittest.mock import patch

import gguf
import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import PagedAttention, apply_rotary
from deepseek_xpu_decoder import decoder_layer
from deepseek_xpu_moe import route_token


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
epsilon = float(
    pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
)


def project(name, inputs, expert=None, start=0, count=None):
    tensor = pager.tensors[name]
    packed_expert = pager.read_experts(name, [expert])[0] if expert is not None else None
    available = tensor.data.shape[-2]
    count = available - start if count is None else count
    output = torch.empty((1, count), dtype=inputs.dtype)
    for first in range(0, count, 64):
        size = min(64, count - first)
        raw = (
            packed_expert[start + first : start + first + size]
            if packed_expert is not None
            else pager.read_matrix_rows(name, start + first, size)
        )
        weights = torch.from_numpy(gguf.dequantize(raw, tensor.tensor_type))
        output[:, first : first + size] = inputs.float() @ weights.T
    return output


def norm(inputs, name):
    weight = torch.from_numpy(pager.read_f32_tensor(name))
    dtype = inputs.dtype
    inputs = inputs.float()
    return (
        inputs * torch.rsqrt(inputs.square().mean(-1, keepdim=True) + epsilon) * weight
    ).to(dtype)


def mhc(residual, branch, previous):
    prefix = f"blk.0.hc_{branch}_"
    tensor = pager.tensors[prefix + "fn.weight"]
    packed = pager.read_matrix_rows(prefix + "fn.weight", 0, 24)
    fn = torch.from_numpy(gguf.dequantize(packed, tensor.tensor_type))
    scale = torch.from_numpy(pager.read_f32_tensor(prefix + "scale.weight"))
    base = torch.from_numpy(pager.read_f32_tensor(prefix + "base.weight"))
    return mhc_pre_delayed_torch(
        residual, fn, scale, base, epsilon, 1e-6, 1e-6, 2.0, 20, pre_mix=previous
    )


def expert(inputs, expert_id=None):
    suffix = "exps" if expert_id is not None else "shexp"
    gate = project(f"blk.0.ffn_gate_{suffix}.weight", inputs, expert_id)
    up = project(f"blk.0.ffn_up_{suffix}.weight", inputs, expert_id)
    active = F.silu(gate.clamp(max=10)) * up.clamp(min=-10, max=10)
    return project(f"blk.0.ffn_down_{suffix}.weight", active, expert_id)


for dtype in (torch.bfloat16, torch.float32):
    torch.manual_seed(15)
    initial = torch.randn(1, 4, 5120).to(dtype)
    post, comb, hidden, mix = mhc(initial, "attn", None)
    hidden = norm(hidden, "blk.0.attn_norm.weight")
    q_latent = norm(project("blk.0.attn_q_a.weight", hidden), "blk.0.attn_q_a_norm.weight")
    query = project("blk.0.attn_q_b.weight", q_latent).reshape(1, 64, 512)
    kv = norm(project("blk.0.attn_kv.weight", hidden), "blk.0.attn_kv_a_norm.weight").unsqueeze(1)
    query, kv = apply_rotary(pager, 0, 0, query, kv)
    sink = torch.from_numpy(pager.read_f32_tensor("blk.0.attn_sinks.weight"))
    scores = (query[0].float() * kv[0, 0].float()).sum(dim=1, keepdim=True) / 512**0.5
    probability = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)[:, :1]
    attended = (probability * kv[0, 0].float()).to(dtype).reshape(8, 4096)
    grouped = [
        project("blk.0.attn_output_a.weight", attended[group : group + 1], start=group * 1024, count=1024)
        for group in range(8)
    ]
    attention = project("blk.0.attn_output_b.weight", torch.cat(grouped, dim=1))
    residual = mhc_post_torch(attention, initial, post, comb)
    post, comb, hidden, expected_mix = mhc(residual, "ffn", mix)
    hidden = norm(hidden, "blk.0.ffn_norm.weight")
    ids, weights = route_token(pager, 0, hidden)
    routed = torch.zeros_like(hidden, dtype=torch.float32)
    for expert_id, weight in zip(ids, weights):
        routed.add_(expert(hidden, expert_id).float(), alpha=weight)
    moe = (routed.to(dtype).float() + expert(hidden).float()).to(dtype)
    expected = mhc_post_torch(moe, residual, post, comb)

    for device_id in (0, 1):
        with torch.xpu.device(device_id):
            device = f"xpu:{device_id}"
            state = PagedAttention(pager, 0, device, dtype=dtype)
            if device_id == 0:
                with patch("deepseek_xpu_decoder.moe_forward", side_effect=RuntimeError("test")):
                    try:
                        decoder_layer(pager, 0, 0, initial.to(device), None, state)
                    except RuntimeError as exc:
                        if str(exc) != "test":
                            raise
                    else:
                        raise AssertionError("Injected MoE failure was not propagated")
                assert state.next_position == 0
            actual, actual_mix = decoder_layer(pager, 0, 0, initial.to(device), None, state)
            assert state.next_position == 1
            delta = (actual.cpu().float() - expected.float()).abs()
            relative_rms = (
                delta.square().mean().sqrt() / expected.float().square().mean().sqrt()
            ).item()
            print(
                f"xpu:{device_id} {dtype} decoder layer: max error {delta.max().item():.5f}, "
                f"relative RMS {relative_rms:.5f}", flush=True,
            )
            torch.testing.assert_close(actual_mix.cpu(), expected_mix, rtol=0.03, atol=0.03)
            assert relative_rms < 0.04
