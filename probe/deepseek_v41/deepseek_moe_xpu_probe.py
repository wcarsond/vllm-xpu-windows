"""Verify complete text routing, six paged experts and the shared expert."""

import sys

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_moe import moe_forward, route_token


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
torch.manual_seed(7)
inputs = torch.randn((1, 5120), dtype=torch.bfloat16)
expert_ids, routing_weights = route_token(pager, 0, inputs)
gate = pager.read_f32_tensor("blk.0.ffn_gate_inp.weight").astype(np.float64)
bias = pager.read_f32_tensor("blk.0.exp_probs_b.bias").astype(np.float64)
logits = gate @ inputs.float().numpy()[0].astype(np.float64)
scores = np.sqrt(np.logaddexp(0, logits))
expected_ids = np.argsort(-(scores + bias))[:6]
assert set(expert_ids) == set(expected_ids.tolist())
expected_weights = scores[expected_ids] / scores[expected_ids].sum() * 1.5
for expert_id, weight in zip(expert_ids, routing_weights):
    np.testing.assert_allclose(weight, expected_weights[expected_ids == expert_id][0], rtol=1e-5)


def cpu_projection(name, x, expert_id=None):
    tensor = pager.tensors[name]
    packed = pager.read_experts(name, [expert_id])[0] if expert_id is not None else None
    result = torch.empty(tensor.data.shape[-2], dtype=torch.float32)
    for first in range(0, len(result), 64):
        count = min(64, len(result) - first)
        raw = packed[first : first + count] if packed is not None else pager.read_matrix_rows(name, first, count)
        decoded = gguf.dequantize(raw, tensor.tensor_type)
        result[first : first + count] = torch.from_numpy(decoded) @ x.float()[0]
    return result.to(x.dtype).reshape(1, -1)


def cpu_expert(gate_name, up_name, down_name, expert_id=None):
    a = cpu_projection(gate_name, inputs, expert_id)
    b = cpu_projection(up_name, inputs, expert_id)
    hidden = F.silu(a.clamp(max=10)) * b.clamp(min=-10, max=10)
    return cpu_projection(down_name, hidden, expert_id)


reference = torch.zeros_like(inputs, dtype=torch.float32)
for expert_id, weight in zip(expert_ids, routing_weights):
    result = cpu_expert(
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight", expert_id,
    )
    reference.add_(result.float(), alpha=weight)
reference = reference.to(inputs.dtype).float()
reference += cpu_expert(
    "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
    "blk.0.ffn_down_shexp.weight",
).float()
reference = reference.to(inputs.dtype)

actual = moe_forward(pager, 0, inputs)
delta = (actual.float() - reference.float()).abs()
relative_rms = (delta.square().mean().sqrt() / reference.float().square().mean().sqrt()).item()
print(
    f"dual XPU MoE: expert IDs {expert_ids}, max error {delta.max().item():.5f}, "
    f"relative RMS error {relative_rms:.5f}",
    flush=True,
)
torch.testing.assert_close(actual.float(), reference.float(), rtol=0.05, atol=0.07)
assert relative_rms < 0.02
