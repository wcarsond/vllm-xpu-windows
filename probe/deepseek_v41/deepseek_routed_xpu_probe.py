"""Compare six paged DeepSeek experts end-to-end on XPU and CPU."""

import sys

import gguf
import torch
import torch.nn.functional as F

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_experts import routed_experts, routed_experts_two_devices


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
torch.set_num_threads(2)
torch.manual_seed(7)
inputs = torch.randn((1, 5120), dtype=torch.bfloat16)
expert_ids = [0, 7, 42, 127, 256, 383]
routing_weights = [0.05, 0.1, 0.15, 0.2, 0.25, 0.25]


def cpu_projection(name, expert_id, x):
    tensor = pager.tensors[name]
    packed = pager.read_experts(name, [expert_id])
    output = torch.empty(packed.shape[1], dtype=torch.float32)
    for first in range(0, len(output), 64):
        decoded = gguf.dequantize(packed[0, first : first + 64], tensor.tensor_type)
        output[first : first + len(decoded)] = torch.from_numpy(decoded) @ x.float()[0]
    return output.to(x.dtype).reshape(1, -1)


reference = torch.zeros_like(inputs, dtype=torch.float32)
for expert_id, weight in zip(expert_ids, routing_weights):
    gate = cpu_projection("blk.0.ffn_gate_exps.weight", expert_id, inputs)
    up = cpu_projection("blk.0.ffn_up_exps.weight", expert_id, inputs)
    active = F.silu(gate.clamp(max=10)) * up.clamp(min=-10, max=10)
    down = cpu_projection("blk.0.ffn_down_exps.weight", expert_id, active)
    reference.add_(down.float(), alpha=weight)
reference = reference.to(inputs.dtype)

for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        actual = routed_experts(
            pager, 0, inputs.to(f"xpu:{device_id}"), expert_ids, routing_weights
        ).cpu()
        delta = (actual.float() - reference.float()).abs()
        relative_rms = (
            delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
        ).item()
        print(
            f"xpu:{device_id}: output max {actual.float().abs().max().item():.5f}, "
            f"reference max {reference.float().abs().max().item():.5f}, "
            f"max error {delta.max().item():.5f}, relative RMS error {relative_rms:.5f}",
            flush=True,
        )
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0.05, atol=0.035)
        assert relative_rms < 0.02
        print(
            f"xpu:{device_id}: six routed Q4/Q6 experts match CPU; "
            f"max error {(actual.float() - reference.float()).abs().max().item():.5f}",
            flush=True,
        )

if torch.xpu.device_count() >= 2:
    actual = routed_experts_two_devices(
        pager, 0, inputs, expert_ids, routing_weights
    )
    delta = (actual.float() - reference.float()).abs()
    relative_rms = (
        delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
    ).item()
    torch.testing.assert_close(actual.float(), reference.float(), rtol=0.05, atol=0.035)
    assert relative_rms < 0.02
    print(
        f"dual XPU: six sharded experts match CPU; "
        f"max error {delta.max().item():.5f}, relative RMS {relative_rms:.5f}",
        flush=True,
    )
