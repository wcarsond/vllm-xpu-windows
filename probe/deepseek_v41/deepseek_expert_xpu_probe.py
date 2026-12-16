"""Verify complete, paged Q4_K/Q6_K expert projections on each XPU."""

import sys

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from vllm_gguf_plugin.ops import ggml_moe_a8_vec


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
torch.set_num_threads(2)
torch.manual_seed(7)
inputs = {
    "gate": torch.randn(1, 5120, dtype=torch.float16),
    "up": torch.randn(1, 5120, dtype=torch.float16),
    "down": torch.randn(1, 2304, dtype=torch.float16),
}

for projection, input_tensor in inputs.items():
    name = f"blk.0.ffn_{projection}_exps.weight"
    tensor = pager.tensors[name]
    packed = pager.read_experts(name, [0])
    output_size = packed.shape[1]
    reference = torch.empty(output_size, dtype=torch.float32)
    for first in range(0, output_size, 64):
        decoded = gguf.dequantize(packed[0, first : first + 64], tensor.tensor_type)
        reference[first : first + len(decoded)] = (
            torch.from_numpy(decoded) @ input_tensor.float().squeeze(0)
        )
    for device_id in range(torch.xpu.device_count()):
        with torch.xpu.device(device_id):
            device = f"xpu:{device_id}"
            actual = ggml_moe_a8_vec(
                input_tensor.to(device),
                torch.from_numpy(packed).to(device),
                torch.tensor([[0]], dtype=torch.int32, device=device),
                1,
                tensor.tensor_type,
                output_size,
                1,
            )
            torch.xpu.synchronize(device_id)
            actual = actual.cpu().float().reshape(-1)
            torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.01)
            print(
                f"{device}: full {projection} projection ({tensor.tensor_type.name}) "
                f"matches CPU; max error {(actual - reference).abs().max().item():.4f}",
                flush=True,
            )
