"""Verify an end-to-end paged Engram layer against an independent CPU calculation."""

import sys

import gguf
import torch

from deepseek_gguf_hash import EngramHash
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_engram import engram_forward


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
torch.set_num_threads(2)
hashes = EngramHash(pager.reader)
ids = hashes.hash_token(15, [3, 7, 9], 1)
rows = torch.from_numpy(
    gguf.dequantize(
        pager.read_engram_rows(ids), pager.tensors["per_layer_token_embd.weight"].tensor_type
    )
).bfloat16().reshape(-1).float()
projection = pager.tensors["blk.1.engram_kv.weight"]
out = torch.empty(projection.data.shape[0], dtype=torch.float32)
for first in range(0, len(out), 64):
    count = min(64, len(out) - first)
    packed = pager.read_matrix_rows("blk.1.engram_kv.weight", first, count)
    decoded = gguf.dequantize(packed, projection.tensor_type)
    out[first : first + count] = torch.from_numpy(decoded) @ rows
out = out.bfloat16().float()
torch.manual_seed(7)
hidden = torch.randn(1, 4, 5120).bfloat16()
key = out[: 4 * 5120].reshape(1, 4, 5120)
value = out[4 * 5120 :].reshape(1, 1, 5120)
gate_weight = torch.from_numpy(pager.read_f32_tensor("blk.1.engram_gate.weight"))
x = hidden.float()
x_norm = x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-20)
k_norm = key / torch.sqrt(key.square().mean(dim=-1, keepdim=True) + 1e-20)
dot = (x_norm * k_norm * gate_weight).sum(dim=-1, keepdim=True) / 5120**0.5
gate = torch.sigmoid(torch.where(dot < 0, -dot.abs().clamp(min=1e-6).sqrt(), dot.abs().clamp(min=1e-6).sqrt()))
reference = (x + value * gate).bfloat16()

for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        actual = engram_forward(pager, 1, ids, hidden.to(f"xpu:{device_id}")).cpu()
        delta = (actual.float() - reference.float()).abs()
        relative_rms = (
            delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
        ).item()
        print(
            f"xpu:{device_id}: Engram max error {delta.max().item():.5f}, "
            f"relative RMS error {relative_rms:.5f}",
            flush=True,
        )
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0.05, atol=0.04)
        assert relative_rms < 0.02
