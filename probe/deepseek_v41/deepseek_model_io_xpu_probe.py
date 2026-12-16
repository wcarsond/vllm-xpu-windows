"""Check real-checkpoint embedding and output projection on both XPUs."""

import sys

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_model_io import embed_token, output_hidden, output_logits


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
token = 1234
embedding = pager.tensors["token_embd.weight"]
raw = pager.read_matrix_rows("token_embd.weight", token, 1)
reference_embedding = torch.from_numpy(gguf.dequantize(raw, embedding.tensor_type))
torch.manual_seed(24)
residual = torch.randn(1, 4, reference_embedding.shape[1])
mix = torch.rand(1, 4)
weight = torch.from_numpy(pager.read_f32_tensor("output_norm.weight"))
epsilon = float(
    pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
)
output = pager.tensors["output.weight"]
sample_starts = (0, 1000, 64000, output.data.shape[0] - 64)
for dtype in (torch.bfloat16, torch.float32):
    initial = residual.to(dtype)
    hidden = (mix.unsqueeze(-1) * initial.float()).sum(dim=1).to(dtype).float()
    hidden = (
        hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + epsilon) * weight
    ).to(dtype)
    reference = []
    for start in sample_starts:
        packed = pager.read_matrix_rows("output.weight", start, 64)
        weights = torch.from_numpy(gguf.dequantize(packed, output.tensor_type))
        reference.append((hidden.float() @ weights.T).to(dtype))
    reference = torch.cat(reference, dim=1)
    for device_id in (0, 1):
        with torch.xpu.device(device_id):
            device = f"xpu:{device_id}"
            embedded = embed_token(pager, token, device, dtype=dtype)
            torch.testing.assert_close(
                embedded.cpu(), reference_embedding.to(dtype).unsqueeze(1).repeat(1, 4, 1)
            )
            actual_hidden = output_hidden(pager, initial.to(device), mix.to(device)).cpu()
            torch.testing.assert_close(actual_hidden, hidden, rtol=0.005, atol=0.005)
            logits = output_logits(pager, initial.to(device), mix.to(device)).cpu()
            assert logits.shape == (1, output.data.shape[0])
            sampled = torch.cat([logits[:, start : start + 64] for start in sample_starts], dim=1)
            delta = (sampled.float() - reference.float()).abs()
            relative_rms = (delta.square().mean().sqrt() / reference.float().square().mean().sqrt()).item()
            print(
                f"xpu:{device_id} {dtype} embedding exact; output logits sample relative RMS "
                f"{relative_rms:.5f}, max error {delta.max().item():.5f}", flush=True,
            )
            assert relative_rms < (0.03 if dtype == torch.bfloat16 else 0.002)
