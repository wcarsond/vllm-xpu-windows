"""Compare XPU sparse attention with the model's sink against CPU."""

import math
import sys

import gguf
import numpy as np
import torch

from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface


reader = gguf.GGUFReader(sys.argv[1], mode="r")
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
sink_tensor = next(t for t in reader.tensors if t.name == "blk.0.attn_sinks.weight")
sink = torch.from_numpy(np.array(sink_tensor.data[:32], copy=True)).float()
torch.manual_seed(7)
q = torch.randn(2, 32, 512).bfloat16()
kv = torch.randn(19, 1, 512).bfloat16()
indices = torch.tensor(
    [[list(range(19)) + [-1] * 13], [list(range(18, -1, -1)) + [-1] * 13]],
    dtype=torch.int32,
)
scale = 1 / math.sqrt(512)
expected = []
expected_max = []
expected_lse = []
for t in range(q.shape[0]):
    valid = indices[t, 0].long()
    valid = valid[valid >= 0]
    values = kv[valid, 0].float()
    scores = q[t].float() @ values.T * scale
    probs = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)[:, :-1]
    expected.append(probs @ values)
    expected_max.append(scores.max(dim=1).values)
    expected_lse.append(torch.logsumexp(scores, dim=1))
expected = torch.stack(expected)
expected_max = torch.stack(expected_max)
expected_lse = torch.stack(expected_lse)

for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        device = f"xpu:{device_id}"
        out, maximum, lse = triton_bf16_mla_sparse_interface(
            q.to(device),
            kv.to(device),
            indices.to(device),
            scale,
            d_v=512,
            block_dpe=0,
            attn_sink=sink.to(device),
        )
        torch.testing.assert_close(out.cpu().float(), expected, rtol=0.05, atol=0.02)
        torch.testing.assert_close(maximum.cpu(), expected_max, rtol=0.03, atol=0.03)
        torch.testing.assert_close(lse.cpu(), expected_lse, rtol=0.03, atol=0.03)
        print(f"{device}: sparse attention with DeepSeek sink matches CPU", flush=True)
