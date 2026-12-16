"""Verify paged GGUF rows and expert blocks on each XPU."""

import sys

import gguf
import numpy as np
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_engram import lookup_engram
from vllm_gguf_plugin.ops import ggml_dequantize, ggml_moe_a8_vec


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
engram = pager.tensors["per_layer_token_embd.weight"]
row_ids = [0, 1, 384006167, 384006168, engram.data.shape[0] - 1]
packed_rows = pager.read_engram_rows(row_ids)
np.testing.assert_array_equal(packed_rows, engram.data[row_ids])
expected_rows = torch.from_numpy(gguf.dequantize(packed_rows, engram.tensor_type).copy())

expert_data = {}
for projection in ("gate", "down"):
    name = f"blk.0.ffn_{projection}_exps.weight"
    tensor = pager.tensors[name]
    packed = pager.read_experts(name, [0, 383])
    np.testing.assert_array_equal(packed, tensor.data[[0, 383]])
    block_size = gguf.GGML_QUANT_SIZES[tensor.tensor_type][1]
    sample = np.ascontiguousarray(packed[:, :16, :block_size])
    expected = torch.from_numpy(gguf.dequantize(sample, tensor.tensor_type).copy())
    expert_data[projection] = (tensor.tensor_type, sample, expected)

torch.manual_seed(7)
inputs = torch.randn((1, 256), dtype=torch.float16)
for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        device = f"xpu:{device_id}"
        rows = ggml_dequantize(
            torch.from_numpy(packed_rows).to(device),
            engram.tensor_type,
            len(row_ids),
            256,
            torch.float32,
        )
        torch.testing.assert_close(rows.cpu(), expected_rows, rtol=0.04, atol=0.01)
        paged_rows = lookup_engram(pager, row_ids, device)
        torch.testing.assert_close(
            paged_rows.cpu().float(), expected_rows, rtol=0.04, atol=0.01
        )
        assert lookup_engram(pager, [], device).shape == (0, 256)
        try:
            lookup_engram(pager, row_ids, device, min_device_free_bytes=2**63)
        except MemoryError:
            pass
        else:
            raise AssertionError("XPU memory floor was not enforced")
        print(f"{device}: five paged Engram rows match CPU GGUF", flush=True)
        for projection, (qtype, sample, expected) in expert_data.items():
            weights = torch.from_numpy(sample).to(device)
            ids = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
            actual = ggml_moe_a8_vec(
                inputs.to(device), weights, ids, 2, qtype, 16, 1
            )
            reference = torch.stack(
                [inputs.float() @ expert.T for expert in expected]
            ).reshape(2, 16)
            torch.xpu.synchronize(device_id)
            torch.testing.assert_close(
                actual.cpu().float(), reference, rtol=0.1, atol=1.0
            )
            print(f"{device}: paged {projection} experts ({qtype.name}) match CPU", flush=True)
