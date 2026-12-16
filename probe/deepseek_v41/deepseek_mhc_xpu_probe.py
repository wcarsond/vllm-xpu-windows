"""Compare vLLM XPU mHC operations against the CPU reference."""

import sys

import gguf
import numpy as np
import torch

import vllm.model_executor.layers.mhc
from vllm.model_executor.kernels.mhc.torch import (
    mhc_post_torch,
    mhc_pre_delayed_torch,
    mhc_pre_torch,
)
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_mhc import mhc_pre_delayed


pager = BoundedGGUFReader(sys.argv[1])
reader = pager.reader
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")
tensors = {tensor.name: tensor for tensor in reader.tensors}


def load(name):
    tensor = tensors[name]
    data = np.array(tensor.data, copy=True)
    if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
        data = gguf.dequantize(data, tensor.tensor_type)
    return torch.from_numpy(data.copy()).float()


fn = load("blk.0.hc_attn_fn.weight")
base = load("blk.0.hc_attn_base.weight")
scale = load("blk.0.hc_attn_scale.weight")
assert fn.shape == (24, 20480)
torch.manual_seed(7)
residual = torch.randn(2, 4, 5120).bfloat16()
x = torch.randn(2, 5120).bfloat16()
args = (1e-20, 1e-6, 1e-6, 2.0, 20)
expected = mhc_pre_torch(residual, fn, scale, base, *args)
expected_post = mhc_post_torch(x, residual, expected[0], expected[1])

for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        device = f"xpu:{device_id}"
        result = torch.ops._xpu_C.mhc_pre(
            residual.to(device), fn.to(device), scale.to(device), base.to(device), *args
        )
        for actual, reference in zip(result, expected):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0.02, atol=0.02)
        actual_post = torch.ops._xpu_C.mhc_post(
            x.to(device), residual.to(device), result[0], result[1]
        )
        torch.testing.assert_close(actual_post.cpu(), expected_post, rtol=0.02, atol=0.02)
        print(f"{device}: mHC pre/post match CPU with actual DeepSeek weights", flush=True)
        for previous in (None, torch.rand(1, 4)):
            expected_delayed = mhc_pre_delayed_torch(
                residual[:1], fn, scale, base, *args, pre_mix=previous
            )
            actual_delayed = mhc_pre_delayed(
                pager, 0, "attn", residual[:1].to(device),
                None if previous is None else previous.to(device),
            )
            for actual, reference in zip(actual_delayed, expected_delayed):
                torch.testing.assert_close(actual.cpu(), reference, rtol=0.02, atol=0.02)
        print(f"{device}: paged delayed mHC matches CPU", flush=True)
