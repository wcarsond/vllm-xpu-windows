"""Compare FP32 XPU attention with CPU GGUF math, including cache wraparound."""

import sys

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import PagedAttention, apply_rotary


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
epsilon = float(pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents())


def project(name: str, inputs: torch.Tensor, start: int = 0, count: int | None = None) -> torch.Tensor:
    tensor = pager.tensors[name]
    count = tensor.data.shape[0] - start if count is None else count
    result = torch.empty(1, count)
    for offset in range(0, count, 256):
        size = min(256, count - offset)
        packed = pager.read_matrix_rows(name, start + offset, size)
        weight = torch.from_numpy(gguf.dequantize(packed, tensor.tensor_type))
        result[:, offset : offset + size] = inputs @ weight.T
    return result


def norm(value: torch.Tensor, name: str) -> torch.Tensor:
    weight = torch.from_numpy(pager.read_f32_tensor(name))
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * weight


def output(value: torch.Tensor, position: int, layer: int) -> torch.Tensor:
    rotated, _ = apply_rotary(pager, layer, position, value, value[:, :1], inverse=True)
    grouped = rotated.reshape(8, -1)
    projected = [
        project(f"blk.{layer}.attn_output_a.weight", grouped[i : i + 1], i * 1024, 1024)
        for i in range(8)
    ]
    return project(f"blk.{layer}.attn_output_b.weight", torch.cat(projected, dim=1))


torch.manual_seed(13)
tokens = [torch.randn(1, 5120) for _ in range(3)]
compressed = torch.randn(1, 1, 512)
for layer in (0, 2):
    history = []
    expected = []
    prefix = f"blk.{layer}."
    sink = torch.from_numpy(pager.read_f32_tensor(prefix + "attn_sinks.weight"))
    for position, token in enumerate(tokens):
        latent = norm(project(prefix + "attn_q_a.weight", token), prefix + "attn_q_a_norm.weight")
        query = project(prefix + "attn_q_b.weight", latent).reshape(1, 64, 512)
        kv = norm(project(prefix + "attn_kv.weight", token), prefix + "attn_kv_a_norm.weight")
        query, kv = apply_rotary(pager, layer, position, query, kv.unsqueeze(1))
        history.append(kv)
        values = history[-2:] + ([compressed] if layer == 2 and position >= 1 else [])
        values = torch.cat(values, dim=0)[:, 0]
        scores = query[0] @ values.T * (512**-0.5)
        probabilities = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)
        expected.append(output((probabilities[:, :-1] @ values).unsqueeze(0), position, layer))
    for device_id in (0, 1):
        with torch.xpu.device(device_id):
            device = f"xpu:{device_id}"
            state = PagedAttention(pager, layer, device, dtype=torch.float32)
            state.cache = state.cache[:2]
            state.window = 2
            for position, (token, reference) in enumerate(zip(tokens, expected)):
                kwargs = (
                    {"compressed": compressed.to(device),
                     "selected": torch.tensor([0], dtype=torch.int64, device=device)}
                    if layer == 2 and position >= 1 else {}
                )
                actual = state.append(position, token.to(device), **kwargs)
                relative_rms = (
                    (actual.cpu() - reference).square().mean() / reference.square().mean()
                ).sqrt().item()
                print(f"xpu:{device_id} FP32 layer {layer} token {position}: relative RMS {relative_rms:.5f}", flush=True)
                assert relative_rms < 0.005
