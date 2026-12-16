"""Compare paged XPU attention projections with a CPU GGUF reference."""

import sys

import gguf
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import (
    CompressedKV,
    PagedAttention,
    apply_rotary,
    attention_output,
    project_qkv,
    select_compressed,
)
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
    DeepseekV4ScalingRotaryEmbedding,
)


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
epsilon = float(
    pager.reader.fields["deepseek41.attention.layer_norm_rms_epsilon"].contents()
)


def projection(
    name: str, inputs: torch.Tensor, dtype: torch.dtype = torch.bfloat16,
    *, row_start: int = 0, row_count: int | None = None,
) -> torch.Tensor:
    tensor = pager.tensors[name]
    count_rows = tensor.data.shape[0] - row_start if row_count is None else row_count
    output = torch.empty((1, count_rows), dtype=dtype)
    for start in range(0, output.shape[1], 256):
        count = min(256, output.shape[1] - start)
        packed = pager.read_matrix_rows(name, row_start + start, count)
        weights = torch.from_numpy(gguf.dequantize(packed, tensor.tensor_type))
        if inputs.dtype != torch.float32:
            weights = weights.bfloat16().float()
        output[:, start : start + count] = inputs.float() @ weights.T
    return output


def norm(x: torch.Tensor, name: str) -> torch.Tensor:
    weight = torch.from_numpy(pager.read_f32_tensor(name))
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight).bfloat16()


torch.manual_seed(7)
inputs = torch.randn(1, 5120).bfloat16()
latent = norm(projection("blk.0.attn_q_a.weight", inputs), "blk.0.attn_q_a_norm.weight")
kv = norm(projection("blk.0.attn_kv.weight", inputs), "blk.0.attn_kv_a_norm.weight")
query = projection("blk.0.attn_q_b.weight", latent).reshape(1, 64, 512)
expected = (latent, query, kv.unsqueeze(1))

for device_id in (0, 1):
    with torch.xpu.device(device_id):
        actual = project_qkv(pager, 0, inputs.to(f"xpu:{device_id}"))
        for name, result, reference in zip(("latent", "query", "kv"), actual, expected):
            delta = (result.cpu().float() - reference.float()).abs()
            relative_rms = (
                delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
            ).item()
            print(
                f"xpu:{device_id} {name}: max error {delta.max().item():.5f}, "
                f"relative RMS error {relative_rms:.5f}",
                flush=True,
            )
            assert relative_rms < 0.02

        q, key = actual[1], actual[2]
        for layer, base, factor, original in (
            (0, 10000.0, 1.0, 1048576),
            (2, 160000.0, 16.0, 65536),
        ):
            reference_rope = object.__new__(DeepseekV4ScalingRotaryEmbedding)
            torch.nn.Module.__init__(reference_rope)
            reference_rope.base = base
            reference_rope.rotary_dim = 64
            reference_rope.max_position_embeddings = original
            reference_rope.beta_fast = 32
            reference_rope.beta_slow = 1
            reference_rope.is_neox_style = False
            frequency = DeepseekScalingRotaryEmbedding._compute_inv_freq(
                reference_rope, factor
            )
            for position in (0, 17, 65535, 65536, 1000000):
                angle = frequency * position
                reference_rope.cos_sin_cache = torch.cat((angle.cos(), angle.sin()))[None]
                expected_q, expected_kv = reference_rope.forward_native(
                    torch.tensor([0]), q.cpu(), key.cpu()
                )
                actual_q, actual_kv = apply_rotary(pager, layer, position, q, key)
                torch.testing.assert_close(actual_q.cpu(), expected_q, rtol=0, atol=0)
                torch.testing.assert_close(actual_kv.cpu(), expected_kv, rtol=0, atol=0)
            print(f"xpu:{device_id}: layer {layer} RoPE matches vLLM through position 1000000")

torch.manual_seed(9)
attention = torch.randn(1, 64, 512).bfloat16()


def reference_output(value: torch.Tensor, position: int, layer: int = 0) -> torch.Tensor:
    rotated, _ = apply_rotary(pager, layer, position, value, value[:, :1], inverse=True)
    grouped = rotated.reshape(8, -1)
    group_outputs = [
        projection(
            f"blk.{layer}.attn_output_a.weight", grouped[group : group + 1],
            row_start=group * 1024, row_count=1024,
        )
        for group in range(8)
    ]
    return projection(f"blk.{layer}.attn_output_b.weight", torch.cat(group_outputs, dim=1))


expected_output = reference_output(attention, 17)
for device_id in (0, 1):
    with torch.xpu.device(device_id):
        actual = attention_output(pager, 0, 17, attention.to(f"xpu:{device_id}"))
        delta = (actual.cpu().float() - expected_output.float()).abs()
        relative_rms = (
            delta.square().mean().sqrt() / expected_output.float().square().mean().sqrt()
        ).item()
        print(
            f"xpu:{device_id} grouped attention output: "
            f"max error {delta.max().item():.5f}, relative RMS {relative_rms:.5f}",
            flush=True,
        )
        assert relative_rms < 0.03

torch.manual_seed(10)
tokens = [torch.randn(1, 5120).bfloat16() for _ in range(3)]
history = []
expected_attention = []
sink = torch.from_numpy(pager.read_f32_tensor("blk.0.attn_sinks.weight"))
for position, token in enumerate(tokens):
    q_latent = norm(
        projection("blk.0.attn_q_a.weight", token), "blk.0.attn_q_a_norm.weight"
    )
    q = projection("blk.0.attn_q_b.weight", q_latent).reshape(1, 64, 512)
    kv = norm(projection("blk.0.attn_kv.weight", token), "blk.0.attn_kv_a_norm.weight")
    q, kv = apply_rotary(pager, 0, position, q, kv.unsqueeze(1))
    history.append(kv)
    values = torch.cat(history[-2:], dim=0)[:, 0].float()
    scores = q[0].float() @ values.T * (512**-0.5)
    probabilities = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)
    attended = (probabilities[:, :-1] @ values).bfloat16().unsqueeze(0)
    expected_attention.append(reference_output(attended, position))
for device_id in (0, 1):
    with torch.xpu.device(device_id):
        state = PagedAttention(pager, 0, f"xpu:{device_id}")
        state.cache = state.cache[:2]
        state.window = 2
        for position, (token, reference) in enumerate(zip(tokens, expected_attention)):
            actual = state.append(position, token.to(f"xpu:{device_id}"))
            delta = (actual.cpu().float() - reference.float()).abs()
            relative_rms = (
                delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
            ).item()
            print(
                f"xpu:{device_id} sliding attention token {position}: "
                f"max error {delta.max().item():.5f}, relative RMS {relative_rms:.5f}",
                flush=True,
            )
            assert relative_rms < 0.04

torch.manual_seed(12)
compressed = torch.randn(1, 1, 512).bfloat16()
history = []
expected_attention = []
sink = torch.from_numpy(pager.read_f32_tensor("blk.2.attn_sinks.weight"))
for position, token in enumerate(tokens):
    q_latent = norm(
        projection("blk.2.attn_q_a.weight", token), "blk.2.attn_q_a_norm.weight"
    )
    q = projection("blk.2.attn_q_b.weight", q_latent).reshape(1, 64, 512)
    kv = norm(projection("blk.2.attn_kv.weight", token), "blk.2.attn_kv_a_norm.weight")
    q, kv = apply_rotary(pager, 2, position, q, kv.unsqueeze(1))
    history.append(kv)
    selected_values = history[-2:] + ([compressed] if position >= 1 else [])
    values = torch.cat(selected_values, dim=0)[:, 0].float()
    scores = q[0].float() @ values.T * (512**-0.5)
    probabilities = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)
    attended = (probabilities[:, :-1] @ values).bfloat16().unsqueeze(0)
    expected_attention.append(reference_output(attended, position, layer=2))
for device_id in (0, 1):
    with torch.xpu.device(device_id):
        state = PagedAttention(pager, 2, f"xpu:{device_id}")
        state.cache = state.cache[:2]
        state.window = 2
        for position, (token, reference) in enumerate(zip(tokens, expected_attention)):
            kwargs = (
                {
                    "compressed": compressed.to(f"xpu:{device_id}"),
                    "selected": torch.tensor([0], dtype=torch.int64, device=f"xpu:{device_id}"),
                }
                if position >= 1 else {}
            )
            actual = state.append(position, token.to(f"xpu:{device_id}"), **kwargs)
            delta = (actual.cpu().float() - reference.float()).abs()
            relative_rms = (
                delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
            ).item()
            print(
                f"xpu:{device_id} compressed attention token {position}: "
                f"max error {delta.max().item():.5f}, relative RMS {relative_rms:.5f}",
                flush=True,
            )
            assert relative_rms < 0.04

for layer, ratio in ((2, 2), (20, 1)):
    tokens = [torch.randn(1, 5120).bfloat16() for _ in range(ratio)]
    raw = [
        projection(f"blk.{layer}.attn_compressor_kv.weight", token.float(), torch.float32)
        for token in tokens
    ]
    if ratio == 2:
        scores = [
            projection(f"blk.{layer}.attn_compressor_gate.weight", token.float(), torch.float32)
            for token in tokens
        ]
        pooled = (
            torch.stack([x.float() for x in raw])
            * torch.softmax(torch.stack([x.float() for x in scores]), dim=0)
        ).sum(dim=0)
    else:
        pooled = raw[0]
    latent = norm(pooled, f"blk.{layer}.attn_compressor_norm.weight")
    key = norm(
        projection(f"blk.{layer}.indexer.attn_k.weight", latent),
        f"blk.{layer}.indexer.k_norm.weight",
    )
    for device_id in (0, 1):
        with torch.xpu.device(device_id):
            state = CompressedKV(pager, layer)
            try:
                state.append(1, tokens[0].to(f"xpu:{device_id}"))
            except ValueError:
                pass
            else:
                raise AssertionError("Out-of-order compression was accepted")
            for position, token in enumerate(tokens):
                result = state.append(position, token.to(f"xpu:{device_id}"))
                if position + 1 < ratio:
                    assert result is None
            assert result is not None
            start, actual_latent, actual_key = result
            assert start == 0
            for name, actual, reference in (
                ("latent", actual_latent, latent.unsqueeze(1)),
                ("index key", actual_key, key.unsqueeze(1)),
            ):
                delta = (actual.cpu().float() - reference.float()).abs()
                relative_rms = (
                    delta.square().mean().sqrt() / reference.float().square().mean().sqrt()
                ).item()
                print(
                    f"xpu:{device_id} layer {layer} compressed {name}: "
                    f"max error {delta.max().item():.5f}, relative RMS {relative_rms:.5f}",
                    flush=True,
                )
                assert relative_rms < 0.02


def index_scores(
    layer: int, position: int, hidden: torch.Tensor,
    query_latent: torch.Tensor, keys: torch.Tensor,
) -> torch.Tensor:
    query = projection(
        f"blk.{layer}.indexer.attn_q_b.weight", query_latent
    ).reshape(1, 32, 128)
    weights = projection(f"blk.{layer}.indexer.proj.weight", hidden).float()
    query, _ = apply_rotary(pager, layer, position, query, query[:, :1])
    return (
        torch.relu(query[0].float() @ keys[:, 0].float().T)
        * weights.reshape(32, 1)
    ).sum(dim=0) / (32 * 128) ** 0.5


torch.manual_seed(11)
hidden = torch.randn(1, 5120).bfloat16()
query_latent = torch.randn(1, 1280).bfloat16()
for layer, count, position in ((2, 2048, 4095), (20, 16385, 16384)):
    keys = torch.randn(count, 1, 128).bfloat16()
    expected_scores = index_scores(layer, position, hidden, query_latent, keys)
    expected_ids = torch.topk(expected_scores, 512).indices
    for device_id in (0, 1):
        with torch.xpu.device(device_id):
            device = f"xpu:{device_id}"
            selected, blocks = select_compressed(
                pager, layer, position, hidden.to(device),
                query_latent.to(device), keys.to(device),
            )
            overlap = len(set(selected.cpu().tolist()) & set(expected_ids.tolist())) / 512
            print(f"xpu:{device_id} layer {layer} index top-k overlap {overlap:.4f}")
            assert overlap >= 0.96
            if layer == 20:
                assert blocks is not None and blocks.numel() == 2048
                assert 2048 in blocks.cpu().tolist()
                consumer_scores = index_scores(24, position, hidden, query_latent, keys)
                keep = torch.zeros(2049, dtype=torch.bool)
                keep[blocks.cpu()] = True
                consumer_scores.masked_fill_(~keep.repeat_interleave(8)[:count], -torch.inf)
                expected_consumer = torch.topk(consumer_scores, 512).indices
                selected, consumer_blocks = select_compressed(
                    pager, 24, position, hidden.to(device),
                    query_latent.to(device), keys.to(device), candidate_blocks=blocks,
                )
                assert consumer_blocks is None
                overlap = len(
                    set(selected.cpu().tolist()) & set(expected_consumer.tolist())
                ) / 512
                print(f"xpu:{device_id} layer 24 candidate top-k overlap {overlap:.4f}")
                assert overlap >= 0.96
