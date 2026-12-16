"""Fail-closed metadata validation for the experimental paged V4.1 model."""

import math

import gguf
import numpy as np

from deepseek_gguf_attention import AttentionLayout
from deepseek_gguf_hash import EngramHash
from deepseek_gguf_routes import build_routes


Q4 = gguf.GGMLQuantizationType.Q4_K
Q6 = gguf.GGMLQuantizationType.Q6_K
F32 = gguf.GGMLQuantizationType.F32


def validate_tensor(tensors, name, shape, types):
    if name not in tensors:
        raise ValueError(f"Missing checkpoint tensor: {name}")
    tensor = tensors[name]
    if tensor.tensor_type not in types or tuple(tensor.shape) != shape:
        raise ValueError(f"Unsupported checkpoint tensor dimensions or type: {name}")
    block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    if not shape or shape[0] % block:
        raise ValueError(f"Invalid checkpoint tensor row width: {name}")
    expected = (*reversed(shape[1:]), shape[0] // block * size)
    if tensor.tensor_type == F32:
        expected = tuple(reversed(shape))
    data = tensor.data
    expected_dtype = np.float32 if tensor.tensor_type == F32 else np.uint8
    if data.shape != expected or data.dtype != expected_dtype or not data.flags.c_contiguous:
        raise ValueError(f"Invalid checkpoint tensor storage layout: {name}")


def validate_checkpoint(pager):
    fields = pager.reader.fields

    def field(name):
        key = "deepseek41." + name
        if key not in fields:
            raise ValueError(f"Missing checkpoint metadata: {key}")
        return fields[key].contents()

    if "general.architecture" not in fields or fields["general.architecture"].contents() != "deepseek41":
        raise ValueError("Expected a DeepSeek V4.1 GGUF checkpoint")
    for name, expected in (
        ("hyper_connection.count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 512),
        ("attention.value_length", 512),
        ("expert_used_count", 6),
        ("expert_shared_count", 1),
        ("expert_gating_func", 4),
        ("expert_weights_norm", True),
        ("expert_weights_scale", 1.5),
    ):
        if field(name) != expected:
            raise ValueError(f"Unsupported checkpoint metadata: deepseek41.{name}")
    layout = AttentionLayout.from_reader(pager.reader)
    engram = EngramHash(pager.reader)
    layers = len(layout.ratios)
    for name in ("swiglu_clamp_exp", "swiglu_clamp_shexp"):
        limits = field(name)
        if len(limits) < layers or any(value != 10.0 for value in limits[:layers]):
            raise ValueError(f"Unsupported checkpoint metadata: deepseek41.{name}")
    if any(layer < 0 or layer >= layers for layer in engram.layer_ids):
        raise ValueError("Engram layer is outside the checkpoint")
    hidden = int(field("embedding_length"))
    heads = int(field("attention.head_count"))
    q_rank = int(field("attention.q_lora_rank"))
    groups = int(field("attention.output_group_count"))
    output_rank = int(field("attention.output_lora_rank"))
    experts = int(field("expert_count"))
    expert_width = int(field("expert_feed_forward_length"))
    index_heads = int(field("attention.indexer.head_count"))
    index_width = int(field("attention.indexer.key_length"))
    if (
        min(hidden, heads, q_rank, groups, output_rank, experts, expert_width,
            index_heads, index_width) <= 0
        or heads % groups
        or experts < 6
    ):
        raise ValueError("Invalid checkpoint dimensions")
    for name in ("attention.layer_norm_rms_epsilon", "hyper_connection.epsilon"):
        value = float(field(name))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid checkpoint metadata: deepseek41.{name}")
    if int(field("hyper_connection.sinkhorn_iterations")) <= 0:
        raise ValueError("Invalid mHC iteration count")

    build_routes(pager.tensors, layers)
    tensors = pager.tensors
    checked = set()

    def check(name, shape, *types):
        validate_tensor(tensors, name, shape, types)
        checked.add(name)

    if "token_embd.weight" not in tensors or len(tensors["token_embd.weight"].shape) != 2:
        raise ValueError("Missing or invalid token embedding")
    vocab = int(tensors["token_embd.weight"].shape[1])
    if vocab <= 0:
        raise ValueError("Invalid vocabulary size")
    if len(engram.token_map) != vocab:
        raise ValueError("Engram token map does not match vocabulary size")
    check("token_embd.weight", (hidden, vocab), Q4)
    check("output.weight", (hidden, vocab), Q4, Q6)
    check("output_norm.weight", (hidden,), F32)
    if "per_layer_token_embd.weight" not in tensors or len(tensors["per_layer_token_embd.weight"].shape) != 2:
        raise ValueError("Missing or invalid Engram table")
    engram_width, engram_rows = map(int, tensors["per_layer_token_embd.weight"].shape)
    if engram_width <= 0 or engram_rows <= 0:
        raise ValueError("Invalid Engram table dimensions")
    check("per_layer_token_embd.weight", (engram_width, engram_rows), Q4)

    for layer in range(layers):
        p = f"blk.{layer}."
        for suffix, shape in (
            ("attn_norm.weight", (hidden,)),
            ("ffn_norm.weight", (hidden,)),
            ("attn_q_a_norm.weight", (q_rank,)),
            ("attn_kv_a_norm.weight", (512,)),
            ("attn_sinks.weight", (heads,)),
            ("ffn_gate_inp.weight", (hidden, experts)),
            ("exp_probs_b.bias", (experts,)),
        ):
            check(p + suffix, shape, F32)
        if p + "exp_probs_b_vl.bias" in tensors:
            check(p + "exp_probs_b_vl.bias", (experts,), F32)
        for suffix, shape in (
            ("attn_q_a.weight", (hidden, q_rank)),
            ("attn_q_b.weight", (q_rank, heads * 512)),
            ("attn_kv.weight", (hidden, 512)),
            ("attn_output_a.weight", (heads // groups * 512, groups * output_rank)),
            ("attn_output_b.weight", (groups * output_rank, hidden)),
            ("ffn_gate_shexp.weight", (hidden, expert_width)),
            ("ffn_up_shexp.weight", (hidden, expert_width)),
            ("ffn_down_shexp.weight", (expert_width, hidden)),
            ("ffn_gate_exps.weight", (hidden, expert_width, experts)),
            ("ffn_up_exps.weight", (hidden, expert_width, experts)),
            ("ffn_down_exps.weight", (expert_width, hidden, experts)),
        ):
            check(p + suffix, shape, Q4, Q6)
        for branch in ("attn", "ffn"):
            check(p + f"hc_{branch}_fn.weight", (hidden * 4, 24), Q4)
            check(p + f"hc_{branch}_base.weight", (24,), F32)
            check(p + f"hc_{branch}_scale.weight", (3,), F32)
        if layer in engram.layer_ids:
            check(p + "engram_kv.weight", (engram_width * engram.columns, hidden * 5), Q4, Q6)
            check(p + "engram_gate.weight", (hidden, 4), F32)
        if layout.kv_sources[layer] == layer:
            check(p + "attn_compressor_kv.weight", (hidden, 512), Q4, Q6)
            check(p + "attn_compressor_norm.weight", (512,), F32)
            check(p + "indexer.attn_k.weight", (512, index_width), Q4, Q6)
            check(p + "indexer.k_norm.weight", (index_width,), F32)
            if layout.ratios[layer] == 2:
                check(p + "attn_compressor_gate.weight", (hidden, 512), Q4, Q6)
        if layout.index_sources[layer] == layer:
            check(p + "indexer.attn_q_b.weight", (q_rank, index_heads * index_width), Q4, Q6)
            check(p + "indexer.proj.weight", (hidden, index_heads), Q4, Q6)
    unused = tensors.keys() - checked
    if unused:
        raise ValueError(f"Unsupported checkpoint tensors: {sorted(unused)}")
