"""DeepSeek V4.1 GGUF-to-checkpoint tensor routes for the XPU prototype."""

import re
from dataclasses import dataclass
from typing import Iterable, Literal


RouteKind = Literal["tensor", "expert_stack", "engram_table", "engram_gate"]


@dataclass(frozen=True)
class TensorRoute:
    target: str
    kind: RouteKind = "tensor"


_ROOT = {
    "token_embd.weight": TensorRoute("embed.weight"),
    "output_norm.weight": TensorRoute("norm.weight"),
    "output.weight": TensorRoute("head.weight"),
    "per_layer_token_embd.weight": TensorRoute("engram_tables", "engram_table"),
}
_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "attn_sinks.weight": "attn.attn_sink",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "engram_kv.weight": "engram.wkv.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    **{
        f"hc_{branch}_{part}.weight": f"hc_{branch}_{part}"
        for branch in ("attn", "ffn")
        for part in ("fn", "base", "scale")
    },
}
_EXPERT = {
    "ffn_gate_exps.weight": "ffn.experts.*.w1.weight",
    "ffn_down_exps.weight": "ffn.experts.*.w2.weight",
    "ffn_up_exps.weight": "ffn.experts.*.w3.weight",
}


def build_routes(names: Iterable[str], num_layers: int) -> dict[str, TensorRoute]:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    routes = {}
    for name in names:
        if name in routes:
            raise ValueError(f"Duplicate tensor: {name}")
        if name in _ROOT:
            routes[name] = _ROOT[name]
            continue
        match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
        if match is None or int(match[1]) >= num_layers:
            raise ValueError(f"Unrecognized DeepSeek tensor: {name}")
        layer, suffix = int(match[1]), match[2]
        prefix = f"layers.{layer}."
        if suffix in _LAYER:
            routes[name] = TensorRoute(prefix + _LAYER[suffix])
        elif suffix in _EXPERT:
            routes[name] = TensorRoute(prefix + _EXPERT[suffix], "expert_stack")
        elif suffix == "engram_gate.weight":
            routes[name] = TensorRoute(prefix + "engram.combined_gate", "engram_gate")
        else:
            raise ValueError(f"Unrecognized DeepSeek tensor: {name}")
    return routes
