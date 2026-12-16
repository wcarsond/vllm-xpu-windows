"""Run full model tokens with bounded paging, reporting layer progress."""

import argparse
import time

import torch

import deepseek_xpu_model
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_model import PagedModel


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("tokens", nargs="*", type=int, default=[1234])
parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
args = parser.parse_args()
pager = BoundedGGUFReader(args.model)
tokens = args.tokens
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
original_layer = deepseek_xpu_model.decoder_layer
start = time.monotonic()


def report_layer(pager, layer, *args, **kwargs):
    output = original_layer(pager, layer, *args, **kwargs)
    if layer % 5 == 4:
        print(f"layer {layer + 1}: {time.monotonic() - start:.1f}s", flush=True)
    return output


deepseek_xpu_model.decoder_layer = report_layer
model = PagedModel(
    pager, max_positions=len(tokens),
    dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16,
)
for token in tokens:
    logits = model.forward(token).float().cpu()
    assert torch.isfinite(logits).all().item()
    logprobs = torch.log_softmax(logits[0], dim=0)
    values, ids = logprobs.topk(10)
    print(f"token {token}, elapsed {time.monotonic() - start:.1f}s", flush=True)
    print(f"top token IDs {ids.tolist()}; log probabilities {values.tolist()}", flush=True)
