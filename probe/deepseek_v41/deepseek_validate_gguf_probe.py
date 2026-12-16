"""Check the real checkpoint and reject altered metadata without loading weights."""

import sys
from types import SimpleNamespace

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_validate import validate_checkpoint


pager = BoundedGGUFReader(sys.argv[1])
validate_checkpoint(pager)
for kind in ("missing", "extra", "clamp"):
    tensors = dict(pager.tensors)
    fields = dict(pager.reader.fields)
    if kind == "missing":
        del tensors["blk.13.ffn_down_exps.weight"]
    elif kind == "extra":
        tensors["blk.0.engram_kv.weight"] = tensors["blk.1.engram_kv.weight"]
    else:
        fields["deepseek41.swiglu_clamp_exp"] = SimpleNamespace(contents=lambda: [9.0] * 40)
    candidate = SimpleNamespace(
        tensors=tensors,
        reader=SimpleNamespace(fields=fields, tensors=pager.reader.tensors),
    )
    try:
        validate_checkpoint(candidate)
    except ValueError as exc:
        print(f"Rejected {kind}: {exc}", flush=True)
    else:
        raise AssertionError(f"Accepted invalid checkpoint: {kind}")
print("Checkpoint preflight passed without materializing weight tensors", flush=True)
