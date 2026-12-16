"""Verify cross-layer compressed-cache sharing against explicit source calls."""

import argparse

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_attention import AttentionLayout
from deepseek_xpu_attention import CompressedKV, select_compressed
from deepseek_xpu_block_cache import BlockCompressedCache
from deepseek_xpu_sources import SharedCompressed


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
parser.add_argument("--block-cache", action="store_true")
args = parser.parse_args()
dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
positions = 4 if args.block_cache else 3 if args.dtype == "fp32" else 2
pager = BoundedGGUFReader(args.model)
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.manual_seed(29)

for device_id in (0, 1):
    with torch.xpu.device(device_id):
        device = torch.device(f"xpu:{device_id}")
        caches = None
        if args.block_cache:
            layout = AttentionLayout.from_reader(pager.reader)
            index_width = int(pager.reader.fields["deepseek41.attention.indexer.key_length"].contents())
            caches = {}
            for source in set(layout.kv_sources) - {-1}:
                blocks = torch.zeros(4, 2, 1, 512, dtype=dtype, device=device)
                keys = torch.zeros(4, 2, 1, index_width, dtype=dtype, device=device)
                cache = BlockCompressedCache(blocks, keys, layout.ratios[source])
                cache.set_block_table([3, 1])
                caches[source] = cache
        shared = SharedCompressed(pager, device, max_positions=positions, block_caches=caches)
        layout = shared.layout
        references = {source: CompressedKV(pager, source) for source in shared.sources}
        rows = {source: [] for source in shared.sources}
        keys = {source: [] for source in shared.sources}
        for position in range(positions):
            shared.begin(position)
            selections = {}
            candidates = None
            for layer, ratio in enumerate(layout.ratios):
                if not ratio:
                    continue
                hidden = torch.randn(1, 5120, device=device).to(dtype)
                latent = torch.randn(1, 1280, device=device).to(dtype)
                source = layout.kv_sources[layer]
                if source == layer:
                    result = references[source].append(position, hidden)
                    if result is not None:
                        _, row, key = result
                        rows[source].append(row)
                        keys[source].append(key)
                expected_rows = expected_selection = None
                if (position + 1) // ratio:
                    expected_rows = torch.cat(rows[source], dim=0)
                    index_source = layout.index_sources[layer]
                    if index_source == layer:
                        candidate_input = (
                            candidates
                            if layout.candidate_source is not None
                            and layer > layout.candidate_source
                            else None
                        )
                        chosen, blocks = select_compressed(
                            pager, layer, position, hidden, latent,
                            torch.cat(keys[source], dim=0),
                            candidate_blocks=candidate_input,
                        )
                        selections[layer] = chosen
                        if layer == layout.candidate_source:
                            candidates = blocks
                    expected_selection = selections[index_source]
                actual_rows, actual_selection = shared.resolve(layer, hidden, latent)
                if expected_rows is None:
                    assert actual_rows is None and actual_selection is None
                else:
                    torch.testing.assert_close(actual_rows, expected_rows)
                    torch.testing.assert_close(actual_selection, expected_selection)
            shared.finish()
        try:
            shared.begin(positions)
        except ValueError:
            pass
        else:
            raise AssertionError("Cache allowed a token beyond max_positions")
        print(f"xpu:{device_id} {args.dtype} shared source caches: {positions} positions match explicit calls", flush=True)
