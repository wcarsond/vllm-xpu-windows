"""Compare physical-block and ring-window attention on the real checkpoint."""

import sys

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import PagedAttention
from deepseek_xpu_block_cache import BlockWindowCache


pager = BoundedGGUFReader(sys.argv[1])
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
torch.manual_seed(47)
tokens = [torch.randn(1, 5120) for _ in range(3)]
compressed = torch.randn(1, 1, 512)
for device_id in (0, 1):
    with torch.xpu.device(device_id):
        device = torch.device(f"xpu:{device_id}")
        for dtype in (torch.bfloat16, torch.float32):
            for layer in (0, 2):
                ring = PagedAttention(pager, layer, device, dtype=dtype)
                blocks = torch.zeros(4, 2, 1, 512, device=device, dtype=dtype)
                cache = BlockWindowCache(blocks, window=ring.window)
                physical = PagedAttention(pager, layer, device, dtype=dtype, block_cache=cache)
                ring.cache = ring.cache[:2]
                ring.window = physical.window = cache.window = 2
                cache.set_block_table([3])
                for position, token in enumerate(tokens):
                    if position == 2:
                        cache.set_block_table([3, 1])
                    kwargs = (
                        {"compressed": compressed.to(device=device, dtype=dtype),
                         "selected": torch.tensor([0], dtype=torch.int64, device=device)}
                        if layer == 2 and position >= 1 else {}
                    )
                    actual = physical.append(position, token.to(device=device, dtype=dtype), **kwargs)
                    expected = ring.append(position, token.to(device=device, dtype=dtype), **kwargs)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                print(f"xpu:{device_id} {dtype} layer {layer}: physical blocks match ring", flush=True)
