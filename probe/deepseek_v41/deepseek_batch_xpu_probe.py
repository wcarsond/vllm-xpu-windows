"""Exercise interleaved request state using real weights and both XPUs."""

import argparse

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_attention import AttentionLayout
from deepseek_xpu_batch import PagedBatch
from deepseek_xpu_block_cache import PagedBlockPool
from deepseek_xpu_linear import paged_matvec


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--block-cache", action="store_true")
args = parser.parse_args()
pager = BoundedGGUFReader(args.model)
if torch.xpu.device_count() < 2:
    raise RuntimeError("Two XPU devices are required")
torch.set_num_threads(2)
pool = None
if args.block_cache:
    layout = AttentionLayout.from_reader(pager.reader)
    window = int(pager.reader.fields["deepseek41.attention.sliding_window"].contents())
    index_width = int(pager.reader.fields["deepseek41.attention.indexer.key_length"].contents())
    with torch.xpu.device(0):
        windows = [torch.empty(4, 2, 1, 512, device="xpu:0") for _ in layout.ratios]
        compressed_blocks = {
            source: (torch.empty(4, 2, 1, 512, device="xpu:0"),
                     torch.empty(4, 2, 1, index_width, device="xpu:0"))
            for source in set(layout.kv_sources) - {-1}
        }
    pool = PagedBlockPool(windows, compressed_blocks, layout.ratios, window)
batch = PagedBatch(pager, max_positions=3, max_requests=2, dtype=torch.float32, block_pool=pool)
batch.add_request("hello")
batch.add_request("math")
if pool is not None:
    batch.set_block_table("hello", [1])
    batch.set_block_table("math", [2, 3])
hidden = batch.forward(["hello", "math"], [1, 1], [19923, 20], [0, 0])
hidden = torch.cat((hidden, batch.forward(["math"], [1], [940], [1])), dim=0)
for row, expected_id, expected_logprob in zip(
    hidden, (201, 223, 223), (-1.17802, -0.55698, -0.53359)
):
    logits = paged_matvec(pager, "output.weight", row.unsqueeze(0), 512 * 1024**2)
    logprobs = torch.log_softmax(logits[0], dim=0).cpu()
    actual_id = logprobs.argmax().item()
    assert actual_id == expected_id
    assert abs(logprobs[actual_id].item() - expected_logprob) < 0.02
print("Interleaved FP32 requests match independent single-sequence runs", flush=True)
batch.remove_request("hello")
batch.remove_request("math")
