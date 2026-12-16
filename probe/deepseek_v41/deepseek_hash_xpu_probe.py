"""Compare metadata-derived Engram hashes with vLLM's XPU Triton kernel."""

import sys

import gguf
import torch

from deepseek_gguf_hash import EngramHash
from vllm.models.deepseek_v41.common.engram import _hash_ids_kernel


reader = gguf.GGUFReader(sys.argv[1], mode="r")
hasher = EngramHash(reader)
if torch.xpu.device_count() == 0:
    raise RuntimeError("No XPU devices available")

tokens = [3, 7, 9, 15, 21]
histories = [[], [3], [3, -1], [12, -1, 42], [-1, 42, 15]]
effective_tokens = [3, -1, 9, 15, 21]
expected = torch.tensor(
    [
        [
            hasher.hash_token(token, history, layer_id)
            for layer_id in hasher.layer_ids
        ]
        for token, history in zip(effective_tokens, histories)
    ],
    dtype=torch.int32,
)

for device_id in range(torch.xpu.device_count()):
    with torch.xpu.device(device_id):
        dev = f"xpu:{device_id}"
        x = torch.tensor(tokens, dtype=torch.int32, device=dev)
        dead = torch.tensor([False, True, False, False, False], device=dev)
        positions = torch.tensor([0, 1, 2, 7, 8], dtype=torch.int64, device=dev)
        starts = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
        history = torch.tensor([[-1, -1, -1], [42, 27, 12]], dtype=torch.int32, device=dev)
        history_dead = torch.tensor(
            [[False, False, False], [False, True, False]], device=dev
        )
        token_map = torch.tensor(hasher.token_map, dtype=torch.int32, device=dev)
        multipliers = torch.tensor(hasher.multipliers, dtype=torch.int64, device=dev)
        primes = torch.tensor(hasher.primes, dtype=torch.int64, device=dev)
        offsets = torch.tensor(hasher.offsets, dtype=torch.int64, device=dev)
        output = torch.empty(expected.shape, dtype=torch.int32, device=dev)
        _hash_ids_kernel[(1, len(hasher.layer_ids))](
            x, token_map, dead, positions, starts, multipliers, primes, offsets,
            history, history_dead, output, len(tokens), hasher.pad,
            input_stride=x.stride(0), mask_stride=dead.stride(0),
            position_stride=positions.stride(0), query_stride=starts.stride(0),
            num_query_rows=2, MAX_NGRAM=hasher.ngram_size, num_heads=hasher.heads,
            BLOCK_T=32, BLOCK_H=8, dead_id=-1, lookback_depth=3,
            lookback_row_stride=history.stride(0), lookback_col_stride=history.stride(1),
            lookback_mask_row_stride=history_dead.stride(0),
            lookback_mask_col_stride=history_dead.stride(1), num_warps=4,
        )
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        print(f"{dev}: both Engram layers' absolute hash rows match CPU", flush=True)
