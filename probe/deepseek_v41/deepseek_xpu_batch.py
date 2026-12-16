"""Experimental request-isolated batching for the eager paged prototype."""

from operator import index
from typing import Sequence

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_block_cache import PagedBlockPool, RequestBlockCaches
from deepseek_xpu_model import PagedModel


class PagedBatch:
    """Keep independent in-order caches; this is not a vLLM KV-cache backend."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        *,
        max_positions: int,
        max_requests: int,
        device: torch.device | str = "xpu:0",
        dtype: torch.dtype = torch.bfloat16,
        min_device_free_bytes: int = 512 * 1024**2,
        block_pool: PagedBlockPool | None = None,
    ) -> None:
        if (
            isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or max_positions <= 0
            or isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests <= 0
        ):
            raise ValueError("Invalid request or position limit")
        self.pager = pager
        self.max_positions = max_positions
        self.max_requests = max_requests
        self.device = torch.device(device)
        self.dtype = dtype
        self.min_device_free_bytes = min_device_free_bytes
        self.requests: dict[str, PagedModel] = {}
        self.block_pool = block_pool
        self.block_caches: dict[str, RequestBlockCaches] = {}

    def add_request(self, request_id: str, *, computed_tokens: int = 0) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Request ID must be a nonempty string")
        if isinstance(computed_tokens, bool):
            raise TypeError("Computed token count must be an integer")
        if index(computed_tokens) != 0:
            raise ValueError("Cached prefixes require replay from position zero")
        if request_id in self.requests:
            raise ValueError("Request already exists")
        if len(self.requests) >= self.max_requests:
            raise ValueError("Request limit exceeded")
        caches = None if self.block_pool is None else self.block_pool.new_request()
        model = PagedModel(
            self.pager, self.device, max_positions=self.max_positions, dtype=self.dtype,
            min_device_free_bytes=self.min_device_free_bytes,
            block_caches=caches,
        )
        self.requests[request_id] = model
        if caches is not None:
            self.block_caches[request_id] = caches

    def set_block_table(self, request_id: str, block_ids: Sequence[int]) -> None:
        if request_id not in self.block_caches:
            raise ValueError("Request does not have externally allocated blocks")
        proposed = set(block_ids)
        if any(
            proposed.intersection(cache.table)
            for other_id, cache in self.block_caches.items()
            if other_id != request_id
        ):
            raise ValueError("Block table overlaps another active request")
        self.block_caches[request_id].set_block_table(block_ids)

    def remove_request(self, request_id: str) -> None:
        self.requests.pop(request_id, None)
        self.block_caches.pop(request_id, None)

    @torch.inference_mode()
    def forward(
        self,
        request_ids: Sequence[str],
        token_counts: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
    ) -> torch.Tensor:
        if (
            not request_ids
            or len(request_ids) != len(token_counts)
            or len(set(request_ids)) != len(request_ids)
            or len(token_ids) != len(positions)
        ):
            raise ValueError("Invalid batch layout")
        counts = []
        total = 0
        for request_id, raw_count in zip(request_ids, token_counts):
            if request_id not in self.requests:
                raise ValueError(f"Unknown request: {request_id}")
            if isinstance(raw_count, bool):
                raise TypeError("Token counts must be integers")
            count = index(raw_count)
            if count <= 0:
                raise ValueError("Each scheduled request must contain tokens")
            counts.append(count)
            total += count
        if total != len(token_ids):
            raise ValueError("Token counts do not match the batch length")
        vocab = self.pager.tensors["token_embd.weight"].data.shape[0]
        offset = 0
        for request_id, count in zip(request_ids, counts):
            model = self.requests[request_id]
            if not model.valid:
                raise RuntimeError(f"Request {request_id} must be replayed")
            if model.position + count > model.max_positions:
                raise ValueError("Sequence exceeds its configured position limit")
            if request_id in self.block_caches:
                self.block_caches[request_id].windows[0]._slot(model.position + count - 1)
            for i in range(count):
                token, position = token_ids[offset + i], positions[offset + i]
                if isinstance(token, bool) or isinstance(position, bool):
                    raise TypeError("Token IDs and positions must be integers")
                if index(position) != model.position + i:
                    raise ValueError(
                        f"Requests must advance in order: {request_id} expected "
                        f"position {model.position + i}, "
                        f"received {index(position)}"
                    )
                if not 0 <= index(token) < vocab:
                    raise ValueError("Token ID is outside the vocabulary")
            offset += count
        results = []
        offset = 0
        try:
            for request_id, count in zip(request_ids, counts):
                model = self.requests[request_id]
                for token in token_ids[offset : offset + count]:
                    results.append(model.forward(index(token), project_logits=False))
                offset += count
            if len(results) == 1:
                return results[0]
            return torch.cat(results, dim=0)
        except BaseException:
            # A failed batch may have advanced earlier requests without producing output.
            for request_id in request_ids:
                self.remove_request(request_id)
            raise
