"""Experimental request-isolated batching for the eager paged prototype."""

from operator import index
from typing import Sequence

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_block_cache import PagedBlockPool, RequestBlockCaches, RingWindowCache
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
        allow_rewind: bool = False,
        allow_prefix_reuse: bool = False,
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
        self.allow_rewind = allow_rewind
        self.allow_prefix_reuse = allow_prefix_reuse
        self._parked: tuple[
            PagedModel,
            RequestBlockCaches,
            tuple[int, ...],
            dict[int, tuple[torch.Tensor, torch.Tensor]],
        ] | None = None
        self._prefix_skip: dict[str, list] = {}

    def add_request(
        self,
        request_id: str,
        *,
        computed_tokens: int = 0,
        prompt_token_ids: Sequence[int] | None = None,
    ) -> None:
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

        if (
            self.allow_prefix_reuse
            and self._parked is not None
            and prompt_token_ids is not None
            and len(prompt_token_ids) >= 4
            and not self.requests
        ):
            p_model, p_caches, p_toks, p_comp = self._parked
            self._parked = None
            max_match = min(len(prompt_token_ids) - 1, len(p_toks))
            lcp = 0
            while lcp < max_match and index(prompt_token_ids[lcp]) == p_toks[lcp]:
                lcp += 1
            lcp &= ~1  # even boundary keeps ratio=2 CompressedKV pending=None
            win0 = p_caches.windows[0] if p_caches.windows else None
            margin = (win0.ring_cap - win0.window) if isinstance(win0, RingWindowCache) else -1
            if p_model.valid and lcp >= 4 and (p_model.position - lcp) <= margin:
                p_model.rewind(lcp)
                p_caches.reset_tables()
                self.requests[request_id] = p_model
                self.block_caches[request_id] = p_caches
                self._prefix_skip[request_id] = [0, lcp, p_comp]
                return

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
        self._prefix_skip.pop(request_id, None)
        model = self.requests.pop(request_id, None)
        caches = self.block_caches.pop(request_id, None)
        if (
            self.allow_prefix_reuse
            and not self.requests
            and model is not None
            and caches is not None
            and model.valid
            and model.position >= 4
            and caches.windows
            and isinstance(caches.windows[0], RingWindowCache)
        ):
            all_toks = tuple(getattr(model, "all_tokens", ()))
            if len(all_toks) == model.position:
                saved_comp = {
                    src: tuple(t.detach().cpu() for t in c_cache.read())
                    for src, c_cache in caches.compressed.items()
                    if c_cache.count > 0
                }
                self._parked = (model, caches, all_toks, saved_comp)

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
            skip_state = self._prefix_skip.get(request_id)
            first_pos = positions[offset]
            if (
                skip_state is None
                and self.allow_rewind
                and not isinstance(first_pos, bool)
                and 0 <= index(first_pos) < model.position
            ):
                model.rewind(index(first_pos))
            base_pos = skip_state[0] if skip_state is not None else model.position
            if base_pos + count > model.max_positions:
                raise ValueError("Sequence exceeds its configured position limit")
            if request_id in self.block_caches:
                self.block_caches[request_id].windows[0]._slot(base_pos + count - 1)
            for i in range(count):
                token, position = token_ids[offset + i], positions[offset + i]
                if isinstance(token, bool) or isinstance(position, bool):
                    raise TypeError("Token IDs and positions must be integers")
                if index(position) != base_pos + i:
                    raise ValueError(
                        f"Requests must advance in order: {request_id} expected "
                        f"position {base_pos + i}, "
                        f"received {index(position)}"
                    )
                if not 0 <= index(token) < vocab:
                    raise ValueError("Token ID is outside the vocabulary")
            offset += count
        results = []
        offset = 0
        try:
            use_multi = (
                self.dtype == torch.bfloat16
                and getattr(self.pager, "expert_backend", "auto") == "triton"
                and getattr(self.pager, "shard_tier", None) is not None
            )
            for request_id, count in zip(request_ids, counts):
                model = self.requests[request_id]
                req_toks = [index(t) for t in token_ids[offset : offset + count]]
                offset += count
                skip_state = self._prefix_skip.get(request_id)
                if skip_state is not None:
                    cur_pos, target_lcp, saved_comp = skip_state
                    skip_n = min(count, target_lcp - cur_pos)
                    cur_pos += skip_n
                    skip_state[0] = cur_pos
                    if cur_pos == target_lcp:
                        del self._prefix_skip[request_id]
                        caches = self.block_caches[request_id]
                        ctx = (
                            torch.xpu.device(self.device.index)
                            if self.device.type == "xpu"
                            else torch.device("cpu")
                        )
                        with ctx:
                            for src, c_cache in caches.compressed.items():
                                vis = target_lcp // c_cache.ratio
                                if vis > 0 and src in saved_comp:
                                    r_cpu, k_cpu = saved_comp[src]
                                    c_cache.restore_prefix(r_cpu[:vis], k_cpu[:vis])
                    if "output_norm.weight" in self.pager.tensors:
                        h_dim = int(self.pager.tensors["output_norm.weight"].data.shape[0])
                    else:
                        h_dim = int(self.pager.tensors["token_embd.weight"].data.shape[1])
                    ctx = (
                        torch.xpu.device(self.device.index)
                        if self.device.type == "xpu"
                        else torch.device("cpu")
                    )
                    with ctx:
                        results.append(torch.zeros((skip_n, h_dim), dtype=self.dtype, device=self.device))
                    if skip_n == count:
                        continue
                    req_toks = req_toks[skip_n:]
                    count = len(req_toks)
                if use_multi and count >= 2 and hasattr(model, "forward_multi"):
                    for c_start in range(0, count, 8192):
                        chunk = req_toks[c_start : c_start + 8192]
                        if len(chunk) >= 2:
                            results.append(model.forward_multi(chunk, project_logits=False))
                        else:
                            results.append(model.forward(chunk[0], project_logits=False))
                else:
                    for tok in req_toks:
                        results.append(model.forward(tok, project_logits=False))
            if len(results) == 1:
                return results[0]
            return torch.cat(results, dim=0)
        except BaseException:
            # A failed batch may have advanced earlier requests without producing output.
            self._parked = None
            for request_id in request_ids:
                self._prefix_skip.pop(request_id, None)
                self.requests.pop(request_id, None)
                self.block_caches.pop(request_id, None)
            raise
