"""Experimental, eager single-sequence DeepSeek V4.1 model."""

from functools import partial
from operator import index

import torch

from deepseek_gguf_hash import EngramHash
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_validate import validate_checkpoint
from deepseek_xpu_attention import PagedAttention
from deepseek_xpu_block_cache import RequestBlockCaches
from deepseek_xpu_decoder import decoder_layer
from deepseek_xpu_model_io import embed_token, output_hidden, output_logits
from deepseek_xpu_sources import SharedCompressed


class PagedModel:
    """One sequence only; discard the instance after any forward failure."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        device: torch.device | str = "xpu:0",
        *,
        max_positions: int,
        dtype: torch.dtype = torch.bfloat16,
        min_device_free_bytes: int = 512 * 1024**2,
        block_caches: RequestBlockCaches | None = None,
    ) -> None:
        device = torch.device(device)
        context = int(pager.reader.fields["deepseek41.context_length"].contents())
        if (
            device.type != "xpu"
            or device.index is None
            or dtype not in (torch.bfloat16, torch.float32)
            or isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or not 0 < max_positions <= context
            or min_device_free_bytes < 0
        ):
            raise ValueError("Invalid paged model configuration")
        validate_checkpoint(pager)
        self.pager = pager
        self.device = device
        self.max_positions = max_positions
        self.dtype = dtype
        self.min_device_free_bytes = min_device_free_bytes
        self.hash = EngramHash(pager.reader)
        self.sources = SharedCompressed(
            pager, device, max_positions=max_positions,
            min_device_free_bytes=min_device_free_bytes,
            block_caches=None if block_caches is None else block_caches.compressed,
        )
        if block_caches is not None and len(block_caches.windows) != len(self.sources.layout.ratios):
            raise ValueError("Block cache does not cover every attention layer")
        self.attention = [
            PagedAttention(
                pager, layer, device, dtype=dtype,
                min_device_free_bytes=min_device_free_bytes,
                block_cache=None if block_caches is None else block_caches.windows[layer],
            )
            for layer in range(len(self.sources.layout.ratios))
        ]
        self.history: list[int] = []
        self.position = 0
        self.valid = True

    @torch.inference_mode()
    def forward(self, token: int, *, project_logits: bool = True) -> torch.Tensor:
        if isinstance(token, bool):
            raise TypeError("Token ID must be an integer")
        token = index(token)
        if not self.valid:
            raise RuntimeError("The sequence failed and must be discarded")
        if self.position >= self.max_positions:
            raise ValueError("Sequence exceeds its configured position limit")
        vocab = self.pager.tensors["token_embd.weight"].data.shape[0]
        if token < 0 or token >= vocab:
            raise ValueError("Token ID is outside the vocabulary")
        try:
            engram_by_layer = {
                layer_id: self.hash.hash_token(token, self.history, layer_id)
                for layer_id in self.hash.layer_ids
            }
            prefetch_engram = getattr(self.pager, "prefetch_engram_rows", None)
            if prefetch_engram is not None and engram_by_layer:
                prefetch_engram([r for rows in engram_by_layer.values() for r in rows])
            with torch.xpu.device(self.device.index):
                residual = embed_token(self.pager, token, self.device, dtype=self.dtype)
                previous = None
                self.sources.begin(self.position)
                for layer, attention in enumerate(self.attention):
                    engram_rows = engram_by_layer.get(layer)
                    resolve = (
                        partial(self.sources.resolve, layer)
                        if self.sources.layout.ratios[layer] else None
                    )
                    residual, previous = decoder_layer(
                        self.pager, layer, self.position, residual, previous, attention,
                        engram_rows=engram_rows, resolve_compressed=resolve,
                    )
                self.sources.finish()
                if previous is None:
                    raise RuntimeError("No decoder layers produced a final mix")
                if project_logits:
                    output = output_logits(
                        self.pager, residual, previous,
                        min_device_free_bytes=self.min_device_free_bytes,
                    )
                else:
                    output = output_hidden(self.pager, residual, previous)
                self.history.append(token)
                self.history = self.history[-(self.hash.ngram_size - 1) :]
                self.position += 1
                return output
        except BaseException:
            self.valid = False
            raise
