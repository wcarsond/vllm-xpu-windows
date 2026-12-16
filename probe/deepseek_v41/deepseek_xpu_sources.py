"""Single-sequence cross-layer compressed KV and index selection."""

import torch

from deepseek_gguf_attention import AttentionLayout
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import CompressedKV, select_compressed
from deepseek_xpu_block_cache import BlockCompressedCache


class SharedCompressed:
    def __init__(
        self,
        pager: BoundedGGUFReader,
        device: torch.device | str,
        *,
        max_positions: int,
        min_device_free_bytes: int = 512 * 1024**2,
        block_caches: dict[int, BlockCompressedCache] | None = None,
    ) -> None:
        device = torch.device(device)
        if (
            device.type != "xpu"
            or device.index is None
            or isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or max_positions <= 0
            or min_device_free_bytes < 0
        ):
            raise ValueError("Invalid compressed cache configuration")
        self.pager = pager
        self.device = device
        self.layout = AttentionLayout.from_reader(pager.reader)
        self.max_positions = max_positions
        self.min_device_free_bytes = min_device_free_bytes
        self.sources = {
            layer: CompressedKV(
                pager, layer, min_device_free_bytes=min_device_free_bytes
            )
            for layer in set(self.layout.kv_sources)
            if layer >= 0
        }
        if block_caches is not None and (
            set(block_caches) != set(self.sources)
            or any(
                cache.window_cache.blocks.device != device
                or cache.ratio != self.layout.ratios[layer]
                for layer, cache in block_caches.items()
            )
        ):
            raise ValueError("Compressed block caches do not match source layers")
        self.block_caches = block_caches
        self.rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in self.sources}
        self.keys: dict[int, list[torch.Tensor]] = {layer: [] for layer in self.sources}
        self.next_position = 0
        self.active = False

    def begin(self, position: int) -> None:
        if self.active or position != self.next_position or position >= self.max_positions:
            raise ValueError("Invalid compressed cache position")
        self.active = True
        self.last_layer = -1
        self.current_rows: dict[int, torch.Tensor] = {}
        self.current_keys: dict[int, torch.Tensor] = {}
        self.selections: dict[int, torch.Tensor] = {}
        self.candidates: torch.Tensor | None = None

    def resolve(
        self, layer: int, inputs: torch.Tensor, query_latent: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        layout = self.layout
        if (
            not self.active
            or layer <= self.last_layer
            or layer < 0
            or layer >= len(layout.ratios)
            or not layout.ratios[layer]
            or inputs.device != self.device
            or query_latent.device != self.device
        ):
            raise ValueError("Invalid compressed attention layer state")
        expected = next(
            (i for i in range(self.last_layer + 1, len(layout.ratios)) if layout.ratios[i]),
            None,
        )
        if layer != expected:
            raise ValueError("Compressed layers must be resolved in order")
        self.last_layer = layer
        position = self.next_position
        source = layout.kv_sources[layer]
        if source == layer:
            result = self.sources[source].append(position, inputs)
            if result is not None:
                _, row, key = result
                if self.block_caches is None:
                    self.rows[source].append(row)
                    self.keys[source].append(key)
                else:
                    self.block_caches[source].append(position, row, key)
            visible = (position + 1) // layout.ratios[layer]
            count = (
                len(self.rows[source])
                if self.block_caches is None else self.block_caches[source].count
            )
            if count != visible or (
                self.block_caches is None and len(self.keys[source]) != visible
            ):
                raise RuntimeError("Compressed cache source is out of sync")
            if visible:
                if self.block_caches is None:
                    size = sum(t.numel() * t.element_size() for t in self.rows[source])
                    size += sum(t.numel() * t.element_size() for t in self.keys[source])
                else:
                    cache = self.block_caches[source]
                    size = visible * (512 + cache.keys.shape[-1]) * inputs.element_size()
                with torch.xpu.device(self.device.index):
                    ensure_free = getattr(self.pager, "ensure_device_free", None)
                    if ensure_free is not None:
                        ensure_free(self.device.index, self.min_device_free_bytes + size)
                    else:
                        free, _ = torch.xpu.mem_get_info(self.device.index)
                        if free < self.min_device_free_bytes + size:
                            raise MemoryError("Insufficient XPU memory for compressed cache")
                    if self.block_caches is None:
                        self.current_rows[source] = torch.cat(self.rows[source], dim=0)
                        self.current_keys[source] = torch.cat(self.keys[source], dim=0)
                    else:
                        self.current_rows[source], self.current_keys[source] = cache.read()
        visible = (position + 1) // layout.ratios[layer]
        if not visible:
            return None, None
        if source not in self.current_rows:
            raise RuntimeError("Compressed KV source was not resolved for this token")
        index_source = layout.index_sources[layer]
        if index_source == layer:
            candidate_blocks = None
            if layout.candidate_source is not None and layer > layout.candidate_source:
                if self.candidates is None:
                    raise RuntimeError("Candidate source was not resolved for this token")
                candidate_blocks = self.candidates
            selected, blocks = select_compressed(
                self.pager, layer, position, inputs, query_latent,
                self.current_keys[source], candidate_blocks=candidate_blocks,
                min_device_free_bytes=self.min_device_free_bytes,
                trusted_candidates=True,
            )
            self.selections[layer] = selected
            if layer == layout.candidate_source:
                self.candidates = blocks
        if index_source not in self.selections:
            raise RuntimeError("Compressed index source was not resolved for this token")
        return self.current_rows[source], self.selections[index_source]

    def finish(self) -> None:
        if not self.active or any(self.layout.ratios[self.last_layer + 1 :]):
            raise ValueError("Not all compressed layers were resolved")
        self.active = False
        self.next_position += 1
