"""Window-cache access through externally allocated physical token blocks."""

from operator import index
from typing import Sequence

import torch


class BlockWindowCache:
    """A single request's stable block table over a shared cache tensor."""

    def __init__(self, blocks: torch.Tensor, window: int):
        if (
            blocks.ndim != 4
            or blocks.shape[0] < 2
            or blocks.shape[1] <= 0
            or blocks.shape[2:] != (1, 512)
            or blocks.dtype not in (torch.bfloat16, torch.float32)
            or isinstance(window, bool)
            or not isinstance(window, int)
            or window <= 0
        ):
            raise ValueError("Invalid block-window cache")
        self.blocks = blocks
        self.window = window
        self.table: tuple[int, ...] = ()
        self._flat_positions: torch.Tensor | None = None

    def set_block_table(self, block_ids: Sequence[int]) -> None:
        converted = []
        for block in block_ids:
            if isinstance(block, bool):
                raise TypeError("Block IDs must be integers")
            block = index(block)
            if block <= 0 or block >= self.blocks.shape[0]:
                raise ValueError("Invalid physical block ID")
            converted.append(block)
        table = tuple(converted)
        if len(set(table)) != len(table) or table[: len(self.table)] != self.table:
            raise ValueError("Block table cannot duplicate or remap live blocks")
        if table != self.table:
            self.table = table
            if table:
                block_size = self.blocks.shape[1]
                dev = self.blocks.device
                ctx = torch.xpu.device(dev.index) if dev.type == "xpu" else torch.device("cpu")
                with ctx:
                    base = (
                        torch.tensor(table, dtype=torch.int64, device=dev).unsqueeze(1)
                        * block_size
                    )
                    offs = torch.arange(block_size, dtype=torch.int64, device=dev).unsqueeze(0)
                    self._flat_positions = (base + offs).reshape(-1)
            else:
                self._flat_positions = None

    def _slot(self, position: int) -> tuple[int, int]:
        if isinstance(position, bool):
            raise TypeError("Position must be an integer")
        position = index(position)
        block, offset = divmod(position, self.blocks.shape[1])
        if position < 0 or block >= len(self.table):
            raise ValueError("Position is not backed by a physical block")
        return self.table[block], offset

    def history(self, position: int, current: torch.Tensor) -> torch.Tensor:
        self._slot(position)
        if (
            current.shape != (1, 1, 512)
            or current.device != self.blocks.device
            or current.dtype != self.blocks.dtype
        ):
            raise ValueError("Invalid current attention row")
        position = index(position)
        start = max(0, position - self.window + 1)
        if start >= position:
            return current
        assert self._flat_positions is not None
        flat_idx = self._flat_positions[start:position]
        past = self.blocks.flatten(0, 1).index_select(0, flat_idx)
        return torch.cat((past, current), dim=0)

    def commit(self, position: int, row: torch.Tensor) -> None:
        block, offset = self._slot(position)
        if (
            row.shape != (1, 1, 512)
            or row.device != self.blocks.device
            or row.dtype != self.blocks.dtype
        ):
            raise ValueError("Invalid attention cache row")
        self.blocks[block, offset].copy_(row[0])


class BlockCompressedCache:
    """Compressed rows anchored at the last token of each compression group."""

    def __init__(self, blocks: torch.Tensor, keys: torch.Tensor, ratio: int):
        if (
            ratio not in (1, 2)
            or isinstance(ratio, bool)
            or keys.ndim != 4
            or blocks.ndim != 4
            or keys.shape[:3] != blocks.shape[:3]
            or keys.shape[-1] <= 0
            or keys.device != blocks.device
            or keys.dtype != blocks.dtype
        ):
            raise ValueError("Invalid compressed block cache")
        self.window_cache = BlockWindowCache(blocks, window=1)
        self.keys = keys
        self.ratio = ratio
        self.count = 0

    def set_block_table(self, block_ids: Sequence[int]) -> None:
        self.window_cache.set_block_table(block_ids)

    def append(self, position: int, row: torch.Tensor, key: torch.Tensor) -> None:
        expected = (self.count + 1) * self.ratio - 1
        if position != expected:
            raise ValueError("Compressed rows must be appended in order")
        block, offset = self.window_cache._slot(position)
        if (
            row.shape != (1, 1, 512)
            or key.shape != (1, 1, self.keys.shape[-1])
            or row.device != self.keys.device
            or key.device != self.keys.device
            or row.dtype != self.keys.dtype
            or key.dtype != self.keys.dtype
        ):
            raise ValueError("Invalid compressed cache row")
        self.window_cache.blocks[block, offset].copy_(row[0])
        self.keys[block, offset].copy_(key[0])
        self.count += 1

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.count <= 0:
            raise ValueError("No compressed rows are visible")
        last_pos = self.count * self.ratio - 1
        self.window_cache._slot(last_pos)
        assert self.window_cache._flat_positions is not None
        flat_idx = self.window_cache._flat_positions[
            self.ratio - 1 : self.count * self.ratio : self.ratio
        ]
        return (
            self.window_cache.blocks.flatten(0, 1).index_select(0, flat_idx),
            self.keys.flatten(0, 1).index_select(0, flat_idx),
        )


class RequestBlockCaches:
    def __init__(
        self,
        windows: list[BlockWindowCache],
        compressed: dict[int, BlockCompressedCache],
    ):
        self.windows = windows
        self.compressed = compressed
        self.table: tuple[int, ...] = ()

    def set_block_table(self, block_ids: Sequence[int]) -> None:
        # All caches share the same physical capacity and block geometry.
        self.windows[0].set_block_table(block_ids)
        table = self.windows[0].table
        for cache in self.windows[1:]:
            cache.set_block_table(table)
        for cache in self.compressed.values():
            cache.set_block_table(table)
        self.table = table


class PagedBlockPool:
    """Borrow externally allocated per-layer blocks; allocation stays with the caller."""

    def __init__(
        self,
        window_blocks: Sequence[torch.Tensor],
        compressed_blocks: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ratios: Sequence[int],
        window: int,
    ):
        if not window_blocks or len(window_blocks) != len(ratios):
            raise ValueError("Block pool must cover every attention layer")
        first = window_blocks[0]
        if first.ndim != 4:
            raise ValueError("Invalid attention block pool")
        expected = (first.shape[0], first.shape[1], 1, 512)
        if any(
            tensor.shape != expected or tensor.device != first.device or tensor.dtype != first.dtype
            for tensor in window_blocks
        ):
            raise ValueError("Window block tensors must have matching layouts")
        for layer, (rows, keys) in compressed_blocks.items():
            if layer < 0 or layer >= len(ratios) or ratios[layer] not in (1, 2):
                raise ValueError("Invalid compressed block source")
            if (
                rows.shape != expected
                or keys.ndim != 4
                or keys.shape[:3] != expected[:3]
                or rows.device != first.device
                or keys.device != first.device
                or rows.dtype != first.dtype
                or keys.dtype != first.dtype
            ):
                raise ValueError("Compressed block tensors must match window blocks")
        self.window_blocks = tuple(window_blocks)
        self.compressed_blocks = dict(compressed_blocks)
        self.ratios = tuple(ratios)
        self.window = window

    def new_request(self) -> RequestBlockCaches:
        return RequestBlockCaches(
            [BlockWindowCache(blocks, self.window) for blocks in self.window_blocks],
            {
                layer: BlockCompressedCache(rows, keys, self.ratios[layer])
                for layer, (rows, keys) in self.compressed_blocks.items()
            },
        )
