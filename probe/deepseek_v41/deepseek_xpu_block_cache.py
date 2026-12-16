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
        self._contig_base: int | None = None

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
        common = min(len(table), len(self.table))
        if len(set(table)) != len(table) or table[:common] != self.table[:common]:
            raise ValueError("Block table cannot duplicate or remap live blocks")
        if table != self.table:
            self.table = table
            if table:
                block_size = self.blocks.shape[1]
                if table == tuple(range(table[0], table[0] + len(table))):
                    self._contig_base = table[0] * block_size
                else:
                    self._contig_base = None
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
                self._contig_base = None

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


class RingWindowCache:
    """O(window) ring-buffer cache with speculative rewind margin (zero full-seq KV blocks)."""

    def __init__(
        self,
        window: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        num_physical_blocks: int,
        block_size: int,
        ring_idx: torch.Tensor,
    ):
        if (
            isinstance(window, bool)
            or not isinstance(window, int)
            or window <= 0
            or dtype not in (torch.bfloat16, torch.float32)
            or num_physical_blocks < 2
            or block_size <= 0
        ):
            raise ValueError("Invalid ring-window cache")
        ring_cap = ring_idx.numel() // 2
        if ring_cap < window * 2:
            raise ValueError("Ring capacity must leave speculative rewind margin")
        ctx = torch.xpu.device(device.index) if device.type == "xpu" else torch.device("cpu")
        with ctx:
            self.blocks = torch.empty((1, ring_cap, 1, 512), dtype=dtype, device=device)
        self.window = window
        self.ring_cap = ring_cap
        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size
        self._ring_idx = ring_idx
        self.table: tuple[int, ...] = ()

    def set_block_table(self, block_ids: Sequence[int]) -> None:
        converted = []
        for block in block_ids:
            if isinstance(block, bool):
                raise TypeError("Block IDs must be integers")
            block = index(block)
            if block <= 0 or block >= self.num_physical_blocks:
                raise ValueError("Invalid physical block ID")
            converted.append(block)
        table = tuple(converted)
        common = min(len(table), len(self.table))
        if len(set(table)) != len(table) or table[:common] != self.table[:common]:
            raise ValueError("Block table cannot duplicate or remap live blocks")
        self.table = table

    def _slot(self, position: int) -> tuple[int, int]:
        if isinstance(position, bool):
            raise TypeError("Position must be an integer")
        position = index(position)
        block = position // self.block_size
        if position < 0 or block >= len(self.table):
            raise ValueError("Position is not backed by a physical block")
        return 0, position % self.ring_cap

    def win_indices(self, position: int) -> torch.Tensor | None:
        self._slot(position)
        position = index(position)
        start_w = max(0, position - self.window + 1)
        if start_w >= position:
            return None
        off = start_w % self.ring_cap
        return self._ring_idx[off : off + (position - start_w)]

    def history(self, position: int, current: torch.Tensor) -> torch.Tensor:
        win_idx = self.win_indices(position)
        if (
            current.shape != (1, 1, 512)
            or current.device != self.blocks.device
            or current.dtype != self.blocks.dtype
        ):
            raise ValueError("Invalid current attention row")
        if win_idx is None:
            return current
        past = self.blocks[0].index_select(0, win_idx)
        return torch.cat((past, current), dim=0)

    def commit(self, position: int, row: torch.Tensor) -> None:
        _, offset = self._slot(position)
        if (
            row.shape != (1, 1, 512)
            or row.device != self.blocks.device
            or row.dtype != self.blocks.dtype
        ):
            raise ValueError("Invalid attention cache row")
        self.blocks[0, offset].copy_(row[0])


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

    @property
    def is_zero_copy(self) -> bool:
        return self.window_cache._contig_base is not None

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

    def append_batch(
        self, positions: list[int], rows_3d: torch.Tensor, keys_3d: torch.Tensor
    ) -> None:
        n_emit = len(positions)
        if n_emit == 0:
            return
        first_exp = (self.count + 1) * self.ratio - 1
        last_exp = (self.count + n_emit) * self.ratio - 1
        if positions[0] != first_exp or positions[-1] != last_exp:
            for i, p in enumerate(positions):
                self.append(p, rows_3d[i : i + 1], keys_3d[i : i + 1])
            return
        self.window_cache._slot(last_exp)
        base = self.window_cache._contig_base
        if base is not None:
            start = base + first_exp
            stop = base + last_exp + 1
            self.window_cache.blocks.flatten(0, 1)[start : stop : self.ratio].copy_(rows_3d)
            self.keys.flatten(0, 1)[start : stop : self.ratio].copy_(keys_3d)
        else:
            assert self.window_cache._flat_positions is not None
            flat_idx = self.window_cache._flat_positions[first_exp : last_exp + 1 : self.ratio]
            self.window_cache.blocks.flatten(0, 1).index_copy_(0, flat_idx, rows_3d)
            self.keys.flatten(0, 1).index_copy_(0, flat_idx, keys_3d)
        self.count += n_emit

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.count <= 0:
            raise ValueError("No compressed rows are visible")
        last_pos = self.count * self.ratio - 1
        self.window_cache._slot(last_pos)
        base = self.window_cache._contig_base
        if base is not None:
            start = base + self.ratio - 1
            stop = base + self.count * self.ratio
            return (
                self.window_cache.blocks.flatten(0, 1)[start : stop : self.ratio],
                self.keys.flatten(0, 1)[start : stop : self.ratio],
            )
        assert self.window_cache._flat_positions is not None
        flat_idx = self.window_cache._flat_positions[
            self.ratio - 1 : self.count * self.ratio : self.ratio
        ]
        return (
            self.window_cache.blocks.flatten(0, 1).index_select(0, flat_idx),
            self.keys.flatten(0, 1).index_select(0, flat_idx),
        )

    def restore_prefix(self, rows: torch.Tensor, keys: torch.Tensor) -> None:
        vis = rows.shape[0]
        if vis <= 0:
            self.count = 0
            return
        last_pos = vis * self.ratio - 1
        self.window_cache._slot(last_pos)
        dev = self.keys.device
        r_dev = rows.to(device=dev, dtype=self.keys.dtype)
        k_dev = keys.to(device=dev, dtype=self.keys.dtype)
        base = self.window_cache._contig_base
        if base is not None:
            start = base + self.ratio - 1
            stop = base + vis * self.ratio
            self.window_cache.blocks.flatten(0, 1)[start : stop : self.ratio].copy_(r_dev)
            self.keys.flatten(0, 1)[start : stop : self.ratio].copy_(k_dev)
        else:
            assert self.window_cache._flat_positions is not None
            flat_idx = self.window_cache._flat_positions[
                self.ratio - 1 : vis * self.ratio : self.ratio
            ]
            self.window_cache.blocks.flatten(0, 1).index_copy_(0, flat_idx, r_dev)
            self.keys.flatten(0, 1).index_copy_(0, flat_idx, k_dev)
        self.count = vis


class RequestBlockCaches:
    def __init__(
        self,
        windows: list[BlockWindowCache | RingWindowCache],
        compressed: dict[int, BlockCompressedCache],
    ):
        self.windows = windows
        self.compressed = compressed
        self.table: tuple[int, ...] = ()

    def reset_tables(self) -> None:
        for cache in self.windows:
            cache.table = ()
            if isinstance(cache, BlockWindowCache):
                cache._flat_positions = None
                cache._contig_base = None
        for c_cache in self.compressed.values():
            c_cache.window_cache.table = ()
            c_cache.window_cache._flat_positions = None
            c_cache.window_cache._contig_base = None
            c_cache.count = 0
        self.table = ()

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
    """Borrow externally allocated per-layer blocks; window layers may use O(1) rings."""

    def __init__(
        self,
        window_blocks: Sequence[torch.Tensor] | None,
        compressed_blocks: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ratios: Sequence[int],
        window: int,
    ):
        if not ratios or isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise ValueError("Block pool must cover every attention layer")
        if window_blocks is not None:
            if len(window_blocks) != len(ratios):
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
            self.window_blocks: tuple[torch.Tensor, ...] | None = tuple(window_blocks)
            self._ring_meta: tuple[torch.device, torch.dtype, int, int, torch.Tensor] | None = None
        else:
            if not compressed_blocks:
                raise ValueError("Ring-window block pool requires compressed source blocks")
            first = next(iter(compressed_blocks.values()))[0]
            if first.ndim != 4 or first.shape[2:] != (1, 512):
                raise ValueError("Invalid attention block pool")
            expected = (first.shape[0], first.shape[1], 1, 512)
            self.window_blocks = None
            ring_cap = max(256, 1 << (window * 2 - 1).bit_length())
            dev = first.device
            ctx = torch.xpu.device(dev.index) if dev.type == "xpu" else torch.device("cpu")
            with ctx:
                ring_idx = torch.arange(ring_cap * 2, dtype=torch.int64, device=dev) % ring_cap
            self._ring_meta = (dev, first.dtype, first.shape[0], first.shape[1], ring_idx)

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
        self.compressed_blocks = dict(compressed_blocks)
        self.ratios = tuple(ratios)
        self.window = window

    def new_request(self) -> RequestBlockCaches:
        if self.window_blocks is not None:
            windows: list[BlockWindowCache | RingWindowCache] = [
                BlockWindowCache(blocks, self.window) for blocks in self.window_blocks
            ]
        else:
            assert self._ring_meta is not None
            dev, dtype, n_blks, blk_sz, ring_idx = self._ring_meta
            windows = [
                RingWindowCache(
                    self.window,
                    device=dev,
                    dtype=dtype,
                    num_physical_blocks=n_blks,
                    block_size=blk_sz,
                    ring_idx=ring_idx,
                )
                for _ in self.ratios
            ]
        return RequestBlockCaches(
            windows,
            {
                layer: BlockCompressedCache(rows, keys, self.ratios[layer])
                for layer, (rows, keys) in self.compressed_blocks.items()
            },
        )
