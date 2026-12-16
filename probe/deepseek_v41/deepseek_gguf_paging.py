"""Bounded, read-only access to DeepSeek 4.1 GGUF Engram and expert data."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from operator import index
import os
from pathlib import Path
from threading import Lock
from typing import Sequence

import gguf
import numpy as np

from deepseek_cursor_pool import PositionalCursorPool
from deepseek_gguf_lean import parse_lean_gguf
from server.qwen4_int8_guard import LOADING_COMMIT_FLOOR, PHYSICAL_FLOOR, memory

_ORIGINAL_GGUF_READER = gguf.GGUFReader


class BoundedGGUFReader:
    def __init__(
        self,
        path: str | Path,
        *,
        max_read_bytes: int = 64 * 1024**2,
        min_commit_bytes: int = LOADING_COMMIT_FLOOR,
        min_physical_bytes: int = PHYSICAL_FLOOR,
        cursor_pool_size: int = 8,
    ) -> None:
        if max_read_bytes <= 0 or min_commit_bytes < 0 or min_physical_bytes < 0:
            raise ValueError("Invalid memory limits")
        self.max_read_bytes = max_read_bytes
        self.min_commit_bytes = min_commit_bytes
        self.min_physical_bytes = min_physical_bytes
        self._check_budget(1)
        use_lean = (
            gguf.GGUFReader is _ORIGINAL_GGUF_READER
            and os.environ.get("DEEPSEEK_LEAN_GGUF", "1") != "0"
        )
        if use_lean:
            self.reader = parse_lean_gguf(path)
        else:
            self.reader = gguf.GGUFReader(path, mode="r")
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        if len(self.tensors) != len(self.reader.tensors):
            raise ValueError("Duplicate GGUF tensor names")
        self._file = open(path, "rb", buffering=0)
        self._initial_file = self._file
        self._read_lock = Lock()
        self._cursor_pool = (
            PositionalCursorPool(path, pool_size=cursor_pool_size)
            if os.name == "nt" and cursor_pool_size > 0
            else None
        )
        self.expert_pool = None
        self.vram_cache = None
        self.shard_tier = None
        self.rog_client = None
        self.expert_backend = "auto"
        self._device_executor: ThreadPoolExecutor | None = None
        self._engram_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=cursor_pool_size)
            if self._cursor_pool is not None
            else None
        )
        self._engram_lock = Lock()
        self._engram_lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self._engram_max_cached = int(os.environ.get("DEEPSEEK_ENGRAM_LRU_ROWS", "262144"))
        self._engram_inflight: list[Future[None]] = []
        self.engram_cache_hits = 0
        self.engram_disk_reads = 0

    def ensure_device_free(self, device_idx: int, required_bytes: int) -> None:
        if self.vram_cache is not None:
            floor = self.vram_cache.free_floor_bytes.get(device_idx, -1)
            if required_bytes <= floor:
                return
        import torch

        free, _ = torch.xpu.mem_get_info(device_idx)
        if free < required_bytes:
            raise MemoryError("Insufficient XPU memory headroom")

    def get_device_executor(self, workers: int = 2) -> ThreadPoolExecutor:
        if self._device_executor is None or self._device_executor._max_workers < workers:
            if self._device_executor is not None:
                self._device_executor.shutdown(wait=True)
            self._device_executor = ThreadPoolExecutor(max_workers=workers)
        return self._device_executor

    def close(self) -> None:
        self._wait_engram_inflight()
        if self._engram_executor is not None:
            self._engram_executor.shutdown(wait=True)
            self._engram_executor = None
        if self.rog_client is not None and hasattr(self.rog_client, "close"):
            self.rog_client.close()
        self.rog_client = None
        if self.shard_tier is not None and hasattr(self.shard_tier, "close"):
            self.shard_tier.close()
        self.shard_tier = None
        if self.expert_pool is not None and hasattr(self.expert_pool, "close"):
            self.expert_pool.close()
        self.expert_pool = None
        if self.vram_cache is not None and hasattr(self.vram_cache, "clear"):
            self.vram_cache.clear()
        self.vram_cache = None
        if self._device_executor is not None:
            self._device_executor.shutdown(wait=True)
            self._device_executor = None
        if self._cursor_pool is not None:
            self._cursor_pool.close()
            self._cursor_pool = None
        self._engram_lru.clear()
        self._file.close()

    def _read_into(self, tensor, offset: int, out: np.ndarray) -> None:
        if offset < 0 or offset + out.nbytes > tensor.n_bytes:
            raise ValueError(f"Read outside checkpoint tensor: {tensor.name}")
        if not out.nbytes:
            return
        if self._cursor_pool is not None and self._file is self._initial_file:
            self._cursor_pool.read_into(tensor.data_offset + offset, out)
            return
        data = memoryview(out).cast("B")
        with self._read_lock:
            self._file.seek(tensor.data_offset + offset)
            done = 0
            while done < len(data):
                count = self._file.readinto(data[done:])
                if not count:
                    raise EOFError(
                        f"Unexpected EOF reading {tensor.name}: {done} of {len(data)} bytes"
                    )
                done += count

    def _check_budget(self, required: int) -> None:
        if required > self.max_read_bytes:
            raise MemoryError("Requested read exceeds max_read_bytes")
        if required:
            available_commit, available_physical = memory()
            if (
                available_commit < self.min_commit_bytes + required
                or available_physical < self.min_physical_bytes + required
            ):
                raise MemoryError("Insufficient physical memory or commit headroom")

    def _checked_indices(
        self, ids: Sequence[int], size: int, bytes_per_item: int
    ) -> list[int]:
        self._check_budget(len(ids) * bytes_per_item)
        result = []
        for value in ids:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError("Boolean indices are not supported")
            value = index(value)
            if value < 0 or value >= size:
                raise IndexError(f"Index {value} outside [0, {size})")
            result.append(value)
        return result

    def _wait_engram_inflight(self) -> None:
        for fut in self._engram_inflight:
            fut.result()
        self._engram_inflight.clear()

    def _fetch_engram_batch_into_lru(self, rows: list[int]) -> None:
        tensor = self.tensors["per_layer_token_embd.weight"]
        row_bytes = tensor.data.shape[1]
        for row in rows:
            buf = np.empty((row_bytes,), dtype=np.uint8)
            self._read_into(tensor, row * row_bytes, buf)
            with self._engram_lock:
                if row not in self._engram_lru and self._engram_max_cached > 0:
                    while len(self._engram_lru) >= self._engram_max_cached:
                        self._engram_lru.popitem(last=False)
                    self._engram_lru[row] = buf
                self.engram_disk_reads += 1

    def prefetch_engram_rows(self, row_ids: Sequence[int]) -> None:
        if (
            self._engram_executor is None
            or self._cursor_pool is None
            or self._file is not self._initial_file
            or self._engram_max_cached <= 0
            or not row_ids
        ):
            return
        self._wait_engram_inflight()
        tensor = self.tensors["per_layer_token_embd.weight"]
        limit = tensor.data.shape[0]
        missing: list[int] = []
        seen: set[int] = set()
        with self._engram_lock:
            for r in row_ids:
                ri = index(r)
                if 0 <= ri < limit and ri not in self._engram_lru and ri not in seen:
                    seen.add(ri)
                    missing.append(ri)
        if not missing:
            return
        missing.sort()
        workers = self._engram_executor._max_workers
        for w in range(min(workers, len(missing))):
            sub = missing[w::workers]
            if sub:
                self._engram_inflight.append(
                    self._engram_executor.submit(self._fetch_engram_batch_into_lru, sub)
                )

    def read_engram_rows(self, row_ids: Sequence[int]) -> np.ndarray:
        self._wait_engram_inflight()
        tensor = self.tensors["per_layer_token_embd.weight"]
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K:
            raise ValueError(f"Unsupported Engram quantization: {tensor.tensor_type}")
        data = tensor.data
        if (
            data.ndim != 2
            or data.dtype != np.uint8
            or not data.flags.c_contiguous
            or not data.shape[0]
            or not data.shape[1]
            or data.shape[1] % gguf.GGML_QUANT_SIZES[tensor.tensor_type][1]
        ):
            raise ValueError("Unexpected packed Engram layout")
        ids = self._checked_indices(row_ids, data.shape[0], data.shape[1])
        result = np.empty((len(ids), data.shape[1]), dtype=np.uint8)
        use_cache = self._file is self._initial_file and self._engram_max_cached > 0
        if not use_cache:
            for out, row in enumerate(ids):
                self._read_into(tensor, row * data.shape[1], result[out])
            return result

        missing_slots: list[tuple[int, int]] = []
        with self._engram_lock:
            for out, row in enumerate(ids):
                cached = self._engram_lru.get(row)
                if cached is not None:
                    self._engram_lru.move_to_end(row)
                    result[out] = cached
                    self.engram_cache_hits += 1
                else:
                    missing_slots.append((out, row))

        if not missing_slots:
            return result

        unique_missing = sorted({row for _, row in missing_slots})
        if len(unique_missing) > self._engram_max_cached:
            self._engram_max_cached = len(unique_missing) + 1024
        if self._engram_executor is not None and len(unique_missing) > 1:
            workers = self._engram_executor._max_workers
            futs = [
                self._engram_executor.submit(self._fetch_engram_batch_into_lru, unique_missing[w::workers])
                for w in range(min(workers, len(unique_missing)))
            ]
            for f in futs:
                f.result()
            with self._engram_lock:
                for out, row in missing_slots:
                    result[out] = self._engram_lru[row]
        else:
            for out, row in missing_slots:
                self._read_into(tensor, row * data.shape[1], result[out])
                with self._engram_lock:
                    if row not in self._engram_lru:
                        while len(self._engram_lru) >= self._engram_max_cached:
                            self._engram_lru.popitem(last=False)
                        self._engram_lru[row] = result[out].copy()
                    self.engram_disk_reads += 1
        return result

    def _matrix_rows(
        self, name: str, start: int, count: int
    ) -> tuple[np.ndarray, int, int]:
        tensor = self.tensors[name]
        if tensor.tensor_type not in (
            gguf.GGMLQuantizationType.Q4_K,
            gguf.GGMLQuantizationType.Q6_K,
        ):
            raise ValueError(f"Unsupported matrix quantization: {tensor.tensor_type}")
        data = tensor.data
        if (
            data.ndim != 2
            or data.dtype != np.uint8
            or not data.flags.c_contiguous
            or not all(data.shape)
            or data.shape[1] % gguf.GGML_QUANT_SIZES[tensor.tensor_type][1]
        ):
            raise ValueError("Unexpected packed matrix layout")
        if isinstance(start, bool) or isinstance(count, bool):
            raise TypeError("Boolean indices are not supported")
        start, count = index(start), index(count)
        if start < 0 or count < 0 or start > data.shape[0] or count > data.shape[0] - start:
            raise IndexError("Requested matrix rows are out of range")
        self._check_budget(count * data.shape[1])
        return data, start, count

    def read_matrix_rows(self, name: str, start: int, count: int) -> np.ndarray:
        data, start, count = self._matrix_rows(name, start, count)
        result = np.empty((count, data.shape[1]), dtype=np.uint8)
        self._read_into(self.tensors[name], start * data.shape[1], result)
        return result

    def read_matrix_rows_into(
        self, name: str, start: int, out: np.ndarray
    ) -> None:
        if (
            not isinstance(out, np.ndarray)
            or out.ndim != 2
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError("Expected a writable contiguous uint8 matrix buffer")
        data, start, count = self._matrix_rows(name, start, out.shape[0])
        if out.shape[1] != data.shape[1]:
            raise ValueError("Matrix buffer row width mismatch")
        self._read_into(self.tensors[name], start * data.shape[1], out)

    def read_f32_tensor(self, name: str) -> np.ndarray:
        if self.vram_cache is not None:
            cached = self.vram_cache.get_f32_cpu(name)
            if cached is not None:
                return cached.copy()
        tensor = self.tensors[name]
        data = tensor.data
        if (
            tensor.tensor_type != gguf.GGMLQuantizationType.F32
            or data.dtype != np.float32
            or not data.flags.c_contiguous
        ):
            raise ValueError(f"Unexpected F32 tensor layout: {name}")
        self._check_budget(data.nbytes)
        result = np.empty(data.shape, dtype=np.float32)
        self._read_into(tensor, 0, result)
        return result

    def read_f32_shared(self, name: str) -> np.ndarray:
        """Return a read-only/cached CPU F32 tensor without copying when resident."""
        if self.vram_cache is not None:
            cached = self.vram_cache.get_f32_cpu(name)
            if cached is not None:
                return cached
        return self.read_f32_tensor(name)

    def read_f32_xpu(self, name: str, device) -> "object":
        """Return a resident XPU F32 tensor when cached, else read and upload."""
        import torch

        dev = torch.device(device)
        if self.vram_cache is not None and dev.type == "xpu" and dev.index is not None:
            cached = self.vram_cache.get_f32_xpu(name, dev.index)
            if cached is not None:
                return cached
        return torch.from_numpy(self.read_f32_tensor(name)).to(dev)

    def _expert_selection(self, name: str, expert_ids: Sequence[int]):
        if not name.startswith("blk.") or not name.endswith(
            (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")
        ):
            raise ValueError(f"Not a routed expert tensor: {name}")
        tensor = self.tensors[name]
        if tensor.tensor_type not in (
            gguf.GGMLQuantizationType.Q4_K,
            gguf.GGMLQuantizationType.Q6_K,
        ):
            raise ValueError(f"Unsupported expert quantization: {tensor.tensor_type}")
        data = tensor.data
        if (
            data.ndim != 3
            or data.dtype != np.uint8
            or not data.flags.c_contiguous
            or not all(data.shape)
            or data.shape[-1] % gguf.GGML_QUANT_SIZES[tensor.tensor_type][1]
        ):
            raise ValueError("Unexpected packed expert layout")
        ids = self._checked_indices(expert_ids, data.shape[0], data[0].nbytes)
        return tensor, data, ids

    def read_experts(self, name: str, expert_ids: Sequence[int]) -> np.ndarray:
        tensor, data, ids = self._expert_selection(name, expert_ids)
        result = np.empty((len(ids), *data.shape[1:]), dtype=np.uint8)
        for out, expert in enumerate(ids):
            self._read_into(tensor, expert * data[0].nbytes, result[out])
        return result

    def read_experts_into(
        self, name: str, expert_ids: Sequence[int], out: np.ndarray
    ) -> None:
        tensor, data, ids = self._expert_selection(name, expert_ids)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != (len(ids), *data.shape[1:])
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError("Expected a writable contiguous expert buffer")
        for i, expert in enumerate(ids):
            self._read_into(tensor, expert * data[0].nbytes, out[i])
