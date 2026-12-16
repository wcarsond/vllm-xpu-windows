"""Persistent Win32 OVERLAPPED read-only cursor pools and async expert DMA."""

from __future__ import annotations

import ctypes
import json
import os
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from deepseek_gguf_paging import BoundedGGUFReader
    from deepseek_vram_cache import VRAMWeightCache


ALIGNMENT = 4096
GENERIC_READ = 0x80000000
FILE_SHARE_ALL = 0x00000007
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
MEM_COMMIT_RESERVE = 0x3000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_ulonglong),
        ("InternalHigh", ctypes.c_ulonglong),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
_k32.CreateFileW.restype = wintypes.HANDLE
_k32.VirtualAlloc.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    wintypes.DWORD,
    wintypes.DWORD,
]
_k32.VirtualAlloc.restype = ctypes.c_void_p
_k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
_k32.VirtualFree.restype = wintypes.BOOL
_k32.ReadFile.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    ctypes.POINTER(_OVERLAPPED),
]
_k32.ReadFile.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL


def open_readonly_cursor(path: str | Path, *, unbuffered: bool = False) -> int:
    flags = FILE_FLAG_RANDOM_ACCESS | (FILE_FLAG_NO_BUFFERING if unbuffered else 0)
    handle = _k32.CreateFileW(
        str(path), GENERIC_READ, FILE_SHARE_ALL, None, OPEN_EXISTING, flags, None
    )
    if handle == ctypes.c_void_p(-1).value or handle is None:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(handle)


def pread_win32(
    handle: int,
    offset: int,
    dest_ptr: int,
    length: int,
    *,
    min_bytes: int | None = None,
) -> int:
    """Atomic positional Win32 ReadFile using OVERLAPPED offset (no seek syscall)."""
    if length <= 0:
        return 0
    # Chunk reads > 512 MiB safely under DWORD limits
    max_chunk = 512 * 1024**2
    total_done = 0
    remaining = length
    required = length if min_bytes is None else min_bytes
    cur_off = offset
    cur_ptr = dest_ptr
    while remaining > 0:
        step = min(remaining, max_chunk)
        ov = _OVERLAPPED()
        ov.Offset = cur_off & 0xFFFFFFFF
        ov.OffsetHigh = (cur_off >> 32) & 0xFFFFFFFF
        done = wintypes.DWORD()
        ok = _k32.ReadFile(
            handle, ctypes.c_void_p(cur_ptr), step, ctypes.byref(done), ctypes.byref(ov)
        )
        if not ok:
            err = ctypes.get_last_error()
            if err == 38:  # ERROR_HANDLE_EOF
                break
            raise ctypes.WinError(err)
        if done.value == 0:
            break
        total_done += done.value
        cur_off += done.value
        cur_ptr += done.value
        remaining -= done.value
        if done.value < step:
            break
    if total_done < required:
        raise EOFError(
            f"Unexpected EOF in positional read at {offset}: {total_done} of {required} bytes"
        )
    return total_done


class PositionalCursorPool:
    """Fixed pool of open read-only Win32 cursors kept open across model forwards."""

    def __init__(self, path: str | Path, *, pool_size: int = 4) -> None:
        if pool_size <= 0:
            raise ValueError("Cursor pool_size must be positive")
        self.path = str(path)
        self._handles = [open_readonly_cursor(self.path, unbuffered=False) for _ in range(pool_size)]
        self._pool: queue.LifoQueue[int] = queue.LifoQueue()
        for handle in self._handles:
            self._pool.put(handle)
        self._closed = False
        self._close_lock = threading.Lock()

    def read_into(self, file_offset: int, out: np.ndarray) -> None:
        if not out.nbytes:
            return
        handle = self._pool.get()
        try:
            if out.flags.c_contiguous:
                pread_win32(handle, file_offset, out.ctypes.data, out.nbytes)
            else:
                staging = np.empty(out.nbytes, dtype=np.uint8)
                pread_win32(handle, file_offset, staging.ctypes.data, out.nbytes)
                memoryview(out).cast("B")[:] = memoryview(staging)
        finally:
            self._pool.put(handle)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            for handle in self._handles:
                _k32.CloseHandle(handle)
            self._handles.clear()


class AsyncExpertDispatcher:
    """Persistent read-only cursor server overlapping expert projection I/O with XPU work."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        gguf_path: str | Path,
        *,
        cursors: int = 3,
        unbuffered: bool = False,
        stripe_manifest: str | Path | None = None,
        vram_cache: VRAMWeightCache | None = None,
        max_experts_per_layer: int = 6,
    ) -> None:
        if cursors <= 0 or max_experts_per_layer <= 0:
            raise ValueError("Invalid AsyncExpertDispatcher configuration")
        self.pager = pager
        self.gguf_path = str(gguf_path)
        self.vram_cache = vram_cache
        self.unbuffered = unbuffered or (stripe_manifest is not None)
        self.max_slots_per_bank = max_experts_per_layer * 3
        self.max_slots = self.max_slots_per_bank * 2

        max_proj = max(
            tensor.data[0].nbytes
            for name, tensor in pager.tensors.items()
            if name.startswith("blk.")
            and name.endswith(
                (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")
            )
        )
        self.slot_stride = ((max_proj + 2 * ALIGNMENT) // ALIGNMENT) * ALIGNMENT
        self.arena_bytes = self.max_slots * self.slot_stride

        import torch

        self.arena_tensor: torch.Tensor | None = None
        self.arena_ptr = 0
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            _ = torch.empty(1, dtype=torch.uint8, device="xpu:0")
            pinned = torch.empty(
                self.arena_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            if pinned.data_ptr() % ALIGNMENT == 0:
                self.arena_tensor = pinned
                self.arena_ptr = int(pinned.data_ptr())
                self.arena_np = pinned.numpy()

        if self.arena_ptr == 0:
            self.arena_ptr = _k32.VirtualAlloc(
                None, self.arena_bytes, MEM_COMMIT_RESERVE, PAGE_READWRITE
            )
            if not self.arena_ptr:
                raise ctypes.WinError(ctypes.get_last_error())
            arena_arr = (ctypes.c_uint8 * self.arena_bytes).from_address(self.arena_ptr)
            self.arena_np = np.ctypeslib.as_array(arena_arr)
            self.arena_tensor = torch.from_numpy(self.arena_np)

        self.stripe_records: dict[str, list[int]] = {}
        self._stripe_handles: list[int] = []
        self._primary_handles: list[int] = []

        try:
            if stripe_manifest is not None:
                manifest_path = Path(stripe_manifest)
                with manifest_path.open("r", encoding="utf-8") as meta_file:
                    meta = json.load(meta_file)
                stripe_bin = meta.get("stripe_bin")
                if not stripe_bin:
                    stripe_bin = str(manifest_path.with_suffix(".bin"))
                self.stripe_records = meta["records"]
                c_count = max(1, cursors - 1)
                self._stripe_handles = [
                    open_readonly_cursor(stripe_bin, unbuffered=self.unbuffered)
                    for _ in range(c_count)
                ]
                self._primary_handles = [
                    open_readonly_cursor(self.gguf_path, unbuffered=self.unbuffered)
                ]
                total_workers = len(self._stripe_handles) + len(self._primary_handles)
            else:
                self._primary_handles = [
                    open_readonly_cursor(self.gguf_path, unbuffered=self.unbuffered)
                    for _ in range(cursors)
                ]
                total_workers = len(self._primary_handles)
        except BaseException:
            for h in self._stripe_handles + self._primary_handles:
                _k32.CloseHandle(h)
            if self.arena_tensor is None or not self.arena_tensor.is_pinned():
                _k32.VirtualFree(ctypes.c_void_p(self.arena_ptr), 0, MEM_RELEASE)
            self.arena_ptr = 0
            self.arena_tensor = None
            raise

        self.executor = ThreadPoolExecutor(max_workers=total_workers)
        self.events = [threading.Event() for _ in range(self.max_slots)]
        self.errors: list[BaseException | None] = [None] * self.max_slots
        self.bank_views: list[dict[tuple[int, str, int], tuple[int, tuple[int, ...], int, int]]] = [
            {},
            {},
        ]
        self.views: dict[tuple[int, str, int], tuple[int, tuple[int, ...], int, int]] = {}
        self.inflight: list[Future[None]] = []
        self.dispatched_reads = 0
        self.skipped_vram_hits = 0
        self.prefetch_hits = 0
        self._closed = False
        self._close_lock = threading.Lock()

    def _wait_inflight(self) -> None:
        for fut in self.inflight:
            fut.result()
        self.inflight.clear()

    def _run_cursor(
        self, handle: int, batch: list[tuple[int, int, int, int]]
    ) -> None:
        for slot_idx, file_offset, read_len, min_bytes in batch:
            try:
                dest_ptr = self.arena_ptr + slot_idx * self.slot_stride
                pread_win32(handle, file_offset, dest_ptr, read_len, min_bytes=min_bytes)
            except BaseException as exc:
                self.errors[slot_idx] = exc
            finally:
                self.events[slot_idx].set()

    def _enqueue_projection(
        self,
        layer: int,
        expert_id: int,
        part: str,
        slot_idx: int,
        bank_map: dict[tuple[int, str, int], tuple[int, tuple[int, ...], int, int]],
        stripe_jobs: list[tuple[int, int, int, int]],
        primary_jobs: list[tuple[int, int, int, int]],
    ) -> None:
        name = f"blk.{layer}.ffn_{part}_exps.weight"
        tensor = self.pager.tensors[name]
        shape = (1, *tensor.data.shape[1:])
        size = tensor.data[0].nbytes
        self.events[slot_idx].clear()
        self.errors[slot_idx] = None

        rec = self.stripe_records.get(f"{name}:{expert_id}")
        if rec is not None and self._stripe_handles:
            offset, aligned_len, rec_size = rec
            if rec_size != size:
                raise ValueError(f"Stripe size mismatch for {name}:{expert_id}")
            read_len = aligned_len if self.unbuffered else size
            stripe_jobs.append((slot_idx, offset, read_len, size))
            skip = 0
        else:
            start = tensor.data_offset + expert_id * size
            if self.unbuffered:
                aligned_off = (start // ALIGNMENT) * ALIGNMENT
                skip = start - aligned_off
                read_len = ((skip + size + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
                primary_jobs.append((slot_idx, aligned_off, read_len, skip + size))
            else:
                skip = 0
                primary_jobs.append((slot_idx, start, size, size))

        bank_map[(layer, name, expert_id)] = (slot_idx, shape, skip, size)
        self.dispatched_reads += 1

    def prepare(
        self,
        layer: int,
        expert_ids: list[int],
        *,
        next_expert_ids: list[int] | None = None,
    ) -> None:
        self._wait_inflight()
        if len(expert_ids) * 3 > self.max_slots_per_bank:
            raise ValueError("Expert count exceeds dispatcher slot capacity")

        bank = layer % 2
        bank_base = bank * self.max_slots_per_bank
        prev_map = self.bank_views[bank]
        wanted = set(expert_ids)

        kept_map: dict[tuple[int, str, int], tuple[int, tuple[int, ...], int, int]] = {}
        used_slots: set[int] = set()
        for key, val in prev_map.items():
            k_layer, _k_name, k_eid = key
            slot_idx = val[0]
            if k_layer == layer and k_eid in wanted and self.errors[slot_idx] is None:
                kept_map[key] = val
                used_slots.add(slot_idx)
                self.prefetch_hits += 1

        free_slots = [
            s for s in range(bank_base, bank_base + self.max_slots_per_bank) if s not in used_slots
        ]

        stripe_jobs: list[tuple[int, int, int, int]] = []
        primary_jobs: list[tuple[int, int, int, int]] = []

        # 1. Urgent misses for current layer go at the front of the cursor queues
        for expert_id in expert_ids:
            if self.vram_cache is not None and self.vram_cache.has_expert(layer, expert_id):
                self.skipped_vram_hits += 3
                continue
            for part in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{part}_exps.weight"
                if (layer, name, expert_id) in kept_map:
                    continue
                slot_idx = free_slots.pop(0)
                self._enqueue_projection(
                    layer, expert_id, part, slot_idx, kept_map, stripe_jobs, primary_jobs
                )

        self.bank_views[bank] = kept_map
        self.views = kept_map

        # 2. Speculative lookahead prefetch for layer + 1 into the opposite bank!
        next_bank = (layer + 1) % 2
        next_map: dict[tuple[int, str, int], tuple[int, tuple[int, ...], int, int]] = {}
        if (
            next_expert_ids
            and len(next_expert_ids) * 3 <= self.max_slots_per_bank
            and f"blk.{layer + 1}.ffn_gate_exps.weight" in self.pager.tensors
        ):
            next_base = next_bank * self.max_slots_per_bank
            next_slot = next_base
            for expert_id in next_expert_ids:
                if self.vram_cache is not None and self.vram_cache.has_expert(layer + 1, expert_id):
                    continue
                for part in ("gate", "up", "down"):
                    self._enqueue_projection(
                        layer + 1,
                        expert_id,
                        part,
                        next_slot,
                        next_map,
                        stripe_jobs,
                        primary_jobs,
                    )
                    next_slot += 1
        self.bank_views[next_bank] = next_map

        if stripe_jobs and self._stripe_handles:
            n_s = len(self._stripe_handles)
            for idx, handle in enumerate(self._stripe_handles):
                shard = stripe_jobs[idx::n_s]
                if shard:
                    self.inflight.append(self.executor.submit(self._run_cursor, handle, shard))

        if primary_jobs and self._primary_handles:
            n_p = len(self._primary_handles)
            for idx, handle in enumerate(self._primary_handles):
                shard = primary_jobs[idx::n_p]
                if shard:
                    self.inflight.append(self.executor.submit(self._run_cursor, handle, shard))

    def get(self, layer: int, name: str, expert_id: int) -> np.ndarray | None:
        info = self.views.get((layer, name, expert_id))
        if info is None:
            return None
        slot_idx, shape, skip, size = info
        self.events[slot_idx].wait()
        err = self.errors[slot_idx]
        if err is not None:
            raise err
        base = slot_idx * self.slot_stride + skip
        return self.arena_np[base : base + size].reshape(shape)

    def get_tensor(self, layer: int, name: str, expert_id: int):
        info = self.views.get((layer, name, expert_id))
        if info is None or self.arena_tensor is None:
            return None
        slot_idx, shape, skip, size = info
        self.events[slot_idx].wait()
        err = self.errors[slot_idx]
        if err is not None:
            raise err
        base = slot_idx * self.slot_stride + skip
        return self.arena_tensor[base : base + size].reshape(shape)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._wait_inflight()
            finally:
                self.executor.shutdown(wait=True)
                for handle in self._stripe_handles + self._primary_handles:
                    _k32.CloseHandle(handle)
                self._stripe_handles.clear()
                self._primary_handles.clear()
                is_pinned = self.arena_tensor is not None and self.arena_tensor.is_pinned()
                self.arena_tensor = None
                if self.arena_ptr and not is_pinned:
                    _k32.VirtualFree(ctypes.c_void_p(self.arena_ptr), 0, MEM_RELEASE)
                self.arena_ptr = 0
