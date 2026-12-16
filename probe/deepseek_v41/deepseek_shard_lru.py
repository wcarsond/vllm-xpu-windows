"""ProArt Shard-0 (C: + B65) & Shard-1 (M: + B60) dynamic VRAM + disjoint DDR5 LRU tier.

Implements Carson's moe-tier architecture across the 3-way contiguous expert-major shards:
- Shard 0 (eid % 3 == 0): ProArt XPU 0 (B65 32 GB) VRAM LRU + C: NVMe shard0.bin cursors
- Shard 1 (eid % 3 == 1): ProArt XPU 1 (B60 24 GB) VRAM LRU + M: NVMe shard1.bin cursors
- Shard 2 (eid % 3 == 2): ROG B60 (24 GB) over 10GbE activation-only RogMoEClient
- Optional disjoint host RAM 4KiB-aligned LRU pool (evicted VRAM experts demote to DDR5;
  promoted DDR5 hits move up to VRAM so VRAM and DDR5 remain strictly disjoint).
- 2-bank (even/odd layer) pinned DMA prefetch arena reading contiguous [gate|up|down]
  records in a single OVERLAPPED ReadFile syscall per cold expert.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from deepseek_cursor_pool import (
    ALIGNMENT,
    MEM_COMMIT_RESERVE,
    MEM_RELEASE,
    PAGE_READWRITE,
    _k32,
    open_readonly_cursor,
    pread_win32,
)
from rog_moe_daemon import _SegmentedLRU
from server.qwen4_int8_guard import LOADING_COMMIT_FLOOR, PHYSICAL_FLOOR, memory

if TYPE_CHECKING:
    from deepseek_gguf_paging import BoundedGGUFReader
    from deepseek_vram_cache import VRAMWeightCache


class ShardExpertTier:
    """Manages Shard-0 (B65/C:) and Shard-1 (B60/M:) VRAM LRUs, disjoint RAM LRU, and cursors."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        manifest_path: str | Path,
        *,
        vram_cache: VRAMWeightCache | None = None,
        vram_budget_bytes: int = 0,
        ram_lru_bytes: int = 0,
        min_vram_free_bytes: int = int(3.0 * 1024**3),
        min_commit_bytes: int = LOADING_COMMIT_FLOOR,
        min_physical_bytes: int = PHYSICAL_FLOOR,
        cursors_per_shard: int = 2,
        max_experts_per_layer: int = 6,
    ) -> None:
        t0 = time.perf_counter()
        self.pager = pager
        self.vram_cache = vram_cache
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.num_shards = int(meta["num_shards"])
        self.layers = int(meta["layers"])
        self.n_experts = int(meta["n_experts"])
        self.hidden_size = int(meta["hidden_size"])
        self.layer_layouts = meta["layer_layouts"]
        self.local_shards = (0, 1) if torch.xpu.device_count() >= 2 else (0,)

        self.max_gate_bytes = max(lay["gate"]["bytes"] for lay in self.layer_layouts)
        self.max_up_bytes = max(lay["up"]["bytes"] for lay in self.layer_layouts)
        self.max_down_bytes = max(lay["down"]["bytes"] for lay in self.layer_layouts)
        self.max_record_stride = max(lay["record_stride"] for lay in self.layer_layouts)
        self.slot_bytes = self.max_gate_bytes + self.max_up_bytes + self.max_down_bytes

        # Open unbuffered handles for PP waves (11.1 GB/s, zero OS RAM thrash) + buffered handles for TG decode (34.8 GiB DDR5 cache!)
        unbuf_io = os.environ.get("DEEPSEEK_EXPERT_UNBUFFERED", "1") != "0"
        self.shard_handles: dict[int, list[int]] = {}
        self.decode_handles: dict[int, list[int]] = {}
        for s in self.local_shards:
            spath = meta["shards"][str(s)]
            self.shard_handles[s] = [
                open_readonly_cursor(spath, unbuffered=unbuf_io)
                for _ in range(max(1, cursors_per_shard))
            ]
            self.decode_handles[s] = [
                open_readonly_cursor(spath, unbuffered=False)
                for _ in range(max(1, cursors_per_shard))
            ]

        self.gguf_unbuf_handles: list[int] = []
        gguf_file = getattr(pager, "_initial_file", None)
        gguf_name = getattr(gguf_file, "name", None)
        if unbuf_io and isinstance(gguf_name, str) and os.path.isfile(gguf_name):
            try:
                self.gguf_unbuf_handles = [
                    open_readonly_cursor(gguf_name, unbuffered=True)
                    for _ in range(max(1, cursors_per_shard))
                ]
            except OSError:
                self.gguf_unbuf_handles = []

        rog_priors = meta.get("ranked_priors", {}).get("2", [])
        self.rog_hot_set: set[tuple[int, int]] = {
            (int(lr), int(er)) for lr, er, _sc in rog_priors[:1373]
        }

        # 64-slot pinned 4KiB-aligned DMA arena (Shard 0: [0..15]/[16..31], Shard 1: [32..47]/[48..63])
        self.slots_per_bank = max(32, max_experts_per_layer) if vram_budget_bytes > 0 else max_experts_per_layer
        self.total_dma_slots = self.slots_per_bank * 2
        self.dma_stride = ((self.max_record_stride + 4 * ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
        self.dma_bytes = self.total_dma_slots * self.dma_stride
        self.dma_ptr = 0
        self.dma_tensor: torch.Tensor | None = None
        if torch.xpu.is_available():
            _ = torch.empty(1, dtype=torch.uint8, device="xpu:0")
            pinned = torch.empty(self.dma_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            if pinned.data_ptr() % ALIGNMENT == 0:
                self.dma_tensor = pinned
                self.dma_ptr = int(pinned.data_ptr())
                self.dma_np = pinned.numpy()
        if self.dma_ptr == 0:
            self.dma_ptr = int(
                _k32.VirtualAlloc(None, self.dma_bytes, MEM_COMMIT_RESERVE, PAGE_READWRITE)
            )
            if not self.dma_ptr:
                raise ctypes.WinError(ctypes.get_last_error())
            arr = (ctypes.c_uint8 * self.dma_bytes).from_address(self.dma_ptr)
            self.dma_np = np.ctypeslib.as_array(arr)
            self.dma_tensor = torch.from_numpy(self.dma_np)

        # Optional disjoint host DDR5 LRU slab (VirtualAlloc 4KiB-aligned, guarded by physical/commit floors)
        self.ram_ptr = 0
        self.ram_tensor: torch.Tensor | None = None
        self.num_ram_slots = 0
        if ram_lru_bytes >= self.slot_bytes:
            avail_c, avail_p = memory()
            safe_ram = min(
                ram_lru_bytes,
                max(0, avail_c - min_commit_bytes - vram_budget_bytes),
                max(0, avail_p - min_physical_bytes),
            )
            self.num_ram_slots = safe_ram // self.slot_bytes
            if self.num_ram_slots > 0:
                total_ram_b = self.num_ram_slots * self.slot_bytes
                self.ram_ptr = int(
                    _k32.VirtualAlloc(None, total_ram_b, MEM_COMMIT_RESERVE, PAGE_READWRITE)
                )
                if self.ram_ptr:
                    ram_arr = np.ctypeslib.as_array(
                        (ctypes.c_uint8 * total_ram_b).from_address(self.ram_ptr)
                    )
                    self.ram_tensor = torch.from_numpy(ram_arr).view(
                        self.num_ram_slots, self.slot_bytes
                    )
                else:
                    self.num_ram_slots = 0
        self.ram_lru = _SegmentedLRU(self.num_ram_slots, probation_frac=0.20)
        self.free_ram_slots: list[int] = list(range(self.num_ram_slots))
        self._ram_lock = threading.Lock()

        # Per-GPU zero-copy contiguous VRAM slabs grouped by (shard, down_qtype)
        self.qgroups: dict[int, dict[str, int]] = {}
        for lay in self.layer_layouts:
            dq = int(lay["down"]["qtype"])
            if dq not in self.qgroups:
                self.qgroups[dq] = {
                    "count": 0,
                    "g_rows": int(lay["gate"]["rows"]),
                    "u_rows": int(lay["up"]["rows"]),
                    "gu_rb": int(lay["gate"]["row_bytes"]),
                    "d_rows": int(lay["down"]["rows"]),
                    "d_rb": int(lay["down"]["row_bytes"]),
                    "slot_bytes": int(lay["gate"]["bytes"] + lay["up"]["bytes"] + lay["down"]["bytes"]),
                }
            self.qgroups[dq]["count"] += 1

        self.vram_slabs: dict[int, torch.Tensor] = {}
        self.gu_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self.dn_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self.vram_lrus_q: dict[tuple[int, int], _SegmentedLRU] = {}
        self.free_vram_slots_q: dict[tuple[int, int], list[int]] = {}
        self.scratch_base_q: dict[tuple[int, int], int] = {}
        self.num_scratch_slots = max(16, max_experts_per_layer + 1) if vram_budget_bytes > 0 else (max_experts_per_layer + 1)
        self.shexp_slots: dict[int, int] = {}
        self.vram_lrus: dict[int, _SegmentedLRU] = {s: _SegmentedLRU(0) for s in self.local_shards}
        self.free_vram_slots: dict[int, list[int]] = {s: [] for s in self.local_shards}
        self._vram_locks: dict[int, threading.Lock] = {s: threading.Lock() for s in self.local_shards}
        self._recent_hits = 0
        self._recent_total = 0

        avail_c, avail_p = memory()
        commit_room = max(0, avail_c - min_commit_bytes) if avail_p >= min_physical_bytes else 0
        remaining_budget = min(vram_budget_bytes, commit_room)
        free_per_dev = (
            {
                s: max(0, torch.xpu.mem_get_info(s)[0] - min_vram_free_bytes)
                for s in self.local_shards
            }
            if remaining_budget > 0 and torch.xpu.is_available()
            else {s: 0 for s in self.local_shards}
        )
        total_free_vram = sum(free_per_dev.values())
        total_q_layers = sum(g["count"] for g in self.qgroups.values())
        if remaining_budget > 0 and total_free_vram >= self.slot_bytes:
            for s in self.local_shards:
                dev_budget = min(
                    free_per_dev[s],
                    int(remaining_budget * (free_per_dev[s] / total_free_vram)),
                )
                sh_extra = {dq: g["count"] for dq, g in self.qgroups.items()}
                reserve_b = sum(
                    (sh_extra[dq] + self.num_scratch_slots) * g["slot_bytes"]
                    for dq, g in self.qgroups.items()
                )
                lru_dev_b = max(0, dev_budget - reserve_b)
                with torch.xpu.device(s):
                    for dq, g in sorted(self.qgroups.items()):
                        q_share = int(lru_dev_b * (g["count"] / max(1, total_q_layers)))
                        nslots = q_share // g["slot_bytes"]
                        total_s = nslots + sh_extra[dq] + self.num_scratch_slots
                        self.scratch_base_q[(s, dq)] = nslots + sh_extra[dq]
                        self.gu_slabs[(s, dq)] = torch.empty(
                            (total_s, g["g_rows"] + g["u_rows"], g["gu_rb"]),
                            dtype=torch.uint8,
                            device=f"xpu:{s}",
                        )
                        self.dn_slabs[(s, dq)] = torch.empty(
                            (total_s, g["d_rows"], g["d_rb"]),
                            dtype=torch.uint8,
                            device=f"xpu:{s}",
                        )
                        self.vram_lrus_q[(s, dq)] = _SegmentedLRU(nslots, probation_frac=0.20)
                        self.free_vram_slots_q[(s, dq)] = list(range(nslots))

                    # Pre-slot all 40 shexp shared experts on BOTH B65 and B60 (840 MiB/card) for dynamic load balancing!
                    if vram_cache is not None:
                        sh_cursor = {dq: self.vram_lrus_q[(s, dq)].capacity for dq in self.qgroups}
                        for lay in self.layer_layouts:
                            l_idx = int(lay["layer"])
                            dq = int(lay["down"]["qtype"])
                            sg = vram_cache.get_dense_matrix(f"blk.{l_idx}.ffn_gate_shexp.weight")
                            su = vram_cache.get_dense_matrix(f"blk.{l_idx}.ffn_up_shexp.weight")
                            sd = vram_cache.get_dense_matrix(f"blk.{l_idx}.ffn_down_shexp.weight")
                            if sg is not None and su is not None and sd is not None:
                                sl = sh_cursor[dq]
                                sh_cursor[dq] += 1
                                g_r = int(lay["gate"]["rows"])
                                dev_s = torch.device(f"xpu:{s}")
                                src_g = sg if sg.device == dev_s else sg.cpu().to(dev_s)
                                src_u = su if su.device == dev_s else su.cpu().to(dev_s)
                                src_d = sd if sd.device == dev_s else sd.cpu().to(dev_s)
                                self.gu_slabs[(s, dq)][sl, :g_r].copy_(src_g, non_blocking=False)
                                self.gu_slabs[(s, dq)][sl, g_r:].copy_(src_u, non_blocking=False)
                                self.dn_slabs[(s, dq)][sl].copy_(src_d, non_blocking=False)
                                self.shexp_slots[(s, l_idx)] = sl
                                if s == 0:
                                    self.shexp_slots[l_idx] = sl

        # Pre-warm Shard 0 and Shard 1 zero-copy VRAM LRUs sequentially from shard0.bin & shard1.bin!
        for s in self.local_shards:
            if (s, 12) not in self.vram_lrus_q and (s, 14) not in self.vram_lrus_q:
                continue
            priors = meta.get("ranked_priors", {}).get(str(s), [])
            chosen_s: list[tuple[int, int, int, bool]] = []
            cnt_q = {dq: 0 for dq in self.qgroups}
            for l_raw, eid_raw, _sc in priors:
                l_i = int(l_raw)
                dq = int(self.layer_layouts[l_i]["down"]["qtype"])
                if (s, dq) in self.vram_lrus_q and cnt_q[dq] < self.vram_lrus_q[(s, dq)].capacity:
                    is_prot = cnt_q[dq] < self.vram_lrus_q[(s, dq)].protected_cap
                    cnt_q[dq] += 1
                    chosen_s.append((l_i, int(eid_raw), dq, is_prot))
            chosen_s.sort(key=lambda item: (item[0], item[1]))
            h0 = self.shard_handles[s][0]
            with torch.xpu.device(s):
                for l, eid, dq, is_prot in chosen_s:
                    vslot = self.free_vram_slots_q[(s, dq)].pop()
                    off, rs = self._record_loc(l, eid)
                    pread_win32(h0, off, self.dma_ptr, rs)
                    assert self.dma_tensor is not None
                    self._pack_record_to_inplace(s, dq, l, self.dma_tensor[:rs], vslot)
                    self.vram_lrus_q[(s, dq)].seed((l, eid), vslot, protected=is_prot)
                torch.xpu.synchronize(s)

        if vram_cache is not None:
            vram_cache.refresh_free_floors()

        total_workers = sum(len(hs) for hs in self.shard_handles.values()) + len(self.gguf_unbuf_handles)
        self.executor = ThreadPoolExecutor(max_workers=max(2, total_workers))
        self.dma_events = [threading.Event() for _ in range(self.total_dma_slots)]
        self.dma_errors: list[BaseException | None] = [None] * self.total_dma_slots
        self.bank_views: list[dict[tuple[int, int], int]] = [{}, {}]
        self.current_views: dict[tuple[int, int], int] = {}
        self.inflight: list[Future[None]] = []

        self.vram_hits = 0
        self.ram_hits = 0
        self.prefetch_hits = 0
        self.cold_reads = 0
        self.promotions = 0
        self._closed = False
        self._close_lock = threading.Lock()

        v_summary = {
            s: sum(len(self.vram_lrus_q.get((s, dq), ())) for dq in self.qgroups) + len(self.vram_lrus[s])
            for s in self.local_shards
        }
        v_gib = sum(
            len(self.vram_lrus_q.get((s, dq), ())) * g["slot_bytes"]
            for s in self.local_shards
            for dq, g in self.qgroups.items()
        ) / 1024**3
        r_gib = self.num_ram_slots * self.slot_bytes / 1024**3
        print(
            f"ShardExpertTier ready in {time.perf_counter()-t0:.2f}s: "
            f"ProArt VRAM LRU={v_gib:.2f} GiB {v_summary}, Disjoint RAM LRU={r_gib:.2f} GiB ({self.num_ram_slots} slots)",
            flush=True,
        )

    def _record_loc(self, layer: int, eid: int) -> tuple[int, int]:
        lay = self.layer_layouts[layer]
        rs = lay["record_stride"]
        return lay["base_offset"] + (eid // self.num_shards) * rs, rs

    def _pack_record_to_slot(
        self, layer: int, rec: torch.Tensor, dst_slot: torch.Tensor, *, non_blocking: bool
    ) -> None:
        lay = self.layer_layouts[layer]
        gb, gp = lay["gate"]["bytes"], lay["gate"]["pad"]
        ub, up = lay["up"]["bytes"], lay["up"]["pad"]
        db = lay["down"]["bytes"]
        g_u = self.max_gate_bytes + self.max_up_bytes
        dst_slot[:gb].copy_(rec[:gb], non_blocking=non_blocking)
        dst_slot[self.max_gate_bytes : self.max_gate_bytes + ub].copy_(
            rec[gp : gp + ub], non_blocking=non_blocking
        )
        dst_slot[g_u : g_u + db].copy_(rec[gp + up : gp + up + db], non_blocking=non_blocking)

    def _demote_vram_slot_to_ram(self, evicted_key: tuple[int, int], vram_slot_tensor: torch.Tensor) -> None:
        if self.ram_tensor is None or self.num_ram_slots <= 0:
            return
        with self._ram_lock:
            if evicted_key in self.ram_lru:
                self.ram_lru.move_to_end(evicted_key)
                return
            rslot, _ = self.ram_lru.insert_or_evict(evicted_key, self.free_ram_slots)
            # Synchronous D2H copy before caller overwrites vram_slot_tensor
            self.ram_tensor[rslot].copy_(vram_slot_tensor, non_blocking=False)

    def _insert_packed_slot_into_vram(self, shard: int, key: tuple[int, int], src_packed: torch.Tensor) -> None:
        slab = self.vram_slabs.get(shard)
        if slab is None or slab.shape[0] <= 0:
            return
        with self._vram_locks[shard]:
            lru = self.vram_lrus[shard]
            if key in lru:
                lru.move_to_end(key)
                return
            vslot, evicted_key = lru.insert_or_evict(key, self.free_vram_slots[shard])
            if evicted_key is not None:
                self._demote_vram_slot_to_ram(evicted_key, slab[vslot])
            slab[vslot].copy_(src_packed, non_blocking=True)
            self.promotions += 1

    def _promote_record_into_tier(self, shard: int, layer: int, eid: int, rec_tensor: torch.Tensor) -> None:
        key = (layer, eid)
        slab = self.vram_slabs.get(shard)
        if slab is not None and slab.shape[0] > 0:
            with self._vram_locks[shard]:
                lru = self.vram_lrus[shard]
                if key in lru:
                    lru.move_to_end(key)
                    return
                vslot, evicted_key = lru.insert_or_evict(key, self.free_vram_slots[shard])
                if evicted_key is not None:
                    self._demote_vram_slot_to_ram(evicted_key, slab[vslot])
                self._pack_record_to_slot(layer, rec_tensor, slab[vslot], non_blocking=True)
                self.promotions += 1
            return
        if self.ram_tensor is not None and self.num_ram_slots > 0:
            with self._ram_lock:
                if key in self.ram_lru:
                    self.ram_lru.move_to_end(key)
                    return
                rslot, _ = self.ram_lru.insert_or_evict(key, self.free_ram_slots)
                self._pack_record_to_slot(layer, rec_tensor, self.ram_tensor[rslot], non_blocking=False)
                self.promotions += 1

    def should_speculate(self) -> bool:
        """Disable L+1 disk speculation once rolling working-set hit rate >= 75%."""
        if self._recent_total < 16:
            return True
        return (self._recent_hits / self._recent_total) < 0.75

    def _pack_record_to_inplace(
        self, shard: int, dq: int, layer: int, rec: torch.Tensor, slot_idx: int
    ) -> None:
        lay = self.layer_layouts[layer]
        gb, gp = lay["gate"]["bytes"], lay["gate"]["pad"]
        ub, up = lay["up"]["bytes"], lay["up"]["pad"]
        db = lay["down"]["bytes"]
        g_rows = lay["gate"]["rows"]
        gu_dst = self.gu_slabs[(shard, dq)][slot_idx]
        dn_dst = self.dn_slabs[(shard, dq)][slot_idx]
        pinned = rec.is_pinned()
        gu_dst[:g_rows].view(-1).copy_(rec[:gb], non_blocking=pinned)
        gu_dst[g_rows:].view(-1).copy_(rec[gp : gp + ub], non_blocking=pinned)
        dn_dst.view(-1).copy_(rec[gp + up : gp + up + db], non_blocking=pinned)

    def _demote_inplace_slot_to_ram(
        self, shard: int, dq: int, evicted_key: tuple[int, int], vslot: int
    ) -> None:
        if self.ram_tensor is None or self.num_ram_slots <= 0:
            return
        lay = self.layer_layouts[evicted_key[0]]
        gb = lay["gate"]["bytes"]
        ub = lay["up"]["bytes"]
        db = lay["down"]["bytes"]
        g_rows = lay["gate"]["rows"]
        g_u = self.max_gate_bytes + self.max_up_bytes
        gu_src = self.gu_slabs[(shard, dq)][vslot]
        dn_src = self.dn_slabs[(shard, dq)][vslot]
        with self._ram_lock:
            if evicted_key in self.ram_lru:
                self.ram_lru.move_to_end(evicted_key)
                return
            rslot, _ = self.ram_lru.insert_or_evict(evicted_key, self.free_ram_slots)
            dst_r = self.ram_tensor[rslot]
            dst_r[:gb].copy_(gu_src[:g_rows].view(-1), non_blocking=False)
            dst_r[self.max_gate_bytes : self.max_gate_bytes + ub].copy_(
                gu_src[g_rows:].view(-1), non_blocking=False
            )
            dst_r[g_u : g_u + db].copy_(dn_src.view(-1), non_blocking=False)

    def touch_if_cached(self, layer: int, eid: int) -> bool:
        s = eid % self.num_shards
        if s not in self.vram_lrus:
            return True
        key = (layer, eid)
        dq = int(self.layer_layouts[layer]["down"]["qtype"])
        with self._vram_locks[s]:
            qlru = self.vram_lrus_q.get((s, dq))
            if qlru is not None and key in qlru:
                qlru.move_to_end(key)
                return True
            if key in self.vram_lrus[s]:
                self.vram_lrus[s].move_to_end(key)
                return True
        with self._ram_lock:
            if key in self.ram_lru:
                self.ram_lru.move_to_end(key)
                return True
        return False

    def has_cached(self, layer: int, eid: int) -> bool:
        s = eid % self.num_shards
        if s not in self.vram_lrus:
            return True  # Remote ROG shard handles its own I/O
        key = (layer, eid)
        dq = int(self.layer_layouts[layer]["down"]["qtype"])
        qlru = self.vram_lrus_q.get((s, dq))
        if qlru is not None and key in qlru:
            return True
        return key in self.vram_lrus[s] or key in self.ram_lru

    def _wait_inflight(self) -> None:
        for fut in self.inflight:
            fut.result()
        self.inflight.clear()

    def _cursor_worker(self, handle: int, jobs: list[tuple[int, int, int]]) -> None:
        for dslot, off, rs in jobs:
            try:
                pread_win32(handle, off, self.dma_ptr + dslot * self.dma_stride, rs)
            except BaseException as exc:
                self.dma_errors[dslot] = exc
            finally:
                self.dma_events[dslot].set()

    def try_fast_prepare(self, layer: int, expert_ids: list[int]) -> bool:
        """Zero-lock O(1) check when no I/O is in flight and all local experts are in VRAM."""
        if self.inflight:
            return False
        dq = int(self.layer_layouts[layer]["down"]["qtype"])
        local_n = 0
        for eid in expert_ids:
            s = eid % self.num_shards
            if s not in self.local_shards:
                continue
            qlru = self.vram_lrus_q.get((s, dq))
            if qlru is None or (layer, eid) not in qlru:
                return False
            local_n += 1
        for eid in expert_ids:
            s = eid % self.num_shards
            if s in self.local_shards:
                self.vram_lrus_q[(s, dq)].move_to_end((layer, eid))
        if local_n:
            self._recent_hits += local_n
            self._recent_total += local_n
            if self._recent_total >= 128:
                self._recent_hits //= 2
                self._recent_total //= 2
        return True

    def prepare(
        self,
        layer: int,
        expert_ids: list[int],
        *,
        next_expert_ids: list[int] | None = None,
    ) -> None:
        self._wait_inflight()
        local_eids = [eid for eid in expert_ids if (eid % self.num_shards) in self.local_shards]
        bank = layer % 2
        bank_base = bank * self.slots_per_bank
        prev_map = self.bank_views[bank]
        wanted = set(local_eids)

        kept_map: dict[tuple[int, int], int] = {}
        used_dma: set[int] = set()
        for key, dslot in prev_map.items():
            if key[0] == layer and key[1] in wanted and self.dma_errors[dslot] is None:
                kept_map[key] = dslot
                used_dma.add(dslot)
                self.prefetch_hits += 1

        if next_expert_ids:
            free_dma = [s for s in range(bank_base, bank_base + self.slots_per_bank) if s not in used_dma]
        else:
            self.bank_views[1 - bank] = {}
            free_dma = [s for s in range(self.total_dma_slots) if s not in used_dma]
        jobs_by_shard: dict[int, list[tuple[int, int, int]]] = {s: [] for s in self.local_shards}

        layer_hits = 0
        for eid in local_eids:
            key = (layer, eid)
            if self.touch_if_cached(layer, eid):
                layer_hits += 1
                continue
            if key in kept_map:
                continue
            if not free_dma:
                continue
            dslot = free_dma.pop(0)
            self.dma_events[dslot].clear()
            self.dma_errors[dslot] = None
            off, rs = self._record_loc(layer, eid)
            jobs_by_shard[eid % self.num_shards].append((dslot, off, rs))
            kept_map[key] = dslot
            self.cold_reads += 1

        if local_eids:
            self._recent_hits += layer_hits
            self._recent_total += len(local_eids)
            if self._recent_total >= 128:
                self._recent_hits //= 2
                self._recent_total //= 2

        self.bank_views[bank] = kept_map
        self.current_views = kept_map

        # Speculative L+1 prefetch for local shards (Shard 0 on C:, Shard 1 on M:)
        next_bank = (layer + 1) % 2
        next_map: dict[tuple[int, int], int] = {}
        if next_expert_ids and layer + 1 < self.layers:
            local_next = [
                eid for eid in next_expert_ids if (eid % self.num_shards) in self.local_shards
            ]
            if len(local_next) <= self.slots_per_bank:
                nslot = next_bank * self.slots_per_bank
                for neid in local_next:
                    nkey = (layer + 1, neid)
                    if self.has_cached(layer + 1, neid):
                        continue
                    self.dma_events[nslot].clear()
                    self.dma_errors[nslot] = None
                    noff, nrs = self._record_loc(layer + 1, neid)
                    jobs_by_shard[neid % self.num_shards].append((nslot, noff, nrs))
                    next_map[nkey] = nslot
                    nslot += 1
        self.bank_views[next_bank] = next_map

        for s, jobs in jobs_by_shard.items():
            if not jobs:
                continue
            handles = self.decode_handles[s]
            nh = len(handles)
            for idx, h in enumerate(handles):
                sub = jobs[idx::nh]
                if sub:
                    self.inflight.append(self.executor.submit(self._cursor_worker, h, sub))

    def load_batch_onto_device(
        self,
        shard: int,
        layer: int,
        eids: list[int],
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
    ) -> None:
        """Populate batched [slots, rows, row_bytes] gate/up/down buffers on xpu:{shard}."""
        lay = self.layer_layouts[layer]
        gb, gp = lay["gate"]["bytes"], lay["gate"]["pad"]
        ub, up = lay["up"]["bytes"], lay["up"]["pad"]
        db = lay["down"]["bytes"]
        g_u = self.max_gate_bytes + self.max_up_bytes
        slab = self.vram_slabs.get(shard)
        lru = self.vram_lrus[shard]

        deferred_ram_promos: list[tuple[tuple[int, int], torch.Tensor]] = []
        deferred_rec_promos: list[tuple[int, torch.Tensor]] = []

        for idx, eid in enumerate(eids):
            key = (layer, eid)
            if gb == self.max_gate_bytes and wg.stride(0) == (gb + ub) and wg.data_ptr() + gb == wu.data_ptr():
                # Fast single-copy path when wg/wu are slices of a stacked [slots, g+u, rb] buffer!
                with self._vram_locks[shard]:
                    vslot = lru.get(key)
                    if vslot is not None and slab is not None:
                        lru.move_to_end(key)
                        src = slab[vslot]
                        gu_flat = torch.as_strided(wg, (wg.shape[0], gb + ub), (wg.stride(0), 1))
                        gu_flat[idx].copy_(src[: gb + ub], non_blocking=True)
                        wd[idx].view(-1).copy_(src[g_u : g_u + db], non_blocking=True)
                        self.vram_hits += 1
                        continue
            with self._vram_locks[shard]:
                vslot = lru.get(key)
                if vslot is not None and slab is not None:
                    lru.move_to_end(key)
                    src = slab[vslot]
                    wg[idx].reshape(-1).copy_(src[:gb], non_blocking=True)
                    wu[idx].reshape(-1).copy_(src[self.max_gate_bytes : self.max_gate_bytes + ub], non_blocking=True)
                    wd[idx].reshape(-1).copy_(src[g_u : g_u + db], non_blocking=True)
                    self.vram_hits += 1
                    continue

            # Check disjoint DDR5 RAM LRU (and promote back up to VRAM after loop!)
            ram_hit_packed: torch.Tensor | None = None
            if self.ram_tensor is not None:
                with self._ram_lock:
                    rslot = self.ram_lru.pop(key, None)
                    if rslot is not None:
                        ram_hit_packed = self.ram_tensor[rslot].clone()
                        self.free_ram_slots.append(rslot)
                        self.ram_hits += 1
            if ram_hit_packed is not None:
                wg[idx].reshape(-1).copy_(ram_hit_packed[:gb], non_blocking=False)
                wu[idx].reshape(-1).copy_(
                    ram_hit_packed[self.max_gate_bytes : self.max_gate_bytes + ub], non_blocking=False
                )
                wd[idx].reshape(-1).copy_(ram_hit_packed[g_u : g_u + db], non_blocking=False)
                deferred_ram_promos.append((key, ram_hit_packed))
                continue

            # Wait on pinned DMA slot (or synchronous fallback read)
            assert self.dma_tensor is not None
            dslot = self.current_views.get(key)
            if dslot is not None:
                self.dma_events[dslot].wait()
                err = self.dma_errors[dslot]
                if err is not None:
                    raise err
                base = dslot * self.dma_stride
                rec_t = self.dma_tensor[base : base + lay["record_stride"]]
                pinned_ok = self.dma_tensor.is_pinned()
                wg[idx].reshape(-1).copy_(rec_t[:gb], non_blocking=pinned_ok)
                wu[idx].reshape(-1).copy_(rec_t[gp : gp + ub], non_blocking=pinned_ok)
                wd[idx].reshape(-1).copy_(rec_t[gp + up : gp + up + db], non_blocking=pinned_ok)
                deferred_rec_promos.append((eid, rec_t))
            else:
                # Direct synchronous fallback if prepare() was bypassed
                off, rs = self._record_loc(layer, eid)
                buf_ptr = int(_k32.VirtualAlloc(None, rs, MEM_COMMIT_RESERVE, PAGE_READWRITE))
                if not buf_ptr:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    pread_win32(self.shard_handles[shard][0], off, buf_ptr, rs)
                    tmp_np = np.ctypeslib.as_array((ctypes.c_uint8 * rs).from_address(buf_ptr))
                    tmp_t = torch.from_numpy(tmp_np).clone()
                    wg[idx].reshape(-1).copy_(tmp_t[:gb], non_blocking=False)
                    wu[idx].reshape(-1).copy_(tmp_t[gp : gp + ub], non_blocking=False)
                    wd[idx].reshape(-1).copy_(tmp_t[gp + up : gp + up + db], non_blocking=False)
                    deferred_rec_promos.append((eid, tmp_t))
                finally:
                    _k32.VirtualFree(ctypes.c_void_p(buf_ptr), 0, MEM_RELEASE)

        for key, ram_hit_packed in deferred_ram_promos:
            self._insert_packed_slot_into_vram(shard, key, ram_hit_packed)
        for eid, rec_t in deferred_rec_promos:
            self._promote_record_into_tier(shard, layer, eid, rec_t)

    def resolve_inplace_slots(
        self,
        shard: int,
        layer: int,
        eids: list[int],
        *,
        include_shexp: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]] | None:
        """Return (gu_slab, dn_slab, slot_indices) with ZERO copies on VRAM hits + shexp!"""
        lay = self.layer_layouts[layer]
        dq = int(lay["down"]["qtype"])
        qlru = self.vram_lrus_q.get((shard, dq))
        if qlru is None:
            return None
        gu_slab = self.gu_slabs[(shard, dq)]
        dn_slab = self.dn_slabs[(shard, dq)]
        gb = lay["gate"]["bytes"]
        ub = lay["up"]["bytes"]
        db = lay["down"]["bytes"]
        g_rows = lay["gate"]["rows"]
        g_u = self.max_gate_bytes + self.max_up_bytes

        slot_ids: list[int] = []
        if include_shexp:
            sh_slot = self.shexp_slots.get((shard, layer), self.shexp_slots.get(layer))
            if sh_slot is None:
                return None
            slot_ids.append(sh_slot)

        ram_promos: list[tuple[int, tuple[int, int], torch.Tensor]] = []
        rec_promos: list[tuple[int, int, torch.Tensor]] = []
        overflow_cold: list[tuple[int, int]] = []

        for eid in eids:
            key = (layer, eid)
            vslot = qlru.get(key)
            if vslot is not None:
                self.vram_hits += 1
                slot_ids.append(vslot)
                continue

            ram_hit_packed: torch.Tensor | None = None
            if self.ram_tensor is not None:
                with self._ram_lock:
                    rslot = self.ram_lru.pop(key, None)
                    if rslot is not None:
                        ram_hit_packed = self.ram_tensor[rslot].clone()
                        self.free_ram_slots.append(rslot)
                        self.ram_hits += 1
            if ram_hit_packed is not None:
                pos = len(slot_ids)
                slot_ids.append(-1)
                ram_promos.append((pos, key, ram_hit_packed))
                continue

            assert self.dma_tensor is not None
            dslot = self.current_views.get(key)
            if dslot is None:
                pos = len(slot_ids)
                slot_ids.append(-1)
                overflow_cold.append((pos, eid))
                continue
            self.dma_events[dslot].wait()
            err = self.dma_errors[dslot]
            if err is not None:
                raise err
            base = dslot * self.dma_stride
            rec_t = self.dma_tensor[base : base + lay["record_stride"]]
            pos = len(slot_ids)
            slot_ids.append(-1)
            rec_promos.append((pos, eid, rec_t))

        active_slots = {s for s in slot_ids if s >= 0}

        for pos, key, ram_hit_packed in ram_promos:
            vslot, evicted_k = qlru.insert_or_evict(
                key, self.free_vram_slots_q[(shard, dq)], active_slots
            )
            if evicted_k is not None:
                self._demote_inplace_slot_to_ram(shard, dq, evicted_k, vslot)
            gu_slab[vslot, :g_rows].view(-1).copy_(ram_hit_packed[:gb], non_blocking=False)
            gu_slab[vslot, g_rows:].view(-1).copy_(
                ram_hit_packed[self.max_gate_bytes : self.max_gate_bytes + ub], non_blocking=False
            )
            dn_slab[vslot].view(-1).copy_(ram_hit_packed[g_u : g_u + db], non_blocking=False)
            self.promotions += 1
            slot_ids[pos] = vslot
            active_slots.add(vslot)

        for pos, eid, rec_t in rec_promos:
            key = (layer, eid)
            vslot, evicted_k = qlru.insert_or_evict(
                key, self.free_vram_slots_q[(shard, dq)], active_slots
            )
            if evicted_k is not None:
                self._demote_inplace_slot_to_ram(shard, dq, evicted_k, vslot)
            self._pack_record_to_inplace(shard, dq, layer, rec_t, vslot)
            self.promotions += 1
            slot_ids[pos] = vslot
            active_slots.add(vslot)

        if overflow_cold:
            self._wait_inflight()
            assert self.dma_tensor is not None
            handles = self.decode_handles[shard]
            n_h = len(handles)
            for w_start in range(0, len(overflow_cold), self.total_dma_slots):
                wave = overflow_cold[w_start : w_start + self.total_dma_slots]
                io_jobs: list[tuple[int, int, int]] = []
                for d_i, (_pos, eid) in enumerate(wave):
                    self.dma_events[d_i].clear()
                    self.dma_errors[d_i] = None
                    off, rs = self._record_loc(layer, eid)
                    io_jobs.append((d_i, off, rs))
                    self.cold_reads += 1
                for idx, h in enumerate(handles):
                    sub = io_jobs[idx::n_h]
                    if sub:
                        self.inflight.append(self.executor.submit(self._cursor_worker, h, sub))
                self._wait_inflight()
                for d_i, (pos, eid) in enumerate(wave):
                    err = self.dma_errors[d_i]
                    if err is not None:
                        raise err
                    base = d_i * self.dma_stride
                    rec_w = self.dma_tensor[base : base + lay["record_stride"]]
                    key = (layer, eid)
                    vslot, evicted_k = qlru.insert_or_evict(
                        key, self.free_vram_slots_q[(shard, dq)], active_slots
                    )
                    if evicted_k is not None:
                        self._demote_inplace_slot_to_ram(shard, dq, evicted_k, vslot)
                    self._pack_record_to_inplace(shard, dq, layer, rec_w, vslot)
                    self.promotions += 1
                    slot_ids[pos] = vslot
                    active_slots.add(vslot)
                if w_start + self.total_dma_slots < len(overflow_cold):
                    torch.xpu.synchronize(shard)

        return gu_slab, dn_slab, slot_ids

    def _pread_jobs_direct(self, handle: int, jobs: list[tuple[int, int, int]]) -> None:
        for dslot, off, rs in jobs:
            pread_win32(handle, off, self.dma_ptr + dslot * self.dma_stride, rs)

    def _pread_gguf_jobs_direct(
        self, handle: int, layer: int, jobs: list[tuple[int, int]]
    ) -> list[tuple[int, int, int, int]]:
        lay = self.layer_layouts[layer]
        gb, gp = int(lay["gate"]["bytes"]), int(lay["gate"]["pad"])
        ub, up = int(lay["up"]["bytes"]), int(lay["up"]["pad"])
        db = int(lay["down"]["bytes"])
        gt_off = int(self.pager.tensors[f"blk.{layer}.ffn_gate_exps.weight"].data_offset)
        ut_off = int(self.pager.tensors[f"blk.{layer}.ffn_up_exps.weight"].data_offset)
        dt_off = int(self.pager.tensors[f"blk.{layer}.ffn_down_exps.weight"].data_offset)
        out_skips: list[tuple[int, int, int, int]] = []
        for dslot, eid in jobs:
            s_ptr = self.dma_ptr + dslot * self.dma_stride
            g_raw = gt_off + eid * gb
            g_al = g_raw & ~(ALIGNMENT - 1)
            g_sk = g_raw - g_al
            g_ln = (g_sk + gb + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
            pread_win32(handle, g_al, s_ptr, g_ln)

            u_dst = gp + ALIGNMENT
            u_raw = ut_off + eid * ub
            u_al = u_raw & ~(ALIGNMENT - 1)
            u_sk = u_raw - u_al
            u_ln = (u_sk + ub + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
            pread_win32(handle, u_al, s_ptr + u_dst, u_ln)

            d_dst = gp + up + 2 * ALIGNMENT
            d_raw = dt_off + eid * db
            d_al = d_raw & ~(ALIGNMENT - 1)
            d_sk = d_raw - d_al
            d_ln = (d_sk + db + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
            pread_win32(handle, d_al, s_ptr + d_dst, d_ln)
            out_skips.append((dslot, g_sk, u_dst + u_sk, d_dst + d_sk))
        return out_skips

    def execute_shard_wave_prefill(
        self,
        shard: int,
        layer: int,
        per_tok_ids: list[list[int]],
        per_tok_weights: list[list[float]],
        inputs_m_dev: torch.Tensor,
        *,
        include_shexp: bool,
        swiglu_limit: float,
        out_dtype: torch.dtype,
        extra_gguf_pairs: dict[int, list[tuple[int, float]]] | None = None,
    ) -> torch.Tensor:
        """Non-evicting double-buffered 16-expert wave prefill on one shard (C:+B65 or M:+B60)."""
        from deepseek_triton_moe_fast import (
            accumulate_moe_wave_pairs,
            fast_clamped_swiglu_split,
            fast_ggml_mul_mat_vec_a8,
        )

        lay = self.layer_layouts[layer]
        g_qt = int(lay["gate"]["qtype"])
        d_qt = int(lay["down"]["qtype"])
        gu_rows = int(lay["gate"]["rows"]) + int(lay["up"]["rows"])
        d_rows = int(lay["down"]["rows"])
        rs_rec = int(lay["record_stride"])
        qlru = self.vram_lrus_q[(shard, d_qt)]
        gu_slab = self.gu_slabs[(shard, d_qt)]
        dn_slab = self.dn_slabs[(shard, d_qt)]
        scratch_base = self.scratch_base_q[(shard, d_qt)]
        wave_cap = min(16, self.num_scratch_slots)

        m_rows, h_dim = inputs_m_dev.shape
        by_eid: dict[int, list[tuple[int, float]]] = {}
        for m_i in range(m_rows):
            for eid, wv in zip(per_tok_ids[m_i], per_tok_weights[m_i]):
                lst = by_eid.get(eid)
                if lst is None:
                    by_eid[eid] = [(m_i, wv)]
                else:
                    lst.append((m_i, wv))

        hit_slot_pairs: dict[int, list[tuple[int, float]]] = {}
        miss_eids: list[int] = []
        for eid, pairs in by_eid.items():
            vslot = qlru.get((layer, eid))
            if vslot is not None:
                hit_slot_pairs[vslot] = pairs
                self.vram_hits += 1
            else:
                miss_eids.append(eid)
        miss_eids.sort()

        handles = self.shard_handles[shard]
        n_h = len(handles)
        dma_shard_base = shard * 32  # [0..31] for shard 0, [32..63] for shard 1

        def submit_wave(w_eids: list[int], bank_i: int) -> list[Future[None]]:
            b_slot = dma_shard_base + bank_i * 16
            jobs = [(b_slot + j, *self._record_loc(layer, e)) for j, e in enumerate(w_eids)]
            self.cold_reads += len(w_eids)
            return [
                self.executor.submit(self._pread_jobs_direct, handles[idx], jobs[idx::n_h])
                for idx in range(n_h)
                if jobs[idx::n_h]
            ]

        waves = [miss_eids[i : i + wave_cap] for i in range(0, len(miss_eids), wave_cap)]
        pending_futs = submit_wave(waves[0], 0) if waves else []

        with torch.xpu.device(shard):
            acc_f32 = torch.zeros((m_rows, h_dim), dtype=torch.float32, device=inputs_m_dev.device)
            if include_shexp:
                sh_slot = self.shexp_slots.get((shard, layer), self.shexp_slots.get(layer))
                assert sh_slot is not None
                gu_sh = fast_ggml_mul_mat_vec_a8(gu_slab[sh_slot], inputs_m_dev, g_qt, gu_rows)
                act_sh = fast_clamped_swiglu_split(gu_sh, swiglu_limit)
                dn_sh = fast_ggml_mul_mat_vec_a8(dn_slab[sh_slot], act_sh, d_qt, d_rows)
                acc_f32.add_(dn_sh.float())
            if hit_slot_pairs:
                accumulate_moe_wave_pairs(
                    inputs_m_dev, acc_f32, gu_slab, dn_slab, hit_slot_pairs,
                    g_qt, gu_rows, d_qt, d_rows, swiglu_limit, block_m=32,
                )

            assert self.dma_tensor is not None
            for w_i, wave in enumerate(waves):
                for fut in pending_futs:
                    fut.result()
                pending_futs = (
                    submit_wave(waves[w_i + 1], (w_i + 1) % 2)
                    if (w_i + 1 < len(waves))
                    else []
                )
                b_slot = dma_shard_base + (w_i % 2) * 16
                wave_pairs: dict[int, list[tuple[int, float]]] = {}
                for j, eid in enumerate(wave):
                    off_b = (b_slot + j) * self.dma_stride
                    rec_t = self.dma_tensor[off_b : off_b + rs_rec]
                    dst_sl = scratch_base + j
                    self._pack_record_to_inplace(shard, d_qt, layer, rec_t, dst_sl)
                    wave_pairs[dst_sl] = by_eid[eid]
                accumulate_moe_wave_pairs(
                    inputs_m_dev, acc_f32, gu_slab, dn_slab, wave_pairs,
                    g_qt, gu_rows, d_qt, d_rows, swiglu_limit, block_m=32,
                )
                if w_i + 1 < len(waves) or extra_gguf_pairs:
                    torch.xpu.synchronize(shard)

            if extra_gguf_pairs and self.gguf_unbuf_handles:
                gb = int(lay["gate"]["bytes"])
                ub = int(lay["up"]["bytes"])
                db = int(lay["down"]["bytes"])
                g_rows = int(lay["gate"]["rows"])
                g_handles = self.gguf_unbuf_handles
                ng_h = len(g_handles)
                ext_eids = sorted(extra_gguf_pairs.keys())
                ext_waves = [ext_eids[i : i + wave_cap] for i in range(0, len(ext_eids), wave_cap)]

                def submit_gguf_wave(w_eids: list[int], bank_i: int):
                    b_slot = dma_shard_base + bank_i * 16
                    jobs = [(b_slot + j, e) for j, e in enumerate(w_eids)]
                    self.cold_reads += len(w_eids)
                    return [
                        self.executor.submit(self._pread_gguf_jobs_direct, g_handles[idx], layer, jobs[idx::ng_h])
                        for idx in range(ng_h)
                        if jobs[idx::ng_h]
                    ]

                g_futs = submit_gguf_wave(ext_waves[0], 0)
                for gw_i, g_wave in enumerate(ext_waves):
                    skips_map: dict[int, tuple[int, int, int]] = {}
                    for gf in g_futs:
                        for ds, g_s, u_s, d_s in gf.result():
                            skips_map[ds] = (g_s, u_s, d_s)
                    g_futs = (
                        submit_gguf_wave(ext_waves[gw_i + 1], (gw_i + 1) % 2)
                        if (gw_i + 1 < len(ext_waves))
                        else []
                    )
                    b_slot = dma_shard_base + (gw_i % 2) * 16
                    g_wave_pairs: dict[int, list[tuple[int, float]]] = {}
                    for j, eid in enumerate(g_wave):
                        ds = b_slot + j
                        s_base = ds * self.dma_stride
                        g_s, u_s, d_s = skips_map[ds]
                        dst_sl = scratch_base + j
                        gu_slab[dst_sl, :g_rows].view(-1).copy_(
                            self.dma_tensor[s_base + g_s : s_base + g_s + gb], non_blocking=True
                        )
                        gu_slab[dst_sl, g_rows:].view(-1).copy_(
                            self.dma_tensor[s_base + u_s : s_base + u_s + ub], non_blocking=True
                        )
                        dn_slab[dst_sl].view(-1).copy_(
                            self.dma_tensor[s_base + d_s : s_base + d_s + db], non_blocking=True
                        )
                        g_wave_pairs[dst_sl] = extra_gguf_pairs[eid]
                    accumulate_moe_wave_pairs(
                        inputs_m_dev, acc_f32, gu_slab, dn_slab, g_wave_pairs,
                        g_qt, gu_rows, d_qt, d_rows, swiglu_limit, block_m=32,
                    )
                    if gw_i + 1 < len(ext_waves):
                        torch.xpu.synchronize(shard)
            return acc_f32.to(out_dtype)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._wait_inflight()
            finally:
                self.executor.shutdown(wait=True)
                for hs in self.shard_handles.values():
                    for h in hs:
                        _k32.CloseHandle(h)
                for hs in self.decode_handles.values():
                    for h in hs:
                        _k32.CloseHandle(h)
                for h in self.gguf_unbuf_handles:
                    _k32.CloseHandle(h)
                self.shard_handles.clear()
                self.decode_handles.clear()
                self.gguf_unbuf_handles.clear()
                self.vram_slabs.clear()
                self.gu_slabs.clear()
                self.dn_slabs.clear()
                self.vram_lrus_q.clear()
                self.vram_lrus.clear()
                is_pinned = self.dma_tensor is not None and self.dma_tensor.is_pinned()
                self.dma_tensor = None
                if self.dma_ptr and not is_pinned:
                    _k32.VirtualFree(ctypes.c_void_p(self.dma_ptr), 0, MEM_RELEASE)
                self.dma_ptr = 0
                self.ram_tensor = None
                if self.ram_ptr:
                    _k32.VirtualFree(ctypes.c_void_p(self.ram_ptr), 0, MEM_RELEASE)
                    self.ram_ptr = 0
