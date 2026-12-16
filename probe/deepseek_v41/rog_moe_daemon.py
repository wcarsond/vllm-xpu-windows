"""Activation-only ROG B60 Xe2 Triton MoE RPC daemon with VRAM LRU + O_DIRECT prefetch.

Runs on ROG (10.10.10.2) inside intel/llm-scaler-vllm:0.26.0-b2:
- Authenticates connections once via mutual HMAC-SHA256 (RGATE1 protocol, zero per-msg MAC).
- Pre-allocates a single contiguous GDDR6 VRAM slab on ROG B60 for N fixed-stride expert
  LRU slots (~20 GiB = ~960 experts, 0 MiB host page-cache growth via O_DIRECT).
- Pre-warms slots sequentially from /work/shard/shard2.bin in staticness-prior order.
- Executes 1..6 Shard-2 (eid % 3 == 2) experts per layer in one batched Xe2 Triton launch
  while 3 O_DIRECT cursors prefetch Layer L+1 Shard-2 misses into a 2-bank pinned arena,
  dynamically promoting newly used experts into the ROG B60 VRAM LRU.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import hashlib
import hmac
import json
import mmap
import os
from pathlib import Path
import secrets
import socket
import struct
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from deepseek_triton_moe_fast import (
    build_exact_1tok_moe_tables,
    fast_clamped_swiglu_split,
    fast_ggml_moe_a8_triton,
    fast_weighted_expert_sum,
)
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
from vllm_gguf_plugin.ops import get_triton_moe_block_m

ALIGNMENT = 4096


class _SegmentedLRU:
    """TinyLFU-guarded 2Q map: prevents cyclic loop scans > capacity from thrashing protected slots."""

    def __init__(self, capacity: int, probation_frac: float = 0.20) -> None:
        self.capacity = max(0, capacity)
        self.probation_cap = max(1, int(round(self.capacity * probation_frac))) if self.capacity > 1 else self.capacity
        self.protected_cap = max(0, self.capacity - self.probation_cap)
        self.probation: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.protected: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.freq: dict[tuple[int, int], int] = {}
        self._ops = 0

    def __len__(self) -> int:
        return len(self.probation) + len(self.protected)

    def __contains__(self, key: object) -> bool:
        return key in self.protected or key in self.probation

    def keys(self):
        return [*self.probation.keys(), *self.protected.keys()]

    def _bump(self, key: tuple[int, int]) -> int:
        self._ops += 1
        if self._ops >= 32768:
            self._ops = 0
            for k in list(self.freq.keys()):
                nv = self.freq[k] >> 1
                if nv <= 0:
                    del self.freq[k]
                else:
                    self.freq[k] = nv
        val = min(15, self.freq.get(key, 0) + 1)
        self.freq[key] = val
        return val

    def get(self, key: tuple[int, int]) -> int | None:
        slot = self.protected.get(key)
        if slot is not None:
            return slot
        return self.probation.get(key)

    def pop(self, key: tuple[int, int], default: int | None = None) -> int | None:
        slot = self.protected.pop(key, None)
        if slot is not None:
            return slot
        slot = self.probation.pop(key, None)
        if slot is not None:
            return slot
        return default

    def move_to_end(self, key: tuple[int, int]) -> None:
        new_f = self._bump(key)
        if key in self.protected:
            self.protected.move_to_end(key)
            return
        slot = self.probation.pop(key, None)
        if slot is None:
            return
        if self.protected_cap <= 0:
            self.probation[key] = slot
            return
        if len(self.protected) < self.protected_cap:
            self.protected[key] = slot
            return
        vic_k = next(iter(self.protected))
        if new_f > self.freq.get(vic_k, 0):
            dem_k, dem_s = self.protected.popitem(last=False)
            self.probation[dem_k] = dem_s
            self.protected[key] = slot
        else:
            self.probation[key] = slot

    def seed(self, key: tuple[int, int], slot: int) -> None:
        self.probation[key] = slot
        self.freq[key] = 1

    def insert_or_evict(
        self, key: tuple[int, int], free_slots: list[int]
    ) -> tuple[int, tuple[int, int] | None]:
        existing = self.get(key)
        if existing is not None:
            self.move_to_end(key)
            return existing, None

        new_f = self._bump(key)
        evicted_key: tuple[int, int] | None = None
        if free_slots:
            slot = free_slots.pop()
        elif self.probation:
            evicted_key, slot = self.probation.popitem(last=False)
        else:
            evicted_key, slot = self.protected.popitem(last=False)

        if self.protected_cap > 0 and len(self.protected) < self.protected_cap and new_f >= 2:
            self.protected[key] = slot
        elif self.protected_cap > 0 and self.protected:
            vic_k = next(iter(self.protected))
            if new_f > self.freq.get(vic_k, 1):
                dem_k, dem_s = self.protected.popitem(last=False)
                self.probation[dem_k] = dem_s
                self.protected[key] = slot
            else:
                self.probation[key] = slot
        else:
            self.probation[key] = slot
        return slot, evicted_key
MAGIC = b"RGATE1"
NONCE_LEN = 32
MAC_LEN = 32

CMD_EXEC = 1
CMD_PING = 2
CMD_STATS = 3
CMD_RESET_STATS = 4


def _mac(key: bytes, label: bytes, a: bytes, b: bytes) -> bytes:
    return hmac.new(key, label + a + b, hashlib.sha256).digest()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if not r:
            raise ConnectionError("Peer closed socket")
        got += r
    return bytes(buf)


def _recv_into(sock: socket.socket, mv: memoryview, n: int) -> None:
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:n], n - got)
        if not r:
            raise ConnectionError("Peer closed socket")
        got += r


def server_handshake(sock: socket.socket, key: bytes | None) -> bool:
    if key is None:
        hello = _recv_exact(sock, 6)
        if hello != b"ROGNOK":
            return False
        sock.sendall(b"ROGACK")
        return True
    ns = secrets.token_bytes(NONCE_LEN)
    sock.sendall(MAGIC + ns)
    nc = _recv_exact(sock, NONCE_LEN)
    proof = _recv_exact(sock, MAC_LEN)
    if not hmac.compare_digest(proof, _mac(key, b"client", ns, nc)):
        return False
    sock.sendall(_mac(key, b"server", nc, ns))
    return True


class RogShardMoEEngine:
    def __init__(
        self,
        manifest_path: str | Path,
        shard_path: str | Path,
        *,
        shard_id: int = 2,
        vram_budget_bytes: int = int(20.0 * 1024**3),
        ram_budget_bytes: int = int(8.0 * 1024**3),
        min_vram_free_bytes: int = int(2.5 * 1024**3),
        cursors: int = 3,
        max_experts_per_layer: int = 6,
        swiglu_limit: float = 10.0,
    ) -> None:
        t0 = time.perf_counter()
        self.shard_id = shard_id
        self.swiglu_limit = swiglu_limit
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.num_shards = int(meta["num_shards"])
        self.layers = int(meta["layers"])
        self.n_experts = int(meta["n_experts"])
        self.hidden_size = int(meta["hidden_size"])
        self.layer_layouts = meta["layer_layouts"]
        self._fast_lay = [
            (
                int(lay["gate"]["rows"]) + int(lay["up"]["rows"]),
                int(lay["down"]["rows"]),
                int(lay["gate"]["qtype"]),
                int(lay["down"]["qtype"]),
            )
            for lay in self.layer_layouts
        ]

        self.max_gate_bytes = max(lay["gate"]["bytes"] for lay in self.layer_layouts)
        self.max_up_bytes = max(lay["up"]["bytes"] for lay in self.layer_layouts)
        self.max_down_bytes = max(lay["down"]["bytes"] for lay in self.layer_layouts)
        self.max_record_stride = max(lay["record_stride"] for lay in self.layer_layouts)
        self.vram_slot_bytes = self.max_gate_bytes + self.max_up_bytes + self.max_down_bytes

        self.device = torch.device("xpu:0")
        torch.xpu.set_device(0)
        free_vram, total_vram = torch.xpu.mem_get_info(0)

        # Single packed H2D buffer [x_bf16 (hidden*2 B) | e_int32 (max_e*4 B) | w_f32 (max_e*4 B)] -> 1 copy_ per layer!
        self._x_bytes = self.hidden_size * 2
        self._ew_off = self._x_bytes
        self._w_off = self._ew_off + max_experts_per_layer * 4
        pack_len = self._w_off + max_experts_per_layer * 4
        self.in_pack_pin = torch.empty((pack_len,), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.in_pack_dev = torch.empty((pack_len,), dtype=torch.uint8, device=self.device)
        self.x_dev_packed = self.in_pack_dev[: self._x_bytes].view(torch.bfloat16).view(1, self.hidden_size)
        self.e_pin = self.in_pack_pin[self._ew_off : self._w_off].view(torch.int32)
        self.e_np = self.e_pin.numpy()
        self.e_dev = self.in_pack_dev[self._ew_off : self._w_off].view(torch.int32)
        self.w_pin = self.in_pack_pin[self._w_off :].view(torch.float32).view(max_experts_per_layer, 1)
        self.w_np = self.w_pin.numpy()
        self.w_dev = self.in_pack_dev[self._w_off :].view(torch.float32).view(max_experts_per_layer, 1)
        self.exact_tables: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
            slots: build_exact_1tok_moe_tables(slots, self.device)
            for slots in range(1, max_experts_per_layer + 1)
        }

        # Group layers by down qtype (12=Q4_K vs 14=Q6_K) for 100% contiguous zero-copy slabs!
        qgroups: dict[int, dict[str, int]] = {}
        for lay in self.layer_layouts:
            dq = int(lay["down"]["qtype"])
            if dq not in qgroups:
                qgroups[dq] = {
                    "count": 0,
                    "g_rows": int(lay["gate"]["rows"]),
                    "u_rows": int(lay["up"]["rows"]),
                    "gu_rb": int(lay["gate"]["row_bytes"]),
                    "d_rows": int(lay["down"]["rows"]),
                    "d_rb": int(lay["down"]["row_bytes"]),
                    "slot_bytes": int(lay["gate"]["bytes"] + lay["up"]["bytes"] + lay["down"]["bytes"]),
                }
            qgroups[dq]["count"] += 1
        self.qgroups = qgroups

        free_after_ws, _ = torch.xpu.mem_get_info(0)
        usable_vram = min(vram_budget_bytes, max(0, free_after_ws - min_vram_free_bytes))
        tail_reserve = sum(max_experts_per_layer * g["slot_bytes"] for g in qgroups.values())
        lru_budget = max(0, usable_vram - tail_reserve)

        self.gu_slabs: dict[int, torch.Tensor] = {}
        self.dn_slabs: dict[int, torch.Tensor] = {}
        self.vram_lrus: dict[int, _SegmentedLRU] = {}
        self.free_vram_slots: dict[int, list[int]] = {}
        total_weight_layers = sum(g["count"] for g in qgroups.values())
        self.num_vram_slots = 0
        alloc_bytes = 0
        for dq, g in sorted(qgroups.items()):
            share = int(lru_budget * (g["count"] / max(1, total_weight_layers)))
            nslots = share // g["slot_bytes"]
            total_s = nslots + max_experts_per_layer
            self.gu_slabs[dq] = torch.empty(
                (total_s, g["g_rows"] + g["u_rows"], g["gu_rb"]), dtype=torch.uint8, device=self.device
            )
            self.dn_slabs[dq] = torch.empty(
                (total_s, g["d_rows"], g["d_rb"]), dtype=torch.uint8, device=self.device
            )
            self.vram_lrus[dq] = _SegmentedLRU(nslots, probation_frac=0.20)
            self.free_vram_slots[dq] = list(range(nslots))
            self.num_vram_slots += nslots
            alloc_bytes += total_s * g["slot_bytes"]

        print(
            f"ROG B60 VRAM: {free_vram/1024**3:.2f}/{total_vram/1024**3:.2f} GiB free -> "
            f"allocating {self.num_vram_slots} zero-copy LRU slots ({alloc_bytes / 1024**3:.2f} GiB)",
            flush=True,
        )

        # Open O_DIRECT cursors on shard2.bin
        self.shard_path = str(shard_path)
        o_flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
        self.fds = [os.open(self.shard_path, o_flags) for _ in range(cursors)]

        # 2-bank 4KiB page-aligned mmap DMA arena (O_DIRECT requires struct-page user pages, not VM_PFNMAP zeMemAllocHost)
        self.slots_per_bank = max_experts_per_layer
        self.total_dma_slots = self.slots_per_bank * 2
        self.dma_stride = ((self.max_record_stride + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
        self._dma_mmap = mmap.mmap(-1, self.total_dma_slots * self.dma_stride, access=mmap.ACCESS_WRITE)
        self.dma_np = np.frombuffer(self._dma_mmap, dtype=np.uint8)
        self.dma_tensor = torch.from_numpy(self.dma_np)
        self.dma_events = [threading.Event() for _ in range(self.total_dma_slots)]
        self.dma_errors: list[BaseException | None] = [None] * self.total_dma_slots
        self.bank_maps: list[dict[tuple[int, int], int]] = [{}, {}]
        self.executor = ThreadPoolExecutor(max_workers=cursors)
        self.inflight: list[Future[None]] = []

        self.vram_hits = 0
        self.ram_hits = 0
        self.prefetch_hits = 0
        self.cold_reads = 0
        self.promotions = 0

        # Disjoint host DDR LRU on ROG (mmap-backed, leaves 12+ GiB free for hermes-vm!)
        self.num_ram_slots = max(0, ram_budget_bytes // self.vram_slot_bytes)
        self._ram_mmap = (
            mmap.mmap(-1, self.num_ram_slots * self.vram_slot_bytes, access=mmap.ACCESS_WRITE)
            if self.num_ram_slots > 0
            else None
        )
        self.ram_tensor = (
            torch.from_numpy(np.frombuffer(self._ram_mmap, dtype=np.uint8)).view(
                self.num_ram_slots, self.vram_slot_bytes
            )
            if self._ram_mmap is not None
            else None
        )
        self.ram_lru = _SegmentedLRU(self.num_ram_slots, probation_frac=0.20)
        self.free_ram_slots: list[int] = list(range(self.num_ram_slots))

        # Pre-warm VRAM slots AND disjoint DDR RAM slots sequentially from shard2.bin!
        priors = meta.get("ranked_priors", {}).get(str(shard_id), [])
        chosen_all: list[tuple[int, int, int]] = []
        chosen_ram: list[tuple[int, int]] = []
        counts_by_dq = {dq: 0 for dq in qgroups}
        for l_raw, eid_raw, _sc in priors:
            l_i = int(l_raw)
            dq = int(self.layer_layouts[l_i]["down"]["qtype"])
            if counts_by_dq[dq] < self.vram_lrus[dq].capacity:
                counts_by_dq[dq] += 1
                chosen_all.append((l_i, int(eid_raw), dq))
            elif len(chosen_ram) < self.num_ram_slots:
                chosen_ram.append((l_i, int(eid_raw)))
        chosen_all.sort(key=lambda item: (item[0], item[1]))
        chosen_ram.sort(key=lambda item: (item[0], item[1]))
        if chosen_all or chosen_ram:
            t_warm = time.perf_counter()
            fd0 = self.fds[0]
            scratch_view = memoryview(self.dma_np[: self.dma_stride])
            warm_bytes = 0
            for l, eid, dq in chosen_all:
                slot_idx = self.free_vram_slots[dq].pop()
                off, rs = self._record_loc(l, eid)
                self._pread_aligned(fd0, scratch_view[:rs], off, rs)
                self._pack_record_into_vram_slot(l, self.dma_tensor[:rs], slot_idx)
                self.vram_lrus[dq].seed((l, eid), slot_idx)
                warm_bytes += self.qgroups[dq]["slot_bytes"]
            g_u_m = self.max_gate_bytes + self.max_up_bytes
            for l, eid in chosen_ram:
                assert self.ram_tensor is not None
                rslot = self.free_ram_slots.pop()
                off, rs = self._record_loc(l, eid)
                self._pread_aligned(fd0, scratch_view[:rs], off, rs)
                lay_r = self.layer_layouts[l]
                gb_r, gp_r = lay_r["gate"]["bytes"], lay_r["gate"]["pad"]
                ub_r, up_r = lay_r["up"]["bytes"], lay_r["up"]["pad"]
                db_r = lay_r["down"]["bytes"]
                rec_r = self.dma_tensor[:rs]
                dst_r = self.ram_tensor[rslot]
                dst_r[:gb_r].copy_(rec_r[:gb_r], non_blocking=False)
                dst_r[self.max_gate_bytes : self.max_gate_bytes + ub_r].copy_(rec_r[gp_r : gp_r + ub_r], non_blocking=False)
                dst_r[g_u_m : g_u_m + db_r].copy_(rec_r[gp_r + up_r : gp_r + up_r + db_r], non_blocking=False)
                self.ram_lru.seed((l, eid), rslot)
                warm_bytes += self.vram_slot_bytes
            torch.xpu.synchronize(0)
            warm_dt = time.perf_counter() - t_warm
            warm_gib = warm_bytes / 1024**3
            print(
                f"Pre-warmed {len(chosen_all)} VRAM + {len(chosen_ram)} RAM Shard-{shard_id} experts ({warm_gib:.2f} GiB) in "
                f"{warm_dt:.2f}s ({warm_gib/max(1e-6, warm_dt):.2f} GiB/s) | total init {time.perf_counter()-t0:.2f}s",
                flush=True,
            )

        # Warm up Triton kernels across 1..max_experts_per_layer for both Q6_K and Q4_K down layers!
        x_warm = torch.zeros((1, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        seen_q = set()
        for lay in self.layer_layouts:
            dq = lay["down"]["qtype"]
            if dq in seen_q:
                continue
            seen_q.add(dq)
            l_idx = lay["layer"]
            for cnt in range(1, max_experts_per_layer + 1):
                fake_eids = [self.shard_id + 3 * k for k in range(cnt)]
                fake_w = [1.0 / cnt] * cnt
                _ = self.execute(l_idx, fake_eids, fake_w, x_warm, record_stats=False)
        torch.xpu.synchronize(0)
        print("ROG Triton MoE kernels warmed and ready.", flush=True)

    def _record_loc(self, layer: int, eid: int) -> tuple[int, int]:
        lay = self.layer_layouts[layer]
        rs = lay["record_stride"]
        return lay["base_offset"] + (eid // self.num_shards) * rs, rs

    @staticmethod
    def _pread_aligned(fd: int, buf_slice: memoryview, offset: int, length: int) -> None:
        done = 0
        while done < length:
            n = os.preadv(fd, [buf_slice[done:length]], offset + done)
            if n <= 0:
                raise EOFError(f"Short preadv at {offset + done}: {done}/{length}")
            done += n

    def _pack_record_into_vram_slot(self, layer: int, rec_tensor: torch.Tensor, slot_idx: int) -> None:
        lay = self.layer_layouts[layer]
        gb, gp = lay["gate"]["bytes"], lay["gate"]["pad"]
        ub, up = lay["up"]["bytes"], lay["up"]["pad"]
        db = lay["down"]["bytes"]
        g_rows = lay["gate"]["rows"]
        dq = int(lay["down"]["qtype"])
        gu_dst = self.gu_slabs[dq][slot_idx]
        dn_dst = self.dn_slabs[dq][slot_idx]
        gu_dst[:g_rows].view(-1).copy_(rec_tensor[:gb], non_blocking=True)
        gu_dst[g_rows:].view(-1).copy_(rec_tensor[gp : gp + ub], non_blocking=True)
        dn_dst.view(-1).copy_(rec_tensor[gp + up : gp + up + db], non_blocking=True)

    def _demote_vram_to_ram(self, dq: int, evicted_key: tuple[int, int], vslot: int) -> None:
        if self.ram_tensor is None or self.num_ram_slots <= 0:
            return
        if evicted_key in self.ram_lru:
            self.ram_lru.move_to_end(evicted_key)
            return
        lay = self.layer_layouts[evicted_key[0]]
        gb = lay["gate"]["bytes"]
        ub = lay["up"]["bytes"]
        db = lay["down"]["bytes"]
        g_rows = lay["gate"]["rows"]
        g_u = self.max_gate_bytes + self.max_up_bytes
        rslot, _ = self.ram_lru.insert_or_evict(evicted_key, self.free_ram_slots)
        dst_r = self.ram_tensor[rslot]
        gu_src = self.gu_slabs[dq][vslot]
        dn_src = self.dn_slabs[dq][vslot]
        dst_r[:gb].copy_(gu_src[:g_rows].view(-1), non_blocking=False)
        dst_r[self.max_gate_bytes : self.max_gate_bytes + ub].copy_(
            gu_src[g_rows:].view(-1), non_blocking=False
        )
        dst_r[g_u : g_u + db].copy_(dn_src.view(-1), non_blocking=False)

    def _promote_to_vram(self, layer: int, eid: int, rec_tensor: torch.Tensor) -> int:
        dq = int(self.layer_layouts[layer]["down"]["qtype"])
        lru = self.vram_lrus[dq]
        key = (layer, eid)
        existing = lru.get(key)
        if existing is not None:
            lru.move_to_end(key)
            return existing
        slot_idx, evicted_k = lru.insert_or_evict(key, self.free_vram_slots[dq])
        if evicted_k is not None:
            self._demote_vram_to_ram(dq, evicted_k, slot_idx)
        self._pack_record_into_vram_slot(layer, rec_tensor, slot_idx)
        self.promotions += 1
        return slot_idx

    def _wait_inflight(self) -> None:
        for fut in self.inflight:
            fut.result()
        self.inflight.clear()

    def _cursor_worker(self, fd: int, jobs: list[tuple[int, int, int]]) -> None:
        mv = memoryview(self.dma_np)
        for dma_slot, off, rs in jobs:
            try:
                base = dma_slot * self.dma_stride
                self._pread_aligned(fd, mv[base : base + rs], off, rs)
            except BaseException as exc:
                self.dma_errors[dma_slot] = exc
            finally:
                self.dma_events[dma_slot].set()

    def execute(
        self,
        layer: int,
        eids: list[int],
        weights: list[float],
        x_dev: torch.Tensor,
        *,
        next_layer: int = -1,
        next_eids: list[int] | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        # Ultra-lean top-of-function fast path when all Shard-2 experts hit VRAM and no I/O is pending!
        if not self.inflight and next_eids is None:
            gu_rows, d_rows_f, g_qt_f, d_qt_f = self._fast_lay[layer]
            if not eids:
                return torch.zeros((1, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            lru_f = self.vram_lrus[d_qt_f]
            all_hit = True
            for idx, eid in enumerate(eids):
                vslot = lru_f.get((layer, eid))
                if vslot is None:
                    all_hit = False
                    break
                self.e_np[idx] = vslot
            if all_hit:
                if self.bank_maps[0] or self.bank_maps[1]:
                    self.bank_maps[0].clear()
                    self.bank_maps[1].clear()
                slots = len(eids)
                for eid in eids:
                    lru_f.move_to_end((layer, eid))
                if record_stats:
                    self.vram_hits += slots
                for k_i, w_val in enumerate(weights):
                    self.w_np[k_i, 0] = w_val
                if x_dev.data_ptr() == self.x_dev_packed.data_ptr():
                    self.in_pack_dev.copy_(self.in_pack_pin, non_blocking=True)
                else:
                    self.e_dev[:slots].copy_(self.e_pin[:slots], non_blocking=True)
                    self.w_dev[:slots].copy_(self.w_pin[:slots], non_blocking=True)
                s_tbl, _unused_e, p_tbl = self.exact_tables[slots]
                gu_out = fast_ggml_moe_a8_triton(
                    x_dev, self.gu_slabs[d_qt_f], s_tbl, self.e_dev[:slots], p_tbl,
                    g_qt_f, gu_rows, slots, 1,
                )
                act = fast_clamped_swiglu_split(gu_out, self.swiglu_limit)
                down = fast_ggml_moe_a8_triton(
                    act, self.dn_slabs[d_qt_f], s_tbl, self.e_dev[:slots], p_tbl,
                    d_qt_f, d_rows_f, 1, slots,
                )
                return fast_weighted_expert_sum(down, self.w_dev[:slots, 0], torch.bfloat16)

        self._wait_inflight()
        lay = self.layer_layouts[layer]
        gb, gp = lay["gate"]["bytes"], lay["gate"]["pad"]
        ub, up = lay["up"]["bytes"], lay["up"]["pad"]
        db = lay["down"]["bytes"]
        g_rows, g_rb, g_qt = lay["gate"]["rows"], lay["gate"]["row_bytes"], lay["gate"]["qtype"]
        u_rows, u_rb, u_qt = lay["up"]["rows"], lay["up"]["row_bytes"], lay["up"]["qtype"]
        d_rows, d_rb, d_qt = lay["down"]["rows"], lay["down"]["row_bytes"], lay["down"]["qtype"]

        bank = layer % 2
        bank_base = bank * self.slots_per_bank
        prev_map = self.bank_maps[bank]
        wanted = set(eids)

        kept_map: dict[tuple[int, int], int] = {}
        used_dma: set[int] = set()
        for key, dslot in prev_map.items():
            if key[0] == layer and key[1] in wanted and self.dma_errors[dslot] is None:
                kept_map[key] = dslot
                used_dma.add(dslot)
                if record_stats:
                    self.prefetch_hits += 1

        free_dma = [s for s in range(bank_base, bank_base + self.slots_per_bank) if s not in used_dma]
        io_jobs: list[tuple[int, int, int]] = []
        lru = self.vram_lrus[d_qt]

        # Pin all current-layer VRAM hits to MRU tail up front so cold promotions
        # in the same batch can never evict a sibling hit at the LRU head!
        for eid in eids:
            key = (layer, eid)
            if key in lru:
                lru.move_to_end(key)
                continue
            if key in self.ram_lru:
                self.ram_lru.move_to_end(key)
                continue
            if key in kept_map:
                continue
            dslot = free_dma.pop(0)
            self.dma_events[dslot].clear()
            self.dma_errors[dslot] = None
            off, rs = self._record_loc(layer, eid)
            io_jobs.append((dslot, off, rs))
            kept_map[key] = dslot
            if record_stats:
                self.cold_reads += 1
        self.bank_maps[bank] = kept_map

        # Enqueue speculative L+1 Shard-2 prefetch behind urgent current-layer misses
        next_bank = (layer + 1) % 2
        next_map: dict[tuple[int, int], int] = {}
        if (
            next_eids
            and 0 <= next_layer < self.layers
            and len(next_eids) <= self.slots_per_bank
        ):
            ndq = int(self.layer_layouts[next_layer]["down"]["qtype"])
            nlru = self.vram_lrus[ndq]
            n_base = next_bank * self.slots_per_bank
            nslot = n_base
            for neid in next_eids:
                nkey = (next_layer, neid)
                if nkey in nlru or nkey in self.ram_lru:
                    continue
                self.dma_events[nslot].clear()
                self.dma_errors[nslot] = None
                noff, nrs = self._record_loc(next_layer, neid)
                io_jobs.append((nslot, noff, nrs))
                next_map[nkey] = nslot
                nslot += 1
        self.bank_maps[next_bank] = next_map

        if io_jobs:
            n_c = len(self.fds)
            for idx, fd in enumerate(self.fds):
                sub = io_jobs[idx::n_c]
                if sub:
                    self.inflight.append(self.executor.submit(self._cursor_worker, fd, sub))

        if not eids:
            return torch.zeros((1, self.hidden_size), dtype=torch.float32, device=self.device)

        slots = len(eids)
        gu_slab = self.gu_slabs[d_qt]
        dn_slab = self.dn_slabs[d_qt]
        tail_base = lru.capacity

        # ZERO-COPY IN-PLACE INDEXING: VRAM hits just write their slot integer (4 bytes)!
        ram_items: list[tuple[int, int, torch.Tensor]] = []
        cold_items: list[tuple[int, int, torch.Tensor]] = []
        for idx, eid in enumerate(eids):
            key = (layer, eid)
            vslot = lru.get(key)
            if vslot is not None:
                if record_stats:
                    self.vram_hits += 1
                self.e_np[idx] = vslot
            elif self.ram_tensor is not None and key in self.ram_lru:
                rslot = self.ram_lru.pop(key)
                assert rslot is not None
                ram_copy = self.ram_tensor[rslot].clone()
                self.free_ram_slots.append(rslot)
                if record_stats:
                    self.ram_hits += 1
                ram_items.append((idx, eid, ram_copy))
            else:
                dslot = kept_map[key]
                self.dma_events[dslot].wait()
                err = self.dma_errors[dslot]
                if err is not None:
                    raise err
                base = dslot * self.dma_stride
                rec_t = self.dma_tensor[base : base + lay["record_stride"]]
                cold_items.append((idx, eid, rec_t))

        if ram_items:
            gb = lay["gate"]["bytes"]
            ub = lay["up"]["bytes"]
            db = lay["down"]["bytes"]
            g_u_max = self.max_gate_bytes + self.max_up_bytes
            for idx, eid, ram_copy in ram_items:
                key = (layer, eid)
                pslot, evicted_k = lru.insert_or_evict(key, self.free_vram_slots[d_qt])
                if evicted_k is not None:
                    self._demote_vram_to_ram(d_qt, evicted_k, pslot)
                gu_slab[pslot, :g_rows].view(-1).copy_(ram_copy[:gb], non_blocking=False)
                gu_slab[pslot, g_rows:].view(-1).copy_(ram_copy[self.max_gate_bytes : self.max_gate_bytes + ub], non_blocking=False)
                dn_slab[pslot].view(-1).copy_(ram_copy[g_u_max : g_u_max + db], non_blocking=False)
                self.promotions += 1
                self.e_np[idx] = pslot

        for idx, eid, rec_t in cold_items:
            if record_stats and lru.capacity > 0:
                pslot = self._promote_to_vram(layer, eid, rec_t)
                self.e_np[idx] = pslot
            else:
                tslot = tail_base + idx
                self._pack_record_into_vram_slot(layer, rec_t, tslot)
                self.e_np[idx] = tslot

        for k_i, w_val in enumerate(weights):
            self.w_np[k_i, 0] = w_val
        if x_dev.data_ptr() == self.x_dev_packed.data_ptr():
            self.in_pack_dev.copy_(self.in_pack_pin, non_blocking=True)
        else:
            self.e_dev[:slots].copy_(self.e_pin[:slots], non_blocking=True)
            self.w_dev[:slots].copy_(self.w_pin[:slots], non_blocking=True)

        s_tbl, _unused_e, p_tbl = self.exact_tables[slots]
        gu_out = fast_ggml_moe_a8_triton(
            x_dev, gu_slab, s_tbl, self.e_dev[:slots], p_tbl, g_qt, g_rows + u_rows, slots, 1
        )
        act = fast_clamped_swiglu_split(gu_out, self.swiglu_limit)
        down = fast_ggml_moe_a8_triton(
            act, dn_slab, s_tbl, self.e_dev[:slots], p_tbl, d_qt, d_rows, 1, slots
        )
        return fast_weighted_expert_sum(down, self.w_dev[:slots, 0], torch.bfloat16)

    def stats(self) -> dict[str, int]:
        return {
            "vram_slots": self.num_vram_slots,
            "vram_resident": sum(len(l) for l in self.vram_lrus.values()),
            "ram_slots": self.num_ram_slots,
            "ram_resident": len(self.ram_lru),
            "vram_hits": self.vram_hits,
            "ram_hits": self.ram_hits,
            "prefetch_hits": self.prefetch_hits,
            "cold_reads": self.cold_reads,
            "promotions": self.promotions,
        }

    def reset_stats(self) -> None:
        self.vram_hits = 0
        self.ram_hits = 0
        self.prefetch_hits = 0
        self.cold_reads = 0
        self.promotions = 0


HDR_FMT = "<BHBhB"
HDR_LEN = struct.calcsize(HDR_FMT)


TCP_QUICKACK = getattr(socket, "TCP_QUICKACK", 12)


def _enable_quickack(conn: socket.socket) -> None:
    if os.name != "nt":
        try:
            conn.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
        except OSError:
            pass


SO_BUSY_POLL = getattr(socket, "SO_BUSY_POLL", 46)


def serve_client(conn: socket.socket, engine: RogShardMoEEngine, key: bytes | None) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if os.name != "nt":
        try:
            conn.setsockopt(socket.SOL_SOCKET, SO_BUSY_POLL, 50)
        except OSError:
            pass
    _enable_quickack(conn)
    if not server_handshake(conn, key):
        conn.close()
        return

    pin_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
    x_bytes = engine.hidden_size * 2  # BF16 input activation [1, hidden_size]
    has_packed = hasattr(engine, "in_pack_pin") and hasattr(engine, "x_dev_packed")
    if has_packed:
        x_mv = memoryview(engine.in_pack_pin[:x_bytes].numpy()).cast("B")
        x_dev = engine.x_dev_packed
    else:
        x_pin = torch.empty((1, engine.hidden_size), dtype=torch.uint16, device="cpu", pin_memory=pin_ok)
        x_mv = memoryview(x_pin.numpy()).cast("B")
        x_dev = torch.empty((1, engine.hidden_size), dtype=torch.bfloat16, device=engine.device)
    out_pin = torch.empty((1, engine.hidden_size), dtype=torch.uint16, device="cpu", pin_memory=pin_ok)
    out_mv = memoryview(out_pin.numpy()).cast("B")
    rx_buf = bytearray(HDR_LEN + 64 + x_bytes)
    rx_mv = memoryview(rx_buf)
    rx_len = 0

    def ensure_rx(need: int) -> None:
        nonlocal rx_len
        while rx_len < need:
            r = conn.recv_into(rx_mv[rx_len:])
            if not r:
                raise ConnectionError("Peer closed socket")
            rx_len += r

    while True:
        try:
            ensure_rx(HDR_LEN)
        except ConnectionError:
            break
        cmd, layer, k, next_layer, nk = struct.unpack_from(HDR_FMT, rx_buf, 0)
        if cmd == CMD_EXEC:
            var_len = k * 6 + nk * 2
            body_len = var_len + (x_bytes if k > 0 else 0)
            total_need = HDR_LEN + body_len
            if rx_len < total_need:
                ensure_rx(total_need)
            _enable_quickack(conn)
            if k > 0:
                x_mv[:] = rx_mv[HDR_LEN + var_len : total_need]
                if not has_packed:
                    x_dev.copy_(x_pin.view(torch.bfloat16), non_blocking=pin_ok)
                eids = list(struct.unpack_from(f"<{k}H", rx_buf, HDR_LEN))
                weights = list(struct.unpack_from(f"<{k}f", rx_buf, HDR_LEN + k * 2))
            else:
                eids = []
                weights = []
            next_eids = (
                list(struct.unpack_from(f"<{nk}H", rx_buf, HDR_LEN + k * 6))
                if nk > 0
                else None
            )
            if rx_len > total_need:
                rem = rx_len - total_need
                rx_mv[:rem] = rx_mv[total_need:rx_len]
                rx_len = rem
            else:
                rx_len = 0
            out_gpu = engine.execute(
                layer, eids, weights, x_dev, next_layer=next_layer, next_eids=next_eids
            )
            if k > 0:
                out_bf16 = out_gpu if out_gpu.dtype == torch.bfloat16 else out_gpu.to(torch.bfloat16)
                out_pin.copy_(out_bf16.view(torch.uint16))
                conn.sendall(out_mv)
            else:
                conn.sendall(b"\x00")
        elif cmd == CMD_PING:
            rx_mv[: rx_len - HDR_LEN] = rx_mv[HDR_LEN:rx_len]
            rx_len -= HDR_LEN
            conn.sendall(b"PONG")
        elif cmd == CMD_STATS:
            rx_mv[: rx_len - HDR_LEN] = rx_mv[HDR_LEN:rx_len]
            rx_len -= HDR_LEN
            raw = json.dumps(engine.stats()).encode("utf-8")
            conn.sendall(struct.pack("<I", len(raw)) + raw)
        elif cmd == CMD_RESET_STATS:
            rx_mv[: rx_len - HDR_LEN] = rx_mv[HDR_LEN:rx_len]
            rx_len -= HDR_LEN
            engine.reset_stats()
            conn.sendall(b"OK")
        else:
            raise ValueError(f"Unknown command byte: {cmd}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--host", default="10.10.10.2")
    ap.add_argument("--port", type=int, default=50055)
    ap.add_argument("--key-file", default="")
    ap.add_argument("--vram-gib", type=float, default=20.5)
    ap.add_argument("--ram-gib", type=float, default=8.0)
    ap.add_argument("--cursors", type=int, default=3)
    args = ap.parse_args()

    key: bytes | None = None
    if args.key_file:
        key = bytes.fromhex(Path(args.key_file).read_text(encoding="utf-8").strip())
        if len(key) != 32:
            raise ValueError("Key must be 32 bytes (64 hex chars)")

    engine = RogShardMoEEngine(
        args.manifest,
        args.shard,
        vram_budget_bytes=int(args.vram_gib * 1024**3),
        ram_budget_bytes=int(args.ram_gib * 1024**3),
        cursors=args.cursors,
    )
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"ROG MoE RPC daemon listening on {args.host}:{args.port} (HMAC={'on' if key else 'off'})", flush=True)
    while True:
        conn, addr = srv.accept()
        print(f"Client connected from {addr}", flush=True)
        try:
            serve_client(conn, engine, key)
        except Exception as exc:
            print(f"Client session error: {exc!r}", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
