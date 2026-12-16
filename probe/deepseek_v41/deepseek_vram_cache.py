"""Staticness-ranked multi-XPU VRAM residency for DeepSeek V4.1 GGUF weights."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from typing import TYPE_CHECKING

import gguf
import numpy as np
import torch

from deepseek_cursor_pool import ALIGNMENT, open_readonly_cursor, pread_win32
from server.qwen4_int8_guard import LOADING_COMMIT_FLOOR, PHYSICAL_FLOOR, memory

if TYPE_CHECKING:
    from deepseek_gguf_paging import BoundedGGUFReader


DEFAULT_MIN_VRAM_FREE_BYTES = 4 * 1024**3


class VRAMWeightCache:
    """Packs static dense weights then highest-staticness routed experts into XPU VRAM."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        *,
        budget_bytes: int,
        primary_device: int = 0,
        expert_devices: tuple[int, ...] | None = None,
        min_vram_free_bytes: int = DEFAULT_MIN_VRAM_FREE_BYTES,
        min_commit_bytes: int = LOADING_COMMIT_FLOOR,
        min_physical_bytes: int = PHYSICAL_FLOOR,
        expert_prior_hits: dict[tuple[int, int], float] | None = None,
        skip_tier1: bool = False,
    ) -> None:
        if budget_bytes < 0 or min_vram_free_bytes < 0:
            raise ValueError("VRAM budget and free-memory floor must be nonnegative")
        self.pager = pager
        self.budget_bytes = budget_bytes
        self.primary_device = primary_device
        if expert_devices is None:
            count = torch.xpu.device_count()
            expert_devices = (0, 1) if count >= 2 else (primary_device,)
        self.expert_devices = () if skip_tier1 else expert_devices
        self.min_vram_free_bytes = min_vram_free_bytes
        self.min_commit_bytes = min_commit_bytes
        self.min_physical_bytes = min_physical_bytes

        self.f32_cpu: dict[str, np.ndarray] = {}
        self.f32_xpu: dict[tuple[str, int], torch.Tensor] = {}
        self.mhc_xpu: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.dense_q_xpu: dict[str, torch.Tensor] = {}
        # Maps (layer, expert_id) -> (device_idx, {"gate": t, "up": t, "down": t})
        self.experts_xpu: dict[tuple[int, int], tuple[int, dict[str, torch.Tensor]]] = {}
        self.free_floor_bytes: dict[int, int] = {}

        self.used_bytes = 0
        self.dense_bytes = 0
        self.expert_bytes = 0
        self.dense_hits = 0
        self.expert_hits = 0

        if budget_bytes > 0:
            self._populate(expert_prior_hits)
            self.refresh_free_floors()

    def refresh_free_floors(self, safety_margin_bytes: int = 256 * 1024**2) -> None:
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            return
        self.free_floor_bytes = {
            idx: max(0, torch.xpu.mem_get_info(idx)[0] - safety_margin_bytes)
            for idx in range(torch.xpu.device_count())
        }

    def _can_allocate(self, device_idx: int, nbytes: int) -> bool:
        if self.used_bytes + nbytes > self.budget_bytes:
            return False
        available_commit, available_physical = memory()
        if (
            available_commit < self.min_commit_bytes + nbytes
            or available_physical < self.min_physical_bytes
        ):
            return False
        free_vram, _ = torch.xpu.mem_get_info(device_idx)
        return free_vram >= self.min_vram_free_bytes + nbytes

    def _load_matrix_to_xpu(self, name: str, device_idx: int) -> torch.Tensor:
        tensor = self.pager.tensors[name]
        rows, row_bytes = tensor.data.shape
        dev = torch.device("xpu", device_idx)
        with torch.xpu.device(device_idx):
            dst = torch.empty((rows, row_bytes), dtype=torch.uint8, device=dev)
            step = max(1, (32 * 1024**2) // row_bytes)
            for start in range(0, rows, step):
                count = min(step, rows - start)
                chunk = self.pager.read_matrix_rows(name, start, count)
                dst[start : start + count].copy_(torch.from_numpy(chunk))
        return dst

    def _populate(self, expert_prior_hits: dict[tuple[int, int], float] | None) -> None:
        import time as _time

        t_start = _time.perf_counter()
        dev0 = torch.device("xpu", self.primary_device)

        # Build unified Tier-0 static candidate list ranked by hits_per_token / byte
        # Each item: (-density, nbytes, kind, key)
        tier0: list[tuple[float, int, str, object]] = []

        # 1. Small F32 norms, sinks, biases, gates (hit every token, tiny bytes -> highest density)
        for name, tensor in self.pager.tensors.items():
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                hits = 1.0
                if name.endswith("exp_probs_b_vl.bias"):
                    continue
                tier0.append((-hits / max(1, tensor.n_bytes), tensor.n_bytes, "f32", name))

        # 2. Grouped mHC triples (fn + scale + base, 1 hit/token per branch)
        layers = int(self.pager.reader.fields["deepseek41.block_count"].contents())
        for layer in range(layers):
            for branch in ("attn", "ffn"):
                prefix = f"blk.{layer}.hc_{branch}_"
                fn_name = prefix + "fn.weight"
                if fn_name in self.pager.tensors:
                    nbytes = (
                        self.pager.tensors[fn_name].n_bytes
                        + self.pager.tensors[prefix + "scale.weight"].n_bytes
                        + self.pager.tensors[prefix + "base.weight"].n_bytes
                    )
                    tier0.append((-1.0 / nbytes, nbytes, "mhc", (layer, branch)))

        # 3. Static Q4_K / Q6_K dense matrices (attention, indexer, compressor, shexp, engram_kv, output, token_embd)
        for name, tensor in self.pager.tensors.items():
            if name.endswith("exps.weight") or name == "per_layer_token_embd.weight":
                continue
            if ".hc_attn_fn." in name or ".hc_ffn_fn." in name:
                continue
            if tensor.tensor_type not in (
                gguf.GGMLQuantizationType.Q4_K,
                gguf.GGMLQuantizationType.Q6_K,
            ):
                continue
            if name == "output.weight":
                hits = 0.75
            elif name == "token_embd.weight":
                # Only 1 row read per token, so rank after full-matrix projections
                hits = 0.25
            else:
                hits = 1.0
            tier0.append((-hits / tensor.n_bytes, tensor.n_bytes, "qmat", name))

        tier0.sort(key=lambda item: (item[0], item[1], str(item[3])))

        with torch.xpu.device(self.primary_device):
            for _neg_density, nbytes, kind, key in tier0:
                if kind == "f32":
                    name = str(key)
                    cpu_only = name.endswith(("ffn_gate_inp.weight", "exp_probs_b.bias"))
                    cost = nbytes if cpu_only else nbytes * 2
                    if not self._can_allocate(self.primary_device, cost):
                        continue
                    arr = self.pager.read_f32_tensor(name)
                    self.f32_cpu[name] = arr
                    if not cpu_only:
                        self.f32_xpu[(name, self.primary_device)] = torch.from_numpy(arr).to(dev0)
                    self.used_bytes += cost
                    self.dense_bytes += cost
                elif kind == "mhc":
                    layer, branch = key  # type: ignore[misc]
                    prefix = f"blk.{layer}.hc_{branch}_"
                    fn_tensor = self.pager.tensors[prefix + "fn.weight"]
                    width = int(fn_tensor.shape[0])
                    fp32_bytes = 24 * width * 4
                    if not self._can_allocate(self.primary_device, fp32_bytes):
                        continue
                    from vllm_gguf_plugin.ops import ggml_dequantize

                    fn_pack = torch.from_numpy(
                        self.pager.read_matrix_rows(prefix + "fn.weight", 0, 24)
                    ).to(dev0)
                    fn_fp32 = ggml_dequantize(
                        fn_pack, fn_tensor.tensor_type, 24, width, torch.float32
                    )
                    del fn_pack
                    sc_arr = self.f32_cpu.get(prefix + "scale.weight")
                    if sc_arr is None:
                        sc_arr = self.pager.read_f32_tensor(prefix + "scale.weight")
                    bs_arr = self.f32_cpu.get(prefix + "base.weight")
                    if bs_arr is None:
                        bs_arr = self.pager.read_f32_tensor(prefix + "base.weight")
                    sc = torch.from_numpy(sc_arr).to(dev0)
                    bs = torch.from_numpy(bs_arr).to(dev0)
                    self.mhc_xpu[(layer, branch)] = (fn_fp32, sc, bs)
                    self.used_bytes += fp32_bytes
                    self.dense_bytes += fp32_bytes
                elif kind == "qmat":
                    name = str(key)
                    if not self._can_allocate(self.primary_device, nbytes):
                        continue
                    w = self._load_matrix_to_xpu(name, self.primary_device)
                    self.dense_q_xpu[name] = w
                    self.used_bytes += w.numel()
                    self.dense_bytes += w.numel()

        with torch.xpu.device(self.primary_device):
            for l in range(layers):
                qa_name = f"blk.{l}.attn_q_a.weight"
                kv_name = f"blk.{l}.attn_kv.weight"
                qa_w = self.dense_q_xpu.get(qa_name)
                kv_w = self.dense_q_xpu.get(kv_name)
                if qa_w is not None and kv_w is not None and qa_w.shape[1] == kv_w.shape[1]:
                    if self._can_allocate(self.primary_device, qa_w.numel() + kv_w.numel()):
                        fused_qkv = torch.cat((qa_w, kv_w), dim=0)
                        qa_rows = qa_w.shape[0]
                        self.dense_q_xpu[f"blk.{l}._fused_q_a_kv.weight"] = fused_qkv
                        self.dense_q_xpu[qa_name] = fused_qkv[:qa_rows]
                        self.dense_q_xpu[kv_name] = fused_qkv[qa_rows:]
                        del qa_w, kv_w

        torch.xpu.synchronize(self.primary_device)

        # Tier 1: High-staticness Routed Experts across all configured expert_devices (e.g. B65 + B60)
        if not self.expert_devices:
            return
        n_experts = int(self.pager.reader.fields["deepseek41.expert_count"].contents())
        used_per_tok = int(self.pager.reader.fields["deepseek41.expert_used_count"].contents())
        uniform_prior = used_per_tok / max(1, n_experts)

        layer_expert_bytes = [
            sum(
                self.pager.tensors[f"blk.{l}.ffn_{p}_exps.weight"].data[0].nbytes
                for p in ("gate", "up", "down")
            )
            for l in range(layers)
        ]

        tier1: list[tuple[float, int, int, int]] = []
        for l in range(layers):
            ebytes = layer_expert_bytes[l]
            gate_arr = self.f32_cpu.get(f"blk.{l}.ffn_gate_inp.weight")
            bias_arr = self.f32_cpu.get(f"blk.{l}.exp_probs_b.bias")
            if gate_arr is not None and bias_arr is not None and gate_arr.shape[0] == n_experts:
                w_norm = np.linalg.norm(gate_arr, axis=1)
                intrinsic = np.sqrt(np.logaddexp(0.0, 0.5 * w_norm)) + bias_arr
                # Shift nonnegative so higher intrinsic router score always increases density
                intrinsic = intrinsic - float(intrinsic.min()) + uniform_prior
            else:
                intrinsic = np.full((n_experts,), uniform_prior, dtype=np.float64)
            for eid in range(n_experts):
                prior = float(intrinsic[eid])
                if expert_prior_hits is not None:
                    prior += float(expert_prior_hits.get((l, eid), 0.0))
                tier1.append((-prior / ebytes, eid, l, ebytes))
        tier1.sort()

        # Select winners by staticness rank, balancing across expert_devices, then sort by file offset!
        sim_free = {
            dev_idx: max(0, torch.xpu.mem_get_info(dev_idx)[0] - self.min_vram_free_bytes)
            for dev_idx in self.expert_devices
        }
        avail_commit, avail_phys = memory()
        commit_left = max(0, avail_commit - self.min_commit_bytes)
        budget_left = max(0, self.budget_bytes - self.used_bytes)
        planned: list[tuple[int, int, int, int]] = []  # (layer, eid, target_dev, ebytes)
        if avail_phys >= self.min_physical_bytes:
            for _neg_density, eid, layer, ebytes in tier1:
                if ebytes > budget_left or ebytes > commit_left:
                    break
                best_dev = max(sim_free, key=lambda d: sim_free[d])
                if sim_free[best_dev] < ebytes:
                    break
                sim_free[best_dev] -= ebytes
                budget_left -= ebytes
                commit_left -= ebytes
                planned.append((layer, eid, best_dev, ebytes))

        # Sort selected experts by (layer, eid) so GGUF reads sweep monotonically forward on disk
        planned.sort(key=lambda item: (item[0], item[1]))

        # Use unbuffered direct cursor when backed by a real Windows file so VRAM loads never pollute OS RAM cache!
        unbuf_handle: int | None = None
        unbuf_ptr = 0
        unbuf_np: np.ndarray | None = None
        gguf_file = getattr(self.pager, "_initial_file", None)
        gguf_name = getattr(gguf_file, "name", None)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None
        if planned and os.name == "nt" and isinstance(gguf_name, str) and os.path.isfile(gguf_name):
            max_p = max(
                self.pager.tensors[f"blk.{l}.ffn_{p}_exps.weight"].data[0].nbytes
                for l in range(layers)
                for p in ("gate", "up", "down")
            )
            buf_len = ((max_p + 2 * ALIGNMENT) // ALIGNMENT) * ALIGNMENT
            k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
            k32.VirtualAlloc.restype = ctypes.c_void_p
            k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            unbuf_ptr = k32.VirtualAlloc(None, buf_len, 0x3000, 0x04)
            if unbuf_ptr:
                unbuf_handle = open_readonly_cursor(gguf_name, unbuffered=True)
                unbuf_np = np.ctypeslib.as_array((ctypes.c_uint8 * buf_len).from_address(unbuf_ptr))

        try:
            for layer, eid, best_dev, ebytes in planned:
                if not self._can_allocate(best_dev, ebytes):
                    break
                dev = torch.device("xpu", best_dev)
                triple: dict[str, torch.Tensor] = {}
                with torch.xpu.device(best_dev):
                    for part in ("gate", "up", "down"):
                        tname = f"blk.{layer}.ffn_{part}_exps.weight"
                        if unbuf_handle is not None and unbuf_np is not None:
                            tensor = self.pager.tensors[tname]
                            size = tensor.data[0].nbytes
                            start = tensor.data_offset + eid * size
                            aligned_off = (start // ALIGNMENT) * ALIGNMENT
                            skip = start - aligned_off
                            read_len = ((skip + size + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
                            pread_win32(unbuf_handle, aligned_off, unbuf_ptr, read_len, min_bytes=skip + size)
                            view = unbuf_np[skip : skip + size].reshape((1, *tensor.data.shape[1:]))
                            dst_t = torch.empty(view.shape, dtype=torch.uint8, device=dev)
                            dst_t.copy_(torch.from_numpy(view))
                            triple[part] = dst_t
                        else:
                            packed = self.pager.read_experts(tname, [eid])
                            triple[part] = torch.from_numpy(packed).to(dev)
                self.experts_xpu[(layer, eid)] = (best_dev, triple)
                self.used_bytes += ebytes
                self.expert_bytes += ebytes
        finally:
            if unbuf_handle is not None and k32 is not None:
                k32.CloseHandle(unbuf_handle)
            if unbuf_ptr and k32 is not None:
                k32.VirtualFree(ctypes.c_void_p(unbuf_ptr), 0, 0x8000)

        for dev_idx in self.expert_devices:
            torch.xpu.synchronize(dev_idx)

        per_dev_experts = {
            d: sum(1 for dev, _ in self.experts_xpu.values() if dev == d)
            for d in self.expert_devices
        }
        print(
            f"VRAMWeightCache ready in {_time.perf_counter() - t_start:.2f}s: "
            f"total={self.used_bytes / 1024**3:.2f} GiB "
            f"(dense={self.dense_bytes / 1024**3:.2f} GiB [{len(self.dense_q_xpu)} qmats, "
            f"{len(self.mhc_xpu)} mhc, {len(self.f32_cpu)} f32], "
            f"experts={self.expert_bytes / 1024**3:.2f} GiB {per_dev_experts})",
            flush=True,
        )

    def get_f32_cpu(self, name: str) -> np.ndarray | None:
        return self.f32_cpu.get(name)

    def get_f32_xpu(self, name: str, device_idx: int) -> torch.Tensor | None:
        tensor = self.f32_xpu.get((name, device_idx))
        if tensor is not None:
            return tensor
        cpu_arr = self.f32_cpu.get(name)
        if cpu_arr is not None and device_idx == self.primary_device:
            with torch.xpu.device(device_idx):
                tensor = torch.from_numpy(cpu_arr).to(torch.device("xpu", device_idx))
            self.f32_xpu[(name, device_idx)] = tensor
            return tensor
        return None

    def get_mhc(self, layer: int, branch: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        return self.mhc_xpu.get((layer, branch))

    def get_dense_matrix(self, name: str) -> torch.Tensor | None:
        w = self.dense_q_xpu.get(name)
        if w is not None:
            self.dense_hits += 1
        return w

    def has_expert(self, layer: int, expert_id: int) -> bool:
        return (layer, expert_id) in self.experts_xpu

    def expert_device(self, layer: int, expert_id: int) -> int | None:
        entry = self.experts_xpu.get((layer, expert_id))
        return None if entry is None else entry[0]

    def get_expert_projection(
        self, layer: int, name: str, expert_id: int, device_idx: int
    ) -> torch.Tensor | None:
        entry = self.experts_xpu.get((layer, expert_id))
        if entry is None or entry[0] != device_idx:
            return None
        if name.endswith(".ffn_gate_exps.weight"):
            part = "gate"
        elif name.endswith(".ffn_up_exps.weight"):
            part = "up"
        elif name.endswith(".ffn_down_exps.weight"):
            part = "down"
        else:
            return None
        self.expert_hits += 1
        return entry[1][part]

    def clear(self) -> None:
        self.f32_cpu.clear()
        self.f32_xpu.clear()
        self.mhc_xpu.clear()
        self.dense_q_xpu.clear()
        self.experts_xpu.clear()
        self.used_bytes = 0
        self.dense_bytes = 0
        self.expert_bytes = 0
