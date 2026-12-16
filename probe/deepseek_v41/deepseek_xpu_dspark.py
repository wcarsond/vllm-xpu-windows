"""Native XPU DSpark (mtp.0..2) block-speculative drafter for DeepSeek V4.1 Flash."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from deepseek_triton_moe_fast import (
    fast_apply_rotary_qkv_multi,
    fast_clamped_swiglu_split,
    fast_ggml_mul_mat_vec_a8,
    pack_multi_tok_moe_tables_cpu,
)
from deepseek_xpu_attention import _cached_layout, _cached_scalars, _get_rotary_table_or_vec, _normalize
from deepseek_xpu_model_io import embed_tokens_multi
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from deepseek_gguf_paging import BoundedGGUFReader
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.states import RequestState


@triton.jit
def _decode_e2m1(q):
    mag = q & 0x7
    abs_v = tl.where(
        mag < 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag < 6, (mag - 2).to(tl.float32), tl.where(mag == 6, 4.0, 6.0)),
    )
    return tl.where((q & 0x8) != 0, -abs_v, abs_v)


@triton.jit
def _mxfp4_moe_kernel(
    x_ptr,
    w_u8_ptr,
    s_u8_ptr,
    y_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_valid_tokens,
    top_k,
    n_rows,
    num_k_blocks,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_blk = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_token_ids_ptr + offs_blk).to(tl.int64)
    tok_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(tok_mask, offs_out // top_k, 0)

    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if expert < 0:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = offs_n < n_rows
    offs_b = tl.arange(0, 16)

    w_base = w_u8_ptr + expert * stride_we + offs_n[:, None] * stride_wn
    s_base = s_u8_ptr + expert * stride_se + offs_n * stride_sn
    x_row_base = x_ptr + offs_tok[:, None] * stride_xm

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, num_k_blocks):
        sb = tl.load(s_base + kb, mask=n_mask, other=0).to(tl.int32)
        scale = (sb << 23).to(tl.float32, bitcast=True)

        packed = tl.load(w_base + kb * 16 + offs_b[None, :], mask=n_mask[:, None], other=0)
        q_lo = (_decode_e2m1(packed & 0xF) * scale[:, None]).to(tl.bfloat16)
        q_hi = (_decode_e2m1(packed >> 4) * scale[:, None]).to(tl.bfloat16)

        k_even = kb * 32 + 2 * offs_b
        x_ev = tl.load(x_row_base + k_even[None, :] * stride_xk, mask=tok_mask[:, None], other=0.0).to(tl.bfloat16)
        x_od = tl.load(x_row_base + (k_even[None, :] + 1) * stride_xk, mask=tok_mask[:, None], other=0.0).to(tl.bfloat16)

        acc = tl.dot(x_ev, tl.trans(q_lo), acc=acc)
        acc = tl.dot(x_od, tl.trans(q_hi), acc=acc)

    out_ptrs = y_ptr + offs_out[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=tok_mask[:, None] & n_mask[None, :])


def run_mxfp4_moe(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    top_k: int,
    num_valid: int,
    *,
    block_m: int = 8,
    block_n: int = 32,
) -> torch.Tensor:
    n_rows = w_u8.shape[1]
    num_k_blocks = s_u8.shape[2]
    out = torch.empty((num_valid, n_rows), dtype=torch.bfloat16, device=x.device)
    if expert_ids.numel() == 0 or num_valid == 0:
        return out
    grid = (expert_ids.shape[0], triton.cdiv(n_rows, block_n))
    _mxfp4_moe_kernel[grid](
        x,
        w_u8,
        s_u8,
        out,
        sorted_token_ids,
        expert_ids,
        num_valid,
        top_k,
        n_rows,
        num_k_blocks,
        x.stride(0),
        x.stride(1),
        w_u8.stride(0),
        w_u8.stride(1),
        s_u8.stride(0),
        s_u8.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=2,
        num_stages=2,
    )
    return out


def _upcast_e8m0_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    bits = scale_u8.view(torch.uint8).to(torch.int32) << 23
    return bits.view(torch.float32)


def _dequant_fp8_block32_to_bf16(w_fp8: torch.Tensor, s_e8m0: torch.Tensor, dev: torch.device) -> torch.Tensor:
    n, k = w_fp8.shape
    wf = w_fp8.to(dev).to(torch.float32).view(n // 32, 32, k // 32, 32)
    sf = _upcast_e8m0_f32(s_e8m0.to(dev)).view(n // 32, 1, k // 32, 1)
    return (wf * sf).reshape(n, k).to(torch.bfloat16).contiguous()


class _SafetensorShardIndex:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.handles: dict[str, Any] = {}
        self.key_to_file: dict[str, str] = {}
        for p in sorted(glob.glob(str(self.folder / "model-*.safetensors"))):
            sf = safe_open(p, framework="pt", device="cpu")
            fname = os.path.basename(p)
            self.handles[fname] = sf
            for k in sf.keys():
                if k.startswith("mtp."):
                    self.key_to_file[k] = fname

    def get(self, key: str) -> torch.Tensor:
        fname = self.key_to_file[key]
        return self.handles[fname].get_tensor(key)


class DSparkDraftEngine:
    """In-VRAM 3-layer DSpark (mtp.0..2) semi-autoregressive drafter across B65 + B60."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        dspark_dir: str | Path,
        *,
        primary_device: int = 0,
    ) -> None:
        t0 = time.perf_counter()
        self.pager = pager
        self.dev0 = torch.device(f"xpu:{primary_device}")
        self.has_dual = torch.xpu.device_count() >= 2
        self.dev1 = torch.device("xpu:1") if self.has_dual else self.dev0
        self.dspark_dir = Path(dspark_dir)

        cfg_file = self.dspark_dir / "config.json"
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        tcfg = raw_cfg.get("text_config", raw_cfg)
        self.vocab_size = int(tcfg["vocab_size"])
        self.hidden_size = int(tcfg["hidden_size"])
        self.num_layers = int(tcfg.get("num_nextn_predict_layers", 3))
        self.block_size = int(tcfg.get("dspark_block_size", 5))
        self.noise_token_id = int(tcfg.get("dspark_noise_token_id", 128799))
        self.target_layer_ids = tuple(int(x) for x in tcfg.get("dspark_target_layer_ids", [37, 38, 39]))
        self.markov_rank = int(tcfg.get("dspark_markov_rank", 256))
        self.n_experts = int(tcfg.get("dspark_n_routed_experts", 128))
        self.top_k = int(tcfg.get("dspark_num_experts_per_tok", 3))
        self.routed_scale = float(tcfg.get("routed_scaling_factor", 1.5))
        self.swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))
        self.window = int(tcfg.get("sliding_window", 128))
        self.ring_cap = 256
        self.heads = int(tcfg.get("num_attention_heads", 64))
        self.head_dim = int(tcfg.get("head_dim", 512))
        self.rope_dim = int(tcfg.get("qk_rope_head_dim", 64))
        self.q_lora_rank = int(tcfg.get("q_lora_rank", 1280))
        self.o_lora_rank = int(tcfg.get("o_lora_rank", 1024))
        self.o_groups = int(tcfg.get("o_groups", 8))
        self.hc_mult = int(tcfg.get("hc_mult", 4))
        self.hc_eps = float(tcfg.get("hc_eps", 1e-6))
        self.hc_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
        self.rms_eps = float(tcfg.get("rms_norm_eps", 1e-20))

        rope_theta = float(tcfg.get("rope_theta", 10000.0))
        cache_pt = self.dspark_dir / f"dspark_packed_dual{int(self.has_dual)}_v1.pt"

        with torch.xpu.device(self.dev0.index):
            self.dev_freq = 1.0 / (
                rope_theta
                ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32, device=self.dev0) / float(self.rope_dim))
            )

            if cache_pt.is_file():
                blob = torch.load(cache_pt, map_location="cpu", weights_only=True)
                self.main_proj_t = blob["main_proj_t"].to(self.dev0, non_blocking=False)
                self.main_norm_w = blob["main_norm_w"].to(self.dev0, non_blocking=False)
                self.final_norm_w = blob["final_norm_w"].to(self.dev0, non_blocking=False)
                self.markov_w1 = blob["markov_w1"].to(self.dev0, non_blocking=False)
                self.markov_w2_t = blob["markov_w2_t"].to(self.dev0, non_blocking=False)
                self.conf_proj_t = blob["conf_proj_t"].to(self.dev0, non_blocking=False)
                self.layers = []
                devs = (self.dev0, self.dev1) if self.has_dual else (self.dev0,)
                for bl in blob["layers"]:
                    ld: dict[str, Any] = {}
                    for k, v in bl.items():
                        if k in ("w13", "s13", "w2", "s2"):
                            ld[k] = {}
                            for d_i, d_obj in enumerate(devs):
                                with torch.xpu.device(d_obj.index):
                                    ld[k][d_i] = v[d_i].to(d_obj, non_blocking=False)
                        else:
                            ld[k] = v.to(self.dev0, non_blocking=False)
                    self.layers.append(ld)
                del blob
            else:
                reader = _SafetensorShardIndex(self.dspark_dir)
                self.main_proj_t = _dequant_fp8_block32_to_bf16(
                    reader.get("mtp.0.main_proj.weight"),
                    reader.get("mtp.0.main_proj.scale"),
                    self.dev0,
                ).t().contiguous()
                self.main_norm_w = reader.get("mtp.0.main_norm.weight").to(self.dev0, dtype=torch.float32).contiguous()

                self.layers = []
                for s in range(self.num_layers):
                    p = f"mtp.{s}."
                    wqa = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "attn.wq_a.weight"), reader.get(p + "attn.wq_a.scale"), self.dev0
                    )
                    wkv = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "attn.wkv.weight"), reader.get(p + "attn.wkv.scale"), self.dev0
                    )
                    wqa_wkv_t = torch.cat((wqa, wkv), dim=0).t().contiguous()
                    wkv_t = wkv.t().contiguous()
                    del wqa, wkv

                    wqb_t = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "attn.wq_b.weight"), reader.get(p + "attn.wq_b.scale"), self.dev0
                    ).t().contiguous()

                    woa_2d = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "attn.wo_a.weight"), reader.get(p + "attn.wo_a.scale"), self.dev0
                    )
                    woa_bmm = woa_2d.view(self.o_groups, self.o_lora_rank, -1).transpose(1, 2).contiguous()
                    del woa_2d

                    wob_t = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "attn.wo_b.weight"), reader.get(p + "attn.wo_b.scale"), self.dev0
                    ).t().contiguous()

                    sh_w1 = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "ffn.shared_experts.w1.weight"),
                        reader.get(p + "ffn.shared_experts.w1.scale"),
                        self.dev0,
                    )
                    sh_w3 = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "ffn.shared_experts.w3.weight"),
                        reader.get(p + "ffn.shared_experts.w3.scale"),
                        self.dev0,
                    )
                    sh_w13_t = torch.cat((sh_w1, sh_w3), dim=0).t().contiguous()
                    del sh_w1, sh_w3
                    sh_w2_t = _dequant_fp8_block32_to_bf16(
                        reader.get(p + "ffn.shared_experts.w2.weight"),
                        reader.get(p + "ffn.shared_experts.w2.scale"),
                        self.dev0,
                    ).t().contiguous()

                    per_dev = (self.n_experts // 2) if self.has_dual else self.n_experts
                    devs = (self.dev0, self.dev1) if self.has_dual else (self.dev0,)
                    w13_dev: dict[int, torch.Tensor] = {}
                    s13_dev: dict[int, torch.Tensor] = {}
                    w2_dev: dict[int, torch.Tensor] = {}
                    s2_dev: dict[int, torch.Tensor] = {}
                    for d_i, d_obj in enumerate(devs):
                        with torch.xpu.device(d_obj.index):
                            w13_cpu = torch.empty((per_dev, 4608, 2560), dtype=torch.uint8)
                            s13_cpu = torch.empty((per_dev, 4608, 160), dtype=torch.uint8)
                            w2_cpu = torch.empty((per_dev, 5120, 1152), dtype=torch.uint8)
                            s2_cpu = torch.empty((per_dev, 5120, 72), dtype=torch.uint8)
                            e_list = range(d_i, self.n_experts, len(devs))
                            for loc_i, eid in enumerate(e_list):
                                ep = f"{p}ffn.experts.{eid}."
                                w13_cpu[loc_i, :2304] = reader.get(ep + "w1.weight").view(torch.uint8)
                                w13_cpu[loc_i, 2304:] = reader.get(ep + "w3.weight").view(torch.uint8)
                                s13_cpu[loc_i, :2304] = reader.get(ep + "w1.scale").view(torch.uint8)
                                s13_cpu[loc_i, 2304:] = reader.get(ep + "w3.scale").view(torch.uint8)
                                w2_cpu[loc_i] = reader.get(ep + "w2.weight").view(torch.uint8)
                                s2_cpu[loc_i] = reader.get(ep + "w2.scale").view(torch.uint8)
                            w13_dev[d_i] = w13_cpu.to(d_obj, non_blocking=False)
                            s13_dev[d_i] = s13_cpu.to(d_obj, non_blocking=False)
                            w2_dev[d_i] = w2_cpu.to(d_obj, non_blocking=False)
                            s2_dev[d_i] = s2_cpu.to(d_obj, non_blocking=False)
                            del w13_cpu, s13_cpu, w2_cpu, s2_cpu

                    gate_f32 = reader.get(p + "ffn.gate.weight").to(self.dev0, dtype=torch.float32).contiguous()
                    self.layers.append({
                        "hc_attn_fn": reader.get(p + "hc_attn_fn").to(self.dev0, dtype=torch.float32).contiguous(),
                        "hc_attn_scale": reader.get(p + "hc_attn_scale").to(self.dev0, dtype=torch.float32).contiguous(),
                        "hc_attn_base": reader.get(p + "hc_attn_base").to(self.dev0, dtype=torch.float32).contiguous(),
                        "attn_norm": reader.get(p + "attn_norm.weight").to(self.dev0, dtype=torch.float32).contiguous(),
                        "wqa_wkv_t": wqa_wkv_t,
                        "wkv_t": wkv_t,
                        "q_norm": reader.get(p + "attn.q_norm.weight").to(self.dev0, dtype=torch.float32).contiguous(),
                        "kv_norm": reader.get(p + "attn.kv_norm.weight").to(self.dev0, dtype=torch.float32).contiguous(),
                        "wqb_t": wqb_t,
                        "attn_sink": reader.get(p + "attn.attn_sink").to(self.dev0, dtype=torch.float32).contiguous(),
                        "woa_bmm": woa_bmm,
                        "wob_t": wob_t,
                        "hc_ffn_fn": reader.get(p + "hc_ffn_fn").to(self.dev0, dtype=torch.float32).contiguous(),
                        "hc_ffn_scale": reader.get(p + "hc_ffn_scale").to(self.dev0, dtype=torch.float32).contiguous(),
                        "hc_ffn_base": reader.get(p + "hc_ffn_base").to(self.dev0, dtype=torch.float32).contiguous(),
                        "ffn_norm": reader.get(p + "ffn_norm.weight").to(self.dev0, dtype=torch.float32).contiguous(),
                        "gate_t": gate_f32.t().contiguous(),
                        "gate_bias": reader.get(p + "ffn.gate.bias").to(self.dev0, dtype=torch.float32).contiguous(),
                        "sh_w13_t": sh_w13_t,
                        "sh_w2_t": sh_w2_t,
                        "w13": w13_dev,
                        "s13": s13_dev,
                        "w2": w2_dev,
                        "s2": s2_dev,
                    })

                last_p = f"mtp.{self.num_layers - 1}."
                self.final_norm_w = reader.get(last_p + "norm.weight").to(self.dev0, dtype=torch.float32).contiguous()
                self.markov_w1 = reader.get(last_p + "markov_head.embed.weight").to(self.dev0, dtype=torch.bfloat16).contiguous()
                self.markov_w2_t = reader.get(last_p + "markov_head.head.weight").to(self.dev0, dtype=torch.bfloat16).t().contiguous()
                self.conf_proj_t = reader.get(last_p + "confidence_head.proj.weight").to(self.dev0, dtype=torch.float32).t().contiguous()

                try:
                    save_layers = []
                    for ld in self.layers:
                        sl: dict[str, Any] = {}
                        for k, v in ld.items():
                            if isinstance(v, dict):
                                sl[k] = {di: tv.cpu() for di, tv in v.items()}
                            else:
                                sl[k] = v.cpu()
                        save_layers.append(sl)
                    tmp_pt = cache_pt.with_suffix(".tmp")
                    torch.save(
                        {
                            "main_proj_t": self.main_proj_t.cpu(),
                            "main_norm_w": self.main_norm_w.cpu(),
                            "final_norm_w": self.final_norm_w.cpu(),
                            "markov_w1": self.markov_w1.cpu(),
                            "markov_w2_t": self.markov_w2_t.cpu(),
                            "conf_proj_t": self.conf_proj_t.cpu(),
                            "layers": save_layers,
                        },
                        tmp_pt,
                    )
                    os.replace(tmp_pt, cache_pt)
                    del save_layers
                except OSError:
                    pass

            self._ring_idx = torch.arange(self.ring_cap * 2, dtype=torch.int64, device=self.dev0) % self.ring_cap
            self.req_rings: dict[str, list[torch.Tensor]] = {}
            self.req_ctx_len: dict[str, int] = {}

        dt = time.perf_counter() - t0
        print(
            f"DSparkDraftEngine ready in {dt:.2f}s: {self.num_layers} layers x {self.n_experts} MXFP4 experts "
            f"(block={self.block_size}, top_k={self.top_k}, dual_xpu={self.has_dual})",
            flush=True,
        )

    def reset_request(self, req_id: str) -> None:
        self.req_rings.pop(req_id, None)
        self.req_ctx_len.pop(req_id, None)

    def _ensure_rings(self, req_id: str) -> list[torch.Tensor]:
        rings = self.req_rings.get(req_id)
        if rings is None:
            with torch.xpu.device(self.dev0.index):
                rings = [
                    torch.zeros((self.ring_cap, self.head_dim), dtype=torch.bfloat16, device=self.dev0)
                    for _ in range(self.num_layers)
                ]
            self.req_rings[req_id] = rings
            self.req_ctx_len[req_id] = 0
        return rings

    def _rope(
        self, positions_1d: torch.Tensor, q_m: torch.Tensor, kv_m: torch.Tensor | None, *, inverse: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        angles = positions_1d.to(dtype=torch.float32, device=self.dev0)[:, None] * self.dev_freq[None, :]
        return fast_apply_rotary_qkv_multi(q_m, kv_m, angles.cos(), angles.sin(), self.rope_dim, inverse=inverse)

    @torch.inference_mode()
    def ingest_target_aux(self, req_id: str, start_pos: int, aux_cat: torch.Tensor) -> None:
        """Project and insert trailing <=128 context KV rows into the 3 DSpark ring buffers."""
        m = aux_cat.shape[0]
        if m <= 0:
            return
        rings = self._ensure_rings(req_id)
        if m > self.window:
            skip = m - self.window
            aux_cat = aux_cat[skip:]
            start_pos += skip
            m = self.window
        with torch.xpu.device(self.dev0.index):
            aux_bf16 = aux_cat.to(device=self.dev0, dtype=torch.bfloat16)
            main_x = _normalize(aux_bf16 @ self.main_proj_t, self.main_norm_w, self.rms_eps)
            pos_vec = torch.arange(start_pos, start_pos + m, dtype=torch.int64, device=self.dev0)
            slots = pos_vec % self.ring_cap
            angles = pos_vec.to(torch.float32)[:, None] * self.dev_freq[None, :]
            cos_m, sin_m = angles.cos(), angles.sin()
            for s, lay in enumerate(self.layers):
                kv_raw = _normalize(main_x @ lay["wkv_t"], lay["kv_norm"], self.rms_eps).view(m, 1, self.head_dim)
                kv_rot, _ = fast_apply_rotary_qkv_multi(kv_raw, None, cos_m, sin_m, self.rope_dim, inverse=False)
                rings[s].index_copy_(0, slots, kv_rot[:, 0, :])
            self.req_ctx_len[req_id] = start_pos + m

    def _run_moe_layer(self, lay: dict[str, Any], h_f: torch.Tensor) -> torch.Tensor:
        m_rows, h_dim = h_f.shape
        # 1) Shared expert (BF16 XMX)
        sh_gu = h_f @ lay["sh_w13_t"]
        sh_act = fast_clamped_swiglu_split(sh_gu, self.swiglu_limit)
        sh_out = sh_act @ lay["sh_w2_t"]

        # 2) Router (128 experts, sqrtsoftplus, top-3)
        logits = h_f.float() @ lay["gate_t"]
        scores = F.softplus(logits).sqrt()
        top_ids = (scores + lay["gate_bias"].unsqueeze(0)).topk(self.top_k, dim=-1).indices
        top_sc = scores.gather(1, top_ids)
        top_wts = top_sc / top_sc.sum(dim=-1, keepdim=True).clamp(min=1e-20) * self.routed_scale

        ids_list = top_ids.cpu().tolist()
        wts_list = top_wts.cpu().tolist()

        acc_f32 = sh_out.float()
        ndevs = 2 if self.has_dual else 1
        for d_i in range(ndevs):
            dev = self.dev1 if d_i == 1 else self.dev0
            tok_idx_l: list[int] = []
            wt_l: list[float] = []
            by_loc: dict[int, list[int]] = {}
            cur = 0
            for m_i in range(m_rows):
                for eid, wv in zip(ids_list[m_i], wts_list[m_i]):
                    if (eid % ndevs) != d_i:
                        continue
                    loc = eid // ndevs
                    tok_idx_l.append(m_i)
                    wt_l.append(wv)
                    by_loc.setdefault(loc, []).append(cur)
                    cur += 1
            if cur == 0:
                continue
            bm = 8
            s_list: list[int] = []
            e_list: list[int] = []
            for loc, rows_p in by_loc.items():
                for off in range(0, len(rows_p), bm):
                    sub = rows_p[off : off + bm]
                    s_list.extend(sub)
                    if len(sub) < bm:
                        s_list.extend([-1] * (bm - len(sub)))
                    e_list.append(loc)
            with torch.xpu.device(dev.index):
                h_dev = h_f if dev == self.dev0 else h_f.to(dev)
                t_dev = torch.tensor(tok_idx_l, dtype=torch.int64, device=dev)
                w_dev = torch.tensor(wt_l, dtype=torch.float32, device=dev)
                s_dev = torch.tensor(s_list, dtype=torch.int32, device=dev)
                e_dev = torch.tensor(e_list, dtype=torch.int32, device=dev)
                x_g = h_dev.index_select(0, t_dev)
                gu = run_mxfp4_moe(x_g, lay["w13"][d_i], lay["s13"][d_i], s_dev, e_dev, 1, cur, block_m=bm)
                act = fast_clamped_swiglu_split(gu, self.swiglu_limit)
                dn = run_mxfp4_moe(act, lay["w2"][d_i], lay["s2"][d_i], s_dev, e_dev, 1, cur, block_m=bm)
                weighted = dn.float() * w_dev[:, None]
                if dev == self.dev0:
                    acc_f32.index_add_(0, t_dev, weighted)
                else:
                    acc_f32.index_add_(0, t_dev.to(self.dev0), weighted.to(self.dev0))
        return acc_f32.to(torch.bfloat16)

    @torch.inference_mode()
    def propose_block(
        self,
        req_id: str,
        anchor_pos: int,
        bonus_token: int,
        num_spec: int,
        *,
        temperature: float = 0.0,
        conf_threshold: float = 0.25,
        min_first_conf: float = 0.12,
    ) -> tuple[list[int], list[float]]:
        if num_spec <= 0:
            return [], []
        rings = self._ensure_rings(req_id)
        with torch.xpu.device(self.dev0.index):
            q_toks = [int(bonus_token)] + [self.noise_token_id] * (num_spec - 1)
            residuals_m = embed_tokens_multi(self.pager, q_toks, self.dev0, dtype=torch.bfloat16)
            pos_vec = torch.arange(anchor_pos, anchor_pos + num_spec, dtype=torch.int64, device=self.dev0)

            start_w = max(0, anchor_pos - self.window)
            ctx_n = max(0, anchor_pos - start_w)
            win_idx = self._ring_idx[(start_w % self.ring_cap) : (start_w % self.ring_cap) + ctx_n] if ctx_n > 0 else None

            prev_mix: torch.Tensor | None = None
            scale_qk = self.head_dim**-0.5
            for s, lay in enumerate(self.layers):
                post_a, comb_a, h_a, mix_mid = mhc_pre_delayed_torch(
                    residuals_m,
                    lay["hc_attn_fn"],
                    lay["hc_attn_scale"],
                    lay["hc_attn_base"],
                    self.rms_eps,
                    self.hc_eps,
                    self.hc_eps,
                    2.0,
                    self.hc_iters,
                    pre_mix=prev_mix,
                )
                h_a = _normalize(h_a, lay["attn_norm"], self.rms_eps)

                qkv = h_a @ lay["wqa_wkv_t"]
                qlat = _normalize(qkv[:, : self.q_lora_rank], lay["q_norm"], self.rms_eps)
                kv_q = _normalize(qkv[:, self.q_lora_rank :], lay["kv_norm"], self.rms_eps).view(num_spec, 1, self.head_dim)
                q_m = (qlat @ lay["wqb_t"]).view(num_spec, self.heads, self.head_dim)
                q_rot, kv_rot = self._rope(pos_vec, q_m, kv_q, inverse=False)
                assert kv_rot is not None

                # Block-anchored non-causal SWA: every query sees [trailing <=128 context + all num_spec queries]
                kv_q_2d = kv_rot[:, 0, :]
                if win_idx is not None:
                    kv_all = torch.cat((rings[s].index_select(0, win_idx), kv_q_2d), dim=0)
                else:
                    kv_all = kv_q_2d

                q_flat = q_rot.reshape(num_spec * self.heads, self.head_dim).float()
                scores = (q_flat @ kv_all.float().t()) * scale_qk
                sink_col = lay["attn_sink"].repeat(num_spec).unsqueeze(1)
                probs = torch.softmax(torch.cat((scores, sink_col), dim=1), dim=1)[:, :-1]
                attn_out = (probs @ kv_all.float()).to(torch.bfloat16).view(num_spec, self.heads, self.head_dim)

                rot_out, _ = self._rope(pos_vec, attn_out, None, inverse=True)
                # [num_spec, 8, 8 * 512] -> [8, num_spec, 4096] @ [8, 4096, 1024] -> [num_spec, 8192]
                grp_in = rot_out.view(num_spec, self.o_groups, -1).permute(1, 0, 2).contiguous()
                oa_out = torch.bmm(grp_in, lay["woa_bmm"]).permute(1, 0, 2).reshape(num_spec, -1)
                ob_out = oa_out @ lay["wob_t"]
                residuals_m = torch.ops._xpu_C.mhc_post(ob_out, residuals_m, post_a, comb_a)

                post_f, comb_f, h_f, prev_mix = mhc_pre_delayed_torch(
                    residuals_m,
                    lay["hc_ffn_fn"],
                    lay["hc_ffn_scale"],
                    lay["hc_ffn_base"],
                    self.rms_eps,
                    self.hc_eps,
                    self.hc_eps,
                    2.0,
                    self.hc_iters,
                    pre_mix=mix_mid,
                )
                h_f = _normalize(h_f, lay["ffn_norm"], self.rms_eps)
                moe_out = self._run_moe_layer(lay, h_f)
                residuals_m = torch.ops._xpu_C.mhc_post(moe_out, residuals_m, post_f, comb_f)

            assert prev_mix is not None
            head_hidden = (prev_mix.unsqueeze(-1) * residuals_m.float()).sum(dim=1).to(torch.bfloat16)
            normed = _normalize(head_hidden, self.final_norm_w, self.rms_eps)

            vram_cache = getattr(self.pager, "vram_cache", None)
            out_w = vram_cache.get_dense_matrix("output.weight") if vram_cache is not None else None
            out_t = self.pager.tensors["output.weight"]
            assert out_w is not None
            base_logits = fast_ggml_mul_mat_vec_a8(out_w, normed, out_t.tensor_type, out_w.shape[0])

            drafts: list[int] = []
            confs: list[float] = []
            prev_tok = int(bonus_token)
            stopped = False
            for i in range(num_spec):
                if stopped:
                    drafts.append(-1)
                    confs.append(0.0)
                    continue
                m_emb = self.markov_w1[prev_tok : prev_tok + 1]  # [1, 256]
                c_in = torch.cat((head_hidden[i : i + 1], m_emb), dim=-1).float()
                conf = float(torch.sigmoid(c_in @ self.conf_proj_t).item())
                thresh = min_first_conf if i == 0 else conf_threshold
                if conf < thresh:
                    stopped = True
                    drafts.append(-1)
                    confs.append(conf)
                    continue
                bias = m_emb @ self.markov_w2_t  # [1, V]
                tot_logits = (base_logits[i : i + 1].float() + bias.float())[0]
                if temperature <= 1e-5:
                    nxt = int(torch.argmax(tot_logits).item())
                else:
                    probs_i = torch.softmax(tot_logits / max(temperature, 1e-4), dim=-1)
                    nxt = int(torch.multinomial(probs_i, 1).item())
                drafts.append(nxt)
                confs.append(conf)
                prev_tok = nxt
            return drafts, confs


class PagedDSparkSpeculatorConfig(SpeculatorConfig):
    base_method: ClassVar[str | None] = "deepseek_v41_dspark"
    speculator_class: ClassVar[str | None] = "deepseek_xpu_dspark.PagedDSparkSpeculator"
    proposes_draft_tokens: ClassVar[bool] = True


class PagedDSparkSpeculator(BaseSpeculator):
    """vLLM V1 BaseSpeculator adapter driving DSparkDraftEngine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
    ) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.num_speculative_steps = int(spec.num_speculative_tokens)
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.drafts = torch.full(
            (self.max_num_reqs, self.num_speculative_steps), -1, dtype=torch.int64, device=device
        )
        self.draft_token_confidence_probs = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps), dtype=torch.float32, device=device
        )
        self.conf_threshold = float(os.environ.get("DEEPSEEK_DSPARK_CONF_THRESHOLD", "0.25"))
        self.min_first_conf = float(os.environ.get("DEEPSEEK_DSPARK_MIN_FIRST_CONF", "0.12"))
        self._engine: DSparkDraftEngine | None = None
        self._target_model: Any = None
        self.total_proposed = 0
        self.total_accepted = 0
        self.total_steps = 0
        self._prev_proposed_by_req: dict[str, int] = {}

    def _ensure_bound(self) -> bool:
        if self._engine is not None and self._target_model is not None:
            return True
        import deepseek_vllm_xpu

        mdl = getattr(deepseek_vllm_xpu, "LAST_LOADED_MODEL", None)
        if mdl is None:
            return False
        self._target_model = mdl
        eng = getattr(mdl, "dspark_engine", None)
        if eng is not None:
            self._engine = eng
            return True
        dspark_dir = os.environ.get("DEEPSEEK_DSPARK_DIR", r"D:\models\DeepSeek-V4.1-Flash-1214-MTP")
        self._engine = DSparkDraftEngine(
            mdl.pager,
            dspark_dir,
            primary_device=self.device.index or 0,
        )
        mdl.dspark_engine = self._engine
        return True

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        del req_index
        if self._engine is not None:
            self._engine.reset_request(new_req_data.req_id)
        self._prev_proposed_by_req.pop(new_req_data.req_id, None)

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        for rid in finished_req_ids:
            if self._engine is not None:
                self._engine.reset_request(rid)
            self._prev_proposed_by_req.pop(rid, None)

    def reset_state(self) -> None:
        if self._engine is not None:
            self._engine.req_rings.clear()
            self._engine.req_ctx_len.clear()
        self._prev_proposed_by_req.clear()

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        del attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states
        del next_prefill_tokens, seeds, dp_sync_state, skip_attn_for_dummy_run, mm_inputs, is_profile
        num_reqs = input_batch.num_reqs
        self.drafts[:num_reqs].fill_(-1)
        self.draft_token_confidence_probs[:num_reqs].zero_()
        if dummy_run or not self._ensure_bound():
            return self.drafts[:num_reqs]
        assert self._engine is not None and self._target_model is not None

        batch_obj = getattr(self._target_model, "batch", None)
        if batch_obj is None:
            return self.drafts[:num_reqs]

        n_spec = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else min(int(num_speculative_tokens), self.num_speculative_steps)
        )
        torch.xpu.current_stream(self.device).synchronize()
        idx_list = input_batch.idx_mapping[:num_reqs].cpu().tolist()
        ns_list = num_sampled[:num_reqs].cpu().tolist()
        nr_list = num_rejected[:num_reqs].cpu().tolist()
        qsl_list = input_batch.query_start_loc[: num_reqs + 1].cpu().tolist()
        ls_flat = last_sampled.view(-1)
        temp_flat = temperature.view(-1)

        for b_i, req_id in enumerate(input_batch.req_ids[:num_reqs]):
            r_slot = int(idx_list[b_i])
            ns = int(ns_list[b_i])
            nr = int(nr_list[b_i])
            prev_prop = self._prev_proposed_by_req.pop(req_id, 0)
            if prev_prop > 0 and ns > 0:
                acc = max(0, min(prev_prop, ns - 1))
                self.total_proposed += prev_prop
                self.total_accepted += acc
                self.total_steps += 1

            scheduled_n = int(qsl_list[b_i + 1] - qsl_list[b_i])
            valid_ctx_n = max(0, scheduled_n - nr)

            aux_info = batch_obj.last_aux_by_req.get(req_id)
            if aux_info is not None and valid_ctx_n > 0:
                sched_start_pos, aux_start_pos, aux_tensor = aux_info
                req_valid_end_pos = int(sched_start_pos) + valid_ctx_n
                keep_end = max(0, min(int(aux_tensor.shape[0]), req_valid_end_pos - int(aux_start_pos)))
                if keep_end > 0:
                    self._engine.ingest_target_aux(req_id, int(aux_start_pos), aux_tensor[:keep_end])
                anchor_pos = req_valid_end_pos
            else:
                model_inst = batch_obj.requests.get(req_id)
                anchor_pos = 0 if model_inst is None else int(model_inst.position)

            if ns <= 0 or n_spec <= 0:
                continue

            bonus_tok = int(ls_flat[r_slot].item())
            temp_val = float(temp_flat[r_slot].item())
            d_ids, d_confs = self._engine.propose_block(
                req_id,
                anchor_pos,
                bonus_tok,
                n_spec,
                temperature=temp_val,
                conf_threshold=self.conf_threshold,
                min_first_conf=self.min_first_conf,
            )
            n_prop = sum(1 for t in d_ids if t >= 0)
            self._prev_proposed_by_req[req_id] = n_prop
            if d_ids:
                self.drafts[b_i, : len(d_ids)] = torch.tensor(d_ids, dtype=torch.int64, device=self.device)
                self.draft_token_confidence_probs[b_i, : len(d_confs)] = torch.tensor(
                    d_confs, dtype=torch.float32, device=self.device
                )

        return self.drafts[:num_reqs]
