import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch

from deepseek_cursor_pool import AsyncExpertDispatcher, PositionalCursorPool
from deepseek_gguf_lean import parse_lean_gguf
from deepseek_vram_cache import VRAMWeightCache


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    f32_data = np.arange(8, dtype=np.float32)
    q4_data = np.arange(2 * 144, dtype=np.uint8).reshape(2, 144)
    with path.open("wb") as out:
        # magic, version=3, n_tensors=2, n_kv=3
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, 2, 3))
        # kv 0: general.architecture = "deepseek41" (type 8)
        out.write(_pack_string("general.architecture") + struct.pack("<I", 8) + _pack_string("deepseek41"))
        # kv 1: deepseek41.block_count = 1 (type 4 = uint32)
        out.write(_pack_string("deepseek41.block_count") + struct.pack("<II", 4, 1))
        # kv 2: tokenizer.ggml.tokens = ["a", "bb"] (type 9 = array of type 8) -> skipped by lean reader
        out.write(_pack_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2))
        out.write(_pack_string("a") + _pack_string("bb"))

        # tensor 0: output_norm.weight (1D F32 of len 8) at rel_offset 0
        out.write(_pack_string("output_norm.weight") + struct.pack("<IQ", 1, 8) + struct.pack("<IQ", 0, 0))
        # tensor 1: blk.0.attn_kv.weight (2D Q4_K=12, dims=[256, 2]) at rel_offset 32
        out.write(
            _pack_string("blk.0.attn_kv.weight")
            + struct.pack("<IQQ", 2, 256, 2)
            + struct.pack("<IQ", int(gguf.GGMLQuantizationType.Q4_K), 32)
        )
        pos = out.tell()
        pad = ((pos + 31) // 32) * 32 - pos
        out.write(b"\x00" * pad)
        out.write(f32_data.tobytes())
        out.write(q4_data.tobytes())
    return f32_data, q4_data


class LeanGGUFAndCursorTests(unittest.TestCase):
    def test_lean_gguf_skips_tokenizer_and_matches_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            f32_expected, q4_expected = _write_minimal_gguf(path)
            lean = parse_lean_gguf(path)
            self.assertIn("general.architecture", lean.fields)
            self.assertNotIn("tokenizer.ggml.tokens", lean.fields)
            self.assertEqual(lean.fields["deepseek41.block_count"].contents(), 1)
            self.assertEqual(len(lean.tensors), 2)
            self.assertEqual(lean.tensors[0].data.shape, (8,))
            self.assertEqual(lean.tensors[1].data.shape, (2, 144))

            pool = PositionalCursorPool(path, pool_size=2)
            try:
                out_f32 = np.empty((8,), dtype=np.float32)
                pool.read_into(lean.tensors[0].data_offset, out_f32)
                np.testing.assert_array_equal(out_f32, f32_expected)

                out_q4 = np.empty((2, 144), dtype=np.uint8)
                pool.read_into(lean.tensors[1].data_offset, out_q4)
                np.testing.assert_array_equal(out_q4, q4_expected)
            finally:
                pool.close()

    def test_lean_gguf_rejects_out_of_bounds_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.gguf"
            _write_minimal_gguf(path)
            raw = path.read_bytes()[:-16]
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                parse_lean_gguf(path)

    def test_async_dispatcher_serves_stripe_and_skips_vram_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gguf_bin = tmp_path / "primary.bin"
            stripe_bin = tmp_path / "stripe.bin"
            manifest = tmp_path / "stripe.json"

            # 2 experts x 3 projections, each (2, 144) bytes = 288 bytes
            data = {}
            offset = 0
            tensors = {}
            with gguf_bin.open("wb") as out:
                for part_idx, part in enumerate(("gate", "up", "down")):
                    name = f"blk.0.ffn_{part}_exps.weight"
                    arr = (np.arange(2 * 2 * 144, dtype=np.uint8).reshape(2, 2, 144) + part_idx * 7)
                    data[name] = arr
                    tensors[name] = SimpleNamespace(
                        name=name,
                        data=arr,
                        data_offset=offset,
                        n_bytes=arr.nbytes,
                    )
                    out.write(arr.tobytes())
                    offset += arr.nbytes
                # Pad primary file to 4096 multiple for unbuffered reads
                rem = (-offset) % 4096
                if rem:
                    out.write(b"\x00" * rem)

            # Put expert 0 on 4096-padded stripe, keep expert 1 on primary
            records = {}
            with stripe_bin.open("wb") as sout:
                for part in ("gate", "up", "down"):
                    name = f"blk.0.ffn_{part}_exps.weight"
                    chunk = data[name][0].tobytes()
                    soff = sout.tell()
                    sout.write(chunk + b"\x00" * (4096 - len(chunk)))
                    records[f"{name}:0"] = [soff, 4096, len(chunk)]
            manifest.write_text(
                json.dumps({"stripe_bin": str(stripe_bin), "records": records}),
                encoding="utf-8",
            )

            fake_vram = SimpleNamespace(has_expert=lambda layer, eid: (layer, eid) == (0, 1))
            pager = SimpleNamespace(tensors=tensors)
            disp = AsyncExpertDispatcher(
                pager,
                gguf_bin,
                cursors=3,
                unbuffered=True,
                stripe_manifest=manifest,
                vram_cache=fake_vram,
            )
            try:
                disp.prepare(0, [0, 1])
                self.assertEqual(disp.skipped_vram_hits, 3)
                self.assertEqual(disp.dispatched_reads, 3)
                self.assertIsNone(disp.get(0, "blk.0.ffn_gate_exps.weight", 1))
                for part in ("gate", "up", "down"):
                    name = f"blk.0.ffn_{part}_exps.weight"
                    got = disp.get(0, name, 0)
                    self.assertIsNotNone(got)
                    np.testing.assert_array_equal(got, data[name][[0]])
            finally:
                disp.close()

    def test_two_bank_lookahead_prefetch_reuses_hits_and_fetches_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf_bin = Path(tmp) / "two_layers.bin"
            data = {}
            tensors = {}
            offset = 0
            with gguf_bin.open("wb") as out:
                for layer in (0, 1):
                    for part_idx, part in enumerate(("gate", "up", "down")):
                        name = f"blk.{layer}.ffn_{part}_exps.weight"
                        arr = (
                            np.arange(3 * 2 * 144, dtype=np.uint8).reshape(3, 2, 144)
                            + layer * 31
                            + part_idx * 5
                        )
                        data[name] = arr
                        tensors[name] = SimpleNamespace(
                            name=name, data=arr, data_offset=offset, n_bytes=arr.nbytes
                        )
                        out.write(arr.tobytes())
                        offset += arr.nbytes

            pager = SimpleNamespace(tensors=tensors)
            disp = AsyncExpertDispatcher(pager, gguf_bin, cursors=2, unbuffered=False)
            try:
                # Layer 0 selects [0, 1] and speculatively prefetches [1, 2] for Layer 1
                disp.prepare(0, [0, 1], next_expert_ids=[1, 2])
                self.assertEqual(disp.dispatched_reads, 12)  # 6 for L0 + 6 for L1
                # Layer 1 actually routes [0, 1] -> expert 1 (3 projs) is a prefetch hit, expert 0 is a miss!
                disp.prepare(1, [0, 1])
                self.assertEqual(disp.prefetch_hits, 3)
                self.assertEqual(disp.dispatched_reads, 15)  # only +3 for missed expert 0!
                for eid in (0, 1):
                    for part in ("gate", "up", "down"):
                        name = f"blk.1.ffn_{part}_exps.weight"
                        np.testing.assert_array_equal(disp.get(1, name, eid), data[name][[eid]])
            finally:
                disp.close()


@unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "XPU required")
class VRAMWeightCacheTests(unittest.TestCase):
    def test_ranks_small_every_token_tensors_ahead_of_large_low_frequency_tensors(self):
        small_attn = np.arange(2 * 144, dtype=np.uint8).reshape(2, 144)  # 288 B, 1.0 hit/tok
        big_out = np.arange(8 * 144, dtype=np.uint8).reshape(8, 144)     # 1152 B, 0.75 hit/tok
        exp_arr = np.arange(2 * 2 * 144, dtype=np.uint8).reshape(2, 2, 144)

        tensors = {
            "blk.0.attn_kv.weight": SimpleNamespace(
                name="blk.0.attn_kv.weight",
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=small_attn,
                n_bytes=small_attn.nbytes,
            ),
            "output.weight": SimpleNamespace(
                name="output.weight",
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=big_out,
                n_bytes=big_out.nbytes,
            ),
        }
        for part in ("gate", "up", "down"):
            name = f"blk.0.ffn_{part}_exps.weight"
            tensors[name] = SimpleNamespace(
                name=name,
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=exp_arr,
                n_bytes=exp_arr.nbytes,
            )

        fields = {
            "deepseek41.block_count": SimpleNamespace(contents=lambda: 1),
            "deepseek41.expert_count": SimpleNamespace(contents=lambda: 2),
            "deepseek41.expert_used_count": SimpleNamespace(contents=lambda: 1),
        }
        pager = SimpleNamespace(
            tensors=tensors,
            reader=SimpleNamespace(fields=fields),
            read_matrix_rows=lambda name, s, c: tensors[name].data[s : s + c].copy(),
            read_f32_tensor=lambda name: np.ones((4,), dtype=np.float32),
            read_experts=lambda name, ids: tensors[name].data[ids].copy(),
        )

        # Budget holds small_attn (288 B) + 1 expert (864 B) = 1152 B, too small for both small_attn + big_out (1440 B)
        with patch("deepseek_vram_cache.memory", return_value=(64 * 1024**3, 32 * 1024**3)):
            cache = VRAMWeightCache(
                pager,
                budget_bytes=1152,
                primary_device=0,
                expert_devices=(0,),
                min_vram_free_bytes=0,
                min_commit_bytes=0,
                min_physical_bytes=0,
                expert_prior_hits={(0, 1): 5.0},
            )
        try:
            self.assertIsNotNone(cache.get_dense_matrix("blk.0.attn_kv.weight"))
            self.assertIsNone(cache.get_dense_matrix("output.weight"))
            self.assertTrue(cache.has_expert(0, 1))
            self.assertFalse(cache.has_expert(0, 0))
        finally:
            cache.clear()


if __name__ == "__main__":
    unittest.main()
