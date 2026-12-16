import json
from pathlib import Path
import secrets
import socket
import struct
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gguf
import numpy as np
import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_rog_client import RogMoEClient
from deepseek_shard_lru import ShardExpertTier
from rog_moe_daemon import serve_client


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_engram_gguf(path: Path, n_rows: int = 16) -> np.ndarray:
    rows = (np.arange(n_rows * 144, dtype=np.uint8).reshape(n_rows, 144) ^ 0x5A)
    with path.open("wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1))
        out.write(_pack_string("general.architecture") + struct.pack("<I", 8) + _pack_string("deepseek41"))
        out.write(
            _pack_string("per_layer_token_embd.weight")
            + struct.pack("<IQQ", 2, 256, n_rows)
            + struct.pack("<IQ", int(gguf.GGMLQuantizationType.Q4_K), 0)
        )
        pos = out.tell()
        pad = ((pos + 31) // 32) * 32 - pos
        out.write(b"\x00" * pad)
        out.write(rows.tobytes())
    return rows


class _FakeRogEngine:
    hidden_size = 16
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[tuple[int, list[int], list[float], int, list[int] | None]] = []
        self.vram_hits = 7

    def execute(
        self,
        layer: int,
        eids: list[int],
        weights: list[float],
        x_dev: torch.Tensor,
        *,
        next_layer: int = -1,
        next_eids: list[int] | None = None,
    ) -> torch.Tensor:
        self.calls.append((layer, list(eids), list(weights), next_layer, next_eids))
        if not eids:
            return torch.zeros((1, self.hidden_size), dtype=torch.float32)
        scale = sum(weights) * float(layer + 1)
        return x_dev.float() * scale

    def stats(self) -> dict[str, int]:
        return {"vram_hits": self.vram_hits, "calls": len(self.calls)}

    def reset_stats(self) -> None:
        self.vram_hits = 0


class ThreeWayAndRogTests(unittest.TestCase):
    def test_rog_rpc_hmac_handshake_and_activation_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_hex = secrets.token_hex(32)
            key_bytes = bytes.fromhex(key_hex)
            key_file = Path(tmp) / "rog.key"
            bad_key_file = Path(tmp) / "bad.key"
            key_file.write_text(key_hex + "\n", encoding="utf-8")
            bad_key_file.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")

            engine = _FakeRogEngine()
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(2)
            port = srv.getsockname()[1]

            def accept_loop(count: int):
                for _ in range(count):
                    conn, _ = srv.accept()
                    try:
                        serve_client(conn, engine, key_bytes)  # type: ignore[arg-type]
                    finally:
                        conn.close()

            t = threading.Thread(target=accept_loop, args=(2,), daemon=True)
            t.start()
            try:
                # 1. Wrong HMAC key must fail handshake
                with self.assertRaises(ConnectionError):
                    RogMoEClient(f"127.0.0.1:{port}", hidden_size=16, key_path=bad_key_file)

                # 2. Valid HMAC key authenticates once and streams BF16 activations + L+1 prefetch
                cli = RogMoEClient(f"127.0.0.1:{port}", hidden_size=16, key_path=key_file)
                try:
                    x = torch.arange(16, dtype=torch.float32).unsqueeze(0).to(torch.bfloat16)
                    out = cli.execute(3, [2, 8], [0.25, 0.75], x, next_layer=4, next_eids=[5, 11])
                    expected = x.float() * ((0.25 + 0.75) * 4.0)
                    torch.testing.assert_close(out, expected)

                    # Prefetch-only call (k == 0, next_eids non-empty)
                    out_zero = cli.execute(4, [], [], x, next_layer=5, next_eids=[2])
                    self.assertEqual(float(out_zero.abs().max()), 0.0)

                    st = cli.stats()
                    self.assertEqual(st["vram_hits"], 7)
                    self.assertEqual(st["calls"], 2)
                    cli.reset_stats()
                    self.assertEqual(cli.stats()["vram_hits"], 0)
                finally:
                    cli.close()
            finally:
                srv.close()
                t.join(timeout=3.0)

    def test_ensure_device_free_skips_driver_query_under_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "eng.gguf"
            _write_engram_gguf(gguf_path, n_rows=8)
            with patch("deepseek_gguf_paging.memory", return_value=(64 * 1024**3, 64 * 1024**3)):
                pager = BoundedGGUFReader(gguf_path, min_commit_bytes=0, min_physical_bytes=0)
            try:
                pager.vram_cache = SimpleNamespace(free_floor_bytes={0: 2 * 1024**3})
                with patch("torch.xpu.mem_get_info") as mock_mem:
                    pager.ensure_device_free(0, 512 * 1024**2)
                    mock_mem.assert_not_called()

                    mock_mem.return_value = (1 * 1024**3, 32 * 1024**3)
                    with self.assertRaises(MemoryError):
                        pager.ensure_device_free(0, 4 * 1024**3)
                    mock_mem.assert_called_once_with(0)
            finally:
                pager.close()

    def test_engram_parallel_prefetch_and_lru_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "eng.gguf"
            expected = _write_engram_gguf(gguf_path, n_rows=12)
            with patch("deepseek_gguf_paging.memory", return_value=(64 * 1024**3, 64 * 1024**3)):
                pager = BoundedGGUFReader(gguf_path, min_commit_bytes=0, min_physical_bytes=0)
            try:
                pager._engram_max_cached = 4
                pager.prefetch_engram_rows([9, 2, 5, 2])
                got1 = pager.read_engram_rows([2, 5, 9])
                np.testing.assert_array_equal(got1, expected[[2, 5, 9]])
                self.assertEqual(pager.engram_cache_hits, 3)

                # Reading more than 4 unique rows evicts oldest while preserving exact data
                got2 = pager.read_engram_rows([0, 1, 3, 4, 2])
                np.testing.assert_array_equal(got2, expected[[0, 1, 3, 4, 2]])
                self.assertLessEqual(len(pager._engram_lru), 4)
            finally:
                pager.close()

    def test_shard_expert_tier_contiguous_read_and_disjoint_ram_lru(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gb, gp = 288, 4096
            ub, up = 288, 4096
            db, dp = 420, 4096
            rec_stride = gp + up + dp  # 12288 bytes (4KiB aligned)

            # Build 2 layers x 2 experts per shard (6 total experts, shards 0/1/2)
            shard0 = tmp_dir / "shard0.bin"
            shard1 = tmp_dir / "shard1.bin"
            gold: dict[tuple[int, int, str], np.ndarray] = {}
            for s, spath in ((0, shard0), (1, shard1)):
                with spath.open("wb") as out:
                    for l in range(2):
                        for local_idx in range(2):
                            eid = local_idx * 3 + s
                            g_arr = np.full((gb,), (l * 17 + eid * 3 + 1) & 0xFF, dtype=np.uint8)
                            u_arr = np.full((ub,), (l * 17 + eid * 3 + 2) & 0xFF, dtype=np.uint8)
                            d_arr = np.full((db,), (l * 17 + eid * 3 + 3) & 0xFF, dtype=np.uint8)
                            gold[(l, eid, "gate")] = g_arr
                            gold[(l, eid, "up")] = u_arr
                            gold[(l, eid, "down")] = d_arr
                            buf = bytearray(rec_stride)
                            buf[:gb] = g_arr.tobytes()
                            buf[gp : gp + ub] = u_arr.tobytes()
                            buf[gp + up : gp + up + db] = d_arr.tobytes()
                            out.write(buf)

            layer_layouts = [
                {
                    "layer": l,
                    "base_offset": l * 2 * rec_stride,
                    "record_stride": rec_stride,
                    "gate": {"bytes": gb, "pad": gp, "qtype": 12, "rows": 2, "row_bytes": 144},
                    "up":   {"bytes": ub, "pad": up, "qtype": 12, "rows": 2, "row_bytes": 144},
                    "down": {"bytes": db, "pad": dp, "qtype": 14, "rows": 2, "row_bytes": 210},
                }
                for l in range(2)
            ]
            manifest = tmp_dir / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "format": "deepseek_v41_3way_expert_major_v1",
                    "num_shards": 3,
                    "layers": 2,
                    "n_experts": 6,
                    "per_shard_experts": 2,
                    "hidden_size": 256,
                    "shards": {"0": str(shard0), "1": str(shard1), "2": "/unused"},
                    "layer_layouts": layer_layouts,
                    "ranked_priors": {"0": [[0, 0, 1.0]], "1": [[0, 1, 1.0]], "2": []},
                }),
                encoding="utf-8",
            )

            slot_bytes = gb + ub + db
            with patch("deepseek_shard_lru.memory", return_value=(64 * 1024**3, 64 * 1024**3)):
                tier = ShardExpertTier(
                    SimpleNamespace(),  # type: ignore[arg-type]
                    manifest,
                    vram_budget_bytes=0,  # Force CPU-only RAM LRU test path without needing GPU
                    ram_lru_bytes=slot_bytes * 2,
                    min_commit_bytes=0,
                    min_physical_bytes=0,
                    cursors_per_shard=1,
                )
            try:
                tier.prepare(0, [0, 3], next_expert_ids=[3])
                wg = torch.empty((2, 2, 144), dtype=torch.uint8)
                wu = torch.empty((2, 2, 144), dtype=torch.uint8)
                wd = torch.empty((2, 2, 210), dtype=torch.uint8)
                tier.load_batch_onto_device(0, 0, [0, 3], wg, wu, wd)
                np.testing.assert_array_equal(wg[0].reshape(-1).numpy(), gold[(0, 0, "gate")])
                np.testing.assert_array_equal(wu[1].reshape(-1).numpy(), gold[(0, 3, "up")])
                np.testing.assert_array_equal(wd[1].reshape(-1).numpy(), gold[(0, 3, "down")])
                self.assertIn((0, 0), tier.ram_lru)
                self.assertIn((0, 3), tier.ram_lru)

                # Layer 1 expert 3 was prefetched by prepare(0, ..., next_expert_ids=[3])!
                tier.prepare(1, [3])
                self.assertEqual(tier.prefetch_hits, 1)
            finally:
                tier.close()

    def test_same_batch_hit_at_lru_eviction_head_is_never_self_evicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gb, gp = 288, 4096
            ub, up = 288, 4096
            db, dp = 420, 4096
            rec_stride = gp + up + dp

            shard0 = tmp_dir / "shard0.bin"
            shard1 = tmp_dir / "shard1.bin"
            gold: dict[int, np.ndarray] = {}
            for s, spath in ((0, shard0), (1, shard1)):
                with spath.open("wb") as out:
                    for local_idx in range(3):
                        eid = local_idx * 3 + s
                        g_arr = np.full((gb,), (eid + 11) & 0xFF, dtype=np.uint8)
                        u_arr = np.full((ub,), (eid + 22) & 0xFF, dtype=np.uint8)
                        d_arr = np.full((db,), (eid + 33) & 0xFF, dtype=np.uint8)
                        if s == 0:
                            gold[eid] = g_arr
                        buf = bytearray(rec_stride)
                        buf[:gb] = g_arr.tobytes()
                        buf[gp : gp + ub] = u_arr.tobytes()
                        buf[gp + up : gp + up + db] = d_arr.tobytes()
                        out.write(buf)

            manifest = tmp_dir / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "format": "deepseek_v41_3way_expert_major_v1",
                    "num_shards": 3,
                    "layers": 1,
                    "n_experts": 9,
                    "per_shard_experts": 3,
                    "hidden_size": 256,
                    "shards": {"0": str(shard0), "1": str(shard1), "2": "/unused"},
                    "layer_layouts": [{
                        "layer": 0,
                        "base_offset": 0,
                        "record_stride": rec_stride,
                        "gate": {"bytes": gb, "pad": gp, "qtype": 12, "rows": 2, "row_bytes": 144},
                        "up":   {"bytes": ub, "pad": up, "qtype": 12, "rows": 2, "row_bytes": 144},
                        "down": {"bytes": db, "pad": dp, "qtype": 14, "rows": 2, "row_bytes": 210},
                    }],
                    "ranked_priors": {"0": [], "1": [], "2": []},
                }),
                encoding="utf-8",
            )

            slot_bytes = gb + ub + db
            with patch("deepseek_shard_lru.memory", return_value=(64 * 1024**3, 64 * 1024**3)):
                tier = ShardExpertTier(
                    SimpleNamespace(),  # type: ignore[arg-type]
                    manifest,
                    vram_budget_bytes=0,
                    ram_lru_bytes=slot_bytes * 1,  # 1-slot LRU forces immediate head eviction!
                    min_commit_bytes=0,
                    min_physical_bytes=0,
                    cursors_per_shard=1,
                )
            try:
                wg = torch.empty((2, 2, 144), dtype=torch.uint8)
                wu = torch.empty((2, 2, 144), dtype=torch.uint8)
                wd = torch.empty((2, 2, 210), dtype=torch.uint8)
                # Populate 1-slot LRU with eid=3
                tier.prepare(0, [3])
                tier.load_batch_onto_device(0, 0, [3], wg[:1], wu[:1], wd[:1])
                self.assertEqual(list(tier.ram_lru.keys()), [(0, 3)])

                # Request [0 (cold miss), 3 (at LRU eviction head!)] in the same batch:
                # Without deferred promotion / upfront touch, promoting 0 would evict 3 before 3 is read!
                tier.prepare(0, [0, 3])
                tier.load_batch_onto_device(0, 0, [0, 3], wg, wu, wd)
                np.testing.assert_array_equal(wg[0].reshape(-1).numpy(), gold[0])
                np.testing.assert_array_equal(wg[1].reshape(-1).numpy(), gold[3])
            finally:
                tier.close()


if __name__ == "__main__":
    unittest.main()
