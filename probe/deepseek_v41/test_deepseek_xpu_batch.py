import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from deepseek_xpu_batch import PagedBatch
from deepseek_xpu_block_cache import PagedBlockPool


class FakeModel:
    def __init__(self, _pager, _device, *, max_positions, block_caches=None, **_kwargs):
        self.position = 0
        self.max_positions = max_positions
        self.valid = True
        self.all_tokens = []
        self._block_caches = block_caches
        self.forward_calls = []

    def rewind(self, new_pos):
        self.position = new_pos
        self.all_tokens = self.all_tokens[:new_pos]

    def restore_position(self, new_pos, tokens_prefix):
        if new_pos % 2 != 0 or len(tokens_prefix) != new_pos:
            raise ValueError("Invalid restored even prefix position")
        self.position = new_pos
        self.all_tokens = list(tokens_prefix)

    def forward(self, token, *, project_logits):
        if project_logits:
            raise AssertionError("Batch prefill should return hidden states")
        if token == 9:
            raise RuntimeError("forward failed")
        pos = self.position
        self.forward_calls.append((pos, token))
        if self._block_caches is not None and getattr(self, "write_caches", False):
            for li, win in enumerate(self._block_caches.windows):
                win.commit(pos, torch.full((1, 1, 512), float(pos * 10 + li + 1)))
            for _src, c_cache in self._block_caches.compressed.items():
                if (pos + 1) % c_cache.ratio == 0:
                    c_cache.append(
                        pos,
                        torch.full((1, 1, 512), float(pos)),
                        torch.full((1, 1, 128), float(pos * 10)),
                    )
        self.all_tokens.append(token)
        self.position += 1
        return torch.tensor([[float(token), float(self.position)]])


class PagedBatchTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("deepseek_xpu_batch.PagedModel", FakeModel)
        patcher.start()
        self.addCleanup(patcher.stop)
        pager = SimpleNamespace(
            tensors={"token_embd.weight": SimpleNamespace(data=SimpleNamespace(shape=(10,)))}
        )
        self.batch = PagedBatch(pager, max_positions=4, max_requests=2)
        self.batch.add_request("a")
        self.batch.add_request("b")

    def test_interleaved_chunked_requests_keep_separate_state(self):
        output = self.batch.forward(["a", "b"], [2, 1], [1, 2, 3], [0, 1, 0])
        torch.testing.assert_close(output, torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 1.0]]))
        output = self.batch.forward(["b", "a"], [1, 1], [4, 5], [1, 2])
        torch.testing.assert_close(output, torch.tensor([[4.0, 2.0], [5.0, 3.0]]))

    def test_invalid_batch_is_rejected_before_any_sequence_advances(self):
        for ids, counts, tokens, positions in (
            (["a", "a"], [1, 1], [1, 2], [0, 0]),
            (["a", "b"], [1, 1], [1, 10], [0, 0]),
            (["a", "b"], [1, 1], [1, 2], [0, 1]),
        ):
            with self.subTest(ids=ids, tokens=tokens, positions=positions):
                with self.assertRaises(ValueError):
                    self.batch.forward(ids, counts, tokens, positions)
                self.assertEqual(self.batch.requests["a"].position, 0)
                self.assertEqual(self.batch.requests["b"].position, 0)

    def test_failed_batch_discards_all_scheduled_states(self):
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            self.batch.forward(["a", "b"], [1, 1], [1, 9], [0, 0])
        self.assertEqual(self.batch.requests, {})

    def test_preemption_requires_replay_and_releases_capacity(self):
        self.batch.forward(["a"], [1], [1], [0])
        self.batch.remove_request("a")
        with self.assertRaisesRegex(ValueError, "replay"):
            self.batch.add_request("a", computed_tokens=1)
        self.batch.add_request("a")
        with self.assertRaisesRegex(ValueError, "advance in order"):
            self.batch.forward(["a"], [1], [2], [1])
        self.batch.forward(["a"], [1], [1], [0])

    def test_external_block_tables_do_not_overlap_between_requests(self):
        pool = PagedBlockPool([torch.empty(4, 2, 1, 512)], {}, [0], window=2)
        batch = PagedBatch(self.batch.pager, max_positions=4, max_requests=2, block_pool=pool)
        batch.add_request("a")
        batch.add_request("b")
        batch.set_block_table("a", [1])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            batch.set_block_table("b", [1])
        with self.assertRaisesRegex(ValueError, "not backed"):
            batch.forward(["b"], [1], [2], [0])
        batch.set_block_table("b", [2])
        batch.forward(["a", "b"], [1, 1], [1, 2], [0, 0])
        batch.remove_request("a")
        batch.set_block_table("b", [2, 1])

    def test_single_stream_prefix_reuse_skips_matched_even_prefix_and_restores_compressed(self):
        blocks = torch.zeros(10, 4, 1, 512)
        keys = torch.zeros(10, 4, 1, 128)
        pool = PagedBlockPool(None, {1: (blocks, keys)}, [0, 2], window=4)
        pager = SimpleNamespace(
            tensors={"token_embd.weight": SimpleNamespace(data=SimpleNamespace(shape=(10, 2)))}
        )
        batch = PagedBatch(
            pager, max_positions=32, max_requests=1, device="cpu", dtype=torch.float32,
            block_pool=pool, allow_rewind=True, allow_prefix_reuse=True,
        )
        batch.add_request("r1")
        batch.set_block_table("r1", [1, 2])
        batch.forward(["r1"], [6], [1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5])
        row = lambda v: torch.full((1, 1, 512), float(v))
        key = lambda v: torch.full((1, 1, 128), float(v))
        for pos in (1, 3, 5):
            batch.block_caches["r1"].compressed[1].append(pos, row(pos), key(pos * 10))
        batch.remove_request("r1")

        # Next turn matches first 5 tokens -> rounded to even lcp=4, runs tokens at pos 4,5,6!
        batch.add_request("r2", prompt_token_ids=[1, 2, 3, 4, 5, 7, 8])
        batch.set_block_table("r2", [3])
        out_skip = batch.forward(["r2"], [3], [1, 2, 3], [0, 1, 2])
        torch.testing.assert_close(out_skip, torch.zeros((3, 2)))
        batch.set_block_table("r2", [3, 4])
        out_mix = batch.forward(["r2"], [4], [4, 5, 7, 8], [3, 4, 5, 6])
        torch.testing.assert_close(
            out_mix, torch.tensor([[0.0, 0.0], [5.0, 5.0], [7.0, 6.0], [8.0, 7.0]])
        )
        c_rows, c_keys = batch.block_caches["r2"].compressed[1].read()
        self.assertEqual(c_rows[:, 0, 0].tolist(), [1.0, 3.0])
        self.assertEqual(c_keys[:, 0, 0].tolist(), [10.0, 30.0])

    def test_slru_insert_or_evict_never_evicts_excluded_batch_slots(self):
        from rog_moe_daemon import _SegmentedLRU

        lru = _SegmentedLRU(capacity=10, probation_frac=0.20)
        free = list(range(10))
        active: set[int] = set()
        for eid in range(8):
            sl, _ = lru.insert_or_evict((0, eid), free, active)
            self.assertNotIn(sl, active)
            active.add(sl)
        # Push 6 more misses while those 8 slots remain active in the same M=128 batch
        active_6 = set(list(active)[:6])
        for eid in range(8, 20):
            sl, _ = lru.insert_or_evict((0, eid), free, active_6)
            self.assertNotIn(sl, active_6)

    def test_pinned_kv_snapshot_persists_across_reboot_and_long_chat_reset(self):
        import tempfile
        from pathlib import Path

        class CacheWritingFakeModel(FakeModel):
            write_caches = True

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "deepseek_xpu_batch.PagedModel", CacheWritingFakeModel
        ):
            snap_file = Path(tmpdir) / "kv-prefix-cache.pt"
            pager = SimpleNamespace(
                tensors={"token_embd.weight": SimpleNamespace(data=SimpleNamespace(shape=(200000, 2)))}
            )
            blocks1 = torch.zeros(64, 4, 1, 512)
            keys1 = torch.zeros(64, 4, 1, 128)
            pool1 = PagedBlockPool(None, {1: (blocks1, keys1)}, [0, 2], window=4)
            # Ring capacity defaults to 256; shrink ring_idx to cap=8 (margin=4) so a 16-tok chat wraps it!
            pool1._ring_meta = (
                pool1._ring_meta[0],
                pool1._ring_meta[1],
                pool1._ring_meta[2],
                pool1._ring_meta[3],
                torch.arange(16, dtype=torch.int64) % 8,
            )

            batch1 = PagedBatch(
                pager,
                max_positions=128,
                max_requests=1,
                device="cpu",
                dtype=torch.float32,
                block_pool=pool1,
                allow_prefix_reuse=True,
                snapshot_path=snap_file,
                snapshot_min_tokens=4,
                user_turn_token_id=128803,
            )
            # Prompt: 5 system+tool tokens [11,12,13,14,15] + <User>=128803 at idx 5 -> snap_pos=(5+1)&~1=6!
            # Followed by user tokens [21, 22]. Sent in 2 chunks ([0..3], [4..7]) so snap_pos=6 splits chunk 2!
            prompt_1 = [11, 12, 13, 14, 15, 128803, 21, 22]
            batch1.add_request("c1", prompt_token_ids=prompt_1)
            batch1.set_block_table("c1", [1, 2])
            out_a = batch1.forward(["c1"], [4], prompt_1[:4], [0, 1, 2, 3])
            self.assertFalse(snap_file.exists())
            out_b = batch1.forward(["c1"], [4], prompt_1[4:], [4, 5, 6, 7])
            self.assertTrue(snap_file.is_file())
            torch.testing.assert_close(
                torch.cat((out_a, out_b), dim=0)[-2:],
                torch.tensor([[21.0, 7.0], [22.0, 8.0]]),
            )
            # Advance chat far past ring margin (margin=4) so _parked cannot rewind to pos 6 on /new!
            batch1.set_block_table("c1", [1, 2, 3, 4, 5])
            for extra_i in range(10):
                p = 8 + extra_i
                batch1.forward(["c1"], [1], [30 + extra_i], [p])
            batch1.remove_request("c1")

            # Simulate /new on batch1 after long chat: _parked is at pos 18 (18 - 6 = 12 > margin 4),
            # so _parked declines and _pinned_snapshots restores all 6 header tokens!
            prompt_new = [11, 12, 13, 14, 15, 128803, 41, 42]
            batch1.add_request("c2", prompt_token_ids=prompt_new)
            batch1.set_block_table("c2", [6, 7])
            out_new = batch1.forward(["c2"], [8], prompt_new, list(range(8)))
            self.assertEqual(batch1.requests["c2"].forward_calls, [(6, 41), (7, 42)])
            torch.testing.assert_close(out_new[:6], torch.zeros((6, 2)))
            torch.testing.assert_close(out_new[6:], torch.tensor([[41.0, 7.0], [42.0, 8.0]]))

            # Simulate full server reboot: brand-new PagedBatch loads snap_file from disk!
            blocks2 = torch.zeros(64, 4, 1, 512)
            keys2 = torch.zeros(64, 4, 1, 128)
            pool2 = PagedBlockPool(None, {1: (blocks2, keys2)}, [0, 2], window=4)
            pool2._ring_meta = pool1._ring_meta
            batch2 = PagedBatch(
                pager,
                max_positions=128,
                max_requests=1,
                device="cpu",
                dtype=torch.float32,
                block_pool=pool2,
                allow_prefix_reuse=True,
                snapshot_path=snap_file,
                snapshot_min_tokens=4,
                user_turn_token_id=128803,
            )
            self.assertEqual(len(batch2._pinned_snapshots), 1)
            prompt_boot = [11, 12, 13, 14, 15, 128803, 51, 52]
            batch2.add_request("boot1", prompt_token_ids=prompt_boot)
            batch2.set_block_table("boot1", [1])
            s1 = batch2.forward(["boot1"], [4], prompt_boot[:4], [0, 1, 2, 3])
            torch.testing.assert_close(s1, torch.zeros((4, 2)))
            batch2.set_block_table("boot1", [1, 2])
            s2 = batch2.forward(["boot1"], [4], prompt_boot[4:], [4, 5, 6, 7])
            self.assertEqual(batch2.requests["boot1"].forward_calls, [(6, 51), (7, 52)])
            torch.testing.assert_close(s2, torch.tensor([[0.0, 0.0], [0.0, 0.0], [51.0, 7.0], [52.0, 8.0]]))
            # Verify both compressed KV and RingWindowCache were restored accurately on batch2!
            c_rows, c_keys = batch2.block_caches["boot1"].compressed[1].read()
            self.assertEqual(c_rows[:, 0, 0].tolist(), [1.0, 3.0, 5.0, 7.0])
            self.assertEqual(c_keys[:, 0, 0].tolist(), [10.0, 30.0, 50.0, 70.0])
            win0_hist = batch2.block_caches["boot1"].windows[0].history(6, torch.zeros((1, 1, 512)))
            # Window=4 at pos 6 reads ring slots [3, 4, 5] + current -> values [31, 41, 51, 0]!
            self.assertEqual(win0_hist[:, 0, 0].tolist(), [31.0, 41.0, 51.0, 0.0])


if __name__ == "__main__":
    unittest.main()
