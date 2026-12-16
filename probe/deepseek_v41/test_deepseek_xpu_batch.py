import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from deepseek_xpu_batch import PagedBatch
from deepseek_xpu_block_cache import PagedBlockPool


class FakeModel:
    def __init__(self, _pager, _device, *, max_positions, **_kwargs):
        self.position = 0
        self.max_positions = max_positions
        self.valid = True
        self.all_tokens = []

    def rewind(self, new_pos):
        self.position = new_pos
        self.all_tokens = self.all_tokens[:new_pos]

    def forward(self, token, *, project_logits):
        if project_logits:
            raise AssertionError("Batch prefill should return hidden states")
        if token == 9:
            raise RuntimeError("forward failed")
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


if __name__ == "__main__":
    unittest.main()
