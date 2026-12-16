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

    def forward(self, token, *, project_logits):
        if project_logits:
            raise AssertionError("Batch prefill should return hidden states")
        if token == 9:
            raise RuntimeError("forward failed")
        self.position += 1
        return torch.tensor([[token, self.position]])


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
        torch.testing.assert_close(output, torch.tensor([[1, 1], [2, 2], [3, 1]]))
        output = self.batch.forward(["b", "a"], [1, 1], [4, 5], [1, 2])
        torch.testing.assert_close(output, torch.tensor([[4, 2], [5, 3]]))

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


if __name__ == "__main__":
    unittest.main()
