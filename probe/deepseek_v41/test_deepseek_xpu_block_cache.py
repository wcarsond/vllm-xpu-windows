import unittest

import torch

from deepseek_xpu_block_cache import (
    BlockCompressedCache,
    BlockWindowCache,
    PagedBlockPool,
    RingWindowCache,
)


class BlockWindowCacheTests(unittest.TestCase):
    def test_interleaving_and_window_across_block_boundaries(self):
        storage = torch.zeros(6, 2, 1, 512)
        a = BlockWindowCache(storage, window=3)
        b = BlockWindowCache(storage, window=3)
        a.set_block_table([3, 1])
        b.set_block_table([4])
        row = lambda value: torch.full((1, 1, 512), value, dtype=torch.float32)
        for pos, value in enumerate((1, 2, 3, 4)):
            if pos == 1:
                b.commit(0, row(9))
            actual = a.history(pos, row(value))[:, 0, 0].tolist()
            self.assertEqual(actual, list(range(max(1, value - 2), value + 1)))
            a.commit(pos, row(value))
        self.assertEqual(b.history(1, row(8))[:, 0, 0].tolist(), [9, 8])

    def test_rejects_bad_tables_and_unbacked_positions(self):
        cache = BlockWindowCache(torch.zeros(5, 2, 1, 512), window=3)
        for table in ([0], [5], [1, 1]):
            with self.subTest(table=table), self.assertRaises(ValueError):
                cache.set_block_table(table)
        cache.set_block_table([1])
        with self.assertRaises(ValueError):
            cache.set_block_table([2])
        with self.assertRaises(ValueError):
            cache.commit(2, torch.zeros(1, 1, 512))
        cache.set_block_table([1, 2])
        cache.commit(2, torch.zeros(1, 1, 512))

    def test_compressed_rows_share_physical_table_and_use_group_end_slots(self):
        blocks = torch.zeros(4, 2, 1, 512)
        keys = torch.zeros(4, 2, 1, 128)
        cache = BlockCompressedCache(blocks, keys, ratio=2)
        cache.set_block_table([3, 1])
        row = lambda value: torch.full((1, 1, 512), value, dtype=torch.float32)
        key = lambda value: torch.full((1, 1, 128), value, dtype=torch.float32)
        with self.assertRaises(ValueError):
            cache.append(0, row(1), key(10))
        cache.append(1, row(1), key(10))
        cache.append(3, row(2), key(20))
        actual_rows, actual_keys = cache.read()
        self.assertEqual(actual_rows[:, 0, 0].tolist(), [1, 2])
        self.assertEqual(actual_keys[:, 0, 0].tolist(), [10, 20])
        self.assertEqual(blocks[3, 1, 0, 0].item(), 1)
        self.assertEqual(keys[1, 1, 0, 0].item(), 20)
        self.assertFalse(cache.is_zero_copy)

    def test_ring_window_wraparound_rewind_and_zero_copy_compressed_slice(self):
        blocks = torch.zeros(40, 16, 1, 512)
        keys = torch.zeros(40, 16, 1, 128)
        pool = PagedBlockPool(None, {1: (blocks, keys)}, [0, 2], window=128)
        req = pool.new_request()
        req.set_block_table(list(range(1, 25)))
        self.assertIsInstance(req.windows[0], RingWindowCache)
        self.assertTrue(req.compressed[1].is_zero_copy)

        row = lambda value: torch.full((1, 1, 512), float(value), dtype=torch.float32)
        key = lambda value: torch.full((1, 1, 128), float(value), dtype=torch.float32)
        for pos in range(300):
            req.windows[0].commit(pos, row(pos))
            if pos % 2 == 1:
                req.compressed[1].append(pos, row(pos), key(pos * 10))

        # Simulate 8 speculative draft commits beyond pos=300, then verify pos=300 history is intact!
        for draft_pos in range(300, 308):
            req.windows[0].commit(draft_pos, row(99999))
        hist = req.windows[0].history(300, row(300))[:, 0, 0].tolist()
        self.assertEqual(hist, list(range(300 - 127, 301)))

        c_rows, c_keys = req.compressed[1].read()
        self.assertEqual(c_rows.shape, (150, 1, 512))
        self.assertEqual(c_rows[:, 0, 0].tolist(), list(range(1, 300, 2)))
        self.assertEqual(c_keys[:, 0, 0].tolist(), [p * 10 for p in range(1, 300, 2)])
        # Verify zero-copy view shares storage with underlying physical blocks
        self.assertEqual(c_rows.untyped_storage().data_ptr(), blocks.untyped_storage().data_ptr())


if __name__ == "__main__":
    unittest.main()
