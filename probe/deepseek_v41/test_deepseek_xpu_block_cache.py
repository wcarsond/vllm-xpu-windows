import unittest

import torch

from deepseek_xpu_block_cache import BlockCompressedCache, BlockWindowCache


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


if __name__ == "__main__":
    unittest.main()
