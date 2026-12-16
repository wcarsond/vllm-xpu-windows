import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_expert_pool import ExpertPool


class BoundedReaderTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.arange(5 * 144, dtype=np.uint8).reshape(5, 144)
        self.experts = np.arange(3 * 4 * 144, dtype=np.uint8).reshape(3, 4, 144)
        tensors = [
            SimpleNamespace(
                name="per_layer_token_embd.weight",
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=self.rows,
            ),
            SimpleNamespace(
                name="blk.0.ffn_gate_exps.weight",
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=self.experts,
            ),
            SimpleNamespace(
                name="blk.1.engram_kv.weight",
                tensor_type=gguf.GGMLQuantizationType.Q4_K,
                data=self.rows,
            ),
            SimpleNamespace(
                name="blk.1.engram_gate.weight",
                tensor_type=gguf.GGMLQuantizationType.F32,
                data=np.ones((4, 8), dtype=np.float32),
            ),
        ]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "checkpoint.bin"
        offset = 0
        with path.open("wb") as file:
            for tensor in tensors:
                tensor.data_offset = offset
                tensor.n_bytes = tensor.data.nbytes
                file.write(tensor.data.tobytes())
                offset += tensor.n_bytes
        with patch("deepseek_gguf_paging.gguf.GGUFReader") as reader:
            reader.return_value.tensors = tensors
            self.pager = BoundedGGUFReader(
                path, max_read_bytes=2 * 4 * 144,
                min_commit_bytes=0, min_physical_bytes=0,
            )
        self.addCleanup(self.pager.close)

    def test_selects_independent_rows_and_experts_in_requested_order(self):
        rows = self.pager.read_engram_rows([4, 1, 4])
        np.testing.assert_array_equal(rows, self.rows[[4, 1, 4]])
        experts = self.pager.read_experts("blk.0.ffn_gate_exps.weight", [2, 0])
        np.testing.assert_array_equal(experts, self.experts[[2, 0]])
        rows[0, 0] = 0
        experts[0, 0, 0] = 0
        self.assertNotEqual(rows[0, 0], self.rows[4, 0])
        self.assertNotEqual(experts[0, 0, 0], self.experts[2, 0, 0])
        matrix = self.pager.read_matrix_rows("blk.1.engram_kv.weight", 1, 2)
        np.testing.assert_array_equal(matrix, self.rows[1:3])
        matrix[0, 0] = 0
        self.assertNotEqual(matrix[0, 0], self.rows[1, 0])
        gate = self.pager.read_f32_tensor("blk.1.engram_gate.weight")
        gate[0, 0] = 0
        self.assertEqual(self.pager.tensors["blk.1.engram_gate.weight"].data[0, 0], 1)

    def test_rejects_oversized_and_invalid_reads(self):
        with self.assertRaises(MemoryError):
            self.pager.read_engram_rows([0] * 9)
        with self.assertRaises(MemoryError):
            self.pager.read_experts("blk.0.ffn_gate_exps.weight", [0, 1, 2])
        for invalid in (-1, 5, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises((IndexError, TypeError)):
                    self.pager.read_engram_rows([invalid])
        with self.assertRaises(ValueError):
            self.pager.read_experts("per_layer_token_embd.weight", [0])
        for start, count in ((-1, 1), (0, -1), (4, 2), (True, 1)):
            with self.subTest(start=start, count=count):
                with self.assertRaises((IndexError, TypeError)):
                    self.pager.read_matrix_rows("blk.1.engram_kv.weight", start, count)

    def test_guards_both_physical_and_commit_headroom(self):
        for available_commit, available_physical in ((0, 1000), (1000, 0)):
            with self.subTest(commit=available_commit, physical=available_physical):
                with patch("deepseek_gguf_paging.memory") as memory:
                    memory.return_value = (available_commit, available_physical)
                    with self.assertRaises(MemoryError):
                        self.pager.read_engram_rows([0])

    def test_checks_headroom_before_mapping_checkpoint(self):
        with patch("deepseek_gguf_paging.memory", return_value=(0, 1000)):
            with patch("deepseek_gguf_paging.gguf.GGUFReader") as reader:
                with self.assertRaises(MemoryError):
                    BoundedGGUFReader("ignored", min_commit_bytes=10, min_physical_bytes=10)
                reader.assert_not_called()

    def test_reads_matrix_chunks_into_reused_buffer(self):
        buffer = np.empty((2, 144), dtype=np.uint8)
        self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 0, buffer)
        np.testing.assert_array_equal(buffer, self.rows[:2])
        self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 2, buffer)
        np.testing.assert_array_equal(buffer, self.rows[2:4])
        self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 4, buffer[:1])
        np.testing.assert_array_equal(buffer[0], self.rows[4])

        with self.assertRaises(ValueError):
            self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 0, buffer[:, :10])
        with self.assertRaises(IndexError):
            self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 4, buffer)
        buffer.flags.writeable = False
        with self.assertRaises(ValueError):
            self.pager.read_matrix_rows_into("blk.1.engram_kv.weight", 0, buffer)

    def test_reads_file_not_mapping_and_detects_short_read(self):
        self.rows.fill(0)
        expected = np.arange(2 * 144, dtype=np.uint8).reshape(2, 144)
        np.testing.assert_array_equal(
            self.pager.read_matrix_rows("blk.1.engram_kv.weight", 0, 2), expected
        )
        with patch.object(self.pager, "_file", io.BytesIO(b"short")):
            with self.assertRaisesRegex(EOFError, "Unexpected EOF"):
                self.pager.read_engram_rows([0])

    def test_concurrent_expert_reads_keep_independent_offsets(self):
        def read(expert):
            return self.pager.read_experts("blk.0.ffn_gate_exps.weight", [expert])[0]

        with ThreadPoolExecutor(max_workers=2) as executor:
            ids = [2, 0, 1, 0, 2, 1] * 8
            results = list(executor.map(read, ids))
        for expert, result in zip(ids, results):
            np.testing.assert_array_equal(result, self.experts[expert])

    def test_reads_experts_into_reused_buffer(self):
        buffer = np.empty((1, 4, 144), dtype=np.uint8)
        for expert in (2, 0, 1):
            self.pager.read_experts_into("blk.0.ffn_gate_exps.weight", [expert], buffer)
            np.testing.assert_array_equal(buffer[0], self.experts[expert])
        with self.assertRaises(ValueError):
            self.pager.read_experts_into(
                "blk.0.ffn_gate_exps.weight", [0], buffer[:, :, :10]
            )


class ExpertPoolTests(unittest.TestCase):
   def setUp(self):
       names = [
           f"blk.{layer}.ffn_{part}_exps.weight"
           for layer in range(2) for part in ("gate", "up", "down")
       ]
       self.data = {
           name: np.arange(12, dtype=np.uint8).reshape(3, 2, 2) + index
           for index, name in enumerate(names)
       }
       self.pager = SimpleNamespace(
           tensors={name: SimpleNamespace(data=data) for name, data in self.data.items()},
           read_experts=lambda name, ids: self.data[name][ids].copy(),
       )
       self.pool = ExpertPool(self.pager, budget_bytes=24, layers=2)

   def test_retains_selected_expert_and_bypasses_others(self):
       name = "blk.0.ffn_gate_exps.weight"
       self.pool.prepare(0, [0, 1])
       initial = self.pool.get(0, name, 0)
       np.testing.assert_array_equal(initial, self.data[name][[0]])
       self.assertIsNone(self.pool.get(0, name, 1))
       self.pool.prepare(0, [1, 0])
       self.assertIs(self.pool.get(0, name, 0), initial)
       self.pool.prepare(0, [1, 2])
       self.assertIsNone(self.pool.get(0, name, 0))
       np.testing.assert_array_equal(self.pool.get(0, name, 1), self.data[name][[1]])
       self.assertEqual(self.pool.hits, 1)
       self.assertEqual(self.pool.misses, 2)
       self.assertLessEqual(self.pool.bytes, 24)

   def test_concurrent_reads_share_one_allocation(self):
       name = "blk.1.ffn_down_exps.weight"
       self.pool.prepare(1, [2])
       with ThreadPoolExecutor(max_workers=2) as executor:
           results = list(executor.map(lambda _: self.pool.get(1, name, 2), range(8)))
       self.assertTrue(all(result is results[0] for result in results))
       self.assertEqual((self.pool.hits, self.pool.misses), (7, 1))

   def test_rejects_too_small_budget(self):
       with self.assertRaisesRegex(ValueError, "cannot hold one expert"):
           ExpertPool(self.pager, budget_bytes=11, layers=2)

   def test_partial_budget_bypasses_unallocated_layers(self):
       pool = ExpertPool(self.pager, budget_bytes=12, layers=2)
       pool.prepare(0, [0])
       self.assertIsNone(pool.get(0, "blk.0.ffn_gate_exps.weight", 0))
       pool.prepare(1, [0])
       self.assertIsNotNone(pool.get(1, "blk.1.ffn_gate_exps.weight", 0))
       self.assertLessEqual(pool.bytes, 12)

   def test_full_pool_stays_bounded_across_replacement(self):
       for layer in range(2):
           self.pool.prepare(layer, [0])
           for part in ("gate", "up", "down"):
               self.pool.get(layer, f"blk.{layer}.ffn_{part}_exps.weight", 0)
       self.assertEqual(self.pool.bytes, 24)
       self.pool.prepare(0, [1])
       for part in ("gate", "up", "down"):
           self.pool.get(0, f"blk.0.ffn_{part}_exps.weight", 1)
       self.assertEqual(self.pool.bytes, 24)

   def test_failed_read_is_not_cached(self):
       self.pool.prepare(0, [0])
       name = "blk.0.ffn_gate_exps.weight"
       with patch.object(self.pager, "read_experts", side_effect=EOFError):
           with self.assertRaises(EOFError):
               self.pool.get(0, name, 0)
       self.assertEqual(self.pool.bytes, 0)
       np.testing.assert_array_equal(self.pool.get(0, name, 0), self.data[name][[0]])


if __name__ == "__main__":
    unittest.main()
