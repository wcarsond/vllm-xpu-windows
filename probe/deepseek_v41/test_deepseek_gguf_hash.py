import unittest
from types import SimpleNamespace

from deepseek_gguf_hash import EngramHash


class EngramHashTests(unittest.TestCase):
    def setUp(self):
        values = {
            "ple.layers": [1, 14],
            "ple.ngram_size": 3,
            "ple.heads_per_ngram": 2,
            "ple.layer_multipliers": [3, 5, 7, 11, 13, 17],
            "ple.head_offsets": [0, 5, 12, 23, 36, 53, 72, 95],
            "ple.head_vocab_sizes": [5, 7, 11, 13, 17, 19, 23, 29],
            "engram.token_map": [0, 1, 2, 3],
            "engram.pad_token_id": 2,
        }
        fields = {
            f"deepseek41.{name}": SimpleNamespace(contents=lambda v=value: v)
            for name, value in values.items()
        }
        tensors = [
            SimpleNamespace(
                name="per_layer_token_embd.weight",
                data=SimpleNamespace(shape=(124, 144)),
            )
        ]
        self.reader = SimpleNamespace(fields=fields, tensors=tensors)
        self.hasher = EngramHash(self.reader)

    def test_hashes_include_absolute_layer_offsets(self):
        self.assertEqual(self.hasher.hash_token(3, [0, 1], 1), [2, 10, 13, 35])
        self.assertEqual(self.hasher.hash_token(3, [0, 1], 14), [46, 59, 93, 110])

    def test_dead_or_missing_history_pads_all_longer_ngrams(self):
        self.assertEqual(self.hasher.hash_token(3, [0, -1], 1), [3, 8, 14, 23])
        self.assertEqual(self.hasher.hash_token(3, [], 1), [3, 8, 14, 23])
        with self.assertRaises(ValueError):
            self.hasher.hash_token(3, [], 2)

    def test_rejects_overlapping_bucket_ranges(self):
        self.reader.fields["deepseek41.ple.head_offsets"].contents = (
            lambda: [0, 4, 12, 23, 36, 53, 72, 95]
        )
        with self.assertRaises(ValueError):
            EngramHash(self.reader)


if __name__ == "__main__":
    unittest.main()
