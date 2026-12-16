import unittest
from types import SimpleNamespace

from deepseek_gguf_attention import AttentionLayout


def reader(**overrides):
    values = {
        "block_count": 6,
        "attention.compress_ratios": [0, 2, 2, 1, 1, 0, 0],
        "attention.kv_source_layers": [1, 3],
        "attention.indexer.source_layers": [1, 2, 3],
        "attention.indexer.candidate_source_layer": 3,
        "attention.indexer.candidate_top_k_blocks": 32,
        "attention.indexer.candidate_block_size": 8,
    }
    values.update(overrides)
    return SimpleNamespace(
        fields={
            "deepseek41." + key: SimpleNamespace(contents=lambda value=value: value)
            for key, value in values.items()
        }
    )


class AttentionLayoutTests(unittest.TestCase):
    def test_resolves_latest_compatible_sources_and_ignores_draft_layers(self):
        layout = AttentionLayout.from_reader(reader())
        self.assertEqual(layout.ratios, (0, 2, 2, 1, 1, 0))
        self.assertEqual(layout.kv_sources, (-1, 1, 1, 3, 3, -1))
        self.assertEqual(layout.index_sources, (-1, 1, 2, 3, 3, -1))
        self.assertEqual(
            (layout.candidate_source, layout.candidate_top_k_blocks, layout.candidate_block_size),
            (3, 32, 8),
        )

    def test_rejects_bad_sources_and_candidate_selection(self):
        cases = (
            {"attention.kv_source_layers": [0, 3]},
            {"attention.kv_source_layers": [2, 3]},
            {"attention.indexer.source_layers": [1, 2]},
            {"attention.indexer.candidate_source_layer": 2},
            {"attention.indexer.candidate_block_size": 0},
            {"attention.compress_ratios": [0, 2, 3, 1, 1, 0]},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    AttentionLayout.from_reader(reader(**changes))


if __name__ == "__main__":
    unittest.main()
