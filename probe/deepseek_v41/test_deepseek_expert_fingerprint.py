import unittest

from deepseek_expert_fingerprint import ExpertFingerprint


class ExpertFingerprintTests(unittest.TestCase):
    def make_predictor(self, max_entries=3, history_per_path=2):
        return ExpertFingerprint(
            layers=5, experts=12, route_size=2, max_entries=max_entries,
            history_per_path=history_per_path,
        )

    def test_learns_actual_paths_and_prefers_exact_unordered_fingerprints(self):
        predictor = self.make_predictor()
        self.assertEqual(predictor.predict(0, [1, 2], 3, 2), [])
        predictor.observe(0, [2, 1], 3, [4, 5])
        predictor.observe(0, [1, 2], 3, [4, 6])
        predictor.observe(0, [1, 3], 3, [7, 8])
        self.assertEqual(predictor.predict(0, [1, 2], 3, 3), [4, 6, 5])
        self.assertEqual(predictor.predict(0, [1, 3], 3, 2), [7, 8])
        self.assertEqual(predictor.predict(0, [1, 2], 4, 2), [])

    def test_similar_fingerprint_and_bounded_recent_history(self):
        predictor = self.make_predictor(history_per_path=2)
        predictor.observe(0, [1, 2], 2, [3, 4])
        predictor.observe(0, [1, 2], 2, [5, 6])
        predictor.observe(0, [1, 2], 2, [7, 8])
        self.assertEqual(predictor.predict(0, [1, 9], 2, 4), [7, 8, 5, 6])
        self.assertEqual(predictor.predict(0, [9, 10], 2, 2), [])

    def test_lru_capacity_evicts_oldest_fingerprint(self):
        predictor = self.make_predictor(max_entries=2)
        predictor.observe(0, [1, 2], 2, [3, 4])
        predictor.observe(0, [5, 6], 2, [3, 4])
        predictor.predict(0, [1, 2], 2, 2)
        predictor.observe(0, [7, 8], 2, [3, 4])
        self.assertEqual(predictor.predict(0, [5, 6], 2, 2), [])
        self.assertEqual(len(predictor.entries), 2)

    def test_rejects_invalid_routes_layers_and_width(self):
        predictor = self.make_predictor()
        for route in ([1, 1], [1], [1, 12], [True, 1]):
            with self.subTest(route=route), self.assertRaises((TypeError, ValueError)):
                predictor.observe(0, route, 1, [1, 2])
        for source, target in ((0, 0), (2, 1), (-1, 1), (0, 5), (True, 1)):
            with self.subTest(source=source, target=target):
                with self.assertRaises((TypeError, ValueError)):
                    predictor.predict(source, [1, 2], target, 2)
        for width in (0, 13, True):
            with self.subTest(width=width), self.assertRaises((TypeError, ValueError)):
                predictor.predict(0, [1, 2], 1, width)


if __name__ == "__main__":
    unittest.main()
