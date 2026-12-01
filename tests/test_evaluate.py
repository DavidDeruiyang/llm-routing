import unittest

import pandas as pd

from evaluate import evaluate_routes


class OfflineReplayTests(unittest.TestCase):
    def setUp(self):
        self.requests = pd.DataFrame({
            "cheap_correct": [1, 0, 1, 0],
            "strong_correct": [1, 1, 0, 0],
            "cheap_cost": [.001, .002, .003, .004],
            "strong_cost": [.010, .020, .030, .040],
        }, index=["a", "b", "c", "d"])

    def test_mixed_routes_match_hand_calculation_with_shuffled_ids(self):
        choices = pd.Series({"d": "strong", "c": "cheap", "b": "strong", "a": "cheap"})
        result = evaluate_routes(self.requests, choices, "strong")
        self.assertEqual(result["correct"], 3)
        self.assertAlmostEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["accuracy_delta_pp"], 25)
        self.assertAlmostEqual(result["usd_per_1000"], 16)
        self.assertAlmostEqual(result["savings_pct"], 36)
        self.assertAlmostEqual(result["strong_call_pct"], 50)

    def test_rejects_a_missing_request_replaced_by_an_unknown_id(self):
        choices = pd.Series("strong", index=["a", "b", "c", "unrelated"])
        with self.assertRaisesRegex(ValueError, "Decision IDs"):
            evaluate_routes(self.requests, choices, "strong")
