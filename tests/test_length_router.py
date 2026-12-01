import unittest

import pandas as pd

from length_router import threshold_sweep


class LengthRouterTests(unittest.TestCase):
    def test_sweep_can_recover_after_an_infeasible_cutoff(self):
        frame = pd.DataFrame({
            "prompt": ["a", "b c", "d e", "f g h"],
            "cheap_correct": [0, 1, 1, 0], "strong_correct": [1, 0, 1, 1],
            "cheap_cost": [.001] * 4, "strong_cost": [.010] * 4,
        })
        curve = threshold_sweep(frame, "cheap", "strong", 0)
        self.assertEqual(curve.max_cheap_words.tolist(), [0, 1, 2, 3])
        winner = curve.loc[curve.selected].iloc[0]
        self.assertEqual(winner.max_cheap_words, 2)
        self.assertEqual(winner.correct, 3)
        self.assertAlmostEqual(winner.savings_pct, 67.5)
        self.assertAlmostEqual(winner.strong_call_pct, 25)
