import unittest

import numpy as np
import pandas as pd

from train import probability_sweep


class ProbabilityRoutingTests(unittest.TestCase):
    def test_tied_scores_stay_together_and_high_scores_select_cheap(self):
        requests = pd.DataFrame({
            "cheap_correct": [1, 1, 0, 0], "strong_correct": [1, 1, 1, 1],
            "cheap_cost": [.001] * 4, "strong_cost": [.01] * 4,
        })
        curve = probability_sweep(requests, "cheap", "strong", np.array([1., .8, .2, .2]), 0)
        winner = curve.loc[curve.selected].iloc[0]
        self.assertAlmostEqual(winner.threshold, .8)
        self.assertAlmostEqual(winner.savings_pct, 45)
        self.assertEqual(curve.strong_call_pct.tolist(), [0, 50, 75, 100])
