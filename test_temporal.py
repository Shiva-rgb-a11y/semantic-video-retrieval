import unittest

import numpy as np

from temporal import normalize_order, transition_scores


class TemporalTests(unittest.TestCase):
    def test_leading_clause_returns_requested_action_first(self):
        self.assertEqual(normalize_order("After sitting down, show a child smiling."),
                         "show a child smiling after sitting down")
        self.assertEqual(normalize_order("Before leaving, find a wave."),
                         "find a wave before leaving")
        self.assertEqual(normalize_order("run after walking"), "run after walking")

    def test_transition_uses_earlier_anchor_and_later_pose(self):
        ids = np.array(["east"] * 9)
        target = np.zeros(9)
        target[[0, 7]] = 1
        anchor = np.zeros(9)
        anchor[2] = 1
        motion = np.zeros(9)
        motion[5] = 5
        scores = transition_scores(ids, target, anchor, motion)
        self.assertEqual(scores.argmax(), 7)
        self.assertAlmostEqual(scores[7], 1.1)
        self.assertTrue(np.isneginf(scores[0]))

    def test_transition_cannot_borrow_another_clip(self):
        ids = np.array(["a"] * 4 + ["b"] * 4)
        values = np.ones(len(ids))
        self.assertTrue(np.isneginf(transition_scores(ids, values, values, values)).all())
