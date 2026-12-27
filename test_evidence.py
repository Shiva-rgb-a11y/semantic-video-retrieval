import unittest

import numpy as np

from evidence import HUES, concepts, handoff_scores, verify, vivid_areas


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(["north", "north", "west"])
        self.views = np.array([[[.1, .2]], [[.1, .3]], [[.5, .1]]])
        self.scores = np.array([.33, .32, .25])
        self.colors = np.zeros((3, len(HUES)))

    @staticmethod
    def encode(_):
        return np.array([1., 0.])

    def check_text(self, text):
        return verify(text, self.scores, self.ids, self.views, self.colors, self.encode)

    def test_strong_scene_cannot_borrow_subject_from_another_clip(self):
        result = self.check_text("Show a dog running across a field.")
        self.assertGreater(result["gaps"]["dog"], .04)
        self.assertTrue(result["reasons"])
        self.views[1, 0, 0] = .49
        self.assertFalse(self.check_text("Show a dog running across a field.")["reasons"])

    def test_bright_patch_must_be_in_candidate_clip(self):
        frame = np.zeros((270, 480, 3), np.uint8)
        frame[10:25, 10:25] = (0, 255, 255)
        self.colors[2] = vivid_areas(frame)
        text = "A person wearing bright yellow clothing"
        self.assertTrue(self.check_text(text)["reasons"])
        self.colors[0] = self.colors[2]
        self.assertFalse(self.check_text(text)["reasons"])

    def test_non_vivid_colors_are_not_vetoed(self):
        self.assertFalse(self.check_text("A person wearing dark blue clothing")["reasons"])

    def test_weak_candidate(self):
        self.scores[:] = .1
        self.assertIn("weak rank score", self.check_text("a person")["reasons"])

    def test_handoff_keeps_scene(self):
        scores = handoff_scores("handing a parcel", self.scores, self.ids,
                                self.views, self.encode)
        self.assertEqual(scores.argmax(), 0)
        self.assertTrue(np.isneginf(scores[-1]))

    def test_extract_subject_and_location(self):
        self.assertEqual(list(concepts("Show a large dog in the living room.")),
                         ["dog", "living room"])
