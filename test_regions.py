"""Controlled versions of errors observed during manual inspection."""
import unittest

import numpy as np

from regions import foreground, flow_up


class RegionalTests(unittest.TestCase):
    def test_held_pose_survives_while_bystander_moves(self):
        background = np.full((180, 320), 170, np.uint8)
        previous = background.copy()
        previous[80:125, 100:123] = 35
        current = previous.copy()
        current[50:110, 200:230] = 40
        # A consecutive difference sees only the bystander.
        self.assertEqual(len(foreground(current, previous)), 1)
        boxes = foreground(current, background)
        self.assertEqual(len(boxes), 2)
        self.assertTrue(any(x <= 110 < x+w and y <= 90 < y+h for x,y,w,h,_ in boxes))

    def test_upward_motion_is_directional(self):
        image = np.zeros((180, 320), np.uint8)
        image[60:90, 50:80] = np.random.default_rng(2).integers(0, 256, (30, 30))
        up = flow_up(image, np.roll(image, -4, axis=0))
        down = flow_up(image, np.roll(image, 4, axis=0))
        self.assertGreater(up[65:85, 55:75].mean(), 2)
        self.assertLess(down[65:85, 55:75].mean(), 0.5)
