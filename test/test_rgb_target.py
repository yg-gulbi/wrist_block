"""Exercise the bundled NanoTrack v2 weights on generated BGR arrays only."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rgb_target import Target


BOX = (270, 202, 330, 248)


def apple(x=300, y=225, radius=30, blur=1):
    bgr = np.full((480, 640, 3), (80, 105, 70), np.uint8)
    cv2.line(bgr, (x, y-radius//2), (x+radius//4, y-radius-4), (18, 45, 80), 3)
    cv2.circle(bgr, (x-radius//4, y), radius*3//4, (25, 20, 190), -1)
    cv2.circle(bgr, (x+radius//4, y), radius*3//4, (23, 21, 210), -1)
    cv2.circle(bgr, (x-radius//3, y-radius//3), radius//5, (130, 150, 240), -1)
    return cv2.blur(bgr, (blur, 3))


class TargetTest(unittest.TestCase):
    def setUp(self):
        self.target = Target()

    def test_moving_blurred_target_changes_scale(self):
        self.target.start(apple(), (*BOX, .93))
        box = BOX
        for x, y, r, blur in [(342, 248, 37, 15), (386, 263, 41, 19), (431, 282, 46, 21)]:
            center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
            box = self.target.locate(apple(x, y, r, blur), center, box)
            self.assertIsNotNone(box)
            left, top, right, bottom, score = box
            self.assertAlmostEqual((left+right)/2, x, delta=5)
            self.assertAlmostEqual((top+bottom)/2, y, delta=5)
            self.assertAlmostEqual(right-left, 2*r, delta=10)
            self.assertGreaterEqual(score, .90)
            self.assertLessEqual(score, 1.)

    def test_blank_frame_and_distant_prediction_do_not_move_the_exemplar(self):
        first = apple()
        self.assertIsNone(self.target.locate(first, (300, 225), BOX))
        self.target.start(first, BOX)
        original = self.target.locate(first, (300, 225), BOX)
        self.assertIsNotNone(original)
        self.assertIsNone(self.target.locate(np.zeros_like(first), (300, 225), BOX))
        self.assertIsNone(self.target.locate(first, (10, 390), BOX))
        self.assertIsNone(self.target.locate(first, (-1, 225), BOX))
        self.assertEqual(original, self.target.locate(first, (300, 225), BOX))

    def test_caller_controls_search_center_and_edges_are_clipped(self):
        self.target.start(apple(), BOX)
        # The previous box gives only scale. The target now touches the left edge.
        box = self.target.locate(apple(26, 108), (39, 98), BOX)
        self.assertIsNotNone(box)
        self.assertGreaterEqual(box[0], 0)
        self.assertAlmostEqual((box[0]+box[2])/2, 26, delta=6)
        self.assertAlmostEqual((box[1]+box[3])/2, 108, delta=6)


if __name__ == "__main__":
    unittest.main()
