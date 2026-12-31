"""Exercise RGB association with synthetic frames. No models, camera or ROS."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rgb_track import AppleTracker


PERSON = (130, 100, 250, 340, .98)
WRIST = (220, 190, .95, 9, 0)
K = (400., 400., 320., 240.)
RED = (0, 0, 230)


class Detectors:
    """Return all bright objects, regardless of colour, in crop coordinates."""

    def __init__(self):
        self.people = [PERSON]
        self.wrists = [WRIST]
        self.pose_calls = 0
        self.crops = []
        self.miss = False

    def pose(self, bgr):
        self.pose_calls += 1
        return self.people, self.wrists

    def apples(self, crop):
        self.crops.append(crop.shape[:2])
        if self.miss:
            return []
        mask = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [(x, y, x+w, y+h, .91) for x, y, w, h in map(cv2.boundingRect, contours)]


class RGBTrack(unittest.TestCase):
    def setUp(self):
        self.models = Detectors()
        self.stamp = 0.
        self.tracker = AppleTracker(self.models, dict(
            T_base_color=np.array([[1., 0., 0., .30], [0., 0., 1., .10],
                                   [0., -1., 0., .35], [0., 0., 0., 1.]]),
            object=dict(radius_m=.04),
            face=np.array([.30, .10, .35]),
            normal=np.array([0., 1., 0.]),
            observation=dict(near_m=.30, far_m=1.4, half_width_m=.50,
                             min_height_m=0., max_height_m=.60),
        ))

    def frame(self, xs=(220,), color=RED, depth_mm=960, dt=.033, wrist_mm=0):
        self.stamp += dt
        bgr = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros(bgr.shape[:2], np.uint16)
        if wrist_mm:
            depth[184:197, 214:227] = wrist_mm
        for x in xs:
            patch = np.s_[174:206, x-16:x+16]
            bgr[patch] = color
            depth[patch] = depth_mm
        return self.tracker.update(self.stamp, bgr, depth, K)

    def hold(self, depth_mm=960):
        for _ in range(5):
            result = self.frame(depth_mm=depth_mm)
            self.assertEqual(result["state"], "acquiring")
            self.assertIsNone(result["track_id"])
        result = self.frame(depth_mm=depth_mm)
        self.assertEqual(result["state"], "held")
        self.assertTrue(result["at_hand"])
        self.assertIsNotNone(result["track_id"])
        return result

    def test_optional_range_limit_skips_only_measured_background(self):
        self.hold(depth_mm=1500)  # Unlimited by default.
        self.tracker.reset()
        self.tracker.max_range_m = 1.2
        for _ in range(8):
            self.assertEqual(self.frame(depth_mm=1500)["state"], "waiting_ball")
        self.hold(depth_mm=960)
        self.tracker.reset()
        self.hold(depth_mm=0)  # Unknown depth is not evidence of the background.

    def test_person_and_wrist_required_before_apple_inference(self):
        for people, wrists in (([], []), ([PERSON], [])):
            self.models.people, self.models.wrists = people, wrists
            self.assertIsNone(self.frame()["roi"])
        self.assertFalse(self.models.crops)
        self.models.wrists = [WRIST]
        result = self.frame()
        x, y, r, b = result["roi"]
        self.assertEqual(self.models.crops, [(b-y, r-x)])
        self.assertTrue(0 < x < WRIST[0] < r < 640 and 0 < y < WRIST[1] < b < 480)
        self.assertEqual(result["apple"][:4], (204, 174, 236, 206))

    def test_red_near_wrist_and_unambiguous(self):
        blue = self.frame(color=(230, 0, 0))
        self.assertEqual(blue["state"], "waiting_ball")
        far = self.frame((272,))
        self.assertGreaterEqual(far["roi"][2], 288)  # Entire detection inside the crop.
        self.assertEqual(far["state"], "waiting_ball")
        both = self.frame((195, 245))
        self.assertEqual(both["state"], "ambiguous")
        self.assertIsNone(both["apple"])
        self.hold()

    def test_hold_requires_stability_and_elapsed_time(self):
        for x in (200, 240) * 3:
            self.assertEqual(self.frame((x,))["state"], "acquiring")
        for _ in range(6):
            self.assertEqual(self.frame(dt=.010)["state"], "acquiring")
        self.assertEqual(self.frame(dt=.055)["state"], "held")

    def test_two_separations_then_skip_pose_outside_person_region(self):
        held = self.hold()
        first = self.frame((272,))
        self.assertFalse(first["at_hand"])
        self.assertEqual(first["state"], "held")
        second = self.frame((306,))
        self.assertEqual(second["state"], "separated")
        self.assertGreater(second["apple"][0], PERSON[2])
        calls = self.models.pose_calls
        flight = self.frame((340,))
        self.assertGreater(flight["apple"][0], held["roi"][2])
        self.assertEqual(flight["state"], "separated")
        self.assertEqual(flight["track_id"], held["track_id"])
        gap = self.frame(())
        self.assertEqual(gap["state"], "coasting")
        self.assertGreater(gap["predicted"][0], 340)
        resumed = self.frame((408,))
        self.assertEqual(resumed["state"], "separated")
        self.assertEqual(resumed["track_id"], held["track_id"])
        self.assertEqual(self.models.pose_calls, calls)

    def test_recheck_returns_to_held_after_apparent_separation(self):
        held = self.hold()
        self.frame((272,))
        self.assertEqual(self.frame((306,))["state"], "separated")
        self.models.wrists = [(380, 190, .95, 9, 0)]
        for x in (340, 360, 375, 380, 380, 380):
            self.assertFalse(self.frame((x,))["pose_checked"])
        result = self.frame((380,))
        self.assertTrue(result["pose_checked"])
        self.assertTrue(result["at_hand"])
        self.assertEqual(result["state"], "held")
        self.assertEqual(result["track_id"], held["track_id"])
        self.assertTrue(self.frame((380,))["pose_checked"])

    def test_missing_wrists_cannot_confirm_release(self):
        held = self.hold()
        self.models.wrists = []
        for x in (272, 306, 340, 375, 390):
            result = self.frame((x,))
            self.assertEqual(result["state"], "tracking")
            self.assertEqual(result["track_id"], held["track_id"])
            self.assertFalse(result["at_hand"])

    def test_other_wrist_cannot_confirm_release(self):
        self.hold()
        self.models.wrists = [(380, 190, .9, 10, 0)]
        for _ in range(3):
            self.assertEqual(self.frame()["state"], "tracking")

    def test_multiple_people_one_apple_and_detector_reordering(self):
        other = (425, 100, 530, 330, .9)
        self.models.people = [PERSON, other]
        self.models.wrists = [WRIST, (445, 190, .9, 10, 1)]
        two = self.frame((220, 445))
        self.assertEqual(two["state"], "ambiguous")
        self.assertEqual(len(two["rois"]), 2)
        held = self.hold()
        self.models.people.reverse()
        self.models.wrists = [(445, 190, .9, 10, 0), (*WRIST[:4], 1)]
        after = self.frame()
        self.assertEqual(after["track_id"], held["track_id"])
        self.assertTrue(after["at_hand"])
        self.assertEqual(self.frame((272,))["state"], "held")
        self.assertEqual(self.frame((306,))["state"], "separated")

    def test_zoom_requires_classifier_and_restores_full_coordinates(self):
        original = self.models.apples
        self.models.apples = lambda crop: original(crop) if max(crop.shape[:2]) < 120 else []
        held = self.hold()
        self.assertEqual(held["zoom_count"], 1)
        self.assertEqual(held["apple"][:4], (204, 174, 236, 206))
        self.assertEqual(self.frame((242,))["apple"][:4], (226, 174, 258, 206))
        self.tracker.reset()
        self.models.miss = True
        for _ in range(7):
            self.assertEqual(self.frame()["state"], "waiting_ball")

    def test_approaching_lens_while_still_close_in_projection(self):
        held = self.hold()
        # The apple moves out in front of the hand, still inside its 48 px gate.
        self.assertEqual(self.frame((250,), depth_mm=840, wrist_mm=1150)["state"], "held")
        result = self.frame((250,), depth_mm=720, wrist_mm=1150)
        self.assertEqual(result["state"], "separated")
        self.assertEqual(result["track_id"], held["track_id"])

    def test_motion_together_with_hand_is_not_a_throw(self):
        self.hold()
        for z in (840, 720, 650):
            result = self.frame((250,), depth_mm=z, wrist_mm=z+100)
            self.assertEqual(result["state"], "held")

    def test_withdrawing_hand_from_stationary_apple_is_not_a_throw(self):
        self.hold()
        self.models.wrists = [(150, 190, .95, 9, 0)]
        for _ in range(4):
            self.assertNotEqual(self.frame()["state"], "separated")

    def test_template_cannot_prolong_yolo_gap_indefinitely(self):
        self.hold()
        self.models.miss = True
        self.assertEqual(self.frame(dt=.07)["source"], "template")
        self.assertEqual(self.frame(dt=.06)["state"], "track_lost")

    def test_clicked_apple_can_continue_without_fruit_detections(self):
        from rgb_target import Target
        self.tracker.target = Target()
        self.models.miss = True
        self.tracker.select(221, 191)
        held = self.frame()
        self.assertEqual(held["state"], "held")
        self.assertEqual(held["selection"], "captured")
        self.assertEqual(held["source"], "click")
        self.assertIsNone(held["apple"][4])
        for x in (230, 246, 269, 290, 310, 330):
            result = self.frame((x,))
            self.assertEqual(result["source"], "NanoTrack")
            self.assertEqual(result["track_id"], held["track_id"])
        self.assertEqual(result["state"], "separated")
        self.tracker.reset()
        self.assertEqual(self.frame()["state"], "waiting_ball")

    def test_click_requires_wrist_and_red(self):
        self.tracker.select(220, 190)
        self.assertEqual(self.frame(color=(200, 0, 0))["selection"], "no_red")
        self.tracker.select(410, 190)
        self.assertEqual(self.frame((410,))["selection"], "no_wrist")
        self.assertFalse(self.tracker.locked)

    def test_first_yolo_detection_can_seed_visual_confirmation(self):
        from rgb_target import Target
        self.tracker.target = Target()
        self.assertEqual(self.frame()["source"], "YOLO")
        self.models.miss = True
        for _ in range(5):
            result = self.frame()
            self.assertEqual(result["source"], "NanoTrack")
        self.assertEqual(result["state"], "held")

    def test_gap_and_reacquisition_keep_identity_and_exclude_predictions_from_trail(self):
        held = self.hold()
        gap = self.frame(())
        self.assertEqual(gap["state"], "coasting")
        self.assertEqual(gap["predicted"], (220., 190.))
        self.assertIsNone(gap["apple"])
        self.assertIsNone(gap["xyz"])
        self.assertEqual(gap["trail"], held["trail"])
        resumed = self.frame((225,))
        self.assertEqual(resumed["track_id"], held["track_id"])
        self.assertEqual(resumed["source"], "YOLO")
        self.assertEqual(resumed["trail"][-1], (225., 190.))

    def test_template_only_bridges_a_short_detector_miss(self):
        self.hold()
        self.models.miss = True
        matched = self.frame((231,))
        self.assertEqual(matched["source"], "template")
        self.assertEqual(matched["trail"][-1], (231., 190.))
        self.assertEqual(self.frame(dt=.060)["state"], "coasting")

    def test_distractor_or_ambiguous_detections_cannot_take_over_track(self):
        held = self.hold()
        for xs in ((300,), (195, 245), ()):
            gap = self.frame(xs)
            self.assertEqual(gap["state"], "coasting")
            self.assertIsNone(gap["apple"])
            self.assertEqual(gap["trail"], held["trail"])
        lost = self.frame()
        self.assertEqual(lost["state"], "track_lost")
        self.assertIsNone(lost["track_id"])
        self.assertNotEqual(self.hold()["track_id"], held["track_id"])

    def test_depth_is_optional_for_identity_and_uses_colour_optical_frame(self):
        held = self.hold(depth_mm=0)
        for result in (held, self.frame(depth_mm=4500)):
            self.assertIsNone(result["xyz"])
            self.assertIsNone(result["in_view"])
            self.assertEqual(result["track_id"], held["track_id"])
        measured = self.frame()
        # Ray in the colour camera at (220,190), then rotate +Z to base +Y.
        z = .96 + .04 / np.linalg.norm([-.25, -.125, 1.])
        np.testing.assert_allclose(measured["xyz"], [.30-.25*z, .10+z, .35+.125*z])
        self.assertTrue(measured["in_view"])
        outside = self.frame(depth_mm=1500)
        self.assertIsNotNone(outside["xyz"])
        self.assertFalse(outside["in_view"])
        self.assertEqual(outside["track_id"], held["track_id"])


if __name__ == "__main__":
    unittest.main()
