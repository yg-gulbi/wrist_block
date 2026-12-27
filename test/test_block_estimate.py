"""BL-01. Early estimates must not affect confirmation or simulated motion."""

import unittest

import numpy as np

from test_rgb_flight import geometry, observation
from block_estimate import early_estimate
from rgb_flight import FlightPredictor, PreviewPredictor
from rgb_motion import MotionPreview


class TestBlockEstimate(unittest.TestCase):
    def test_four_points_preview_only_until_normal_confirmation(self):
        for cls in (FlightPredictor, PreviewPredictor):
            predictor, baseline = cls(geometry()), cls(geometry())
            motion = MotionPreview(geometry())
            for i in range(8):
                t = i/30
                sample = observation(t)
                fit = predictor.update(t, sample, 50.)
                estimate = early_estimate(predictor, fit, t, 50.)
                self.assertEqual(fit, baseline.update(t, sample, 50.))
                preview = motion.update(t, sample, fit, 50.)
                if i < 7:
                    self.assertIsNone(fit["target"])
                    self.assertEqual(preview["status"], "released")
                if 3 <= i < 7:
                    np.testing.assert_allclose(estimate["target"], [.38, .23, .55], atol=1e-8)
                    self.assertAlmostEqual(estimate["contact_s"], .45)
                    self.assertAlmostEqual(estimate["time_left_ms"], (.45-t)*1000 - 50.)
                    self.assertGreater(estimate["uncertainty_m"], 0.)
                    estimate["target"][0] = -1.  # Diagnostics cannot alter the next fit.
                else:
                    self.assertIsNone(estimate)
            self.assertEqual(fit["status"], "confirmed")

    def test_reject_invalid_and_expired_arcs(self):
        for case in ("receding", "hand", "outside", "expired"):
            with self.subTest(case=case):
                predictor = FlightPredictor(geometry())
                for i in range(4):
                    t = i/30
                    row = observation(t, contact=.14 if case == "expired" else .45)
                    if case == "receding":
                        row["xyz"][1] = .9 + t
                    elif case == "hand":
                        row["xyz"][2] = .6
                    elif case == "outside":
                        row["xyz"][0] = .8
                    fit = predictor.update(t, row, 50.)
                self.assertEqual(fit["status"], "collecting")
                self.assertIsNone(early_estimate(predictor, fit, t, 50.))

    def test_no_candidate_from_stale_or_interrupted_history(self):
        for changes in (dict(xyz=None), dict(xyz=[.1, .2, .3]), dict(track_id=3),
                        dict(source="template"), dict(at_hand=True)):
            with self.subTest(changes=changes):
                predictor = FlightPredictor(geometry())
                for i in range(4):
                    t = i/30
                    fit = predictor.update(t, observation(t), 50.)
                self.assertIsNotNone(early_estimate(predictor, fit, t, 50.))
                self.assertIsNone(early_estimate(predictor, fit, t, 101.))
                self.assertIsNone(early_estimate(predictor, fit, t+.01, 50.))
                fit = predictor.update(4/30, observation(4/30, **changes), 50.)
                self.assertIsNone(early_estimate(predictor, fit, 4/30, 50.))
