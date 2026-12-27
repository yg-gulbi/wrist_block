"""TCP-06. Exposure-time parabolic search hints cannot become measurements."""

from types import SimpleNamespace
import unittest

import numpy as np

from test_rgb_flight import geometry, observation
from test_rgb_track import Detectors, K
from rgb_flight import FlightPredictor, PreviewPredictor
from rgb_track import AppleTracker
from tcp_preview import TCPPreview
from tcp_search import BallSearch


CAMERA = np.array([[1., 0., 0., .38], [0., 0., 1., 0.],
                   [0., -1., 0., .55], [0., 0., 0., 1.]])
SHAPE = (480, 640, 3)


class TestFilteredSearch(unittest.TestCase):
    def setUp(self):
        self.predictor = FlightPredictor(geometry())
        self.search = BallSearch(filtered=True)
        self.baseline = BallSearch()

    def update(self, t, **changes):
        fit = self.predictor.update(1_798_354_919.+t, observation(t, **changes), 25.)
        self.baseline.update(self.predictor, fit, t)
        self.search.update(self.predictor, fit, t)
        return fit

    def test_early_search_uses_measured_exposures_and_next_camera_only(self):
        for i, t in enumerate((0., .021, .055)):
            fit = self.update(t)
            self.assertEqual(fit["status"], "collecting")
            self.assertIsNone(fit["target"])
            self.assertIsNone(self.baseline.project(t+.017, 1, CAMERA, K, SHAPE))
            if i < 2:
                self.assertIsNone(self.search.project(t+.017, 1, CAMERA, K, SHAPE))
        camera = CAMERA.copy()
        camera[0, 3] += .008
        hint = self.search.project(.091, 1, camera, K, SHAPE)
        x, y, z = observation(.091)["xyz"]
        np.testing.assert_allclose(hint, [320+400*(x-.388)/y, 240-400*(z-.55)/y], atol=.01)
        self.assertEqual(len(self.predictor.samples), 3)
        for (_, xyz), t in zip(self.predictor.samples, (0., .021, .055)):
            np.testing.assert_array_equal(xyz, observation(t)["xyz"])
        self.assertEqual(self.update(.091, xyz=None)["status"], "missing_depth")
        self.assertEqual(len(self.predictor.samples), 3)
        self.assertIsNotNone(self.search.project(.11, 1, CAMERA, K, SHAPE))
        self.assertIsNone(self.search.project(.12, 1, CAMERA, K, SHAPE))

    def test_rejects_jump_slow_release_and_new_track(self):
        for t in (0., .03, .06):
            self.update(t)
        bad = observation(.09)["xyz"] + [.080, 0, 0]
        self.assertEqual(self.update(.09, xyz=bad)["status"], "collecting")
        self.assertIsNone(self.search.project(.1, 1, CAMERA, K, SHAPE))
        for t in (.12, .15, .18):
            self.update(t, track_id=2, xyz=[.38, 1.5-.3*t, .6])
        self.assertIsNone(self.search.project(.19, 2, CAMERA, K, SHAPE))
        for t in (.21, .24, .27):
            self.update(t, track_id=3)
        self.assertIsNotNone(self.search.project(.28, 3, CAMERA, K, SHAPE))
        self.update(.29, track_id=4)
        self.assertIsNone(self.search.project(.30, 4, CAMERA, K, SHAPE))

    def test_validated_fit_supersedes_filter_and_stale_resets(self):
        for i in range(8):
            fit = self.update(i/30)
        self.assertEqual(fit["status"], "confirmed")
        np.testing.assert_array_equal(self.search.project(.25, 1, CAMERA, K, SHAPE),
                                      self.baseline.project(.25, 1, CAMERA, K, SHAPE))
        self.search.update(self.predictor, {"status": "stale"}, .26)
        self.assertIsNone(self.search.project(.27, 1, CAMERA, K, SHAPE))


class TestBallSearch(unittest.TestCase):
    def setUp(self):
        self.search = BallSearch()
        self.g = dict(geometry(), T_base_color=CAMERA, observation={})
        self.tracker = AppleTracker(Detectors(), self.g, search=self.search)
        self.predictor = PreviewPredictor(self.g)

    def test_across_apex_and_descent_at_next_exposure(self):
        stamp = 1_798_354_919.
        for i in range(12):
            t = i/30
            fit = self.predictor.update(stamp+t, observation(t), 30.)
            self.search.update(self.predictor, fit, t)
            following = t+.030
            pred = self.search.project(following, 1, CAMERA, K, SHAPE)
            if i < 5:
                self.assertIsNone(pred)
                continue
            x, y, z = observation(following)["xyz"]
            np.testing.assert_allclose(pred, [320+400*(x-.38)/y, 240-400*(z-.55)/y], atol=.1)
        self.assertEqual(self.search.used, 7)

    def seed(self):
        p = SimpleNamespace(track_id=1, samples=[(12., np.array([.38, .52, .55]))], drag=0.)
        self.search.update(p, dict(status="confirmed", ballistic=True, velocity=[0., -2., -2.]), 2.)

    def test_late_motion_can_still_predict_the_next_camera_exposure(self):
        preview = TCPPreview(self.g, self.predictor)
        for i in range(8):
            t = i/30
            row = observation(t, contact=.26)
            fit = self.predictor.update(t, row, 30.)
            self.search.update(self.predictor, fit, t)
            motion = preview.update(t, row, fit, 30.)
        self.assertEqual(fit["status"], "late")
        self.assertEqual(motion["status"], "expired")
        self.assertIsNone(motion["goal"])
        self.assertEqual(self.search.stamp, t)
        self.assertIsNotNone(self.search.project(t+.017, 1, CAMERA, K, SHAPE))
        self.search.update(self.predictor, dict(fit, uncertainty_m=.2), t)
        self.assertIsNone(self.search.project(t+.017, 1, CAMERA, K, SHAPE))

    def test_invalid_or_old_predictions_and_changed_id_are_not_used(self):
        self.seed()
        for stamp, tid in ((2., 1), (2.03, 2), (2.061, 1)):
            self.assertIsNone(self.search.project(stamp, tid, CAMERA, K, SHAPE))
        self.assertIsNone(self.search.project(2.03, 1, CAMERA, K, (40, 60, 3)))
        self.assertIsNone(self.search.project(2.03, 1, np.eye(4), K, SHAPE))
        self.search.update(None, dict(status="stale"), 2.01)
        self.assertIsNone(self.search.project(2.02, 1, CAMERA, K, SHAPE))
        self.assertEqual(self.search.used, 0)

    def test_missing_frame_uses_arc_only_to_search_then_reacquires(self):
        self.seed()
        tracker = self.tracker
        tracker.detached = tracker.locked = True
        tracker.serial = 1
        tracker.stamp = tracker.last_seen = tracker.last_pose = 2.
        tracker.box = (306, 226, 334, 254, .99)
        empty = np.zeros(SHAPE, np.uint8)
        depth = np.zeros(SHAPE[:2], np.uint16)
        gap = tracker.update(2.025, empty, depth, K)
        self.assertEqual(gap["state"], "coasting")
        self.assertEqual(gap["search_model"], "ballistic")
        self.assertIsNone(gap["xyz"])
        self.assertIsNone(gap["apple"])
        self.assertEqual(gap["trail"], [])
        self.assertGreater(gap["predicted"][1], 280)
        self.search.update(None, dict(status="idle"), 2.025)
        empty[333:361, 306:334, 2] = 220
        result = tracker.update(2.05, empty, depth, K)
        self.assertEqual(result["state"], "separated")
        self.assertEqual(result["track_id"], 1)
        self.assertEqual(result["trail"], [(320., 347.)])
        self.assertIsNone(result["xyz"])
        self.assertEqual(self.search.used, 2)
        tracker.reset()
        self.assertIsNone(self.search.project(2.055, 1, CAMERA, K, SHAPE))
