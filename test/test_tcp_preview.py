"""TCP-01/02. Fixed wrist, point target, continuous bounded corrections."""

import unittest

import numpy as np

from test_rgb_flight import geometry, observation
from rgb_flight import PreviewPredictor
from tcp_preview import TCPPreview, tcp_geometry, TCP_FIELDS


class TestTCPPreview(unittest.TestCase):
    def setUp(self):
        self.g = geometry()
        self.g["face"] = self.g["face"] + [.02, .03, -.01]
        self.g["normal"] = np.array([.1, np.sqrt(.99), 0.])
        self.predictor = PreviewPredictor(tcp_geometry(self.g))
        self.preview = TCPPreview(self.g, self.predictor)
        self.start = self.g["T_base_tcp"][:3, 3].copy()

    def test_hand_and_early_fits_stay_at_rest_then_target_ball_surface(self):
        for i in range(10):
            held = observation(i/30, state="held", at_hand=True, xyz=[.2, 1., .3])
            fit = self.predictor.update(i/30, held, 25.)
            motion = self.preview.update(i/30, held, fit, 25.)
            np.testing.assert_array_equal(motion["tcp"], self.start)
        for i in range(8):
            t = i/30
            row = observation(t, contact=.70, target=(.393, .23, .546))
            stamp = t+10/30
            fit = self.predictor.update(stamp, row, 25.)
            motion = self.preview.update(stamp, row, fit, 25.)
            diag = motion["tcp_preview"]
            self.assertEqual(tuple(diag), TCP_FIELDS)
            if i < 7:
                self.assertIsNone(motion["goal"])
                np.testing.assert_array_equal(motion["tcp"], self.start)
            if 3 <= i < 7:
                self.assertAlmostEqual(diag["early_x_m"], .393)
                self.assertAlmostEqual(diag["early_y_m"], .23)
        self.assertEqual(motion["status"], "intercepting")
        self.assertAlmostEqual(fit["contact_s"], 10/30+.70)
        np.testing.assert_allclose(motion["goal"], [.393, .23, .546], atol=1e-8)
        self.assertEqual(self.g["normal"][0], .1)
        self.assertNotEqual(self.g["face"][1], self.start[1])

    def step(self, t, x=.40, z=.55, contact=.60, **changes):
        fit = dict(status="confirmed", target=[x, .23, z], ballistic=True, inside_tcp=True,
                   time_left_ms=(contact-t)*1000-30., contact_s=contact)
        return self.preview.update(t, observation(t, **changes), fit, 30.)

    def test_refine_from_current_state_then_stay_still_during_settling(self):
        self.step(0.)
        original = self.preview.path
        first = original.state(.09)
        refined = self.step(.06, x=.404, z=.551)
        self.assertEqual(refined["tcp_preview"]["tcp_refined"], 1)
        path = self.preview.path
        np.testing.assert_allclose(first, path.state(.09), atol=1e-10)
        np.testing.assert_allclose(refined["goal"], [.404, .23, .551])
        self.assertLessEqual(path.start+path.duration, .60-.055+1e-9)
        for curve in (original, path):
            states = np.array([curve.state(curve.start+u*curve.duration) for u in np.linspace(0, 1, 201)])
            self.assertTrue(np.all(states[:, 0, 1] == .23))
            self.assertLessEqual(np.linalg.norm(states[:, 1], axis=1).max(), .45)
            self.assertLessEqual(np.linalg.norm(states[:, 2], axis=1).max(), 3.)
            np.testing.assert_allclose(states[-1, 1:], 0., atol=1e-10)
        for i in range(2, 10):
            last = self.step(i*.06, x=.404, z=.551)
        self.assertEqual(last["status"], "arrived")
        last = self.step(.55, x=.405, z=.551)
        self.assertEqual(last["status"], "arrived")
        self.assertAlmostEqual(last["tcp_preview"]["tcp_error_m"], .001)
        self.assertEqual(last["tcp_preview"]["tcp_refined"], 0)
        np.testing.assert_allclose(last["tcp"], [.404, .23, .551])

    def test_reject_impossible_late_correction_and_large_jump(self):
        self.step(0., contact=.30)
        path = self.preview.path
        self.step(.08, contact=.30)
        m = self.step(.16, x=.411, contact=.30)
        self.assertEqual(m["tcp_preview"]["tcp_refined"], 0)
        self.assertIs(self.preview.path, path)
        m = self.step(.18, x=.42, contact=.30)
        self.assertEqual(m["status"], "cancelled")
        self.assertIsNone(m["goal"])
        self.assertIsNone(self.step(.20, contact=.30)["goal"])

    def test_epoch_rounding_does_not_replan_for_an_unchanged_estimate(self):
        epoch = 1_798_354_919.
        for i in range(30):
            stamp = epoch + i/60
            age = 25. + .073*i
            fit = dict(status="confirmed", target=[.404 if i else .40, .23, .55],
                       ballistic=True, inside_tcp=True, contact_s=epoch+.60,
                       time_left_ms=(epoch+.60-stamp)*1000-age)
            motion = self.preview.update(stamp, observation(i/60), fit, age)
            self.assertEqual(motion["status"], "intercepting")
            self.assertEqual(motion["tcp_preview"]["tcp_refined"], int(i == 1))

    def test_no_chase_on_insufficient_time_loss_and_outside_workspace(self):
        late = self.step(0., contact=.10)
        self.assertEqual(late["status"], "too_late")
        self.assertEqual(late["time_left_ms"], 70.)
        self.assertAlmostEqual(late["required_ms"], 1000*self.preview.limits.move_time(.02)+55.)
        self.assertAlmostEqual(late["tcp_preview"]["tcp_error_m"], .02)
        self.assertIsNone(late["goal"])
        self.assertEqual(self.step(.03, x=.59)["status"], "outside_tcp")
        self.step(.06)
        moving = self.step(.09)
        self.assertEqual(moving["status"], "intercepting")
        for t, changes in ((.12, dict(xyz=None)), (.15, {}), (.18, dict(state="coasting"))):
            stopped = self.step(t, **changes)
            self.assertIsNone(stopped["goal"])
            np.testing.assert_array_equal(stopped["tcp"], moving["tcp"])
            self.assertIsNone(stopped["tcp_preview"]["tcp_error_m"])
