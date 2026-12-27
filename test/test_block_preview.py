"""BL-02. Simulate a circular blocking face and bounded positioning without ROS."""

import unittest

import numpy as np

from test_rgb_motion import FIT, FLIGHT, HELD, follow, geometry
from block_preview import BlockPreview, nearest_pad_goal
from rgb_flight import PreviewPredictor
from rgb_motion import MotionPreview


def pad(mm=60., standby=None, scene=None):
    g = scene or geometry()
    return BlockPreview(g, PreviewPredictor(g), mm, standby)


BLOCK = dict(FIT, target=[.44, .23, .55], uncertainty_m=.005, contact_s=.21, time_left_ms=180.)


class TestBlockPreview(unittest.TestCase):
    def test_tilt_and_tcp_offset(self):
        g = geometry()
        normal = np.array([.6, .8, 0.])
        lateral = np.array([.8, -.6, 0.])
        g["normal"] = normal
        g["face"] = g["face"] + [.01, .1, .02]
        p = pad(scene=g)
        p.position += .003*normal
        target = g["face"] + .06*lateral
        motion = p.update(0., FLIGHT, dict(BLOCK, target=target), 30.)
        np.testing.assert_allclose(motion["goal"], p.tcp+.005*lateral, atol=1e-10)
        self.assertAlmostEqual(motion["block"]["block_move_m"], np.hypot(.005, .003))
        np.testing.assert_allclose(nearest_pad_goal(p.tcp+.002*normal, p.tcp, normal, .055), p.tcp)

    def test_pad_shortens_move_with_reserve_and_too_late_stays_put(self):
        self.assertEqual(MotionPreview(geometry()).update(0., FLIGHT, BLOCK, 30.)["status"], "too_late")
        p = pad()
        first = p.update(0., FLIGHT, BLOCK, 30.)
        self.assertEqual(first["status"], "intercepting")
        self.assertAlmostEqual(first["block"]["usable_radius_m"], .055)
        self.assertAlmostEqual(first["required_ms"], 55+1000*p.limits.move_time(.005))
        self.assertAlmostEqual(first["block"]["block_margin_ms"], 180-first["required_ms"])
        np.testing.assert_allclose(first["goal"], [.385, .23, .55])
        p.update(.06, FLIGHT, BLOCK, 30.)
        end = p.update(.11, FLIGHT, BLOCK, 30.)
        self.assertEqual(end["status"], "arrived")
        np.testing.assert_allclose(end["tcp"], first["goal"])
        for radius, left in ((50., 180.), (60., 150.), (80., 54.)):
            held = pad(radius).update(0., FLIGHT, dict(BLOCK, time_left_ms=left), 30.)
            self.assertEqual(held["status"], "too_late")
            self.assertIsNone(held["goal"])
            self.assertLess(held["block"]["block_margin_ms"], 0.)
            np.testing.assert_allclose(held["tcp"], [.38, .23, .55])

    def test_no_motion_on_untrusted_or_outside_target(self):
        for change, expected in ((dict(uncertainty_m=None), "invalid"), (dict(uncertainty_m=np.nan), "invalid"),
                                 (dict(uncertainty_m=-.01), "invalid"), (dict(uncertainty_m=.06), "pad_too_small"),
                                 (dict(target=[.581, .23, .55]), "outside_tcp"),
                                 (dict(target=[.44, .24, .55]), "invalid"), (dict(inside_tcp=False), "outside_tcp"),
                                 (dict(status="confirming"), "released")):
            result = pad().update(0., FLIGHT, dict(BLOCK, **change), 30.)
            self.assertEqual(result["status"], expected)
            self.assertIsNone(result["goal"])
            self.assertIsNone(result["block"]["block_margin_ms"])

    def test_refinement_must_still_be_covered_and_stable(self):
        for change in (dict(uncertainty_m=.006), dict(target=[.441, .23, .55]),
                       dict(target=[.42, .23, .55]), dict(contact_s=.217)):
            p = pad()
            original = p.update(0., FLIGHT, BLOCK, 30.)
            updated = p.update(.03, FLIGHT, dict(BLOCK, target=[.439, .23, .55]), 30.)
            self.assertEqual(original["goal"], updated["goal"])
            bad = p.update(.06, FLIGHT, dict(BLOCK, **change), 30.)
            for r in (bad, p.update(.09, FLIGHT, BLOCK, 30.)):
                self.assertEqual(r["status"], "cancelled")
                self.assertEqual(r["tcp"], updated["tcp"])
                self.assertIsNone(r["goal"])

    def test_standby_is_rate_limited_and_reacquires_after_loss(self):
        p = pad(60., [290., 490.])
        rows = follow(p, 110)
        self.assertEqual([r["status"] for r in rows[:3]], ["acquiring"]*2+["following"])
        positions = np.asarray([r["tcp"] for r in rows])
        np.testing.assert_allclose(positions[0], p.tcp)
        self.assertLess(np.linalg.norm(positions[-1]-p.standby), .005)
        np.testing.assert_allclose(positions[:, 1], .23)
        speed = 30*np.diff(positions, axis=0)
        self.assertLessEqual(np.max(np.linalg.norm(speed, axis=1)), .0500001)
        self.assertLessEqual(np.max(np.linalg.norm(30*np.diff(speed, axis=0), axis=1)), .250001)
        lost = p.update(110/30, dict(HELD, xyz=None), {}, 30.)
        self.assertIsNone(lost["goal"])
        self.assertEqual(p.update(111/30, HELD, {}, 30.)["status"], "acquiring")

    def test_invalid_geometry_options(self):
        for radius, standby in ((0, None), (-1, None), (np.inf, None), (np.nan, None),
                                (60, [581, 400]), (60, [380, 19]), (60, [380, np.nan])):
            with self.assertRaises(ValueError):
                pad(radius, standby)
