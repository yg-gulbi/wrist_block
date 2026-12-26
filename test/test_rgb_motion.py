"""Continuous held following, one-shot interception and rejection without ROS."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from follow_demo import FAST, RELEASE, SLOW, TARGET, add_arm, geometry, simulate
from kinematics import Arm
from rgb_flight import FlightPredictor
from rgb_motion import MotionPreview, MOTION_FIELDS, motion_values


HELD = dict(state="held", at_hand=True, track_id=5, source="NanoTrack",
            in_view=True, xyz=[.47, 1.2, .62])
FLIGHT = dict(HELD, state="separated", at_hand=False)
FIT = dict(status="confirmed", ballistic=True, inside_tcp=True, target=[.40, .23, .55],
           time_left_ms=400., contact_s=.43)


def follow(preview, n=12, **changes):
    return [preview.update(i/30, dict(HELD, **changes), {}, 30.) for i in range(n)]


class TestMotion(unittest.TestCase):
    def test_held_goal_filtered_slew_bounded_and_fixed_y(self):
        preview = MotionPreview(geometry())
        rows = follow(preview, 125)
        self.assertEqual([m["status"] for m in rows[:3]], ["acquiring"]*2 + ["following"])
        self.assertEqual(rows[-1]["status"], "holding")
        points = np.asarray([m["tcp"] for m in rows])
        self.assertTrue((points[:, 1] == .23).all())
        self.assertTrue(preview.table.contains(points).all())
        np.testing.assert_allclose(rows[-1]["goal"], [.47, .23, .62])
        self.assertLess(np.linalg.norm(points[-1]-rows[-1]["goal"]), .005)
        velocities = np.diff(points, axis=0)*30
        self.assertLessEqual(np.linalg.norm(velocities, axis=1).max(), .0500001)
        self.assertLessEqual(np.linalg.norm(np.diff(velocities, axis=0)*30, axis=1).max(), .250001)
        # Moving the hand in Y and a one-frame X outlier have no effect.
        for i, x in enumerate((.47, .50, .47), 125):
            r = preview.update(i/30, dict(HELD, xyz=[x, .7, .62]), {}, 30.)
            np.testing.assert_allclose(r["tcp"], points[-1])
            np.testing.assert_allclose(r["goal"], [.47, .23, .62])

    def test_more_restrictive_limits_apply_to_follow(self):
        g = geometry()
        g["workspace"] = dict(max_speed_mps=.012, max_accel_mps2=.1, reserve_s=.065)
        rows = follow(MotionPreview(g), 25)
        v = np.diff([m["tcp"] for m in rows], axis=0)*30
        self.assertAlmostEqual(np.linalg.norm(v, axis=1).max(), .012)
        self.assertAlmostEqual(np.linalg.norm(np.diff(v, axis=0)*30, axis=1).max(), .1)

    def test_no_reuse_after_gap_loss_invalid_depth_or_id_change(self):
        for changes in (dict(source="template"), dict(source="click"), dict(state="tracking"),
                        dict(at_hand=False), dict(at_hand=None), dict(track_id=6),
                        dict(state="coasting"), dict(state="track_lost"), dict(in_view=False),
                        dict(xyz=[.581, 1.1, .62]), dict(xyz=[.3, 1.1, .019]),
                        dict(xyz=[.30, 1.1, .62]), dict(xyz=[.47, np.nan, .62]), dict(xyz=None)):
            with self.subTest(changes=changes):
                p = MotionPreview(geometry())
                last = follow(p)[-1]
                stop = p.update(.4, dict(HELD, **changes), {}, 30.)
                self.assertIsNone(stop["goal"])
                self.assertEqual(stop["tcp"], last["tcp"])
                self.assertEqual(p.update(.43, HELD, {}, 30.)["status"], "acquiring")
        for stamp, age in ((.4, 101.), (.4, -3.), (.6, 30.), (.35, 30.), (.38, 0.)):
            p = MotionPreview(geometry())
            last = follow(p)[-1]
            stop = p.update(stamp, HELD, {}, age)
            self.assertIn(stop["status"], ("discontinuity", "stale"))
            self.assertEqual(stop["tcp"], last["tcp"])
            self.assertIsNone(stop["goal"])

    def test_flight_fixed_goal_arrival_and_reserve_countdown(self):
        p = MotionPreview(geometry())
        start = p.update(0., FLIGHT, FIT, 30.)
        self.assertEqual(start["status"], "intercepting")
        self.assertAlmostEqual(start["required_ms"], 1000*(p.limits.move_time(.02)+.055))
        refined = dict(FIT, target=[.405, .23, .55])
        rows = [p.update(i/30, FLIGHT, refined, 30.) for i in range(1, 12)]
        self.assertTrue(all(r["goal"] == FIT["target"] for r in rows))
        self.assertTrue(.38 < rows[2]["tcp"][0] < .40)
        self.assertEqual(rows[-1]["status"], "arrived")
        np.testing.assert_allclose(rows[-1]["tcp"], FIT["target"])
        self.assertEqual(rows[-1]["required_ms"], 0.)
        self.assertEqual(p.update(.41, FLIGHT, FIT, 30.)["status"], "expired")

    def test_missing_or_divergent_forecast_cancels_and_does_not_restart(self):
        for change in (dict(target=[.42, .23, .55]), dict(contact_s=.436),
                       dict(status="confirming"), dict(status="late"), dict(target=None),
                       dict(inside_tcp=False), dict(target=[.38, .22, .55]),
                       dict(time_left_ms=None), dict(time_left_ms=np.nan)):
            with self.subTest(change=change):
                p = MotionPreview(geometry())
                p.update(0., FLIGHT, FIT, 30.)
                active = p.update(.03, FLIGHT, FIT, 30.)
                bad = p.update(.06, FLIGHT, dict(FIT, **change), 30.)
                next_frame = p.update(.09, FLIGHT, FIT, 30.)
                for row in (bad, next_frame):
                    self.assertIsNone(row["goal"])
                    self.assertEqual(row["tcp"], active["tcp"])
                self.assertEqual(next_frame["status"], "cancelled")

    def test_budget_from_preposition_can_be_worse_than_reference(self):
        p = MotionPreview(geometry())
        last = follow(p, 70)[-1]
        fit = dict(FIT, target=[.38, .23, .55], contact_s=2.6, time_left_ms=200.)
        row = p.update(70/30, FLIGHT, fit, 30.)
        self.assertEqual(row["status"], "too_late")
        self.assertEqual(row["tcp"], last["tcp"])
        self.assertGreater(row["required_ms"], 400.)
        self.assertEqual(tuple(motion_values(row)), MOTION_FIELDS)
        self.assertIsNone(motion_values(row)["sim_goal_X_m"])

    def test_pad_offset_and_unknown_release(self):
        g = geometry()
        g["face"] = g["face"] + [.01, .1, .02]
        p = MotionPreview(g)
        goal = follow(p, 3)[-1]["goal"]
        np.testing.assert_allclose(goal, [.46, .23, .60])
        fit = dict(FIT, target=[.41, .33, .57])
        np.testing.assert_allclose(p.update(.1, FLIGHT, fit, 30.)["goal"], [.40, .23, .55])
        row = dict(FLIGHT, at_hand=None)
        self.assertEqual(p.update(.13, row, fit, 30.)["status"], "lost")
        self.assertEqual(FlightPredictor(g).update(.13, row, 30.)["status"], "idle")


class TestMovingWristDemo(unittest.TestCase):
    def test_preposition_enables_slow_throw_only(self):
        slow = simulate(SLOW)
        self.assertEqual(slow[RELEASE]["status"], "released")
        self.assertEqual(slow[RELEASE+7]["status"], "intercepting")
        first = slow[RELEASE+7]
        self.assertLess(first["need"], first["left"])
        p = MotionPreview(geometry())
        fixed_ms = 1000*(p.limits.move_time(np.linalg.norm(TARGET-p.tcp))+p.limits.reserve_s)
        self.assertGreater(fixed_ms, first["left"])
        self.assertEqual(slow[-1]["status"], "arrived")
        np.testing.assert_allclose(slow[-1]["tcp"], 1000*TARGET, atol=1.)
        fast = simulate(FAST)
        self.assertEqual(fast[-1]["status"], "too_late")
        self.assertTrue(all(m["tcp"] == fast[RELEASE-1]["tcp"] for m in fast[RELEASE:]))
        lost = simulate(SLOW, dropout=True)
        self.assertEqual(lost[-1]["status"], "missing_depth")
        self.assertTrue(all(m["goal"] is None and m["tcp"] == lost[RELEASE+9]["tcp"]
                            for m in lost[RELEASE+10:]))

    @unittest.skipUnless(os.getenv("M0609_URDF"), "set M0609_URDF for arm checks")
    def test_nominal_arm_ik_and_tip(self):
        rows = simulate(SLOW)
        self.assertLess(add_arm(Arm(os.environ["M0609_URDF"]), rows), 1.)
        for r in rows:
            self.assertEqual(len(r["arm"]), 8)
            np.testing.assert_allclose(r["arm"][-1], r["tcp"], atol=.011)


if __name__ == "__main__":
    unittest.main()
