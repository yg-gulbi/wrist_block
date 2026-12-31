"""LH-01..04: raised return to HOME without ROS or a robot."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import lift_home as lift
import start_y as start
from check_workspace import Table


class Robot:
    """Linear stand-in: joints 1..3 are 0.1 deg per mm from HOME, tool always down."""

    HOME_MM = np.array([367.5, 3., 195.4])

    def __init__(self, xyz):
        self.q = self.ik(np.r_[xyz, 0., 180., 0.], 2)
        self.calls, self.track = [], []
        self.miss = 0.
        self.jump = False
        self.down = True

    def xyz(self, q):
        return self.HOME_MM + (np.asarray(q) - start.HOME)[:3] * 10.

    def fk(self, q):
        pose = np.diag([1., -1., -1., 1.]) if self.down else np.eye(4)
        pose[:3, 3] = self.xyz(q) * .001
        return pose

    def ik(self, pose, solution):
        q = start.HOME.copy()
        q[:3] += (pose[:3] - self.HOME_MM) / 10.
        if getattr(self, "jump", False) and pose[0] < 500.:
            q[5] += 90.
        return q

    def posx(self):
        return np.r_[self.xyz(self.q), 0., 180., 0.], 2

    def stationary(self):
        return self.q.copy()

    def line(self, pose):
        self.calls.append("line")
        self.track.append((self.xyz(self.q), pose[:3].copy()))
        self.q = self.ik(pose + np.r_[self.miss, np.zeros(5)], 2)

    def move(self, target):
        self.calls.append("joint")
        self.q = target.copy()


class LiftHome(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(lift.time, "sleep"))
        self.table = Table(0., .58, -.3, .3, .02)

    def go(self, robot, move=True):
        arm = SimpleNamespace(lower=np.full(6, -7.), upper=np.full(6, 7.), velocity=np.ones(6),
                              fk=lambda radians: robot.fk(np.rad2deg(radians)))
        lift.lift_home(robot, arm, self.table, self.out, move)

    def test_raises_then_travels_level_then_home(self):
        robot = Robot([651., -119., 82.6])
        self.go(robot)
        self.assertEqual(robot.calls, ["line", "line", "joint"])
        (a, b), (c, d) = robot.track
        np.testing.assert_allclose(a[:2], b[:2])
        self.assertAlmostEqual(b[2], 150.)
        self.assertAlmostEqual(c[2], d[2])
        np.testing.assert_allclose(d[:2], robot.HOME_MM[:2])
        self.assertTrue(start.close_to(robot.q, start.HOME))

    def test_higher_start_skips_lift(self):
        robot = Robot([539., -206., 274.7])
        self.go(robot)
        self.assertEqual(robot.calls, ["line", "joint"])
        self.assertAlmostEqual(robot.track[0][1][2], 274.7)

    def test_preview_and_home_never_move(self):
        robot = Robot([651., -119., 82.6])
        self.go(robot, move=False)
        self.assertEqual(robot.calls, [])
        self.assertTrue((self.out / "lift_home.csv").is_file())
        robot = Robot(Robot.HOME_MM)
        self.go(robot)
        self.assertEqual(robot.calls, [])

    def test_bad_plans_are_refused_before_motion(self):
        far = Robot([710., 0., 90.])
        tilted, jumping = Robot([651., 0., 90.]), Robot([651., 0., 90.])
        tilted.down, jumping.jump = False, True
        for robot in (far, tilted, jumping):
            with self.assertRaises(ValueError):
                self.go(robot)
            self.assertEqual(robot.calls, [])

    def test_missed_lift_stops_the_sequence(self):
        robot = Robot([651., -119., 82.6])
        robot.miss = 2.
        with self.assertRaises(RuntimeError):
            self.go(robot)
        self.assertEqual(robot.calls, ["line"])

    def test_go_home_raises_a_downward_tool_and_otherwise_moves_directly(self):
        for down, calls in ((True, ["line", "line", "joint"]), (False, ["direct"])):
            robot = Robot([500., -119., 82.6])
            robot.down = down
            with patch.object(lift.base, "home_stage", side_effect=lambda *_: robot.calls.append("direct")):
                arm = SimpleNamespace(lower=np.full(6, -7.), upper=np.full(6, 7.), velocity=np.ones(6),
                                      fk=lambda radians: robot.fk(np.rad2deg(radians)))
                lift.go_home(robot, arm, self.table, self.out, True)
            self.assertEqual(robot.calls, calls)

    def test_line_needs_motion_permission(self):
        robot = object.__new__(lift.LiftController)
        robot.allow_move = False
        with self.assertRaises(RuntimeError):
            robot.request("motion/move_line", object())
        self.assertNotIn("motion/move_line", start.Controller.MOTION_ENDPOINTS)


if __name__ == "__main__":
    unittest.main()
