"""Centering interlocks and reprojection tests with no ROS or physical hardware."""

from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrate import tcp_pose
from center_follow import CenterFollow, MAX_ANGLE_DEG, STEP_DEG
from follow_demo import geometry
from prepare import rotation_error


BASE = np.array([380., 230., 550., 90., 90., 90.])
K = np.array([480., 510., 301., 229.])   # Principal point deliberately off-centre.
MID = np.array([320., 240.])


class Fixture:
    """Three translational coordinates in metres and ZYZ differences in radians."""
    lower = np.full(6, -3.)
    upper = np.full(6, 3.)

    def __init__(self):
        self.q = np.zeros(6)
        self.moves = []
        self.stops = 0
        self.moving = False

    def snapshot(self):
        return self.q.copy(), BASE+np.r_[self.q[:3]*1000., np.rad2deg(self.q[3:])], 1

    def fk(self, q):
        return tcp_pose(BASE+np.r_[q[:3]*1000., np.rad2deg(q[3:])])

    def ik(self, pos, branch):
        assert branch == 1
        return np.r_[(pos[:3]-BASE[:3])*.001, np.deg2rad(pos[3:]-BASE[3:])]

    def latest_joints(self):
        return 0, self.q.copy()

    def at(self, stamp):
        return self.q.copy()

    def move(self, pos, *, block):
        assert not self.moving and not block
        self.moves.append(pos.copy())
        self.moving = True

    def finish(self):
        self.q = self.ik(self.moves[-1], 1)
        self.moving = False

    def idle(self):
        return not self.moving

    def ready(self):
        return self.idle()

    def stop(self):
        self.stops += 1
        self.moving = False


class TestCenter(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.robot = r = Fixture()
        self.g = dict(geometry(), joint_reference=r.q.copy())
        self.c = CenterFollow(self.g, r, r, r, lambda: self.now, checker=r)
        self.addCleanup(self.c.close)
        self.point = self.at_pixel(-46, 23)

    def at_pixel(self, du, dv):
        cam = self.g["T_base_color"]
        ray = np.r_[(MID+[du, dv]-K[2:])/K[:2], 1.]
        return cam[:3, 3]+cam[:3, :3] @ ray * 1.35

    def frame(self, enable=False, age=30, **override):
        self.now += 33_333_333
        stamp = self.now-age*1_000_000
        cam = self.c.camera(stamp)
        local = cam[:3, :3].T @ (self.point-cam[:3, 3])
        u, v = local[:2]*K[:2]/local[2]+K[2:]
        row = dict(state="held", track_id=1, source="YOLO", pose_checked=True,
                   at_hand=True, in_view=True, xyz=self.point.copy(), k=K, image_size=MID*2,
                   apple=[u-12, v-12, u+12, v+12, .92])
        row.update(override)
        return self.c.update(stamp, row, dict(status="confirmed", ballistic=True), enable=enable)

    def acquire(self):
        for i in range(5):
            state = self.frame(enable=i == 0)
            self.assertEqual(state["status"], "acquiring")
            self.assertIsNone(self.c.pending)
        return self.frame()

    def start(self):
        self.assertEqual(self.acquire()["status"], "preparing")
        self.c.pending.result(timeout=2.)
        self.assertFalse(self.robot.moving)
        state = self.frame()
        self.assertEqual(state["status"], "centering")
        self.assertTrue(self.robot.moving)
        self.assertAlmostEqual(state["dispatch_age_ms"], 30.)
        self.assertFalse(state["block"])

    def finish(self):
        self.robot.finish()
        self.c.started -= .55
        self.frame()

    def test_static_off_axis_and_retarget_both_horizontal_and_vertical(self):
        state = self.acquire()
        np.testing.assert_allclose(state["error_px"], [-46, 23])
        for du, dv in [(-46, 23), (54, -42), (2, 1)]:
            dest = self.at_pixel(du, dv)
            for remaining in range(10, 0, -1):
                self.point += (dest-self.point)/remaining
                if self.c.pending:
                    self.c.pending.result(timeout=2.)
                self.frame()
                if self.robot.moving:
                    self.finish()
            for _ in range(50):
                if self.c.pending:
                    self.c.pending.result(timeout=2.)
                state = self.frame()
                self.assertTrue(state["armed"])
                if state["status"] == "centered":
                    break
                if self.robot.moving:
                    self.finish()
            self.assertEqual(state["status"], "centered")
            self.assertLessEqual(np.linalg.norm(state["error_px"]), state["band_px"])
            self.assertEqual(self.robot.stops, 0)
        previous = tcp_pose(BASE)
        for pos in self.robot.moves:
            np.testing.assert_allclose(pos[:3], BASE[:3], atol=1e-6)
            pose = tcp_pose(pos)
            self.assertLessEqual(rotation_error(pose, previous), STEP_DEG+1e-8)
            previous = pose
        self.assertGreater(len(self.robot.moves), 6)

    def test_true_image_center_tolerates_jitter(self):
        self.point = self.at_pixel(0, 0)
        state = self.acquire()
        self.assertEqual(state["status"], "centered")
        for x in [-5., 4., 6., -3.]:
            self.point = self.at_pixel(x, 1)
            self.assertEqual(self.frame()["status"], "centered")
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.robot.moves, [])

    def test_stops_once_on_release_loss_bad_id_depth_or_delay(self):
        for bad in (dict(state="flight", at_hand=False), dict(at_hand=False),
                    dict(track_id=3), dict(pose_checked=False), dict(xyz=None),
                    dict(apple=None), dict(k=[0, 1, 1, 1]), dict(source="template"),
                    dict(in_view=False), dict(age=101)):
            with self.subTest(bad=bad):
                self.start()
                moves, stops = len(self.robot.moves), self.robot.stops
                self.assertFalse(self.frame(**bad)["armed"])
                self.assertEqual(self.robot.stops, stops+1)
                self.assertFalse(self.frame()["armed"])
                self.assertEqual(len(self.robot.moves), moves)

    def test_busy_checker_cannot_command_on_release_or_operator_stop(self):
        entered, resume = Event(), Event()
        snapshot = self.robot.snapshot

        def slow():
            entered.set()
            self.assertTrue(resume.wait(timeout=2.))
            return snapshot()

        with patch.object(self.robot, "snapshot", side_effect=slow):
            try:
                self.acquire()
                future = self.c.pending
                self.assertTrue(entered.wait(timeout=2.))
                self.assertEqual(self.frame()["status"], "preparing")
                self.c.disarm()
            finally:
                resume.set()
            future.result(timeout=2.)
        self.assertIsNone(self.c.pending)
        for _ in range(10):
            self.assertFalse(self.frame()["armed"])
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.assertFalse(self.frame(at_hand=False)["armed"])
        self.assertEqual(self.robot.moves, [])

    def test_center_or_reversal_during_planning_discards_plan(self):
        self.point = self.at_pixel(9., 0.)
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.point = self.at_pixel(-9., 0.)
        self.assertEqual(self.frame()["status"], "preparing")
        self.c.pending.result(timeout=2.)
        self.point = self.at_pixel(0., 0.)
        self.assertEqual(self.frame()["status"], "centered")
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.robot.moves, [])

    def test_late_final_check_disarms_before_move(self):
        self.acquire()
        self.c.pending.result(timeout=2.)

        def slow_ready():
            self.now += 80_000_000
            return True

        self.robot.ready = slow_ready
        self.assertEqual(self.frame()["status"], "stale")
        self.assertEqual(self.robot.moves, [])

    def test_controller_changes_after_ik(self):
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.robot.ready = lambda: False
        with self.assertRaisesRegex(RuntimeError, "Controller changed"):
            self.frame()
        self.assertEqual(self.robot.moves, [])

    def test_no_overlap_or_early_arrival_on_identical_xyz(self):
        self.start()
        self.c.started -= .06
        for _ in range(4):
            state = self.frame()
            self.assertIsNotNone(state["goal_zyz"])
        self.assertEqual(len(self.robot.moves), 1)
        self.robot.moving = False
        self.c.started -= .20
        self.assertEqual(self.frame()["status"], "cancelled")
        self.assertEqual(self.robot.stops, 1)

    def test_limits_and_motion_path(self):
        self.point = self.at_pixel(155., 0.)
        self.acquire()
        for _ in range(60):
            if self.c.pending:
                self.c.pending.result(timeout=2.)
            state = self.frame()
            if state["status"] == "angle_limit":
                break
            if self.robot.moving:
                self.finish()
        self.assertEqual(state["status"], "angle_limit")
        self.assertGreater(state["angle_deg"], 14.)
        for pos in self.robot.moves:
            self.assertLessEqual(rotation_error(tcp_pose(pos), tcp_pose(BASE)), MAX_ANGLE_DEG+1e-8)
        self.assertFalse(self.robot.moving)

    def test_uncommanded_rotation_and_tcp_drift(self):
        self.start()
        self.robot.q[-1] = np.deg2rad(.5)
        with self.assertRaisesRegex(RuntimeError, "left commanded rotation"):
            self.frame()
        self.robot.q[0] = .002
        with self.assertRaisesRegex(RuntimeError, "fixed TCP"):
            self.frame()
        self.doCleanups()
        self.assertEqual(self.robot.stops, 1)


if __name__ == "__main__":
    unittest.main()
