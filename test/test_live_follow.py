"""Exercise the physical state machine with a fake controller, no ROS or hardware."""

import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from follow_demo import geometry
from kinematics import Arm
from live_follow import LiveFollow, MotionGuard
from prepare import tcp_pose
from rgb_flight import FlightPredictor


HELD = dict(source="NanoTrack", state="held", track_id=2, xyz=[.32, 1.4, .55],
            pose_checked=True, at_hand=True, in_view=True)
RELEASED = dict(HELD, state="separated", at_hand=False)
POS = np.array([380., 230., 550., 90., 90., 90.])


class Robot:
    lower = np.full(6, -3.)
    upper = np.full(6, 3.)

    def __init__(self):
        self.q = np.zeros(6)
        self.moves = []
        self.profiles = []
        self.stops = 0
        self.moving = False

    def fk(self, q):
        return tcp_pose(POS+q*1000)

    def ik(self, pos, branch):
        return (pos-POS)*.001

    def snapshot(self):
        return self.q.copy(), POS+1000*self.q, 1

    def move(self, pos, *, block, profile=None):
        assert not self.moving
        self.profiles.append(profile)
        self.moves.append((pos.copy(), block))
        self.moving = True

    def finish(self):
        self.q = (self.moves[-1][0]-POS)*.001
        self.moving = False

    def idle(self):
        return not self.moving

    def stop(self):
        self.stops += 1
        self.moving = False

    def latest_joints(self):
        return 0, self.q.copy()

    def at(self, stamp):
        return self.q.copy()


class TestFollow(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.g = dict(geometry(), joint_reference=np.zeros((6, 1)))
        self.reader = FlightPredictor(self.g)
        self.robot = Robot()
        self.c = LiveFollow(self.g, self.robot, self.robot, self.robot, lambda: self.now, block=True)
        self.addCleanup(self.c.close)

    def frame(self, result=HELD, enable=False, age_ms=30, prediction=None):
        self.now += 33_333_333
        stamp = self.now - age_ms*1_000_000
        fit = prediction or self.reader.update(stamp*1e-9, result, age_ms)
        return self.c.update(stamp, result, fit, enable=enable)

    def anchor(self):
        for i in range(6):
            state = self.frame(enable=i == 0)
        self.assertEqual(state["status"], "holding")
        self.assertTrue(state["armed"])

    def start(self):
        count = len(self.robot.moves)
        self.anchor()
        self.assertEqual(len(self.robot.moves), count)
        for _ in range(2):
            state = self.frame(dict(HELD, xyz=[.35, 1.4, .57]))
        self.assertEqual(state["status"], "following")

    def flight(self, duration=.68, distance=.002, count=8):
        for i in range(count):
            t = i/30-duration
            point = [.38+distance, .27-(1.13/duration)*t, .55-4.905*t*(t+duration)]
            state = self.frame(dict(RELEASED, xyz=point))
        return state

    def test_no_enable_no_motion_even_when_ballistic(self):
        for _ in range(20):
            self.frame()
        self.assertFalse(self.flight()["armed"])
        self.assertEqual(self.robot.moves, [])
        self.assertFalse(self.frame(RELEASED, enable=True)["armed"])

    def test_anchor_relative_xz_one_line_and_measured_arrival(self):
        self.start()
        for _ in range(3):
            self.frame(dict(HELD, xyz=[.35, 1.42, .57]))
        (target, blocking), = self.robot.moves
        self.assertFalse(blocking)
        self.assertLessEqual(np.linalg.norm(target-POS), 4.)
        self.assertGreater(target[0], POS[0])
        self.assertGreater(target[2], POS[2])
        self.assertEqual(target[1], POS[1])
        np.testing.assert_array_equal(target[3:], POS[3:])
        self.robot.finish()
        self.c.started -= .20
        state = self.frame(dict(HELD, xyz=[.35, 1.4, .57]))
        self.assertEqual(state["status"], "holding")
        np.testing.assert_allclose(state["tcp"], target[:3]*.001)
        position = self.c.camera(self.now)
        np.testing.assert_allclose(position[:3, 3]-self.g["T_base_color"][:3, 3], (target[:3]-POS[:3])*.001)
        self.assertEqual(len(self.robot.moves), 1)

    def test_loss_or_stale_stops_exactly_once_no_auto_resume(self):
        for result, age in [(dict(HELD, xyz=None),30), (dict(HELD, track_id=3),30),
                            (dict(HELD, source="template"),30), (dict(HELD, in_view=False),30),
                            (dict(HELD, state="tracking", at_hand=False),30), (HELD,101)]:
            self.start()
            stops = self.robot.stops
            self.assertFalse(self.frame(result, age_ms=age)["armed"])
            self.assertEqual(self.robot.stops, stops+1)
            self.assertFalse(self.frame()["armed"])
            self.assertEqual(self.robot.stops, stops+1)

    def test_release_stops_follow_and_never_queues_a_block(self):
        self.start()
        state = self.frame(dict(HELD, at_hand=False))
        self.assertEqual(state["status"], "released")
        self.assertEqual(self.robot.stops, 1)
        self.assertEqual(len(self.robot.moves), 1)
        self.assertFalse(self.frame()["armed"])

    def test_follow_only_disarms_after_release(self):
        self.c.block = False
        self.anchor()
        self.assertFalse(self.flight()["armed"])
        self.assertFalse(self.robot.moves)

    def test_confirmed_forecast_one_tcp_block_then_standby(self):
        self.anchor()
        state = self.flight()
        self.assertEqual(state["status"], "blocking")
        self.assertLess(state["need_ms"], state["left_ms"])
        (target, blocking), = self.robot.moves
        self.assertTrue(blocking)
        np.testing.assert_allclose(target, POS+[2., 0., 0., 0., 0., 0.], atol=1e-4)
        self.robot.finish()
        self.c.started -= .22
        t = 8/30-.68
        state = self.frame(dict(RELEASED, xyz=[.382, .27-(1.13/.68)*t, .55-4.905*t*(t+.68)]))
        self.assertEqual(state["status"], "aligned")
        self.assertFalse(state["armed"])
        self.assertEqual(self.robot.stops, 0)
        self.assertEqual(len(self.robot.moves), 1)

    def test_unstable_or_missing_forecast_stops_active_block(self):
        self.anchor()
        self.flight()
        self.assertEqual(self.frame(RELEASED, prediction=dict(status="uncertain"))["status"], "cancelled")
        self.assertEqual(self.robot.stops, 1)
        self.assertFalse(self.c.armed)

    def test_fast_and_far_cannot_trigger_move(self):
        self.anchor()
        state = self.flight(.30)
        self.assertEqual(state["status"], "too_late")
        self.assertGreater(state["need_ms"], state["left_ms"])
        self.assertFalse(self.robot.moves)
        self.anchor()
        self.assertFalse(self.flight(.68, .05)["armed"])
        self.assertFalse(self.robot.moves)

    def test_near_hand_and_click_cannot_arm(self):
        self.assertFalse(self.frame(dict(HELD, xyz=[.38, .45, .55]), enable=True)["armed"])
        self.assertFalse(self.frame(dict(HELD, source="click"), enable=True)["armed"])
        self.assertFalse(self.frame(dict(HELD, pose_checked=False), enable=True)["armed"])

    def test_wrong_branch_rejected_before_send(self):
        self.robot.ik = lambda p, s: np.ones(6)*.11
        with self.assertRaises(RuntimeError):
            self.start()
        self.assertFalse(self.robot.moves)

    def test_slow_ik_invalidates_age_before_motion(self):
        def delayed(pos, branch):
            self.now += 40_000_000
            return (pos-POS)*.001
        self.robot.ik = delayed
        self.anchor()
        for _ in range(2):
            status = self.frame(dict(HELD, xyz=[.35, 1.4, .55]))
        self.assertEqual(status["status"], "stale")
        self.assertFalse(self.robot.moves)

    def test_local_region_never_clips_or_sends_goal(self):
        self.anchor()
        state = self.c._command(self.now, self.c.tcp+[.051, 0., 0.])
        self.assertEqual(state["status"], "outside_tcp")
        self.assertFalse(self.robot.moves)

    @unittest.skipUnless(os.getenv("M0609_URDF"), "set M0609_URDF to test with nominal M0609 IK")
    def test_nominal_m0609_midpoint_and_endpoint_with_model_offset(self):
        arm = Arm(os.environ["M0609_URDF"])
        # A constant base mismatch must not become an absolute movement.
        fixture = tcp_pose([1.5, -2.36, -.15, -.47, 0., 0.])
        ref = np.linalg.inv(fixture) @ tcp_pose(POS)
        q = arm.solve(ref[:3, 3], ref[:3, :3], np.deg2rad([-18.3, 4.2, 84.9, 90.3, 108.3, .9]))
        self.robot.q = q
        self.robot.fk = lambda joints: fixture @ arm.fk(joints)
        self.robot.snapshot = lambda: (q.copy(), POS.copy(), 1)
        checked = []

        def inverse(target, solution):
            self.assertEqual(solution, 1)
            pose = np.linalg.inv(fixture) @ tcp_pose(target)
            result = arm.solve(pose[:3, 3], pose[:3, :3], q)
            checked.append(self.robot.fk(result)[:3, 3])
            return result

        self.robot.ik = inverse
        self.c = LiveFollow(dict(self.g, joint_reference=q), arm, self.robot, self.robot,
                            lambda: self.now, block=True)
        self.addCleanup(self.c.close)
        self.start()
        target = self.robot.moves[0][0][:3]*.001
        np.testing.assert_allclose(checked, [(self.c.tcp+target)/2, target], atol=1e-7)


class TestGuard(unittest.TestCase):
    def test_missing_frames_request_stop_even_if_observer_stalls(self):
        driver = Mock()
        stopped = threading.Event()
        driver.stop.side_effect = stopped.set
        guard = MotionGuard(driver)
        guard.start(POS, False, .08)
        self.assertTrue(stopped.wait(1.))
        with self.assertRaisesRegex(RuntimeError, "watchdog"):
            guard.close()
        driver.stop.assert_called_once()
        self.assertFalse(guard.thread.is_alive())

    def test_unknown_acceptance_cleanup_stops_once(self):
        driver = Mock()
        driver.move.side_effect = RuntimeError("timeout")
        guard = MotionGuard(driver)
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            guard.start(POS, False, .03)
        guard.close()
        driver.stop.assert_called_once()
        driver.move.assert_called_once()


if __name__ == "__main__":
    unittest.main()
