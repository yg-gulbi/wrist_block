"""Streamed centering: rate limits, stop order and closed loop. No ROS or hardware."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import smooth_follow as smooth
from follow_demo import geometry
from kinematics import Arm
from prepare import RGB_OBSERVATION, rotation_error
from test_center_model import NominalDriver


class TestStream(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.enterContext(patch.object(smooth, "Thread", Mock()))
        self.stream = smooth.VelocityStream(lambda v, w: self.sent.append((v.copy(), w.copy())))
        self.stream.active = True
        self.now = 10.

    def tick(self, count=1, dt=.02):
        for _ in range(count):
            self.now += dt
            self.stream._tick(self.now)
        return self.stream.w

    def command(self, w, valid=1.):
        with patch.object(smooth, "monotonic", lambda: self.now):
            self.stream.set(np.zeros(3), w, valid)

    def test_rate_is_slew_limited_and_reversal_is_continuous(self):
        self.command([5., 0., 0.])
        self.tick(5)
        self.assertAlmostEqual(self.stream.w[0], 1.5)
        self.tick(30)
        self.assertAlmostEqual(self.stream.w[0], 5.)
        self.command([-5., 0., 0.])
        self.tick(20)
        rates = np.array([w for _, w in self.sent])
        self.assertLessEqual(np.linalg.norm(np.diff(rates, axis=0), axis=1).max(), .3+1e-9)

    def test_expired_vision_and_stop_ramp_to_zero(self):
        for stop in (False, True):
            with self.subTest(stop=stop):
                self.stream.stopping = False
                self.command([0., 4., 0.], valid=.5)
                self.tick(20)
                self.stream.stopping = stop
                # Either the operator stops, or the last vision deadline passes.
                self.command([0., 4., 0.], valid=1. if stop else 0.)
                self.tick(12)
                np.testing.assert_array_equal(self.stream.w, 0.)

    def test_stall_latches_without_another_command(self):
        self.command([3., 0., 0.])
        self.tick(5)
        count = len(self.sent)
        self.tick(dt=.09)
        self.assertEqual(len(self.sent), count)
        self.assertFalse(self.stream.active)
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            self.stream.check()
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            self.stream.start()


class TestStreamThread(unittest.TestCase):
    def test_stop_ends_with_zero_then_silence(self):
        sent = []
        stream = smooth.VelocityStream(lambda v, w: sent.append(w.copy()))
        self.addCleanup(stream.close)
        stream.start()
        stream.set(np.zeros(3), [3., 0., 0.], 1.)
        smooth.sleep(.3)
        self.assertGreater(stream.state()[0][0], 1.)
        stream.stop()
        count = len(sent)
        np.testing.assert_array_equal(sent[-3:], 0.)
        smooth.sleep(.1)
        self.assertEqual(len(sent), count)


class FakeStream:
    """Apply the requested rate to the plant once per camera frame."""

    def __init__(self, publish):
        self.active = False
        self.w, self.turned = np.zeros(3), np.zeros(3)
        self.stops = 0

    def check(self):
        pass

    def start(self):
        self.active = True

    def set(self, v, w, valid_s):
        self.v, self.w = np.array(v), np.array(w)

    def state(self):
        return self.w.copy(), self.turned.copy()

    def stop(self):
        self.stops += self.active
        self.active = False
        self.w = np.zeros(3)

    close = stop


@unittest.skipUnless(os.getenv("M0609_URDF"), "set M0609_URDF for the nominal M0609")
class TestSmooth(unittest.TestCase):
    def setUp(self):
        self.arm = Arm(os.environ["M0609_URDF"])
        self.g = geometry()
        self.base = self.g["T_base_tcp"]
        self.mount = np.linalg.solve(self.base, self.g["T_base_color"])
        self.robot = r = NominalDriver(self.arm, self.base)
        r.streaming = lambda: True
        r.settled = lambda: r.q.copy()
        self.g.update(joint_reference=r.q.copy(), observation=RGB_OBSERVATION.copy())
        self.wall = 0.
        self.enterContext(patch.object(smooth, "VelocityStream", FakeStream))
        self.enterContext(patch.object(smooth, "monotonic", lambda: self.wall))
        self.c = smooth.SmoothCenter(self.g, self.arm, r, r, lambda: r.now, publish=None, speed=5.)
        self.addCleanup(self.c.close)
        self.apple = np.array([-.103, 2.2, .501])
        self.first = True
        self.moved = True

    def frame(self, age=60., **override):
        r, stream = self.robot, self.c.stream
        dt = 1/30
        self.wall += dt
        if stream.active and self.moved:
            turn = Rotation.from_rotvec(np.deg2rad(stream.w)*dt).as_matrix()
            pose = r.fk(r.q)
            pose[:3, :3] = turn @ pose[:3, :3]
            r.q = r._solve(pose)
        if stream.active:
            stream.turned = stream.turned+stream.w*dt
        self.stamp = getattr(self, "stamp", r.now)+33_333_333
        r.now = self.stamp+round(age*1e6)
        cam = self.c.camera(self.stamp)
        p = cam[:3, :3].T @ (self.apple-cam[:3, 3])
        uv = p[:2]*910./p[2]+[640., 360.]
        self.error = float(np.linalg.norm(uv-[640., 360.]))
        row = dict(state="held", track_id=2, at_hand=True, pose_checked=True, source="NanoTrack",
                   in_view=True, xyz=self.apple.tolist(), k=(910., 910., 640., 360.),
                   image_size=(1280, 720), apple=(*(uv-16), *(uv+16), .9))
        row.update(override)
        state = self.c.update(self.stamp, row, {}, enable=self.first)
        self.first = False
        return state

    def begin(self, count=20):
        for _ in range(count):
            state = self.frame()
        self.assertEqual(state["status"], "centering")
        self.assertTrue(self.c.stream.active)
        return state

    def test_jacobian_matches_finite_differences(self):
        q = self.robot.q
        exact = self.c._jacobian(q)
        for i in range(6):
            d = np.zeros(6)
            d[i] = 1e-6
            a, b = self.c._fk(q-d), self.c._fk(q+d)
            np.testing.assert_allclose(exact[:3, i], (b[:3, 3]-a[:3, 3])/2e-6, atol=1e-6)
            turn = Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()/2e-6
            np.testing.assert_allclose(exact[3:, i], turn, atol=1e-6)

    def test_converges_continuously_without_steps_or_stops(self):
        start = self.begin()
        self.assertEqual(start["goal_zyz"], None)
        for _ in range(200):
            state = self.frame()
            self.assertLessEqual(np.linalg.norm(state["rate_dps"]), 5.+1e-9)
            if state["status"] == "centered":
                break
            self.assertGreater(np.linalg.norm(state["rate_dps"]), .2)
        self.assertEqual(state["status"], "centered")
        self.assertTrue(state["armed"])
        self.assertEqual(self.c.stream.stops, 0)
        self.assertEqual(self.robot.moves, [])

    def test_loss_stop_and_long_delay_end_the_stream_once(self):
        for lost in (dict(at_hand=False), dict(track_id=5), dict(xyz=None), None):
            with self.subTest(lost=lost):
                self.first = True
                self.begin()
                stops = self.c.stream.stops
                state = self.c.disarm() if lost is None else self.frame(**lost)
                self.assertFalse(state["armed"])
                self.assertEqual(self.c.stream.stops, stops+1)
                self.assertFalse(self.frame()["armed"])
                self.assertFalse(self.c.stream.active)
        self.assertEqual(self.robot.stops, 0)   # MoveStop is never used

    def test_one_late_frame_slows_then_resumes_but_a_long_delay_disarms(self):
        self.begin()
        state = self.frame(age=102.)
        self.assertTrue(state["late_retry"] and state["armed"])
        np.testing.assert_array_equal(state["rate_dps"], 0.)
        self.assertGreater(np.linalg.norm(self.frame()["rate_dps"]), .2)
        states = [self.frame(age=110.) for _ in range(8)]
        self.assertTrue(states[0]["armed"])
        self.assertFalse(states[-1]["armed"])
        self.assertFalse(self.c.stream.active)
        self.assertFalse(self.frame(age=102., at_hand=False)["armed"])

    def test_unresponsive_arm_is_detected(self):
        self.begin()
        self.moved = False
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            for _ in range(30):
                self.frame()

    def test_angle_limit_holds_inside_the_cone(self):
        self.apple = np.array([-.9, 2.2, .501])   # inside the image, beyond the cone
        for _ in range(250):
            state = self.frame()
            self.assertLessEqual(rotation_error(self.robot.fk(self.robot.q), self.base), 25.)
        self.assertEqual(state["status"], "angle_limit")
        self.assertTrue(state["armed"])

    def test_repeated_resume_keeps_the_original_cone(self):
        self.apple = np.array([-.9, 2.2, .501])
        limit = self.c.base.copy()
        for _ in range(6):
            self.first = True
            for _ in range(60):
                state = self.frame()
                self.assertLessEqual(rotation_error(self.robot.fk(self.robot.q), self.base), 25.)
            self.assertFalse(self.frame(at_hand=False)["armed"])
        np.testing.assert_array_equal(self.c.base, limit)
        self.assertGreater(rotation_error(self.robot.fk(self.robot.q), self.base), 24.)

    def test_model_disagreement_and_bad_speed_are_rejected(self):
        fk = self.robot.fk
        q0 = self.g["joint_reference"]
        self.robot.fk = lambda q: fk(q+.02*(q-q0))
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            smooth.SmoothCenter(self.g, self.arm, self.robot, self.robot, lambda: self.robot.now, publish=None)
        with self.assertRaises(ValueError):
            smooth.SmoothCenter(self.g, self.arm, self.robot, self.robot, lambda: 0, publish=None, speed=11.)


if __name__ == "__main__":
    unittest.main()
