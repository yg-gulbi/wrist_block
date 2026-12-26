"""Synthetic messages only. The pairing and stationarity guards need no ROS."""

from pathlib import Path
import sys
from types import SimpleNamespace as Msg
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rgb_input import FRAME, Inputs


T0 = 1_790_000_000_000_000_000
MS = 1_000_000


def header(delta=0):
    sec, nsec = divmod(T0 + delta, 1_000_000_000)
    return Msg(frame_id=FRAME, stamp=Msg(sec=sec, nanosec=nsec))


def image(delta=0, depth=False):
    # Padding must not be interpreted as pixels in either stream.
    data = (bytes([0, 0, 232, 3, 255, 255]) if depth else bytes([1, 2, 3, 4, 5, 6, 255, 0]))
    return Msg(header=header(delta), height=2, width=2, encoding="16UC1" if depth else "rgb8",
               is_bigendian=0, step=len(data), data=data * 2)


def joint(delta=0):
    return Msg(header=header(delta), name=[f"joint_{i}" for i in range(6, 0, -1)],
               position=[6., 5., 4., 3., 2., 1.], velocity=[0.] * 6)


class TestInputs(unittest.TestCase):
    def setUp(self):
        self.now = Msg(nanoseconds=T0 + 55 * MS)
        node = Msg(get_clock=lambda: Msg(now=lambda: self.now))
        with patch.object(Inputs, "_subscribe"):
            self.inputs = Inputs(node, np.arange(1, 7).reshape(6, 1))
        self.info = Msg(header=header(), width=2, height=2,
                        p=[900., 0., 1., 0., 0., 902., 1., 0., 0., 0., 1., 0.])

    def test_depth_before_color_and_late_camera_info(self):
        s = self.inputs
        s.depth(image(1, True))
        s.color(image(1))
        s.joint(joint(50 * MS))
        self.assertIsNone(s.take())
        s.camera(self.info)
        stamp, bgr, z, intrinsics = s.take()
        self.assertEqual(stamp, T0 + 1)
        self.assertEqual(intrinsics, (900., 902., 1., 1.))
        np.testing.assert_array_equal(bgr, [[[3, 2, 1], [6, 5, 4]]] * 2)
        np.testing.assert_array_equal(z, [[0, 1000]] * 2)
        self.assertEqual(z.dtype, np.uint16)
        self.assertIsNone(s.take())

    def test_exact_time_only_and_discard_duplicates(self):
        s = self.inputs
        s.camera(self.info)
        s.joint(joint(50 * MS))
        s.depth(image(0, True))
        color = image(1)
        color.encoding = "bgr8"
        s.color(color)
        self.assertIsNone(s.take())
        s.depth(image(1, True))
        stamp, bgr, _, _ = s.take()
        self.assertEqual(stamp, T0 + 1)
        np.testing.assert_array_equal(bgr[0, 0], [1, 2, 3])
        s.color(color)
        s.depth(image(0, True))
        self.assertIsNone(s.take())
        self.assertEqual(s.dropped, 3)
        for t in (32 * MS, 44 * MS):
            s.color(image(t))
            s.depth(image(t, True))
        self.assertEqual(s.take()[0], T0 + 44 * MS)
        self.assertIsNone(s.take())

    def test_waits_for_stationary_fresh_joint_after_exposure(self):
        s = self.inputs
        s.camera(self.info)
        s.color(image(20 * MS))
        s.depth(image(20 * MS, True))
        s.joint(joint(10 * MS))
        self.assertIsNone(s.take())
        self.now.nanoseconds = T0 + 75 * MS
        s.joint(joint(22 * MS))
        self.assertIsNone(s.take())
        s.joint(joint(71 * MS))
        self.assertEqual(s.take()[0], T0 + 20 * MS)

    def test_stale_pair_and_missing_sensor_timeouts(self):
        s = self.inputs
        s.camera(self.info)
        s.color(image())
        s.depth(image(0, True))
        self.now.nanoseconds = T0 + 101 * MS
        s.joint(joint(100 * MS))
        self.assertIsNone(s.take())
        self.assertEqual(s.dropped, 1)
        s.deadline = 0.
        with self.assertRaisesRegex(RuntimeError, "timestamp-matched"):
            s.take()
        self.now.nanoseconds += 50 * MS
        with self.assertRaisesRegex(RuntimeError, "stale_joints"):
            s.take()

    def test_30_hz_interleaving_and_conversion_latency(self):
        s = self.inputs
        s.camera(self.info)
        for i in range(10):
            t = i * 33_333_333
            self.now.nanoseconds = T0 + t + 45 * MS
            s.color(image(t))
            self.assertIsNone(s.take())
            s.joint(joint(t + 42 * MS))
            self.now.nanoseconds += 10 * MS
            s.depth(image(t, True))
            self.assertEqual(s.take()[0], T0 + t)
        self.assertEqual(s.dropped, 0)
        s.color(image(t + MS))
        s.depth(image(t + MS, True))
        with patch.object(s.clock, "now", side_effect=[self.now, Msg(nanoseconds=T0 + t + 93 * MS)]):
            self.assertIsNone(s.take())
        self.assertEqual(s.dropped, 1)

    def test_motion_and_invalid_joint_state(self):
        s = self.inputs
        m = joint()
        m.velocity = []
        s.joint(m)
        for field, value in (("position", 6.002), ("velocity", -.011),
                             ("position", np.nan), ("name", "wrong")):
            m = joint()
            getattr(m, field)[0] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                s.joint(m)

    def test_rejects_camera_changes_and_bad_payloads(self):
        s = self.inputs
        s.camera(self.info)
        self.info.p[0] += 1.
        with self.assertRaisesRegex(RuntimeError, "changed"):
            s.camera(self.info)
        for name, value in (("encoding", "32FC1"), ("step", 5), ("width", 1),
                            ("is_bigendian", 1), ("data", bytes(8))):
            m = image(0, True)
            setattr(m, name, value)
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                s.depth(m)
        m = image()
        m.header.frame_id = "camera_depth_optical_frame"
        with self.assertRaises(RuntimeError):
            s.color(m)


class TestMovingInputs(unittest.TestCase):
    def setUp(self):
        self.now = Msg(nanoseconds=T0 + 55*MS)
        self.node = Msg(get_clock=lambda: Msg(now=lambda: self.now))
        self.ref = np.arange(1., 7.)
        with patch.object(Inputs, "_subscribe"):
            self.inputs = Inputs(self.node, self.ref, moving=True)
        self.inputs.camera(Msg(header=header(), width=2, height=2,
                               p=[900., 0., 1., 0., 0., 902., 1., 0., 0., 0., 1., 0.]))

    def pair(self, delta):
        self.inputs.color(image(delta))
        self.inputs.depth(image(delta, True))

    def test_joint_queue_changes_only_in_explicit_moving_mode(self):
        qos = Msg(QoSProfile=Msg, ReliabilityPolicy=Msg(BEST_EFFORT=1))
        sensor = Msg(CameraInfo=object, Image=object, JointState=object)
        with patch.dict(sys.modules, {"rclpy.qos": qos, "sensor_msgs.msg": sensor}):
            for options in ({}, {"moving": True}):
                depths = {}
                self.node.create_subscription = lambda _, topic, cb, profile: depths.update({topic: profile.depth})
                Inputs(self.node, self.ref, **options)
                joint_depth = depths.pop("/dsr01/joint_states")
                self.assertTrue(joint_depth >= 24 if options else joint_depth == 2)
                self.assertEqual(list(depths.values()), [2, 2, 2])

    def test_waits_for_bracket_and_interpolates_measured_angles(self):
        s = self.inputs
        before, after = joint(5*MS), joint(55*MS)
        after.position[0] += .01  # reversed message order, joint_6
        after.velocity[0] = .2
        self.pair(20*MS)
        s.joint(before)
        self.assertIsNone(s.take())
        with self.assertRaisesRegex(RuntimeError, "no_joint_bracket"):
            s.at(T0+20*MS)
        s.joint(after)
        after.position[0] = 0.
        t = s.take()[0]
        self.assertEqual(t, T0+20*MS)
        np.testing.assert_allclose(s.at(t), [1., 2., 3., 4., 5., 6.003])
        stamp, q = s.latest_joints()
        self.assertEqual(stamp, T0+55*MS)
        self.assertAlmostEqual(q[-1], 6.01)
        q[:] = 0.
        s.at(stamp)[:] = 0.
        self.assertAlmostEqual(s.at(stamp)[-1], 6.01)
        self.assertAlmostEqual(s.latest_joints()[1][-1], 6.01)

    def test_large_bracket_gap_and_extrapolation_rejected(self):
        s = self.inputs
        s.joint(joint())
        s.joint(joint(50*MS+1))
        self.pair(15*MS)
        self.assertIsNone(s.take())
        for t in (-1, 15*MS, 50*MS+2):
            with self.subTest(t=t), self.assertRaisesRegex(RuntimeError, "no_joint_bracket"):
                s.at(T0+t)
        self.pair(50*MS+1)
        self.assertEqual(s.take()[0], T0+50*MS+1)
        np.testing.assert_array_equal(s.at(T0), self.ref)

    def test_feedback_expiration_and_bounded_history(self):
        s = self.inputs
        with self.assertRaisesRegex(RuntimeError, "stale_joints"):
            s.latest_joints()
        for i in range(40):
            s.joint(joint(i*MS))
        self.pair(39*MS)
        with self.assertRaisesRegex(RuntimeError, "no_joint_bracket"):
            s.at(T0)
        np.testing.assert_array_equal(s.at(T0+8*MS), self.ref)
        self.now.nanoseconds = T0+89*MS
        self.assertEqual(s.latest_joints()[0], T0+39*MS)
        self.now.nanoseconds += 1
        with self.assertRaisesRegex(RuntimeError, "stale_joints"):
            s.latest_joints()
        self.assertIsNone(s.take())

    def test_bad_feedback_never_replaces_valid_sample(self):
        s = self.inputs
        s.joint(joint(22*MS))
        for t in (20*MS, 22*MS, 58*MS):
            with self.assertRaisesRegex(RuntimeError, "bad_joint_stamp"):
                s.joint(joint(t))
        for field, value, reason in (("velocity", [], "bad_joint_state"),
                                     ("velocity", [0.]*5, "bad_joint_state"),
                                     ("velocity", [np.nan]*6, "bad_joint_state"),
                                     ("position", [np.inf]*6, "bad_joint_state"),
                                     ("position", [6.4, 5., 4., 3., 2., 1.], "joint_excursion"),
                                     ("velocity", [0., 0., 0., 0., -.35, 0.], "joint_speed"),
                                     ("position", [6., 5.01, 4., 3., 2., 1.], "joint_speed")):
            m = joint(32*MS)
            setattr(m, field, value)
            with self.subTest(field=field, value=value), self.assertRaisesRegex(RuntimeError, reason):
                s.joint(m)
        self.assertEqual(s.latest_joints()[0], T0+22*MS)
        np.testing.assert_array_equal(s.at(T0+22*MS), self.ref)


if __name__ == "__main__":
    unittest.main()
