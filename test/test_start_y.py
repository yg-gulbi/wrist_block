"""STEP 0 regression tests. No hardware, DDS or robot service clients."""

from dataclasses import replace
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import start_y as start
from check_workspace import read_table


def pairs(hz, lost=()):
    """Nothing is ready on every other call. Lost exposures leave a longer interval."""
    for i in range(200):
        if i not in lost:
            yield None
            yield round(1e18+i*1e9/hz), None, None, None


class Startup(unittest.TestCase):
    def setUp(self):
        self.table, self.target = start.load_setup(ROOT / "config/start_y.yml")

    def test_workspace_matches_positive_y_scene(self):
        file = cv2.FileStorage(str(ROOT / "config/demo_y.yml"), cv2.FILE_STORAGE_READ)
        try:
            self.assertEqual(self.table, read_table(file.getNode("tcp_workspace")))
        finally:
            file.release()
        self.assertTrue(self.table.contains([0., -.300, .020]))
        self.assertTrue(self.table.contains([.580, .300, .020]))
        self.assertFalse(self.table.contains([.581, 0., .020]))
        self.assertFalse(self.table.contains([0., .301, .020]))

    def test_wider_rgb_acquisition_does_not_change_tcp_or_depth_bounds(self):
        tcp = start.prepare.tcp_pose([380., 230., 550., 90., 90., 90.])
        depth = np.eye(4)
        depth[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        measured = dict(T_base_tcp=tcp, normal=tcp[:3, 2:3], face=tcp[:3, 3:], T_base_depth=depth)
        with patch.object(start.prepare, "capture", return_value=()), \
                patch.object(start.prepare, "build", return_value=measured):
            rgb = start.capture_pose(None, np.eye(4), self.table, rgb=True)
            legacy = start.capture_pose(None, np.eye(4), self.table)
        self.assertEqual(rgb["observation"], dict(near_m=.1, far_m=2.4, half_width_m=.9,
                                                  min_height_m=-.5, max_height_m=.75))
        self.assertEqual(legacy["observation"]["far_m"], 1.8)
        self.assertEqual(legacy["observation"]["half_width_m"], .5)
        self.assertEqual(rgb["tcp_workspace"], vars(self.table))
        self.assertEqual(rgb["workspace"], legacy["workspace"])

    @patch("builtins.print")
    def test_slow_camera_stops_the_startup_check(self, _print):
        message = Mock(encoding="16UC1", is_bigendian=False)
        message.name = [f"joint_{i}" for i in range(1, 7)]
        message.header.frame_id = "camera_depth_optical_frame"
        ros = {name: Mock() for name in ("rclpy", "rclpy.qos", "rclpy.wait_for_message", "sensor_msgs",
                                         "sensor_msgs.msg", "rgb_input")}
        ros["rclpy.wait_for_message"].wait_for_message.return_value = True, message
        take = ros["rgb_input"].Inputs.return_value.take
        actual = dict(joint_reference=[0.]*6, T_tcp_depth=np.eye(4), T_base_depth=np.eye(4))
        toward_y = np.array([[1., 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        with (patch.dict(sys.modules, ros), patch.object(start.prepare, "capture", return_value=()),
              patch.object(start.prepare, "build", return_value=actual)):
            take.side_effect = pairs(60)
            self.assertIs(start.check_camera(Mock(), None, toward_y, rgb=True), actual)
            take.side_effect = pairs(30)
            with self.assertRaisesRegex(RuntimeError, "60 Hz is required"):
                start.check_camera(Mock(), None, toward_y, rgb=True)
        self.assertEqual(ros["rclpy"].create_node.return_value.destroy_node.call_count, 2)

    @patch("builtins.print")
    def test_camera_must_deliver_60_hz_pairs(self, _print):
        def check(*args):
            inputs, spin = Mock(), Mock()
            inputs.take.side_effect = pairs(*args)
            start.check_rate(inputs, spin)
            self.assertEqual(spin.call_count, 31)

        check(60)
        check(59.9, range(3, 200, 4))
        for hz in (6, 15, 30, 50):
            with self.assertRaisesRegex(RuntimeError, f"{hz} Hz.*color_profile:=848x480x60.*depth_profile:=848x480x60"):
                check(hz)
        silent = Mock()
        silent.take.side_effect = [None, RuntimeError("stale_joints")]
        with self.assertRaisesRegex(RuntimeError, "stale_joints"):
            start.check_rate(silent, Mock())

    @patch("builtins.print")
    def test_wrong_start_and_already_at_goal_never_move(self, _print):
        robot = Mock()
        robot.stationary.return_value = np.array([-21.42, 38.50, 57.13, .07, 85.33, -110.16])
        with self.assertRaisesRegex(ValueError, "Not at manual home"):
            start.turn_from_home(robot, None, self.table, self.target)
        robot.stationary.return_value = self.target
        start.turn_from_home(robot, None, self.table, self.target)
        robot.move.assert_not_called()
        robot.fk.assert_not_called()

    def test_read_only_and_explicit_command(self):
        robot = object.__new__(start.Controller)
        robot.services = SimpleNamespace(MoveJoint=object())
        robot.request = Mock()
        robot.allow_move = False
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            robot.move(self.target)
        robot.request.assert_not_called()
        robot.allow_move = True
        robot.move(self.target)
        robot.request.assert_called_once_with("motion/move_joint", robot.services.MoveJoint, timeout=45.,
                                              pos=self.target.tolist(), vel=10., acc=20., time=0.,
                                              radius=0., mode=0, blend_type=0, sync_type=0)

    def test_final_controller_and_captured_tcp_must_agree(self):
        arm = self.arm()
        robot = Mock()
        robot.stationary.return_value = self.target.copy()
        robot.fk.side_effect = lambda q: arm.fk(np.deg2rad(q))
        tcp = robot.fk(self.target)
        reference = dict(joint_reference=np.deg2rad(self.target)[:, None], T_base_tcp=tcp)
        start.verify_observation_pose(robot, arm, self.table, self.target, reference)
        displaced = tcp.copy()
        displaced[0, 3] += .0011
        rotated = tcp.copy()
        rotated[:3, :3] = tcp[:3, :3] @ start.prepare.tcp_pose([0, 0, 0, .11, 0, 0])[:3, :3]
        for wrong in (displaced, rotated):
            with self.assertRaisesRegex(RuntimeError, "TCP"):
                start.verify_observation_pose(robot, arm, self.table, self.target,
                                              dict(reference, T_base_tcp=wrong))
        robot.move.assert_not_called()

    def test_measured_pose_is_hand_only_and_checks_side(self):
        handeye = np.diag([-1., -1., 1., 1.])
        handeye[:3, 3] = [31, 80, -206]
        ext = SimpleNamespace(rotation=np.eye(3).ravel(), translation=[.015, 0., 0.])
        pose = ([380., 2., 550., 90., 90., 90.], self.target)
        with patch.object(start.prepare, "capture", return_value=(pose, ext, pose)):
            measured = start.capture_pose(None, handeye, self.table)
            self.assertEqual(measured["held_only"], 1)
            rgb = start.capture_pose(None, handeye, self.table, rgb=True)
            self.assertNotIn("held_only", rgb)
            self.assertEqual(rgb["rgb_tracking"], 1)
            np.testing.assert_allclose(rgb["T_base_color"], rgb["T_base_tcp"] @
                                       start.prepare.rigid(handeye, "handeye"))
            # Registered depth uses color rays. Do not apply the depth extrinsics twice.
            self.assertAlmostEqual(np.linalg.norm(rgb["T_base_color"][:3, 3] -
                                                  rgb["T_base_depth"][:3, 3]), .015)
            np.testing.assert_allclose(measured["face"].ravel(), [.38, .23, .55])
            with self.assertRaisesRegex(ValueError, "outside table"):
                start.capture_pose(None, handeye, replace(self.table, y_max_m=.2))
            pose[0][3:] = [0., 180., 0.]
            with self.assertRaisesRegex(ValueError, "orientation"):
                start.capture_pose(None, handeye, self.table)

    def arm(self):
        urdf = os.getenv("M0609_URDF")
        if not urdf:
            try:
                from ament_index_python.packages import get_package_share_directory
                urdf = Path(get_package_share_directory("dsr_description2")) / "urdf/m0609.urdf"
            except (ImportError, LookupError):
                self.skipTest("Set M0609_URDF or source dsr_description2")
        return start.Arm(urdf)

    @patch("builtins.print")
    @patch("start_y.time.sleep")
    def test_home_turn_and_recheck(self, _sleep, _print):
        arm = self.arm()
        robot = Mock()
        robot.fk.side_effect = lambda q: arm.fk(np.deg2rad(q))
        for stopped, final, outcome in ((start.HOME + 1, self.target, "changed"),
                                        (start.HOME, start.HOME, "did not reach"),
                                        (start.HOME, self.target, None)):
            robot.reset_mock()
            robot.stationary.side_effect = [start.HOME, stopped, final]
            if outcome:
                with self.assertRaisesRegex(RuntimeError, outcome):
                    start.turn_from_home(robot, arm, self.table, self.target)
            else:
                start.turn_from_home(robot, arm, self.table, self.target)
            self.assertEqual(robot.move.call_count, int(outcome != "changed"))
            if robot.move.called:
                np.testing.assert_allclose(robot.move.call_args.args[0], self.target)

    def test_checks_interior_samples_before_command(self):
        arm = self.arm()
        robot = Mock()
        robot.stationary.return_value = start.HOME
        robot.fk.side_effect = lambda q: arm.fk(np.deg2rad(q))
        # Home and target both fit. The arc exceeds Y = 235 mm before arriving.
        tight = replace(self.table, y_max_m=.235)
        for q in (start.HOME, self.target):
            self.assertTrue(tight.contains(robot.fk(q)[:3, 3]))
        with self.assertRaisesRegex(ValueError, "outside table"):
            start.turn_from_home(robot, arm, tight, self.target)
        robot.move.assert_not_called()

    def return_fixture(self):
        arm = self.arm()
        robot = Mock()
        robot.fk.side_effect = lambda q: arm.fk(np.deg2rad(q))
        q = np.array([-21.42, 38.50, 57.13, .07, 85.33, -110.16])
        robot.stationary.return_value = q
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        start.home_stage(robot, arm, self.table, out)
        robot.move.assert_not_called()
        return arm, robot, q, out, out / "home.csv"

    @patch("builtins.print")
    @patch("start_y.time.sleep")
    def test_home_only_checks_again_and_stops(self, _sleep, _print):
        arm, robot, q, out, review = self.return_fixture()
        samples = np.loadtxt(review, delimiter=",", skiprows=1)
        self.assertEqual(samples.shape, (112, 12))
        np.testing.assert_allclose(samples[0, :6], q)
        np.testing.assert_allclose(samples[-1, :6], start.HOME)
        robot.stationary.side_effect = [q, q, start.HOME, start.HOME]
        start.home_stage(robot, arm, self.table, out, review)
        start.home_stage(robot, arm, self.table, out, review)
        robot.move.assert_called_once_with(start.HOME)

    @patch("builtins.print")
    def test_rejects_changed_start_or_reference(self, _print):
        arm, robot, q, out, review = self.return_fixture()
        robot.stationary.return_value = q + 1
        with self.assertRaisesRegex(ValueError, "Start differs"):
            start.home_stage(robot, arm, self.table, out, review)
        robot.stationary.return_value = q
        ref = np.loadtxt(review, delimiter=",", skiprows=1)
        header = review.read_text().splitlines()[0]
        for change in ("wrong goal", "empty", "changed row", "nonfinite"):
            with self.subTest(change=change):
                bad = ref.copy()
                if change == "wrong goal":
                    bad[-1, :6] = self.target
                elif change == "empty":
                    bad = bad[:0]
                elif change == "changed row":
                    bad[20, 6] += 20.
                else:
                    bad[10, 1] = np.nan
                np.savetxt(review, bad, header=header, delimiter=",", comments="")
                with self.assertRaises(ValueError):
                    start.home_stage(robot, arm, self.table, out, review)
        robot.move.assert_not_called()

    @patch("builtins.print")
    @patch("start_y.time.sleep")
    def test_home_only_change_before_request_or_failure_never_retries(self, _sleep, _print):
        for reason in ("changed", "timeout", "did not reach"):
            with self.subTest(reason=reason):
                arm, robot, q, out, review = self.return_fixture()
                robot.stationary.side_effect = [q, q + 1 if reason == "changed" else q, q]
                if reason == "timeout":
                    robot.move.side_effect = RuntimeError(reason)
                with self.assertRaisesRegex(RuntimeError, reason):
                    start.home_stage(robot, arm, self.table, out, review)
                self.assertEqual(robot.move.call_count, int(reason != "changed"))

    @patch("builtins.print")
    def test_home_rechecks_controller_and_model(self, _print):
        arm, robot, q, out, review = self.return_fixture()
        with self.assertRaisesRegex(ValueError, "outside table"):
            start.home_stage(robot, arm, replace(self.table, z_min_m=.1), out, review)

        def changed_tcp(joints):
            tcp = arm.fk(np.deg2rad(joints))
            if -60 < joints[5] < -50:
                tcp[0, 3] = .59
            return tcp

        robot.fk.side_effect = changed_tcp
        with self.assertRaisesRegex(ValueError, "outside table"):
            start.home_stage(robot, arm, self.table, out, review)
        robot.move.assert_not_called()


if __name__ == "__main__":
    unittest.main()
