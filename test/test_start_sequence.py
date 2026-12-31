"""Exercise STEP 0 through start_y.run without ROS, cameras, models or a robot."""

import csv
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import start_y as start


class StartupSequence(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        setup = start.ROOT / "config/start_y.yml"
        _, self.target = start.load_setup(setup)
        (root / "config").mkdir()
        (root / "config/start_y.yml").write_bytes(setup.read_bytes())
        np.save(root / "handeye.npy", np.diag([-1., -1., 1., 1.]))
        self.root = root
        self.q = start.HOME.copy()
        self.events = []
        self.ros = Mock()
        self.robot = Mock()
        self.robot.stationary.side_effect = self.stationary
        self.robot.fk.side_effect = self.controller_fk
        self.robot.move.side_effect = self.move
        self.arm = SimpleNamespace(lower=np.full(6, -np.pi), upper=np.full(6, np.pi),
                                   velocity=np.ones(6), fk=Mock(side_effect=self.model_fk))
        self.observe = Mock(side_effect=lambda *_, **__: self.events.append("observe") or 0)
        self.models = object()
        self.enterContext(patch.dict(sys.modules, {
            "rclpy": self.ros, "dsr_msgs2": None, "ultralytics": None,
            "rgb_models": None, "rgb_input": None, "rgb_observe": None, "rgb_target": None,
        }))
        self.output = self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(start, "ROOT", root))
        self.enterContext(patch.object(start.time, "sleep"))
        self.enterContext(patch.object(start, "Arm", return_value=self.arm))
        self.controller = self.enterContext(patch.object(start, "Controller", return_value=self.robot))
        self.camera = self.enterContext(patch.object(start, "check_camera", side_effect=self.reference))
        self.capture = self.enterContext(patch.object(start, "capture_pose", side_effect=self.reference))
        self.preflight = self.enterContext(patch.object(start, "preflight_rgb", return_value=None))
        self.load = self.enterContext(patch.object(start, "load_rgb", side_effect=self.load_models))
        self.process = self.enterContext(patch.object(start.subprocess, "run",
                                                      side_effect=AssertionError("unexpected process")))

    def invoke(self, mode="check", *, depth_only=False):
        args = SimpleNamespace(offline=False, check=mode == "check", check_home=False,
                               return_home=None, observe=mode == "observe", move_from_home=mode == "move",
                               headless=True, seconds=None, depth_only=depth_only, urdf=self.root / "arm.urdf",
                               model_dir=None if depth_only or mode == "check" else self.root / "models",
                               handeye=None if mode == "check" else self.root / "handeye.npy")
        return start.run(args)

    def invoke_cli(self, *options, handeye=""):
        env = {"HAND_EYE": str(handeye), "M0609_URDF": str(self.root / "arm.urdf"), "DISPLAY": ":0"}
        with patch.dict(os.environ, env), patch.object(sys, "argv", ["start_y.py", *options]):
            return start.main()

    def mock_follow(self):
        from follow_driver import ENDPOINTS
        signals = SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=object()))
        services = SimpleNamespace(**{key: object() for key in ENDPOINTS})

        def live(models, measured, out, arm, *, block, center_mode=False, smooth_speed=None):
            self.assertIs(models, self.models)
            self.assertIs(arm, self.arm)
            np.testing.assert_allclose(measured["joint_reference"].ravel(), np.deg2rad(self.target))
            self.ros.create_node.return_value.destroy_node.assert_called_once()
            self.ros.try_shutdown.assert_not_called()
            self.assertEqual(self.events[-2:], ["load", "goal"])
            self.assertIn("+Y RECHECKED", str(self.output.call_args_list))
            self.assertTrue((out / "pose.yml").is_file())
            return 42

        self.live = Mock(side_effect=live)
        self.enterContext(patch.dict(sys.modules, {
            "rclpy.signals": signals, "dsr_msgs2": SimpleNamespace(srv=services),
            "dsr_msgs2.srv": services, "live_observe": SimpleNamespace(observe_live=self.live),
        }))
        self.no_handlers = signals.SignalHandlerOptions.NO
        return services

    def stationary(self):
        self.events.append("goal" if start.close_to(self.q, self.target) else "other")
        return self.q.copy()

    def pose(self, degrees):
        # A synthetic joint path turns the tool from downward to upright +Y.
        turn = degrees[3] / self.target[3]
        return start.prepare.tcp_pose([380., 230. * turn, 550., 90., 180. - 90. * turn, 90.])

    def model_fk(self, radians):
        self.assertLessEqual(np.max(np.abs(radians)), np.pi)
        return self.pose(np.rad2deg(radians))

    def controller_fk(self, degrees):
        self.assertGreater(np.max(np.abs(degrees)), 70.)
        return self.pose(degrees)

    def reference(self, *args, **kwargs):
        return {"joint_reference": np.deg2rad(self.q)[:, None], "T_base_tcp": self.pose(self.q)}

    def move(self, target):
        np.testing.assert_allclose(self.q, start.HOME)
        np.testing.assert_allclose(target, self.target)
        self.events.append("turn")
        self.q = target.copy()

    def load_models(self, directory):
        self.events.append("load")
        np.testing.assert_allclose(self.q, self.target)
        return self.models, self.observe

    def assert_recognition_sequence(self):
        self.preflight.assert_called_once_with(self.root / "models")
        self.load.assert_called_once_with(self.root / "models")
        self.camera.assert_called_once()
        self.capture.assert_called_once()
        self.observe.assert_called_once()
        self.assertIs(self.observe.call_args.args[0], self.models)
        loaded = self.events.index("load")
        self.assertIn("goal", self.events[:loaded])
        self.assertIn("goal", self.events[loaded+1:self.events.index("observe")])
        self.ros.try_shutdown.assert_called_once()

    def test_default_check_is_read_only(self):
        self.assertEqual(self.invoke(), 0)
        self.controller.assert_called_once_with(self.ros.create_node.return_value, allow_move=False)
        self.assertTrue(self.arm.fk.called and self.robot.fk.called)
        self.robot.move.assert_not_called()
        self.camera.assert_not_called()
        self.capture.assert_not_called()
        self.preflight.assert_not_called()
        self.load.assert_not_called()
        self.observe.assert_not_called()

    def test_wrong_start_rejected_before_camera_or_recognition(self):
        for mode, start_pose in (("observe", start.HOME), ("observe", self.target + .2)):
            with self.subTest(mode=mode, joints=start_pose):
                self.q = start_pose.copy()
                with self.assertRaises(ValueError):
                    self.invoke(mode)
                self.robot.move.assert_not_called()
                self.camera.assert_not_called()
                self.capture.assert_not_called()
                self.preflight.assert_not_called()
                self.load.assert_not_called()
                self.observe.assert_not_called()

    def homing(self):
        """Stand in for lift_home. Its own tests cover the path."""
        def go_home(robot, arm, table, out, move):
            self.events.append(("home", move))
            if move:
                self.q = start.HOME.copy()
        module = SimpleNamespace(go_home=Mock(side_effect=go_home), LiftController=Mock())
        self.enterContext(patch.dict(sys.modules, {"lift_home": module}))
        return module

    def test_move_from_any_pose_goes_home_then_turns_then_observes(self):
        self.homing()
        self.q = np.array([-21.386, 37.004, 26.924, .307, 116.135, -21.147])
        self.assertEqual(self.invoke("move"), 0)
        moves = [e for e in self.events if e in (("home", True), "turn", "observe")]
        self.assertEqual(moves, [("home", True), "turn", "observe"])
        self.assert_recognition_sequence()

    def test_failed_preflight_never_starts_homing(self):
        self.homing()
        self.q = self.target + .2
        self.camera.side_effect = RuntimeError("Missing camera")
        with self.assertRaisesRegex(RuntimeError, "Missing camera"):
            self.invoke("move")
        self.assertNotIn(("home", True), self.events)
        self.robot.move.assert_not_called()

    def test_return_home_needs_no_file_and_accepts_an_old_one(self):
        module = self.homing()
        for options, move in ((("--check-home",), False), (("--return-home",), True),
                              (("--return-home", "old/home.csv"), True), (("--lift-home",), True)):
            with self.subTest(options=options):
                self.q = self.target + .2
                self.assertEqual(self.invoke_cli(*options), 0)
                self.assertEqual(self.events[-1], ("home", move))
                self.assertIs(module.LiftController.call_args.kwargs["allow_move"], move)
        self.camera.assert_not_called()

    def test_errors_are_one_line(self):
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit) as stop:
            self.invoke_cli("--observe", handeye=self.root / "handeye.npy")
        self.assertEqual(stop.exception.code, 2)
        self.assertTrue(errors.getvalue().startswith("ERROR | "))
        self.assertEqual(errors.getvalue().count("\n"), 1)

    def test_depth_observer_at_home_cannot_bypass_pose_check(self):
        with self.assertRaises(ValueError):
            self.invoke("observe", depth_only=True)
        self.robot.move.assert_not_called()
        self.camera.assert_not_called()
        self.capture.assert_not_called()
        self.process.assert_not_called()

    def test_turn_once_from_home_before_recognition(self):
        self.assertEqual(self.invoke("move"), 0)
        self.controller.assert_called_with(self.ros.create_node.return_value, allow_move=True)
        self.robot.move.assert_called_once()
        self.assertLess(self.events.index("turn"), self.events.index("load"))
        self.assert_recognition_sequence()
        with (self.observe.call_args.args[2] / "startup.csv").open(newline="") as log:
            rows = list(csv.DictReader(log))
        self.assertEqual([row["stage"] for row in rows], ["INITIAL", "+Y READY", "+Y RECHECKED"])
        for row, expected in zip(rows, (start.HOME, self.target, self.target)):
            np.testing.assert_allclose([float(row[f"j{i}_deg"]) for i in range(1, 7)], expected)
            np.testing.assert_allclose([float(row[f"{axis}_mm"]) for axis in "xyz"],
                                       self.pose(expected)[:3, 3] * 1000)

    def test_single_rgb_command_from_home_uses_installed_calibration_and_starts_observer(self):
        with patch.object(start, "RGB_HANDEYE", self.root / "handeye.npy"):
            self.assertEqual(self.invoke_cli("--move-from-home"), 0)
        self.robot.move.assert_called_once()
        np.testing.assert_array_equal(self.robot.move.call_args.args[0], self.target)
        self.assertLess(self.events.index("turn"), self.events.index("load"))
        self.assertLess(self.events.index("load"), self.events.index("observe"))
        self.assertIn("goal", self.events[self.events.index("load")+1:self.events.index("observe")])
        self.assertTrue(self.camera.call_args.kwargs["rgb"])
        np.testing.assert_array_equal(self.camera.call_args.args[1], np.load(self.root / "handeye.npy"))
        self.observe.assert_called_once()
        self.assertIn("+Y RECHECKED", str(self.output.call_args_list))
        self.assertIn("STEP 1-7", str(self.output.call_args_list))
        self.ros.init.assert_called_once_with(args=[])

    def test_follow_cli_rejects_incompatible_modes_before_ros(self):
        for options in (("--follow-held",), ("--observe", "--follow-held"),
                        ("--offline", "--follow-held"), ("--check", "--follow-held"),
                        ("--move-from-home", "--follow-held", "--depth-only"),
                        ("--move-from-home", "--follow-held", "--headless"),
                        ("--move-from-home", "--block"), ("--block",)):
            with (self.subTest(options=options), patch.object(sys, "stderr", new_callable=StringIO),
                  self.assertRaises(SystemExit) as error):
                self.invoke_cli(*options)
            self.assertEqual(error.exception.code, 2)
        self.ros.init.assert_not_called()
        self.controller.assert_not_called()

    def test_center_requires_exclusive_visible_rgb_live_mode_before_ros(self):
        for options in ((), ("--observe",), ("--offline",), ("--check",), ("--check-home",),
                        ("--return-home", "home.csv"), ("--move-from-home", "--depth-only"),
                        ("--move-from-home", "--headless"), ("--move-from-home", "--block"),
                        ("--move-from-home", "--follow-held"),
                        ("--move-from-home", "--follow-held", "--block")):
            with (self.subTest(options=options), patch.object(sys, "stderr", new_callable=StringIO) as errors,
                  self.assertRaises(SystemExit) as error):
                self.invoke_cli("--center-held", *options)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--center-held", errors.getvalue())
        self.ros.init.assert_not_called()
        self.controller.assert_not_called()

    def test_center_from_home_dispatches_only_after_verified_turn(self):
        self.mock_follow()
        self.assertEqual(self.invoke_cli("--move-from-home", "--center-held",
                                         handeye=self.root / "handeye.npy"), 42)
        self.robot.move.assert_called_once()
        self.assertLess(self.events.index("turn"), self.events.index("load"))
        self.observe.assert_not_called()
        self.live.assert_called_once()
        self.assertEqual(self.live.call_args.kwargs, dict(block=False, center_mode=True))
        self.ros.init.assert_called_once_with(args=[], signal_handler_options=self.no_handlers)
        self.ros.try_shutdown.assert_called_once()
        output = str(self.output.call_args_list)
        self.assertIn("PHYSICAL centering by rotating about a fixed TCP", output)
        self.assertIn("Automatic after six valid HELD frames. No blocking.", output)
        self.assertNotIn("Press F", output)

    def test_center_from_goal_skips_turn_and_rechecks_reference(self):
        self.mock_follow()
        self.q = self.target.copy()
        self.assertEqual(self.invoke_cli("--move-from-home", "--center-held",
                                         handeye=self.root / "handeye.npy"), 42)
        self.robot.move.assert_not_called()
        self.assertEqual(self.live.call_args.kwargs, dict(block=False, center_mode=True))

    def test_smooth_is_opt_in_bounded_and_preserved_on_recovery(self):
        for options in (("--smooth",), ("--follow-held", "--smooth"), ("--center-held", "--smooth", "0"),
                        ("--center-held", "--smooth", "10.1"), ("--center-held", "--smooth", "nan")):
            with (self.subTest(options=options), patch.object(sys, "stderr", new_callable=StringIO) as errors,
                  self.assertRaises(SystemExit)):
                self.invoke_cli("--move-from-home", *options)
            self.assertIn("--smooth", errors.getvalue())
        self.ros.init.assert_not_called()
        self.mock_follow()
        messages = SimpleNamespace(SpeedlStream=object())
        with patch.dict(sys.modules, {"dsr_msgs2.msg": messages}):
            self.q = self.target.copy()
            self.assertEqual(self.invoke_cli("--move-from-home", "--center-held", "--smooth",
                                             handeye=self.root / "handeye.npy"), 42)
        self.assertEqual(self.live.call_args.kwargs, dict(block=False, center_mode=True, smooth_speed=2.))

    def test_center_missing_stop_fails_preflight_before_turn(self):
        services = self.mock_follow()
        del services.MoveStop
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke_cli("--move-from-home", "--center-held", handeye=self.root / "handeye.npy")
        self.assertIn("MoveStop", errors.getvalue())
        self.robot.move.assert_not_called()
        self.live.assert_not_called()
        self.ros.try_shutdown.assert_called_once()

    def test_follow_dispatches_only_after_rechecked_turn_and_startup_teardown(self):
        self.mock_follow()
        self.assertEqual(self.invoke_cli("--move-from-home", "--follow-held",
                                         handeye=self.root / "handeye.npy"), 42)
        self.robot.move.assert_called_once()
        self.observe.assert_not_called()
        self.live.assert_called_once()
        self.assertEqual(self.live.call_args.kwargs, dict(block=False))
        self.ros.init.assert_called_once_with(args=[], signal_handler_options=self.no_handlers)
        self.ros.try_shutdown.assert_called_once()
        self.assertIn("PHYSICAL", str(self.output.call_args_list))
        self.assertIn("Automatic follow after six stable HELD", str(self.output.call_args_list))

    def test_follow_with_explicit_block_at_goal_skips_startup_move(self):
        self.mock_follow()
        self.q = self.target.copy()
        self.assertEqual(self.invoke_cli("--move-from-home", "--follow-held", "--block",
                                         handeye=self.root / "handeye.npy"), 42)
        self.robot.move.assert_not_called()
        self.observe.assert_not_called()
        self.assertEqual(self.live.call_args.kwargs, dict(block=True))
        self.ros.try_shutdown.assert_called_once()

    def test_follow_preflight_rejects_missing_service_type_before_turn(self):
        services = self.mock_follow()
        del services.MoveStop
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke_cli("--move-from-home", "--follow-held", handeye=self.root / "handeye.npy")
        self.assertIn("MoveStop", errors.getvalue())
        self.robot.move.assert_not_called()
        self.live.assert_not_called()
        self.ros.try_shutdown.assert_called_once()

    def test_follow_refuses_drift_during_model_load(self):
        self.mock_follow()
        self.q = self.target.copy()
        self.robot.stationary.side_effect = lambda: self.q + (.2 if self.load.called else 0.)
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke_cli("--move-from-home", "--follow-held", handeye=self.root / "handeye.npy")
        self.assertIn("+Y pose not confirmed", errors.getvalue())
        self.live.assert_not_called()
        self.robot.move.assert_not_called()
        self.ros.try_shutdown.assert_called_once()

    def test_cli_explicit_handeye_overrides_env_and_env_overrides_fallback(self):
        self.q = self.target.copy()
        valid = self.root / "handeye.npy"
        missing = self.root / "missing.npy"
        with patch.object(start, "RGB_HANDEYE", missing):
            self.assertEqual(self.invoke_cli("--move-from-home", handeye=valid), 0)
            self.assertEqual(self.invoke_cli("--move-from-home", "--handeye", str(valid), handeye=missing), 0)
        self.assertEqual(self.observe.call_count, 2)
        self.robot.move.assert_not_called()

    def test_missing_explicit_calibration_never_falls_back_or_moves(self):
        with (patch.object(start, "RGB_HANDEYE", self.root / "handeye.npy"),
              patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit)):
            self.invoke_cli("--move-from-home", "--handeye", str(self.root / "missing.npy"))
        self.assertIn("missing.npy", errors.getvalue())
        self.camera.assert_not_called()
        self.robot.move.assert_not_called()
        self.observe.assert_not_called()

    def test_move_at_goal_skips_turn(self):
        self.q = self.target.copy()
        self.assertEqual(self.invoke("move"), 0)
        self.controller.assert_called_once_with(self.ros.create_node.return_value, allow_move=False)
        self.robot.move.assert_not_called()
        self.assert_recognition_sequence()

    def test_observe_at_goal_never_enables_motion(self):
        self.q = self.target.copy()
        self.assertEqual(self.invoke("observe"), 0)
        self.controller.assert_called_once_with(self.ros.create_node.return_value, allow_move=False)
        self.robot.move.assert_not_called()
        self.assert_recognition_sequence()

    def test_failed_preflight_does_not_turn(self):
        self.preflight.side_effect = FileNotFoundError("missing model")
        with self.assertRaises(FileNotFoundError):
            self.invoke("move")
        self.robot.move.assert_not_called()
        self.load.assert_not_called()
        self.observe.assert_not_called()

    def test_unreached_goal_never_retries_or_loads_models(self):
        self.robot.move.side_effect = None  # Request accepted, measured joints stay at home.
        with self.assertRaises(RuntimeError):
            self.invoke("move")
        self.robot.move.assert_called_once()
        self.load.assert_not_called()
        self.observe.assert_not_called()

    def test_stale_captured_joints_prevent_observation(self):
        self.q = self.target.copy()
        self.capture.side_effect = None
        self.capture.return_value = dict(self.reference(), joint_reference=np.deg2rad(start.HOME)[:, None])
        with self.assertRaises(RuntimeError):
            self.invoke("observe")
        self.load.assert_not_called()
        self.observe.assert_not_called()

    def test_tcp_disagreement_prevents_model_load(self):
        self.q = self.target.copy()
        measured = self.reference()
        measured["T_base_tcp"][0, 3] += .002
        self.capture.side_effect = None
        self.capture.return_value = measured
        with self.assertRaisesRegex(RuntimeError, "TCP"):
            self.invoke("observe")
        self.load.assert_not_called()
        self.observe.assert_not_called()

    def test_drift_while_loading_prevents_observation(self):
        self.q = self.target.copy()
        self.robot.stationary.side_effect = lambda: self.q + (.2 if self.load.called else 0.)
        with self.assertRaises(RuntimeError):
            self.invoke("observe")
        self.load.assert_called_once()
        self.observe.assert_not_called()


class StartupEndpoints(unittest.TestCase):
    def test_turn_permission_does_not_enable_cartesian_motion(self):
        robot = object.__new__(start.Controller)
        for permission in (False, True):
            robot.allow_move = permission
            for endpoint in ("motion/move_line", "motion/move_jointx", "system/set_robot_mode"):
                with self.subTest(endpoint=endpoint, permission=permission), self.assertRaises(RuntimeError):
                    robot.request(endpoint, object())


if __name__ == "__main__":
    unittest.main()
