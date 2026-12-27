"""L2. Start the TCP-only live mode using simulated startup and service clients."""

from io import StringIO
import os
import sys
import unittest
from unittest.mock import patch

import test_start_sequence


class TestLiveTCPStart(unittest.TestCase):
    def setUp(self):
        self.start = test_start_sequence.StartupSequence()
        self.addCleanup(self.start.doCleanups)
        self.start.setUp()
        self.services = self.start.mock_follow()
        self.telemetry = self.enterContext(patch("tcp_telemetry.Telemetry", autospec=True))
        logger = self.telemetry.return_value
        logger.failure = None
        logger.start.side_effect = lambda: self.start.events.append("record")
        logger.close.side_effect = lambda: self.start.events.append("close")
        self.start.ros.try_shutdown.side_effect = lambda: self.start.events.append("shutdown")

    def invoke(self, *options):
        return self.start.invoke_cli("--block-tcp", *options, handeye=self.start.root / "handeye.npy")

    def test_exclusive_visible_rgb_mode_before_ros(self):
        for args in ((), ("--observe",), ("--offline",), ("--check",), ("--check-home",),
                     ("--return-home", "home.csv"), ("--move-from-home", "--headless"),
                     ("--move-from-home", "--depth-only"), ("--move-from-home", "--follow-held"),
                     ("--move-from-home", "--center-held"), ("--move-from-home", "--block"),
                     ("--move-from-home", "--follow-held", "--block"), ("--move-from-home", "--smooth"),
                     ("--move-from-home", "--preview-tcp"), ("--move-from-home", "--preview-pad-mm", "60"),
                     ("--move-from-home", "--standby-xz-mm", "220", "360")):
            with self.subTest(args=args), patch.object(sys, "stderr", new_callable=StringIO):
                with self.assertRaises(SystemExit) as error:
                    self.invoke(*args)
                self.assertEqual(error.exception.code, 2)
        self.start.ros.init.assert_not_called()
        self.start.controller.assert_not_called()
        self.telemetry.assert_not_called()

    def test_records_before_turn_and_dispatches_only_after_pose_recheck(self):
        start = self.start
        verify_startup = start.live.side_effect

        def live(*args, block, tcp_only):
            result = verify_startup(*args, block=block)
            start.events.append("live")
            return result

        start.live.side_effect = live
        self.assertEqual(self.invoke("--move-from-home"), 42)
        start.ros.init.assert_called_once_with(args=[], signal_handler_options=start.no_handlers)
        start.robot.move.assert_called_once()
        start.observe.assert_not_called()
        start.live.assert_called_once()
        self.assertEqual(start.live.call_args.kwargs, dict(block=True, tcp_only=True))
        self.telemetry.assert_called_once_with(start.live.call_args.args[2])
        order = ["record", "turn", "load", "live", "close", "shutdown"]
        self.assertEqual([e for e in start.events if e in order], order)

    def test_auto_arm_once_forwarded_only_on_explicit_request(self):
        start = self.start
        start.q = start.target.copy()
        verify_startup = start.live.side_effect

        def live(*args, block, tcp_only, auto_arm_once):
            return verify_startup(*args, block=block)

        start.live.side_effect = live
        self.assertEqual(self.invoke("--move-from-home", "--auto-arm-once"), 42)
        start.live.assert_called_once()
        self.assertEqual(start.live.call_args.kwargs, dict(block=True, tcp_only=True, auto_arm_once=True))
        start.robot.move.assert_not_called()
        start.observe.assert_not_called()

    def test_auto_arm_once_requires_exclusive_live_tcp_mode_before_ros(self):
        for args in ((), ("--block-tcp",), ("--move-from-home",), ("--observe", "--preview-tcp"),
                     ("--observe", "--block-tcp"), ("--move-from-home", "--follow-held"),
                     ("--move-from-home", "--follow-held", "--block"), ("--move-from-home", "--center-held"),
                     ("--move-from-home", "--block-tcp", "--follow-held"),
                     ("--move-from-home", "--block-tcp", "--center-held"),
                     ("--move-from-home", "--block-tcp", "--block"),
                     ("--move-from-home", "--block-tcp", "--preview-tcp"),
                     ("--move-from-home", "--block-tcp", "--preview-pad-mm", "60"),
                     ("--move-from-home", "--block-tcp", "--headless"),
                     ("--move-from-home", "--block-tcp", "--depth-only")):
            with self.subTest(args=args), patch.object(sys, "stderr", new_callable=StringIO):
                with self.assertRaises(SystemExit) as error:
                    self.start.invoke_cli(*args, "--auto-arm-once", handeye=self.start.root / "handeye.npy")
                self.assertEqual(error.exception.code, 2)
        self.start.ros.init.assert_not_called()
        self.start.controller.assert_not_called()
        self.telemetry.assert_not_called()
        self.start.live.assert_not_called()

    def test_missing_stop_service_prevents_turn(self):
        del self.services.MoveStop
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke("--move-from-home")
        self.assertIn("MoveStop", errors.getvalue())
        self.start.robot.move.assert_not_called()
        self.start.live.assert_not_called()

    def test_telemetry_start_failure_prevents_turn(self):
        self.telemetry.return_value.start.side_effect = OSError("cannot record torque")
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke("--move-from-home")
        self.assertIn("cannot record torque", errors.getvalue())
        self.start.robot.move.assert_not_called()
        self.start.live.assert_not_called()
        self.start.ros.try_shutdown.assert_called_once()

    def test_no_display_prevents_turn(self):
        def getenv(key, default=None):
            return None if key in ("DISPLAY", "WAYLAND_DISPLAY") else os.environ.get(key, default)

        with (patch.object(os, "getenv", side_effect=getenv), patch.object(sys, "stderr", new_callable=StringIO),
              self.assertRaises(SystemExit)):
            self.invoke("--move-from-home")
        self.start.robot.move.assert_not_called()
        self.start.live.assert_not_called()

    def test_live_failure_closes_logger_before_shutdown_without_turn_at_goal(self):
        self.start.q = self.start.target.copy()
        self.start.live.side_effect = RuntimeError("lost feedback")
        with patch.object(sys, "stderr", new_callable=StringIO) as errors, self.assertRaises(SystemExit):
            self.invoke("--move-from-home")
        self.assertIn("lost feedback", errors.getvalue())
        self.start.robot.move.assert_not_called()
        self.telemetry.return_value.start.assert_called_once()
        self.assertEqual(self.start.events[-2:], ["close", "shutdown"])
