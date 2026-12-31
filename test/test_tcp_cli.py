"""TCP-03. Stationary observation only, with mocked ROS and hardware."""

from io import StringIO
import sys
import unittest
from unittest.mock import patch

import test_start_sequence


class TestTCPCLI(unittest.TestCase):
    def setUp(self):
        self.start = test_start_sequence.StartupSequence()
        self.addCleanup(self.start.doCleanups)
        self.start.setUp()
        self.start.observe.side_effect = None
        self.start.observe.return_value = 0

    def invoke(self, *args):
        return self.start.invoke_cli(*args, "--preview-tcp", handeye=self.start.root / "handeye.npy")

    def test_stationary_only(self):
        self.start.q = self.start.target.copy()
        self.assertEqual(self.invoke("--observe", "--headless", "--seconds", "3"), 0)
        self.assertEqual(self.start.observe.call_args.kwargs, {"preview_tcp": True, "async_pose": True})
        self.start.robot.move.assert_not_called()

    def test_separate_detection_is_the_default_for_stationary_rgb(self):
        self.start.q = self.start.target.copy()
        for mode in ("--observe", "--move-from-home"):
            for option, expected in (((), {"async_pose": True}), (("--async-pose",), {"async_pose": True}),
                                     (("--no-async-pose",), {})):
                with self.subTest(mode=mode, option=option):
                    self.start.observe.reset_mock()
                    self.assertEqual(self.start.invoke_cli(mode, "--headless", *option,
                                                           handeye=self.start.root / "handeye.npy"), 0)
                    self.assertEqual(self.start.observe.call_args.kwargs, expected)
        self.start.robot.move.assert_not_called()

    def test_contact_fit_is_forwarded_only_for_stationary_rgb(self):
        self.start.q = self.start.target.copy()
        self.assertEqual(self.invoke("--observe", "--headless", "--contact-fit"), 0)
        self.assertEqual(self.start.observe.call_args.kwargs,
                         {"preview_tcp": True, "async_pose": True, "contact_fit": True})
        self.start.robot.move.assert_not_called()
        self.start.ros.init.reset_mock()
        self.start.controller.reset_mock()
        for args in ((), ("--check",), ("--offline",), ("--observe", "--depth-only"), ("--move-from-home",),
                     ("--move-from-home", "--block-tcp"), ("--move-from-home", "--follow-held", "--block")):
            with self.subTest(args=args), patch.object(sys, "stderr", new_callable=StringIO) as errors:
                with self.assertRaises(SystemExit) as err:
                    self.start.invoke_cli(*args, "--contact-fit", handeye=self.start.root / "handeye.npy")
                self.assertEqual(err.exception.code, 2)
                self.assertIn("--contact-fit", errors.getvalue())
        self.start.ros.init.assert_not_called()
        self.start.controller.assert_not_called()

    def test_async_pose_rejects_other_modes_before_ros(self):
        for args in ((), ("--check",), ("--offline",), ("--check-home",), ("--return-home", "home.csv"),
                     ("--observe", "--depth-only"), ("--move-from-home", "--depth-only"),
                     ("--move-from-home", "--follow-held"), ("--move-from-home", "--follow-held", "--block"),
                     ("--move-from-home", "--center-held"), ("--move-from-home", "--block-tcp")):
            with self.subTest(args=args), patch.object(sys, "stderr", new_callable=StringIO) as errors:
                with self.assertRaises(SystemExit) as err:
                    self.start.invoke_cli(*args, "--async-pose", handeye=self.start.root / "handeye.npy")
                self.assertEqual(err.exception.code, 2)
                self.assertIn("--async-pose", errors.getvalue())
        self.start.ros.init.assert_not_called()
        self.start.controller.assert_not_called()

    def test_reject_incompatible_options_before_ros(self):
        for args in ((), ("--check",), ("--offline",), ("--return-home", "home.csv"),
                     ("--observe", "--depth-only"), ("--move-from-home",),
                     ("--move-from-home", "--follow-held", "--block"),
                     ("--move-from-home", "--center-held"), ("--observe", "--follow-held"),
                     ("--observe", "--preview-pad-mm", "60"), ("--observe", "--standby-xz-mm", "220", "360")):
            with self.subTest(args=args), patch.object(sys, "stderr", new_callable=StringIO):
                with self.assertRaises(SystemExit) as err:
                    self.invoke(*args)
                self.assertEqual(err.exception.code, 2)
        self.start.ros.init.assert_not_called()
        self.start.controller.assert_not_called()
