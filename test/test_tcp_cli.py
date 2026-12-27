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
        self.assertEqual(self.start.observe.call_args.kwargs, {"preview_tcp": True})
        self.start.robot.move.assert_not_called()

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
