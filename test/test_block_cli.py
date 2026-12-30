"""BL-03. Exercise pad preview through STEP 0 with simulated hardware."""

from io import StringIO
import sys
import unittest
from unittest.mock import patch

import test_start_sequence


class TestBlockCLI(unittest.TestCase):
    def setUp(self):
        # Reuse the startup fixture without running its test cases a second time.
        self.start = test_start_sequence.StartupSequence()
        self.addCleanup(self.start.doCleanups)
        self.start.setUp()
        self.start.observe.side_effect = None
        self.start.observe.return_value = 0

    def invoke(self, *options):
        return self.start.invoke_cli(*options, handeye=self.start.root / "handeye.npy")

    def test_move_from_home_forwards_standby_only_to_rgb_after_turn(self):
        self.assertEqual(self.invoke("--move-from-home", "--preview-pad-mm", "60",
                                     "--standby-xz-mm", "270", "360"), 0)
        self.start.robot.move.assert_called_once()
        self.start.observe.assert_called_once()
        self.assertEqual(self.start.observe.call_args.kwargs,
                         dict(preview_pad_mm=60., standby_xz_mm=[270., 360.], async_pose=True))
        self.assertIn("+Y RECHECKED", str(self.start.output.call_args_list))

    def test_observe_defaults_pad_only_and_inclusive_standby_bounds(self):
        self.start.q = self.start.target.copy()
        for flags, expected in (([], {}), (["--preview-pad-mm", "60.5"], dict(preview_pad_mm=60.5)),
                                (["--preview-pad-mm", "60", "--standby-xz-mm", "580", "20"],
                                 dict(preview_pad_mm=60., standby_xz_mm=[580., 20.]))):
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke("--observe", "--headless", "--seconds", "3", *flags), 0)
                self.assertEqual(self.start.observe.call_args.args[-2:], (True, 3.))
                self.assertEqual(self.start.observe.call_args.kwargs, dict(expected, async_pose=True))
        self.start.robot.move.assert_not_called()

    def reject(self, *options):
        with self.subTest(options=options), patch.object(sys, "stderr", new_callable=StringIO):
            with self.assertRaises(SystemExit) as error:
                self.invoke(*options)
            self.assertEqual(error.exception.code, 2)
            self.start.ros.init.assert_not_called()
            self.start.controller.assert_not_called()
            self.start.observe.assert_not_called()

    def test_invalid_mode_rejected_before_ros(self):
        for flags in ((), ("--check",), ("--offline",), ("--check-home",), ("--return-home", "home.csv"),
                      ("--observe", "--depth-only"), ("--move-from-home", "--depth-only"),
                      ("--move-from-home", "--follow-held"), ("--move-from-home", "--block"),
                      ("--move-from-home", "--follow-held", "--block"),
                      ("--move-from-home", "--center-held"), ("--move-from-home", "--center-held", "--smooth")):
            self.reject(*flags, "--preview-pad-mm", "60")

    def test_invalid_dimensions_rejected_before_ros(self):
        self.reject("--move-from-home", "--standby-xz-mm", "230", "340")
        for radius in ("nan", "inf", "-2", "0"):
            self.reject("--move-from-home", "--preview-pad-mm", radius)
        for x, z in (("-1", "300"), ("581", "300"), ("100", "19"), ("nan", "300"), ("100", "inf")):
            self.reject("--move-from-home", "--preview-pad-mm", "60", "--standby-xz-mm", x, z)
