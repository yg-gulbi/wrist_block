"""TCP-03. Recompute fixed-Y TCP motion from saved RGB measurements."""

import csv
from io import StringIO
from math import sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_rgb_flight import geometry, observation
from test_rgb_replay import HEADER
from calibrate import write_yaml
from prepare import RGB_OBSERVATION
import rgb_replay
from tcp_preview import TCP_FIELDS


class TestTCPReplay(unittest.TestCase):
    def setUp(self):
        self.run_dir = Path(self.enterContext(TemporaryDirectory()))
        self.log = self.run_dir / "data/decisions.csv"
        self.log.parent.mkdir()
        pose = geometry()
        pose["observation"] = RGB_OBSERVATION
        # The old virtual surface is offset and tilted relative to the measured TCP.
        pose["face"] = pose["face"] + [.01, .02, .01]
        pose["normal"] = pose["normal"].copy()
        pose["normal"][:] = [.1, sqrt(.99), 0.]
        for key in ("face", "normal"):
            pose[key] = pose[key][:, None]
        write_yaml(self.run_dir / "pose.yml", pose)
        with self.log.open("w", newline="") as stream:
            stream.write(HEADER)
            writer = csv.writer(stream)
            for i in range(11):
                t = i/30
                row = observation(t, target=(.386, .23, .55))
                writer.writerow([10+t, row["state"], *row["xyz"], 3, 0, 1, row["source"], 1, 50])

    def add_columns(self, names, values):
        lines = self.log.read_text().splitlines()
        self.log.write_text(lines[0] + "," + names + "\n" +
                            "".join(line + "," + values + "\n" for line in lines[1:]))

    def test_fixed_y_and_contact_ignore_recorded_pad_and_standby(self):
        self.add_columns("preview_pad_mm,standby_x_mm,standby_z_mm", "60,270,350")
        original = self.log.read_bytes()
        old = rgb_replay.replay(self.run_dir)
        self.assertFalse(old["preview_tcp"])
        self.assertEqual(old["preview_pad_mm"], 60.)
        self.assertEqual(old["standby_xz_mm"], [270., 350.])
        output = self.run_dir / "tcp.csv"
        summary = rgb_replay.replay(self.run_dir, output, preview_tcp=True)
        self.assertIsNone(summary["preview_pad_mm"])
        self.assertIsNone(summary["standby_xz_mm"])
        with output.open() as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, [*rgb_replay.OUTPUT, *TCP_FIELDS])
            frames = list(reader)
        self.assertTrue(all(float(r["sim_Y_m"]) == .23 for r in frames))
        goals = [float(r["sim_goal_Y_m"]) for r in frames if r["sim_goal_Y_m"]]
        self.assertTrue(goals)
        self.assertEqual(set(goals), {.23})
        self.assertGreater(summary["early_frames"], 0)
        event, = summary["confirmations"]
        self.assertEqual(event["early"]["samples"], 4)
        self.assertTrue(event["trace"])
        for got, expected in zip(event["goal_mm"], (386., 230., 550.), strict=True):
            self.assertAlmostEqual(got, expected)
        self.assertAlmostEqual(float(frames[event["line"]-2]["contact_s"]), 10.45)
        self.assertEqual(self.log.read_bytes(), original)

    def test_explicit_pad_and_standby_options_conflict_with_tcp(self):
        for options in (dict(preview_pad_mm=60.), dict(standby_xz_mm=[270., 350.])):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "--preview-tcp"):
                rgb_replay.replay(self.run_dir, preview_tcp=True, **options)

    def test_cli_recomputes_saved_goals_and_allows_explicit_disable(self):
        def invoke(name, *options):
            output = self.run_dir / name
            args = ["rgb_replay.py", str(self.run_dir), "--out", str(output), *options]
            with patch.object(sys, "argv", args), patch.object(sys, "stdout", new_callable=StringIO) as text:
                rgb_replay.main()
            return output.read_bytes(), text.getvalue()

        baseline, _ = invoke("baseline.csv")
        expected, text = invoke("enabled.csv", "--preview-tcp")
        for label in ("SIM TCP only", "SIM first confirmation", "path refinements", "TCP simulation only"):
            self.assertIn(label, text)
        self.assertNotIn("Pad simulation", text)
        self.add_columns("tcp_only,tcp_refined,early_x_m,sim_goal_Y_m", "1,1,999,999")
        self.assertEqual(invoke("restored.csv")[0], expected)
        disabled, text = invoke("disabled.csv", "--no-preview-tcp")
        self.assertEqual(disabled, baseline)
        self.assertNotIn("SIM TCP only", text)
