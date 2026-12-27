"""B4. Offline comparison using only earlier observations for standby estimates."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_rgb_flight import geometry, observation
from test_rgb_replay import HEADER
from calibrate import write_yaml
from prepare import RGB_OBSERVATION
from tcp_standby import BLOCK, compare


class TestStandby(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def record(self, stamp, x, frames=10, held=6, flat=False):
        run = self.root / str(stamp)
        folder = run if flat else run / "data"
        folder.mkdir(parents=True)
        pose = geometry()
        pose["observation"] = RGB_OBSERVATION
        for key in ("face", "normal"):
            pose[key] = pose[key][:, None]
        write_yaml(run / "pose.yml", pose)
        with (folder / "decisions.csv").open("w", newline="") as stream:
            stream.write(HEADER.rstrip() + ",pose_checked,prediction_status,target_x_m\n")
            writer = csv.writer(stream)
            for i in range(-held, frames):
                xyz = [.383, 1.2, .55] if i < 0 else observation(i/30, target=(x, .23, .55))["xyz"]
                writer.writerow([stamp+i/30, "held" if i < 0 else "flight", *xyz, 5,
                                 int(i < 0), 1, "NanoTrack", 1, 50, 1, "confirmed", 999])
        return run

    def test_causal_history_fixed_y_and_live_limits(self):
        a, b = self.record(10, .386), self.record(12, .399, flat=True)
        current, held, past, later, _, prior = list(compare([a, b]))
        self.assertEqual(current["first_row"], 15)
        self.assertAlmostEqual(current["distance_mm"], 6.)
        self.assertAlmostEqual(held["distance_mm"], 3.)
        self.assertAlmostEqual(held["need_ms"], 100 + 1000*BLOCK.move_time(.003))
        self.assertAlmostEqual(current["left_ms"], 1000*(.45-7/30)-50)
        self.assertAlmostEqual(current["reach_mm"], 1000*BLOCK.reachable(.45-7/30-.05))
        self.assertLess(held["margin_ms"], 0.)
        self.assertFalse(past["available"])
        self.assertEqual(prior["prior_n"], 1)
        self.assertAlmostEqual(prior["distance_mm"], 13.)
        self.assertFalse(later["within_step"])
        self.assertEqual(list(compare([a])), [current, held, past])
        with self.assertRaisesRegex(ValueError, "chronological"):
            list(compare([b, a]))

    def test_no_invented_confirmations_or_standby(self):
        rows = list(compare([self.record(10, .38, frames=7),
                             self.record(13, .50, held=5)]))
        self.assertIsNone(rows[0]["first_row"])
        self.assertNotIn("distance_mm", rows[0])
        self.assertFalse(rows[3]["local"])
        self.assertFalse(rows[4]["available"])
        self.assertFalse(rows[5]["available"])

    def test_prior_expected_contact_has_not_occurred_at_new_track_start(self):
        a = self.record(10, .382, frames=8)
        b = self.record(10.35, .381, held=0)
        self.assertEqual(list(compare([a, b]))[-1]["prior_n"], 0)
