import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.integrate import solve_ivp

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import fit_drag


def throw(k, side=1):
    # Integrate the differential equation independently of the fitting formula.
    times = np.linspace(0., .48, 29)
    initial = [.1, 2.2 * side, .45, -.25, -3.0 * side, 2.9]
    trajectory = solve_ivp(lambda _, y: np.r_[y[3:], [0., 0., -9.81] - k*y[3:]],
                           (0., times[-1]), initial, t_eval=times, rtol=1e-10, atol=1e-12)
    rows = []
    for i, t in enumerate(times):
        state = "held" if i == 0 else "observing" if i <= 7 else "tracking"
        rows.append([1798076701.59 + t, 1, state, *trajectory.y[:3, i]])
    rows[8][2] = "preview"
    return rows


class TestFitDrag(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "decisions.csv"

    def clip(self, rows):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["stamp_s", "count", "state", "x_m", "y_m", "z_m"])
            writer.writerows(rows)
        return fit_drag.load_clip(self.path)

    def test_shared_coefficient_and_cli(self):
        left, right = throw(.65), throw(.65, -1)
        for row in right[8:]:
            row[2] = "outside" if row[0] < right[-5][0] else "late"
        k, rms, zero = fit_drag.fit([self.clip(left), self.clip(right)])
        self.assertAlmostEqual(k, .65, places=4)
        self.assertLess(rms, 1e-6)
        self.assertGreater(zero, .010)
        result = subprocess.run([sys.executable, str(TOOLS / "fit_drag.py"), str(self.path)],
                                check=True, capture_output=True, text=True)
        self.assertIn("drag_per_s", result.stdout)
        self.assertIn("gravity only", result.stdout)

    def test_limits_and_invalid_tail(self):
        for k in (0., 5.):
            rows = throw(k)
            rows[-2][2] = "track_lost"
            clip = self.clip(rows)
            self.assertEqual(len(clip[0]), len(rows) - 3)
            self.assertAlmostEqual(fit_drag.fit([clip])[0], k, places=4)

    def test_reject_missing_release_or_gap(self):
        for rows in (throw(.4)[:11], throw(.4)[1:]):
            with self.assertRaisesRegex(ValueError, "held"):
                self.clip(rows)
        for column, value in ((0, 0.), (0, 1.9e9), (1, 2), (2, "track_lost"),
                              (3, np.nan), (4, ""), (5, 2.)):
            rows = throw(.4)
            rows[5][column] = value
            with self.assertRaisesRegex(ValueError, "flight"):
                self.clip(rows)

    def test_reject_poor_fit_and_no_motion(self):
        rows = throw(.4)
        for row in rows:
            row[-1] = .45
        with self.assertRaisesRegex(ValueError, "RMS"):
            fit_drag.fit([self.clip(rows)])
        for row in rows:
            row[3:5] = [.1, 2.2]
        with self.assertRaisesRegex(ValueError, "horizontal"):
            self.clip(rows)


if __name__ == "__main__":
    unittest.main()
