"""Offline calibration checks. Synthetic rotations make all results hand-checkable."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import calibrate


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.handeye = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1.0]])
        self.reference = {
            "tcp": [100, -50, 400, 90, 0, 0],
            "cloud_frame": "camera_depth_optical_frame",
            "T_color_cloud": [[0, 0, 1, 4], [0, 1, 0, 5], [-1, 0, 0, 6], [0, 0, 0, 1]],
            "T_base_cloud": [[0, 0, -1, 76], [0, -1, 0, -45], [-1, 0, 0, 436], [0, 0, 0, 1]],
        }
        self.pose = [1000, 200, -300, 90, 90, 180]
        self.offset = [10, 20, 30]

    def test_cli_writes_metric_opencv_matrices(self):
        expected = {
            "T_base_tcp": [[0, 1, 0, 1], [0, 0, 1, .2], [1, 0, 0, -.3], [0, 0, 0, 1]],
            "T_tcp_depth": [[0, -1, 0, .005], [0, 0, 1, .024], [-1, 0, 0, .036], [0, 0, 0, 1]],
            "T_base_depth": [[0, 0, 1, 1.024], [-1, 0, 0, .236], [0, -1, 0, -.295], [0, 0, 0, 1]],
            "face": [[1.02], [.23], [-.29]],
            "normal": [[0], [1], [0]],
            "pad_offset": [[.01], [.02], [.03]],
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            handeye, reference, out = root / "camera.npy", root / "result.json", root / "config.yml"
            np.save(handeye, self.handeye)
            reference.write_text(json.dumps(self.reference), encoding="utf-8")
            cmd = [sys.executable, str(TOOLS / "calibrate.py"), "--handeye", str(handeye),
                   "--reference", str(reference), "--pose", *map(str, self.pose), "--out", str(out)]
            subprocess.run(cmd + ["--pad-offset", *map(str, self.offset)], check=True)
            fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_READ)
            try:
                for key, value in expected.items():
                    matrix = fs.getNode(key).mat()
                    self.assertEqual(matrix.dtype, np.float64)
                    np.testing.assert_allclose(matrix, value, atol=1e-12, err_msg=key)
            finally:
                fs.release()
            subprocess.run(cmd, check=True)
            fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_READ)
            try:
                np.testing.assert_allclose(fs.getNode("face").mat(), [[1], [.2], [-.3]])
            finally:
                fs.release()

            original = out.read_bytes()
            np.save(handeye, np.linalg.inv(self.handeye))
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("reference mismatch", bad.stderr)
            self.assertEqual(out.read_bytes(), original)

    def test_reject_wrong_units_and_orientation(self):
        metres = self.handeye.copy()
        metres[:3, 3] /= 1000
        rotated = self.handeye.copy()
        rotated[:3, :3] = np.eye(3)
        for handeye in (metres, rotated, np.linalg.inv(self.handeye)):
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                calibrate.convert(handeye, self.reference, self.pose, self.offset)

    def test_reject_nonrigid_or_nonfinite_inputs(self):
        for matrix in (np.eye(3), np.diag([-1, 1, 1, 1]), np.diag([1, 1, 1.1, 1]),
                       np.diag([1, 1, 1, 0]), np.full((4, 4), np.nan)):
            with self.assertRaisesRegex(ValueError, "handeye"):
                calibrate.convert(matrix, self.reference, self.pose, self.offset)
        for key, invalid in (("cloud_frame", "camera_color_optical_frame"), ("tcp", [0] * 5),
                             ("T_color_cloud", None), ("T_base_cloud", np.eye(3))):
            with self.assertRaises(ValueError):
                calibrate.convert(self.handeye, {**self.reference, key: invalid}, self.pose, self.offset)
        for pose, offset in (([np.inf] * 6, self.offset), (self.pose, [0, np.nan, 0])):
            with self.assertRaises(ValueError):
                calibrate.convert(self.handeye, self.reference, pose, offset)


if __name__ == "__main__":
    unittest.main()
