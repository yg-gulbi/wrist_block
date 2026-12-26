"""Stationary reference tests using synthetic readings only, without a ROS graph."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare


class TestPrepare(unittest.TestCase):
    def setUp(self):
        self.flange = np.array([472., 0, 400, 0, 90, 90])
        self.joints = np.array([0., 2, 111, 0, -23, 92])
        self.handeye = np.diag([-1., -1., 1., 1.])
        self.handeye[:3, 3] = [31, 80, -206]
        c, s = np.cos(.02), np.sin(.02)
        self.extrinsics = SimpleNamespace(rotation=[c, s, 0, -s, c, 0, 0, 0, 1],
                                          translation=[.015, 0, 0])

    def build(self, after=None):
        before = (self.flange, self.joints)
        return prepare.build(self.handeye, [10, 20, 30], before, self.extrinsics, after or before)

    def test_column_major_rotation_and_mm_to_m(self):
        result = self.build()
        c, s = np.cos(.02), np.sin(.02)
        np.testing.assert_allclose(result["T_base_depth"],
                                   [[0, 0, 1, .494], [-c, s, 0, .016],
                                    [-s, -c, 0, .48], [0, 0, 0, 1]], atol=1e-12)
        np.testing.assert_allclose(result["T_base_tcp"][:3, 3], [.70, 0, .4], atol=1e-12)
        np.testing.assert_allclose(result["normal"], [[1], [0], [0]], atol=1e-12)
        np.testing.assert_allclose(result["face"], [[.73], [.01], [.42]])
        np.testing.assert_allclose(result["pad_offset"], [[.01], [.02], [.03]])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "reference.yml"
            prepare.write_yaml(path, result)
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            try:
                q = fs.getNode("joint_reference").mat()
                self.assertEqual(q.dtype, np.float64)
                np.testing.assert_allclose(q, np.deg2rad(self.joints)[:, None])
            finally:
                fs.release()

    def test_reject_motion_but_allow_equivalent_euler_angles(self):
        self.build((self.flange + [0, 0, 0, 360, 0, 0], self.joints))
        for after in ((self.flange + [0, 0, 1, 0, 0, 0], self.joints),
                      (self.flange + [0, 0, 0, 0, .1, 0], self.joints),
                      (self.flange, self.joints + [.1, 0, 0, 0, 0, 0])):
            with self.assertRaisesRegex(ValueError, "moved"):
                self.build(after)

    def test_bad_handeye(self):
        correct = self.handeye.copy()
        self.handeye = np.linalg.inv(correct)
        with self.assertRaisesRegex(ValueError, "handeye"):
            self.build()
        self.handeye = correct
        self.handeye[:3, 3] /= 1000
        with self.assertRaisesRegex(ValueError, "handeye"):
            self.build()

    def test_bad_extrinsics(self):
        for translation in ([15, 0, 0], [0, 0, 0], [np.nan, 0, 0]):
            self.extrinsics.translation = translation
            with self.assertRaises(ValueError):
                self.build()

    def test_bad_pose(self):
        self.joints[2] = 160
        with self.assertRaisesRegex(ValueError, "M0609"):
            self.build()
        self.joints[2] = 111
        self.flange[:3] /= 1000
        with self.assertRaisesRegex(ValueError, "M0609"):
            self.build()

    def test_y_profile_validates_side_and_preserves_measured_geometry(self):
        with self.assertRaisesRegex(ValueError, "orientation"):
            prepare.apple_profile(self.build(), "+Y")
        self.flange = np.array([0., 472., 400., 90., 90., 90.])
        measured = self.build()
        with self.assertRaisesRegex(ValueError, "orientation"):
            prepare.apple_profile(measured, "-Y")
        with self.assertRaisesRegex(ValueError, "drag"):
            prepare.apple_profile(measured, "+Y", np.nan)
        settings = prepare.apple_profile(measured, "+Y", .45)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "reference.yml"
            prepare.write_yaml(path, settings)
            f = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            try:
                np.testing.assert_allclose(f.getNode("face").mat(), measured["face"])
                self.assertEqual(f.getNode("thrower_side").string(), "+Y")
                self.assertEqual(f.getNode("object").getNode("drag_per_s").real(), .45)
                self.assertTrue(f.getNode("workspace").getNode("max_travel_m").empty())
                self.assertTrue(f.getNode("tcp_workspace").empty())
            finally:
                f.release()

    def test_tcp_table_mm_conversion(self):
        measured = prepare.tcp_workspace_mm([-150, 480, -650, 710, 20])
        self.assertEqual(measured["z_min_m"], .020)
        self.assertEqual(measured["x_min_m"], -.150)
        self.assertEqual(measured["y_max_m"], .710)
        for bad in ([0, 0, -500, 500, 20], [0, 10, 50, -50, 20], [0, 5, 0, 5, np.nan]):
            with self.assertRaises(ValueError):
                prepare.tcp_workspace_mm(bad)


if __name__ == "__main__":
    unittest.main()
