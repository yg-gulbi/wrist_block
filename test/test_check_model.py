"""Check the offline comparison with a local, synthetic six-joint URDF."""

from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_model
import check_workspace


class ModelTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.urdf = root / "m0609.urdf"
        self.pose = root / "pose.yml"
        self.path = root / "controller.csv"
        joints = []
        parent = "base_link"
        for i in range(1, 7):
            child = f"link_{i}"
            joints.append(f"""<joint name="joint_{i}" type="revolute">
                <parent link="{parent}"/><child link="{child}"/>
                <origin rpy="0 0 0" xyz="0.05 0 0"/><axis xyz="0 0 1"/>
                <limit lower="-3.14" upper="3.14" velocity="1"/></joint>""")
            parent = child
        self.urdf.write_text('<robot name="m0609">' + "".join(joints) + "</robot>")
        self.arm = check_model.Arm(self.urdf)
        self.q = np.deg2rad([45., 0., 0., 0., 0., 0.])
        self.tcp = self.arm.fk(self.q)

    def write_pose(self, tcp):
        f = cv2.FileStorage(str(self.pose), cv2.FILE_STORAGE_WRITE)
        f.write("joint_reference", self.q[:, None])
        f.write("T_base_tcp", tcp)
        f.write("face", tcp[:3, 3:4])
        f.write("normal", tcp[:3, 2:3])
        f.write("pad_offset", np.zeros((3, 1)))
        f.release()

    def run_cli(self, *paths):
        with redirect_stdout(StringIO()) as out:
            code = check_model.main(["--urdf", str(self.urdf), *map(str, paths)])
        return code, out.getvalue()

    def test_full_pose_matches_workspace_check_including_roll(self):
        for mm, deg, ok in ((.99, .099, True), (1.01, 0., False), (0., .101, False)):
            with self.subTest(mm=mm, deg=deg):
                tcp = self.tcp.copy()
                tcp[:3, 3] += np.array([.6, .8, 0.])*mm/1000
                tcp[:3, :3] = tcp[:3, :3] @ Rotation.from_euler("z", deg, degrees=True).as_matrix()
                self.write_pose(tcp)
                self.assertEqual(self.run_cli(self.pose)[0], 0 if ok else 1)
                if ok:
                    check_workspace.read_geometry(self.pose, self.arm)
                else:
                    with self.assertRaisesRegex(ValueError, "URDF FK mismatch"):
                        check_workspace.read_geometry(self.pose, self.arm)

    def test_controller_degrees_mm_axis_only_and_all_records(self):
        row = np.r_[np.rad2deg(self.q), 1000*self.tcp[:3, 3], self.tcp[:3, 2]]
        tilted = row.copy()
        tilted[9:] = Rotation.from_euler("y", .15, degrees=True).apply(row[9:])
        with self.path.open("w", newline="") as stream:
            csv.writer(stream).writerows([check_model.FIELDS, row, tilted, row])
        delta, angles, _ = check_model.compare(self.arm, self.path)
        np.testing.assert_allclose(delta, 0., atol=1e-10)
        np.testing.assert_allclose(angles, [0., .15, 0.], atol=1e-10)
        self.write_pose(self.tcp)
        code, text = self.run_cli(self.path, self.pose)
        self.assertEqual(code, 1)
        self.assertIn("roll unavailable", text)
        self.assertIn("full rotation", text)

    def test_reject_incomplete_or_invalid_records(self):
        for row in ([], [0.]*12, [np.nan]*12, [0.]*11, [190.]+[0.]*10+[1.]):
            with self.path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(check_model.FIELDS)
                if row:
                    writer.writerow(row)
            with self.assertRaises(ValueError):
                check_model.compare(self.arm, self.path)
        self.write_pose(np.eye(4)*2.)
        with self.assertRaises(ValueError):
            check_model.compare(self.arm, self.pose)


if __name__ == "__main__":
    unittest.main()
