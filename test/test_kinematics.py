"""Set M0609_URDF to the vendor m0609.urdf if the ROS package is not sourced."""

import csv
from dataclasses import replace
import os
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
import check_workspace as workspace
import kinematics


def demo():
    time = np.arange(38) * 0.01
    u = time / time[-1]
    s = u**3 * (10 - 15*u + 6*u**2)
    positions = [.70, 0, .4] + s[:, None] * [0, .065, .025]
    return np.column_stack((time, positions))


class TestWorkspace(unittest.TestCase):
    def test_axes_and_sampling(self):
        u, v = workspace.axes([1., 0., 0.])
        np.testing.assert_allclose([u, v], [[0, 1, 0], [0, 0, 1]])
        u, v = workspace.axes([0., 0., 1.])
        np.testing.assert_allclose([u, v], [[0, 1, 0], [-1, 0, 0]])
        grid = np.array(list(workspace.points(.110, .020)))
        distances = np.linalg.norm(grid, axis=1)
        self.assertEqual(np.count_nonzero(distances == 0), 1)
        self.assertLessEqual(distances.max(), .110 + 1e-10)
        self.assertEqual(np.count_nonzero(np.isclose(distances, .110)), 36)
        for step in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                list(workspace.points(.110, step))

    def test_limits(self):
        for entry in ("extra: 1", "reserve_s: 0.", "max_travel_m: -0.1", "max_speed_mps: bad"):
            data = "%YAML:1.0\n---\nworkspace:\n  " + entry + "\n"
            storage = cv2.FileStorage(data, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            with self.assertRaisesRegex(ValueError, "workspace"):
                workspace.read_limits(storage.getNode("workspace"))
            storage.release()
        limits = workspace.Limits()
        self.assertAlmostEqual(limits.move_time(.110) + limits.reserve_s, .51510335654)

    def test_table_edges_and_time(self):
        table = workspace.Table(-.3, .3, -.7, .7, .02)
        for point in ((-.3, -.7, .02), (.3, .7, .02), (0., 0., 3.)):
            self.assertTrue(table.contains(point))
        for point in ((-.301, 0., .1), (0., .701, .1), (0., 0., .01999)):
            self.assertFalse(table.contains(point))
        motion = workspace.Limits(max_travel_m=None)
        self.assertEqual(motion.reachable(.05), 0.)
        for t in (.1, .3, .5, .8):
            self.assertAlmostEqual(motion.move_time(motion.reachable(t)) + motion.reserve_s, t)
        self.assertGreater(motion.reachable(.5), .100)
        self.assertGreater(motion.reachable(.6), .110)
        self.assertEqual(workspace.Limits().reachable(.6), .110)

    def test_invalid_table_settings(self):
        base = "x_min_m: -1, x_max_m: 1, y_min_m: -1, y_max_m: 1, z_min_m: 0.02"
        for entry in (base + ", z_max_m: 10", base.split(", z_min_m")[0],
                      base.replace("0.02", ".Nan"), base.replace("0.02", "bad"),
                      base.replace("x_min_m: -1", "x_min_m: 1"),
                      base.replace("y_max_m: 1", "y_max_m: -2")):
            text = "%YAML:1.0\n---\ntcp_workspace: {" + entry + "}\n"
            storage = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            with self.assertRaisesRegex(ValueError, "tcp_workspace"):
                workspace.read_table(storage.getNode("tcp_workspace"))
            storage.release()
        text = "%YAML:1.0\n---\nworkspace: {max_travel_m: 0.1}\n"
        storage = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            workspace.read_limits(storage.getNode("workspace"), workspace.Table(-1, 1, -1, 1, .02))
        storage.release()


class TestKinematics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "M0609_URDF" in os.environ:
            cls.urdf = Path(os.environ["M0609_URDF"]).expanduser()
        else:
            try:
                from ament_index_python.packages import get_package_share_directory
                cls.urdf = Path(get_package_share_directory("dsr_description2")) / "urdf/m0609.urdf"
            except (ImportError, LookupError) as error:
                raise unittest.SkipTest("Set M0609_URDF or source dsr_description2") from error

    def setUp(self):
        self.arm = kinematics.Arm(self.urdf)

    def test_demo_quintic_cli(self):
        plan = demo()
        with TemporaryDirectory() as directory:
            src, out = Path(directory) / "plan.csv", Path(directory) / "joint_preview.csv"
            np.savetxt(src, plan, delimiter=",", header="stamp_s,x_m,y_m,z_m", comments="")
            subprocess.run([sys.executable, str(TOOLS / "kinematics.py"), "--urdf", str(self.urdf),
                            "--plan", str(src), "--out", str(out)], check=True)
            result = np.loadtxt(out, delimiter=",", skiprows=1)
        q = np.deg2rad(result[:, 1:])
        np.testing.assert_allclose(result[:, 0], plan[:, 0], atol=1e-12)
        self.assertTrue(((self.arm.lower <= q) & (q <= self.arm.upper)).all())
        rates = np.diff(q, axis=0) / np.diff(result[:, 0])[:, None]
        self.assertTrue((np.abs(rates) <= self.arm.velocity).all())
        for angles, sample in zip(q, plan):
            pose = self.arm.fk(angles)
            np.testing.assert_allclose(pose[:3, 3], sample[1:], atol=1e-7, rtol=0)
            np.testing.assert_allclose(pose[:3, :3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-7)

    def test_velocity_limit(self):
        fast = demo()[[0, -1]]
        fast[1, 0] = .01
        with self.assertRaisesRegex(ValueError, "exceeds URDF velocity"):
            self.arm.preview(fast)

    def test_y_demos(self):
        for sign, name in ((1, "demo_y"), (-1, "demo_neg_y")):
            plan = demo()
            turn = np.array([[0, -sign, 0], [sign, 0, 0], [0, 0, 1]])
            plan[:, 1:] = plan[:, 1:] @ turn.T
            if sign == 1:
                plan[:, 1:] += [.38, -.47, .15]
            q, _ = self.arm.preview(plan)
            geometry = workspace.read_geometry(TOOLS.parent / "config" / (name + ".yml"), self.arm)
            np.testing.assert_allclose(geometry.joints, q[0])
            pose = self.arm.fk(q[-1])
            np.testing.assert_allclose(pose[:3, 3], plan[-1, 1:], atol=1e-7, rtol=0)
            np.testing.assert_allclose(pose[:3, :3], turn @ kinematics.DEMO_ROTATION, atol=1e-7)
            plan[-1, 2] += .01
            with self.assertRaisesRegex(ValueError, "plane"):
                self.arm.preview(plan, geometry)
            plan[-1, 2] -= .01
            plan[-1, 1] = geometry.table.x_max_m + .01
            with self.assertRaisesRegex(ValueError, "tcp_workspace"):
                self.arm.preview(plan, geometry)

    def test_table_replaces_radius(self):
        geometry = workspace.read_geometry(TOOLS.parent / "config/demo_y.yml", self.arm)
        self.assertIsNone(geometry.limits.max_travel_m)
        t = np.arange(66) * .01
        u = np.minimum(t / .58, 1.)
        offsets = (u**3 * (10 - 15*u + 6*u**2))[:, None] * [-.12, 0, 0]
        plan = np.column_stack((t, geometry.face + offsets))
        self.arm.preview(plan, geometry)
        with self.assertRaisesRegex(ValueError, "insufficient time"):
            self.arm.preview(plan[:52], geometry)
        old = workspace.read_geometry(TOOLS.parent / "config/demo.yml", self.arm)
        plan[:, 1:] = old.face + offsets[:, [1, 0, 2]]
        with self.assertRaisesRegex(ValueError, "travel radius"):
            self.arm.preview(plan, old)

    def test_measured_tcp_and_pad_differ(self):
        # A 0.5 mm difference between measured TCP and FK matters at the lower Y edge.
        tcp = np.eye(4)
        tcp[:3, :3] = kinematics.DEMO_ROTATION
        tcp[:3, 3] = [.70, .0005, .4]
        offset = np.array([[.04], [0], [0]])
        face = tcp[:3, 3:4] + tcp[:3, :3] @ offset
        joints = self.arm.demo_joints(tcp[:3, 2])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pose.yml"
            calibrate.write_yaml(path, {"T_base_tcp": tcp, "joint_reference": joints[:, None],
                                        "pad_offset": offset, "face": face, "normal": tcp[:3, 2:3]})
            with path.open("a") as f:
                f.write("tcp_workspace: {x_min_m: 0.70, x_max_m: 0.71, y_min_m: 0.0005, "
                        "y_max_m: 0.0105, z_min_m: 0.4}\n")
            geometry = workspace.read_geometry(path, self.arm)
            self.assertFalse(geometry.table.contains(geometry.face))
            t = np.arange(27) * .01
            plan = np.column_stack((t, geometry.face + np.minimum(t/.20, 1.)[:, None] * [0,.01,0]))
            self.arm.preview(plan, geometry)
            plan[10, 2] += .006
            with self.assertRaisesRegex(ValueError, "outside tcp_workspace at sample 10"):
                self.arm.preview(plan, geometry)
            rows = list(workspace.scan(self.arm, geometry, .02, .155))
            self.assertEqual(len(rows), 5)
            self.assertEqual(sum(row[-1] == "outside_tcp" for row in rows), 2)
            for row in rows:
                np.testing.assert_allclose(np.subtract(row[2:5], row[5:8]), [0., .04, 0.])
                self.assertEqual(row[-3], geometry.table.contains(row[5:8]))
            self.assertEqual(list(workspace.scan(self.arm, geometry, .02, .05))[0][-1], "late")
            path.write_text(path.read_text().replace("z_min_m: 0.4", "z_min_m: 0.401"))
            with self.assertRaisesRegex(ValueError, "resting TCP"):
                workspace.read_geometry(path, self.arm)
            path.write_text(path.read_text().split("tcp_workspace:")[0] + 'thrower_side: "+Y"\n')
            with self.assertRaisesRegex(ValueError, "requires tcp_workspace"):
                workspace.read_geometry(path, self.arm)

    def test_position_limit(self):
        self.arm.upper[2] = np.deg2rad(90)
        with self.assertRaisesRegex(ValueError, "joint limits"):
            self.arm.preview(demo())

    def test_invalid_plan(self):
        for col, value in ((0, 0), (0, .02), (1, .56), (3, np.nan), (2, 2.0)):
            plan = demo()
            plan[1, col] = value
            with self.assertRaises(ValueError):
                self.arm.preview(plan)

    def test_workspace_cli(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "demo.yml"
            out = Path(directory) / "grid.csv"
            calibrate.write_yaml(config, {"face": np.array([[.7], [0], [.4]]),
                                          "normal": np.array([[1.], [0], [0]])})
            with config.open("a") as f:
                f.write("workspace:\n   max_travel_m: 0.010\n   reserve_s: 0.060\n")
            subprocess.run([sys.executable, str(TOOLS / "check_workspace.py"),
                            "--urdf", str(self.urdf), "--geometry", str(config),
                            "--out", str(out)], check=True)
            with out.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertEqual(row["pass"], "True", row["reason"])
            self.assertAlmostEqual(float(row["x_m"]), .7)
            self.assertAlmostEqual(float(row["y_m"]) * 1000, float(row["u_mm"]))
            self.assertAlmostEqual((float(row["z_m"]) - .4) * 1000, float(row["v_mm"]))
            self.assertAlmostEqual(float(row["required_s"]), float(row["move_s"]) + .060)

    def test_workspace_prepared_pose(self):
        joints = kinematics.SEED + [.2, .1, -.1, .2, -.2, .1]
        tcp = self.arm.fk(joints)
        offset = np.array([[.02], [-.01], [.03]])
        face = tcp[:3, 3:4] + tcp[:3, :3] @ offset
        data = {"T_base_tcp": tcp, "joint_reference": joints[:, None], "pad_offset": offset,
                "face": face, "normal": tcp[:3, 2:3]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pose.yml"
            calibrate.write_yaml(path, data)
            geometry = workspace.read_geometry(path, self.arm)
            np.testing.assert_allclose(geometry.joints, joints)
            plan = demo()
            plan[:, 0] += 1798076701.59
            plan[:, 1:] = face[:, 0] + (plan[:, 2:] - [0, .4]) @ tcp[:3, :2].T
            source, result = Path(directory) / "plan.csv", Path(directory) / "joints.csv"
            np.savetxt(source, plan, delimiter=",", header="stamp_s,x_m,y_m,z_m", comments="")
            subprocess.run([sys.executable, str(TOOLS / "check_workspace.py"),
                            "--urdf", str(self.urdf), "--geometry", str(path),
                            "--plan", str(source), "--out", str(result)], check=True)
            samples = np.loadtxt(result, delimiter=",", skiprows=1)
            np.testing.assert_array_equal(samples[:, 0], plan[:, 0])
            final = self.arm.fk(np.deg2rad(samples[-1, 1:]))
            np.testing.assert_allclose(final[:3, 3] + final[:3, :3] @ offset[:, 0],
                                       plan[-1, 1:], atol=1e-7, rtol=0)
            geometry = replace(geometry, limits=workspace.Limits(.01))
            rows = list(workspace.scan(self.arm, geometry, .02))
            self.assertTrue(all(row[-2] for row in rows))
            for row in rows:
                self.assertAlmostEqual((row[2:5] - face[:, 0]) @ tcp[:3, 2], 0)
            self.arm.velocity *= .001
            rows = list(workspace.scan(self.arm, geometry, .02))
            self.assertEqual(sum(row[-2] for row in rows), 1)
            self.assertIn("velocity", rows[-1][-1])
            data["joint_reference"][0] += .1
            calibrate.write_yaml(path, data)
            with self.assertRaisesRegex(ValueError, "FK mismatch"):
                workspace.read_geometry(path, self.arm)


if __name__ == "__main__":
    unittest.main()
