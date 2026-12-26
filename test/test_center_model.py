"""Closed-loop centering on a fixed synthetic apple, with nominal M0609 IK."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from center_follow import CenterFollow
from follow_demo import geometry
from kinematics import Arm
from prepare import RGB_OBSERVATION, rotation_error, tcp_pose


class NominalDriver:
    """Solve in the URDF frame and expose measured poses in a displaced base."""

    def __init__(self, arm, base):
        self.arm = arm
        self.fixture = tcp_pose([1.5, -2.36, -.15, -.47, 0., 0.])
        self.q = np.deg2rad([-18.3, 4.2, 84.9, 90.3, 108.3, .9])
        self.q = self._solve(base)
        self.moves = []
        self.moving = False
        self.stops = 0
        self.now = 1_000_000_000

    def _solve(self, base_tcp):
        ref = np.linalg.solve(self.fixture, base_tcp)
        return self.arm.solve(ref[:3, 3], ref[:3, :3], self.q)

    def fk(self, q):
        return self.fixture @ self.arm.fk(q)

    def ik(self, posx, solution):
        if solution != 1:
            raise AssertionError("changed IK branch")
        return self._solve(tcp_pose(posx))

    def snapshot(self):
        pose = self.fk(self.q)
        angles = Rotation.from_matrix(pose[:3, :3]).as_euler("ZYZ", degrees=True)
        return self.q.copy(), np.r_[pose[:3, 3]*1000., angles], 1

    def latest_joints(self):
        return self.now, self.q.copy()

    def at(self, stamp):
        return self.q.copy()

    def ready(self):
        return self.idle()

    def idle(self):
        return not self.moving

    def move(self, posx, *, block=False):
        if block or self.moving:
            raise AssertionError("unexpected block or overlapping center movement")
        self.moves.append(tcp_pose(posx))
        self.moving = True

    def finish(self):
        self.q = self._solve(self.moves[-1])
        self.moving = False

    def stop(self):
        self.stops += 1
        self.moving = False


class CenterModel(unittest.TestCase):
    @unittest.skipUnless(os.getenv("M0609_URDF"), "set M0609_URDF for nominal M0609 IK")
    def test_off_axis_apple_converges_with_constant_tcp_and_displaced_base(self):
        arm = Arm(os.environ["M0609_URDF"])
        g = geometry()
        base = g["T_base_tcp"]
        mount = np.linalg.solve(base, g["T_base_color"])
        driver = NominalDriver(arm, base)
        g.update(joint_reference=driver.q.copy(), observation=RGB_OBSERVATION.copy())
        c = CenterFollow(g, arm, driver, driver, lambda: driver.now, checker=driver)
        self.addCleanup(c.close)

        apple = np.array([-.103, 2.2, .501])
        w, h = 1280, 720
        k = (910., 910., w/2, h/2)
        residuals = []
        previous = base
        for i in range(160):
            driver.now += 33_333_333
            stamp = driver.now-30_000_000
            # Independently reproject the same base point at every measured
            # pose, including the lever arm from TCP to optical centre.
            camera = driver.fk(driver.q) @ mount
            np.testing.assert_allclose(c.camera(stamp), camera, atol=1e-7)
            p = camera[:3, :3].T @ (apple-camera[:3, 3])
            self.assertGreater(p[2], 0.)
            offset = p[:2]*k[:2]/p[2]
            residuals.append(float(np.linalg.norm(offset)))
            u, v = offset+k[2:]
            r = k[0]*g["object"]["radius_m"]/p[2]
            row = dict(state="held", track_id=2, at_hand=True, pose_checked=True,
                       source="NanoTrack", in_view=True, xyz=apple.tolist(),
                       apple=(u-r, v-r, u+r, v+r, .99), k=k, image_size=(w, h))
            state = c.update(stamp, row, {}, enable=i == 0)
            if c.pending is not None:
                c.pending.result(timeout=2.)
            if driver.moving:
                target = driver.moves[-1]
                np.testing.assert_allclose(target[:3, 3], base[:3, 3], atol=1e-6)
                self.assertLessEqual(rotation_error(target, previous), 1.25+1e-6)
                self.assertLessEqual(rotation_error(target, base), 15.+1e-6)
                model_start = arm.fk(driver.q)
                driver.finish()
                c.started -= .55
                arrived = driver.fk(driver.q)
                np.testing.assert_allclose(arrived, target, atol=1e-7)
                model_delta = arm.fk(driver.q) @ np.linalg.inv(model_start)
                measured_delta = arrived @ np.linalg.inv(previous)
                self.assertLessEqual(rotation_error(model_delta, measured_delta), .1)
                previous = arrived
            elif state["status"] == "centered":
                break
        self.assertEqual(state["status"], "centered")
        self.assertGreater(len(driver.moves), 1)
        self.assertEqual(driver.stops, 0)
        self.assertGreater(residuals[0], 150.)
        self.assertLessEqual(residuals[-1], max(5., min(w, h)*.015))


if __name__ == "__main__":
    unittest.main()
