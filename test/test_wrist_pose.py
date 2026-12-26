"""Offline wrist-motion checks using independent synthetic poses."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from wrist_pose import WristCamera


def pose(xyz, yaw):
    tcp = np.eye(4)
    tcp[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    tcp[:3, 3] = xyz
    return tcp


class TestWristCamera(unittest.TestCase):
    def setUp(self):
        self.mount = np.eye(4)
        self.mount[:3, 3] = [.035, .08, -.206]
        self.mount[:3, :3] = Rotation.from_euler("xyz", [22., 6., -4.], degrees=True).as_matrix()
        self.tcp = pose([.3, -.15, .5], 170.)
        self.geometry = dict(T_base_tcp=self.tcp, T_base_color=self.tcp @ self.mount)
        self.camera = WristCamera(self.geometry)

    def test_exposure_interpolates_tcp_before_applying_rotating_mount(self):
        self.camera.add(0., self.tcp)
        self.camera.add(.040, pose([.32, -.11, .48], -170.))
        expected = pose([.305, -.14, .495], 175.) @ self.mount
        np.testing.assert_allclose(self.camera.at(.010), expected, atol=1e-12)

    def test_moving_camera_recovers_stationary_object_without_drift(self):
        def wrist(t):
            return pose([.34+.03*t, .22-.02*t, .55+.01*t], 50*t)

        for t in np.arange(101)*.010:
            self.camera.add(t, wrist(t))
        fixed = np.array([.35, .4, 1.25, 1.])
        # Replay out of order, including earlier exposures after all samples were added.
        for t in np.arange(100)[::-1]*.010+.003:
            optical = np.linalg.solve(wrist(t) @ self.mount, fixed)
            np.testing.assert_allclose(self.camera.at(t) @ optical, fixed, atol=1e-12, rtol=0)

    def test_exact_measurements_are_independent_of_mutation_and_gaps(self):
        expected = self.geometry["T_base_color"].copy()
        with self.assertRaisesRegex(ValueError, "extrapolate"):
            self.camera.at(0.)
        self.camera.add(.1, self.tcp)
        self.geometry["T_base_color"][:] = 0
        self.tcp[:] = 0
        self.camera.at(.1)[:] = 0
        np.testing.assert_allclose(self.camera.at(.1), expected, atol=1e-12)
        self.camera.add(.151, np.eye(4))
        with self.assertRaisesRegex(ValueError, "gap"):
            self.camera.at(.125)
        np.testing.assert_allclose(self.camera.at(.151), self.mount, atol=1e-12)
        for stamp in (.099, .152):
            with self.assertRaisesRegex(ValueError, "extrapolate"):
                self.camera.at(stamp)

    def test_timestamp_order_type_and_exact_gap_limit(self):
        for stamp in (-1., np.nan, np.inf, None, "0", False):
            with self.assertRaises(ValueError):
                self.camera.add(stamp, self.tcp)
            with self.assertRaises(ValueError):
                self.camera.at(stamp)
        self.camera.add(.1, self.tcp)
        for stamp in (.1, .05):
            with self.assertRaisesRegex(ValueError, "increasing"):
                self.camera.add(stamp, self.tcp)
        self.camera.add(.15, self.tcp)
        np.testing.assert_allclose(self.camera.at(.125), self.geometry["T_base_color"], atol=1e-12)
        epoch = 1_798_266_100.1
        self.camera.add(epoch, self.tcp)
        self.camera.add(epoch+.050, self.tcp)
        np.testing.assert_allclose(self.camera.at(epoch+.025), self.geometry["T_base_color"], atol=1e-12)

    def test_reject_bad_reference_or_samples_without_corrupting_history(self):
        with self.assertRaises(ValueError):
            WristCamera({})
        for invalid in (np.eye(3), np.full((4, 4), np.nan), np.diag([1., 1., -1., 1.]),
                        np.diag([1.1, 1., 1., 1.]), np.diag([1., 1., 1., .1])):
            for key in self.geometry:
                with self.assertRaises(ValueError):
                    WristCamera({**self.geometry, key: invalid})
            with self.assertRaises(ValueError):
                self.camera.add(0., invalid)
        self.camera.add(0., self.tcp)
        np.testing.assert_allclose(self.camera.at(0.), self.geometry["T_base_color"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
