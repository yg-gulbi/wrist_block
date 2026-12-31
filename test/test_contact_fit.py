"""Contact from free fall with noisy depth, late hand evidence and invalid motion."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from contact_fit import ContactPredictor, depth_sigma
from follow_demo import geometry
from rgb_flight import GRAVITY


K, SIZE = (909.5, 908.8, 654.1, 367.8), (1280, 720)
CONTACT = np.array([.302, .27, .55])
VELOCITY = np.array([0., -3., -1.2])


class TestContactFit(unittest.TestCase):
    def setUp(self):
        self.scene = geometry()
        self.scene["T_base_tcp"][0, 3] = .30
        self.scene["object"]["drag_per_s"] = 0.
        self.camera = np.asarray(self.scene["T_base_color"], float)
        self.random = np.random.default_rng(3)

    def result(self, p, *, noise=True, depth=True, **changes):
        q = self.camera[:3, :3].T @ (p-self.camera[:3, 3])
        uv = np.array([K[0]*q[0]/q[2]+K[2], K[1]*q[1]/q[2]+K[3]])
        z = q[2]
        if noise:
            uv = uv+self.random.normal(0, 1., 2)
            z = z+self.random.normal(0, depth_sigma(z))
        xyz = None
        if depth:
            ray = np.array([(uv[0]-K[2])/K[0], (uv[1]-K[3])/K[1], 1.])
            xyz = self.camera[:3, :3] @ (ray*z)+self.camera[:3, 3]
        r = 15.
        return dict(dict(track_id=1, state="held", at_hand=True, source="YOLO", xyz=xyz, in_view=True,
                         apple=(uv[0]-r, uv[1]-r, uv[0]+r, uv[1]+r), k=K, image_size=SIZE), **changes)

    def throw(self, gravity=GRAVITY, velocity=VELOCITY, frames=14, change=lambda i: {}, age=60.):
        predictor, fits = ContactPredictor(self.scene), []
        for i in range(frames):
            dt = i/30-.55
            p = CONTACT+velocity*dt+.5*gravity*dt**2
            fits.append(predictor.update(100+i/30, self.result(p, **change(i)), age))
        return fits

    def confirmed(self, fits):
        return [f for f in fits if f["status"] == "confirmed"]

    def test_contact_without_any_release_evidence(self):
        fits = self.confirmed(self.throw())
        self.assertGreaterEqual(len(fits), 3)
        for fit in fits:
            self.assertLess(np.linalg.norm(np.subtract(fit["target"], [.302, .23, .55])), .05)
            self.assertAlmostEqual(fit["target"][1], self.scene["face"].ravel()[1], places=9)
            self.assertLess(abs(fit["contact_s"]-100.55), .02)
            self.assertLessEqual(fit["uncertainty_m"], .025)

    def test_exact_measurements_give_exact_contact(self):
        fit = self.confirmed(self.throw(change=lambda i: dict(noise=False)))[-1]
        np.testing.assert_allclose(fit["target"], [.302, .23, .55], atol=1e-6)
        self.assertAlmostEqual(fit["contact_s"], 100.55, places=6)
        self.assertAlmostEqual(fit["remaining_ms"], 1000*(.55-13/30)-60, places=2)

    def test_depth_bend_corrects_a_range_that_grows_too_fast(self):
        """Depth z+.025*z*z puts the early contact too high. The option takes that back."""
        errors = []
        for bend in (0., .025):
            predictor, fits = ContactPredictor(self.scene, depth_bend=bend), []
            for i in range(9):
                dt = i/30-.55
                r = self.result(CONTACT+VELOCITY*dt+.5*GRAVITY*dt**2, noise=False)
                ray = r["xyz"]-self.camera[:3, 3]
                r["xyz"] = self.camera[:3, 3]+ray*(1+.025*(ray @ self.camera[:3, 2]))
                fits.append(predictor.update(100+i/30, r, 60.))
            errors.append(np.linalg.norm(np.subtract([f for f in fits if f.get("estimate")][-1]["estimate"], [.302, .23, .55])))
        self.assertGreater(errors[0], .02)
        self.assertLess(errors[1], .25*errors[0])

    def test_missing_depth_keeps_the_track(self):
        fits = self.throw(change=lambda i: dict(depth=i % 3 != 1))
        self.assertTrue(self.confirmed(fits))
        self.assertGreater(fits[-1]["contact_views"], fits[-1]["contact_depths"])

    def test_one_wrong_depth_does_not_move_the_contact(self):
        predictor, fits = ContactPredictor(self.scene), []
        for i in range(14):
            dt = i/30-.55
            r = self.result(CONTACT+VELOCITY*dt+.5*GRAVITY*dt**2, noise=False)
            if i == 6:
                r["xyz"] = r["xyz"]+.5*self.camera[:3, 2]
            fits.append(predictor.update(100+i/30, r, 60.))
        self.assertTrue(self.confirmed(fits))
        self.assertLess(np.linalg.norm(np.subtract(fits[-1]["target"], [.302, .23, .55])), .01)

    def test_carried_or_static_apple_is_never_confirmed(self):
        for gravity, velocity in ((0*GRAVITY, VELOCITY), (0*GRAVITY, 0*VELOCITY),
                                  (GRAVITY, np.array([0., -.6, 2.]))):
            with self.subTest(gravity=gravity[2], velocity=velocity[1]):
                for _ in range(20):
                    self.assertFalse(self.confirmed(self.throw(gravity, velocity)))

    def test_unusable_exposures(self):
        clipped = dict(apple=(0., 300., 30., 330.))
        for change in (dict(source="template"), clipped, dict(depth=False), dict(track_id=None)):
            with self.subTest(change=change):
                self.assertFalse(any(f["ballistic"] for f in self.throw(change=lambda i: change)))
        # A new identity must not reuse the previous exposures.
        self.assertFalse(self.confirmed(self.throw(change=lambda i: dict(track_id=i//4))))

    def test_late_result_is_measured_but_not_confirmed(self):
        self.assertEqual({f["status"] for f in self.throw(age=500.)}, {"stale"})


if __name__ == "__main__":
    unittest.main()
