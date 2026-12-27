"""Offline D435i guard checks in mm. The optional CAD environment runs CG-01 to CG-04."""

from collections import Counter
from math import radians, tan
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import cadquery as cq
except ModuleNotFoundError as exc:
    if exc.name != "cadquery":
        raise
    cq = None
else:
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import camera_guard as guard


@unittest.skipIf(cq is None, "requires the optional CadQuery environment")
class TestCameraGuard(unittest.TestCase):
    def test_cg01_profile_and_contact(self):
        self.assertLessEqual(guard.WALL, 3)
        self.assertLessEqual(guard.REACH, 8)
        self.assertGreaterEqual(guard.sphere_clearance(40), 5)
        self.assertIsNone(guard.sphere_clearance(14))

    def test_cg02_exports_and_mount(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            guard.export_guard(out)
            part = cq.importers.importStep(str(out / "d435i_guard.step"))
            self.assertEqual(part.solids().size(), 1)
            solid = part.solids().val()
            self.assertTrue(solid.isValid())
            self.assertGreater(solid.Volume(), 0)
            self.check_stl(out / "d435i_guard.stl", solid.Volume())

        # Front face z=0, the mounting surface touches the back of the housing.
        spaces = {
            "body": cq.Solid.makeBox(90, 25.5, 25.05, (-45, -12.75, -25.05)),
            "USB": cq.Solid.makeBox(53, 20, 13, (-85, -10, -25)),
            "stand": cq.Solid.makeCylinder(12, 32.5, (0, -45, -14.9), (0, 1, 0)),
        }
        for x in (-22.5, 22.5):
            spaces[f"M3 x={x}"] = cq.Solid.makeCylinder(1.75, 10, (x, 0, -30))
        for name, space in spaces.items():
            with self.subTest(space=name):
                self.assertAlmostEqual(solid.intersect(space).Volume(), 0, places=6)

    def check_stl(self, path, reference_volume):
        # Each binary STL triangle stores its normal, three vertices and two attribute bytes.
        raw = path.read_bytes()
        count = int.from_bytes(raw[80:84], "little")
        self.assertEqual(len(raw), 84 + count * 50)
        record = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
        triangles = np.frombuffer(raw, dtype=record, offset=84)["vertices"].astype(float)
        vertices = triangles.reshape(-1, 3)
        np.testing.assert_allclose(vertices.min(axis=0), [-46, -17.3, 0], atol=0.01)
        np.testing.assert_allclose(vertices.max(axis=0), [46, 17.3, 35.85], atol=0.01)
        # A closed oriented mesh has exactly one edge in each direction per shared edge.
        edges = Counter((tuple(p), tuple(q)) for a, b, c in triangles
                        for p, q in ((a, b), (b, c), (c, a)))
        self.assertTrue(all(n == 1 and p != q and edges[q, p] == 1
                            for (p, q), n in edges.items()))
        a, b, c = triangles.transpose(1, 0, 2)
        volume = (a * np.cross(b, c)).sum() / 6
        print(f"CG-02 triangles={count}, STEP={reference_volume:.2f}, STL={volume:.2f} mm^3")
        self.assertAlmostEqual(volume / reference_volume, 1, delta=0.005)

    def test_cg03_optical_paths(self):
        solid = guard.build().val()
        tx, ty = tan(radians(50)), tan(radians(36))
        # Rectified depth and recovered RGB intrinsics from archived 848 × 480 runs.
        for fx, fy, cx, cy in ((432.5911, 432.5911, 426.9908, 236.7703),
                               (606.3441, 605.8796, 433.3687, 245.2141)):
            self.assertLess(max(cx + 0.5, 847.5 - cx) / fx, tx)
            self.assertLess(max(cy + 0.5, 479.5 - cy) / fy, ty)

        def aperture(z):
            return (2 * (7 + (z + 0.5) * tx), 2 * (7 + (z + 0.5) * ty))

        margin = guard.HALF_GAP - aperture(guard.REACH)[1] / 2
        reduced = guard.HALF_GAP - 0.5 - aperture(guard.REACH + 0.5)[1] / 2
        print(f"CG-03 vertical reserve (mm): nominal={margin:.3f}, reduced={reduced:.3f}")
        self.assertGreaterEqual(margin, 1)
        self.assertGreater(reduced, 0)
        for x in (-32.5, -11.5, 17.5, 32.5):
            with self.subTest(optical_axis=x):
                rays = (cq.Workplane("XY", origin=(x, 0, 0)).rect(*aperture(0))
                        .workplane(offset=guard.REACH).rect(*aperture(guard.REACH))
                        .loft(ruled=True).val())
                self.assertAlmostEqual(solid.intersect(rays).Volume(), 0, places=6)
                self.assertGreater(solid.distance(rays), 0)

    def test_cg04_contact_against_solid(self):
        solid = guard.build().val()
        clearance = guard.sphere_clearance(40)
        reduced = guard.sphere_clearance(40, half_gap=guard.HALF_GAP + 0.5,
                                         reach=guard.REACH - 0.5, edge=guard.ROUND + 0.2)
        self.assertLess(0, reduced)
        self.assertLess(reduced, clearance)
        print(f"CG-04 rigid sphere clearance (mm): nominal={clearance:.3f}, reduced={reduced:.3f}")
        for x in (-40, 0, 40):
            for dz in (0.05, -0.05):
                with self.subTest(x=x, dz=dz):
                    ball = cq.Solid.makeSphere(40, (x, 0, 40 + clearance + dz), angleDegrees1=-90)
                    # Default quadrature is inaccurate for these tiny curved caps.
                    overlap = solid.intersect(ball)
                    self.assertEqual(len(overlap.Solids()), 2 if dz < 0 else 0)
                    self.assertEqual(overlap.Volume(tol=1e-6) > 1e-6, dz < 0)


if __name__ == "__main__":
    unittest.main()
