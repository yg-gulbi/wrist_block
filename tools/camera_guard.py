"""Generate the D435i open-front fit prototype in mm with CadQuery 2.6.1."""

import argparse
import math
from pathlib import Path

import cadquery as cq


# Looking at the camera, +Y is up and +Z points out of the front face.
DEPTH = 25.05
WALL = 2.8
HALF_GAP = 14.5
REACH = 8.0
ROUND = 0.6
PITCH = 45.0
BORE = 3.5


def sphere_clearance(radius, half_gap=HALF_GAP, reach=REACH, edge=ROUND):
    """Gap at first centered rigid-sphere contact with the two rounded rails."""
    if radius <= half_gap:
        return None
    return reach - (radius + edge) + math.sqrt((radius + edge)**2 - (half_gap + edge)**2)


def build():
    """One piece with two swept-back arms on each rail and a rear screw bridge."""
    back = -DEPTH - WALL
    height = HALF_GAP + WALL
    # A wide opening under the camera leaves room for the bottom mount.
    # The arms run outwards to uncover the middle of the ventilation slots.
    side = [(46, REACH), (46, -2), (38, -2), (38, -17),
            (28, -24), (28, back), (17, back), (17, -24),
            (27, -17), (27, -11), (17, -2)]
    outline = side + [(-x, z) for x, z in reversed(side)]
    top = (cq.Workplane("XZ", origin=(0, height, 0))
           .polyline(outline).close().extrude(WALL))
    top = top.edges("|Y").filter(lambda e: e.Center().z > back + 0.01).fillet(1.8)
    part = top.union(top.mirror("XZ"))

    rear = cq.Workplane("XY", origin=(0, 0, back))
    for x in (-PITCH / 2, PITCH / 2):
        part = part.union(rear.center(x, 0).rect(11, 2 * height).extrude(WALL))
    part = part.union(rear.rect(PITCH, 8).extrude(WALL))
    # Round the four bends, the roots of the crossbar and exposed edges
    # before boring the holes so the screw seating faces stay flat.
    part = part.edges("|X").filter(lambda e: abs(e.Center().z - back) < 0.01
                                  and abs(e.Center().y) > HALF_GAP).fillet(2.4)
    part = part.edges("|X").filter(lambda e: abs(e.Center().z + DEPTH) < 0.01
                                  and abs(abs(e.Center().y) - HALF_GAP) < 0.01).fillet(1.2)
    part = part.edges("|Z").filter(lambda e: abs(abs(e.Center().y) - 4) < 0.01).fillet(2)
    part = part.edges().fillet(ROUND)
    bores = rear.pushPoints([(-PITCH / 2, 0), (PITCH / 2, 0)]).circle(BORE / 2).extrude(WALL)
    return part.cut(bores)


def export_guard(output_dir: Path):
    part = build().val()
    if not part.isValid() or len(part.Solids()) != 1:
        raise ValueError("Invalid guard solid")
    output_dir.mkdir(parents=True, exist_ok=True)
    part.exportStep(str(output_dir / "d435i_guard.step"))
    print_part = part.translate((0, 0, DEPTH + WALL))
    if not print_part.exportStl(str(output_dir / "d435i_guard.stl"), relative=False,
                                tolerance=0.01, angularTolerance=0.12):
        raise OSError("Could not export STL")
    print(f"CadQuery {cq.__version__}, fit prototype, mm, output={output_dir}")
    print(f"wall={WALL}, opening={2 * HALF_GAP}, reach={REACH}, volume={part.Volume():.1f} mm^3")
    print(f"Rigid sphere D80 frontal clearance={sphere_clearance(40):.3f} mm")
    print("Mount, full field of view and impact response require physical testing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    export_guard(parser.parse_args().output_dir)
