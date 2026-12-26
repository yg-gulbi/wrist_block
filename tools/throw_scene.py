"""Render 90 Hz depth clips of a person holding or throwing a model apple.

The empty reference background and optical frame match simulate.py. The
camera and pad face base +Y (pos) or -Y (neg). Rotating the scene around Z
and translating it to the resting pad leaves the depth images identical.
The person is a connected depth silhouette, with an open palm behind the
apple. These clips test geometric association, not recognition on real people.

truth.csv records the apple centre in base metres, including hidden samples
in the lost case. Empty fields indicate no apple. The replay input is
background.png, frames.csv and the referenced uint16 millimetre depth PNGs.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import simulate as sim
else:
    import simulate as sim


CASES = ("throw", "hold", "no_person", "no_ball", "lost", "switch_ball", "outside", "carry",
         "drag", "drag_cross")
APPEAR_S, RELEASE_S, FLIGHT_S = 0.10, 0.40, 0.60
CARRY_SPEED = 0.85
RADIUS = 0.040
POS_FACE = np.array([.380, .230, .550])


def project(position):
    """Nominal pixel centre in the original +X camera geometry."""
    depth, left, up = position - sim.CAMERA
    return sim.CX - sim.FX * left / depth, sim.CY - sim.FY * up / depth


def person(image, palm, advance):
    """A standing person, using nominal pixels and axial distances in metres.

    At rest, the face and chest are about 2.2 m away. The outstretched hand
    is 64 mm behind the apple centre. For the carry clip move each part
    forward with the apple and reproject it into the camera.
    """
    shift = palm[0] - 421

    def pixel(u, v, z):
        scale = z / (z - advance)
        return (round(sim.CX + (u + shift - sim.CX) * scale),
                round(sim.CY + (v - sim.CY) * scale))

    def ellipse(u, v, rx, ry, z):
        scale = z / (z - advance)
        axes = round(rx * scale), round(ry * scale)
        cv2.ellipse(image, pixel(u, v, z), axes, 0, 0, 360, round(1000 * (z - advance)), -1)

    def limb(start, end):
        # Interpolate both depth and width from the joint to the extremity.
        for u, v, r, z in np.linspace(start, end, 64):
            cv2.circle(image, pixel(u, v, z), round(r * z / (z - advance)),
                       round(1000 * (z - advance)), -1)

    for sign in (-1, 1):
        hip = (515 + sign * 17, 286, 17, 2.23)
        knee = (515 + sign * 21, 364, 12, 2.22)
        ankle = (515 + sign * 25, 439, 9, 2.24)
        limb(hip, knee)
        limb(knee, ankle)
        ellipse(515 + sign * 28, 448, 15, 7, 2.17)
    limb((515, 150, 10, 2.22), (515, 175, 12, 2.22))
    torso = [(470, 180), (480, 170), (515, 164), (550, 170), (560, 180),
             (546, 255), (549, 287), (537, 299), (493, 299), (481, 287), (484, 255)]
    outline = np.array([pixel(u, v, 2.20) for u, v in torso], dtype=np.int32)
    cv2.fillPoly(image, [outline], round(1000 * (2.20 - advance)))
    ellipse(515, 134, 17, 23, 2.18)
    limb((551, 181, 11, 2.20), (561, 243, 9, 2.19))
    limb((561, 243, 9, 2.19), (556, 298, 7, 2.15))
    ellipse(556, 308, 8, 14, 2.14)
    limb((479, 181, 11, 2.19), (460, 237, 9, 2.08))
    limb((460, 237, 9, 2.08), (430, palm[1], 7, 1.95))
    ellipse(421, palm[1], 12, 14, 1.93)


def apple(image, centre, rng):
    """Render the first intersection of each optical ray with an apple.

    Compared with a sphere, the top is slightly broader, the sides are
    asymmetric and the stem end has a shallow dimple. A bounding sphere
    brackets each ray; search from front to back, then refine the first hit.
    """
    z, left, up = centre - sim.CAMERA
    x, y = -left, -up
    bound = .045
    if z <= bound:
        return

    def bounds(offset, focal, principal, limit):
        uv = [principal + focal * (offset + a) / (z + b)
              for a in (-bound, bound) for b in (-bound, bound)]
        return max(0, int(np.floor(min(uv)))), min(limit, int(np.ceil(max(uv))) + 1)

    u0, u1 = bounds(x, sim.FX, sim.CX, sim.WIDTH)
    v0, v1 = bounds(y, sim.FY, sim.CY, sim.HEIGHT)
    if u1 <= u0 or v1 <= v0:
        return
    tile = image[v0:v1, u0:u1]
    v, u = np.ogrid[v0:v1, u0:u1]
    dx, dy = (u - sim.CX) / sim.FX, (v - sim.CY) / sim.FY
    a = dx**2 + dy**2 + 1
    b = dx*x + dy*y + z
    disc = b*b - a * (x*x + y*y + z*z - bound**2)
    mid, half = b / a, np.sqrt(np.maximum(disc, 0)) / a

    def inside(t):
        px, py, pz = t * dx - x, t * dy - y, t - z
        rx = (.0405 + .0005 * np.sign(px)) * (1 - .05 * py / RADIUS)
        rz = RADIUS * (1 - .025 * py / RADIUS)
        dimple = .0035 * np.exp(-(px**2 + pz**2) / (2 * .007**2))
        height = np.where(py < 0, (py - dimple) / .0415, py / RADIUS)
        return (px / rx)**2 + height**2 + (pz / rz)**2 <= 1

    hit = np.zeros_like(mid, dtype=bool)
    near = mid - half
    step = half / 16
    for i in range(1, 33):
        t = mid - half + i * step
        entering = ~hit & (disc >= 0) & inside(t)
        near[entering] = t[entering]
        hit |= entering
    far, near = near, near - step
    for _ in range(9):
        t = (near + far) / 2
        within = inside(t)
        far, near = np.where(within, t, far), np.where(within, near, t)
    visible = hit & (1000 * far < tile)
    samples = 1000 * far[visible]
    samples += rng.normal(0.0, 0.6 + 0.0005 * samples)
    samples[rng.random(samples.size) < 0.025] = 0
    tile[visible] = np.rint(samples).astype(np.uint16)


def flight_factors(t, drag):
    """Position coefficients for dv/dt = gravity - drag * v."""
    if not drag:
        return t, .5 * t**2
    f = -np.expm1(-drag * t) / drag
    return f, (t - f) / drag


def simulate(output, case="throw", seed=7, side="pos"):
    output.mkdir(parents=True, exist_ok=True)
    wall = sim.background()
    sim.save_depth(output / "background.png", wall)
    rng = np.random.default_rng(seed)
    sign = {"pos": 1, "neg": -1}[side]
    rotation = np.array([[0, -sign, 0], [sign, 0, 0], [0, 0, 1]])
    translation = POS_FACE - rotation @ sim.FACE if side == "pos" else np.zeros(3)
    target = sim.FACE + [0, .280 if case == "outside" else .065, .025]
    held = sim.incoming(target, -FLIGHT_S) + [RADIUS - sim.RADIUS, 0, 0]
    drag = .65 if case in ("drag", "drag_cross") else 0.0
    if case == "drag":
        target = sim.FACE + [0, -.045, .030]
    elif case == "drag_cross":
        # Independent verification throw with a different lateral direction and height.
        target = sim.FACE + [0, .055, -.035]
    # Solve for the launch velocity that brings the near surface to the pad.
    f, g = flight_factors(FLIGHT_S, drag)
    launch = (target + [RADIUS, 0, 0] - held - g * sim.GRAVITY) / f
    thrown = case not in ("hold", "no_ball", "carry")
    contact = RELEASE_S + FLIGHT_S
    truth = {
        "case": case,
        "side": side,
        "shape": "apple",
        "height_m": .080,
        "radius_m": RADIUS,
        "drag_per_s": drag,
        "release_s": RELEASE_S if thrown else None,
        "contact_s": contact if thrown else None,
        "target_m": (rotation @ target + translation).tolist() if thrown else None,
    }
    (output / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")

    with (output / "frames.csv").open("w", newline="") as frames, \
            (output / "truth.csv").open("w", newline="") as positions:
        index = csv.writer(frames, lineterminator="\n")
        path = csv.writer(positions, lineterminator="\n")
        index.writerow(["stamp_s", "file"])
        path.writerow(["stamp_s", "x_m", "y_m", "z_m"])
        for i in range(int((contact - .055) * sim.FPS) + 1):
            t = i / sim.FPS
            elapsed = max(0.0, t - RELEASE_S)
            advance = CARRY_SPEED * elapsed if case == "carry" else 0.0
            image = wall.copy()
            if case != "no_person":
                person(image, project(held), advance)
            xyz = ["", "", ""]
            if case != "no_ball" and t >= APPEAR_S:
                f, g = flight_factors(elapsed, drag)
                centre = held + f * launch + g * sim.GRAVITY if thrown else held - [advance, 0, 0]
                if case == "switch_ball" and i >= 41:
                    # A replacement on a different ballistic path, 354 mm to
                    # the side at the switch, converges on the same pad target.
                    centre[1] += .390 * (1.0 - elapsed / FLIGHT_S)
                if case != "lost" or not 41 <= i <= 44:
                    apple(image, centre, rng)
                xyz = [f"{x:.9f}" for x in rotation @ centre + translation]
            name = f"{i:04d}.png"
            sim.save_depth(output / name, image)
            stamp = f"{t:.9f}"
            index.writerow([stamp, name])
            path.writerow([stamp, *xyz])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--case", choices=CASES, default="throw")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--side", choices=("pos", "neg"), default="pos")
    args = parser.parse_args()
    simulate(args.output_dir, args.case, args.seed, args.side)
