"""Generate a repeatable, stationary wrist-camera sequence for offline replay.

The 90 Hz PNGs store optical Z in millimetres (uint16, zero for a hole).
Each foreground pixel comes from the nearer ray/sphere intersection. Range
noise and holes are synthetic. The rendering omits blur, air drag, stereo
matching errors and any motion of the arm, so it cannot validate hardware
latency or the physical outcome of a strike.

Coordinates in truth.csv are the primary ball centre in the robot base frame,
in metres, including when hidden in the miss case. Empty images have blank
coordinates. truth.json gives the extrapolated point on the infinite face
plane at first tangency. It may be outside the 60 mm radius pad. For two
balls it refers to the first one. Empty, stationary and receding cases have
no contact. The release case includes a stationary lead-in and records the
instant of release on the same clock as the exposures.
Replay should consume only background.png, frames.csv and the listed PNGs.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


CASES = ("center", "offset", "outside", "miss", "late", "empty", "recede", "ambiguous",
         "release", "still", "carry", "distant")
WIDTH, HEIGHT, FPS = 848, 480, 90
FX, FY, CX, CY = 430.0, 430.0, 423.5, 239.5
CAMERA = np.array([0.494, 0.016, 0.480])
FACE = np.array([0.700, 0.0, 0.400])
RADIUS = 0.030
GRAVITY = np.array([0.0, 0.0, -9.81])
FINAL_VELOCITY = np.array([-2.7, 0.065, -3.0])


def background():
    """A distant wall and the stationary edge of a wrist attachment."""
    depth = np.full((HEIGHT, WIDTH), 3000, np.uint16)
    wrist = np.array([[0, 365], [115, 391], [182, 479], [0, 479]], np.int32)
    cv2.fillConvexPoly(depth, wrist, 220)
    return depth


def sphere(depth, position, rng):
    """Render visible surface depths with a pinhole camera and Z-buffer."""
    # Base +X is forward, +Y left and +Z up. Optical axes are right/down/forward.
    forward, left, up = position - CAMERA
    x, y, z = -left, -up, forward
    if z <= RADIUS:
        return
    # Bound the projection of the sphere by the projection of its box.
    def bounds(offset, focal, centre, size):
        pixels = [centre + focal * (offset + a) / (z + b)
                  for a in (-RADIUS, RADIUS) for b in (-RADIUS, RADIUS)]
        return max(0, int(np.floor(min(pixels)))), min(size, int(np.ceil(max(pixels))) + 1)

    u0, u1 = bounds(x, FX, CX, WIDTH)
    v0, v1 = bounds(y, FY, CY, HEIGHT)
    if u1 <= u0 or v1 <= v0:
        return
    tile = depth[v0:v1, u0:u1]
    v, u = np.ogrid[v0:v1, u0:u1]
    dx, dy = (u - CX) / FX, (v - CY) / FY
    # A pixel ray is t * (dx, dy, 1), so its parameter t is the optical Z.
    a = dx * dx + dy * dy + 1.0
    b = dx * x + dy * y + z
    disc = b * b - a * (x * x + y * y + z * z - RADIUS * RADIUS)
    hit = disc >= 0.0
    near_mm = 1000.0 * (b - np.sqrt(np.maximum(disc, 0))) / a
    visible = hit & (near_mm < tile)
    samples = near_mm[visible]
    samples += rng.normal(0.0, 0.6 + 0.0005 * samples)
    samples[rng.random(samples.size) < 0.025] = 0
    tile[visible] = np.rint(samples).astype(np.uint16)


def incoming(target, dt, velocity=FINAL_VELOCITY, acceleration=GRAVITY):
    """Use time relative to contact, negative during the approach."""
    return target + [RADIUS, 0, 0] + velocity * dt + 0.5 * acceleration * dt**2


def save_depth(path, depth):
    if not cv2.imwrite(str(path), depth, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Could not write {path}")


def simulate(output, case, seed):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    wall = background()
    save_depth(output / "background.png", wall)
    hold = 0.30 if case == "release" else 0.0
    flight = 0.19 if case == "late" else 0.60
    velocity, acceleration = FINAL_VELOCITY, GRAVITY
    if case == "carry":
        # The hand supports the ball throughout its straight approach.
        velocity, acceleration = np.array([-1.2, 0., 0.]), np.zeros(3)
    elif case == "distant":
        flight = 0.80
        velocity = np.array([-3.2, 0.065, -4.0])
    target = FACE.copy()
    if case in ("offset", "release", "still"):
        target += [0, 0.065, 0.025]
    elif case == "outside":
        target += [0, 0.280, 0]
    reaches_plane = case not in ("empty", "recede", "still")
    contact = round(hold + flight, 9)
    truth = {
        "case": case,
        "contact_s": contact if reaches_plane else None,
        "target_m": target.tolist() if reaches_plane else None,
    }
    if case == "release":
        truth["release_s"] = hold
    (output / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    with (output / "frames.csv").open("w", newline="") as frames, \
            (output / "truth.csv").open("w", newline="") as positions:
        index = csv.writer(frames, lineterminator="\n")
        path = csv.writer(positions, lineterminator="\n")
        index.writerow(["stamp_s", "file"])
        path.writerow(["stamp_s", "x_m", "y_m", "z_m"])
        # End the distant clip while the sphere is still >1.8 m from the pad.
        # Other approaches stop just before the depth camera's near limit.
        end = 0.22 if case == "distant" else contact - 0.055
        for i in range(int(end * FPS) + 1):
            t = i / FPS
            stamp = f"{t:.9f}"
            image = wall.copy()
            elapsed = 0.0 if case == "still" else max(0.0, t - hold)
            centre = incoming(target, elapsed - flight, velocity, acceleration)
            if case == "recede":
                centre = np.array([1.10 + 2.7 * t, 0.04, 0.4 + 2.65 * t]) + 0.5 * GRAVITY * t**2
            if case != "empty" and (case != "miss" or i < 3):
                sphere(image, centre, rng)
            if case == "ambiguous":
                sphere(image, incoming(target + [0, -0.20, 0], t - flight), rng)
            name = f"{i:04d}.png"
            save_depth(output / name, image)
            index.writerow([stamp, name])
            xyz = ["", "", ""] if case == "empty" else [f"{x:.9f}" for x in centre]
            path.writerow([stamp, *xyz])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--case", choices=CASES, default="center")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    simulate(args.output_dir, args.case, args.seed)
