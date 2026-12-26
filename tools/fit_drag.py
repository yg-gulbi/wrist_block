#!/usr/bin/env python3
"""Fit one linear drag coefficient from completed stationary-wrist throws.

Use a separate decisions.csv per throw, with base-frame metres and +Z up.
Each throw has its own initial position and velocity. Only k in dv/dt = g - k*v
is shared. This offline tool reads observations only and never changes settings.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


FLIGHT = {"observing", "confirming", "preview", "tracking", "outside", "late", "outside_tcp", "workspace_unset",
          "uncertain", "non_ballistic", "no_intercept"}
FIELDS = ("stamp_s", "x_m", "y_m", "z_m")


def load_clip(path):
    """Take the first uninterrupted flight after release. Never join two tracks."""
    samples = []
    previous = None
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {*FIELDS, "count", "state"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing decisions.csv fields")
        for row in reader:
            state = row["state"]
            if not samples and state != "held" and (previous is None or state != "observing"):
                previous = None
                continue
            if row["count"] != "1" or (samples and state not in FLIGHT):
                break
            try:
                point = np.array([float(row[key]) for key in FIELDS])
            except (TypeError, ValueError):
                break
            if not np.isfinite(point).all():
                break
            if state != "held":
                dt = point[0] - previous[0]
                if not 0 < dt <= .060 or np.linalg.norm(point[1:] - previous[1:]) > .025 + 12 * dt:
                    break
                samples.append(point)
            previous = point

    if len(samples) < 12 or samples[-1][0] - samples[0][0] < .250:
        raise ValueError(f"{path}: need held followed by at least 12 flight samples over 250 ms")
    data = np.array(samples)
    if np.linalg.norm(data[-1, 1:3] - data[0, 1:3]) < .100:
        raise ValueError(f"{path}: need at least 100 mm horizontal displacement")
    return data[:, 0] - data[0, 0], data[:, 1:]


def squared_error(clip, k):
    """Profile out the six initial conditions by linear least squares at fixed k."""
    t, xyz = clip
    if k < 1e-6:
        # The limit at k = 0 is the gravity-only trajectory.
        f = t * (1 - k * t / 2)
        h = t**2 * (.5 - k * t / 6)
    else:
        f = -np.expm1(-k * t) / k
        h = (t - f) / k
    design = np.column_stack((np.ones_like(t), f))
    corrected = xyz.copy()
    corrected[:, 2] += 9.81 * h
    coefficients = np.linalg.lstsq(design, corrected, rcond=None)[0]
    return np.sum((design @ coefficients - corrected)**2)


def fit(clips):
    """Return candidate k in s^-1 and fitted versus gravity-only 3D RMS in metres."""
    def loss(k):
        return sum(squared_error(clip, k) for clip in clips)

    if not clips:
        raise ValueError("need at least one throw")
    result = minimize_scalar(loss, bounds=(0., 5.), method="bounded", options={"xatol": 1e-8})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("drag fit failed")
    k = min((0., result.x, 5.), key=loss)
    for index, clip in enumerate(clips, 1):
        rms = np.sqrt(squared_error(clip, k) / len(clip[0]))
        if rms > .012:
            raise ValueError(f"throw {index}: 3D RMS {1000*rms:.2f} mm exceeds 12 mm. "
                             "Check tracks and whether the clips share one drag coefficient.")
    n = sum(len(t) for t, _ in clips)
    return k, np.sqrt(loss(k) / n), np.sqrt(loss(0.) / n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", nargs="+", type=Path, help="one decisions.csv per throw")
    args = parser.parse_args()
    try:
        clips = [load_clip(path) for path in args.decisions]
        k, fitted, gravity = fit(clips)
    except (OSError, ValueError, csv.Error, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    print(f"Throws {len(clips)}, samples {sum(len(t) for t, _ in clips)}. "
          f"Candidate drag_per_s = {k:.6f}")
    print(f"3D RMS fitted {1000*fitted:.3f} mm, gravity only {1000*gravity:.3f} mm.")
    print("Validate contact predictions on separate throws. No settings changed.")


if __name__ == "__main__":
    main()
