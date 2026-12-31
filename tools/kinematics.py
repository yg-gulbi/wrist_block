#!/usr/bin/env python3
"""Offline M0609 forward kinematics and fixed-orientation trajectory checks.

For this file's demo CLI the pad centre is GripperDA_v1, 228 mm along
link_6 +Z. The +X setup also supports ±90° turns about base Z. Check URDF joint ranges
and interval-average speeds only. No collision, acceleration or controller
validation. This script never connects to the robot.
"""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


DEMO_ROTATION = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
# Choose one elbow-up branch and warm-start each subsequent sample.
SEED = np.deg2rad([0, 2, 111, 0, -23, 92])
Y_REST = np.array([.38, .23, .55])


def demo_normal(face):
    """Identify the table fixture or a legacy synthetic pose by its pad centre."""
    if np.allclose(face, Y_REST, atol=1e-6, rtol=0):
        return np.array([0., 1., 0.])
    for normal in np.array([[1., 0, 0], [0, 1., 0], [0, -1., 0]]):
        if np.allclose(face, .70 * normal + [0, 0, .4], atol=1e-6, rtol=0):
            return normal
    raise ValueError("expected a +X, +Y or -Y demo resting pose")


class Arm:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        if not root.get("name", "").startswith("m0609"):
            raise ValueError("expected an M0609 URDF")
        self.origins = np.tile(np.eye(4), (6, 1, 1))
        limits = np.empty((6, 3))
        parent = "base_link"
        for i in range(6):
            link = f"link_{i + 1}"
            joint = root.find(f"joint[@name='joint_{i + 1}']")
            if (joint is None or joint.get("type") != "revolute"
                    or any(joint.find(k) is None for k in ("parent", "child", "origin", "axis", "limit"))
                    or joint.find("parent").get("link") != parent
                    or joint.find("child").get("link") != link
                    or list(map(float, joint.find("axis").get("xyz", "").split())) != [0, 0, 1]):
                raise ValueError(f"expected M0609 joint from {parent} to {link}")
            origin = joint.find("origin")
            xyz = list(map(float, origin.attrib["xyz"].split()))
            rpy = list(map(float, origin.attrib["rpy"].split()))
            if len(xyz) != 3 or len(rpy) != 3 or not np.isfinite(xyz + rpy).all():
                raise ValueError(f"invalid joint origin at {link}")
            self.origins[i, :3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            self.origins[i, :3, 3] = xyz
            limits[i] = [float(joint.find("limit").attrib[k]) for k in ("lower", "upper", "velocity")]
            parent = link
        self.lower, self.upper, self.velocity = limits.T
        if (not np.isfinite(limits).all() or np.any(self.lower >= self.upper)
                or np.any(self.velocity <= 0)):
            raise ValueError("invalid URDF limits")

    def frames(self, q):
        """Base, six joint frames and GripperDA_v1, all in base coordinates."""
        rotations = Rotation.from_euler("z", np.reshape(q, (-1, 1))).as_matrix()
        chain = [np.eye(4)]
        for origin, rotation in zip(self.origins, rotations):
            link = chain[-1] @ origin
            link[:3, :3] = link[:3, :3] @ rotation
            chain.append(link)
        tcp = chain[-1].copy()
        tcp[:3, 3] += 0.228 * tcp[:3, 2]
        return [*chain, tcp]

    def fk(self, q):
        """Base to GripperDA_v1, given joint angles in radians."""
        return self.frames(q)[-1]

    def residual(self, q, position, rotation=DEMO_ROTATION):
        tcp = self.fk(q)
        error = Rotation.from_matrix(rotation.T @ tcp[:3, :3]).as_rotvec()
        return np.r_[tcp[:3, 3] - position, error]

    def solve(self, position, rotation, seed):
        result = least_squares(self.residual, seed, args=(position, rotation),
                               bounds=(self.lower, self.upper), gtol=1e-11, max_nfev=40)
        if (not result.success or np.linalg.norm(result.fun) > 1e-7
                or not np.all((self.lower <= result.x) & (result.x <= self.upper))):
            raise ValueError("IK failed within URDF joint limits")
        return result.x

    def demo_joints(self, normal, face=None):
        yaw = np.arctan2(normal[1], normal[0])
        turn = Rotation.from_euler("z", yaw).as_matrix()
        if face is not None and np.allclose(face, Y_REST, atol=1e-6, rtol=0):
            return self.solve(face, turn @ DEMO_ROTATION, np.deg2rad([0, 0, 90, 0, 90, 0]))
        seed = SEED.copy()
        seed[0] += yaw
        return self.solve(turn @ [.70, 0, .4], turn @ DEMO_ROTATION,
                          np.clip(seed, self.lower, self.upper))

    def preview(self, plan, geometry=None):
        """Check a pad trajectory against a prepared pose or a synthetic demo start."""
        if plan.ndim != 2 or plan.shape[1] != 4 or len(plan) < 2 or not np.isfinite(plan).all():
            raise ValueError("expected at least two finite Cartesian samples")
        if geometry is None:
            face = plan[0, 1:]
            normal = demo_normal(face)
            joints = self.demo_joints(normal, face)
        else:
            face, normal, joints = geometry.face, geometry.normal, geometry.joints
        offsets = plan[:, 1:] - face
        if np.max(np.abs(offsets @ normal)) > 1e-6:
            raise ValueError("pad centre left the contact plane")
        if geometry is not None:
            limits = geometry.limits
            distance = np.max(np.linalg.norm(offsets, axis=1))
            if geometry.table:
                # Use the recorded TCP reference even if the URDF FK differs slightly.
                outside = np.flatnonzero(~geometry.table.contains(geometry.tcp + offsets))
                if outside.size:
                    raise ValueError(f"TCP outside tcp_workspace at sample {outside[0]}")
                if plan[-1, 0] - plan[0, 0] + 1e-6 < limits.move_time(distance) + limits.reserve_s:
                    raise ValueError("insufficient time to contact for travel and reserve")
            elif distance > limits.max_travel_m + 1e-6:
                raise ValueError("pad centre outside the configured travel radius")
        return self.translate(joints, plan[:, 0], offsets)

    def translate(self, q_start, times, offsets):
        """Follow base-frame translations from a known joint pose with no reorientation.

        A rigidly mounted pad and the TCP move by the same displacement.
        """
        if (times.ndim != 1 or len(times) < 2 or offsets.shape != (len(times), 3)
                or not np.isfinite(times).all() or not np.isfinite(offsets).all()
                or np.max(np.abs(offsets[0])) > 1e-6):
            raise ValueError("expected finite translations starting at zero")
        if not np.all((self.lower <= q_start) & (q_start <= self.upper)):
            raise ValueError("starting pose outside URDF joint limits")
        dt = np.diff(times)
        if np.any(dt <= 0) or np.any(dt > 0.010001):
            raise ValueError("expected increasing timestamps spaced at most 10 ms apart")
        tcp = self.fk(q_start)
        samples = [q_start]
        for stamp, delta in zip(times[1:], offsets[1:]):
            try:
                samples.append(self.solve(tcp[:3, 3] + delta, tcp[:3, :3], samples[-1]))
            except ValueError as error:
                raise ValueError(f"{error} at {stamp:.6f} s") from error
        angles = np.array(samples)
        speeds = np.diff(angles, axis=0) / dt[:, None]
        ratios = np.abs(speeds) / self.velocity
        i, j = np.unravel_index(np.argmax(ratios), ratios.shape)
        if ratios[i, j] > 1:
            raise ValueError(f"J{j+1} exceeds URDF velocity at {times[i+1]:.6f} s "
                             f"({100*ratios[i,j]:.1f}% of limit)")
        return angles, speeds


def check_plan(arm, source, output, geometry=None):
    with source.open() as src:
        if src.readline().strip() != "stamp_s,x_m,y_m,z_m":
            raise ValueError("expected stamp_s,x_m,y_m,z_m header")
        plan = np.loadtxt(src, delimiter=",", ndmin=2)
    angles, speeds = arm.preview(plan, geometry)
    header = "stamp_s," + ",".join(f"j{i}_deg" for i in range(1, 7))
    with output.open("x") as out:
        np.savetxt(out, np.column_stack([plan[:, 0], np.rad2deg(angles)]),
                   header=header, comments="", delimiter=",", fmt="%.17g")
    peak = np.max(np.abs(speeds), axis=0)
    print(f"Offline only. {len(plan)} samples within URDF limits. "
          f"Peak interval speeds (deg/s) {np.rad2deg(peak).round(2)} "
          f"({100 * np.max(peak / arm.velocity):.1f}% max utilization).")
    if geometry is None:
        print("Synthetic pose only. Use check_workspace.py --geometry ... --plan ... for TCP bounds.")
    print("Collision, acceleration and real controller limits are unchecked.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path, help="demo plan.csv")
    parser.add_argument("--out", required=True, type=Path, help="new joint_preview.csv")
    args = parser.parse_args()
    try:
        check_plan(Arm(args.urdf), args.plan, args.out)
    except (OSError, ValueError, KeyError, ET.ParseError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
