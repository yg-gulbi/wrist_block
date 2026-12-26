#!/usr/bin/env python3
"""Check the TCP over a table on one fixed pad plane, or a legacy radial demo."""

import argparse
import csv
from dataclasses import dataclass, fields
from math import ceil, cos, hypot, isfinite, pi, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from calibrate import numeric
from kinematics import Arm, check_plan, demo_normal


@dataclass(frozen=True)
class Limits:
    max_travel_m: float | None = 0.110
    max_speed_mps: float = 0.45
    max_accel_mps2: float = 3.0
    reserve_s: float = 0.055

    def move_time(self, distance):
        # Same quintic velocity and acceleration peaks as move_time in tracker.cpp.
        return max(1.875 * distance / self.max_speed_mps,
                   sqrt(10 / sqrt(3) * distance / self.max_accel_mps2))

    def reachable(self, remaining):
        """Invert both quintic constraints after subtracting the settling reserve."""
        t = max(0., remaining - self.reserve_s)
        radius = min(self.max_speed_mps * t / 1.875, self.max_accel_mps2 * t*t * sqrt(3) / 10)
        return radius if self.max_travel_m is None else min(radius, self.max_travel_m)


@dataclass(frozen=True)
class Table:
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    z_min_m: float

    def contains(self, tcp):
        # Allow floating point round-off when subtracting the pad offset at an edge.
        lo = np.array([self.x_min_m, self.y_min_m, self.z_min_m])
        hi = np.array([self.x_max_m, self.y_max_m, np.inf])
        return np.all(np.isfinite(tcp) & (lo - 1e-9 <= tcp) & (tcp <= hi + 1e-9), axis=-1)


@dataclass(frozen=True)
class Geometry:
    face: np.ndarray
    normal: np.ndarray
    joints: np.ndarray
    limits: Limits
    tcp: np.ndarray
    table: Table | None

    def __post_init__(self):
        if self.table and not self.table.contains(self.tcp):
            raise ValueError("resting TCP outside tcp_workspace")


def read_table(node):
    if node.empty():
        return None
    keys = {field.name for field in fields(Table)}
    if not node.isMap() or set(node.keys()) != keys:
        raise ValueError("tcp_workspace requires exactly x_min_m, x_max_m, y_min_m, y_max_m, z_min_m")
    values = {}
    for key in keys:
        item = node.getNode(key)
        if not (item.isReal() or item.isInt()) or not isfinite(item.real()):
            raise ValueError(f"expected finite tcp_workspace.{key}")
        values[key] = item.real()
    table = Table(**values)
    if table.x_min_m >= table.x_max_m or table.y_min_m >= table.y_max_m:
        raise ValueError("tcp_workspace XY lower bounds must be less than upper bounds")
    return table


def read_limits(node, table=None):
    values = {"max_travel_m": None} if table else {}
    if node.empty():
        return Limits(**values)
    if not node.isMap():
        raise ValueError("workspace must be a mapping")
    for key in node.keys():
        if table and key == "max_travel_m":
            raise ValueError("tcp_workspace conflicts with workspace.max_travel_m")
        if key not in vars(Limits()):
            raise ValueError(f"unknown workspace.{key}")
        item = node.getNode(key)
        if not (item.isReal() or item.isInt()) or not isfinite(item.real()) or item.real() <= 0:
            raise ValueError(f"expected positive finite workspace.{key}")
        values[key] = item.real()
    return Limits(**values)


def read_geometry(path, arm):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f"cannot open {path}")

    def matrix(name, rows=3, cols=1):
        return numeric(storage.getNode(name).mat(), (rows, cols), name)

    try:
        table = read_table(storage.getNode("tcp_workspace"))
        limits = read_limits(storage.getNode("workspace"), table)
        face, normal = matrix("face")[:, 0], matrix("normal")[:, 0]
        if abs(np.linalg.norm(normal) - 1) > 1e-5:
            raise ValueError("expected a unit pad normal")
        side = storage.getNode("thrower_side")
        if not side.empty():
            if not table:
                raise ValueError("thrower_side requires tcp_workspace to check a plan or grid")
            sign = {"+Y": 1, "-Y": -1}.get(side.string())
            depth = matrix("T_base_depth", 4, 4)
            if (not sign or sign * normal[1] < .98 or sign * depth[1, 2] < .95
                    or depth[2, 1] > -.95 or sign * face[1] <= 0):
                raise ValueError("inconsistent thrower_side, pad or camera orientation")
        if all(storage.getNode(key).empty() for key in
               ("T_base_tcp", "T_tcp_depth", "pad_offset", "joint_reference")):
            if not np.allclose(normal, demo_normal(face), atol=1e-8, rtol=0):
                raise ValueError("only the demo pose is supported without prepare.py joint data")
            return Geometry(face, normal, arm.demo_joints(normal, face), limits, face, table)

        tcp, offset = matrix("T_base_tcp", 4, 4), matrix("pad_offset")[:, 0]
        joints = matrix("joint_reference", 6)[:, 0]
    finally:
        storage.release()

    if not np.all((arm.lower <= joints) & (joints <= arm.upper)):
        raise ValueError("joint_reference outside URDF joint limits")
    rotation = tcp[:3, :3]
    if (np.linalg.norm(tcp[3] - [0, 0, 0, 1]) > 1e-8
            or np.linalg.norm(rotation.T @ rotation - np.eye(3)) > 1e-5
            or np.linalg.det(rotation) <= 0 or np.linalg.norm(offset) > .4
            or np.linalg.norm(rotation[:, 2] - normal) > 1e-5
            or np.linalg.norm(tcp[:3, 3] + rotation @ offset - face) > 1e-5):
        raise ValueError("inconsistent TCP and pad geometry")
    fk = arm.fk(joints)
    mm = 1000 * np.linalg.norm(tcp[:3, 3] - fk[:3, 3])
    delta = np.linalg.norm(rotation - fk[:3, :3])
    deg = np.degrees(2 * np.arcsin(min(1., delta / sqrt(8))))
    if mm > 1.0 or deg > .1:
        raise ValueError(f"URDF FK mismatch ({mm:.4f} mm, {deg:.4f} deg)")
    return Geometry(face, normal, joints, limits, tcp[:3, 3], table)


def axes(normal):
    u = np.cross([0., 0., 1.], normal)
    if np.linalg.norm(u) < 1e-8:
        # The azimuth is undefined at the poles. Choose base +Y there.
        u = np.array([0., 1., 0.])
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def points(radius, step):
    """Centred square grid and a perimeter including all four cardinal points."""
    if not isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite")
    n = int(radius / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            u, v = i * step, j * step
            if hypot(u, v) < radius - 1e-12 or i == j == 0:
                yield u, v
    count = 4 * ceil(pi * radius / (2 * step))
    for i in range(count):
        angle = 2 * pi * i / count
        yield radius * cos(angle), radius * sin(angle)


def scan(arm, geometry, step, remaining=None):
    limits, table = geometry.limits, geometry.table
    if remaining is None and table:
        remaining = .500
    if remaining is not None and (not isfinite(remaining) or remaining < 0):
        raise ValueError("remaining time must be finite and non-negative")
    radius = limits.max_travel_m if remaining is None else limits.reachable(remaining)
    u, v = axes(geometry.normal)
    for du, dv in points(radius, step):
        delta = du * u + dv * v
        tcp = geometry.tcp + delta
        # The quintic is monotone on a line segment. Both endpoints inside
        # these convex bounds imply the entire TCP segment is inside.
        inside = table.contains(tcp) if table else None
        duration = limits.move_time(hypot(du, dv))
        # Include both endpoints. A stationary path needs no IK beyond the resting pose.
        reason = ""
        if table and not inside:
            reason = "outside_tcp"
        elif remaining is not None and duration + limits.reserve_s > remaining + 1e-12:
            reason = "late"
        elif duration:
            phase = np.linspace(0., 1., 1 + ceil(duration / .010))
            displacement = phase**3 * (10 - 15 * phase + 6 * phase**2)
            try:
                arm.translate(geometry.joints, phase * duration, displacement[:, None] * delta)
            except ValueError as error:
                reason = str(error)
        yield (1000 * du, 1000 * dv, *(geometry.face + delta), *tcp, duration,
               duration + limits.reserve_s, inside, not reason, reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--geometry", required=True, type=Path, help="demo.yml or prepare.py output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--step-mm", type=float, default=20., help="grid spacing in mm (default 20)")
    mode.add_argument("--plan", type=Path, help="check a single plan.csv and output joint samples")
    parser.add_argument("--remaining-ms", type=float, help="time to contact for the plane grid "
                        "(default 500 ms in table mode, unrestricted for legacy radius)")
    parser.add_argument("--out", required=True, type=Path, help="new CSV file")
    args = parser.parse_args()
    try:
        arm = Arm(args.urdf)
        geometry = read_geometry(args.geometry, arm)
        if args.plan:
            if args.remaining_ms is not None:
                raise ValueError("--plan uses its own timestamps, omit --remaining-ms")
            check_plan(arm, args.plan, args.out, geometry)
            return
        if not isfinite(args.step_mm) or args.step_mm <= 0:
            raise ValueError("step must be positive and finite")
        remaining = args.remaining_ms
        if remaining is not None and (not isfinite(remaining) or remaining < 0):
            raise ValueError("remaining time must be finite and non-negative")
        if remaining is None and geometry.table:
            remaining = 500.
        if remaining is not None:
            remaining *= .001
            print(f"Fixed pad plane. {1000*remaining:g} ms to contact, "
                  f"{1000*geometry.limits.reachable(remaining):.2f} mm before table and IK checks.")
        passed = total = 0
        with args.out.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("u_mm,v_mm,x_m,y_m,z_m,tcp_x_m,tcp_y_m,tcp_z_m,"
                             "move_s,required_s,table_pass,pass,reason").split(","))
            for row in scan(arm, geometry, args.step_mm * .001, remaining):
                writer.writerow(row)
                total += 1
                passed += row[-2]
    except (OSError, ValueError, OverflowError, KeyError, ET.ParseError, cv2.error) as error:
        parser.error(str(error))
    print(f"Offline M0609. {passed}/{total} sampled paths within URDF joint limits and "
          f"interval-average speeds. Wrote {args.out}")
    print("No interpolation guarantee. Collision, joint acceleration, torque and controller "
          "limits are unchecked.")


if __name__ == "__main__":
    main()
