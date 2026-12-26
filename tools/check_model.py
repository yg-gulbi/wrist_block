#!/usr/bin/env python3
"""Compare recorded controller FK with the M0609 URDF, offline and read-only."""

import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from calibrate import numeric
from kinematics import Arm
from prepare import rotation_error


# Same position and full-rotation limits as check_workspace.read_geometry.
MM_LIMIT, DEG_LIMIT = 1., .1
FIELDS = "j1_deg j2_deg j3_deg j4_deg j5_deg j6_deg x_mm y_mm z_mm nx ny nz".split()


def pose_record(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        q = numeric(storage.getNode("joint_reference").mat(), (6, 1), "joint_reference")
        tcp = numeric(storage.getNode("T_base_tcp").mat(), (4, 4), "T_base_tcp")
    finally:
        storage.release()
    r = tcp[:3, :3]
    if (np.linalg.norm(tcp[3] - [0, 0, 0, 1]) > 1e-8 or
            np.linalg.norm(r.T @ r - np.eye(3)) > 1e-5 or np.linalg.det(r) <= 0):
        raise ValueError("invalid T_base_tcp")
    return q[:, 0], tcp


def path_records(path):
    # Both controller.csv and home.csv contain TCP +Z only. Roll is unobserved.
    if path.name == "urdf.csv":
        raise ValueError("urdf.csv is simulated, not an independent controller reference")
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if header not in (FIELDS, ["stage", *FIELDS]):
            raise ValueError("expected controller or startup CSV header")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"invalid CSV row {reader.line_num}")
            values = numeric(list(map(float, row[-12:])), (12,), "controller row")
            if abs(np.linalg.norm(values[9:])-1) > 1e-5:
                raise ValueError(f"invalid TCP normal in row {reader.line_num}")
            yield np.deg2rad(values[:6]), values[6:9], values[9:]


def compare(arm, path):
    """Return controller minus model in mm, and full or tool-axis errors in degrees."""
    def forward(q):
        if not np.all((arm.lower <= q) & (q <= arm.upper)):
            raise ValueError("recorded joints outside URDF joint limits")
        return arm.fk(q)

    if path.suffix in (".yml", ".yaml"):
        q, tcp = pose_record(path)
        fk = forward(q)
        delta = (tcp[:3, 3] - fk[:3, 3])*1000
        return delta[None, :], np.array([rotation_error(tcp, fk)]), "full rotation"
    if path.suffix != ".csv":
        raise ValueError("expected a pose YAML or controller CSV")
    deltas, angles = [], []
    for q, mm, axis in path_records(path):
        fk = forward(q)
        model_axis = fk[:3, 2]
        deltas.append(mm - 1000*fk[:3, 3])
        angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, model_axis)),
                                            axis @ model_axis)))
    if not deltas:
        raise ValueError("no controller samples")
    return np.array(deltas), np.array(angles), "TCP +Z only (roll unavailable)"


def report(arm, path):
    delta, deg, label = compare(arm, path)
    mm = np.linalg.norm(delta, axis=1)
    errors = (mm > MM_LIMIT) | (deg > DEG_LIMIT)
    print(f"{path}  mismatches {errors.sum()}/{len(mm)}")
    if len(mm) == 1:
        print(f"  Position {mm[0]:.4f} mm  {label} {deg[0]:.4f} deg")
    else:
        print(f"  Position {mm.min():.4f}..{mm.max():.4f} mm  {(mm > MM_LIMIT).sum()} over {MM_LIMIT} mm")
        print(f"  {label} {deg.min():.4f}..{deg.max():.4f} deg  {(deg > DEG_LIMIT).sum()} over {DEG_LIMIT} deg")
    print(f"  Final recorded minus URDF XYZ (mm) {delta[-1].round(4)}")
    return not errors.any()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", required=True, type=Path, help="local m0609.urdf")
    parser.add_argument("records", type=Path, nargs="+", help="pose.yml, controller.csv or startup.csv")
    args = parser.parse_args(argv)
    try:
        arm = Arm(args.urdf)
        print(f"Offline FK check. Limits {MM_LIMIT} mm and {DEG_LIMIT} deg")
        passed = True
        for path in args.records:
            if not report(arm, path):
                passed = False
        return 0 if passed else 1
    except (OSError, ValueError, csv.Error, cv2.error, ET.ParseError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
