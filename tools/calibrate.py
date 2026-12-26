#!/usr/bin/env python3
"""Convert a verified wrist camera calibration to OpenCV matrices in metres.

T_A_B maps coordinates from B into A. All inputs use mm, including the
translation column in T_gripper2camera.npy (colour optical frame into TCP).
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def numeric(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite numbers of shape {shape}")
    return a.astype(np.float64)


def rigid(value, name):
    t = numeric(value, (4, 4), name)
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(r) - 1) > 1e-6):
        raise ValueError(f"{name} must be a rigid transform with a proper rotation")
    t[:3, 3] *= 0.001
    return t


def tcp_pose(value):
    """Doosan GripperDA_v1 pose in the base frame, intrinsic ZYZ in degrees."""
    p = numeric(value, (6,), "TCP pose")
    a, b, c = np.deg2rad(p[3:])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    t = np.eye(4)
    t[:3, :3] = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]
    t[:3, :3] = t[:3, :3] @ [[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]
    t[:3, :3] = t[:3, :3] @ [[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]
    t[:3, 3] = p[:3] * 0.001
    return t


def convert(handeye, reference, pose, pad_offset):
    if not isinstance(reference, dict):
        raise ValueError("reference must be a JSON object")
    frame = reference.get("cloud_frame", "camera_depth_optical_frame")
    if not isinstance(frame, str) or not frame.endswith("depth_optical_frame"):
        raise ValueError("reference cloud_frame must be the raw depth optical frame")
    tcp_color = rigid(handeye, "handeye")
    tcp_depth = tcp_color @ rigid(reference.get("T_color_cloud"), "T_color_cloud")
    expected = rigid(reference.get("T_base_cloud"), "T_base_cloud")
    actual = tcp_pose(reference.get("tcp")) @ tcp_depth
    mm = 1000 * np.linalg.norm(actual[:3, 3] - expected[:3, 3])
    # Frobenius distance between rotations is 2 sqrt(2) sin(angle/2).
    distance = np.linalg.norm(actual[:3, :3] - expected[:3, :3])
    deg = np.rad2deg(2 * np.arcsin(min(1., distance / np.sqrt(8))))
    if not (mm <= 0.1 and deg <= 0.01):
        raise ValueError(f"reference mismatch ({mm:.4g} mm, {deg:.4g} deg). "
                         "Check handeye direction, mm units and camera calibration")

    base_tcp = tcp_pose(pose)
    offset = numeric(pad_offset, (3,), "pad offset")[:, None] * 0.001
    return {
        "T_base_depth": base_tcp @ tcp_depth,
        "T_base_tcp": base_tcp,
        "T_tcp_depth": tcp_depth,
        "pad_offset": offset,
        "face": base_tcp[:3, 3:4] + base_tcp[:3, :3] @ offset,
        "normal": base_tcp[:3, 2:3],
    }


def write_yaml(path, matrices):
    flags = cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_FORMAT_YAML
    storage = cv2.FileStorage("", flags)
    for key, matrix in matrices.items():
        if isinstance(matrix, dict):
            storage.startWriteStruct(key, cv2.FileNode_MAP)
            for field, value in matrix.items():
                storage.write(field, value)
            storage.endWriteStruct()
        else:
            storage.write(key, matrix)
    yaml = storage.releaseAndGetString()
    # Replace only after a complete write so an interrupted run leaves the old file intact.
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "calibration.yml"
        tmp.write_text(yaml, encoding="utf-8")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handeye", required=True, type=Path, help="T_gripper2camera.npy")
    parser.add_argument("--reference", required=True, type=Path, help="prior before/result.json")
    parser.add_argument("--pose", required=True, nargs=6, type=float, metavar=("X", "Y", "Z", "A", "B", "C"),
                        help="new GripperDA_v1 TCP in base, mm and intrinsic ZYZ degrees")
    parser.add_argument("--pad-offset", nargs=3, type=float, default=(0, 0, 0), metavar=("X", "Y", "Z"),
                        help="pad centre in TCP coordinates, mm (default 0 0 0), normal along TCP +Z")
    parser.add_argument("--out", required=True, type=Path, help="OpenCV YAML output")
    args = parser.parse_args()
    try:
        if args.out.resolve() in (args.handeye.resolve(), args.reference.resolve()):
            raise ValueError("output must differ from the calibration inputs")
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        handeye = np.load(args.handeye, allow_pickle=False)
        if not isinstance(handeye, np.ndarray):
            handeye.close()
            raise ValueError("handeye must be a single .npy matrix")
        with np.errstate(over="raise", invalid="raise"):
            matrices = convert(handeye, reference, args.pose, args.pad_offset)
        write_yaml(args.out, matrices)
    except (OSError, EOFError, ValueError, OverflowError, FloatingPointError, cv2.error) as error:
        parser.error(str(error))
    print(f"Reference verified. Wrote {args.out} (metres, pad normal along TCP +Z).")


if __name__ == "__main__":
    main()
