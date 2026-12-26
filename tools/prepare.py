#!/usr/bin/env python3
"""Capture a stationary M0609 wrist reference with read-only ROS 2 queries.

Input hand-eye maps colour optical coordinates into GripperDA_v1 in mm.
Keep the arm still during capture and observation. The pad faces TCP +Z.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from calibrate import numeric, rigid, tcp_pose, write_yaml


TOPIC = "/camera/extrinsics/depth_to_color"
AUX = "/dsr01/dsr_controller2/aux_control/"
# RGB apple centres relative to the measured contact plane. The physical TCP
# bounds and the legacy depth detector's observation profile are independent.
RGB_OBSERVATION = dict(near_m=.10, far_m=2.40, half_width_m=.90,
                       min_height_m=-.50, max_height_m=.75)


def depth_to_color(msg):
    t = np.eye(4)
    t[:3, :3] = numeric(msg.rotation, (9,), "depth rotation").reshape(3, 3, order="F")
    t[:3, 3] = numeric(msg.translation, (3,), "depth translation") * 1000
    t = rigid(t, "depth to colour")
    if not (0.002 < np.linalg.norm(t[:3, 3]) < 0.1 and np.trace(t[:3, :3]) > 2.9):
        raise ValueError("unexpected D435i extrinsics, check stream and metre units")
    return t


def rotation_error(a, b):
    distance = np.linalg.norm(a[:3, :3] - b[:3, :3])
    return np.rad2deg(2 * np.arcsin(min(1., distance / np.sqrt(8))))


def build(handeye, offset_mm, before, msg, after):
    flange0, flange = tcp_pose(before[0]), tcp_pose(after[0])
    q0 = numeric(before[1], (6,), "joint angles")
    q = numeric(after[1], (6,), "joint angles")
    if (np.max(np.abs(q - q0)) > 0.05 or rotation_error(flange0, flange) > 0.05
            or np.linalg.norm(flange0[:3, 3] - flange[:3, 3]) > 0.0005):
        raise ValueError("robot moved during capture")
    if (not 0.05 < np.linalg.norm(flange[:3, 3]) < 1.1
            or np.any(np.abs(q) > [360.1, 360.1, 150.1, 360.1, 360.1, 360.1])):
        raise ValueError("unexpected M0609 pose, check base frame, mm and degrees")
    tcp = flange.copy()
    tcp[:3, 3] += 0.228 * tcp[:3, 2]

    depth = rigid(handeye, "handeye") @ depth_to_color(msg)
    if not (-0.4 < depth[2, 3] < -0.05 and np.linalg.norm(depth[:3, 3]) < 0.5
            and depth[2, 2] > 0.8):
        raise ValueError("check handeye direction, wrist mount and millimetre units")
    offset = numeric(offset_mm, (3,), "pad offset")[:, None] * 0.001
    face = tcp[:3, 3:4] + tcp[:3, :3] @ offset
    if (np.linalg.norm(offset) > 0.4 or np.linalg.norm(face) > 1.5
            or np.linalg.norm(offset - depth[:3, 3:4]) > 0.6):
        raise ValueError("implausible pad position, check TCP offset in mm")
    return {"T_base_tcp": tcp, "T_tcp_depth": depth, "T_base_depth": tcp @ depth,
            "face": face, "normal": tcp[:3, 2:3], "pad_offset": offset,
            "joint_reference": np.deg2rad(q)[:, None]}


def apple_profile(matrices, side, drag=0.):
    """Only add observation settings. Never substitute a simulated wrist pose."""
    if side not in ("+Y", "-Y") or not 0 <= drag <= 5:
        raise ValueError("expected +Y or -Y and a linear drag coefficient between 0 and 5/s")
    sign = 1 if side == "+Y" else -1
    depth = matrices["T_base_depth"]
    if (sign * matrices["normal"][1, 0] < .98 or sign * matrices["face"][1, 0] <= 0 or
            sign * depth[1, 2] < .95 or depth[2, 1] > -.95):
        raise ValueError("check the requested Y side, pad normal and upright camera orientation")
    return {**matrices, "thrower_side": side, "object": {"radius_m": .040, "drag_per_s": drag},
            "observation": {"near_m": .10, "far_m": 1.80, "half_width_m": .50,
                            "min_height_m": -.35, "max_height_m": .75},
            "workspace": {"max_speed_mps": .45, "max_accel_mps2": 3., "reserve_s": .055}}


def tcp_workspace_mm(bounds):
    """Inclusive table footprint and TCP floor, all referenced to base_link."""
    x0, x1, y0, y1, z0 = numeric(bounds, (5,), "TCP workspace") * .001
    if x0 >= x1 or y0 >= y1:
        raise ValueError("TCP workspace requires xmin < xmax and ymin < ymax")
    return dict(x_min_m=float(x0), x_max_m=float(x1), y_min_m=float(y0),
                y_max_m=float(y1), z_min_m=float(z0))


def capture(node):
    import rclpy
    from dsr_msgs2.srv import GetCurrentPosj, GetCurrentToolFlangePosx
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.wait_for_message import wait_for_message
    from realsense2_camera_msgs.msg import Extrinsics

    flange = node.create_client(GetCurrentToolFlangePosx, AUX + "get_current_tool_flange_posx")
    joints = node.create_client(GetCurrentPosj, AUX + "get_current_posj")
    for client in (flange, joints):
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError(f"missing service {client.srv_name}")

    def read(client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.)
        if not future.done() or future.cancelled() or not future.result().success:
            raise RuntimeError(f"failed to read {client.srv_name}")
        return future.result().pos

    def snapshot():
        return (read(flange, GetCurrentToolFlangePosx.Request(ref=0)),
                read(joints, GetCurrentPosj.Request()))

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    before = snapshot()
    ok, msg = wait_for_message(Extrinsics, node, TOPIC, qos_profile=qos, time_to_wait=5.)
    if not ok:
        raise RuntimeError(f"missing latched extrinsics on {TOPIC}")
    return before, msg, snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handeye", required=True, type=Path, help="T_gripper2camera.npy")
    parser.add_argument("--pad-offset", required=True, type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="pad centre in TCP coordinates (mm)")
    parser.add_argument("--out", type=Path, required=True, help="new OpenCV YAML file")
    parser.add_argument("--thrower-side", choices=("+Y", "-Y"),
                        help="enable held model apple tracking with the person on this side of base")
    parser.add_argument("--drag-per-s", type=float, default=0.,
                        help="validated linear drag coefficient for the model apple (default 0)")
    parser.add_argument("--tcp-workspace-mm", type=float, nargs=5,
                        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN"),
                        help="measured table XY edges and minimum TCP Z in base mm")
    args = parser.parse_args()
    if not 0 <= args.drag_per_s <= 5 or (args.drag_per_s and not args.thrower_side):
        parser.error("--drag-per-s requires --thrower-side and a value from 0 to 5")
    try:
        bounds = tcp_workspace_mm(args.tcp_workspace_mm) if args.tcp_workspace_mm else None
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("choose a new --out path")
        handeye = np.load(args.handeye, allow_pickle=False)
        if not isinstance(handeye, np.ndarray):
            handeye.close()
            raise ValueError("expected a single .npy matrix")
        rigid(handeye, "handeye")
        numeric(args.pad_offset, (3,), "pad offset")
        import rclpy
        rclpy.init(args=[])
        try:
            node = rclpy.create_node("wrist_prepare")
            try:
                readings = capture(node)
            finally:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
        matrices = build(handeye, args.pad_offset, *readings)
        if args.thrower_side:
            matrices = apple_profile(matrices, args.thrower_side, args.drag_per_s)
        if bounds is not None:
            matrices["tcp_workspace"] = bounds
        elif args.thrower_side:
            print("Tracking only. Set --tcp-workspace-mm for TCP motion previews.")
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            ready = Path(tmp) / "ready.yml"
            write_yaml(ready, matrices)
            args.out.hardlink_to(ready)  # Publish atomically without replacing an existing file.
    except (OSError, ValueError, EOFError, ImportError, RuntimeError, LookupError,
            OverflowError, cv2.error) as error:
        parser.error(str(error))
    print(f"Wrote {args.out} in metres and radians. Keep the robot at this pose.")


if __name__ == "__main__":
    main()
