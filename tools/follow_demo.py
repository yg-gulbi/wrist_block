"""Build the offline STEP 7 viewer with a synthetic +Y wrist camera and M0609.

The apple identity, wrist association and separation instant are supplied by
the scene. Simulate depth, camera motion, base reconstruction, trajectory fit,
TCP motion and joint checks. Never connect to the robot or publish commands.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from kinematics import Arm, Y_REST
from rgb_flight import FlightPredictor
from rgb_motion import MotionPreview
from rgb_track import AppleTracker
from wrist_pose import WristCamera


RATE = 30
AGE_MS = 30.
RELEASE = 78  # exposure index
FAST = .30
SLOW = .60
HAND = np.array([.445, 1.74, .58])
TARGET = np.array([.465, .23, .60])


def geometry():
    tcp = np.array([[-1., 0., 0., .38], [0., 0., 1., .23],
                    [0., 1., 0., .55], [0., 0., 0., 1.]])
    camera = np.array([[1., 0., 0., .35], [0., 0., 1., .03],
                       [0., -1., 0., .625], [0., 0., 0., 1.]])
    return dict(T_base_tcp=tcp, T_base_color=camera, face=tcp[:3, 3], normal=tcp[:3, 2],
                object=dict(radius_m=.04),
                observation=dict(near_m=.1, far_m=1.8, half_width_m=.5,
                                 min_height_m=-.35, max_height_m=.75),
                tcp_workspace=dict(x_min_m=0., x_max_m=.58, y_min_m=-.3,
                                   y_max_m=.3, z_min_m=.02))


def trajectory(i, duration):
    """Synthetic centre. Surface contact is 40 mm before the TCP plane."""
    t = (i-RELEASE)/RATE
    if t < 0:
        start = np.array([.38, HAND[1], .55])
        u = min(1., i/(1.55*RATE))
        return start + (HAND-start)*(u*u*(3-2*u))
    end = TARGET + [0., .04, 0.]
    return HAND + (end-HAND)*(t/duration) + [0., 0., 4.905*t*(duration-t)]


def project(point, camera, radius):
    """Ideal centred red crop and quantized aligned front depth in millimetres."""
    p = camera[:3, :3].T @ (point-camera[:3, 3])
    fx = 640.
    u, v = p[:2]*fx/p[2]
    width = round(2*radius*fx/p[2])
    if p[2] <= radius or abs(u)+width/2 > 640 or abs(v)+width/2 > 360:
        raise ValueError("synthetic centre outside 1280x720 camera")
    depth_mm = round(1000*p[2]*(1-radius/np.linalg.norm(p)))
    bgr = np.zeros((width, width, 3), np.uint8)
    bgr[:, :, 2] = 220
    # Intrinsics relative to the crop origin, retaining the subpixel centre.
    return ((0, 0, width, width), bgr, np.full(bgr.shape[:2], depth_mm, np.uint16),
            (fx, fx, width/2-u, width/2-v))


def simulate(duration, dropout=False):
    scene = geometry()
    camera = WristCamera(scene)
    tracker = AppleTracker(None, scene, wrist_camera=camera)
    fit, preview = FlightPredictor(scene), MotionPreview(scene)
    rows = []
    # End at the last decision before synthetic contact.
    for i in range(RELEASE+round(duration*RATE)):
        stamp = i/RATE
        # Camera pose at exposure precedes this frame's decision. Only this
        # synthetic sensor moves. Live pixels are always from the fixed wrist.
        pose = scene["T_base_tcp"].copy()
        pose[:3, 3] = preview.position
        camera.add(stamp, pose)
        sensor = scene["T_base_color"].copy()
        sensor[:3, 3] += preview.position-Y_REST
        apple = trajectory(i, duration)
        point, _ = tracker.measure_at(stamp, *project(apple, sensor, tracker.radius))
        if np.linalg.norm(point-apple) > .001:
            raise ValueError("synthetic base reconstruction failed")
        held = i < RELEASE
        hidden = dropout and i >= RELEASE+10
        result = dict(state="held" if held else "separated", source="NanoTrack", track_id=1,
                      xyz=None if hidden else point, in_view=None if hidden else tracker.in_view(point),
                      at_hand=held)
        prediction = fit.update(stamp, result, AGE_MS)
        motion = preview.update(stamp, result, prediction, AGE_MS)

        def mm(xyz):
            return None if xyz is None else np.round(np.asarray(xyz)*1000, 2).tolist()

        rows.append(dict(t=round(stamp, 6), apple=mm(result["xyz"]), tcp=mm(motion["tcp"]),
                         goal=mm(motion["goal"]), status=motion["status"], phase=motion["phase"],
                         need=motion["required_ms"], left=motion["time_left_ms"]))
    return rows


def add_arm(arm, rows):
    """Check the linearly interpolated preview at 120 Hz. Draw its 30 Hz samples."""
    q = arm.demo_joints(np.array([0., 1., 0.]), Y_REST)
    points = np.array([r["tcp"] for r in rows])*.001
    sample = np.arange(4*(len(points)-1)+1)/4
    offsets = np.stack([np.interp(sample, np.arange(len(points)), xyz)
                        for xyz in (points-Y_REST).T], axis=1)
    joints, speeds = arm.translate(q, sample/RATE, offsets)
    for row, angles in zip(rows, joints[::4], strict=True):
        row["arm"] = [np.round(t[:3, 3]*1000, 2).tolist() for t in arm.frames(angles)]
    return float(np.max(np.abs(speeds)/arm.velocity))


def build(urdf, output):
    arm = Arm(urdf)
    scenes = []
    for title, note, duration, dropout, expected in (
            ("느린 투구", "손에서 미리 정렬한 뒤 예상점에 도착합니다.", SLOW, False, "arrived"),
            ("빠른 투구", "남은 시간이 부족해 분리 이후의 이동을 보류합니다.", FAST, False, "too_late"),
            ("깊이 손실", "예상점으로 이동하던 중 깊이를 잃어 마지막 가상 위치에 멈춥니다.",
             SLOW, True, "missing_depth")):
        rows = simulate(duration, dropout)
        if not any(r["status"] == expected for r in rows):
            raise ValueError(f"missing expected preview outcome {expected}")
        peak = add_arm(arm, rows)
        print(f"{title} | {expected} | peak joint speed {100*peak:.1f}% of URDF limit (SIM)")
        scenes.append(dict(title=title, note=note, frames=rows))
    template = Path(__file__).with_name("follow_template.html").read_text(encoding="utf-8")
    data = json.dumps(scenes, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output.write_text(template.replace("__SCENES__", data.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--urdf", default=os.getenv("M0609_URDF"), type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output HTML file to generate")
    args = parser.parse_args()
    if not args.urdf:
        parser.error("provide --urdf or M0609_URDF")
    build(args.urdf, args.out)
