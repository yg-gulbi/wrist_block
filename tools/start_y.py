"""Verify the +Y observation pose in STEP 0 before starting apple tracking."""

import argparse
import csv
from importlib.util import find_spec
import os
from pathlib import Path
from shlex import quote
import subprocess
import sys
from tempfile import mkdtemp
import time

import numpy as np
import yaml

import prepare
from check_workspace import Table
from contact_track import ACCEL_MM_S2, DELAY_MS, SPEED_MM_S, check_limits
from kinematics import Arm


ROOT = Path(__file__).resolve().parents[1]
RGB_HANDEYE = ROOT / "config/T_gripper2camera.npy"
HOME = np.array([0., 0., 90., 0., 90., 0.])
SPEED, ACCEL = 10., 20.  # Absolute, synchronous joint move. Degrees per s and per s².
TOLERANCE = .10  # Maximum difference in degrees for each joint at a stop.
MIN_CAMERA_HZ = 55.  # Of a nominal 60 Hz colour and depth stream.
PATH_FIELDS = "j1_deg j2_deg j3_deg j4_deg j5_deg j6_deg x_mm y_mm z_mm nx ny nz".split()


def close_to(q, reference):
    return np.max(np.abs(prepare.numeric(q, (6,), "joints") - reference)) <= TOLERANCE


def load_setup(path):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or set(settings) != {"tcp_workspace_mm", "target_deg"}:
        raise ValueError("Expected tcp_workspace_mm and target_deg in startup configuration")
    table = Table(**prepare.tcp_workspace_mm(settings["tcp_workspace_mm"]))
    return table, prepare.numeric(settings["target_deg"], (6,), "target_deg")


def checked_tcp(arm, table, q, controller_fk):
    radians = np.deg2rad(q)
    if not np.all((arm.lower <= radians) & (radians <= arm.upper)):
        raise ValueError("Startup path exceeds joint range")
    model = arm.fk(radians)
    tcp = controller_fk(q) if controller_fk else model
    for pose in (model, tcp):
        if not table.contains(pose[:3, 3]):
            raise ValueError(f"TCP outside table or below floor at {q.round(2)} deg, "
                             f"XYZ {(1000 * pose[:3, 3]).round(2)} mm")
    return tcp


def sample_path(arm, table, start, target, controller_fk):
    """Sample the joint interpolation. Check both the URDF and active TCP when online."""
    if np.any(np.deg2rad(SPEED) > arm.velocity):
        raise ValueError("Startup speed exceeds the URDF joint limits")
    samples = []
    # No wraparound or blending. A separate check covers the actual start.
    count = max(1, int(np.ceil(np.max(np.abs(target - start)))))
    if count > 180:
        raise ValueError("Unexpected startup joint displacement")
    for q in np.linspace(start, target, count + 1):
        tcp = checked_tcp(arm, table, q, controller_fk)
        samples.append(np.r_[q, tcp[:3, 3] * 1000, tcp[:3, 2]])
    return np.asarray(samples), tcp


def check_path(arm, table, start, target, controller_fk=None):
    samples, tcp = sample_path(arm, table, start, target, controller_fk)
    if tcp[1, 3] <= 0 or tcp[1, 2] < .98 or tcp[2, 1] < .95:
        raise ValueError("The last pose must face +Y with the camera upright")
    return samples


def report(samples, path):
    with path.open("x", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(PATH_FIELDS)
        out.writerows(samples)
    xyz = samples[:, 6:9]
    print(f"STEP 0 | {len(samples)} samples, TCP mm {xyz[0].round(1)} -> {xyz[-1].round(1)}")
    print(f"TCP min {xyz.min(0).round(1)} max {xyz.max(0).round(1)} mm, "
          f"final tool +Z {samples[-1, 9:].round(4)}")
    print("Sampled joint and TCP bounds only. No collision or clearance check.")


class Controller:
    """Read-only by default. No mode changes, automatic homing, resets or retries."""

    READ_ENDPOINTS = {"motion/fkin", "motion/check_motion", "system/get_robot_state",
                      "system/get_robot_mode", "tcp/get_current_tcp", "aux_control/get_current_posj"}

    def __init__(self, node, allow_move=False):
        import dsr_msgs2.srv as services
        self.services = services
        self.node = node
        self.allow_move = allow_move
        self.clients = {}

    def request(self, endpoint, service, timeout=2., **kwargs):
        if endpoint not in self.READ_ENDPOINTS and not (self.allow_move and endpoint == "motion/move_joint"):
            raise RuntimeError("Motion disabled for this STEP 0 endpoint")
        import rclpy
        if endpoint not in self.clients:
            name = "/dsr01/dsr_controller2/" + endpoint
            self.clients[endpoint] = self.node.create_client(service, name)
        client = self.clients[endpoint]
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError(f"Missing service {endpoint}")
        future = client.call_async(service.Request(**kwargs))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done() or future.cancelled():
            raise RuntimeError(f"{endpoint} timed out, controller state unknown. Do not retry automatically.")
        result = future.result()
        if not result.success:
            raise RuntimeError(f"{endpoint} failed")
        return result

    def fk(self, q):
        result = self.request("motion/fkin", self.services.Fkin, pos=q.tolist(), ref=0)
        return prepare.tcp_pose(result.conv_posx)

    def stationary(self):
        srv = self.services
        if (self.request("system/get_robot_state", srv.GetRobotState).robot_state != 1 or
                self.request("motion/check_motion", srv.CheckMotion).status != 0):
            raise RuntimeError("Controller is not stationary in standby")
        if self.request("tcp/get_current_tcp", srv.GetCurrentTcp).info != "GripperDA_v1":
            raise RuntimeError("Expected active TCP GripperDA_v1")
        if self.allow_move and self.request("system/get_robot_mode", srv.GetRobotMode).robot_mode != 1:
            raise RuntimeError("Controller is not in autonomous mode")
        result = self.request("aux_control/get_current_posj", srv.GetCurrentPosj)
        return prepare.numeric(result.pos, (6,), "current joints")

    def move(self, target):
        if not self.allow_move:
            raise RuntimeError("Motion disabled")
        self.request("motion/move_joint", self.services.MoveJoint, timeout=45.,
                     pos=target.tolist(), vel=SPEED, acc=ACCEL, time=0., radius=0.,
                     mode=0, blend_type=0, sync_type=0)


def move_once(robot, arm, table, reference, start, target):
    now = robot.stationary()
    if not close_to(now, start) or not close_to(now, reference):
        raise RuntimeError("Joints changed before move")
    checked_tcp(arm, table, now, robot.fk)
    print(f"STEP 0 | moving to {target} deg", flush=True)
    robot.move(target)
    time.sleep(.3)
    actual = robot.stationary()
    if not close_to(actual, target):
        raise RuntimeError("Controller did not reach startup target")
    checked_tcp(arm, table, actual, robot.fk)


def home_path(robot, arm, table, start):
    path, home = sample_path(arm, table, start, HOME, robot.fk)
    if home[2, 2] > -.98:
        raise ValueError("Unexpected tool direction at manual home")
    return path


def preview_home(robot, arm, table, out, start, *, follow=False, block=False, center=False):
    """Save only a preview. A separate command must supply the reviewed CSV."""
    path = home_path(robot, arm, table, start)
    review = out / "home.csv"
    report(path, review)
    print(f"Check only. No motion requested. Home path: {review}")
    print("After checking the path and clearance on site, this command MOVES the arm to HOME only:")
    print(f"./step123.sh --return-home {quote(str(review))}")
    flags = " --center-held" if center else " --follow-held" if follow else ""
    if block:
        flags += " --block"
    print("After HOME is confirmed, start the physical +Y turn separately with "
          f"./step123.sh --move-from-home{flags}")


def home_stage(robot, arm, table, out, reviewed=None):
    """Check the current-to-home segment, or return to HOME only. Never turn here."""
    start = robot.stationary()
    if close_to(start, HOME):
        print("Already at manual home. No move requested.")
        return
    if reviewed is None:
        preview_home(robot, arm, table, out, start)
        return
    with reviewed.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != PATH_FIELDS:
            raise ValueError("Expected a --check-home CSV")
        prior = np.array(list(reader), dtype=float)
    if (prior.ndim != 2 or prior.shape[1] != len(PATH_FIELDS) or len(prior) < 2 or
            not np.isfinite(prior).all() or not np.array_equal(prior[-1, :6], HOME)):
        raise ValueError("Invalid home check. Run ./step123.sh --check-home")
    if not close_to(start, prior[0, :6]):
        raise ValueError("Start differs from the checked pose. Run ./step123.sh --check-home again")
    path = home_path(robot, arm, table, start)
    # A saved check is only a reference. Neither the trajectory nor the command
    # target is taken from the file. Recompute from the current measured pose.
    if (prior.shape != path.shape or not np.allclose(prior, path, rtol=0,
            atol=[TOLERANCE] * 6 + [1.] * 3 + [.01] * 3)):
        raise ValueError("Home path changed. Run ./step123.sh --check-home again")
    report(path, out / "home_recheck.csv")
    move_once(robot, arm, table, prior[0, :6], start, HOME)
    print("Manual home reached. Stopping here. No +Y turn or camera capture.")
    print("For the physical +Y turn and STEP 5-7, run ./step123.sh --move-from-home")


def turn_from_home(robot, arm, table, target, report_path=None):
    """Only enter the turn from home. An already reached +Y pose needs no motion."""
    start = robot.stationary()
    if close_to(start, target):
        print("Already at the +Y target. Skipping the turn.")
        return
    if not close_to(start, HOME):
        raise ValueError(f"Not at manual home {HOME}. Current {start.round(2)}. "
                         "No automatic homing. Check without moving: ./step123.sh --check-home")
    path = check_path(arm, table, start, target, robot.fk)
    if report_path is not None:
        report(path, report_path)
    move_once(robot, arm, table, HOME, start, target)


def require_start(q, target, move_from_home):
    """Reject a wrong starting pose before opening cameras or loading the models."""
    if close_to(q, target):
        return
    if close_to(q, HOME):
        if move_from_home:
            return
        raise ValueError("STEP 0 | At manual home. --observe cannot move the arm. "
                         "After checking the path, start the physical +Y turn and STEP 5-7 "
                         "with ./step123.sh --move-from-home")
    raise ValueError(f"STEP 0 | Neither manual home nor the +Y target. Current {q.round(2)} deg. "
                     "No motion requested. Check the return path with ./step123.sh --check-home")


def log_position(out, stage, q, tcp):
    path = out / "startup.csv"
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(["stage", *PATH_FIELDS])
        writer.writerow([stage, *q, *(1000 * tcp[:3, 3]), *tcp[:3, 2]])
    print(f"STEP 0 | {stage} | joints {q.round(3)} deg | TCP {(tcp[:3, 3]*1000).round(1)} mm",
          flush=True)


def verify_observation_pose(robot, arm, table, target, measured):
    """Check the captured reference and the latest stationary reading against the same goal."""
    reference = np.rad2deg(measured["joint_reference"][:, 0])
    q = robot.stationary()
    if not (close_to(reference, target) and close_to(q, target) and close_to(q, reference)):
        raise RuntimeError(f"STEP 0 | +Y pose not confirmed within {TOLERANCE} deg. "
                           f"Target {target}, captured {reference.round(3)}, current {q.round(3)}")
    tcp = checked_tcp(arm, table, q, robot.fk)
    if (np.linalg.norm(measured["T_base_tcp"][:3, 3] - tcp[:3, 3]) > .001 or
            prepare.rotation_error(measured["T_base_tcp"], tcp) > .1):
        raise RuntimeError("STEP 0 | Captured TCP and controller FK disagree")
    return q, tcp


def preflight_rgb(model_dir):
    """Check local prerequisites without loading networks or running inference."""
    from rgb_models import DEFAULT_DIR, model_paths
    from rgb_target import BACKBONE, HEAD
    for name in ("torch", "ultralytics", "onnxruntime"):
        if find_spec(name) is None:
            raise ImportError(f"Missing RGB dependency: {name}")
    for path in (*model_paths(model_dir or DEFAULT_DIR), BACKBONE, HEAD):
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or unreadable model: {path}")


def preflight_follow(*, stream=False):
    """Resolve live dependencies before a turn. No controller is created here."""
    import dsr_msgs2.srv as services
    from follow_driver import ENDPOINTS
    from live_observe import observe_live
    for service in ENDPOINTS:
        if not hasattr(services, service):
            raise ImportError(f"Missing dsr_msgs2.srv.{service} for live tracking")
    if stream:
        from dsr_msgs2.msg import ServolStream   # noqa: F401
    return observe_live


def load_rgb(model_dir):
    import cv2
    from rgb_models import Models, DEFAULT_DIR
    from rgb_observe import observe
    from rgb_target import Target
    cv2.setNumThreads(1)
    models = Models(model_dir or DEFAULT_DIR)
    models.target = Target()
    print(f"RGB | YOLO pose + YOLO26s + fruit on {models.device}, NanoTrack ready", flush=True)
    return models, observe


def capture_pose(node, handeye, table, *, rgb=False):
    # No pad measurement is needed here. Reference the observation volume to the TCP.
    readings = prepare.capture(node)
    matrices = prepare.build(handeye, [0., 0., 0.], *readings)
    if not table.contains(matrices["T_base_tcp"][:3, 3]):
        raise ValueError("Measured TCP outside table or below floor")
    measured = prepare.apple_profile(matrices, "+Y")
    if rgb:
        measured["observation"] = prepare.RGB_OBSERVATION.copy()
        measured["T_base_color"] = matrices["T_base_tcp"] @ prepare.rigid(handeye, "handeye")
        measured["rgb_tracking"] = 1
    else:
        measured["held_only"] = 1
    measured["tcp_workspace"] = vars(table)
    return measured


def check_rate(inputs, spin):
    """Require 60 Hz synchronized RGB-D. A few lost exposures do not change the median."""
    stamps = []
    while len(stamps) < 31:
        frame = inputs.take()
        if frame is None:
            spin()
        else:
            stamps.append(frame[0])
    rate = 1e9/np.median(np.diff(stamps))
    print(f"Camera {rate:.0f} Hz", flush=True)
    if rate < MIN_CAMERA_HZ:
        raise RuntimeError(f"Camera runs at {rate:.0f} Hz. 60 Hz is required. Restart it with "
                           "rgb_camera.color_profile:=848x480x60 depth_module.depth_profile:=848x480x60")


def check_camera(node, handeye, expected, *, rgb=False):
    """Check the actual streams and the predicted camera orientation before turning."""
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.wait_for_message import wait_for_message
    from sensor_msgs.msg import CameraInfo, Image, JointState
    for message, topic in ((CameraInfo, "/camera/depth/camera_info"),
                           (Image, "/camera/depth/image_rect_raw"),
                           (JointState, "/dsr01/joint_states")):
        ok, msg = wait_for_message(message, node, topic, qos_profile=qos_profile_sensor_data,
                                   time_to_wait=3.)
        if not ok:
            raise RuntimeError(f"Missing {topic}")
        if message is JointState:
            if not all(f"joint_{i}" in msg.name for i in range(1, 7)):
                raise RuntimeError("Expected six arm joints")
        elif msg.header.frame_id != "camera_depth_optical_frame":
            raise RuntimeError(f"Unexpected optical frame on {topic}")
        elif message is Image and (msg.encoding != "16UC1" or msg.is_bigendian):
            raise RuntimeError("Expected little-endian 16UC1 depth")
    actual = prepare.build(handeye, [0., 0., 0.], *prepare.capture(node))
    if rgb:
        from rgb_input import Inputs
        import rclpy
        # Verify real synchronized pairs, their rate and the reference joints before any turn.
        probe = rclpy.create_node("wrist_rgb_probe")
        try:
            inputs = Inputs(probe, actual["joint_reference"])
            check_rate(inputs, lambda: rclpy.spin_once(probe, timeout_sec=.01))
        finally:
            probe.destroy_node()
    predicted = expected @ actual["T_tcp_depth"]
    print("Camera forward now", actual["T_base_depth"][:3, 2].round(4),
          "at target", predicted[:3, 2].round(4))
    if predicted[1, 2] < .95 or predicted[2, 1] > -.95:
        raise ValueError("Check the camera mounting and calibration")
    return actual


def separate_detection(args):
    """Modes that can follow the apple at 60 Hz with hand and fruit detection on another thread."""
    live = any(getattr(args, name, False) for name in ("follow_held", "center_held", "block_tcp"))
    return not args.depth_only and bool(getattr(args, "auto_arm_once", False) or
                                        (args.observe or args.move_from_home) and not live)


def validate_follow(args):
    follow = getattr(args, "follow_held", False) is True
    block = getattr(args, "block", False) is True
    center = getattr(args, "center_held", False) is True
    pad = getattr(args, "preview_pad_mm", None)
    if getattr(args, "auto_arm_once", False) and not getattr(args, "block_tcp", False):
        raise ValueError("--auto-arm-once requires --move-from-home --block-tcp")
    track, limits = getattr(args, "track_contact", False), getattr(args, "track_limits", None)
    rehearsal = getattr(args, "rehearse_contact", False)
    if track and rehearsal:
        raise ValueError("--track-contact cannot be combined with --rehearse-contact")
    if track and (not getattr(args, "auto_arm_once", False) or getattr(args, "async_pose", None) is False):
        raise ValueError("--track-contact requires --move-from-home --block-tcp --auto-arm-once with asynchronous pose")
    if rehearsal and (not args.move_from_home or args.depth_only or follow or center or block or pad is not None
                      or getattr(args, "block_tcp", False) or getattr(args, "smooth", None) is not None):
        raise ValueError("--rehearse-contact requires --move-from-home and no other tracking options")
    delay = getattr(args, "track_delay_ms", None)
    if limits is not None or delay is not None:
        if not (track or rehearsal):
            raise ValueError("--track-limits and --track-delay-ms require --track-contact or --rehearse-contact")
        check_limits(*(limits or (SPEED_MM_S, ACCEL_MM_S2)), DELAY_MS if delay is None else delay)
    if getattr(args, "async_pose", None) and not separate_detection(args):
        raise ValueError("--async-pose requires stationary RGB observation or "
                         "--move-from-home --block-tcp --auto-arm-once")
    if getattr(args, "contact_fit", False) and (not args.observe or args.depth_only):
        raise ValueError("--contact-fit requires stationary RGB --observe")
    if getattr(args, "block_tcp", False) and (
            not args.move_from_home or args.observe or args.headless or args.depth_only
            or center or follow or block or getattr(args, "smooth", None) is not None
            or pad is not None or getattr(args, "preview_tcp", False)
            or getattr(args, "standby_xz_mm", None) is not None):
        raise ValueError("--block-tcp requires --move-from-home with RGB window and no other tracking options")
    if getattr(args, "preview_tcp", False) and (
            not args.observe or args.depth_only or args.move_from_home or follow or block or center
            or pad is not None or getattr(args, "standby_xz_mm", None) is not None):
        raise ValueError("--preview-tcp requires stationary RGB --observe without pad or motion options")
    if pad is None and getattr(args, "standby_xz_mm", None) is not None:
        raise ValueError("--standby-xz-mm requires --preview-pad-mm")
    if pad is not None:
        if not np.isfinite(pad) or pad <= 0:
            raise ValueError("--preview-pad-mm requires a finite positive radius in mm")
        if (not (args.observe or args.move_from_home) or args.depth_only
                or follow or block or center or getattr(args, "smooth", None) is not None):
            raise ValueError("--preview-pad-mm requires stationary RGB --observe or --move-from-home")
    if center and (follow or block):
        raise ValueError("--center-held cannot be combined with --follow-held or --block")
    if block and not follow:
        raise ValueError("--block requires --follow-held")
    if follow or center:
        flag = "--center-held" if center else "--follow-held"
        if (not args.move_from_home or args.observe or args.check or args.offline
                or args.check_home or args.return_home is not None):
            raise ValueError(f"{flag} requires --move-from-home")
        if args.headless or args.depth_only:
            raise ValueError(f"{flag} requires the RGB window. Omit --headless and --depth-only")
    return follow, block, center


def run(args):
    follow, block, center = validate_follow(args)
    tcp_only = getattr(args, "block_tcp", False)
    auto_arm_once = getattr(args, "auto_arm_once", False)
    rehearsal = getattr(args, "rehearse_contact", False)
    delay = getattr(args, "track_delay_ms", None)
    limits = (*(getattr(args, "track_limits", None) or (SPEED_MM_S, ACCEL_MM_S2)), DELAY_MS if delay is None else delay)
    live = follow or center or tcp_only or rehearsal
    table, target = load_setup(ROOT / "config/start_y.yml")
    preview = {}
    fast = {}
    if getattr(args, "async_pose", None) is not False and separate_detection(args):
        fast["async_pose"] = True
    preview.update(fast)
    if getattr(args, "contact_fit", False):
        preview["contact_fit"] = True
    if getattr(args, "preview_tcp", False):
        preview["preview_tcp"] = True
    if getattr(args, "preview_pad_mm", None) is not None:
        preview["preview_pad_mm"] = args.preview_pad_mm
        standby = getattr(args, "standby_xz_mm", None)
        if standby is not None:
            x, z = standby
            if not (np.isfinite(standby).all() and table.x_min_m <= x*.001 <= table.x_max_m
                    and z*.001 >= table.z_min_m):
                raise ValueError("--standby-xz-mm must be finite and inside the TCP workspace")
            preview["standby_xz_mm"] = standby
    arm = Arm(args.urdf)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix="step123-", dir=runs))
    print(f"Output {out}", flush=True)
    if args.offline:
        report(check_path(arm, table, HOME, target), out / "urdf.csv")
        return 0
    import rclpy
    observer = ROOT / "build/ros/wrist_observe"
    home_only = args.check_home or args.return_home is not None
    start_view = args.move_from_home or args.observe
    rgb = not args.depth_only
    handeye = args.handeye
    if live:
        # The live loop must be able to request a stop before ROS shuts down.
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    else:
        rclpy.init(args=[])
    telemetry = None
    try:
        if tcp_only:
            from tcp_telemetry import Telemetry
            telemetry = Telemetry(out)
            telemetry.start()
        node = rclpy.create_node("wrist_start_y")
        try:
            robot = Controller(node, allow_move=args.return_home is not None)
            if home_only:
                home_stage(robot, arm, table, out, args.return_home)
                return 0
            q = robot.stationary()
            current = robot.fk(q)
            at_home, at_goal = close_to(q, HOME), close_to(q, target)
            log_position(out, "INITIAL", q, current)
            print("At home:", at_home, "at +Y target:", at_goal,
                  "inside workspace:", bool(table.contains(current[:3, 3])))
            if start_view:
                if args.move_from_home and not (at_home or at_goal):
                    print("STEP 0 | Outside HOME and +Y. No motion or tracking started. "
                          "Checking the return path only.")
                    preview_home(robot, arm, table, out, q, follow=follow, block=block, center=center)
                    return 2
                require_start(q, target, args.move_from_home)
                if rgb:
                    if handeye is None:
                        handeye = RGB_HANDEYE
                    action = "HOME -> +Y (physical turn)" if at_home else "Already at +Y (no turn)"
                    print(f"STEP 0 | {action} | handeye {handeye}", flush=True)
                    if rehearsal:
                        print("PHYSICAL startup, then four short PHYSICAL contact moves without an apple. "
                              f"Up to {limits[0]:.0f} mm/s, {limits[1]:.0f} mm/s^2, 100 mm.", flush=True)
                    elif auto_arm_once:
                        print("PHYSICAL startup, then ONE automatic TCP block after +Y and six stable "
                              "HELD frames. No key required. SPACE cancels in the live window.", flush=True)
                    elif tcp_only:
                        print("PHYSICAL startup motion may begin before R. After +Y, press R to enable "
                              "one fixed-Y TCP block. No held movement.", flush=True)
                    elif center:
                        print("STEP 7 | PHYSICAL centering by rotating about a fixed TCP. "
                              "Automatic after six valid HELD frames. No blocking.", flush=True)
                    elif follow:
                        mode = "following and blocking" if block else "held tracking only"
                        print(f"STEP 7 | PHYSICAL {mode}. Automatic follow after six stable HELD frames.",
                              flush=True)
                    else:
                        print("STEP 1-7 | Track the apple, then simulate TCP following and interception. No strike.", flush=True)
                if not handeye:
                    raise ValueError("Specify the installed wrist calibration with --handeye or HAND_EYE")
                if not rehearsal and not args.headless and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
                    if live:
                        flag = "--block-tcp" if tcp_only else "--center-held" if center else "--follow-held"
                        raise RuntimeError(f"{flag} requires a display for the live controls")
                    raise RuntimeError("Display not available. Use --headless for console output")
                if rgb:
                    preflight_rgb(args.model_dir)
                    if live:
                        observe_live = preflight_follow(stream=rehearsal or getattr(args, "track_contact", False))
                elif not os.access(observer, os.X_OK):
                    raise RuntimeError(f"Build the ROS observer first: {observer}")
            else:
                report(check_path(arm, table, HOME, target, robot.fk), out / "controller.csv")
            if handeye:
                calibration = np.load(handeye, allow_pickle=False)
                prepare.rigid(calibration, "handeye")
                expected = current if args.observe else robot.fk(target)
                actual = check_camera(node, calibration, expected, rgb=rgb)
                if (np.linalg.norm(actual["T_base_tcp"][:3, 3] - current[:3, 3]) > .001 or
                        prepare.rotation_error(actual["T_base_tcp"], current) > .1):
                    raise ValueError("Check stationarity, active TCP and 228 mm extension")
            if not start_view:
                print("Check only. No motion requested.")
                if not at_home and not at_goal:
                    print("Manual home required. Inspect the return path with ./step123.sh --check-home")
                return 0 if at_home or at_goal else 2
            if args.move_from_home and at_home:
                # Only the HOME branch gets a motion client. It rechecks stationarity and mode.
                robot = Controller(node, allow_move=True)
                turn_from_home(robot, arm, table, target, out / "controller.csv")
            measured = capture_pose(node, calibration, table, rgb=rgb)
            q, tcp = verify_observation_pose(robot, arm, table, target, measured)
            log_position(out, "+Y READY", q, tcp)
            prepare.write_yaml(out / "pose.yml", measured)
            if rgb:
                view = prepare.RGB_OBSERVATION
                print(f"RGB apple view | forward {view['near_m']:.2f}..{view['far_m']:.2f} m | "
                      f"side +/-{view['half_width_m']:.2f} m | "
                      f"height {view['min_height_m']:.2f}..{view['max_height_m']:.2f} m")
                models, observe = load_rgb(args.model_dir)
                # Loading the networks can take seconds. Reject drift during that interval.
                q, tcp = verify_observation_pose(robot, arm, table, target, measured)
                log_position(out, "+Y RECHECKED", q, tcp)
        finally:
            node.destroy_node()
        if rehearsal:
            from live_observe import rehearse_live
            return rehearse_live(measured, out, arm, limits)
        if center:
            return observe_live(models, measured, out, arm, block=False, center_mode=True)
        if tcp_only:
            options = {"auto_arm_once": True, **fast} if auto_arm_once else {}
            if getattr(args, "track_contact", False):
                options["track_contact"] = limits
            return observe_live(models, measured, out, arm, block=True, tcp_only=True, **options)
        if follow:
            return observe_live(models, measured, out, arm, block=block)
        if rgb:
            return observe(models, measured, out, args.headless, args.seconds, **preview)
    finally:
        try:
            if telemetry is not None:
                telemetry.close()
        finally:
            rclpy.try_shutdown()
    print("STEP 1–3 | Keep the scene empty until 'Background captured'.", flush=True)
    command = [str(observer), "--ros-args", "-p", f"geometry:={out}/pose.yml",
               "-p", f"out:={out}/data", "-p", f"show_steps:={str(not args.headless).lower()}"]
    return subprocess.run(command).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="URDF preview, no ROS")
    modes.add_argument("--check", action="store_true", help="read controller and check path (default)")
    modes.add_argument("--check-home", action="store_true",
                       help="check current pose to manual home and save home.csv without moving")
    modes.add_argument("--return-home", type=Path, metavar="HOME_CSV",
                       help="REQUEST PHYSICAL MOTION to manual home only, using a reviewed --check-home CSV")
    modes.add_argument("--observe", action="store_true", help="require the configured +Y pose, never move")
    modes.add_argument("--move-from-home", action="store_true",
                       help="REQUEST PHYSICAL MOTION from home to +Y, then run RGB STEP 1-7 by default. "
                            "At other poses outside +Y, only preview the return to home")
    parser.add_argument("--follow-held", action="store_true",
                        help="Enable PHYSICAL held-apple tracking with --move-from-home. "
                             "Follow automatically after six stable HELD frames")
    parser.add_argument("--center-held", action="store_true",
                        help="With --move-from-home, PHYSICALLY rotate about a fixed TCP to center "
                             "the apple automatically after six valid HELD frames. "
                             "Incompatible with --follow-held and --block")
    parser.add_argument("--block-tcp", action="store_true",
                        help="PHYSICAL --move-from-home startup, then R enables one fixed-Y TCP block "
                             "after release. No held movement or swing")
    parser.add_argument("--auto-arm-once", action="store_true",
                        help="PHYSICAL --move-from-home --block-tcp only. After +Y, prepare one throw "
                             "without R. SPACE cancels. No automatic rearming")
    parser.add_argument("--track-contact", action="store_true",
                        help="With --move-from-home --block-tcp --auto-arm-once, PHYSICALLY move the TCP to the "
                             "estimated contact while the apple flies, correcting it with every image")
    parser.add_argument("--rehearse-contact", action="store_true",
                        help="With --move-from-home, PHYSICALLY make four short contact moves without an apple. "
                             "Measures command delay, speed and error. Keep people away")
    parser.add_argument("--track-limits", nargs=2, type=float, metavar=("MM_S", "MM_S2"),
                        help=f"speed and acceleration of contact moves, default {SPEED_MM_S:.0f} {ACCEL_MM_S2:.0f}")
    parser.add_argument("--track-delay-ms", type=float,
                        help=f"command delay from --rehearse-contact, default {DELAY_MS:.0f}. The arm rests before contact "
                             "only if the real delay is not longer")
    parser.add_argument("--async-pose", action=argparse.BooleanOptionalAction,
                        help="Track at camera rate with pose and fruit detection on a separate thread. "
                             "On by default for stationary RGB observation and --auto-arm-once")
    parser.add_argument("--contact-fit", action="store_true",
                        help="RGB --observe only. Find the contact from free fall, weighting pixel directions "
                             "and depth separately. Never moves the arm")
    parser.add_argument("--block", action="store_true",
                        help="Also enable PHYSICAL blocking after release. Requires --follow-held")
    parser.add_argument("--headless", action="store_true", help="no observation window")
    parser.add_argument("--depth-only", action="store_true", help="legacy C++ STEP 1–3 with empty background")
    parser.add_argument("--preview-tcp", action="store_true",
                        help="RGB --observe only, simulate stopping the TCP at the ball with fixed Y and wrist")
    parser.add_argument("--preview-pad-mm", type=float, metavar="RADIUS",
                        help="stationary RGB simulation with a circular pad of this radius in mm")
    parser.add_argument("--standby-xz-mm", nargs=2, type=float, metavar=("X", "Z"),
                        help="virtual standby TCP in base mm during HELD. Requires --preview-pad-mm")
    parser.add_argument("--model-dir", type=Path, help="directory containing the trusted fruit best.pt")
    parser.add_argument("--seconds", type=float, help="limit stationary RGB --observe time in seconds")
    parser.add_argument("--handeye", type=Path, default=os.getenv("HAND_EYE") or None,
                        help=f"wrist calibration file (overrides HAND_EYE, RGB fallback {RGB_HANDEYE})")
    parser.add_argument("--urdf", type=Path, default=os.getenv("M0609_URDF"))
    args = parser.parse_args()
    if args.seconds is not None and (not args.observe or args.depth_only or
                                     not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds requires RGB --observe and a finite positive duration")
    if args.model_dir and (args.depth_only or not (args.observe or args.move_from_home)):
        parser.error("--model-dir requires RGB --observe or --move-from-home")
    try:
        validate_follow(args)
        if not args.urdf:
            from ament_index_python.packages import get_package_share_directory
            args.urdf = Path(get_package_share_directory("dsr_description2")) / "urdf/m0609.urdf"
        return run(args)
    except (ValueError, OSError, ImportError, RuntimeError, LookupError, yaml.YAMLError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
