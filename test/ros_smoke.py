"""Exercise the observer with a simulated +X ball or +Y apple in localhost-only ROS domains."""

import argparse
from array import array
import csv
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from types import SimpleNamespace
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare

os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState


ANGLES = np.array([-1., 2., 111., -3., -23., 92.])


def reference(path, apple, held_only=False):
    # Synthetic fixture for the live-mode guard. No ROS service calls.
    handeye = np.diag([-1., -1., 1., 1.])
    handeye[:3, 3] = [31, 80, -206]
    ext = SimpleNamespace(rotation=np.eye(3).ravel(), translation=[.015, 0., 0.])
    # With a 228 mm flange offset along +Y, the TCP is at (380, 230, 550) mm.
    pose = ([380., 2., 550., 90., 90., 90.] if apple else
            [472., 0., 400., 0., 90., 90.], ANGLES)
    matrices = prepare.build(handeye, [0., 0., 0.], pose, ext, pose)
    if apple:
        matrices = prepare.apple_profile(matrices, "+Y")
        matrices["tcp_workspace"] = prepare.tcp_workspace_mm([0, 580, -300, 300, 20])
        if held_only:
            matrices["held_only"] = 1
    prepare.write_yaml(path, matrices)



FRAME = "camera_depth_optical_frame"
WIDTH, HEIGHT = 848, 480


def depth_image(path):
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != (HEIGHT, WIDTH) or depth.dtype != "uint16":
        raise ValueError(f"Expected 848x480 uint16 depth at {path}")
    msg = Image(width=WIDTH, height=HEIGHT, encoding="16UC1", step=2 * WIDTH,
                data=array("B", depth.astype("<u2", copy=False).tobytes()))
    msg.header.frame_id = FRAME
    return msg


def replay(node, process, background, frames, moved, held_only):
    previews = []
    tracked = []
    node.create_subscription(PointStamped, "/wrist_block/preview", previews.append,
                             qos_profile_sensor_data)
    node.create_subscription(PointStamped, "/wrist_block/tracked_object", tracked.append,
                             qos_profile_sensor_data)
    image_pub = node.create_publisher(Image, "/camera/depth/image_rect_raw", 2)
    info_pub = node.create_publisher(CameraInfo, "/camera/depth/camera_info", 2)
    arm_pub = node.create_publisher(JointState, "/dsr01/joint_states", 2)
    info = CameraInfo(width=WIDTH, height=HEIGHT, distortion_model="plumb_bob")
    info.header.frame_id = FRAME
    info.k = [430., 0., 423.5, 0., 430., 239.5, 0., 0., 1.]
    info.p = [430., 0., 423.5, 0., 0., 430., 239.5, 0., 0., 0., 1., 0.]
    info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
    arm = JointState(name=[f"joint_{i}" for i in range(1, 7)],
                     position=np.deg2rad(ANGLES).tolist(), velocity=[0.] * 6, effort=[0.] * 6)

    deadline = time.monotonic() + 10.
    while not (all(p.get_subscription_count() for p in (image_pub, info_pub, arm_pub))
               and (held_only or node.count_publishers("/wrist_block/preview"))):
        if process.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("Observer exited or ROS discovery timed out")
        rclpy.spin_once(node, timeout_sec=0.05)

    def check_publishers():
        if held_only:
            for topic in ("/wrist_block/preview", "/wrist_block/tracked_object"):
                if node.count_publishers(topic):
                    raise AssertionError(f"Held-only observer advertised {topic}")

    # Exercise the 100 ms held-only sensor limit with 55 ms of camera latency.
    # Joint observations still report the current time.
    latency_ns = 55_000_000 if held_only else 0

    def publish(image, ns):
        check_publishers()
        info.header.stamp = image.header.stamp = Time(nanoseconds=ns).to_msg()
        arm.header.stamp = node.get_clock().now().to_msg() if held_only else image.header.stamp
        arm_pub.publish(arm)
        info_pub.publish(info)
        image_pub.publish(image)
        rclpy.spin_once(node, timeout_sec=0.)

    for _ in range(20):
        publish(background, node.get_clock().now().nanoseconds - latency_ns)
        time.sleep(1 / (30 if held_only else 60))
    if process.poll() is not None:
        raise RuntimeError("Observer exited during background capture")
    if moved:
        arm.position[0] += 0.1
    start = time.monotonic()
    t0 = node.get_clock().now().nanoseconds - latency_ns
    for t, image in frames:
        time.sleep(max(0., start + t - time.monotonic()))
        publish(image, t0 + round(t * 1e9))
    deadline = time.monotonic() + 0.4
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
    check_publishers()
    return previews, tracked, t0


def check_held_only(output):
    with (output / "decisions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    phases = [s for s, _ in groupby(r["state"] for r in rows)]
    # The publisher sends extra blank frames while discovery and warmup finish.
    if phases[:1] == ["waiting_person"]:
        phases.pop(0)
    if phases != ["waiting_ball", "acquiring", "held", "track_lost", "waiting_ball"]:
        raise AssertionError(f"Unexpected held-only states {phases}")
    if (output / "plan.csv").exists() or any(r["target_x"] or r["contact_s"] for r in rows):
        raise AssertionError("Held-only observer estimated a contact or created a plan")
    with (output / "frames.csv").open() as stream:
        ages = {r["stamp_s"]: float(r["now_s"]) - float(r["stamp_s"])
                for r in csv.DictReader(stream)}
    if not all(.050 < ages[r["stamp_s"]] <= .100 for r in rows if r["state"] == "held"):
        raise AssertionError("Expected acquisition with 50–100 ms camera latency")


def run(args, domain, background, frames, truth, label):
    moved = label == "moved"
    held_only = label == "held_only"
    output = args.out / label
    os.environ["ROS_DOMAIN_ID"] = str(domain)
    fixture = args.out / ("fixture_held.yml" if held_only else "fixture.yml")
    command = [str(args.exe.resolve()), "--ros-args", "-p", "geometry:=" + str(fixture.resolve()),
               "-p", f"out:={output.resolve()}"]
    rclpy.init(args=[])
    node = rclpy.create_node(f"wrist_smoke_{label}")
    try:
        with (args.out / f"{label}.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                previews, tracked, t0 = replay(node, process, background, frames, moved, held_only)
                status = process.poll()
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()
    decisions = output / "decisions.csv"
    stopped = decisions.exists() and "arm_moved" in decisions.read_text()
    points = [[m.point.x, m.point.y, m.point.z] for m in previews]
    expected = truth["target_m"]
    contact = [(Time.from_msg(m.header.stamp).nanoseconds - t0) / 1e9 for m in previews]
    samples = [(Time.from_msg(m.header.stamp).nanoseconds - t0) / 1e9 for m in tracked]
    result = dict(domain=domain, previews_m=points, status_before_shutdown=status,
                  arm_moved=stopped, frames=[m.header.frame_id for m in previews], contact_s=contact,
                  tracked_samples=len(samples))
    (args.out / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(label, result, flush=True)
    if held_only:
        if points or tracked or status is not None or process.returncode != 0:
            raise AssertionError("Held-only observer published a point or exited unexpectedly")
        check_held_only(output)
    elif moved:
        if points or tracked or not stopped:
            raise AssertionError("Observer did not reject the moving wrist")
    elif (status not in (None, 0) or len(points) != 1 or result["frames"] != ["base_link"]
          or not math.dist(points[0], expected) <= 0.03 or abs(contact[0] - truth["contact_s"]) > .010):
        raise AssertionError(f"Expected one preview within 30 mm of {expected}")
    elif truth["case"] == "throw":
        if not (samples and .19 <= samples[0] < .40 and samples[-1] > .80 and
                all(m.header.frame_id == "base_link" for m in tracked) and
                all(a < b for a, b in zip(samples, samples[1:]))):
            raise AssertionError("Expected continuous tracking before and after the preview")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "out", "input"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    truth = json.loads((args.input / "truth.json").read_text())
    apple = truth["case"] == "throw" and truth.get("side") == "pos"
    if truth["case"] != "offset" and not apple:
        raise ValueError("Use simulate.py --case offset or throw_scene.py --case throw --side pos")
    reference(args.out / "fixture.yml", apple)
    background = depth_image(args.input / "background.png")
    with (args.input / "frames.csv").open() as source:
        frames = [(float(r["stamp_s"]), depth_image(args.input / r["file"]))
                  for r in csv.DictReader(source)]

    # Never join the configured robot graph or use inherited discovery peers.
    for key in ("ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER",
                "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"):
        os.environ.pop(key, None)
    os.environ.update(ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
                      SKIP_DEFAULT_XML="1", ROS_LOG_DIR=str(args.out.resolve() / "ros"))
    domains = random.SystemRandom().sample(range(30, 100), 3 if apple else 2)
    for domain, label in zip(domains, ("stationary", "moved")):
        run(args, domain, background, frames, truth, label)
    if apple:
        reference(args.out / "fixture_held.yml", apple, held_only=True)
        # Subsample the 90 Hz recording at 30 Hz, retaining exposure timestamps.
        run(args, domains[2], background, frames[::3], truth, "held_only")
    recorded = args.out / "stationary"
    saved = args.out / "replay"
    subprocess.run([args.exe.resolve().with_name("wrist_replay"), recorded,
                    recorded / "camera.yml", recorded / "geometry.yml", saved], check=True)
    if (recorded / "plan.csv").read_bytes() != (saved / "plan.csv").read_bytes():
        raise AssertionError("Recorded frames and latency must reproduce the observed plan")


if __name__ == "__main__":
    main()
