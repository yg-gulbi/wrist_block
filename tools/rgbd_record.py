"""Record color and aligned depth with exposure stamps, to run the recognition again later. Never moves the robot.

A folder holds color.bin (JPEG), depth.bin (16-bit PNG, lossless, mm), index.csv (where each image is),
joints.csv and camera.json. It runs in its own process so that the control loop is not slowed down.
The images show people. Keep them out of the repository.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import signal
from time import monotonic, time_ns

import cv2
import numpy as np

COLOR, DEPTH = "/camera/color/image_raw", "/camera/aligned_depth_to_color/image_raw"
MAX_WAITING = 180          # About 1.5 s of images. More are dropped and counted.
MIN_FREE_GB = 20.


def encode(kind, data, encoding, height, width, step):
    if kind == "color":
        image = np.frombuffer(data, np.uint8).reshape(height, step)[:, :3*width].reshape(height, width, 3)
        if encoding == "rgb8":
            image = image[:, :, ::-1]
        elif encoding != "bgr8":
            raise ValueError(f"Unexpected color encoding {encoding}")
        ok, code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        if encoding not in ("16UC1", "mono16"):
            raise ValueError(f"Unexpected depth encoding {encoding}")
        image = np.frombuffer(data, np.uint16).reshape(height, step//2)[:, :width]
        ok, code = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Could not encode {kind}")
    return code.tobytes()


class Writer:
    def __init__(self, out):
        self.out = out
        self.files = {kind: (out/f"{kind}.bin").open("xb") for kind in ("color", "depth")}
        self.index_file = (out/"index.csv").open("x", newline="", buffering=1)
        self.index = csv.writer(self.index_file)
        self.index.writerow(("kind", "stamp_ns", "received_ns", "offset", "size"))
        self.waiting, self.pool = deque(), ThreadPoolExecutor(4)
        self.saved, self.dropped = Counter(), Counter()

    def add(self, kind, stamp, received, *image):
        if len(self.waiting) >= MAX_WAITING:
            self.dropped[kind] += 1
            return
        self.waiting.append((kind, stamp, received, self.pool.submit(encode, kind, *image)))

    def write(self, *, all=False):
        while self.waiting and (all or self.waiting[0][3].done()):
            kind, stamp, received, job = self.waiting.popleft()
            code, stream = job.result(), self.files[kind]
            offset = stream.tell()
            stream.write(code)
            self.index.writerow((kind, stamp, received, offset, len(code)))
            self.saved[kind] += 1

    def close(self):
        try:
            self.write(all=True)
        finally:
            self.pool.shutdown()
            for stream in (*self.files.values(), self.index_file):
                stream.close()


class Reader:
    """Pairs of the same exposure: stamp_ns, BGR, depth in mm."""

    def __init__(self, folder):
        self.folder = Path(folder)
        rows = dict(color={}, depth={})
        with (self.folder/"index.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                rows[row["kind"]][int(row["stamp_ns"])] = int(row["offset"]), int(row["size"])
        self.rows, self.stamps = rows, sorted(rows["color"].keys() & rows["depth"].keys())
        path = self.folder/"camera.json"
        self.camera = json.loads(path.read_text()) if path.exists() else None

    def __len__(self):
        return len(self.stamps)

    def image(self, kind, stamp):
        offset, size = self.rows[kind][stamp]
        with (self.folder/f"{kind}.bin").open("rb") as stream:
            stream.seek(offset)
            code = np.frombuffer(stream.read(size), np.uint8)
        image = cv2.imdecode(code, cv2.IMREAD_COLOR if kind == "color" else cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Damaged {kind} image {stamp}")
        return image

    def __iter__(self):
        for stamp in self.stamps:
            yield stamp, self.image("color", stamp), self.image("depth", stamp)


def record(out, seconds=None):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo, Image, JointState

    os.nice(10)              # The control program goes first.
    out.mkdir(parents=True)
    stop = []
    for name in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(name, lambda *_: stop.append(1))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("wrist_rgbd_record", enable_rosout=False, start_parameter_services=False)
    writer, begun = Writer(out), monotonic()
    stamp = lambda m: m.header.stamp.sec*1_000_000_000+m.header.stamp.nanosec
    with (out/"joints.csv").open("x", newline="", buffering=1) as stream:
        joints = csv.writer(stream)

        def joint(m):
            if stream.tell() == 0:
                joints.writerow(("stamp_ns", *m.name))
            joints.writerow((stamp(m), *m.position))

        def camera(m):
            if not (out/"camera.json").exists():
                (out/"camera.json").write_text(json.dumps(dict(width=m.width, height=m.height, k=list(m.k), d=list(m.d))))

        qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
        for kind, topic in (("color", COLOR), ("depth", DEPTH)):
            node.create_subscription(Image, topic, lambda m, kind=kind: writer.add(
                kind, stamp(m), time_ns(), m.data, m.encoding, m.height, m.width, m.step), qos)
        node.create_subscription(CameraInfo, "/camera/color/camera_info", camera, qos)
        node.create_subscription(JointState, "/dsr01/joint_states", joint, qos)
        print(f"RECORDING color and depth to {out}", flush=True)
        shown, reason = begun, "stopped"
        try:
            while not stop and (seconds is None or monotonic()-begun < seconds):
                rclpy.spin_once(node, timeout_sec=.01)
                writer.write()
                if monotonic()-shown > 5.:
                    shown = monotonic()
                    if not writer.saved["color"] or not writer.saved["depth"]:
                        print("RECORDING | NO CAMERA IMAGES", flush=True)
                    if shutil.disk_usage(out).free < MIN_FREE_GB*1e9:
                        reason = "disk almost full"
                        print("RECORDING | disk almost full, ended", flush=True)
                        break
        finally:
            writer.close()
            size = sum(p.stat().st_size for p in out.iterdir())/1e9
            pairs = len(Reader(out))
            summary = dict(reason=reason, seconds=round(monotonic()-begun, 1), pairs=pairs, saved=writer.saved,
                           dropped=writer.dropped, size_gb=round(size, 3))
            (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
            print(f"RECORDED {pairs} pairs, {size:.2f} GB, dropped {sum(writer.dropped.values())}: {out}", flush=True)
            node.destroy_node()
            rclpy.try_shutdown()
    return 0 if pairs else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float)
    options = parser.parse_args()
    raise SystemExit(record(options.out, options.seconds))
