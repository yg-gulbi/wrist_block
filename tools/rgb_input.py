"""Read-only, exact-time RGB-D. The wrist must stay stationary by default."""

from bisect import bisect_left
from collections import deque
from math import isfinite, radians
from operator import itemgetter
from time import monotonic

import cv2
import numpy as np


FRAME = "camera_color_optical_frame"
MAX_IMAGE_NS = 100_000_000
MAX_JOINT_NS = 50_000_000
FUTURE_NS = 2_000_000
JOINT_HISTORY = 32
MAX_EXCURSION_RAD = radians(20.)
MAX_RATE_RAD_S = radians(20.)


def stamp_ns(message):
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class PairTimeout(RuntimeError):
    """No synchronized RGB-D despite fresh joint feedback."""


class Inputs:
    """Use spin_once and take on one thread. No publishers or robot clients."""

    def __init__(self, node, joint_reference, *, moving=False,
                 max_excursion=MAX_EXCURSION_RAD, max_rate=MAX_RATE_RAD_S):
        self.reference = np.asarray(joint_reference, dtype=float).reshape(-1).copy()
        if self.reference.shape != (6,) or not np.isfinite(self.reference).all():
            raise ValueError("Expected six finite reference angles in radians")
        self.clock = node.get_clock()
        self.k = self.size = None
        self.joint_ns = 0
        self.max_excursion, self.max_rate = max_excursion, max_rate
        self._history = deque(maxlen=JOINT_HISTORY) if moving is True else None
        self.latest = [0, 0]
        self.pending = {}
        self.dropped = 0
        self._subscribe(node)
        self.deadline = monotonic() + 5.

    def _subscribe(self, node):
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image, JointState

        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        joint_qos = (qos if self._history is None else
                     QoSProfile(depth=JOINT_HISTORY, reliability=ReliabilityPolicy.BEST_EFFORT))
        node.create_subscription(JointState, "/dsr01/joint_states", self.joint, joint_qos)
        node.create_subscription(CameraInfo, "/camera/color/camera_info", self.camera, qos)
        node.create_subscription(Image, "/camera/color/image_raw", self.color, qos)
        node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self.depth, qos)

    def joint(self, msg):
        stamp = stamp_ns(msg)
        if stamp <= 0 or stamp < self.joint_ns or stamp > self.clock.now().nanoseconds + FUTURE_NS:
            raise RuntimeError("bad_joint_stamp")
        history = self._history
        if history is not None:
            if stamp == self.joint_ns:
                raise RuntimeError("bad_joint_stamp")
            q, v = np.empty(6), np.empty(6)
        for i, ref in enumerate(self.reference, 1):
            name = f"joint_{i}"
            if msg.name.count(name) != 1:
                raise RuntimeError("bad_joint_state")
            j = msg.name.index(name)
            if j >= len(msg.position) or not isfinite(msg.position[j]):
                raise RuntimeError("bad_joint_state")
            if history is not None:
                if j >= len(msg.velocity) or not isfinite(msg.velocity[j]):
                    raise RuntimeError("bad_joint_state")
                q[i-1], v[i-1] = msg.position[j], msg.velocity[j]
                continue
            if abs(msg.position[j] - ref) > .001:
                raise RuntimeError("arm_moved")
            if len(msg.velocity) and (j >= len(msg.velocity) or not isfinite(msg.velocity[j])
                                      or abs(msg.velocity[j]) > .01):
                raise RuntimeError("arm_moved")
        if history is not None:
            if np.max(np.abs(q-self.reference)) > self.max_excursion + 1e-9:
                raise RuntimeError("joint_excursion")
            if np.max(np.abs(v)) > self.max_rate:
                raise RuntimeError("joint_speed")
            # Reject position jumps even if the velocity field reads zero.
            dt = (stamp-self.joint_ns)*1e-9
            if history and np.max(np.abs(q-history[-1][1])) > self.max_rate*dt + 1e-6:
                raise RuntimeError("joint_speed")
            history.append((stamp, q, v))
        self.joint_ns = stamp

    def latest_joints(self):
        """Latest moving-mode feedback (ROS ns, radians ordered J1..J6)."""
        if not self._history or not -FUTURE_NS <= self.clock.now().nanoseconds-self.joint_ns <= MAX_JOINT_NS:
            raise RuntimeError("stale_joints")
        return self.joint_ns, self._history[-1][1].copy()

    def _bracket(self, t):
        history = self._history
        if not history:
            return None
        i = bisect_left(history, t, key=itemgetter(0))
        if i == len(history):
            return None
        if history[i][0] == t:
            return history[i], history[i]
        if i == 0 or history[i][0]-history[i-1][0] > MAX_JOINT_NS:
            return None
        return history[i-1], history[i]

    def at(self, stamp_ns):
        """Measured joint angles in radians at the RGB-D exposure, never extrapolated."""
        bracket = self._bracket(stamp_ns)
        if bracket is None:
            raise RuntimeError("no_joint_bracket")
        (a, q0, _), (b, q1, _) = bracket
        if a == b:
            return q0.copy()
        return q0 + (q1-q0)*((stamp_ns-a)/(b-a))

    def camera(self, msg):
        p = msg.p
        size = (msg.width, msg.height)
        if (msg.header.frame_id != FRAME or not (0 < msg.width <= 1920 and 0 < msg.height <= 1080)
                or len(p) != 12 or not all(map(isfinite, p)) or p[0] <= 0 or p[5] <= 0
                or p[3] != 0 or p[7] != 0 or p[10] != 1):
            raise RuntimeError("bad_color_camera_info")
        k = (float(p[0]), float(p[5]), float(p[2]), float(p[6]))
        if self.k is not None and (k != self.k or size != self.size):
            raise RuntimeError("color_camera_changed")
        self.k, self.size = k, size

    def color(self, msg):
        self._image(msg, 0)

    def depth(self, msg):
        self._image(msg, 1)

    def _image(self, msg, stream):
        t = stamp_ns(msg)
        age = self.clock.now().nanoseconds - t
        if t <= self.latest[stream] or not -FUTURE_NS <= age <= MAX_IMAGE_NS:
            self.dropped += 1
            return
        if (msg.header.frame_id != FRAME or not (0 < msg.width <= 1920 and 0 < msg.height <= 1080)
                or len(msg.data) != msg.step * msg.height
                or (self.size is not None and (msg.width, msg.height) != self.size)):
            raise RuntimeError("bad_rgbd_frame")
        if stream == 0:
            if msg.encoding not in ("rgb8", "bgr8") or msg.step < msg.width * 3:
                raise RuntimeError("bad_color_encoding")
        elif msg.encoding != "16UC1" or msg.is_bigendian or msg.step < msg.width * 2 or msg.step % 2:
            raise RuntimeError("bad_aligned_depth_encoding")
        self.latest[stream] = t
        self.pending.setdefault(t, [None, None])[stream] = msg
        # Allow color and depth to arrive in either order without building a FIFO.
        while len(self.pending) > 6:
            del self.pending[min(self.pending)]
            self.dropped += 1

    def take(self):
        """Return the newest verified (stamp_ns, BGR, depth_mm, fx/fy/cx/cy) or None."""
        now = self.clock.now().nanoseconds
        for t in list(self.pending):
            if now - t > MAX_IMAGE_NS:
                del self.pending[t]
                self.dropped += 1
        fresh = self.joint_ns > 0 and -FUTURE_NS <= now - self.joint_ns <= MAX_JOINT_NS
        ready = max((t for t, (color, depth) in self.pending.items()
                     if color is not None and depth is not None and t <= self.joint_ns
                     and self.joint_ns - t <= MAX_IMAGE_NS and now - t >= -FUTURE_NS
                     and (self._history is None or self._bracket(t) is not None)), default=None)
        if not fresh or self.k is None or ready is None:
            if monotonic() > self.deadline:
                if not fresh:
                    raise RuntimeError("stale_joints")
                raise PairTimeout("No fresh, timestamp-matched color and aligned depth with CameraInfo")
            return None
        color, depth = self.pending.pop(ready)
        for t in list(self.pending):
            if t < ready:
                del self.pending[t]
                self.dropped += 1
        w, h = self.size
        if any((msg.width, msg.height) != (w, h) for msg in (color, depth)):
            raise RuntimeError("RGB and aligned depth must match color CameraInfo")
        raw = np.ndarray((h, w, 3), np.uint8, buffer=color.data, strides=(color.step, 3, 1))
        bgr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if color.encoding == "rgb8" else np.ascontiguousarray(raw)
        z = np.ndarray((h, w), "<u2", buffer=depth.data, strides=(depth.step, 2))
        z = np.ascontiguousarray(z)
        now = self.clock.now().nanoseconds
        if now - ready > MAX_IMAGE_NS or now - self.joint_ns > MAX_JOINT_NS:
            self.dropped += 1
            if monotonic() > self.deadline:
                raise RuntimeError("RGB-D or joint data expired during conversion")
            return None
        self.deadline = monotonic() + 1.
        return ready, bgr, z, self.k
