"""Read-only six-axis logging on a private executor, independent of motion."""

import argparse
from collections import Counter
import csv
from math import isfinite
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time_ns


PREFIX = "/dsr01/dsr_controller2/aux_control/"
FIELDS = ["host_ns", "source", "stamp_ns", "success",
          *(f"{field}_{i}" for field in ("torque", "position_rad", "velocity_rad_s") for i in range(1, 7)),
          "request_ns", "error"]
EMPTY = (None,)*6


class Telemetry:
    """Start after ROS init and close before shutdown. Never use readings as feedback."""

    def __init__(self, out):
        self.path = Path(out) / "torque.csv"
        self.node = self.executor = self.stream = self.worker = None
        self.stop = Event()
        self.clients, self.pending = {}, {}
        self.counts = Counter()
        self.failure = None

    def start(self):
        import rclpy
        from dsr_msgs2.srv import GetExternalTorque, GetJointTorque
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState

        self.stream = self.path.open("x", newline="", buffering=1)
        try:
            self.writer = csv.writer(self.stream)
            self.writer.writerow(FIELDS)
            self.node = rclpy.create_node("wrist_tcp_telemetry", enable_rosout=False,
                                           start_parameter_services=False)
            self.executor = SingleThreadedExecutor(context=self.node.context)
            self.executor.add_node(self.node)
            qos = QoSProfile(depth=32, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.node.create_subscription(JointState, "/dsr01/joint_states", self._joint, qos)
            for key, srv, name in (("jts", GetJointTorque, "get_joint_torque"),
                                   ("ext_torque", GetExternalTorque, "get_external_torque")):
                self.clients[key] = self.node.create_client(srv, PREFIX+name), srv
            self.worker = Thread(target=self._run, name="tcp-telemetry", daemon=True)
            self.worker.start()
        except BaseException:
            self.close()
            raise

    def _row(self, source, torque=EMPTY, position=EMPTY, velocity=EMPTY, *, stamp=None,
             request=None, error=""):
        self.writer.writerow([time_ns(), source, stamp, int(not error), *torque, *position,
                              *velocity, request, error])
        if not error:
            self.counts[source] += 1

    def _joint(self, msg):
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        names = [f"joint_{i}" for i in range(1, 7)]
        if any(msg.name.count(name) != 1 for name in names):
            self._row("joint_states", stamp=stamp, error="bad joint names")
            return
        indices = [msg.name.index(name) for name in names]

        def ordered(values):
            return [values[i] if i < len(values) else None for i in indices]

        # Some drivers publish NaN effort. Keep it as received, separate from JTS.
        position, velocity = ordered(msg.position), ordered(msg.velocity)
        valid = stamp > 0 and all(v is not None and isfinite(v) for v in position+velocity)
        self._row("joint_states", ordered(msg.effort), position, velocity, stamp=stamp,
                  error="" if valid else "invalid stamp, position or velocity")

    def _poll(self, now, due):
        for key, (client, srv) in self.clients.items():
            if key in self.pending:
                future, request, started = self.pending[key]
                if not future.done():
                    if started is not None and now-started >= .5:
                        self._row(key, request=request, error="pending over 500 ms")
                        # Do not stack new requests behind a slow service.
                        self.pending[key] = future, request, None
                    continue
                del self.pending[key]
                try:
                    response = future.result()
                    values = getattr(response, key)
                    if not response.success or len(values) != 6 or not all(map(isfinite, values)):
                        raise ValueError("invalid torque response")
                except Exception as exc:
                    self._row(key, request=request, error=repr(exc))
                else:
                    self._row(key, values, request=request)
            if due:
                if not client.service_is_ready():
                    self._row(key, error="service unavailable")
                    continue
                request = time_ns()
                try:
                    self.pending[key] = client.call_async(srv.Request()), request, now
                except Exception as exc:
                    self._row(key, request=request, error=repr(exc))

    def _run(self):
        next_poll = 0.
        try:
            while not self.stop.is_set() and self.node.context.ok():
                self.executor.spin_once(timeout_sec=.02)
                now = monotonic()
                self._poll(now, now >= next_poll)
                if now >= next_poll:
                    next_poll = now+.2
            for key, (future, request, _) in self.pending.items():
                self.clients[key][0].remove_pending_request(future)
                self._row(key, request=request, error="session ended before reply")
        except Exception as exc:
            self.failure = repr(exc)
            print(f"Telemetry interrupted | {self.failure}", flush=True)

    def close(self):
        self.stop.set()
        if self.worker and self.worker.ident is not None:
            self.worker.join()
        if self.executor is not None:
            self.executor.shutdown(timeout_sec=.2)
            self.executor = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
            print(f"Telemetry | {self.path} | successful rows {dict(self.counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=5.)
    args = parser.parse_args()
    if not isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Expected a positive duration in seconds")
    args.out.mkdir(parents=True, exist_ok=True)
    import rclpy
    logger = Telemetry(args.out)
    rclpy.init(args=[])
    try:
        logger.start()
        logger.worker.join(timeout=args.seconds)
    finally:
        logger.close()
        rclpy.try_shutdown()
    return int(bool(logger.failure) or not all(logger.counts[k] for k in ("joint_states", "jts", "ext_torque")))


if __name__ == "__main__":
    raise SystemExit(main())
