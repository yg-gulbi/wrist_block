"""Live TCP sensor reception. One ROS worker and a single latest-frame slot."""

from threading import Event, Lock, Thread
from time import monotonic_ns

from rgb_input import FUTURE_NS, MAX_IMAGE_NS, MAX_JOINT_NS, Inputs


class LatestInputs:
    """Only the worker touches Inputs. The consumer sees complete snapshots."""

    def __init__(self, node, reference):
        self._node = node
        self._clock = node.get_clock()
        self._inputs = Inputs(node, reference, moving=True)
        self._lock = Lock()
        self._stop = Event()
        self._thread = Thread(target=self._run, name="tcp-rgbd", daemon=True)
        self._failure = self._slot = self._exposure = None
        self._feedback = None
        self._heartbeat = self._sensor_dropped = self._expired = self._overwritten = 0
        self.pair_age_ms = self.queue_ms = None

    def __enter__(self):
        from rclpy.executors import SingleThreadedExecutor

        self._executor = SingleThreadedExecutor(context=self._node.context)
        try:
            if not self._executor.add_node(self._node):
                raise RuntimeError("RGB-D node already on an executor")
            self._heartbeat = monotonic_ns()
            self._thread.start()
        except BaseException:
            self._stop.set()
            self._executor.remove_node(self._node)
            self._executor.shutdown(timeout_sec=.2)
            raise
        return self

    def __exit__(self, *exc):
        self._stop.set()
        # spin_once waits at most 5 ms. Let any callback finish before the
        # surrounding ExitStack destroys the node. Motion is already closed.
        self._thread.join()
        self._executor.remove_node(self._node)
        self._executor.shutdown(timeout_sec=.2)

    def _run(self):
        source = self._inputs
        last_joint = 0
        try:
            while not self._stop.is_set():
                self._executor.spin_once(timeout_sec=.005)
                # Snapshot each measured joint change, including between images.
                # at(last_joint) is an exact sample, not an extrapolation.
                joint = source.joint_ns
                feedback = None
                if joint != last_joint:
                    feedback = (joint, source.at(joint), monotonic_ns())
                    last_joint = joint
                frame = source.take()
                if frame is not None:
                    q = source.at(frame[0])
                    age = self._clock.now().nanoseconds-frame[0]
                ready = monotonic_ns()
                with self._lock:
                    self._heartbeat = ready
                    self._sensor_dropped = source.dropped
                    if feedback is not None:
                        self._feedback = feedback
                    if frame is not None:
                        if self._slot is not None:
                            self._overwritten += 1
                        self._slot = (frame, q, age, ready)
        except BaseException as exc:
            with self._lock:
                self._failure = exc

    def _check(self):
        if self._failure is not None:
            raise RuntimeError(f"RGB-D receiver failed: {self._failure}") from self._failure
        if self._stop.is_set() or not self._thread.is_alive():
            raise RuntimeError("RGB-D receiver stopped")
        if monotonic_ns()-self._heartbeat > MAX_IMAGE_NS:
            raise RuntimeError("RGB-D receiver stalled")

    def _fresh(self, now):
        if self._feedback is None:
            return False
        stamp, _, received = self._feedback
        return (-FUTURE_NS <= now-stamp <= MAX_JOINT_NS and
                monotonic_ns()-received <= MAX_JOINT_NS)

    def latest_joints(self):
        with self._lock:
            self._check()
            if not self._fresh(self._clock.now().nanoseconds):
                raise RuntimeError("stale_joints")
            stamp, q, _ = self._feedback
            return stamp, q.copy()

    def take(self):
        """Take at most one fresh pair without blocking the GUI or motion stops."""
        with self._lock:
            self._check()
            if self._slot is None:
                return None
            frame, q, age, ready = self._slot
            self._slot = None
            wait = monotonic_ns()-ready
            now = self._clock.now().nanoseconds
            if (not -FUTURE_NS <= age <= MAX_IMAGE_NS or not 0 <= now-frame[0] <= MAX_IMAGE_NS
                    or age+wait > MAX_IMAGE_NS or not self._fresh(now)):
                self._expired += 1
                return None
            self._exposure = frame[0], q
            self.pair_age_ms, self.queue_ms = age*1e-6, wait*1e-6
            return frame

    def at(self, stamp):
        with self._lock:
            self._check()
            if self._exposure is None or stamp != self._exposure[0]:
                raise RuntimeError("no_joint_bracket")
            return self._exposure[1].copy()

    @property
    def joint_ns(self):
        with self._lock:
            return self._feedback[0] if self._feedback is not None else 0

    @property
    def dropped(self):
        with self._lock:
            return self._sensor_dropped+self._expired

    @property
    def overwritten(self):
        with self._lock:
            return self._overwritten
