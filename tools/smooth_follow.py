"""Continuous image centering with Doosan speedl velocity streaming, opt-in.

One rotation-rate command about the fixed TCP is updated from every camera
frame and streamed at 50 Hz. Camera poses use the URDF aligned once with the
controller, so vision never waits for a controller service.

Never call MoveStop while speedl is moving. On the DRCF 3.0.1 emulator that
call intermittently hung with the arm still turning. Stop by ramping to zero,
ending the stream (the controller times out after 0.1 s) and confirming standby.
"""

from collections import deque
from threading import Condition, Thread
from time import monotonic, sleep

import numpy as np

from calibrate import tcp_pose
from center_follow import CenterFollow, POSE_TOL_DEG, RETRY_S, aim, relative
from follow_driver import PREFIX
from live_follow import WATCHDOG_S
from prepare import rotation_error
from rgb_flight import MAX_AGE_MS


SPEED_DEG_S = 2.            # first-trial default
MAX_SPEED_DEG_S = 10.
MAX_ANGLE_DEG = 25.         # from +Y. Joints turn up to 38 deg on this cone, 49 deg at 30 deg.
SLEW_DEG_S2 = 15.           # commanded change of rate while tracking
STOP_DEG_S2 = 30.
ACCEL = (100., 40.)         # controller limits, mm/s^2 and deg/s^2
PERIOD_S = .02
SEGMENT_S = .05             # speedl time. Zero makes the controller surge.
STALL_S = .08               # controller times out at 0.1 s
GAIN = 1.5                  # 1/s
TCP_GAIN, TCP_SPEED_MM_S = 1., 3.
TCP_TOL_M = .003
JOINT_RATE = np.deg2rad(22.)
JOINT_RANGE = np.deg2rad(40.)
JOINT_STOP = np.deg2rad(43.)    # measured excursion and speed that end the session
JOINT_SPEED_STOP = np.deg2rad(35.)
LOOKAHEAD_S = .8            # slows for the limits within the slew rate
TRACK_TOL_DEG = 1.5         # measured versus commanded rotation over 0.5 s, up to 5 deg/s
STATE_PERIOD_S = .5
MODEL_TOL_M, MODEL_TOL_DEG = .001, .1


class VelocityStream:
    """Publish one slew-limited twist. Vision silence always ramps it to zero."""

    def __init__(self, publish, slew=SLEW_DEG_S2):
        self.publish = publish      # callable(v_mm_s, w_deg_s)
        self.slew = slew
        self.lock = Condition()
        self.v, self.w = np.zeros(3), np.zeros(3)
        self.goal_v, self.goal_w = np.zeros(3), np.zeros(3)
        self.turned = np.zeros(3)   # integrated command, base-frame degrees
        self.deadline = 0.
        self.active = self.stopping = self.closed = False
        self.fault = None
        self.last = None
        self.thread = Thread(target=self._run, name="speedl-stream", daemon=True)
        self.thread.start()

    def _tick(self, now):
        if self.last is not None and now-self.last > STALL_S:
            # The controller has probably timed out. Never resume by surprise.
            self.fault = "Velocity stream stalled"
            self.active = False
            return
        dt = PERIOD_S if self.last is None else now-self.last
        self.last = now
        halt = self.stopping or now >= self.deadline
        goal_w = np.zeros(3) if halt else self.goal_w
        change = goal_w-self.w
        size = np.linalg.norm(change)
        limit = (STOP_DEG_S2 if halt else self.slew)*dt
        self.w = goal_w.copy() if size <= limit else self.w+change*(limit/size)
        self.v = np.zeros(3) if halt else self.goal_v.copy()
        self.turned += self.w*dt
        self.publish(self.v, self.w)

    def _run(self):
        with self.lock:
            while not self.closed:
                if not self.active:
                    self.lock.wait()
                    continue
                now = monotonic()
                try:
                    self._tick(now)
                except Exception as exc:    # leave the controller timeout to stop the arm
                    self.fault, self.active = f"Velocity stream failed. {exc}", False
                self.lock.notify_all()
                if self.active:
                    self.lock.wait_for(lambda: self.closed, max(0., now+PERIOD_S-monotonic()))

    def check(self):
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)

    def start(self):
        with self.lock:
            if self.fault or self.closed:
                raise RuntimeError(self.fault or "Velocity stream closed")
            self.v, self.w, self.turned = np.zeros(3), np.zeros(3), np.zeros(3)
            self.last, self.stopping, self.active = None, False, True
            self.lock.notify_all()

    def set(self, v, w, valid_s):
        with self.lock:
            self.goal_v, self.goal_w = np.array(v, float), np.array(w, float)
            self.deadline = monotonic()+valid_s

    def state(self):
        with self.lock:
            return self.w.copy(), self.turned.copy()

    def stop(self):
        """Ramp down, hold zero briefly, then end the stream. Bounded in time."""
        with self.lock:
            if not self.active:
                return
            self.stopping = True
            until = monotonic()+MAX_SPEED_DEG_S/STOP_DEG_S2+.25
            self.lock.wait_for(lambda: not self.active or not self.w.any(), until-monotonic())
            hold = monotonic()+.1
            self.lock.wait_for(lambda: not self.active, hold-monotonic())
            self.active = False
            self.goal_v, self.goal_w, self.v, self.w = (np.zeros(3) for _ in range(4))

    def close(self):
        self.stop()
        with self.lock:
            self.closed = True
            self.lock.notify_all()
        self.thread.join(timeout=1.)


def speedl_publisher(node):
    """Require exactly one controller subscriber and no competing publisher."""
    from dsr_msgs2.msg import SpeedlStream
    topic = PREFIX+"speedl_stream"
    publisher = node.create_publisher(SpeedlStream, topic, 10)
    end = monotonic()+2.

    def exclusive():
        return publisher.get_subscription_count() == 1 and node.count_publishers(topic) == 1

    while not exclusive() and monotonic() < end:
        sleep(.02)
    # Discovery takes a moment. A competing publisher must not appear late either.
    sleep(.2)
    if not exclusive():
        raise RuntimeError("Expected one speedl controller and no other speedl publisher")

    def publish(v, w):
        publisher.publish(SpeedlStream(vel=[*map(float, v), *map(float, w)],
                                       acc=list(ACCEL), time=SEGMENT_S))
    return publish


class SmoothCenter(CenterFollow):
    """Reuse the centering interlocks. Replace steps with a streamed rate."""

    def __init__(self, geometry, arm, driver, inputs, clock_ns, *, publish, speed=SPEED_DEG_S,
                 drain=lambda: None):
        if not 0. < speed <= MAX_SPEED_DEG_S:
            raise ValueError(f"Expected a speed of 0..{MAX_SPEED_DEG_S} deg/s")
        self.speed = float(speed)
        self.track_tol = TRACK_TOL_DEG*max(1., self.speed/5.)
        self.align = None
        super().__init__(geometry, arm, driver, inputs, clock_ns, checker=driver, drain=drain)
        self.align = self._calibrate()
        self.trace = deque()
        self.checked = 0.
        self.stream = VelocityStream(publish)

    def _calibrate(self):
        """Align the URDF base with the controller, then test it around +Y."""
        align = self.driver.fk(self.q0) @ np.linalg.inv(self.arm.fk(self.q0))
        for joint in range(6):
            for sign in (-1., 1.):
                q = self.q0.copy()
                q[joint] += sign*np.deg2rad(10.)
                actual, model = self.driver.fk(q), align @ self.arm.fk(q)
                if (np.linalg.norm(actual[:3, 3]-model[:3, 3]) > MODEL_TOL_M
                        or rotation_error(actual, model) > MODEL_TOL_DEG):
                    raise RuntimeError("Aligned URDF and controller FK disagree")
        return align

    def _check_joints(self, q):
        if (not np.all((self.arm.lower <= q) & (q <= self.arm.upper)) or
                np.max(np.abs(q-self.q0)) > JOINT_STOP or
                not self.table.contains(self.arm.fk(q)[:3, 3])):
            raise RuntimeError("Joint or model workspace violation")

    def _fk(self, q):
        return self.align @ self.arm.fk(q)

    def _check_pose(self, q, pose):
        if self.align is None:
            return super()._check_pose(q, pose)
        self._check_joints(q)
        xyz = pose[:3, 3]
        if (not self.table.contains(xyz) or np.linalg.norm(xyz-self.tcp) > TCP_TOL_M
                or rotation_error(pose, self.base) > MAX_ANGLE_DEG+.5):
            raise RuntimeError("Outside fixed TCP or angular centering bounds")

    def camera(self, stamp_ns):
        q = self.inputs.at(stamp_ns)
        pose = self._fk(q)
        self._check_pose(q, pose)
        return pose @ self.mount

    def _measured_pose(self):
        self.drain()
        _, q = self.inputs.latest_joints()
        pose = self._fk(q)
        self._check_pose(q, pose)
        self.feedback_q, self.current = q.copy(), pose[:3, 3].copy()
        return pose

    def _feedback(self):
        self.decision_stage = "feedback"
        self.stream.check()
        self.pose = self._measured_pose()
        if not self.stream.active:
            if rotation_error(self.pose, self.rest_pose) > POSE_TOL_DEG:
                raise RuntimeError("Uncommanded tool rotation")
            return
        now = monotonic()
        self.trace.append((now, self.pose, self.stream.state()[1]))
        while len(self.trace) > 2 and now-self.trace[1][0] >= .5:
            self.trace.popleft()
        _, start, turned = self.trace[0]
        measured = np.rad2deg(relative(self.pose, start))
        if np.linalg.norm(measured-(self.trace[-1][2]-turned)) > self.track_tol:
            raise RuntimeError("Tool rotation does not match the streamed command")
        if now-self.checked > STATE_PERIOD_S:
            self.checked = now
            if not self.driver.streaming():
                raise RuntimeError("Controller left its motion state")

    def _state(self, status):
        state = super()._state(status)
        stream = getattr(self, "stream", None)
        state["rate_dps"] = stream.state()[0].tolist() if stream and stream.active else [0., 0., 0.]
        return state

    def late(self):
        """Slow down on a late frame. Resume only with the same confirmed apple."""
        self.stream.set(np.zeros(3), np.zeros(3), 0.)
        if (self.anchor is not None and self.confirmed and self.good_stamp is not None
                and self._age(self.frame_stamp) >= 0 and self._age(self.good_stamp) <= RETRY_S):
            self.retried = True
            self.decision_age = self._age(self.frame_stamp)*1000
            return self._state("preparing")
        return self.disarm("stale")

    def _halt(self):
        if self.commanded:
            self._stop()
            self.rest_pose = self._fk(self.stopped_q)
            self.rest = self.current = self.rest_pose[:3, 3].copy()

    def _stop(self):
        self.stream.stop()
        self.stopped_q = self.driver.settled()
        self.commanded = False
        self.trace.clear()

    def close(self):
        try:
            if self.commanded:
                self._stop()
        finally:
            self.stream.close()
            super().close()

    def disarm(self, reason="stopped"):
        # CenterFollow clears the flag before halting. Stop the arm first.
        self._halt()
        return super().disarm(reason)

    def _jacobian(self, q):
        """Base-frame angular and linear rate per joint rate."""
        frames = self.arm.frames(q)
        tcp = frames[-1][:3, 3]
        # Each URDF joint turns about its own frame's Z axis.
        axes = [f[:3, 2] for f in frames[1:7]]
        points = [f[:3, 3] for f in frames[1:7]]
        rotation = self.align[:3, :3]
        return np.vstack([rotation @ np.column_stack([np.cross(z, tcp-p) for z, p in zip(axes, points)]),
                          rotation @ np.column_stack(axes)])

    def _limit(self, rate):
        """Bound a base-frame rate (rad/s) by cone, joint range and joint speed."""
        limited = False
        offset = relative(self.pose, self.base)
        angle = np.linalg.norm(offset)
        if angle > np.deg2rad(1.):
            outward = offset/angle
            room = max(0., (np.deg2rad(MAX_ANGLE_DEG-.3)-angle)/LOOKAHEAD_S)
            excess = rate @ outward-room
            if excess > 0:
                rate, limited = rate-excess*outward, True
        q = self.feedback_q
        jacobian = self._jacobian(q)
        if np.linalg.cond(jacobian) > 200.:
            return np.zeros(3), True
        joints = np.linalg.solve(jacobian, np.r_[np.zeros(3), rate])
        peak = np.max(np.abs(joints))
        if peak > JOINT_RATE:
            rate, joints = rate*(JOINT_RATE/peak), joints*(JOINT_RATE/peak)
        ahead = q+joints*LOOKAHEAD_S
        used, later = np.abs(q-self.q0), np.abs(ahead-self.q0)
        leaving = (later > JOINT_RANGE) & (later > used)
        if leaving.any():
            scale = max(0., np.min((JOINT_RANGE-used[leaving])/(later-used)[leaving]))
            rate, joints, limited = rate*scale, joints*scale, True
            ahead = q+joints*LOOKAHEAD_S
        if (not np.all((self.arm.lower <= ahead) & (ahead <= self.arm.upper))
                or not self.table.contains(self._fk(ahead)[:3, 3])):
            return np.zeros(3), True
        return rate, limited

    def _follow_held(self, stamp, point, acquiring):
        self.decision_stage = "aim"
        if np.linalg.norm(self._projection(self.pose, point)-self.error) > self.band+self._smear():
            return self.disarm("lost")
        error = np.linalg.norm(self.error)
        vector = aim(self.pose, self.mount, self.ray, point)
        size = np.linalg.norm(vector)
        rate = np.zeros(3)
        if size > 1e-9:
            # A continuous dead zone ignores detector jitter without a jump.
            active = max(0., 1.-.5*self.band/max(error, 1e-9))
            rate = vector*min(GAIN*active, np.deg2rad(self.speed)/size)
        rate, limited = self._limit(rate)
        centered = error <= self.band
        if not self.stream.active:
            if centered or not rate.any():
                self.decision_stage = "centered" if centered else "limit"
                return self._state("centered" if centered else "angle_limit")
            self.decision_stage = "ready"
            if not self.guard.call(self.driver.ready):
                raise RuntimeError("Controller changed before streaming")
            self.drain()
            _, latest = self.inputs.latest_joints()
            if np.max(np.abs(latest-self.feedback_q)) > np.deg2rad(.1):
                raise RuntimeError("Joints changed before streaming")
            age = self._age(stamp)
            if not 0 <= age <= MAX_AGE_MS*.001:
                return self.late()
            self.trace.clear()
            self.checked = monotonic()
            self.commanded = True
            self.dispatch_age = age*1000
            self.stream.start()
        age = self._age(stamp)
        drift = (self.rest-self.current)*1000.*TCP_GAIN
        drift *= min(1., TCP_SPEED_MM_S/max(np.linalg.norm(drift), 1e-9))
        self.stream.set(drift, np.rad2deg(rate), WATCHDOG_S-age)
        self.decision_stage = "stream"
        self.decision_age = age*1000
        stuck = limited and np.linalg.norm(rate) < np.deg2rad(.2)
        return self._state("centered" if centered else "angle_limit" if stuck else "centering")

    def _smear(self):
        """Pixels the view can move between the exposure and current joints."""
        rate = np.deg2rad(np.linalg.norm(self.stream.state()[0]))
        return 1.5*rate*(self._age(self.frame_stamp)+PERIOD_S)*float(max(self.focal))
