"""Closed-loop held tracking and one stationary TCP block, opt-in hardware mode.

All lengths are metres except the driver's posx, in base mm and ZYZ degrees.
No swing, gripper command, automatic restart, queue or return movement.
"""

from collections import deque
from threading import Condition, Thread
from time import monotonic

import numpy as np

from calibrate import tcp_pose
from check_workspace import Limits
from follow_driver import BLOCK_ACCEL_MM_S2, BLOCK_SPEED_MM_S
from prepare import rotation_error
from tcp_timing import block_profile
from rgb_flight import ContactPlane, MAX_AGE_MS, MAX_DEPTH_GAP_S, MAX_FRAME_GAP_S, plausible_step


STEP = .004
RADIUS = .050
DEADBAND = .008
BLOCK = Limits(max_travel_m=.010, max_speed_mps=BLOCK_SPEED_MM_S*.001,
               max_accel_mps2=BLOCK_ACCEL_MM_S2*.001, reserve_s=.100)
WATCHDOG_S = .16  # max wall time from exposure, including processing
MAX_JOINT_STEP = np.deg2rad(3.)


class MotionGuard:
    """Serialize calls on a private service executor. Stop on loss of vision heartbeat."""

    def __init__(self, driver, *, recover=False):
        self.driver = driver
        self.recover = recover   # A confirmed watchdog stop ends the move, not the session.
        self.tripped = False
        self.lock = Condition()
        self.deadline = None
        self.fault = None
        self.closed = False
        self.thread = Thread(target=self._watch, name="held-motion-watchdog", daemon=True)
        self.thread.start()

    def check(self):
        if self.fault:
            raise RuntimeError(self.fault)
        if self.closed:
            raise RuntimeError("Follow session closed")

    def _watch(self):
        with self.lock:
            while not self.closed:
                wait = None if self.deadline is None else self.deadline-monotonic()
                if wait is not None and wait <= 0 and self.recover:
                    self.deadline = None
                    try:
                        self.driver.stop()
                        self.tripped = True
                        print("LIVE ARM | images paused during a move. Stopped.", flush=True)
                        continue
                    except Exception as exc:
                        self.fault = f"Follow watchdog expired. STOP UNCONFIRMED. {exc}"
                    print(self.fault, flush=True)
                    return
                if wait is not None and wait <= 0:
                    self.fault = "Follow watchdog expired. No automatic restart."
                    self.deadline = None
                    try:
                        self.driver.stop()
                    except Exception as exc:
                        self.fault += f" STOP UNCONFIRMED. {exc}"
                    print(self.fault, flush=True)
                    return
                self.lock.wait(wait)

    def expired(self):
        """Call with the lock. True if the watchdog stopped this move or is about to."""
        return self.tripped or self.deadline is not None and monotonic() >= self.deadline

    def call(self, func, *args):
        with self.lock:
            self.check()
            return func(*args)

    def heartbeat(self, age_s):
        with self.lock:
            self.check()
            now = monotonic()
            if self.deadline is not None and now >= self.deadline:
                raise RuntimeError("Expired motion feedback")
            self.deadline = now + WATCHDOG_S-age_s
            self.lock.notify_all()

    def start(self, posx, block, age_s, *, profile=None):
        with self.lock:
            self.check()
            if self.deadline is not None:
                raise RuntimeError("Overlapping motion")
            # Own even an uncertain acceptance so cleanup attempts a stop.
            self.heartbeat(age_s)
            if profile is None:
                self.driver.move(posx, block=block)
            else:
                self.driver.move(posx, block=block, profile=profile)

    def finish(self, *, stop):
        with self.lock:
            self.check()
            self.tripped = False
            if self.deadline is not None:
                self.deadline = None
                self.lock.notify_all()
                if stop:
                    try:
                        self.driver.stop()
                    except KeyboardInterrupt as exc:
                        raise RuntimeError("STOP UNCONFIRMED. Stop confirmation interrupted.") from exc

    def close(self):
        try:
            self.finish(stop=True)
        finally:
            with self.lock:
                self.closed = True
                self.lock.notify_all()
            self.thread.join()


class LiveFollow(ContactPlane):
    """State machine for one operator-selected apple at a time."""

    joint_range_deg = 20.
    max_depth_gaps = 2
    recover = False

    def __init__(self, geometry, arm, driver, inputs, clock_ns, *, block=False, drain=lambda: None,
                 tcp_only=False, throw_transition=False):
        super().__init__(geometry)
        self.arm, self.driver, self.inputs, self.now_ns = arm, driver, inputs, clock_ns
        if tcp_only and not block:
            raise ValueError("TCP-only control requires blocking")
        if throw_transition and not tcp_only:
            raise ValueError("Throw transition requires fixed-Y TCP blocking")
        self.throw_transition = throw_transition
        self.feedback_s = 1/30 if throw_transition else 0.
        self.dispatch_profile = None
        self._exposure_fk = None
        self.same_frame_fk = False
        self.recheck_point = None
        self.tcp_decision_stage = self.tcp_decision_age_ms = self.tcp_dispatch_age_ms = None
        self.throw_start = None
        self.depth_gaps = self.throw_points = 0
        self.pending_start = None
        self.tcp_only = tcp_only
        self.dispatch_count = 0
        self.block = block
        self.drain = drain
        self.base = np.asarray(geometry["T_base_tcp"], float)
        self.q0 = np.asarray(geometry["joint_reference"], float).reshape(6)
        self.mount = np.linalg.solve(self.base, np.asarray(geometry["T_base_color"], float))
        q, self.reference, self.solution = driver.snapshot()
        actual = tcp_pose(self.reference)
        if (self.normal[1] < .98 or np.linalg.norm(self.face-self.tcp) > 1e-6 or
                np.max(np.abs(q-self.q0)) > np.deg2rad(.1) or
                np.linalg.norm(actual[:3, 3]-self.tcp) > .001 or rotation_error(actual, self.base) > .1):
            raise RuntimeError("Expected verified +Y pose and GripperDA_v1 tip at the TCP")
        self._check_pose(q, actual)
        if tcp_only:
            # Validate the actual mount above, then use the controller's fixed
            # Y for both the flight prediction and the command.
            self.face = actual[:3, 3].copy()
            self.normal = np.array([0., 1., 0.])
        self.rest_pose = actual
        self.rest = self.current = actual[:3, 3].copy()
        self.goal = self.contact = self.tid = self.anchor = None
        self.last_stamp = self.last_hand = self.release = None
        self.samples = deque(maxlen=6)
        self.started = self.initial_need = None
        self.status = "disarmed"
        self.need = self.left = None
        self.guard = MotionGuard(driver, recover=self.recover)

    def close(self):
        self.guard.close()

    @property
    def armed(self):
        return self.tid is not None

    def _check_joints(self, q):
        if (not np.all((self.arm.lower <= q) & (q <= self.arm.upper)) or
                np.max(np.abs(q-self.q0)) > np.deg2rad(self.joint_range_deg) or
                not self.table.contains(self.arm.fk(q)[:3, 3])):
            raise RuntimeError("Joint or model workspace violation")

    def _check_pose(self, q, pose):
        self._check_joints(q)
        xyz = pose[:3, 3]
        if (not self.table.contains(xyz) or np.linalg.norm(xyz-self.tcp) > RADIUS+.001 or
                abs(xyz[1]-self.tcp[1]) > .001 or rotation_error(pose, self.base) > .1):
            raise RuntimeError("TCP outside local X/Z tracking region or tool orientation changed")

    def camera(self, stamp_ns):
        """Use the measured joint bracket at exposure, never a predicted TCP."""
        q = self.inputs.at(stamp_ns)
        pose = self.guard.call(self.driver.fk, q)
        self._check_pose(q, pose)
        if self.throw_transition:
            self._exposure_fk = (stamp_ns, q.copy(), pose.copy())
        return pose @ self.mount

    def _state(self, status):
        self.status = status
        return dict(status=status, armed=self.armed, block=self.block, tcp=self.current.tolist(),
                    goal=self.goal.tolist() if self.goal is not None else None,
                    need_ms=self.need, left_ms=self.left)

    def _halt(self):
        if self.goal is not None:
            self.guard.finish(stop=True)
            self.goal = None
            q, pos, solution = self.driver.snapshot()
            pose = tcp_pose(pos)
            self._check_pose(q, pose)
            if solution != self.solution:
                raise RuntimeError("IK branch changed")
            self.rest_pose = pose
            self.rest = self.current = pose[:3, 3].copy()

    def disarm(self, reason="stopped"):
        self._halt()
        self.recheck_point = None
        self.tid = self.anchor = self.contact = self.release = self.last_hand = None
        self.samples.clear()
        self.throw_start = self.pending_start = None
        self.depth_gaps = self.throw_points = 0
        if reason not in ("too_late", "aligned", "outside_tcp"):
            self.need = self.left = None
        return self._state(reason)

    def late(self):
        """An observation or check exceeded its time limit."""
        return self.disarm("stale")

    def _measured_pose(self):
        self.drain()
        _, q = self.inputs.latest_joints()
        # The same FK query for the same joints on a stationary arm can be
        # shared within this frame. Never predict or round joint angles.
        cached, self._exposure_fk = self._exposure_fk, None
        if (self.throw_transition and self.goal is None and cached is not None
                and cached[0] == self.last_stamp and np.array_equal(q, cached[1])):
            self.guard.check()
            pose = cached[2]
            self.same_frame_fk = True
        else:
            pose = self.guard.call(self.driver.fk, q)
        self._check_pose(q, pose)
        self.feedback_q = q.copy()
        self.current = pose[:3, 3].copy()
        return pose

    def _feedback(self):
        self._measured_pose()
        delta = self.current-self.rest
        if self.goal is None:
            if np.linalg.norm(delta) > .001:
                raise RuntimeError("Uncommanded TCP displacement")
        else:
            direction = self.goal-self.rest
            u = np.clip((delta @ direction)/(direction @ direction), 0., 1.)
            if np.linalg.norm(delta-u*direction) > .0015:
                raise RuntimeError("TCP left commanded segment")

    def _age(self, stamp):
        return (self.now_ns()-stamp)*1e-9

    def _budget(self, goal, contact):
        distance = float(np.linalg.norm(goal-self.current))
        self.need = 1000*(BLOCK.move_time(distance)+BLOCK.reserve_s+self.feedback_s)
        self.left = (contact-self.now_ns()*1e-9)*1000
        return self.need <= self.left

    def _command(self, stamp, goal, contact=None):
        """One absolute line, verified against controller IK/FK and local model bounds."""
        blocking = contact is not None
        if self.tcp_only and (not blocking or goal[1] != self.reference[1]*.001):
            raise RuntimeError("TCP-only control requires a fixed-Y interception")
        max_step = BLOCK.max_travel_m if blocking else STEP
        if not self.table.contains(goal) or np.linalg.norm(goal-self.tcp) > RADIUS:
            return self.disarm("outside_tcp")
        q, pos, solution = self.driver.snapshot()
        pose = tcp_pose(pos)
        self._check_pose(q, pose)
        if solution != self.solution or np.linalg.norm(pose[:3, 3]-self.current) > .001:
            raise RuntimeError("Controller changed before follow move")
        self.current = pose[:3, 3].copy()
        delta = goal-self.current
        distance = float(np.linalg.norm(delta))
        if distance > max_step+1e-9:
            return self.disarm("outside_tcp")
        if distance <= .001:
            return self.disarm("aligned") if blocking else self._state("holding")
        target = self.reference.copy()
        target[:3] = goal*1000
        model_start = self.arm.fk(q)
        for fraction in (.5, 1.):
            sample = pos+(target-pos)*fraction
            candidate = self.driver.ik(sample, solution)
            checked = self.driver.fk(candidate)
            self._check_pose(candidate, checked)
            model = self.arm.fk(candidate)
            if (np.max(np.abs(candidate-q)) > MAX_JOINT_STEP or
                    np.linalg.norm(checked[:3, 3]-sample[:3]*.001) > .001 or
                    rotation_error(checked, tcp_pose(sample)) > .1 or
                    np.linalg.norm(model[:3, 3]-model_start[:3, 3]-fraction*delta) > .001 or
                    rotation_error(model, model_start) > .1):
                raise RuntimeError("Controller IK branch, FK or relative displacement mismatch")
        ready = self.driver.ready() if self.tcp_only else self.driver.idle()
        if not ready:
            raise RuntimeError("Controller moved before command or no longer ready")
        self.drain()
        _, latest = self.inputs.latest_joints()
        if np.max(np.abs(latest-q)) > np.deg2rad(.1):
            raise RuntimeError("Stale joint reference before command")
        if blocking and not self._budget(goal, contact):
            return self.disarm("too_late")
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")
        if blocking and self.throw_transition:
            # Recompute after the controller/IK checks, not at first detection.
            profile = block_profile(float(distance), self.left * .001, BLOCK, feedback_s=self.feedback_s)
            if profile is None:
                return self.disarm("too_late")
            self.need = (profile.duration_s + BLOCK.reserve_s + self.feedback_s) * 1000
            self.left = (contact - self.now_ns()*1e-9) * 1000
            if self.left < self.need:
                return self.disarm("too_late")
            age = self._age(stamp)
            if not 0 <= age <= MAX_AGE_MS*.001:
                return self.disarm("stale")
            self.dispatch_profile = profile
        self.rest, self.goal, self.contact = self.current.copy(), goal.copy(), contact
        self.started, self.initial_need = monotonic(), self.need
        self.tcp_dispatch_age_ms = age*1000
        self.guard.start(target, blocking, age, profile=self.dispatch_profile)
        self.dispatch_count += 1
        return self._state("blocking" if blocking else "following")

    def _monitor(self, stamp):
        elapsed = monotonic()-self.started
        reserve = BLOCK.reserve_s if self.throw_transition else .05
        if elapsed > 1.25 or (self.contact and self.now_ns()*1e-9 >= self.contact-reserve):
            return self.disarm("cancelled")
        idle = self.guard.call(self.driver.idle)
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")
        if (self.throw_transition and self.contact is not None and
                self.contact-self.now_ns()*1e-9 <= reserve):
            return self.disarm("cancelled")
        if not idle or elapsed < .05:
            self.guard.heartbeat(age)
            return self._state("blocking" if self.contact else "moving")
        # A transient idle reading at start is not proof of arrival. Wait for
        # fresh endpoint feedback, then check controller standby and solution.
        if np.linalg.norm(self.current-self.goal) > .001:
            if elapsed > .15:
                return self.disarm("cancelled")
            self.guard.heartbeat(self._age(stamp))
            return self._state("blocking" if self.contact else "moving")
        # Keep the stop armed through the final measured endpoint check.
        q, pos, solution = self.guard.call(self.driver.snapshot)
        actual = tcp_pose(pos)
        self._check_pose(q, actual)
        if np.linalg.norm(actual[:3, 3]-self.goal) > .001 or solution != self.solution:
            raise RuntimeError("Controller stopped outside commanded endpoint")
        if self.tcp_only and (not 0 <= self._age(stamp) <= MAX_AGE_MS*.001 or
                              self.contact-self.now_ns()*1e-9 < reserve):
            return self.disarm("cancelled")
        self.guard.finish(stop=False)
        self.goal = None
        self.rest_pose = actual
        self.rest = self.current = actual[:3, 3].copy()
        return self.disarm("aligned") if self.contact else self._state("holding")

    def _delayed_held(self, stamp, result, interval, age, *, first=False):
        """Keep only identity through a short stall, with no motion authority."""
        continuing = (self.armed and self.tid == result.get("track_id")
                      and self.status in ("acquiring", "holding", "rechecking")
                      and interval is not None and 0 < interval <= 150_000_000
                      and 0 < stamp-self.last_hand <= 250_000_000)
        valid = ((first or continuing)
                 and self.goal is None and self.release is None and self.throw_start is None
                 and result.get("state") == "held" and result.get("at_hand") is True
                 and result.get("pose_checked") is True and result.get("in_view") is True
                 and result.get("source") in ("NanoTrack", "YOLO")
                 and 0 <= age <= .150)
        if not valid:
            return self.disarm("stale")
        point = np.asarray(result.get("xyz"), float)
        reference = point if first else (self.samples[-1] if self.samples else self.recheck_point)
        if (point.shape != (3,) or not np.isfinite(point).all()
                or np.linalg.norm(point-reference) > .100
                or (point-self.face) @ self.normal < .50):
            return self.disarm("lost")
        if first:
            # Fresh on admission, late after feedback. Use this point only
            # to bound continuity until the first fresh sample arrives.
            self.tid = result["track_id"]
            self.last_hand = stamp
        if first or self.anchor is not None:
            # A delay during initial acquisition must not renew its deadline.
            self.enabled_at = stamp
        if stamp-self.enabled_at > 2_000_000_000:
            return self.disarm("stale")
        self.recheck_point = reference
        self.anchor = None
        self.samples.clear()
        return self._state("rechecking")

    def _hand_depth_gap(self, stamp, result):
        # Only bridge missing 3D while a stationary arm sees the same held
        # object approaching. Never invent a point or extend a flight fit.
        return (self.throw_transition and self.anchor is not None and self.release is None
                and self.goal is None and result["state"] == "held"
                and result.get("at_hand") is True and result.get("pose_checked") is True
                and result.get("apple") is not None and result.get("xyz") is None
                and result.get("in_view") is not False and self.depth_gaps < self.max_depth_gaps
                and self.samples[-2][1]-self.samples[-1][1] > .010
                and (stamp-self.last_hand)*1e-9 < MAX_DEPTH_GAP_S)

    def _advancing(self, point, dt):
        # The ordinary held-step gate still rejects jumps from rest. Only a
        # sustained approach along the previous 3D direction can start a throw.
        prev = self.samples[-1]-self.samples[-3 if dt < .025 else -2]  # About 33 ms at 30 and 60 Hz.
        step = point-self.samples[-1]
        distance = np.linalg.norm(step)
        return (prev[1] < -.010 and step[1] < -.5*dt
                and plausible_step(step, dt)  # Same bound as in flight, up to 12 m/s at any camera rate.
                and step @ prev >= .75*distance*np.linalg.norm(prev))

    def _await_hand(self, stamp, point):
        """The wrist of a recent exposure is still being computed.

        Keep the identity of a continuous track for at most 350 ms. This state never
        authorizes a move. It ends with hand evidence, a separation or a stop.
        """
        if self.pending_start is None:
            self.pending_start = stamp
        dt = (stamp-self.last_hand)*1e-9
        if (not self.throw_transition or self.release is not None or self.goal is not None
                or stamp-self.pending_start > 350_000_000 or dt > MAX_DEPTH_GAP_S):
            return self.disarm("lost")
        if point.shape != (3,) or not np.isfinite(point).all():
            self.depth_gaps += 1
            return self.disarm("lost") if self.depth_gaps > self.max_depth_gaps else self._state("depth_gap")
        if self.samples and not plausible_step(point-self.samples[-1], dt):
            return self.disarm("lost")
        self.last_hand = stamp
        self.throw_start = None
        self.depth_gaps = self.throw_points = 0
        if self.anchor is None:
            # Arming still needs six consecutive exposures with hand evidence.
            self.samples.clear()
            self.recheck_point = None
            return self._state("acquiring")
        self.samples.append(point)
        return self._state("throwing")

    def _depth_noise(self, point):
        """Extra step in metres that a held apple may appear to make between two images."""
        return 0.

    def _held(self, stamp, point):
        self.pending_start = None
        if self.release is not None:
            return self.disarm("cancelled")
        if (point-self.face) @ self.normal < .50:
            return self.disarm("outside_view")
        if self.recheck_point is not None and not self.samples:
            if stamp-self.last_hand > 250_000_000 or np.linalg.norm(point-self.recheck_point) > .100:
                return self.disarm("lost")
        if self.samples:
            dt = (stamp-self.last_hand)*1e-9
            fast = np.linalg.norm(point-self.samples[-1]) > .025 + 1.5*dt + self._depth_noise(point)
            if fast or self.throw_start is not None:
                if (not self.throw_transition or self.anchor is None
                        or dt > (MAX_DEPTH_GAP_S if self.depth_gaps else MAX_FRAME_GAP_S)
                        or not self._advancing(point, dt)):
                    return self.disarm("lost")
                if self.throw_start is None:
                    self.throw_start = stamp
                self.depth_gaps = 0
                self.throw_points += 1
        self.samples.append(point)
        self.last_hand = stamp
        acquiring = self.anchor is None
        if acquiring:
            if stamp-self.enabled_at > 2_000_000_000:
                return self.disarm("cancelled")
            if len(self.samples) < 6 or np.linalg.norm(np.ptp(self.samples, axis=0)) > .030:
                return self._state("rechecking" if self.recheck_point is not None else "acquiring")
            self.recheck_point = None
            self.anchor = np.median(self.samples, axis=0), self.current.copy()
        if self.tcp_only:
            return self._state("throwing" if self.throw_start is not None else "holding")
        return self._follow_held(stamp, point, acquiring)

    def _follow_held(self, stamp, point, acquiring):
        if acquiring:
            return self._state("holding")
        original, start = self.anchor
        error = start+np.median(list(self.samples)[-3:], axis=0)-original-self.current
        error[1] = 0.
        length = float(np.linalg.norm(error))
        if self.goal is not None:
            if error @ (self.goal-self.rest) < 0 and length > DEADBAND:
                return self.disarm("cancelled")
            return self._monitor(stamp)
        if length <= DEADBAND:
            return self._state("holding")
        goal = self.current + error*((STEP-.0002)/length)
        goal[1] = self.reference[1]*.001
        return self._command(stamp, goal)

    def _flight(self, stamp, result, fit):
        if not self.block or self.anchor is None:
            return self.disarm("released")
        if self.release is None:
            self.release = stamp
            self._halt()   # never carry a held step into an interception
        if (stamp-self.release)*1e-9 > 1. or (result["state"] == "held" and
                                               stamp-self.release > 120_000_000):
            return self.disarm("cancelled")
        if fit["status"] in ("late", "outside_tcp"):
            return self.disarm("too_late" if fit["status"] == "late" else "outside_tcp")
        if (result["state"] not in ("separated", "flight") or fit["status"] != "confirmed"
                or not fit.get("ballistic") or not fit.get("inside_tcp")):
            return self.disarm("cancelled") if self.goal is not None else self._state("released")
        target = np.asarray(fit["target"], float)
        contact = float(fit["contact_s"])
        if (target.shape != (3,) or not np.isfinite(target).all() or not np.isfinite(contact)
                or not 0. < contact-self.now_ns()*1e-9 <= 1.
                or abs((target-self.face) @ self.normal) > 1e-6):
            return self.disarm("cancelled")
        goal = target.copy() if self.tcp_only else self.tcp + target-self.face
        goal[1] = self.reference[1]*.001
        if self.goal is not None:
            if np.linalg.norm(goal-self.goal) > .005 or abs(contact-self.contact) >= .005:
                return self.disarm("cancelled")
            self.left = (self.contact-self.now_ns()*1e-9)*1000
            self.need = max(0., self.initial_need-(monotonic()-self.started)*1000)
            return self._monitor(stamp)
        if not self._budget(goal, contact):
            return self.disarm("too_late")
        return self._command(stamp, goal, contact)

    def update(self, stamp, result, fit, *, enable=False):
        self.guard.check()
        self.dispatch_profile = None
        self.same_frame_fk = False
        if self.contact is None:
            self.need = self.left = None
        interval = None if self.last_stamp is None else stamp-self.last_stamp
        gap = interval is not None and not 0 < interval <= 100_000_000
        self.last_stamp = stamp
        if self.throw_transition and interval is not None and not gap:
            self.feedback_s = interval / 1_000_000_000
        age = self._age(stamp)
        self.tcp_decision_age_ms, self.tcp_dispatch_age_ms = age*1000, None
        self.tcp_decision_stage = "frame_gap" if gap else "input"
        if gap or not 0 <= age <= MAX_AGE_MS*.001:
            if self.throw_transition:
                return self._delayed_held(stamp, result, interval, age)
            return self.late()
        tid = result.get("track_id")
        if not self.armed and not enable:
            self._feedback()
            return self._state("disarmed")
        if (tid is None or (self.armed and self.tid != tid)
                or result.get("state") not in ("held", "separated", "flight")
                or result.get("source") not in ("YOLO", "NanoTrack")):
            return self.disarm("lost")
        pending = self.armed and result.get("hand_pending") is True
        if self.recheck_point is not None and not pending and (result["state"] != "held"
                or result.get("at_hand") is not True or result.get("pose_checked") is not True):
            return self.disarm("lost")
        if self.throw_start is not None and self.release is None and stamp-self.throw_start > 350_000_000:
            return self.disarm("cancelled")
        if self._hand_depth_gap(stamp, result):
            self._feedback()
            if not 0 <= self._age(stamp) <= MAX_AGE_MS*.001:
                return self.disarm("stale")
            if self.throw_start is None:
                self.throw_start = stamp
            self.depth_gaps += 1
            self.throw_points = 0
            return self._state("depth_gap")
        point = np.asarray(result.get("xyz"), float)
        if ((point.shape != (3,) or not np.isfinite(point).all() or not result.get("in_view"))
                and not (pending and result.get("xyz") is None and result.get("in_view") is not False)):
            return self.disarm("outside_view")
        if self.goal is not None and self.contact is None and result.get("at_hand") is not True:
            self._halt()
            # Stop confirmation may consume this frame's time budget. Never
            # launch a block on the same frame that interrupted a held step.
            if not self.block or result.get("at_hand") is not False:
                return self.disarm("released")
            self.release = stamp
            return self._state("released")
        self._feedback()
        age = self._age(stamp)
        self.tcp_decision_stage, self.tcp_decision_age_ms = "feedback", age*1000
        if not 0 <= age <= MAX_AGE_MS*.001:
            if self.throw_transition:
                return self._delayed_held(stamp, result, interval, age,
                                          first=enable and not self.armed)
            return self.late()
        if pending:
            return self._await_hand(stamp, point)
        if result["state"] == "held" and result.get("at_hand") is True and result.get("pose_checked"):
            if not self.armed:
                self.enabled_at = stamp
            self.tid = tid
            return self._held(stamp, point)
        if self.armed and result.get("at_hand") is False:
            if self.throw_start is not None and self.release is None:
                # Require fresh real centres after any gap and a consistent
                # departure. Only the separate flight estimator can authorize a move.
                dt = (stamp-self.last_hand)*1e-9
                if self.throw_points < 2 or dt > MAX_FRAME_GAP_S or not self._advancing(point, dt):
                    return self.disarm("lost")
            return self._flight(stamp, result, fit)
        return self.disarm("lost")
