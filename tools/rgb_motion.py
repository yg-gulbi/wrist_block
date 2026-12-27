"""STEP 7. Virtual translation of a fixed-orientation TCP, with no robot I/O.

The camera stays at the measured pose. A preview is never feedback for the
tracker, an IK result, or a command. On lost evidence freeze the preview at its
last sample. This intentionally does not model the braking of a physical arm.
"""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from rgb_flight import ContactPlane, MAX_AGE_MS


FOLLOW_SPEED = .050   # m/s
FOLLOW_ACCEL = .25    # m/s^2
DEADBAND = .005       # m
MOTION_FIELDS = ("sim_status", "sim_phase", "sim_X_m", "sim_Y_m", "sim_Z_m",
                 "sim_goal_X_m", "sim_goal_Y_m", "sim_goal_Z_m",
                 "sim_required_ms", "sim_time_left_ms")


def motion_values(motion):
    values = (motion["status"], motion["phase"], *motion["tcp"],
              *(motion["goal"] or [None]*3), motion["required_ms"], motion["time_left_ms"])
    return dict(zip(MOTION_FIELDS, values, strict=True))


def limited(vector, maximum):
    length = float(np.linalg.norm(vector))
    return vector if length <= maximum else vector*(maximum/length)


@dataclass
class Crossing:
    start: float
    contact: float
    origin: np.ndarray
    goal: np.ndarray
    duration: float

    def sample(self, now):
        u = min(1., (now-self.start)/self.duration) if self.duration else 1.
        return self.origin + (self.goal-self.origin)*(u**3*(10 + u*(-15 + 6*u)))


class MotionPreview(ContactPlane):
    """One virtual TCP for the whole observation. Never jump back to the reference."""

    def __init__(self, geometry):
        super().__init__(geometry)
        self.position = self.tcp.copy()
        self.speed = min(FOLLOW_SPEED, self.limits.max_speed_mps)
        self.accel = min(FOLLOW_ACCEL, self.limits.max_accel_mps2)
        self.velocity = np.zeros(3)
        self.held = deque(maxlen=3)
        self.previous = self.last_stamp = self.track_id = self.path = None
        self.cancelled = False

    def _result(self, phase, status, goal=None, required=None, left=None):
        return dict(phase=phase, status=status, tcp=self.position.tolist(),
                    goal=None if goal is None else goal.tolist(),
                    required_ms=required, time_left_ms=left)

    def _stop(self, status, phase="idle"):
        self.held.clear()
        self.velocity.fill(0)
        if self.path is not None:
            self.cancelled = True
            self.path = None
        return self._result(phase, status)

    def _follow(self, point, now, dt):
        # Match the apple's base X/Z to the pad centre. Never follow depth toward the hand.
        goal = self.tcp + (point-self.face)
        goal[1] = self.position[1]
        if not self.table.contains(goal):
            return self._stop("outside_tcp", "held")
        if self.held:
            t, last = self.held[-1]
            if np.linalg.norm(goal-last) > .025 + 1.5*(now-t):
                return self._stop("discontinuity", "held")
        self.held.append((now, goal))
        if len(self.held) < self.held.maxlen:
            return self._result("held", "acquiring")
        self.cancelled = False
        goal = self._held_goal()
        delta = goal-self.position
        # Reduce speed near the goal. Limit the vector norm, not just each component.
        wanted = np.zeros(3) if np.linalg.norm(delta) <= DEADBAND else limited(5.*delta, self.speed)
        self.velocity += limited(wanted-self.velocity, self.accel*dt)
        candidate = self.position + dt*self.velocity
        if not self.table.contains(candidate):
            return self._stop("outside_tcp", "held")
        self.position = candidate
        status = "following" if np.linalg.norm(self.velocity) > 1e-9 else "holding"
        return self._result("held", status, goal)

    def _held_goal(self):
        return np.median([p for _, p in self.held], axis=0)

    def _intercept(self, fit, now):
        self.held.clear()
        self.velocity.fill(0)
        status = fit["status"]
        if status == "late":
            return self._stop("expired", "flight")
        if status == "outside_tcp":
            return self._stop(status, "flight")
        if status != "confirmed" or not fit.get("ballistic"):
            return self._stop("cancelled" if self.path else "released", "flight")
        if not fit.get("inside_tcp") or self.cancelled:
            return self._stop("cancelled" if self.cancelled else "outside_tcp", "flight")
        contact = fit.get("contact_s")
        target = np.asarray(fit.get("target"), float)
        if (target.shape != (3,) or not np.isfinite(target).all()
                or contact is None or not isfinite(contact)
                or abs((target-self.face) @ self.normal) > 1e-6):
            return self._stop("invalid", "flight")
        goal = self.tcp + (target-self.face)
        if not self.table.contains(goal):
            return self._stop("outside_tcp", "flight")
        budget = fit.get("time_left_ms")
        if budget is None or not isfinite(budget):
            return self._stop("invalid", "flight")
        left = min(1000*(contact-now), budget)
        if not isfinite(left) or left <= 0:
            return self._stop("expired", "flight")
        return self._crossing(goal, fit, now, left)

    def _crossing(self, goal, fit, now, left):
        contact = fit["contact_s"]
        # STEP 6 compares against the stationary reference. Recompute the same
        # quintic and reserve from the TCP reached by STEP 7-1, once per throw.
        if self.path is None:
            duration = self.limits.move_time(float(np.linalg.norm(goal-self.position)))
            required = (duration+self.limits.reserve_s)*1000
            if required > left:
                return self._result("flight", "too_late", required=required, left=left)
            self.path = Crossing(now, contact, self.position.copy(), goal, duration)
        path = self.path
        if (np.linalg.norm(goal-path.goal) >= .012 or abs(contact-path.contact) >= .005
                or path.start+path.duration+self.limits.reserve_s > contact):
            return self._stop("cancelled", "flight")
        # Ignore small refinements instead of restarting/chasing a changing prediction.
        if now >= path.contact:
            return self._stop("expired", "flight")
        self.position = path.sample(now)
        remaining = path.duration-(now-path.start)
        return self._result("flight", "intercepting" if remaining > 0 else "arrived",
                            path.goal, max(0., remaining+self.limits.reserve_s)*1000, left)

    def update(self, stamp_s, result, fit, age_ms):
        """Consume the exact same exposure, fit and processing age as STEP 6."""
        if not isfinite(stamp_s) or not -2 <= age_ms <= MAX_AGE_MS:
            self.previous = self.last_stamp = None
            return self._stop("stale")
        now = stamp_s + age_ms*.001
        dt = now-self.previous if self.previous is not None else 0.
        gap = self.last_stamp is not None and (
            not 0 < stamp_s-self.last_stamp <= .100001 or not 0 < dt <= .100001)
        self.last_stamp, self.previous = stamp_s, now
        tid, state = result.get("track_id"), result["state"]
        if tid != self.track_id:
            self._stop("lost")
            self.track_id, self.cancelled = tid, False
        if gap:
            return self._stop("discontinuity")
        if tid is None or state not in ("held", "separated", "flight"):
            return self._stop("lost" if state in ("coasting", "track_lost", "tracking") else "waiting")
        phase = "held" if state == "held" else "flight"
        if result.get("source") not in ("YOLO", "NanoTrack"):
            return self._stop("lost", phase)
        point = np.asarray(result.get("xyz"), float)
        if point.shape != (3,) or not np.isfinite(point).all():
            return self._stop("missing_depth", phase)
        if not result.get("in_view"):
            return self._stop("outside_view", phase)
        if result.get("at_hand") is not (phase == "held"):
            return self._stop("lost", phase)
        if phase == "held":
            if self.path is not None:
                self._stop("cancelled")
            return self._follow(point, now, dt)
        return self._intercept(fit, now)
